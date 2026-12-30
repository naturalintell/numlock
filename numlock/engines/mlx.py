"""Reference engine for Apple silicon. Forced tokens go through the model in one pass, not one by one."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache

from ..ask import Calculation, CallFormat, Stating
from ..ask import messages as ask_messages
from ..expr import Grammar
from ..prompt import CALCULATOR, SYSTEM, messages
from ..foresee import foresee
from ..session import ESCAPE_MASS, Constraint, Result, Session
from ..values import Ledger
from ..vocab import Vocab

NEG = -1e30
LOG_ESCAPE = math.log(ESCAPE_MASS)


def repeating(ids: List[int], shortest: int = 16, longest: int = 160) -> bool:
    """The model has just written the same passage twice in a row, so it will not finish by itself."""
    return any(ids[-1] == ids[-1 - p] and ids[-p:] == ids[-2 * p: -p]
               for p in range(shortest, min(longest, len(ids) // 2) + 1))


@dataclass
class Timing:
    prefill: float
    decode: float
    passes: int        # forward passes after the prompt
    tokens: int
    host: float = 0.0  # time spent in the session, outside the model
    drafted: int = 0   # tokens guessed from the ledger, and how many the model agreed with
    accepted: int = 0


class Engine:
    def __init__(self, model: str):
        self.name = model
        self.model, self.tok = load(model)
        inner = getattr(self.tok, "_tokenizer", self.tok)
        self.eos = set(self.tok.eos_token_ids)
        self.vocab = Vocab(inner, self.eos)
        self._sets: Dict[int, mx.array] = {}
        self._pin: List = []
        self._prefix: Dict[str, tuple] = {}

    def _ids(self, a) -> mx.array:
        hit = self._sets.get(id(a))
        if hit is None:
            hit = self._sets[id(a)] = mx.array(a.astype("int32"))
            self._pin.append(a)            # keeps id(a) unique for as long as it is a key
            if len(self._pin) > 1000:      # every live buffer slows the GPU down a little
                self._sets, self._pin = {id(a): hit}, [a]
        return hit

    def choose(self, logits: mx.array, c: Constraint, temp: float = 0.0):
        """Constraint.apply on the device. Returns the next token and the model's intent, both lazy."""
        if c.force is not None:
            return mx.array(c.force), None
        moved = None
        if c.move_from is not None and c.move_from.size:
            moved = mx.logsumexp(logits[self._ids(c.move_from)])
        if c.allow is not None:
            ids = self._ids(c.allow)
            if c.rest >= 0:
                other = mx.array(logits)
                if ids.size:
                    other[ids] = NEG
                to, mass = ([ids], [logits[ids]]) if ids.size else ([], [])
                if moved is not None:
                    other[self._ids(c.move_from)] = NEG
                    to.append(mx.array([c.move_to]))
                    mass.append(moved[None])
                to.append(mx.array([c.rest]))
                mass.append(mx.logsumexp(other)[None])
                ids, part = mx.concatenate(to), mx.concatenate(mass)
                return ids[mx.argmax(part) if temp == 0 else mx.random.categorical(part / temp)], None
            part = logits[ids]
            t = ids[mx.argmax(part) if temp == 0 else mx.random.categorical(part / temp)]
            if c.escape >= 0:
                low = mx.logsumexp(part) - mx.logsumexp(logits) < LOG_ESCAPE
                t = mx.where(low, c.escape, t)
            return t, None
        out, intent = mx.array(logits), None
        for ids in c.ban:
            if ids.size:
                out[self._ids(ids)] = NEG
        if c.keep is not None and c.keep.size:
            k = self._ids(c.keep)
            out[k] = logits[k]
        if moved is not None:
            intent = mx.where(moved > logits[c.move_to], 1, -1)
            out[c.move_to] = mx.logaddexp(out[c.move_to], moved)
        return (mx.argmax(out) if temp == 0 else mx.random.categorical(out / temp)), intent

    def prompt_ids(self, msgs, **kw) -> List[int]:
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kw)

    def _forward(self, ids, cache, last: int = 0) -> mx.array:
        """Logits after the final token, or after each of the `last` final tokens."""
        if not isinstance(ids, mx.array):
            ids = mx.array(ids)
        out = self.model(ids.reshape(1, -1), cache=cache)[0]
        return (out[-last:] if last else out[-1]).astype(mx.float32)

    def start(self, msgs, **kw):
        """Token ids still to be read, and a cache that already holds the fixed system prompt."""
        ids = self.prompt_ids(msgs, **kw)
        key = msgs[0]["content"] + str(kw)
        if key not in self._prefix:
            a = self.prompt_ids([msgs[0], {"role": "user", "content": "a"}], **kw)
            b = self.prompt_ids([msgs[0], {"role": "user", "content": "z"}], **kw)
            n = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            cache = make_prompt_cache(self.model)
            self.prefill(a[:n], cache)
            self._prefix[key] = (a[:n], [c.state for c in cache])
        head, states = self._prefix[key]
        cache = make_prompt_cache(self.model)
        if ids[: len(head)] != head:
            return ids, cache, 0
        for c, st in zip(cache, states):
            c.state = st
        return ids[len(head):], cache, len(head)

    def prefill(self, ids: List[int], cache, step: int = 2048) -> mx.array:
        while len(ids) > 1:          # all but the last token: only the cache is needed, not the scores
            k = min(step, len(ids) - 1)
            self.model(mx.array(ids[:k])[None], cache=cache)
            mx.eval([c.state for c in cache])
            ids = ids[k:]
        out = self._forward(ids, cache)
        mx.eval(out)
        return out

    def generate(self, ledger: Ledger, context: str, task: str, *, system: str = SYSTEM, max_tokens: int = 512,
                 temp: float = 0.0, lists: bool = True, mode: str = "block",
                 names: bool = False, on_text=None, draft: bool = True, ahead: bool = True) -> tuple:
        """Returns (Result, Timing)."""
        ids, cache, _ = self.start(messages(context, task, system))
        t0 = time.perf_counter()
        logits = self.prefill(ids, cache)
        t1 = time.perf_counter()
        s = Session(ledger, self.vocab, lists=lists, mode=mode, names=names)
        n = self._write(s, logits, cache, max_tokens=max_tokens, temp=temp, draft=draft, ahead=ahead and mode == "block",
                        on_text=on_text)
        t2 = time.perf_counter()
        r = s.finish({"model": self.name, "engine": "mlx"})
        return r, Timing(t1 - t0, t2 - t1, n.passes, s.tokens, n.host, n.drafted, n.accepted)

    def _write(self, s: Session, logits, cache, *, max_tokens: int = 512, temp: float = 0.0, draft: bool = True,
               ahead: bool = False, on_text=None, carry=None, line: bool = False) -> Timing:
        """Let the model write under the session's constraints, until it stops. `line`: one line is enough.

        `ahead`: guess whole phrases, not only the rest of a number or a calculation (see foresee.py)."""
        passes, host, drafted, accepted = 0, 0.0, 0, 0
        draft = draft and temp == 0 and can_trim_prompt_cache(cache)
        written: List[int] = []
        while s.tokens < max_tokens and not (written and repeating(written)):
            if carry is None:
                h = time.perf_counter()
                c = s.constraint()
                # Start on the next token before this one is known, unless it may decide several more
                eager = c.force is None and not (s.num and sum(d.isdigit() for d in s.num) >= 2 and c.allow is not None)
                if draft and (s.num or s.state is not None and s.state[0] == "value" and s.state[1]):
                    eager = False           # a guess is likely to follow, and one pass can hold both
                eager = eager and not (draft and ahead)
                host += time.perf_counter() - h
                t, want = self.choose(logits, c, temp)
            else:
                (t, want), carry, eager = carry, None, False
                s.constraint()          # what the session expects here, as if the token had just been chosen
            if eager:
                mx.async_eval(t, *([want] if want is not None else []))     # on its own, or it waits for the model
                logits = self._forward(t, cache)
                mx.async_eval(logits)
                passes += 1
            token = int(t)
            if token in self.eos:
                break
            h = time.perf_counter()
            s.observe(token, int(want) if want is not None else -1)
            run = [] if eager else [token]
            written.append(token)
            while s.pending and s.tokens < max_tokens:   # everything already decided, in one pass
                run.append(s.pending[0])
                s.observe(run[-1])
                written.append(run[-1])
            guess, rules = foresee(s) if draft and ahead else (s.draft() if draft else [], None)
            host += time.perf_counter() - h
            if guess:
                rows = self._forward(run + guess, cache, len(guess) + bool(run))
                if not run:
                    rows = mx.concatenate([logits[None], rows])
                mx.async_eval(rows)
                passes, drafted = passes + 1, drafted + len(guess)
                n, carry, spent = self._check(s, rows, guess, cache, temp, max_tokens - s.tokens, rules)
                written += guess[:n]
                accepted, host = accepted + n, host + spent
                logits = rows[n]
            elif run:
                logits = self._forward(run, cache)
                mx.async_eval(logits)
                passes += 1
            if on_text:
                on_text(s)
            if line and s.state is None and s.num is None and ("\n" in s.visible.strip("\n ") or s.visible.endswith("\n") and s.visible.strip()):
                break
        return Timing(0.0, 0.0, passes, s.tokens, host, drafted, accepted)

    def _check(self, s: Session, rows, guess: List[int], cache, temp: float = 0.0, room: int = 1 << 30, rules=None):
        """How many guessed tokens the model agrees with. `rows[i]` holds the scores before `guess[i]`.

        The session moves on by the accepted tokens and the cache is cut back to them. Also returns the token the
        model prefers after them, when it is known, and the time spent outside the model."""
        h = time.perf_counter()
        picks, wants = [], []
        for i, c in enumerate(rules or ()):
            t, want = self.choose(rows[i], c, temp)
            picks.append(t)
            wants.append(mx.array(-1) if want is None else want)
        ahead = None if rules else s.fork()
        for i, g in enumerate(() if rules else guess):         # as if every guess were right, while the model runs
            c = ahead.constraint()
            t, want = self.choose(rows[i], c, temp)
            picks.append(t)
            wants.append(mx.array(-1) if want is None else want)
            if g in self.eos:
                break
            try:
                ahead.observe(g)
            except (ValueError, KeyError, TypeError):
                break
        host = time.perf_counter() - h
        got = mx.stack([mx.stack(picks).astype(mx.int32), mx.stack(wants).astype(mx.int32)]).tolist()
        n = next((i for i, (a, b) in enumerate(zip(got[0], guess)) if a != b), len(guess))
        n = min(n, room)
        h = time.perf_counter()
        for i in range(n):
            if guess[i] in self.eos:
                break
            s.constraint()
            s.observe(guess[i], got[1][i])
        carry = None
        if n < len(guess):                    # the model writes something else from here
            trim_prompt_cache(cache, len(guess) - n)
            if n < len(got[0]):
                carry = (got[0][n], got[1][n])
        return n, carry, host + time.perf_counter() - h

    def ask(self, ledger: Ledger, context: str, question: str, *, look: str = "", max_tokens: int = 200) -> tuple:
        """One question, answered in the model's own calculator format with the calculation done here (see ask.py).

        `look` is what to show again after the question, usually focus.second_look(...). Returns (Result, Timing)."""
        f, v = CallFormat, self.vocab
        if not hasattr(self, "_call"):
            enc = v.encode
            self._call = (enc(f.start)[0], enc(f.before), enc(f.end),
                          [(i, x[len(f.quote):]) for i, x in enumerate(v.text) if x and x.startswith(f.quote)],
                          mx.array([i for i, x in enumerate(v.text) if x and x.startswith('"')]))
        call, before, end, openings, quotes = self._call
        t0 = time.perf_counter()
        ids, cache, _ = self.start(ask_messages(context, question, look), tools=[CALCULATOR])
        while len(ids) > 1:
            k = min(2048, len(ids) - 1)
            self.model(mx.array(ids[:k])[None], cache=cache)
            mx.eval([c.state for c in cache])
            ids = ids[k:]
        rows = self._forward(ids + before, cache, len(before) + 1)       # the wrapper is read along, in case
        first = int(mx.argmax(rows[0]))
        t1 = time.perf_counter()
        meta = {"model": self.name, "engine": "mlx"}
        if first != call:                                                 # nothing to calculate
            trim_prompt_cache(cache, len(before))
            s = Session(ledger, v, lists=False)
            n = self._write(s, rows[0], cache, max_tokens=max_tokens, line=True)
            return s.finish(meta), Timing(t1 - t0, time.perf_counter() - t1, n.passes, s.tokens, n.host, n.drafted, n.accepted)

        grammar = Grammar(ledger, names=False, restate=True)
        x, logits, passes, drafted, accepted, host = Session(ledger, v, lists=False, grammar=grammar), rows[-1], 0, 0, 0, 0.0
        x.raw = "<<="
        x._open("=")
        g, expr_tokens = x.grammar, 0

        def pick(row, state):
            """The next token of the expression, or -1 where the model closes it. Lazy."""
            if state is None:
                return mx.array(-1)
            allowed = self._inside(x, state)
            ids = self._ids(allowed)
            t = ids[mx.argmax(row[ids])] if allowed.size else mx.array(-1)
            if not g.complete(state):
                return t.astype(mx.int32)
            best = mx.max(row[ids]) if allowed.size else mx.array(NEG)
            return mx.where(mx.logsumexp(row[quotes]) > best, -1, t).astype(mx.int32)

        fits = [(i, rest) for i, rest in openings if not rest or g.run(x.state, rest) is not None]
        opening = mx.array([i for i, _ in fits])
        t = int(opening[mx.argmax(logits[opening])])
        rest, run = v.text[t][len(f.quote):], [t]
        if rest:
            x._read(rest)
        while expr_tokens < 160:
            h = time.perf_counter()
            while x.pending:                                    # digits with only one way to go on
                run.append(x.pending[0])
                x.observe(x.pending[0])
            guess = x._guess().split(">")[0] if x.state else ""
            toks = v.encode(guess) if guess else []
            states = [x.state]
            for a in toks:
                states.append(g.run(states[-1], v.text[a]) if states[-1] else None)
            if None in states:
                toks, states = [], [x.state]
            host += time.perf_counter() - h
            rows = self._forward(run + toks, cache, len(toks) + 1)
            picks = mx.stack([pick(rows[i], st) for i, st in enumerate(states)])
            got = picks.tolist()
            passes, drafted = passes + 1, drafted + len(toks)
            n = next((i for i, a in enumerate(toks) if got[i] != a), len(toks))
            accepted += n
            for a in toks[:n]:
                x.state = g.run(x.state, v.text[a])
                x.hidden += v.text[a]
            if n < len(toks):
                trim_prompt_cache(cache, len(toks) - n)
            t = got[n]
            expr_tokens += len(run) + n
            text = "" if t < 0 else v.text[t]
            if t < 0:
                break
            x.observe(t)
            run = [t]
        calc = Calculation(ledger, v, x.hidden[1:], grammar)
        if expr_tokens >= 160:
            calc.value, calc.error = "", "error: too long"
        s = Stating(ledger, v, calc)
        guess = v.encode(" " + calc.value) + [self.tok.eos_token_id] if calc.value else []
        reply = v.encode(f.reply.format(value=calc.reply))
        rows = self._forward(reply + guess, cache, len(guess) + 1)
        passes, drafted = passes + 1, drafted + len(guess)
        n, carry, spent = self._check(s, rows, guess, cache) if guess else (0, None, 0.0)
        accepted, host = accepted + n, host + spent
        if not guess or n < len(guess):
            w = self._write(s, rows[n], cache, max_tokens=s.tokens + 64, line=True, carry=carry)
            passes, drafted, accepted, host = passes + w.passes, drafted + w.drafted, accepted + w.accepted, host + w.host
        meta["expression"] = calc.expr
        r = s.finish(meta)
        return r, Timing(t1 - t0, time.perf_counter() - t1, passes, expr_tokens + s.tokens, host, drafted, accepted)

    def _inside(self, x: Session, state):
        hit = x._allowed.get(state)
        if hit is None:
            hit = x._allowed[state] = self.vocab.allowed(x.grammar, state)
        return hit
