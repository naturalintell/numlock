"""What each token of a vocabulary could do to a number. Built once per tokenizer."""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import numpy as np

from .expr import DONE, Grammar, State

NUMBER_WORDS = frozenset(
    "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred "
    "thousand million billion trillion hundreds thousands millions billions trillions dozen dozens".split())
UNIT_WORDS = frozenset(
    "percent percentage pct thousand million billion trillion hundred basis bps bn mn mm k m b x times fold".split())
_RUN = re.compile(r"[^\W\d_]+")
_HIDDEN = re.compile(r"^[^<]*<<=?$")


def is_numeric(ch: str) -> bool:
    """Digits of any script, fractions, superscripts and numerals such as 七; 一 is also an ordinary "a"."""
    return unicodedata.numeric(ch, None) is not None and ch != "一"


def _byte_decoder() -> Dict[str, int]:
    """The GPT-2 table that byte-level tokenizers print bytes with."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, n = {chr(b): b for b in keep}, 0
    for b in range(256):
        if b not in keep:
            table[chr(256 + n)] = b
            n += 1
    return table


def token_bytes(tokenizer) -> List[Optional[bytes]]:
    """Raw bytes of every token; None for special tokens and unused ids."""
    size = max(len(tokenizer), max(tokenizer.get_vocab().values()) + 1)
    special = set(tokenizer.all_special_ids) | set(getattr(tokenizer, "added_tokens_decoder", {}))
    pieces = tokenizer.convert_ids_to_tokens(list(range(size)))
    table = _byte_decoder()
    plain = [p for i, p in enumerate(pieces) if p is not None and i not in special]
    bytelevel = sum("Ġ" in p for p in plain) > sum("▁" in p for p in plain)
    out: List[Optional[bytes]] = []
    for i, p in enumerate(pieces):
        if p is None or i in special:
            out.append(None)
        elif bytelevel:
            out.append(bytes(table[c] for c in p) if all(c in table for c in p) else p.encode())
        elif re.fullmatch(r"<0x[0-9A-F]{2}>", p):
            out.append(bytes([int(p[3:5], 16)]))
        else:
            out.append(p.replace("▁", " ").encode())
    return out


_SIGNED = {" (-", " ((-", "*(-", "+(-", " -("}      # what stands before a negative number in a calculation


class Vocab:
    def __init__(self, tokenizer, eos_ids: Iterable[int] = ()):
        self.tokenizer = tokenizer
        self.raw = token_bytes(tokenizer)
        self.size = len(self.raw)
        self.eos = set(eos_ids) | ({tokenizer.eos_token_id} - {None})
        self.text: List[Optional[str]] = []
        starts_number, banned = [], []
        self.opener_ids: List[int] = []
        self._runs_inner: Dict[str, List[int]] = defaultdict(list)   # a word away from the token's start
        self._lead: Dict[str, List[int]] = defaultdict(list)         # the letters a token starts with
        self._after_space: Dict[str, List[int]] = defaultdict(list)  # first word, once spaces are skipped
        self._percent: List[int] = []
        self._trie: Dict = {}
        for i, b in enumerate(self.raw):
            if b is None:
                self.text.append(None)
                continue
            try:
                t = b.decode("utf-8")
            except UnicodeDecodeError:
                self.text.append(None)      # a fragment of a character: could spell a digit such as ５
                banned.append(i)
                continue
            self.text.append(t)
            if any(is_numeric(c) for c in t):
                banned.append(i)
                starts_number.append(i)
            elif "<" in t:
                if _HIDDEN.match(t) and not any(r.lower() in NUMBER_WORDS for r in _RUN.findall(t)):
                    self.opener_ids.append(i)
                elif "<<" in t or t.startswith("<") or t.endswith("<"):
                    banned.append(i)
            if ">>" in t:
                banned.append(i)
            for m in _RUN.finditer(t):
                w = m.group().lower()
                (self._lead if m.start() == 0 else self._runs_inner)[w].append(i)
            bare = re.sub(r"^[\s\-]+", "", t)
            first = _RUN.match(bare)
            if first:
                self._after_space[first.group().lower()].append(i)
            if bare.startswith("%"):
                self._percent.append(i)
            # symbol runs such as "((((" are never needed and make the walk slow
            if t and t.isascii() and all(c.isalnum() or c in "_+-*/(),|=<>? .&'%" for c in t) \
                    and (t in _SIGNED or not re.search(r"[^\w ]{4}|[^\w)>*.]{3}|  |([-+*/,=|])\1", t)):
                node = self._trie
                for c in t:
                    node = node.setdefault(c, {})
                node.setdefault("", []).append(i)
        self.starts_number = np.array(starts_number, dtype=np.int64)
        self.banned = np.array(banned, dtype=np.int64)
        self.banned_mask = np.zeros(self.size, dtype=bool)
        self.banned_mask[self.banned] = True
        self.openers = np.array(self.opener_ids, dtype=np.int64)
        self.opener = next(i for i in self.opener_ids if self.text[i] == "<<")
        self.bang = next(i for i, t in enumerate(self.text) if t == "!")
        self._bans: Dict[Tuple, np.ndarray] = {}
        self._split: Dict[FrozenSet[int], Tuple[np.ndarray, np.ndarray]] = {}
        digits = set(starts_number)
        self.unsafe = np.array([i for i in banned if i not in digits], dtype=np.int64)    # banned in flag mode too

    def encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def allowed(self, g: Grammar, s: State) -> np.ndarray:
        """Tokens that keep the hidden expression valid. None may run past its end."""
        out: List[int] = []
        stack = [(self._trie, s)]
        while stack:
            node, st = stack.pop()
            for c, child in node.items():
                if c == "":
                    continue
                nx = g.step(st, c)
                if nx is None:
                    continue
                out += child.get("", ())
                if nx[0] != DONE:
                    stack.append((child, nx))
        return np.array(sorted(out), dtype=np.int64)

    def carry_on(self, forms, part: str) -> Dict[int, str]:
        """Tokens that take the digits `part` further towards one of `forms`."""
        out: Dict[int, str] = {}
        stack = [(self._trie, part)]
        while stack:
            node, p = stack.pop()
            for c, child in node.items():
                if c == "" or (not p and not c.isdigit()):
                    continue
                q = p + c
                if any(f.any(q) for f in forms):
                    for i in child.get("", ()):
                        out[i] = self.text[i]
                    stack.append((child, q))
        return out

    def split_digits(self, keep: FrozenSet[int]) -> Tuple[np.ndarray, np.ndarray]:
        """`keep` as an array, and the tokens with a digit that are not in it."""
        hit = self._split.get(keep)
        if hit is None:
            k = np.array(sorted(keep), dtype=np.int64)
            hit = (k, np.setdiff1d(self.starts_number, k))
            if len(self._split) < 4096:
                self._split[keep] = hit
        return hit

    def word_bans(self, partial: str, quoted: FrozenSet[str], after_number: Optional[FrozenSet[str]]) -> np.ndarray:
        """Tokens that would spell out a number in words, or bolt a new unit onto a finished number.

        partial       the unfinished word at the end of the text
        quoted        number words that the sources themselves use
        after_number  None, or the unit words that would agree with the number just printed
        """
        key = (partial, quoted, after_number)
        hit = self._bans.get(key)
        if hit is not None:
            return hit
        words = NUMBER_WORDS - quoted
        out: List[int] = []
        for w in words:
            out += self._runs_inner.get(w, ())
            if w.startswith(partial) and w != partial:
                out += self._lead.get(w[len(partial):], ())
        if after_number is not None:
            for w in UNIT_WORDS - after_number:
                if not partial:
                    out += self._after_space.get(w, ())
                elif w.startswith(partial) and w != partial:
                    out += self._lead.get(w[len(partial):], ())
            if "%" not in after_number and not partial:
                out += self._percent
        res = np.unique(np.array(out, dtype=np.int64))
        if len(self._bans) < 4096:
            self._bans[key] = res
        return res
