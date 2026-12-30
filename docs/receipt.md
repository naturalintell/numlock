# The receipt

Every answer comes with one JSON object, `numlock-receipt/1`. Together with the source documents it is enough to check every number without trusting the decoder or the model. The reference checker is [`numlock/verify.py`](../numlock/verify.py): standard library only, and it imports nothing else from this package.

```bash
python -m numlock.verify receipt.json sources.json
```

## Top level

| Field | Meaning |
|---|---|
| `text` | The answer, exactly as the reader sees it |
| `numbers` | One entry per number in `text`, in order |
| `cells` | The source values those entries use |
| `words` | Number words the sources print ("three"), so quoting them is allowed |
| `sources` | SHA-256 of the source documents, as JSON with sorted keys |
| `not_found` | How many times the answer says "[not in sources]" |
| `rejected` | Why calculations were refused while writing. For debugging only |

## A number

`start`, `end` and `text` place it in the answer. `kind` says what it is:

| `kind` | Claim | Checked by |
|---|---|---|
| `copy` | It is a source value | reading the source at the cell's `where` |
| `calc` | It is the value of `tree` | replaying `tree` on the cells |
| `label` | It is a year, note or form number the source prints | finding it at `where` |
| `count` | It is how many values the sentence has just listed ("divided by 3") | counting the entries in `of` |
| `constant` | It is the 100 in "x 100" | its position |
| `ordinal` | It is a list number at the start of a line | its position |
| `flagged` | It has no known source. Only in flag mode | nothing: it is reported to the reader |

A `copy` or `calc` also has:

- `tree`: the calculation, as nested lists: `["percent", ["/", ["-", ["cell","a"], ["cell","b"]], ["cell","b"]]]`.
- `value`, `low`, `high`: exact fractions as `"numerator/denominator"`. A printed number is rounded, so 4,213 in millions stands for any value from 4,212.5 to 4,213.5 million. `low` and `high` carry that range through the calculation.
- `unit`, `format`: how `value` became `text`.
- `sign`: present when the value is negative and the wording says so ("fell by 5.7%").
- `notes`: every assumption, such as a value with no stated scale read in millions like the others.

## Operators in `tree`

`cell`, `const`, `+`, `-`, `*`, `/`, `sum`, `avg`, `min`, `max`, `count`, `abs`, `change`, `pct_change`, `pct_of`, `cagr`, `percent` (a ratio shown as a percentage; the value stays a ratio) `in` (a value read in a scale), `points` (a percentage printed without its sign: 28 beside 72%), `show_in` (the same value shown in another scale) and the comparisons `>`, `<`, `>=`, `<=` (1 when true, 0 when not, so adding them counts). All arithmetic is on exact fractions. `cagr` takes a root, so it is the one operator with a rounded result.

## What a checker must do

1. Find every number in `text` with its own scanner. A number with no entry is an error.
2. Check that `sources` matches the documents, and read each cell from the documents instead of trusting `cells`.
3. Replay each `tree` and compare it with `value`.
4. Check that `text` is a correct rounding of `value` in the stated unit and scale.

## What it does not prove

A valid receipt shows where each number came from. It does not show that the model picked the right number, or that the words around it are true: "Revenue fell to $4,213 million" passes when revenue rose. Read the cell labels, or have a person read them, before relying on the sentence.
