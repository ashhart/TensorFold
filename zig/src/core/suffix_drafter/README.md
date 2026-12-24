# Suffix drafter

Copy drafts for one stream, with no draft model. `Drafter` reads the tokens a stream has committed and
offers guesses for the next ones. It never decides a token: the caller verifies each guess with the target
and commits the target's own picks. A wrong guess costs time and cannot change a reply.

No engine calls it yet. The only build integration is `test-suffix-drafter-host` and its Linux host CI entry.

## Use

1. `Drafter.init(gpa, .{ .tokens = n })` allocates all it will ever use: 92 bytes for each of the `n` tokens
   the stream can hold, and the draft buffer. No later call allocates.
2. `feed(tokens)` takes workspace text and the prompt, in pieces of any size. It may run on another thread
   beside the prompt pass, as long as nothing else touches the drafter until it returns.
3. `propose(tail, most, price)` returns up to `most` guesses, valid until the next call. `tail` holds tokens
   that are not committed yet; they are a query and leave nothing behind.
4. `commit(tokens)` takes the tokens the target committed, whoever drafted them, and learns from them.

`price` is the lowest chance, out of `odds.one`, at which one more row still pays. That is the time a row
adds, as a share of a plain round, times the tokens the stream now makes in a plain round's time.
A text that is full returns `error.Full` and stays as it was.

## What holds

- `automaton.zig` keeps a suffix automaton of the committed text, without states for strings shorter than
  `floor` tokens. One table from `floor` tokens to their state stands in for all of those.
- State `i`, up to the capacity, is the text's first `i` tokens. The edge it opens with leads to state
  `i + 1` for good, so that edge is read from the text and never stored.
- `n` tokens make at most `n - 2` further states and `2n - 4` stored edges. The tables are larger than that,
  so every probe ends at a free slot and no table fills before the text does.
- `longest` is the longest suffix of the text with an earlier copy, and the newest of those copies. On
  periodic text with more than 64 nested suffixes the copy may be an older one; it is still a real copy.
- `edits.zig` follows the place being copied across edits and replays an edit where the same tokens come
  up again. Edits seen in prompt text do not apply to text the reply wrote, nor the other way round.
- `odds.zig` counts in whole numbers, so ranks that commit the same tokens and pass the same price draft
  the same tokens.
