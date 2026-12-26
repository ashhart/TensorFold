# Benchmark SSE framing checks

Run from the repository root with the pinned Zig compiler.

```sh
zig test -lc --dep sys --dep json -Mroot=zig/src/server/benchmark_sse_test.zig \
  -Msys=zig/src/platform/sys.zig -Mjson=zig/src/server/json.zig
```

The [frame oracle](../../zig/src/server/benchmark_frames_oracle_test.zig)
classifies each input line before handing it to [Frames.line](../../zig/src/server/benchmark_sse.zig).
It enumerates 8⁵ sequences and 16³ lexical combinations. A final blank line
forces pending data to be compared. A second event must leave the returned
bytes of the previous one intact. Invalid UTF-8 is tested separately, both
before and after valid data. The receipt test cuts a complete stream at
every byte and requires the truncated status for every strict prefix.

## Optional Rattle model

[budget.rt](budget.rt) models the 512 KiB raw line and cumulative data
limits after line classification. Count the CR in CRLF and omit LF.
All lines must fit individually. Only data lines consume the event budget.

The Rattle program checks every prior byte count from zero through 524,288
at the remaining limit, one above, and one below when possible. It checks
ignored lines at and above the individual limit. It returns zero on agreement.
To replay with an external experimental Linux AArch64 Rattle port, run

```sh
work=$(mktemp -d)
rattle-validate tools/sse_frames/budget.rt "$work/check" && timeout 30 "$work/check/app"
```

The real parser tests materialize the same boundary cases at four initial
byte counts, including an empty first data value and a split near the cap.
They also check that the cap resets on dispatch. The exhaustive byte-count
sweep applies only to the arithmetic model. The translation check and the
host tests establish no proof of the parser, HTTP transport or JSON decoder.
The normal tests run without the external port.
