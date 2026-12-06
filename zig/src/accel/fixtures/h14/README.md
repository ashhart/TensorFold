# H14 (T6021 / M2) ANEC program fixtures

Four compiled Neural Engine programs in the `.anec` container the omarchy-ane
kernel driver's ABI-2 surface loads. `zig/src/accel/ane_format.zig` parses each
file into the six LOAD_PROGRAM section payloads; the tests pin digests, io
binds and section shapes for all four.

## Origin and reuse terms

The files are byte-identical copies of `fixtures/h14-anec/<name>/program-0.anec`
in `joshuaswarren/omarchy-ane` (added there at 4431ca1d for `add` and e3ca738c
for the other three). That repository is MIT-licensed (upstream libane lineage
© 2022 Eileen Yoon; additions © 2026 Joshua Warren), so these fixtures and the
`libane/ane_m2.c` program builder the parser ports (an original addition to
that repository at commit 8a4379e0 — upstream `eiln/ane` has no `ane_m2.c`)
are reusable under MIT terms with the copyright notice preserved.

## How each program was produced

- `add` — hand-written MIL graph `binary_add_1x512x1x1` (fp16, two inputs, one
  output), compiled to an H14 program by Apple's ANE compiler on macOS; the
  same bytes produced the first bit-exact hardware run on T6021.
- `rms-c2048-gamma` — a 2048-channel RMSNorm with gamma, compiled by the same
  Apple compiler path.
- `island-a-kt`, `island-b-select-runtime` — sub-programs of the Parakeet TDT
  0.6B v3 encoder (the public Core ML package
  `mweinbach1/parakeet-tdt-0.6b-v3-coreml`), from Apple-compiled H14 programs
  captured on macOS.

Apple's compiler emits HWX Mach-O program images; the MIT
`tools/hwx_h14_staged_to_anec.py` in omarchy-ane repacks them into this ANEC
container. The lab macOS host that compiles `add` and `rms-c2048-gamma` for
this pipeline currently runs Apple's ANE compiler at ANECompiler.framework
9.509.0, Espresso.framework 3525.1.1 and ANEServices.framework 9.512 on
macOS 26.6.2 (build 25G83), Xcode 27.2 (27B52); that is the compiler
revision on record for the repack path. The two Parakeet islands are
Apple-compiled programs inside the published
`mweinbach1/parakeet-tdt-0.6b-v3-coreml` package, whose Apple compiler build
is not exposed in the package's metadata. The Apple compiler build is also
not stamped in the output (the header carries only `version: 1`); the
SHA-256 values below pin the exact bytes, and `libane`'s
`ane_m2_program_build` reproduces each program's six section payloads
byte-identically, so the fixtures are reproducible end to end from the same
ANEC inputs.

## Hashes

```
b416b9d14059a0918f6b05bfcf4a8ba982dd92e7b25f2b042c1a15f1ab2a439a  add.anec
2f97b67574b5f6a80eb533119bf44fb3b8369a8a5de6a3580b0de680fbd3aa2d  island-a-kt.anec
f154205d45a7fbd4f9858beb9939dd819195e0a2114d2293aee0a18d8b85206a  island-b-select-runtime.anec
2c02a3216690c2d4d5db967c74bfd6c3db04c41e36a22f229851e375272fc022  rms-c2048-gamma.anec
```
