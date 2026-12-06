# Compile every shipped GPU target without opening a device

Run `zig build compile-kernels-all` on Linux with nvcc for the CUDA images, or on macOS with the Xcode Metal compiler for the Metal libraries. `tools/local_ci.sh` calls the same step. A missing compiler is reported as a skip; it does not prove that any kernel compiled. The host controls run with `zig build test-gpu-targets` and `PYTHONPATH=tools/zig python3 -m unittest gpu_compile_test`.

The Metal source emitter accepts `DIR UNITS [gen=N] [os=N]`. `UNITS` is `0` or `1`; generation defaults to 15 or 17 respectively. Both named options can appear in either order. Bare positional numbers after UNITS and duplicate options are refused, because the old main and PR used the same position for different values.

On a Mac, emit an explicit generation and simulated OS capability set with:

```sh
zig build emit-metal-runtime-sources -Dsource-args=OUT -Dsource-args=1 -Dsource-args=gen=17 -Dsource-args=os=27
```

The offline matrix passes each Apple target's generation as `gen=N`. The host lint gate passes its simulated OS major as `os=N`. With an explicit OS, the emitter retains `metal-version.txt` for old readers (410 for OS 27 or later, otherwise 400). The manifest records each library's actual `MTLCompileOptions.language`, math mode and math functions. Lint prefers that per-entry language for six-column rows; five-column rows retain the sidecar or default 400. OS simulation controls source eligibility; the per-entry language remains the actual compile option of that assembled library.

`zig build test-metal-lint-host test-metal-source-registry-host` checks assembled sources and inventory coverage without an Apple compiler or GPU. Actual offline compilation and rejection of planted CUDA/Metal errors still need their respective toolkit. Compilation alone does not test kernel arithmetic or model outputs.
