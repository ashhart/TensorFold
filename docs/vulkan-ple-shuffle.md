# Qwen4 Vulkan PLE shader bundle

The PLE gate keeps its shared-memory tree by default. `TF_VULKAN_PLE_SHUFFLE=1` requests the subgroup image only when compute-stage BASIC and SHUFFLE support and the required 32-lane width are admitted. A missing capability keeps the shared tree and emits a diagnostic. Width alone does not prove the lane mapping or device bit equality; the shuffle path remains opt-in pending paired device qualification.

The Qwen4 program embeds **30 images** (29 core images plus the optional `nvfp4_experts` image for bounded ModelOpt NVFP4 expert pools). `zig/build/qwen4_shaders.zig` lists each image's name, source and defines, `ple_gate_shuffle` and `nvfp4_experts` among them. The shuffle image is a build input even with the runtime switch unset or `0`.

With a GLSL compiler, `-Dglslang` compiles all of them from this tree, one call per image. The first command checks, without a GPU, that every image is a compute module with an entry point and a workgroup size, and that no two are the same:

```sh
zigb test-qwen4-vulkan-images-host -Dvulkan=true -Dglslang="$GLSLANG"
zigb vulkan-qwen4-standalone-build -Dvulkan=true -Dglslang="$GLSLANG"
```

`-Dqwen4-ultra-shaders=DIR` embeds a folder of compiled images instead, and wins when both are given. The folder needs all 29 core images from one source revision: an old 28-image folder must be rebuilt, because capability fallback cannot repair a missing build input. `nvfp4_experts.spv` is optional in `DIR` when serving packed TFP6 folders (so existing 29-image folders keep working unchanged) and required at runtime to open an NVFP4 expert pool; `-Dglslang` compiles all 30. The historical release notes describe their original 28-image build and do not describe this input contract.

Before claiming device equality, record the selected path and compare complete gate outputs against the shared tree on the actual qualifying device and lane mapping, including signed cancellation, subnormal and tile-edge cases. Keep unsupported-capability fallback and unset/`0` controls. Host capability and scalar models do not establish compiled shader or model token equality, and barrier counts are not measured throughput.
