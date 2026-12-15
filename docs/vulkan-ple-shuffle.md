# Qwen4 Vulkan PLE shader bundle

The PLE gate keeps its shared-memory tree by default. `TF_VULKAN_PLE_SHUFFLE=1` requests the subgroup image only when compute-stage BASIC and SHUFFLE support and the required 32-lane width are admitted. A missing capability keeps the shared tree and emits a diagnostic. Width alone does not prove the lane mapping or device bit equality; the shuffle path remains opt-in pending paired device qualification.

Both `zig/build/vulkan.zig` and `zig/build/standalone_vulkan.zig` embed every named image when `-Dqwen4-ultra-shaders=DIR` is supplied. This contribution requires **29 images**, adding `ple_gate_shuffle.spv` to the former 28-image bundle. The extra image is a build input even with the runtime switch unset or `0`. An old 28-image directory must be rebuilt; capability fallback cannot repair a missing build input. Neither build route compiles these assets automatically.

The TFP6 subgroup prepare pair raises the bundle to **31 images**: `tfq6_prepare_bf16_sg.spv` and `tfq6_prepare_f32_sg.spv`, compiled from `tfq6_a8_prepare.comp` with `-DSUBGROUP_FOLD` (the f32 one also with `-DACT_F32`). `zigb vulkan-tfq6-prepare-images -Dvulkan=true` compiles all four prepare images into `zig-out/tfq6-spirv` under the TFP6 probe's file names; copy the two subgroup images into the bundle directory under the names above. They are build inputs even with `TF_VULKAN_TFQ6_PREPARE_SG` unset or `0`, which keeps the default prepare images.

With a qualifying GLSL compiler installed, compile the two gate images from this tree using both defines for the shuffle variant:

```sh
glslang -V --target-env vulkan1.2 -S comp -DQ4_PLE_GATE \
  -o "$SHADER_DIR/ple_gate.spv" zig/kernels/vulkan/qwen4_ple.comp
glslang -V --target-env vulkan1.2 -S comp -DQ4_PLE_GATE -DQ4_PLE_SHUFFLE \
  -o "$SHADER_DIR/ple_gate_shuffle.spv" zig/kernels/vulkan/qwen4_ple.comp
glslang -V --target-env vulkan1.2 -S comp -DQ4_PLE_CONV \
  -o "$SHADER_DIR/ple_conv.spv" zig/kernels/vulkan/qwen4_ple.comp
zigb vulkan-qwen4-standalone-build -Dvulkan=true -Dqwen4-ultra-shaders="$SHADER_DIR"
```

Supply the other 26 images from the same qualified source/revision and validate the compiled SPIR-V. Keep the conv image and disabled shared-tree gate's arithmetic unchanged. The historical release notes describe their original 28-image build and do not describe this updated input contract.

Before claiming device equality, record the selected path and compare complete gate outputs against the shared tree on the actual qualifying device and lane mapping, including signed cancellation, subnormal and tile-edge cases. Keep unsupported-capability fallback and unset/`0` controls. Host capability and scalar models do not establish compiled shader or model token equality, and barrier counts are not measured throughput.
