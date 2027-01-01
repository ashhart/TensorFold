//! HIP, built only with -Dhip=true: admission tests in `test`, GPU steps; options on every target (#1165).
const std = @import("std");
const builtin = @import("builtin");
const sdk = @import("hip_sdk.zig");
const caps = @import("../src/hip/caps.zig");
const exlr8_build = @import("exlr8.zig");
const LazyPath = std.Build.LazyPath;
fn sdkSearch(b: *std.Build) sdk.Search {
    return .{ .host_os = builtin.os.tag, .cwd = .cwd(), .io = b.graph.io, .arena = b.graph.arena };
}
pub fn hipccRun(b: *std.Build, hipcc: []const u8, args: []const []const u8) *std.Build.Step.Run {
    const argv = sdk.command(b.graph.arena, builtin.os.tag, hipcc, args);
    const batch = std.mem.eql(u8, argv[0], sdk.relay);
    const run = if (batch) b.addRunFile(b.path(sdk.relay)) else b.addSystemCommand(argv[0..1]);
    run.addArgs(argv[1..]);
    // Windows hipcc's platform probe runs an unquoted SDK path through the shell.
    if (builtin.os.tag == .windows and b.graph.environ_map.get("HIP_PLATFORM") == null)
        run.setEnvironmentVariable("HIP_PLATFORM", "amd");
    return run;
}
/// Search for the requested compiler, or hipcc in the build prefixes, PATH and finally Windows SDK roots.
pub fn resolveHipcc(b: *std.Build, given: ?[]const u8) []const u8 {
    b.graph.poisonCache();
    const env = &b.graph.environ_map;
    const roots: []const ?[]const u8 = if (builtin.os.tag == .windows) &.{ env.get("HIP_PATH"), env.get("ROCM_PATH") } else &.{};
    const found = sdkSearch(b).compiler(given, b.graph.search_prefixes.items, env.get("PATH") orelse "", roots);
    if (found) |path| return b.pathResolve(&.{path});
    if (given) |path| {
        if (std.Io.Dir.cwd().statFile(b.graph.io, path, .{})) |stat| {
            if (stat.kind != .file) std.debug.panic("-Dhipcc is not a regular file: {s}", .{path});
        } else |_| {}
        return path;
    }
    return if (builtin.os.tag == .windows) "hipcc.exe" else "hipcc";
}
/// HIP's options as given, declared whether or not -Dhip=true builds anything with them.
pub const Options = struct { hipcc: ?[]const u8, hip_include: ?[]const u8, hip_arch: ?[]const u8, device_lib: ?[]const u8, relax_branches: bool, prefill_negative: bool };
pub fn options(b: *std.Build) Options {
    return .{
        .hipcc = b.option([]const u8, "hipcc", "HIP compiler for model-free tests"),
        .hip_include = b.option([]const u8, "hip-include", "HIP header directory"),
        .hip_arch = b.option([]const u8, "hip-arch", "Exact GPU architecture for the probe code object"),
        .device_lib = b.option([]const u8, "hip-device-lib", "ROCm device bitcode directory (default <rocm>/lib/llvm/amdgcn/bitcode; Arch: <rocm>/amdgcn/bitcode, probed first on Windows)"),
        .relax_branches = b.option(bool, "hip-relax-branches", "Relax gfx1100 branches earlier (-amdgpu-s-branch-bits=15), for clang 21 (#1521)") orelse false,
        .prefill_negative = b.option(bool, "prefill-negative", "Plant the original zero-weight times infinity failure") orelse false,
    };
}
const hip_tools = @import("hip_tools.zig");
pub const loaderTests = hip_tools.loaderTests;
pub const alwaysHostTests = hip_tools.alwaysHostTests;
/// hip-host-test (part of `test`), hip-gpu-build and hip-gpu-test, hip-affine-build and hip-affine-test.
pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, build_options: *std.Build.Step.Options, test_step: *std.Build.Step, o: Options) void {
    const hip_fixtures = b.addOptions();
    for ([_][]const u8{ "success", "failed", "missing" }) |kind| {
        const fixture_module = b.createModule(.{ .target = b.graph.host, .link_libc = true });
        fixture_module.addCSourceFile(.{
            .file = b.path("zig/tests/hip_mock.c"),
            .flags = if (std.mem.eql(u8, kind, "missing")) &.{ "-DOMIT_INIT", "-DINIT_RESULT=0" } else if (std.mem.eql(u8, kind, "failed")) &.{"-DINIT_RESULT=1"} else &.{"-DINIT_RESULT=0"},
        });
        const fixture = b.addLibrary(.{ .name = b.fmt("hip-mock-{s}", .{kind}), .linkage = .dynamic, .root_module = fixture_module });
        hip_fixtures.addOptionPath(kind, fixture.getEmittedBin());
    }
    const hip_test_module = b.createModule(.{
        .root_source_file = b.path("zig/src/hip/admission_tests.zig"),
        .target = b.graph.host,
        .link_libc = true,
    });
    hip_test_module.addOptions("hip_fixtures", hip_fixtures);
    hip_test_module.addImport("cuda_memory", b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_memory.zig"), .target = b.graph.host }));
    hip_test_module.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch_stub.c"), .flags = &.{} });
    hip_test_module.addImport("hip_kernels", b.createModule(.{ .root_source_file = b.addWriteFiles().add("kernels.zig", stub) }));
    hip_test_module.addImport("core", coreModule(b, b.graph.host));
    hip_test_module.addIncludePath(b.path("zig/tests/hip/wave_mock"));
    hip_test_module.addIncludePath(b.path("zig/kernels/hip"));
    hip_test_module.addCSourceFile(.{ .file = b.path("zig/tests/hip/wave64_host.cpp"), .flags = &.{ "-std=c++17", "-fno-fast-math", "-ffp-contract=off", "-DTF_WAVE=32", "-DTF_MATRIX=1", "-D__gfx1151__", "-DTEST_NAME=tf_native32" } });
    hip_test_module.addCSourceFile(.{ .file = b.path("zig/tests/hip/wave64_host.cpp"), .flags = &.{ "-std=c++17", "-fno-fast-math", "-ffp-contract=off", "-DTF_WAVE=64", "-DTF_MATRIX=0", "-D__gfx942__", "-DTEST_NAME=tf_native64" } });
    hip_test_module.addCSourceFile(.{ .file = b.path("zig/tests/hip/bf16_pair_host.cpp"), .flags = &.{ "-std=c++17", "-fno-fast-math", "-ffp-contract=off" } });
    const hip_tests = b.addTest(.{ .root_module = hip_test_module });
    const run_hip_tests = b.addRunArtifact(hip_tests);
    test_step.dependOn(&run_hip_tests.step);
    const hip_host = b.step("hip-host-test", "HIP admission tests without GPU work");
    hip_host.dependOn(&run_hip_tests.step);
    hip_host.dependOn(&b.top_level_steps.get("test-hip-runtime-host").?.step);
    const flags_test = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/hip_gfx942_flags_host.zig"), .target = b.graph.host }) });
    hip_host.dependOn(&b.addRunArtifact(flags_test).step);
    const dtype = b.createModule(.{ .root_source_file = b.path("zig/hip_gfx942_contract_host.zig"), .target = b.graph.host, .link_libc = true });
    const dtype_core = coreModule(b, b.graph.host);
    dtype.addImport("core", dtype_core);
    dtype.addImport("hip", hostRuntime(b, b.graph.host, .Debug, dtype_core));
    const compiler_binding = b.addSystemCommand(&.{ "python3", "-m", "unittest", "discover", "-s", "tools/tests", "-p", "test_gfx942_compiler.py", "-v" });
    compiler_binding.setEnvironmentVariable("PYTHONDONTWRITEBYTECODE", "1");
    b.step("test-hip-gfx942-compiler-host", "Exact compiler tuple and changed-version refusal controls").dependOn(&compiler_binding.step);
    const metadata = b.createModule(.{ .root_source_file = b.path("zig/src/core/contract/hsaco.zig"), .target = b.graph.host, .link_libc = true });
    b.step("test-hip-gfx942-code-object-host", "AMDGPU ELF metadata and independent AGPR/VGPR round trip").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = metadata })).step);
    const resources = b.createModule(.{ .root_source_file = b.path("zig/hip_gfx942_records_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "core", .module = dtype_core }, .{ .name = "hip", .module = dtype.import_table.get("hip").? }, .{ .name = "hip_controls", .module = b.createModule(.{ .root_source_file = b.path("zig/hip_gfx942_controls_host.zig") }) } } });
    b.step("test-hip-gfx942-resource-host", "Measured gfx942 resources joined against actual serving launch symbols").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = resources, .filters = &.{"gfx942 resources:"} })).step);
    const dtype_run = b.addRunArtifact(b.addTest(.{ .root_module = dtype }));
    hip_host.dependOn(&dtype_run.step);
    b.step("test-hip-audit-scope-host", "Measured RDNA audit scope, RED controls and explicit gfx942 refusal").dependOn(&dtype_run.step);
    if (b.top_level_steps.get("test-hip-e4m3-decode-host")) |e4m3_step| hip_host.dependOn(&e4m3_step.step);
    const hipcc_resolved = resolveHipcc(b, o.hipcc);
    const hipcc = hipcc_resolved;
    const hip_include = o.hip_include orelse
        b.pathResolve(&.{ std.fs.path.dirname(hipcc_resolved) orelse "/opt/rocm/bin", "..", "include" });
    const hip_arch = o.hip_arch orelse "gfx1151";
    if (caps.Caps.of(hip_arch) == null or std.mem.indexOfScalar(u8, hip_arch, ':') != null)
        std.debug.panic("-Dhip-arch {s} is not an exact name in the caps table (zig/src/hip/caps.zig)", .{hip_arch});
    const hip_compile = hipccRun(b, hipcc, &.{ "--genco", b.fmt("--offload-arch={s}", .{hip_arch}), "-O2", "-ffp-contract=off" });
    @import("hip_target.zig").add(b, hip_compile, caps.Caps.of(hip_arch).?);
    hip_compile.addFileArg(b.path("zig/kernels/hip/runtime_tests.hip"));
    hip_compile.addArg("-o");
    const hip_object = hip_compile.addOutputFileArg("hip-runtime-probe.hsaco");
    const hip_files = b.addWriteFiles();
    _ = hip_files.addCopyFile(hip_object, "probe.hsaco");
    const hip_probe = b.createModule(.{ .root_source_file = hip_files.add("probe.zig", b.fmt("pub const arch = \"{s}\";\npub const bytes align(8) = @embedFile(\"probe.hsaco\").*;\n", .{hip_arch})) });
    const hip_gpu_module = b.createModule(.{ .root_source_file = b.path("zig/src/hip/runtime_tests.zig"), .target = target, .link_libc = true });
    hip_gpu_module.addIncludePath(.{ .cwd_relative = hip_include });
    hip_gpu_module.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch.c"), .flags = &.{"-D__HIP_PLATFORM_AMD__"} });
    hip_gpu_module.addImport("hip_probe", hip_probe);
    const hip_gpu_test = b.addTest(.{ .root_module = hip_gpu_module });
    b.step("hip-gpu-build", "Compile HIP runtime tests without running GPU work").dependOn(&hip_gpu_test.step);
    b.step("hip-gpu-test", "Real HIP copies, fills and architecture-selected module launches").dependOn(&b.addRunArtifact(hip_gpu_test).step);
    const affine_compile = hipccRun(b, hipcc, &.{ "--genco", b.fmt("--offload-arch={s}", .{hip_arch}), "-O2", "-ffp-contract=off" });
    @import("hip_target.zig").add(b, affine_compile, caps.Caps.of(hip_arch).?);
    affine_compile.addFileArg(b.path("zig/kernels/hip/affine.hip"));
    affine_compile.addArg("-o");
    const affine_image = affine_compile.addOutputFileArg("affine.hsaco");
    const affine_files = b.addWriteFiles();
    _ = affine_files.addCopyFile(affine_image, "affine.hsaco");
    _ = affine_files.addCopyFile(b.path("zig/tests/hip_affine_g64.hex"), "golden.hex");
    _ = affine_files.addCopyFile(b.path("zig/tests/hip_affine_sensitive.hex"), "sensitive.hex");
    _ = affine_files.addCopyFile(b.path("zig/tests/hip_affine_matrix.hex"), "matrix.hex");
    const affine_data = b.createModule(.{ .root_source_file = affine_files.add("data.zig", b.fmt("pub const arch = \"{s}\";\npub const image align(8) = @embedFile(\"affine.hsaco\").*;\npub const hex = @embedFile(\"golden.hex\");\npub const sensitive = @embedFile(\"sensitive.hex\");\npub const matrix = @embedFile(\"matrix.hex\");\n", .{hip_arch})) });
    const affine_module = b.createModule(.{ .root_source_file = b.path("zig/src/hip/affine_gpu_test.zig"), .target = target, .link_libc = true });
    affine_module.addIncludePath(.{ .cwd_relative = hip_include });
    affine_module.addImport("affine_data", affine_data);
    affine_module.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch.c"), .flags = &.{"-D__HIP_PLATFORM_AMD__"} });
    const affine_test = b.addTest(.{ .root_module = affine_module });
    b.step("hip-affine-build", "Compile affine golden GPU test without executing").dependOn(&affine_test.step);
    b.step("hip-affine-test", "Run exact affine golden GPU regression").dependOn(&b.addRunArtifact(affine_test).step);
    const device_lib = o.device_lib;
    @import("dots_mocr.zig").columnObjects(b, .{ .name = hipcc, .resolved = hipcc_resolved, .device_lib = device_lib, .relax_branches = o.relax_branches });
    const objects = kernelObjects(b, hipcc, device_lib, o.relax_branches, hip_arch);
    const kernel_module = b.createModule(.{ .root_source_file = b.path("zig/src/hip/kernel_tests.zig"), .target = target, .link_libc = true });
    kernel_module.addIncludePath(.{ .cwd_relative = hip_include });
    kernel_module.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch.c"), .flags = &.{"-D__HIP_PLATFORM_AMD__"} });
    kernel_module.addImport("hip_kernels", objects);
    @import("flashnext_reach.zig").wire(b, target, kernel_module, coreModule(b, target));
    const kernel_test = b.addTest(.{ .root_module = kernel_module });
    b.step("hip-kernel-build", "Compile the model-free kernels and their GPU tests without running them").dependOn(&kernel_test.step);
    b.step("hip-kernel-test", "Every model-free kernel against its host reference on the GPU").dependOn(&b.addRunArtifact(kernel_test).step);
    const tune_module = b.createModule(.{ .root_source_file = b.path("zig/src/hip/affine_tune.zig"), .target = target, .link_libc = true });
    tune_module.addIncludePath(.{ .cwd_relative = hip_include });
    tune_module.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch.c"), .flags = &.{"-D__HIP_PLATFORM_AMD__"} });
    tune_module.addImport("hip_kernels", objects);
    tune_module.addImport("core", coreModule(b, target));
    const tune_test = b.addTest(.{ .root_module = tune_module });
    b.step("hip-affine-tune-build", "Compile the MLX affine prompt-tile timing step without running it").dependOn(&tune_test.step);
    const tune_run = b.addRunArtifact(tune_test);
    tune_run.has_side_effects = true; // timings: run every time, never from the cache
    b.step("hip-affine-tune", "Time every MLX affine prompt tile the GPU has and propose table rows (-Dhip-arch)").dependOn(&tune_run.step);
    const dense_tune_module = b.createModule(.{ .root_source_file = b.path("zig/src/hip/dense_tune.zig"), .target = target, .link_libc = true });
    dense_tune_module.addIncludePath(.{ .cwd_relative = hip_include });
    dense_tune_module.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch.c"), .flags = &.{"-D__HIP_PLATFORM_AMD__"} });
    dense_tune_module.addImport("hip_kernels", objects);
    dense_tune_module.addImport("core", coreModule(b, target));
    const dense_tune_run = b.addRunArtifact(b.addTest(.{ .root_module = dense_tune_module }));
    dense_tune_run.has_side_effects = true; // timings: run every time, never from the cache
    b.step("hip-dense-tune", "Time the dot2 and WMMA BF16 dense tiles at Qwen3-8B's shapes (-Dhip-arch)").dependOn(&dense_tune_run.step);
    const stub_kernels = b.createModule(.{ .root_source_file = b.addWriteFiles().add("kernels.zig", stub) });
    const host = engineModules(b, b.graph.host, .Debug, stub_kernels, null);
    const exl3_exact = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/hip/kernel_tests/exl3_exact.zig"), .target = b.graph.host }) }));
    b.step("test-hip-exl3-exact-host", "The actual serial byte gate rejects one-ULP and length corruption").dependOn(&exl3_exact.step);
    hip_host.dependOn(&exl3_exact.step);
    const body_images = b.createModule(.{ .root_source_file = b.addWriteFiles().add("gfx942-compile-kernels.zig", b.fmt("pub const arch = \"gfx942\";\npub const images: [{d}][]align(8) const u8 = @splat(&.{{}});\n", .{groups.len})) });
    const body_tests = b.createModule(.{ .root_source_file = b.path("zig/src/hip/kernel_tests.zig"), .target = b.graph.host, .link_libc = true });
    body_tests.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch_stub.c"), .flags = &.{} });
    body_tests.addImport("hip_kernels", body_images);
    @import("flashnext_reach.zig").wire(b, b.graph.host, body_tests, coreModule(b, b.graph.host));
    b.step("check-hip-kernel-tests-host", "Compile actual gfx942 model-free test bodies with inert images, without GPU execution").dependOn(&b.addTest(.{ .root_module = body_tests }).step);

    b.step("test-environment-hip-host", "Named HIP budget refusals without GPU work").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.hip, .filters = &.{ "HIP environment:", "a carve-out needs the card" } })).step);
    b.step("test-slide-hip-host", "Unsupported HIP learning refuses before device or checkpoint access").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.native, .filters = &.{"slide admission:"} })).step);
    const blas_host = b.addRunArtifact(b.addTest(.{ .root_module = host.hip, .filters = &.{ "HIP BLAS:", "HIP fixed BLAS:", "HIP convolution:", "HIP AOTriton:" } }));
    b.step("test-hip-blas-host", "HIP BLAS, convolution and attention admission without device execution").dependOn(&blas_host.step);
    const device_checks = engineModules(b, target, .safe, stub_kernels, null);
    const blas_device = b.addTest(.{ .name = "tf-hip-blas-test", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/blas_test.zig"),
        .target = target,
        .optimize = .safe,
        .link_libc = true,
        .imports = &.{.{ .name = "hip", .module = device_checks.hip }},
    }), .filters = &.{"HIP BLAS device:"} });
    b.step("build-hip-blas-test", "Build BF16 projection device checks; execution requires device selection and admission").dependOn(&b.addInstallArtifact(blas_device, .{}).step);
    @import("glm_ocr.zig").hipTests(b, host.hip, device_checks.hip, test_step, o);
    const native_ocr = b.step("test-glm-ocr-native-host", "GLM-OCR native registry and preallocation refusals without devices");
    native_ocr.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.native, .filters = &.{"GLM-OCR native flags:"} })).step);
    native_ocr.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.native.import_table.get("glm_ocr").?, .filters = &.{"GLM-OCR native admission:"} })).step);
    b.step("test-hip-family-offers-host", "HIP optional native family metadata without device execution").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.native, .filters = &.{ "HIP optional family offers:", "auto fit:" } })).step);
    b.step("test-hip-native-options-host", "Shared HIP native open settings without device execution").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.serve, .filters = &.{"HIP native options:"} })).step);
    @import("flashnext_hip_tail_host.zig").steps(b, host.hip, host.flashnext, test_step);
    @import("hip_followers.zig").steps(b, &.{ host.serve, host.flashnext, host.nemotron });
    @import("dots_mocr.zig").hipTests(b, host.hip, host.native.import_table.get("dots_mocr").?, test_step);
    b.step("test-dots-native-host", "dots.mocr registry, reasoning, and unsupported flags without GPU execution").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.native, .filters = &.{ "dots refuses", "every registered family", "a HIP family declares replies without reasoning" } })).step);
    @import("lighton_hip.zig").host(b, host.lighton, test_step);
    const qwen_vision_host = b.addRunArtifact(b.addTest(.{ .root_module = host.family.import_table.get("qwen_hip_vision").? }));
    b.step("test-qwen-vision-hip-host", "Qwen HIP vision settings, layouts and memory admission without devices").dependOn(&qwen_vision_host.step);
    test_step.dependOn(&qwen_vision_host.step);
    const vision_contract_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/hip/contract_qwen_vision.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "hip", .module = host.hip }, .{ .name = "core", .module = host.hip.import_table.get("core").? }, .{ .name = "qwen_hip_vision", .module = host.family.import_table.get("qwen_hip_vision").? } } }) }));
    b.step("test-qwen-vision-contract-host", "Qwen HIP contract references and wrappers without a device").dependOn(&vision_contract_host.step);
    test_step.dependOn(&vision_contract_host.step);
    b.step("test-draft-hip-host", "HIP draft source metadata without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.native, .filters = &.{"draft sources:"} })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.hip })).step);
    b.step("test-rank-link-hip-host", "The HIP ranks' link on the host: joins, refusals and the key proof").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.hip, .filters = &.{ "security:", "ranks that match join", "a rank started with another world", "a rank with other weights", "hellos differ", "startup steps:", "a rank that leaves", "a family's startup", "a change every rank makes" } })).step);
    b.step("test-qwen-hip-formats-host", "Qwen HIP format offers: the BF16 refusal, and discovery against actual config and matrix admission").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.family, .filters = &.{ "a bf16 checkpoint without a joint head", "capability audit: HIP Qwen format" } })).step);
    const family_host = b.addRunArtifact(b.addTest(.{ .root_module = host.family }));
    test_step.dependOn(&family_host.step);
    b.step("test-qwen35-hip-host", "Qwen HIP family CPU tests with inert kernels").dependOn(&family_host.step);
    b.step("test-qwen35-hip-faults-host", "Qwen HIP page-reference rollback without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.family, .filters = &.{"Qwen HIP page faults:"} })).step);
    b.step("test-flashnext-qsa-default-host", "Receiving main QSA fallback before scratch or candidate dispatch").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.flashnext, .filters = &.{"QSA default:"} })).step);
    b.step("test-flashnext-hip-head-screen-host", "Real graph choice, poisoned logits and screened draw ownership").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.flashnext, .filters = &.{"head screen graph:"} })).step);
    b.step("test-flashnext-screen-state-host", "Actual head screen graph selection, local state and draw ownership without rank sockets").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.flashnext, .filters = &.{ "head screen graph:", "a round's graph", "a state copied through", "a slot is reused", "Request.screenK" } })).step);
    const flashnext_host = b.addRunArtifact(b.addTest(.{ .root_module = host.flashnext }));
    test_step.dependOn(&flashnext_host.step);
    b.step("test-flashnext-admission-hip-host", "Flash Next format and capacity admission without devices or loopback").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.flashnext, .filters = &.{"admission:"} })).step);
    b.step("test-flashnext-hip-host", "Flash Next HIP family CPU tests with inert kernels").dependOn(&flashnext_host.step);
    b.step("test-flashnext-kv-retirement-hip-host", "Real VMM and flush wrapper failure propagation without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.flashnext, .filters = &.{"HIP KV retirement:"} })).step);
    b.step("test-flashnext-kv-pages-hip-host", "KV page growth, pressure, clear rollback and flush retry without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.flashnext, .filters = &.{ "a slot maps its fixed runs", "a stream waits (LaneMemory)", "a page whose clear fails", "after a failed flush no page", "the served layout: 10 sparse layers" } })).step);
    b.step("test-flashnext-kv-host-hip-host", "Mapped host KV placement, kernel admission probe and zero-leak rollback without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.flashnext, .filters = &.{"HIP kv=host:"} })).step);
    b.step("test-flashnext-proposal-hip-host", "Original Flash Next HIP IDs and head-row spans without device runtime").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.flashnext, .filters = &.{"Flash Next proposal:"} })).step);
    b.step("test-flashnext-staging-hip-host", "Flash Next prompt staging holds the MTP head's uploads after a chunk, or falls back below").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.flashnext, .filters = &.{"Flash Next staging:"} })).step);
    b.step("test-flashnext-prefix-hip-host", "Flash Next HIP prompt-store offer to LaneHost without GPU execution").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.flashnext, .filters = &.{"Flash Next HIP offers its real prompt store"} })).step);
    const nemotron_host = b.addRunArtifact(b.addTest(.{ .root_module = host.nemotron }));
    test_step.dependOn(&nemotron_host.step);
    b.step("test-nemotron-hip-host", "Nemotron HIP prompt adapters and cancelled-prefix snapshots without GPU execution").dependOn(&nemotron_host.step);
    b.step("test-nemotron-hip-faults-host", "Nemotron HIP adoption rollback without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.nemotron, .filters = &.{"Nemotron HIP page faults:"} })).step);
    b.step("test-nemotron-hip-resume-host", "Nemotron HIP prompt-cache resumes and the MTP head's shared rows without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.nemotron, .filters = &.{"Nemotron HIP resume:"} })).step);
    const qwen3_host = b.addRunArtifact(b.addTest(.{ .root_module = host.qwen3 }));
    test_step.dependOn(&qwen3_host.step);
    b.step("test-qwen3-hip-host", "Qwen3 dense config, checkpoint prefix and lm_head rows on the CPU").dependOn(&qwen3_host.step);
    const bias_compile = b.addObject(.{ .name = "qwen3-hip-bias", .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen3_bias_compile.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen", .module = host.qwen3 }, .{ .name = "backend", .module = host.hip } } }) });
    b.step("check-qwen3-hip-bias-host", "Compile production Qwen3 HIP loaders and forwards without execution").dependOn(&bias_compile.step);
    test_step.dependOn(&bias_compile.step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.serve })).step);
    const draft_tree_host = b.addRunArtifact(b.addTest(.{ .root_module = host.serve, .filters = &.{ "treeFn and chancesFn", "fixedStepMs", "context.stage honors max_depth", "Draft.treeNodesFor" } }));
    draft_tree_host.has_side_effects = true;
    b.step("test-hip-draft-tree-host", "HIP DFlash2 tree callbacks, depth and strict control parsing without devices").dependOn(&draft_tree_host.step);
    const pages_step = b.step("test-hip-draft-pages-host", "HIP DFlash2 64-row absorb pages keep one tile family, Debug and ReleaseSafe");
    for ([_]*std.Build.Module{ host.serve, engineModules(b, b.graph.host, .safe, stub_kernels, null).serve }) |m|
        pages_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"DFlash2 absorb pages:"} })).step);
    const parse_host = b.addRunArtifact(b.addTest(.{ .root_module = host.parse }));
    test_step.dependOn(&parse_host.step);
    b.step("test-nemotron-parse-prefill-host", "Parse cancelled-prefill prefix retention without GPU execution").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.parse, .filters = &.{"Parse cancelled prefill"} })).step);
    const native_host_tests = b.addRunArtifact(b.addTest(.{ .root_module = host.native }));
    test_step.dependOn(&native_host_tests.step);
    b.step("test-native-hip-host", "Native HIP family offers and flags without a device").dependOn(&native_host_tests.step);
    // the GPU programs compile on any host against stub kernels, so `test` catches what only they reach
    test_step.dependOn(&checksExe(b, b.graph.host, .Debug, host).step);
    test_step.dependOn(&clefExe(b, b.graph.host, .Debug, host).step);
    test_step.dependOn(&server(b, b.graph.host, host, build_options).step);
    const check_target = if (b.graph.host.result.os.tag == .windows)
        b.graph.host
    else
        b.resolveTargetQuery(.{ .cpu_arch = b.graph.host.result.cpu.arch, .os_tag = .linux, .abi = .gnu });
    const check = engineModules(b, check_target, .Debug, stub_kernels, null);
    b.step("check-native-hip-host", "Compile the real native HIP server with inert kernels, without GPU execution").dependOn(&server(b, check_target, check, build_options).step);
    const gpu = engineModules(b, target, optimize, objects, hip_include);
    const qwen3_gpu = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen3/forward_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = gpu.hip }, .{ .name = "qwen3", .module = gpu.qwen3 } },
    }) });
    const qwen3_run = b.addRunArtifact(qwen3_gpu);
    qwen3_run.has_side_effects = true; // the checkpoints and oracle files named by TF_QWEN3_* are not cached inputs
    b.step("qwen3-hip-gpu-build", "Compile the Qwen3 dense GPU checks without running them").dependOn(&qwen3_gpu.step);
    b.step("qwen3-hip-gpu-test", "Qwen3 lastRows on the GPU against transformers (TF_QWEN3_EMBED_*, TF_QWEN3_RERANK_*)").dependOn(&qwen3_run.step);
    @import("draft_hip_gpu.zig").parity(b, target, optimize, gpu);
    @import("draft_hip_gpu.zig").hostTests(b, host, test_step);
    @import("flashnext_gpu.zig").draftBatch(b, target, optimize, gpu);
    const parse_object = compile(b, .{ .name = hipcc, .resolved = hipcc_resolved, .device_lib = device_lib }, hip_arch, b.path("zig/kernels/hip/ops/vision.hip"), "parse-vision.hsaco");
    @import("nemotron_parse_gpu.zig").gpuTests(b, target, host.hip, parse_object);
    @import("nemotron_parse_gpu.zig").modelTests(b, target, optimize, gpu.hip);
    b.step("tf-qwen35-test", "Qwen3.5 / 3.6 model checks on the GPU (-Dhip-arch)").dependOn(&b.addInstallArtifact(checksExe(b, target, optimize, gpu), .{}).step);
    b.step("tf-clef-test", "Clef's joint schema head on the GPU: the tiny fixture and gate 3 (-Dhip-arch)").dependOn(&b.addInstallArtifact(clefExe(b, target, optimize, gpu), .{}).step);
    const fx_test = b.addExecutable(.{ .name = "tf-flashnext-hip-test", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/flashnext_hip/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = gpu.hip },
            .{ .name = "flashnext", .module = gpu.flashnext },
            .{ .name = "tokenizer", .module = gpu.hip.import_table.get("core").?.import_table.get("tokenizer").? },
        },
    }) });
    b.step(
        "tf-flashnext-hip-test",
        "Flash Next model checks on the GPU (-Dhip-arch)",
    ).dependOn(&b.addInstallArtifact(fx_test, .{}).step);
    const fx_gpu = b.addTest(.{ .name = "tf-flashnext-hip-gpu-test", .root_module = gpu.flashnext, .filters = &.{"Flash Next fused prompt prep:"} });
    b.step("flashnext-hip-gpu-build", "Compile the Flash Next GPU checks without running them").dependOn(&fx_gpu.step);
    b.step("flashnext-hip-gpu-test", "Flash Next's DeltaNet through linear() on the GPU: the fused prompt prep against the unfused chain").dependOn(&b.addRunArtifact(fx_gpu).step);
    const nem_test = b.addExecutable(.{ .name = "tf-nemotron-hip-test", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/nemotron_hip/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = gpu.hip },
            .{ .name = "nemotron", .module = gpu.nemotron },
        },
    }) });
    b.step(
        "tf-nemotron-hip-test",
        "Nemotron-H load and skeleton checks on the GPU (-Dhip-arch)",
    ).dependOn(&b.addInstallArtifact(nem_test, .{}).step);
    @import("dots_mocr.zig").modelChecks(b, gpu.hip);
    const dots_owner = b.addTest(.{ .name = "tf-dots-hip-owner-test", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/dots_owner_test.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = gpu.hip }, .{ .name = "dots_mocr", .module = gpu.native.import_table.get("dots_mocr").? }, .{ .name = "hip_serve", .module = gpu.native.import_table.get("hip_serve").? } },
    }), .filters = &.{"dots HIP device owner:"} });
    b.step("build-dots-hip-owner-test", "Build real owner close and failure cleanup checks without GPU execution").dependOn(&b.addInstallArtifact(dots_owner, .{}).step);
    const lighton_capture = b.addExecutable(.{ .name = "tf-lighton-hip-capture", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/lighton_hip/capture.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = gpu.hip }, .{ .name = "core", .module = gpu.hip.import_table.get("core").? }, .{ .name = "lighton_ocr", .module = gpu.lighton } },
    }) });
    b.step("tf-lighton-hip-capture", "Capture native HIP LightOnOCR stages against a local reference fixture").dependOn(&b.addInstallArtifact(lighton_capture, .{}).step);
    const qwen_capture_host = @import("lighton_hip.zig").captureQwen(b, b.graph.host, host);
    b.step("check-qwen-hip-capture-host", "Compile the Qwen HIP fixture capture without device execution").dependOn(&qwen_capture_host.step);
    const qwen_capture_gpu = @import("lighton_hip.zig").captureQwen(b, target, gpu);
    b.step("tf-qwen-hip-capture", "Capture native Qwen HIP stages against local reference fixtures").dependOn(&b.addInstallArtifact(qwen_capture_gpu, .{}).step);
    for ([_][]const u8{ "lighton", "qwen" }) |family_name| {
        const exact_host = @import("lighton_hip.zig").exactTool(b, b.graph.host, host, family_name);
        b.step(b.fmt("check-{s}-hip-exact-host", .{family_name}), "Compile native HIP image consistency checks without execution").dependOn(&exact_host.step);
        const exact_gpu = @import("lighton_hip.zig").exactTool(b, target, gpu, family_name);
        b.step(b.fmt("tf-{s}-hip-exact", .{family_name}), "Build native HIP image consistency checks").dependOn(&b.addInstallArtifact(exact_gpu, .{}).step);
    }
    const native = server(b, target, gpu, build_options);
    b.step("native-hip", "tensorfold-native with the HIP engines into zig-out/native-hip/bin (-Dhip-arch)").dependOn(&b.addInstallArtifact(native, .{ .dest_dir = .{ .override = .{ .custom = "native-hip/bin" } } }).step);
    @import("nemochonk_hip.zig").tests(b, host.nemochonk, test_step);
    @import("muse_glimmer_hip.zig").tests(b, host.muse_glimmer, gpu.muse_glimmer, gpu.hip, test_step);
    @import("muse_glimmer_vision_hip.zig").steps(b, target, optimize, host.hip, gpu.hip, test_step);
    @import("forced_paths.zig").hipDevices(b, target, optimize, gpu, native);
    @import("hip_contract.zig").steps(b, .{
        .target = target,
        .optimize = optimize,
        .hipcc = .{ .name = hipcc, .resolved = hipcc_resolved, .device_lib = device_lib, .relax_branches = o.relax_branches },
        .arch = hip_arch,
        .gpu = gpu.hip,
        .host = host.hip,
        .lighton_gpu = gpu.lighton,
        .lighton_host = host.lighton,
        .test_step = test_step,
        .prefill_negative = o.prefill_negative,
    });
}
const checksExe = hip_tools.checksExe;
const clefExe = hip_tools.clefExe;
pub const Engine = struct {
    hip: *std.Build.Module,
    lanes: *std.Build.Module,
    api: *std.Build.Module,
    serve: *std.Build.Module,
    family: *std.Build.Module,
    flashnext: *std.Build.Module,
    nemotron: *std.Build.Module,
    qwen3: *std.Build.Module,
    parse: *std.Build.Module,
    lighton: *std.Build.Module,
    muse_glimmer: *std.Build.Module,
    nemochonk: *std.Build.Module,
    native: *std.Build.Module,
};
const runtimeModule = @import("hip_runtime.zig").module;

/// The HIP backend, the Qwen3.5 family over it and the native engines, on `kernels` (a stub on the host).
pub fn engineModules(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, kernels: *std.Build.Module, hip_include: ?[]const u8) Engine {
    const core = coreModule(b, target);
    const hip = runtimeModule(b, target, optimize, kernels, core, hip_include);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const serve = b.createModule(.{
        .root_source_file = b.path("zig/src/hip_serve/serve.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = hip },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "engine_api", .module = api },
        },
    });
    const family = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen3_5/hip.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = hip },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "engine_api", .module = api },
            .{ .name = "hip_serve", .module = serve },
        },
    });
    const qwen_vision = @import("lighton_hip.zig").vision(b, target, optimize, hip, core, lanes, serve);
    family.addImport("qwen_hip_vision", qwen_vision);
    const lighton = @import("lighton_hip.zig").module(b, target, optimize, hip, core, lanes, api, serve);
    const flashnext = b.createModule(.{
        .root_source_file = b.path("zig/src/families/flashnext/hip.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = hip },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "core", .module = core },
            .{ .name = "engine_api", .module = api },
            .{ .name = "hip_serve", .module = serve },
        },
    });
    const nemotron = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemotron/hip.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = hip },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "core", .module = core },
            .{ .name = "engine_api", .module = api },
            .{ .name = "hip_serve", .module = serve },
        },
    });
    const ocr_kernels = b.createModule(.{ .root_source_file = b.addWriteFiles().add("glm_ocr_kernels.zig", "const hip = @import(\"hip\"); pub const arch = hip.kernels.arch; pub const bytes = hip.kernels.images[@intFromEnum(hip.kernels.Group.glm_ocr)];\n"), .imports = &.{.{ .name = "hip", .module = hip }} });
    const glm_ocr = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm_ocr/hip.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "hip", .module = hip }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api }, .{ .name = "hip_serve", .module = serve }, .{ .name = "glm_ocr_kernels", .module = ocr_kernels } } });
    const qwen3 = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen3/qwen3.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = hip },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "engine_api", .module = api },
            .{ .name = "hip_serve", .module = serve },
        },
    });
    const dots = @import("dots_mocr.zig").hipModule(b, hip);
    dots.addImport("lanes", lanes);
    dots.addImport("engine_api", api);
    dots.addImport("hip_serve", serve);
    const parse = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemotron_parse/hip.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = hip }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api }, .{ .name = "hip_serve", .module = serve } },
    });
    const nemochonk = @import("nemochonk_hip.zig").module(b, target, optimize, hip, core, lanes, api, serve);
    const muse_glimmer = @import("muse_glimmer_hip.zig").module(b, target, optimize, hip, core, lanes, api, serve);
    const native = b.createModule(.{
        .root_source_file = b.path("zig/src/native/hip.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = hip },
            .{ .name = "core", .module = core }, // the fit adapter's contract types
            .{ .name = "engine_api", .module = api },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "qwen3_5", .module = family },
            .{ .name = "flashnext", .module = flashnext },
            .{ .name = "nemotron", .module = nemotron },
            .{ .name = "glm_ocr", .module = glm_ocr },
            .{ .name = "hip_serve", .module = serve },
            .{ .name = "qwen3", .module = qwen3 },
            .{ .name = "dots_mocr", .module = dots },
            .{ .name = "nemotron_parse", .module = parse },
            .{ .name = "lighton_ocr", .module = lighton },
            .{ .name = "muse_glimmer", .module = muse_glimmer },
            .{ .name = "nemochonk", .module = nemochonk },
        },
    });
    return .{
        .hip = hip,
        .lanes = lanes,
        .api = api,
        .serve = serve,
        .family = family,
        .flashnext = flashnext,
        .nemotron = nemotron,
        .qwen3 = qwen3,
        .parse = parse,
        .lighton = lighton,
        .muse_glimmer = muse_glimmer,
        .nemochonk = nemochonk,
        .native = native,
    };
}
pub const server = hip_tools.server;
/// The model-free kernels' source groups, in zig/src/hip/kernels.zig's Group order.
const groups = @import("hip_groups.zig").groups ++ @import("hip_sioq.zig").groups ++ @import("hip_mg_prefill.zig").groups ++ @import("muse_glimmer_hip.zig").groups(@import("hip_groups.zig").Source) ++ @import("hip_groups.zig").nemochonk;
/// What the group sources include, so an edit to one rebuilds them: every .hpp under the kernels root.
const headers = @import("hip_headers.zig");
/// The flags of the kernels' first build: no contraction, wave32 on RDNA, C++20.
const flags = [_][]const u8{ "-D__HIP_PLATFORM_AMD__=1", "-DUSE_ROCM=1", "-DHIPBLAS_V2", "-fPIC", "-DCUDA_HAS_FP16=1", "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1", "-std=c++20", "-fno-gpu-rdc", "-ffp-contract=off" };
const stub = std.fmt.comptimePrint("pub const arch = \"\";\npub const images: [{d}][]align(8) const u8 = @splat(&.{{}});\n", .{groups.len});
/// One code object a group for `arch`, built with the caps table's instruction switches, as the `hip_kernels` module.
pub fn kernelObjects(b: *std.Build, hipcc: []const u8, device_lib: ?[]const u8, relax_branches: bool, arch: []const u8) *std.Build.Module {
    const files = objectFiles(b, .{ .name = hipcc, .resolved = hipcc, .device_lib = device_lib, .relax_branches = relax_branches }, arch);
    var decls: []const u8 = "";
    var refs: []const u8 = "";
    for (0..groups.len) |i| {
        decls = b.fmt("{s}const g{d} align(8) = @embedFile(\"group{d}.hsaco\").*;\n", .{ decls, i, i });
        refs = b.fmt("{s}&g{d}, ", .{ refs, i });
    }
    return b.createModule(.{ .root_source_file = files.add("kernels.zig", b.fmt("pub const arch = \"{s}\";\n{s}pub const images = [_][]align(8) const u8{{ {s}}};\n", .{ arch, decls, refs })) });
}
/// The HIP compiler as the build found it, the device bitcode it links, and whether gfx1100 relaxes branches earlier.
pub const Hipcc = struct { name: []const u8, resolved: []const u8, device_lib: ?[]const u8, relax_branches: bool = false };
/// The groups' code objects for `arch` in one directory, group0.hsaco onward.
pub fn objectFiles(b: *std.Build, cc: Hipcc, arch: []const u8) *std.Build.Step.WriteFile {
    const files = b.addWriteFiles();
    for (groups, 0..) |g, i| {
        const name = b.fmt("group{d}.hsaco", .{i});
        const source = b.path(b.fmt("zig/kernels/hip/{s}", .{g.path}));
        _ = files.addCopyFile(compileSource(b, cc, arch, source, name, g.strict), name);
    }
    return files;
}

/// One source's code object for `arch`, with the kernels' flags and the caps table's instruction switches.
pub fn compile(b: *std.Build, cc: Hipcc, arch: []const u8, source: std.Build.LazyPath, out: []const u8) LazyPath {
    return compileSource(b, cc, arch, source, out, false);
}

/// `compile` with a strict group's flags: a test object that must build as its group's source does.
pub fn compileStrict(b: *std.Build, cc: Hipcc, arch: []const u8, source: std.Build.LazyPath, out: []const u8) LazyPath {
    return compileSource(b, cc, arch, source, out, true);
}

/// `compile`, with `-O2 -fno-fast-math -fdenormal-fp-math=ieee` after the common flags when `strict`.
fn compileSource(b: *std.Build, cc: Hipcc, arch: []const u8, source: LazyPath, out: []const u8, strict: bool) LazyPath {
    const c = caps.Caps.of(arch).?;
    const root = std.fs.path.dirname(std.fs.path.dirname(cc.resolved) orelse ".") orelse ".";
    const run = hipccRun(b, cc.name, &.{"--genco"});
    run.addArgs(&flags);
    if (strict) run.addArgs(&.{ "-O2", "-fno-fast-math", "-fdenormal-fp-math=ieee" });
    @import("hip_target.zig").add(b, run, c);
    if (sdkSearch(b).environment(root, arch, cc.device_lib)) |env| {
        // Windows hipcc splits forwarded --rocm-path arguments at spaces.
        run.setEnvironmentVariable("HIP_PATH", env.hip_path);
        if (env.device_lib) |path| run.setEnvironmentVariable("HIP_DEVICE_LIB_PATH", path);
    } else {
        run.addArg(b.fmt("--rocm-path={s}", .{root}));
        run.addArg(b.fmt("--rocm-device-lib-path={s}", .{cc.device_lib orelse b.fmt("{s}/lib/llvm/amdgcn/bitcode", .{root})}));
    }
    run.addArg(b.fmt("--offload-arch={s}", .{arch}));
    // clang 21 leaves a branch of affine_dot2_stream_relu2_pair<Dot, 6, 1, 8> past simm16 on gfx1100 (#1521)
    if (cc.relax_branches and std.mem.eql(u8, arch, "gfx1100")) run.addArgs(&.{ "-mllvm", "-amdgpu-s-branch-bits=15" });
    run.addPrefixedDirectoryArg("-I", b.path("zig/kernels/hip"));
    for (headers.of(b)) |h| run.addFileInput(b.path(b.fmt("zig/kernels/hip/{s}", .{h})));
    run.addArg("-o");
    const object = run.addOutputFileArg(out);
    run.addFileArg(source);
    return object;
}

/// GPU-free HIP runtime over the existing empty host images; selector tests never execute these images.
pub fn hostRuntime(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module) *std.Build.Module {
    const kernels = b.createModule(.{ .root_source_file = b.addWriteFiles().add("kernels.zig", stub) });
    return runtimeModule(b, target, optimize, kernels, core, null);
}

/// The backend-neutral core (checkpoint formats, the kernel registry), as the other backends import it.
pub fn coreModule(b: *std.Build, target: std.Build.ResolvedTarget) *std.Build.Module {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    core.addImport("tokenizer", b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .link_libc = true }));
    return core;
}
