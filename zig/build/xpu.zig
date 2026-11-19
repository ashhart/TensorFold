//! XPU (Intel Xe2 over Level Zero): opt-in steps for the Qwen3.8-27B runner (`xpu-qwen27`) and Nemotron (`-Dxpu`).
const std = @import("std");
const exlr8_build = @import("exlr8.zig");
const xpu_contract = @import("xpu_contract.zig");
const inkling2_xpu = @import("inkling2_xpu.zig");
/// ze.zig as its own module: the Qwen27 runner and the Nemotron runtime share one Level Zero table.
fn zeModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/xpu/ze.zig"), .target = target, .optimize = optimize, .link_libc = true });
}
pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, build_options: *std.Build.Step.Options) void {
    const ocloc = b.option([]const u8, "ocloc", "Intel offline compiler") orelse "ocloc";
    const device = b.option([]const u8, "xpu-device", "ocloc device for the XPU kernels") orelse "bmg";
    const dpas = b.option(bool, "xpu-dpas", "The device has DPAS (XMX); off: plain fallbacks (default off for Gen12LP: tgllp, rkl, adl-*, dg1)") orelse hasDpas(device);
    const ngen_include = b.option([]const u8, "ngen-include", "nGEN header directory (oneDNN)") orelse "ngen";
    const local_fp8 = b.option(bool, "xpu-qwen4-fp8-experimental", "Build the local Qwen4 FP8 XPU prototype") orelse false;
    const include_ultra = b.option(bool, "xpu-qwen4-tfq-experimental", "Build the Qwen4 TFQ packed-weight XPU kernels") orelse false;
    const files = b.addWriteFiles();
    const opts = "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread";
    // the Gemma 4 prompt-rows attention: 128 registers a thread, twice the resident threads to hide latency
    const opts_rows = "-cl-std=CL3.0 -cl-intel-128-GRF-per-thread";
    for ([_]struct { []const u8, []const u8, []const u8 }{
        .{ "glue", "zig/kernels/xpu/qwen27/glue.cl", "" },
        .{ "decode", "zig/kernels/xpu/qwen27/decode.cl", "" },
        .{ "glue_tp2", "zig/kernels/xpu/qwen27/glue.cl", " -DQ27_TP=2" },
        .{ "decode_tp2", "zig/kernels/xpu/qwen27/decode.cl", " -DQ27_TP=2" },
        .{ "glue_tp4", "zig/kernels/xpu/qwen27/glue.cl", " -DQ27_TP=4" },
        .{ "decode_tp4", "zig/kernels/xpu/qwen27/decode.cl", " -DQ27_TP=4" },
        .{ "gemm", "zig/kernels/xpu/qwen27/gemm.cl", " -DGSZ=64" },
        .{ "gemm128", "zig/kernels/xpu/qwen27/gemm.cl", " -DGSZ=128" },
        .{ "gdn", "zig/kernels/xpu/qwen27/gdn_chunk.cl", "" },
        .{ "drafter", "zig/kernels/xpu/qwen27/drafter.cl", "" },
        .{ "tp", "zig/kernels/xpu/tp.cl", "" },
        .{ "flashnext", "zig/kernels/xpu/flashnext/flashnext.cl", " -I zig/kernels/xpu/flashnext" },
        .{ "flashnext35", "zig/kernels/xpu/flashnext/flashnext.cl", " -I zig/kernels/xpu/flashnext -DFN_SHAPE_35" },
        .{ "flashnext_gdnexact", "zig/kernels/xpu/flashnext/fn_gdn_exact.cl", "" },
        .{ "flashnext35_gdnexact", "zig/kernels/xpu/flashnext/fn_gdn_exact.cl", " -DFN_SHAPE_35" },
        .{ "flashnext_dflash2", "zig/kernels/xpu/flashnext/fn_dflash2.cl", " -cl-mad-enable" },
        .{ "flashnext_ctrlfast", "zig/kernels/xpu/flashnext/fn_ctrl_fast.cl", "" },
        .{ "flashnext35_ctrlfast", "zig/kernels/xpu/flashnext/fn_ctrl_fast.cl", " -DFN_SHAPE_35" },
        .{ "flashnext_q4fast", "zig/kernels/xpu/flashnext/fn_q4_fast.cl", "" },
        .{ "flashnext35_q4fast", "zig/kernels/xpu/flashnext/fn_q4_fast.cl", " -DFN_SHAPE_35" },
        .{ "flashnext_fusefast", "zig/kernels/xpu/flashnext/fn_fuse_fast.cl", "" },
        .{ "flashnext35_fusefast", "zig/kernels/xpu/flashnext/fn_fuse_fast.cl", " -DFN_SHAPE_35" },
        .{ "flashnext_prefillfast", "zig/kernels/xpu/flashnext/fn_prefill_fast.cl", "" },
        .{ "flashnext35_prefillfast", "zig/kernels/xpu/flashnext/fn_prefill_fast.cl", " -DFN_SHAPE_35" },
        .{ "glue_g4s", "zig/kernels/xpu/gemma4/glue_g4.cl", " -I zig/kernels/xpu/gemma4" },
        .{ "glue_g4g", "zig/kernels/xpu/gemma4/glue_g4.cl", " -DHD=512 -I zig/kernels/xpu/gemma4" },
        .{ "rows_g4s", "zig/kernels/xpu/gemma4/glue_g4.cl", " -I zig/kernels/xpu/gemma4" },
        .{ "rows_g4g", "zig/kernels/xpu/gemma4/glue_g4.cl", " -DHD=512 -I zig/kernels/xpu/gemma4" },
    }) |k| {
        const c = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
        c.addFileArg(b.path(k[1]));
        c.addArgs(&.{ "-device", device, "-options", b.fmt("{s}{s} -I zig/kernels/xpu/qwen27", .{ if (std.mem.startsWith(u8, k[0], "rows_") or (std.mem.startsWith(u8, k[0], "flashnext") and !std.mem.endsWith(u8, k[0], "_prefillfast"))) opts_rows else opts, k[2] }), "-output_no_suffix", "-output", k[0], "-out_dir" });
        c.setCwd(b.path("."));
        c.addFileInput(b.path("zig/kernels/xpu/gemma4/attn_rows_g4.cl"));
        for ([_][]const u8{ "flashnext.cl", "fn_dpas.cl", "fn_mixers.cl", "fn_qsa.cl", "fn_moe_head.cl", "fn_dflash2.cl" }) |part| c.addFileInput(b.path(b.fmt("zig/kernels/xpu/flashnext/{s}", .{part})));
        for ([_][]const u8{ "glue.cl", "glue_attn.cl", "glue_quant.cl", "decode_prefix.cl", "shape.h" }) |part| c.addFileInput(b.path(b.fmt("zig/kernels/xpu/qwen27/{s}", .{part})));
        const dir = c.addOutputDirectoryArg(b.fmt("ocloc-{s}", .{k[0]}));
        _ = files.addCopyFile(dir.path(b, b.fmt("{s}.bin", .{k[0]})), b.fmt("{s}.bin", .{k[0]}));
    }
    if (local_fp8) _ = files.addCopyFile(xpu_contract.flashnextFp8(b, ocloc, device), "flashnext_fp8.bin");
    // nGEN generator, built for the host and run at build time for the two prompt GEMM families (groups of 64 and 128).
    const gen = b.addSystemCommand(&.{ "c++", "-std=c++17", "-O1", "-fno-operator-names", b.fmt("-I{s}", .{ngen_include}), "-o" });
    const gen_bin = gen.addOutputFileArg("w4_ngen");
    gen.addFileArg(b.path("zig/tools/xpu/w4_ngen.cpp"));
    for ([_][]const u8{ "w4_prompt.hpp", "w4a8_prompt.hpp" }) |h| gen.addFileInput(b.path(b.fmt("zig/tools/xpu/{s}", .{h})));
    for ([_]struct { []const u8, []const u8, []const []const u8 }{
        .{ "ngen_wide", "64", &.{"b3"} },
        .{ "ngen_narrow", "64", &.{ "s4", "asplit" } },
        .{ "ngen_wide128", "128", &.{"b3"} },
        .{ "ngen_narrow128", "128", &.{ "s4", "asplit" } },
        .{ "ngen_swiglu", "64", &.{ "b3", "swiglu" } },
        .{ "ngen_swiglu128", "128", &.{ "b3", "swiglu" } },
        .{ "ngen_geglu", "64", &.{ "b3", "geglu" } },
        .{ "ngen_a8", "128", &.{"a8"} },
        .{ "ngen_a8_swiglu", "128", &.{ "a8", "swiglu" } },
        .{ "ngen_a4", "128", &.{"a4"} },
    }) |z| {
        const run = std.Build.Step.Run.create(b, b.fmt("nGEN {s}", .{z[0]}));
        run.addFileArg(gen_bin);
        run.addArgs(&.{ "xe2", z[1] });
        const out = run.addOutputFileArg(b.fmt("{s}.zebin", .{z[0]}));
        run.addArgs(z[2]);
        _ = files.addCopyFile(out, b.fmt("{s}.zebin", .{z[0]}));
    }
    const embedded = b.createModule(.{ .root_source_file = files.add("xpu_qwen27_kernels.zig",
        \\pub const glue align(8) = @embedFile("glue.bin").*;
        \\pub const decode align(8) = @embedFile("decode.bin").*;
        \\pub const glue_tp2 align(8) = @embedFile("glue_tp2.bin").*;
        \\pub const decode_tp2 align(8) = @embedFile("decode_tp2.bin").*;
        \\pub const glue_tp4 align(8) = @embedFile("glue_tp4.bin").*;
        \\pub const decode_tp4 align(8) = @embedFile("decode_tp4.bin").*;
        \\pub const gemm align(8) = @embedFile("gemm.bin").*;
        \\pub const gemm128 align(8) = @embedFile("gemm128.bin").*;
        \\pub const gdn align(8) = @embedFile("gdn.bin").*;
        \\pub const drafter align(8) = @embedFile("drafter.bin").*;
        \\pub const tp align(8) = @embedFile("tp.bin").*;
        \\pub const ngen_wide align(8) = @embedFile("ngen_wide.zebin").*;
        \\pub const ngen_narrow align(8) = @embedFile("ngen_narrow.zebin").*;
        \\pub const ngen_wide128 align(8) = @embedFile("ngen_wide128.zebin").*;
        \\pub const ngen_narrow128 align(8) = @embedFile("ngen_narrow128.zebin").*;
        \\pub const ngen_swiglu align(8) = @embedFile("ngen_swiglu.zebin").*;
        \\pub const ngen_swiglu128 align(8) = @embedFile("ngen_swiglu128.zebin").*;
        \\pub const ngen_a8 align(8) = @embedFile("ngen_a8.zebin").*;
        \\pub const ngen_a8_swiglu align(8) = @embedFile("ngen_a8_swiglu.zebin").*;
        \\pub const ngen_a4 align(8) = @embedFile("ngen_a4.zebin").*;
        \\
    ) });
    // Gemma 4 E4B: its glue, and the Qwen GEMMs (same files, same bits)
    const embedded_g4 = b.createModule(.{ .root_source_file = files.add("xpu_gemma4_kernels.zig",
        \\pub const glue align(8) = @embedFile("glue_g4s.bin").*; // head 256: the sliding layers
        \\pub const glue_g align(8) = @embedFile("glue_g4g.bin").*; // head 512: the global layers
        \\pub const rows align(8) = @embedFile("rows_g4s.bin").*; // the same at 128 registers: the prompt-rows attention only
        \\pub const rows_g align(8) = @embedFile("rows_g4g.bin").*;
        \\pub const gemm align(8) = @embedFile("gemm.bin").*;
        \\pub const ngen_wide align(8) = @embedFile("ngen_wide.zebin").*;
        \\pub const ngen_narrow align(8) = @embedFile("ngen_narrow.zebin").*;
        \\pub const ngen_geglu align(8) = @embedFile("ngen_geglu.zebin").*; // gate_up with the GeGLU epilogue
        \\
    ) });
    const packed_image = xpu_contract.tfq6Image(b, ocloc, device);
    if (include_ultra) {
        _ = files.addCopyFile(packed_image, "tfq6.bin");
        _ = files.addCopyFile(xpu_contract.qwen4Image(b, ocloc, device, true), "flashnext_ultra.bin");
    }
    const ultra_image = if (include_ultra) "pub const tfq6 align(8) = @embedFile(\"tfq6.bin\").*;\npub const flashnext_ultra align(8) = @embedFile(\"flashnext_ultra.bin\").*;" else "pub const tfq6 = [_]u8{};";
    const fp8_image = if (local_fp8)
        "pub const flashnext_fp8 align(8) = @embedFile(\"flashnext_fp8.bin\").*;"
    else
        "pub const flashnext_fp8 = [_]u8{};";
    const check_indices = b.option(bool, "xpu-qsa-check-indices", "Recompute the selected indices on each consuming XPU rank") orelse false;
    const embedded_fn = b.createModule(.{ .root_source_file = files.add("xpu_flashnext_kernels.zig", b.fmt(
        \\pub const flashnext align(8) = @embedFile("flashnext.bin").*;
        \\pub const flashnext35 align(8) = @embedFile("flashnext35.bin").*;
        \\pub const flashnext_gdnexact align(8) = @embedFile("flashnext_gdnexact.bin").*;
        \\pub const flashnext35_gdnexact align(8) = @embedFile("flashnext35_gdnexact.bin").*;
        \\pub const flashnext_dflash2 align(8) = @embedFile("flashnext_dflash2.bin").*;
        \\pub const flashnext_ctrlfast align(8) = @embedFile("flashnext_ctrlfast.bin").*;
        \\pub const flashnext35_ctrlfast align(8) = @embedFile("flashnext35_ctrlfast.bin").*;
        \\pub const flashnext_q4fast align(8) = @embedFile("flashnext_q4fast.bin").*;
        \\pub const flashnext35_q4fast align(8) = @embedFile("flashnext35_q4fast.bin").*;
        \\pub const flashnext_fusefast align(8) = @embedFile("flashnext_fusefast.bin").*;
        \\pub const flashnext35_fusefast align(8) = @embedFile("flashnext35_fusefast.bin").*;
        \\pub const flashnext_prefillfast align(8) = @embedFile("flashnext_prefillfast.bin").*;
        \\pub const flashnext35_prefillfast align(8) = @embedFile("flashnext35_prefillfast.bin").*;
        \\{s}
        \\pub const check_qsa_indices = {};
        \\pub const tp align(8) = @embedFile("tp.bin").*;
        \\
    , .{ b.fmt("{s}\n{s}", .{ fp8_image, ultra_image }), check_indices })) });
    const ze_mod = zeModule(b, target, optimize);
    const tp_mod = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const device_id_mod = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/device_id.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "ze", .module = ze_mod }} });
    tp_mod.addImport("ze", ze_mod);
    {
        const imgs = b.addWriteFiles();
        _ = imgs.addCopyFile(packed_image, "tfq6.bin");
        const image = b.createModule(.{ .root_source_file = imgs.add("image.zig", "pub const tfq6 align(8) = @embedFile(\"tfq6.bin\").*;") });
        for ([_]struct { source: []const u8, name: []const u8, step: []const u8, description: []const u8 }{
            .{ .source = "zig/xpu_tfq6_check.zig", .name = "tf-xpu-tfq6-check", .step = "xpu-tfq6-check", .description = "Check published TFQ6 expert tiles on a Level Zero device" },
            .{ .source = "zig/xpu_tfq6_projection_check.zig", .name = "tf-xpu-tfq6-project", .step = "xpu-tfq6-project", .description = "Check complete TFQ6 expert projections from BF16 activations on a Level Zero device" },
        }) |target_check| {
            const check = b.createModule(.{ .root_source_file = b.path(target_check.source), .target = target, .optimize = optimize, .link_libc = true });
            check.addImport("ze", ze_mod);
            check.addImport("device_id", device_id_mod);
            check.addImport("image", image);
            const exe = b.addExecutable(.{ .name = target_check.name, .root_module = check });
            b.step(target_check.step, target_check.description).dependOn(&b.addInstallArtifact(exe, .{}).step);
        }
    }
    // one `core` for these trees: the Gemma 4 config, the safetensors readers, Nemotron, the CLI and server
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    {
        const embedded_tp = b.createModule(.{ .root_source_file = files.add("xpu_tp_kernels.zig",
            \\pub const tp align(8) = @embedFile("tp.bin").*;
            \\
        ) });
        const tpb = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp_bench.zig"), .target = target, .optimize = optimize, .link_libc = true });
        tpb.addImport("xpu_tp_kernels", embedded_tp);
        tpb.addImport("ze", ze_mod);
        tpb.addImport("device_id", device_id_mod);
        const exchange = b.createModule(.{ .root_source_file = b.path("zig/flashnext_qsa_exchange_contract.zig"), .target = target, .optimize = optimize, .link_libc = true });
        exchange.addImport("xpu_tp_kernels", embedded_tp);
        exchange.addImport("xpu_tp", tp_mod);
        exchange.addImport("ze", ze_mod);
        exchange.addImport("device_id", device_id_mod);
        const exchange_exe = b.addExecutable(.{ .name = "tf-xpu-qsa-exchange-contract", .root_module = exchange });
        b.step("xpu-qsa-exchange-contract", "Build the four-GPU QSA peer-copy contract").dependOn(&b.addInstallArtifact(exchange_exe, .{}).step);
        const tpb_exe = b.addExecutable(.{ .name = "tf-xpu-tp-bench", .root_module = tpb });
        b.step("xpu-tp-bench", "Build the multi-GPU Level Zero P2P TP=2/4 collective benchmark").dependOn(&b.addInstallArtifact(tpb_exe, .{}).step);
    }
    {
        const g4 = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
        g4.addImport("xpu_gemma4_kernels", embedded_g4);
        g4.addImport("core", core);
        g4.addImport("ze", ze_mod);
        const g4_exe = b.addExecutable(.{ .name = "xpu-gemma4", .root_module = g4 });
        b.step("xpu-gemma4", "Build the Gemma 4 E4B XPU runner (needs ocloc, a C++17 compiler and nGEN headers)").dependOn(&b.addInstallArtifact(g4_exe, .{}).step);
    }
    const module = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    module.addImport("xpu_qwen27_kernels", embedded);
    // the device runners' own `core` at `optimize` (Qwen27's FP64 references and headers, Nemotron's binaries)
    const runner_core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    runner_core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    module.addImport("core", runner_core);
    module.addImport("ze", ze_mod);
    module.addImport("xpu_tp", tp_mod);
    module.addImport("device_id", device_id_mod);
    const exe = b.addExecutable(.{ .name = "xpu-qwen27", .root_module = module });
    const install = b.addInstallArtifact(exe, .{});
    b.step("xpu-qwen27", "Build the Qwen3.8-27B XPU forward runner (needs ocloc, a C++17 compiler and nGEN headers)").dependOn(&install.step);
    {
        const fn_runner = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
        fn_runner.addImport("xpu_flashnext_kernels", embedded_fn);
        fn_runner.addImport("xpu_tp", tp_mod);
        fn_runner.addImport("core", runner_core);
        fn_runner.addImport("ze", ze_mod);
        fn_runner.addImport("device_id", device_id_mod);
        const fn_exe = b.addExecutable(.{ .name = "xpu-flashnext", .root_module = fn_runner });
        b.step("xpu-flashnext", "Build the Qwen3.8 Flash Next XPU TP={1,2,4} forward & MTP runner").dependOn(&b.addInstallArtifact(fn_exe, .{}).step);
    }
    // device tests: a skip message and exit 0 without a Level Zero device or a model (`xpu-tests` is Nemotron's, -Dxpu)
    const tests_step = b.step("xpu-qwen27-tests", "Build the 27B XPU device tests (means, seam, close and tf-xpu-qwen27-tail-test)");
    for ([_][2][]const u8{
        .{ "tf-xpu-qwen27-means-test", "zig/src/xpu/means_test.zig" },
        .{ "tf-xpu-qwen27-seam-test", "zig/src/xpu/seam_test.zig" },
        .{ "tf-xpu-qwen27-close-test", "zig/src/xpu/close_test.zig" },
        .{ "tf-xpu-qwen27-tail-test", "zig/src/xpu/tail_test.zig" },
    }) |t| {
        const m = b.createModule(.{ .root_source_file = b.path(t[1]), .target = target, .optimize = optimize, .link_libc = true });
        m.addImport("xpu_qwen27_kernels", embedded);
        m.addImport("ze", ze_mod);
        m.addImport("xpu_tp", tp_mod);
        m.addImport("device_id", device_id_mod);
        m.addImport("core", runner_core);
        tests_step.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = t[0], .root_module = m }), .{}).step);
    }
    // tensorfold-native with the XPU engines (native/xpu.zig), as the CUDA build's `native` step makes it.
    const qwen27 = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27.zig"), .target = target, .optimize = optimize, .link_libc = true });
    qwen27.addImport("xpu_qwen27_kernels", embedded);
    qwen27.addImport("ze", ze_mod);
    qwen27.addImport("device_id", device_id_mod);
    qwen27.addImport("xpu_tp", tp_mod);
    qwen27.addImport("core", core);
    // the runner's open rules (one runner at a time, every option back to the process's own), run on this host
    const host = b.graph.host.result;
    if (target.result.cpu.arch == host.cpu.arch and target.result.os.tag == host.os.tag) tests_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = qwen27 })).step);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const nem = nemotronModules(b, target, optimize, ocloc, device, dpas, ze_mod, core, lanes);
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const engines = b.createModule(.{ .root_source_file = b.path("zig/src/native/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes }, .{ .name = "xpu", .module = nem.xpu }, .{ .name = "nemotron_xpu", .module = nem.nemotron }, .{ .name = "lfm3_xpu", .module = lfm3Module(b, target, optimize, nem.xpu) }, .{ .name = "inkling2_xpu", .module = inkling2_xpu.module(b, target, optimize) }, .{ .name = "lfm3_image", .module = lfm3Image(b, target, optimize, core) } } });
    // the Qwen3.8-27B runner and Gemma 4 E4B (DPAS, nGEN) only with DPAS: a Gen12LP server serves Nemotron and LFM3
    const engine_options = b.addOptions();
    engine_options.addOption(bool, "qwen27", dpas);
    engine_options.addOption(bool, "gemma4", dpas);
    engines.addOptions("xpu_engine_options", engine_options);
    if (dpas) {
        engines.addImport("xpu_qwen27", qwen27);
        const flashnext = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_engine.zig"), .target = target, .optimize = optimize, .link_libc = true });
        flashnext.addImport("xpu_flashnext_kernels", embedded_fn);
        flashnext.addImport("xpu_tp", tp_mod);
        flashnext.addImport("core", core);
        flashnext.addImport("ze", ze_mod);
        flashnext.addImport("device_id", device_id_mod);
        engines.addImport("flashnext_xpu", flashnext);
        const gemma4 = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_engine.zig"), .target = target, .optimize = optimize, .link_libc = true });
        gemma4.addImport("xpu_gemma4_kernels", embedded_g4);
        gemma4.addImport("core", core);
        gemma4.addImport("ze", ze_mod);
        engines.addImport("gemma4_xpu", gemma4);
    }
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    // tf-qwen3-asr-xpu: Qwen3-ASR's tower and language model on qwen3_asr.cl (no DPAS), a clip against a reference case
    const asr = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_asr/qwen3_asr_xpu.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "xpu", .module = nem.xpu }, .{ .name = "core", .module = core } } });
    const asr_main = b.createModule(.{ .root_source_file = b.path("zig/tests/qwen3_asr_xpu.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "xpu", .module = nem.xpu }, .{ .name = "qwen3_asr", .module = asr }, .{ .name = "tokenizer", .module = tokenizer } } });
    const asr_exe = b.addExecutable(.{ .name = "tf-qwen3-asr-xpu", .root_module = asr_main });
    b.step("xpu-qwen3-asr", "Build tf-qwen3-asr-xpu, Qwen3-ASR's tower and language model on the Intel GPU on a clip").dependOn(&b.addInstallArtifact(asr_exe, .{}).step);
    // teacher-forced on a case's greedy ids under #2239's tie rule, as tf-qwen3-asr-forced on CUDA
    const asr_forced = b.createModule(.{ .root_source_file = b.path("zig/tests/qwen3_asr_xpu_forced.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "xpu", .module = nem.xpu }, .{ .name = "qwen3_asr", .module = asr } } });
    const asr_forced_exe = b.addExecutable(.{ .name = "tf-qwen3-asr-xpu-forced", .root_module = asr_forced });
    b.step("xpu-qwen3-asr-forced", "Build tf-qwen3-asr-xpu-forced, a clip teacher-forced on a case under the tie rule").dependOn(&b.addInstallArtifact(asr_forced_exe, .{}).step);
    const checkpoint_cli = @import("cuda.zig").checkpointCli(b, target, .ReleaseSafe, null, engines, core);
    const server = b.addExecutable(.{ .name = "tensorfold-native", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "engine_api", .module = api }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "template", .module = template }, .{ .name = "native_engines", .module = engines }, .{ .name = "checkpoint_cli", .module = checkpoint_cli } },
    }) });
    server.root_module.addOptions("build_options", build_options);
    _ = @import("server.zig").addTo(b, server.root_module, target, .ReleaseSafe);
    const install_server = b.addInstallArtifact(server, .{ .dest_dir = .{ .override = .{ .custom = "xpu/bin" } } });
    b.step("xpu-native", "tensorfold-native with the XPU engines into zig-out/xpu/bin").dependOn(&install_server.step);
    // Nemotron's device binaries: the same modules over the runners' `core`, the SPIR-V images shared
    var runners = family(b, target, optimize, runtime(b, target, optimize, &nem.images, ze_mod, runner_core, dpas), runner_core, lanes);
    runners.images = nem.images;
    nemotronSteps(b, target, optimize, runners, .{ .ocloc = ocloc, .device = device, .dpas = dpas });
    const with_contract = b.option(bool, "xpu-contract", "Build the XPU kernel contract's limits audit (needs ocloc for the objects)") orelse false;
    const images = b.option([]const u8, "xpu-images", "A directory of zebins made with xpu-kernel-contract-objects: glue, tp, decode, contract_attn_upstream, contract_merge_upstream, contract_controls, contract_gate_controls (.bin)");
    if (with_contract) xpu_contract.steps(b, target, optimize, ocloc, device, images);
}
/// One SPIR-V image: the .cl in zig/kernels/xpu (`src`, else `name`) and its ocloc options (dot/matrix kernels: CL3.0).
pub const Kernel = struct { name: []const u8, src: ?[]const u8 = null, options: []const u8 = "", include: bool = false };
const cl3 = "-cl-std=CL3.0";
/// An explicit list: other files in the folder never join the build. The SPIR-V is device independent.
const kernels = [_]Kernel{
    .{ .name = "attn", .options = cl3 },
    .{ .name = "basic", .options = cl3 },
    .{ .name = "moe", .options = cl3 },
    .{ .name = "mamba" },
    .{ .name = "glue" },
    .{ .name = "qmv4" },
    .{ .name = "vadd" },
    .{ .name = "nem_rows", .options = cl3 },
    .{ .name = "nem_rows_r1", .src = "nem_rows", .options = cl3 ++ " -DMAXR=1" },
    .{ .name = "nem_rows_r2", .src = "nem_rows", .options = cl3 ++ " -DMAXR=2" },
    .{ .name = "nem_rows_r4", .src = "nem_rows", .options = cl3 ++ " -DMAXR=4" },
    .{ .name = "nem_rows_r8", .src = "nem_rows", .options = cl3 ++ " -DMAXR=8" },
    .{ .name = "nem_prow", .options = cl3 },
    .{ .name = "nem_prow_gen12", .src = "nem_prow", .options = cl3 ++ " -DPO=4" },
    .{ .name = "nem_attn_dec", .options = cl3 },
    .{ .name = "lfm3", .options = cl3 },
    .{ .name = "lfm3_mv", .options = cl3 },
    .{ .name = "lfm3_gq2", .src = "lfm3", .options = cl3 ++ " -DGQ=2" },
    .{ .name = "qwen3_asr", .options = cl3 },
    .{ .name = "qwen3_asr_mv", .options = cl3 },
    .{ .name = "attn_g32", .src = "attn", .options = cl3 ++ " -DQG=32" },
    .{ .name = "nem_prow_g32", .src = "nem_prow", .options = cl3 ++ " -DQG=32" },
    .{ .name = "nem_prow_gen12_g32", .src = "nem_prow", .options = cl3 ++ " -DPO=4 -DQG=32" },
    .{ .name = "lfm3_mv_g32", .src = "lfm3_mv", .options = cl3 ++ " -DQG=32" },
    .{ .name = "lfm3_q8", .options = cl3 },
    .{ .name = "lfm3_vit", .options = cl3 },
};
/// The runtime module; `with_kernels` false builds it host-only (empty images).
fn runtime(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, images: []const std.Build.LazyPath, ze: *std.Build.Module, core: *std.Build.Module, dpas: bool) *std.Build.Module {
    const options = b.addOptions();
    options.addOption(bool, "with_kernels", images.len == kernels.len);
    options.addOption(bool, "dpas", dpas);
    const xpu = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    xpu.addOptions("kernel_options", options);
    xpu.addImport("ze", ze);
    xpu.addImport("core", core);
    if (images.len == kernels.len) for (kernels, images) |k, image| xpu.addAnonymousImport(b.fmt("spv_{s}", .{k.name}), .{ .root_source_file = image });
    return xpu;
}
const Modules = struct { xpu: *std.Build.Module, core: *std.Build.Module, nemotron: *std.Build.Module, images: [kernels.len]std.Build.LazyPath = undefined };
fn family(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) Modules {
    const nemotron = b.createModule(.{ .root_source_file = b.path("zig/src/families/nemotron/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true });
    nemotron.addImport("xpu", xpu);
    nemotron.addImport("core", core);
    nemotron.addImport("lanes", lanes);
    return .{ .xpu = xpu, .core = core, .nemotron = nemotron };
}
/// Nemotron's SPIR-V images (built only when a step needs them), its runtime and its family module.
fn nemotronModules(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, ocloc: []const u8, device: []const u8, dpas: bool, ze: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) Modules {
    var images: [kernels.len]std.Build.LazyPath = undefined;
    for (kernels, &images) |k, *image| image.* = spirv(b, ocloc, device, dpas, k);
    var m = family(b, target, optimize, runtime(b, target, optimize, &images, ze, core, dpas), core, lanes);
    m.images = images;
    return m;
}
fn cliModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module, mods: Modules) *std.Build.Module {
    const cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/xpu_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    cli.addImport("xpu", xpu);
    cli.addImport("core", mods.core);
    cli.addImport("nemotron_xpu", mods.nemotron);
    return cli;
}
/// ocloc -spv_only on one kernel source: `name`.spv in its own output directory.
fn spirv(b: *std.Build, ocloc: []const u8, device: []const u8, dpas: bool, k: Kernel) std.Build.LazyPath {
    return spirvOf(b, ocloc, device, dpas, k, b.path(b.fmt("zig/kernels/xpu/{s}.cl", .{k.src orelse k.name})));
}
/// As `spirv`, from a source at `file` (a control's edited copy) with `k`'s name and options.
pub fn spirvOf(b: *std.Build, ocloc: []const u8, device: []const u8, dpas: bool, k: Kernel, file: std.Build.LazyPath) std.Build.LazyPath {
    const run = b.addSystemCommand(&.{ ocloc, "compile", "-device", device, "-spv_only", "-output", k.name, "-output_no_suffix", "-q" });
    // ocloc builds from a copy of the source, so the header directory is named (the Run step's cwd is the build root)
    const options = if (dpas) k.options else b.fmt("{s} -DTF_XPU_NO_DPAS", .{k.options}); // Gen12LP: the kernels' plain fallbacks
    if (options.len > 0) run.addArgs(&.{ "-options", if (k.include) b.fmt("{s} -I zig/kernels/xpu", .{options}) else options });
    _ = k.include;
    run.addArg("-file");
    run.addFileArg(file);
    run.addArg("-out_dir");
    const out = run.addOutputDirectoryArg(b.fmt("{s}_spirv", .{k.name}));
    return out.path(b, b.fmt("{s}.spv", .{k.name}));
}
/// The SPIR-V image list entry `name`: its source and ocloc options.
pub fn kernelNamed(name: []const u8) Kernel {
    for (kernels) |k| if (std.mem.eql(u8, k.name, name)) return k;
    @panic("kernelNamed: no such XPU image");
}

/// Whether ocloc's `device` has DPAS (XMX): not Gen12LP (Tiger Lake, Rocket Lake, Alder Lake, DG1).
fn hasDpas(device: []const u8) bool {
    for ([_][]const u8{ "tgllp", "rkl", "adl", "dg1", "gen12lp" }) |p| if (std.mem.startsWith(u8, device, p)) return false;
    return true;
}

/// #1502's families/lfm3/image.zig, its relative core imports read as `core`'s (one module a file in a program).
fn lfm3Image(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module) *std.Build.Module {
    const file = b.root.join(b.allocator, "zig/src/families/lfm3/image.zig") catch @panic("OOM");
    const src = file.root_dir.handle.readFileAlloc(b.graph.io, file.sub_path, b.allocator, .limited(1 << 20)) catch @panic("zig/src/families/lfm3/image.zig");
    for ([_][]const u8{ "@import(\"../../core/picture/picture.zig\")", "@import(\"../../core/qwen_vl/geometry.zig\")" }) |imp|
        if (std.mem.count(u8, src, imp) != 1) @panic("families/lfm3/image.zig: its core imports changed");
    var text = std.mem.replaceOwned(u8, b.allocator, src, "@import(\"../../core/picture/picture.zig\")", "@import(\"core\").picture") catch @panic("OOM");
    text = std.mem.replaceOwned(u8, b.allocator, text, "@import(\"../../core/qwen_vl/geometry.zig\")", "@import(\"core\").qwen_vl.geometry") catch @panic("OOM");
    const wf = b.addWriteFiles();
    _ = wf.add("image.zig", text);
    const root = wf.add("lfm3_image.zig", "pub const image = @import(\"image.zig\");\n");
    const m = b.createModule(.{ .root_source_file = root, .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    return m;
}

/// LFM3's forward and engine on the runtime module `xpu`.
fn lfm3Module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/lfm3/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("xpu", xpu);
    const core = xpu.import_table.get("core") orelse @panic("lfm3Module: the xpu module imports core");
    const wf = b.addWriteFiles();
    const rope = wf.add("rope_freq.zig", "const r = @import(\"core\").rope_freq;\npub const inverseFrequencies = r.inverseFrequencies;\npub const proportional = r.proportional;\npub const Legacy = r.Legacy;\npub const selected = r.selected;\n");
    m.addImport("rope_freq", b.createModule(.{ .root_source_file = rope, .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} }));
    return m;
}

/// The standalone op and model tests, each its own program `tf-xpu-<name>-test` (step `xpu-tests`).
const test_programs = [_][]const u8{
    "panic", "nem_rows", "nem_prefill", "nem_gen", "nem_mtp", "nem_kl", "nem_norm_bench", "nem_mv_bench", "nem_slot", "nem_format", "nem_seam", "nem_attn_dec", "nem_fp64", "memory", "lfm3_conv", "lfm3_rope", "lfm3_attn", "lfm3_norm", "lfm3_fwd", "lfm3_bench", "lfm3_rows", "lfm3_streams", "lfm3_chunks", "lfm3_pgemm", "qwen3_asr_ops", "lfm3_q32", "lfm3_vit", "lfm3_tower", "lfm3_vl", "lfm3_vl_logits",
};

/// `-Dxpu` (Linux): Nemotron's SPIR-V images, `tensorfold-xpu` and `tf-xpu-test`; needs ocloc, not nvcc or CUDA.
fn nemotronSteps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, mods: Modules, cl: Ocloc) void {
    const enabled = b.option(bool, "xpu", "Build Nemotron on the Intel GPU into the install step (needs ocloc)") orelse false;
    if (!enabled or target.result.os.tag != .linux) return;
    const spirv_step = b.step("xpu-spirv", "Compile the Intel GPU kernels to SPIR-V and install them");
    for (kernels, mods.images) |k, image| spirv_step.dependOn(&b.addInstallFile(image, b.fmt("spirv/{s}.spv", .{k.name})).step);
    const xpu = mods.xpu;
    b.installArtifact(b.addExecutable(.{ .name = "tensorfold-xpu", .root_module = cliModule(b, target, optimize, xpu, mods) }));
    const runner = b.createModule(.{ .root_source_file = b.path("zig/tests/xpu/main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    runner.addImport("xpu", xpu);
    runner.addImport("core", mods.core);
    runner.addImport("nemotron_xpu", mods.nemotron);
    b.installArtifact(b.addExecutable(.{ .name = "tf-xpu-test", .root_module = runner }));
    const tests_step = b.step("xpu-tests", "Build the standalone Intel GPU op and model tests (tf-xpu-<name>-test)");
    const lfm3 = lfm3Module(b, target, optimize, xpu);
    const image = lfm3Image(b, target, optimize, mods.core);
    for (test_programs) |name| {
        const mod = b.createModule(.{ .root_source_file = b.path(b.fmt("zig/tests/xpu/{s}.zig", .{name})), .target = target, .optimize = optimize, .link_libc = true });
        mod.addImport("xpu", xpu);
        mod.addImport("core", mods.core);
        mod.addImport("nemotron_xpu", mods.nemotron);
        mod.addImport("lfm3_xpu", lfm3);
        mod.addImport("lfm3_image", image);
        tests_step.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = b.fmt("tf-xpu-{s}-test", .{name}), .root_module = mod }), .{}).step);
    }
    @import("xpu_qwen3_asr_contract.zig").program(b, target, optimize, xpu, mods.core, tests_step, cl);
}

/// How the SPIR-V images are built: the compiler, its device and whether DPAS fallbacks are off.
pub const Ocloc = struct { ocloc: []const u8, device: []const u8, dpas: bool };
/// Host unit tests of the Intel GPU runtime, the Nemotron family on it and its CLI (no GPU, no ocloc), on any host.
pub fn hostTests(b: *std.Build, step: *std.Build.Step) void {
    const host = b.graph.host;
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = host, .optimize = .debug, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, host));
    const xpu = runtime(b, host, .debug, &.{}, zeModule(b, host, .debug), core, true);
    @import("xpu_drafter_attention.zig").host(b, xpu);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const mods = family(b, host, .debug, xpu, core, lanes);
    const ze = xpu.import_table.get("ze").?;
    const tp_host = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp.zig"), .target = host, .optimize = .debug, .link_libc = true });
    tp_host.addImport("ze", ze);
    const empty = b.createModule(.{ .root_source_file = b.addWriteFiles().add("draft_xpu_images.zig", "pub const drafter = [_]u8{};\npub const glue_g = [_]u8{};\npub const glue = [_]u8{};\npub const glue_tp2 = [_]u8{};\npub const glue_tp4 = [_]u8{};\npub const rows = [_]u8{};\npub const rows_g = [_]u8{};\npub const decode = [_]u8{};\npub const decode_tp2 = [_]u8{};\npub const decode_tp4 = [_]u8{};\npub const gemm = [_]u8{};\npub const gdn = [_]u8{};\npub const tp = [_]u8{};\npub const flashnext = [_]u8{};\npub const flashnext35 = [_]u8{};\npub const flashnext_fp8 = [_]u8{};\npub const flashnext_gdnexact = [_]u8{};\npub const flashnext35_gdnexact = [_]u8{};\npub const flashnext_dflash2 = [_]u8{};\npub const flashnext_ctrlfast = [_]u8{};\npub const flashnext35_ctrlfast = [_]u8{};\npub const flashnext_q4fast = [_]u8{};\npub const flashnext35_q4fast = [_]u8{};\npub const flashnext_fusefast = [_]u8{};\npub const flashnext35_fusefast = [_]u8{};\npub const flashnext_prefillfast = [_]u8{};\npub const flashnext35_prefillfast = [_]u8{};\npub const ngen_wide = [_]u8{};\npub const ngen_narrow = [_]u8{};\npub const gemm128 = [_]u8{};\npub const ngen_wide128 = [_]u8{};\npub const ngen_narrow128 = [_]u8{};\npub const ngen_swiglu = [_]u8{};\npub const ngen_swiglu128 = [_]u8{};\npub const ngen_a8 = [_]u8{};\npub const ngen_a8_swiglu = [_]u8{};\npub const ngen_a4 = [_]u8{};\npub const ngen_geglu = [_]u8{};\n") });
    // Shared selection for Qwen27, Flash Next and the TP benchmark: its fake opener needs no device
    const device = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/device_id.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "ze", .module = ze }} });
    const qwen = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty }, .{ .name = "device_id", .module = device } } });
    const fn_host = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_engine.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "core", .module = core }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "xpu_flashnext_kernels", .module = empty }, .{ .name = "device_id", .module = device } } });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_xpu_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api }, .{ .name = "xpu", .module = xpu }, .{ .name = "xpu_qwen27", .module = qwen }, .{ .name = "flashnext_xpu", .module = fn_host }, .{ .name = "nemotron_xpu", .module = mods.nemotron } } });
    const gemma_native = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_engine.zig"), .target = host, .link_libc = true });
    gemma_native.addImport("core", mods.core);
    gemma_native.addImport("ze", ze);
    gemma_native.addImport("xpu_gemma4_kernels", empty);
    sources.addImport("gemma4_xpu", gemma_native);
    sources.addImport("lfm3_xpu", lfm3Module(b, b.graph.host, .debug, xpu));
    sources.addImport("inkling2_xpu", inkling2_xpu.module(b, b.graph.host, .debug));
    sources.addImport("lfm3_image", lfm3Image(b, b.graph.host, .debug, core));
    // the host test checks every family's admission, so it builds with both DPAS engines
    const source_options = b.addOptions();
    source_options.addOption(bool, "qwen27", true);
    source_options.addOption(bool, "gemma4", true);
    sources.addOptions("xpu_engine_options", source_options);
    const source_tests = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"draft sources:"} }));
    // unknown-model inventory, the LFM3 and Flash Next refusals and slide admission reach the POSIX loader: not Windows
    if (host.result.os.tag != .windows) {
        const inventory = b.step("test-xpu-refusal-host", "Unknown-model inventory with and without DPAS, without devices");
        inventory.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"capability audit: XPU unknown-model"} })).step);
        const no_dpas = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_xpu_test.zig"), .target = host, .link_libc = true });
        var imports = sources.import_table.iterator();
        while (imports.next()) |entry| no_dpas.addImport(entry.key_ptr.*, entry.value_ptr.*);
        const no_dpas_options = b.addOptions();
        no_dpas_options.addOption(bool, "qwen27", false);
        no_dpas_options.addOption(bool, "gemma4", false);
        no_dpas.addOptions("xpu_engine_options", no_dpas_options);
        inventory.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = no_dpas, .filters = &.{"capability audit: XPU unknown-model"} })).step);
        const lfm3_refusal = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"lfm3 refusal:"} }));
        b.step("test-lfm3-xpu-refusal-host", "The XPU open refuses LFM3's ModelOpt NVFP4 and block FP8 exports by name, without devices").dependOn(&lfm3_refusal.step);
        step.dependOn(&lfm3_refusal.step);
        const fn_refusal = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"flashnext drafter refusal:"} }));
        b.step("test-flashnext-xpu-drafter-refusal-host", "The XPU open refuses an external drafter for Flash Next before checkpoint or device access").dependOn(&fn_refusal.step);
        step.dependOn(&fn_refusal.step);
        b.step("test-slide-xpu-host", "Unsupported XPU learning refuses before device or checkpoint access").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"slide admission:"} })).step);
    }
    if (host.result.os.tag != .windows) {
        const inkling2_refusal = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"inkling2 refusal:"} }));
        b.step("test-inkling2-xpu-refusal-host", "The XPU open refuses Inkling 2 Mini by name until its engine exists, without devices").dependOn(&inkling2_refusal.step);
        step.dependOn(&inkling2_refusal.step);
    }
    // Gemma 4's int4 GEMM launches through Runner.gemm on a recording Level Zero table: main's arguments, a null bias
    const fake_ze = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/ze_fake_test.zig"), .target = host, .link_libc = true, .imports = &.{.{ .name = "ze", .module = ze }} });
    const g4_gemm = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_bias_null_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = mods.core }, .{ .name = "ze", .module = ze }, .{ .name = "xpu_gemma4_kernels", .module = empty }, .{ .name = "ze_fake", .module = fake_ze } } });
    const g4_gemm_tests = b.addRunArtifact(b.addTest(.{ .root_module = g4_gemm }));
    b.step("test-gemma4-gemm-xpu-host", "Gemma 4's XPU int4 GEMM launches keep main's arguments and a null bias, without devices").dependOn(&g4_gemm_tests.step);
    step.dependOn(&g4_gemm_tests.step);
    // the Gemma 4 runner's shard header reader on core (gemma4/xpu_dev.zig), so its malformed inputs run
    const dev = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_dev.zig"), .target = host, .optimize = .debug, .link_libc = true });
    dev.addImport("core", mods.core);
    dev.addImport("ze", ze);
    const dev_tests = b.addRunArtifact(b.addTest(.{ .root_module = dev }));
    const draft_step = b.step("test-draft-xpu-host", "XPU draft source metadata and the Gemma 4 shard reader without devices or kernel compilation");
    draft_step.dependOn(&source_tests.step);
    draft_step.dependOn(&dev_tests.step);
    step.dependOn(&source_tests.step);
    step.dependOn(&dev_tests.step);
    // xpu/safetensors.zig's own tests, on the same `core`
    const st_tests = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/safetensors.zig"), .target = host, .imports = &.{.{ .name = "core", .module = core }} });
    for ([_]*std.Build.Module{ xpu, mods.nemotron, cliModule(b, host, .debug, xpu, mods), zeModule(b, host, .debug), st_tests }) |m| step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    // the 27B runner's RoPE tables on core's rope_freq, printed beside the expressions they replaced
    const rope = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/rope_table.zig"), .target = host });
    rope.addImport("core", core);
    const rope_tests = b.addRunArtifact(b.addTest(.{ .root_module = rope }));
    b.step("test-rope-xpu-host", "The XPU 27B runner's RoPE tables on core's rope_freq, without devices or ocloc").dependOn(&rope_tests.step);
    step.dependOn(&rope_tests.step);
    // the Gemma 4 E4B runner's admission, over the family config (which takes `core` by name)
    const gemma4 = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_config.zig"), .target = host, .optimize = .debug });
    gemma4.addImport("core", core);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gemma4 })).step);
    // the Qwen27 runner's GDN FP64 reference (xpu/fp64_gdn.zig), which only the device runner otherwise compiles
    const gdn = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/fp64_gdn.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty } } });
    const gdn_tests = b.addRunArtifact(b.addTest(.{ .root_module = gdn }));
    b.step("test-fp64-gdn-xpu-host", "The XPU GDN FP64 reference's bf16 rounding without devices or ocloc").dependOn(&gdn_tests.step);
    step.dependOn(&gdn_tests.step);
    // the Qwen27 runner's config.json check (xpu/qwen27_config.zig), which Runner.init makes before any load
    const shape = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27_config.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const shape_tests = b.addRunArtifact(b.addTest(.{ .root_module = shape }));
    b.step("test-qwen27-config-xpu-host", "The XPU 27B runner's config.json shape and layer pattern without devices or ocloc").dependOn(&shape_tests.step);
    step.dependOn(&shape_tests.step);
    const device_tests = b.addRunArtifact(b.addTest(.{ .root_module = device }));
    b.step("test-xpu-device-id-host", "XPU peer opens honor detected B60 and B70 IDs and the explicit override").dependOn(&device_tests.step);
    step.dependOn(&device_tests.step);
    const tail_tests = b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"xpu prompt tail:"} }));
    b.step("test-qwen27-prompt-tail-xpu-host", "The XPU 27B layer-63 prompt-tail plan without devices").dependOn(&tail_tests.step);
    step.dependOn(&tail_tests.step);
    const option_tests = b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"xpu options:"} }));
    b.step("test-qwen27-options-xpu-host", "The XPU 27B runner's reopen resets its environment options, without devices").dependOn(&option_tests.step);
    step.dependOn(&option_tests.step);
    const default_tests = b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"xpu default:"} }));
    b.step("test-qwen27-default-xpu-host", "XPU 27B default attention and GEMM launches equal main's, recorded without devices").dependOn(&default_tests.step);
    step.dependOn(&default_tests.step);
    const bias_tests = b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"xpu biascorr:"} }));
    b.step("test-qwen27-biascorr-xpu-host", "XPU 27B BiasCorr columns and TP placement against the FP64 oracle, without devices").dependOn(&bias_tests.step);
    step.dependOn(&bias_tests.step);
    const head_plan = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/draft_head_plan.zig"), .target = host });
    const head_tests = b.addRunArtifact(b.addTest(.{ .root_module = head_plan }));
    const head_step = b.step("test-draft-head-xpu-host", "XPU draft vocabulary sharding, launch ordering and deterministic top-k without devices");
    head_step.dependOn(&head_tests.step);
    head_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"draft head launch:"} })).step);
    step.dependOn(&head_tests.step);
    const qwen4_inspect = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_dflash2_host.zig"),
        .target = host,
        .optimize = .ReleaseSafe,
        .imports = &.{.{ .name = "core", .module = core }},
    });
    const qwen4_check = b.addExecutable(.{ .name = "tf-qwen4-dflash2-inspect", .root_module = qwen4_inspect });
    b.step("qwen4-dflash2-inspect", "Validate Qwen4 FP8 and causal DFlash2 checkpoint headers on the host")
        .dependOn(&b.addInstallArtifact(qwen4_check, .{}).step);
    fn_host.addAnonymousImport("qwen4_fp8_config", .{ .root_source_file = b.path("zig/tests/fixtures/qwen4_fp8/config.json") });
    fn_host.addAnonymousImport("qwen4_fp8_facts", .{ .root_source_file = b.path("zig/tests/fixtures/qwen4_fp8/facts.json") });
    // the fast kernels' sources and this file, for the test that pins their contraction pragma and compile options
    for ([_][2][]const u8{ .{ "fn_q4_fast_cl", "zig/kernels/xpu/flashnext/fn_q4_fast.cl" }, .{ "fn_fuse_fast_cl", "zig/kernels/xpu/flashnext/fn_fuse_fast.cl" }, .{ "xpu_build_zig", "zig/build/xpu.zig" } }) |s| fn_host.addAnonymousImport(s[0], .{ .root_source_file = b.path(s[1]) });
    for ([_][2][]const u8{ .{ "fn_prefill_fast_cl", "zig/kernels/xpu/flashnext/fn_prefill_fast.cl" }, .{ "xpu_build_zig", "zig/build/xpu.zig" } }) |s| fn_host.addAnonymousImport(s[0], .{ .root_source_file = b.path(s[1]) });
    const fn_runner_host = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_main.zig"), .target = host, .optimize = .debug, .link_libc = true });
    var fn_imports = fn_host.import_table.iterator();
    while (fn_imports.next()) |entry| fn_runner_host.addImport(entry.key_ptr.*, entry.value_ptr.*);
    const fn_compile = b.addExecutable(.{ .name = "xpu-flashnext-host", .root_module = fn_runner_host });
    b.step("compile-flashnext-xpu-host", "Compile the Flash Next XPU runner and DFlash2 load/propose path without kernel images or devices").dependOn(&fn_compile.step);
    const fn_tests = b.addRunArtifact(b.addTest(.{ .root_module = fn_host }));
    // the Flash Next geometry gate's own tests (xpu_shape.zig): the official Qwen4 FP8 config and its refusals
    const fn_shape = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_shape_test.zig"), .target = host, .optimize = .debug });
    fn_shape.addAnonymousImport("qwen4_fp8_config", .{ .root_source_file = b.path("zig/tests/fixtures/qwen4_fp8/config.json") });
    fn_shape.addAnonymousImport("qwen4_fp8_facts", .{ .root_source_file = b.path("zig/tests/fixtures/qwen4_fp8/facts.json") });
    const fn_shape_tests = b.addRunArtifact(b.addTest(.{ .root_module = fn_shape }));
    const fn_step = b.step("test-flashnext-xpu-host", "The XPU Flash Next TP sharding, token-id bounds, PLE hash and FP8 geometry-gate checks without devices");
    fn_step.dependOn(&fn_tests.step);
    fn_step.dependOn(&fn_shape_tests.step);
    step.dependOn(&fn_tests.step);
    step.dependOn(&fn_shape_tests.step);
    // the device seam check is compiled on the host too; running it needs a B70 and a checkpoint
    const tail_test = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tail_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty }, .{ .name = "device_id", .module = device } } });
    const tail_exe = b.addExecutable(.{ .name = "tf-xpu-qwen27-tail-test-host", .root_module = tail_test });
    b.step("compile-xpu-qwen27-tail-host", "Compile the XPU 27B prompt-tail device check without devices").dependOn(&tail_exe.step);
    const linux = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .gnu });
    const core_linux = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true });
    core_linux.addImport("gpu_memory", @import("gpu_memory.zig").module(b, linux));
    const ze_linux = zeModule(b, linux, .ReleaseFast);
    const tp_linux = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true });
    tp_linux.addImport("ze", ze_linux);
    const empty_linux = b.createModule(.{ .root_source_file = b.addWriteFiles().add("draft_xpu_images.zig", "pub const drafter = [_]u8{};\npub const glue_g = [_]u8{};\npub const glue = [_]u8{};\npub const glue_tp2 = [_]u8{};\npub const glue_tp4 = [_]u8{};\npub const rows = [_]u8{};\npub const rows_g = [_]u8{};\npub const decode = [_]u8{};\npub const decode_tp2 = [_]u8{};\npub const decode_tp4 = [_]u8{};\npub const gemm = [_]u8{};\npub const gdn = [_]u8{};\npub const tp = [_]u8{};\npub const flashnext = [_]u8{};\npub const flashnext35 = [_]u8{};\npub const flashnext_fp8 = [_]u8{};\npub const flashnext_gdnexact = [_]u8{};\npub const flashnext35_gdnexact = [_]u8{};\npub const flashnext_dflash2 = [_]u8{};\npub const flashnext_ctrlfast = [_]u8{};\npub const flashnext35_ctrlfast = [_]u8{};\npub const flashnext_q4fast = [_]u8{};\npub const flashnext35_q4fast = [_]u8{};\npub const flashnext_fusefast = [_]u8{};\npub const flashnext35_fusefast = [_]u8{};\npub const flashnext_prefillfast = [_]u8{};\npub const flashnext35_prefillfast = [_]u8{};\npub const ngen_wide = [_]u8{};\npub const ngen_narrow = [_]u8{};\npub const gemm128 = [_]u8{};\npub const ngen_wide128 = [_]u8{};\npub const ngen_narrow128 = [_]u8{};\npub const ngen_swiglu = [_]u8{};\npub const ngen_swiglu128 = [_]u8{};\npub const ngen_a8 = [_]u8{};\npub const ngen_a8_swiglu = [_]u8{};\npub const ngen_a4 = [_]u8{};\npub const ngen_geglu = [_]u8{};\n"), .target = linux });
    const device_linux = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/device_id.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true, .imports = &.{.{ .name = "ze", .module = ze_linux }} });
    const tail_linux = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tail_test.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze_linux }, .{ .name = "xpu_tp", .module = tp_linux }, .{ .name = "core", .module = core_linux }, .{ .name = "xpu_qwen27_kernels", .module = empty_linux }, .{ .name = "device_id", .module = device_linux } } });
    b.step("compile-xpu-qwen27-tail-linux", "Cross-compile the XPU 27B prompt-tail device check for Linux").dependOn(&b.addExecutable(.{ .name = "tf-xpu-qwen27-tail-test", .root_module = tail_linux }).step);
}
