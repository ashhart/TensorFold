// Build wiring for Mistral 5 Nano (NemoChonk) native CUDA SM12.1 engine, standalone parity/benchmark runner
const std = @import("std");

const Unit = struct {
    key: []const u8,
    src: []const u8,
};

pub const units = [_]Unit{
    .{ .key = "wide_res", .src = "nc_wide_res.cu" },
    .{ .key = "wide_res_fast", .src = "nc_wide_res_fast.cu" },
    .{ .key = "route", .src = "nc_route.cu" },
    .{ .key = "dsa", .src = "nc_dsa.cu" },
    .{ .key = "dsa_mma", .src = "nc_dsa_mma.cu" },
    .{ .key = "dsa_topk_par", .src = "nc_dsa_topk_par.cu" },
    .{ .key = "gdp_dec", .src = "nc_gdp_dec.cu" },
    .{ .key = "gdp_seq", .src = "nc_gdp_seq.cu" },
    .{ .key = "gdp_chunk", .src = "nc_gdp_chunk.cu" },
    .{ .key = "experts_dec", .src = "nc_experts_dec.cu" },
    .{ .key = "experts_mma", .src = "nc_experts_mma.cu" },
    .{ .key = "dense_bf16", .src = "nc_dense_bf16.cu" },
    .{ .key = "dense_mma", .src = "nc_dense_mma.cu" },
    .{ .key = "lbf11_pack", .src = "nc_lbf11_pack.cu" },
    .{ .key = "lbf11_gemv", .src = "nc_lbf11_gemv.cu" },
    .{ .key = "lbf11_sk", .src = "nc_lbf11_sk.cu" },
    .{ .key = "dflash2", .src = "nc_dflash2.cu" },
    .{ .key = "exl3_dense", .src = "nc_exl3_dense.cu" },
    .{ .key = "exl3_moe_dec", .src = "nc_exl3_moe_dec.cu" },
    .{ .key = "exl3_moe_prefill", .src = "nc_exl3_moe_prefill.cu" },
    .{ .key = "tp", .src = "nc_tp.cu" },
    .{ .key = "vision", .src = "nc_vision.cu" },
    .{ .key = "head_screen", .src = "nc_head_screen.cu" },
};

const headers = [_][]const u8{
    "nc_route_adaptive.cuh",
    "nc_common.cuh",
    "nc_gdp_common.cuh",
    "nc_experts_common.cuh",
    "nc_dense_common.cuh",
    "nc_exl3_moe_common.cuh",
    "nc_head_screen_common.cuh",
    "nc_head_screen_scan.cuh",
    "nc_head_screen_seed.cuh",
    "nc_head_screen_rescore.cuh",
};

const common_headers = [_][]const u8{
    "qmm_frag.cuh",
    "fp_pairs.cuh",
    "cp_async.cuh",
    "ldmatrix2t.cuh",
};

pub const Images = struct {
    files: [units.len]std.Build.LazyPath,
    roce_gather: ?std.Build.LazyPath = null,
    sm: []const u8 = "121",
};

fn roceGatherKernel() @import("cuda_kernels.zig").Kernel {
    for (@import("cuda_kernels.zig").kernels) |k| {
        if (std.mem.eql(u8, k.name, "roce_gather")) return k;
    }
    @panic("cuda_kernels.zig missing roce_gather");
}

fn compileFatbin(
    b: *std.Build,
    nvcc: []const u8,
    version: std.Build.LazyPath,
    unit: Unit,
    sm: []const u8,
) std.Build.LazyPath {
    const run = b.addSystemCommand(&.{ nvcc, "--fatbin", "-O3" });
    run.addFileInput(version);
    for (headers) |hdr| {
        run.addFileInput(b.path(b.fmt("zig/kernels/cuda/nemochonk/{s}", .{hdr})));
    }
    for (common_headers) |hdr| {
        run.addFileInput(b.path(b.fmt("zig/kernels/cuda/common/{s}", .{hdr})));
    }
    run.addFileInput(b.path("zig/kernels/cuda/exl3_decode.cuh"));
    run.addDirectoryArg2(b.path("zig/kernels/cuda"), .{ .prefix = "-I" });
    run.addDirectoryArg2(b.path("zig/kernels/cuda/nemochonk"), .{ .prefix = "-I" });
    run.addArg(b.fmt("-gencode=arch=compute_{s},code=sm_{s}", .{ sm, sm }));
    run.addArg("-o");
    const out = run.addOutputFileArg(b.fmt("nc_{s}.fatbin", .{unit.key}));
    run.addFileArg(b.path(b.fmt("zig/kernels/cuda/nemochonk/{s}", .{unit.src})));
    return out;
}

pub fn buildImages(b: *std.Build, nvcc: ?[]const u8, prebuilt: ?[]const u8, sm: []const u8) ?*const Images {
    const step = b.step("fatbins-nemochonk", "Build or install NemoChonk CUDA kernel fatbins");
    const out = b.allocator.create(Images) catch @panic("OOM");
    out.roce_gather = null;
    out.sm = sm;
    if (prebuilt) |dir| {
        for (units, &out.files) |u, *p| {
            const path = b.pathJoin(&.{ dir, b.fmt("nc_{s}.fatbin", .{u.key}) });
            std.Io.Dir.cwd().access(b.graph.io, path, .{}) catch {
                step.dependOn(&b.addFail(b.fmt("Missing NemoChonk fatbin: {s}", .{path})).step);
                return null;
            };
            p.* = b.graph.cwdRelativePath(path);
        }
        const rg_path = b.pathJoin(&.{ dir, "roce_gather.fatbin" });
        if (std.Io.Dir.cwd().access(b.graph.io, rg_path, .{})) |_| {
            out.roce_gather = b.graph.cwdRelativePath(rg_path);
        } else |_| {}
    } else if (nvcc) |compiler| {
        const ver_cmd = b.addSystemCommand(&.{ compiler, "--version" });
        ver_cmd.has_side_effects = true;
        const ver = ver_cmd.captureStdOut(.{});
        for (units, &out.files) |u, *p| {
            p.* = compileFatbin(b, compiler, ver, u, sm);
        }
        out.roce_gather = @import("cuda_fatbin.zig").fatbin(b, compiler, ver, roceGatherKernel(), sm);
    } else {
        step.dependOn(&b.addFail("fatbins-nemochonk requires -Dnemochonk-nvcc=PATH or -Dnemochonk-fatbins=DIR").step);
        return null;
    }
    for (units, out.files) |u, f| {
        step.dependOn(&b.addInstallFile(f, b.fmt("fatbin/nc_{s}.fatbin", .{u.key})).step);
    }
    if (out.roce_gather) |rg| {
        step.dependOn(&b.addInstallFile(rg, "fatbin/roce_gather.fatbin").step);
    }
    return out;
}

fn attachImages(b: *std.Build, m: *std.Build.Module, embedded: ?*const Images) void {
    const opts = b.addOptions();
    opts.addOption(bool, "with_kernels", embedded != null);
    m.addOptions("nemochonk_cuda_options", opts);
    const empty = b.addWriteFiles().add("empty-nemochonk.fatbin", "");
    for (units, 0..) |u, i| {
        const file = if (embedded) |im| im.files[i] else empty;
        m.addAnonymousImport(b.fmt("nemochonk_fatbin_{s}", .{u.key}), .{ .root_source_file = file });
    }
}

pub fn module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    embedded: ?*const Images,
) *std.Build.Module {
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemochonk/cuda_root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "mega_dispatch", .module = @import("mega_dispatch_host.zig").shared(b, target, optimize, cuda) },
        },
    });
    attachImages(b, m, embedded);
    return m;
}

fn serveEngineModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    api: *std.Build.Module,
    embedded: ?*const Images,
) *std.Build.Module {
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemochonk/cuda_serve.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "mega_dispatch", .module = @import("mega_dispatch_host.zig").shared(b, target, optimize, cuda) },
            .{ .name = "engine_api", .module = api },
        },
    });
    attachImages(b, m, embedded);
    return m;
}

fn standaloneCoreStack(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    roce_gather: ?std.Build.LazyPath,
    sm: []const u8,
) struct {
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    tokenizer: *std.Build.Module,
    lanes: *std.Build.Module,
    api: *std.Build.Module,
} {
    // Embed roce_gather in standalone device builds so RoCE RDMA collectives work.
    const cuda_kernels = @import("cuda_kernels.zig");
    const cuda = if (roce_gather) |rg| blk: {
        const empty = b.addWriteFiles().add("empty-cuda-rt.fatbin", "");
        var rt_images: [cuda_kernels.kernels.len]?std.Build.LazyPath = @splat(empty);
        for (cuda_kernels.kernels, &rt_images) |k, *slot| {
            if (std.mem.eql(u8, k.name, "roce_gather")) slot.* = rg;
        }
        break :blk @import("cuda_runtime.zig").runtimeWithTargets(b, target, optimize, &rt_images, null, sm);
    } else @import("cuda_runtime.zig").runtime(b, target, optimize, &.{});
    const tokenizer = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const core = b.createModule(.{
        .root_source_file = b.path("zig/src/core/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    core.addImport("core", core);
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    core.addImport("tokenizer", tokenizer);
    const lanes = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/lanes.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    core.addImport("lanes", lanes);
    const living = b.createModule(.{
        .root_source_file = b.path("zig/src/living/living.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    core.addImport("living", living);
    const api = b.createModule(.{
        .root_source_file = b.path("zig/src/core/engine_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes }},
    });
    return .{ .cuda = cuda, .core = core, .tokenizer = tokenizer, .lanes = lanes, .api = api };
}

fn serverExe(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    build_options_module: *std.Build.Module,
    embedded: ?*const Images,
) *std.Build.Step.Compile {
    const stack = standaloneCoreStack(
        b,
        target,
        optimize,
        if (embedded) |im| im.roce_gather else null,
        if (embedded) |im| im.sm else "121",
    );
    const engine = serveEngineModule(b, target, optimize, stack.cuda, stack.core, stack.lanes, stack.api, embedded);

    const template = b.createModule(.{
        .root_source_file = b.path("zig/src/core/template/template.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const json = b.createModule(.{
        .root_source_file = b.path("zig/src/server/json.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const fixtures = b.createModule(.{
        .root_source_file = b.path("zig/src/families/deepseek_v41/fixtures/serve/fixtures.zig"),
        .target = target,
        .optimize = optimize,
    });
    const dsv41_serve = b.createModule(.{
        .root_source_file = b.path("zig/src/families/deepseek_v41/serve/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "json", .module = json },
            .{ .name = "tokenizer", .module = stack.tokenizer },
            .{ .name = "lanes", .module = stack.lanes },
            .{ .name = "dsv41_serve_fixtures", .module = fixtures },
        },
    });
    const cli = @import("cuda.zig").checkpointCli(b, target, optimize, null, engine, stack.core);

    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = stack.core },
            .{ .name = "engine_api", .module = stack.api },
            .{ .name = "tokenizer", .module = stack.tokenizer },
            .{ .name = "template", .module = template },
            .{ .name = "native_engines", .module = engine },
            .{ .name = "checkpoint_cli", .module = cli },
            .{ .name = "lanes", .module = stack.lanes },
            .{ .name = "living", .module = stack.core.import_table.get("living").? },
            .{ .name = "json", .module = json },
            .{ .name = "dsv41_serve", .module = dsv41_serve },
            .{ .name = "dsv41_chat", .module = dsv41_serve },
            .{ .name = "uocr_chat", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/uocr/chat.zig"), .target = target, .optimize = optimize }) },
            .{ .name = "ernie5_5_chat", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/ernie5_5/chat.zig"), .target = target, .optimize = optimize }) },
            .{ .name = "drama_prompt", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/drama3/prompt.zig"), .target = target, .optimize = optimize }) },
            .{ .name = "zonos_request", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/zonos3/request.zig"), .target = target, .optimize = optimize }) },
        },
    });
    m.addImport("qwen4_release", @import("server.zig").qwen4Release(b, m, target, optimize));
    m.addImport("build_options", build_options_module);
    return b.addExecutable(.{ .name = "tensorfold-nemochonk", .root_module = m });
}

pub fn steps(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    build_options_module: *std.Build.Module,
) void {
    const nvcc = b.option([]const u8, "nemochonk-nvcc", "nvcc compiler for NemoChonk CUDA fatbins");
    const prebuilt = b.option([]const u8, "nemochonk-fatbins", "Prebuilt directory of nc_*.fatbin files");
    const sm = b.option([]const u8, "nemochonk-sm", "SM target for NemoChonk CUDA fatbins (default: 121)") orelse "121";

    const imgs = buildImages(b, nvcc, prebuilt, sm);

    // 1. Standalone parity & benchmark runner: `tf-nemochonk-cuda-check`
    const check_step = b.step("nemochonk-cuda-check", "Build & install tf-nemochonk-cuda-check (parity + benchmarks)");
    if (imgs) |im| {
        const stack = standaloneCoreStack(b, target, optimize, im.roce_gather, im.sm);
        const nc_mod = module(b, target, optimize, stack.cuda, stack.core, stack.lanes, im);
        const check_mod = b.createModule(.{
            .root_source_file = b.path("zig/tests/nemochonk/check_cuda.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "cuda", .module = stack.cuda },
                .{ .name = "core", .module = stack.core },
                .{ .name = "lanes", .module = stack.lanes },
                .{ .name = "nemochonk_cuda", .module = nc_mod },
            },
        });
        const exe = b.addExecutable(.{ .name = "tf-nemochonk-cuda-check", .root_module = check_mod });
        check_step.dependOn(&b.addInstallArtifact(exe, .{}).step);
    } else {
        check_step.dependOn(&b.addFail("nemochonk-cuda-check requires -Dnemochonk-nvcc=PATH or -Dnemochonk-fatbins=DIR").step);
    }

    // 2. Standalone native HTTP server: `tensorfold-nemochonk`
    const serve_step = b.step("nemochonk-cuda-serve", "Build & install tensorfold-nemochonk native CUDA HTTP server");
    if (imgs) |im| {
        const srv = serverExe(b, target, optimize, build_options_module, im);
        serve_step.dependOn(&b.addInstallArtifact(srv, .{}).step);
    } else {
        serve_step.dependOn(&b.addFail("nemochonk-cuda-serve requires -Dnemochonk-nvcc=PATH or -Dnemochonk-fatbins=DIR").step);
    }

    // 3. Host unit tests (no GPU or nvcc required)
    const host_stack = standaloneCoreStack(b, b.graph.host, .Debug, null, "121");
    const host_mod = module(b, b.graph.host, .Debug, host_stack.cuda, host_stack.core, host_stack.lanes, null);
    const host_test = b.addTest(.{ .root_module = host_mod });
    const host_step = b.step("test-nemochonk-cuda-host", "NemoChonk CUDA config & host unit tests without GPU");
    host_step.dependOn(&b.addRunArtifact(host_test).step);
    const serve_host_mod = serveEngineModule(b, b.graph.host, .Debug, host_stack.cuda, host_stack.core, host_stack.lanes, host_stack.api, null);
    const serve_host_test = b.addTest(.{ .root_module = serve_host_mod });
    host_step.dependOn(&b.addRunArtifact(serve_host_test).step);
    @import("nc_route_adaptive_host.zig").steps(b, host_step, host_stack.cuda);
    longGraphSteps(b, host_step);
}

/// Long-context graph replay against eager launches on a recording driver, Debug and ReleaseSafe (no GPU or nvcc).
fn longGraphSteps(b: *std.Build, all: *std.Build.Step) void {
    const step = b.step("test-nemochonk-long-graphs-host", "NemoChonk long-context CUDA graphs replay the eager launches (no GPU)");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const stack = standaloneCoreStack(b, b.graph.host, mode, null, "121");
        const m = b.createModule(.{
            .root_source_file = b.path("zig/src/families/nemochonk/cuda_long_graphs_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{
                .{ .name = "cuda", .module = stack.cuda },
                .{ .name = "core", .module = stack.core },
                .{ .name = "lanes", .module = stack.lanes },
                .{ .name = "mega_dispatch", .module = @import("mega_dispatch_host.zig").shared(b, b.graph.host, mode, stack.cuda) },
            },
        });
        attachImages(b, m, null);
        const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
        step.dependOn(&run.step);
        all.dependOn(&run.step);
    }
}
