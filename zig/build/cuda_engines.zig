//! The CUDA engines a native server opens (native/cuda.zig) and the family modules they import.
const std = @import("std");

/// canon.zig as its own module. A compilation that also builds cluster.zig must pass this same module in.
pub fn canonModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/cluster/canon.zig"), .target = target, .optimize = optimize });
}

/// The GLM-5.3-Flash CUDA family over the runtime, the core, the lane core, canon's shares, core/heat.zig, engine_api.
pub fn glmCuda(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, heat: *std.Build.Module, api: *std.Build.Module) *std.Build.Module {
    return glmCudaShared(b, target, optimize, cuda, core, lanes, heat, api, canonModule(b, target, optimize), @import("tp.zig").verbsModule(b, target, optimize));
}

/// GLM with the caller's canon and verbs modules, so cluster and fabric in one binary do not root those files twice.
pub fn glmCudaShared(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, heat: *std.Build.Module, api: *std.Build.Module, canon: *std.Build.Module, verbs: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("cuda", cuda);
    m.addImport("core", core);
    m.addImport("canon", canon);
    m.addImport("mesh", @import("mesh.zig").module(b, target, optimize, canon)); // shares declared over that canon
    m.addImport("lanes", lanes);
    m.addImport("heat", heat);
    m.addImport("tp", @import("tp.zig").moduleWith(b, target, optimize, cuda, verbs)); // over the engine's own cuda module
    m.addImport("engine_api", api); // TF_GLM_KV_SHARE's prompt_radix store: family()'s, the server's
    // full GLM-5.3's shape, parsed as the Metal family parses it
    const dsa_config = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm_dsa/config.zig"), .target = target, .optimize = optimize });
    m.addImport("glm_dsa_config", dsa_config);
    return m;
}

/// Qwen3's dense embedding and reranker checkpoints on CUDA: the family module the native server's open dispatches to.
pub fn qwen3Module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, api: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3/qwen3_cuda.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("cuda", cuda);
    m.addImport("core", core);
    m.addImport("lanes", lanes);
    m.addImport("engine_api", api); // the server's engine_api: family's (qwen3_5's), the shared one
    return m;
}

/// The family module's GPU-free host tests, without a GPU; `all` (test-cuda-host and so `test`) runs them.
pub fn qwen3HostTest(b: *std.Build, m: *std.Build.Module, all: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-qwen3-cuda-host", "Qwen3 CUDA host tests: config, folder head, prompt lane and reranker labels (no GPU)").dependOn(&run.step);
    all.dependOn(&run.step);
}

/// LFM2 (d1's decision model) on CUDA: config, weights, kernels and the forward that scores labels.
pub fn lfm2Module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/lfm2/lfm2.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
}

/// Flash Next 80B geometry module (default shape for all existing Flash Next checkpoints and host tests).
pub fn flashnextShape80b(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/shape_80b.zig"), .target = target, .optimize = optimize });
}

/// Flash Next's CUDA family, sharing the maintained runtime and lane core.
pub fn flashnextModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, qwen_vision: *std.Build.Module, api: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_launch.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("flashnext_shape", flashnextShape80b(b, target, optimize));
    m.addImport("cuda", cuda);
    m.addImport("core", core);
    m.addImport("lanes", lanes);
    m.addImport("qwen_vision", qwen_vision);
    m.addImport("living", core.import_table.get("living").?);
    m.addImport("engine_api", api); // its disk image (cuda_disk.zig) names the rows store's types: family()'s, the server's
    return m;
}

/// Qwen4-35B-A3B Flash Next CUDA family (40L, H=2048, 256E/top8, 32V), compiled from the same sources with shape_35b.
pub fn flashnext35bModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, qwen_vision: *std.Build.Module, api: *std.Build.Module) *std.Build.Module {
    const wf = b.addWriteFiles();
    _ = wf.addCopyDirectory(b.path("zig/src/families/flashnext"), "fn35b", .{});
    const shape = b.createModule(.{ .root_source_file = wf.getDirectory().path(b, "fn35b/shape_35b.zig"), .target = target, .optimize = optimize });
    const m = b.createModule(.{ .root_source_file = wf.getDirectory().path(b, "fn35b/cuda_launch.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("flashnext_shape", shape);
    m.addImport("cuda", cuda);
    m.addImport("core", core);
    m.addImport("lanes", lanes);
    m.addImport("qwen_vision", qwen_vision);
    m.addImport("living", core.import_table.get("living").?);
    m.addImport("engine_api", api);
    return m;
}

/// The CUDA engines a native server opens (native/cuda.zig), over the given runtime and families.
pub fn engines(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, nemotron: *std.Build.Module, heat: *std.Build.Module, qwen35: *std.Build.Module, qwen_vision: *std.Build.Module) struct { api: *std.Build.Module, engines: *std.Build.Module, canon: *std.Build.Module, verbs: *std.Build.Module } {
    const api = qwen35.import_table.get("engine_api").?; // family()'s, so the server and qwen3_5 share one
    const canon = canonModule(b, target, optimize);
    const verbs = @import("tp.zig").verbsModule(b, target, optimize);
    const glm = glmCudaShared(b, target, optimize, cuda, core, lanes, heat, api, canon, verbs);
    // --drafter on Flash Next (80B and 35B) runs Qwen's DFlash2 drafter over its own host (families/flashnext/cuda_dflash.zig)
    const flashnext = flashnextModule(b, target, optimize, cuda, core, lanes, qwen_vision, api);
    flashnext.addImport("qwen35", qwen35);
    const flashnext_35b = flashnext35bModule(b, target, optimize, cuda, core, lanes, qwen_vision, api);
    flashnext_35b.addImport("qwen35", qwen35);
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/native/cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "engine_api", .module = api },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "nemotron", .module = nemotron },
            .{ .name = "drama3", .module = @import("drama3_host.zig").module(b, target, optimize, cuda, core) },
            .{ .name = "zonos3", .module = @import("zonos3.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "lfm2", .module = lfm2Module(b, target, optimize, cuda, core) },
            .{ .name = "core", .module = core },
            .{ .name = "tensorfold", .module = core },
            .{ .name = "flashnext", .module = flashnext },
            .{ .name = "flashnext_35b", .module = flashnext_35b },
            .{ .name = "glm_cuda", .module = glm },
            .{ .name = "mesh", .module = glm.import_table.get("mesh").? }, // the launch resolver's, GLM's one instance
            .{ .name = "qwen3_cuda", .module = qwen3Module(b, target, optimize, cuda, core, lanes, api) },
            .{ .name = "minimax_m3_cuda", .module = @import("minimax_cuda.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "qwen35", .module = qwen35 },
            .{ .name = "kolibri1", .module = @import("kolibri.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "gemma4_cuda", .module = @import("gemma4_cuda.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "spark25", .module = @import("spark25.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "lfm2_moe_cuda", .module = @import("lfm2_moe_cuda.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "inkling2", .module = @import("inkling2.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "lfm3_cuda", .module = @import("lfm3_cuda.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "dory", .module = @import("dory.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "dots_mocr_cuda", .module = @import("dots_mocr_cuda.zig").module(b, target, optimize, cuda, core, lanes, @import("cuda_dense.zig").module(b, target, optimize, cuda, core, lanes)) },
            .{ .name = "muse_spark", .module = @import("muse.zig").moduleOver(b, target, optimize, cuda, core, lanes, @import("tp.zig").moduleWith(b, target, optimize, cuda, verbs)) },
            .{ .name = "hy4_flash_fp8", .module = @import("hy4_flash_fp8.zig").moduleShared(b, target, optimize, cuda, core, lanes, @import("tp.zig").moduleWith(b, target, optimize, cuda, verbs), api) },
            .{ .name = "ricursive_cuda", .module = @import("ricursive_cuda.zig").module(b, target, optimize, cuda, core, lanes) },
        },
    });
    mod.addImport("qwen4", @import("qwen4.zig").module(b, target, optimize, core));
    // MOSS-Image's picture host: the family module (denoiser, encoder, decoder, noise, schedule, PNG) and tokenizer
    mod.addImport("moss_image", b.createModule(.{ .root_source_file = b.path("zig/src/families/moss_image/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } }));
    mod.addImport("tokenizer", core.import_table.get("tokenizer").?);
    return .{ .api = api, .engines = mod, .canon = canon, .verbs = verbs };
}

/// Propagate post-build wired imports (`sys`, `flashnext_memory`, `bf16_round`, ...) into generated `flashnext_35b` modules.
pub fn wire35b(b: *std.Build) void {
    const Walk = struct {
        b: *std.Build,
        seen_s: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty,
        seen_m: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty,
        fn step(w: *@This(), s: *std.Build.Step) void {
            if ((w.seen_s.getOrPut(w.b.allocator, s) catch @panic("OOM")).found_existing) return;
            if (s.cast(std.Build.Step.Compile)) |c| w.mod(c.root_module);
            for (s.dependencies.items) |dep| w.step(dep);
        }
        fn mod(w: *@This(), p: *std.Build.Module) void {
            if ((w.seen_m.getOrPut(w.b.allocator, p) catch @panic("OOM")).found_existing) return;
            for (p.import_table.values()) |child| {
                const is_gen = if (child.root_source_file) |r| r == .generated else false;
                if (is_gen and child.import_table.contains("flashnext_shape")) {
                    const donor = if (p.import_table.get("flashnext")) |f| (if (f != child) f else p) else p;
                    var it = donor.import_table.iterator();
                    while (it.next()) |e| {
                        if (!child.import_table.contains(e.key_ptr.*)) child.addImport(e.key_ptr.*, e.value_ptr.*);
                    }
                }
                w.mod(child);
            }
        }
    };
    var w: Walk = .{ .b = b };
    for (b.top_level_steps.values()) |top| w.step(&top.step);
}
