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
    // GLM-5.4's looped MLA image (cuda_loop_kernels.zig), outside the pinned cuda/kernels.zig
    m.addImport("kernel_options", cuda.import_table.get("kernel_options").?);
    if (cuda.import_table.get("fatbin_glm_loop_mla")) |img| m.addImport("fatbin_glm_loop_mla", img) else m.addAnonymousImport("fatbin_glm_loop_mla", .{ .root_source_file = b.addWriteFiles().add("glm_loop_mla.fatbin", "") });
    if (cuda.import_table.get("fatbin_glm_kv_ranks")) |img| m.addImport("fatbin_glm_kv_ranks", img) else m.addAnonymousImport("fatbin_glm_kv_ranks", .{ .root_source_file = b.addWriteFiles().add("glm_kv_ranks.fatbin", "") });
    return m;
}

/// Qwen3's dense embedding and reranker checkpoints on CUDA: the family module the native server's open dispatches to.
pub fn qwen3Module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, api: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3/qwen3_cuda.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("cuda", cuda);
    m.addImport("core", core);
    m.addImport("tp_kernel", @import("tp.zig").mailboxModule(b));
    m.addImport("lanes", lanes);
    m.addImport("engine_api", api); // the server's engine_api: family's (qwen3_5's), the shared one
    return m;
}

/// The family module's GPU-free host tests, without a GPU; `all` (test-cuda-host and so `test`) runs them.
pub fn qwen3HostTest(b: *std.Build, m: *std.Build.Module, all: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-qwen3-cuda-host", "Qwen3 CUDA host tests: config, folder head, prompt lane and reranker labels (no GPU)").dependOn(&run.step);
    const bias_host = b.step("test-qwen3-bias-host", "Qwen3 Metal bias refusal, single-layer KV and shared config on Linux");
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        const root = b.createModule(.{ .root_source_file = b.path("zig/qwen3_bias_host.zig"), .target = b.graph.host, .optimize = mode, .imports = &.{.{ .name = "metal", .module = metal }} });
        bias_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Qwen3"} })).step);
    }
    all.dependOn(bias_host);
    const compile = b.addObject(.{ .name = "qwen3-cuda-bias", .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen3_bias_compile.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen", .module = m }, .{ .name = "backend", .module = m.import_table.get("cuda").? } } }) });
    b.step("check-qwen3-cuda-bias-host", "Compile production Qwen3 CUDA loaders and forwards without execution").dependOn(&compile.step);
    all.dependOn(&compile.step);

    all.dependOn(&run.step);
}

/// The Ling-3.1-flash CUDA family over the runtime, the core, the lane core and the GLM kernels it reuses.
pub fn lingCuda(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, glm: *std.Build.Module, qwen_vision: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/ling/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true });
    for ([_]struct { []const u8, *std.Build.Module }{ .{ "glm_cuda", glm }, .{ "cuda", cuda }, .{ "core", core }, .{ "lanes", lanes }, .{ "qwen_vision", qwen_vision } }) |x| m.addImport(x[0], x[1]);
    m.addImport("kernel_options", cuda.import_table.get("kernel_options").?);
    for ([_][]const u8{ "fatbin_ling_glue", "fatbin_ling_act" }) |key| if (cuda.import_table.get(key)) |img| m.addImport(key, img);
    // its disk image names the rows store's types: GLM's, the server's
    m.addImport("engine_api", glm.import_table.get("engine_api").?);
    return m;
}

/// test-ling: Ling-3.1-flash's CUDA family on the host (loader, graph, engine, lanes and routing; no GPU work).
pub fn lingHost(b: *std.Build, host: std.Build.ResolvedTarget, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, glm: *std.Build.Module, qwen_vision: *std.Build.Module, step: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = lingCuda(b, host, .debug, cuda, core, lanes, glm, qwen_vision) }));
    step.dependOn(&run.step);
    b.step("test-ling", "Ling-3.1-flash's CUDA family on the host: loader, graph, engine and lanes compile, no GPU work").dependOn(&run.step);
}

/// LFM2 (d1's decision model) on CUDA: config, weights, kernels and the forward that scores labels.
pub fn lfm2Module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/lfm2/lfm2.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
}

/// Nemotron 3.5 Decision on CUDA: config, weights, kernels and the bidirectional read that scores its codes.
pub fn nemotronDecisionModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/nemotron_decision/nemotron_decision.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
}

/// Unlimited-OCR-2 on CUDA, rooted at zig/src to share the Metal family's host files.
pub fn uocrCuda(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/uocr_cuda.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("cuda", cuda);
    m.addImport("core", core);
    m.addImport("lanes", lanes);
    return m;
}

/// Flash Next's CUDA family, sharing the maintained runtime and lane core.
pub fn flashnextModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, qwen_vision: *std.Build.Module, api: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_launch.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("cuda", cuda);
    m.addImport("core", core);
    m.addImport("lanes", lanes);
    m.addImport("qwen_vision", qwen_vision);
    m.addImport("living", core.import_table.get("living").?);
    m.addImport("engine_api", api); // its disk image (cuda_disk.zig) names the rows store's types: family()'s, the server's
    return m;
}

/// The CUDA engines a native server opens (native/cuda.zig), over the given runtime and families.
pub fn engines(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, nemotron: *std.Build.Module, heat: *std.Build.Module, qwen35: *std.Build.Module, qwen_vision: *std.Build.Module) struct { api: *std.Build.Module, engines: *std.Build.Module, canon: *std.Build.Module, verbs: *std.Build.Module, fabric: *std.Build.Module } {
    const api = qwen35.import_table.get("engine_api").?; // family()'s, so the server and qwen3_5 share one
    const canon = canonModule(b, target, optimize);
    const qwen4 = @import("qwen4.zig").module(b, target, optimize, core, api);
    @import("qwen_contract.zig").q4wide(b, qwen4, cuda);
    const dense = nemotron.import_table.get("cuda_dense").?; // family()'s: a file belongs to one module of a build
    qwen4.addImport("qwen27_dflash", dense.import_table.get("dflash").?);
    const verbs = @import("tp.zig").verbsModule(b, target, optimize);
    const glm = glmCudaShared(b, target, optimize, cuda, core, lanes, heat, api, canon, verbs);
    // the hand-off's producer (#1594 step 2b) and the cluster commands share this one module (one file, one module)
    const fabric = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = target, .optimize = optimize, .link_libc = true });
    fabric.addImport("verbs", verbs);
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
            .{ .name = "nemotron_decision", .module = nemotronDecisionModule(b, target, optimize, cuda, core) },
            .{ .name = "core", .module = core },
            .{ .name = "tensorfold", .module = core },
            .{ .name = "flashnext", .module = flashnextModule(b, target, optimize, cuda, core, lanes, qwen_vision, api) },
            .{ .name = "glm_cuda", .module = glm },
            .{ .name = "mesh", .module = glm.import_table.get("mesh").? }, // the launch resolver's, GLM's one instance
            .{ .name = "qwen3_cuda", .module = qwen3Module(b, target, optimize, cuda, core, lanes, api) },
            .{ .name = "minimax_m3_cuda", .module = @import("minimax_cuda.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "ling_cuda", .module = lingCuda(b, target, optimize, cuda, core, lanes, glm, qwen_vision) },
            .{ .name = "qwen35", .module = qwen35 },
            .{ .name = "kolibri1", .module = @import("kolibri.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "gemma4_cuda", .module = @import("gemma4_cuda.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "spark25", .module = @import("spark25.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "lfm2_moe_cuda", .module = @import("lfm2_moe_cuda.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "inkling2", .module = @import("inkling2.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "lfm3_cuda", .module = @import("lfm3_cuda.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "dory", .module = @import("dory.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "nanbeige43_cuda", .module = @import("nanbeige43_cuda.zig").module(b, target, optimize, cuda, core, lanes, dense) },
            .{ .name = "dots_mocr_cuda", .module = @import("dots_mocr_cuda.zig").module(b, target, optimize, cuda, core, lanes, dense) },
            .{ .name = "muse_spark", .module = @import("muse.zig").moduleOver(b, target, optimize, cuda, core, lanes, @import("tp.zig").moduleWith(b, target, optimize, cuda, verbs)) },
            .{ .name = "hy4_flash_fp8", .module = @import("hy4_flash_fp8.zig").moduleShared(b, target, optimize, cuda, core, lanes, @import("tp.zig").moduleWith(b, target, optimize, cuda, verbs), api) },
            .{ .name = "ricursive_cuda", .module = @import("ricursive_cuda.zig").module(b, target, optimize, cuda, core, lanes) },
            .{ .name = "ernie5_5_cuda", .module = @import("ernie5_5_cuda.zig").served(b, target, optimize, cuda, core, lanes, api, @import("tp.zig").moduleWith(b, target, optimize, cuda, verbs)) },
            .{ .name = "muse_glimmer_cuda", .module = @import("muse_glimmer_cuda.zig").nativeModule(b, target, optimize, cuda, core, lanes) },
            .{ .name = "uocr_cuda", .module = uocrCuda(b, target, optimize, cuda, core, lanes) },
            // Clef-2 at --tp 2|4: the decision split's rank session
            .{ .name = "tp", .module = @import("tp.zig").moduleWith(b, target, optimize, cuda, verbs) },
        },
    });
    mod.addImport("dspark_options", cuda.import_table.get("dspark_options") orelse b.addOptions().createModule());
    mod.addImport("qwen4", qwen4);
    // MOSS-Image's picture host: the family module (denoiser, encoder, decoder, noise, schedule, PNG) and tokenizer
    const tok_mod = core.import_table.get("tokenizer").?;
    const diff_mod = @import("diffusion_cuda.zig").module(b, target, optimize, cuda);
    mod.addImport("diffusion_cuda", diff_mod);
    mod.addImport("moss_image", b.createModule(.{ .root_source_file = b.path("zig/src/families/moss_image/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } }));
    mod.addImport("ideogram46", b.createModule(.{ .root_source_file = b.path("zig/src/families/ideogram46/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "tokenizer", .module = tok_mod }, .{ .name = "diffusion_cuda", .module = diff_mod } } }));
    mod.addImport("qwen_image", b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen_image/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "tokenizer", .module = tok_mod }, .{ .name = "diffusion_cuda", .module = diff_mod } } }));
    const tfvideo_shim = b.createModule(.{
        .root_source_file = b.addWriteFiles().add("tfvideo_shim.zig",
            \\const tv = @import("engine_api").tfvideo;
            \\pub const Encoder = tv.Encoder;
            \\pub const EncoderOptions = tv.EncoderOptions;
            \\pub const AudioOptions = tv.AudioOptions;
            \\pub const Container = tv.Container;
            \\pub const EncError = tv.EncError;
            \\pub const Video = tv.Video;
            \\pub const version = tv.version;
            \\
        ),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "engine_api", .module = api }},
    });
    mod.addImport("ltx2_cuda", b.createModule(.{
        .root_source_file = b.path("zig/src/families/ltx2/cuda_pipeline.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "tokenizer", .module = tok_mod },
            .{ .name = "tfvideo", .module = tfvideo_shim },
            .{ .name = "diffusion_cuda", .module = diff_mod },
        },
    }));
    mod.addImport("tokenizer", core.import_table.get("tokenizer").?);
    mod.addImport("fabric", fabric);
    return .{ .api = api, .engines = mod, .canon = canon, .verbs = verbs, .fabric = fabric };
}
