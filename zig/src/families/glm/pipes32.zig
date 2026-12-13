//! Opt-in float32 activation pipelines for GLM-5.3-Flash: lazy compilation, precise math, limits and source hash.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const layout_salt = "glm-metal-f32-act-v1";

pub const SourceGroup = struct {
    name: []const u8,
    text: []const u8,
    precise: bool = true,
};

pub const source_groups = [_]SourceGroup{
    .{ .name = "glm32_linear", .text = sources.glm32_linear },
    .{ .name = "glm32_hc", .text = sources.glm32_hc },
    .{ .name = "glm32_kda", .text = sources.glm32_kda },
    .{ .name = "glm32_mla", .text = sources.glm32_mla },
    .{ .name = "glm32_draw", .text = sources.glm32_draw },
};

pub const PipeSpec = struct {
    group: usize,
    name: [:0]const u8,
    field: []const u8,
    min_threads: usize,
};

pub const specs = [_]PipeSpec{
    .{ .group = 0, .name = "glm32_embed_f32", .field = "embed", .min_threads = 128 },
    .{ .group = 0, .name = "glm32_rms_f32", .field = "rms", .min_threads = 256 },
    .{ .group = 0, .name = "glm32_add_f32", .field = "add", .min_threads = 256 },
    .{ .group = 0, .name = "glm32_swiglu_f32", .field = "swiglu", .min_threads = 256 },
    .{ .group = 0, .name = "glm32_affine_dense_f32", .field = "affine_dense", .min_threads = 128 },
    .{ .group = 0, .name = "glm32_bf16_dense_f32", .field = "bf16_dense", .min_threads = 128 },
    .{ .group = 0, .name = "glm32_moe_gateup_f32", .field = "moe_gateup", .min_threads = 128 },
    .{ .group = 0, .name = "glm32_moe_down_f32", .field = "moe_down", .min_threads = 128 },
    .{ .group = 0, .name = "glm32_moe_combine_f32", .field = "moe_combine", .min_threads = 256 },
    .{ .group = 1, .name = "glm32_streams_f32", .field = "streams", .min_threads = 256 },
    .{ .group = 1, .name = "glm32_stream_mean_f32", .field = "stream_mean", .min_threads = 256 },
    .{ .group = 1, .name = "glm32_hc_expand_f32", .field = "hc_expand", .min_threads = 256 },
    .{ .group = 1, .name = "glm32_hc_mix_f32", .field = "hc_mix", .min_threads = 256 },
    .{ .group = 1, .name = "glm32_hc_split_f32", .field = "hc_split", .min_threads = 256 },
    .{ .group = 2, .name = "glm32_kda_step_f32", .field = "kda_step", .min_threads = 256 },
    .{ .group = 3, .name = "glm32_mla_norms_f32", .field = "mla_norms", .min_threads = 256 },
    .{ .group = 3, .name = "glm32_scale_f32", .field = "scale", .min_threads = 256 },
    .{ .group = 3, .name = "glm32_pool_f32", .field = "pool", .min_threads = 128 },
    .{ .group = 3, .name = "glm32_absorb_kvb_f32", .field = "absorb_kvb", .min_threads = 128 },
    .{ .group = 3, .name = "glm32_unabsorb_kvb_f32", .field = "unabsorb_kvb", .min_threads = 128 },
    .{ .group = 3, .name = "glm32_per_head_affine_f32", .field = "per_head_affine", .min_threads = 128 },
    .{ .group = 3, .name = "glm32_index_scores_f32", .field = "index_scores", .min_threads = 128 },
    .{ .group = 3, .name = "glm32_mla_scores_f32", .field = "mla_scores", .min_threads = 128 },
    .{ .group = 3, .name = "glm32_mla_softmax_values_f32", .field = "mla_softmax_values", .min_threads = 256 },
    .{ .group = 4, .name = "glm32_router_logits_f32", .field = "router_logits", .min_threads = 128 },
    .{ .group = 4, .name = "glm32_route_select_f32", .field = "route_select", .min_threads = 32 },
    .{ .group = 4, .name = "glm32_grammar_mask_f32", .field = "grammar_mask", .min_threads = 256 },
    .{ .group = 4, .name = "glm32_argmax_f32", .field = "argmax", .min_threads = 256 },
};

pub fn compileOptions() mtl.CompileOptions {
    var opts = if (@hasDecl(mtl, "mlx")) mtl.mlx() else mtl.CompileOptions.mlx();
    opts.math_functions = .precise;
    return opts;
}

/// Deterministic source and layout digest folded exclusively into f32 instances' `source_hash`.
pub fn sourceHash() u64 {
    var h = std.hash.Wyhash.init(0x3266_474c);
    h.update(layout_salt);
    h.update("precise");
    for (source_groups) |g| {
        h.update(g.name);
        h.update(g.text);
    }
    h.update(sources.nemotron_sample);
    return h.final();
}

/// Register the five float32 source groups in runtime source inventory and contract loaders.
pub fn visitSources(visitor: anytype) !void {
    const V = @TypeOf(visitor.*);
    const opts = compileOptions();
    for (source_groups) |g| {
        if (@hasDecl(V, "addFrom")) {
            try visitor.addFrom("glm", g.name, &.{g.text}, g.text, opts);
        } else {
            try visitor.rawFrom("glm", g.name, &.{g.text}, g.text);
        }
    }
}

pub const Pipes = struct {
    hash: u64,
    embed: mtl.Pipeline,
    rms: mtl.Pipeline,
    add: mtl.Pipeline,
    swiglu: mtl.Pipeline,
    affine_dense: mtl.Pipeline,
    bf16_dense: mtl.Pipeline,
    moe_gateup: mtl.Pipeline,
    moe_down: mtl.Pipeline,
    moe_combine: mtl.Pipeline,
    streams: mtl.Pipeline,
    stream_mean: mtl.Pipeline,
    hc_expand: mtl.Pipeline,
    hc_mix: mtl.Pipeline,
    hc_split: mtl.Pipeline,
    kda_step: mtl.Pipeline,
    mla_norms: mtl.Pipeline,
    scale: mtl.Pipeline,
    pool: mtl.Pipeline,
    absorb_kvb: mtl.Pipeline,
    unabsorb_kvb: mtl.Pipeline,
    per_head_affine: mtl.Pipeline,
    index_scores: mtl.Pipeline,
    mla_scores: mtl.Pipeline,
    mla_softmax_values: mtl.Pipeline,
    router_logits: mtl.Pipeline,
    route_select: mtl.Pipeline,
    grammar_mask: mtl.Pipeline,
    argmax: mtl.Pipeline,
    sample_f32: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipes {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const opts = compileOptions();
        var libs: [source_groups.len]?mtl.Library = @splat(null);
        defer for (libs) |ml| if (ml) |l| l.deinit();
        for (source_groups, 0..) |g, gi| {
            libs[gi] = try mtl.Library.fromSource(device, g.text, opts);
        }
        const sample_lib = try mtl.Library.fromSource(device, sources.nemotron_sample, mtl.CompileOptions.mlx());
        defer sample_lib.deinit();
        var out: Pipes = undefined;
        out.hash = sourceHash();
        var built: [specs.len + 1]?mtl.Pipeline = @splat(null);
        errdefer for (built) |mp| if (mp) |p| p.deinit();
        inline for (specs, 0..) |s, si| {
            const p = try mtl.Pipeline.init(device, libs[s.group].?, s.name, false);
            built[si] = p;
            if (p.maxThreads() < s.min_threads) return error.PipelineThreadLimit;
            @field(out, s.field) = p;
        }
        const sp = try mtl.Pipeline.init(device, sample_lib, "tf_sample_full_f32", false);
        built[specs.len] = sp;
        if (sp.maxThreads() < 1024) return error.PipelineThreadLimit;
        out.sample_f32 = sp;
        return out;
    }

    pub fn deinit(p: *Pipes) void {
        const info = @typeInfo(Pipes).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            if (T == mtl.Pipeline) @field(p, name).deinit();
        }
    }
};
