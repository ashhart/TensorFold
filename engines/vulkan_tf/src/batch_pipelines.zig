const buildGdnRecurrenceBatched = @import("batch_gdn.zig").buildGdnRecurrenceBatched;
const buildGdnConv1dBatched = @import("batch_gdn.zig").buildGdnConv1dBatched;
const buildGqaAttnForked = @import("batch_attention.zig").buildGqaAttnForked;
const buildRopeKvWriteForked = @import("batch_rope.zig").buildRopeKvWriteForked;
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const spv = @import("spv.zig");
const cfg_mod = @import("config.zig");
const w_mod = @import("weights.zig");
const model_mod = @import("model.zig");
const kops = @import("kernels_ops.zig");
const samp_mod = @import("sampler.zig");

const Builder = spv.Builder;
const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const Model = model_mod.Model;
const ModelConfig = cfg_mod.ModelConfig;
const ModelWeights = w_mod.ModelWeights;
const LinearWeight = w_mod.LinearWeight;
const NormWeight = w_mod.NormWeight;
const ceilDiv = kops.ceilDiv;

pub const BatchPipelines = struct {
    ctx: *gpu.Context,
    embed: Pipeline = .{},
    mlp_act: Pipeline = .{},
    argmax_f32: Pipeline = .{},
    rms_norm: [3]?Pipeline = .{ null, null, null },
    add_rms_norm: [3]?Pipeline = .{ null, null, null },
    bias_add: ?Pipeline = null,
    logit_softcap: ?Pipeline = null,
    rope_kv_forked: ?Pipeline = null,
    gqa_attn_forked: ?Pipeline = null,
    gdn_conv_single: ?Pipeline = null,
    gdn_rec_single: ?Pipeline = null,
    gdn_conv_batched: ?Pipeline = null,
    gdn_rec_batched: ?Pipeline = null,
    gdn_norm_gate: ?Pipeline = null,

    pub fn compile(a: std.mem.Allocator, ctx: *gpu.Context, c: ModelConfig, w: *const ModelWeights) !BatchPipelines {
        var need_norm: [3]bool = .{ false, false, false };
        var need_bias = false;

        need_norm[@backingInt(w.final_norm.dtype)] = true;
        var has_full = false;
        var has_linear = false;
        for (w.layers) |lw| {
            need_norm[@backingInt(lw.input_norm.dtype)] = true;
            need_norm[@backingInt(lw.post_attn_norm.dtype)] = true;
            if (lw.pre_ff_norm) |n| need_norm[@backingInt(n.dtype)] = true;
            if (lw.post_ff_norm) |n| need_norm[@backingInt(n.dtype)] = true;
            if (lw.kind == .full) {
                has_full = true;
                if (lw.full.q_bias != null or lw.full.k_bias != null or lw.full.v_bias != null) need_bias = true;
            } else if (lw.kind == .linear) {
                has_linear = true;
            }
        }

        const embed_spv = try kops.buildEmbedLookup(a, w.embed.mode);
        defer a.free(embed_spv);
        const mlp_spv = if (c.use_geglu) try kops.buildGeGlu(a) else try kops.buildSwiGlu(a);
        defer a.free(mlp_spv);
        const argmax_spv = try @import("kernels_head.zig").buildArgmaxF32ForCaps(a, ctx.caps);
        defer a.free(argmax_spv);

        var p = BatchPipelines{ .ctx = ctx };
        errdefer p.deinit();
        p.embed = try ctx.createPipeline(embed_spv, "b_embed", false);
        p.mlp_act = try ctx.createPipeline(mlp_spv, "b_mlp_act", false);
        p.argmax_f32 = try ctx.createPipeline(argmax_spv, "b_argmax", false);

        inline for (0..3) |di| {
            if (need_norm[di]) {
                const dt: kops.WeightDType = @fromBackingInt(@intCast(di));
                const r_spv = try kops.buildRmsNorm(a, dt);
                defer a.free(r_spv);
                p.rms_norm[di] = try ctx.createPipeline(r_spv, "b_rms", false);
                const ar_spv = try kops.buildAddRmsNorm(a, dt);
                defer a.free(ar_spv);
                p.add_rms_norm[di] = try ctx.createPipeline(ar_spv, "b_add_rms", false);
            }
        }
        if (need_bias) {
            const bs_spv = try kops.buildBiasAdd(a);
            defer a.free(bs_spv);
            p.bias_add = try ctx.createPipeline(bs_spv, "b_bias", false);
        }
        if (c.final_logit_softcap > 0.0) {
            const sc_spv = try kops.buildLogitSoftcap(a);
            defer a.free(sc_spv);
            p.logit_softcap = try ctx.createPipeline(sc_spv, "b_softcap", false);
        }
        if (has_full) {
            const rk_spv = try buildRopeKvWriteForked(a);
            defer a.free(rk_spv);
            p.rope_kv_forked = try ctx.createPipeline(rk_spv, "b_rope_forked", false);
            const ga_spv = try buildGqaAttnForked(a);
            defer a.free(ga_spv);
            p.gqa_attn_forked = try ctx.createPipeline(ga_spv, "b_gqa_forked", true);
        }
        if (has_linear) {
            const cs_spv = try kops.buildGdnConv1dSilu(a);
            defer a.free(cs_spv);
            p.gdn_conv_single = try ctx.createPipeline(cs_spv, "b_gdn_conv_s", false);
            const rs_spv = try kops.buildGdnRecurrence(a);
            defer a.free(rs_spv);
            p.gdn_rec_single = try ctx.createPipeline(rs_spv, "b_gdn_rec_s", true);
            const cb_spv = try buildGdnConv1dBatched(a);
            defer a.free(cb_spv);
            p.gdn_conv_batched = try ctx.createPipeline(cb_spv, "b_gdn_conv_b", false);
            const rb_spv = try buildGdnRecurrenceBatched(a);
            defer a.free(rb_spv);
            p.gdn_rec_batched = try ctx.createPipeline(rb_spv, "b_gdn_rec_b", true);
            const ng_spv = try kops.buildGdnNormGate(a);
            defer a.free(ng_spv);
            p.gdn_norm_gate = try ctx.createPipeline(ng_spv, "b_gdn_ng", true);
        }
        return p;
    }

    pub fn deinit(self: *BatchPipelines) void {
        self.ctx.destroyPipeline(self.embed);
        self.ctx.destroyPipeline(self.mlp_act);
        self.ctx.destroyPipeline(self.argmax_f32);
        for (self.rms_norm) |opt| if (opt) |x| self.ctx.destroyPipeline(x);
        for (self.add_rms_norm) |opt| if (opt) |x| self.ctx.destroyPipeline(x);
        if (self.bias_add) |x| self.ctx.destroyPipeline(x);
        if (self.logit_softcap) |x| self.ctx.destroyPipeline(x);
        if (self.rope_kv_forked) |x| self.ctx.destroyPipeline(x);
        if (self.gqa_attn_forked) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_conv_single) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_rec_single) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_conv_batched) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_rec_batched) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_norm_gate) |x| self.ctx.destroyPipeline(x);
    }
};
