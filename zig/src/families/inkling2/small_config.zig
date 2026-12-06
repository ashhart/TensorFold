//! Quant-independent constants baked into the Small Metal attention, routing and scratch pipelines.
const config = @import("config.zig");
const exl3_cfg = @import("exl3_config.zig");

pub fn admit(t: config.Text, why: *config.Why) !void {
    if (t.loop != null) {
        why.set("inkling2 Small expects a non-looped checkpoint (loop_config must be absent)", .{});
        return error.NotInkling2Small;
    }
    if (t.hidden != exl3_cfg.hidden or t.layers != exl3_cfg.layers or t.vocab != exl3_cfg.vocab or
        t.unpadded_vocab != exl3_cfg.vocabulary or t.window != exl3_cfg.local_window or
        t.d_rel != config.d_rel or t.rel_extent != exl3_cfg.local_window or
        (t.log_floor != 8192 and t.log_floor != 128000) or
        t.block != exl3_cfg.block_size or t.experts != exl3_cfg.experts or t.topk != exl3_cfg.topk or
        t.expert_inter != exl3_cfg.intermediate or t.max_context != exl3_cfg.maximum_context)
    {
        why.set("inkling2 Small geometry mismatch: expected 48 layers, hidden 4608, 384 experts, inter 2304", .{});
        return error.UnsupportedInkling2Geometry;
    }
    for ([_]config.Heads{ t.local, t.global }) |h| {
        if (h.q != 48 or h.kv != 8 or h.dim != config.head_dim) {
            why.set("inkling2 Small expects 48 query heads, 8 KV heads, head_dim 128", .{});
            return error.UnsupportedInkling2Geometry;
        }
    }
    if (t.eps != 1e-6 or t.log_alpha != 0.1 or t.qk_clip != 22.627416997969522 or
        t.rel_clip != 8 or t.route_scale != 8 or
        t.logit_cap != 30)
    {
        why.set("inkling2 Small constants differ from the published checkpoint", .{});
        return error.UnsupportedInkling2Constants;
    }
}
