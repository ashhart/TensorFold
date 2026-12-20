//! Pure Inkling 2 Mini glue launch shapes and independent FP64 arithmetic.
const std = @import("std");
const base = @import("inkling2_glue_plan");

pub const hidden = 2304;
pub const expert_count = 128;
pub const intermediate = 1152;
pub const top_k = 8;
pub const ar_scale: f64 = @as(f32, @bitCast(@as(u32, 0x3caaaaab)));

pub const Kind = enum {
    embed_norm,
    ar,
    ar_bf16,
    conv_static,
    conv_dynamic,
    conv_dynamic_segs,
    router,
    swiglu,
    logits,
    argmax,
    expert_pick,
    expert_combine,

    pub fn symbol(k: Kind) []const u8 {
        return switch (k) {
            .embed_norm => "tf_inkling2_embed_norm",
            .ar => "tf_inkling2_ar",
            .ar_bf16 => "tf_inkling2_ar_bf16",
            .conv_static => "tf_inkling2_conv_static",
            .conv_dynamic => "tf_inkling2_conv_dynamic",
            .conv_dynamic_segs => "tf_inkling2_conv_dynamic_segs",
            .router => "tf_inkling2_router",
            .swiglu => "tf_inkling2_swiglu",
            .logits => "tf_inkling2_logits",
            .argmax => "tf_inkling2_reduce_argmax",
            .expert_pick => "tf_inkling2_expert_pick",
            .expert_combine => "tf_inkling2_expert_combine",
        };
    }
    pub fn label(k: Kind) []const u8 {
        return switch (k) {
            .embed_norm => "metal inkling2 glue embed_norm tf_inkling2_embed_norm",
            .ar => "metal inkling2 glue ar tf_inkling2_ar",
            .ar_bf16 => "metal inkling2 glue ar_bf16 tf_inkling2_ar_bf16",
            .conv_static => "metal inkling2 glue conv_static tf_inkling2_conv_static",
            .conv_dynamic => "metal inkling2 glue conv_dynamic tf_inkling2_conv_dynamic",
            .conv_dynamic_segs => "metal inkling2 glue conv_dynamic_segs tf_inkling2_conv_dynamic_segs",
            .router => "metal inkling2 glue router tf_inkling2_router",
            .swiglu => "metal inkling2 glue swiglu tf_inkling2_swiglu",
            .logits => "metal inkling2 glue logits tf_inkling2_logits",
            .argmax => "metal inkling2 glue argmax tf_inkling2_reduce_argmax",
            .expert_pick => "metal inkling2 glue expert_pick tf_inkling2_expert_pick",
            .expert_combine => "metal inkling2 glue expert_combine tf_inkling2_expert_combine",
        };
    }
};

pub const Call = struct { rows: usize, n: usize, k: usize };
pub fn valid(kind: Kind, c: Call) bool {
    const key_depth: usize = if (kind == .expert_combine) top_k else 4;
    const max_width: usize = if (kind == .conv_dynamic or kind == .conv_dynamic_segs) 1024 else hidden;
    if (c.rows == 0 or c.rows > 4096) return false;
    return switch (kind) {
        .embed_norm => c.k == hidden and c.n == hidden,
        .router => c.k == hidden and c.n == top_k,
        .logits, .argmax => c.k == hidden and c.n > 0 and c.n <= 200058,
        .ar, .ar_bf16 => c.k == hidden and c.n == hidden and c.rows >= 2 and c.rows <= 5,
        .conv_static, .conv_dynamic, .conv_dynamic_segs, .expert_combine => c.k == key_depth and c.n > 0 and c.n <= max_width,
        .swiglu => c.k == 2 and c.n > 0 and c.n <= intermediate,
        .expert_pick => c.k == top_k and c.n > 0 and c.n <= hidden,
    };
}
pub fn count(kind: Kind, c: Call) usize {
    if (kind == .argmax) return c.rows;
    const copies: usize = if (kind == .expert_pick) top_k else 1;
    return c.rows * c.n * copies;
}

pub const roundBf16 = base.roundBf16;
pub const cap = base.cap;
pub const sigmoid = base.sigmoid;
pub const embedValue = base.embedValue;
pub const ArAccum = base.ArAccum;
pub const ArOrder = base.ArOrder;
pub const ArSum = base.ArSum;
pub const arSourceSquares = base.arSourceSquares;
pub const blockInvRmsIn = base.blockInvRmsIn;
pub const blockInvRms = base.blockInvRms;
pub const arQueryDot = base.arQueryDot;
pub const blockResidualIn = base.blockResidualIn;
pub const blockResidual = base.blockResidual;
pub const staticConv = base.staticConv;
pub const dynamicConv = base.dynamicConv;
pub const Route = base.Route;
pub const route = base.route;
pub const swiglu = base.swiglu;
pub const logit = base.logit;
pub const combine = base.combine;
pub const pick = base.pick;
pub const argmax = base.argmax;
