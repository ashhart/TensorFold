//! Parakeet's TDT joint: encoder and prediction projections added, ReLU, then the token/duration head.
const std = @import("std");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const Config = cfg.Config;
const Weights = wts.Joint;

pub const Joint = struct {
    c: Config,
    w: *const Weights,

    pub fn init(c: Config, w: *const Weights) Joint {
        return .{ .c = c, .w = w };
    }

    pub fn outputWidth(c: Config) usize {
        return c.vocab + c.durations.len;
    }

    /// `head(ReLU(enc_proj(enc) + pred_proj(pred)))`, [vocab + durations].
    pub fn logits(j: *const Joint, enc: []const f32, pred: []const f32, out: []f32) void {
        const c = j.c;
        const hidden = c.joint_hidden;
        if (enc.len < c.encoder.d or pred.len < c.decoder_hidden or out.len < outputWidth(c)) return;
        for (0..hidden) |o| {
            var v: f64 = @as(f64, j.w.enc_b[o]) + @as(f64, j.w.pred_b[o]);
            for (0..c.encoder.d) |i| v += @as(f64, j.w.enc_w[o * c.encoder.d + i]) * @as(f64, enc[i]);
            for (0..c.decoder_hidden) |i| v += @as(f64, j.w.pred_w[o * c.decoder_hidden + i]) * @as(f64, pred[i]);
            out[o] = @floatCast(@max(v, 0));
        }
        for (0..outputWidth(c)) |o| {
            var v: f64 = @as(f64, j.w.head_b[o]);
            for (0..hidden) |i| v += @as(f64, j.w.head_w[o * hidden + i]) * @as(f64, out[i]);
            out[o] = @floatCast(v);
        }
    }
};

pub const Top = struct { index: usize, margin: f32 };

/// The highest logit and its gap to the second (infinity when there is one entry).
pub fn top2(logits: []const f32) Top {
    if (logits.len == 0) return .{ .index = 0, .margin = std.math.inf(f32) };
    var best: usize = 0;
    var second: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > logits[best]) {
            second = logits[best];
            best = i;
        } else if (i != best and v > second) second = v;
    }
    return .{ .index = best, .margin = if (logits.len == 1) std.math.inf(f32) else logits[best] - second };
}
