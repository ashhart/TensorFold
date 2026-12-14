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

    /// head(ReLU(enc_proj + pred_proj)) into out, with the hidden activation in scratch.
    pub fn logits(j: *const Joint, enc: []const f32, pred: []const f32, scratch: []f32, out: []f32) !void {
        const c = j.c;
        const hidden = c.joint_hidden;
        const width = outputWidth(c);
        if (enc.len < c.encoder.d or pred.len < c.decoder_hidden or scratch.len < hidden or out.len < width) return error.JointBufferTooSmall;
        if (j.w.enc_w.len < hidden * c.encoder.d or j.w.enc_b.len < hidden or j.w.pred_w.len < hidden * c.decoder_hidden or j.w.pred_b.len < hidden or j.w.head_w.len < width * hidden or j.w.head_b.len < width) return error.JointWeightsTooSmall;
        for (0..hidden) |o| {
            var v: f64 = @as(f64, j.w.enc_b[o]) + @as(f64, j.w.pred_b[o]);
            for (0..c.encoder.d) |i| v += @as(f64, j.w.enc_w[o * c.encoder.d + i]) * @as(f64, enc[i]);
            for (0..c.decoder_hidden) |i| v += @as(f64, j.w.pred_w[o * c.decoder_hidden + i]) * @as(f64, pred[i]);
            scratch[o] = @floatCast(@max(v, 0));
        }
        for (0..width) |o| {
            var v: f64 = @as(f64, j.w.head_b[o]);
            for (0..hidden) |i| v += @as(f64, j.w.head_w[o * hidden + i]) * @as(f64, scratch[i]);
            out[o] = @floatCast(v);
        }
    }
};
