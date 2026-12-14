//! The fp32 alignment heads: word timestamps (CTC) from one encoder block, word boundaries from another and the mels.
const std = @import("std");
const cfg = @import("config.zig");
const ops = @import("ops.zig");
const wts = @import("weights.zig");
const Config = cfg.Config;

/// [frames, alignment vocab] fp32 logits of the CTC head over the word_timestamp_layer block's output.
pub fn timestampLogits(a: std.mem.Allocator, c: Config, w: *const wts.Weights, tap: []const f32, frames: usize) ![]f32 {
    const v = c.alignment.vocab;
    if (tap.len != frames * c.encoder.hidden) return error.BadTapShape;
    const out = try a.alloc(f32, frames * v);
    ops.linear(.f32, out, tap, w.alignment.ctc.w, w.alignment.ctc.b, frames, v, c.encoder.hidden);
    return out;
}

/// Conv1d over rows [n, ic], weight [oc, ic, k], 'same' with `dilation`: one fp32 store per output.
fn conv1d(out: []f32, x: []const f32, w: wts.Linear, n: usize, ic: usize, oc: usize, k: usize, dilation: usize) void {
    const pad = dilation * (k / 2);
    for (0..n) |i| for (0..oc) |o| {
        var acc: f64 = 0;
        for (0..k) |tap| {
            const at = i + tap * dilation;
            if (at < pad or at - pad >= n) continue;
            const row = x[(at - pad) * ic ..][0..ic];
            for (row, 0..) |xv, ci| acc += @as(f64, xv) * @as(f64, w.w[(o * ic + ci) * k + tap]);
        }
        if (w.b) |b| acc += b[o];
        out[i * oc + o] = ops.r32(acc);
    };
}

/// One-group GroupNorm in place: with `valid`, masked statistics stored fp32 step by step; without, torch's fused one.
fn groupNorm(x: []f32, weight: []const f32, bias: []const f32, n: usize, width: usize, valid: ?usize) void {
    const m = valid orelse n;
    const count: f64 = @floatFromInt(m * width);
    var sum: f64 = 0;
    for (x[0 .. m * width]) |v| sum += v;
    const mean64 = sum / count;
    var sq: f64 = 0;
    for (x[0 .. m * width]) |v| sq += (v - mean64) * (v - mean64);
    const var64 = sq / count;
    const eps: f64 = @as(f32, @floatCast(cfg.group_norm_eps));
    if (valid == null) {
        const inv = 1.0 / @sqrt(var64 + eps);
        for (0..n) |i| for (0..width) |ch| {
            const v = &x[i * width + ch];
            v.* = ops.r32((v.* - mean64) * inv * weight[ch] + bias[ch]);
        };
        return;
    }
    const mean = ops.r32(mean64);
    const den = ops.r32(@sqrt(@as(f64, ops.r32(@as(f64, ops.r32(var64)) + eps))));
    for (0..n) |i| for (0..width) |ch| {
        const v = &x[i * width + ch];
        const centered = ops.r32(@as(f64, v.*) - mean);
        const normed = ops.r32(@as(f64, centered) / den);
        const affine = ops.add(.f32, ops.mul(.f32, normed, weight[ch]), bias[ch]);
        v.* = affine * @as(f32, if (i < m) 1 else 0);
    };
}

/// Word-start and word-end logits [mel_frames, 2] from the boundary block's `tap`, the model's mels and mask ones.
pub fn boundaryLogits(a: std.mem.Allocator, c: Config, w: *const wts.Weights, tap: []const f32, frames: usize, mel: []const f32, mel_frames: usize, valid: ?usize) ![]f32 {
    const al = c.alignment;
    const hw = al.hidden;
    const f = c.encoder.sub_factor;
    if (tap.len != frames * c.encoder.hidden) return error.BadTapShape;
    if (mel.len != mel_frames * c.encoder.mels or mel_frames == 0) return error.BadMelShape;
    if (valid) |m| if (m == 0 or m > mel_frames) return error.BadMask;
    const proj = try a.alloc(f32, frames * hw);
    defer a.free(proj);
    ops.linear(.f32, proj, tap, w.alignment.enc_proj.w, w.alignment.enc_proj.b, frames, hw, c.encoder.hidden);
    const x = try a.alloc(f32, mel_frames * hw);
    defer a.free(x);
    // each encoder frame spreads over `f` spectrogram frames with its subframe embedding, zero-padded or cut
    for (0..mel_frames) |i| for (0..hw) |ch| {
        const t = i / f;
        x[i * hw + ch] = if (t < frames) ops.add(.f32, proj[t * hw + ch], w.alignment.subframe[(i % f) * hw + ch]) else 0;
    };
    const melp = try a.alloc(f32, mel_frames * hw);
    defer a.free(melp);
    conv1d(melp, mel, w.alignment.mel_proj, mel_frames, c.encoder.mels, hw, 5, 1);
    for (x, melp) |*p, q| p.* = ops.add(.f32, p.*, q);
    const h = try a.alloc(f32, mel_frames * hw);
    defer a.free(h);
    const h2 = try a.alloc(f32, mel_frames * hw);
    defer a.free(h2);
    for (w.alignment.blocks[0..al.blocks], al.dilations[0..al.blocks]) |b, dil| {
        @memcpy(h, x);
        groupNorm(h, b.norm_w, b.norm_b, mel_frames, hw, valid);
        conv1d(h2, h, b.conv, mel_frames, hw, hw, al.kernel, dil);
        for (h2) |*v| v.* = ops.gelu32(v.*);
        ops.linear(.f32, h, h2, b.pointwise.w, b.pointwise.b, mel_frames, hw, hw);
        for (x, h) |*p, q| p.* = ops.add(.f32, p.*, q);
    }
    const out = try a.alloc(f32, mel_frames * 2);
    ops.linear(.f32, out, x, w.alignment.classifier.w, w.alignment.classifier.b, mel_frames, 2, hw);
    if (valid) |m| for (out[m * 2 ..]) |*v| {
        v.* *= 0;
    };
    return out;
}
