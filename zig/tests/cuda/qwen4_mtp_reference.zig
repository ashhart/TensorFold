//! Scalar Qwen4 MTP oracle over the selected experts' original split checkpoint tensors.
const std = @import("std");
const F = @import("qwen4").family;
const bf16 = F.mtp_host.bf16;
const float = F.mtp_host.float;
const fp8 = @import("core").quant.fp8;
const e4m3 = @import("contract_release_ref.zig").e4m3;
const hidden = 2048;
const intermediate = 512;

fn rounded(v: f32) f32 {
    return float(bf16(v));
}

fn project(reader: anytype, id: usize, comptime name: []const u8, x: []const u16, out: []u16) !void {
    const mark = if (reader.lazy) reader.checkpoint.lazyMark() else 0;
    defer if (reader.lazy) reader.checkpoint.unmapLazy(mark);

    var buf: [96]u8 = undefined;
    const stem = try std.fmt.bufPrint(&buf, "mtp.layers.0.mlp.experts.{d}." ++ name, .{id});
    const w = try fp8.weight(reader, stem, out.len, x.len, null);
    const scale = try reader.part(stem, fp8.scale_tail);
    const cols = x.len / fp8.block;
    const shape = [_]usize{ out.len / fp8.block, cols };
    if (!scale.is(.f32, &shape) and !scale.is(.bf16, &shape)) return error.UnexpectedTensor;
    var scales: [hidden / fp8.block * (intermediate / fp8.block)]f32 = undefined;
    try fp8.widen(scale, &scales, true);

    // CUDA scales each 128-term FP32 partial dot once. The scalar reduction order can differ from MMA.
    for (out, 0..) |*o, row| {
        var sum: f32 = 0;
        for (0..cols) |col| {
            const start = col * fp8.block;
            const codes = w.bytes[row * x.len + start ..][0..fp8.block];
            var part: f32 = 0;
            for (codes, x[start..][0..fp8.block]) |code, v| {
                const value: f32 = @floatCast(e4m3[code]);
                part += value * float(v);
            }
            sum = @mulAdd(f32, part, scales[row / fp8.block * cols + col], sum);
        }
        o.* = bf16(sum);
    }
}

pub fn mix(reader: anytype, x: []const u16, ids: [8]usize, weights: [8]u16, shared: []const u16, gate: u16, out: []u16) !void {
    if (x.len != hidden or shared.len != hidden or out.len != hidden) return error.Qwen4RouterGeometry;
    var routed: [hidden]f32 = @splat(0);
    for (ids, weights) |id, weight| {
        if (id >= F.moe_contract.experts) return error.Qwen4RouterGeometry;
        var act: [intermediate]u16 = undefined;
        var up: [intermediate]u16 = undefined;
        var down: [hidden]u16 = undefined;
        try project(reader, id, "gate_proj", x, &act);
        try project(reader, id, "up_proj", x, &up);
        for (&act, &up) |*a, u| {
            const g = float(a.*);
            const silu = rounded(g / (1 + @exp(-g)));
            a.* = bf16(silu * float(u));
        }
        try project(reader, id, "down_proj", &act, &down);

        // q4_mix rounds each weighted product before adding it to the FP32 sum in slot order.
        for (&routed, &down) |*sum, d| sum.* += rounded(float(d) * float(weight));
    }
    const sigmoid = rounded(1 / (1 + @exp(-float(gate))));
    for (out, &routed, shared) |*o, sum, s| {
        o.* = bf16(rounded(sum) + rounded(float(s) * sigmoid));
    }
}

/// BF16 router from the source checkpoint, independent of the device view and its projection.
pub fn router(reader: anytype, x: *const [hidden]u16, out: *[256]u16) !void {
    const mark = if (reader.lazy) reader.checkpoint.lazyMark() else 0;
    defer if (reader.lazy) reader.checkpoint.unmapLazy(mark);
    const w = try reader.get("mtp.layers.0.mlp.gate.weight");
    if (!w.is(.bf16, &.{ out.len, hidden })) return error.Qwen4MtpRouterType;
    const words = std.mem.bytesAsSlice(u16, w.bytes);
    for (out, 0..) |*score, i| {
        var sum: f64 = 0;
        for (words[i * hidden ..][0..hidden], x) |a, b| sum += @as(f64, float(a)) * float(b);
        score.* = bf16(@floatCast(sum));
    }
}
