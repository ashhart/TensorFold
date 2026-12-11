//! Looped Qwen3.8 adapter folding on the host: pass gates summed, LoRA matrices laid out as the kernels read them.
const std = @import("std");
const schedule = @import("looped_schedule.zig");

pub const Rows = schedule.Rows;

/// The BF16 a `.to(torch.bfloat16)` gives: round to nearest even, NaN kept.
pub fn bf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if (bits & 0x7f800000 == 0x7f800000 and bits & 0x007fffff != 0) return @intCast((bits >> 16) | 0x0040);
    return @intCast((bits +% (0x7fff + ((bits >> 16) & 1))) >> 16);
}

/// `base + pass_table[rows.pass] + rem_table[rows.rem]` in that order, for tables of `base.len` columns.
pub fn gate(base: []const f32, pass_table: []const f32, rem_table: []const f32, rows: Rows, out: []f32) void {
    @setFloatMode(.strict);
    const n = base.len;
    for (out[0..n], base, 0..) |*o, b, i| o.* = b + pass_table[rows.pass * n + i] + rem_table[rows.rem * n + i];
}

/// The workspace entry's two gate vectors for one pass: `tanh` of the state gate, the mix gate as it is.
pub fn entryGates(state: [3][]const f32, mix: [3][]const f32, rows: Rows, gs: []f32, gm: []f32) void {
    gate(state[0], state[1], state[2], rows, gs);
    for (gs[0..state[0].len]) |*v| v.* = std.math.tanh(v.*);
    gate(mix[0], mix[1], mix[2], rows, gm);
}

/// A LoRA's first matrix: `[rank][in]` as stored, `[in][rank]` in BF16 for the kernel.
pub fn loraA(a: []const f32, rank: usize, in: usize, out: []u16) void {
    for (0..in) |i| for (0..rank) |k| {
        out[i * rank + k] = bf16(a[k * in + i]);
    };
}

/// A LoRA's second matrix: `[out][rank]` as stored times `gate * scale` per rank column, `[rank][out]` in BF16.
pub fn loraB(b: []const f32, gates: []const f32, scale: f32, out_dim: usize, out: []u16) void {
    @setFloatMode(.strict);
    const rank = gates.len;
    for (0..out_dim) |j| for (0..rank) |k| {
        out[k * out_dim + j] = bf16(b[j * rank + k] * (gates[k] * scale));
    };
}

/// A LoRA's per-rank gates for one pass: `1 + pass_delta[pass] + rem_delta[rem]`; all ones when it has no pass tables.
pub fn loraGates(pass_delta: ?[]const f32, rem_delta: ?[]const f32, rows: Rows, out: []f32) void {
    @setFloatMode(.strict);
    const rank = out.len;
    for (out, 0..) |*o, k| {
        o.* = 1.0;
        if (pass_delta) |p| o.* = o.* + p[rows.pass * rank + k] + rem_delta.?[rows.rem * rank + k];
    }
}
