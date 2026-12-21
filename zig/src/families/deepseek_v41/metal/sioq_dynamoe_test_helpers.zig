//! Pure-CPU reference helpers for DeepSeek-V4.1 Metal SiOQ-DynaMoE tests.
const std = @import("std");
const host = @import("dsv41");
const sioq = @import("core").sioq_v098_types;
const sioq_math = host.sioq_v098_math;
const dm_mod = @import("sioq_dynamoe.zig");
const cptEvalFp8F32 = dm_mod.cptEvalFp8F32;

pub fn cpuFwht128(v: *[128]f32) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (0..h) |j| {
                const a = v[i + j];
                const b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const inv_sqrt128: f32 = 0.08838834764831845;
    for (v) |*x| x.* *= inv_sqrt128;
}

pub fn cpuDecodeTrellisRow(sg_ptr: []const u32, lane: usize, nw: usize, s_bits: u5, cb: u32, out: *[128]f32) void {
    var w: [16]u32 = @splat(0);
    var w_off: usize = 0;
    var in_off: usize = 0;
    while (w_off + 4 <= nw) : ({
        w_off += 4;
        in_off += 128;
    }) {
        inline for (0..4) |k| w[w_off + k] = sg_ptr[in_off + lane * 4 + k];
    }
    if (w_off + 2 <= nw) {
        w[w_off + 0] = sg_ptr[in_off + lane * 2 + 0];
        w[w_off + 1] = sg_ptr[in_off + lane * 2 + 1];
        w_off += 2;
        in_off += 64;
    }
    if (w_off + 1 <= nw) w[w_off] = sg_ptr[in_off + lane];

    const pat: [4]u32 = switch (nw) {
        8 => .{ 2, 2, 2, 2 },
        9 => .{ 2, 2, 2, 3 },
        10 => .{ 2, 3, 2, 3 },
        11 => .{ 2, 3, 3, 3 },
        12 => .{ 3, 3, 3, 3 },
        13 => .{ 3, 3, 3, 4 },
        14 => .{ 3, 4, 3, 4 },
        16 => .{ 4, 4, 4, 4 },
        else => .{ 2, 3, 2, 3 },
    };
    const total_bits: u32 = @intCast(nw * 32);
    const s_mask: u32 = (@as(u32, 1) << s_bits) - 1;
    const shift_up: u4 = @intCast(16 - @as(u32, s_bits));
    var end_bit: u32 = 0;
    for (0..32) |g| {
        for (0..4) |j| {
            end_bit += pat[j];
            const bp = total_bits - end_bit;
            const wi: usize = bp >> 5;
            const bo: u5 = @intCast(bp & 31);
            var val: u32 = w[wi] >> bo;
            if (@as(u32, bo) + s_bits > 32) {
                const wi1: usize = if (wi + 1 < nw) wi + 1 else 0;
                val |= w[wi1] << @intCast(32 - @as(u32, bo));
            }
            const st16: u16 = @intCast((val & s_mask) << shift_up);
            out[g * 4 + j] = if (cb == 2)
                cptEvalFp8F32(st16)
            else
                @floatFromInt(if (cb == 1) sioq_math.cptEvalI8(st16) else sioq_math.pop25EvalI8(st16));
        }
    }
}

pub fn cpuDecodePop25Row(sg_ptr: []const u32, lane: usize, nw: usize, s_bits: u5, out: *[128]f32) void {
    cpuDecodeTrellisRow(sg_ptr, lane, nw, s_bits, @backingInt(sioq.Codebook.pop25), out);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn cpuRowU4G128Scale(raw: []const u8, out_r: usize, rows: usize, tc: usize, tc_cnt: usize) f32 {
    const sup_slice: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, raw[0 .. rows * 2]));
    const sup: f32 = @floatCast(sup_slice[out_r]);
    const u4_bytes: usize = (tc_cnt + 1) / 2;
    const b: u8 = raw[rows * 2 + out_r * u4_bytes + (tc >> 1)];
    const q: u32 = if ((tc & 1) != 0) ((b >> 4) & 0xF) else (b & 0xF);
    return sup * (@as(f32, @floatFromInt(q + 1)) * (1.0 / 16.0));
}
