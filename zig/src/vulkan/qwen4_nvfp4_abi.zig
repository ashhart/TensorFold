//! Host-safe ABI, shape checks, and explicit unfused CPU FP32 oracle for Qwen4 NVFP4 Vulkan experts.
const std = @import("std");

pub const Error = error{ Invalid, TooLarge };

pub const unmapped_slot: u32 = 0xffff_ffff;
pub const flag_use_map: u32 = 1 << 0;
pub const flag_use_gs_buf: u32 = 1 << 1;
const valid_flags: u32 = flag_use_map | flag_use_gs_buf;

pub const Limits = struct {
    pool_slots: u32,
    map_len: u32 = 0,
};

pub const Plan = struct {
    input: u32,
    weights: u32,
    scales: u32,
    global_scales: u32,
    ids: u32,
    slot_map: u32,
    output: u32,
    groups: [3]u32,
};

pub const Params = extern struct {
    slots: u32,
    n: u32,
    k: u32,
    group: u32 = 64,
    repeat: u32 = 1,
    flags: u32 = 0,
    w_stride_words: u32,
    s_stride_halfs: u32,
    global_scale: f32 = 1.0,
    x_offset: u32 = 0,
    w_offset: u32 = 0,
    s_offset: u32 = 0,
    gs_offset: u32 = 0,
    ids_offset: u32 = 0,
    map_offset: u32 = 0,
    out_offset: u32 = 0,

    pub fn plan(p: Params, limits: Limits) Error!Plan {
        if (p.slots == 0 or p.n == 0 or p.k == 0) return error.Invalid;
        if (p.k % 32 != 0 or p.group != 64) return error.Invalid;
        if (p.repeat == 0 or p.slots % p.repeat != 0) return error.Invalid;
        if (p.flags & ~valid_flags != 0) return error.Invalid;
        if (limits.pool_slots == 0) return error.Invalid;
        const use_map = (p.flags & flag_use_map) != 0;
        const use_gs = (p.flags & flag_use_gs_buf) != 0;
        if (use_map and limits.map_len == 0) return error.Invalid;

        const expert_w_words = @as(u64, p.n) * (p.k / 8);
        const expert_s_halfs = @as(u64, p.n) * (p.k / 32);
        if (p.w_stride_words < expert_w_words or p.s_stride_halfs < expert_s_halfs) return error.Invalid;

        const rows = p.slots / p.repeat;
        // Last slot reads only its projection slice, letting strided gate/up/down views bind at nonzero offsets.
        const weights_span = @as(u64, limits.pool_slots - 1) * p.w_stride_words + expert_w_words;
        const scales_span = @as(u64, limits.pool_slots - 1) * p.s_stride_halfs + expert_s_halfs;
        return .{
            .input = try count(@as(u64, rows) * p.k),
            .weights = try count(weights_span),
            .scales = try count(scales_span),
            .global_scales = if (use_gs) limits.pool_slots else 1,
            .ids = p.slots,
            .slot_map = if (use_map) limits.map_len else 1,
            .output = try count(@as(u64, p.slots) * p.n),
            .groups = .{ try count((@as(u64, p.n) + 3) / 4), p.slots, 1 },
        };
    }
};

comptime {
    if (@sizeOf(Params) != 64) @compileError("Qwen4 NVFP4 Vulkan push constants must stay 64 bytes");
}

fn count(n: u64) Error!u32 {
    return std.math.cast(u32, n) orelse error.TooLarge;
}

pub fn widenBf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn narrowBf16(value: f32) u16 {
    const bits: u32 = @bitCast(value);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

const fp4_mag_bits = [8]u32{
    0x0000_0000, // 0.0
    0x3f00_0000, // 0.5
    0x3f80_0000, // 1.0
    0x3fc0_0000, // 1.5
    0x4000_0000, // 2.0
    0x4040_0000, // 3.0
    0x4080_0000, // 4.0
    0x40c0_0000, // 6.0
};

pub fn decodeFp4(code: u4) f32 {
    const sign: u32 = (@as(u32, code) & 8) << 28;
    return @bitCast(fp4_mag_bits[code & 7] | sign);
}

pub fn decodeFp8E4m3(code: u8) f32 {
    const e: u32 = (code >> 3) & 15;
    const m: u32 = code & 7;
    if (e == 15 and m == 7) return @bitCast(@as(u32, 0x7fc0_0000));
    const sign: u32 = (@as(u32, code) & 128) << 24;
    if (e == 0) {
        const sub: f32 = @as(f32, @floatFromInt(m)) * (1.0 / 512.0);
        return @bitCast(@as(u32, @bitCast(sub)) | sign);
    }
    return @bitCast(sign | ((e + 120) << 23) | (m << 20));
}

/// Exact unfused FP32 CPU oracle for the 64-slice, 32-lane XOR-butterfly Vulkan NVFP4 schedule.
pub fn reference(
    x: []const u16,
    w: []const u32,
    s: []const u16,
    global_scales: ?[]const f32,
    ids: []const u32,
    slot_map: ?[]const u32,
    out: []u16,
    params: Params,
    limits: Limits,
) Error!void {
    const planned = try params.plan(limits);
    const use_map = (params.flags & flag_use_map) != 0;
    const use_gs = (params.flags & flag_use_gs_buf) != 0;
    if (x.len < planned.input or w.len < planned.weights or s.len < planned.scales or
        ids.len < planned.ids or out.len < planned.output) return error.Invalid;
    if (use_map and (slot_map == null or slot_map.?.len < planned.slot_map)) return error.Invalid;
    if (use_gs and (global_scales == null or global_scales.?.len < planned.global_scales)) return error.Invalid;

    const row_w_words: usize = params.k >> 3;
    const row_s_halfs: usize = params.k >> 5;
    for (0..params.slots) |slot| {
        const eid = ids[slot];
        const pslot: u32 = if (use_map) blk: {
            if (eid >= limits.map_len) return error.Invalid;
            break :blk slot_map.?[eid];
        } else eid;
        const out_row = out[slot * params.n ..][0..params.n];
        if (pslot == unmapped_slot) {
            @memset(out_row, 0);
            continue;
        }
        if (pslot >= limits.pool_slots) return error.Invalid;
        const gs: f32 = if (use_gs) global_scales.?[pslot] else params.global_scale;
        const x_row = slot / params.repeat;
        const x_base = x_row * params.k;
        const w_slot_base = @as(usize, pslot) * params.w_stride_words;
        const s_slot_base = @as(usize, pslot) * params.s_stride_halfs;

        for (0..params.n) |col| {
            const w_col_base = w_slot_base + col * row_w_words;
            const s_col_base = s_slot_base + col * row_s_halfs;
            var total: f32 = 0.0;
            var first: u32 = 0;
            while (first < params.k) : (first += params.group) {
                const end = @min(params.k, first + params.group);
                var partial: [32]f32 = undefined;
                for (0..32) |lane| {
                    var part: f32 = 0.0;
                    var kk: u32 = first + @as(u32, @intCast(lane));
                    while (kk < end) : (kk += 32) {
                        const a = widenBf16(x[x_base + kk]);
                        const word = w[w_col_base + (kk >> 3)];
                        const code: u4 = @truncate(word >> @intCast((kk & 7) * 4));
                        const sb = kk >> 4;
                        const sh = s[s_col_base + (sb >> 1)];
                        const scode: u8 = @truncate(sh >> @intCast((sb & 1) * 8));
                        const weight = (decodeFp4(code) * decodeFp8E4m3(scode)) * gs;
                        const prod: f32 = a * weight;
                        part = part + prod;
                    }
                    partial[lane] = part;
                }
                var stride: usize = 16;
                while (stride > 0) : (stride >>= 1) {
                    var next: [32]f32 = undefined;
                    for (0..32) |lane| next[lane] = partial[lane] + partial[lane ^ stride];
                    partial = next;
                }
                total += partial[0];
            }
            out_row[col] = narrowBf16(total);
        }
    }
}

test "Qwen4 NVFP4 Vulkan params layout and shape admission" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 64), @sizeOf(Params));
    const gate_up: Params = .{
        .slots = 16,
        .n = 512,
        .k = 2048,
        .repeat = 8,
        .flags = flag_use_map | flag_use_gs_buf,
        .w_stride_words = 512 * (2048 / 8) + 64,
        .s_stride_halfs = 512 * (2048 / 32) + 64,
    };
    const p = try gate_up.plan(.{ .pool_slots = 24, .map_len = 256 });
    try t.expectEqual([3]u32{ 128, 16, 1 }, p.groups);
    try t.expectEqual(@as(u32, 4096), p.input);
    try t.expectEqual(@as(u32, 23 * (512 * 256 + 64) + 512 * 256), p.weights);
    try t.expectEqual(@as(u32, 23 * (512 * 64 + 64) + 512 * 64), p.scales);
    try t.expectEqual(@as(u32, 24), p.global_scales);
    try t.expectEqual(@as(u32, 256), p.slot_map);
    try t.expectEqual(@as(u32, 16 * 512), p.output);

    // 3-projection strided pool slab (`gate`, `up`, `down`): the last projection's offset + bound equals slab size.
    const slots_pool: u32 = 10;
    const proj_w_words: u32 = 512 * (2048 / 8);
    const proj_s_halfs: u32 = 512 * (2048 / 32);
    const down_p: Params = .{
        .slots = 8,
        .n = 2048,
        .k = 512,
        .repeat = 1,
        .flags = flag_use_map | flag_use_gs_buf,
        .w_stride_words = 3 * proj_w_words,
        .s_stride_halfs = 3 * proj_s_halfs,
    };
    const dp = try down_p.plan(.{ .pool_slots = slots_pool, .map_len = 256 });
    try t.expectEqual(@as(u64, slots_pool) * 3 * proj_w_words, @as(u64, 2 * proj_w_words) + dp.weights);
    try t.expectEqual(@as(u64, slots_pool) * 3 * proj_s_halfs, @as(u64, 2 * proj_s_halfs) + dp.scales);

    // Ragged columns round up to 4-column workgroups.
    const ragged: Params = .{
        .slots = 3,
        .n = 37,
        .k = 128,
        .w_stride_words = 37 * 16,
        .s_stride_halfs = 37 * 4,
    };
    const rp = try ragged.plan(.{ .pool_slots = 5 });
    try t.expectEqual([3]u32{ 10, 3, 1 }, rp.groups);
    try t.expectEqual(@as(u32, 1), rp.global_scales);
    try t.expectEqual(@as(u32, 1), rp.slot_map);

    // Refusals: k not multiple of 32, wrong group, bad repeat, unknown flag, tight stride, missing map_len, overflow.
    var bad = gate_up;
    bad.k = 48;
    try t.expectError(error.Invalid, bad.plan(.{ .pool_slots = 24, .map_len = 256 }));
    bad = gate_up;
    bad.group = 32;
    try t.expectError(error.Invalid, bad.plan(.{ .pool_slots = 24, .map_len = 256 }));
    bad = gate_up;
    bad.repeat = 3;
    try t.expectError(error.Invalid, bad.plan(.{ .pool_slots = 24, .map_len = 256 }));
    bad = gate_up;
    bad.flags = 4;
    try t.expectError(error.Invalid, bad.plan(.{ .pool_slots = 24, .map_len = 256 }));
    bad = gate_up;
    bad.w_stride_words = 512 * 256 - 1;
    try t.expectError(error.Invalid, bad.plan(.{ .pool_slots = 24, .map_len = 256 }));
    try t.expectError(error.Invalid, gate_up.plan(.{ .pool_slots = 24, .map_len = 0 }));
    try t.expectError(error.Invalid, gate_up.plan(.{ .pool_slots = 0, .map_len = 256 }));
    try t.expectError(error.TooLarge, gate_up.plan(.{ .pool_slots = std.math.maxInt(u32), .map_len = 256 }));
}

test "Qwen4 NVFP4 decoders preserve signed zero, subnormals, and canonical NaN" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(decodeFp4(0))));
    try t.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(decodeFp4(8))));
    try t.expectEqual(@as(f32, 6.0), decodeFp4(7));
    try t.expectEqual(@as(f32, -6.0), decodeFp4(15));
    try t.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(decodeFp8E4m3(0x00))));
    try t.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(decodeFp8E4m3(0x80))));
    try t.expectEqual(@as(f32, 1.0 / 512.0), decodeFp8E4m3(0x01));
    try t.expectEqual(@as(f32, -7.0 / 512.0), decodeFp8E4m3(0x87));
    try t.expectEqual(@as(f32, 448.0), decodeFp8E4m3(0x7e));
    try t.expectEqual(@as(f32, -448.0), decodeFp8E4m3(0xfe));
    try t.expectEqual(@as(u32, 0x7fc0_0000), @as(u32, @bitCast(decodeFp8E4m3(0x7f))));
    try t.expectEqual(@as(u32, 0x7fc0_0000), @as(u32, @bitCast(decodeFp8E4m3(0xff))));
    // BF16 quiet-NaN preservation and ties-to-even rounding.
    try t.expectEqual(@as(u16, 0x7fc1), narrowBf16(@bitCast(@as(u32, 0x7f81_0001))));
    try t.expectEqual(@as(u16, 0x7f80), narrowBf16(@bitCast(@as(u32, 0x7f80_0000))));
    try t.expectEqual(@as(u16, 0x3f80), narrowBf16(@bitCast(@as(u32, 0x3f80_8000)))); // tie to even -> 0x3f80
    try t.expectEqual(@as(u16, 0x3f82), narrowBf16(@bitCast(@as(u32, 0x3f81_8000)))); // tie to even -> 0x3f82
}
