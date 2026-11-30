//! Checked synthetic Q4 projections: identical matrices and inputs across storage and activation arms.
const std = @import("std");
const vk = @import("vulkan");
const q = @import("qwen35_vulkan");
pub const Outcome = struct { ids: []u32, dispatch: []u8, witness: ?[64]u8 = null };
const n = 128;
const k = 256;

fn bf(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn upload(e: *q.engine.Engine, view: vk.tensor.View, bytes: []const u8) !void {
    try vk.orExit(vk.upload(e.cmds, view.buffer.*, view.byte_offset, e.staging, bytes, e.timeout_ns));
}

pub fn project(gpa: std.mem.Allocator, e: *q.engine.Engine, kind: vk.tensor.Kind, tiled: bool, prompt: []const u8, max_new: usize) !Outcome {
    const mark = e.arena.mark();
    defer e.arena.reset(mark) catch {};
    const x = try e.arena.alloc(kind, k);
    const out = try e.arena.alloc(kind, n);
    const w = try e.arena.alloc(.u32, n * k / 8);
    const scales = try e.arena.alloc(.bf16, n * k / 64);
    const biases = try e.arena.alloc(.bf16, n * k / 64);
    var words: [n * k / 8]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x5678);
    for (&words) |*word| word.* = rng.random().int(u32);
    const scale: [n * k / 64]u16 = @splat(bf(0.0625));
    const bias: [n * k / 64]u16 = @splat(bf(0));
    if (tiled) {
        var packed_words: [n * k / 2]u8 = undefined;
        var packed_scale: [n * k / 32]u8 = undefined;
        var packed_bias: [n * k / 32]u8 = undefined;
        vk.tile.tileWords(&packed_words, std.mem.asBytes(&words), n, k);
        vk.tile.tileParams(&packed_scale, std.mem.asBytes(&scale), n, k);
        vk.tile.tileParams(&packed_bias, std.mem.asBytes(&bias), n, k);
        try upload(e, w, &packed_words);
        try upload(e, scales, &packed_scale);
        try upload(e, biases, &packed_bias);
    } else {
        try upload(e, w, std.mem.asBytes(&words));
        try upload(e, scales, std.mem.asBytes(&scale));
        try upload(e, biases, std.mem.asBytes(&bias));
    }
    const ids = try gpa.alloc(u32, max_new);
    errdefer gpa.free(ids);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    var previous: u32 = 0;
    for (ids) |*id| {
        var values: [k]f32 = undefined;
        var halves: [k]u16 = undefined;
        @memset(&values, 0);
        @memset(&halves, 0);
        const chosen = std.hash.Wyhash.hash(previous, prompt) % k;
        values[chosen] = 1;
        halves[chosen] = bf(1);
        try upload(e, x, if (kind == .f32) std.mem.asBytes(&values) else std.mem.asBytes(&halves));
        if (tiled) try vk.orExit(vk.ops_q4.projectTiled(&e.ops, e.cmds, out, x, w, scales, biases, k, e.timeout_ns)) else try vk.orExit(vk.ops_q4.project(&e.ops, e.cmds, out, x, w, scales, biases, k, &e.arena, e.timeout_ns));
        var raw: [n * 4]u8 = undefined;
        const bytes = raw[0 .. n * @as(usize, if (kind == .f32) 4 else 2)];
        try vk.orExit(vk.download(e.cmds, out.buffer.*, out.byte_offset, e.staging, bytes, e.timeout_ns));
        var canonical: [n]u32 = undefined;
        for (&canonical, 0..) |*value, i| {
            if (kind == .f32) {
                const f: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                if (!std.math.isFinite(f)) return error.NonFiniteProjection;
                value.* = @bitCast(f);
            } else value.* = @as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16;
            if ((value.* & 0x7f80_0000) == 0x7f80_0000) return error.NonFiniteProjection;
        }
        hash.update(std.mem.asBytes(&canonical));
        var best: usize = 0;
        for (canonical[1..], 1..) |value, i| {
            const candidate: f32 = @bitCast(value);
            const current: f32 = @bitCast(canonical[best]);
            if (candidate > current) best = i;
        }
        id.* = @intCast(best);
        previous = id.*;
    }
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    return .{ .ids = ids, .dispatch = try std.fmt.allocPrint(gpa, "Q4 checked projection {s}, {t}; exact expanded FP32 result bytes", .{ if (tiled) "projectTiled" else "project", kind }), .witness = std.fmt.bytesToHex(digest, .lower) };
}
