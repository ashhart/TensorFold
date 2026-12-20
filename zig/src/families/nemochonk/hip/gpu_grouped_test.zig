//! NemoChonk's prompt experts grouped by expert against a pair a row, on a real MoE layer: same bits, and the time.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config_hf = @import("../config_hf.zig");
const weights = @import("weights.zig");
const ffn = @import("ffn.zig");
const rig = @import("gpu_rig_test.zig");

const Gpu = rig.Gpu;
const checkpointDir = rig.checkpointDir;
const gpa = std.testing.allocator;
const io = std.testing.io;

test "NemoChonk prompt experts grouped by expert equal a pair a row (VRAM and host tiers, 256 rows); time each" {
    const dir = checkpointDir() orelse return error.SkipZigTest;
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var first: usize = 0;
    while (c.blocks()[first].ffn != .moe) first += 1;
    const g = try Gpu.open(512 << 20);
    defer g.close();
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = 400, .blocks = first + 1 });
    defer w.deinit();
    const m = w.layers[first].ffn.moe;
    const sh = ffn.Shape.of(&c);
    const o = g.ops();
    const rows = 256;
    const pairs = rows * sh.top_k;
    var rng = std.Random.DefaultPrng.init(0x4E47);
    const zb = try gpa.alloc(u16, rows * sh.latent);
    defer gpa.free(zb);
    for (zb) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32))) >> 16);
    const ids = try gpa.alloc(i32, pairs);
    defer gpa.free(ids);
    for (ids, 0..) |*v, i| v.* = @intCast(((i / sh.top_k) * 7919 + (i % sh.top_k) * 51) % sh.experts);
    var dz = try g.upload(zb);
    defer dz.free();
    var dp = try g.upload(ids);
    defer dp.free();
    const z: hip.ops.Tensor = .{ .ptr = @intFromPtr(dz.ptr), .kind = if (o.bf16) .bf16 else .f16 };
    for ([_]weights.Tier{ m.vram.?, m.host.? }, [_][]const u8{ "VRAM", "host" }) |t, name| {
        try std.testing.expect(ffn.groupable(t, pairs));
        var ms: [2]f64 = undefined;
        var outs: [2][]f32 = undefined;
        for (0..2) |k| {
            g.arena.reset();
            const y = try ffn.tierBy(o, t, sh, z, @intFromPtr(dp.ptr), pairs, k == 1);
            try g.stream.synchronize();
            outs[k] = try g.download(f32, y, pairs * sh.latent);
            const t0 = std.Io.Clock.awake.now(io);
            for (0..3) |_| {
                g.arena.reset();
                _ = try ffn.tierBy(o, t, sh, z, @intFromPtr(dp.ptr), pairs, k == 1);
            }
            try g.stream.synchronize();
            ms[k] = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 3e6;
        }
        defer for (outs) |x| gpa.free(x);
        var same: usize = 0;
        for (outs[0], outs[1]) |u, v| same += @intFromBool(@as(u32, @bitCast(u)) == @as(u32, @bitCast(v)));
        std.debug.print("  nemochonk {s} tier, {d} experts: a pair a row {d:.2} ms, grouped {d:.2} ms; {d} of {d} values bit-equal\n", .{ name, t.count, ms[0], ms[1], same, outs[0].len });
        try std.testing.expectEqualSlices(f32, outs[0], outs[1]);
    }
}
