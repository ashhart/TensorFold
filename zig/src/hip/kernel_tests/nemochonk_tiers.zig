//! NemoChonk's routed experts read from mapped host memory: bit-equal to the VRAM stack, timed at decode's pairs.
const std = @import("std");
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3.zig");
const memory = @import("../memory.zig");
const HostBuffer = memory.HostBuffer;
const Event = @import("../stream.zig").Event;
const Stack = @import("nemochonk_exl3.zig").Stack;
const core = @import("core");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const experts = 128; // 300 MB of w1 and w2: past the GPU's 64 MiB last-level cache, so a round reads PCIe or VRAM
const top_k = 10;
const rounds = 64;

/// The microseconds of one routed linear a round, `live` of top_k pairs on an expert, each round on other experts.
fn timed(t: *Rig, s: Stack, words: u64, xh: u64, dsv: u64, ids: memory.DeviceBuffer, y: u64, live: usize) !f64 {
    var host_ids: [rounds * top_k]i32 = undefined;
    for (0..rounds) |i| for (0..top_k) |j| {
        host_ids[i * top_k + j] = if (j < live) @intCast((i * top_k + j) % experts) else -1;
    };
    try ids.upload(0, std.mem.sliceAsBytes(&host_ids));
    var start = try Event.init(&t.r, true);
    defer start.deinit();
    var end = try Event.init(&t.r, true);
    defer end.deinit();
    try start.record(t.stream);
    for (0..rounds) |i| {
        const r: exl3.Route = .{ .ids = at(ids) + i * top_k * 4, .experts = experts, .pairs = top_k };
        try exl3.linearRouted(&t.on, xh, words, s.halves, dsv, r, y, 0, s.n, s.k, s.n, t.stream.handle);
    }
    try end.record(t.stream);
    try end.synchronize();
    return @as(f64, try Event.elapsedMs(start, end)) * 1000 / rounds;
}

test "NemoChonk experts in mapped host memory: the routed linear's bits equal VRAM's; timed, when TF_NEMOCHONK_EXL3 is set" {
    const dir = std.mem.span(std.c.getenv("TF_NEMOCHONK_EXL3") orelse return error.SkipZigTest);
    if (dir.len == 0) return error.SkipZigTest;
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, std.testing.io, dir);
    defer ck.close();
    const t = try Rig.open(1 << 20);
    defer t.close();
    var picks: [experts]usize = undefined;
    for (&picks, 0..) |*p, i| p.* = i;
    var rng: rig.Rng = .{ .state = 0x71E5 };
    for ([_][]const u8{ "w1", "w2" }) |proj| {
        const s = try Stack.load(&ck, 3, proj, &picks);
        defer s.free();
        const bytes = std.mem.sliceAsBytes(s.trellis);
        var dt = try t.upload(s.trellis);
        defer dt.free();
        var host = try HostBuffer.allocMapped(&t.r, bytes.len);
        defer host.free();
        @memcpy(host.bytes, bytes);
        const ht = try host.device();
        var dsv = try t.upload(s.svh);
        defer dsv.free();
        const xh = try gpa.alloc(u16, top_k * s.k);
        defer gpa.free(xh);
        for (xh) |*v| v.* = rig.f16Bits(@floatCast(rng.normal() * 0.1));
        var dxh = try t.upload(xh);
        defer dxh.free();
        var ids = try t.alloc(rounds * top_k * 4);
        defer ids.free();
        var dy = try t.alloc(top_k * s.n * 4);
        defer dy.free();
        var hy = try t.alloc(top_k * s.n * 4);
        defer hy.free();

        // the same ten experts from each stack: equal bits
        const ten = [_]i32{ 0, 17, 33, 50, 64, 77, 90, 101, 115, 127 };
        try ids.upload(0, std.mem.sliceAsBytes(&ten));
        const r: exl3.Route = .{ .ids = at(ids), .experts = experts, .pairs = top_k };
        try exl3.linearRouted(&t.on, at(dxh), at(dt), s.halves, at(dsv), r, at(dy), 0, s.n, s.k, s.n, t.stream.handle);
        try exl3.linearRouted(&t.on, at(dxh), ht, s.halves, at(dsv), r, at(hy), 0, s.n, s.k, s.n, t.stream.handle);
        try t.stream.synchronize();
        const want = try rig.download(u8, dy);
        defer gpa.free(want);
        const have = try rig.download(u8, hy);
        defer gpa.free(have);
        try std.testing.expectEqualSlices(u8, want, have);

        const per = @as(f64, @floatFromInt(bytes.len / experts));
        _ = try timed(t, s, at(dt), at(dxh), at(dsv), ids, at(dy), top_k); // warm the launches
        for ([_]usize{ 0, 1, 2, 4, 10 }) |live| {
            const vram = try timed(t, s, at(dt), at(dxh), at(dsv), ids, at(dy), live);
            const pcie = try timed(t, s, ht, at(dxh), at(dsv), ids, at(dy), live);
            const lf: f64 = @floatFromInt(live);
            std.debug.print("  nemochonk {s} {d}x{d}, {d} of 10 pairs live: VRAM {d:.1} us ({d:.0} GiB/s), host {d:.1} us ({d:.1} GiB/s)\n", .{
                proj, s.k, s.n, live, vram, lf * per / vram / 1073.741824, pcie, lf * per / pcie / 1073.741824,
            });
        }
    }
}
