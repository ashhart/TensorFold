//! Synthetic Qwen projections on Metal: fused and separate kernels must agree byte for byte.
const std = @import("std");
const mtl = @import("metal");
const Kernels = @import("families/qwen3_5/kernels.zig").Kernels;
const rows_hidden = 2048;
const vocab = 248320;
const sentinel = 0x80000000;
const a = std.testing.allocator;

const Linear = struct {
    n: usize,
    w: mtl.Buffer,
    sc: mtl.Buffer,
    bi: mtl.Buffer,
    want: mtl.Buffer,
    got: mtl.Buffer,
    fn init(device: mtl.Device, rnd: std.Random, n: usize, rows: usize) !Linear {
        const out: Linear = .{
            .n = n,
            .w = try device.buffer(n * 1024, 0),
            .sc = try device.buffer(n * 64, 0),
            .bi = try device.buffer(n * 64, 0),
            .want = try device.buffer(rows * n * 2, 0),
            .got = try device.buffer(rows * n * 2, 0),
        };
        rnd.bytes(out.w.slice(u8, out.w.length()));
        bf16s(rnd, out.sc.slice(u16, out.sc.length() / 2));
        bf16s(rnd, out.bi.slice(u16, out.bi.length() / 2));
        return out;
    }
    fn deinit(l: Linear) void {
        for ([_]mtl.Buffer{ l.w, l.sc, l.bi, l.want, l.got }) |b| b.deinit();
    }
    fn bind(e: mtl.ComputeEncoder, b: mtl.Buffer, slot: usize) void {
        e.setBuffer(b, 0, slot);
    }
    fn reference(l: Linear, e: mtl.ComputeEncoder, kernels: *const Kernels, x: mtl.Buffer, rows: usize) void {
        const p = kernels.projection(l.n, rows_hidden).?;
        e.setPipeline(p.pipeline);
        bind(e, x, 0);
        e.setValue([2]i32{ @intCast(rows), rows_hidden }, 1);
        bind(e, l.w, 2);
        bind(e, l.sc, 3);
        bind(e, l.bi, 4);
        e.setValue([1]f32{1}, 5);
        bind(e, l.want, 6);
        e.dispatchThreads(mtl.Size.of(p.threads * ((l.n + p.columns - 1) / p.columns), (rows + 7) / 8, 1), mtl.Size.of(p.threads, 1, 1));
    }
};

fn bf16s(rnd: std.Random, out: []u16) void {
    for (out) |*v| v.* = @truncate(@as(u32, @bitCast(rnd.float(f32) * 2 - 1)) >> 16);
}
fn finish(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("Qwen fused Metal: {s}\n", .{msg});
        return error.GpuFailed;
    }
}
fn equal(want: mtl.Buffer, got: mtl.Buffer) !void {
    try std.testing.expectEqualSlices(u8, want.slice(u8, want.length()), got.slice(u8, got.length()));
}

test "Qwen fused Metal: every output equals separate kernels at one and eight rows" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    var kernels = try @import("families/qwen3_5/kernels.zig").load(device);
    defer kernels.deinit();
    var prng = std.Random.DefaultPrng.init(289);
    const rnd = prng.random();
    for ([_]usize{ 1, 8 }) |rows| {
        const x = try device.buffer(rows * rows_hidden * 2, 0);
        defer x.deinit();
        bf16s(rnd, x.slice(u16, rows * rows_hidden));
        const ns = [_]usize{ 6144, 2048, 16, 16, 4096, 512, 512, 6144, 6144 };
        var ls: [ns.len]?Linear = @splat(null);
        defer for (&ls) |*l| if (l.*) |v| v.deinit();
        for (&ls, ns) |*l, n| l.* = try Linear.init(device, rnd, n, rows);
        const at = try device.buffer(rows * 6144 * 2, 0);
        defer at.deinit();
        const refq = try device.buffer(rows * 2048 * 2, 0);
        defer refq.deinit();
        const gotq = try device.buffer(rows * 2048 * 2, 0);
        defer gotq.deinit();
        const refk = try device.buffer(rows * 512 * 2, 0);
        defer refk.deinit();
        const gotk = try device.buffer(rows * 512 * 2, 0);
        defer gotk.deinit();
        const qw = try device.buffer(512, 0);
        defer qw.deinit();
        bf16s(rnd, qw.slice(u16, 256));
        const kw = try device.buffer(512, 0);
        defer kw.deinit();
        bf16s(rnd, kw.slice(u16, 256));
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        for (ls) |l| l.?.reference(e, &kernels, x, rows);
        e.setPipeline(kernels.get("mlp_act"));
        Linear.bind(e, ls[7].?.want, 0);
        Linear.bind(e, ls[8].?.want, 1);
        Linear.bind(e, at, 2);
        e.dispatchThreads(mtl.Size.of(6144, rows, 1), mtl.Size.of(256, 1, 1));
        const got_at = try device.buffer(rows * 6144 * 2, 0);
        defer got_at.deinit();
        e.setPipeline(kernels.get("qwen35_delta_qkv_zab"));
        Linear.bind(e, x, 0);
        e.setValue([2]i32{ @intCast(rows), rows_hidden }, 1);
        for (ls[0..4], 0..) |l, i| {
            Linear.bind(e, l.?.w, 2 + i * 4);
            Linear.bind(e, l.?.sc, 3 + i * 4);
            Linear.bind(e, l.?.bi, 4 + i * 4);
        }
        e.setValue([1]f32{1}, 18);
        for (ls[0..4], [4]usize{ 5, 9, 13, 17 }) |l, slot| Linear.bind(e, l.?.got, slot);
        e.dispatchThreads(mtl.Size.of(256 * 192, (rows + 7) / 8, 4), mtl.Size.of(256, 1, 1));
        e.setPipeline(kernels.get("qwen35_attention_qkv"));
        Linear.bind(e, x, 0);
        e.setValue([2]i32{ @intCast(rows), rows_hidden }, 1);
        for (ls[4..7], 0..) |l, i| {
            Linear.bind(e, l.?.w, 2 + i * 4);
            Linear.bind(e, l.?.sc, 3 + i * 4);
            Linear.bind(e, l.?.bi, 4 + i * 4);
        }
        e.setValue([1]f32{1}, 14);
        for (ls[4..7], [3]usize{ 5, 9, 13 }) |l, slot| Linear.bind(e, l.?.got, slot);
        e.dispatchThreads(mtl.Size.of(256 * 128, (rows + 7) / 8, 3), mtl.Size.of(256, 1, 1));
        e.setPipeline(kernels.get("qwen35_head_norm"));
        Linear.bind(e, ls[4].?.want, 0);
        Linear.bind(e, qw, 1);
        Linear.bind(e, refq, 2);
        e.setValue([4]u32{ @intCast(rows), 8, 4096, 512 }, 3);
        e.dispatchThreads(mtl.Size.of(64 * rows * 8, 1, 1), mtl.Size.of(64, 1, 1));
        Linear.bind(e, ls[5].?.want, 0);
        Linear.bind(e, kw, 1);
        Linear.bind(e, refk, 2);
        e.setValue([4]u32{ @intCast(rows), 2, 512, 256 }, 3);
        e.dispatchThreads(mtl.Size.of(64 * rows * 2, 1, 1), mtl.Size.of(64, 1, 1));
        e.setPipeline(kernels.get("qwen35_head_norms"));
        Linear.bind(e, ls[4].?.got, 0);
        Linear.bind(e, ls[5].?.got, 1);
        Linear.bind(e, qw, 2);
        Linear.bind(e, kw, 3);
        Linear.bind(e, gotq, 4);
        Linear.bind(e, gotk, 5);
        e.setValue(@as(u32, @intCast(rows)), 6);
        e.dispatchThreads(mtl.Size.of(64 * rows * 10, 1, 1), mtl.Size.of(64, 1, 1));
        e.setPipeline(kernels.get("qwen35_gate_up_act"));
        Linear.bind(e, x, 0);
        e.setValue([2]i32{ @intCast(rows), rows_hidden }, 1);
        for (ls[7..9], 0..) |l, i| {
            Linear.bind(e, l.?.w, 2 + i * 4);
            Linear.bind(e, l.?.sc, 3 + i * 4);
            Linear.bind(e, l.?.bi, 4 + i * 4);
        }
        e.setValue([1]f32{1}, 5);
        Linear.bind(e, ls[7].?.got, 9);
        Linear.bind(e, ls[8].?.got, 10);
        Linear.bind(e, got_at, 11);
        e.dispatchThreads(mtl.Size.of(256 * 192, (rows + 7) / 8, 1), mtl.Size.of(256, 1, 1));
        e.end();
        try finish(cb);
        for (ls) |l| try equal(l.?.want, l.?.got);
        try equal(at, got_at);
        try equal(refq, gotq);
        try equal(refk, gotk);
    }
}

fn hostPick(words: []const u16) u32 {
    var best: f32 = 0;
    var pick: u32 = sentinel;
    for (words, 0..) |word, i| {
        const v: f32 = @bitCast(@as(u32, word) << 16);
        if (!std.math.isFinite(v)) return sentinel;
        if (pick == sentinel or v > best or (v == best and i < pick)) {
            best = v;
            pick = @intCast(i);
        }
    }
    return pick;
}

test "Qwen GPU greedy: finite, tied and signed-zero picks match host; nonfinite logits fall back" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    var kernels = try @import("families/qwen3_5/kernels.zig").load(device);
    defer kernels.deinit();
    const logits = try device.buffer(3 * vocab * 2, 0);
    defer logits.deinit();
    const picks = try device.buffer(3 * 4, 0);
    defer picks.deinit();
    const words = logits.slice(u16, 3 * vocab);
    @memset(words, 0xbf80);
    words[17] = 0x4000;
    words[3000] = 0x4000;
    words[vocab + 100] = 0x8000;
    words[vocab + 200] = 0;
    words[2 * vocab + 3] = 0x4000;
    words[3 * vocab - 1] = 0x7fc0;
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(kernels.get("qwen35_argmax"));
    for (0..3) |i| {
        e.setBuffer(logits, i * vocab * 2, 0);
        e.setBuffer(picks, i * 4, 1);
        e.setValue(@as(u32, vocab), 2);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
    }
    e.end();
    try finish(cb);
    for (0..3) |i| try std.testing.expectEqual(hostPick(words[i * vocab ..][0..vocab]), picks.slice(u32, 3)[i]);
}
