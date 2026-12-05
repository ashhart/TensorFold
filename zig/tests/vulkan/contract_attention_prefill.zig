//! Exact production-dispatch versus original-fused comparisons for served shapes and future-value poison.
const std = @import("std");
const vk = @import("vulkan");
const sh = @import("stage3_shaders");
const fixture = @import("contract_attention_served.zig");
const tile = vk.attention.prefill;
pub const Counts = struct { passed: usize = 0, total: usize = 0 };

fn original(dev: *const vk.Device, ops: *vk.ops.Ops, prefill: ?tile.Shaders) !vk.Attention {
    return vk.Attention.init(dev, .{
        .rope_bf16 = &sh.rope_bf16,
        .sdpa_rows_bf16 = &sh.sdpa_rows_bf16,
        .gate_bf16 = &sh.gate_bf16,
        .rope_f32 = &sh.rope_f32,
        .rope_f32_kcache = &sh.rope_f32_kcache,
        .sdpa_rows_f32q = &sh.sdpa_rows_f32q,
        .gate_f32 = &sh.gate_f32,
        .prefill = prefill,
    }, ops);
}

fn upload(dev: *const vk.Device, cmds: *vk.Commands, staging: vk.Buffer, data: []const u8, timeout: u64) !vk.Buffer {
    var b = try vk.Buffer.init(dev, .device, data.len);
    errdefer b.deinit();
    try vk.orExit(vk.upload(cmds, b, 0, staging, data, timeout));
    return b;
}

fn download(cmds: *vk.Commands, staging: vk.Buffer, b: vk.Buffer, data: []u8, timeout: u64) !void {
    try vk.orExit(vk.download(cmds, b, 0, staging, data, timeout));
}

fn one(a: std.mem.Allocator, dev: *const vk.Device, cmds: *vk.Commands, staging: vk.Buffer, candidate: *vk.Attention, baseline: *vk.Attention, case: fixture.Case, wide: bool, poison: bool, timeout: u64) !bool {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const total = case.prefix + case.rows;
    const capacity = total + 17;
    const count: usize = @intCast(case.rows * 8 * 256);
    const cache: usize = @intCast(2 * capacity * 256);
    const q32 = try gpa.alloc(u32, count);
    const q16 = try gpa.alloc(u16, count);
    for (q32, q16, 0..) |*f, *b, i| {
        f.* = fixture.queryBits(i);
        b.* = @truncate(f.* >> 16);
    }
    const keys = try gpa.alloc(u16, cache);
    const values = try gpa.alloc(u16, cache);
    for (keys, values, 0..) |*k, *v, i| {
        k.* = @intCast(0x3d00 + i % 251);
        v.* = @intCast(0x3e00 + (i * 7) % 509);
    }
    if (poison) for (0..2) |kh| {
        for (@intCast(case.prefix + 1)..@intCast(capacity)) |key| {
            const bits = ([_]u16{ 0x7fc0, 0x7f80, 0xff80 })[key % 3];
            @memset(values[(kh * @as(usize, @intCast(capacity)) + key) * 256 ..][0..256], bits);
        }
    };
    const qbytes = if (wide) std.mem.sliceAsBytes(q32) else std.mem.sliceAsBytes(q16);
    var q = try upload(dev, cmds, staging, qbytes, timeout);
    defer q.deinit();
    var k = try upload(dev, cmds, staging, std.mem.sliceAsBytes(keys), timeout);
    defer k.deinit();
    var v = try upload(dev, cmds, staging, std.mem.sliceAsBytes(values), timeout);
    defer v.deinit();
    const kind: vk.tensor.Kind = if (wide) .f32 else .bf16;
    const qview = try vk.tensor.View.init(&q, kind, 0, count);
    const kview = try vk.tensor.View.init(&k, .bf16, 0, cache);
    const vview = try vk.tensor.View.init(&v, .bf16, 0, cache);
    const output_bytes = count * @as(usize, if (wide) 4 else 2);
    const guard: usize = @intCast(@max(64, dev.properties.limits.minStorageBufferOffsetAlignment));
    const shell = try gpa.alloc(u8, output_bytes + 2 * guard);
    @memset(shell, 0xa5);
    var y = try upload(dev, cmds, staging, shell, timeout);
    defer y.deinit();
    const yview = try vk.tensor.View.init(&y, kind, guard, count);
    const reference = try gpa.alloc(u8, shell.len);
    const got = try gpa.alloc(u8, shell.len);
    try vk.orExit(baseline.attend(cmds, yview, qview, kview, vview, case.prefix, case.rows, capacity, timeout));
    try download(cmds, staging, y, reference, timeout);
    for (0..5) |_| {
        try vk.orExit(vk.upload(cmds, y, 0, staging, shell, timeout));
        try vk.orExit(candidate.attend(cmds, yview, qview, kview, vview, case.prefix, case.rows, capacity, timeout));
        try download(cmds, staging, y, got, timeout);
        if (!fixture.equal(reference, got) or !fixture.equal(shell[0..guard], got[0..guard]) or
            !fixture.equal(shell[shell.len - guard ..], got[got.len - guard ..])) return false;
    }
    const back = try gpa.alloc(u8, @max(qbytes.len, std.mem.sliceAsBytes(keys).len));
    try download(cmds, staging, q, back[0..qbytes.len], timeout);
    if (!fixture.equal(qbytes, back[0..qbytes.len])) return false;
    try download(cmds, staging, k, back[0 .. cache * 2], timeout);
    if (!fixture.equal(std.mem.sliceAsBytes(keys), back[0 .. cache * 2])) return false;
    try download(cmds, staging, v, back[0 .. cache * 2], timeout);
    return fixture.equal(std.mem.sliceAsBytes(values), back[0 .. cache * 2]);
}

pub fn run(a: std.mem.Allocator, dev: *const vk.Device, cmds: *vk.Commands, staging: vk.Buffer, ops: *vk.ops.Ops, candidate: *vk.Attention, timeout: u64) !Counts {
    var baseline = try original(dev, ops, null);
    defer baseline.deinit();
    var counts: Counts = .{};
    for (fixture.cases) |case| for ([_]bool{ false, true }) |wide| for ([_]bool{ false, true }) |poison| {
        counts.total += 1;
        const ok = try one(a, dev, cmds, staging, candidate, &baseline, case, wide, poison, timeout);
        counts.passed += @intFromBool(ok);
        std.debug.print("{s} sdpa-served prefix={d} rows={d} f32={} poison={} five repeats and guards\n", .{ if (ok) "PASS" else "FAIL", case.prefix, case.rows, wide, poison });
    };
    const controls = [_]tile.Shaders{
        .{ .scores = &sh.prefill_scores_bad, .softmax = &sh.prefill_softmax, .values = &sh.prefill_values },
        .{ .scores = &sh.prefill_scores, .softmax = &sh.prefill_softmax_bad, .values = &sh.prefill_values },
        .{ .scores = &sh.prefill_scores, .softmax = &sh.prefill_softmax, .values = &sh.prefill_values_bad },
    };
    for (controls, 0..) |control, i| {
        var bad = try original(dev, ops, control);
        defer bad.deinit();
        const caught = !try one(a, dev, cmds, staging, &bad, &baseline, fixture.cases[1], false, false, timeout);
        counts.total += 1;
        counts.passed += @intFromBool(caught);
        std.debug.print("{s} sdpa-prefill control={d}\n", .{ if (caught) "CAUGHT" else "MISSED", i });
    }
    return counts;
}
