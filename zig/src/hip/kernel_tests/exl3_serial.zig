//! Exact same-backend MoE reference; the independent host formula remains a separate accuracy check.
const std = @import("std");
const rig = @import("rig.zig");
const ops = @import("../ops/ops.zig");
const moe = @import("../moe.zig");
const ex = @import("../moe_exl3.zig");
const source = @import("exl3_serving.zig");
const runtime = @import("../runtime.zig");
const launches = @import("../launches/exl3.zig");
const exact = @import("exl3_exact.zig");
const gpa = rig.gpa;
const at = rig.at;

fn read(comptime T: type, t: *rig.Rig, ptr: u64, count: usize) ![]T {
    try t.stream.synchronize();
    const out = try gpa.alloc(T, count);
    errdefer gpa.free(out);
    try runtime.check(t.r.api.hipMemcpyDtoH(std.mem.sliceAsBytes(out).ptr, @ptrFromInt(ptr), count * @sizeOf(T)));
    return out;
}
fn expert(p: ops.Projection, id: usize) ops.Projection {
    var one = p;
    var w = p.exl3.?;
    w.trellis += id * launches.expertWords(w.halves, p.k, p.n) * 4;
    w.suh += id * p.k * 2;
    w.svh += id * p.n * 2;
    w.experts = 1;
    one.exl3 = w;
    return one;
}
const Values = struct {
    gu: []f32,
    act: []u16,
    y: []f32,
    fn free(v: Values) void {
        gpa.free(v.gu);
        gpa.free(v.act);
        gpa.free(v.y);
    }
};
fn serial(t: *rig.Rig, x: ops.Tensor, set: ex.Set, id: usize) !Values {
    const o = t.ops(&t.off);
    const gate = try o.project(x, expert(set.gate, id), 1, true);
    const up = try o.project(x, expert(set.up, id), 1, true);
    const gv = try read(f32, t, gate.ptr, set.gate.n);
    defer gpa.free(gv);
    const uv = try read(f32, t, up.ptr, set.up.n);
    defer gpa.free(uv);
    const gu = try gpa.alloc(f32, gv.len + uv.len);
    errdefer gpa.free(gu);
    @memcpy(gu[0..gv.len], gv);
    @memcpy(gu[gv.len..], uv);
    var both = try t.upload(gu);
    defer both.free();
    const act: ops.Tensor = .{ .ptr = try o.arena.take(gv.len * 2), .kind = .f16 };
    try o.moeAct(at(both), act, 1, gv.len, 0);
    const activation = try read(u16, t, act.ptr, gv.len);
    errdefer gpa.free(activation);
    const down = try o.project(act, expert(set.down, id), 1, true);
    return .{ .gu = gu, .act = activation, .y = try read(f32, t, down.ptr, set.down.n) };
}
fn compare(t: *rig.Rig, stages: ex.Stages, set: ex.Set, x: ops.Tensor, ids: []const i32, rows: usize, div: usize) ![]f32 {
    const gu = try read(f32, t, stages.gate_up, rows * 2 * set.gate.n);
    defer gpa.free(gu);
    const act = try read(u16, t, stages.activation.ptr, rows * set.gate.n);
    defer gpa.free(act);
    const y = try read(f32, t, stages.down, rows * set.down.n);
    errdefer gpa.free(y);
    for (0..rows) |p| {
        const id = if (ids.len == 0) @as(i32, 0) else ids[p];
        if (id < 0 or id >= set.gate.exl3.?.experts) {
            for (gu[p * 2 * set.gate.n ..][0 .. 2 * set.gate.n]) |v| try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)));
            for (act[p * set.gate.n ..][0..set.gate.n]) |v| try std.testing.expectEqual(@as(u16, 0), v);
            for (y[p * set.down.n ..][0..set.down.n]) |v| try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)));
            continue;
        }
        const reference = try serial(t, .{ .ptr = x.ptr + p / div * set.gate.k * x.kind.size(), .kind = x.kind }, set, @intCast(id));
        defer reference.free();
        try exact.require(std.mem.sliceAsBytes(reference.gu), std.mem.sliceAsBytes(gu[p * reference.gu.len ..][0..reference.gu.len]));
        try exact.require(std.mem.sliceAsBytes(reference.act), std.mem.sliceAsBytes(act[p * reference.act.len ..][0..reference.act.len]));
        try exact.require(std.mem.sliceAsBytes(reference.y), std.mem.sliceAsBytes(y[p * reference.y.len ..][0..reference.y.len]));
    }
    return y;
}

fn snapshot(t: *rig.Rig, stacks: []const source.TrellisBuf) ![]u8 {
    var bytes: std.ArrayList(u8) = .empty;
    errdefer bytes.deinit(gpa);
    for (stacks) |s| for ([_]@import("../memory.zig").DeviceBuffer{ s.t, s.suh, s.svh }) |b| {
        const data = try read(u8, t, at(b), b.len);
        defer gpa.free(data);
        try bytes.appendSlice(gpa, data);
    };
    return bytes.toOwnedSlice(gpa);
}

test "EXL3 MoE same-backend serial activation/down/combine bytes, repeats and immutable weights" {
    const t = try rig.Rig.open(32 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xe3a403 };
    const d = 256;
    const w = 128;
    const count = 4;
    var rg = try source.TrellisBuf.upload(t, &rng, 8, count, d, w);
    defer rg.free();
    var ru = try source.TrellisBuf.upload(t, &rng, 8, count, d, w);
    defer ru.free();
    var rd = try source.TrellisBuf.upload(t, &rng, 8, count, w, d);
    defer rd.free();
    var sg = try source.TrellisBuf.upload(t, &rng, 8, 1, d, w);
    defer sg.free();
    var su = try source.TrellisBuf.upload(t, &rng, 8, 1, d, w);
    defer su.free();
    var sd = try source.TrellisBuf.upload(t, &rng, 8, 1, w, d);
    defer sd.free();
    const stacks: ex.Stacks = .{ .routed = .{ .gate = rg.proj, .up = ru.proj, .down = rd.proj }, .shared = .{ .gate = sg.proj, .up = su.proj, .down = sd.proj } };
    var router: [(count + 1) * d]f32 = undefined;
    for (&router) |*v| v.* = rng.unit() * 0.25;
    var dr = try t.upload(&router);
    defer dr.free();
    var input: [5 * d + 16]u16 = @splat(0x5aa5);
    for (input[8..][0 .. 5 * d]) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    var dx = try t.upload(&input);
    defer dx.free();
    const stored = [_]source.TrellisBuf{ rg, ru, rd, sg, su, sd };
    const weight_before = try snapshot(t, &stored);
    defer gpa.free(weight_before);
    for ([_]usize{ 1, 3, 5 }) |rows| for ([_]usize{ 1, 2 }) |top| {
        const slots = top + 1;
        const pairs = rows * slots;
        const r: moe.Routed = .{ .rows32 = at(dr), .top_k = top, .rows = count + 1, .exact = true, .experts = .{ .fused = rg.proj, .down = rd.proj, .count = count, .width = w, .dims = d, .exl3 = stacks } };
        const x: ops.Tensor = .{ .ptr = at(dx) + 16, .kind = .bf16 };
        var baseline: ?[]u16 = null;
        defer if (baseline) |v| gpa.free(v);
        for (0..5) |_| {
            t.arena.reset();
            const o = t.ops(&t.on);
            const actual = try moe.run(o, .bf16, r, x, rows, false);
            const got = try read(u16, t, actual.ptr, rows * d);
            defer gpa.free(got);
            if (baseline) |v| try exact.require(std.mem.sliceAsBytes(v), std.mem.sliceAsBytes(got)) else baseline = try gpa.dupe(u16, got);
            const logits = try o.arena.of(f32, rows * r.rows);
            const pick = try o.arena.of(i32, pairs);
            const wts = try o.arena.of(f32, pairs);
            try o.moeRouterRows(x, r.rows32, 0, logits, rows, d, r.rows);
            try o.moeSelect(logits, pick, wts, null, 0, rows, count, top);
            const ids = try read(i32, t, pick, pairs);
            defer gpa.free(ids);
            const routed = try ex.stages(o, stacks.routed, x, pick, pairs, slots);
            const shared = try ex.stages(o, stacks.shared.?, x, 0, rows, 1);
            const ry = try compare(t, routed, stacks.routed, x, ids, pairs, slots);
            defer gpa.free(ry);
            const sy = try compare(t, shared, stacks.shared.?, x, &.{}, rows, 1);
            defer gpa.free(sy);
            var dyr = try t.upload(ry);
            defer dyr.free();
            var dys = try t.upload(sy);
            defer dys.free();
            const guarded = try gpa.alloc(u16, rows * d + 16);
            defer gpa.free(guarded);
            @memset(guarded, 0x5aa5);
            var output = try t.upload(guarded);
            defer output.free();
            try o.moeCombineGate(at(dyr), wts, at(dys), .{ .ptr = at(output) + 16, .kind = .bf16 }, rows, slots, d, 0, 0);
            const want = try read(u16, t, at(output), guarded.len);
            defer gpa.free(want);
            try exact.require(std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(want[8..][0 .. rows * d]));
            for (want[0..8]) |v| try std.testing.expectEqual(@as(u16, 0x5aa5), v);
            for (want[8 + rows * d ..]) |v| try std.testing.expectEqual(@as(u16, 0x5aa5), v);
        }
    };
    const input_after = try read(u16, t, at(dx), input.len);
    defer gpa.free(input_after);
    try std.testing.expectEqualSlices(u16, &input, input_after);
    const weight_after = try snapshot(t, &stored);
    defer gpa.free(weight_after);
    try exact.require(weight_before, weight_after);
}
