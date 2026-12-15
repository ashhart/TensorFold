//! HIP family metadata over inert host objects, without a HIP runtime or device.
const std = @import("std");
const check = @import("draft_sources_check.zig").check;
const present = @import("draft_sources_check.zig").present;
const DraftKv = @import("engine_api").DraftKv;

fn expectKv(want: ?DraftKv, got: ?DraftKv) !void {
    try std.testing.expectEqual(want, got);
}

test "draft sources: HIP Qwen dense and MoE checkpoint heads and explicit zero" {
    const q = @import("qwen3_5");
    var e: q.engine.Engine = undefined;
    var view: @typeInfo(@FieldType(q.engine.Engine, "bridge")).pointer.child = undefined;
    view.model.act = .bf16;
    e.bridge = &view;
    var b: q.hip_lanes.Hip = undefined;
    var head: @typeInfo(@TypeOf(b.head.?)).pointer.child = undefined;
    head.k.len = 96;
    head.v.len = 32;
    b.e = &e;
    b.costs = .{};
    e.o.batch_rows = 16;
    e.o.policy.mtp.drafts = 3;
    b.head = null;
    try check(b.facts(), null, true, false);
    try expectKv(null, b.facts().draft_kv);
    b.head = &head;
    try check(b.facts(), null, true, true);
    try expectKv(.{ .bytes = 128, .dtype = .bf16, .scope = .rank }, b.facts().draft_kv);
    e.o.policy.mtp.drafts = 0;
    try check(b.facts(), null, true, false);
}

test "draft sources: HIP Nemotron checkpoint head and explicit zero" {
    const n = @import("nemotron");
    var e: n.engine.Engine = undefined;
    var b: n.lanes.Hip = undefined;
    var keys: [2]@TypeOf(e.pool.keys[0]) = undefined;
    var values: [2]@TypeOf(e.pool.values[0]) = undefined;
    keys[1].len = 64;
    values[1].len = 48;
    e.pool.keys = &keys;
    e.pool.values = &values;
    e.mtp_slot = 1;
    e.act = .f16;
    b.e = &e;
    b.costs = .{};
    e.window = 4;
    e.plan.rows = 16;
    e.plan.slots = 4;
    e.o.policy.mtp.drafts = 3;
    b.head = null;
    try check(b.facts(), null, true, false);
    try expectKv(null, b.facts().draft_kv);
    b.head = present(@TypeOf(b.head.?));
    try check(b.facts(), null, true, true);
    try expectKv(.{ .bytes = 112, .dtype = .f16, .scope = .rank }, b.facts().draft_kv);
    e.o.policy.mtp.drafts = 0;
    try check(b.facts(), null, true, false);
    try expectKv(null, b.facts().draft_kv);
}

test "draft sources: HIP Flash Next checkpoint head and explicit zero" {
    const f = @import("flashnext");
    var e: f.engine.Engine = undefined;
    var b: f.lanes.Fx = undefined;
    var head: @TypeOf(e.weights.model.mtp.?) = undefined;
    // every whole-number dimension 1: the head's KV cache is one head of width 1 per position
    const Dims = @TypeOf(head.dims);
    inline for (comptime std.meta.fieldNames(Dims)) |name| {
        if (@FieldType(Dims, name) == usize) @field(head.dims, name) = 1;
    }
    e.o.capacity = 16;
    e.act = .bf16;
    b.e = &e;
    b.streams = 4;
    b.drafts = 3;
    e.weights.model.mtp = null;
    try check(b.facts(), null, true, false);
    try expectKv(null, b.facts().draft_kv);
    e.weights.model.mtp = head;
    try check(b.facts(), null, true, true);
    try expectKv(.{ .bytes = 2 * 16 * 2, .dtype = .bf16, .scope = .stream_limit }, b.facts().draft_kv);
    b.drafts = 0;
    try check(b.facts(), null, true, false);
    try expectKv(null, b.facts().draft_kv);
}

test "d512 osplit startup: the HIP open refuses TF_CUDA_PREFILL_D512_OSPLIT before checkpoint or device work" {
    try @import("d512_osplit_open_test.zig").check(@import("hip.zig").open, .{ .dir = "missing-d512-osplit", .model_type = "qwen3_5", .slide = true }, @import("sys").d512_osplit.unwired("HIP"), "--slide: qwen3_5");
}
