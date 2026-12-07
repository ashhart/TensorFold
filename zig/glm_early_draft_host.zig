//! Real MTP draft scheduling recorded on the host; no shaders or Metal device execute.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("src/families/glm/config.zig");
const wts = @import("src/families/glm/weights.zig");
const st = @import("src/families/glm/state.zig");
const Slots = @import("src/families/glm/slots.zig").Slots;
const Win = @import("src/families/glm/slots.zig").Win;
const Engine = @import("src/families/glm/engine.zig").Engine;
const Kernels = @import("src/families/glm/kernels.zig").Kernels;

const a = std.testing.allocator;

fn blank(value: anytype) void {
    const T = @typeInfo(@TypeOf(value)).pointer.child;
    switch (@typeInfo(T)) {
        .@"struct" => |info| inline for (info.field_names) |name| {
            blank(&@field(value.*, name));
        },
        .array => for (&value.*) |*item| blank(item),
        .optional => value.* = null,
        .@"union" => |info| {
            var payload: @FieldType(T, info.field_names[0]) = undefined;
            blank(&payload);
            value.* = @unionInit(T, info.field_names[0], payload);
        },
        .int, .float => value.* = 0,
        .bool => value.* = false,
        else => {},
    }
}

fn prepare(value: anytype, dummy: wts.Ref, next_id: *usize) void {
    const P = @TypeOf(value);
    const T = @typeInfo(P).pointer.child;
    if (T == wts.Ref) {
        value.* = dummy;
        return;
    }
    if (T == wts.Affine) {
        value.* = .{ .w = dummy, .s = dummy, .b = dummy, .n = 64, .k = 64, .bits = 4, .group = 64 };
        return;
    }
    if (T == mtl.Pipeline) {
        value.* = .{ .id = @ptrFromInt(next_id.*) };
        next_id.* += 16;
        return;
    }
    switch (@typeInfo(T)) {
        .pointer => {},
        .@"struct" => |info| inline for (info.field_names) |name| {
            prepare(&@field(value.*, name), dummy, next_id);
        },
        .array => for (&value.*) |*item| prepare(item, dummy, next_id),
        .optional => if (value.*) |*item| prepare(item, dummy, next_id),
        .@"union" => switch (value.*) {
            inline else => |*item| prepare(item, dummy, next_id),
        },
        else => {},
    }
}

fn count(record: *const mtl.Record, id: mtl.objc.Id) usize {
    var n: usize = 0;
    for (record.passes[0..record.pass_count]) |pass| {
        if (pass.pipeline == id) n += 1;
    }
    return n;
}

fn first(record: *const mtl.Record, id: mtl.objc.Id) !*const mtl.Pass {
    for (record.passes[0..record.pass_count]) |*pass| {
        if (pass.pipeline == id) return pass;
    }
    return error.MissingPass;
}

fn nth(record: *const mtl.Record, id: mtl.objc.Id, wanted: usize) !*const mtl.Pass {
    var n: usize = 0;
    for (record.passes[0..record.pass_count]) |*pass| {
        if (pass.pipeline == id) {
            if (n == wanted) return pass;
            n += 1;
        }
    }
    return error.MissingPass;
}

fn bound(pass: *const mtl.Pass, expected: wts.Ref, offset: usize) !void {
    return boundAt(pass, 0, expected, offset);
}

fn boundAt(pass: *const mtl.Pass, index: usize, expected: wts.Ref, offset: usize) !void {
    const got = pass.buffers[index];
    try std.testing.expect(got.buffer != null);
    try std.testing.expect(got.buffer.?.id == expected.buf.id);
    try std.testing.expectEqual(expected.off + offset, got.offset);
}

fn externalEncode(_: *anyopaque, _: *Slots, _: mtl.CommandBuffer, _: mtl.ComputeEncoder, _: []const Win) void {}
fn externalLand(_: *anyopaque, _: *Slots, _: bool) void {}

fn checkCase(early: bool, external: bool, fused: bool) !void {
    var record: mtl.Record = .{ .gpa = a, .record_passes = true };
    defer record.deinit();
    var e: Engine = .{
        .gpa = a,
        .device = record.device(),
        .queue = record.queue(),
        .event = .{},
        .c = undefined,
        .k = undefined,
        .w = undefined,
        .arena = undefined,
        .s = undefined,
        .sc = undefined,
        .prompt_ids = undefined,
        .pick_ring = undefined,
        .pr = null,
        .ep = null,
        .ep_arena = undefined,
    };
    e.gpa = a;
    e.device = record.device();
    e.queue = record.queue();
    e.c = .{
        .hidden = 64,
        .vocab = 64,
        .dense_inter = 64,
        .experts = 8,
        .own = .{ 0, 8 },
        .inter = .{ 0, 8 },
        .topk = 2,
        .moe_inter = 8,
        .shared_inter = 8,
        .kda_heads = 2,
        .kda_dim = 1,
        .conv = 3,
        .mla_heads = 2,
        .nope = 4,
        .v_dim = 4,
        .q_lora = 8,
        .kv_lora = 8,
        .i_heads = 2,
        .i_dim = 4,
        .i_topk = 16,
        .kpool = 4,
    };
    e.arena = .{ .device = e.device, .gpa = a, .dry = true };
    defer e.arena.deinit();
    const initialized = try st.init(&e.arena, &e.c, 256);
    e.s = initialized.state;
    e.sc = initialized.scratch;
    const host_buffer = try e.device.buffer(@max(e.arena.bytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    defer host_buffer.deinit();
    const host_ref: wts.Ref = .{ .buf = host_buffer };
    var next_id: usize = 0x1000;
    prepare(&e.s, host_ref, &next_id);
    prepare(&e.sc, host_ref, &next_id);

    var weights: wts.Weights = undefined;
    blank(&weights);
    weights.buffers = .empty;
    weights.gpa = a;
    const mtp_layer = &weights.layers[e.c.layers];
    mtp_layer.attn = .{ .mla = undefined };
    blank(&mtp_layer.attn.mla);
    mtp_layer.mlp = .{ .moe = undefined };
    blank(&mtp_layer.mlp.moe);
    var mtp_w: wts.Mtp = undefined;
    blank(&mtp_w);
    weights.mtp = mtp_w;
    var kernels: Kernels = undefined;
    blank(&kernels);
    prepare(&weights, e.sc.normed, &next_id);
    weights.embed.group = if (fused) 64 else 32;
    prepare(&kernels, e.sc.normed, &next_id);
    e.w = &weights;
    e.k = &kernels;
    e.ev = 0;
    e.event = .{};
    e.committed = 0;
    e.dflash = null;
    e.draft_vocab = e.c.vocab;
    e.ep = null;
    e.fused_route = true;
    e.early_draft = early;
    var slots = try Slots.init(a, &e, 1);
    prepare(&slots, host_ref, &next_id);
    for (slots.slots) |*item| prepare(item, host_ref, &next_id);
    defer slots.deinit(a);
    var external_ctx: u8 = 0;
    if (external) slots.follow = .{ .ctx = &external_ctx, .encode = externalEncode, .land = externalLand };
    const slot = &slots.slots[0];
    slot.used = true;
    slot.mtp = true;
    slot.seen = 0;
    slot.width = 3;
    slot.s.mtp_pos = 7;
    slot.row0 = 2;
    slot.s.pos = 0;

    try slots.draftAll(&.{.{ .slot = 0, .prompt = false, .follow = &.{ 11, 12, 13 }, .depth = 2 }});
    try std.testing.expectEqual(@as(@TypeOf(slot.held_n), 2), slot.held_n);
    try std.testing.expectEqual(@as(@TypeOf(slot.s.mtp_pos), 10), slot.s.mtp_pos);
    try std.testing.expectEqual(if (early) @as(usize, 2) else @as(usize, 7), count(&record, e.k.copy_u32.id));
    try std.testing.expectEqual(@as(usize, 2), count(&record, e.k.qmv_x.id));
    const qr = try first(&record, e.k.qmv_qr.id);
    const qr_offset = if (early) 2 * @as(usize, e.c.q_lora) * 2 else 0;
    try bound(qr, e.sc.qr, qr_offset);
    const add = try first(&record, e.k.add.id);
    if (early) {
        try bound(add, e.sc.m_x, 2 * @as(usize, e.c.hidden) * 2);
    } else {
        try bound(add, slots.lasts, 0);
    }
    const input = if (early) e.sc.hidden else slots.rows;
    const input_offset: usize = if (early) 2 * @as(usize, e.c.hidden) * 2 else 0;
    if (fused) {
        const prep = try first(&record, e.k.mtp_prep_4b.id);
        try boundAt(prep, 6, input, input_offset);
    } else {
        const hnorm = try nth(&record, e.k.rms.id, 1);
        try bound(hnorm, input, input_offset);
    }
    try std.testing.expectEqual(@as(usize, 0), record.waits);
    if (early and !external) {
        try std.testing.expect(slots.open == null);
        try std.testing.expect(slots.launched != null);
        try std.testing.expectEqual(@as(usize, 1), record.commits);
        try std.testing.expectEqual(@as(usize, 1), record.fence_updates);
    } else {
        try std.testing.expect(slots.open != null);
        try std.testing.expect(slots.launched == null);
        try std.testing.expectEqual(@as(usize, 0), record.commits);
        try std.testing.expectEqual(@as(usize, 0), record.fence_updates);
    }
    record.record_passes = false;
    try slots.flush();
    try std.testing.expect(slots.open == null and slots.launched == null);
    try std.testing.expectEqual(@as(usize, 1), record.commits);
    try std.testing.expectEqual(@as(usize, 1), record.waits);
}

test "GLM Metal early draft: exact single-request bindings and early commit are opt-in" {
    for ([_]bool{ false, true }) |fused| {
        try checkCase(false, false, fused);
        try checkCase(true, false, fused);
        try checkCase(true, true, fused);
    }
}
