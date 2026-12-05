//! Saves and restores the engine views while a shared session owns its encoder.
const fz = @import("replay.zig");
const Engine = @import("engine.zig").Engine;
const Session = @import("session.zig").Session;
const Buf = fz.Buf;

pub const Binding = struct {
    model: *fz.Model,
    host: @FieldType(Engine, "host"),
    cins: [2]Buf,
    select: ?fz.Select,
    shape: @TypeOf(@as(fz.Select, undefined).q_shape),
    passed: @FieldType(Engine, "passed"),
    pub fn restore(old: Binding, e: *Engine) void {
        e.m = old.model;
        e.host = old.host;
        e.cins = old.cins;
        e.r.sel = old.select;
        e.r.shapes.put(e.r.arena, "Kc_shape", old.shape) catch unreachable;
        e.passed = old.passed;
    }
};

pub fn bind(e: *Engine, s: *Session) !Binding {
    const old: Binding = .{ .model = e.m, .host = e.host, .cins = e.cins, .select = e.r.sel, .shape = e.r.shapes.get("Kc_shape").?, .passed = e.passed };
    try e.r.shapes.put(e.r.arena, "Kc_shape", s.shape);
    e.m = &s.m;
    e.host = .{ .rows = s.m.t.rows, .mdims = s.m.t.mdims, .pos8 = s.m.t.pos8, .nk8 = s.m.t.nk8, .kvmeta = s.m.t.kvmeta, .slots = s.m.mtp.slots };
    e.cins[0] = s.m.ple.cin;
    e.r.sel = s.select[e.r.shape.attentionLayerCount(s.m.has_mtp) - 1];
    e.passed = null;
    e.hostMode();
    return old;
}

test "Flash Next memory: bind selects the active shape's last selector slot when has_mtp is false" {
    const std = @import("std");
    const shape_mod = @import("flashnext_memory").shape;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var r: fz.Run = undefined;
    r.arena = arena.allocator();
    r.shape = shape_mod.qwen4_35b;
    r.has_mtp = false;
    r.gpu_round = false;
    r.sel = null;
    r.shapes = .empty;
    try r.shapes.put(r.arena, "Kc_shape", undefined);
    var m: fz.Model = undefined;
    m.r = &r;
    m.has_mtp = false;
    var e: Engine = undefined;
    e.r = &r;
    e.m = &m;
    e.passed = null;
    var s: Session = .{ .m = m };
    const catch_n = r.shape.attentionLayerCount(false);
    try std.testing.expectEqual(@as(usize, 10), catch_n);
    var dummy: fz.Variant = undefined;
    var sel_stub: fz.Select = undefined;
    sel_stub.pool = &dummy;
    sel_stub.scores = &dummy;
    sel_stub.select = &dummy;
    for (s.select[0..catch_n]) |*sel| sel.* = sel_stub;
    const old = try bind(&e, &s);
    defer old.restore(&e);
    try std.testing.expect(e.r.sel != null);
    try std.testing.expectEqual(&dummy, e.r.sel.?.scores);
}
