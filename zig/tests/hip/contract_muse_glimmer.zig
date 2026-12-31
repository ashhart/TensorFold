//! Muse Glimmer's contract entry: lossless text kernels of the muse_glimmer image through gates 1-4, then controls.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const Profile = @import("contract_entry.zig").Profile;
const Ops = @import("muse_glimmer_ops").Ops;
const norm = @import("contract_muse_glimmer_norm.zig");
const qk = @import("contract_muse_glimmer_qk.zig");
const point = @import("contract_muse_glimmer_point.zig");
const tail = @import("contract_muse_glimmer_tail.zig");

const g = core.contract.gates;

/// The tests a run owns; each keeps its own buffers, so the list holds pointers into this.
const Set = struct {
    norms: [std.enums.values(norm.Which).len]norm.Norm = undefined,
    qks: [2]qk.Qk = undefined,
    qk_kvs: [2]qk.Qk = undefined,
    short: qk.Qk = undefined,
    short_kv: qk.Qk = undefined,
    softcap: point.Softcap = undefined,
    argmax_f32: [2]point.ArgmaxF32 = undefined,
    snaps: [std.enums.values(point.SnapMode).len]point.SnapCopy = undefined,
    e4m3: [2]point.E4m3ToBf16 = undefined,
    tails: [2]tail.Tail = undefined,
    tail_ctl: tail.Tail = undefined,

    fn init(t: *Set, a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const Ops, l: *const hip.Launcher, profile: Profile) void {
        for (&t.norms, std.enums.values(norm.Which)) |*x, w| x.* = .init(a, r, s, ops, w, profile);
        for (&t.qks, [_]bool{ true, false }) |*x, rope| x.* = .init(a, r, s, ops, rope, profile);
        for (&t.qk_kvs, [_]bool{ true, false }) |*x, rope| {
            x.* = .init(a, r, s, ops, rope, profile);
            x.kv = true;
        }
        t.short = .init(a, r, s, ops, true, profile);
        t.short.short = true;
        t.short_kv = .init(a, r, s, ops, true, profile);
        t.short_kv.short = true;
        t.short_kv.kv = true;
        t.softcap = .init(a, r, s, ops, profile);
        for (&t.argmax_f32, [_]bool{ false, true }) |*x, ctl| x.* = .init(a, r, s, ops, ctl, profile);
        for (&t.snaps, std.enums.values(point.SnapMode)) |*x, mode| x.* = .init(a, r, s, ops, mode, profile);
        for (&t.e4m3, [_]bool{ false, true }) |*x, ctl| x.* = .init(a, r, s, ops, ctl, profile);
        for (&t.tails, std.enums.values(tail.Which)) |*x, w| x.* = .init(a, r, s, ops, l, w, profile);
        t.tail_ctl = .init(a, r, s, ops, l, .o, profile);
        t.tail_ctl.control = true;
    }

    fn deinit(t: *Set) void {
        for (&t.norms) |*x| x.deinit();
        for (&t.qks) |*x| x.deinit();
        for (&t.qk_kvs) |*x| x.deinit();
        t.short.deinit();
        t.short_kv.deinit();
        t.softcap.deinit();
        for (&t.argmax_f32) |*x| x.deinit();
        for (&t.snaps) |*x| x.deinit();
        for (&t.e4m3) |*x| x.deinit();
        for (&t.tails) |*x| x.deinit();
        t.tail_ctl.deinit();
    }

    fn list(t: *Set, a: std.mem.Allocator, out: *std.ArrayList(g.Kernel)) !void {
        for (&t.norms) |*x| try out.append(a, x.kernel());
        for (&t.qks) |*x| try out.append(a, x.kernel());
        for (&t.qk_kvs) |*x| try out.append(a, x.kernel());
        try out.append(a, t.softcap.kernel());
        for (&t.argmax_f32) |*x| try out.append(a, x.kernel());
        for (&t.snaps) |*x| try out.append(a, x.kernel());
        for (&t.e4m3) |*x| try out.append(a, x.kernel());
        const r16_ok, const r32_ok = tail.tailOccupancy(t.tails[0].rig.r, t.tails[0].ops);
        if (t.tails[0].l.nvfp4_wmma.wmma12 and (r16_ok or r32_ok)) {
            for (&t.tails) |*x| try out.append(a, x.kernel());
            try out.append(a, t.tail_ctl.kernel());
        } else std.debug.print("N/A  hip Muse Glimmer nv4 tail: not served off gfx12 or insufficient CU occupancy\n", .{});
        try out.append(a, t.short.kernel());
        try out.append(a, t.short_kv.kernel());
    }
};

/// Every Muse Glimmer text kernel at the served shapes (smoke: the decode ones), then the planted controls.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var ops = try Ops.load(&r, 0);
    defer ops.unload();
    var l = try hip.Launcher.load(&r, .{}, hip.kernels.images);
    defer l.unload();
    const set = try a.create(Set);
    defer a.destroy(set);
    set.init(a, &r, s, &ops, &l, profile);
    defer set.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    try set.list(a, &kernels);
    var t: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6d67, &t);
    return t;
}
