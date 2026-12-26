//! The DSpark draft's init at each failing allocation: every device buffer it made is freed, none left to a leak.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const model = @import("model.zig");
const weights = @import("weights.zig");
const dspark = @import("dspark.zig");
const drafter = @import("drafter.zig");
const lanes = @import("lanes");
const t = std.testing;

/// A driver whose device memory is the testing allocator's: a buffer never freed is a leak it reports.
const Fake = struct {
    var held: [64][]u8 = undefined;
    var n: usize = 0;

    fn alloc(p: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
        if (n == held.len) return cuda.abi.error_not_ready;
        const b = t.allocator.alloc(u8, len) catch return cuda.abi.error_not_ready;
        held[n] = b;
        n += 1;
        p.* = @intFromPtr(b.ptr);
        return 0;
    }

    fn free(p: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        for (held[0..n], 0..) |b, i| {
            if (@intFromPtr(b.ptr) != p) continue;
            t.allocator.free(b);
            n -= 1;
            held[i] = held[n];
            return 0;
        }
        return cuda.abi.error_not_ready;
    }

    fn copy(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn context() callconv(.c) cuda.abi.Result {
        return 0;
    }

    /// A download reads the host bytes a fake device address names (a discrete device: no bounce).
    fn down(dst: ?*anyopaque, src: cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
        downloads += 1;
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..len], @as([*]const u8, @ptrFromInt(src))[0..len]);
        return 0;
    }
    var downloads: usize = 0;

    fn device(dev: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        dev.* = 0;
        return 0;
    }

    fn attribute(v: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        v.* = 0;
        return 0;
    }
};

/// The fake driver, a draft folder whose confidence head sits at `confidence` (0: none) and a model on them.
const Rig = struct {
    d: cuda.Driver,
    w: weights.Weights,
    k: model.Kernels,
    m: model.Model,

    fn init(r: *Rig, c: config.Config, confidence: u64) void {
        r.d.api.cuMemAlloc_v2 = Fake.alloc;
        r.d.api.cuMemFree_v2 = Fake.free;
        r.d.api.cuMemcpyHtoD_v2 = Fake.copy;
        r.d.api.cuStreamSynchronize = Fake.sync;
        r.d.api.cuCtxSynchronize = Fake.context;
        r.d.api.cuMemcpyDtoH_v2 = Fake.down;
        r.d.api.cuCtxGetDevice = Fake.device;
        r.d.api.cuDeviceGetAttribute = Fake.attribute;
        Fake.n = 0;
        Fake.downloads = 0;
        const lin: cuda.qmmf.Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 256, .k = 256, .npad = 256 };
        r.w = .{ .gpa = t.allocator, .config = c, .head = lin, .draft = .{
            .layers = &.{},
            .proj = lin,
            .proj_norm = 0,
            .norm = 0,
            .fold_fnw = 0,
            .fold_base = 0,
            .fold_scale = 1,
            .w1 = 0,
            .w2 = lin,
            .confidence = confidence,
        } };
        r.k.lane.clusters = false; // partBytes reads only this of the lane
        r.m.d = &r.d;
        r.m.w = &r.w;
        r.m.k = &r.k;
        r.m.rows = model.window_rows;
        r.m.split = false;
        r.m.hb = std.mem.zeroes(@TypeOf(r.m.hb));
        r.m.hb.qrn = 1;
        r.m.hb.q = 2;
    }
};

test "the DSpark draft's init frees its device buffers at any failed allocation, the fold scale's before its append" {
    try checkDraft(false);
    try checkDraft(true);
}

fn checkDraft(split: bool) !void {
    var problem: config.Problem = .{};
    const c = try config.parse(t.allocator, @import("config_edit.zig").release_json, &problem);
    var r: Rig = undefined;
    r.init(c, 0);
    r.m.split = split;
    if (split) r.m.hb.q = 0;
    var fail: usize = 0;
    while (true) : (fail += 1) {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail });
        var x = dspark.Draft.init(failing.allocator(), &r.m, true) catch |e| {
            if (e != error.OutOfMemory) return e;
            try t.expectEqual(@as(usize, 0), Fake.n); // index 0 is the fold scale's append
            continue;
        };
        try t.expectEqual(r.m.hb.qrn, x.hb.qrn);
        if (split) {
            try t.expect(x.hb.q != 0 and x.hb.y != 0 and x.hb.halves != 0);
            try t.expect(r.m.hb.q == 0 and r.m.hb.halves == 0);
        } else {
            try t.expectEqual(r.m.hb.q, x.hb.q);
        }
        x.deinit();
        try t.expectEqual(@as(usize, 0), Fake.n);
        try t.expect(fail > 0);
        break;
    }
}

test "the DSpark draft's init without the chances reads and allocates nothing more for a folder with a confidence head" {
    var problem: config.Problem = .{};
    const c = try config.parse(t.allocator, @import("config_edit.zig").release_json, &problem);
    var made: [2][3]usize = undefined; // live host allocations, device buffers, the head's floats
    for ([_]u64{ 0, 1 }, &made) |head, *got| {
        var r: Rig = undefined;
        r.init(c, head); // 1: a head no read may reach (the fake driver has no download)
        var counting = std.testing.FailingAllocator.init(t.allocator, .{});
        var x = try dspark.Draft.init(counting.allocator(), &r.m, false);
        defer x.deinit();
        // live, not made: a list's growth reallocates or resizes in place as the heap allows
        got.* = .{ counting.allocations - counting.deallocations, Fake.n, x.conf.len };
    }
    try t.expectEqual(made[0], made[1]);
    try t.expectEqual(@as(usize, 0), made[1][2]);
    try t.expect(made[1][0] > 0 and made[1][1] > 0); // the counts see init's own
}

/// The drafter on the rig without its device teardown (the rig has no stream): the draft's own buffers, then itself.
fn drop(d: *drafter.Drafter) void {
    d.entries.deinit(d.gpa);
    d.x.deinit();
    d.gpa.destroy(d);
}

test "the DSpark drafter prices no verify row unless asked and the folder has a confidence head, then reads it once" {
    var problem: config.Problem = .{};
    const c = try config.parse(t.allocator, @import("config_edit.zig").release_json, &problem);
    const wide = c.hidden + c.dspark.rank;
    const head = try t.allocator.alloc(u16, wide);
    defer t.allocator.free(head);
    for (head, 0..) |*h, i| h.* = @intCast(0x3f80 + (i % 64)); // bf16 1.0 and its next 63 words
    const at: u64 = @intFromPtr(head.ptr);
    // TF_ERNIE55_CONFIDENCE=0 (native reads false): a folder with a head is never read and never priced
    for ([_]u64{ 0, at }) |where| {
        var r: Rig = undefined;
        r.init(c, where);
        const d = try drafter.Drafter.init(t.allocator, &r.m, false);
        defer drop(d);
        try t.expect(!d.chances and !d.drafter().facts().chances);
        try t.expectEqual(@as(usize, 0), d.x.conf.len + d.x.chance.len + d.x.w1row.len);
        try t.expectEqual(@as(usize, 0), Fake.downloads);
    }
    // 1 on a folder without a head: still nothing priced and nothing read
    {
        var r: Rig = undefined;
        r.init(c, 0);
        const d = try drafter.Drafter.init(t.allocator, &r.m, true);
        defer drop(d);
        try t.expect(!d.chances and !d.drafter().facts().chances);
        try t.expectEqual(@as(usize, 0), d.x.conf.len + Fake.downloads);
    }
    // 1 with a head: one download, its words widened exactly, a chance per block row
    var r: Rig = undefined;
    r.init(c, at);
    const d = try drafter.Drafter.init(t.allocator, &r.m, true);
    defer drop(d);
    try t.expect(d.chances and d.drafter().facts().chances);
    try t.expectEqual(@as(usize, 1), Fake.downloads);
    try t.expectEqual(wide, d.x.conf.len);
    for (d.x.conf, head) |f, h| try t.expectEqual(@as(u32, h) << 16, @as(u32, @bitCast(f)));
    try t.expectEqual(@as(usize, c.dspark.block), d.x.chance.len);
    try t.expectEqual(@as(usize, c.dspark.rank), d.x.w1row.len);
}

test "the DSpark drafter's chances: a greedy held prefix only, none for a sampled, stale, absorbed or unknown stream" {
    var problem: config.Problem = .{};
    const c = try config.parse(t.allocator, @import("config_edit.zig").release_json, &problem);
    const head = try t.allocator.alloc(u16, c.hidden + c.dspark.rank);
    defer t.allocator.free(head);
    @memset(head, 0);
    var r: Rig = undefined;
    r.init(c, @intFromPtr(head.ptr));
    const d = try drafter.Drafter.init(t.allocator, &r.m, true);
    defer drop(d);
    var s: [2]lanes.Stream = undefined; // keys alone: chances reads no stream field
    var e: drafter.Entry = .{ .ctx = undefined, .count = 3, .greedy = true };
    e.reach[0..3].* = .{ 0.75, 0.5, 0.25 };
    try d.entries.put(t.allocator, &s[0], &e);
    const v = d.drafter();
    var got: [4]f64 = @splat(-1);
    try t.expect(try v.chances(&s[0], got[0..2]));
    try t.expectEqualSlices(f64, &.{ 0.75, 0.5, -1, -1 }, &got);
    try t.expect(try v.chances(&s[0], got[0..3]));
    try t.expect(!try v.chances(&s[0], got[0..4])); // deeper than the held block: refused
    try t.expect(!try v.chances(&s[1], got[0..1])); // a stream with no context
    e.greedy = false; // a sampled stream's hold gives the depth rule nothing
    try t.expect(!try v.chances(&s[0], got[0..1]));
    e.greedy = true;
    e.count = 0; // absorb resets the count: the old reach is stale
    try t.expect(!try v.chances(&s[0], got[0..1]));
    try t.expectEqualSlices(f64, &.{ 0.75, 0.5, 0.25, -1 }, &got); // the refusals wrote nothing
}

test "DSpark absorbs successive suffix copies without holding another block" {
    const gpa = t.allocator;
    var problem: config.Problem = .{};
    const c = try config.parse(gpa, @import("config_edit.zig").release_json, &problem);
    var rig: Rig = undefined;
    rig.init(c, 0);
    const d = try drafter.Drafter.init(gpa, &rig.m, false);
    defer drop(d);

    // Use the served facts, counting the calls at the drafter boundary without running a kernel.
    var head: lanes.drafted_fixture.FakeDrafter = .{ .facts_ = d.drafter().facts() };
    defer head.deinit();
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var wrapped = try lanes.drafted.Drafted.init(gpa, target.backend(), head.drafter());
    defer wrapped.deinit();
    var cfg = try lanes.Config.init(gpa, wrapped.facts(.{ .exact_width = model.window_rows }), 8, 7);
    defer cfg.deinit(gpa);
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();

    // The fake target repeats every 16 tokens. Its prompt ends eight tokens into the repeat.
    var ids: [49]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = lanes.fake.next(ids[0..i], null, i);
    var copy = try lanes.proposer.SuffixLookup.init(gpa, .{});
    defer copy.deinit();
    var s = try lanes.Stream.init(gpa, .{ .id = "copy", .prompt = ids[0..24], .max_new = ids.len - 24, .drafts = true, .proposer = copy.proposer() });
    defer s.deinit(gpa);
    try engine.addStream(&s);
    const initial = head.holds;
    while (engine.activeCount() > 0) try engine.step();
    try t.expectEqualSlices(u32, ids[24..], s.emitted());
    try t.expect(copy.accepted_tokens > c.dspark.block);
    try t.expectEqual(initial, head.holds);
}
