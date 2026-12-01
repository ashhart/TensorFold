//! GLM disk steps across ranks on host memory and a fake link: a failed blank, byte order, refusals, shared bytes.
const std = @import("std");
const cuda = @import("cuda");
const ranks = @import("cuda_disk_ranks.zig");
const image = @import("cuda_disk_image.zig");
const follow = @import("cuda_follow.zig");
const snapshots = @import("cuda_snapshots.zig");
const pages = @import("cuda_snapshot_pages.zig");
const fixture = @import("cuda_disk_image_test.zig");
const State = @import("cuda_state.zig").State;
const prompt_cuts = @import("cuda_prompt_cuts.zig");
const Seq = @import("cuda_engine_types.zig").Seq;
const Engine = @import("cuda_engine.zig").Engine;
const Kept = @import("cuda_engine.zig").Kept;
const t = std.testing;

/// The link's kernel and NCCL: the put kernel records each step's header; a broadcast fails, or brings a rank's bytes.
const Wire = struct {
    var fail = false;
    var odd: c_int = 0; // a rank whose bytes differ from rank 0's (0: none)
    var sent: [8]follow.Header = undefined;
    var steps: usize = 0;
    var casts: usize = 0;

    fn reset() void {
        fail = false;
        odd = 0;
        steps = 0;
        casts = 0;
    }
    fn byte(i: usize) u8 {
        return @truncate(i *% 13 +% 5);
    }
    fn put(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const w: *align(1) const follow.Words = @ptrCast(params.?[2].?);
        if (steps < sent.len) @memcpy(std.mem.asBytes(&sent[steps]), std.mem.sliceAsBytes(w.w[0..16]));
        steps += 1;
        return 0;
    }
    fn broadcast(_: cuda.abi.DevicePtr, dst: cuda.abi.DevicePtr, n: usize, _: cuda.nccl.DataType, root: c_int, _: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        if (fail) return 1;
        casts += 1;
        if (root != 0) for (@as([*]u8, @ptrFromInt(dst))[0..n], 0..) |*b, i| {
            b.* = byte(i) ^ @intFromBool(root == odd);
        };
        return 0;
    }
    fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0; // a discrete card: a download copies straight to the host
        return 0;
    }
};

/// A TP=2 engine's rank 0 over host memory (the fields the disk steps read), its snapshot pool and its link.
const Rig = struct {
    m: fixture.Model,
    d: cuda.Driver,
    lib: cuda.nccl.Library,
    seq: Seq,
    e: *Engine,
    buf: [64 + 64 * 4]u8 align(8), // the link's device buffer: header, then ids
    ids: [64]u32,
    link: follow.Link,

    fn init(x: *Rig) !void {
        const a = t.allocator;
        Wire.reset();
        try x.m.init();
        x.d = fixture.H.driver();
        x.d.api.cuLaunchKernel = Wire.put;
        x.d.api.cuLaunchKernelEx = @import("cuda_pdl.zig").forwardEx(Wire.put); // GLM's launches go through cuda_pdl
        x.d.api.cuCtxGetDevice = Wire.device;
        x.d.api.cuDeviceGetAttribute = Wire.attribute;
        x.lib = .{ .lib = undefined, .api = undefined };
        x.lib.api.ncclBroadcast = Wire.broadcast;
        x.seq = .{ .st = try State.initFormat(a, &x.d, &x.m.w, fixture.capacity, false) };
        errdefer x.seq.st.deinit();
        const e = try a.create(Engine);
        e.gpa = a;
        e.d = &x.d;
        e.c = x.m.w.config;
        e.share = x.m.w.share;
        e.cur = &x.seq;
        e.capacity = fixture.capacity;
        e.mtp = true;
        e.has_drafter = false;
        e.slot = 0;
        e.io = std.testing.io;
        e.prompt_profs = @splat(null);
        e.stream = .{ .d = &x.d, .handle = null };
        e.m.glue.put_words = .{ .d = &x.d, .handle = null };
        e.share_pages = false;
        e.snap_drafter = false; // no DFlash2 ring kept: a disk-read state never carries one
        e.drafter = null;
        e.next_snap = 1;
        e.announce = 0;
        e.snaps = .empty;
        e.dropped = .empty;
        e.snap_pages = null;
        x.e = e;
        errdefer x.free();
        try e.snaps.ensureTotalCapacity(a, 8);
        try e.dropped.ensureTotalCapacity(a, 9);
        e.snap_pages = try pages.Pool.init(a, &x.d, 256 << 20, false);
        x.link = .{ .d = &x.d, .lib = &x.lib, .comm = null, .stream = e.stream, .buf = .{ .d = &x.d, .ptr = @intFromPtr(&x.buf), .len = x.buf.len, .borrowed = true }, .ids = &x.ids, .gpa = a, .wait = false };
    }

    fn free(x: *Rig) void {
        const e = x.e;
        var it = e.snaps.valueIterator();
        while (it.next()) |s| snapshots.free(e, s);
        e.snaps.deinit(e.gpa);
        e.dropped.deinit(e.gpa);
        if (e.snap_pages) |*p| p.deinit();
        e.gpa.destroy(e);
    }

    fn deinit(x: *Rig) void {
        ranks.link = null;
        x.free();
        x.seq.st.deinit();
    }
};

const disk = @backingInt(follow.Kind.disk);

fn op(o: ranks.Op) u32 {
    return @backingInt(o);
}

test "GLM disk ranks: a blank whose step fails on the link gives rank 0's lease back, and the next step drops it" {
    var x: Rig = undefined;
    try x.init();
    defer x.deinit();
    ranks.link = &x.link;
    const pool = &x.e.snap_pages.?;
    const all = pool.spare();
    Wire.fail = true;
    try t.expectError(error.NcclFailed, ranks.blank(x.e, 2048));
    try t.expectEqual(@as(u32, 0), x.e.snaps.count());
    try t.expectEqual(all, pool.spare());
    try t.expectEqualSlices(u32, &.{1}, x.e.dropped.items); // the step may have reached the others: they drop it
    Wire.reset();
    const id = try ranks.blank(x.e, 2048);
    try t.expectEqual(@as(u64, 2), id); // the dropped id is not used again
    try t.expectEqual(@as(usize, 2), Wire.steps);
    try t.expectEqual(@backingInt(follow.Kind.drop), Wire.sent[0].kind);
    try t.expectEqual(@as(u32, 1), Wire.sent[0].n);
    try t.expectEqual(disk, Wire.sent[1].kind);
    try t.expectEqual(op(.blank), Wire.sent[1].flags);
    try t.expectEqual(id, Wire.sent[1].a);
    try t.expect(pool.spare() < all);
}

test "GLM disk ranks: rank 0's link carries the disk steps at TP only, and its deinit leaves none behind" {
    var x: Rig = undefined;
    try x.init();
    defer x.deinit();
    var l = x.link;
    l.ids = try t.allocator.alloc(u32, 4);
    l.lead(true, 1); // one rank: every op stays local
    try t.expect(l.asleep and ranks.link == null);
    l.lead(false, 2);
    try t.expect(!l.asleep and ranks.link == &l);
    var other = x.link;
    other.ids = try t.allocator.alloc(u32, 4);
    other.deinit(); // another link's end leaves rank 0's
    try t.expect(ranks.link == &l);
    l.deinit();
    try t.expect(ranks.link == null);
}

test "GLM disk ranks: a blank state takes bytes past its words and front only once sealed" {
    var x: Rig = undefined;
    try x.init();
    defer x.deinit();
    const at: u32 = 2048;
    const id = try ranks.blank(x.e, at); // one rank: no link
    const front: usize = @intCast(image.Words.bytes + image.front(try ranks.shape(x.e), at));
    const buf = try t.allocator.alloc(u8, front + 64);
    defer t.allocator.free(buf);
    @memset(buf, 0);
    try ranks.copy(x.e, id, 0, buf[0..front], false);
    try t.expectError(error.DiskOrder, ranks.copy(x.e, id, front - 8, buf[0..16], false)); // across the front
    try t.expectError(error.DiskOrder, ranks.copy(x.e, id, front, buf[0..1], true)); // read out, too
    try snapshots.seal(x.e, id, at - 1, .{ 0, 0 }, 0, 0);
    try ranks.copy(x.e, id, front - 8, buf[0..16], false);
    try ranks.copy(x.e, id, front, buf[0..1], true);
}

test "GLM disk ranks: a kept state's words carry the digest of the cuts its pass kept it under" {
    var x: Rig = undefined;
    try x.init();
    defer x.deinit();
    x.e.drafter = null; // keep reads the drafter only with DRAFT_KEEPWIN on, and this engine holds none
    const at: u32 = 2048;
    x.seq.st.pos = at;
    x.seq.st.pending = 0;
    x.seq.st.mtp_len = 0;
    try x.seq.cuts.append(t.allocator, 300); // one request start below `at`: the pass cut off the plain grid
    defer x.seq.cuts.deinit(t.allocator);
    const id = try snapshots.keep(x.e);
    const want = prompt_cuts.below(x.seq.cuts.items, at);
    try t.expect(want != 0);
    try t.expectEqual(want, (try ranks.wordsOf(x.e, id)).below); // the words gather writes into the image
    try t.expectEqual(want, x.e.snaps.get(id).?.below); // the snapshot a second gather reads them off
}

test "GLM disk ranks: a state read back keeps its file's digest, and resumes only a pass that cuts alike" {
    var x: Rig = undefined;
    try x.init();
    defer x.deinit();
    const at: u32 = 2348; // a grid point past a request start: the position a warm turn resumes at
    const cuts = [_]u32{300}; // the pass that kept the state: one start below `at`
    const kept = prompt_cuts.below(&cuts, at);
    try t.expect(kept != 0);
    const id = try ranks.blank(x.e, at);
    var k: Kept = .{ .id = id, .at = at };
    const file = image.Words{ .at = at, .mtp_len = 0, .base = 0, .mtp_base = 0, .cur = 0, .world = x.e.share.world, .below = kept };
    try ranks.unseal(x.e, &k, file.encode()); // what scatter does with the state's own file
    try t.expectEqual(kept, k.below);
    try t.expectEqual(kept, x.e.snaps.get(id).?.below);
    try t.expectEqual(@as(?i64, null), x.e.snaps.get(id).?.drafter_from); // no DFlash2 ring: prefillStart restarts it
    try t.expect(prompt_cuts.resumes(4 * at, &cuts, at, k.below)); // the same cuts below it: resumed
    try t.expect(!prompt_cuts.resumes(4 * at, &.{ 700, at }, at, k.below)); // another start below it: refused
    try t.expect(!prompt_cuts.resumes(4 * at, &cuts, at, 0)); // the digest a read back used to lose: refused
    const id2 = try ranks.blank(x.e, 4096); // a state on the plain grid round-trips with a zero digest
    var k2: Kept = .{ .id = id2, .at = 4096 };
    try ranks.unseal(x.e, &k2, (image.Words{ .at = 4096, .mtp_len = 0, .base = 0, .mtp_base = 0, .cur = 0, .world = x.e.share.world }).encode());
    try t.expectEqual(@as(u64, 0), k2.below);
    try t.expect(prompt_cuts.resumes(8192, &.{}, 4096, k2.below)); // the plain grid, as before
    try t.expect(!prompt_cuts.resumes(8192, &.{ 300, 4096 }, 4096, k2.below)); // a start below it: refused, as before
}

test "GLM disk ranks: a follower refuses a disk step rank 0 does not send, before its states or the link" {
    var x: Rig = undefined;
    try x.init();
    defer x.deinit();
    x.e.share.rank = 1;
    const room = x.link.ids.len * 4;
    const bad = [_]struct { h: follow.Header, n: usize }{
        .{ .h = .{ .kind = disk, .flags = 0 }, .n = 0 }, // no op
        .{ .h = .{ .kind = disk, .flags = op(.prefixes) + 1 }, .n = 0 }, // past the last op
        .{ .h = .{ .kind = disk, .flags = op(.seal), .a = 1 }, .n = 1 }, // words of another length
        .{ .h = .{ .kind = disk, .flags = op(.rows), .a = 1, .depth = 8 }, .n = 3 }, // a table of part pieces
        .{ .h = .{ .kind = disk, .flags = op(.rows), .a = 1, .depth = 9 }, .n = 4 }, // pieces of other bytes than the step's
        .{ .h = .{ .kind = disk, .flags = op(.rows), .a = 1, .depth = @intCast(room + 1) }, .n = 0 }, // past the link
        .{ .h = .{ .kind = disk, .flags = op(.take), .a = 1, .depth = @intCast(room + 1), .top_k = 0 }, .n = 0 }, // past the link
    };
    x.ids[0..4].* = .{ image.Words.bytes, 0, 8, 1 }; // one piece of 8 bytes for rank 1
    for (bad) |b| try t.expectError(error.BadStep, ranks.step(x.e, &x.link, b.h, x.ids[0..b.n]));
    x.e.share.world = 65; // more ranks than a gather holds
    try t.expectError(error.BadStep, ranks.step(x.e, &x.link, .{ .kind = disk, .flags = op(.prefixes) }, &.{}));
    try t.expectEqual(@as(u32, 0), x.e.snaps.count());
    try t.expectEqual(@as(usize, 0), Wire.casts);
}

test "GLM disk ranks: each other rank's shared bytes come from past its own prefix and must equal rank 0's" {
    var x: Rig = undefined;
    try x.init();
    defer x.deinit();
    ranks.link = &x.link;
    const prefixes = [_]u64{ 4096, 1024, 2048 }; // TP=3: each rank's own bytes first
    var shared: [100]u8 = undefined;
    for (&shared, 0..) |*b, i| b.* = Wire.byte(i);
    var theirs: [100]u8 = undefined;
    try ranks.same(x.e, 7, &prefixes, &shared, &.{}, &theirs);
    try t.expectEqual(@as(usize, 2), Wire.steps);
    for (Wire.sent[0..2], 1..) |h, r| {
        try t.expectEqual(op(.take), h.flags);
        try t.expectEqual(@as(u64, 7), h.a);
        try t.expectEqual(@as(u32, @intCast(r)), h.top_k);
        try t.expectEqual(image.Words.bytes + prefixes[r], h.seed);
        try t.expectEqual(@as(u32, theirs.len), h.depth);
    }
    // bytes a prompt pass does not write are left out: rank 0's as zeros, each other rank's whatever it holds there
    const loose = [_]image.Span{.{ .off = 10, .len = 20 }};
    image.clear(&loose, 0, &shared);
    try t.expectError(error.RanksDiffer, ranks.same(x.e, 7, &prefixes, &shared, &.{}, &theirs));
    try ranks.same(x.e, 7, &prefixes, &shared, &loose, &theirs);
    Wire.odd = 2;
    try t.expectError(error.RanksDiffer, ranks.same(x.e, 7, &prefixes, &shared, &loose, &theirs));
}

test "GLM disk ranks: rank 0 sends a block's pieces for every rank in as few steps as the link holds, and copies the shared ones itself" {
    var x: Rig = undefined;
    try x.init();
    defer x.deinit();
    ranks.link = &x.link;
    const at: u32 = 2048;
    const id = try ranks.blank(x.e, at);
    const own = (try ranks.shape(x.e)).prefix;
    var bytes: [440]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = Wire.byte(i);
    const w = image.Words.bytes;
    const pieces = [_]ranks.Piece{
        .{ .to = ranks.every, .off = w + 16, .bytes = bytes[0..100] }, // every rank's, past its own prefix
        .{ .to = 1, .off = w + 8, .bytes = bytes[100..140] },
        .{ .to = 2, .off = w, .bytes = bytes[140..440] }, // longer than the link's room (256 bytes) with the rest
    };
    try ranks.rows(x.e, id, &pieces);
    try t.expectEqual(@as(usize, 3), Wire.steps); // the blank, then two rows steps for the 440 bytes
    const want = [_]struct { depth: u32, n: u32 }{ .{ .depth = 256, .n = 12 }, .{ .depth = 184, .n = 4 } };
    for (Wire.sent[1..3], want) |h, g| {
        try t.expectEqual(disk, h.kind);
        try t.expectEqual(op(.rows), h.flags);
        try t.expectEqual(id, h.a);
        try t.expectEqual(g.depth, h.depth);
        try t.expectEqual(g.n, h.n);
    }
    var got: [100]u8 = undefined;
    try ranks.copy(x.e, id, own + w + 16, &got, true); // rank 0's own copy of the shared bytes
    try t.expectEqualSlices(u8, bytes[0..100], &got);
    try t.expectEqualSlices(u8, bytes[256..440], x.buf[64..][0..184]); // the last step's bytes went out whole
}

test "GLM disk ranks: a follower copies its pieces and the shared ones from the step's broadcast, and no other rank's" {
    var x: Rig = undefined;
    try x.init();
    defer x.deinit();
    x.e.share.rank = 1;
    const at: u32 = 2048;
    try snapshots.blankAs(x.e, 3, at);
    const own = (try ranks.shape(x.e)).prefix;
    const w = image.Words.bytes;
    var before: [64]u8 = undefined;
    try ranks.copy(x.e, 3, w, &before, true);
    for (x.buf[64..][0..100], 0..) |*b, i| b.* = Wire.byte(i); // the bytes as rank 0's broadcast leaves them
    const table = [_]u32{ w + 4, 0, 50, ranks.every, w + 8, 0, 30, 1, w, 0, 20, 2 };
    @memcpy(x.ids[0..table.len], &table);
    try ranks.step(x.e, &x.link, .{ .kind = disk, .flags = op(.rows), .a = 3, .depth = 100 }, x.ids[0..table.len]);
    var got: [50]u8 = undefined;
    try ranks.copy(x.e, 3, own + w + 4, &got, true);
    try t.expectEqualSlices(u8, x.buf[64..][0..50], &got);
    try ranks.copy(x.e, 3, w + 8, got[0..30], true);
    try t.expectEqualSlices(u8, x.buf[64 + 50 ..][0..30], got[0..30]);
    var after: [64]u8 = undefined;
    try ranks.copy(x.e, 3, w, &after, true);
    try t.expectEqualSlices(u8, before[0..8], after[0..8]); // rank 2's piece at w did not land here
    try t.expectEqual(@as(usize, 1), Wire.casts);
}

test "GLM live-half disk: rank words reject the other form and mixed parity before a state is restored" {
    const mode = try @import("cuda_disk_half_test.zig").Mode.init(true);
    defer mode.deinit();
    var x: Rig = undefined;
    try x.init();
    defer x.deinit();
    x.seq.st.cur[0] = 0;
    x.seq.st.cur[1] = 1;
    const id = try ranks.blank(x.e, 2048);
    var w: image.Words = .{ .at = 2048, .mtp_len = 0, .base = 0, .mtp_base = 0, .cur = 3, .world = 2 };
    try t.expectError(error.DiskKdaForm, ranks.decode(x.e, w.encode(), 2048));
    try t.expectEqual(@as(usize, 0), x.e.snaps.get(id).?.len);
    w.form = .live_half;
    w.cur = 1;
    try t.expectError(error.DiskKdaForm, ranks.decode(x.e, w.encode(), 2048));
    w.cur = 3;
    try ranks.seal(x.e, id, try ranks.decode(x.e, w.encode(), 2048));
    const held = x.e.snaps.get(id).?;
    const sh = try ranks.shape(x.e);
    try t.expectEqual(image.leaseBytes(sh, 2048, 0), @as(u64, held.len));
    try t.expectEqual(image.Words.Form.live_half, (try ranks.wordsOf(x.e, id)).form);
    held.cur[0] = 0;
    try t.expectError(error.DiskKdaForm, ranks.wordsOf(x.e, id));
}
