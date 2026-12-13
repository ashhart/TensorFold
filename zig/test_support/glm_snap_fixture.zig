//! A small actual GLM State and Engine with host-owned CUDA buffers, including both mixer kinds.
const std = @import("std");
const glm = @import("glm");
const cuda = @import("cuda");
const rec = @import("glm_snap_driver.zig").Driver;
const t = std.testing;
const Seq = @typeInfo(@FieldType(glm.engine.Engine, "cur")).pointer.child;
pub const Fixture = struct {
    e: glm.engine.Engine,
    seq: Seq,
    w: glm.weights.Weights,
    layers: [2]glm.weights.Layer,
    extra: std.ArrayList(*Seq),
    slots: [4]?*Seq,

    pub fn init(f: *Fixture, d: *const cuda.Driver, rank: usize, world: usize, mtp: bool) !void {
        return f.initFormat(d, rank, world, mtp, false);
    }

    pub fn initFormat(f: *Fixture, d: *const cuda.Driver, rank: usize, world: usize, mtp: bool, kv8: bool) !void {
        f.w = undefined;
        f.w.config = .{ .layers = 2, .kda_heads = 64, .kv_lora = if (kv8) 512 else 16, .i_dim = 8, .hidden = 64 };
        f.w.share = try glm.shard.Share.of(&f.w.config, rank, world);
        f.layers[0].mixer = .{ .mla = undefined };
        f.layers[1].mixer = .{ .kda = undefined };
        f.w.layers = &f.layers;
        f.seq = .{ .st = try glm.forward.State.initFormat(t.allocator, d, &f.w, 16448, kv8) };
        errdefer f.seq.st.deinit();
        f.e = undefined;
        f.seq.more = &.{};
        f.e.cur = &f.seq;
        f.e.local = &.{};
        f.e.share_pages = false;
        f.e.gpa = t.allocator;
        f.e.d = d;
        f.e.stream = .{ .d = d, .handle = null };
        f.e.io = t.io;
        f.e.c = f.w.config;
        f.e.share = f.w.share;
        f.e.capacity = f.seq.st.capacity;
        f.e.mtp = mtp;
        f.e.has_drafter = false;
        f.e.share_pages = false;
        f.e.pages = null;
        f.e.prompt_profs = @splat(null);
        f.e.snaps = .empty;
        f.e.snap_pages = null;
        f.e.snap_store = null;
        f.e.resident_snaps = false; // existing full-copy cases; retained-slot tests opt in
        f.e.snap_setup = null;
        f.e.snap_drafter = false; // no DFlash2 ring in these states (cuda_drafter_snap)
        f.e.dropped = .empty;
        f.e.next_snap = 1;
        f.e.announce = 0;
        f.extra = .empty;
        f.slots = .{ null, null, null, null };
        f.slots[0] = &f.seq;
        f.e.seqs = .empty;
        f.e.seqs.items = f.slots[0..1];
        f.e.seqs.capacity = 0;
        f.e.slot = 0;
        f.e.pages = null;
        f.e.images = null;
        f.e.drafter = null;
        f.e.keep_seqs = false;
        f.e.share_pages = false;
        f.e.settings = .{ .kv8 = kv8 };
    }
    pub fn addSequence(f: *Fixture) !u32 {
        const Q = @TypeOf(f.seq);
        const q = try t.allocator.create(Q);
        errdefer t.allocator.destroy(q);
        q.* = .{ .st = try glm.forward.State.initFormat(t.allocator, f.e.d, &f.w, f.seq.st.capacity, f.e.settings.kv8) };
        errdefer q.st.deinit();
        try f.extra.append(t.allocator, q);
        const n = f.extra.items.len;
        f.slots[n] = q;
        f.e.seqs.items = f.slots[0 .. n + 1];
        return @intCast(n);
    }
    pub fn deinit(f: *Fixture) void {
        var it = f.e.snaps.valueIterator();
        while (it.next()) |s| glm.snapshots.free(&f.e, s);
        f.e.snaps.deinit(t.allocator);
        f.e.dropped.deinit(t.allocator);
        if (f.e.snap_pages) |*p| p.deinit();
        for (f.extra.items) |q| {
            q.st.deinit();
            q.cuts.deinit(t.allocator);
            t.allocator.destroy(q);
        }
        f.extra.deinit(t.allocator);
        f.seq.cuts.deinit(t.allocator);
        f.seq.st.deinit();
    }
    pub fn mark(f: *Fixture, at: usize, head: usize, salt: u8) !void {
        const s = &f.e.cur.st;
        const buf = rec.bytes(s.arena.buf.ptr, s.arena.buf.len);
        for (buf, 0..) |*b, i| b.* = @as(u8, @truncate(i *% 37 +% i / 251)) ^ salt;
        try s.restoreHost(f.e.stream, at, head, &.{@as(u1, @truncate(at))}, .{ if (at > 4096) at / 4 * 4 else 0, if (head > 4096) (head -| 8) / 4 * 4 else 0 });
        f.e.cur.in_head = 0;
    }

    /// Independent read-set oracle from State's layout, without using the packing plan.
    pub fn expectPrefix(f: *Fixture, expected: []const u8, at: usize, head: usize) !void {
        const s = &f.e.cur.st;
        try same(s, expected, s.pos_dev, 4);
        try same(s, expected, s.conv, s.kda_layers * 3 * s.conv_c * 2);
        try same(s, expected, s.rec, 2 * s.kda_layers * s.rec_layer);
        try same(s, expected, s.proj, s.kda_layers * s.proj_layer * 2);
        try same(s, expected, s.save_k, s.kda_layers * 8 * s.heads * 128 * 4);
        try same(s, expected, s.save_v, s.kda_layers * 8 * s.heads * 128 * 2);
        try same(s, expected, s.save_g, s.kda_layers * 8 * s.heads * 128 * 4);
        try same(s, expected, s.save_b, s.kda_layers * 8 * s.heads * 4);
        for (s.caches, 0..) |c, j| try f.expectCache(expected, c, j, at);
        if (f.e.mtp and !f.e.has_drafter) try f.expectCache(expected, s.mtp_caches, s.caches.len, head);
        try same(s, expected, s.mtp_pos_dev, 4);
        try same(s, expected, s.prompt_hidden, f.e.c.hidden * 2);
    }
    fn expectCache(f: *Fixture, expected: []const u8, c: anytype, j: usize, at: usize) !void {
        const s = &f.e.cur.st;
        try same(s, expected, c.lc, at * f.e.c.kv_lora * @as(usize, if (c.ls == 0) 2 else 1));
        if (c.ls != 0) try same(s, expected, c.ls, at * @sizeOf(f32));
        for (s.rings[2 * j ..][0..2]) |r| try same(s, expected, r, @min(at, s.ring_rows) * s.ring_row);
        try same(s, expected, c.pk, @min(at / 4 + 2, c.pk_rows) * f.e.c.i_dim * 2);
    }
    fn same(s: *const glm.forward.State, expected: []const u8, ptr: u64, len: usize) !void {
        const off: usize = @intCast(ptr - s.arena.buf.ptr);
        try t.expectEqualSlices(u8, expected[off..][0..len], rec.bytes(ptr, len));
    }
};
