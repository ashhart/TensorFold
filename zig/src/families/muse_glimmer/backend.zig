//! Muse Glimmer 1.5 lanes.Backend: chunked prefill, paged KV pool, exact verify, prompt snapshots.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const kv = @import("core").kv_pool;
const c = @import("config.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");
const snap = @import("snap.zig");
const tp = @import("tp.zig");

const be = lanes.backend;
const Stream = lanes.Stream;
const Pick = cuda.tree_round.Pick;

pub const prompt_rows: usize = mdl.prompt_rows;
pub const round_rows: usize = mdl.round_rows;
pub const max_window: usize = 16;
const ring: usize = 1024;

pub fn pagesFor(prompt: usize, max_new: usize) usize {
    return (prompt + max_new + max_window + kern.page - 1) / kern.page;
}

const Lane = struct {
    slot: usize,
    len: u64 = 0,
    hi: u64 = 0,
    base: u64 = 0,
    rows: std.ArrayList(u32) = .empty,
    last: u64,
    rule: u64,
    sampled: bool = false,
    fill: ?usize = null,
    lease: kv.Lease = .{},
};

pub const Backend = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    m: *mdl.Model,
    k: *const kern.Kernels,
    s: cuda.Stream,
    lanes: std.AutoHashMapUnmanaged(*const Stream, Lane) = .empty,
    free: []bool,
    tok: cuda.DeviceBuffer,
    picks: cuda.DeviceBuffer,
    greedy: []bool,
    meta: cuda.DeviceBuffer,
    slot_bufs: []cuda.DeviceBuffer,
    next: u64 = 0,
    next_snap_id: u64 = 1,
    pool: ?kv.Pool = null,

    pub fn openBytes(slots: usize) usize {
        return (ring + round_rows) * (4 + @sizeOf(Pick)) + round_rows * 16 + slots * (c.vocab * 2 + @sizeOf(cuda.sample.Rule));
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, m: *mdl.Model, k: *const kern.Kernels, s: cuda.Stream) !Backend {
        const free = try gpa.alloc(bool, m.slotCap());
        errdefer gpa.free(free);
        @memset(free, true);
        const greedy = try gpa.alloc(bool, ring + round_rows);
        errdefer gpa.free(greedy);
        @memset(greedy, true);
        var tok = try cuda.DeviceBuffer.alloc(d, (ring + round_rows) * 4);
        errdefer tok.free();
        var picks = try cuda.DeviceBuffer.alloc(d, (ring + round_rows) * @sizeOf(Pick));
        errdefer picks.free();
        var meta = try cuda.DeviceBuffer.alloc(d, round_rows * 16);
        errdefer meta.free();
        const bufs = try gpa.alloc(cuda.DeviceBuffer, 2 * m.slotCap());
        errdefer gpa.free(bufs);
        var made: usize = 0;
        errdefer for (bufs[0..made]) |*b| b.free();
        for (bufs, 0..) |*b, i| {
            b.* = try cuda.DeviceBuffer.alloc(d, if (i % 2 == 0) c.vocab * 2 else @sizeOf(cuda.sample.Rule));
            made += 1;
        }
        return .{
            .gpa = gpa,
            .d = d,
            .m = m,
            .k = k,
            .s = s,
            .free = free,
            .tok = tok,
            .picks = picks,
            .greedy = greedy,
            .meta = meta,
            .slot_bufs = bufs,
        };
    }

    pub fn attach(x: *Backend, extra: u32, pages: usize) !void {
        if (x.pool != null) return error.BadAttach;
        var pool = try kv.Pool.init(x.gpa, @intCast(pages), x.m.pageElems() * 2);
        errdefer pool.deinit();
        try x.m.attach(x.s, extra, pages);
        x.pool = pool;
    }

    pub fn admits(x: *const Backend, prompt: u32, max_new: u32) bool {
        if (!x.fitsContext(prompt, max_new)) return true;
        if (x.freeSlot() == null) return false;
        if (x.pool) |*p| return p.fits(pagesFor(prompt, max_new));
        return true;
    }

    pub fn deinit(x: *Backend) void {
        var it = x.lanes.valueIterator();
        while (it.next()) |l| {
            if (x.pool) |*p| p.finish(&l.lease);
            l.rows.deinit(x.gpa);
        }
        x.lanes.deinit(x.gpa);
        if (x.pool) |*p| p.deinit();
        for (x.slot_bufs) |*b| b.free();
        x.gpa.free(x.slot_bufs);
        x.meta.free();
        x.picks.free();
        x.tok.free();
        x.gpa.free(x.greedy);
        x.gpa.free(x.free);
    }

    pub fn backend(x: *Backend) be.Backend {
        return .{ .ptr = x, .vtable = &vtable };
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefill,
        .prefill_step = prefillStep,
        .first = first,
        .queue = queue,
        .read = read,
        .verify = verify,
        .keep = keep,
        .draft = draft,
        .release = release,
        .prepare_features = prepareFeatures,
        .features = features,
        .reports_fill = true,
    };

    pub fn facts(x: *const Backend) lanes.Model {
        return .{
            .exact_width = max_window,
            .gpu_tokens = false,
            .mtp = false,
            .speculate = false,
            .hidden_rows = true,
            .batch_rows = round_rows,
            .max_streams = @intCast(@min(x.m.slotCap(), round_rows)),
        };
    }

    fn self(ptr: *anyopaque) *Backend {
        return @ptrCast(@alignCast(ptr));
    }

    fn upload(x: *Backend, dst: u64, bytes: []const u8) !void {
        try cuda.copy_source.enqueue(x.d, dst, bytes, x.s);
    }

    fn drawRows(x: *Backend, l: *const Lane, logits: u64, row0: usize, rows: usize, position0: u64, at: usize, meta_at: usize) !void {
        const v = c.vocab;
        const src = logits + row0 * v * 2;
        @memset(x.greedy[at..][0..rows], !l.sampled);
        if (!l.sampled) return x.k.round.argmax(x.s, src, x.picks.ptr + at * @sizeOf(Pick), rows, v, v);
        const meta = [4]i32{ @intCast(position0 - 1), 0, 0, 0 };
        const mp = x.meta.ptr + meta_at * 16;
        try x.upload(mp, std.mem.asBytes(&meta));
        try x.k.draws.draw(x.s, src, v, l.rule, mp, 0, x.tok.ptr + at * 4, rows, null, null);
    }

    fn tokens(x: *Backend, at: usize, out: []u32) !void {
        try x.s.synchronize();
        var picks: [round_rows]Pick = undefined;
        try x.tok.download(at * 4, std.mem.sliceAsBytes(out));
        try x.picks.download(at * @sizeOf(Pick), std.mem.sliceAsBytes(picks[0..out.len]));
        for (out, picks[0..out.len], x.greedy[at..][0..out.len]) |*t, p, g| if (g) {
            if (p.nonfinite != 0) return error.NonFiniteLogits;
            t.* = p.token;
        };
    }

    pub fn saveState(x: *Backend, owner: ?*anyopaque, at: u32) !*snap.Saved {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if ((l.fill orelse l.len) != at) return error.NotAtMark;
        const id = x.next_snap_id;
        x.next_snap_id += 1;
        if (x.m.tp_comm) |tc| if (tc.rank == 0) {
            try tc.sendOp(x.s, .{ .op = @backingInt(tp.Op.snap_save), .a = @intCast(l.slot), .b = at, .x0 = id }, &.{});
        };
        const saved = try snap.save(x.gpa, x.m, x.s, l.slot, at);
        saved.id = id;
        return saved;
    }

    pub fn restoreState(x: *Backend, owner: ?*anyopaque, k: *const snap.Saved) !void {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if (x.m.tp_comm) |tc| if (tc.rank == 0) {
            try tc.sendOp(x.s, .{ .op = @backingInt(tp.Op.snap_restore), .a = @intCast(l.slot), .x0 = k.id }, &.{});
        };
        try snap.restore(x.m, x.s, l.slot, k);
        l.len = k.at;
    }

    pub fn dropState(x: *Backend, k: *snap.Saved) void {
        if (x.m.tp_comm) |tc| if (tc.rank == 0) {
            tc.sendOp(x.s, .{ .op = @backingInt(tp.Op.snap_drop), .x0 = k.id }, &.{}) catch {};
        };
        snap.drop(x.gpa, k);
    }

    fn freeSlot(x: *const Backend) ?usize {
        return std.mem.indexOfScalar(bool, x.free[0..x.m.slots], true);
    }

    fn fitsContext(x: *const Backend, prompt: usize, max_new: usize) bool {
        return prompt + max_new + max_window <= x.m.context;
    }

    const Map = struct {
        x: *Backend,
        slot: usize,
        fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
            const m: *const Map = @ptrCast(@alignCast(ctx));
            try m.x.m.mapPages(m.x.s, m.slot, ids[from..], from);
        }
    };

    fn takeSlot(x: *Backend, lease: *kv.Lease, prompt: usize, max_new: usize) !usize {
        const slot = x.freeSlot() orelse return error.NoFreeSlot;
        const p = if (x.pool) |*p| p else return slot;
        const n = pagesFor(prompt, max_new);
        try p.promise(lease, n);
        errdefer p.finish(lease);
        var map: Map = .{ .x = x, .slot = slot };
        try p.cover(lease, n, .{ .ctx = &map, .write = Map.write });
        return slot;
    }

    fn dropLane(x: *Backend, s: *const Stream) void {
        if (x.lanes.fetchRemove(s)) |kv_entry| {
            var l = kv_entry.value;
            if (x.pool) |*p| {
                x.m.unmapPages(x.s, l.slot);
                p.finish(&l.lease);
            }
            l.rows.deinit(x.gpa);
            x.free[l.slot] = true;
        }
    }

    fn opening(x: *Backend, s: *Stream) !*Lane {
        const p = s.prompt();
        if (p.len == 0) return error.EmptyPrompt;
        if (s.images.len > 0) return error.MuseGlimmerTextOnly;
        if (!x.fitsContext(p.len, s.max_new)) return error.PastContext;
        const got = try x.lanes.getOrPut(x.gpa, s);
        if (!got.found_existing) {
            var lease: kv.Lease = .{};
            const slot = x.takeSlot(&lease, p.len, s.max_new) catch |e| {
                x.lanes.removeByPtr(got.key_ptr);
                return e;
            };
            x.free[slot] = false;
            got.value_ptr.* = .{
                .slot = slot,
                .last = x.slot_bufs[2 * slot].ptr,
                .rule = x.slot_bufs[2 * slot + 1].ptr,
                .lease = lease,
            };
        }
        const l = got.value_ptr;
        l.sampled = false;
        if (cuda.sample.ruleFor(s.sampling)) |r| {
            try x.upload(l.rule, std.mem.asBytes(&r));
            l.sampled = true;
        }
        s.cached = 0;
        l.fill = x.resumeAt(s, l, p.len);
        s.fill_at.store(@intCast(l.fill.?), .monotonic);
        return l;
    }

    fn resumeAt(x: *Backend, s: *Stream, l: *const Lane, len: usize) usize {
        const saved = s.reuse.saved orelse return 0;
        const k: *const snap.Saved = @ptrCast(@alignCast(saved));
        if (k.at != s.reuse.at or k.at == 0 or k.at >= len) {
            s.reuse_failed = true;
            return 0;
        }
        if (x.m.tp_comm) |tc| if (tc.rank == 0) {
            tc.sendOp(x.s, .{ .op = @backingInt(tp.Op.snap_restore), .a = @intCast(l.slot), .x0 = k.id }, &.{}) catch {
                s.reuse_failed = true;
                return 0;
            };
        };
        snap.restore(x.m, x.s, l.slot, k) catch {
            s.reuse_failed = true;
            return 0;
        };
        s.cached = k.at;
        return k.at;
    }

    fn chunk(x: *Backend, s: *Stream, l: *Lane) !bool {
        const p = s.prompt();
        const at = l.fill.?;
        if (s.isCancelled()) return error.Cancelled;
        var end = @min(p.len, (at / prompt_rows + 1) * prompt_rows);
        for (s.reuse.marks) |mk| if (mk > at and mk < end) {
            end = mk;
        };
        const done = end == p.len;
        const ch: mdl.Chain = .{ .slot = l.slot, .p0 = at, .tokens = p[at..end] };
        try mdl.forward(x.m, x.k, x.s, &.{ch}, true, end - at - 1, @intFromBool(done));
        if (done) try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(l.last, x.m.s.logits, c.vocab * 2, x.s.handle), "cuMemcpyDtoDAsync");
        s.fill_at.store(@intCast(end), .monotonic);
        l.fill = if (done) null else end;
        l.hi = @max(l.hi, @as(u64, end));
        if (done) l.len = p.len;
        if (s.reuse.hook) |hk| {
            const end_at: u32 = @intCast(end);
            if (std.mem.indexOfScalar(u32, s.reuse.marks, end_at) != null) hk.at(hk.ptr, s, end_at);
        }
        return done;
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const l = try x.opening(s);
        errdefer x.dropLane(s);
        while (!try x.chunk(s, l)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, _: u32) anyerror!bool {
        const x = self(ptr);
        const going = if (x.lanes.getPtr(s)) |l| l.fill != null else false;
        const l = if (going) x.lanes.getPtr(s).? else try x.opening(s);
        errdefer x.dropLane(s);
        return x.chunk(s, l);
    }

    fn handle(x: *Backend) usize {
        const h = x.next;
        x.next += 1;
        return @intCast(h % ring);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const h = x.next;
        try x.drawRows(l, l.last, 0, 1, position, x.handle(), 0);
        return h;
    }

    fn value(x: *Backend, feed: be.Feed) !u32 {
        return switch (feed) {
            .value => |v| v,
            .handle => |h| read(x, h),
        };
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        const t = try x.value(feed);
        if (position != l.len + 1) return error.PositionMismatch;
        try mdl.forward(x.m, x.k, x.s, &.{.{ .slot = l.slot, .p0 = l.len, .tokens = &.{t} }}, false, 0, 1);
        l.len += 1;
        l.hi = @max(l.hi, l.len);
        const h = x.next;
        try x.drawRows(l, x.m.s.logits, 0, 1, position, x.handle(), 0);
        return h;
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const x = self(ptr);
        if (h >= x.next or x.next - h > ring) return error.NoSuchToken;
        var out: [1]u32 = undefined;
        try x.tokens(@intCast(h % ring), &out);
        return out[0];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        const chains = try x.gpa.alloc(mdl.Chain, windows.len);
        defer x.gpa.free(chains);
        var total: usize = 0;
        for (windows, chains) |w, *ch| {
            if (w.held != 0) return error.NoHeldDrafts;
            if (w.parents != null) return error.ChainsOnly;
            if (w.masks.len != 0) return error.StructuresUnsupported;
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (w.rows() > max_window) return error.WindowTooWide;
            l.base = l.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            try l.rows.appendSlice(x.gpa, w.tokens);
            for (w.positions, 0..) |pos, r| if (pos != l.base + r + 1) return error.PositionMismatch;
            ch.* = .{ .slot = l.slot, .p0 = l.base, .tokens = l.rows.items };
            total += l.rows.items.len;
        }
        if (total > round_rows) return error.RoundTooWide;
        try mdl.forward(x.m, x.k, x.s, chains, false, 0, total);
        var at: usize = 0;
        for (windows, 0..) |w, i| {
            const l = x.lanes.getPtr(w.stream).?;
            try x.drawRows(l, x.m.s.logits, at, l.rows.items.len, w.positions[0], ring + at, i);
            at += l.rows.items.len;
        }
        var got: [round_rows]u32 = undefined;
        try x.tokens(ring, got[0..total]);
        at = 0;
        for (windows, out) |w, o| {
            const l = x.lanes.getPtr(w.stream).?;
            const n = l.rows.items.len;
            @memcpy(o.sampled[0..n], got[at..][0..n]);
            @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
            l.len = l.base + n;
            l.hi = @max(l.hi, l.len);
            at += n;
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (path.len == 0 or path.len > l.rows.items.len) return error.BadKeepPath;
            for (path, 0..) |idx, i| if (idx != i) return error.ChainsOnly;
            l.len = l.base + path.len;
        }
    }

    fn draft(_: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
    }

    fn prepareFeatures(ptr: *anyopaque, taps: []const u32) anyerror!void {
        const x = self(ptr);
        if (x.lanes.count() != 0) return error.TapsAfterStreams;
        try x.m.setTaps(x.s, taps);
    }

    fn features(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        const x = self(ptr);
        if (taps.len != x.m.n_taps or !std.mem.eql(u32, taps, x.m.taps[0..x.m.n_taps])) return error.TapsMismatch;
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        const at = x.m.tapRing(l.slot) orelse return error.NoTaps;
        const held_from = l.hi -| mdl.tap_rows;
        if (count == 0 or start + count > l.hi or start + count <= held_from) return error.RowsNotHeld;
        return .{ .buffer = at, .offset = start, .rows = count, .row_bytes = @intCast(x.m.tapRowBytes()), .space = .device, .dtype = .bf16 };
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).dropLane(s);
    }
};
