//! Stateful hybrid fake backend and fault-injection exactness gate for interior draft-block stop boundaries.
const std = @import("std");
const Allocator = std.mem.Allocator;
const be = @import("backend.zig");
const dr = @import("drafter.zig");
const Sampling = @import("sampling.zig").Sampling;
const keyBits = @import("sampling.zig").keyBits;
const Stream = @import("stream.zig").Stream;

pub const vocab: u32 = 128;
pub const page_size: usize = 4;
pub const normal_vocab: u32 = 120;
pub const stop_multi = [_]u32{ 121, 122, 123 };
pub const think_end_token: u32 = 124;
pub const stop_single_token: u32 = 125;
pub const tool_close_token: u32 = 126;
pub const eos_token: u32 = 127;
const init_rec: u64 = 0x6a09e667f3bcc908;

/// Fault injection flags used to self-test that the gate reliably catches rollback bugs.
pub const Faults = struct { off_by_one_kv: bool = false, stale_recurrent: bool = false, unrolled_drafter: bool = false };
pub const Override = struct { pos: usize, token: u32 };

/// Post-stop state snapshot captured at stream release for exact verification and multi-turn resumption.
pub const Snapshot = struct {
    kv_tokens: ?[]u32 = null,
    kv_len: usize = 0,
    kv_page_hash: u64 = 0,
    recurrent_hash: u64 = 0,
    imprint_key: u64 = 0,
    drafter_pos: ?usize = null,
    drafter_hash: ?u64 = null,
    stop_round_width: usize = 0,
    pub fn deinit(s: *Snapshot, a: Allocator) void {
        if (s.kv_tokens) |buf| a.free(buf);
        s.* = .{};
    }
};

/// Exact prompt_imprint.Imprint.keyOf formula (Wyhash seed 0x1e47 over u32 token bytes).
pub fn imprintKey(tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(0x1e47, std.mem.sliceAsBytes(tokens));
}

/// Page-granular KV Wyhash folding each page of `page_size` tokens individually with its page index.
pub fn kvPageHash(tokens: []const u32) u64 {
    var acc = std.hash.Wyhash.init(0x4b565047);
    const len_u64: u64 = @intCast(tokens.len);
    acc.update(std.mem.asBytes(&len_u64));
    var page: u64 = 0;
    while (page * page_size < tokens.len) : (page += 1) {
        const off = page * page_size;
        const ph = std.hash.Wyhash.hash(0x4b560000 +% page, std.mem.sliceAsBytes(tokens[off..@min(off + page_size, tokens.len)]));
        acc.update(std.mem.asBytes(&ph));
    }
    return acc.final();
}

/// Sequential DeltaNet/recurrent transition over (state, position, token).
pub fn stepRecurrent(st: u64, pos: usize, tok: u32) u64 {
    const w = [_]u64{ st, @intCast(pos), tok };
    return std.hash.Wyhash.hash(0xde17a, std.mem.sliceAsBytes(&w));
}

pub fn recurrentHash(tokens: []const u32) u64 {
    var r = init_rec;
    for (tokens, 0..) |tok, i| r = stepRecurrent(r, i, tok);
    return r;
}
pub fn drafterHash(tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(0xd4af7, std.mem.sliceAsBytes(tokens));
}
pub fn grammarAllows(step: usize, tok: u32) bool {
    return tok == tool_close_token or (tok < normal_vocab and (tok + step) % 2 == 0);
}

/// Deterministic target token draw at `history_len`, honoring overrides, sampling key, and grammar mask.
pub fn drawToken(rec: u64, history_len: usize, smp: ?Sampling, pos: u64, overrides: []const Override, mask: []const u32) !u32 {
    for (overrides) |ov| if (ov.pos == history_len and (mask.len == 0 or (ov.token / 32 < mask.len and (mask[ov.token / 32] & (@as(u32, 1) << @intCast(ov.token % 32))) != 0))) return ov.token;
    var h = std.hash.Wyhash.hash(pos, std.mem.asBytes(&rec));
    if (smp) |st| h ^= keyBits(st.seed, pos, 0);
    const pick: u32 = @intCast(h % normal_vocab);
    if (mask.len == 0) return pick;
    for (0..normal_vocab) |off| {
        const c: u32 = @intCast((pick + off) % normal_vocab);
        if (c / 32 < mask.len and (mask[c / 32] & (@as(u32, 1) << @intCast(c % 32))) != 0) return c;
    }
    return error.EmptyMask;
}

/// Draft token prediction keeping full speculative width across grammar termination via a legal non-stop token.
pub fn draftToken(rec: u64, len: usize, smp: ?Sampling, pos: u64, overrides: []const Override, mask_step: ?usize, miss_at: ?usize) !u32 {
    var mask_buf: [4]u32 = @splat(0);
    if (mask_step) |st| for (0..vocab) |tok| if (grammarAllows(st, @intCast(tok))) {
        mask_buf[tok / 32] |= @as(u32, 1) << @intCast(tok % 32);
    };
    const tok = try drawToken(rec, len, smp, pos, overrides, if (mask_step != null) &mask_buf else &.{});
    if (mask_step != null and tok == tool_close_token) return @intCast(mask_step.? % 2);
    return if (miss_at != null and miss_at.? == len) (tok + 1) % normal_vocab else tok;
}

fn fillDrafts(a: Allocator, dst: *std.ArrayList(u32), rec: u64, base_len: usize, pending: u32, pos: u64, depth: u32, smp: ?Sampling, overrides: []const Override, prompt_len: ?usize, miss_at: ?usize) !void {
    dst.clearRetainingCapacity();
    var cur = stepRecurrent(rec, base_len, pending);
    var len = base_len + 1;
    const g_base: ?usize = if (prompt_len) |pl| len - pl else null;
    for (0..depth) |j| {
        const tok = try draftToken(cur, len, smp, pos + j, overrides, if (g_base) |gb| gb + j else null, miss_at);
        try dst.append(a, tok);
        cur = stepRecurrent(cur, len, tok);
        len += 1;
    }
}

/// Verify post-stop KV length, page Wyhash, recurrent hash, imprint key, and optional external drafter state.
pub fn expectExact(snap: *const Snapshot, context: []const u32, expected_kv_len: usize, check_drafter: bool) !void {
    if (snap.kv_len != expected_kv_len) return error.KvLenMismatch;
    const expected = context[0..expected_kv_len];
    if (snap.kv_page_hash != kvPageHash(expected)) return error.KvPageHashMismatch;
    if (snap.recurrent_hash != recurrentHash(expected)) return error.RecurrentHashMismatch;
    if (snap.imprint_key != imprintKey(expected)) return error.ImprintKeyMismatch;
    if (check_drafter) {
        if ((snap.drafter_pos orelse return error.DrafterPosMismatch) != expected_kv_len) return error.DrafterPosMismatch;
        if ((snap.drafter_hash orelse return error.DrafterHashMismatch) != drafterHash(expected)) return error.DrafterHashMismatch;
    }
}

const Lane = struct {
    history: std.ArrayList(u32) = .empty,
    rec: u64 = init_rec,
    held: std.ArrayList(u32) = .empty,
    base: usize = 0,
    rows: std.ArrayList(u32) = .empty,
    row_recs: std.ArrayList(u64) = .empty,
    last_width: usize = 0,
    fn deinit(l: *Lane, a: Allocator) void {
        for ([_]*std.ArrayList(u32){ &l.history, &l.held, &l.rows }) |v| v.deinit(a);
        l.row_recs.deinit(a);
    }
};

/// Stateful hybrid fake target tracking KV pages, recurrent checkpoints, and release-time snapshots.
pub const StopGateBackend = struct {
    a: Allocator,
    faults: Faults = .{},
    overrides: []const Override = &.{},
    miss_at: ?usize = null,
    lanes: std.AutoHashMapUnmanaged(*Stream, Lane) = .empty,
    drawn: std.ArrayList(u32) = .empty,
    last_snapshot: Snapshot = .{},

    pub fn deinit(x: *StopGateBackend) void {
        var it = x.lanes.valueIterator();
        while (it.next()) |l| l.deinit(x.a);
        x.lanes.deinit(x.a);
        x.drawn.deinit(x.a);
        x.last_snapshot.deinit(x.a);
    }
    pub fn backend(x: *StopGateBackend) be.Backend {
        return .{ .ptr = x, .chunk_invariant = true, .keep_full_lone = true, .vtable = &.{ .prefill = prefill, .first = first, .first_masked = firstMasked, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .features = features, .held = heldDrafts, .release = release } };
    }
    fn self(p: *anyopaque) *StopGateBackend {
        return @ptrCast(@alignCast(p));
    }
    fn read(p: *anyopaque, h: u64) anyerror!u32 {
        return self(p).drawn.items[@intCast(h)];
    }
    fn queue(_: *anyopaque, _: *Stream, _: be.Feed, _: u64) anyerror!u64 {
        return error.Unsupported;
    }
    fn heldDrafts(p: *anyopaque, s: *Stream, out: []u32) anyerror!void {
        @memcpy(out, self(p).lanes.getPtr(s).?.held.items[0..out.len]);
    }
    fn first(p: *anyopaque, s: *Stream, pos: u64) anyerror!u64 {
        return firstMasked(p, s, pos, &.{});
    }
    fn firstMasked(p: *anyopaque, s: *Stream, pos: u64, mask: []const u32) anyerror!u64 {
        const x = self(p);
        const l = x.lanes.getPtr(s).?;
        try x.drawn.append(x.a, try drawToken(l.rec, l.history.items.len, s.sampling, pos, x.overrides, mask));
        return x.drawn.items.len - 1;
    }
    fn prefill(p: *anyopaque, s: *Stream) anyerror!void {
        const x = self(p);
        var l: Lane = .{};
        errdefer l.deinit(x.a);
        var start: usize = 0;
        if (s.reuse.saved) |raw| {
            const snap: *const Snapshot = @ptrCast(@alignCast(raw));
            start = s.reuse.at;
            try l.history.appendSlice(x.a, snap.kv_tokens.?[0..start]);
            l.rec = snap.recurrent_hash;
            s.cached = s.reuse.at;
        }
        for (s.prompt()[start..], start..) |tok, i| {
            l.rec = stepRecurrent(l.rec, i, tok);
            try l.history.append(x.a, tok);
        }
        try x.lanes.put(x.a, s, l);
    }
    fn verify(p: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(p);
        for (windows, out) |w, o| {
            const l = x.lanes.getPtr(w.stream).?;
            l.base = l.history.items.len;
            l.rows.clearRetainingCapacity();
            l.row_recs.clearRetainingCapacity();
            try l.rows.append(x.a, w.pending);
            try l.rows.appendSlice(x.a, l.held.items[0..w.held]);
            try l.rows.appendSlice(x.a, w.tokens);
            @memcpy(o.drafts, l.rows.items[1..]);
            l.last_width = l.rows.items.len;
            const words = if (w.masks.len > 0) w.masks.len / l.rows.items.len else 0;
            var cur = l.rec;
            for (l.rows.items, 0..) |tok, r| {
                cur = stepRecurrent(cur, l.base + r, tok);
                try l.row_recs.append(x.a, cur);
                o.sampled[r] = try drawToken(cur, l.base + r + 1, w.stream.sampling, w.positions[r], x.overrides, if (words > 0) w.masks[r * words ..][0..words] else &.{});
            }
            try l.history.appendSlice(x.a, l.rows.items);
            l.rec = cur;
        }
    }
    fn keep(p: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(p);
        for (windows, paths) |w, path| {
            const l = x.lanes.getPtr(w.stream) orelse continue;
            l.history.shrinkRetainingCapacity(l.base);
            const target_keep = if (x.faults.off_by_one_kv) (if (path.len < l.rows.items.len) path.len + 1 else path.len - 1) else path.len;
            for (0..target_keep) |i| try l.history.append(x.a, l.rows.items[if (i < path.len) path[i] else @intCast(i)]);
            l.rec = if (x.faults.stale_recurrent) l.row_recs.items[l.rows.items.len - 1] else l.row_recs.items[path[path.len - 1]];
        }
    }
    fn draft(p: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(p);
        for (requests) |r| {
            const l = x.lanes.getPtr(r.stream).?;
            const rec = if (r.rows) |path| l.row_recs.items[path[path.len - 1]] else l.rec;
            const len: usize = if (r.rows) |path| l.base + path.len else l.history.items.len;
            const pending = if (r.first) |f| (if (f == .handle) x.drawn.items[@intCast(f.handle)] else f.value) else r.follow[r.follow.len - 1];
            try fillDrafts(x.a, &l.held, rec, len, pending, r.position, r.depth, r.stream.sampling, x.overrides, if (r.stream.grammar != null) r.stream.prompt_len else null, x.miss_at);
        }
    }
    fn features(p: *anyopaque, s: *Stream, _: []const u32, start: u64, count: u32) anyerror!be.Features {
        const l = self(p).lanes.getPtr(s).?;
        if (start + count > l.history.items.len) return error.RowsNotHeld;
        return .{ .buffer = @intFromPtr(l.history.items.ptr), .offset = start * 4, .rows = count, .row_bytes = 4, .space = .host, .dtype = .u32 };
    }
    fn release(p: *anyopaque, s: *Stream) void {
        const x = self(p);
        var l = (x.lanes.fetchRemove(s) orelse return).value;
        defer l.deinit(x.a);
        x.last_snapshot.deinit(x.a);
        x.last_snapshot = .{ .kv_tokens = x.a.dupe(u32, l.history.items) catch null, .kv_len = l.history.items.len, .kv_page_hash = kvPageHash(l.history.items), .recurrent_hash = l.rec, .imprint_key = imprintKey(l.history.items), .stop_round_width = l.last_width };
    }
};

/// External drafter tracking exact committed position and state hash with optional unrolled-drafter fault.
pub const GateDrafter = struct {
    a: Allocator,
    facts_: dr.Facts,
    overrides: []const Override = &.{},
    miss_at: ?usize = null,
    faults: Faults = .{},
    lanes: std.AutoHashMapUnmanaged(*Stream, [2]std.ArrayList(u32)) = .empty,
    last_pos: ?usize = null,
    last_hash: ?u64 = null,
    const taps_ = [_]u32{0};

    pub fn deinit(x: *GateDrafter) void {
        var it = x.lanes.valueIterator();
        while (it.next()) |l| for (l) |*v| v.deinit(x.a);
        x.lanes.deinit(x.a);
    }
    pub fn drafter(x: *GateDrafter) dr.Drafter {
        return .{ .ptr = x, .vtable = &.{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = held, .release = release } };
    }
    fn self(p: *anyopaque) *GateDrafter {
        return @ptrCast(@alignCast(p));
    }
    fn taps(_: *anyopaque) []const u32 {
        return &taps_;
    }
    fn facts(p: *anyopaque) dr.Facts {
        return self(p).facts_;
    }
    fn open(p: *anyopaque, s: *Stream) anyerror!void {
        try self(p).lanes.put(self(p).a, s, .{ .empty, .empty });
    }
    fn held(p: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        for (streams, out) |s, dst| @memcpy(dst, self(p).lanes.getPtr(s).?[1].items[0..dst.len]);
    }
    fn absorb(p: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const x = self(p);
        for (items) |it| {
            const l = &(x.lanes.getPtr(it.stream) orelse return error.UnknownStream)[0];
            const rows: [*]const u32 = @ptrFromInt(it.features.buffer + it.features.offset);
            l.shrinkRetainingCapacity(@intCast(it.start));
            try l.appendSlice(x.a, rows[0..it.features.rows]);
            if (x.faults.unrolled_drafter and !it.prompt) try l.append(x.a, 99);
        }
    }
    fn hold(p: *anyopaque, items: []const dr.Hold) anyerror!void {
        const x = self(p);
        for (items) |it| {
            const l = x.lanes.getPtr(it.stream) orelse return error.UnknownStream;
            try fillDrafts(x.a, &l[1], recurrentHash(l[0].items), l[0].items.len, it.pending, it.position, it.depth, it.sampling, x.overrides, if (it.stream.grammar != null) it.stream.prompt_len else null, x.miss_at);
        }
    }
    fn release(p: *anyopaque, s: *Stream) void {
        const x = self(p);
        var l = (x.lanes.fetchRemove(s) orelse return).value;
        x.last_pos = l[0].items.len;
        x.last_hash = drafterHash(l[0].items);
        for (&l) |*v| v.deinit(x.a);
    }
};
