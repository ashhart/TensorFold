//! Exact prefix-cache snapshots for NemoChonk (GDP recurrent states + DSA KV/IX caches + optional MTP DSA cache).
const std = @import("std");
const mtl = @import("metal");
const kv_copy = mtl.kv_copy;
const config = @import("config.zig");
const state_mod = @import("state.zig");
const df2_state = @import("dflash2_state.zig");
const idle = @import("idle_prefix.zig");

const Config = config.Config;
const A = std.mem.Allocator;

pub const Snap = struct {
    at: u32,
    has_mtp: bool,
    last_argmax: u32,
    blob: []u8,
    blob_cap: usize = 0,
    gdp_s: []u8,
    gdp_conv: []u8,
    dsa_kv: []u8,
    dsa_ix: []u8,
    mtp_kv: []u8,
    mtp_ix: []u8,
    h_last: []u8,
    last_logits: []f32,
    df2: ?df2_state.Snap = null,

    fn blobBacking(s: *const Snap) []u8 {
        return s.blob.ptr[0..if (s.blob_cap > 0) s.blob_cap else s.blob.len];
    }

    pub fn charge(s: *const Snap) u64 {
        const d: u64 = if (s.df2) |*x| x.charge() else 0;
        return @sizeOf(Snap) + s.blobBacking().len + s.h_last.len + s.last_logits.len * 4 + d;
    }

    pub fn deinit(s: *const Snap, a: A) void {
        s.deinitPooled(a, null);
    }

    pub fn deinitPooled(s: *const Snap, a: A, pool: ?*kv_copy.BufferPool) void {
        if (s.df2) |*x| x.deinit(a);
        const backing = s.blobBacking();
        if (pool) |p| p.give(a, backing) else a.free(backing);
        a.free(s.h_last);
        a.free(s.last_logits);
        a.destroy(s);
    }
};

const Layout = struct {
    s_one: usize,
    conv_one: usize,
    kv_row: usize = 1024,
    ix_row: usize = 256,
    gdp_s_len: usize,
    gdp_conv_len: usize,
    dsa_kv_len: usize,
    dsa_ix_len: usize,
    mtp_rows: usize,
    mtp_kv_len: usize,
    mtp_ix_len: usize,
    total: usize,

    fn of(c: *const Config, at: u32, has_mtp: bool) Layout {
        const H_num: usize = c.gdp_heads;
        const dk: usize = c.gdp_qk_dim;
        const dv: usize = c.gdp_v_dim;
        const nh: usize = c.gdp_householder;
        const head_ch: usize = dk + nh * dk + nh * dv;
        const s_one = H_num * dv * dk * 4;
        const conv_one = H_num * (c.gdp_conv - 1) * head_ch * 2;
        const gdp_s_len = @as(usize, c.num_gdp) * s_one;
        const gdp_conv_len = @as(usize, c.num_gdp) * conv_one;
        const dsa_kv_len = @as(usize, c.num_dsa) * at * 1024;
        const dsa_ix_len = @as(usize, c.num_dsa) * at * 256;
        const mtp_rows: usize = if (has_mtp and at > 0) at - 1 else 0;
        const mtp_kv_len = mtp_rows * 1024;
        const mtp_ix_len = mtp_rows * 256;
        return .{
            .s_one = s_one,
            .conv_one = conv_one,
            .gdp_s_len = gdp_s_len,
            .gdp_conv_len = gdp_conv_len,
            .dsa_kv_len = dsa_kv_len,
            .dsa_ix_len = dsa_ix_len,
            .mtp_rows = mtp_rows,
            .mtp_kv_len = mtp_kv_len,
            .mtp_ix_len = mtp_ix_len,
            .total = gdp_s_len + gdp_conv_len + dsa_kv_len + dsa_ix_len + mtp_kv_len + mtp_ix_len,
        };
    }
};

/// Contiguous KV/recurrent blob bytes stored for `at` tokens (excludes logits, h_last, and optional DFlash2).
pub fn blobBytes(c: *const Config, at: u32, has_mtp: bool) usize {
    return Layout.of(c, at, has_mtp).total;
}

pub fn bound(c: *const Config, at: u32, has_mtp: bool) u64 {
    return @sizeOf(Snap) + blobBytes(c, at, has_mtp) + @as(u64, c.hidden) * 2 + @as(u64, c.vocab) * 4;
}

const Batch = struct {
    runs: [256]kv_copy.Run = undefined,
    n: usize = 0,
    start: usize = 0,
    off: usize = 0,

    fn flush(b: *Batch, blob: []u8, comptime restoring: bool) void {
        if (b.n == 0) return;
        const slice = blob[b.start..b.off];
        if (restoring) kv_copy.restoreRuns(b.runs[0..b.n], &.{}, slice) else kv_copy.saveRuns(b.runs[0..b.n], slice);
        b.n = 0;
        b.start = b.off;
    }

    fn push(b: *Batch, s: []u8, blob: []u8, comptime restoring: bool) void {
        if (b.n == b.runs.len) b.flush(blob, restoring);
        b.runs[b.n] = kv_copy.Run.fromSlice(s);
        b.n += 1;
        b.off += s.len;
    }
};

fn transfer(st: anytype, slot: u32, at: usize, lay: Layout, mtp_rows: usize, blob: []u8, comptime restoring: bool) void {
    const sl: usize = slot;
    const max_ctx: usize = st.limits.max_ctx;
    var batch: Batch = .{};
    for (st.gdp) |g| {
        const s_all = g.S.slice(u8, st.limits.slots * lay.s_one);
        batch.push(s_all[sl * lay.s_one ..][0..lay.s_one], blob, restoring);
    }
    for (st.gdp) |g| {
        const c_all = g.conv.slice(u8, st.limits.slots * lay.conv_one);
        batch.push(c_all[sl * lay.conv_one ..][0..lay.conv_one], blob, restoring);
    }
    if (at > 0) {
        const kv_len = at * lay.kv_row;
        for (st.dsa) |d| {
            const k_all = d.kv.slice(u8, st.limits.slots * max_ctx * lay.kv_row);
            batch.push(k_all[sl * max_ctx * lay.kv_row ..][0..kv_len], blob, restoring);
        }
        const ix_len = at * lay.ix_row;
        for (st.dsa) |d| {
            const x_all = d.ix.slice(u8, st.limits.slots * max_ctx * lay.ix_row);
            batch.push(x_all[sl * max_ctx * lay.ix_row ..][0..ix_len], blob, restoring);
        }
    }
    if (st.mtp_dsa) |md| if (mtp_rows > 0) {
        const mk_all = md.kv.slice(u8, st.limits.slots * max_ctx * 1024);
        batch.push(mk_all[sl * max_ctx * 1024 ..][0 .. mtp_rows * 1024], blob, restoring);
        const mx_all = md.ix.slice(u8, st.limits.slots * max_ctx * lay.ix_row);
        batch.push(mx_all[sl * max_ctx * lay.ix_row ..][0 .. mtp_rows * lay.ix_row], blob, restoring);
    };
    batch.flush(blob, restoring);
    std.debug.assert(batch.off == blob.len);
}

/// A prompt's mutable state. KV/IX stay in the slot, including the MTP prefix.
pub const Boundary = struct {
    key: idle.Key,
    recurrent: []u8,
    hidden: []u8,
    logits: []f32,
    argmax: u32,

    pub fn charge(b: Boundary) u64 {
        return b.key.ids.len * @sizeOf(u32) + b.recurrent.len + b.hidden.len + b.logits.len * @sizeOf(f32);
    }

    pub fn deinit(b: Boundary, a: A) void {
        a.free(b.key.ids);
        a.free(b.recurrent);
        a.free(b.hidden);
        a.free(b.logits);
    }
};

pub fn boundaryBytes(c: *const Config, at: usize, use_mtp: bool) u64 {
    return blobBytes(c, 0, false) + at * @sizeOf(u32) + @as(u64, c.vocab) * @sizeOf(f32) +
        (if (use_mtp) @as(u64, c.hidden) * 2 else 0);
}

pub fn saveBoundary(a: A, st: anytype, slot: u32, key: idle.Key, hidden: []const u8, logits: []const f32, argmax: u32) !Boundary {
    const layout = Layout.of(&st.c, 0, false);
    const ids = try a.dupe(u32, key.ids);
    errdefer a.free(ids);
    const recurrent = try a.alloc(u8, layout.total);
    errdefer a.free(recurrent);
    const h = try a.dupe(u8, hidden);
    errdefer a.free(h);
    const l = try a.dupe(f32, logits);
    transfer(st, slot, 0, layout, 0, recurrent, false);
    return .{ .key = .{ .ids = ids, .identity = key.identity }, .recurrent = recurrent, .hidden = h, .logits = l, .argmax = argmax };
}

pub fn restoreBoundary(st: anytype, slot: u32, b: Boundary, high: u32, hidden: []u8, logits: []f32) void {
    const at: u32 = @intCast(b.key.ids.len);
    clearTail(st, slot, at, high);
    transfer(st, slot, 0, Layout.of(&st.c, 0, false), 0, b.recurrent, true);
    @memcpy(hidden, b.hidden);
    @memcpy(logits, b.logits);
    st.streams[slot] = .{ .pos = at };
}

/// Clear the uncommitted KV/IX after the retained rows; MTP row at-1 depends on the incoming token at.
pub fn clearTail(st: anytype, slot: u32, at: u32, high: u32) void {
    const cap: usize = st.limits.max_ctx;
    const stop = @min(high, st.limits.max_ctx);
    if (stop == 0) return;
    var runs: [64]kv_copy.Run = undefined;
    var n: usize = 0;
    for (st.dsa) |d| addTails(d, &runs, &n, slot, cap, at, stop);
    if (st.mtp_dsa) |d| addTails(d, &runs, &n, slot, cap, at -| 1, stop);
    kv_copy.clearRuns(runs[0..n]);
}

fn addTails(d: anytype, runs: []kv_copy.Run, n: *usize, slot: usize, cap: usize, at: usize, stop: usize) void {
    if (stop <= at) return;
    if (n.* == runs.len) {
        kv_copy.clearRuns(runs);
        n.* = 0;
    }
    runs[n.*] = kv_copy.Run.fromSlice(d.kv.slice(u8, (slot + 1) * cap * 1024)[(slot * cap + at) * 1024 .. (slot * cap + stop) * 1024]);
    runs[n.* + 1] = kv_copy.Run.fromSlice(d.ix.slice(u8, (slot + 1) * cap * 256)[(slot * cap + at) * 256 .. (slot * cap + stop) * 256]);
    n.* += 2;
}

pub fn save(a: A, st: *const state_mod.State, slot: u32, at: u32, h_last_slice: []const u8, logits_slice: []const f32, last_argmax: u32) !*Snap {
    return saveAny(a, null, st, slot, at, h_last_slice, logits_slice, last_argmax);
}

pub fn savePooled(a: A, pool: *kv_copy.BufferPool, st: *const state_mod.State, slot: u32, at: u32, h_last_slice: []const u8, logits_slice: []const f32, last_argmax: u32) !*Snap {
    return saveAny(a, pool, st, slot, at, h_last_slice, logits_slice, last_argmax);
}

fn saveAny(a: A, pool: ?*kv_copy.BufferPool, st: anytype, slot: u32, at: u32, h_last_slice: []const u8, logits_slice: []const f32, last_argmax: u32) !*Snap {
    const has_mtp = st.mtp_dsa != null;
    const lay = Layout.of(&st.c, at, has_mtp);

    const snap = try a.create(Snap);
    errdefer a.destroy(snap);
    const raw = if (pool) |p| try p.takeReuse(a, lay.total) else try a.alloc(u8, lay.total);
    errdefer if (pool) |p| p.give(a, raw) else a.free(raw);
    const blob = raw[0..lay.total];
    const h_last = try a.dupe(u8, h_last_slice);
    errdefer a.free(h_last);
    const last_logits = try a.dupe(f32, logits_slice);
    errdefer a.free(last_logits);

    transfer(st, slot, at, lay, lay.mtp_rows, blob, false);

    var off: usize = 0;
    const gdp_s = blob[off..][0..lay.gdp_s_len];
    off += lay.gdp_s_len;
    const gdp_conv = blob[off..][0..lay.gdp_conv_len];
    off += lay.gdp_conv_len;
    const dsa_kv = blob[off..][0..lay.dsa_kv_len];
    off += lay.dsa_kv_len;
    const dsa_ix = blob[off..][0..lay.dsa_ix_len];
    off += lay.dsa_ix_len;
    const mtp_kv = blob[off..][0..lay.mtp_kv_len];
    off += lay.mtp_kv_len;
    const mtp_ix = blob[off..][0..lay.mtp_ix_len];
    off += lay.mtp_ix_len;
    std.debug.assert(off == lay.total);

    snap.* = .{
        .at = at,
        .has_mtp = has_mtp,
        .last_argmax = last_argmax,
        .blob = blob,
        .blob_cap = raw.len,
        .gdp_s = gdp_s,
        .gdp_conv = gdp_conv,
        .dsa_kv = dsa_kv,
        .dsa_ix = dsa_ix,
        .mtp_kv = mtp_kv,
        .mtp_ix = mtp_ix,
        .h_last = h_last,
        .last_logits = last_logits,
    };
    return snap;
}

pub fn restore(st: *state_mod.State, slot: u32, snap: *const Snap, h_last_dst: []u8, logits_dst: []f32) !void {
    return restoreAny(st, slot, snap, h_last_dst, logits_dst);
}

fn restoreAny(st: anytype, slot: u32, snap: *const Snap, h_last_dst: []u8, logits_dst: []f32) !void {
    if (snap.at > st.limits.max_ctx) return error.SnapshotIncompatible;
    const mtp_rows = snap.mtp_kv.len / 1024;
    const lay = Layout.of(&st.c, snap.at, snap.has_mtp);
    transfer(st, slot, snap.at, lay, mtp_rows, snap.blob, true);
    @memcpy(h_last_dst, snap.h_last);
    @memcpy(logits_dst, snap.last_logits);
    st.streams[slot] = .{ .pos = snap.at, .kept = 0 };
}

test "nemochonk snapshot: parallel save, restore, and BufferPool recycle are bit-exact" {
    const a = std.testing.allocator;
    const HostBuf = struct {
        data: []u8,
        pub fn slice(b: @This(), comptime T: type, len: usize) []T {
            comptime std.debug.assert(T == u8);
            return b.data[0..len];
        }
    };
    const Gdp = struct { S: HostBuf, conv: HostBuf };
    const Dsa = struct { kv: HostBuf, ix: HostBuf };
    const FakeState = struct {
        c: Config,
        limits: state_mod.Limits,
        gdp: []Gdp,
        dsa: []Dsa,
        mtp_dsa: ?Dsa,
        streams: []state_mod.Stream,
    };
    var c: Config = undefined;
    c.num_gdp = 2;
    c.num_dsa = 2;
    c.gdp_heads = 2;
    c.gdp_qk_dim = 4;
    c.gdp_v_dim = 4;
    c.gdp_householder = 1;
    c.gdp_conv = 4;
    c.hidden = 16;
    c.vocab = 8;
    const lay = Layout.of(&c, 4096, true);
    try std.testing.expect(lay.total >= kv_copy.parallel_threshold);

    const max_ctx: usize = 4096;
    const slots: usize = 2;
    var gdp: [2]Gdp = undefined;
    for (&gdp, 0..) |*g, i| {
        g.S = .{ .data = try a.alloc(u8, slots * lay.s_one) };
        g.conv = .{ .data = try a.alloc(u8, slots * lay.conv_one) };
        for (g.S.data, 0..) |*b, j| b.* = @truncate(i * 13 +% j);
        for (g.conv.data, 0..) |*b, j| b.* = @truncate(i * 29 +% j);
    }
    defer for (gdp) |g| {
        a.free(g.S.data);
        a.free(g.conv.data);
    };
    var dsa: [2]Dsa = undefined;
    for (&dsa, 0..) |*d, i| {
        d.kv = .{ .data = try a.alloc(u8, slots * max_ctx * 1024) };
        d.ix = .{ .data = try a.alloc(u8, slots * max_ctx * 256) };
        for (d.kv.data, 0..) |*b, j| b.* = @truncate(i * 37 +% j ^ (j >> 9));
        for (d.ix.data, 0..) |*b, j| b.* = @truncate(i * 53 +% j ^ (j >> 8));
    }
    defer for (dsa) |d| {
        a.free(d.kv.data);
        a.free(d.ix.data);
    };
    var mtp: Dsa = .{
        .kv = .{ .data = try a.alloc(u8, slots * max_ctx * 1024) },
        .ix = .{ .data = try a.alloc(u8, slots * max_ctx * 256) },
    };
    defer {
        a.free(mtp.kv.data);
        a.free(mtp.ix.data);
    }
    for (mtp.kv.data, 0..) |*b, j| b.* = @truncate(71 +% j ^ (j >> 7));
    for (mtp.ix.data, 0..) |*b, j| b.* = @truncate(89 +% j ^ (j >> 6));

    var streams = [_]state_mod.Stream{ .{}, .{} };
    var st = FakeState{ .c = c, .limits = .{ .slots = slots, .max_ctx = max_ctx }, .gdp = &gdp, .dsa = &dsa, .mtp_dsa = mtp, .streams = &streams };
    const h_last = [_]u8{ 1, 2, 3, 4 };
    const logits = [_]f32{ 0.25, -0.5, 1.0, 2.0 };
    var pool: kv_copy.BufferPool = .{};
    defer pool.deinit(a);

    const snap = try saveAny(a, &pool, &st, 1, 4096, &h_last, &logits, 3);
    const snap_ptr = snap.blob.ptr;
    const saved_dsa0 = try a.dupe(u8, dsa[0].kv.data[max_ctx * 1024 ..][0 .. max_ctx * 1024]);
    defer a.free(saved_dsa0);
    const saved_mtp_kv = try a.dupe(u8, mtp.kv.data[max_ctx * 1024 ..][0 .. 4095 * 1024]);
    defer a.free(saved_mtp_kv);

    @memset(dsa[0].kv.data[0 .. max_ctx * 1024], 0xEE);
    @memset(mtp.kv.data[0 .. max_ctx * 1024], 0xEE);
    var got_h: [4]u8 = @splat(0);
    var got_l: [4]f32 = @splat(0);
    try restoreAny(&st, 0, snap, &got_h, &got_l);
    try std.testing.expectEqualSlices(u8, saved_dsa0, dsa[0].kv.data[0 .. max_ctx * 1024]);
    try std.testing.expectEqualSlices(u8, saved_mtp_kv, mtp.kv.data[0 .. 4095 * 1024]);
    try std.testing.expectEqualSlices(u8, &h_last, &got_h);
    try std.testing.expectEqualSlices(f32, &logits, &got_l);
    try std.testing.expectEqual(@as(u32, 4096), st.streams[0].pos);

    snap.deinitPooled(a, &pool);
    try std.testing.expectEqual(@as(u64, lay.total), pool.spare());
    const snap2 = try saveAny(a, &pool, &st, 0, 4090, &h_last, &logits, 3);
    try std.testing.expectEqual(snap_ptr, snap2.blob.ptr);
    snap2.deinitPooled(a, &pool);
}

test "idle prefix keeps KV bytes in the original slot and clears all written tails" {
    const a = std.testing.allocator;
    const t = std.testing;
    const B = struct {
        data: []u8,
        pub fn slice(b: @This(), comptime T: type, len: usize) []T {
            return b.data[0..len];
        }
    };
    const Gdp = struct { S: B, conv: B };
    const Dsa = struct { kv: B, ix: B };
    const cap = 6;
    const at = 3;
    const slot = 1;
    var c: Config = undefined;
    c.num_gdp = 1;
    c.num_dsa = 1;
    c.gdp_heads = 1;
    c.gdp_qk_dim = 2;
    c.gdp_v_dim = 2;
    c.gdp_householder = 1;
    c.gdp_conv = 2;
    c.vocab = 4;
    c.hidden = 2;

    const layout = Layout.of(&c, 0, false);
    var gdp = [_]Gdp{.{
        .S = .{ .data = try a.alloc(u8, 2 * layout.s_one) },
        .conv = .{ .data = try a.alloc(u8, 2 * layout.conv_one) },
    }};
    defer a.free(gdp[0].S.data);
    defer a.free(gdp[0].conv.data);
    @memset(gdp[0].S.data, 31);
    @memset(gdp[0].conv.data, 53);

    var target_kv: [2 * cap * 1024]u8 = @splat(0x47);
    var target_ix: [2 * cap * 256]u8 = @splat(0x4e);
    var mtp_kv: [2 * cap * 1024]u8 = @splat(0x27);
    var mtp_ix: [2 * cap * 256]u8 = @splat(0x2e);
    var dsa = [_]Dsa{.{ .kv = .{ .data = &target_kv }, .ix = .{ .data = &target_ix } }};
    var streams = [_]state_mod.Stream{ .{ .pos = 2 }, .{ .pos = at } };
    var state = .{
        .c = c,
        .limits = state_mod.Limits{ .slots = 2, .max_ctx = cap },
        .gdp = &gdp,
        .dsa = &dsa,
        .mtp_dsa = @as(?Dsa, .{ .kv = .{ .data = &mtp_kv }, .ix = .{ .data = &mtp_ix } }),
        .streams = &streams,
    };
    const ids = [_]u32{ 1, 2, 3 };
    const b = try saveBoundary(a, &state, slot, .{ .ids = &ids, .identity = .{} }, &.{ 1, 2, 3, 4 }, &.{ 1, -4, 2, 0 }, 2);
    defer b.deinit(a);
    try t.expectEqual(0, b.recurrent.len - layout.gdp_s_len - layout.gdp_conv_len);
    try t.expectEqual(boundaryBytes(&c, at, true), b.charge());
    try t.expect(b.key.ids.ptr != ids[0..].ptr);

    @memset(gdp[0].S.data[layout.s_one..], 99);
    @memset(gdp[0].conv.data[layout.conv_one..], 99);
    streams[slot] = .{ .pos = cap, .kept = 2 };
    var hidden: [4]u8 = @splat(0);
    var logits: [4]f32 = @splat(0);
    restoreBoundary(&state, slot, b, cap, &hidden, &logits);

    try t.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, &hidden);
    try t.expectEqualSlices(f32, &.{ 1, -4, 2, 0 }, &logits);
    try t.expectEqual(state_mod.Stream{ .pos = at }, streams[slot]);
    try t.expectEqual(state_mod.Stream{ .pos = 2 }, streams[0]);
    try t.expect(std.mem.allEqual(u8, gdp[0].S.data, 31));
    try t.expect(std.mem.allEqual(u8, gdp[0].conv.data, 53));
    const buffers = .{ &target_kv, &target_ix, &mtp_kv, &mtp_ix };
    inline for (buffers, .{ 1024, 256, 1024, 256 }, .{ at, at, at - 1, at - 1 }, .{ 0x47, 0x4e, 0x27, 0x2e }) |buf, row, keep, byte| {
        try t.expect(std.mem.allEqual(u8, buf[0 .. (cap + keep) * row], byte));
        try t.expect(std.mem.allEqual(u8, buf[(cap + keep) * row ..], 0));
    }

    // A shorter or divergent prompt gets a cold slot, including a zeroed prefill tail.
    clearTail(&state, slot, 0, at);
    try t.expect(std.mem.allEqual(u8, target_kv[cap * 1024 ..], 0));
    try t.expect(std.mem.allEqual(u8, target_kv[0 .. cap * 1024], 0x47));
}
