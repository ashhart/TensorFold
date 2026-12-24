//! Flash Next's forward on a HIP rank: a stream's rows through every layer, a window's each with a serial step's bits.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const tables = @import("tables.zig");
const mixers = @import("mixers.zig");
const ngram = @import("ngram.zig");
const tree = @import("tree.zig");
const ple_layer = @import("ple_layer.zig");
const ple_pipe = @import("ple_pipe.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const Kind = hip.ops.Kind;

/// Where the MTP head's two uploads of `rows` (ids, then positions, each as `Host.put` aligns it) end after `end`.
pub fn headUploadsEnd(end: usize, rows: usize) usize {
    if (rows == 0) return end;
    var to = end;
    for (0..2) |_| to = std.mem.alignForward(usize, to, 16) + rows * 4;
    return to;
}

/// What a forward reads from the host: the pinned staging its uploads go through, and the n-gram tables.
pub const Host = struct {
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    staging: hip.HostBuffer,
    /// Bytes of `staging` this forward used: the stream is synchronized before a forward starts again.
    used: usize = 0,
    /// The end `stage` may write to: below the span a forward still in flight uploads from (Engine.prompt).
    limit: usize = std.math.maxInt(usize),
    tables: *tables.Tables,
    ple_pipe: ?*ple_pipe.Pipe = null,
    /// Rows whose MTP-head uploads (`head.run`'s ids, then positions) follow this stage: a stage reserves them too.
    head_rows: usize = 0,

    /// Whether a single-segment prompt forward can stream n-gram rows through `ple_pipe` within its row cap.
    pub fn asyncPleEligible(h: *const Host, m: *const model.Model, segs: []const Seg, window: bool) bool {
        const pipe = h.ple_pipe orelse return false;
        return !window and m.ple.layer > 0 and segs.len == 1 and segs[0].tokens.len > 0 and segs[0].tokens.len <= pipe.max_rows;
    }

    /// A stage ending at `end` fits below `limit`, and the head's uploads after it still fit in the staging.
    pub fn stageFits(h: *const Host, end: usize) bool {
        return end <= @min(h.staging.bytes.len, h.limit) and headUploadsEnd(end, h.head_rows) <= h.staging.bytes.len;
    }

    /// `bytes` copied through the staging into fresh arena memory, queued on the stream.
    pub fn put(h: *Host, o: Ops, bytes: []const u8) !u64 {
        const from = std.mem.alignForward(usize, h.used, 16);
        if (from + bytes.len > h.staging.bytes.len) return error.StagingTooSmall;
        const dst = try o.arena.take(bytes.len);
        @memcpy(h.staging.bytes[from..][0..bytes.len], bytes);
        h.used = from + bytes.len;
        if (o.stream != hip.counting and bytes.len > 0) try hip.runtime.check(h.d.api.hipMemcpyHtoDAsync(
            @ptrFromInt(dst),
            h.staging.bytes[from..].ptr,
            bytes.len,
            o.stream,
        ));
        return dst;
    }
};

/// A device buffer of `n` values of `kind` from the arena.
pub fn take(o: Ops, kind: Kind, n: usize) !Tensor {
    return .{ .ptr = try o.arena.take(n * kind.size()), .kind = kind };
}

/// `t` advanced by `n` values.
pub fn at(t: Tensor, n: usize) Tensor {
    return .{ .ptr = t.ptr + n * t.kind.size(), .kind = t.kind };
}

/// One call's rows: their tokens, the position of the first, and whether they are a window (else a prompt's).
pub const Call = struct { tokens: []const u32, pos: usize, window: bool, marks: []const Mark = &.{} };

/// One stream's rows in a forward: its caches, its tokens, first position, optional marks and tree parents.
pub const Seg = struct { c: *cache.Caches, tokens: []const u32, pos: usize, marks: []const Mark = &.{}, parents: ?[]const i32 = null };

/// A kept row inside a prompt chunk (a multiple of 64): its linear and n-gram state to `side`, as a chunk ending there.
pub const Mark = struct { row: usize, side: u64 };

/// The final mixer's rows (rows, hidden) for the head, and the residual streams (rows, wide) before it.
pub const Out = struct { mixed: Tensor, streams: Tensor };

/// A hyper-connection's read of the normed streams `x`: the block input, and the inject gates when `inject` is set.
pub fn hcPre(o: Ops, m: *const model.Model, hc: model.Hc, x: Tensor, rows: usize, inject: ?Tensor) !Tensor {
    const d = m.dims;
    const z = try o.project(x, hc.down, rows, true);
    const act = try take(o, m.act, rows * d.low);
    const kind = @backingInt(m.act);
    try o.l.fn_hc_gates(@ptrFromInt(z.ptr), @ptrFromInt(act.ptr), if (inject) |i| @ptrFromInt(i.ptr) else null, kind, @intCast(rows), @intCast(d.low), @intCast(d.streams), o.stream);
    const g = try o.project(act, hc.up, rows, true);
    const mixed = try take(o, m.act, rows * d.hidden);
    try o.l.fn_hc_mix(@ptrFromInt(g.ptr), @ptrFromInt(x.ptr), @ptrFromInt(mixed.ptr), kind, @intCast(rows), @intCast(d.streams), @intCast(d.hidden), o.stream);
    return mixed;
}

/// A block's output into the streams, then their norm: a tp rank's fp32 share is gathered and summed in the kernel.
pub fn hcBranch(o: Ops, m: *const model.Model, h: Tensor, branch: Tensor, inject: Tensor, x: Tensor, scale: u64, rows: usize) !void {
    if (branch.kind != .f32) return hcNorm(o, m, h, branch, inject, x, scale, rows);
    const d = m.dims;
    const c = m.tp.?;
    const n = rows * d.hidden;
    const parts = try o.arena.of(f32, c.world * n);
    try c.allGather(branch.ptr, parts, n, .f32, o.stream);
    try o.l.fn_hc_norm_shares(@ptrFromInt(h.ptr), @ptrFromInt(parts), @ptrFromInt(inject.ptr), @ptrFromInt(h.ptr), @ptrFromInt(x.ptr), @ptrFromInt(scale), @backingInt(m.act), @intCast(rows), @intCast(d.streams), @intCast(d.hidden), d.eps, @intCast(c.world), @intCast(n), o.stream);
}

/// h += round(branch * inject) per stream when a branch is given, then x = the streams normed with `scale`.
pub fn hcNorm(o: Ops, m: *const model.Model, h: Tensor, branch: ?Tensor, inject: ?Tensor, x: Tensor, scale: u64, rows: usize) !void {
    const d = m.dims;
    try o.l.fn_hc_norm(@ptrFromInt(h.ptr), if (branch) |b| @ptrFromInt(b.ptr) else null, if (inject) |i| @ptrFromInt(i.ptr) else null, if (branch != null) @ptrFromInt(h.ptr) else null, @ptrFromInt(x.ptr), @ptrFromInt(scale), @backingInt(m.act), @intCast(rows), @intCast(d.streams), @intCast(d.hidden), d.eps, o.stream);
}

/// A forward's host inputs, laid out in one span of the staging (byte offsets into it) and sent up in one copy.
pub const Staged = struct {
    from: usize = 0,
    len: usize = 0,
    ids: usize = 0,
    pos: usize = 0,
    slot: usize = 0,
    ends: usize = 0,
    complete: usize = 0,
    tree: usize = 0,
    local: usize = 0,
    tap_slot: usize = 0,
    tap_desc: usize = 0,
    tap_slots: usize = 0,
    sparse_slots: usize = 0,
    sparse_slot_stride: usize = 0,
    ple_tails: usize = 0,
    ple_cins: usize = 0,
    ple_tail_count: usize = 0,
    ple_anchor_batch: bool = false,
    words: usize = 0,
    scales: usize = 0,
    biases: usize = 0,
    /// Blocks a window's scores walk: all its caches can hold, so the launch is the same at any position.
    bound: usize = 0,
    is_tree: bool = false,
    async_ple: bool = false,
    /// The n-gram row ids `run` gathers before the n-gram layer (stage's `later`); the host's allocator, `run` frees.
    later: ?[][ngram.heads]u32 = null,
};

/// A stage between `stageWith` and `run`: its deferred n-gram ids are the holder's until `run` takes the stage.
pub const Held = struct {
    host: *Host,
    stage: ?Staged = null,

    /// Frees a held stage's ids once (an exit before `run`); nothing after `take`.
    pub fn drop(h: *Held) void {
        if (h.stage) |s| if (s.later) |ids| h.host.gpa.free(ids);
        h.stage = null;
    }

    /// The stage for `run`, which frees its ids on every exit.
    pub fn take(h: *Held) Staged {
        defer h.stage = null;
        return h.stage.?;
    }
};

/// The staged inputs on the device: token ids (one a stream), positions, ends, complete blocks, n-gram rows.
pub const Inputs = struct {
    ids: u64,
    pos: u64,
    slot: u64 = 0,
    ends: u64,
    complete: u64,
    tree: u64 = 0,
    local: u64,
    tap_slot: u64 = 0,
    tap_desc: u64 = 0,
    tap_slots: usize = 0,
    sparse_slots: u64 = 0,
    sparse_slot_stride: usize = 0,
    ple_tails: u64 = 0,
    ple_cins: u64 = 0,
    ple_anchor_batch: bool = false,
    words: u64,
    scales: u64,
    biases: u64,
    bound: usize,
};

fn align16Checked(v: usize) error{Overflow}!usize {
    return (try std.math.add(usize, v, 15)) & ~@as(usize, 15);
}

/// Computes the 16-aligned staging byte span required for `rows` tokens (shared with `stage`).
pub fn stagedBytes(m: *const model.Model, t: *const tables.Tables, rows: usize) error{Overflow}!usize {
    const d = m.dims;
    const n16 = try std.math.mul(usize, rows, ngram.heads);
    const streams_b = try std.math.mul(usize, try std.math.mul(usize, rows, d.streams), 4);
    const row4 = try std.math.mul(usize, rows, 4);
    const local_b = try std.math.mul(usize, n16, 4);
    const tree_b = try std.math.mul(usize, rows, tree.stride * 4);
    const tap_desc_b = try std.math.mul(usize, max_segs, 8);
    const words_b = try std.math.mul(usize, n16, t.wordBytes());
    const tbl_b = try std.math.mul(usize, n16, t.tableBytes());
    var used: usize = 0;
    inline for (.{ streams_b, row4, row4, row4, row4, tree_b, local_b, row4, tap_desc_b, words_b, tbl_b, tbl_b }) |sz| {
        used = try align16Checked(try std.math.add(usize, used, sz));
    }
    return used;
}

/// Computes the 16-aligned staging headroom required for an MTP head pass after `stage(rows)`.
pub fn headStagedBytes(rows: usize) error{Overflow}!usize {
    const row4 = try std.math.mul(usize, rows, 4);
    // mixers.attend slices at 64 rows (256 B, 16-aligned); at most one partial tail slice per segment pads 16 B.
    const tail_pad = try std.math.mul(usize, max_segs, 16);
    var used: usize = 0;
    // ids + pos in head.run, plus complete + ends across mixers.attend slices when staged == null
    used = try align16Checked(try std.math.add(usize, used, row4));
    used = try align16Checked(try std.math.add(usize, used, row4));
    used = try align16Checked(try std.math.add(usize, used, try std.math.add(usize, row4, tail_pad)));
    used = try align16Checked(try std.math.add(usize, used, try std.math.add(usize, row4, tail_pad)));
    return used;
}

/// Computes total host staging bytes for `max_rows` (including MTP head headroom when present), at least `floor`.
pub fn hostStagingBytes(m: *const model.Model, t: *const tables.Tables, max_rows: usize, floor: usize) error{Overflow}!usize {
    const staged_bytes = try stagedBytes(m, t, max_rows);
    const head_extra = if (m.mtp != null) try headStagedBytes(max_rows) else 0;
    return @max(floor, try std.math.add(usize, staged_bytes, head_extra));
}

/// Every host input of a forward of `segs` written into the staging, n-gram rows hashed and gathered: no launch.
pub fn stage(m: *const model.Model, host: *Host, segs: []const Seg, window: bool) !Staged {
    return stageWith(m, host, segs, window, false);
}

/// `stage`, with the n-gram gather left to `run` when `later` (behind the layers before the n-gram one); same bytes.
pub fn stageWith(m: *const model.Model, host: *Host, segs: []const Seg, window: bool, later: bool) !Staged {
    const d = m.dims;
    const t = host.tables;
    if (d.ple_dim / t.rowDims() != ngram.heads) return error.UnsupportedNgramHeads;
    var rows: usize = 0;
    for (segs) |g| rows += g.tokens.len;
    const n16 = rows * ngram.heads;
    const has_taps = window and m.taps.n > 0;
    const has_tree = window and tree.anyTree(segs);
    var n_qsa: usize = 0;
    var batch_qsa = window and !has_tree and segs.len > 1;
    if (batch_qsa) {
        for (segs) |g| if (!qsaBatchSeg(d, g)) {
            batch_qsa = false;
            break;
        };
        if (batch_qsa) for (m.layers) |l| if (l.mixer == .sparse) {
            n_qsa += 1;
        };
        if (n_qsa == 0) batch_qsa = false;
    }
    const gdn = @import("gdn_replay.zig");
    const anchor = @import("anchor.zig");
    const anchored_round = if (m.anchor) |st| !has_tree and (!gdn.allSingle(segs) or (segs.len <= anchor.eager_slot_cap and st.anyPending(segs))) else false;
    var batch_ple = window and !has_tree and !anchored_round and segs.len > 1 and rows == segs.len and
        m.act == .bf16 and (d.wide() & 7) == 0 and d.ple_taps > 0 and d.ngram > 0;
    if (batch_ple) for (segs) |g| if (g.tokens.len != 1 or (g.c.tail() & 15) != 0) {
        batch_ple = false;
        break;
    };
    var batch_ple_anchor = window and !has_tree and anchored_round and segs.len > 1 and m.anchor != null and
        m.act == .bf16 and (d.wide() & 7) == 0 and d.ple_taps > 0 and d.ngram > 0;
    if (batch_ple_anchor) for (segs) |g| if (g.tokens.len == 0 or g.tokens.len > cache.max_window or g.c.layout.tail_rows > 16 or ((g.c.tail() | g.c.cin.base()) & 15) != 0) {
        batch_ple_anchor = false;
        break;
    };
    const ple_slots: usize = if (batch_ple_anchor) anchor.State.slotBucket(segs.len) else segs.len;
    const tap_slots: usize = if (has_taps) (if (anchored_round and segs.len > 1) anchor.State.slotBucket(segs.len) else segs.len) else 0;
    const Slot = hip.launches.flashnext_decode.FnSparseSlot;
    var s: Staged = .{
        .from = std.mem.alignForward(usize, host.used, 16),
        .is_tree = has_tree,
        .tap_slots = tap_slots,
        .sparse_slot_stride = if (batch_qsa) rows else 0,
        .ple_tail_count = if (batch_ple or batch_ple_anchor) ple_slots else 0,
        .ple_anchor_batch = batch_ple_anchor,
    };
    var used: usize = 0;
    inline for (.{
        .{ "ids", rows * d.streams * 4 },
        .{ "pos", rows * 4 },
        .{ "slot", if (has_tree) rows * 4 else 0 },
        .{ "ends", rows * 4 },
        .{ "complete", rows * 4 },
        .{ "tree", if (has_tree) rows * tree.stride * 4 else 0 },
        .{ "local", n16 * 4 },
        .{ "tap_slot", if (has_taps) rows * 4 else 0 },
        .{ "tap_desc", tap_slots * 8 },
        .{ "sparse_slots", if (batch_qsa) n_qsa * rows * @sizeOf(Slot) else 0 },
        .{ "ple_tails", if (batch_ple or batch_ple_anchor) ple_slots * 8 else 0 },
        .{ "ple_cins", if (batch_ple_anchor) ple_slots * 8 else 0 },
        .{ "words", n16 * t.wordBytes() },
        .{ "scales", n16 * t.tableBytes() },
        .{ "biases", n16 * t.tableBytes() },
    }) |f| {
        @field(s, f[0]) = used;
        used = std.mem.alignForward(usize, used + f[1], 16);
    }
    s.len = used;
    if (!host.stageFits(s.from + used)) return error.StagingTooSmall;
    const span = host.staging.bytes[s.from..][0..used];
    const ints = struct {
        fn of(b: []u8, off: usize, n: usize) []i32 {
            return @as([*]i32, @ptrCast(@alignCast(b[off..].ptr)))[0..n];
        }
    }.of;
    const ids = ints(span, s.ids, rows * d.streams);
    const pos = ints(span, s.pos, rows);
    const ends = ints(span, s.ends, rows);
    const complete = ints(span, s.complete, rows);
    for (ints(span, s.local, n16), 0..) |*x, i| x.* = @intCast(i);
    const hashed = try host.gpa.alloc([ngram.heads]u32, rows);
    var kept = false;
    defer if (!kept) host.gpa.free(hashed);
    var row: usize = 0;
    for (segs, 0..) |g, si| {
        const n = g.tokens.len;
        for (g.tokens, 0..) |tok, r| {
            if (tok >= d.vocab) return error.InvalidToken; // embed reads the table at id unchecked
            for (0..d.streams) |k| ids[(row + r) * d.streams + k] = @intCast(tok);
        }
        if (has_tree) {
            const slots = ints(span, s.slot, rows);
            const tab = @as([*][tree.stride]i32, @ptrCast(@alignCast(span[s.tree..].ptr)))[0..rows];
            try tree.stageSegment(d, &t.hasher, g, m.gdn == null, pos[row..][0..n], slots[row..][0..n], ends[row..][0..n], complete[row..][0..n], tab[row..][0..n], hashed[row..][0..n]);
        } else {
            for (0..n) |r| {
                pos[row + r] = @intCast(g.pos + r);
                ends[row + r] = @intCast(g.pos + r + 1);
                complete[row + r] = @intCast((g.pos + r + 1) / d.index_ratio);
            }
            t.hasher.ids(g.c.history, g.tokens, hashed[row..][0..n]);
        }
        if (has_taps) {
            if (g.c.tap_desc == 0) return error.NoTaps;
            const slots = ints(span, s.tap_slot, rows);
            for (0..n) |r| slots[row + r] = @intCast(si);
            const descs: [*]u64 = @ptrCast(@alignCast(span[s.tap_desc..].ptr));
            descs[si] = g.c.tap_desc;
        }
        row += n;
    }
    if (batch_qsa) {
        const dst_slots = @as([*]Slot, @ptrCast(@alignCast(span[s.sparse_slots..].ptr)))[0 .. n_qsa * rows];
        var qi: usize = 0;
        for (m.layers, 0..) |l, li| {
            if (l.mixer != .sparse) continue;
            var at_row: usize = 0;
            for (segs) |g| {
                const kv = g.c.sparse(li);
                const slot: Slot = .{ .kv_k = kv.k, .kv_v = kv.v, .raw = kv.raw, .pooled = kv.pooled, .cap = @intCast(g.c.layout.cap), .raw_cap = @intCast(g.c.layout.cap) };
                @memset(dst_slots[qi * rows + at_row ..][0..g.tokens.len], slot);
                at_row += g.tokens.len;
            }
            qi += 1;
        }
    }
    if (has_taps and tap_slots > segs.len) {
        const descs: [*]u64 = @ptrCast(@alignCast(span[s.tap_desc..].ptr));
        @memset(descs[segs.len..tap_slots], 0);
    }
    if (batch_ple or batch_ple_anchor) {
        const dst_tails = @as([*]u64, @ptrCast(@alignCast(span[s.ple_tails..].ptr)))[0..ple_slots];
        for (segs, 0..) |g, si| dst_tails[si] = g.c.tail();
        @memset(dst_tails[segs.len..ple_slots], 0);
    }
    if (batch_ple_anchor) {
        const dst_cins = @as([*]u64, @ptrCast(@alignCast(span[s.ple_cins..].ptr)))[0..ple_slots];
        for (segs, 0..) |g, si| dst_cins[si] = g.c.cin.base();
        @memset(dst_cins[segs.len..ple_slots], 0);
    }
    // a window's scores walk every block its caches hold: the launch is the same at any position
    if (window) for (segs) |g| {
        s.bound = @max(s.bound, g.c.layout.cap / d.index_ratio);
    };
    host.used = s.from + used;
    if (later and !window and m.ple.layer > 0) {
        if (host.asyncPleEligible(m, segs, window)) {
            s.async_ple = true;
            return s;
        }
        s.later = hashed;
        kept = true;
        return s;
    }
    const flat: []const u32 = @as([*]const u32, @ptrCast(hashed.ptr))[0..n16];
    try t.gather(
        flat,
        span[s.words..][0 .. n16 * t.wordBytes()],
        span[s.scales..][0 .. n16 * t.tableBytes()],
        span[s.biases..][0 .. n16 * t.tableBytes()],
    );
    return s;
}

/// A `later` stage's n-gram rows gathered and uploaded behind `send`'s inputs, the bytes a whole send writes.
pub fn gatherLater(o: Ops, host: *Host, s: Staged, in: Inputs, ids: [][ngram.heads]u32) !void {
    if (o.stream == hip.counting) return;
    const t = host.tables;
    const n16 = ids.len * ngram.heads;
    const span = host.staging.bytes[s.from..][0..s.len];
    const flat: []const u32 = @as([*]const u32, @ptrCast(ids.ptr))[0..n16];
    try t.gather(
        flat,
        span[s.words..][0 .. n16 * t.wordBytes()],
        span[s.scales..][0 .. n16 * t.tableBytes()],
        span[s.biases..][0 .. n16 * t.tableBytes()],
    );
    try hip.runtime.check(host.d.api.hipMemcpyHtoDAsync(@ptrFromInt(in.words), span[s.words..].ptr, s.len - s.words, o.stream));
}

/// The staged span up to fresh arena memory in one copy, queued on the stream (inside a graph when one records).
pub fn send(o: Ops, host: *Host, s: Staged) !Inputs {
    const dst = try o.arena.take(s.len);
    if (o.stream != hip.counting) try hip.runtime.check(host.d.api.hipMemcpyHtoDAsync(
        @ptrFromInt(dst),
        host.staging.bytes[s.from..].ptr,
        if (s.later != null or s.async_ple) s.words else s.len,
        o.stream,
    ));
    return .{
        .ids = dst + s.ids,
        .pos = dst + s.pos,
        .slot = if (s.is_tree) dst + s.slot else 0,
        .ends = dst + s.ends,
        .complete = dst + s.complete,
        .tree = if (s.is_tree) dst + s.tree else 0,
        .local = dst + s.local,
        .tap_slot = dst + s.tap_slot,
        .tap_desc = dst + s.tap_desc,
        .tap_slots = s.tap_slots,
        .sparse_slots = if (s.sparse_slot_stride > 0) dst + s.sparse_slots else 0,
        .sparse_slot_stride = s.sparse_slot_stride,
        .ple_tails = if (s.ple_tail_count > 0) dst + s.ple_tails else 0,
        .ple_cins = if (s.ple_anchor_batch) dst + s.ple_cins else 0,
        .ple_anchor_batch = s.ple_anchor_batch,
        .words = dst + s.words,
        .scales = dst + s.scales,
        .biases = dst + s.biases,
        .bound = s.bound,
    };
}

/// Whether `g`'s window rows can join other streams' in a batched QSA launch (flat device KV, cap aligned).
pub fn qsaBatchSeg(d: model.Dims, g: Seg) bool {
    const cap = g.c.layout.cap;
    return g.tokens.len > 0 and cap % d.index_ratio == 0 and g.tokens.len + d.index_ratio - 1 <= cap;
}

/// Writes tapped layer `layer`'s attention-entry mix (`mixed`) into each segment's tap ring (graph-safe on windows).
fn recordTap(o: Ops, m: *const model.Model, segs: []const Seg, in: Inputs, window: bool, mixed: Tensor, rows: usize, layer: usize) !void {
    const ti = m.taps.of(layer) orelse return;
    if (window) {
        const p: hip.plan_ops.Plan = .{ .args = .{ .pos = if (in.tree != 0) in.slot else in.pos, .slot = in.tap_slot, .desc = in.tap_desc, .pages = 1 }, .rows = rows, .slots = in.tap_slots };
        return hip.plan_ops.tap(o, mixed, p, m.dims.hidden, ti, m.taps.n, m.taps.rows);
    }
    var off: usize = 0;
    for (segs) |g| {
        if (g.c.tap) |ring| try hip.plan_ops.tapRows(o, at(mixed, off * m.dims.hidden), ring.base(), g.tokens.len, m.dims.hidden, ti, m.taps.n, m.taps.rows, g.pos);
        off += g.tokens.len;
    }
}

/// Every segment's rows through every layer: one stream's prompt chunk, or several streams' windows together.
pub fn run(ops: Ops, m: *const model.Model, host: *Host, segs: []const Seg, window: bool, staged: Staged) !Out {
    var o = ops;
    o.prefill = !window;
    o.window = window;
    const d = m.dims;
    var rows: usize = 0;
    for (segs) |g| rows += g.tokens.len;
    defer if (staged.later) |ids| host.gpa.free(ids);
    const in = try send(o, host, staged);
    const async_ple = staged.async_ple and o.stream != hip.counting and host.asyncPleEligible(m, segs, window);
    if (async_ple) try host.ple_pipe.?.prefetch(segs[0].c.id, segs[0].pos, segs[0].c.history, segs[0].tokens);
    const dev_ids = in.ids;
    const dev_pos = in.pos;
    const h = try take(o, m.act, rows * d.wide());
    const x = try take(o, m.act, rows * d.wide());
    try o.embedRows(m.embed, dev_ids, rows * d.streams, h);
    var cins: [max_segs]u64 = undefined;
    if (segs.len > max_segs) return error.TooManyStreams;
    for (segs, cins[0..segs.len]) |g, *cin| cin.* = if (window)
        g.c.cin.base()
    else
        try o.arena.take((g.c.layout.tail_rows + g.tokens.len) * d.wide() * m.act.size());
    // a window's words go up inside the round: a graph holds the copy, so every replay sends this round's own
    if (window and !staged.is_tree) {
        if (m.anchor) |st| {
            if (!st.active and st.round.ready == segs.len) try st.round.send(o.stream);
        } else if (m.gdn) |s| for (segs) |g| {
            const p = s.planFor(g.c.id) orelse return error.CachesNotPlanned;
            try p.send(o.stream);
        };
    }
    var qsa_idx: usize = 0;
    for (m.layers, 0..) |layer, i| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const qsa_slots: u64 = if (layer.mixer == .sparse and in.sparse_slots != 0) blk: {
            const p = in.sparse_slots + qsa_idx * in.sparse_slot_stride * @sizeOf(hip.launches.flashnext_decode.FnSparseSlot);
            qsa_idx += 1;
            break :blk p;
        } else 0;
        if (i == m.ple.layer) {
            var ple_in = in;
            var ple_slot: ?usize = null;
            if (async_ple) {
                const cs: hip.Stream = .{ .r = host.d, .handle = o.stream };
                const v = try host.ple_pipe.?.acquire(segs[0].c.id, segs[0].pos, segs[0].c.history, segs[0].tokens, cs);
                ple_in.local = v.local;
                ple_in.words = v.words;
                ple_in.scales = v.scales;
                ple_in.biases = v.biases;
                ple_slot = v.slot;
            } else if (staged.later) |ids| try gatherLater(o, host, staged, in, ids);
            if (ple_in.ple_anchor_batch and ple_in.ple_cins != 0 and ple_in.ple_tails != 0 and m.anchor != null and m.anchor.?.active) {
                try ple_layer.pleBatchAnchored(o, m, host, m.anchor.?, h, ple_in, @import("anchor.zig").State.slotBucket(segs.len), rows);
            } else if (ple_in.ple_tails != 0) {
                try ple_layer.pleBatch(o, m, host, h, ple_in, rows);
            } else {
                var off: usize = 0;
                for (segs, cins[0..segs.len], 0..) |g, cin, si| {
                    try ple_layer.ple(o, m, host, g.c, at(h, off * d.wide()), .{ .tokens = g.tokens, .pos = g.pos, .window = window, .marks = g.marks }, cin, ple_in, off, si);
                    off += g.tokens.len;
                }
            }
            if (ple_slot) |slot| try host.ple_pipe.?.markConsumed(slot, .{ .r = host.d, .handle = o.stream });
        }
        if (i == 0 or i == m.ple.layer) try hcNorm(o, m, h, null, null, x, layer.ahc.scale, rows);
        const inject = try take(o, m.act, rows * d.streams);
        const mixed = try hcPre(o, m, layer.ahc, x, rows, inject);
        if (i > 0) try recordTap(o, m, segs, in, window, mixed, rows, i - 1);
        const branch = switch (layer.mixer) {
            .linear => |l| if (in.tree != 0) try tree.linear(o, m, l, segs, i, mixed, rows, in.tree) else try mixers.linear(o, m, l, segs, i, mixed, rows, window),
            .sparse => |s| if (in.tree != 0) try tree.sparse(o, m, d, s, segs, i, mixed, rows, in) else try mixers.sparse(o, m, d, s, segs, i, mixed, rows, dev_pos, host, .{ .ends = in.ends, .complete = in.complete, .bound = in.bound, .sparse_slots = qsa_slots }),
        };
        try hcBranch(o, m, h, branch, inject, x, layer.mhc.scale, rows);
        const mixed2 = try hcPre(o, m, layer.mhc, x, rows, inject);
        const y = try hip.moe.run(o, m.act, layer.moe, mixed2, rows, !window);
        const next = if (i + 1 < m.layers.len) m.layers[i + 1].ahc.scale else m.mix.scale;
        try hcBranch(o, m, h, y, inject, x, next, rows);
    }
    // a window's count moves in `Engine.round`, which a replay runs too: the launches change nothing on the host
    if (!window) for (segs) |g| {
        g.c.pooled = (g.pos + g.tokens.len) / d.index_ratio;
    };
    const out_mixed = try hcPre(o, m, m.mix, x, rows, null);
    if (m.layers.len > 0) try recordTap(o, m, segs, in, window, out_mixed, rows, m.layers.len - 1);
    return .{ .mixed = out_mixed, .streams = h };
}

/// Streams a forward takes at once at most.
pub const max_segs = 64;

test "tableKind maps bf16 and f16 PLE scale dtypes and refuses unsupported dtypes" {
    try std.testing.expectEqual(Kind.bf16, try ple_layer.tableKind(.bf16));
    try std.testing.expectEqual(Kind.f16, try ple_layer.tableKind(.f16));
    try std.testing.expectError(error.UnexpectedNgramTable, ple_layer.tableKind(.f32));
}

test "stagedBytes scales pinned staging past 64 MiB for large FP8 PLE prefill chunks" {
    var m: model.Model = undefined;
    m.dims.streams = 4;
    var t: tables.Tables = undefined;
    t.fp8 = .{ .shards = &.{}, .starts = &.{0}, .wide = 0, .narrow = 0, .extra = 0, .dims = 128 };
    const b16k = try stagedBytes(&m, &t, 16384);
    const h16k = try headStagedBytes(16384);
    try std.testing.expect(b16k > (64 << 20));
    try std.testing.expect(h16k >= 16384 * 16);
    try std.testing.expectEqual(@as(usize, 0), b16k % 16);
    try std.testing.expectEqual(@as(usize, 0), h16k % 16);
    try std.testing.expectError(error.Overflow, stagedBytes(&m, &t, @as(usize, 1) << 60));
    try std.testing.expectError(error.Overflow, headStagedBytes(@as(usize, 1) << 62));
}
