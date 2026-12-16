//! Flash Next prompt states for the shared prompt cache: one stream's caches after `at` tokens, copied on the device.

const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const wt = @import("cuda_prompt_wt.zig");
const Draft = @import("cuda_mtp_draft.zig").Draft;
const pages = @import("cuda_pages.zig");
const sizes = @import("cuda_seq_bytes.zig");
const Heads = @import("cuda_heads.zig").Heads;
const kv4 = @import("cuda_kv_nvfp4.zig");

const index_row = wt.index_dim * 2;
const tail_bytes = wt.ple_tail_n * wt.wide * 2;
/// The MTP head's cache: its own layer, whole on every rank.
const head_heads: Heads = .full;

/// The prompt cache's ladder: tokens between rungs, and the most it keeps under one history mark.
pub const ladder = .{ .tokens = 8192, .most = 4 };

/// V19 opt-in pre-tail prefix-cache snapshot offset (credit: @Blackwellboy, ALDRISE PR #17, Apache-2.0).
/// Default OFF (`0`, strict Step-0 invariance). When set (e.g. `TF_THOR_V19_PF_SNAP_TAIL=256`),
/// long prompts (`>= 2048 + tail`) capture an in-pass snapshot at `(prompt_len - tail) & ~127`
/// so follow-up questions on 32K-128K documents resume ~256 tokens before the end (~0.13s vs ~6.0s TTFT).
pub const v19_pf_snap_tail_env = "TF_THOR_V19_PF_SNAP_TAIL";
pub const default_v19_pf_snap_tail: usize = 256;
pub const min_v19_pf_snap_prompt_base: usize = 2048;

pub fn pfSnapTailFor(raw: ?[]const u8) usize {
    const s = raw orelse return 0;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) return 0;
    if (std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on")) return default_v19_pf_snap_tail;
    const n = std.fmt.parseInt(usize, t, 10) catch return 0;
    if (n == 0) return 0;
    return @max(@as(usize, 64), @min(@as(usize, 4096), n));
}

pub fn pfSnapTail() usize {
    const raw = if (std.c.getenv(v19_pf_snap_tail_env)) |v| std.mem.span(v) else null;
    return pfSnapTailFor(raw);
}

/// Exact 128-token-aligned pre-tail snapshot mark `(prompt_len - tail) & ~127` for long prompts (`>= 2048 + tail`).
/// Returns `null` when `tail == 0` or prompt is shorter than `2048 + tail`.
pub fn preTailMark(prompt_len: usize, tail: usize) ?usize {
    if (tail == 0) return null;
    if (prompt_len < min_v19_pf_snap_prompt_base + tail) return null;
    const aligned = (prompt_len - tail) & ~@as(usize, 127);
    if (aligned < 128 or aligned >= prompt_len) return null;
    return aligned;
}

/// Dynamic long-context ladder spacing for telemetry & >32K prompts (PR #17 complement to pre-tail snapshot).
pub fn dynamicLadder(prompt_len: usize) struct { tokens: u32, most: u8 } {
    if (prompt_len > 32768) {
        return .{
            .tokens = @max(@as(u32, 8192), @as(u32, @intCast(prompt_len / 8))),
            .most = 8,
        };
    }
    return .{ .tokens = ladder.tokens, .most = ladder.most };
}

/// A state's shape for its disk image (cuda_disk.zig, one rank, the whole layer): layer counts and bytes a row.
pub const shape = .{ .linear = wt.linear_n, .attn = wt.attn_n, .conv = sizes.convBytes(.full), .state = sizes.stateBytes(.full), .kv_row = Heads.full.kvRow(), .index_row = index_row, .ratio = wt.index_ratio, .tail = tail_bytes };

/// One attention cache's first `at` key, value and indexer-key rows at heads `h`, and the pooled blocks they complete.
fn attnBytes(at: usize, h: Heads, nvfp4: bool) usize {
    return at * (2 * kv4.kvRowBytes(h, nvfp4) + index_row) + at / wt.index_ratio * index_row;
}

/// Device bytes a state at the model's heads `h` after `at` tokens takes: fixed DeltaNet pieces, attention by token.
pub fn bytes(at: usize, head: bool, h: Heads) usize {
    return bytesMode(at, head, h, false);
}

pub fn bytesMode(at: usize, head: bool, h: Heads, nvfp4: bool) usize {
    return bytesModeFmt(at, head, h, nvfp4, .f32);
}

pub fn bytesModeFmt(at: usize, head: bool, h: Heads, nvfp4: bool, fmt: sizes.GdnStateFmt) usize {
    const own = wt.linear_n * (sizes.convBytes(h) + sizes.stateBytesFmt(h, fmt)) + wt.attn_n * attnBytes(at, h, nvfp4) + tail_bytes;
    return own + if (head) attnBytes(at, head_heads, nvfp4) else 0;
}

/// One kept state; `head`: it holds the MTP head's cache over the same rows, which a drafting stream needs.
pub const Snap = struct {
    rank_id: u64 = 0,
    buf: cuda.DeviceBuffer,
    at: usize,
    history: [2]i64,
    head: bool,
    /// The model's heads its pieces hold (the saved sequence's): a sequence of other heads cannot take it.
    heads: Heads = .full,
    kv_nvfp4: bool = false,
    gdn_state_fmt: sizes.GdnStateFmt = .f32,
};

/// Where a kept state's pieces sit in its buffer (move's order) for a pass's marks (Hooks.marks): whole heads only.
pub const layout = struct {
    const conv_bytes = sizes.convBytes(.full);
    const state_bytes = sizes.stateBytes(.full);
    /// A linear layer's conv window and the n-gram tail, in bytes.
    pub const conv_size = conv_bytes;
    pub const tail_size = tail_bytes;
    /// Linear layer li's conv window.
    pub fn conv(li: usize) u64 {
        return li * conv_bytes;
    }
    /// Linear layer li's DeltaNet state (FP32 default).
    pub fn state(li: usize) u64 {
        return stateFmt(li, .f32);
    }
    /// Linear layer li's DeltaNet state at `fmt` (FP32 2 MiB or FP16/BF16 1 MiB stride).
    pub fn stateFmt(li: usize, fmt: sizes.GdnStateFmt) u64 {
        return wt.linear_n * conv_bytes + li * sizes.stateBytesFmt(.full, fmt);
    }
    /// The n-gram tail of a state after `n` tokens (after every attention cache's rows).
    pub fn tail(n: usize) u64 {
        return tailModeFmt(n, false, .f32);
    }
    pub fn tailMode(n: usize, nvfp4: bool) u64 {
        return tailModeFmt(n, nvfp4, .f32);
    }
    pub fn tailModeFmt(n: usize, nvfp4: bool, fmt: sizes.GdnStateFmt) u64 {
        return wt.linear_n * (conv_bytes + sizes.stateBytesFmt(.full, fmt)) + wt.attn_n * attnBytes(n, .full, nvfp4);
    }
};

const Way = enum { save, restore, rows };

/// A piece `move` copies: `layers` buffers of `n` bytes, rows of `row` bytes (0: whole) a `per`-position block each.
pub const Piece = struct { layers: usize, n: usize, row: usize = 0, per: usize = 1 };
pub const Order = struct { p: [11]Piece, len: usize };

/// `move`'s pieces in order at `at` and the model's heads `h` (the disk image's at full): DeltaNet, attention, tail.
pub fn order(at: usize, head: bool, h: Heads) Order {
    return orderMode(at, head, h, false);
}

pub fn orderMode(at: usize, head: bool, h: Heads, nvfp4: bool) Order {
    return orderModeFmt(at, head, h, nvfp4, .f32);
}

pub fn orderModeFmt(at: usize, head: bool, h: Heads, nvfp4: bool, fmt: sizes.GdnStateFmt) Order {
    var o: [11]Piece = undefined;
    o[0] = .{ .layers = wt.linear_n, .n = sizes.convBytes(h) };
    o[1] = .{ .layers = wt.linear_n, .n = sizes.stateBytesFmt(h, fmt) };
    o[2..6].* = attnOrder(wt.attn_n, at, h, nvfp4);
    o[6] = .{ .layers = 1, .n = tail_bytes };
    if (head) o[7..11].* = attnOrder(1, at, head_heads, nvfp4);
    return .{ .p = o, .len = if (head) 11 else 7 };
}

/// An attention cache's pieces for `at` rows: complete pooled blocks only (the rest pool again as later rows land).
fn attnOrder(layers: usize, at: usize, h: Heads, nvfp4: bool) [4]Piece {
    const kr = kv4.kvRowBytes(h, nvfp4);
    return .{
        .{ .layers = layers, .n = at * kr, .row = kr },
        .{ .layers = layers, .n = at * kr, .row = kr },
        .{ .layers = layers, .n = at * index_row, .row = index_row },
        .{ .layers = layers, .n = at / wt.index_ratio * index_row, .row = index_row, .per = wt.index_ratio },
    };
}

/// True when `layers` (>= 2) occupy one exact contiguous device address run of stride `n` bytes (0 gaps).
pub fn contiguousRun(layers: []const cuda.DeviceBuffer, n: usize) bool {
    if (layers.len <= 1 or n == 0) return false;
    const base = layers[0].ptr;
    if (base == 0) return false;
    for (layers[1..], 1..) |b, i| {
        if (b.ptr != base + i * n) return false;
    }
    return true;
}

/// Each piece of the sequence (and the head's cache) to or from the buffer at `base`; .rows: the attention rows only.
fn move(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, base: u64, at: usize, way: Way, coalesce: bool) !void {
    const dr = stream.d;
    var off: u64 = 0;
    const nv4 = seq.kv_nvfp4;
    const sfmt = seq.gdn_state_fmt;
    const o = orderModeFmt(at, d != null, seq.heads, nv4, sfmt);
    var bufs: [11][]cuda.DeviceBuffer = undefined;
    bufs[0..7].* = .{ seq.conv, seq.state, seq.kc, seq.vc, seq.ikc, seq.pooled, (&seq.tail)[0..1] };
    if (d) |h| bufs[7..11].* = .{ (&h.kc)[0..1], (&h.vc)[0..1], (&h.ikc)[0..1], (&h.pooled)[0..1] };
    for (o.p[0..o.len], bufs[0..o.len], 0..) |p, layers, pi| {
        if (layers.len != p.layers) return error.SnapShape;
        // V15.1: collapse contiguous 30-layer conv and 30-layer state runs (60 cuMemcpyDtoDAsync -> 2, bit-exact).
        if (coalesce and pi < 2 and p.n > 0 and way != .rows and contiguousRun(layers, p.n)) {
            const total = layers.len * p.n;
            const dst, const src = if (way != .restore) .{ base + off, layers[0].ptr } else .{ layers[0].ptr, base + off };
            try dr.check(dr.api.cuMemcpyDtoDAsync_v2(dst, src, total, stream.handle), "cuMemcpyDtoDAsync");
            off += total;
            continue;
        }
        for (layers, 0..) |b, layer| {
            if (p.n == 0) continue;
            if (way == .rows and (pi < 2 or pi == 6)) {
                off += p.n;
                continue;
            }
            // the model's caches on the stream's pages; the head's too in a pool lane (the layer after the model's)
            const head = pi >= 7 and d != null and d.?.pg.pt != 0;
            if ((pi >= 2 and pi < 6) or head) if (seq.paged) |*pg| {
                // the same bytes in the same order as a contiguous cache's, a run a page
                const part: pages.Part = @fromBackingInt(@intCast(if (head) pi - 7 else pi - 2));
                const at_layer = if (head) wt.attn_n else layer;
                const row = pages.rowBytesMode(part, pg.kv_nvfp4);
                if (row != p.row) return error.SnapShape;
                const per = pages.rows(part, pg.tokens);
                const n = p.n / row;
                var r: usize = 0;
                while (r < n) {
                    const run = @min(per - r % per, n - r);
                    const at_row = pg.rowAt(at_layer, part, r);
                    const dst, const src = if (way != .restore) .{ base + off, at_row } else .{ at_row, base + off };
                    try dr.check(dr.api.cuMemcpyDtoDAsync_v2(dst, src, run * row, stream.handle), "cuMemcpyDtoDAsync");
                    off += run * row;
                    r += run;
                }
                continue;
            };
            const dst, const src = if (way != .restore) .{ base + off, b.ptr } else .{ b.ptr, base + off };
            try dr.check(dr.api.cuMemcpyDtoDAsync_v2(dst, src, p.n, stream.handle), "cuMemcpyDtoDAsync");
            off += p.n;
        }
    }
    std.debug.assert(off == bytesModeFmt(at, d != null, seq.heads, nv4, sfmt));
}

/// A copy of `seq` (and of the head's cache, with `d`) as it stands after `seq.fed` tokens.
pub fn save(gpa: std.mem.Allocator, driver: *const cuda.Driver, stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft) !*Snap {
    const at = seq.fed;
    if (d) |h| if (h.len != at or h.drafted != 0) return error.NotAtMark;
    const snap = try gpa.create(Snap);
    errdefer gpa.destroy(snap);
    snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytesModeFmt(at, d != null, seq.heads, seq.kv_nvfp4, seq.gdn_state_fmt)), .at = at, .history = seq.history, .head = d != null, .heads = seq.heads, .kv_nvfp4 = seq.kv_nvfp4, .gdn_state_fmt = seq.gdn_state_fmt };
    errdefer snap.buf.free();
    errdefer cuda.completion.drain(driver, stream, "a failed snapshot save did not drain");
    try move(stream, seq, d, snap.buf.ptr, at, .save, false);
    try stream.synchronize();
    return snap;
}

/// A kept state for position `at` that a pass running past it fills (Hooks.marks); `finish` adds the attention rows.
pub fn prepare(gpa: std.mem.Allocator, driver: *const cuda.Driver, at: usize, history: [2]i64, head: bool, heads: Heads) !*Snap {
    return prepareModeFmt(gpa, driver, at, history, head, heads, false, .f32);
}

pub fn prepareMode(gpa: std.mem.Allocator, driver: *const cuda.Driver, at: usize, history: [2]i64, head: bool, heads: Heads, nvfp4: bool) !*Snap {
    return prepareModeFmt(gpa, driver, at, history, head, heads, nvfp4, .f32);
}

pub fn prepareModeFmt(gpa: std.mem.Allocator, driver: *const cuda.Driver, at: usize, history: [2]i64, head: bool, heads: Heads, nvfp4: bool, fmt: sizes.GdnStateFmt) !*Snap {
    const snap = try gpa.create(Snap);
    errdefer gpa.destroy(snap);
    snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytesModeFmt(at, head, heads, nvfp4, fmt)), .at = at, .history = history, .head = head, .heads = heads, .kv_nvfp4 = nvfp4, .gdn_state_fmt = fmt };
    return snap;
}

/// After the pass ran past `snap.at`: the attention caches' first rows (and the head's) into `snap`, queued.
pub fn finish(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *Snap) !void {
    if (seq.fed < snap.at) return error.NotAtMark;
    if (snap.kv_nvfp4 != seq.kv_nvfp4 or snap.gdn_state_fmt != seq.gdn_state_fmt) return error.SnapShape;
    if (d) |h| if (!snap.head or h.len < snap.at) return error.NotAtMark;
    try move(stream, seq, d, snap.buf.ptr, snap.at, .rows, false);
}

/// `seq` (and the head's cache, with `d`) becomes `snap`'s state; refused before any copy when it cannot hold it.
pub fn restore(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *const Snap) !void {
    return restoreMode(stream, seq, d, snap, true, false);
}

/// As `restore`, with explicit control over `sync_stream` and contiguous multi-layer D2D coalescing (V15.1).
/// Skipping `sync_stream` is safe on a single-rank FIFO `stream` because `snap.drop` always drains before freeing `snap.buf`.
pub fn restoreMode(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *const Snap, sync_stream: bool, coalesce: bool) !void {
    if (snap.at > seq.cap) return error.SequenceTooShort;
    if (!snap.heads.eql(seq.heads) or snap.kv_nvfp4 != seq.kv_nvfp4 or snap.gdn_state_fmt != seq.gdn_state_fmt) return error.SnapShape;
    if (d) |h| if (!snap.head or snap.at > h.cap) return error.NoHeadState;
    // a state with the head's rows serves a stream without drafts too: those rows stay in the buffer
    try move(stream, seq, d, snap.buf.ptr, snap.at, .restore, coalesce);
    if (sync_stream) try stream.synchronize();
    seq.history = snap.history;
    seq.fed = snap.at;
    if (d) |h| {
        h.reset();
        h.len = snap.at;
    }
}

pub fn drop(gpa: std.mem.Allocator, stream: cuda.Stream, snap: *Snap) void {
    cuda.completion.drain(stream.d, stream, "a snapshot drop did not drain");
    snap.buf.free();
    gpa.destroy(snap);
}

test "a state's bytes: about 110 MiB of DeltaNet states and the n-gram tail, then 27 KiB a token" {
    try std.testing.expectEqual(@as(usize, 12 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, false, .full) - bytes(0, false, .full));
    // a complete block of 4 adds its pooled row
    try std.testing.expectEqual(@as(usize, 12 * (4 * (2 * 2 * 256 * 2 + 128 * 2) + 128 * 2)), bytes(4, false, .full) - bytes(0, false, .full));
    // the head's cache is one more attention layer's rows
    try std.testing.expectEqual(@as(usize, 13 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, true, .full) - bytes(0, true, .full));
    try std.testing.expect(bytes(0, false, .full) > 100 << 20 and bytes(0, false, .full) < 120 << 20);
}

test "a state at a rank's half of the heads: half the conv windows, states and KV rows, the indexer and the head's whole" {
    const h = Heads.half;
    try std.testing.expectEqual(@as(usize, 36 * (3 * 5120 * 2 + 24 * 128 * 128 * 4) + 9 * 4 * 2560 * 2), bytes(0, false, h));
    try std.testing.expectEqual(@as(usize, 12 * (2 * 256 * 2 + 128 * 2)), bytes(1, false, h) - bytes(0, false, h));
    // the head's cache keeps its two KV heads beside the model's one
    try std.testing.expectEqual(@as(usize, 12 * (2 * 256 * 2 + 128 * 2) + (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, true, h) - bytes(0, true, h));
    const o = order(8, true, h);
    try std.testing.expectEqual(@as(usize, 3 * 5120 * 2), o.p[0].n);
    try std.testing.expectEqual(@as(usize, 24 * 128 * 128 * 4), o.p[1].n);
    for (o.p[2..4]) |p| try std.testing.expectEqual(@as(usize, 512), p.row);
    for (o.p[7..9]) |p| try std.testing.expectEqual(@as(usize, 1024), p.row);
    var sum: usize = 0;
    for (o.p[0..o.len]) |p| sum += p.layers * p.n;
    try std.testing.expectEqual(bytes(8, true, h), sum);
}

test "a state of the whole layer restores into no sequence of half the heads, and the reverse" {
    var driver: cuda.Driver = undefined;
    const stream: cuda.Stream = .{ .d = &driver, .handle = null };
    for ([_][2]Heads{ .{ .full, .half }, .{ .half, .full } }) |pair| {
        const kept: Snap = .{ .buf = .{ .d = &driver, .ptr = 0x100, .len = 1, .borrowed = true }, .at = 1, .history = .{ 0, 0 }, .head = false, .heads = pair[0] };
        var seq: prompt.Seq = .{ .heads = pair[1], .conv = &.{}, .state = &.{}, .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = .{ .d = &driver, .ptr = 0, .len = 0 }, .history = .{ 0, 0 }, .fed = 0, .logits = &.{}, .cap = 8 };
        // refused before any copy: no driver call is made
        try std.testing.expectError(error.SnapShape, restore(stream, &seq, null, &kept));
        try std.testing.expectEqual(@as(usize, 0), seq.fed);
    }
    // V13-F4 compact FP16 GDN state snapshots: reject f16 <-> f32 mismatch cleanly before any copy and verify size halving.
    const kept_f16: Snap = .{ .buf = .{ .d = &driver, .ptr = 0x100, .len = 1, .borrowed = true }, .at = 1, .history = .{ 0, 0 }, .head = false, .heads = .full, .gdn_state_fmt = .f16 };
    var seq_f32: prompt.Seq = .{ .heads = .full, .gdn_state_fmt = .f32, .conv = &.{}, .state = &.{}, .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = .{ .d = &driver, .ptr = 0, .len = 0 }, .history = .{ 0, 0 }, .fed = 0, .logits = &.{}, .cap = 8 };
    try std.testing.expectError(error.SnapShape, restore(stream, &seq_f32, null, &kept_f16));
    try std.testing.expectEqual(wt.linear_n * (sizes.stateBytes(.full) / 2), bytesModeFmt(256, false, .full, true, .f32) - bytesModeFmt(256, false, .full, true, .f16));
}

test "snapshot layout stateFmt and tailModeFmt align exactly with bytesModeFmt across all GdnStateFmt and KV modes" {
    const fmts = [_]sizes.GdnStateFmt{ .f32, .f16, .bf16 };
    const ns = [_]usize{ 0, 1, 15, 256, 8192, 32768 };
    for (fmts) |fmt| {
        const sb = sizes.stateBytesFmt(.full, fmt);
        try std.testing.expectEqual(@as(u64, wt.linear_n * layout.conv_size), layout.stateFmt(0, fmt));
        try std.testing.expectEqual(layout.conv(wt.linear_n - 1) + layout.conv_size, layout.stateFmt(0, fmt));
        for (0..wt.linear_n) |li| {
            const off = layout.stateFmt(li, fmt);
            if (li + 1 < wt.linear_n) {
                try std.testing.expectEqual(off + sb, layout.stateFmt(li + 1, fmt));
            }
        }
        if (fmt == .f32) {
            for (0..wt.linear_n) |li| try std.testing.expectEqual(layout.state(li), layout.stateFmt(li, .f32));
        }
        for ([_]bool{ false, true }) |nvfp4| {
            for (ns) |n| {
                const tail_off = layout.tailModeFmt(n, nvfp4, fmt);
                const state_end = layout.stateFmt(wt.linear_n - 1, fmt) + sb;
                try std.testing.expect(tail_off >= state_end);
                try std.testing.expectEqual(bytesModeFmt(n, false, .full, nvfp4, fmt), tail_off + layout.tail_size);
                if (fmt == .f32) {
                    try std.testing.expectEqual(layout.tailMode(n, nvfp4), tail_off);
                }
            }
        }
    }
}

test "V15.1 contiguousRun detects exact multi-layer pool layout and rejects gaps or swapped spares" {
    const t = std.testing;
    var d: cuda.Driver = undefined;
    const ok = [_]cuda.DeviceBuffer{
        .{ .d = &d, .ptr = 0x10000, .len = 4096, .borrowed = true },
        .{ .d = &d, .ptr = 0x11000, .len = 4096, .borrowed = true },
        .{ .d = &d, .ptr = 0x12000, .len = 4096, .borrowed = true },
    };
    try t.expect(contiguousRun(&ok, 4096));
    try t.expect(!contiguousRun(ok[0..1], 4096));
    try t.expect(!contiguousRun(&ok, 0));
    const gapped = [_]cuda.DeviceBuffer{
        .{ .d = &d, .ptr = 0x10000, .len = 4096, .borrowed = true },
        .{ .d = &d, .ptr = 0x12000, .len = 4096, .borrowed = true },
    };
    try t.expect(!contiguousRun(&gapped, 4096));
    const null_base = [_]cuda.DeviceBuffer{
        .{ .d = &d, .ptr = 0, .len = 4096, .borrowed = true },
        .{ .d = &d, .ptr = 4096, .len = 4096, .borrowed = true },
    };
    try t.expect(!contiguousRun(&null_base, 4096));
}

test {
    _ = @import("cuda_paging_snap_test.zig");
}

test "V19 PR #17 pre-tail snapshot mark parsing and 128-token alignment" {
    const t = std.testing;
    // Default OFF (Step-0 invariance)
    try t.expectEqual(@as(usize, 0), pfSnapTailFor(null));
    try t.expectEqual(@as(usize, 0), pfSnapTailFor("0"));
    try t.expectEqual(@as(usize, 0), pfSnapTailFor("false"));
    try t.expectEqual(@as(usize, 256), pfSnapTailFor("1"));
    try t.expectEqual(@as(usize, 256), pfSnapTailFor("256"));
    try t.expectEqual(@as(usize, 512), pfSnapTailFor("512"));
    try t.expectEqual(@as(usize, 64), pfSnapTailFor("32"));
    try t.expectEqual(@as(usize, 4096), pfSnapTailFor("8192"));

    // Short prompts (< 2048 + tail) return null
    try t.expectEqual(@as(?usize, null), preTailMark(2048, 256));
    try t.expectEqual(@as(?usize, null), preTailMark(2303, 256));
    try t.expectEqual(@as(?usize, null), preTailMark(131072, 0));

    // Exact 128-token alignment at 2304, 32K, 64K, 128K
    try t.expectEqual(@as(?usize, 2048), preTailMark(2304, 256));
    try t.expectEqual(@as(?usize, 32512), preTailMark(32768, 256));
    try t.expectEqual(@as(?usize, 65280), preTailMark(65536, 256));
    try t.expectEqual(@as(?usize, 130816), preTailMark(131072, 256));
    try t.expectEqual(@as(?usize, 130688), preTailMark(131000, 256));

    // Dynamic ladder scales past 32K
    try t.expectEqual(@as(u8, 4), dynamicLadder(32768).most);
    try t.expectEqual(@as(u8, 8), dynamicLadder(131072).most);
    try t.expectEqual(@as(u32, 16384), dynamicLadder(131072).tokens);
}
