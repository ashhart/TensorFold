//! A drafting stream's state: the head's cache, a window's buffers and what a partly kept window rolls back to.

const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const prompt = @import("cuda_prompt.zig");
const gdn = @import("cuda_gdn.zig");
const mtp = @import("cuda_mtp.zig");
const pages = @import("cuda_pages.zig");

const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const vocab = wt.vocab;
const eps = wt.eps;
const layers_n = wt.layers_n;
const linear_n = wt.linear_n;
const out_sk = wt.out_sk;
const ple_tail_n = wt.ple_tail_n;
const Q4 = wt.Q4;
const HcW = wt.HcW;
const max_chain = mtp.max_chain;
const max_rows = mtp.max_rows;
const topk_max = @import("cuda_mtp_draw.zig").topk_max;
/// best at `rows` window rows: [rows, 4] fp32 best values, then the candidates (valsAt) and their columns (colsAt).
pub fn bestBytes(rows: usize) usize {
    return colsAt(rows) + rows * topk_max * 4;
}
/// Where best holds a sampled draw's [rows, topk_max] bf16 candidates (cuda_mtp_draw.zig).
pub fn valsAt(rows: usize) usize {
    return rows * 16;
}
/// Where best holds the candidates' [rows, topk_max] i32 columns.
pub fn colsAt(rows: usize) usize {
    return valsAt(rows) + rows * topk_max * 2;
}
const sizes = @import("cuda_seq_bytes.zig");
const Heads = @import("cuda_heads.zig").Heads;

/// One draft and its temperature-1 probability under the head.
pub const Pick = struct { token: u32, prob: f64 };

/// A chain of drafts the head holds for the next window.
pub const Chain = struct {
    tokens: [max_chain]u32 = undefined,
    probs: [max_chain]f64 = undefined,
    n: usize = 0,

    pub fn slice(c: *const Chain) []const u32 {
        return c.tokens[0..c.n];
    }
};

/// A sequence's head cache and the buffers a window needs: its rows' scores and streams, and what it rolls back to.
pub const Draft = struct {
    /// Its graphs' keys (cuda_window_graph.nextGen).
    gen: u64 = 0,
    label: []const u8 = "unbound",
    pooled_lane: bool = false,
    /// The next verify's head: widest top_k (1: greedy) on two-stage head (cuda_head2.zig); 0: full head.
    head_k: u8 = 0,
    skip_logits: bool = false,
    stream: ?cuda.Stream = null,
    media: ?@import("cuda_media.zig").View = null,
    gpa: std.mem.Allocator,
    kc: cuda.DeviceBuffer,
    vc: cuda.DeviceBuffer,
    ikc: cuda.DeviceBuffer,
    /// Its pooled indexer keys [cap / 4, 128] bf16, for sparse attention past 2,048 keys (Python State.mtp_pooled).
    pooled: cuda.DeviceBuffer,
    /// The cache's pages (a pool lane's: its stream's, the layer after the model's), or contiguous.
    pg: @import("cuda_glue.zig").Pg = .{},
    kv_nvfp4: bool = false,
    /// Entries the head's cache holds (Python mtp_len), the last `drafted` of them a chain's.
    len: usize = 0,
    drafted: usize = 0,
    cap: usize,
    /// The last pass's rows of main-model streams [rows_cap, wide]: a prompt chunk's, then each window's.
    streams: cuda.DeviceBuffer,
    rows_cap: usize,
    /// The prompt's last row of streams in `streams`, which the first draft reads with the first token.
    prompt_last: u64 = 0,
    /// The head's last output row (its streams after the MoE write-back): the next chained draft's input.
    out: cuda.DeviceBuffer,
    /// A window's scores [layout.rows, vocab], the draft head's [ids], best values (bestBytes at layout.rows).
    logits: cuda.DeviceBuffer,
    dlogits: cuda.DeviceBuffer,
    best: cuda.DeviceBuffer,
    /// Before a window: each DeltaNet layer's conv window and (from the pass) projection rows; the n-gram tail.
    saved: cuda.DeviceBuffer,
    /// A window's DeltaNet end states: swapped in when every row is kept, else the kept rows replay on the sequence's.
    spare: [linear_n]cuda.DeviceBuffer = undefined,
    /// Where `saved` holds each piece and how large the spares are, at the model's heads (its sequence's).
    layout: Layout,
    /// A window ran with the states written to `spare` and is not yet kept or rolled back.
    open: bool = false,
    /// Pending DeltaNet rows: a control word, then each layer's log of batch.late_rows rows; null: rollbacks replay.
    log: ?cuda.DeviceBuffer = null,
    recover_ssm: bool = false,
    log_first: u32 = 0,
    pending: u32 = 0,
    keep: batch.Keep = .{},
    history: [2]i64 = .{ 0, 0 },
    unused_history: [2]i64 = .{ 0, 0 },
    fed0: usize = 0,
    rows: usize = 0,
    ids: [max_rows]u32 = undefined,
    /// The scores a sampled draw reads on the host (a window's rows, or the draft head's row).
    host: []u16,
    host_borrowed: bool = false,
    best_host: [max_rows * 4]f32 = undefined,
    best_pin: ?cuda.HostBuffer = null,
    best_pin_borrowed: bool = false,
    /// TF_FLASHNEXT_GRAPH_TAIL: set before verify when the next draws reduce the window's rows to their best.
    best_ahead: bool = false,
    /// TF_FLASHNEXT_GRAPH_TAIL: the verify queued that reduction after its pass, so draws skips its own.
    best_queued: bool = false,

    /// `saved`'s pieces and the spares' size at the model's heads: conv windows, projection rows, tail, n-gram rows.
    pub const Layout = struct {
        heads: Heads,
        /// The window rows it holds, the load's mtp.bufferRows(): saved's rows, a window's scores and best values.
        rows: usize,
        conv: usize,
        proj: usize,
        hist_at: usize = 0,
        proj_at: usize,
        tail_at: usize,
        /// The window's n-gram rows (the pass's ple_nrow), saved for a rollback to shift the kept ones into the tail.
        nrow_at: usize,
        saved: usize,
        state: usize,

        pub fn of(h: Heads) Layout {
            const rows = mtp.bufferRows();
            const rec = recover_ssm_on and late();
            const conv = sizes.convBytes(h);
            const proj = (if (rec) h.convDim() else h.projWidth()) * 2;
            const proj_at = linear_n * conv;
            const tail_at = proj_at + linear_n * rows * proj;
            const nrow_at = tail_at + ple_tail_n * wide * 2;
            return .{ .heads = h, .rows = rows, .conv = conv, .proj = proj, .proj_at = proj_at, .tail_at = tail_at, .nrow_at = nrow_at, .saved = nrow_at + rows * wide * 2, .state = if (rec) 0 else sizes.stateBytes(h) };
        }
    };

    /// The head's own cache: its layer is whole on every rank.
    const head_heads: Heads = .full;

    /// Device bytes `init(cap, draft_n, rows, h)` allocates: the head's cache at full KV rows, the rest at `h`.
    pub fn bytes(cap: usize, draft_n: usize, rows: usize, h: Heads) usize {
        return bytesMode(cap, draft_n, rows, h, false);
    }

    pub fn bytesMode(cap: usize, draft_n: usize, rows: usize, h: Heads, nvfp4: bool) usize {
        const l = Layout.of(h);
        const head = 2 * sizes.kvBytesMode(cap, head_heads, nvfp4) + sizes.indexBytes(cap) + sizes.pooledBytes(cap);
        const log = if (late()) logBytes() else 0;
        return head + @max(rows, l.rows) * wide * 2 + wide * 2 + l.rows * vocab * 2 + draft_n * 2 + bestBytes(l.rows) + l.saved + linear_n * l.state + log;
    }

    /// Drafting streams keep a partly kept window's DeltaNet rows pending (set at load; TF_FLASHNEXT_KEEP_LATE=0: off).
    pub var late_on: bool = false;
    /// Thor bit-exact Rank-1 RecoverSSM (zero spare state, compact conv_dim saved proj; TF_THOR_GDN_RECOVER_SSM=0: off).
    pub var recover_ssm_on: bool = false;
    pub var recover_store_above: u32 = batch.late_store;

    pub fn late() bool {
        return late_on;
    }

    /// TF_FLASHNEXT_KEEP_LATE: "1" asked for, "0" refused, null: not set.
    pub fn lateWanted() ?bool {
        // the startup check refused every malformed value already, so a plain default stands here
        return @import("sys").environment.read(?bool, "TF_FLASHNEXT_KEEP_LATE", null) catch null;
    }

    const log_ctl_bytes: usize = 256;
    const layer_log_bytes: usize = batch.late_rows * batch.late_row_bytes;

    /// The pending-row log's bytes: its first and pending rows, then every DeltaNet layer's rows.
    pub fn logBytes() usize {
        return log_ctl_bytes + linear_n * layer_log_bytes;
    }

    /// A partly kept window's rows join the pending ones; past store_above the chain stored its state, so they restart.
    pub fn keptLate(d: *Draft, kept: usize) void {
        const store_above = if (d.recover_ssm) recover_store_above else batch.late_store;
        if (d.pending > store_above) {
            d.log_first = @intCast((d.log_first + d.pending) % batch.late_rows);
            d.pending = @intCast(kept);
        } else d.pending += @intCast(kept);
    }

    /// A head cache of `cap` entries; `rows` the widest prompt chunk whose streams it keeps; `h` the model's heads.
    pub fn init(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, cap: usize, draft_n: usize, rows: usize, h: Heads) !Draft {
        return initMode(gpa, driver, stream, cap, draft_n, rows, h, false);
    }

    pub fn initMode(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, cap: usize, draft_n: usize, rows: usize, h: Heads, nvfp4: bool) !Draft {
        const l: Layout = .of(h);
        var d: Draft = .{ .gen = @import("cuda_window_graph.zig").nextGen(), .stream = stream, .gpa = gpa, .cap = cap, .rows_cap = @max(rows, l.rows), .kv_nvfp4 = nvfp4, .kc = undefined, .vc = undefined, .ikc = undefined, .pooled = undefined, .streams = undefined, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = undefined, .host = undefined, .layout = l };
        d.kc = try cuda.DeviceBuffer.alloc(driver, sizes.kvBytesMode(cap, head_heads, nvfp4));
        errdefer d.kc.free();
        d.vc = try cuda.DeviceBuffer.alloc(driver, sizes.kvBytesMode(cap, head_heads, nvfp4));
        errdefer d.vc.free();
        d.ikc = try cuda.DeviceBuffer.alloc(driver, sizes.indexBytes(cap));
        errdefer d.ikc.free();
        d.pooled = try cuda.DeviceBuffer.alloc(driver, sizes.pooledBytes(cap));
        errdefer d.pooled.free();
        d.streams = try cuda.DeviceBuffer.alloc(driver, d.rows_cap * wide * 2);
        errdefer d.streams.free();
        d.out = try cuda.DeviceBuffer.alloc(driver, wide * 2);
        errdefer d.out.free();
        d.logits = try cuda.DeviceBuffer.alloc(driver, l.rows * vocab * 2);
        errdefer d.logits.free();
        d.dlogits = try cuda.DeviceBuffer.alloc(driver, draft_n * 2);
        errdefer d.dlogits.free();
        d.best = try cuda.DeviceBuffer.alloc(driver, bestBytes(l.rows));
        errdefer d.best.free();
        d.saved = try cuda.DeviceBuffer.alloc(driver, d.layout.saved);
        errdefer d.saved.free();
        if (late()) d.log = try cuda.DeviceBuffer.alloc(driver, logBytes());
        errdefer if (d.log) |*b| b.free();
        const rec = recover_ssm_on and d.log != null;
        d.recover_ssm = rec;
        var made: usize = 0;
        errdefer for (d.spare[0..made]) |*b| b.free();
        if (rec) {
            for (&d.spare) |*b| b.* = .{ .d = driver, .ptr = 0, .len = 0, .borrowed = true };
        } else {
            while (made < linear_n) : (made += 1) d.spare[made] = try cuda.DeviceBuffer.alloc(driver, d.layout.state);
        }
        d.host = try gpa.alloc(u16, @max(l.rows * vocab, draft_n));
        errdefer gpa.free(d.host);
        d.best_pin = cuda.HostBuffer.alloc(driver, max_rows * 16) catch null;
        errdefer if (d.best_pin) |*p| p.free();
        errdefer cuda.completion.drain(driver, stream, "Flash Next draft fills did not drain before rollback");
        // zeroed on the compute stream, ahead of the passes that read them
        for ([_]cuda.DeviceBuffer{ d.kc, d.vc, d.ikc, d.pooled }) |b| try b.fill8(0, stream.handle);
        d.point();
        return d;
    }

    /// The fixed-size buffers of a draft in one block (initParts) at the model's heads `h`: all but the head's caches.
    pub fn partsBytes(draft_n: usize, rows: usize, h: Heads) usize {
        const a = std.mem.alignForward;
        const l = Layout.of(h);
        const rows_cap = @max(rows, l.rows);
        var n: usize = 0;
        for ([_]usize{ rows_cap * wide * 2, wide * 2, l.rows * vocab * 2, draft_n * 2, bestBytes(l.rows), l.saved, if (late()) logBytes() else 0 }) |x| n += a(usize, x, 256);
        return n + linear_n * a(usize, l.state, 256);
    }

    /// init's draft whose fixed-size buffers (partsBytes) are zeroed views of `block`; its caches allocated as init's.
    pub fn initParts(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, cap: usize, draft_n: usize, rows: usize, h: Heads, block: cuda.DeviceBuffer) !Draft {
        return initPartsMode(gpa, driver, stream, cap, draft_n, rows, h, block, false);
    }

    pub fn initPartsMode(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, cap: usize, draft_n: usize, rows: usize, h: Heads, block: cuda.DeviceBuffer, nvfp4: bool) !Draft {
        const bytes_in = partsBytes(draft_n, rows, h);
        if (block.len < bytes_in) return error.FlashNextRunTooShort;
        const l: Layout = .of(h);
        var d: Draft = .{ .gen = @import("cuda_window_graph.zig").nextGen(), .stream = stream, .gpa = gpa, .cap = cap, .rows_cap = @max(rows, l.rows), .kv_nvfp4 = nvfp4, .kc = undefined, .vc = undefined, .ikc = undefined, .pooled = undefined, .streams = undefined, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = undefined, .spare = undefined, .host = undefined, .layout = l };
        d.kc = try cuda.DeviceBuffer.alloc(driver, sizes.kvBytesMode(cap, head_heads, nvfp4));
        errdefer d.kc.free();
        d.vc = try cuda.DeviceBuffer.alloc(driver, sizes.kvBytesMode(cap, head_heads, nvfp4));
        errdefer d.vc.free();
        d.ikc = try cuda.DeviceBuffer.alloc(driver, sizes.indexBytes(cap));
        errdefer d.ikc.free();
        d.pooled = try cuda.DeviceBuffer.alloc(driver, sizes.pooledBytes(cap));
        errdefer d.pooled.free();
        const Carve = struct {
            fn take(dr: *const cuda.Driver, p: *u64, n: usize) cuda.DeviceBuffer {
                const b: cuda.DeviceBuffer = .{ .d = dr, .ptr = p.*, .len = n, .borrowed = true };
                p.* += std.mem.alignForward(usize, n, 256);
                return b;
            }
        };
        var at = block.ptr;
        d.streams = Carve.take(driver, &at, d.rows_cap * wide * 2);
        d.out = Carve.take(driver, &at, wide * 2);
        d.logits = Carve.take(driver, &at, l.rows * vocab * 2);
        d.dlogits = Carve.take(driver, &at, draft_n * 2);
        d.best = Carve.take(driver, &at, bestBytes(l.rows));
        d.saved = Carve.take(driver, &at, d.layout.saved);
        if (late()) d.log = Carve.take(driver, &at, logBytes());
        const rec = recover_ssm_on and d.log != null;
        d.recover_ssm = rec;
        for (&d.spare) |*b| b.* = if (rec) .{ .d = driver, .ptr = 0, .len = 0, .borrowed = true } else Carve.take(driver, &at, d.layout.state);
        std.debug.assert(at - block.ptr == bytes_in);
        d.host = try gpa.alloc(u16, @max(l.rows * vocab, draft_n));
        errdefer gpa.free(d.host);
        d.best_pin = cuda.HostBuffer.alloc(driver, max_rows * 16) catch null;
        errdefer if (d.best_pin) |*p| p.free();
        errdefer cuda.completion.drain(driver, stream, "Flash Next draft fills did not drain before rollback");
        for ([_]cuda.DeviceBuffer{ d.kc, d.vc, d.ikc, d.pooled }) |b| try b.fill8(0, stream.handle);
        try stream.d.check(stream.d.api.cuMemsetD8Async(block.ptr, 0, bytes_in, stream.handle), "cuMemsetD8Async");
        d.point();
        return d;
    }

    /// The keep's history and projection rows in `saved`, and the end states into the spares.
    fn point(d: *Draft) void {
        var li: usize = 0;
        for (&d.keep.layers, 0..) |*lk, layer| {
            if (!wt.linearLayer(layer)) continue;
            lk.hist = d.saved.ptr + d.layout.hist_at + li * d.layout.conv;
            lk.proj = d.saved.ptr + d.layout.proj_at + li * d.layout.rows * d.layout.proj;
            if (d.log) |b| {
                lk.log = b.ptr + log_ctl_bytes + li * layer_log_bytes;
                lk.log_ctl = b.ptr;
            }
            li += 1;
        }
        d.aim();
    }

    /// Device bytes `initIn` takes from a run: every buffer but the head's cache, each on a 256-byte boundary.
    pub fn runBytes(draft_n: usize, rows: usize) usize {
        return bytes(0, draft_n, rows, pool_heads) + (7 + linear_n) * 256;
    }

    /// A pool lane's model heads: the pages hold the whole layer (one rank; cuda_lanes_load.zig refuses pages at --tp).
    const pool_heads: Heads = .full;

    /// A pool lane's head: its cache on `paged`'s pages after the model's layers, its buffers from `base`'s run.
    pub fn initIn(gpa: std.mem.Allocator, driver: *cuda.Driver, cap: usize, draft_n: usize, rows: usize, paged: *const pages.Paged, base: u64, len: usize) !Draft {
        return initInPooled(gpa, driver, cap, draft_n, rows, paged, base, len, null, null);
    }

    /// As `initIn`, optionally borrowing pooled `host_pool` and pinned `best_pin_pool` (V15.1 zero-gap lane reuse:
    /// avoids per-open/close `cuMemHostAlloc`/`cuMemFreeHost` driver lock stalls and host `mmap/munmap` churn).
    pub fn initInPooled(gpa: std.mem.Allocator, driver: *cuda.Driver, cap: usize, draft_n: usize, rows: usize, paged: *const pages.Paged, base: u64, len: usize, host_pool: ?[]u16, best_pin_pool: ?cuda.HostBuffer) !Draft {
        if (len < runBytes(draft_n, rows)) return error.FlashNextRunTooShort;
        var at = base;
        const Carve = struct {
            fn take(d: *const cuda.Driver, p: *u64, n: usize) cuda.DeviceBuffer {
                const b: cuda.DeviceBuffer = .{ .d = d, .ptr = p.*, .len = n, .borrowed = true };
                p.* += std.mem.alignForward(usize, n, 256);
                return b;
            }
            fn page(d: *const cuda.Driver, ptr: u64) cuda.DeviceBuffer {
                return .{ .d = d, .ptr = ptr, .len = 0, .borrowed = true };
            }
        };
        const head = wt.attn_n;
        const l: Layout = .of(pool_heads);
        var d: Draft = .{ .gen = @import("cuda_window_graph.zig").nextGen(), .gpa = gpa, .cap = cap, .rows_cap = @max(rows, l.rows), .kc = Carve.page(driver, paged.at(head, .key)), .vc = Carve.page(driver, paged.at(head, .value)), .ikc = Carve.page(driver, paged.at(head, .index)), .pooled = Carve.page(driver, paged.at(head, .pooled)), .pg = paged.pg(), .kv_nvfp4 = paged.kv_nvfp4, .pooled_lane = true, .streams = undefined, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = undefined, .host = undefined, .layout = l };
        d.streams = Carve.take(driver, &at, d.rows_cap * wide * 2);
        d.out = Carve.take(driver, &at, wide * 2);
        d.logits = Carve.take(driver, &at, l.rows * vocab * 2);
        d.dlogits = Carve.take(driver, &at, draft_n * 2);
        d.best = Carve.take(driver, &at, bestBytes(l.rows));
        d.saved = Carve.take(driver, &at, d.layout.saved);
        if (late()) d.log = Carve.take(driver, &at, logBytes());
        const rec = recover_ssm_on and d.log != null;
        d.recover_ssm = rec;
        for (&d.spare) |*b| b.* = if (rec) .{ .d = driver, .ptr = 0, .len = 0, .borrowed = true } else Carve.take(driver, &at, d.layout.state);
        std.debug.assert(at - base <= len);
        const need_host = @max(l.rows * vocab, draft_n);
        if (host_pool) |hp| if (hp.len == need_host) {
            d.host = hp;
            d.host_borrowed = true;
        } else {
            d.host = try gpa.alloc(u16, need_host);
        } else {
            d.host = try gpa.alloc(u16, need_host);
        }
        if (best_pin_pool) |bp| {
            d.best_pin = bp;
            d.best_pin_borrowed = true;
        } else {
            d.best_pin = cuda.HostBuffer.alloc(driver, max_rows * 16) catch null;
        }
        d.point();
        return d;
    }

    /// Each DeltaNet layer's window end state into its spare buffer (0 under RecoverSSM: zero spare writes).
    fn aim(d: *Draft) void {
        var li: usize = 0;
        for (&d.keep.layers, 0..) |*lk, layer| {
            if (!wt.linearLayer(layer)) continue;
            lk.state_out = if (d.recover_ssm) 0 else d.spare[li].ptr;
            li += 1;
        }
    }

    /// An open window kept whole: under RecoverSSM advances the ring journal (no swap); else swaps spares in.
    pub fn settle(d: *Draft, seq: *prompt.Seq) void {
        if (!d.open) return;
        if (d.recover_ssm) {
            d.keptLate(d.rows);
            d.open = false;
            return;
        }
        for (seq.state, &d.spare) |*a, *b| std.mem.swap(cuda.DeviceBuffer, a, b);
        d.aim();
        d.open = false;
        d.log_first = 0;
        d.pending = 0;
    }

    /// Whether this contiguous `Draft` can be recycled in-place for `(cap, draft_n, rows, h, nvfp4)` without reallocation.
    pub fn canReuse(d: *const Draft, cap: usize, draft_n: usize, rows: usize, h: Heads, nvfp4: bool) bool {
        if (d.pooled_lane or d.pg.pt != 0) return false;
        if (d.kv_nvfp4 != nvfp4) return false;
        const l: Layout = .of(h);
        if (!std.meta.eql(d.layout, l)) return false;
        const want_late = late();
        if ((d.log != null) != want_late) return false;
        if (d.recover_ssm != (recover_ssm_on and want_late)) return false;
        if (d.rows_cap < @max(rows, l.rows)) return false;
        if (d.dlogits.len < draft_n * 2) return false;
        if (d.host.len < @max(l.rows * vocab, draft_n)) return false;
        if (d.kc.len < sizes.kvBytesMode(cap, head_heads, nvfp4)) return false;
        if (d.vc.len < sizes.kvBytesMode(cap, head_heads, nvfp4)) return false;
        if (d.ikc.len < sizes.indexBytes(cap)) return false;
        if (d.pooled.len < sizes.pooledBytes(cap)) return false;
        return true;
    }

    /// Reset all logical cursors/metadata and async-zero active `[0..cap)` head caches on `stream` (FIFO-ordered, 0 sync).
    pub fn resetForReuse(d: *Draft, stream: cuda.Stream, cap: usize) !void {
        const kv_bytes = sizes.kvBytesMode(cap, head_heads, d.kv_nvfp4);
        const idx_bytes = sizes.indexBytes(cap);
        const pool_bytes = sizes.pooledBytes(cap);
        if (kv_bytes > d.kc.len or kv_bytes > d.vc.len or idx_bytes > d.ikc.len or pool_bytes > d.pooled.len) {
            return error.FlashNextRunTooShort;
        }
        d.gen = @import("cuda_window_graph.zig").nextGen();
        d.label = "unbound";
        d.head_k = 0;
        d.skip_logits = false;
        d.stream = stream;
        d.media = null;
        d.len = 0;
        d.drafted = 0;
        d.cap = cap;
        d.prompt_last = 0;
        d.open = false;
        d.log_first = 0;
        d.pending = 0;
        d.keep = .{};
        d.history = .{ 0, 0 };
        d.unused_history = .{ 0, 0 };
        d.fed0 = 0;
        d.rows = 0;
        d.best_ahead = false;
        d.best_queued = false;
        if (kv_bytes > 0) {
            try stream.d.check(stream.d.api.cuMemsetD8Async(d.kc.ptr, 0, kv_bytes, stream.handle), "cuMemsetD8Async");
            try stream.d.check(stream.d.api.cuMemsetD8Async(d.vc.ptr, 0, kv_bytes, stream.handle), "cuMemsetD8Async");
        }
        if (idx_bytes > 0) try stream.d.check(stream.d.api.cuMemsetD8Async(d.ikc.ptr, 0, idx_bytes, stream.handle), "cuMemsetD8Async");
        if (pool_bytes > 0) try stream.d.check(stream.d.api.cuMemsetD8Async(d.pooled.ptr, 0, pool_bytes, stream.handle), "cuMemsetD8Async");
        if (d.saved.len > 0) try stream.d.check(stream.d.api.cuMemsetD8Async(d.saved.ptr, 0, d.saved.len, stream.handle), "cuMemsetD8Async");
        if (d.log) |b| if (b.len >= log_ctl_bytes) {
            try stream.d.check(stream.d.api.cuMemsetD8Async(b.ptr, 0, log_ctl_bytes, stream.handle), "cuMemsetD8Async");
        };
        d.point();
    }

    /// Free all owned device/host buffers without draining `d.stream` (caller guarantees stream order or prior drain).
    pub fn deinitNoDrain(d: *Draft) void {
        if (d.best_pin) |*p| if (!d.best_pin_borrowed) p.free();
        if (!d.host_borrowed) d.gpa.free(d.host);
        for (&d.spare) |*b| b.free();
        if (d.log) |*b| b.free();
        d.saved.free();
        d.best.free();
        d.dlogits.free();
        d.logits.free();
        d.out.free();
        d.streams.free();
        d.pooled.free();
        d.ikc.free();
        d.vc.free();
        d.kc.free();
    }

    pub fn deinit(d: *Draft) void {
        if (d.stream) |stream| cuda.completion.drain(stream.d, stream, "Flash Next draft work did not drain before release");
        d.deinitNoDrain();
    }

    /// Drop the head's cache (a new prompt).
    pub fn reset(d: *Draft) void {
        d.len = 0;
        d.drafted = 0;
        d.rows = 0;
        d.log_first = 0;
        d.pending = 0;
    }
};

test "a draft at 65,536 tokens and 1,536-row chunks: the head's cache whole, saved rows and spares at the model's heads" {
    const cap = 65536;
    const rows = 1536;
    const draft_n = 32768;
    defer mtp.buffer_rows = mtp.base_rows;
    // the switch off sizes the shipped 32 rows; a load whose boot check runs, the pending-row log's 48
    const Size = struct { on: bool, w: usize, full: usize, half: usize, stream: usize };
    for ([_]Size{
        .{ .on = false, .w = 32, .full = 356_905_472, .half = 280_191_488, .stream = 1_395_069_440 },
        .{ .on = true, .w = 48, .full = 384_170_752, .half = 297_964_288, .stream = 1_412_842_240 },
    }) |s| {
        mtp.sizeWindow(s.on);
        try std.testing.expectEqual(s.w, Draft.Layout.of(.full).rows);
        // the head's cache: two KV heads of 256, 128 indexer keys a position, a pooled row a block of 4
        const head: usize = cap * (2 * 2 * 256 * 2 + 128 * 2) + cap / 4 * 128 * 2;
        // streams rows, the head's output row, a window's scores, the draft head's, best values and 64 candidates
        const buffers: usize = rows * 4 * 2560 * 2 + 4 * 2560 * 2 + s.w * 248320 * 2 + draft_n * 2 + s.w * 16 + s.w * 64 * 6;
        // saved: 36 conv windows, 36 layers' w projection rows, the n-gram tail and w n-gram rows; 36 spare states
        const tail: usize = 9 * 4 * 2560 * 2 + s.w * 4 * 2560 * 2;
        const full: usize = 36 * 3 * 10240 * 2 + 36 * s.w * 16480 * 2 + tail + 36 * 48 * 128 * 128 * 4;
        const half: usize = 36 * 3 * 5120 * 2 + 36 * s.w * 8240 * 2 + tail + 36 * 24 * 128 * 128 * 4;
        try std.testing.expectEqual(head + buffers + full, Draft.bytes(cap, draft_n, rows, .full));
        try std.testing.expectEqual(head + buffers + half, Draft.bytes(cap, draft_n, rows, .half));
        try std.testing.expectEqual(s.full, Draft.bytes(cap, draft_n, rows, .full));
        try std.testing.expectEqual(s.half, Draft.bytes(cap, draft_n, rows, .half));
        // with the stream's own caches at half the heads
        try std.testing.expectEqual(s.stream, sizes.seqBytes(cap, .half) + Draft.bytes(cap, draft_n, rows, .half));
    }
}

test "blank TF_FLASHNEXT_KEEP_LATE: unset, empty or whitespace-only text asks for nothing, 1 and 0 keep their meaning" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    const env = @import("sys").env;
    const name = "TF_FLASHNEXT_KEEP_LATE";
    const before = if (std.c.getenv(name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(name, v, 1);
            t.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    _ = env.unsetenv(name);
    try t.expectEqual(@as(?bool, null), Draft.lateWanted());
    for ([_][:0]const u8{ "", " ", "\t", " \t\r\n" }) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, v, 1));
        try t.expectEqual(@as(?bool, null), Draft.lateWanted());
    }
    for ([_][:0]const u8{ "1", "0" }, [_]?bool{ true, false }) |v, wanted| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, v, 1));
        try t.expectEqual(wanted, Draft.lateWanted());
    }
}

test "the saved pieces follow one another at the model's heads, and the spares hold its states" {
    defer mtp.buffer_rows = mtp.base_rows;
    // the shipped 32 rows' saved bytes with the switch off, the log's 48 rows' for a load whose boot check runs
    for ([_]bool{ false, true }, [_][2]usize{ .{ 41_021_440, 20_930_560 }, .{ 60_334_080, 30_750_720 } }) |on, saved| {
        mtp.sizeWindow(on);
        for ([_]Heads{ .full, .half }) |h| {
            const l = Draft.Layout.of(h);
            try std.testing.expectEqual(@as(usize, 36 * 3 * h.convDim() * 2), l.proj_at);
            try std.testing.expectEqual(l.proj_at + 36 * l.rows * h.projWidth() * 2, l.tail_at);
            try std.testing.expectEqual(l.tail_at + 9 * 4 * 2560 * 2, l.nrow_at);
            try std.testing.expectEqual(l.nrow_at + l.rows * 4 * 2560 * 2, l.saved);
            try std.testing.expectEqual(sizes.stateBytes(h), l.state);
            try std.testing.expect(l.heads.eql(h));
        }
        try std.testing.expectEqual(saved[0], Draft.Layout.of(.full).saved);
        try std.testing.expectEqual(saved[1], Draft.Layout.of(.half).saved);
    }
}

test "RecoverSSM layout drops spare states and shrinks saved projections to convDim" {
    const prev_late = Draft.late_on;
    const prev_rec = Draft.recover_ssm_on;
    defer {
        Draft.late_on = prev_late;
        Draft.recover_ssm_on = prev_rec;
    }
    Draft.late_on = true;
    Draft.recover_ssm_on = false;
    const legacy = Draft.Layout.of(.full);
    const legacy_parts = Draft.partsBytes(32768, 256, .full);
    Draft.recover_ssm_on = true;
    const rec = Draft.Layout.of(.full);
    const rec_parts = Draft.partsBytes(32768, 256, .full);
    try std.testing.expectEqual(@as(usize, 0), rec.state);
    try std.testing.expectEqual(Heads.full.convDim() * 2, rec.proj);
    try std.testing.expect(rec.saved < legacy.saved);
    try std.testing.expect(rec_parts + linear_n * legacy.state <= legacy_parts);
}

test "V15.1 Draft.deinit skips freeing borrowed host and pinned best_pin buffers" {
    const t = std.testing;
    var driver: cuda.Driver = undefined;
    const borrowed_host = try t.allocator.alloc(u16, 16);
    defer t.allocator.free(borrowed_host);
    var fake_pin_mem: [64]u8 align(16) = @splat(0);
    const none: cuda.DeviceBuffer = .{ .d = &driver, .ptr = 0, .len = 0, .borrowed = true };
    var d: Draft = .{
        .gen = 1,
        .gpa = t.allocator,
        .cap = 16,
        .rows_cap = 16,
        .kc = none,
        .vc = none,
        .ikc = none,
        .pooled = none,
        .streams = none,
        .out = none,
        .logits = none,
        .dlogits = none,
        .best = none,
        .saved = none,
        .layout = Draft.Layout.of(.full),
        .host = borrowed_host,
        .host_borrowed = true,
        .best_pin = .{ .d = &driver, .bytes = &fake_pin_mem },
        .best_pin_borrowed = true,
    };
    for (&d.spare) |*b| b.* = none;
    // Must not call driver.api.cuMemFreeHost (undefined) and must not double-free borrowed_host.
    d.deinit();
    try t.expectEqual(@as(usize, 16), borrowed_host.len);
}

test "V16.4-L3a Draft.canReuse, resetForReuse (fresh gen + async zero + clean state), and deinitNoDrain (0 syncs)" {
    const t = std.testing;
    const Mock = struct {
        var next_ptr: u64 = 0x100000;
        var allocs: usize = 0;
        var frees: usize = 0;
        var host_allocs: usize = 0;
        var host_frees: usize = 0;
        var memsets: usize = 0;
        var syncs: usize = 0;
        var last_memset_bytes: usize = 0;

        fn reset() void {
            next_ptr = 0x100000;
            allocs = 0;
            frees = 0;
            host_allocs = 0;
            host_frees = 0;
            memsets = 0;
            syncs = 0;
            last_memset_bytes = 0;
        }
        fn alloc(p: *u64, n: usize) callconv(.c) cuda.abi.Result {
            allocs += 1;
            p.* = next_ptr;
            next_ptr += std.mem.alignForward(usize, @max(n, 256), 256);
            return 0;
        }
        fn free(_: u64) callconv(.c) cuda.abi.Result {
            frees += 1;
            return 0;
        }
        fn hostAlloc(pp: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
            host_allocs += 1;
            pp.* = @ptrFromInt(0x800000 + host_allocs * 256);
            return 0;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
            host_frees += 1;
            return 0;
        }
        fn memsetD8Async(_: u64, _: u8, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            memsets += 1;
            last_memset_bytes = n;
            return 0;
        }
        fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            syncs += 1;
            return 0;
        }
    };

    Mock.reset();
    const prev_late = Draft.late_on;
    const prev_rec = Draft.recover_ssm_on;
    defer {
        Draft.late_on = prev_late;
        Draft.recover_ssm_on = prev_rec;
    }
    Draft.late_on = true;
    Draft.recover_ssm_on = true;

    var driver: cuda.Driver = undefined;
    driver.api.cuMemAlloc_v2 = Mock.alloc;
    driver.api.cuMemFree_v2 = Mock.free;
    driver.api.cuMemHostAlloc = Mock.hostAlloc;
    driver.api.cuMemFreeHost = Mock.hostFree;
    driver.api.cuMemsetD8Async = Mock.memsetD8Async;
    driver.api.cuStreamSynchronize = Mock.streamSync;
    const stream: cuda.Stream = .{ .d = &driver, .handle = @ptrFromInt(0xABCD) };

    const draft_n: usize = 1024;
    const rows: usize = mtp.bufferRows();
    var d = try Draft.initMode(t.allocator, &driver, stream, 512, draft_n, rows, .full, true);
    const allocs_init = Mock.allocs;
    const gen0 = d.gen;

    // Dirty every logical field to simulate a completed request before recycling.
    d.label = "req-dirty";
    d.head_k = 8;
    d.skip_logits = true;
    d.len = 321;
    d.drafted = 6;
    d.prompt_last = 0xDEAD;
    d.open = true;
    d.log_first = 12;
    d.pending = 4;
    d.history = .{ 111, 222 };
    d.unused_history = .{ 333, 444 };
    d.fed0 = 300;
    d.rows = 7;
    d.best_ahead = true;
    d.best_queued = true;

    // Eligibility checks: smaller/equal cap fits; larger cap, mismatched nvfp4, or mismatched heads rejected.
    try t.expect(d.canReuse(256, draft_n, rows, .full, true));
    try t.expect(d.canReuse(512, draft_n, rows, .full, true));
    try t.expect(!d.canReuse(516, draft_n, rows, .full, true));
    try t.expect(!d.canReuse(256, draft_n, rows, .full, false));
    try t.expect(!d.canReuse(256, draft_n, rows, .half, true));
    try t.expect(!d.canReuse(256, draft_n * 2, rows, .full, true));

    // Recycle in place for a smaller cap (256): 0 syncs, 0 allocs/frees, fresh gen, all cursors clean, 6 async memsets (kc,vc,ikc,pooled,saved,log_ctl).
    Mock.memsets = 0;
    try d.resetForReuse(stream, 256);
    try t.expectEqual(@as(usize, 0), Mock.syncs);
    try t.expectEqual(allocs_init, Mock.allocs);
    try t.expectEqual(@as(usize, 0), Mock.frees);
    try t.expectEqual(@as(usize, 6), Mock.memsets);
    try t.expect(d.gen != gen0);
    try t.expectEqualStrings("unbound", d.label);
    try t.expectEqual(@as(u8, 0), d.head_k);
    try t.expect(!d.skip_logits);
    try t.expectEqual(@as(usize, 0), d.len);
    try t.expectEqual(@as(usize, 0), d.drafted);
    try t.expectEqual(@as(usize, 256), d.cap);
    try t.expectEqual(@as(u64, 0), d.prompt_last);
    try t.expect(!d.open);
    try t.expectEqual(@as(u32, 0), d.log_first);
    try t.expectEqual(@as(u32, 0), d.pending);
    try t.expectEqual([2]i64{ 0, 0 }, d.history);
    try t.expectEqual([2]i64{ 0, 0 }, d.unused_history);
    try t.expectEqual(@as(usize, 0), d.fed0);
    try t.expectEqual(@as(usize, 0), d.rows);
    try t.expect(!d.best_ahead);
    try t.expect(!d.best_queued);
    try t.expectEqual(d.log.?.ptr, d.keep.layers[0].log_ctl);

    // Oversized resetForReuse refuses cleanly without mutating or crashing.
    try t.expectError(error.FlashNextRunTooShort, d.resetForReuse(stream, 1024));

    // deinitNoDrain frees every owned device + pinned host allocation with ZERO cuStreamSynchronize calls.
    d.deinitNoDrain();
    try t.expectEqual(@as(usize, 0), Mock.syncs);
    try t.expectEqual(allocs_init, Mock.frees);
    try t.expectEqual(Mock.host_allocs, Mock.host_frees);
}
