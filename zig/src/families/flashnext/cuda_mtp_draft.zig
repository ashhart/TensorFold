const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A drafting stream's state: the head's cache, a window's buffers and what a partly kept window rolls back to.

        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const batch = @import("cuda_batch.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const gdn = @import("cuda_gdn.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const pages = @import("cuda_pages.zig").NS(S);

        const dims = wt.dims;
        const streams = wt.streams;
        const wide = wt.wide;
        const outputBytes = @import("cuda_qsa_reuse.zig").NS(S).outputBytes;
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
        const topk_max = @import("cuda_mtp_draw.zig").NS(S).topk_max;
        /// best at `rows` window rows: [rows, 4] fp32 values, then candidates and columns.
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
        const sizes = @import("cuda_seq_bytes.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const kv_pieces = @import("core").kv_pool.pieces;

        /// One draft and its temperature-1 probability under the head.
        pub const Pick = struct { token: u32, prob: f64 };

        /// Per-draft acceptance history used only to decide whether the adaptive approximate QSA policy may reuse.
        pub const QsaAcceptance = struct {
            ema: f32 = 0,
            known: bool = false,

            pub fn observe(a: *QsaAcceptance, rows: usize, keep: usize) void {
                if (rows <= 1 or keep == 0 or keep > rows) return;
                const drafted = rows - 1;
                const accepted = @min(keep - 1, drafted);
                const observed = @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(drafted));
                a.ema = if (a.known) 0.5 * a.ema + 0.5 * observed else observed;
                a.known = true;
            }
        };

        /// A chain of drafts the head holds for the next window.
        pub const Chain = struct {
            tokens: [max_chain]u32 = undefined,
            probs: [max_chain]f64 = undefined,
            n: usize = 0,

            pub fn slice(c: *const Chain) []const u32 {
                return c.tokens[0..c.n];
            }
        };

        /// A sequence's head cache and the buffers a window needs.
        pub const Draft = struct {
            /// Its graphs' keys (cuda_window_graph.nextGen).
            gen: u64 = 0,
            label: []const u8 = "unbound",
            pooled_lane: bool = false,
            stream: ?cuda.Stream = null,
            media: ?@import("cuda_media.zig").NS(S).View = null,
            gpa: std.mem.Allocator,
            kc: cuda.DeviceBuffer,
            vc: cuda.DeviceBuffer,
            ikc: cuda.DeviceBuffer,
            /// Its pooled indexer keys [cap / 4, 128] bf16, for sparse attention.
            pooled: cuda.DeviceBuffer,
            /// The cache's pages (a pool lane's: its stream's, the layer after the model's), or contiguous.
            pg: @import("cuda_glue.zig").NS(S).Pg = .{},
            /// Entries the head's cache holds (Python mtp_len), the last `drafted` of them a chain's.
            len: usize = 0,
            drafted: usize = 0,
            qsa_acceptance: QsaAcceptance = .{},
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
            /// Where the saved n-gram tail and the window's n-gram rows are (in `saved`, or pieces of their own).
            saved_tail: u64 = 0,
            saved_nrow: u64 = 0,
            /// On pieces: each block of `streams`; no `logits`, a window's scores stay where its verify wrote them.
            stream_blocks: []u64 = &.{},
            logit_paged: bool = false,
            window_scores: u64 = 0,
            /// A window's DeltaNet end states when the pending-row log is off (swapped in when kept whole).
            spare: ?[linear_n]cuda.DeviceBuffer = null,
            /// Where `saved` holds each piece and how large the spares are, at the model's heads (its sequence's).
            layout: Layout,
            /// A window ran with the states written to `spare` and is not yet kept or rolled back.
            open: bool = false,
            /// Pending DeltaNet rows: a control word, then each layer's log.
            log: ?cuda.DeviceBuffer = null,
            log_first: u32 = 0,
            pending: u32 = 0,
            keep: batch.Keep = .{},
            /// --loop-adapter: the extra passes' DeltaNet slots' saved rows and spares (attachLoop); null: none.
            loop: ?@import("cuda_loop_draft.zig").NS(S).Extra = null,
            history: [2]i64 = .{ 0, 0 },
            unused_history: [2]i64 = .{ 0, 0 },
            fed0: usize = 0,
            rows: usize = 0,
            ids: [max_rows]u32 = undefined,
            /// The scores a sampled draw reads on the host (a window's rows, or the draft head's row).
            host: []u16,
            best_host: [max_rows * 4]f32 = undefined,
            /// TF_FLASHNEXT_GRAPH_TAIL: set before verify when the next draws reduce the window's rows to their best.
            best_ahead: bool = false,
            /// TF_FLASHNEXT_GRAPH_TAIL: the verify queued that reduction after its pass, so draws skips its own.
            best_queued: bool = false,

            /// `saved`'s pieces and the spares' size at the model's heads.
            pub const Layout = struct {
                heads: Heads,
                /// The window rows it holds, the load's mtp.bufferRows().
                rows: usize,
                conv: usize,
                proj: usize,
                hist_at: usize = 0,
                proj_at: usize,
                tail_at: usize,
                /// The window's n-gram rows (the pass's ple_nrow), saved for a rollback.
                nrow_at: usize,
                saved: usize,
                state: usize,

                pub fn of(h: Heads) Layout {
                    const rows = mtp.bufferRows();
                    const conv = sizes.convBytes(h);
                    const proj = h.projWidth() * 2;
                    const proj_at = linear_n * conv;
                    const tail_at = proj_at + linear_n * rows * proj;
                    const nrow_at = tail_at + ple_tail_n * wide * 2;
                    return .{ .heads = h, .rows = rows, .conv = conv, .proj = proj, .proj_at = proj_at, .tail_at = tail_at, .nrow_at = nrow_at, .saved = nrow_at + rows * wide * 2, .state = sizes.stateBytes(h) };
                }
            };

            /// The head's own cache: its layer is whole on every rank.
            const head_heads: Heads = .full;

            /// Device bytes `init(cap, draft_n, rows, h)` allocates: the head's cache at full KV rows, the rest at `h`.
            pub fn bytes(cap: usize, draft_n: usize, rows: usize, h: Heads) usize {
                const l = Layout.of(h);
                const head = 2 * sizes.kvBytes(cap, head_heads) + sizes.indexBytes(cap) + sizes.pooledBytes(cap);
                const state_buf = if (late()) logBytes() else linear_n * l.state;
                return head + @max(rows, l.rows) * wide * 2 + outputBytes() + l.rows * vocab * 2 + draft_n * 2 + bestBytes(l.rows) + l.saved + state_buf;
            }

            /// Drafting streams keep a partly kept window's DeltaNet rows pending.
            pub var late_on: bool = false;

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

            /// A partly kept window's rows join the pending ones.
            pub fn keptLate(d: *Draft, kept: usize) void {
                if (d.pending > batch.late_store) {
                    d.log_first = @intCast((d.log_first + d.pending) % batch.late_rows);
                    d.pending = @intCast(kept);
                } else d.pending += @intCast(kept);
            }

            fn allocSpares(driver: *cuda.Driver, state_bytes: usize) ![linear_n]cuda.DeviceBuffer {
                var sp: [linear_n]cuda.DeviceBuffer = undefined;
                var made: usize = 0;
                errdefer for (sp[0..made]) |*b| b.free();
                while (made < linear_n) : (made += 1) sp[made] = try cuda.DeviceBuffer.alloc(driver, state_bytes);
                return sp;
            }

            /// A head cache of `cap` entries; `rows` the widest prompt chunk.
            pub fn init(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, cap: usize, draft_n: usize, rows: usize, h: Heads) !Draft {
                const l: Layout = .of(h);
                var d: Draft = .{ .gen = @import("cuda_window_graph.zig").NS(S).nextGen(), .stream = stream, .gpa = gpa, .cap = cap, .rows_cap = @max(rows, l.rows), .kc = undefined, .vc = undefined, .ikc = undefined, .pooled = undefined, .streams = undefined, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = undefined, .host = undefined, .layout = l };
                d.kc = try cuda.DeviceBuffer.alloc(driver, sizes.kvBytes(cap, head_heads));
                errdefer d.kc.free();
                d.vc = try cuda.DeviceBuffer.alloc(driver, sizes.kvBytes(cap, head_heads));
                errdefer d.vc.free();
                d.ikc = try cuda.DeviceBuffer.alloc(driver, sizes.indexBytes(cap));
                errdefer d.ikc.free();
                d.pooled = try cuda.DeviceBuffer.alloc(driver, sizes.pooledBytes(cap));
                errdefer d.pooled.free();
                d.streams = try cuda.DeviceBuffer.alloc(driver, d.rows_cap * wide * 2);
                errdefer d.streams.free();
                d.out = try cuda.DeviceBuffer.alloc(driver, outputBytes());
                errdefer d.out.free();
                d.logits = try cuda.DeviceBuffer.alloc(driver, l.rows * vocab * 2);
                errdefer d.logits.free();
                d.dlogits = try cuda.DeviceBuffer.alloc(driver, draft_n * 2);
                errdefer d.dlogits.free();
                d.best = try cuda.DeviceBuffer.alloc(driver, bestBytes(l.rows));
                errdefer d.best.free();
                d.saved = try cuda.DeviceBuffer.alloc(driver, d.layout.saved);
                errdefer d.saved.free();
                if (late()) d.log = try cuda.DeviceBuffer.alloc(driver, logBytes()) else d.spare = try allocSpares(driver, d.layout.state);
                errdefer if (d.log) |*b| b.free();
                errdefer if (d.spare) |*sp| for (sp) |*b| b.free();
                d.host = try gpa.alloc(u16, @max(l.rows * vocab, draft_n));
                errdefer gpa.free(d.host);
                d.point();
                return d;
            }

            /// Device bytes `initVerifyOnly` allocates for an external drafter (verify/rollback buffers only).
            pub fn verifyOnlyBytes(h: Heads) usize {
                const l = Layout.of(h);
                const state_buf = if (late()) logBytes() else linear_n * l.state;
                return l.rows * vocab * 2 + bestBytes(l.rows) + l.saved + state_buf;
            }

            /// Verify + GDN/QSA rollback state for an external drafter (no embedded MTP KV cache or streams).
            pub fn initVerifyOnly(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, cap: usize, h: Heads) !Draft {
                const l: Layout = .of(h);
                const empty: cuda.DeviceBuffer = .{ .d = driver, .ptr = 0, .len = 0, .borrowed = true };
                var d: Draft = .{ .gen = @import("cuda_window_graph.zig").NS(S).nextGen(), .stream = stream, .gpa = gpa, .cap = cap, .rows_cap = l.rows, .kc = empty, .vc = empty, .ikc = empty, .pooled = empty, .streams = empty, .out = empty, .logits = undefined, .dlogits = empty, .best = undefined, .saved = undefined, .host = undefined, .layout = l };
                d.logits = try cuda.DeviceBuffer.alloc(driver, l.rows * vocab * 2);
                errdefer d.logits.free();
                d.best = try cuda.DeviceBuffer.alloc(driver, bestBytes(l.rows));
                errdefer d.best.free();
                d.saved = try cuda.DeviceBuffer.alloc(driver, d.layout.saved);
                errdefer d.saved.free();
                if (late()) d.log = try cuda.DeviceBuffer.alloc(driver, logBytes()) else d.spare = try allocSpares(driver, d.layout.state);
                errdefer if (d.log) |*b| b.free();
                errdefer if (d.spare) |*sp| for (sp) |*b| b.free();
                d.host = try gpa.alloc(u16, l.rows * vocab);
                errdefer gpa.free(d.host);
                d.point();
                return d;
            }

            /// The fixed-size buffers of a draft in one block (initParts).
            pub fn partsBytes(draft_n: usize, rows: usize, h: Heads) usize {
                const a = std.mem.alignForward;
                const l = Layout.of(h);
                const rows_cap = @max(rows, l.rows);
                var n: usize = 0;
                for ([_]usize{ rows_cap * wide * 2, outputBytes(), l.rows * vocab * 2, draft_n * 2, bestBytes(l.rows), l.saved, if (late()) logBytes() else 0 }) |x| n += a(usize, x, 256);
                return n + if (late()) 0 else linear_n * a(usize, l.state, 256);
            }

            fn carve(dr: *const cuda.Driver, p: *u64, n: usize) cuda.DeviceBuffer {
                const b: cuda.DeviceBuffer = .{ .d = dr, .ptr = p.*, .len = n, .borrowed = true };
                p.* += std.mem.alignForward(usize, n, 256);
                return b;
            }

            fn carveFixed(d: *Draft, driver: *const cuda.Driver, at: *u64, draft_n: usize) void {
                d.streams = carve(driver, at, d.rows_cap * wide * 2);
                d.out = carve(driver, at, outputBytes());
                d.logits = carve(driver, at, d.layout.rows * vocab * 2);
                d.dlogits = carve(driver, at, draft_n * 2);
                d.best = carve(driver, at, bestBytes(d.layout.rows));
                d.saved = carve(driver, at, d.layout.saved);
                if (late()) d.log = carve(driver, at, logBytes()) else {
                    var sp: [linear_n]cuda.DeviceBuffer = undefined;
                    for (&sp) |*b| b.* = carve(driver, at, d.layout.state);
                    d.spare = sp;
                }
            }

            /// init's draft whose fixed-size buffers are zeroed views of `block`.
            pub fn initParts(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, cap: usize, draft_n: usize, rows: usize, h: Heads, block: cuda.DeviceBuffer) !Draft {
                const bytes_in = partsBytes(draft_n, rows, h);
                if (block.len < bytes_in) return error.FlashNextRunTooShort;
                const l: Layout = .of(h);
                var d: Draft = .{ .gen = @import("cuda_window_graph.zig").NS(S).nextGen(), .stream = stream, .gpa = gpa, .cap = cap, .rows_cap = @max(rows, l.rows), .kc = undefined, .vc = undefined, .ikc = undefined, .pooled = undefined, .streams = undefined, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = undefined, .host = undefined, .layout = l };
                d.kc = try cuda.DeviceBuffer.alloc(driver, sizes.kvBytes(cap, head_heads));
                errdefer d.kc.free();
                d.vc = try cuda.DeviceBuffer.alloc(driver, sizes.kvBytes(cap, head_heads));
                errdefer d.vc.free();
                d.ikc = try cuda.DeviceBuffer.alloc(driver, sizes.indexBytes(cap));
                errdefer d.ikc.free();
                d.pooled = try cuda.DeviceBuffer.alloc(driver, sizes.pooledBytes(cap));
                errdefer d.pooled.free();
                var at = block.ptr;
                d.carveFixed(driver, &at, draft_n);
                std.debug.assert(at - block.ptr == bytes_in);
                d.host = try gpa.alloc(u16, @max(l.rows * vocab, draft_n));
                errdefer gpa.free(d.host);
                errdefer cuda.completion.drain(driver, stream, "Flash Next draft fills did not drain before rollback");
                try stream.d.check(stream.d.api.cuMemsetD8Async(block.ptr, 0, bytes_in, stream.handle), "cuMemsetD8Async");
                d.point();
                return d;
            }

            /// The keep's history and projection rows in `saved`, and the end states into the spares.
            pub fn point(d: *Draft) void {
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
                d.saved_tail = d.saved.ptr + d.layout.tail_at;
                d.saved_nrow = d.saved.ptr + d.layout.nrow_at;
                d.aim();
            }

            /// A pool lane's draft pieces in initPieces' order; streams in blocks of max_rows rows, no logits.
            pub fn pieceSizes(gpa: std.mem.Allocator, out: *std.ArrayList(u64), draft_n: usize, rows: usize) !void {
                const l = Layout.of(pool_heads);
                if (!late()) try out.appendNTimes(gpa, l.state, linear_n); // spares
                try out.appendNTimes(gpa, l.conv, linear_n); // saved conv windows
                try out.appendNTimes(gpa, max_rows * l.proj, linear_n); // saved projection rows
                // saved n-gram tail and rows, the head's output row, the draft head's scores, best values
                try out.appendSlice(gpa, &.{ l.nrow_at - l.tail_at, l.saved - l.nrow_at, outputBytes(), draft_n * 2, bestBytes(l.rows) });
                if (late()) {
                    try out.append(gpa, log_ctl_bytes); // the pending-row log's control word, then each layer's log
                    try out.appendNTimes(gpa, layer_log_bytes, linear_n);
                }
                try streamRows(rows).sizes(gpa, out);
            }

            /// Rows [at, at + m) of a paged draft's streams into the pass's s.h, which the head piece reads first.
            pub fn gatherStreams(d: *const Draft, p: anytype, at: usize, m: usize) !void {
                const placed: kv_pieces.Placed = .{ .bases = d.stream_blocks, .rows = streamRows(d.rows_cap), .from = @intCast(at) };
                var i: u32 = 0;
                while (i < m) {
                    const x = placed.next(i, @intCast(m));
                    try p.copy(p.s.h + i * wide * 2, x.addr, x.rows * wide * 2);
                    i += x.rows;
                }
            }

            /// `streams` read through pages by row: blocks of max_rows rows, so a window's rows are block 0's.
            pub fn streamRows(rows: usize) kv_pieces.Rows {
                return .{ .rows = @intCast(@max(rows, max_rows)), .block = max_rows, .row = wide * 2 };
            }

            /// Where row `i` of `streams` is: in its block on pieces, else past the buffer's start.
            pub fn streamAt(d: *const Draft, i: usize) u64 {
                if (d.stream_blocks.len == 0) return d.streams.ptr + i * wide * 2;
                return streamRows(d.rows_cap).at(d.stream_blocks, @intCast(i));
            }

            /// A lone window's scores: its own buffer; on pieces none, so only verifyIn/verifyMany score it.
            pub fn windowScores(d: *const Draft) error{FlashNextPagedDraftVerify}!u64 {
                return if (d.logit_paged) error.FlashNextPagedDraftVerify else d.logits.ptr;
            }

            /// A pool lane's head on pieces: its cache on `paged`'s pages, `at` the addresses of pieceSizes' pieces.
            pub fn initPieces(gpa: std.mem.Allocator, driver: *cuda.Driver, cap: usize, draft_n: usize, rows: usize, paged: *const pages.Paged, at: []const u64) !Draft {
                const l = Layout.of(pool_heads);
                const n = linear_n;
                const sp_n: usize = if (late()) 0 else n;
                const base = sp_n + 2 * n;
                const own = base + 5 + if (late()) 1 + n else 0;
                const blocks = streamRows(rows).blocks();
                if (at.len != own + blocks) return error.FlashNextRunTooShort;
                const B = struct {
                    fn of(dr: *const cuda.Driver, ptr: u64, len: usize) cuda.DeviceBuffer {
                        return .{ .d = dr, .ptr = ptr, .len = len, .borrowed = true };
                    }
                };
                const head = wt.attn_n;
                const rows_cap = @max(rows, max_rows);
                const stream_at = at[own..][0..blocks];
                // streams: block 0 (a window's rows, max_rows of them); logits: none
                var d: Draft = .{ .gen = @import("cuda_window_graph.zig").NS(S).nextGen(), .gpa = gpa, .cap = cap, .rows_cap = rows_cap, .kc = B.of(driver, paged.at(head, .key), 0), .vc = B.of(driver, paged.at(head, .value), 0), .ikc = B.of(driver, paged.at(head, .index), 0), .pooled = B.of(driver, paged.at(head, .pooled), 0), .pg = paged.pg(), .pooled_lane = true, .streams = B.of(driver, stream_at[0], max_rows * wide * 2), .out = undefined, .logits = B.of(driver, 0, 0), .dlogits = undefined, .best = undefined, .saved = B.of(driver, 0, 0), .host = undefined, .layout = l };
                if (!late()) {
                    var sp: [linear_n]cuda.DeviceBuffer = undefined;
                    for (&sp, at[0..n]) |*b, ptr| b.* = B.of(driver, ptr, l.state);
                    d.spare = sp;
                }
                d.saved_tail = at[base];
                d.saved_nrow = at[base + 1];
                d.out = B.of(driver, at[base + 2], outputBytes());
                d.dlogits = B.of(driver, at[base + 3], draft_n * 2);
                d.best = B.of(driver, at[base + 4], bestBytes(l.rows));
                if (late()) d.log = B.of(driver, at[base + 5], log_ctl_bytes);
                var li: usize = 0;
                for (&d.keep.layers, 0..) |*lk, layer| {
                    if (!wt.linearLayer(layer)) continue;
                    lk.hist = at[sp_n + li];
                    lk.proj = at[sp_n + n + li];
                    if (d.log) |b| {
                        lk.log = at[base + 6 + li];
                        lk.log_ctl = b.ptr;
                    }
                    li += 1;
                }
                d.stream_blocks = try gpa.dupe(u64, stream_at);
                errdefer gpa.free(d.stream_blocks);
                d.logit_paged = true;
                d.host = try gpa.alloc(u16, @max(max_rows * vocab, draft_n));
                d.aim();
                return d;
            }

            /// Device bytes `initIn` takes from a run: every buffer but the head's cache, each on a 256-byte boundary.
            pub fn runBytes(draft_n: usize, rows: usize) usize {
                return bytes(0, draft_n, rows, pool_heads) + (7 + if (late()) @as(usize, 0) else linear_n) * 256;
            }

            /// A pool lane's model heads: the pages hold the whole layer.
            const pool_heads: Heads = .full;

            /// A pool lane's head: its cache on `paged`'s pages, buffers from `base`.
            pub fn initIn(gpa: std.mem.Allocator, driver: *cuda.Driver, cap: usize, draft_n: usize, rows: usize, paged: *const pages.Paged, base: u64, len: usize) !Draft {
                if (len < runBytes(draft_n, rows)) return error.FlashNextRunTooShort;
                var at = base;
                const page = struct {
                    fn of(dr: *const cuda.Driver, ptr: u64) cuda.DeviceBuffer {
                        return .{ .d = dr, .ptr = ptr, .len = 0, .borrowed = true };
                    }
                }.of;
                const head = wt.attn_n;
                const l: Layout = .of(pool_heads);
                var d: Draft = .{ .gen = @import("cuda_window_graph.zig").NS(S).nextGen(), .gpa = gpa, .cap = cap, .rows_cap = @max(rows, l.rows), .kc = page(driver, paged.at(head, .key)), .vc = page(driver, paged.at(head, .value)), .ikc = page(driver, paged.at(head, .index)), .pooled = page(driver, paged.at(head, .pooled)), .pg = paged.pg(), .pooled_lane = true, .streams = undefined, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = undefined, .host = undefined, .layout = l };
                d.carveFixed(driver, &at, draft_n);
                std.debug.assert(at - base <= len);
                d.host = try gpa.alloc(u16, @max(l.rows * vocab, draft_n));
                d.point();
                return d;
            }

            /// Each DeltaNet layer's window end state: 0 with a log (ReplaySSM skips state_out), else its spare buffer.
            fn aim(d: *Draft) void {
                var li: usize = 0;
                for (&d.keep.layers, 0..) |*lk, layer| {
                    if (!wt.linearLayer(layer)) continue;
                    lk.state_out = if (d.log != null) 0 else d.spare.?[li].ptr;
                    li += 1;
                }
            }

            /// Open window kept whole: logged streams stay pending (ReplaySSM); else swap spares.
            pub fn settle(d: *Draft, seq: *prompt.Seq) void {
                if (!d.open) return;
                if (d.log != null) {
                    if (d.rows == 1) {
                        d.log_first = 0;
                        d.pending = 0;
                    } else d.keptLate(d.rows);
                    if (d.loop) |*x| x.settle(seq);
                    d.open = false;
                    return;
                }
                for (seq.state[0..linear_n], &d.spare.?) |*a, *b| std.mem.swap(cuda.DeviceBuffer, a, b);
                d.aim();
                if (d.loop) |*x| x.settle(seq);
                d.open = false;
                d.log_first = 0;
                d.pending = 0;
            }

            /// --loop-adapter: extra slots roll back like model slots, each with its own log under control.
            pub fn attachLoop(d: *Draft, driver: *const cuda.Driver, stream: cuda.Stream, lp: anytype) !void {
                if (d.loop != null) return error.LoopAdapterDraft;
                d.loop = try @import("cuda_loop_draft.zig").NS(S).Extra.init(d.gpa, driver, stream, lp, d.layout, if (d.log) |b| b.ptr else 0);
                d.keep.loop = d.loop.?.keeps;
            }

            pub fn deinit(d: *Draft) void {
                if (d.stream) |stream| cuda.completion.drain(stream.d, stream, "Flash Next draft work did not drain before release");
                d.gpa.free(d.host);
                if (d.loop) |*x| x.deinit(d.gpa);
                if (d.stream_blocks.len > 0) d.gpa.free(d.stream_blocks);
                if (d.spare) |*sp| for (sp) |*b| b.free();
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

            /// Drop the head's cache (a new prompt).
            pub fn reset(d: *Draft) void {
                d.len = 0;
                d.drafted = 0;
                d.qsa_acceptance = .{};
                d.rows = 0;
                d.open = false;
                d.log_first = 0;
                d.pending = 0;
            }
        };

        test "Qwen4 MTP QSA acceptance history is per draft, bounded and resettable" {
            var a: QsaAcceptance = .{};
            a.observe(1, 1); // a no-draft window carries no acceptance sample
            try std.testing.expect(!a.known);
            a.observe(5, 3); // two of four draft tokens accepted
            try std.testing.expect(a.known);
            try std.testing.expectEqual(@as(f32, 0.5), a.ema);
            a.observe(5, 5); // full acceptance, half-weight EMA
            try std.testing.expectEqual(@as(f32, 0.75), a.ema);
            a = .{}; // Draft.reset uses the same value reset on request reuse
            try std.testing.expect(!a.known);
            try std.testing.expectEqual(@as(f32, 0), a.ema);
        }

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
                // streams rows, the head's output row, scores, best values and candidates
                const buffers: usize = rows * 4 * 2560 * 2 + 4 * 2560 * 2 + s.w * 248320 * 2 + draft_n * 2 + s.w * 16 + s.w * 64 * 6;
                // saved: 36 conv windows, 36 w projection rows, the n-gram tail, 36 states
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
    };
}
