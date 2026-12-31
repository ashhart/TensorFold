const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Flash Next prompt states for the shared prompt cache.

        const std = @import("std");
        const cuda = @import("cuda");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const Draft = @import("cuda_mtp_draft.zig").NS(S).Draft;
        const pages = @import("cuda_pages.zig").NS(S);
        const sizes = @import("cuda_seq_bytes.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;

        pub const index_row = wt.index_dim * 2;
        pub const qsa_int8_row = @import("cuda_qsa_int8.zig").NS(S).block_bytes;
        const tail_bytes = wt.ple_tail_n * wt.wide * 2;
        /// The MTP head's cache: its own layer, whole on every rank.
        const head_heads: Heads = .full;

        /// The prompt cache's ladder: tokens between rungs, and the most it keeps under one history mark.
        pub const ladder = .{ .tokens = 8192, .most = 4 };

        /// A state's shape for its disk image (cuda_disk.zig, one rank, the whole layer): layer counts and bytes a row.
        pub const shape = .{ .linear = wt.linear_n, .attn = wt.attn_n, .conv = sizes.convBytes(.full), .state = sizes.stateBytes(.full), .kv_row = Heads.full.kvRow(), .index_row = index_row, .ratio = wt.index_ratio, .tail = tail_bytes };

        /// One attention cache's first `at` key, value, indexer-key and pooled rows (`pooled_row` bytes/block).
        fn attnBytesFor(at: usize, h: Heads, pooled_row: usize) usize {
            return at * (2 * h.kvRow() + index_row) + at / wt.index_ratio * pooled_row;
        }

        fn attnBytes(at: usize, h: Heads) usize {
            return attnBytesFor(at, h, index_row);
        }

        /// Device bytes a state at the model's heads after `at` tokens takes.
        pub fn bytes(at: usize, head: bool, h: Heads) usize {
            return bytesOf(at, head, h, no_extra);
        }

        /// --loop-adapter's extra DeltaNet and attention slots a sequence holds past linear_n and attn_n (Loop.slots).
        pub const Extra = [2]usize;
        pub const no_extra: Extra = .{ 0, 0 };

        /// Slots `seq` holds past model layers: extra passes states and caches (none without adapter).
        pub fn extraOf(seq: *const prompt.Seq) Extra {
            return .{ seq.conv.len -| wt.linear_n, seq.kc.len -| wt.attn_n };
        }

        /// Live pooled indexer stride: 160 B/block (non-paged INT8-g16) or 256 B/block (BF16 / paged).
        pub fn pooledRowOf(seq: *const prompt.Seq) usize {
            return if (seq.qsa_int8 and seq.paged == null) qsa_int8_row else index_row;
        }

        /// `bytesOf` with explicit pooled block width (160 INT8-g16 or 256 BF16); MTP head keeps BF16.
        pub fn bytesFor(at: usize, head: bool, h: Heads, x: Extra, pooled_row: usize) usize {
            const own = (wt.linear_n + x[0]) * (sizes.convBytes(h) + sizes.stateBytes(h)) + (wt.attn_n + x[1]) * attnBytesFor(at, h, pooled_row) + tail_bytes;
            return own + if (head) attnBytes(at, head_heads) else 0;
        }

        /// `bytes` with `x` extra slots: DeltaNet conv window + state, attention rows.
        pub fn bytesOf(at: usize, head: bool, h: Heads, x: Extra) usize {
            return bytesFor(at, head, h, x, index_row);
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
            /// Extra pass slots past model layers (--loop-adapter): matching sequence only; no disk.
            extra: Extra = no_extra,
            /// Pooled block width in `buf`: 160 (non-paged INT8-g16) or 256 (BF16 / paged).
            pooled_row: usize = index_row,
            /// True when pooled blocks hold INT8-g16 records (kept RAM-only, never mixed with BF16).
            qsa_int8: bool = false,
            /// External DFlash2 sliding-window K/V rings saved at `at` (null when DFlash2 is inactive).
            dflash_buf: ?cuda.DeviceBuffer = null,
            dflash_from: u64 = 0,
            dflash_end: u64 = 0,
        };

        /// Where a kept state's pieces sit in its buffer (move's order).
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
            /// Linear layer li's DeltaNet state.
            pub fn state(li: usize) u64 {
                return wt.linear_n * conv_bytes + li * state_bytes;
            }
            /// The n-gram tail of a state after `n` tokens for pooled block width `pooled_row` (160 or 256).
            pub fn tailFor(n: usize, pooled_row: usize) u64 {
                return wt.linear_n * (conv_bytes + state_bytes) + wt.attn_n * attnBytesFor(n, .full, pooled_row);
            }
            /// The n-gram tail of a state after `n` tokens (after every attention cache's rows).
            pub fn tail(n: usize) u64 {
                return tailFor(n, index_row);
            }
        };

        const Way = enum { save, restore, rows };

        /// A piece `move` copies: `layers` buffers of `n` bytes.
        pub const Piece = struct { layers: usize, n: usize, row: usize = 0, per: usize = 1 };

        /// `move`'s pieces in order at `at` and the model's heads.
        pub const Order = struct { p: [11]Piece, len: usize };

        pub fn order(at: usize, head: bool, h: Heads) Order {
            return orderOf(at, head, h, no_extra);
        }

        /// `order` with `x` extra slots and model pooled block width `pooled_row` (head keeps BF16).
        pub fn orderFor(at: usize, head: bool, h: Heads, x: Extra, pooled_row: usize) Order {
            var o: [11]Piece = undefined;
            o[0] = .{ .layers = wt.linear_n + x[0], .n = sizes.convBytes(h) };
            o[1] = .{ .layers = wt.linear_n + x[0], .n = sizes.stateBytes(h) };
            o[2..6].* = attnOrder(wt.attn_n + x[1], at, h, pooled_row);
            o[6] = .{ .layers = 1, .n = tail_bytes };
            if (head) o[7..11].* = attnOrder(1, at, head_heads, index_row);
            return .{ .p = o, .len = if (head) 11 else 7 };
        }

        /// `order` with `x` extra slots, each after its kind's own layers in slice order (the same bytes at none).
        pub fn orderOf(at: usize, head: bool, h: Heads, x: Extra) Order {
            return orderFor(at, head, h, x, index_row);
        }

        /// An attention cache's pieces for `at` rows: complete pooled blocks only.
        fn attnOrder(layers: usize, at: usize, h: Heads, pooled_row: usize) [4]Piece {
            return .{
                .{ .layers = layers, .n = at * h.kvRow(), .row = h.kvRow() },
                .{ .layers = layers, .n = at * h.kvRow(), .row = h.kvRow() },
                .{ .layers = layers, .n = at * index_row, .row = index_row },
                .{ .layers = layers, .n = at / wt.index_ratio * pooled_row, .row = pooled_row, .per = wt.index_ratio },
            };
        }

        const W = @import("core").state_walk.Device;
        const max_passes = @import("loop_adapter.zig").max_passes;

        /// A state's parts at most: every layer of the 11 pieces `order` names, each model layer once a pass at most.
        const max_parts = max_passes * (2 * wt.linear_n + 4 * wt.attn_n) + 1 + 4;

        /// The sequence's pieces (the head's too, with `d`) as walk parts in `orderOf`'s order, `of[k]` part k's piece.
        fn parts(seq: *prompt.Seq, d: ?*Draft, at: usize, out: *[max_parts]W.Part, of: *[max_parts]u8) ![]const W.Part {
            const x = extraOf(seq);
            // the extra passes' caches are contiguous slices only (paging is refused beside the adapter)
            if (x[1] != 0 and seq.paged != null) return error.SnapShape;
            const pooled_row = pooledRowOf(seq);
            const o = orderFor(at, d != null, seq.heads, x, pooled_row);
            var bufs: [11][]cuda.DeviceBuffer = undefined;
            bufs[0..7].* = .{ seq.conv, seq.state, seq.kc, seq.vc, seq.ikc, seq.pooled, (&seq.tail)[0..1] };
            if (d) |h| bufs[7..11].* = .{ (&h.kc)[0..1], (&h.vc)[0..1], (&h.ikc)[0..1], (&h.pooled)[0..1] };
            var n: usize = 0;
            for (o.p[0..o.len], bufs[0..o.len], 0..) |p, layers, pi| {
                if (layers.len != p.layers) return error.SnapShape;
                for (layers, 0..) |b, layer| {
                    if (p.n == 0) continue;
                    if (n == out.len) return error.SnapShape;
                    of[n] = @intCast(pi);
                    // the model's caches on the stream's pages; the head's too in a pool lane
                    const head = pi >= 7 and d != null and d.?.pg.pt != 0;
                    if ((pi >= 2 and pi < 6) or head) if (seq.paged) |*pg| {
                        const part: pages.Part = @fromBackingInt(@intCast(if (head) pi - 7 else pi - 2));
                        const row = pages.rowBytes(part);
                        if (row != p.row) return error.SnapShape;
                        const span = pages.rows(part, pg.tokens) * row;
                        const live = pg.at(if (head) wt.attn_n else layer, part);
                        out[n] = .{ .live = live, .len = p.n, .span = span, .page = pages.pageBytesOf(pg.tokens, pg.layers) };
                        n += 1;
                        continue;
                    };
                    out[n] = .{ .live = b.ptr, .len = p.n };
                    n += 1;
                }
            }
            return out[0..n];
        }

        /// Whether `.rows` passes over piece `pi`: the DeltaNet conv windows and states and the n-gram tail.
        fn notRows(pi: u8) bool {
            return pi < 2 or pi == 6;
        }

        /// The parts to or from the buffer at `base` on `stream`.
        fn move(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, base: u64, at: usize, way: Way) !void {
            var store: [max_parts]W.Part = undefined;
            var of: [max_parts]u8 = undefined;
            const ps = try parts(seq, d, at, &store, &of);
            std.debug.assert(W.total(ps) == bytesFor(at, d != null, seq.heads, extraOf(seq), pooledRowOf(seq)));
            const ids: []const u32 = if (seq.paged) |*pg| pg.ids else &.{};
            const c: Copy = .{ .s = stream, .out = way != .restore };
            if (way != .rows) return W.each(ps, ids, .{ .base = base }, c, Copy.run);
            var off: u64 = 0;
            for (ps, of[0..ps.len]) |p, pi| {
                if (!notRows(pi)) try W.each((&p)[0..1], ids, .{ .base = base + off }, c, Copy.run);
                off += p.len;
            }
        }

        /// The walk's hook: `out` copies live to kept (save, rows), else kept to live (restore).
        const Copy = struct {
            s: cuda.Stream,
            out: bool,
            fn run(c: Copy, live: u64, kept: u64, n: usize) anyerror!void {
                const dst, const src = if (c.out) .{ kept, live } else .{ live, kept };
                try c.s.d.check(c.s.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, c.s.handle), "cuMemcpyDtoDAsync");
            }
        };

        /// A copy of `seq` (and of the head's cache, with `d`) as it stands after `seq.fed` tokens.
        pub fn save(gpa: std.mem.Allocator, driver: *const cuda.Driver, stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft) !*Snap {
            const at = seq.fed;
            if (d) |h| if (h.len != at or h.drafted != 0) return error.NotAtMark;
            const snap = try gpa.create(Snap);
            errdefer gpa.destroy(snap);
            const x = extraOf(seq);
            const pooled_row = pooledRowOf(seq);
            snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytesFor(at, d != null, seq.heads, x, pooled_row)), .at = at, .history = seq.history, .head = d != null, .heads = seq.heads, .extra = x, .pooled_row = pooled_row, .qsa_int8 = seq.qsa_int8 };
            errdefer snap.buf.free();
            errdefer cuda.completion.drain(driver, stream, "a failed snapshot save did not drain");
            try move(stream, seq, d, snap.buf.ptr, at, .save);
            try stream.synchronize();
            return snap;
        }

        /// Kept state at `at` filled in-pass (160 B/block when `qsa_int8` and not `paged`).
        pub fn prepareFor(gpa: std.mem.Allocator, driver: *const cuda.Driver, at: usize, history: [2]i64, head: bool, heads: Heads, qsa_int8: bool, paged: bool) !*Snap {
            const pooled_row: usize = if (qsa_int8 and !paged) qsa_int8_row else index_row;
            const snap = try gpa.create(Snap);
            errdefer gpa.destroy(snap);
            snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytesFor(at, head, heads, no_extra, pooled_row)), .at = at, .history = history, .head = head, .heads = heads, .pooled_row = pooled_row, .qsa_int8 = qsa_int8 };
            return snap;
        }

        /// A kept state for position `at` that a pass running past it fills.
        pub fn prepare(gpa: std.mem.Allocator, driver: *const cuda.Driver, at: usize, history: [2]i64, head: bool, heads: Heads) !*Snap {
            return prepareFor(gpa, driver, at, history, head, heads, false, false);
        }

        /// After the pass ran past `snap.at`: the attention caches' first rows (and the head's) into `snap`, queued.
        pub fn finish(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *Snap) !void {
            if (seq.fed < snap.at) return error.NotAtMark;
            if (!std.meta.eql(snap.extra, extraOf(seq))) return error.SnapShape;
            if (snap.pooled_row != pooledRowOf(seq) or snap.qsa_int8 != seq.qsa_int8) return error.SnapShape;
            if (d) |h| if (!snap.head or h.len < snap.at) return error.NotAtMark;
            try move(stream, seq, d, snap.buf.ptr, snap.at, .rows);
        }

        /// `seq` becomes `snap`'s state; refused when it cannot hold it.
        pub fn restore(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *const Snap) !void {
            if (snap.at > seq.cap) return error.SequenceTooShort;
            if (!snap.heads.eql(seq.heads)) return error.SnapShape;
            if (!std.meta.eql(snap.extra, extraOf(seq))) return error.SnapShape;
            if (snap.pooled_row != pooledRowOf(seq) or snap.qsa_int8 != seq.qsa_int8) return error.SnapShape;
            if (d) |h| if (!snap.head or snap.at > h.cap) return error.NoHeadState;
            // a state with the head's rows serves a stream without drafts too: those rows stay in the buffer
            try move(stream, seq, d, snap.buf.ptr, snap.at, .restore);
            try stream.synchronize();
            seq.history = snap.history;
            seq.fed = snap.at;
            if (d) |h| {
                h.reset();
                h.len = snap.at;
            }
        }

        /// TF_KV_SHARE: a state's own pieces at heads `h` (DeltaNet states, n-gram tail); its rows: the store's pages.
        pub fn ownBytes(h: Heads) usize {
            return bytes(0, false, h);
        }

        /// `seq`'s own pieces to (`out`) or from `kept`, queued on `stream`: at 0 `order` names no attention rows.
        pub fn moveOwn(stream: cuda.Stream, seq: *prompt.Seq, kept: @import("core").state_walk.Kept, out: bool) !void {
            var store: [max_parts]W.Part = undefined;
            var of: [max_parts]u8 = undefined;
            return W.each(try parts(seq, null, 0, &store, &of), &.{}, kept, Copy{ .s = stream, .out = out }, Copy.run);
        }

        /// A DFlash2 lane's K and V rings, layer by layer, to (`out`) or from `kept`, queued on `stream`.
        pub fn moveRings(stream: cuda.Stream, ring: anytype, kept: @import("core").state_walk.Kept, out: bool) !void {
            var store: [2 * @typeInfo(@TypeOf(ring.k)).array.len]W.Part = undefined;
            for (ring.k, ring.v, 0..) |k, v, i| store[2 * i ..][0..2].* = .{ .{ .live = k.ptr, .len = k.len }, .{ .live = v.ptr, .len = v.len } };
            return W.each(&store, &.{}, kept, Copy{ .s = stream, .out = out }, Copy.run);
        }

        pub fn drop(gpa: std.mem.Allocator, stream: cuda.Stream, snap: *Snap) void {
            cuda.completion.drain(stream.d, stream, "a snapshot drop did not drain");
            if (snap.dflash_buf) |*b| b.free();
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
        }

        test {
            _ = @import("cuda_paging_snap_test.zig").NS(S);
            _ = @import("cuda_penalties.zig").NS(S);
            _ = @import("cuda_lanes_verify.zig").NS(S);
            _ = @import("cuda_loop_snap_test.zig").NS(S);
            _ = @import("cuda_loop_graphs.zig").NS(S); // the adapter's graph keys and pending-row logs
        }
    };
}
