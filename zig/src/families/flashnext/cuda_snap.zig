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

        pub const qwen4_moe_shape = flashnext_geom.isQwen4Moe(S);
        const flashnext_125b_shape = S.layers == 48 and S.dims == 2560 and S.experts == 512;

        const index_row = wt.index_dim * 2;
        const tail_bytes = wt.ple_tail_n * wt.wide * 2;
        /// The MTP head's cache: its own layer, whole on every rank.
        const head_heads: Heads = .full;

        /// The prompt cache's ladder: tokens between rungs, and the most it keeps under one history mark.
        pub const ladder = .{ .tokens = 8192, .most = 4 };

        /// A state's shape for its disk image (cuda_disk.zig, one rank, the whole layer): layer counts and bytes a row.
        pub const shape = .{ .linear = wt.linear_n, .attn = wt.attn_n, .conv = sizes.convBytes(.full), .state = sizes.stateBytes(.full), .kv_row = Heads.full.kvRow(), .index_row = index_row, .ratio = wt.index_ratio, .tail = tail_bytes };

        /// One attention cache's first `at` key, value and indexer-key rows.
        fn attnBytes(at: usize, h: Heads) usize {
            return at * (2 * h.kvRow() + index_row) + at / wt.index_ratio * index_row;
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

        /// `bytes` with `x` extra slots: DeltaNet conv window + state, attention rows.
        pub fn bytesOf(at: usize, head: bool, h: Heads, x: Extra) usize {
            const own = (wt.linear_n + x[0]) * (sizes.convBytes(h) + sizes.stateBytes(h)) + (wt.attn_n + x[1]) * attnBytes(at, h) + tail_bytes;
            return own + if (head) attnBytes(at, head_heads) else 0;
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
            /// The n-gram tail of a state after `n` tokens (after every attention cache's rows).
            pub fn tail(n: usize) u64 {
                return wt.linear_n * (conv_bytes + state_bytes) + wt.attn_n * attnBytes(n, .full);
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

        /// `order` with `x` extra slots, each after its kind's own layers in slice order (the same bytes at none).
        pub fn orderOf(at: usize, head: bool, h: Heads, x: Extra) Order {
            var o: [11]Piece = undefined;
            o[0] = .{ .layers = wt.linear_n + x[0], .n = sizes.convBytes(h) };
            o[1] = .{ .layers = wt.linear_n + x[0], .n = sizes.stateBytes(h) };
            o[2..6].* = attnOrder(wt.attn_n + x[1], at, h);
            o[6] = .{ .layers = 1, .n = tail_bytes };
            if (head) o[7..11].* = attnOrder(1, at, head_heads);
            return .{ .p = o, .len = if (head) 11 else 7 };
        }

        /// An attention cache's pieces for `at` rows: complete pooled blocks only.
        fn attnOrder(layers: usize, at: usize, h: Heads) [4]Piece {
            return .{
                .{ .layers = layers, .n = at * h.kvRow(), .row = h.kvRow() },
                .{ .layers = layers, .n = at * h.kvRow(), .row = h.kvRow() },
                .{ .layers = layers, .n = at * index_row, .row = index_row },
                .{ .layers = layers, .n = at / wt.index_ratio * index_row, .row = index_row, .per = wt.index_ratio },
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
            const o = orderOf(at, d != null, seq.heads, x);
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
            std.debug.assert(W.total(ps) == bytesOf(at, d != null, seq.heads, extraOf(seq)));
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
            snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytesOf(at, d != null, seq.heads, x)), .at = at, .history = seq.history, .head = d != null, .heads = seq.heads, .extra = x };
            errdefer snap.buf.free();
            errdefer cuda.completion.drain(driver, stream, "a failed snapshot save did not drain");
            try move(stream, seq, d, snap.buf.ptr, at, .save);
            try stream.synchronize();
            return snap;
        }

        /// A kept state for position `at` that a pass running past it fills.
        pub fn prepare(gpa: std.mem.Allocator, driver: *const cuda.Driver, at: usize, history: [2]i64, head: bool, heads: Heads) !*Snap {
            const snap = try gpa.create(Snap);
            errdefer gpa.destroy(snap);
            snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytes(at, head, heads)), .at = at, .history = history, .head = head, .heads = heads };
            return snap;
        }

        /// After the pass ran past `snap.at`: the attention caches represented by `snap` into it, queued.
        pub fn finish(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *Snap) !void {
            if (seq.fed < snap.at) return error.NotAtMark;
            if (!std.meta.eql(snap.extra, extraOf(seq))) return error.SnapShape;
            const draft = if (snap.head) d orelse return error.NoHeadState else null;
            if (draft) |h| if (h.len < snap.at) return error.NotAtMark;
            try move(stream, seq, draft, snap.buf.ptr, snap.at, .rows);
        }

        /// `seq` becomes `snap`'s state; refused when it cannot hold it.
        pub fn restore(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *const Snap) !void {
            if (snap.at > seq.cap) return error.SequenceTooShort;
            if (!snap.heads.eql(seq.heads)) return error.SnapShape;
            if (!std.meta.eql(snap.extra, extraOf(seq))) return error.SnapShape;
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
            if (!flashnext_125b_shape) return;
            try std.testing.expectEqual(@as(usize, 12 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, false, .full) - bytes(0, false, .full));
            // a complete block of 4 adds its pooled row
            try std.testing.expectEqual(@as(usize, 12 * (4 * (2 * 2 * 256 * 2 + 128 * 2) + 128 * 2)), bytes(4, false, .full) - bytes(0, false, .full));
            // the head's cache is one more attention layer's rows
            try std.testing.expectEqual(@as(usize, 13 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, true, .full) - bytes(0, true, .full));
            try std.testing.expect(bytes(0, false, .full) > 100 << 20 and bytes(0, false, .full) < 120 << 20);
        }

        test "a state at a rank's half of the heads: half the conv windows, states and KV rows, the indexer and the head's whole" {
            if (!flashnext_125b_shape) return;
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

        test "Qwen4 drafter rows in a 1M prompt ladder are an independently sized optional snapshot part" {
            if (!qwen4_moe_shape) return;
            const context: usize = 1_048_576;
            const sample_tokens: usize = 65_536;
            const drafter_per_token = (bytes(sample_tokens, true, .full) - bytes(sample_tokens, false, .full)) / sample_tokens;
            try std.testing.expectEqual(drafter_per_token * context, bytes(context, true, .full) - bytes(context, false, .full));
            var ladder_tokens: usize = 0;
            var ladder_bytes: usize = 0;
            for ([_]usize{ 65_536, 131_072, 262_144, 524_288 }) |at| {
                ladder_tokens += at;
                const saved = bytes(at, true, .full) - bytes(at, false, .full);
                try std.testing.expectEqual(drafter_per_token * at, saved);
                ladder_bytes += saved;
            }
            try std.testing.expectEqual(@as(usize, 983_040), ladder_tokens);
            try std.testing.expectEqual(drafter_per_token * ladder_tokens, ladder_bytes);
        }

        test "Qwen4 cache and draft-window geometry match target, indexer, snapshot and spare bytes" {
            if (!qwen4_moe_shape) return;
            const context: usize = 1_048_576;
            const sample_tokens: usize = 65_536;
            const expected_drafter_per_token: usize =
                2 * 2 * 256 * 2 + // BF16 K/V rows
                128 * 2 + // raw indexer keys
                128 * 2 / 4; // pooled indexer keys
            const sampled_drafter_per_token =
                (bytes(sample_tokens, true, .full) - bytes(sample_tokens, false, .full)) / sample_tokens;
            const target_base: usize = 30 * (3 * 8192 * 2 + 32 * 128 * 128 * 4) + 9 * 8192 * 2;
            const target_attention: usize = 10 * (context * (2 * 2 * 256 * 2 + 128 * 2) + context / 4 * 128 * 2);
            try std.testing.expectEqual(@as(usize, 2368), expected_drafter_per_token);
            try std.testing.expectEqual(expected_drafter_per_token, sampled_drafter_per_token);
            try std.testing.expectEqual(@as(usize, 64_536_576), target_base);
            try std.testing.expectEqual(@as(usize, 24_830_279_680), target_attention);
            try std.testing.expectEqual(target_base + target_attention, bytes(context, false, .full));
            try std.testing.expectEqual(
                expected_drafter_per_token,
                (bytes(context, true, .full) - bytes(context, false, .full)) / context,
            );
            try std.testing.expectEqual(
                expected_drafter_per_token * context,
                bytes(context, true, .full) - bytes(context, false, .full),
            );

            const target = order(4, false, .full);
            const full = order(4, true, .full);
            try std.testing.expectEqual(@as(usize, 4) * index_row, target.p[4].n); // raw indexer keys per attention layer
            try std.testing.expectEqual(index_row, target.p[5].n); // one pooled row for four positions
            try std.testing.expectEqual(@as(usize, 4) * index_row, full.p[9].n);
            try std.testing.expectEqual(index_row, full.p[10].n);
            try std.testing.expectEqual(wt.attn_n * 4 * index_row, target.p[4].layers * target.p[4].n);
            try std.testing.expectEqual(wt.attn_n * index_row, target.p[5].layers * target.p[5].n);
            try std.testing.expectEqual(@as(usize, 64_483_840), layout.tail(4));
            var target_bytes: usize = 0;
            for (target.p[0..target.len]) |p| target_bytes += p.layers * p.n;
            var draft_bytes: usize = 0;
            for (full.p[7..full.len]) |p| draft_bytes += p.layers * p.n;
            try std.testing.expectEqual(bytes(4, false, .full), target_bytes);
            try std.testing.expectEqual(bytes(4, true, .full) - bytes(4, false, .full), draft_bytes);

            const draft_n = 16;
            const rows = 1536;
            const cap = 65_536;
            try std.testing.expectEqual(@as(usize, 2_097_152), Draft.Layout.of(.full).state);
            try std.testing.expectEqual(@as(usize, 62_914_560), 30 * Draft.Layout.of(.full).state); // DeltaNet spare buffers
            const pool_bytes = 2 * sizes.kvBytes(cap, .full) + sizes.indexBytes(cap) + sizes.pooledBytes(cap);
            try std.testing.expectEqual(pool_bytes, Draft.bytes(cap, draft_n, rows, .full) - Draft.bytes(0, draft_n, rows, .full));
            try std.testing.expectEqual((7 + wt.linear_n) * 256, Draft.runBytes(draft_n, rows) - Draft.bytes(0, draft_n, rows, .full));
        }

        test "a target-only snapshot refuses a drafted restore before copying any rows" {
            var driver: cuda.Driver = undefined;
            const stream: cuda.Stream = .{ .d = &driver, .handle = null };
            const kept: Snap = .{ .buf = .{ .d = &driver, .ptr = 0x100, .len = 1, .borrowed = true }, .at = 1, .history = .{ 8, 9 }, .head = false, .heads = .full };
            var seq: prompt.Seq = .{ .heads = .full, .conv = &.{}, .state = &.{}, .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = .{ .d = &driver, .ptr = 0, .len = 0 }, .history = .{ 0, 0 }, .fed = 0, .logits = &.{}, .cap = 8 };
            var draft: Draft = undefined;
            draft.cap = 8;
            try std.testing.expectError(error.NoHeadState, restore(stream, &seq, &draft, &kept));
            try std.testing.expectEqual(@as(usize, 0), seq.fed);
            try std.testing.expectEqual([2]i64{ 0, 0 }, seq.history);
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
