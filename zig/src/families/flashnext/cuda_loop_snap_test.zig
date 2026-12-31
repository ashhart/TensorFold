const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! --loop-adapter prompt states: extra pass slots saved/restored with model slots (cuda_snap.zig).
        const std = @import("std");
        const cuda = @import("cuda");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const sizes = @import("cuda_seq_bytes.zig").NS(S);
        const snap = @import("cuda_snap.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;

        /// The adapter's two-pass slots (loop_adapter_test.zig): 12 DeltaNet and 4 attention layers a sequence more.
        const two_pass: snap.Extra = .{ 12, 4 };
        const heads: Heads = .half;
        const at = 37;
        const cap = 64;

        /// A driver whose device pointers are host memory, so copies move real bytes.
        const Host = struct {
            var blocks: [8]?[]u8 = @splat(null);
            var copies: usize = 0;
            fn alloc(out: *u64, n: usize) callconv(.c) c_int {
                const b = std.heap.page_allocator.alloc(u8, n) catch return 2;
                for (&blocks) |*x| if (x.* == null) {
                    x.* = b;
                    out.* = @intFromPtr(b.ptr);
                    return 0;
                };
                std.heap.page_allocator.free(b);
                return 2;
            }
            fn free(p: u64) callconv(.c) c_int {
                for (&blocks) |*x| if (x.*) |b| if (@intFromPtr(b.ptr) == p) {
                    std.heap.page_allocator.free(b);
                    x.* = null;
                };
                return 0;
            }
            fn copy(dst: u64, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                const d: [*]u8 = @ptrFromInt(dst);
                const s: [*]const u8 = @ptrFromInt(src);
                @memcpy(d[0..n], s[0..n]);
                copies += 1;
                return 0;
            }
            fn ok(_: cuda.abi.Stream) callconv(.c) c_int {
                return 0;
            }
            fn ctx() callconv(.c) c_int {
                return 0;
            }
            fn driver() cuda.Driver {
                copies = 0;
                var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
                d.api.cuMemAlloc_v2 = alloc;
                d.api.cuMemFree_v2 = free;
                d.api.cuMemcpyDtoDAsync_v2 = copy;
                d.api.cuStreamSynchronize = ok;
                d.api.cuCtxSynchronize = ctx;
                return d;
            }
        };

        /// A contiguous sequence of host buffers with `x` extra slots, every byte its buffer's own pattern.
        const Fixture = struct {
            gpa: std.mem.Allocator,
            mem: std.ArrayList([]u8) = .empty,
            lists: [6][]cuda.DeviceBuffer = undefined,
            tail: []u8 = &.{},

            fn init(f: *Fixture, d: *const cuda.Driver, x: snap.Extra, seed: u8) !prompt.Seq {
                return f.initMode(d, x, seed, false);
            }

            fn initMode(f: *Fixture, d: *const cuda.Driver, x: snap.Extra, seed: u8, qsa_int8: bool) !prompt.Seq {
                const lin = wt.linear_n + x[0];
                const att = wt.attn_n + x[1];
                const counts = [6]usize{ lin, lin, att, att, att, att };
                const lens = [6]usize{ sizes.convBytes(heads), sizes.stateBytes(heads), sizes.kvBytes(cap, heads), sizes.kvBytes(cap, heads), sizes.indexBytes(cap), sizes.pooledBytesFor(cap, qsa_int8) };
                for (&f.lists, counts, lens, 0..) |*list, n, len, k| {
                    list.* = try f.gpa.alloc(cuda.DeviceBuffer, n);
                    for (list.*, 0..) |*b, i| {
                        const m = try f.gpa.alloc(u8, len);
                        try f.mem.append(f.gpa, m);
                        for (m, 0..) |*c, j| c.* = @truncate(seed +% k *% 31 +% i *% 7 +% j);
                        b.* = .{ .d = d, .ptr = @intFromPtr(m.ptr), .len = len, .borrowed = true };
                    }
                }
                f.tail = try f.gpa.alloc(u8, wt.ple_tail_n * wt.wide * 2);
                @memset(f.tail, seed);
                return .{ .heads = heads, .conv = f.lists[0], .state = f.lists[1], .kc = f.lists[2], .vc = f.lists[3], .ikc = f.lists[4], .pooled = f.lists[5], .tail = .{ .d = d, .ptr = @intFromPtr(f.tail.ptr), .len = f.tail.len, .borrowed = true }, .history = .{ 3, 4 }, .fed = at, .logits = &.{}, .cap = cap, .qsa_int8 = qsa_int8 };
            }

            /// The bytes a state holds of buffer `i` of list `k`: whole for DeltaNet, the first rows for attention.
            fn held(k: usize, len: usize) usize {
                return switch (k) {
                    0, 1 => len,
                    2, 3 => at * heads.kvRow(),
                    4 => at * wt.index_dim * 2,
                    else => at / wt.index_ratio * wt.index_dim * 2,
                };
            }

            fn deinit(f: *Fixture) void {
                for (f.mem.items) |m| f.gpa.free(m);
                f.mem.deinit(f.gpa);
                for (f.lists) |l| f.gpa.free(l);
                f.gpa.free(f.tail);
            }
        };

        test "loop snapshot: no extra slots keep the stock pieces and bytes (T=1 and no adapter unchanged)" {
            for ([_]usize{ 0, 1, 4, 37, 8192 }) |n| for ([_]bool{ false, true }) |head| for ([_]Heads{ .full, .half }) |h| {
                try std.testing.expectEqual(snap.bytes(n, head, h), snap.bytesOf(n, head, h, snap.no_extra));
                const a = snap.order(n, head, h);
                const b = snap.orderOf(n, head, h, snap.no_extra);
                try std.testing.expectEqual(a.len, b.len);
                for (a.p[0..a.len], b.p[0..b.len]) |x, y| try std.testing.expectEqual(x, y);
            };
        }

        test "loop snapshot: each extra slot adds a layer's conv window and state, or its attention rows" {
            for ([_]usize{ 0, 1, 4, 37, 8192 }) |n| for ([_]bool{ false, true }) |head| {
                const h: Heads = .full;
                const attn = n * (2 * h.kvRow() + wt.index_dim * 2) + n / wt.index_ratio * wt.index_dim * 2;
                const more = two_pass[0] * (sizes.convBytes(h) + sizes.stateBytes(h)) + two_pass[1] * attn;
                try std.testing.expectEqual(snap.bytes(n, head, h) + more, snap.bytesOf(n, head, h, two_pass));
                const o = snap.orderOf(n, head, h, two_pass);
                var sum: usize = 0;
                for (o.p[0..o.len]) |p| sum += p.layers * p.n;
                try std.testing.expectEqual(snap.bytesOf(n, head, h, two_pass), sum);
            };
        }

        test "loop snapshot: save then restore brings back every extra pass's states and attention rows" {
            const gpa = std.testing.allocator;
            var d = Host.driver();
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            var src: Fixture = .{ .gpa = gpa };
            defer src.deinit();
            var seq = try src.init(&d, two_pass, 11);
            try std.testing.expectEqual(two_pass, snap.extraOf(&seq));
            const kept = try snap.save(gpa, &d, stream, &seq, null);
            defer snap.drop(gpa, stream, kept);
            try std.testing.expectEqual(two_pass, kept.extra);
            try std.testing.expectEqual(snap.bytesOf(at, false, heads, two_pass), kept.buf.len);
            // one copy a layer of each piece and the tail
            const lin = wt.linear_n + two_pass[0];
            const att = wt.attn_n + two_pass[1];
            try std.testing.expectEqual(2 * lin + 4 * att + 1, Host.copies);

            // a second sequence of the same shape, other bytes: the restore makes its held bytes the first's
            var dst: Fixture = .{ .gpa = gpa };
            defer dst.deinit();
            var into = try dst.init(&d, two_pass, 200);
            into.fed = 0;
            into.history = .{ 0, 0 };
            try snap.restore(stream, &into, null, kept);
            try std.testing.expectEqual(@as(usize, at), into.fed);
            try std.testing.expectEqual([2]i64{ 3, 4 }, into.history);
            for (src.lists, dst.lists, 0..) |a, b, k| for (a, b, 0..) |x, y, i| {
                const n = Fixture.held(k, x.len);
                const xa: [*]const u8 = @ptrFromInt(x.ptr);
                const ya: [*]const u8 = @ptrFromInt(y.ptr);
                if (!std.mem.eql(u8, xa[0..n], ya[0..n])) {
                    std.debug.print("piece {d} layer {d} differs after restore\n", .{ k, i });
                    return error.TestUnexpectedResult;
                }
                // rows past the state stay the sequence's own (they are rewritten as the pass goes on)
                if (n < y.len) try std.testing.expect(ya[n] != xa[n] or n == 0);
            };
            try std.testing.expectEqualSlices(u8, src.tail, dst.tail);
        }

        test "loop snapshot: a state restores only into a sequence with the same extra slots, before any copy" {
            const gpa = std.testing.allocator;
            var d = Host.driver();
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            const shapes = [_][2]snap.Extra{ .{ two_pass, snap.no_extra }, .{ snap.no_extra, two_pass }, .{ two_pass, .{ 24, 8 } } };
            for (shapes) |pair| {
                var src: Fixture = .{ .gpa = gpa };
                defer src.deinit();
                var seq = try src.init(&d, pair[0], 1);
                const kept = try snap.save(gpa, &d, stream, &seq, null);
                defer snap.drop(gpa, stream, kept);
                var dst: Fixture = .{ .gpa = gpa };
                defer dst.deinit();
                var other = try dst.init(&d, pair[1], 2);
                other.fed = 0;
                Host.copies = 0;
                try std.testing.expectError(error.SnapShape, snap.restore(stream, &other, null, kept));
                try std.testing.expectEqual(@as(usize, 0), Host.copies);
                try std.testing.expectEqual(@as(usize, 0), other.fed);
            }
        }

        test "loop snapshot: a kept state made for the model's own slots finishes into no sequence with extra slots" {
            const gpa = std.testing.allocator;
            var d = Host.driver();
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            var src: Fixture = .{ .gpa = gpa };
            defer src.deinit();
            var seq = try src.init(&d, two_pass, 5);
            const p = try snap.prepare(gpa, &d, at, seq.history, false, heads);
            defer snap.drop(gpa, stream, p);
            Host.copies = 0;
            try std.testing.expectError(error.SnapShape, snap.finish(stream, &seq, null, p));
            try std.testing.expectEqual(@as(usize, 0), Host.copies);
        }

        test "loop snapshot: INT8-g16 160 B/block save, in-pass mark finish, and restore round-trip" {
            const gpa = std.testing.allocator;
            var d = Host.driver();
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            var src: Fixture = .{ .gpa = gpa };
            defer src.deinit();
            var seq = try src.initMode(&d, snap.no_extra, 17, true);
            const expected_bytes = snap.bytesFor(at, false, heads, snap.no_extra, snap.qsa_int8_row);
            try std.testing.expect(expected_bytes < snap.bytesOf(at, false, heads, snap.no_extra));

            // 1) save
            const kept = try snap.save(gpa, &d, stream, &seq, null);
            defer snap.drop(gpa, stream, kept);
            try std.testing.expectEqual(expected_bytes, kept.buf.len);
            try std.testing.expectEqual(@as(usize, snap.qsa_int8_row), kept.pooled_row);

            // 2) in-pass mark (prepareFor + finish)
            const marked = try snap.prepareFor(gpa, &d, at, seq.history, false, heads, true, false);
            defer snap.drop(gpa, stream, marked);
            try std.testing.expectEqual(expected_bytes, marked.buf.len);
            try snap.finish(stream, &seq, null, marked);

            // 3) restore into another INT8-g16 sequence and verify exact 160 B/block pooled bytes
            var dst: Fixture = .{ .gpa = gpa };
            defer dst.deinit();
            var into = try dst.initMode(&d, snap.no_extra, 199, true);
            into.fed = 0;
            into.history = .{ 0, 0 };
            try snap.restore(stream, &into, null, kept);
            try std.testing.expectEqual(@as(usize, at), into.fed);
            try std.testing.expectEqual([2]i64{ 3, 4 }, into.history);
            for (src.lists, dst.lists, 0..) |a, b, k| for (a, b, 0..) |x, y, i| {
                const n = if (k == 5) at / wt.index_ratio * snap.qsa_int8_row else Fixture.held(k, x.len);
                const xa: [*]const u8 = @ptrFromInt(x.ptr);
                const ya: [*]const u8 = @ptrFromInt(y.ptr);
                if (!std.mem.eql(u8, xa[0..n], ya[0..n])) {
                    std.debug.print("int8 piece {d} layer {d} differs after restore\n", .{ k, i });
                    return error.TestUnexpectedResult;
                }
                if (n < y.len) try std.testing.expect(ya[n] != xa[n] or n == 0);
            };
            try std.testing.expectEqualSlices(u8, src.tail, dst.tail);

            // 4) BF16 <-> INT8 mismatch refused before any copy
            var bf_fix: Fixture = .{ .gpa = gpa };
            defer bf_fix.deinit();
            var bf_seq = try bf_fix.initMode(&d, snap.no_extra, 55, false);
            bf_seq.fed = 0;
            Host.copies = 0;
            try std.testing.expectError(error.SnapShape, snap.restore(stream, &bf_seq, null, kept));
            try std.testing.expectEqual(@as(usize, 0), bf_seq.fed);
            bf_seq.fed = at;
            try std.testing.expectError(error.SnapShape, snap.finish(stream, &bf_seq, null, marked));
            try std.testing.expectEqual(@as(usize, 0), Host.copies);
        }
    };
}
