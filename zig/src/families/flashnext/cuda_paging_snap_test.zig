const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Snapshot copy arguments across shuffled pages, using only initialized borrowed address views.
        const std = @import("std");
        const cuda = @import("cuda");
        const pages = @import("cuda_pages.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const snap = @import("cuda_snap.zig").NS(S);

        const Fake = struct {
            var copies: [512][3]u64 = @splat(.{ 0, 0, 0 });
            var n: usize = 0;
            var pending = false;
            var fail_copy: usize = 0;
            var fail_wait = false;
            var early_free = false;
            fn alloc(out: *u64, _: usize) callconv(.c) c_int {
                out.* = 0x8000_0000;
                return 0;
            }
            fn free(_: u64) callconv(.c) c_int {
                early_free = early_free or pending;
                return 0;
            }
            fn copy(dst: u64, src: u64, size: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                copies[n] = .{ dst, src, size };
                n += 1;
                pending = true;
                return if (n == fail_copy) cuda.abi.error_not_ready else 0;
            }
            fn wait(_: cuda.abi.Stream) callconv(.c) c_int {
                if (fail_wait) return cuda.abi.error_not_ready;
                pending = false;
                return 0;
            }
            fn context() callconv(.c) c_int {
                pending = false;
                return 0;
            }
            fn driver() cuda.Driver {
                n = 0;
                pending = false;
                fail_copy = 0;
                fail_wait = false;
                early_free = false;
                var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
                d.api.cuMemAlloc_v2 = alloc;
                d.api.cuMemFree_v2 = free;
                d.api.cuMemcpyDtoDAsync_v2 = copy;
                d.api.cuStreamSynchronize = wait;
                d.api.cuCtxSynchronize = context;
                return d;
            }
        };

        const Fixture = struct {
            conv: [wt.linear_n]cuda.DeviceBuffer,
            states: [wt.linear_n]cuda.DeviceBuffer,
            kv: [4][wt.attn_n]cuda.DeviceBuffer,
            ids: [4]u32 = .{ 7, 2, 11, 0 },
            fn init(f: *Fixture, d: *const cuda.Driver) void {
                for (&f.conv, &f.states, 0..) |*cv, *st, i| {
                    cv.* = .{ .d = d, .ptr = 0x10000 + i * 0x1000, .len = 0, .borrowed = true };
                    st.* = .{ .d = d, .ptr = 0x20000 + i * 0x1000, .len = 0, .borrowed = true };
                }
                const p = f.paged(d);
                for (std.enums.values(pages.Part), 0..) |part, i| for (&f.kv[i], 0..) |*v, layer| {
                    v.* = .{ .d = d, .ptr = p.at(layer, part), .len = 0, .borrowed = true };
                };
            }
            fn paged(f: *Fixture, d: *const cuda.Driver) pages.Paged {
                return .{ .base = 0x4000_0000, .table = .{ .d = d, .ptr = 0x5000, .len = 0, .borrowed = true }, .ids = &f.ids, .tokens = 64, .own_ids = false };
            }
            fn seq(f: *Fixture, d: *const cuda.Driver) prompt.Seq {
                return .{ .conv = &f.conv, .state = &f.states, .kc = &f.kv[0], .vc = &f.kv[1], .ikc = &f.kv[2], .pooled = &f.kv[3], .paged = f.paged(d), .tail = .{ .d = d, .ptr = 0x9000_0000, .len = 0, .borrowed = true }, .history = .{ 5, 9 }, .fed = 150, .logits = &.{}, .cap = 200 };
            }
        };

        test "paged snapshots: save and restore keep contiguous order across partial shuffled pages" {
            var d = Fake.driver();
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            var f: Fixture = undefined;
            f.ids = .{ 7, 2, 11, 0 };
            f.init(&d);
            var seq = f.seq(&d);
            const kept = try snap.save(std.testing.allocator, &d, stream, &seq, null);
            defer snap.drop(std.testing.allocator, stream, kept);
            const saved = Fake.copies;
            const n = Fake.n;
            var off: u64 = 0;
            for (saved[0..n]) |copy| {
                try std.testing.expectEqual(kept.buf.ptr + off, copy[0]);
                off += copy[2];
            }
            try std.testing.expectEqual(@as(u64, snap.bytes(150, false, .full)), off);
            const p = f.paged(&d);
            var i: usize = 2 * wt.linear_n;
            for (std.enums.values(pages.Part)) |part| for (0..wt.attn_n) |layer| {
                const per = pages.rows(part, 64);
                const count: usize = if (part == .pooled) 150 / 4 else 150;
                var r: usize = 0;
                while (r < count) : (i += 1) {
                    const take = @min(per, count - r);
                    try std.testing.expectEqual(p.rowAt(layer, part, r), saved[i][1]);
                    try std.testing.expectEqual(take * pages.rowBytes(part), saved[i][2]);
                    r += take;
                }
            };
            try std.testing.expectEqual(n - 1, i);
            Fake.n = 0;
            seq.fed = 0;
            try snap.restore(stream, &seq, null, kept);
            try std.testing.expectEqual(n, Fake.n);
            for (saved[0..n], Fake.copies[0..n]) |a, b| try std.testing.expectEqual([3]u64{ a[1], a[0], a[2] }, b);
            try std.testing.expectEqual(@as(usize, 150), seq.fed);
            var flat = seq;
            flat.paged = null;
            Fake.n = 0;
            try snap.restore(stream, &flat, null, kept);
            try std.testing.expectEqual(@as(usize, 2 * wt.linear_n + 4 * wt.attn_n + 1), Fake.n);
        }

        test "paged snapshots: a failed copy drains before freeing the snapshot destination" {
            var d = Fake.driver();
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            var f: Fixture = undefined;
            f.ids = .{ 7, 2, 11, 0 };
            f.init(&d);
            var seq = f.seq(&d);
            Fake.fail_copy = 5;
            Fake.fail_wait = true;
            try std.testing.expectError(error.NotReady, snap.save(std.testing.allocator, &d, stream, &seq, null));
            try std.testing.expect(!Fake.pending and !Fake.early_free);
        }

        test "paged snapshots: drop requires context proof when its stream wait fails" {
            var d = Fake.driver();
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            var f: Fixture = undefined;
            f.ids = .{ 7, 2, 11, 0 };
            f.init(&d);
            var seq = f.seq(&d);
            const kept = try snap.save(std.testing.allocator, &d, stream, &seq, null);
            Fake.pending = true;
            Fake.fail_wait = true;
            snap.drop(std.testing.allocator, stream, kept);
            try std.testing.expect(!Fake.pending and !Fake.early_free);
        }

        test "paged snapshots: the pooled MTP head occupies the thirteenth layer with the same logical byte order" {
            var d = Fake.driver();
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            var f: Fixture = undefined;
            f.ids = .{ 7, 2, 11, 0 };
            f.init(&d);
            var seq = f.seq(&d);
            var p = f.paged(&d);
            p.layers = wt.attn_n + 1;
            seq.paged = p;
            const Draft = @import("cuda_mtp_draft.zig").NS(S).Draft;
            var head = try Draft.initIn(std.testing.allocator, &d, 200, 8, 16, &p, 0xa000_0000, Draft.runBytes(8, 16));
            defer head.deinit();
            head.len = seq.fed;
            const kept = try snap.save(std.testing.allocator, &d, stream, &seq, &head);
            defer snap.drop(std.testing.allocator, stream, kept);
            const saved = Fake.copies;
            const n = Fake.n;
            var i: usize = 2 * wt.linear_n;
            for (std.enums.values(pages.Part)) |part| {
                const count: usize = if (part == .pooled) 150 / 4 else 150;
                i += wt.attn_n * ((count + pages.rows(part, 64) - 1) / pages.rows(part, 64));
            }
            i += 1;
            for (std.enums.values(pages.Part)) |part| {
                const per = pages.rows(part, 64);
                const count: usize = if (part == .pooled) 150 / 4 else 150;
                var row: usize = 0;
                while (row < count) : (i += 1) {
                    const take = @min(per, count - row);
                    try std.testing.expectEqual(p.rowAt(wt.attn_n, part, row), saved[i][1]);
                    try std.testing.expectEqual(take * pages.rowBytes(part), saved[i][2]);
                    row += take;
                }
            }
            try std.testing.expectEqual(n, i);
            var off: u64 = 0;
            for (saved[0..n]) |copy| {
                try std.testing.expectEqual(kept.buf.ptr + off, copy[0]);
                off += copy[2];
            }
            try std.testing.expectEqual(@as(u64, snap.bytes(150, true, .full)), off);
            Fake.n = 0;
            seq.fed = 0;
            try snap.restore(stream, &seq, &head, kept);
            try std.testing.expectEqual(n, Fake.n);
            for (saved[0..n], Fake.copies[0..n]) |a, b| try std.testing.expectEqual([3]u64{ a[1], a[0], a[2] }, b);
            try std.testing.expectEqual(@as(usize, 150), head.len);
        }

        test "paged snapshots: .rows copies save's attention rows at their kept offsets, no DeltaNet piece and no tail" {
            var d = Fake.driver();
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            var f: Fixture = undefined;
            f.ids = .{ 7, 2, 11, 0 };
            f.init(&d);
            const seq = f.seq(&d);
            // the pieces a pass already filled, by their live addresses: conv windows, DeltaNet states, the n-gram tail
            var skip: [2 * wt.linear_n + 1]u64 = undefined;
            for (f.conv, f.states, 0..) |cv, st, i| skip[2 * i ..][0..2].* = .{ cv.ptr, st.ptr };
            skip[2 * wt.linear_n] = seq.tail.ptr;
            for ([_]bool{ true, false }) |paged| {
                var s = seq;
                if (!paged) s.paged = null;
                Fake.n = 0;
                const kept = try snap.save(std.testing.allocator, &d, stream, &s, null);
                defer snap.drop(std.testing.allocator, stream, kept);
                const saved = Fake.copies;
                const n = Fake.n;
                Fake.n = 0;
                const filled = try snap.prepare(std.testing.allocator, &d, s.fed, s.history, false, .full);
                defer snap.drop(std.testing.allocator, stream, filled);
                try snap.finish(stream, &s, null, filled);
                // both buffers sit at the fake's one address: each copy .rows makes is save's, in save's order
                var want: usize = 0;
                for (saved[0..n]) |c| {
                    if (std.mem.indexOfScalar(u64, &skip, c[1]) != null) continue;
                    try std.testing.expect(want < Fake.n);
                    try std.testing.expectEqual(c, Fake.copies[want]);
                    want += 1;
                }
                try std.testing.expectEqual(want, Fake.n);
                try std.testing.expectEqual(n - skip.len, want);
            }
        }

        test "paged snapshots: a target-only prepared prefix finishes with a live drafter and omits its rows" {
            var d = Fake.driver();
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            var f: Fixture = undefined;
            f.ids = .{ 7, 2, 11, 0 };
            f.init(&d);
            var seq = f.seq(&d);
            var p = f.paged(&d);
            p.layers = wt.attn_n + 1;
            seq.paged = p;
            const Draft = @import("cuda_mtp_draft.zig").NS(S).Draft;
            var head = try Draft.initIn(std.testing.allocator, &d, 200, 8, 16, &p, 0xa000_0000, Draft.runBytes(8, 16));
            defer head.deinit();
            head.len = seq.fed;
            const target = try snap.save(std.testing.allocator, &d, stream, &seq, null);
            defer snap.drop(std.testing.allocator, stream, target);
            const saved = Fake.copies;
            const n = Fake.n;
            var skip: [2 * wt.linear_n + 1]u64 = undefined;
            for (f.conv, f.states, 0..) |cv, st, i| skip[2 * i ..][0..2].* = .{ cv.ptr, st.ptr };
            skip[2 * wt.linear_n] = seq.tail.ptr;
            Fake.n = 0;
            const prepared = try snap.prepare(std.testing.allocator, &d, seq.fed, seq.history, false, .full);
            defer snap.drop(std.testing.allocator, stream, prepared);
            try snap.finish(stream, &seq, &head, prepared);
            var want: usize = 0;
            for (saved[0..n]) |copy| {
                if (std.mem.indexOfScalar(u64, &skip, copy[1]) != null) continue;
                try std.testing.expect(want < Fake.n);
                try std.testing.expectEqual(copy, Fake.copies[want]);
                want += 1;
            }
            try std.testing.expectEqual(want, Fake.n);
            try std.testing.expectEqual(n - skip.len, want);
        }
    };
}
