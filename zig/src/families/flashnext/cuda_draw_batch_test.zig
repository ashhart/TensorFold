const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Shared verify draws compared with the production per-stream path on the recording device.
        const std = @import("std");
        const cuda = @import("cuda");
        const mtp = @import("cuda_mtp.zig").NS(S);
        const draw = @import("cuda_mtp_draw.zig").NS(S);
        const batch = @import("cuda_draw_batch.zig").NS(S);
        const f = @import("cuda_mtp_nonfinite_fixture.zig").NS(S);
        const vocab = @import("cuda_prompt_wt.zig").NS(S).vocab;
        const D = f.Device;
        const t = std.testing;
        const a = t.allocator;

        test "Flash Next batch draws: eight mixed streams match serial draws, two grids and two waits" {
            var driver = D.driver();
            defer cuda.download_stage.closeDriver(&driver);
            var h = try f.head(&driver);
            defer h.artifact.deinit();
            const host = try a.alloc(u16, 8 * vocab);
            defer a.free(host);
            const scores = try a.alloc(u16, 8 * vocab);
            defer a.free(scores);
            @memset(scores, 0xff80);
            var vals: [8 * 20]u16 = undefined;
            var cols: [8 * 20]i32 = undefined;
            for (0..8) |r| for (0..20) |i| {
                const v: u16 = @intCast(@as(u32, @bitCast(@as(f32, @floatFromInt(i)) / 10)) >> 16);
                vals[r * 20 + i] = v;
                cols[r * 20 + i] = @intCast(i);
                scores[r * vocab + i] = v;
            };
            D.verify_rows = scores;
            D.vals = &vals;
            D.cols = &cols;
            D.best = f.reduction(mtp.promote(vals[19]), 4, 19);
            var ds: [8]mtp.Draft = undefined;
            var refs: [8]*mtp.Draft = undefined;
            var sms: [8]?mtp.Sampling = undefined;
            var masks: [8][]const u32 = @splat(&.{});
            var baseline: [8][1]u32 = undefined;
            var got: [8][1]u32 = undefined;
            var outs: [8][]u32 = undefined;
            for (&ds, &refs, &sms, &outs, 0..) |*d, *ref, *sm, *out, i| {
                d.* = f.draft(&driver, host[i * vocab ..][0..vocab]);
                d.logits.ptr += i * vocab * 2;
                d.fed0 += 13 * i;
                ref.* = d;
                sm.* = if (i == 6) null else .{ .seed = i * 7 + 19, .temperature = 0.7, .top_k = 20, .top_p = 0.95 };
                out.* = &got[i];
            }
            masks[7] = &.{1 << 19};
            const st: cuda.Stream = .{ .d = &driver, .handle = null };
            for (refs, sms, masks, &baseline) |d, sm, mask, *out| try draw.draws(&h, st, a, d, sm, mask, out);
            D.reset();
            try batch.drawsMany(&h, st, a, 0x4000, &refs, &sms, &masks, &outs);
            try t.expectEqualDeep(baseline, got);
            try t.expectEqualSlices(usize, &.{ 1, 2 }, D.functions[0..D.launches]);
            try t.expectEqualSlices(u32, &.{ 8, 8 }, D.grids[0..D.launches]);
            try t.expectEqual(@as(usize, 2), D.waits);
            // A lone stream takes its own per-stream draw: the same launches and waits as serial, no group download
            D.reset();
            try draw.draws(&h, st, a, refs[0], sms[0], masks[0], &baseline[0]);
            const serial: [2]usize = .{ D.launches, D.waits };
            var serial_fn: [8]usize = undefined;
            const serial_n = D.launches;
            @memcpy(serial_fn[0..serial_n], D.functions[0..serial_n]);
            D.reset();
            try batch.drawsMany(&h, st, a, 0x4000, refs[0..1], sms[0..1], masks[0..1], outs[0..1]);
            try t.expectEqual(baseline[0], got[0]);
            try t.expectEqual(serial, [2]usize{ D.launches, D.waits });
            try t.expectEqualSlices(usize, serial_fn[0..serial_n], D.functions[0..D.launches]);
            try t.expectEqual(@as(usize, 2), D.reads);
            // A mismatched K uses its complete smaller set; never a prefix of the larger column-ordered set.
            sms[1].?.top_k = 2;
            sms[1].?.top_p = 1;
            D.single_vals = vals[18..20];
            D.single_cols = cols[18..20];
            try draw.draws(&h, st, a, refs[1], sms[1], &.{}, &baseline[1]);
            // The recording per-stream result and the batch result both see that explicit two-candidate set.
            D.reset();
            try batch.drawsMany(&h, st, a, 0x4000, &refs, &sms, &masks, &outs);
            try t.expectEqualDeep(baseline[1], got[1]);
            try t.expectEqual(@as(usize, 3), D.waits);
            // Switch off restores each window's actual path; no group reduction is queued.
            h.draw_batch.on = false;
            D.reset();
            try batch.drawsMany(&h, st, a, 0x4000, &refs, &sms, &masks, &outs);
            try t.expectEqual(@as(usize, 8), D.waits);
        }

        test "Flash Next batch draws: a later bad row keeps stream publication order and leaves its output untouched" {
            var driver = D.driver();
            defer cuda.download_stage.closeDriver(&driver);
            var h = try f.head(&driver);
            defer h.artifact.deinit();
            var hosts: [2][mtp.max_rows * draw.topk_max * 3]u16 = undefined;
            var ds = [2]mtp.Draft{ f.draft(&driver, &hosts[0]), f.draft(&driver, &hosts[1]) };
            ds[1].rows = 2;
            ds[1].logits.ptr += vocab * 2;
            const sm: mtp.Sampling = .{ .seed = 71, .temperature = 1, .top_k = 2 };
            D.vals = &.{ 0x3f80, 0, 0x3f80, 0, 0x3f80, 0 };
            D.cols = &.{ 17, 5, 17, 5, -1, 5 };
            var first = [_]u32{99};
            var last = [_]u32{ 42, 43 };
            const st: cuda.Stream = .{ .d = &driver, .handle = null };
            try t.expectError(error.ProposalNonfinite, batch.drawsMany(&h, st, a, 0x4000, &.{ &ds[0], &ds[1] }, &.{ sm, sm }, &.{ &.{}, &.{} }, &.{ &first, &last }));
            try t.expect(first[0] != 99);
            try t.expectEqualSlices(u32, &.{ 42, 43 }, &last);
            try t.expectEqualSlices(usize, &.{ 2, 1 }, D.functions[0..D.launches]);
            try t.expectEqualSlices(u32, &.{ 3, 2 }, D.grids[0..D.launches]);
        }

        test "Flash Next batch draws: all 64 verify rows share one reduction without using a draft's 32-row scratch" {
            var driver = D.driver();
            defer cuda.download_stage.closeDriver(&driver);
            var h = try f.head(&driver);
            defer h.artifact.deinit();
            var host: [1]u16 = undefined;
            var x = f.draft(&driver, &host);
            var y = f.draft(&driver, &host);
            x.rows = 32;
            y.rows = 32;
            D.best = f.reduction(1, 2, 17);
            var first: [32]u32 = undefined;
            var second: [32]u32 = undefined;
            const st: cuda.Stream = .{ .d = &driver, .handle = null };
            try batch.drawsMany(&h, st, a, 0x4000, &.{ &x, &y }, &.{ null, null }, &.{ &.{}, &.{} }, &.{ &first, &second });
            try t.expectEqualSlices(u32, &@as([32]u32, @splat(17)), &first);
            try t.expectEqualSlices(u32, &first, &second);
            try t.expectEqualSlices(u32, &.{64}, D.grids[0..D.launches]);
            try t.expectEqual(@as(usize, 1), D.waits);
            try t.expectEqual(@as(usize, 1), D.reads);
            y.rows = 33;
            try t.expectError(error.ProposalScoreShape, batch.drawsMany(&h, st, a, 0x4000, &.{ &x, &y }, &.{ null, null }, &.{ &.{}, &.{} }, &.{ &first, &second }));
        }

        test "Flash Next batch draws: a paged draft's rows stay where its verify wrote them, a plain draft's are copied" {
            var driver = D.driver();
            defer cuda.download_stage.closeDriver(&driver);
            var h = try f.head(&driver);
            defer h.artifact.deinit();
            h.draw_batch.on = false; // every window takes its own draw, the path that copies a plain draft's rows
            var host: [1]u16 = undefined;
            var x = f.draft(&driver, &host);
            var y = f.draft(&driver, &host);
            x.logit_paged = true; // TF_FLASHNEXT_STATE_PAGES: no scores of its own
            x.logits.ptr = 0;
            x.window_scores = 0x4000;
            y.logits.ptr = 0x9000;
            D.reset();
            D.best = f.reduction(1, 2, 17);
            var first: [1]u32 = undefined;
            var second: [1]u32 = undefined;
            const st: cuda.Stream = .{ .d = &driver, .handle = null };
            try batch.drawsMany(&h, st, a, 0x4000, &.{ &x, &y }, &.{ null, null }, &.{ &.{}, &.{} }, &.{ &first, &second });
            try t.expectEqual(@as(usize, 1), D.copies);
            try t.expectEqual(@as(u64, 0x9000), D.copy_dst[0]);
            try t.expectEqual(@as(u64, 0x4000 + vocab * 2), D.copy_src[0]);
            try t.expectEqual(@as(u32, 17), first[0]);
            try t.expectEqual(@as(u32, 17), second[0]);
        }

        test "Flash Next batch draws: owned WFE waiter routes batch, verify, draft, and greedy-best waits" {
            const draft_draw = @import("cuda_draft_draw.zig").NS(S);
            const greedy_best = @import("cuda_greedy_best.zig").NS(S);
            const Mem = struct {
                var next_ptr: u64 = 0x10_0000;
                var allocs: usize = 0;
                var frees: usize = 0;
                fn alloc(p: *cuda.abi.DevicePtr, n: usize) callconv(.c) cuda.abi.Result {
                    allocs += 1;
                    p.* = next_ptr;
                    next_ptr += n;
                    return cuda.abi.success;
                }
                fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
                    frees += 1;
                    return cuda.abi.success;
                }
                fn failSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                    return cuda.abi.error_not_ready;
                }
            };
            Mem.allocs = 0;
            Mem.frees = 0;
            var driver = D.driver();
            defer cuda.download_stage.closeDriver(&driver);
            driver.api.cuMemAlloc_v2 = Mem.alloc;
            driver.api.cuMemFree_v2 = Mem.free;
            // Batch.init owns and cleans up its WFE waiter with zero leaks.
            var owned = try batch.Batch.init(a, &driver, true, 16);
            try t.expect(owned.waiter != null);
            const st: cuda.Stream = .{ .d = &driver, .handle = null };
            try owned.sync(st);
            try t.expectEqual(@as(usize, 1), D.waits);
            try t.expect(!owned.waiter.?.refused);
            owned.deinit(a);
            try t.expectEqual(@as(usize, 2), Mem.allocs);
            try t.expectEqual(@as(usize, 2), Mem.frees);
            // A failing stream sync proves all four draw wait paths route through host_wait.Waiter (setting refused).
            var h = try f.head(&driver);
            defer h.artifact.deinit();
            var waiter: cuda.host_wait.Waiter = .{};
            defer waiter.deinit();
            h.draw_batch.waiter = &waiter;
            driver.api.cuStreamSynchronize = Mem.failSync;
            var host: [4]u16 = @splat(0);
            var x = f.draft(&driver, &host);
            var y = f.draft(&driver, &host);
            var out0 = [_]u32{0};
            var out1 = [_]u32{0};
            try t.expectError(error.NotReady, batch.drawsMany(&h, st, a, 0x4000, &.{ &x, &y }, &.{ null, null }, &.{ &.{}, &.{} }, &.{ &out0, &out1 }));
            try t.expect(waiter.refused);
            waiter.refused = false;
            try t.expectError(error.NotReady, draw.draws(&h, st, a, &x, null, &.{}, &out0));
            try t.expect(waiter.refused);
            waiter.refused = false;
            try t.expectError(error.NotReady, draft_draw.single(&h, st, a, &x, 1, null, true));
            try t.expect(waiter.refused);
            waiter.refused = false;
            try t.expectError(error.NotReady, draft_draw.single(&h, st, a, &x, 1, null, false));
            try t.expect(waiter.refused);
            var gb: greedy_best.Best = .{
                .mod = undefined,
                .split_fns = undefined,
                .split = .{ .d = &driver, .ptr = 0x1000, .len = 16, .borrowed = true },
                .out = .{ .d = &driver, .ptr = 0x1000, .len = 16, .borrowed = true },
            };
            defer gb.waiter.deinit();
            try t.expectError(error.NotReady, gb.read(st));
            try t.expect(gb.waiter.refused);
        }
    };
}
