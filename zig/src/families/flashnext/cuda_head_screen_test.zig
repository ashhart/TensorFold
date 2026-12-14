//! Host backend operator, consumer, cleanup, FP32 enclosure, and negative-control tests for TF_FLASHNEXT_HEAD_SCREEN.
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const batch = @import("cuda_batch.zig").NS(S);
        const batch_head = @import("cuda_batch_head.zig").NS(S);
        const draw_batch = @import("cuda_draw_batch.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const hs = @import("cuda_head_screen.zig").NS(S);
        const affine = @import("cuda_draft_affine.zig");
        const t = std.testing;

        const vocab = wt.vocab;
        const dims = wt.dims;

        fn bfToF32(bits16: u16) f32 {
            return @bitCast(@as(u32, bits16) << 16);
        }

        fn f32ToBfRound(v: f32) f32 {
            return bfToF32(affine.bf16(v));
        }

        const RoundedResult = struct {
            exact_f32: f32,
            exact_bf16: f32,
            q4_f32: f32,
            xnorm_f32: f32,
            ub_f32: f32,
        };

        /// Simulates FP32 rounded GPU math of fn_head_xs_norm, affine8_wide.cuh, and fn_head_rescore_wide.
        fn simulateRoundedRow(
            row: []const u8,
            words: []const u32,
            scales: []const u16,
            biases: []const u16,
            bound: f32,
            x_bf: []const u16,
        ) RoundedResult {
            const kg = dims / 64;
            var xs: [dims / 64]f32 = undefined;
            var row_sq: f32 = 0;
            for (0..kg) |g| {
                var gs: f32 = 0;
                var gsq: f32 = 0;
                // Match fn_head_xs_norm 8-wide pair-tree accumulation per group-64.
                for (0..8) |lane| {
                    const base = g * 64 + lane * 8;
                    const f0 = bfToF32(x_bf[base + 0]);
                    const f1 = bfToF32(x_bf[base + 1]);
                    const f2 = bfToF32(x_bf[base + 2]);
                    const f3 = bfToF32(x_bf[base + 3]);
                    const f4 = bfToF32(x_bf[base + 4]);
                    const f5 = bfToF32(x_bf[base + 5]);
                    const f6 = bfToF32(x_bf[base + 6]);
                    const f7 = bfToF32(x_bf[base + 7]);
                    gs += ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
                    gsq += ((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3)) + ((f4 * f4 + f5 * f5) + (f6 * f6 + f7 * f7));
                }
                xs[g] = gs;
                row_sq += gsq;
            }
            const xnorm: f32 = @sqrt(row_sq);
            // Exact BF16 MMA accumulation in FP32 across K/16 steps + BF16 rounding.
            var exact_acc: f32 = 0;
            for (0..dims) |k| {
                const wv = bfToF32(std.mem.readInt(u16, row[k * 2 ..][0..2], .little));
                const xv = bfToF32(x_bf[k]);
                exact_acc = @mulAdd(f32, wv, xv, exact_acc);
            }
            const exact_bf = f32ToBfRound(exact_acc);
            // Shadow 4-bit GEMV: group-64 q4 dot + fmaf(xs[g], bi, fmaf(d, sc, acc)), matching affine8_wide.cuh.
            var q4_acc: f32 = 0;
            for (0..kg) |g| {
                var d: f32 = 0;
                for (0..64) |i| {
                    const k = g * 64 + i;
                    const bit = k * hs.bits;
                    const code: u32 = (words[bit / 32] >> @intCast(bit % 32)) & ((@as(u32, 1) << hs.bits) - 1);
                    d = @mulAdd(f32, @floatFromInt(code), bfToF32(x_bf[k]), d);
                }
                const sc = bfToF32(scales[g]);
                const bi = bfToF32(biases[g]);
                q4_acc = @mulAdd(f32, xs[g], bi, @mulAdd(f32, d, sc, q4_acc));
            }
            const ub = @mulAdd(f32, bound, xnorm, q4_acc);
            return .{ .exact_f32 = exact_acc, .exact_bf16 = exact_bf, .q4_f32 = q4_acc, .xnorm_f32 = xnorm, .ub_f32 = ub };
        }

        /// Mirrors fn_head_cert_mask64: a competing row with exact_bf16 >= l_best must never be pruned (ub < thresh).
        fn checkRoundedCertificate(res: RoundedResult, l_best: f32) !void {
            if (!std.math.isFinite(l_best) or !std.math.isFinite(res.xnorm_f32)) return; // fallback rescored all blocks
            if (res.exact_bf16 < l_best) return; // strictly dominated, pruning is valid
            const thresh: f32 = l_best - @max(@abs(l_best) * (1.0 / 128.0), 1e-6);
            if (res.ub_f32 < thresh) return error.CertificateViolated;
        }

        test "head screen: flag parsing refuses blank/whitespace and shared sizes match kernels" {
            try t.expect(!try hs.setting(null));
            try t.expect(!try hs.setting("0"));
            try t.expect(try hs.setting("1"));
            for ([_][]const u8{ "", " ", "\t", " \t\r\n", " 0", "0 ", " 1", "1 ", "2", "true", "-1" }) |bad| {
                try t.expectError(error.InvalidEnvironment, hs.setting(bad));
            }
            try t.expectError(error.UnexpectedTensor, hs.GreedyBestOut.init(0));
            const ok = try hs.GreedyBestOut.init(0x2000);
            try t.expectEqual(@as(u64, 0x2000), ok.ptr);
            try t.expectEqual(@as(usize, 3880), hs.blocks);
            try t.expectEqual(@as(u32, 18432), hs.screen16_smem);
            try t.expectEqual(@as(u32, 27136), hs.screen32_smem);
            try t.expectEqual(@as(u32, 34304), hs.screen64_smem);
            try t.expectEqual(@as(u32, 61696), hs.screen128_smem);
            try t.expectEqual(@as(u32, 24576), hs.rescore16_shared);
            try t.expectEqual(@as(u32, 24576), hs.rescore32_shared);
            try t.expectEqual(@as(u32, 36864), hs.rescore64_shared);
            try t.expectEqual(@as(usize, 64), hs.chunk);
            try t.expectEqual(@as(usize, 128), hs.screen_chunk);
        }

        test "head screen: real batch_head operator restricts screen to typed greedy_best and enforces error controls" {
            const FakeScreen = struct {
                calls: *usize,
                last_best: *u64,
                last_n: *usize,
                pub fn projectGreedyBest(sc: *const @This(), _: anytype, _: anytype, best: hs.GreedyBestOut, n: usize) !void {
                    sc.calls.* += 1;
                    sc.last_best.* = best.ptr;
                    sc.last_n.* = n;
                }
            };
            const FakeCollective = struct {
                world: usize = 2,
                pub fn gather(_: @This(), _: cuda.Stream, _: u64, _: u64, _: usize) !void {}
            };
            const FakePass = struct {
                stream: cuda.Stream = .{ .d = undefined, .handle = null },
                rows: usize = 20,
                pending_f32: bool = false,
                s: struct {
                    h: u64 = 0x100,
                    pss: u64 = 0x200,
                    inj: u64 = 0x300,
                    y: u64 = 0x400,
                    wts: u64 = 0x500,
                    moe_f32: u64 = 0x600,
                    slots: usize = 8,
                    mixed: u64 = 0x700,
                    xsm: u64 = 0x800,
                    logits: u64 = 0x900,
                    dummy: u64 = 0xa00,
                    cap: usize = 64,
                    head_rows: usize = 64,
                    head_local: u64 = 0xb00,
                } = .{},
                m: struct {
                    mixer: u8 = 0,
                    head: struct { n: usize = vocab } = .{},
                    screen: ?*const FakeScreen = null,
                    collective: ?FakeCollective = null,
                } = .{},
                hooks: batch.Hooks = .{},
                lanes: []const batch.Lane = &.{},
                exact_calls: usize = 0,
                exact_out: u64 = 0,
                exact_n: usize = 0,
                copies: usize = 0,
                pub fn writeback(_: *@This(), _: usize, _: usize) !void {}
                pub fn copy(p: *@This(), _: u64, _: u64, _: usize) !void {
                    p.copies += 1;
                }
                pub fn copyCols(_: *@This(), _: u64, _: usize, _: u64, _: usize, _: usize, _: usize) !void {}
                pub fn readout(_: *@This(), _: u8, _: usize, _: usize) !void {}
                pub fn readoutKeep(_: *@This(), _: u8, _: usize, _: usize, _: batch.HcKeep) !void {}
                pub fn lane(p: *@This(), _: u64, _: u64, _: anytype, out: u64, _: u64, n: usize, _: usize) !usize {
                    p.exact_calls += 1;
                    p.exact_out = out;
                    p.exact_n = n;
                    return 1;
                }
                pub fn projectHead(p: *@This(), out: u64, n: usize) !void {
                    return batch_head.projectHead(p, out, n);
                }
                pub fn complete(_: *@This()) !void {}
            };

            var screen_calls: usize = 0;
            var last_best: u64 = 0;
            var last_n: usize = 0;
            const sc: FakeScreen = .{ .calls = &screen_calls, .last_best = &last_best, .last_n = &last_n };

            // (a) Full-logit / sampled / top-k / masked (.all, greedy_best == null) ALWAYS uses exact BF16.
            var p: FakePass = .{};
            p.m.screen = &sc;
            p.hooks = .{ .logits = .all, .logits_out = 0x5000, .greedy_best = null };
            try batch_head.head(&p, null);
            try t.expectEqual(@as(usize, 0), screen_calls);
            try t.expectEqual(@as(usize, 1), p.exact_calls);
            try t.expectEqual(@as(u64, 0x5000), p.exact_out);
            try t.expectEqual(@as(usize, 20), p.exact_n);

            // (b) .last prompt/decode consumer ALWAYS uses exact BF16 even when screen is loaded.
            p = .{};
            p.m.screen = &sc;
            p.hooks = .{ .logits = .last };
            try batch_head.head(&p, null);
            try t.expectEqual(@as(usize, 0), screen_calls);
            try t.expectEqual(@as(usize, 1), p.exact_calls);
            try t.expectEqual(@as(usize, 1), p.exact_n);

            // (c) Direct projectHead ALWAYS uses exact BF16 even when screen is loaded.
            p = .{};
            p.m.screen = &sc;
            try batch_head.projectHead(&p, 0x6000, 12);
            try t.expectEqual(@as(usize, 0), screen_calls);
            try t.expectEqual(@as(usize, 1), p.exact_calls);
            try t.expectEqual(@as(u64, 0x6000), p.exact_out);

            // (d) Typed unmasked greedy token-only consumer (.all with greedy_best != null) dispatches the screen.
            p = .{};
            p.m.screen = &sc;
            p.hooks = .{ .logits = .all, .logits_out = 0x5000, .greedy_best = try hs.GreedyBestOut.init(0x9000) };
            try batch_head.head(&p, null);
            try t.expectEqual(@as(usize, 1), screen_calls);
            try t.expectEqual(@as(u64, 0x9000), last_best);
            try t.expectEqual(@as(usize, 20), last_n);
            try t.expectEqual(@as(usize, 0), p.exact_calls);

            // (e) Error controls: host_logits, missing screen, or sharded head with greedy_best are refused explicitly.
            var host_buf: [16]u8 = undefined;
            try t.expectError(error.UnexpectedTensor, batch_head.head(&p, &host_buf));
            p.m.screen = null;
            try t.expectError(error.UnexpectedTensor, batch_head.head(&p, null));
            p.m.screen = &sc;
            p.m.head.n = vocab / 2;
            try t.expectError(error.UnexpectedTensor, batch_head.head(&p, null));
        }

        test "head screen: head cleanup errdefer fires before fallible screen construction" {
            const MockHead = struct {
                freed: *usize,
                pub fn free(h: *@This()) void {
                    h.freed.* += 1;
                }
            };
            const Loader = struct {
                freed: *usize,
                fail: bool = false,
                pub fn run(l: @This()) !MockHead {
                    if (l.fail) return error.OutOfMemory;
                    return .{ .freed = l.freed };
                }
            };
            const Builder = struct {
                built: *usize,
                fail: bool = false,
                pub fn run(b: @This()) !u64 {
                    b.built.* += 1;
                    if (b.fail) return error.OutOfMemory;
                    return 0x42;
                }
            };

            // Screen construction failure must free the already-allocated head exactly once.
            var freed: usize = 0;
            var built: usize = 0;
            try t.expectError(
                error.OutOfMemory,
                hs.initWithHeadCleanup(MockHead, u64, Loader{ .freed = &freed }, Builder{ .built = &built, .fail = true }, true),
            );
            try t.expectEqual(@as(usize, 1), built);
            try t.expectEqual(@as(usize, 1), freed);

            // Success leaves head live (0 frees) and returns the built screen.
            freed = 0;
            built = 0;
            var res = try hs.initWithHeadCleanup(MockHead, u64, Loader{ .freed = &freed }, Builder{ .built = &built }, true);
            try t.expectEqual(@as(usize, 1), built);
            try t.expectEqual(@as(usize, 0), freed);
            try t.expectEqual(@as(?u64, 0x42), res.screen);
            res.head.free();
            try t.expectEqual(@as(usize, 1), freed);

            // Disabled screen skips builder completely and leaves head live.
            freed = 0;
            built = 0;
            var off = try hs.initWithHeadCleanup(MockHead, u64, Loader{ .freed = &freed }, Builder{ .built = &built, .fail = true }, false);
            try t.expectEqual(@as(usize, 0), built);
            try t.expectEqual(@as(usize, 0), freed);
            try t.expectEqual(@as(?u64, null), off.screen);
            off.head.free();
        }

        test "head screen: drawsManyReady refuses precomputed greedy argmax for sampled, masked, or lone consumers" {
            const FakeHead = struct {
                draw_batch: draw_batch.Batch = .{ .device = .{ .d = undefined, .ptr = 0x1000, .len = 0 }, .scores = .{ .d = undefined, .ptr = 0, .len = 0 }, .host = &.{}, .on = true },
                pub fn best(_: @This(), _: cuda.Stream, _: u64, _: usize, _: usize, _: usize, _: u64) !void {
                    return error.ShouldNotBeCalled;
                }
                pub fn topk(_: @This(), _: cuda.Stream, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64, _: u64) !void {
                    return error.ShouldNotBeCalled;
                }
                pub fn pick(_: @This(), _: cuda.Stream, _: u64, _: usize, _: usize, _: u64) !void {
                    return error.ShouldNotBeCalled;
                }
            };
            var d0: mtp.Draft = undefined;
            var d1: mtp.Draft = undefined;
            d0.rows = 10;
            d1.rows = 10;
            const ds = [_]*mtp.Draft{ &d0, &d1 };
            var out0: [10]u32 = undefined;
            var out1: [10]u32 = undefined;
            const outs = [_][]u32{ &out0, &out1 };
            const empty_masks = [_][]const u32{ &.{}, &.{} };
            const st: cuda.Stream = .{ .d = undefined, .handle = null };
            const h: FakeHead = .{};

            // Sampled consumer rejected when best_ready == true.
            const sampled_sms = [_]?mtp.Sampling{ null, .{ .seed = 1, .temperature = 0.7, .top_k = 40 } };
            try t.expectError(error.ProposalScoreShape, draw_batch.drawsManyReady(h, st, t.allocator, 0x2000, &ds, &sampled_sms, &empty_masks, &outs, true));

            // Masked consumer rejected when best_ready == true.
            const mask = [_]u32{ 1, 2, 3 };
            const masked = [_][]const u32{ &.{}, &mask };
            const greedy_sms = [_]?mtp.Sampling{ null, null };
            try t.expectError(error.ProposalScoreShape, draw_batch.drawsManyReady(h, st, t.allocator, 0x2000, &ds, &greedy_sms, &masked, &outs, true));

            // Lone consumer and disabled draw_batch rejected when best_ready == true.
            try t.expectError(error.ProposalScoreShape, draw_batch.drawsManyReady(h, st, t.allocator, 0x2000, ds[0..1], greedy_sms[0..1], empty_masks[0..1], outs[0..1], true));
            const h_off: FakeHead = .{ .draw_batch = .{ .device = .{ .d = undefined, .ptr = 0x1000, .len = 0 }, .scores = .{ .d = undefined, .ptr = 0, .len = 0 }, .host = &.{}, .on = false } };
            try t.expectError(error.ProposalScoreShape, draw_batch.drawsManyReady(h_off, st, t.allocator, 0x2000, &ds, &greedy_sms, &empty_masks, &outs, true));
        }

        test "head screen: conservative FP32 enclosure holds on smooth, outlier, cancellation, subnormal rows and fails negative control" {
            var row: [dims * 2]u8 = undefined;
            var x_bf: [dims]u16 = undefined;
            var words: [dims * hs.bits / 32]u32 = undefined;
            var scales: [dims / 64]u16 = undefined;
            var biases: [dims / 64]u16 = undefined;

            // (a) Smooth and outlier rows under realistic inputs.
            for ([_]f32{ 0.05, 4.0 }) |amp| {
                for (0..dims) |k| {
                    const base_w: f32 = @sin(@as(f32, @floatFromInt(k)) * 0.13) * amp;
                    const wv: f32 = if (k % 64 == 7) base_w * 5.0 else base_w;
                    std.mem.writeInt(u16, row[k * 2 ..][0..2], affine.bf16(wv), .little);
                    x_bf[k] = affine.bf16(@cos(@as(f32, @floatFromInt(k)) * 0.07));
                }
                const bound = try hs.narrowRow(&row, hs.bits, &words, &scales, &biases);
                const res = simulateRoundedRow(&row, &words, &scales, &biases, bound, &x_bf);
                try checkRoundedCertificate(res, res.exact_bf16);
                try t.expect(res.ub_f32 >= res.exact_f32);
            }

            // (b) Adversarial cancellation row: bias ~= -10, scale*q ~= +10 across group, w ~= 0 except outlier.
            for (0..dims) |k| {
                const wv: f32 = if (k % 64 == 0) -10.0 else if (k % 64 == 1) 1e-3 else 0.0;
                std.mem.writeInt(u16, row[k * 2 ..][0..2], affine.bf16(wv), .little);
                x_bf[k] = affine.bf16(if (k % 2 == 0) 1.5 else -1.5);
            }
            const cancel_bound = try hs.narrowRow(&row, hs.bits, &words, &scales, &biases);
            const cancel_res = simulateRoundedRow(&row, &words, &scales, &biases, cancel_bound, &x_bf);
            try checkRoundedCertificate(cancel_res, cancel_res.exact_bf16);
            try t.expect(cancel_res.ub_f32 >= cancel_res.exact_f32);

            // (c) Subnormal-underflow x (x_k^2 underflows FP32 to 0 so xnorm == 0): 1e-6 floor encloses dot.
            const tiny_x = affine.bf16(1e-25);
            @memset(&x_bf, tiny_x);
            const sub_res = simulateRoundedRow(&row, &words, &scales, &biases, cancel_bound, &x_bf);
            try t.expectEqual(@as(f32, 0.0), sub_res.xnorm_f32);
            try checkRoundedCertificate(sub_res, sub_res.exact_bf16);

            // (d) Non-finite and over-ceiling weights are rejected explicitly.
            std.mem.writeInt(u16, row[0..2], 0x7fc0, .little); // BF16 NaN
            try t.expectError(error.UnexpectedTensor, hs.narrowRow(&row, hs.bits, &words, &scales, &biases));
            std.mem.writeInt(u16, row[0..2], 0x7f80, .little); // BF16 +Inf
            try t.expectError(error.UnexpectedTensor, hs.narrowRow(&row, hs.bits, &words, &scales, &biases));
            for (0..dims) |k| std.mem.writeInt(u16, row[k * 2 ..][0..2], affine.bf16(1e9), .little);
            try t.expectError(error.UnexpectedTensor, hs.narrowRow(&row, hs.bits, &words, &scales, &biases));

            // (e) Negative control: weakening the certified bound on a residual-aligned row MUST fail cert check.
            for (0..dims) |k| {
                const wv: f32 = @sin(@as(f32, @floatFromInt(k)) * 0.13) * 4.0;
                std.mem.writeInt(u16, row[k * 2 ..][0..2], affine.bf16(wv), .little);
            }
            const good_bound = try hs.narrowRow(&row, hs.bits, &words, &scales, &biases);
            // Align x with the true quantization residual e = W - Q(W) so exact_dot - q4_dot ~= ||e||_2 * ||x||_2.
            for (0..dims) |k| {
                const g = k / 64;
                const sc = bfToF32(scales[g]);
                const bi = bfToF32(biases[g]);
                const bit = k * hs.bits;
                const code: u32 = (words[bit / 32] >> @intCast(bit % 32)) & ((@as(u32, 1) << hs.bits) - 1);
                const wv = bfToF32(std.mem.readInt(u16, row[k * 2 ..][0..2], .little));
                const err_k = wv - (sc * @as(f32, @floatFromInt(code)) + bi);
                x_bf[k] = affine.bf16(err_k * 100.0);
            }
            const good_res = simulateRoundedRow(&row, &words, &scales, &biases, good_bound, &x_bf);
            try checkRoundedCertificate(good_res, good_res.exact_bf16);
            const sabotaged_res = simulateRoundedRow(&row, &words, &scales, &biases, good_bound * 0.25, &x_bf);
            try t.expectError(error.CertificateViolated, checkRoundedCertificate(sabotaged_res, sabotaged_res.exact_bf16));
        }
    };
}
