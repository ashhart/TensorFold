const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Bit-exact ReplaySSM CPU mirrors: null state_out, thresholds/wrap, folded keeps, and partial acceptance.
        const std = @import("std");
        const cuda = @import("cuda");
        const core = @import("core");
        const parts = @import("cuda_batch_state.zig").NS(S);
        const Draft = @import("cuda_mtp.zig").NS(S).Draft;
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const c = core.contract.spec;
        const t = std.testing;

        const H_NK: usize = 2;
        const H_NV: usize = 4;
        const H_DK: usize = 128;
        const H_DV: usize = 16;
        const H_TAPS: usize = 4;
        const H_CONV_C: usize = 2 * H_NK * H_DK + H_NV * H_DV;
        const H_PROJ_W: usize = H_CONV_C + H_NV * H_DV + 2 * H_NV;
        const LR: usize = parts.late_rows;
        const STORE_ABOVE: usize = parts.late_store;

        fn bf(x: f32) f32 {
            return c.fromBf16(c.toBf16(x));
        }

        fn warpSum32(lanes: [32]f32) f32 {
            var x = lanes;
            var off: usize = 16;
            while (off >= 1) : (off >>= 1) {
                var next: [32]f32 = undefined;
                for (0..32) |l| next[l] = x[l] + x[l ^ off];
                x = next;
            }
            return x[0];
        }

        fn gdnStepBatch(comptime R: usize, s: *[R][32][4]f32, k: []const f32, v: [R]f32, gv: f32, beta: f32) void {
            var kv: [R][32]f32 = undefined;
            for (0..32) |lane| for (0..R) |j| {
                var acc: f32 = 0;
                for (0..4) |i| {
                    s[j][lane][i] = s[j][lane][i] * gv;
                    acc = acc + s[j][lane][i] * k[lane * 4 + i];
                }
                kv[j][lane] = acc;
            };
            for (0..R) |j| {
                const delta = (v[j] - warpSum32(kv[j])) * beta;
                for (0..32) |lane| for (0..4) |i| {
                    s[j][lane][i] = s[j][lane][i] + k[lane * 4 + i] * delta;
                };
            }
        }

        fn gdnOutBatch(comptime R: usize, s: *const [R][32][4]f32, q: []const f32) [R]f32 {
            var out: [R]f32 = undefined;
            for (0..R) |j| {
                var lanes: [32]f32 = undefined;
                for (0..32) |lane| {
                    var acc: f32 = 0;
                    for (0..4) |i| acc = acc + s[j][lane][i] * q[lane * 4 + i];
                    lanes[lane] = acc;
                }
                out[j] = bf(warpSum32(lanes));
            }
            return out;
        }

        fn refRowsTo(qn: []const f32, kn: []const f32, v: []const f32, gb: []const f32, state_in: []const f32, state_out: []f32, rows: usize, ys_out: []f32) void {
            @memcpy(state_out, state_in);
            for (0..H_NV) |hv| {
                const hk = hv / (H_NV / H_NK);
                for (0..H_DV) |row| {
                    const sbase = (hv * H_DV + row) * H_DK;
                    for (0..rows) |r| {
                        const kbase = (r * H_NK + hk) * H_DK;
                        const vv = v[(r * H_NV + hv) * H_DV + row];
                        const gv = gb[(r * H_NV + hv) * 2];
                        const beta = gb[(r * H_NV + hv) * 2 + 1];
                        var lanes: [32]f32 = undefined;
                        for (0..32) |lane| {
                            var acc: f32 = 0;
                            for (0..4) |i| {
                                state_out[sbase + lane * 4 + i] = state_out[sbase + lane * 4 + i] * gv;
                                acc = acc + state_out[sbase + lane * 4 + i] * kn[kbase + lane * 4 + i];
                            }
                            lanes[lane] = acc;
                        }
                        const delta = (vv - warpSum32(lanes)) * beta;
                        for (0..32) |lane| {
                            var o: f32 = 0;
                            for (0..4) |i| {
                                state_out[sbase + lane * 4 + i] = state_out[sbase + lane * 4 + i] + kn[kbase + lane * 4 + i] * delta;
                                o = o + state_out[sbase + lane * 4 + i] * qn[kbase + lane * 4 + i];
                            }
                            lanes[lane] = o;
                        }
                        ys_out[(r * H_NV + hv) * H_DV + row] = bf(warpSum32(lanes));
                    }
                }
            }
        }

        fn runReplayChain(
            comptime R: usize,
            qn: []const f32,
            log_k: []const f32,
            log_v: []const f32,
            log_gb: []const f32,
            first: usize,
            np: usize,
            store_above: usize,
            state_in: []f32,
            state_out: ?[]f32,
            rows: usize,
            ys_out: []f32,
        ) void {
            for (0..H_NV) |hv| {
                const hk = hv / (H_NV / H_NK);
                var row0: usize = 0;
                while (row0 < H_DV) : (row0 += R) {
                    var s: [R][32][4]f32 = undefined;
                    for (0..R) |j| {
                        const sbase = (hv * H_DV + row0 + j) * H_DK;
                        for (0..32) |lane| for (0..4) |i| {
                            s[j][lane][i] = state_in[sbase + lane * 4 + i];
                        };
                    }
                    var lr = first;
                    for (0..np) |_| {
                        var vv: [R]f32 = undefined;
                        for (0..R) |j| vv[j] = log_v[(lr * H_NV + hv) * H_DV + row0 + j];
                        gdnStepBatch(R, &s, log_k[(lr * H_NK + hk) * H_DK ..][0..H_DK], vv, log_gb[(lr * H_NV + hv) * 2], log_gb[(lr * H_NV + hv) * 2 + 1]);
                        lr = (lr + 1) % LR;
                    }
                    if ((state_out != null or rows > 1) and np > store_above) {
                        for (0..R) |j| {
                            const sbase = (hv * H_DV + row0 + j) * H_DK;
                            for (0..32) |lane| for (0..4) |i| {
                                state_in[sbase + lane * 4 + i] = s[j][lane][i];
                            };
                        }
                    }
                    for (0..rows) |r| {
                        var vv: [R]f32 = undefined;
                        for (0..R) |j| vv[j] = log_v[(lr * H_NV + hv) * H_DV + row0 + j];
                        gdnStepBatch(R, &s, log_k[(lr * H_NK + hk) * H_DK ..][0..H_DK], vv, log_gb[(lr * H_NV + hv) * 2], log_gb[(lr * H_NV + hv) * 2 + 1]);
                        const o = gdnOutBatch(R, &s, qn[(r * H_NK + hk) * H_DK ..][0..H_DK]);
                        for (0..R) |j| ys_out[(r * H_NV + hv) * H_DV + row0 + j] = o[j];
                        lr = (lr + 1) % LR;
                    }
                    const dst: ?[]f32 = if (state_out) |so| so else if (rows == 1) state_in else null;
                    if (dst) |d| {
                        for (0..R) |j| {
                            const sbase = (hv * H_DV + row0 + j) * H_DK;
                            for (0..32) |lane| for (0..4) |i| {
                                d[sbase + lane * 4 + i] = s[j][lane][i];
                            };
                        }
                    }
                }
            }
        }

        fn foldKeepAndRoll(proj: []const u16, conv_in: []const u16, rows: usize, keep: usize, keep_proj: []u16, keep_hist: []u16, conv_out: []u16) void {
            const hist_rows = H_TAPS - 1;
            for (0..rows) |r| for (0..H_CONV_C) |ch| {
                keep_proj[r * H_CONV_C + ch] = proj[r * H_PROJ_W + ch];
                if (r == 0) for (0..hist_rows) |at| {
                    keep_hist[at * H_CONV_C + ch] = conv_in[at * H_CONV_C + ch];
                };
            };
            for (0..hist_rows) |slot| {
                const src_idx = keep + slot;
                for (0..H_CONV_C) |ch| {
                    conv_out[slot * H_CONV_C + ch] = if (src_idx < hist_rows) keep_hist[src_idx * H_CONV_C + ch] else keep_proj[(src_idx - hist_rows) * H_CONV_C + ch];
                }
            }
        }

        fn refShiftWindow(conv_in: []const u16, proj: []const u16, keep: usize, conv_out: []u16) void {
            const hist_rows = H_TAPS - 1;
            for (0..hist_rows) |slot| {
                const src_idx = keep + slot;
                for (0..H_CONV_C) |ch| {
                    conv_out[slot * H_CONV_C + ch] = if (src_idx < hist_rows) conv_in[src_idx * H_CONV_C + ch] else proj[(src_idx - hist_rows) * H_PROJ_W + ch];
                }
            }
        }

        fn expectBitsF32(a: []const f32, b: []const f32) !void {
            try t.expectEqual(a.len, b.len);
            for (a, b) |x, y| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
        }

        test "ReplaySSM: null state_out, thresholds, and ring wrap match fn_gdn_rows_to to 0 bits for 4-row and 2-row chains" {
            var arena: std.heap.ArenaAllocator = .init(t.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            const state_len = H_NV * H_DV * H_DK;
            const log_k = try a.alloc(f32, LR * H_NK * H_DK);
            const log_v = try a.alloc(f32, LR * H_NV * H_DV);
            const log_gb = try a.alloc(f32, LR * H_NV * 2);
            const qn = try a.alloc(f32, 16 * H_NK * H_DK);
            const st0 = try a.alloc(f32, state_len);
            var prng = std.Random.DefaultPrng.init(0x5253_534d);
            const rng = prng.random();
            for (log_k) |*x| x.* = (rng.float(f32) * 2 - 1) * 0.1;
            for (log_v) |*x| x.* = (rng.float(f32) * 2 - 1) * 1.0;
            for (0..LR * H_NV) |i| {
                log_gb[2 * i] = 0.6 + 0.35 * rng.float(f32);
                log_gb[2 * i + 1] = 0.1 + 0.7 * rng.float(f32);
            }
            for (qn) |*x| x.* = (rng.float(f32) * 2 - 1) * 0.1;
            for (st0) |*x| x.* = (rng.float(f32) * 2 - 1) * 0.5;

            const Case = struct { first: usize, np: usize, rows: usize };
            const cases = [_]Case{
                .{ .first = 0, .np = 0, .rows = 1 },
                .{ .first = 45, .np = STORE_ABOVE, .rows = 1 },
                .{ .first = 42, .np = STORE_ABOVE + 5, .rows = 1 },
                .{ .first = 44, .np = STORE_ABOVE, .rows = 8 },
                .{ .first = 40, .np = STORE_ABOVE + 1, .rows = 9 },
            };
            const st_in = try a.alloc(f32, state_len);
            const st_out = try a.alloc(f32, state_len);
            const mid_ref = try a.alloc(f32, state_len);
            const end_ref = try a.alloc(f32, state_len);
            const ys_got = try a.alloc(f32, 16 * H_NV * H_DV);
            const ys_ref = try a.alloc(f32, 16 * H_NV * H_DV);
            const flat_k = try a.alloc(f32, LR * H_NK * H_DK);
            const flat_v = try a.alloc(f32, LR * H_NV * H_DV);
            const flat_gb = try a.alloc(f32, LR * H_NV * 2);
            const zero_q = try a.alloc(f32, LR * H_NK * H_DK);
            @memset(zero_q, 0);
            const drop_ys = try a.alloc(f32, LR * H_NV * H_DV);

            for (cases) |cs| {
                for (0..cs.np + cs.rows) |i| {
                    const slot = (cs.first + i) % LR;
                    @memcpy(flat_k[i * H_NK * H_DK ..][0 .. H_NK * H_DK], log_k[slot * H_NK * H_DK ..][0 .. H_NK * H_DK]);
                    @memcpy(flat_v[i * H_NV * H_DV ..][0 .. H_NV * H_DV], log_v[slot * H_NV * H_DV ..][0 .. H_NV * H_DV]);
                    @memcpy(flat_gb[i * H_NV * 2 ..][0 .. H_NV * 2], log_gb[slot * H_NV * 2 ..][0 .. H_NV * 2]);
                }
                if (cs.np > 0) refRowsTo(zero_q, flat_k, flat_v, flat_gb, st0, mid_ref, cs.np, drop_ys) else @memcpy(mid_ref, st0);
                refRowsTo(qn, flat_k[cs.np * H_NK * H_DK ..], flat_v[cs.np * H_NV * H_DV ..], flat_gb[cs.np * H_NV * 2 ..], mid_ref, end_ref, cs.rows, ys_ref[0 .. cs.rows * H_NV * H_DV]);

                inline for (.{ 4, 2 }) |R| {
                    @memcpy(st_in, st0);
                    runReplayChain(R, qn, log_k, log_v, log_gb, cs.first, cs.np, STORE_ABOVE, st_in, null, cs.rows, ys_got[0 .. cs.rows * H_NV * H_DV]);
                    try expectBitsF32(ys_got[0 .. cs.rows * H_NV * H_DV], ys_ref[0 .. cs.rows * H_NV * H_DV]);
                    try expectBitsF32(st_in, if (cs.rows == 1) end_ref else if (cs.np > STORE_ABOVE) mid_ref else st0);

                    @memcpy(st_in, st0);
                    runReplayChain(R, qn, log_k, log_v, log_gb, cs.first, cs.np, STORE_ABOVE, st_in, st_out, cs.rows, ys_got[0 .. cs.rows * H_NV * H_DV]);
                    try expectBitsF32(ys_got[0 .. cs.rows * H_NV * H_DV], ys_ref[0 .. cs.rows * H_NV * H_DV]);
                    try expectBitsF32(st_out, end_ref);
                    try expectBitsF32(st_in, if (cs.np > STORE_ABOVE) mid_ref else st0);
                }
            }
        }

        test "ReplaySSM: multi-round partial acceptance, threshold wrap, folded keep histories, and drain match serial 1-row to 0 bits" {
            var arena: std.heap.ArenaAllocator = .init(t.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            const state_len = H_NV * H_DV * H_DK;
            const hist_len = (H_TAPS - 1) * H_CONV_C;
            const Round = struct { rows: usize, keep: usize };
            const rounds = [_]Round{
                .{ .rows = 8, .keep = 3 },
                .{ .rows = 9, .keep = 9 },
                .{ .rows = 8, .keep = 5 },
                .{ .rows = 10, .keep = 4 },
                .{ .rows = 12, .keep = 12 },
                .{ .rows = 10, .keep = 6 },
                .{ .rows = 8, .keep = 5 },
                .{ .rows = 8, .keep = 4 },
                .{ .rows = 1, .keep = 1 },
            };
            var prng = std.Random.DefaultPrng.init(0x7061_7274);
            const rng = prng.random();
            const st_replay = try a.alloc(f32, state_len);
            const st_serial = try a.alloc(f32, state_len);
            for (st_replay) |*x| x.* = (rng.float(f32) * 2 - 1) * 0.25;
            @memcpy(st_serial, st_replay);
            const conv_replay = try a.alloc(u16, hist_len);
            const conv_serial = try a.alloc(u16, hist_len);
            for (conv_replay) |*x| x.* = c.toBf16(rng.float(f32) * 2 - 1);
            @memcpy(conv_serial, conv_replay);
            const log_k = try a.alloc(f32, LR * H_NK * H_DK);
            const log_v = try a.alloc(f32, LR * H_NV * H_DV);
            const log_gb = try a.alloc(f32, LR * H_NV * 2);

            var drv: cuda.Driver = undefined;
            var dummy_states: [wt.linear_n]cuda.DeviceBuffer = undefined;
            for (&dummy_states, 0..) |*s, i| s.* = .{ .d = &drv, .ptr = 0x1000_0000 + i * 0x10000, .len = 64, .borrowed = true };
            var seq: prompt.Seq = undefined;
            seq.state = &dummy_states;
            var draft: Draft = .{ .gen = 1, .gpa = t.allocator, .cap = 0, .rows_cap = 16, .kc = undefined, .vc = undefined, .ikc = undefined, .pooled = undefined, .streams = undefined, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = .{ .d = &drv, .ptr = 0x2000_0000, .len = 64, .borrowed = true }, .log = .{ .d = &drv, .ptr = 0x3000_0000, .len = Draft.logBytes(), .borrowed = true }, .host = &.{}, .layout = .of(.full) };

            var saw_wrap = false;
            for (rounds) |rd| {
                const proj = try a.alloc(u16, rd.rows * H_PROJ_W);
                for (proj) |*x| x.* = c.toBf16(rng.float(f32) * 2 - 1);
                const qn = try a.alloc(f32, rd.rows * H_NK * H_DK);
                const kn = try a.alloc(f32, rd.rows * H_NK * H_DK);
                const vv = try a.alloc(f32, rd.rows * H_NV * H_DV);
                const gb = try a.alloc(f32, rd.rows * H_NV * 2);
                for (qn) |*x| x.* = (rng.float(f32) * 2 - 1) * 0.1;
                for (kn) |*x| x.* = (rng.float(f32) * 2 - 1) * 0.1;
                for (vv) |*x| x.* = (rng.float(f32) * 2 - 1) * 1.0;
                for (0..rd.rows * H_NV) |i| {
                    gb[2 * i] = 0.65 + 0.3 * rng.float(f32);
                    gb[2 * i + 1] = 0.1 + 0.7 * rng.float(f32);
                }

                const start_slot = (draft.log_first + draft.pending) % LR;
                if (start_slot + rd.rows > LR) saw_wrap = true;
                for (0..rd.rows) |r| {
                    const slot = (start_slot + r) % LR;
                    @memcpy(log_k[slot * H_NK * H_DK ..][0 .. H_NK * H_DK], kn[r * H_NK * H_DK ..][0 .. H_NK * H_DK]);
                    @memcpy(log_v[slot * H_NV * H_DV ..][0 .. H_NV * H_DV], vv[r * H_NV * H_DV ..][0 .. H_NV * H_DV]);
                    @memcpy(log_gb[slot * H_NV * 2 ..][0 .. H_NV * 2], gb[r * H_NV * 2 ..][0 .. H_NV * 2]);
                }
                const ys_got = try a.alloc(f32, rd.rows * H_NV * H_DV);
                runReplayChain(2, qn, log_k, log_v, log_gb, draft.log_first, draft.pending, STORE_ABOVE, st_replay, null, rd.rows, ys_got);

                const keep_proj = try a.alloc(u16, rd.rows * H_CONV_C);
                const keep_hist = try a.alloc(u16, hist_len);
                const conv_next = try a.alloc(u16, hist_len);
                foldKeepAndRoll(proj, conv_replay, rd.rows, rd.keep, keep_proj, keep_hist, conv_next);
                @memcpy(conv_replay, conv_next);
                const conv_ref_next = try a.alloc(u16, hist_len);
                refShiftWindow(conv_serial, proj, rd.keep, conv_ref_next);
                @memcpy(conv_serial, conv_ref_next);
                try t.expectEqualSlices(u16, conv_serial, conv_replay);

                const ys_ref = try a.alloc(f32, rd.keep * H_NV * H_DV);
                const st_tmp = try a.alloc(f32, state_len);
                for (0..rd.keep) |r| {
                    refRowsTo(qn[r * H_NK * H_DK ..], kn[r * H_NK * H_DK ..], vv[r * H_NV * H_DV ..], gb[r * H_NV * 2 ..], st_serial, st_tmp, 1, ys_ref[r * H_NV * H_DV ..][0 .. H_NV * H_DV]);
                    @memcpy(st_serial, st_tmp);
                }
                try expectBitsF32(ys_got[0 .. rd.keep * H_NV * H_DV], ys_ref);

                draft.open = true;
                draft.rows = rd.rows;
                if (rd.keep == rd.rows) draft.settle(&seq) else {
                    draft.keptLate(rd.keep);
                    draft.rows = rd.keep;
                    draft.open = false;
                }
            }
            try t.expect(saw_wrap);
            try t.expectEqual(@as(u32, 0), draft.pending);
            try t.expectEqual(@as(u32, 0), draft.log_first);
            try expectBitsF32(st_replay, st_serial);
        }
    };
}
