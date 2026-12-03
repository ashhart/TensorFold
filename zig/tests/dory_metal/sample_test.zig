//! GPU tf_dory_sample_full bit-exact parity and zero-readback async tests.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const testing = std.testing;
const Config = dory.Config;
const h = @import("helpers.zig");
const fx = @import("exl3_fixtures.zig");
const dh256Config = h.dh256Config;
const writeExl3Fp8Option3aCheckpoint = fx.writeExl3Fp8Option3aCheckpoint;

test "Dory Metal GPU tf_dory_sample_full bit-exact vs gpu_full.draw (TG + dev-scratch + extend + mask), zero-readback async sampled backend, and 8-SG==16-SG GQA-4 0-ULP" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c = dh256Config(2);
    c.quant = .exl3;
    c.heads = 8;
    c.kv_heads = 2; // G = 4 -> exercises 16-SG GQA-4 prompt attention pipelines on pre-M5 GPUs
    c.vocab = 4096;
    c.positions = 1920;

    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 601);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp_t = testing.tmpDir(.{});
    defer tmp_t.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp_t.dir, c, &rw);

    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const target_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_t.sub_path });

    const m = try dory.Model.load(gpa, io, target_dir, 2);
    defer m.deinit();

    // Gate A: Direct bit-exact GPU tf_dory_sample_full vs CPU lanes.gpu_full.draw across all 9 sampling regimes +.
    {
        const V = c.vocab;
        const n_rows: usize = 9;
        const words: usize = (V + 31) / 32;

        // Include both positive and negative logit_eff values to verify mask sets exact -inf regardless of sign.
        const eff_slice = m.weights.logit_eff.slice(f32, V);
        const saved_eff = try gpa.dupe(f32, eff_slice);
        defer {
            @memcpy(eff_slice, saved_eff);
            gpa.free(saved_eff);
        }
        for (eff_slice, 0..) |*e, i| {
            const sign: f32 = if (i % 7 == 0) -1.0 else 1.0;
            e.* = sign * (0.5 + @as(f32, @floatFromInt(i % 13)) * 0.125);
        }

        const raw_buf = try m.device.buffer(n_rows * V * 2, mtl.ResourceOptions.shared);
        defer raw_buf.deinit();
        const scratch_buf = try m.device.buffer(n_rows * 2048 * 4, mtl.ResourceOptions.private);
        defer scratch_buf.deinit();
        const tok_buf = try m.device.buffer(n_rows * 4, mtl.ResourceOptions.shared);
        defer tok_buf.deinit();
        const mask_buf = try m.device.buffer(n_rows * words * 4, mtl.ResourceOptions.shared);
        defer mask_buf.deinit();

        const raw_u16 = raw_buf.slice(u16, n_rows * V);
        const cpu_logits = try gpa.alloc(f32, n_rows * V);
        defer gpa.free(cpu_logits);

        var prng = std.Random.DefaultPrng.init(0xD0B7_0006);
        const rnd = prng.random();
        const bf16Of = struct {
            fn f(x: f32) u16 {
                const bits: u32 = @bitCast(x);
                const r: u32 = bits +% (0x7FFF + ((bits >> 16) & 1));
                return @truncate(r >> 16);
            }
            fn toF32(b: u16) f32 {
                return @bitCast(@as(u32, b) << 16);
            }
        };

        for (0..n_rows) |row| {
            for (0..V) |i| {
                var target_l: f32 = undefined;
                if (row == 4) {
                    // Forced 512 < n_near <= 1024.
                    target_l = if (i < 700) 8.0 - @as(f32, @floatFromInt(i % 17)) * 0.05 else -25.0;
                } else if (row == 5) {
                    // Forced window < 0 + C=1024 radix select + extend() past 1024 (2500 identical max tokens).
                    target_l = if (i < 2500) 6.0 else -25.0;
                } else if (row == 7) {
                    // Forced 512 < top_k <= 1024 (700 near tokens for gpu_rule device-scratch path).
                    target_l = if (i < 720) 7.0 - @as(f32, @floatFromInt(i % 23)) * 0.04 else -25.0;
                } else {
                    // Sharp realistic distribution: a few high-logit peaks + long tail.
                    const peak: f32 = if (i % 509 == row) 10.0 else if (i % 197 == row) 8.5 else if (i % 53 == row) 6.0 else 0.0;
                    target_l = peak + (rnd.float(f32) - 0.5) * 4.0 - 4.0;
                }
                const raw_f = target_l / eff_slice[i];
                const b16 = bf16Of.f(raw_f);
                raw_u16[row * V + i] = b16;
                cpu_logits[row * V + i] = bf16Of.toF32(b16) * eff_slice[i];
            }
        }

        const rules = [n_rows]?tf.lanes.Sampling{
            null, // row 0: greedy
            .{ .temperature = 1.0, .top_p = 0.95, .seed = 0x1111_2222 }, // row 1: TG fast path + fast race
            .{ .temperature = 0.7, .top_k = 50, .top_p = 0.9, .seed = 0x3333_4444 }, // row 2: gpu_rule TG
            .{ .temperature = 1.0, .top_p = 0.95, .min_p = 0.05, .seed = 0x5555_6666 }, // row 3: min_p
            .{ .temperature = 1.0, .top_p = 0.95, .seed = 0x7777_8888 }, // row 4: 512 < n_near <= 1024 dev-scratch
            .{ .temperature = 1.0, .top_p = 0.95, .seed = 0x9999_AAAA }, // row 5: window < 0 + extend() past 1024
            .{ .temperature = 1.0, .top_k = 1500, .top_p = 0.9, .seed = 0xBBBB_CCCC }, // row 6: kc > 1024 gpu_full
            .{ .temperature = 1.0, .top_k = 700, .top_p = 0.95, .seed = 0xDDDD_EEEE }, // row 7: 512 < kc <= 1024 gpu_rule dev-scratch
            .{ .temperature = 1.0, .top_p = 1.0, .seed = 0x1234_5678 }, // row 8: top_p=1.0 full-vocab race
        };

        // Test unmasked AND masked across 3 positions.
        const masked_vals = try gpa.alloc(f32, V);
        defer gpa.free(masked_vals);
        for ([_]bool{ false, true }) |use_mask| {
            const ms = mask_buf.slice(u32, n_rows * words);
            if (use_mask) {
                for (0..n_rows) |row| {
                    const row_m = ms[row * words ..][0..words];
                    if (row == 8) {
                        @memset(row_m, 0xFFFF_FFFF); // mixed unmasked row inside masked batch
                    } else {
                        for (row_m, 0..) |*w, wi| {
                            // Allow every 3rd token (plus sparse hits including negative logit_eff indices i%7==0)
                            w.* = if ((wi + row) % 2 == 0) 0x5555_5555 else 0xAAAA_AAAA;
                        }
                    }
                }
            }

            for ([_]u32{ 1, 17, 1024 }) |pos| {
                var seeds: [2 * n_rows]u32 = undefined;
                var positions: [n_rows]u32 = undefined;
                var cfgs: [4 * n_rows]f32 = undefined;
                var kcap: [n_rows]u32 = undefined;
                for (rules, 0..) |opt_s, row| {
                    if (opt_s) |s| {
                        const r = tf.lanes.gpu_rule.rule(s);
                        seeds[2 * row ..][0..2].* = r.seedHalves();
                        positions[row] = pos + @as(u32, @intCast(row));
                        cfgs[4 * row ..][0..4].* = r.cfg();
                        kcap[row] = r.top_k;
                    } else {
                        seeds[2 * row ..][0..2].* = .{ 0, 0 };
                        positions[row] = 0;
                        cfgs[4 * row ..][0..4].* = .{ 0, 0, 0, 0 };
                        kcap[row] = 0;
                    }
                }
                const spec: dory.run.SampleSpec = .{
                    .seeds = &seeds,
                    .positions = &positions,
                    .cfgs = &cfgs,
                    .kcap = &kcap,
                    .mask = if (use_mask) mask_buf else null,
                    .mask_words = if (use_mask) @intCast(words) else 0,
                    .scratch = scratch_buf,
                };
                const cb = m.queue.commandBuffer();
                const e = cb.compute(.serial);
                dory.run.encodeSampleFull(e, m, dory.run.b(raw_buf), dory.run.b(tok_buf), n_rows, &spec);
                e.end();
                cb.commit();
                cb.wait();
                try testing.expect(cb.failure() == null);

                const got = tok_buf.slice(u32, n_rows);
                for (0..n_rows) |row| {
                    const row_l = cpu_logits[row * V ..][0..V];
                    const row_m: []const u32 = if (use_mask) ms[row * words ..][0..words] else &.{};
                    for (row_l, masked_vals, 0..) |v, *dst, id| {
                        dst.* = if (row_m.len > 0 and !tf.lanes.grammar.allows(row_m, id)) -std.math.inf(f32) else v;
                    }
                    const want: u32 = if (rules[row]) |s|
                        try tf.lanes.gpu_full.draw(gpa, masked_vals, s, pos + @as(u32, @intCast(row)), null)
                    else blk: {
                        var best: ?usize = null;
                        for (row_l, 0..) |v, id| {
                            if (row_m.len > 0 and !tf.lanes.grammar.allows(row_m, id)) continue;
                            if (best == null or v > row_l[best.?]) best = id;
                        }
                        break :blk @intCast(best orelse 0);
                    };
                    try testing.expectEqual(want, got[row]);
                }
            }
        }
        std.debug.print("[dory-metal tf_dory_sample_full (4,640 B TG)] 54/54 draws bit-exact vs CPU gpu_full.draw (TG + dev-scratch + extend + masks)\n", .{});
    }

    // Gate B: Zero-readback async pipelined queueFn + verifyFn.
    {
        const prompt = [_]u32{ 5, 19, 3, 42, 11, 27, 8, 14 };
        const samp: tf.lanes.Sampling = .{ .temperature = 1.0, .top_p = 0.95, .seed = 0x5EED_6006 };
        const be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 64, .streams = 2, .budget = 256 << 20 });
        defer be.deinit();
        try testing.expect(!be.scratch.logits_ready);

        var clock: tf.lanes.backend.WallClock = .{ .io = io };
        var cfg = try tf.lanes.Config.init(gpa, be.facts(), dory.state.window_rows, dory.state.window_rows - 1);
        defer cfg.deinit(gpa);
        var eng = tf.lanes.Engine.init(gpa, &cfg, be.backend(), clock.clock());
        defer eng.deinit();
        var sm = try tf.lanes.Stream.init(gpa, .{ .id = "dory-w6-async-samp", .prompt = &prompt, .max_new = 12, .sampling = samp });
        defer sm.deinit(gpa);
        try eng.addStream(&sm);
        while (eng.activeCount() > 0) try eng.step();
        try testing.expectEqual(@as(usize, 12), sm.emitted().len);
        // CRITICAL: production sampled decode never allocates shared FP32 scratch.logits!
        try testing.expect(!be.scratch.logits_ready);

        // Also test mixed greedy+sampled+grammar-masked verifyFn on GPU without allocating scratch.logits!
        const words = (c.vocab + 31) / 32;
        const mask_bits = try gpa.alloc(u32, 3 * words);
        defer gpa.free(mask_bits);
        for (mask_bits, 0..) |*w, wi| w.* = if (wi % 2 == 0) 0x5555_5555 else 0xAAAA_AAAA;
        var s_g = try tf.lanes.Stream.init(gpa, .{ .id = "dory-w6-vg", .prompt = &prompt, .max_new = 4 });
        defer s_g.deinit(gpa);
        var s_s = try tf.lanes.Stream.init(gpa, .{ .id = "dory-w6-vs", .prompt = &prompt, .max_new = 4, .sampling = samp });
        defer s_s.deinit(gpa);
        const backend = be.backend();
        try backend.prefill(&s_g);
        defer backend.release(&s_g);
        try backend.prefill(&s_s);
        defer backend.release(&s_s);
        const pos3 = [_]u64{ prompt.len + 1, prompt.len + 2, prompt.len + 3 };
        const draft2 = [_]u32{ 11, 23 };
        var samp_g: [3]u32 = undefined;
        var samp_s: [3]u32 = undefined;
        var drafts_g: [2]u32 = undefined;
        var drafts_s: [2]u32 = undefined;
        const wins = [_]tf.lanes.backend.Window{
            .{ .stream = &s_g, .pending = 7, .tokens = &draft2, .held = 0, .parents = null, .positions = &pos3, .masks = mask_bits },
            .{ .stream = &s_s, .pending = 7, .tokens = &draft2, .held = 0, .parents = null, .positions = &pos3, .masks = mask_bits },
        };
        var outs = [_]tf.lanes.backend.Verified{
            .{ .sampled = &samp_g, .drafts = &drafts_g },
            .{ .sampled = &samp_s, .drafts = &drafts_s },
        };
        try backend.verify(&wins, &outs);
        try testing.expect(!be.scratch.logits_ready);
        for (0..3) |r| {
            const row_m = mask_bits[r * words ..][0..words];
            try testing.expect(tf.lanes.grammar.allows(row_m, samp_g[r]));
            try testing.expect(tf.lanes.grammar.allows(row_m, samp_s[r]));
        }
        std.debug.print("[dory-metal zero-readback async sampled decode + mixed masked verifyFn] scratch.logits_ready=false (0 B FP32 logits)\n", .{});
    }

    // Gate C: Dual-mode prompt_attention_pre_m5 8-SG.
    if (m.prompt_attn_m3) {
        try testing.expect(m.prompt_attn != null and m.prompt_attn_gqa4 != null and m.prompt_attn_split != null and m.prompt_attn_gqa4_split != null and m.prompt_attn_merge != null);
        const rows: usize = 73; // partial tail (not a multiple of 8 or 16)
        const p0: usize = 1600;
        const total_kv: usize = p0 + rows;
        const qd = c.qDim();
        const kvd = c.kvDim();
        const dh = c.head_dim;

        const q_buf = try m.device.buffer(rows * qd * 2, mtl.ResourceOptions.shared);
        defer q_buf.deinit();
        const k_buf = try m.device.buffer(total_kv * kvd * 2, mtl.ResourceOptions.shared);
        defer k_buf.deinit();
        const v_buf = try m.device.buffer(total_kv * kvd * 2, mtl.ResourceOptions.shared);
        defer v_buf.deinit();
        const o8_buf = try m.device.buffer(rows * qd * 2, mtl.ResourceOptions.shared);
        defer o8_buf.deinit();
        const o4_buf = try m.device.buffer(rows * qd * 2, mtl.ResourceOptions.shared);
        defer o4_buf.deinit();
        const o8s_buf = try m.device.buffer(rows * qd * 2, mtl.ResourceOptions.shared);
        defer o8s_buf.deinit();
        const o4s_buf = try m.device.buffer(rows * qd * 2, mtl.ResourceOptions.shared);
        defer o4s_buf.deinit();

        const n_splits: usize = (total_kv + 1023) / 1024;
        const pm_buf = try m.device.buffer(c.heads * rows * n_splits * 4, mtl.ResourceOptions.private);
        defer pm_buf.deinit();
        const pl_buf = try m.device.buffer(c.heads * rows * n_splits * 4, mtl.ResourceOptions.private);
        defer pl_buf.deinit();
        const po_buf = try m.device.buffer(c.heads * rows * n_splits * dh * 4, mtl.ResourceOptions.private);
        defer po_buf.deinit();

        var prng = std.Random.DefaultPrng.init(0xA77E_0006);
        const rnd = prng.random();
        for ([_]mtl.Buffer{ q_buf, k_buf, v_buf }) |buf| {
            const sl = buf.slice(u16, buf.length() / 2);
            for (sl) |*u| {
                const fv: f32 = (rnd.float(f32) - 0.5) * 0.5;
                const bits: u32 = @bitCast(fv);
                u.* = @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
            }
        }

        const SplitArgs = extern struct { r: i32, p0: i32, first_split: i32, n_splits: i32, kv_chunk: i32, pad: i32 = 0 };
        const sa: SplitArgs = .{ .r = @intCast(rows), .p0 = @intCast(p0), .first_split = 0, .n_splits = @intCast(n_splits), .kv_chunk = 1024 };

        const cb = m.queue.commandBuffer();
        const e = cb.compute(.serial);
        // 1. 8-SG single-pass
        e.setPipeline(m.prompt_attn.?[1]);
        e.setBuffer(q_buf, 0, 0);
        e.setBuffer(k_buf, 0, 1);
        e.setBuffer(v_buf, 0, 2);
        e.setBuffer(o8_buf, 0, 3);
        e.setValue([2]i32{ @intCast(rows), @intCast(p0) }, 4);
        e.dispatchGroups(mtl.Size.of(c.heads, (rows + 15) / 16, 1), mtl.Size.of(256, 1, 1));
        // 2. 16-SG GQA-4 single-pass
        e.setPipeline(m.prompt_attn_gqa4.?);
        e.setBuffer(q_buf, 0, 0);
        e.setBuffer(k_buf, 0, 1);
        e.setBuffer(v_buf, 0, 2);
        e.setBuffer(o4_buf, 0, 3);
        e.setValue([2]i32{ @intCast(rows), @intCast(p0) }, 4);
        e.dispatchGroups(mtl.Size.of(c.kv_heads, (rows + 7) / 8, 1), mtl.Size.of(512, 1, 1));
        // 3. 8-SG Split-KV + merge
        e.setPipeline(m.prompt_attn_split.?[1].?);
        e.setBuffer(q_buf, 0, 0);
        e.setBuffer(k_buf, 0, 1);
        e.setBuffer(v_buf, 0, 2);
        e.setBuffer(pm_buf, 0, 3);
        e.setBuffer(pl_buf, 0, 4);
        e.setBuffer(po_buf, 0, 5);
        e.setValue(sa, 6);
        e.dispatchGroups(mtl.Size.of(c.heads, (rows + 15) / 16, n_splits), mtl.Size.of(256, 1, 1));
        e.setPipeline(m.prompt_attn_merge.?);
        e.setBuffer(pm_buf, 0, 0);
        e.setBuffer(pl_buf, 0, 1);
        e.setBuffer(po_buf, 0, 2);
        e.setValue(sa, 3);
        e.setBuffer(o8s_buf, 0, 4);
        e.dispatchGroups(mtl.Size.of(c.heads, rows, 1), mtl.Size.of(32, 1, 1));
        // 4. 16-SG GQA-4 Split-KV + merge
        e.setPipeline(m.prompt_attn_gqa4_split.?);
        e.setBuffer(q_buf, 0, 0);
        e.setBuffer(k_buf, 0, 1);
        e.setBuffer(v_buf, 0, 2);
        e.setBuffer(pm_buf, 0, 3);
        e.setBuffer(pl_buf, 0, 4);
        e.setBuffer(po_buf, 0, 5);
        e.setValue(sa, 6);
        e.dispatchGroups(mtl.Size.of(c.kv_heads, (rows + 7) / 8, n_splits), mtl.Size.of(512, 1, 1));
        e.setPipeline(m.prompt_attn_merge.?);
        e.setBuffer(pm_buf, 0, 0);
        e.setBuffer(pl_buf, 0, 1);
        e.setBuffer(po_buf, 0, 2);
        e.setValue(sa, 3);
        e.setBuffer(o4s_buf, 0, 4);
        e.dispatchGroups(mtl.Size.of(c.heads, rows, 1), mtl.Size.of(32, 1, 1));
        e.end();
        cb.commit();
        cb.wait();
        try testing.expect(cb.failure() == null);

        const o8 = o8_buf.slice(u16, rows * qd);
        const o4 = o4_buf.slice(u16, rows * qd);
        const o8s = o8s_buf.slice(u16, rows * qd);
        const o4s = o4s_buf.slice(u16, rows * qd);
        try testing.expectEqualSlices(u16, o8, o4);
        try testing.expectEqualSlices(u16, o8s, o4s);
        std.debug.print("[dory-metal prompt_attention_pre_m5 8-SG == 16-SG GQA-4 (R=73 @ p0=1600)] single-pass & Split-KV 0-ULP bit-exact\n", .{});
    }
}
