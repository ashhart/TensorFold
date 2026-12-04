//! BF16, elastic loops, and EXL3-K4 + Block-FP8 head parity tests.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const bfr = tf.bf16_round;
const testing = std.testing;
const h = @import("helpers.zig");
const fx = @import("exl3_fixtures.zig");
const tiny_prompt = h.tiny_prompt;
const tinyConfig = h.tinyConfig;
const dh256Config = h.dh256Config;
const argmaxF32 = h.argmaxF32;
const argmaxF64 = h.argmaxF64;
const checkVsRef = h.checkVsRef;
const writeBf16Safetensors = h.writeBf16Safetensors;
const writeExl3Fp8Option3aCheckpoint = fx.writeExl3Fp8Option3aCheckpoint;

test "Dory Metal BF16 matches ref.zig (seed=0xd0e1) across R=1,2,4 with bit-exact prefill==decode==chunked parity" {
    const gpa = testing.allocator;
    for ([_]usize{ 1, 2, 4 }) |loops| {
        const c = tinyConfig(loops);
        const tol: f64 = if (loops <= 2) 1e-6 else 2e-3;
        const res = try checkVsRef(gpa, c, &tiny_prompt, false, tol, 0);
        std.debug.print("[dory-metal tiny R={d}] max_abs_vs_ref={e:.3} argmax_mismatches={d}\n", .{ loops, res.max_abs, res.argmax_mismatches });

        var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed);
        defer rw.deinit();
        const m = try dory.Model.fromRef(gpa, c, &rw);
        defer m.deinit();

        // 1. Single-shot prefill of all 12 tokens
        var c_pf = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_pf.deinit();
        var s_pf = try dory.state.Scratch.init(m.device, c, tiny_prompt.len, tiny_prompt.len, 0);
        defer s_pf.deinit();
        const pf_logits = try gpa.alloc(f32, tiny_prompt.len * c.vocab);
        defer gpa.free(pf_logits);
        try dory.run.forward(m, &c_pf, &s_pf, &tiny_prompt, 0, true, false, pf_logits);

        // 2. Token-by-token decode (1 row at a time)
        var c_dec = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_dec.deinit();
        var s_dec = try dory.state.Scratch.init(m.device, c, 1, 1, 0);
        defer s_dec.deinit();
        const dec_row = try gpa.alloc(f32, c.vocab);
        defer gpa.free(dec_row);
        for (tiny_prompt, 0..) |tok, pos| {
            try dory.run.forward(m, &c_dec, &s_dec, &.{tok}, pos, true, false, dec_row);
            const want = pf_logits[pos * c.vocab ..][0..c.vocab];
            for (want, dec_row) |w, g| {
                try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
            }
        }

        // 3. Two-chunk prefill [0..4] then [4..12]
        var c_chk = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_chk.deinit();
        const chk0 = try gpa.alloc(f32, 4 * c.vocab);
        defer gpa.free(chk0);
        const chk1 = try gpa.alloc(f32, 8 * c.vocab);
        defer gpa.free(chk1);
        try dory.run.forward(m, &c_chk, &s_pf, tiny_prompt[0..4], 0, true, false, chk0);
        try dory.run.forward(m, &c_chk, &s_pf, tiny_prompt[4..12], 4, true, false, chk1);
        for (pf_logits[0 .. 4 * c.vocab], chk0) |w, g| try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
        for (pf_logits[4 * c.vocab ..], chk1) |w, g| try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    }
}

test "Dory Metal BF16 DH=256 vectorized decode, NAX prompt attention, and BF16 GEMM match ref.zig" {
    const gpa = testing.allocator;
    const c = dh256Config(2);
    var prompt40: [40]u32 = undefined;
    for (&prompt40, 0..) |*t, i| t.* = @intCast((i * 17 + 3) % c.vocab);

    // Single-sublayer DH=256 exact check (0 BF16 ULP vs f64 ref.zig)
    {
        var c1 = dh256Config(1);
        c1.sublayers = 1;
        c1.input = 1;
        c1.recurrent = 0;
        c1.output = 0;
        c1.kinds[0] = .sliding;
        const d1 = try checkVsRef(gpa, c1, prompt40[0..6], true, 1e-6, 0);
        const d1_pf = try checkVsRef(gpa, c1, &prompt40, false, 1.5e-3, 0);
        _ = d1_pf;
        c1.kinds[0] = .mlp;
        const d2 = try checkVsRef(gpa, c1, prompt40[0..6], true, 1e-6, 0);
        std.debug.print("[dory-metal DH=256 1-layer] attn_max_abs={e:.3} mlp_max_abs={e:.3}\n", .{ d1.max_abs, d2.max_abs });
    }

    // Decode-path vectorized DH=256 (12 rows <= batch_rows; allows f32-vs-f64 BF16 tie-breaks with 0 argmax drift)
    const r_dec = try checkVsRef(gpa, c, prompt40[0..12], true, 3e-3, 0);
    std.debug.print("[dory-metal DH=256 decode12] max_abs_vs_ref={e:.3} argmax_mismatches={d}\n", .{ r_dec.max_abs, r_dec.argmax_mismatches });

    // Full prefill path (40 rows > batch_rows: exercises dory_prompt_attention + sp_gemm_00..11)
    const r_pf = try checkVsRef(gpa, c, &prompt40, false, 5e-3, 1.5e-3);
    std.debug.print("[dory-metal DH=256 prefill40 NAX+GEMM] max_abs_vs_ref={e:.3} argmax_mismatches={d}\n", .{ r_pf.max_abs, r_pf.argmax_mismatches });

    // Verify DH=256 12-token prefill == 1-token-at-a-time decode bit-for-bit
    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed);
    defer rw.deinit();
    const m = try dory.Model.fromRef(gpa, c, &rw);
    defer m.deinit();
    var c_pf = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
    defer c_pf.deinit();
    var s_pf = try dory.state.Scratch.init(m.device, c, 12, 12, 0);
    defer s_pf.deinit();
    const pf_logits = try gpa.alloc(f32, 12 * c.vocab);
    defer gpa.free(pf_logits);
    try dory.run.forward(m, &c_pf, &s_pf, prompt40[0..12], 0, true, false, pf_logits);

    var c_dec = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
    defer c_dec.deinit();
    var s_dec = try dory.state.Scratch.init(m.device, c, 1, 1, 0);
    defer s_dec.deinit();
    const dec_row = try gpa.alloc(f32, c.vocab);
    defer gpa.free(dec_row);
    for (prompt40[0..12], 0..) |tok, pos| {
        try dory.run.forward(m, &c_dec, &s_dec, &.{tok}, pos, true, false, dec_row);
        const want = pf_logits[pos * c.vocab ..][0..c.vocab];
        for (want, dec_row) |w, g| try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    }
}

test "Dory Metal BF16 Model.load from safetensors dir with elastic --loops matches Model.fromRef bit-for-bit" {
    const gpa = testing.allocator;
    const io = testing.io;
    const c_base = dh256Config(2);
    var rw = try dory.ref.random(gpa, c_base, dory.ref_fixture.seed);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeBf16Safetensors(arena.allocator(), io, tmp.dir, c_base, &rw);
    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const dir_path = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });

    var prompt: [8]u32 = .{ 1, 5, 19, 3, 42, 7, 11, 2 };
    for ([_]usize{ 1, 2, 4 }) |loops| {
        const c = try c_base.withLoops(loops);
        const m_disk = try dory.Model.load(gpa, io, dir_path, loops);
        defer m_disk.deinit();
        const m_ref = try dory.Model.fromRef(gpa, c, &rw);
        defer m_ref.deinit();

        var c1 = try dory.state.Cache.init(m_disk.device, c, m_disk.sched, 64, m_disk.sliding_ring);
        defer c1.deinit();
        var s1 = try dory.state.Scratch.init(m_disk.device, c, prompt.len, prompt.len, 0);
        defer s1.deinit();
        const out1 = try gpa.alloc(f32, prompt.len * c.vocab);
        defer gpa.free(out1);
        try dory.run.forward(m_disk, &c1, &s1, &prompt, 0, true, false, out1);

        var c2 = try dory.state.Cache.init(m_ref.device, c, m_ref.sched, 64, m_ref.sliding_ring);
        defer c2.deinit();
        var s2 = try dory.state.Scratch.init(m_ref.device, c, prompt.len, prompt.len, 0);
        defer s2.deinit();
        const out2 = try gpa.alloc(f32, prompt.len * c.vocab);
        defer gpa.free(out2);
        try dory.run.forward(m_ref, &c2, &s2, &prompt, 0, true, false, out2);

        for (out1, out2) |a_v, b_v| try testing.expectEqual(@as(u32, @bitCast(a_v)), @as(u32, @bitCast(b_v)));
    }
}

test "Dory Metal EXL3-K4 (mcg, shared suh) + EXL3-K4 embed + 128x128 Block-FP8 lm_head parity vs ref.zig" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c_base = dh256Config(2);
    c_base.quant = .exl3;

    var rw = try dory.ref.random(gpa, c_base, dory.ref_fixture.seed);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp.dir, c_base, &rw);
    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const dir_path = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });

    const prompt = [_]u32{ 1, 7, 30, 2, 19, 4, 4, 25, 11, 0, 31, 8 };

    for ([_]usize{ 1, 2, 4 }) |loops| {
        const c = try c_base.withLoops(loops);
        const m = try dory.Model.load(gpa, io, dir_path, loops);
        defer m.deinit();

        try testing.expectEqual(dory.config.Quant.exl3, m.config.quant);
        try testing.expect(m.weights.embed == .exl3);
        try testing.expect(m.weights.head == .fp8);
        try testing.expect(m.exl3_pipes != null);
        if (m.device.tensorUnits()) {
            try testing.expect(m.exl3_nax != null);
        } else {
            try testing.expect(m.exl3_m3 != null);
        }
        try testing.expect(m.fp8_head != null);
        for (m.weights.subs) |s| switch (s) {
            .attn => |a| try testing.expect(a.shared_qkvg_suh),
            .mlp => |p| try testing.expect(p.shared_gu_suh),
        };

        // 1. Direct 0-ULP verification of row-local EXL3-K4 embed kernel on all vocab rows (on R=1)
        if (loops == 1) {
            const emb = m.weights.embed.exl3;
            const ids_buf = try m.device.buffer(c.vocab * 4, mtl.ResourceOptions.shared);
            defer ids_buf.deinit();
            for (ids_buf.slice(u32, c.vocab), 0..) |*slot, tok| slot.* = @intCast(tok);
            const out_buf = try m.device.buffer(c.vocab * c.hidden * 2, mtl.ResourceOptions.shared);
            defer out_buf.deinit();
            const cb = m.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(m.pipe(.embed_exl3));
            e.setBuffer(ids_buf, 0, 0);
            e.setBuffer(emb.trellis, emb.trellis_off, 1);
            e.setBuffer(emb.suh, emb.suh_off, 2);
            e.setBuffer(emb.svh, emb.svh_off, 3);
            const args = extern struct { rows: u32, width: u32, halves: u32, codebook: u32 }{
                .rows = @intCast(c.vocab),
                .width = @intCast(c.hidden),
                .halves = emb.halves,
                .codebook = emb.codebook,
            };
            e.setValue(args, 4);
            e.setBuffer(out_buf, 0, 5);
            e.dispatchGroups(mtl.Size.of(c.hidden / 128, c.vocab, 1), mtl.Size.of(32, 1, 1));
            e.end();
            cb.commit();
            cb.wait();
            try testing.expect(cb.failure() == null);
            const got = out_buf.slice(u16, c.vocab * c.hidden);
            var emb_ulp_diffs: usize = 0;
            for (got, rw.embed) |g_u16, want_f64| {
                const w_u16 = bfr.bits(@floatCast(want_f64));
                if (g_u16 != w_u16) emb_ulp_diffs += 1;
            }
            try testing.expectEqual(@as(usize, 0), emb_ulp_diffs);
            std.debug.print("[dory-metal EXL3-K4 embed] 0-ULP exact across all {d} BF16 elements\n", .{c.vocab * c.hidden});

            // Direct 0-ULP verification of 128x128 Block-FP8 lm_head kernel on first 12 embedding rows
            const n_test: usize = 12;
            const head_out = try m.device.buffer(n_test * c.vocab * 2, mtl.ResourceOptions.shared);
            defer head_out.deinit();
            const fh = m.weights.head.fp8;
            const fp = m.fp8_head.?;
            const cb2 = m.queue.commandBuffer();
            const e2 = cb2.compute(.serial);
            const h_args = extern struct {
                rows: u32,
                n: u32,
                k: u32,
                kb: u32,
                row_block: u32,
                scale_dtype: u32,
                x_stride: u32,
                y_stride: u32,
            }{
                .rows = @intCast(n_test),
                .n = @intCast(fh.n),
                .k = @intCast(fh.k),
                .kb = @intCast(fh.k / 128),
                .row_block = 128,
                .scale_dtype = fh.scale_dtype,
                .x_stride = @intCast(fh.k),
                .y_stride = @intCast(fh.n),
            };
            switch (fp) {
                .nax => |pipes| {
                    e2.setPipeline(pipes.gemm[1]); // r16 for 12 rows (6 SGs = 192 threads)
                    e2.setBuffer(out_buf, 0, 0);
                    e2.setBuffer(fh.w.buffer, fh.w.offset, 1);
                    e2.setBuffer(fh.scale.buffer, fh.scale.offset, 2);
                    e2.setBuffer(head_out, 0, 3);
                    e2.setValue(h_args, 4);
                    e2.dispatchGroups(mtl.Size.of((fh.n + 31) / 32, (n_test + 15) / 16, 1), mtl.Size.of(192, 1, 1));
                },
                .m3 => |pipes| {
                    e2.setPipeline(pipes[0]);
                    e2.setBuffer(out_buf, 0, 0);
                    e2.setBuffer(fh.w.buffer, fh.w.offset, 1);
                    e2.setBuffer(fh.scale.buffer, fh.scale.offset, 2);
                    e2.setBuffer(head_out, 0, 3);
                    e2.setValue(h_args, 4);
                    e2.dispatchGroups(mtl.Size.of((fh.n + 31) / 32, (n_test + 7) / 8, 1), mtl.Size.of(128, 1, 1));
                },
            }
            e2.end();
            cb2.commit();
            cb2.wait();
            try testing.expect(cb2.failure() == null);
            const h_got = head_out.slice(u16, n_test * c.vocab);
            var fp8_max_abs: f64 = 0;
            var fp8_ulp_diffs: usize = 0;
            for (0..n_test) |r| {
                for (0..c.vocab) |v| {
                    var acc: f64 = 0;
                    for (0..c.hidden) |k_i| acc += rw.embed[r * c.hidden + k_i] * rw.head[v * c.hidden + k_i];
                    const want_u16 = bfr.bits(@floatCast(acc));
                    const got_u16 = h_got[r * c.vocab + v];
                    if (got_u16 != want_u16) fp8_ulp_diffs += 1;
                    const diff = @abs(bfr.value(want_u16) - bfr.value(got_u16));
                    if (diff > fp8_max_abs) fp8_max_abs = diff;
                }
            }
            std.debug.print("[dory-metal 128x128 FP8 lm_head] max_abs={e:.3} bf16_ulp_diffs={d}/{d}\n", .{ fp8_max_abs, fp8_ulp_diffs, n_test * c.vocab });
            try testing.expectEqual(@as(usize, 0), fp8_ulp_diffs);
        }

        // 2. Full forward vs dequantized ref.zig
        var ref_st = try dory.ref.State.init(gpa, c, prompt.len + 16, .per_loop);
        defer ref_st.deinit();
        const ref_logits = try dory.ref.forward(gpa, &rw, &ref_st, &prompt, 0, .{ .round = true });
        defer gpa.free(ref_logits);

        var c_pf = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_pf.deinit();
        var s_pf = try dory.state.Scratch.init(m.device, c, prompt.len, prompt.len, m.exl3ScratchBytes(prompt.len));
        defer s_pf.deinit();
        const pf_logits = try gpa.alloc(f32, prompt.len * c.vocab);
        defer gpa.free(pf_logits);
        try dory.run.forward(m, &c_pf, &s_pf, &prompt, 0, true, false, pf_logits);

        var max_abs: f64 = 0;
        var mismatches: usize = 0;
        for (0..prompt.len) |r| {
            const rr = ref_logits[r * c.vocab ..][0..c.vocab];
            const gr = pf_logits[r * c.vocab ..][0..c.vocab];
            const ri = argmaxF64(rr);
            const gi = argmaxF32(gr);
            if (ri != gi) {
                const margin = rr[ri] - rr[gi];
                if (margin > 2e-3) {
                    mismatches += 1;
                    std.debug.print("  [EXL3+FP8 R={d} argmax mismatch row={d}] ref={d}({e:.6}) gpu={d}({e:.6}) margin={e:.4}\n", .{
                        loops, r, ri, rr[ri], gi, gr[gi], margin,
                    });
                }
            }
            for (rr, gr) |rv, gv| {
                try testing.expect(std.math.isFinite(gv));
                const diff = @abs(rv - @as(f64, gv));
                if (diff > max_abs) max_abs = diff;
            }
        }
        std.debug.print("[dory-metal EXL3+FP8 R={d}] max_abs_vs_ref={e:.3} argmax_mismatches={d}\n", .{ loops, max_abs, mismatches });
        try testing.expectEqual(@as(usize, 0), mismatches);
        try testing.expect(max_abs <= 5e-3);

        // 3. Bit-for-bit prefill == 1-token-at-a-time decode == chunked prefill [0..4]+[4..12]
        var c_dec = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_dec.deinit();
        var s_dec = try dory.state.Scratch.init(m.device, c, 1, 1, m.exl3ScratchBytes(1));
        defer s_dec.deinit();
        const dec_row = try gpa.alloc(f32, c.vocab);
        defer gpa.free(dec_row);
        for (prompt, 0..) |tok, pos| {
            try dory.run.forward(m, &c_dec, &s_dec, &.{tok}, pos, true, false, dec_row);
            const want = pf_logits[pos * c.vocab ..][0..c.vocab];
            for (want, dec_row) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
        }

        var c_chk = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_chk.deinit();
        const chk0 = try gpa.alloc(f32, 4 * c.vocab);
        defer gpa.free(chk0);
        const chk1 = try gpa.alloc(f32, 8 * c.vocab);
        defer gpa.free(chk1);
        try dory.run.forward(m, &c_chk, &s_pf, prompt[0..4], 0, true, false, chk0);
        try dory.run.forward(m, &c_chk, &s_pf, prompt[4..12], 4, true, false, chk1);
        for (pf_logits[0 .. 4 * c.vocab], chk0) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
        for (pf_logits[4 * c.vocab ..], chk1) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));

        // 4. Shared-suh single-rotate == unshared-suh separate-rotate bit-for-bit (0 ULP)
        if (loops == 2) {
            for (m.weights.subs) |*sub| switch (sub.*) {
                .attn => |*a| a.shared_qkvg_suh = false,
                .mlp => |*p| p.shared_gu_suh = false,
            };
            var c_un = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
            defer c_un.deinit();
            const un_logits = try gpa.alloc(f32, prompt.len * c.vocab);
            defer gpa.free(un_logits);
            try dory.run.forward(m, &c_un, &s_pf, &prompt, 0, true, false, un_logits);
            for (pf_logits, un_logits) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
            std.debug.print("[dory-metal EXL3+FP8 shared-suh] bit-exact 0-ULP parity vs unshared-suh\n", .{});
        }
    }
}
