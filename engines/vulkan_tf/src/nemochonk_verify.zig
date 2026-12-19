//! NemoChonk golden.bin numerical parity verifier and per-component GPU profiler.
const std = @import("std");
const os = @import("os.zig");
const nc_model = @import("nemochonk_model.zig");
const nc_fwd = @import("nemochonk_forward.zig");
const nc_layers = @import("nemochonk_layers.zig");
const nc_tree = @import("nemochonk_tree.zig");

const NemochonkModel = nc_model.NemochonkModel;

// Built-in Golden Parity Checker, Component Profiler & Throughput Benchmark

const Parity = struct { cos: f64, max_abs: f32, rmse: f64 };

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn compareF32(x: []const f32, y: []const f32) Parity {
    var dot: f64 = 0;
    var nx: f64 = 0;
    var ny: f64 = 0;
    var se: f64 = 0;
    var mx: f32 = 0;
    for (x, y) |a_v, b_v| {
        const d = @abs(a_v - b_v);
        if (d > mx) mx = d;
        dot += @as(f64, a_v) * @as(f64, b_v);
        nx += @as(f64, a_v) * @as(f64, a_v);
        ny += @as(f64, b_v) * @as(f64, b_v);
        se += @as(f64, d) * @as(f64, d);
    }
    const den = @sqrt(nx) * @sqrt(ny);
    return .{ .cos = if (den > 0) dot / den else 0, .max_abs = mx, .rmse = @sqrt(se / @as(f64, @floatFromInt(x.len))) };
}

fn compareBf16ToF32(bf: []const u16, ref: []const f32) Parity {
    var dot: f64 = 0;
    var nx: f64 = 0;
    var ny: f64 = 0;
    var se: f64 = 0;
    var mx: f32 = 0;
    for (bf, ref) |xb, y| {
        const x = bf16ToF32(xb);
        const d = @abs(x - y);
        if (d > mx) mx = d;
        dot += @as(f64, x) * @as(f64, y);
        nx += @as(f64, x) * @as(f64, x);
        ny += @as(f64, y) * @as(f64, y);
        se += @as(f64, d) * @as(f64, d);
    }
    const den = @sqrt(nx) * @sqrt(ny);
    return .{ .cos = if (den > 0) dot / den else 0, .max_abs = mx, .rmse = @sqrt(se / @as(f64, @floatFromInt(ref.len))) };
}

fn readU32(bytes: []const u8, off: *usize) u32 {
    const v = std.mem.readInt(u32, bytes[off.*..][0..4], .little);
    off.* += 4;
    return v;
}

fn readF32Slice(a: std.mem.Allocator, bytes: []const u8, off: *usize) ![]f32 {
    const n = readU32(bytes, off);
    const out = try a.alloc(f32, n);
    for (out) |*dst| {
        dst.* = @bitCast(std.mem.readInt(u32, bytes[off.*..][0..4], .little));
        off.* += 4;
    }
    return out;
}

pub fn verifyGolden(self: *NemochonkModel, golden_path: []const u8) !void {
    const gbytes = try os.mapFile(self.a, golden_path);
    defer os.unmapFile(gbytes);

    var off: usize = 0;
    const plen = readU32(gbytes, &off);
    const glen = readU32(gbytes, &off);
    const prompt = try self.a.alloc(u32, plen);
    defer self.a.free(prompt);
    for (prompt) |*p| p.* = readU32(gbytes, &off);
    const ref_gen = try self.a.alloc(u32, glen);
    defer self.a.free(ref_gen);
    for (ref_gen) |*g| g.* = readU32(gbytes, &off);
    const ref_mtp_top1 = readU32(gbytes, &off);
    _ = readU32(gbytes, &off);
    _ = readU32(gbytes, &off);
    const ref_embed = try readF32Slice(self.a, gbytes, &off);
    defer self.a.free(ref_embed);

    const blk_ids = [_]u32{ 0, 1, 2, 3, 4, 38, 39 };
    var blk_refs: [blk_ids.len][]f32 = undefined;
    defer for (blk_refs) |r| self.a.free(r);
    for (0..blk_ids.len) |bi| blk_refs[bi] = try readF32Slice(self.a, gbytes, &off);

    const ref_h_final = try readF32Slice(self.a, gbytes, &off);
    defer self.a.free(ref_h_final);
    const ref_logits = try readF32Slice(self.a, gbytes, &off);
    defer self.a.free(ref_logits);
    const ref_mtp_logits = try readF32Slice(self.a, gbytes, &off);
    defer self.a.free(ref_mtp_logits);

    const H: usize = self.w.c.hidden;
    const V: usize = self.w.c.vocab;

    // Per-block parity check on blocks {0, 1, 2, 3, 4, 38, 39}
    std.debug.print("\n--- Block-by-Block Golden Parity (prompt_len={d}) ---\n", .{plen});
    const st_host = try self.a.alloc(u16, @as(usize, plen) * 3 * H);
    defer self.a.free(st_host);
    for (blk_ids, 0..) |bi, idx| {
        self.st.reset();
        const ids_sl = self.sc.ids.slice(u32, plen);
        @memcpy(ids_sl, prompt);
        self.ctx.flushMapped(self.sc.ids, 0, plen * 4);
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        self.encodeTarget(&enc, plen, 0, true, 0, .{ .logits_rows = 0, .stop_after_block = bi });
        try cb.commit();
        try self.ctx.waitIdle();
        try self.ctx.download(self.sc.streams, 0, std.mem.sliceAsBytes(st_host));
        const last_row = st_host[@as(usize, plen - 1) * 3 * H .. @as(usize, plen) * 3 * H];
        const pb = compareBf16ToF32(last_row, blk_refs[idx]);
        std.debug.print("  block {d: >2}: cos={d:.6}  max_abs={d:.4}  rmse={d:.5}\n", .{ bi, pb.cos, pb.max_abs, pb.rmse });
    }

    // Full target forward + h_final + logits
    self.st.reset();
    try nc_fwd.prefillChunk(self, prompt, true);
    const hf_host = try self.a.alloc(u16, @as(usize, plen) * H);
    defer self.a.free(hf_host);
    try self.ctx.download(self.sc.h_final, 0, std.mem.sliceAsBytes(hf_host));
    try self.ctx.download(self.sc.logits, 0, std.mem.sliceAsBytes(self.host_logits));

    const ph = compareBf16ToF32(hf_host[@as(usize, plen - 1) * H .. @as(usize, plen) * H], ref_h_final);
    const pl = compareF32(self.host_logits, ref_logits);
    const top1 = self.last_argmax;

    std.debug.print("\n--- Full Model Golden Parity ---\n", .{});
    std.debug.print("  h_final:   cos={d:.6}  max_abs={d:.4}  rmse={d:.5}\n", .{ ph.cos, ph.max_abs, ph.rmse });
    std.debug.print("  logits:    cos={d:.6}  max_abs={d:.4}  rmse={d:.5}  top1={d} (ref={d}, {s})\n", .{
        pl.cos, pl.max_abs, pl.rmse, top1, ref_gen[0], if (top1 == ref_gen[0]) "MATCH" else "DIFF",
    });

    // MTP step-1 parity (using target lm_head for exact golden comparison)
    if (ref_mtp_logits.len == V and self.w.mtp != null and self.st.mtp_dsa != null) {
        const ids_sl = self.sc.ids.slice(u32, plen);
        for (0..plen - 1) |idx| ids_sl[idx] = prompt[idx + 1];
        ids_sl[plen - 1] = top1;
        self.ctx.flushMapped(self.sc.ids, 0, plen * 4);
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        self.encodeMtpEx(&enc, self.sc.ids.view(0), self.sc.h_final.view(0), self.sc.mtp_h_out.view(0), self.sc.tokens.view(0), plen, 0, false, .{});
        try cb.commit();
        try self.ctx.waitIdle();
        try self.ctx.download(self.sc.logits, 0, std.mem.sliceAsBytes(self.host_logits));
        self.ctx.invalidateMapped(self.sc.tokens, 0, 4);
        const mtop1 = self.sc.tokens.slice(u32, 1)[0];
        const pm = compareF32(self.host_logits, ref_mtp_logits);
        std.debug.print("  mtp_step1: cos={d:.6}  max_abs={d:.4}  rmse={d:.5}  top1={d} (ref={d}, {s})\n", .{
            pm.cos, pm.max_abs, pm.rmse, mtop1, ref_mtp_top1, if (mtop1 == ref_mtp_top1) "MATCH" else "DIFF",
        });
    }

    // 7-token greedy generation parity
    var gen_out: [32]u32 = undefined;
    gen_out[0] = top1;
    var matched: u32 = @intFromBool(top1 == ref_gen[0]);
    for (1..glen) |step| {
        const next_in = [_]u32{gen_out[step - 1]};
        try nc_fwd.prefillChunk(self, &next_in, true);
        gen_out[step] = self.last_argmax;
        if (gen_out[step] == ref_gen[step]) matched += 1;
    }
    std.debug.print("  greedy {d}-tok match: {d}/{d} | got={any} ref={any}\n", .{
        glen, matched, glen, gen_out[0..glen], ref_gen,
    });

    // 128-token MTP vs Plain exactness check!
    if (self.use_mtp and self.w.mtp != null) {
        const Collector = struct {
            list: std.ArrayListUnmanaged(u32) = .empty,
            a: std.mem.Allocator,
            fn cbFn(ud: ?*anyopaque, tok: u32) bool {
                const s: *@This() = @ptrCast(@alignCast(ud.?));
                s.list.append(s.a, tok) catch return false;
                return true;
            }
        };
        const saved_mtp = self.use_mtp;
        const saved_copy = self.use_copy_draft;
        defer {
            self.use_mtp = saved_mtp;
            self.use_copy_draft = saved_copy;
        }

        self.use_mtp = false;
        var plain_c = Collector{ .a = self.a };
        defer plain_c.list.deinit(self.a);
        const plain_st = try self.generate(prompt, 128, .{ .temperature = 0.0 }, false, Collector.cbFn, &plain_c);

        self.use_mtp = true;
        self.use_copy_draft = true;
        var mtp_c = Collector{ .a = self.a };
        defer mtp_c.list.deinit(self.a);
        const mtp_st = try self.generate(prompt, 128, .{ .temperature = 0.0 }, false, Collector.cbFn, &mtp_c);

        const n_cmp = @min(plain_c.list.items.len, mtp_c.list.items.len);
        var exact_cnt: usize = 0;
        for (0..n_cmp) |i| {
            if (plain_c.list.items[i] == mtp_c.list.items[i]) exact_cnt += 1;
        }
        const total_acc = mtp_st.spec_accepted + mtp_st.copy_accepted;
        const total_rnd = mtp_st.spec_rounds + mtp_st.copy_rounds;
        const avg_tok_r = if (total_rnd > 0) @as(f64, @floatFromInt(total_acc + total_rnd)) / @as(f64, @floatFromInt(total_rnd)) else 1.0;
        std.debug.print("  MTP-vs-Plain 128-tok exactness: {d}/{d} | plain={d:.2} tok/s | mtp(d={d})={d:.2} tok/s ({d:.2}x, {d:.2} tok/round, copy_rnd={d})\n", .{
            exact_cnt,
            n_cmp,
            plain_st.decodeTps(),
            self.draft_depth,
            mtp_st.decodeTps(),
            if (plain_st.decodeTps() > 0) mtp_st.decodeTps() / plain_st.decodeTps() else 0.0,
            avg_tok_r,
            mtp_st.copy_rounds,
        });
    }
}

pub fn runProfile(self: *NemochonkModel) !void {
    const H = self.w.c.hidden;
    const c = &self.w.c;
    const iters: u32 = 5;
    std.debug.print("\n--- Per-Component Decode & Tree Profile (rows=1..12, avg of {d} runs) ---\n", .{iters});
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 8, 10, 12, 16 }) |rows| {
        self.st.reset();
        const toks = [_]u32{ 1, 2599, 9056, 1398, 10188, 1460, 13125, 1046, 3339, 1460, 1327, 24996, 11205, 1000, 1001, 1002 };
        try nc_fwd.prefillChunkEx(self, toks[0..rows], true, false);

        var t0 = os.nowNs();
        for (0..iters) |_| {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks) |*blk| if (blk.mixer == .gdp) nc_layers.encodeGdp(self, &enc, blk.spec.gdp_idx, &blk.mixer.gdp, rows, true, 0, .{});
            try cb.commit();
            try self.ctx.waitIdle();
        }
        const gdp_ms = @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = os.nowNs();
        for (0..iters) |_| {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks) |*blk| if (blk.mixer == .dsa) nc_layers.encodeDsa(self, &enc, &blk.mixer.dsa, self.st.dsa[blk.spec.dsa_idx], rows, 0, blk.spec.use_sparse, .{});
            try cb.commit();
            try self.ctx.waitIdle();
        }
        const dsa_ms = @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = os.nowNs();
        for (0..iters) |_| {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks) |*blk| if (blk.ffn == .dense) nc_layers.encodeDenseFfn(self, &enc, &blk.ffn.dense, rows);
            try cb.commit();
            try self.ctx.waitIdle();
        }
        const dffn_ms = @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = os.nowNs();
        for (0..iters) |_| {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks) |*blk| if (blk.ffn == .moe) nc_layers.encodeMoe(self, &enc, &blk.ffn.moe, rows);
            try cb.commit();
            try self.ctx.waitIdle();
        }
        const moe_ms = @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = os.nowNs();
        for (0..iters) |_| {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            if (rows <= 16) {
                nc_layers.encodeLmHeadArgmax(self, &enc, self.sc.h_final.view(0), self.w.head.lm_head, self.sc.tokens.view(0), rows, null);
            } else {
                nc_layers.encodeDense(self, &enc, self.sc.h_final.view(0), self.w.head.lm_head, self.sc.logits.view(0), true, rows, H, c.vocab, 0.0);
                enc.barrier();
                nc_layers.encodeArgmax(self, &enc, self.sc.tokens.view(0), rows);
            }
            try cb.commit();
            try self.ctx.waitIdle();
        }
        const head_ms = @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        t0 = os.nowNs();
        for (0..iters) |_| {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            self.encodeTarget(&enc, rows, 64, false, 0, .{ .logits_rows = rows, .argmax_only = true });
            try cb.commit();
            try self.ctx.waitIdle();
        }
        const full_ms = @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6 / @as(f64, @floatFromInt(iters));

        const tot = gdp_ms + dsa_ms + dffn_ms + moe_ms + head_ms;
        std.debug.print("  rows={d}: GDP={d:.2}ms DSA={d:.2}ms DFFN={d:.2}ms MoE={d:.2}ms Head={d:.2}ms | Sum={d:.2}ms | Full={d:.2}ms ({d:.1} tok/s)\n", .{
            rows, gdp_ms, dsa_ms, dffn_ms, moe_ms, head_ms, tot, full_ms, @as(f64, @floatFromInt(rows)) / (full_ms / 1000.0),
        });
    }

    if (self.w.mtp != null and self.st.mtp_dsa != null) {
        std.debug.print("\n--- MTP Draft Step Profile (exact BF16 ASCII_32K Top-3, avg of {d}) ---\n", .{iters});
        for ([_]u32{ 1, 2, 3, 4 }) |mr| {
            const t0m = os.nowNs();
            for (0..iters) |_| {
                const cb = self.ctx.beginCommandBuffer();
                var enc = cb.beginCompute();
                self.encodeMtpEx(&enc, self.sc.ids.view(0), self.sc.h_final.view(0), self.sc.mtp_h_out.view(0), null, mr, 64, false, .{});
                nc_tree.encodeLmHeadTop3(self, &enc, self.sc.mtp_h_out.view(0), mr);
                try cb.commit();
                try self.ctx.waitIdle();
            }
            const ms = @as(f64, @floatFromInt(os.nowNs() - t0m)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  MTP+Top3 rows={d}: {d:.2}ms\n", .{ mr, ms });
        }
    }

    // Prefill Per-Component Breakdown
    const pf_rows: u32 = self.sc.rows_max;
    std.debug.print("\n--- Per-Component Prefill Profile (rows={d}, avg of 2) ---\n", .{pf_rows});
    const pf_iters: usize = 2;
    const dummy = try self.a.alloc(u32, pf_rows);
    defer self.a.free(dummy);
    for (0..pf_rows) |idx| dummy[idx] = @intCast(1000 + (idx % 12000));
    self.st.reset();
    try nc_fwd.prefillChunkEx(self, dummy, true, true);

    var pf_gdp_proj: f64 = 0;
    var pf_gdp_kern: f64 = 0;
    var pf_dsa_proj: f64 = 0;
    var pf_dsa_kern: f64 = 0;
    var pf_dffn: f64 = 0;
    var pf_moe_dense: f64 = 0;
    var pf_moe_routed: f64 = 0;
    var pf_wide: f64 = 0;
    var pf_full: f64 = 0;
    const L = c.latent;
    const I = c.moe_inter;

    for (0..pf_iters) |_| {
        var t0 = os.nowNs();
        {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks) |*blk| if (blk.mixer == .gdp) {
                const g = &blk.mixer.gdp;
                nc_layers.encodeDense(self, &enc, self.sc.x_mixer.view(0), g.qkvg_fused, self.sc.qkvg.view(0), false, pf_rows, H, c.gdpQkvgDbDim(), 0.0);
                enc.barrier();
                nc_layers.encodeDense(self, &enc, self.sc.gdp_y.view(0), g.wo, self.sc.m_out.view(0), false, pf_rows, c.gdpOutDim(), H, 0.0);
                enc.barrier();
            };
            try cb.commit();
            try self.ctx.waitIdle();
        }
        pf_gdp_proj += @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6;

        t0 = os.nowNs();
        {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks) |*blk| if (blk.mixer == .gdp) {
                const pw = nc_layers.makeGdpWyParams(self, blk.spec.gdp_idx, &blk.mixer.gdp, pf_rows);
                nc_layers.dispatchGdpWyQkv(self, &enc, pw);
                enc.barrier();
                nc_layers.dispatchGdpWyBlock(self, &enc, pw);
                enc.barrier();
                nc_layers.dispatchGdpWyRecur(self, &enc, pw);
                enc.barrier();
                nc_layers.dispatchGdpONorm(self, &enc, &blk.mixer.gdp, pf_rows);
                enc.barrier();
            };
            try cb.commit();
            try self.ctx.waitIdle();
        }
        pf_gdp_kern += @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6;

        t0 = os.nowNs();
        {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks) |*blk| if (blk.mixer == .dsa) {
                const d = &blk.mixer.dsa;
                const st = if (d.indexer != null) c.dsaQkvIxDim() else c.dsaQkvDim();
                nc_layers.encodeDense(self, &enc, self.sc.x_mixer.view(0), d.qkv_fused, self.sc.dsa_qkv.view(0), false, pf_rows, H, st, 0.0);
                enc.barrier();
                nc_layers.encodeDense(self, &enc, self.sc.dsa_y.view(0), d.wo, self.sc.m_out.view(0), false, pf_rows, c.dsaOutDim(), H, 0.0);
                enc.barrier();
            };
            try cb.commit();
            try self.ctx.waitIdle();
        }
        pf_dsa_proj += @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6;

        t0 = os.nowNs();
        {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks) |*blk| if (blk.mixer == .dsa) nc_layers.encodeDsa(self, &enc, &blk.mixer.dsa, self.st.dsa[blk.spec.dsa_idx], pf_rows, 0, blk.spec.use_sparse, .{});
            try cb.commit();
            try self.ctx.waitIdle();
        }
        pf_dsa_kern += @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6;

        t0 = os.nowNs();
        {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks) |*blk| if (blk.ffn == .dense) nc_layers.encodeDenseFfn(self, &enc, &blk.ffn.dense, pf_rows);
            try cb.commit();
            try self.ctx.waitIdle();
        }
        pf_dffn += @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6;

        t0 = os.nowNs();
        {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks) |*blk| if (blk.ffn == .moe) {
                const moe = &blk.ffn.moe;
                nc_layers.dispatchGateDown(self, &enc, moe, pf_rows);
                if (moe.shared_w1) |sw1| nc_layers.encodeDense(self, &enc, self.sc.x_ffn.view(0), sw1, self.sc.sh_act.view(0), false, pf_rows, H, I, c.clamp_scale);
                enc.barrier();
                if (moe.shared_w2) |sw2| nc_layers.encodeDense(self, &enc, self.sc.sh_act.view(0), sw2, self.sc.s_out.view(0), false, pf_rows, I, H, 0.0);
                nc_layers.encodeDense(self, &enc, self.sc.lat_norm.view(0), moe.up_proj, self.sc.f_out.view(0), false, pf_rows, L, H, 0.0);
                enc.barrier();
            };
            try cb.commit();
            try self.ctx.waitIdle();
        }
        pf_moe_dense += @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6;

        t0 = os.nowNs();
        for (0..2) |half| {
            const b0: usize = if (half == 0) 0 else self.w.blocks.len / 2;
            const b1: usize = if (half == 0) self.w.blocks.len / 2 else self.w.blocks.len;
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks[b0..b1]) |*blk| if (blk.ffn == .moe) {
                const moe = &blk.ffn.moe;
                nc_layers.encodeDense(self, &enc, self.sc.x_shortcut.view(0), moe.gate, self.sc.rlogits.view(0), true, pf_rows, H, c.experts, 0.0);
                enc.barrier();
                nc_layers.dispatchRouterTopk(self, &enc, moe, pf_rows);
                enc.barrier();
                nc_layers.dispatchXpRoutePlan(self, &enc, pf_rows);
                enc.indirectBarrier();
                nc_layers.dispatchXpGatherX(self, &enc, pf_rows);
                enc.barrier();
                nc_layers.dispatchXpW1(self, &enc, moe, pf_rows);
                enc.barrier();
                nc_layers.dispatchXpW2(self, &enc, moe, pf_rows);
                enc.barrier();
                nc_layers.dispatchXpCombine(self, &enc, moe, pf_rows);
                enc.barrier();
            };
            try cb.commit();
            try self.ctx.waitIdle();
        }
        pf_moe_routed += @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6;

        t0 = os.nowNs();
        {
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (self.w.blocks) |*blk| {
                nc_layers.encodeWideWriteRead(self, &enc, self.sc.m_out.view(0), null, blk.attn_conn, blk.attn_conn.rd, blk.attn_norm, self.sc.x_mixer.view(0), null, null, null, pf_rows);
                if (blk.ffn_conn) |fc| nc_layers.encodeWideWriteRead(self, &enc, self.sc.f_out.view(0), self.sc.s_out.view(0), fc, fc.rd, blk.ffn_norm.?, self.sc.x_ffn.view(0), null, null, null, pf_rows);
            }
            try cb.commit();
            try self.ctx.waitIdle();
        }
        pf_wide += @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6;

        self.st.reset();
        t0 = os.nowNs();
        try nc_fwd.prefillChunkEx(self, dummy, true, true);
        pf_full += @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6;
    }
    const fi = @as(f64, @floatFromInt(pf_iters));
    const dsa_k_only = @max(0.0, (pf_dsa_kern - pf_dsa_proj) / fi);
    std.debug.print("  GDP_proj={d:.1}ms  GDP_kern={d:.1}ms  DSA_proj={d:.1}ms  DSA_kern={d:.1}ms\n", .{
        pf_gdp_proj / fi, pf_gdp_kern / fi, pf_dsa_proj / fi, dsa_k_only,
    });
    std.debug.print("  DenseFFN={d:.1}ms  MoE_dense={d:.1}ms  MoE_routed={d:.1}ms  WideRes={d:.1}ms\n", .{
        pf_dffn / fi, pf_moe_dense / fi, pf_moe_routed / fi, pf_wide / fi,
    });
    std.debug.print("  Full {d}-tok Prefill={d:.1}ms ({d:.1} tok/s)\n", .{
        pf_rows, pf_full / fi, @as(f64, @floatFromInt(pf_rows)) / ((pf_full / fi) / 1000.0),
    });
}
