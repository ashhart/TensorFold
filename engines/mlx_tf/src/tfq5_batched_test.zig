//! Exact batched Ergo TFQ5 MoE prefill checks.
const tfq5 = @import("tfq5.zig");
const std = @import("std");
const mtl = @import("metal4.zig");
const flag_has_su = tfq5.flag_has_su;
const flag_has_sv = tfq5.flag_has_sv;
const flag_per_rowblk_rate = tfq5.flag_per_rowblk_rate;
const no_vec = tfq5.no_vec;
const ExpertDesc = tfq5.ExpertDesc;
const MoeBucketParams = tfq5.MoeBucketParams;
const MoeTile = tfq5.MoeTile;
const moeMaxTiles = tfq5.moeMaxTiles;
const moeMaxTilesUsize = tfq5.moeMaxTilesUsize;
const tensorU32Words = tfq5.tensorU32Words;
const allocOrCopySlice = tfq5.allocOrCopySlice;

test "Metal GPU live verification: bit-exact batched Ergo MoE prefill (all rates 3..10, mixed rowblk, su/sv, unpadded, M=16/21/32/64)" {
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(256) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib.deinit();

    const p_up_dec = try ctx.makePipeline(lib, "tfq5_moe_up_relu2_bf16");
    defer p_up_dec.deinit();
    const p_dn_dec = try ctx.makePipeline(lib, "tfq5_moe_down_f32");
    defer p_dn_dec.deinit();
    const p_bucket = try ctx.makePipeline(lib, "tfq5_moe_bucket_tokens");
    defer p_bucket.deinit();
    const p_up_bat = try ctx.makePipeline(lib, "tfq5_moe_up_relu2_batched_bf16");
    defer p_up_bat.deinit();
    const p_dn_bat = try ctx.makePipeline(lib, "tfq5_moe_down_batched_f32");
    defer p_dn_bat.deinit();

    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5EED_B47C_E260);
    const rand = prng.random();

    // Canonical LUT in [-2, 2]
    var lut: [2048]u16 = undefined;
    for (0..2048) |i| {
        const v: f32 = (@as(f32, @floatFromInt(i)) / 2047.0) * 4.0 - 2.0;
        lut[i] = @bitCast(@as(f16, @floatCast(v)));
    }

    // 10 experts covering ALL 8 uniform rates (3..10), mixed per-rowblk rates, su/sv combinations,
    // plus unpadded orig_k=240 (k=256), orig_n_inter=244 (n=256), and intentionally empty expert 9!
    const E: u32 = 10;
    const top_k: u32 = 4;
    const orig_H: u32 = 240;
    const pad_H: u32 = 256;
    const orig_I: u32 = 244;
    const pad_I: u32 = 256;
    const n_rb_H: u32 = pad_H / 128;
    const n_rb_I: u32 = pad_I / 128;
    const max_M: u32 = 64;

    var w_list: std.ArrayList(u32) = .empty;
    defer w_list.deinit(alloc);
    var sc_list: std.ArrayList(u16) = .empty;
    defer sc_list.deinit(alloc);
    var susv_list: std.ArrayList(u16) = .empty;
    defer susv_list.deinit(alloc);
    var rb_rates: std.ArrayList(u8) = .empty;
    defer rb_rates.deinit(alloc);
    var rb_woffs: std.ArrayList(u64) = .empty;
    defer rb_woffs.deinit(alloc);

    var up_descs: [E]ExpertDesc = undefined;
    var dn_descs: [E]ExpertDesc = undefined;

    for (0..E) |e| {
        // Up projection: [pad_I, pad_H]
        const up_mixed = (e == 8);
        const up_rate: u32 = if (e < 8) @intCast(3 + e) else 6;
        const up_has_su = (e % 2 == 0);
        const up_has_sv = (e % 3 != 0);
        const up_woff: u64 = w_list.items.len;
        const up_scoff: u32 = @intCast(sc_list.items.len);
        const up_suoff: u32 = if (up_has_su) @intCast(susv_list.items.len) else no_vec;
        if (up_has_su) {
            for (0..pad_H) |_| try susv_list.append(alloc, @bitCast(@as(f16, @floatCast(0.6 + rand.float(f32) * 0.8))));
        }
        const up_svoff: u32 = if (up_has_sv) @intCast(susv_list.items.len) else no_vec;
        if (up_has_sv) {
            for (0..pad_I) |_| try susv_list.append(alloc, @bitCast(@as(f16, @floatCast(0.6 + rand.float(f32) * 0.8))));
        }
        const up_rbr_off: u32 = @intCast(rb_rates.items.len);
        const up_rbw_off: u32 = @intCast(rb_woffs.items.len);
        if (up_mixed) {
            var rel_w: u64 = 0;
            for (0..n_rb_I) |rb| {
                const r2: u8 = if (rb == 0) 3 else 9;
                try rb_rates.append(alloc, r2);
                try rb_woffs.append(alloc, rel_w);
                const nw: usize = @as(usize, n_rb_H) * 64 * 4 * r2;
                for (0..nw) |_| try w_list.append(alloc, rand.int(u32));
                rel_w += nw;
            }
        } else {
            const nw: usize = @intCast(tensorU32Words(pad_I, pad_H, @intCast(up_rate)));
            for (0..nw) |_| try w_list.append(alloc, rand.int(u32));
        }
        for (0..n_rb_I * n_rb_H) |_| try sc_list.append(alloc, @bitCast(@as(f16, @floatCast(0.02 + rand.float(f32) * 0.03))));
        up_descs[e] = .{
            .word_off = up_woff,
            .sc_off = up_scoff,
            .su_off = up_suoff,
            .sv_off = up_svoff,
            .rate_x2 = if (up_mixed) 0 else up_rate,
            .flags = (if (up_has_su) flag_has_su else 0) | (if (up_has_sv) flag_has_sv else 0) | (if (up_mixed) flag_per_rowblk_rate else 0),
            .rb_rates_off = up_rbr_off,
            .rb_woffs_off = up_rbw_off,
        };

        // Down projection: [pad_H, pad_I]
        const dn_mixed = (e == 7);
        const dn_rate: u32 = if (e < 8) @intCast(10 - e) else 5;
        const dn_has_su = (e % 3 != 1);
        const dn_has_sv = (e % 2 == 1);
        const dn_woff: u64 = w_list.items.len;
        const dn_scoff: u32 = @intCast(sc_list.items.len);
        const dn_suoff: u32 = if (dn_has_su) @intCast(susv_list.items.len) else no_vec;
        if (dn_has_su) {
            for (0..pad_I) |_| try susv_list.append(alloc, @bitCast(@as(f16, @floatCast(0.6 + rand.float(f32) * 0.8))));
        }
        const dn_svoff: u32 = if (dn_has_sv) @intCast(susv_list.items.len) else no_vec;
        if (dn_has_sv) {
            for (0..pad_H) |_| try susv_list.append(alloc, @bitCast(@as(f16, @floatCast(0.6 + rand.float(f32) * 0.8))));
        }
        const dn_rbr_off: u32 = @intCast(rb_rates.items.len);
        const dn_rbw_off: u32 = @intCast(rb_woffs.items.len);
        if (dn_mixed) {
            var rel_w: u64 = 0;
            for (0..n_rb_H) |rb| {
                const r2: u8 = if (rb == 0) 4 else 10;
                try rb_rates.append(alloc, r2);
                try rb_woffs.append(alloc, rel_w);
                const nw: usize = @as(usize, n_rb_I) * 64 * 4 * r2;
                for (0..nw) |_| try w_list.append(alloc, rand.int(u32));
                rel_w += nw;
            }
        } else {
            const nw: usize = @intCast(tensorU32Words(pad_H, pad_I, @intCast(dn_rate)));
            for (0..nw) |_| try w_list.append(alloc, rand.int(u32));
        }
        for (0..n_rb_H * n_rb_I) |_| try sc_list.append(alloc, @bitCast(@as(f16, @floatCast(0.02 + rand.float(f32) * 0.03))));
        dn_descs[e] = .{
            .word_off = dn_woff,
            .sc_off = dn_scoff,
            .su_off = dn_suoff,
            .sv_off = dn_svoff,
            .rate_x2 = if (dn_mixed) 0 else dn_rate,
            .flags = (if (dn_has_su) flag_has_su else 0) | (if (dn_has_sv) flag_has_sv else 0) | (if (dn_mixed) flag_per_rowblk_rate else 0),
            .rb_rates_off = dn_rbr_off,
            .rb_woffs_off = dn_rbw_off,
        };
    }

    const x_host = try alloc.alloc(u16, @as(usize, max_M) * orig_H);
    defer alloc.free(x_host);
    for (x_host) |*v| {
        const f: f32 = (rand.float(f32) - 0.5) * 2.0;
        const u: u32 = @bitCast(f);
        v.* = @intCast((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
    }

    // Skewed routing: expert 0 gets EVERY token (cnt > 20 -> multi-tile), expert 9 gets ZERO tokens!
    const inds_host = try alloc.alloc(u32, @as(usize, max_M) * top_k);
    defer alloc.free(inds_host);
    for (0..max_M) |m_i| {
        inds_host[m_i * top_k + 0] = 0; // hot expert (always active)
        inds_host[m_i * top_k + 1] = @intCast(1 + (m_i % 8));
        inds_host[m_i * top_k + 2] = @intCast(1 + ((m_i + 3) % 8));
        inds_host[m_i * top_k + 3] = @intCast(1 + ((m_i + 6) % 8));
    }

    const b_w = try allocOrCopySlice(&ctx, u32, w_list.items);
    defer b_w.deinit();
    const b_sc = try allocOrCopySlice(&ctx, u16, sc_list.items);
    defer b_sc.deinit();
    const b_susv = try allocOrCopySlice(&ctx, u16, susv_list.items);
    defer b_susv.deinit();
    const b_lut = try allocOrCopySlice(&ctx, u16, &lut);
    defer b_lut.deinit();
    const b_rbr = try allocOrCopySlice(&ctx, u8, rb_rates.items);
    defer b_rbr.deinit();
    const b_rbw = try allocOrCopySlice(&ctx, u64, rb_woffs.items);
    defer b_rbw.deinit();
    const b_ud = try allocOrCopySlice(&ctx, ExpertDesc, &up_descs);
    defer b_ud.deinit();
    const b_dd = try allocOrCopySlice(&ctx, ExpertDesc, &dn_descs);
    defer b_dd.deinit();
    const b_x = try allocOrCopySlice(&ctx, u16, x_host);
    defer b_x.deinit();
    const b_inds = try allocOrCopySlice(&ctx, u32, inds_host);
    defer b_inds.deinit();
    const b_tiles = try ctx.allocBuffer(moeMaxTilesUsize(max_M, top_k, E) * @sizeOf(MoeTile));
    defer b_tiles.deinit();
    const b_buck = try ctx.allocBuffer(@as(usize, max_M) * top_k * 4);
    defer b_buck.deinit();
    const b_act_dec = try ctx.allocBuffer(@as(usize, max_M) * top_k * orig_I * 2);
    defer b_act_dec.deinit();
    const b_act_bat = try ctx.allocBuffer(@as(usize, max_M) * top_k * orig_I * 2);
    defer b_act_bat.deinit();
    const b_y_dec = try ctx.allocBuffer(@as(usize, max_M) * top_k * orig_H * 4);
    defer b_y_dec.deinit();
    const b_y_bat = try ctx.allocBuffer(@as(usize, max_M) * top_k * orig_H * 4);
    defer b_y_bat.deinit();
    ctx.commitResidency();

    const MoeP = extern struct {
        rows: u32,
        top_k: u32,
        n: u32,
        k: u32,
        orig_n: u32,
        orig_k: u32,
        add_res: u32,
        eps: f32,
    };

    const test_ms = [_]u32{ 16, 21, 32, 64 };
    for (test_ms) |M| {
        const up_p = MoeP{ .rows = M, .top_k = top_k, .n = pad_I, .k = pad_H, .orig_n = orig_I, .orig_k = orig_H, .add_res = 0, .eps = 1e-12 };
        const dn_p = MoeP{ .rows = M, .top_k = top_k, .n = pad_H, .k = pad_I, .orig_n = orig_H, .orig_k = orig_I, .add_res = 0, .eps = 1e-12 };
        const max_tiles = moeMaxTiles(M, top_k, E);

        // Poison batched output buffers before each run to catch any skipped writes.
        @memset(b_act_bat.slice(u16, @as(usize, M) * top_k * orig_I), 0xDEAD);
        @memset(b_y_bat.slice(u32, @as(usize, M) * top_k * orig_H), 0xDEADBEEF);

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        // Reference single-token decode kernels
        enc.setPipeline(p_up_dec);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_susv, 0, 2);
        enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_rbr, 0, 4);
        enc.setBuffer(b_rbw, 0, 5);
        enc.setBuffer(b_ud, 0, 6);
        enc.setBuffer(b_x, 0, 7);
        enc.setBuffer(b_inds, 0, 8);
        enc.setBuffer(b_act_dec, 0, 9);
        enc.setValue(up_p, 10);
        enc.dispatchGroups(.{ .width = n_rb_I, .height = top_k, .depth = M }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_dec);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_susv, 0, 2);
        enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_rbr, 0, 4);
        enc.setBuffer(b_rbw, 0, 5);
        enc.setBuffer(b_dd, 0, 6);
        enc.setBuffer(b_act_dec, 0, 7);
        enc.setBuffer(b_inds, 0, 8);
        enc.setBuffer(b_y_dec, 0, 9);
        enc.setValue(dn_p, 10);
        enc.dispatchGroups(.{ .width = n_rb_H, .height = top_k, .depth = M }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // Bit-exact batched path
        enc.setPipeline(p_bucket);
        enc.setBuffer(b_inds, 0, 0);
        enc.setBuffer(b_tiles, 0, 1);
        enc.setBuffer(b_buck, 0, 2);
        enc.setValue(MoeBucketParams{ .rows = M, .top_k = top_k, .n_experts = E }, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_up_bat);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_susv, 0, 2);
        enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_rbr, 0, 4);
        enc.setBuffer(b_rbw, 0, 5);
        enc.setBuffer(b_ud, 0, 6);
        enc.setBuffer(b_x, 0, 7);
        enc.setBuffer(b_tiles, 0, 8);
        enc.setBuffer(b_buck, 0, 9);
        enc.setBuffer(b_act_bat, 0, 10);
        enc.setValue(up_p, 11);
        enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_I, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_bat);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_susv, 0, 2);
        enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_rbr, 0, 4);
        enc.setBuffer(b_rbw, 0, 5);
        enc.setBuffer(b_dd, 0, 6);
        enc.setBuffer(b_act_bat, 0, 7);
        enc.setBuffer(b_tiles, 0, 8);
        enc.setBuffer(b_buck, 0, 9);
        enc.setBuffer(b_y_bat, 0, 10);
        enc.setValue(dn_p, 11);
        enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_H, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.end();
        cb.commit();
        try ctx.waitIdle();

        // Assert 100% BIT-FOR-BIT EQUALITY on BOTH BF16 ACT_OUT and FP32 Y_OUT!
        const act_d = b_act_dec.slice(u16, @as(usize, M) * top_k * orig_I);
        const act_b = b_act_bat.slice(u16, @as(usize, M) * top_k * orig_I);
        for (act_d, act_b) |d, b| {
            try std.testing.expectEqual(d, b);
        }
        const y_d = b_y_dec.slice(u32, @as(usize, M) * top_k * orig_H);
        const y_b = b_y_bat.slice(u32, @as(usize, M) * top_k * orig_H);
        for (y_d, y_b) |d, b| {
            try std.testing.expectEqual(d, b);
        }
    }
}
