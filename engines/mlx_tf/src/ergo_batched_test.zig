//! Ergo config, numerical and live Metal tests.
const ergo = @import("ergo.zig");
const std = @import("std");
const cfg_mod = @import("config.zig");
const st = @import("safetensors.zig");
const tfq5_mod = @import("tfq5.zig");
const bf16ToF32 = ergo.bf16ToF32;
const f32ToBf16 = ergo.f32ToBf16;
const bf16Round = ergo.bf16Round;
const qkScale = ergo.qkScale;
const qkScaled = ergo.qkScaled;
const sigmoidTopkRouterCpu = ergo.sigmoidTopkRouterCpu;
const interleavedRopeCpu = ergo.interleavedRopeCpu;
const ropeTable = ergo.ropeTable;
const invFreq = ergo.invFreq;
const default_rms_norm_eps = ergo.default_rms_norm_eps;
const default_rope_theta = ergo.default_rope_theta;
const default_routed_scaling_factor = ergo.default_routed_scaling_factor;
const default_local_window = ergo.default_local_window;
const default_global_every_n = ergo.default_global_every_n;
const dspark_target_layers = ergo.dspark_target_layers;
const isLocalLayer = ergo.isLocalLayer;
const isMoeLayer = ergo.isMoeLayer;
const localRingSlot = ergo.localRingSlot;
const SphericalCoefs = ergo.SphericalCoefs;
const sphericalCoefs = ergo.sphericalCoefs;
const roundBf16 = ergo.roundBf16;
const relu2Bf16 = ergo.relu2Bf16;
const transposeTensorToBf16 = ergo.transposeTensorToBf16;
const rmsNormF32 = ergo.rmsNormF32;
const residualNormCpu = ergo.residualNormCpu;

test "Metal GPU live verification: multi-layer Ergo MoE M=32 batched prefill bit-identical to rows=1 token-by-token" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(256) catch return;
    defer ctx.deinit();

    const lib_e = try ctx.compileSource(shaders.ergo, .fast);
    defer lib_e.deinit();
    const lib_t = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib_t.deinit();

    const p_router = try ctx.makePipeline(lib_e, "ergo_sigmoid_topk_router");
    defer p_router.deinit();
    const p_combine = try ctx.makePipeline(lib_e, "ergo_expert_rmsnorm_weighted_sum_f32");
    defer p_combine.deinit();
    const p_res = try ctx.makePipeline(lib_e, "ergo_residual_norm_f32_bf16");
    defer p_res.deinit();

    const p_up_dec = try ctx.makePipeline(lib_t, "tfq5_moe_up_relu2_bf16");
    defer p_up_dec.deinit();
    const p_dn_dec = try ctx.makePipeline(lib_t, "tfq5_moe_down_f32");
    defer p_dn_dec.deinit();
    const p_bucket = try ctx.makePipeline(lib_t, "tfq5_moe_bucket_tokens");
    defer p_bucket.deinit();
    const p_up_bat = try ctx.makePipeline(lib_t, "tfq5_moe_up_relu2_batched_bf16");
    defer p_up_bat.deinit();
    const p_dn_bat = try ctx.makePipeline(lib_t, "tfq5_moe_down_batched_f32");
    defer p_dn_bat.deinit();

    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xE260_3232_0004);
    const rand = prng.random();

    const M: u32 = 32;
    const L: usize = 3;
    const H: u32 = 256;
    const I: u32 = 256;
    const E: u32 = 8;
    const top_k: u32 = 4;
    const n_rb: u32 = H / 128;

    const RtrP = extern struct { rows: u32, hidden: u32, n_experts: u32, top_k: u32, has_bias: u32, routed_scaling_factor: f32 };
    const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };
    const CmbP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };
    const ResP = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, eps: f32 };

    var lut: [2048]u16 = undefined;
    for (0..2048) |i| {
        const v: f32 = (@as(f32, @floatFromInt(i)) / 2047.0) * 4.0 - 2.0;
        lut[i] = @bitCast(@as(f16, @floatCast(v)));
    }
    const b_lut = try ctx.allocBuffer(lut.len * 2);
    defer b_lut.deinit();
    @memcpy(b_lut.slice(u16, lut.len), &lut);

    const b_dummy = try ctx.allocBuffer(64);
    defer b_dummy.deinit();
    @memset(b_dummy.ptr[0..64], 0);

    // Build L independent TFQ5 MoE layers with varied rates (3..10) + su/sv + router + norms
    const LayerBufs = struct {
        w: mtl.Buffer,
        sc: mtl.Buffer,
        susv: mtl.Buffer,
        ud: mtl.Buffer,
        dd: mtl.Buffer,
        gkt: mtl.Buffer,
        rbias: mtl.Buffer,
        enorm: mtl.Buffer,
        pnorm: mtl.Buffer,
        rscale: mtl.Buffer,
        nnorm: mtl.Buffer,
        fn deinit(self: *@This()) void {
            self.w.deinit();
            self.sc.deinit();
            self.susv.deinit();
            self.ud.deinit();
            self.dd.deinit();
            self.gkt.deinit();
            self.rbias.deinit();
            self.enorm.deinit();
            self.pnorm.deinit();
            self.rscale.deinit();
            self.nnorm.deinit();
        }
    };
    var layers: [L]LayerBufs = undefined;
    for (0..L) |li| {
        var w_arr: std.ArrayList(u32) = .empty;
        defer w_arr.deinit(alloc);
        var sc_arr: std.ArrayList(u16) = .empty;
        defer sc_arr.deinit(alloc);
        var ss_arr: std.ArrayList(u16) = .empty;
        defer ss_arr.deinit(alloc);
        var ud: [E]tfq5_mod.ExpertDesc = undefined;
        var dd: [E]tfq5_mod.ExpertDesc = undefined;
        for (0..E) |e| {
            const r2: u32 = @intCast(3 + ((e + li) % 8));
            const uw_off: u64 = w_arr.items.len;
            const usc_off: u32 = @intCast(sc_arr.items.len);
            const usu_off: u32 = @intCast(ss_arr.items.len);
            for (0..H) |_| try ss_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.75 + rand.float(f32) * 0.5))));
            const usv_off: u32 = @intCast(ss_arr.items.len);
            for (0..I) |_| try ss_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.75 + rand.float(f32) * 0.5))));
            const unw: usize = @intCast(tfq5_mod.tensorU32Words(I, H, @intCast(r2)));
            for (0..unw) |_| try w_arr.append(alloc, rand.int(u32));
            for (0..n_rb * n_rb) |_| try sc_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.02 + rand.float(f32) * 0.02))));
            ud[e] = .{ .word_off = uw_off, .sc_off = usc_off, .su_off = usu_off, .sv_off = usv_off, .rate_x2 = r2, .flags = tfq5_mod.flag_has_su | tfq5_mod.flag_has_sv };

            const dw_off: u64 = w_arr.items.len;
            const dsc_off: u32 = @intCast(sc_arr.items.len);
            const dsu_off: u32 = @intCast(ss_arr.items.len);
            for (0..I) |_| try ss_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.75 + rand.float(f32) * 0.5))));
            const dsv_off: u32 = @intCast(ss_arr.items.len);
            for (0..H) |_| try ss_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.75 + rand.float(f32) * 0.5))));
            const dnw: usize = @intCast(tfq5_mod.tensorU32Words(H, I, @intCast(r2)));
            for (0..dnw) |_| try w_arr.append(alloc, rand.int(u32));
            for (0..n_rb * n_rb) |_| try sc_arr.append(alloc, @bitCast(@as(f16, @floatCast(0.02 + rand.float(f32) * 0.02))));
            dd[e] = .{ .word_off = dw_off, .sc_off = dsc_off, .su_off = dsu_off, .sv_off = dsv_off, .rate_x2 = r2, .flags = tfq5_mod.flag_has_su | tfq5_mod.flag_has_sv };
        }
        const bw = try ctx.allocBuffer(w_arr.items.len * 4);
        @memcpy(bw.slice(u32, w_arr.items.len), w_arr.items);
        const bsc = try ctx.allocBuffer(sc_arr.items.len * 2);
        @memcpy(bsc.slice(u16, sc_arr.items.len), sc_arr.items);
        const bss = try ctx.allocBuffer(ss_arr.items.len * 2);
        @memcpy(bss.slice(u16, ss_arr.items.len), ss_arr.items);
        const bud = try ctx.allocBuffer(E * @sizeOf(tfq5_mod.ExpertDesc));
        @memcpy(bud.slice(tfq5_mod.ExpertDesc, E), &ud);
        const bdd = try ctx.allocBuffer(E * @sizeOf(tfq5_mod.ExpertDesc));
        @memcpy(bdd.slice(tfq5_mod.ExpertDesc, E), &dd);

        const bgkt = try ctx.allocBuffer(@as(usize, E) * H * 2);
        for (bgkt.slice(u16, @as(usize, E) * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.4);
        const brb = try ctx.allocBuffer(@as(usize, E) * 4);
        for (brb.slice(f32, E)) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
        const ben = try ctx.allocBuffer(@as(usize, E) * H * 2);
        for (ben.slice(u16, @as(usize, E) * H)) |*v| v.* = f32ToBf16(0.8 + rand.float(f32) * 0.4);
        const bpn = try ctx.allocBuffer(@as(usize, H) * 4);
        for (bpn.slice(f32, H)) |*v| v.* = 0.9 + rand.float(f32) * 0.2;
        const brs = try ctx.allocBuffer(@as(usize, H) * 4);
        for (brs.slice(f32, H)) |*v| v.* = 0.2 + rand.float(f32) * 0.1;
        const bnn = try ctx.allocBuffer(@as(usize, H) * 4);
        for (bnn.slice(f32, H)) |*v| v.* = 0.9 + rand.float(f32) * 0.2;

        layers[li] = .{ .w = bw, .sc = bsc, .susv = bss, .ud = bud, .dd = bdd, .gkt = bgkt, .rbias = brb, .enorm = ben, .pnorm = bpn, .rscale = brs, .nnorm = bnn };
    }
    defer for (&layers) |*lb| lb.deinit();

    // Shared initial hidden state [M, H] (FP32 residual + BF16 normed input)
    var init_res: [M * H]f32 = undefined;
    var init_x: [M * H]u16 = undefined;
    for (0..M * H) |i| {
        const fv = (rand.float(f32) - 0.5) * 1.5;
        init_res[i] = fv;
        init_x[i] = f32ToBf16(fv);
    }

    const b_res_bat = try ctx.allocBuffer(@as(usize, M) * H * 4);
    defer b_res_bat.deinit();
    const b_x_bat = try ctx.allocBuffer(@as(usize, M) * H * 2);
    defer b_x_bat.deinit();
    const b_res_seq = try ctx.allocBuffer(@as(usize, M) * H * 4);
    defer b_res_seq.deinit();
    const b_x_seq = try ctx.allocBuffer(@as(usize, M) * H * 2);
    defer b_x_seq.deinit();
    const b_inds = try ctx.allocBuffer(@as(usize, M) * top_k * 4);
    defer b_inds.deinit();
    const b_wts = try ctx.allocBuffer(@as(usize, M) * top_k * 4);
    defer b_wts.deinit();
    const b_tiles = try ctx.allocBuffer(tfq5_mod.moeMaxTilesUsize(M, top_k, E) * @sizeOf(tfq5_mod.MoeTile));
    defer b_tiles.deinit();
    const b_buck = try ctx.allocBuffer(@as(usize, M) * top_k * 4);
    defer b_buck.deinit();
    const b_act = try ctx.allocBuffer(@as(usize, M) * top_k * I * 2);
    defer b_act.deinit();
    const b_ef32 = try ctx.allocBuffer(@as(usize, M) * top_k * H * 4);
    defer b_ef32.deinit();
    const b_delta = try ctx.allocBuffer(@as(usize, M) * H * 2);
    defer b_delta.deinit();
    ctx.commitResidency();

    @memcpy(b_res_bat.slice(f32, M * H), &init_res);
    @memcpy(b_x_bat.slice(u16, M * H), &init_x);
    @memcpy(b_res_seq.slice(f32, M * H), &init_res);
    @memcpy(b_x_seq.slice(u16, M * H), &init_x);

    // Path A: Batched M=32 prefill through all L layers
    {
        const max_tiles = tfq5_mod.moeMaxTiles(M, top_k, E);
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        for (&layers) |*lb| {
            enc.setPipeline(p_router);
            enc.setBuffer(b_x_bat, 0, 0);
            enc.setBuffer(lb.gkt, 0, 1);
            enc.setBuffer(lb.rbias, 0, 2);
            enc.setBuffer(b_inds, 0, 3);
            enc.setBuffer(b_wts, 0, 4);
            enc.setValue(RtrP{ .rows = M, .hidden = H, .n_experts = E, .top_k = top_k, .has_bias = 1, .routed_scaling_factor = default_routed_scaling_factor }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = M, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_bucket);
            enc.setBuffer(b_inds, 0, 0);
            enc.setBuffer(b_tiles, 0, 1);
            enc.setBuffer(b_buck, 0, 2);
            enc.setValue(tfq5_mod.MoeBucketParams{ .rows = M, .top_k = top_k, .n_experts = E }, 3);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_up_bat);
            enc.setBuffer(lb.w, 0, 0);
            enc.setBuffer(lb.sc, 0, 1);
            enc.setBuffer(lb.susv, 0, 2);
            enc.setBuffer(b_lut, 0, 3);
            enc.setBuffer(b_dummy, 0, 4);
            enc.setBuffer(b_dummy, 0, 5);
            enc.setBuffer(lb.ud, 0, 6);
            enc.setBuffer(b_x_bat, 0, 7);
            enc.setBuffer(b_tiles, 0, 8);
            enc.setBuffer(b_buck, 0, 9);
            enc.setBuffer(b_act, 0, 10);
            enc.setValue(MoeP{ .rows = M, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 0, .eps = default_rms_norm_eps }, 11);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_dn_bat);
            enc.setBuffer(lb.w, 0, 0);
            enc.setBuffer(lb.sc, 0, 1);
            enc.setBuffer(lb.susv, 0, 2);
            enc.setBuffer(b_lut, 0, 3);
            enc.setBuffer(b_dummy, 0, 4);
            enc.setBuffer(b_dummy, 0, 5);
            enc.setBuffer(lb.dd, 0, 6);
            enc.setBuffer(b_act, 0, 7);
            enc.setBuffer(b_tiles, 0, 8);
            enc.setBuffer(b_buck, 0, 9);
            enc.setBuffer(b_ef32, 0, 10);
            enc.setValue(MoeP{ .rows = M, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = default_rms_norm_eps }, 11);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_combine);
            enc.setBuffer(b_ef32, 0, 0);
            enc.setBuffer(b_inds, 0, 1);
            enc.setBuffer(b_wts, 0, 2);
            enc.setBuffer(lb.enorm, 0, 3);
            enc.setBuffer(b_delta, 0, 4);
            enc.setValue(CmbP{ .rows = M, .hidden = H, .top_k = top_k, .eps = default_rms_norm_eps }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = M, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_res);
            enc.setBuffer(b_delta, 0, 0);
            enc.setBuffer(b_delta, 0, 1);
            enc.setBuffer(lb.pnorm, 0, 2);
            enc.setBuffer(lb.pnorm, 0, 3);
            enc.setBuffer(lb.rscale, 0, 4);
            enc.setBuffer(lb.nnorm, 0, 5);
            enc.setBuffer(b_res_bat, 0, 6);
            enc.setBuffer(b_x_bat, 0, 7);
            enc.setValue(ResP{ .rows = M, .hidden = H, .has_shared = 0, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
            enc.dispatchGroups(.{ .width = 1, .height = M, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    // Path B: Token-by-token rows=1 prefill through all L layers (32 independent single-token steps)
    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        for (0..M) |row| {
            const x_off = row * H * 2;
            const res_off = row * H * 4;
            for (&layers) |*lb| {
                enc.setPipeline(p_router);
                enc.setBuffer(b_x_seq, x_off, 0);
                enc.setBuffer(lb.gkt, 0, 1);
                enc.setBuffer(lb.rbias, 0, 2);
                enc.setBuffer(b_inds, 0, 3);
                enc.setBuffer(b_wts, 0, 4);
                enc.setValue(RtrP{ .rows = 1, .hidden = H, .n_experts = E, .top_k = top_k, .has_bias = 1, .routed_scaling_factor = default_routed_scaling_factor }, 5);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_up_dec);
                enc.setBuffer(lb.w, 0, 0);
                enc.setBuffer(lb.sc, 0, 1);
                enc.setBuffer(lb.susv, 0, 2);
                enc.setBuffer(b_lut, 0, 3);
                enc.setBuffer(b_dummy, 0, 4);
                enc.setBuffer(b_dummy, 0, 5);
                enc.setBuffer(lb.ud, 0, 6);
                enc.setBuffer(b_x_seq, x_off, 7);
                enc.setBuffer(b_inds, 0, 8);
                enc.setBuffer(b_act, 0, 9);
                enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 0, .eps = default_rms_norm_eps }, 10);
                enc.dispatchGroups(.{ .width = n_rb, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_dn_dec);
                enc.setBuffer(lb.w, 0, 0);
                enc.setBuffer(lb.sc, 0, 1);
                enc.setBuffer(lb.susv, 0, 2);
                enc.setBuffer(b_lut, 0, 3);
                enc.setBuffer(b_dummy, 0, 4);
                enc.setBuffer(b_dummy, 0, 5);
                enc.setBuffer(lb.dd, 0, 6);
                enc.setBuffer(b_act, 0, 7);
                enc.setBuffer(b_inds, 0, 8);
                enc.setBuffer(b_ef32, 0, 9);
                enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = default_rms_norm_eps }, 10);
                enc.dispatchGroups(.{ .width = n_rb, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_combine);
                enc.setBuffer(b_ef32, 0, 0);
                enc.setBuffer(b_inds, 0, 1);
                enc.setBuffer(b_wts, 0, 2);
                enc.setBuffer(lb.enorm, 0, 3);
                enc.setBuffer(b_delta, 0, 4);
                enc.setValue(CmbP{ .rows = 1, .hidden = H, .top_k = top_k, .eps = default_rms_norm_eps }, 5);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(p_res);
                enc.setBuffer(b_delta, 0, 0);
                enc.setBuffer(b_delta, 0, 1);
                enc.setBuffer(lb.pnorm, 0, 2);
                enc.setBuffer(lb.pnorm, 0, 3);
                enc.setBuffer(lb.rscale, 0, 4);
                enc.setBuffer(lb.nnorm, 0, 5);
                enc.setBuffer(b_res_seq, res_off, 6);
                enc.setBuffer(b_x_seq, x_off, 7);
                enc.setValue(ResP{ .rows = 1, .hidden = H, .has_shared = 0, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
        }
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    // Assert 100% BIT-FOR-BIT EQUALITY across all M=32 rows on BOTH FP32 residual stream and BF16 output!
    const rb_u32 = b_res_bat.slice(u32, M * H);
    const rs_u32 = b_res_seq.slice(u32, M * H);
    for (rb_u32, rs_u32) |a, b| try std.testing.expectEqual(a, b);

    const xb_u16 = b_x_bat.slice(u16, M * H);
    const xs_u16 = b_x_seq.slice(u16, M * H);
    for (xb_u16, xs_u16) |a, b| try std.testing.expectEqual(a, b);
}
