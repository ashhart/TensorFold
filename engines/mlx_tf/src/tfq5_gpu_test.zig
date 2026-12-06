//! tfq5.zig's Metal tests: GEMV and GEMM with mixed rates and su/sv, and the Ergo and SwiGLU MoE kernels.
const tfq5 = @import("tfq5.zig");
const std = @import("std");
const mtl = @import("metal4.zig");
const tables = tfq5.tables;
const page_size = tfq5.page_size;
const magic_tfp5 = tfq5.magic_tfp5;
const format_version = tfq5.format_version;
const lut_shift = tfq5.lut_shift;
const mul_const = tfq5.mul_const;
const seed_init = tfq5.seed_init;
const flag_has_su = tfq5.flag_has_su;
const flag_has_sv = tfq5.flag_has_sv;
const no_vec = tfq5.no_vec;
const canonical_pwv5_xxh64 = tfq5.canonical_pwv5_xxh64;
const canonical_payload_xxh64 = tfq5.canonical_payload_xxh64;
const Tfp5Header = tfq5.Tfp5Header;
const Tfp5TensorMeta = tfq5.Tfp5TensorMeta;
const ExpertDesc = tfq5.ExpertDesc;
const xxh64 = tfq5.xxh64;
const align16K = tfq5.align16K;
const rateKEven = tfq5.rateKEven;
const rateKOdd = tfq5.rateKOdd;
const tensorU32Words = tfq5.tensorU32Words;
const rowblkMetaPadBytes = tfq5.rowblkMetaPadBytes;
const rowblkMetaBytes = tfq5.rowblkMetaBytes;
const writeRowblkMeta = tfq5.writeRowblkMeta;
const validateRowblkMeta = tfq5.validateRowblkMeta;
const buildCanonicalPwV5 = tfq5.buildCanonicalPwV5;
const validatePwV5Tables = tfq5.validatePwV5Tables;
const validateTfp5Header = tfq5.validateTfp5Header;
const validateTfp5TensorMeta = tfq5.validateTfp5TensorMeta;
const parseMoeLayerFilename = tfq5.parseMoeLayerFilename;
const parseMoeShardMetas = tfq5.parseMoeShardMetas;
const packTileSymbols = tfq5.packTileSymbols;
const decodeLane8Cpu = tfq5.decodeLane8Cpu;
const fwht128Cpu = tfq5.fwht128Cpu;
const matvecCpu = tfq5.matvecCpu;
const allocOrCopySlice = tfq5.allocOrCopySlice;

test "Metal GPU live verification: tfq5_gemv_bf16 (mixed rate + su/sv), tfq5_gemm_bf16, and MoE kernels" {
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return; // skip gracefully only if no Metal device
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib.deinit();

    const p_gemv = try ctx.makePipeline(lib, "tfq5_gemv_bf16");
    defer p_gemv.deinit();
    const p_gemm = try ctx.makePipeline(lib, "tfq5_gemm_bf16");
    defer p_gemm.deinit();
    const p_up_relu2 = try ctx.makePipeline(lib, "tfq5_moe_up_relu2_bf16");
    defer p_up_relu2.deinit();
    const p_dn_f32 = try ctx.makePipeline(lib, "tfq5_moe_down_f32");
    defer p_dn_f32.deinit();
    const p_dn_rms = try ctx.makePipeline(lib, "tfq5_moe_down_rmsnorm_sum_bf16");
    defer p_dn_rms.deinit();
    const p_gu_silu = try ctx.makePipeline(lib, "tfq5_moe_gate_up_silu_bf16");
    defer p_gu_silu.deinit();
    const p_dn_sum = try ctx.makePipeline(lib, "tfq5_moe_down_sum_bf16");
    defer p_dn_sum.deinit();

    const R: u32 = 256;
    const C: u32 = 256;
    const nbr: u32 = R / 128; // 2
    const nbc: u32 = C / 128; // 2
    const rb_rates = [2]u8{ 3, 10 }; // 1.5 bpw on rb=0, 5.0 bpw on rb=1
    const rb_woffs = [3]u64{ 0, @as(u64, nbc) * 256 * 3, @as(u64, nbc) * 256 * (3 + 10) };
    const total_words: usize = @intCast(rb_woffs[2]);

    const alloc = std.testing.allocator;
    const words = try alloc.alloc(u32, total_words);
    defer alloc.free(words);
    var prng = std.Random.DefaultPrng.init(0x7F05BEEF);
    const rand = prng.random();
    for (words) |*w| w.* = rand.int(u32);

    var scales: [nbr * nbc]u16 = undefined;
    for (&scales, 0..) |*s, i| {
        const h: f16 = @floatCast(0.25 + 0.1 * @as(f32, @floatFromInt(i)));
        s.* = @bitCast(h);
    }
    var su: [C]u16 = undefined;
    var sv: [R]u16 = undefined;
    for (0..C) |i| {
        const h: f16 = @floatCast(0.75 + 0.002 * @as(f32, @floatFromInt(i)));
        su[i] = @bitCast(h);
    }
    for (0..R) |i| {
        const h: f16 = @floatCast(1.25 - 0.0015 * @as(f32, @floatFromInt(i)));
        sv[i] = @bitCast(h);
    }

    const rows: u32 = 3;
    var x_bf16: [rows * C]u16 = undefined;
    var x_f32: [rows * C]f32 = undefined;
    for (0..rows * C) |i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.037) * 1.5;
        const u: u32 = @bitCast(v);
        const bf: u16 = @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
        x_bf16[i] = bf;
        x_f32[i] = @bitCast(@as(u32, bf) << 16);
    }

    // CPU reference for all 3 rows (mixed rate + su + sv)
    var y_ref: [rows * R]f32 = undefined;
    for (0..rows) |r| {
        matvecCpu(
            words,
            &scales,
            &su,
            &sv,
            &tables.canonical_lut_fp16,
            &rb_rates,
            &rb_woffs,
            R,
            C,
            0,
            x_f32[r * C ..][0..C],
            y_ref[r * R ..][0..R],
        );
    }

    const b_w = try allocOrCopySlice(&ctx, u32, words);
    defer b_w.deinit();
    const b_sc = try allocOrCopySlice(&ctx, u16, &scales);
    defer b_sc.deinit();
    const b_su = try allocOrCopySlice(&ctx, u16, &su);
    defer b_su.deinit();
    const b_sv = try allocOrCopySlice(&ctx, u16, &sv);
    defer b_sv.deinit();
    const b_lut = try allocOrCopySlice(&ctx, u16, &tables.canonical_lut_fp16);
    defer b_lut.deinit();
    const b_rbr = try allocOrCopySlice(&ctx, u8, &rb_rates);
    defer b_rbr.deinit();
    const b_rbw = try allocOrCopySlice(&ctx, u64, &rb_woffs);
    defer b_rbw.deinit();
    const b_x = try allocOrCopySlice(&ctx, u16, &x_bf16);
    defer b_x.deinit();
    const b_y1 = try ctx.allocBuffer(R * 2);
    defer b_y1.deinit();
    const b_ym = try ctx.allocBuffer(rows * R * 2);
    defer b_ym.deinit();
    ctx.commitResidency();

    const Params = extern struct {
        rows: u32,
        n: u32,
        k: u32,
        orig_n: u32,
        orig_k: u32,
        ldx: u32,
        ldo: u32,
        rate_x2: u32,
        has_su: u32,
        has_sv: u32,
        is_mixed: u32,
        add_res: u32,
        ksplit: u32,
        row_off: u32,
        k_off: u32,
        pad0: u32 = 0,
    };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    // 1. Single-row mixed-rate GEMV
    enc.setPipeline(p_gemv);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_su, 0, 2);
    enc.setBuffer(b_sv, 0, 3);
    enc.setBuffer(b_lut, 0, 4);
    enc.setBuffer(b_rbr, 0, 5);
    enc.setBuffer(b_rbw, 0, 6);
    enc.setBuffer(b_x, 0, 7);
    enc.setBuffer(b_y1, 0, 8);
    enc.setValue(Params{
        .rows = 1,
        .n = R,
        .k = C,
        .orig_n = R,
        .orig_k = C,
        .ldx = C,
        .ldo = R,
        .rate_x2 = 0,
        .has_su = 1,
        .has_sv = 1,
        .is_mixed = 1,
        .add_res = 0,
        .ksplit = 1,
        .row_off = 0,
        .k_off = 0,
    }, 9);
    enc.dispatchGroups(.{ .width = nbr, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    // 2. Multi-row mixed-rate simdgroup_matrix GEMM (rows = 3)
    enc.setPipeline(p_gemm);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_su, 0, 2);
    enc.setBuffer(b_sv, 0, 3);
    enc.setBuffer(b_lut, 0, 4);
    enc.setBuffer(b_rbr, 0, 5);
    enc.setBuffer(b_rbw, 0, 6);
    enc.setBuffer(b_x, 0, 7);
    enc.setBuffer(b_ym, 0, 8);
    enc.setValue(Params{
        .rows = rows,
        .n = R,
        .k = C,
        .orig_n = R,
        .orig_k = C,
        .ldx = C,
        .ldo = R,
        .rate_x2 = 0,
        .has_su = 1,
        .has_sv = 1,
        .is_mixed = 1,
        .add_res = 0,
        .ksplit = 1,
        .row_off = 0,
        .k_off = 0,
    }, 9);
    enc.dispatchGroups(.{ .width = nbr, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const got_y1 = b_y1.slice(u16, R);
    for (0..R) |i| {
        const gf: f32 = @bitCast(@as(u32, got_y1[i]) << 16);
        try std.testing.expectApproxEqAbs(y_ref[i], gf, 0.08);
    }

    const got_ym = b_ym.slice(u16, rows * R);
    for (0..rows * R) |i| {
        const gf: f32 = @bitCast(@as(u32, got_ym[i]) << 16);
        try std.testing.expectApproxEqAbs(y_ref[i], gf, 0.08);
    }
}

test "Metal GPU live verification: Ergo 2-proj ReLU2+RMSNorm MoE (fused & split) and 3-proj SwiGLU MoE" {
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib5 = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib5.deinit();
    const libe = try ctx.compileSource(shaders.ergo, .precise);
    defer libe.deinit();

    const p_up_relu2 = try ctx.makePipeline(lib5, "tfq5_moe_up_relu2_bf16");
    defer p_up_relu2.deinit();
    const p_dn_f32 = try ctx.makePipeline(lib5, "tfq5_moe_down_f32");
    defer p_dn_f32.deinit();
    const p_dn_rms = try ctx.makePipeline(lib5, "tfq5_moe_down_rmsnorm_sum_bf16");
    defer p_dn_rms.deinit();
    const p_gu_silu = try ctx.makePipeline(lib5, "tfq5_moe_gate_up_silu_bf16");
    defer p_gu_silu.deinit();
    const p_dn_sum = try ctx.makePipeline(lib5, "tfq5_moe_down_sum_bf16");
    defer p_dn_sum.deinit();
    const p_ergo_comb = try ctx.makePipeline(libe, "ergo_expert_rmsnorm_weighted_sum_f32");
    defer p_ergo_comb.deinit();

    const H: u32 = 128;
    const I: u32 = 128;
    const E: u32 = 4;
    const top_k: u32 = 2;
    const rate_x2: u32 = 6; // 3.0 bpw
    const blk_words: usize = @intCast(tensorU32Words(128, 128, rate_x2)); // 1536 words per 128x128 tensor
    const n_tensors: usize = E * 3; // gate, up, down for each expert

    const alloc = std.testing.allocator;
    const words = try alloc.alloc(u32, n_tensors * blk_words);
    defer alloc.free(words);
    var prng = std.Random.DefaultPrng.init(0xE0602026);
    const rand = prng.random();
    for (words) |*w| w.* = rand.int(u32);

    var scales: [n_tensors]u16 = undefined;
    for (&scales, 0..) |*s, i| {
        const h: f16 = @floatCast(0.2 + 0.03 * @as(f32, @floatFromInt(i)));
        s.* = @bitCast(h);
    }

    var su_sv: [n_tensors * 256]u16 = undefined;
    for (&su_sv, 0..) |*v, i| {
        const h: f16 = @floatCast(0.85 + 0.001 * @as(f32, @floatFromInt(i % 256)));
        v.* = @bitCast(h);
    }

    var gate_descs: [E]ExpertDesc = undefined;
    var up_descs: [E]ExpertDesc = undefined;
    var down_descs: [E]ExpertDesc = undefined;
    for (0..E) |e| {
        const g_idx = e * 3 + 0;
        const u_idx = e * 3 + 1;
        const d_idx = e * 3 + 2;
        gate_descs[e] = .{ .word_off = @intCast(g_idx * blk_words), .sc_off = @intCast(g_idx), .su_off = @intCast(g_idx * 256), .sv_off = @intCast(g_idx * 256 + 128), .rate_x2 = rate_x2, .flags = flag_has_su | flag_has_sv };
        up_descs[e] = .{ .word_off = @intCast(u_idx * blk_words), .sc_off = @intCast(u_idx), .su_off = @intCast(u_idx * 256), .sv_off = @intCast(u_idx * 256 + 128), .rate_x2 = rate_x2, .flags = flag_has_su | flag_has_sv };
        down_descs[e] = .{ .word_off = @intCast(d_idx * blk_words), .sc_off = @intCast(d_idx), .su_off = @intCast(d_idx * 256), .sv_off = @intCast(d_idx * 256 + 128), .rate_x2 = rate_x2, .flags = flag_has_su | flag_has_sv };
    }

    var x_bf16: [H]u16 = undefined;
    var x_f32: [H]f32 = undefined;
    for (0..H) |i| {
        const fv = @sin(@as(f32, @floatFromInt(i)) * 0.09) * 1.2;
        const u: u32 = @bitCast(fv);
        x_bf16[i] = @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
        x_f32[i] = @bitCast(@as(u32, x_bf16[i]) << 16);
    }

    var norm_scales: [E * H]u16 = undefined;
    for (0..E * H) |i| {
        const fv: f32 = 0.9 + 0.002 * @as(f32, @floatFromInt(i % H));
        const u: u32 = @bitCast(fv);
        norm_scales[i] = @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
    }

    const inds = [top_k]u32{ 3, 1 };
    const wts = [top_k]f32{ 1.75, 1.0784271 };
    const eps: f32 = 1e-12;

    // CPU reference for Ergo 2-proj ReLU^2 + per-expert RMSNorm + weighted sum
    var ergo_ref: [H]f32 = @splat(0.0);
    // CPU reference for 3-proj SwiGLU MoE
    var swiglu_ref: [H]f32 = @splat(0.0);

    for (0..top_k) |slot| {
        const e = inds[slot];
        const gd = gate_descs[e];
        const ud = up_descs[e];
        const dd = down_descs[e];

        var u_out: [I]f32 = undefined;
        matvecCpu(
            words[@intCast(ud.word_off)..][0..blk_words],
            scales[ud.sc_off..][0..1],
            su_sv[ud.su_off..][0..H],
            su_sv[ud.sv_off..][0..I],
            &tables.canonical_lut_fp16,
            null,
            null,
            I,
            H,
            rate_x2,
            &x_f32,
            &u_out,
        );
        var act_ergo: [I]f32 = undefined;
        for (0..I) |j| {
            const r = @max(u_out[j], 0.0);
            const rr = r * r;
            const u_bits: u32 = @bitCast(rr);
            const bf: u16 = @truncate((u_bits +% 0x7FFF +% ((u_bits >> 16) & 1)) >> 16);
            act_ergo[j] = @bitCast(@as(u32, bf) << 16);
        }
        var d_out: [H]f32 = undefined;
        matvecCpu(
            words[@intCast(dd.word_off)..][0..blk_words],
            scales[dd.sc_off..][0..1],
            su_sv[dd.su_off..][0..I],
            su_sv[dd.sv_off..][0..H],
            &tables.canonical_lut_fp16,
            null,
            null,
            H,
            I,
            rate_x2,
            &act_ergo,
            &d_out,
        );
        var sq: f32 = 0.0;
        for (d_out) |v| sq = @mulAdd(f32, v, v, sq);
        const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(H)) + eps);
        for (0..H) |c| {
            const sc_f: f32 = @bitCast(@as(u32, norm_scales[e * H + c]) << 16);
            const yn_raw = d_out[c] * inv * sc_f;
            const yb: u32 = @bitCast(yn_raw);
            const ybf: u16 = @truncate((yb +% 0x7FFF +% ((yb >> 16) & 1)) >> 16);
            const ynf: f32 = @bitCast(@as(u32, ybf) << 16);
            ergo_ref[c] += wts[slot] * ynf;
        }

        // 3-proj SwiGLU reference
        var g_out: [I]f32 = undefined;
        matvecCpu(
            words[@intCast(gd.word_off)..][0..blk_words],
            scales[gd.sc_off..][0..1],
            su_sv[gd.su_off..][0..H],
            su_sv[gd.sv_off..][0..I],
            &tables.canonical_lut_fp16,
            null,
            null,
            I,
            H,
            rate_x2,
            &x_f32,
            &g_out,
        );
        var act_sw: [I]f32 = undefined;
        for (0..I) |j| {
            const sv_act = (g_out[j] / (1.0 + @exp(-g_out[j]))) * u_out[j];
            const sb: u32 = @bitCast(sv_act);
            const sbf: u16 = @truncate((sb +% 0x7FFF +% ((sb >> 16) & 1)) >> 16);
            act_sw[j] = @bitCast(@as(u32, sbf) << 16);
        }
        var sw_d: [H]f32 = undefined;
        matvecCpu(
            words[@intCast(dd.word_off)..][0..blk_words],
            scales[dd.sc_off..][0..1],
            su_sv[dd.su_off..][0..I],
            su_sv[dd.sv_off..][0..H],
            &tables.canonical_lut_fp16,
            null,
            null,
            H,
            I,
            rate_x2,
            &act_sw,
            &sw_d,
        );
        for (0..H) |c| swiglu_ref[c] += wts[slot] * sw_d[c];
    }

    const b_w = try allocOrCopySlice(&ctx, u32, words);
    defer b_w.deinit();
    const b_sc = try allocOrCopySlice(&ctx, u16, &scales);
    defer b_sc.deinit();
    const b_susv = try allocOrCopySlice(&ctx, u16, &su_sv);
    defer b_susv.deinit();
    const b_lut = try allocOrCopySlice(&ctx, u16, &tables.canonical_lut_fp16);
    defer b_lut.deinit();
    const b_dummy = try ctx.allocBuffer(64);
    defer b_dummy.deinit();
    const b_gd = try allocOrCopySlice(&ctx, ExpertDesc, &gate_descs);
    defer b_gd.deinit();
    const b_ud = try allocOrCopySlice(&ctx, ExpertDesc, &up_descs);
    defer b_ud.deinit();
    const b_dd = try allocOrCopySlice(&ctx, ExpertDesc, &down_descs);
    defer b_dd.deinit();
    const b_x = try allocOrCopySlice(&ctx, u16, &x_bf16);
    defer b_x.deinit();
    const b_inds = try allocOrCopySlice(&ctx, u32, &inds);
    defer b_inds.deinit();
    const b_wts = try allocOrCopySlice(&ctx, f32, &wts);
    defer b_wts.deinit();
    const b_nsc = try allocOrCopySlice(&ctx, u16, &norm_scales);
    defer b_nsc.deinit();

    const b_act = try ctx.allocBuffer(top_k * I * 2);
    defer b_act.deinit();
    const b_yf32 = try ctx.allocBuffer(top_k * H * 4);
    defer b_yf32.deinit();
    const b_yscr = try ctx.allocBuffer(2 * H * 4);
    defer b_yscr.deinit();
    const b_out_split = try ctx.allocBuffer(H * 2);
    defer b_out_split.deinit();
    const b_out_fused = try ctx.allocBuffer(H * 2);
    defer b_out_fused.deinit();
    const b_act_sw = try ctx.allocBuffer(top_k * I * 2);
    defer b_act_sw.deinit();
    const b_out_sw = try ctx.allocBuffer(H * 2);
    defer b_out_sw.deinit();
    ctx.commitResidency();

    const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };
    const CombP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    // Ergo up + ReLU^2
    enc.setPipeline(p_up_relu2);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_dummy, 0, 4);
    enc.setBuffer(b_dummy, 0, 5);
    enc.setBuffer(b_ud, 0, 6);
    enc.setBuffer(b_x, 0, 7);
    enc.setBuffer(b_inds, 0, 8);
    enc.setBuffer(b_act, 0, 9);
    enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 0, .eps = eps }, 10);
    enc.dispatchGroups(.{ .width = 1, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    // Path A: high-occupancy parallel tfq5_moe_down_f32 -> ergo_expert_rmsnorm_weighted_sum_f32
    enc.setPipeline(p_dn_f32);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_dummy, 0, 4);
    enc.setBuffer(b_dummy, 0, 5);
    enc.setBuffer(b_dd, 0, 6);
    enc.setBuffer(b_act, 0, 7);
    enc.setBuffer(b_inds, 0, 8);
    enc.setBuffer(b_yf32, 0, 9);
    enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = eps }, 10);
    enc.dispatchGroups(.{ .width = 1, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_ergo_comb);
    enc.setBuffer(b_yf32, 0, 0);
    enc.setBuffer(b_inds, 0, 1);
    enc.setBuffer(b_wts, 0, 2);
    enc.setBuffer(b_nsc, 0, 3);
    enc.setBuffer(b_out_split, 0, 4);
    enc.setValue(CombP{ .rows = 1, .hidden = H, .top_k = top_k, .eps = eps }, 5);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    // Path B: single-dispatch fused tfq5_moe_down_rmsnorm_sum_bf16
    enc.setPipeline(p_dn_rms);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_dummy, 0, 4);
    enc.setBuffer(b_dummy, 0, 5);
    enc.setBuffer(b_dd, 0, 6);
    enc.setBuffer(b_act, 0, 7);
    enc.setBuffer(b_inds, 0, 8);
    enc.setBuffer(b_wts, 0, 9);
    enc.setBuffer(b_nsc, 0, 10);
    enc.setBuffer(b_yscr, 0, 11);
    enc.setBuffer(b_out_fused, 0, 12);
    enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = eps }, 13);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    // 3-proj SwiGLU MoE: gate+up+silu -> down_sum
    enc.setPipeline(p_gu_silu);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_dummy, 0, 4);
    enc.setBuffer(b_dummy, 0, 5);
    enc.setBuffer(b_gd, 0, 6);
    enc.setBuffer(b_ud, 0, 7);
    enc.setBuffer(b_x, 0, 8);
    enc.setBuffer(b_inds, 0, 9);
    enc.setBuffer(b_act_sw, 0, 10);
    enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 0, .eps = eps }, 11);
    enc.dispatchGroups(.{ .width = 1, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_dn_sum);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_dummy, 0, 4);
    enc.setBuffer(b_dummy, 0, 5);
    enc.setBuffer(b_dd, 0, 6);
    enc.setBuffer(b_act_sw, 0, 7);
    enc.setBuffer(b_inds, 0, 8);
    enc.setBuffer(b_wts, 0, 9);
    enc.setBuffer(b_out_sw, 0, 10);
    enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = eps }, 11);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const got_split = b_out_split.slice(u16, H);
    const got_fused = b_out_fused.slice(u16, H);
    const got_sw = b_out_sw.slice(u16, H);

    for (0..H) |c| {
        // Split and fused Ergo MoE GPU kernels must agree bit-for-bit!
        try std.testing.expectEqual(got_split[c], got_fused[c]);
        const gf: f32 = @bitCast(@as(u32, got_fused[c]) << 16);
        try std.testing.expectApproxEqAbs(ergo_ref[c], gf, 0.05);
        const sf: f32 = @bitCast(@as(u32, got_sw[c]) << 16);
        try std.testing.expectApproxEqAbs(swiglu_ref[c], sf, @max(@as(f32, 0.05), @abs(swiglu_ref[c]) * 0.01));
    }
}
