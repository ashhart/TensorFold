//! Flash Next gfx12 zero-LDS qk_rope_q16 kernel parity against tf_qk_rope (D=256, D=128, and cache write).
const std = @import("std");
const qsa = @import("../launches/flashnext_qsa.zig");
const qsa_launch = @import("../launches/flashnext_qsa.zig");
const exl3_launch = @import("../launches/exl3.zig");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const ptr = fx.ptr;

test "qsa prefill zero-LDS qk_rope_q16 matches tf_qk_rope for D=256, D=128, and cache write" {
    const t = try Rig.open(1 << 22);
    defer t.close();
    if (!qsa_launch.qsaPrefillEligible(&t.on, t.kind(), 16, 2, 256, 4, 128, 512)) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x4A05 };
    const rows = 20;
    const theta: f32 = 1.0e6;
    const eps: f32 = 1.0e-6;
    var hpos: [rows]i32 = undefined;
    for (&hpos, 0..) |*p, i| p.* = @intCast(37 + i * 19);
    var dpos = try t.upload(&hpos);
    defer dpos.free();

    const hqg = try fx.acts(t, &rng, rows * 16 * 512, 1.5);
    defer gpa.free(hqg);
    const hw256 = try gpa.alloc(f32, 256);
    defer gpa.free(hw256);
    for (hw256) |*w| w.* = 0.5 + rng.unit() * 0.5;
    var dqg = try t.upload(hqg);
    defer dqg.free();
    var dw256 = try t.upload(hw256);
    defer dw256.free();
    var dref32 = try t.alloc(rows * 16 * 256 * 4);
    defer dref32.free();
    var dq16 = try t.alloc(rows * 16 * 256 * 2);
    defer dq16.free();
    try t.on.tf_qk_rope(
        ptr(?*const anyopaque, dqg),
        t.kind(),
        16 * 512,
        512,
        ptr(?[*]const f32, dw256),
        eps,
        rows,
        16,
        256,
        64,
        theta,
        ptr(?[*]const i32, dpos),
        ptr(?[*]f32, dref32),
        null,
        0,
        t.stream.handle,
    );
    try qsa_launch.qkRopeQ16(
        &t.on,
        ptr(?*const anyopaque, dqg),
        t.kind(),
        16 * 512,
        512,
        ptr(?[*]const f32, dw256),
        eps,
        rows,
        16,
        256,
        theta,
        ptr(?[*]const i32, dpos),
        ptr(?*anyopaque, dq16),
        0,
        t.stream.handle,
    );

    const hidx = try fx.acts(t, &rng, rows * 5 * 128, 1.5);
    defer gpa.free(hidx);
    const hw128 = try gpa.alloc(f32, 128);
    defer gpa.free(hw128);
    for (hw128) |*w| w.* = 0.5 + rng.unit() * 0.5;
    var didx = try t.upload(hidx);
    defer didx.free();
    var dw128 = try t.upload(hw128);
    defer dw128.free();
    var diref = try t.alloc(rows * 4 * 128 * 4);
    defer diref.free();
    var diq16 = try t.alloc(rows * 4 * 128 * 2);
    defer diq16.free();
    try t.on.tf_qk_rope(
        ptr(?*const anyopaque, didx),
        t.kind(),
        5 * 128,
        128,
        ptr(?[*]const f32, dw128),
        eps,
        rows,
        4,
        128,
        64,
        theta,
        ptr(?[*]const i32, dpos),
        ptr(?[*]f32, diref),
        null,
        0,
        t.stream.handle,
    );
    try qsa_launch.qkRopeQ16(
        &t.on,
        ptr(?*const anyopaque, didx),
        t.kind(),
        5 * 128,
        128,
        ptr(?[*]const f32, dw128),
        eps,
        rows,
        4,
        128,
        theta,
        ptr(?[*]const i32, dpos),
        ptr(?*anyopaque, diq16),
        0,
        t.stream.handle,
    );

    const cap = 512;
    const hk = try fx.acts(t, &rng, rows * 2 * 256, 1.5);
    defer gpa.free(hk);
    var dk = try t.upload(hk);
    defer dk.free();
    var dc_ref = try t.alloc(2 * cap * 256 * 2);
    defer dc_ref.free();
    var dc_got = try t.alloc(2 * cap * 256 * 2);
    defer dc_got.free();
    try t.on.tf_qk_rope(
        ptr(?*const anyopaque, dk),
        t.kind(),
        2 * 256,
        256,
        ptr(?[*]const f32, dw256),
        eps,
        rows,
        2,
        256,
        64,
        theta,
        ptr(?[*]const i32, dpos),
        null,
        ptr(?*anyopaque, dc_ref),
        cap,
        t.stream.handle,
    );
    try qsa_launch.qkRopeQ16(
        &t.on,
        ptr(?*const anyopaque, dk),
        t.kind(),
        2 * 256,
        256,
        ptr(?[*]const f32, dw256),
        eps,
        rows,
        2,
        256,
        theta,
        ptr(?[*]const i32, dpos),
        ptr(?*anyopaque, dc_got),
        cap,
        t.stream.handle,
    );
    try t.stream.synchronize();

    const gref = try rig.download(f32, dref32);
    defer gpa.free(gref);
    const gq16 = try rig.download(u16, dq16);
    defer gpa.free(gq16);
    const tol: f64 = if (t.bf16) 2e-2 else 2e-3;
    for (gref, gq16, 0..) |ref_v, got_u, i| {
        try rig.expect(@abs(t.value(got_u) - ref_v) <= tol, "qk_rope_q16 D=256 elem {d}", .{i});
    }
    const giref = try rig.download(f32, diref);
    defer gpa.free(giref);
    const giq16 = try rig.download(u16, diq16);
    defer gpa.free(giq16);
    for (giref, giq16, 0..) |ref_v, got_u, i| {
        try rig.expect(@abs(t.value(got_u) - ref_v) <= tol, "qk_rope_q16 D=128 elem {d}", .{i});
    }
    const gcr = try rig.download(u16, dc_ref);
    defer gpa.free(gcr);
    const gcg = try rig.download(u16, dc_got);
    defer gpa.free(gcg);
    for (0..rows) |r| {
        const slot: usize = @intCast(hpos[r]);
        for (0..2) |h| for (0..256) |d| {
            const idx_c = (h * cap + slot) * 256 + d;
            try rig.expect(@abs(t.value(gcg[idx_c]) - t.value(gcr[idx_c])) <= tol, "qk_rope_q16 cache {d}", .{idx_c});
        };
    }
}

test "qsa prefill wmma12 repeatability and chunk invariance across aligned and partial chunks" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    if (!qsa_launch.qsaPrefillEligible(&t.on, t.kind(), 16, 2, 256, 4, 128, 512)) return error.SkipZigTest;
    // Also verify idxPrefillWmma12 key_stride validation rejects unaligned or undersized strides.
    try std.testing.expect(!qsa_launch.validIdxKeyStride(8, 4, 34));
    try std.testing.expect(!qsa_launch.validIdxKeyStride(8, 4, 32));
    try std.testing.expect(qsa_launch.validIdxKeyStride(8, 4, 36));
    try std.testing.expect(qsa_launch.validIdxKeyStride(8, 3, 26));
    try std.testing.expect(!qsa_launch.validIdxKeyStride(8, 3, 25));

    const orig_bf16 = t.bf16;
    defer t.bf16 = orig_bf16;
    for ([_]bool{ orig_bf16, !orig_bf16 }) |use_bf16| {
        t.bf16 = use_bf16;
        try checkRepeatabilityAndFp8(t);
    }
}

fn checkRepeatabilityAndFp8(t: *Rig) !void {
    const rows: usize = 80;
    const heads: usize = 16;
    const kv_heads: usize = 2;
    const hd: usize = 256;
    const di: usize = 128;
    const top: usize = 8;
    const ratio: usize = 4;
    const key_stride: usize = top * ratio + ratio;
    const max_union: usize = 32;
    const dense_lim: usize = (top + 1) * ratio - 1; // 35: 35&7=3 mirrors pos=2051&7=3 (dense_n=3, head_n=5)
    const scale: f32 = 1.0 / 16.0;

    var rng: rig.Rng = .{ .state = 0xC0DE8 };
    const hq16 = try fx.acts(t, &rng, rows * heads * hd, 0.7);
    defer gpa.free(hq16);
    const hqg = try fx.acts(t, &rng, rows * heads * 2 * hd, 1.0);
    defer gpa.free(hqg);
    const hiq16 = try fx.acts(t, &rng, rows * 4 * di, 0.7);
    defer gpa.free(hiq16);
    const hk = try fx.acts(t, &rng, kv_heads * rows * hd, 0.7);
    defer gpa.free(hk);
    const hv = try fx.acts(t, &rng, kv_heads * rows * hd, 0.7);
    defer gpa.free(hv);
    const hpool = try fx.acts(t, &rng, (rows / ratio) * di, 0.7);
    defer gpa.free(hpool);
    var hends: [rows]i32 = undefined;
    var hcomp: [rows]i32 = undefined;
    for (0..rows) |r| {
        hends[r] = @intCast(r + 1);
        hcomp[r] = @intCast((r + 1) / ratio);
    }

    var dq16 = try t.upload(hq16);
    defer dq16.free();
    var dqg = try t.upload(hqg);
    defer dqg.free();
    var diq16 = try t.upload(hiq16);
    defer diq16.free();
    var dk = try t.upload(hk);
    defer dk.free();
    var dv = try t.upload(hv);
    defer dv.free();
    var dpool = try t.upload(hpool);
    defer dpool.free();
    var dends = try t.upload(&hends);
    defer dends.free();
    var dcomp = try t.upload(&hcomp);
    defer dcomp.free();
    var dids = try t.alloc(rows * key_stride * 4);
    defer dids.free();
    var dcnt = try t.alloc(rows * 4);
    defer dcnt.free();
    var dflg = try t.alloc(rows * 4);
    defer dflg.free();
    const max_tiles = (rows + 7) / 8 + 1;
    var dub = try t.alloc(max_tiles * max_union * 4);
    defer dub.free();
    var dum = try t.alloc(max_tiles * max_union);
    defer dum.free();
    var dul = try t.alloc(max_tiles * 4);
    defer dul.free();
    var dtt = try t.alloc(max_tiles * 32 * 4);
    defer dtt.free();
    var dtm = try t.alloc(max_tiles * 32);
    defer dtm.free();
    var dtl = try t.alloc(max_tiles * 4);
    defer dtl.free();
    var dfb = try t.alloc(rows * 4);
    defer dfb.free();

    const runChunked = struct {
        fn go(
            rt: *Rig,
            chunk: usize,
            q16: u64,
            qg: u64,
            iq16: u64,
            k: u64,
            v: u64,
            pool: u64,
            ends: u64,
            comp: u64,
            ids: u64,
            cnt: u64,
            flg: u64,
            ub: u64,
            um: u64,
            ul: u64,
            tt: u64,
            tm: u64,
            tl: u64,
            fb: u64,
            suh: u64,
            use_fp8: bool,
        ) ![]u16 {
            var dout = try rt.alloc(rows * heads * hd * 2);
            defer dout.free();
            const stride = qsa_launch.idxScoreStride(&rt.on, rows / ratio);
            var dscores = try rt.alloc(qsa_launch.idxScratchBytes(&rt.on, rows, stride));
            defer dscores.free();
            const suh_ptr: ?*const anyopaque = if (suh != 0) @ptrFromInt(suh) else null;
            var r0: usize = 0;
            while (r0 < rows) : (r0 += chunk) {
                const n = @min(chunk, rows - r0);
                const dense_n = if (r0 >= dense_lim) 0 else @min(n, dense_lim - r0);
                const sp_n = n - dense_n;
                if (dense_n > 0) {
                    try qsa_launch.denseAttnWmma12(
                        &rt.on,
                        @ptrFromInt(q16 + r0 * heads * hd * 2),
                        @ptrFromInt(k),
                        @ptrFromInt(v),
                        rt.kind(),
                        @ptrFromInt(ends + r0 * 4),
                        null,
                        @ptrFromInt(qg + r0 * heads * 2 * hd * 2),
                        suh_ptr,
                        @ptrFromInt(dout.base() + r0 * heads * hd * 2),
                        @intCast(dense_n),
                        heads,
                        kv_heads,
                        hd,
                        rows,
                        scale,
                        rt.stream.handle,
                    );
                }
                if (sp_n > 0) {
                    const p_sp0 = r0 + dense_n;
                    try qsa_launch.idxPrefillWmma12(
                        &rt.on,
                        @ptrFromInt(iq16 + p_sp0 * 4 * di * 2),
                        @ptrFromInt(pool),
                        @ptrFromInt(comp + p_sp0 * 4),
                        @ptrFromInt(ends + p_sp0 * 4),
                        @ptrFromInt(ids),
                        key_stride,
                        @ptrFromInt(cnt),
                        @ptrFromInt(flg),
                        rt.kind(),
                        @intCast(sp_n),
                        top,
                        ratio,
                        true,
                        @ptrFromInt(dscores.base()),
                        @intCast(stride),
                        .expanded,
                        rt.stream.handle,
                    );
                    const row_phase: c_int = @intCast(p_sp0 & 7);
                    const q16_s = q16 + p_sp0 * heads * hd * 2;
                    const qg_s = qg + p_sp0 * heads * 2 * hd * 2;
                    const out_s = dout.base() + p_sp0 * heads * hd * 2;
                    try qsa_launch.buildUnion8(
                        &rt.on,
                        @ptrFromInt(ids),
                        key_stride,
                        @ptrFromInt(cnt),
                        @ptrFromInt(flg),
                        null,
                        @ptrFromInt(ub),
                        @ptrFromInt(um),
                        @ptrFromInt(ul),
                        @ptrFromInt(tt),
                        @ptrFromInt(tm),
                        @ptrFromInt(tl),
                        @ptrFromInt(fb),
                        @intCast(sp_n),
                        top,
                        max_union,
                        row_phase,
                        rt.stream.handle,
                    );
                    if (use_fp8) {
                        const n_kv = r0 + n;
                        var dk_fp8 = try rt.alloc(kv_heads * n_kv * hd);
                        defer dk_fp8.free();
                        var dk_sc = try rt.alloc(kv_heads * n_kv * 4);
                        defer dk_sc.free();
                        var dv_fp8 = try rt.alloc(kv_heads * n_kv * hd);
                        defer dv_fp8.free();
                        var dv_sc = try rt.alloc(kv_heads * n_kv * 4);
                        defer dv_sc.free();
                        try qsa_launch.quantKvFp8(
                            &rt.on,
                            @ptrFromInt(k),
                            @ptrFromInt(v),
                            @ptrFromInt(dk_fp8.base()),
                            @ptrFromInt(dk_sc.base()),
                            @ptrFromInt(dv_fp8.base()),
                            @ptrFromInt(dv_sc.base()),
                            rt.kind(),
                            kv_heads,
                            rows,
                            @intCast(n_kv),
                            rt.stream.handle,
                        );
                        var dq_fp8 = try rt.alloc(sp_n * heads * hd);
                        defer dq_fp8.free();
                        var dq_sc = try rt.alloc(sp_n * heads * 4);
                        defer dq_sc.free();
                        try qsa_launch.quantQFp8(
                            &rt.on,
                            @ptrFromInt(q16_s),
                            @ptrFromInt(dq_fp8.base()),
                            @ptrFromInt(dq_sc.base()),
                            rt.kind(),
                            @intCast(sp_n * heads),
                            rt.stream.handle,
                        );
                        try qsa_launch.sparseUnion8Wmma12Fp8(
                            &rt.on,
                            @ptrFromInt(dq_fp8.base()),
                            @ptrFromInt(dq_sc.base()),
                            @ptrFromInt(dk_fp8.base()),
                            @ptrFromInt(dk_sc.base()),
                            @ptrFromInt(dv_fp8.base()),
                            @ptrFromInt(dv_sc.base()),
                            rt.kind(),
                            null,
                            @ptrFromInt(ub),
                            @ptrFromInt(um),
                            @ptrFromInt(ul),
                            @ptrFromInt(tt),
                            @ptrFromInt(tm),
                            @ptrFromInt(tl),
                            @ptrFromInt(qg_s),
                            suh_ptr,
                            @ptrFromInt(out_s),
                            @intCast(sp_n),
                            heads,
                            kv_heads,
                            hd,
                            @intCast(n_kv),
                            scale,
                            max_union,
                            row_phase,
                            rt.stream.handle,
                        );
                    } else {
                        try qsa_launch.sparseUnion8Wmma12(
                            &rt.on,
                            @ptrFromInt(q16_s),
                            @ptrFromInt(k),
                            @ptrFromInt(v),
                            rt.kind(),
                            null,
                            @ptrFromInt(ub),
                            @ptrFromInt(um),
                            @ptrFromInt(ul),
                            @ptrFromInt(tt),
                            @ptrFromInt(tm),
                            @ptrFromInt(tl),
                            @ptrFromInt(qg_s),
                            suh_ptr,
                            @ptrFromInt(out_s),
                            @intCast(sp_n),
                            heads,
                            kv_heads,
                            hd,
                            rows,
                            scale,
                            max_union,
                            row_phase,
                            rt.stream.handle,
                        );
                    }
                    try qsa_launch.sparseAttnWmma12(
                        &rt.on,
                        @ptrFromInt(q16_s),
                        @ptrFromInt(k),
                        @ptrFromInt(v),
                        rt.kind(),
                        @ptrFromInt(ids),
                        key_stride,
                        @ptrFromInt(cnt),
                        @ptrFromInt(fb),
                        @ptrFromInt(qg_s),
                        suh_ptr,
                        @ptrFromInt(out_s),
                        @intCast(sp_n),
                        heads,
                        kv_heads,
                        hd,
                        rows,
                        scale,
                        true,
                        false,
                        true,
                        rt.stream.handle,
                    );
                }
            }
            try rt.stream.synchronize();
            return rig.download(u16, dout);
        }
    }.go;

    const ref1 = try runChunked(t, 80, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), 0, false);
    defer gpa.free(ref1);
    const ref2 = try runChunked(t, 80, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), 0, false);
    defer gpa.free(ref2);
    const c32 = try runChunked(t, 32, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), 0, false);
    defer gpa.free(c32);
    const c16 = try runChunked(t, 16, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), 0, false);
    defer gpa.free(c16);

    try std.testing.expectEqualSlices(u16, ref1, ref2);
    try std.testing.expectEqualSlices(u16, ref1, c32);
    try std.testing.expectEqualSlices(u16, ref1, c16);

    // Verify opt-in FP8 union8 repeatability, chunk invariance, and parity vs exact 16-bit union8.
    const fp8_1 = try runChunked(t, 80, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), 0, true);
    defer gpa.free(fp8_1);
    const fp8_2 = try runChunked(t, 80, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), 0, true);
    defer gpa.free(fp8_2);
    const fp8_c32 = try runChunked(t, 32, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), 0, true);
    defer gpa.free(fp8_c32);
    const fp8_c16 = try runChunked(t, 16, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), 0, true);
    defer gpa.free(fp8_c16);
    try std.testing.expectEqualSlices(u16, fp8_1, fp8_2);
    try std.testing.expectEqualSlices(u16, fp8_1, fp8_c32);
    try std.testing.expectEqualSlices(u16, fp8_1, fp8_c16);
    var fp8_err_sq: f64 = 0;
    var fp8_ref_sq: f64 = 0;
    var fp8_max_err: f64 = 0;
    for (ref1, fp8_1) |ru, gu| {
        const rv = t.value(ru);
        const gv = t.value(gu);
        const d_err = @abs(gv - rv);
        fp8_max_err = @max(fp8_max_err, d_err);
        fp8_err_sq += d_err * d_err;
        fp8_ref_sq += rv * rv;
    }
    const fp8_rel_l2 = @sqrt(fp8_err_sq / @max(fp8_ref_sq, 1e-12));
    try rig.expect(fp8_rel_l2 <= 0.05 and fp8_max_err <= 0.15, "fp8 union8 rel_l2={d:.4} max={d:.4}", .{ fp8_rel_l2, fp8_max_err });

    // Verify fused EXL3 rot_in (`suh != null`) matches standalone `exl3.rotIn` and stays chunk-invariant.
    const hsuh = try gpa.alloc(u16, heads * hd);
    defer gpa.free(hsuh);
    for (hsuh, 0..) |*s_v, i| {
        const sign: f16 = if ((i * 2654435761) & 1 != 0) -1.0 else 1.0;
        s_v.* = @bitCast(sign);
    }
    var dsuh = try t.upload(hsuh);
    defer dsuh.free();
    const rot80 = try runChunked(t, 80, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), dsuh.base(), false);
    defer gpa.free(rot80);
    const rot32 = try runChunked(t, 32, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), dsuh.base(), false);
    defer gpa.free(rot32);
    try std.testing.expectEqualSlices(u16, rot80, rot32);
    const rot80_fp8 = try runChunked(t, 80, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), dsuh.base(), true);
    defer gpa.free(rot80_fp8);
    const rot32_fp8 = try runChunked(t, 32, dq16.base(), dqg.base(), diq16.base(), dk.base(), dv.base(), dpool.base(), dends.base(), dcomp.base(), dids.base(), dcnt.base(), dflg.base(), dub.base(), dum.base(), dul.base(), dtt.base(), dtm.base(), dtl.base(), dfb.base(), dsuh.base(), true);
    defer gpa.free(rot32_fp8);
    try std.testing.expectEqualSlices(u16, rot80_fp8, rot32_fp8);

    var dref_g = try t.upload(ref1);
    defer dref_g.free();
    var dref_rot = try t.alloc(rows * heads * hd * 2);
    defer dref_rot.free();
    try exl3_launch.rotIn(&t.on, dref_g.base(), t.kind(), dsuh.base(), dref_rot.base(), rows, heads * hd, t.stream.handle);
    try t.stream.synchronize();
    const want_rot = try rig.download(u16, dref_rot);
    defer gpa.free(want_rot);
    for (want_rot, rot80, 0..) |w, g, i| {
        const wf: f32 = @floatCast(@as(f16, @bitCast(w)));
        const gf: f32 = @floatCast(@as(f16, @bitCast(g)));
        try rig.expect(@abs(wf - gf) <= 2e-3, "fused suh rot_in elem {d}: want {d}, got {d}", .{ i, wf, gf });
    }
    var dfp8_g = try t.upload(fp8_1);
    defer dfp8_g.free();
    try exl3_launch.rotIn(&t.on, dfp8_g.base(), t.kind(), dsuh.base(), dref_rot.base(), rows, heads * hd, t.stream.handle);
    try t.stream.synchronize();
    const want_rot_fp8 = try rig.download(u16, dref_rot);
    defer gpa.free(want_rot_fp8);
    for (want_rot_fp8, rot80_fp8, 0..) |w, g, i| {
        const wf: f32 = @floatCast(@as(f16, @bitCast(w)));
        const gf: f32 = @floatCast(@as(f16, @bitCast(g)));
        try rig.expect(@abs(wf - gf) <= 2e-3, "fp8 fused suh rot_in elem {d}: want {d}, got {d}", .{ i, wf, gf });
    }
}
