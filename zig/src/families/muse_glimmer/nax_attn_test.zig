//! Host planner/refusal tests and live Metal 4 served-output & batch-invariance tests for opt-in NAX attention.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn fillRandomBf16(rng: std.Random, slice: []u16, scale: f32) void {
    for (slice) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn fp(tag: usize) mtl.Pipeline {
    return .{ .id = @ptrFromInt(tag) };
}

fn buildBranchingTree(base_pos: u32, rows: usize, out: []mg.dflash2_tree.TreeRowMeta) void {
    for (0..rows) |r| {
        if (r == 0) {
            out[0] = .{ .slot = 0, .rope_pos = base_pos, .cache_pos = base_pos, .anc_mask = 1 };
        } else {
            const par = (r - 1) / 2;
            const depth = out[par].rope_pos - base_pos + 1;
            out[r] = .{
                .slot = 0,
                .rope_pos = base_pos + depth,
                .cache_pos = base_pos + @as(u32, @intCast(r)),
                .anc_mask = out[par].anc_mask | (@as(u32, 1) << @intCast(r)),
            };
        }
    }
}

fn compareRotO(a: []const f16, b: []const f16) struct { max_abs: f64, cos: f64 } {
    var max_abs: f64 = 0.0;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |xa, xb| {
        const fa: f64 = @floatCast(xa);
        const fb: f64 = @floatCast(xb);
        max_abs = @max(max_abs, @abs(fa - fb));
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    const denom = @sqrt(na * nb);
    return .{ .max_abs = max_abs, .cos = if (denom > 0.0) dot / denom else 1.0 };
}

test "nax_attn: default-off plan always returns null and enable refuses unsupported configs" {
    var n = mg.nax_attn.Pipelines{ .tree_attn_nax = fp(0x100), .attn_nax = fp(0x200), .enabled = false };
    try std.testing.expect(n.ready());

    // Default-off must never dispatch NAX regardless of mode, rows, or k_len.
    try std.testing.expect(n.plan(true, 32, 2, 128, 0, 16, 4096) == null);
    try std.testing.expect(n.plan(false, 32, 2, 128, 0, 1, 35000) == null);

    // Refusals: pre-M5 (!tensor_units), non-EXL3, non-GQA16, wrong head_dim, or missing pipelines.
    const good_c = mg.config.Config{ .n_heads = 32, .n_kv = 2, .head_dim = 128 };
    try std.testing.expectError(error.UnsupportedNaxTreeAttn, n.enable(false, true, good_c));
    try std.testing.expectError(error.UnsupportedNaxTreeAttn, n.enable(true, false, good_c));
    try std.testing.expectError(error.UnsupportedNaxTreeAttn, n.enable(true, true, .{ .n_heads = 16, .n_kv = 2, .head_dim = 128 }));
    try std.testing.expectError(error.UnsupportedNaxTreeAttn, n.enable(true, true, .{ .n_heads = 32, .n_kv = 0, .head_dim = 128 }));
    try std.testing.expectError(error.UnsupportedNaxTreeAttn, n.enable(true, true, .{ .n_heads = 32, .n_kv = 2, .head_dim = 64 }));

    var missing = mg.nax_attn.Pipelines{ .tree_attn_nax = fp(0x100), .attn_nax = null };
    try std.testing.expectError(error.UnsupportedNaxTreeAttn, missing.enable(true, true, good_c));

    var no_fuse: ?mg.exl3_fuse.Pipelines = null;
    var why_fuse: []const u8 = "";
    try mg.nax_attn.enableOnFuse(false, &no_fuse, false, false, good_c, &why_fuse);
    try std.testing.expectError(error.UnsupportedNaxTreeAttn, mg.nax_attn.enableOnFuse(true, &no_fuse, true, true, good_c, &why_fuse));
    try std.testing.expect(std.mem.indexOf(u8, why_fuse, mg.nax_attn.env_name) != null);

    // Enabling with all valid preconditions succeeds and leaves enabled=true.
    try n.enable(true, true, good_c);
    try std.testing.expect(n.enabled);

    // Startup guard refuses pre-M5 (!tensor_units), GGUF, BF16, bad geometry, and missing pipelines by name.
    const ok_exl3 = mg.config.Config{ .n_heads = 32, .n_kv = 2, .head_dim = 128, .quant = .exl3 };
    var why: []const u8 = "";
    try mg.nax_attn.checkStartup(false, true, .{ .quant = .bf16 }, false, false, &why);
    try mg.nax_attn.checkStartup(true, false, ok_exl3, true, true, &why);
    try std.testing.expectError(error.UnsupportedNaxTreeAttn, mg.nax_attn.checkStartup(true, false, ok_exl3, false, true, &why));
    try std.testing.expect(std.mem.indexOf(u8, why, mg.nax_attn.env_name) != null);
    try std.testing.expectError(error.UnsupportedNaxTreeAttn, mg.nax_attn.checkStartup(true, true, ok_exl3, true, true, &why));
    try std.testing.expectError(error.UnsupportedNaxTreeAttn, mg.nax_attn.checkStartup(true, false, .{ .n_heads = 32, .n_kv = 2, .head_dim = 128, .quant = .bf16 }, true, true, &why));
    try std.testing.expectError(error.UnsupportedNaxTreeAttn, mg.nax_attn.checkStartup(true, false, ok_exl3, true, false, &why));
}

test "nax_attn: enabled planner enforces geometry, tree thresholds, and batch-invariant linear splits" {
    const n = mg.nax_attn.Pipelines{ .tree_attn_nax = fp(0x100), .attn_nax = fp(0x200), .enabled = true };

    // Geometry and ring_mask guards.
    try std.testing.expect(n.plan(true, 16, 2, 128, 0, 16, 4096) == null);
    try std.testing.expect(n.plan(true, 32, 2, 64, 0, 16, 4096) == null);
    try std.testing.expect(n.plan(false, 32, 2, 128, 31, 4, 2048) == null);
    try std.testing.expect(n.plan(false, 32, 2, 128, 100, 4, 2048) == null);
    try std.testing.expect(n.plan(false, 32, 2, 128, 0, 0, 2048) == null);
    try std.testing.expect(n.plan(false, 32, 2, 128, 0, 129, 2048) == null);
    try std.testing.expect(n.plan(false, 32, 2, 128, 0, 1, 0) == null);

    // Tree mode: requires rows <= 32 and k_len >= 1024; uses 32 splits for k_len > 4096 and rows <= 16.
    try std.testing.expect(n.plan(true, 32, 2, 128, 0, 16, 1023) == null);
    try std.testing.expect(n.plan(true, 32, 2, 128, 0, 33, 4096) == null);
    const t_1k = n.plan(true, 32, 2, 128, 0, 15, 1024).?;
    try std.testing.expectEqual(@as(u32, 16), t_1k.splits);
    try std.testing.expectEqual(@as(u32, 8), t_1k.tg_y);
    const t_4k = n.plan(true, 32, 2, 128, 0, 16, 4096).?;
    try std.testing.expectEqual(@as(u32, 16), t_4k.splits);
    const t_8k = n.plan(true, 32, 2, 128, 0, 16, 8192).?;
    try std.testing.expectEqual(@as(u32, 32), t_8k.splits);
    const t_32r = n.plan(true, 32, 2, 128, 0, 32, 8192).?;
    try std.testing.expectEqual(@as(u32, 16), t_32r.splits);
    const t_slide = n.plan(true, 32, 2, 128, 2047, 16, 1024).?;
    try std.testing.expectEqual(@as(u32, 16), t_slide.splits);

    // Linear mode: zero k_len cutoff and batch-invariant splits across all rows (1..128) and positions.
    for ([_]u32{ 1, 17, 500, 1023, 1024, 35000 }) |k_len| {
        for ([_]u32{ 1, 2, 7, 16, 128 }) |rows| {
            const lf = n.plan(false, 32, 2, 128, 0, rows, k_len).?;
            try std.testing.expectEqual(@as(u32, mg.round.max_splits), lf.splits);
            try std.testing.expectEqual((rows + 1) / 2, lf.tg_y);
            const ls = n.plan(false, 32, 2, 128, 2047, rows, k_len).?;
            try std.testing.expectEqual(@as(u32, 4), ls.splits);
            try std.testing.expectEqual((rows + 1) / 2, ls.tg_y);
        }
    }
}

test "nax_attn live Metal 4: default-off untouched, batch-invariant solo==concurrent, and served rot_o fidelity" {
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    if (!dev.tensorUnits()) return error.SkipZigTest;
    const os = mtl.objc.osVersion();
    const lib = mtl.Library.fromBytes(dev, mtl.selectMetallib(metallib_mod, os.major, os.minor, true)) catch return error.SkipZigTest;
    defer lib.deinit();
    const queue = dev.queue4() catch try dev.queue();
    defer queue.deinit();

    var fp_pipes = try mg.exl3_fuse.Pipelines.init(dev, lib);
    defer fp_pipes.deinit();

    // 1. Default-off regression: freshly initialized Pipelines keeps opt-in disabled and returns null.
    try std.testing.expect(!fp_pipes.nax_attn.enabled);
    try std.testing.expect(fp_pipes.nax_attn.ready());
    try std.testing.expect(fp_pipes.nax_attn.plan(true, 32, 2, 128, 0, 16, 4128) == null);
    try std.testing.expect(fp_pipes.nax_attn.plan(false, 32, 2, 128, 0, 1, 1024) == null);

    // Enable opt-in NAX attention through the exact production validator.
    const cfg = mg.config.Config{ .n_heads = 32, .n_kv = 2, .head_dim = 128 };
    var fp_opt: ?mg.exl3_fuse.Pipelines = fp_pipes;
    var why_live: []const u8 = "";
    try mg.nax_attn.enableOnFuse(true, &fp_opt, true, true, cfg, &why_live);
    fp_pipes = fp_opt.?;
    try std.testing.expect(fp_pipes.nax_attn.enabled);

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const n_heads: u32 = 32;
    const n_kv: u32 = 2;
    const head_dim: u32 = 128;
    const q_dim: usize = n_heads * head_dim;
    const kv_dim: usize = n_kv * head_dim;
    const sm_scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));

    var prng = std.Random.DefaultPrng.init(0x5EED_9A75);
    const rng = prng.random();

    // Shared output-gate + o_proj suh buffers for served attnReduceRotIn verification.
    const max_rows: usize = 16;
    const g_buf = try dev.buffer(max_rows * q_dim * 2, opts);
    defer g_buf.deinit();
    const su_buf = try dev.buffer(q_dim * 2, opts);
    defer su_buf.deinit();
    fillRandomBf16(rng, g_buf.slice(u16, max_rows * q_dim), 1.0);
    for (su_buf.slice(f16, q_dim)) |*x| x.* = if (rng.boolean()) @as(f16, 1.0) else @as(f16, -1.0);
    const ProjMatrix = @FieldType(mg.exl3_weights.Exl3Mat, "mat");
    const fake_mat = ProjMatrix{
        .trellis = .{ .buffer = su_buf, .offset = 0 },
        .suh = .{ .buffer = su_buf, .offset = 0 },
        .svh = .{ .buffer = su_buf, .offset = 0 },
        .k = q_dim,
        .n = 128,
        .width = .{ .halves = 8 },
        .suh_format = .f16,
        .svh_format = .f16,
    };

    const max_part = max_rows * n_heads * 32;
    const po_a = try dev.buffer(max_part * head_dim * 4, opts);
    defer po_a.deinit();
    const pm_a = try dev.buffer(max_part * 4, opts);
    defer pm_a.deinit();
    const pl_a = try dev.buffer(max_part * 4, opts);
    defer pl_a.deinit();
    const po_b = try dev.buffer(max_part * head_dim * 4, opts);
    defer po_b.deinit();
    const pm_b = try dev.buffer(max_part * 4, opts);
    defer pm_b.deinit();
    const pl_b = try dev.buffer(max_part * 4, opts);
    defer pl_b.deinit();
    const rot_a = try dev.buffer(max_rows * q_dim * 2, opts);
    defer rot_a.deinit();
    const rot_b = try dev.buffer(max_rows * q_dim * 2, opts);
    defer rot_b.deinit();

    // 2. Batch-composition invariance (solo == concurrent bit-for-bit) across short and long positions.
    {
        const kv_stride: u32 = 4200;
        const n_slots: usize = 2;
        const q_buf = try dev.buffer(4 * q_dim * 2, opts);
        defer q_buf.deinit();
        const k_buf = try dev.buffer(n_slots * kv_stride * kv_dim * 2, opts);
        defer k_buf.deinit();
        const v_buf = try dev.buffer(n_slots * kv_stride * kv_dim * 2, opts);
        defer v_buf.deinit();
        const mr_batch = try dev.buffer(4 * @sizeOf(mg.kernels.RowMeta), opts);
        defer mr_batch.deinit();
        const mr_solo = try dev.buffer(@sizeOf(mg.kernels.RowMeta), opts);
        defer mr_solo.deinit();

        fillRandomBf16(rng, q_buf.slice(u16, 4 * q_dim), 1.5);
        fillRandomBf16(rng, k_buf.slice(u16, n_slots * kv_stride * kv_dim), 1.5);
        fillRandomBf16(rng, v_buf.slice(u16, n_slots * kv_stride * kv_dim), 1.0);

        // Mix short rows below 1024 (pos=17, pos=500) with long rows (pos=2048, pos=4096).
        const batch_meta = [_]mg.kernels.RowMeta{
            .{ .slot = 0, .pos = 17 },
            .{ .slot = 1, .pos = 4096 },
            .{ .slot = 0, .pos = 500 },
            .{ .slot = 1, .pos = 2048 },
        };
        @memcpy(mr_batch.slice(mg.kernels.RowMeta, 4), &batch_meta);

        for ([_]struct { ring_mask: u32, window: u32 }{
            .{ .ring_mask = 0, .window = 0 },
            .{ .ring_mask = 2047, .window = 1024 },
        }) |layer| {
            const p_batch = fp_pipes.nax_attn.plan(false, n_heads, n_kv, head_dim, layer.ring_mask, 4, 4097).?;
            const p_solo = fp_pipes.nax_attn.plan(false, n_heads, n_kv, head_dim, layer.ring_mask, 1, 18).?;
            try std.testing.expectEqual(p_batch.splits, p_solo.splits);

            // Run 4-row mixed batch -> rot_a.
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb_b = queue.commandBufferUnretained();
                const enc_b = cb_b.compute(.serial);
                const aa_b = mg.kernels.AttnArgs{ .rows = 4, .n_heads = n_heads, .n_kv = n_kv, .head_dim = head_dim, .kv_stride_slot = kv_stride, .ring_mask = layer.ring_mask, .window = layer.window, .splits = p_batch.splits, .sm_scale = sm_scale };
                mg.nax_attn.Pipelines.encodeSplit(p_batch, enc_b, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = mr_batch }, .{ .buf = po_a }, .{ .buf = pm_a }, .{ .buf = pl_a }, aa_b, n_kv);
                fp_pipes.attnReduceRotIn(enc_b, .{ .buf = po_a }, .{ .buf = pm_a }, .{ .buf = pl_a }, .{ .buf = g_buf }, fake_mat, .{ .buffer = rot_a, .offset = 0 }, 4, n_heads, p_batch.splits);
                enc_b.end();
                cb_b.commit();
                cb_b.wait();
                try std.testing.expect(cb_b.failure() == null);
            }

            // Run row 0 (pos=17, below 1024) solo -> rot_b and demand 0-byte difference against batch row 0.
            mr_solo.slice(mg.kernels.RowMeta, 1)[0] = batch_meta[0];
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb_s = queue.commandBufferUnretained();
                const enc_s = cb_s.compute(.serial);
                const aa_s = mg.kernels.AttnArgs{ .rows = 1, .n_heads = n_heads, .n_kv = n_kv, .head_dim = head_dim, .kv_stride_slot = kv_stride, .ring_mask = layer.ring_mask, .window = layer.window, .splits = p_solo.splits, .sm_scale = sm_scale };
                mg.nax_attn.Pipelines.encodeSplit(p_solo, enc_s, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = mr_solo }, .{ .buf = po_b }, .{ .buf = pm_b }, .{ .buf = pl_b }, aa_s, n_kv);
                fp_pipes.attnReduceRotIn(enc_s, .{ .buf = po_b }, .{ .buf = pm_b }, .{ .buf = pl_b }, .{ .buf = g_buf }, fake_mat, .{ .buffer = rot_b, .offset = 0 }, 1, n_heads, p_solo.splits);
                enc_s.end();
                cb_s.commit();
                cb_s.wait();
                try std.testing.expect(cb_s.failure() == null);
            }

            try std.testing.expectEqualSlices(u16, rot_a.slice(u16, max_rows * q_dim)[0..q_dim], rot_b.slice(u16, max_rows * q_dim)[0..q_dim]);
        }
    }

    // 3. Served-output rot_o fidelity at actual dispatched tree (>=4K, 32 splits) and sliding-wrap shapes vs GQA=16.
    {
        const rows: u32 = 16;
        const base_pos: u32 = 4112;
        const kv_stride: u32 = base_pos + rows;
        const q_buf = try dev.buffer(rows * q_dim * 2, opts);
        defer q_buf.deinit();
        const k_buf = try dev.buffer(kv_stride * kv_dim * 2, opts);
        defer k_buf.deinit();
        const v_buf = try dev.buffer(kv_stride * kv_dim * 2, opts);
        defer v_buf.deinit();
        const tm_buf = try dev.buffer(rows * @sizeOf(mg.dflash2_tree.TreeRowMeta), opts);
        defer tm_buf.deinit();

        fillRandomBf16(rng, q_buf.slice(u16, rows * q_dim), 1.5);
        fillRandomBf16(rng, k_buf.slice(u16, kv_stride * kv_dim), 1.5);
        fillRandomBf16(rng, v_buf.slice(u16, kv_stride * kv_dim), 1.0);
        buildBranchingTree(base_pos, rows, tm_buf.slice(mg.dflash2_tree.TreeRowMeta, rows));

        const p_nax = fp_pipes.nax_attn.plan(true, n_heads, n_kv, head_dim, 0, rows, base_pos + 1).?;
        const p_ref = fp_pipes.planGqa16Attn(true, true, n_heads, n_kv, head_dim, 0, rows, base_pos + 1).?;
        try std.testing.expectEqual(@as(u32, 32), p_nax.splits);
        try std.testing.expectEqual(@as(u32, 16), p_ref.splits);

        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            const ta_nax = mg.kernels.TreeAttnArgs{ .rows = rows, .n_heads = n_heads, .n_kv = n_kv, .head_dim = head_dim, .kv_stride_slot = kv_stride, .ring_mask = 0, .window = 0, .splits = p_nax.splits, .sm_scale = sm_scale, .base_pos = base_pos };
            const ta_ref = mg.kernels.TreeAttnArgs{ .rows = rows, .n_heads = n_heads, .n_kv = n_kv, .head_dim = head_dim, .kv_stride_slot = kv_stride, .ring_mask = 0, .window = 0, .splits = p_ref.splits, .sm_scale = sm_scale, .base_pos = base_pos };
            mg.nax_attn.Pipelines.encodeSplit(p_nax, enc, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = tm_buf }, .{ .buf = po_a }, .{ .buf = pm_a }, .{ .buf = pl_a }, ta_nax, n_kv);
            mg.exl3_fuse.Pipelines.gqa16AttnSplit(p_ref, enc, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = tm_buf }, .{ .buf = po_b }, .{ .buf = pm_b }, .{ .buf = pl_b }, ta_ref, n_kv);
            fp_pipes.attnReduceRotIn(enc, .{ .buf = po_a }, .{ .buf = pm_a }, .{ .buf = pl_a }, .{ .buf = g_buf }, fake_mat, .{ .buffer = rot_a, .offset = 0 }, rows, n_heads, p_nax.splits);
            fp_pipes.attnReduceRotIn(enc, .{ .buf = po_b }, .{ .buf = pm_b }, .{ .buf = pl_b }, .{ .buf = g_buf }, fake_mat, .{ .buffer = rot_b, .offset = 0 }, rows, n_heads, p_ref.splits);
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);
        }

        const cmp = compareRotO(rot_a.slice(f16, rows * q_dim), rot_b.slice(f16, rows * q_dim));
        try std.testing.expect(cmp.cos > 0.999999);
        try std.testing.expect(cmp.max_abs < 0.01);
    }
}
