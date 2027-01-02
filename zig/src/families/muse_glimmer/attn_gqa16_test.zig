//! Host dispatch-planner & live Metal 0-ULP served-output tests for GQA=16 multi-row KV-sharing attention.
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

test "exl3_fuse: planGqa16Attn enforces GQA=16, ring power-of-2, row/k_len thresholds, and exact baseline splits" {
    const d = fp(0x10);
    const p = mg.exl3_fuse.Pipelines{
        .rot_out_swiglu_rot_in = d,
        .qkvg_rot_out_rope_kv = d,
        .post_norm_rstd = d,
        .norm_rot_in_blk = d,
        .rot_in = d,
        .rot_out_post_norm_rot_in = d,
        .attn_reduce_rot_in = d,
        .tree_attn_1pass_rot_in = d,
        .tree_attn_1pass_gqa4_rot_in = d,
        .tree_attn_1pass16_rot_in = d,
        .tree_attn_split_gqa4 = d,
        .tree_attn_split_gqa16 = fp(0x100),
        .attn_decode_split_gqa16 = fp(0x200),
        .attn_decode_split_gqa16_r2 = fp(0x300),
    };

    // Geometry guards: GQA=16, head_dim=128, ring_mask == 0 or power-of-2 >= 64.
    try std.testing.expect(p.planGqa16Attn(true, true, 16, 2, 128, 0, 16, 4096) == null);
    try std.testing.expect(p.planGqa16Attn(true, true, 32, 0, 128, 0, 16, 4096) == null);
    try std.testing.expect(p.planGqa16Attn(true, true, 32, 2, 64, 0, 16, 4096) == null);
    try std.testing.expect(p.planGqa16Attn(false, true, 32, 2, 128, 31, 16, 2048) == null);
    try std.testing.expect(p.planGqa16Attn(false, true, 32, 2, 128, 100, 16, 2048) == null);
    try std.testing.expect(p.planGqa16Attn(false, true, 32, 2, 128, 63, 16, 2048) != null);

    // Tree thresholds: full-only (ring_mask==0), rows in 1..16, k_len > 4096 (max_pos >= 4096); exact splits (16).
    try std.testing.expect(p.planGqa16Attn(true, true, 32, 2, 128, 0, 0, 4097) == null);
    try std.testing.expect(p.planGqa16Attn(true, true, 32, 2, 128, 0, 17, 4097) == null);
    try std.testing.expect(p.planGqa16Attn(true, true, 32, 2, 128, 0, 16, 4095) == null);
    try std.testing.expect(p.planGqa16Attn(true, true, 32, 2, 128, 0, 16, 4096) == null);
    try std.testing.expect(p.planGqa16Attn(true, true, 32, 2, 128, 255, 16, 4097) == null);
    const tf = p.planGqa16Attn(true, true, 32, 2, 128, 0, 15, 4097).?;
    try std.testing.expect(tf.kind == .tree and tf.pipe.id == fp(0x100).id and tf.splits == mg.round.max_splits and tf.tg_y == 8 and tf.threads == 256);

    // Linear mode: all k_len admitted (no cutoff divergence), r2 for single-slot rows>=2, r1 otherwise.
    try std.testing.expect(p.planGqa16Attn(false, true, 32, 2, 128, 0, 0, 2048) == null);
    try std.testing.expect(p.planGqa16Attn(false, true, 32, 2, 128, 0, 129, 2048) == null);
    const lr1_solo = p.planGqa16Attn(false, true, 32, 2, 128, 0, 1, 16).?;
    try std.testing.expect(lr1_solo.kind == .linear_r1 and lr1_solo.pipe.id == fp(0x200).id and lr1_solo.splits == mg.round.max_splits and lr1_solo.tg_y == 1 and lr1_solo.threads == 128);
    const lr1_multi = p.planGqa16Attn(false, false, 32, 2, 128, 0, 4, 2048).?;
    try std.testing.expect(lr1_multi.kind == .linear_r1 and lr1_multi.tg_y == 4 and lr1_multi.threads == 128);
    const lr2 = p.planGqa16Attn(false, true, 32, 2, 128, 0, 16, 2048).?;
    try std.testing.expect(lr2.kind == .linear_r2 and lr2.pipe.id == fp(0x300).id and lr2.splits == mg.round.max_splits and lr2.tg_y == 8 and lr2.threads == 256);
    const lr2_s = p.planGqa16Attn(false, true, 32, 2, 128, 255, 15, 2048).?;
    try std.testing.expect(lr2_s.kind == .linear_r2 and lr2_s.splits == 4 and lr2_s.tg_y == 8);

    // 1-pass GQA-4 sliding selector guards: sliding-only, k_len>=512, n_kv>0, group % 4 == 0, n_heads % 4 == 0.
    try std.testing.expect(!mg.exl3_fuse.Pipelines.use1PassGqa4(true, 32, 2, 2048));
    try std.testing.expect(!mg.exl3_fuse.Pipelines.use1PassGqa4(false, 32, 2, 511));
    try std.testing.expect(mg.exl3_fuse.Pipelines.use1PassGqa4(false, 32, 2, 512));
    try std.testing.expect(!mg.exl3_fuse.Pipelines.use1PassGqa4(false, 32, 0, 2048));
    try std.testing.expect(!mg.exl3_fuse.Pipelines.use1PassGqa4(false, 4, 2, 2048));
    try std.testing.expect(!mg.exl3_fuse.Pipelines.use1PassGqa4(false, 6, 3, 2048));
    try std.testing.expect(!mg.exl3_fuse.Pipelines.use1PassGqa4(false, 30, 2, 2048));
    try std.testing.expect(mg.exl3_fuse.Pipelines.use1PassGqa4(false, 8, 2, 512));
    try std.testing.expect(mg.exl3_fuse.Pipelines.use1PassGqa4(false, 32, 2, 2048));
}

fn makeDummyOProj(suh: mtl.Buffer, q_dim: usize, h_dim: usize) @FieldType(mg.exl3_weights.Exl3Mat, "mat") {
    return .{
        .trellis = .{ .buffer = suh, .offset = 0 },
        .suh = .{ .buffer = suh, .offset = 0 },
        .svh = .{ .buffer = suh, .offset = 0 },
        .k = q_dim,
        .n = h_dim,
        .width = .{ .halves = 8 },
        .codebook = .mcg,
        .suh_format = .f16,
        .svh_format = .f16,
    };
}

test "Muse Glimmer 0-ULP GQA=16 tree attention + attnReduceRotIn matches baseline 1pass and split_gqa4 byte-for-byte + control" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q_cmd = dev.queue4() catch try dev.queue();
    defer q_cmd.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var fp_pipes = try mg.exl3_fuse.Pipelines.init(dev, lib);
    defer fp_pipes.deinit();

    const n_heads: u32 = 32;
    const n_kv: u32 = 2;
    const hd: u32 = 128;
    const q_dim: usize = n_heads * hd;
    const sm_scale: f32 = 1.0 / @sqrt(@as(f32, hd));
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    var prng = std.Random.DefaultPrng.init(0x5e71_ca16);
    const rng = prng.random();

    const max_rows: usize = 16;
    const max_ctx: usize = 4200;
    const q_buf = try dev.buffer(max_rows * q_dim * 2, opts);
    defer q_buf.deinit();
    const g_buf = try dev.buffer(max_rows * q_dim * 2, opts);
    defer g_buf.deinit();
    const suh_buf = try dev.buffer(q_dim * 2, opts);
    defer suh_buf.deinit();
    const k_buf = try dev.buffer(max_ctx * n_kv * hd * 2, opts);
    defer k_buf.deinit();
    const v_buf = try dev.buffer(max_ctx * n_kv * hd * 2, opts);
    defer v_buf.deinit();
    const tm_buf = try dev.buffer(max_rows * @sizeOf(mg.dflash2_tree.TreeRowMeta), opts);
    defer tm_buf.deinit();
    fillRandomBf16(rng, q_buf.slice(u16, max_rows * q_dim), 0.7);
    fillRandomBf16(rng, g_buf.slice(u16, max_rows * q_dim), 0.8);
    for (suh_buf.slice(f16, q_dim)) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
    fillRandomBf16(rng, k_buf.slice(u16, max_ctx * n_kv * hd), 0.7);
    fillRandomBf16(rng, v_buf.slice(u16, max_ctx * n_kv * hd), 0.8);

    const max_pslots: usize = max_rows * n_heads * mg.round.max_splits;
    const po_ref = try dev.buffer(max_pslots * hd * 4, opts);
    defer po_ref.deinit();
    const pm_ref = try dev.buffer(max_pslots * 4, opts);
    defer pm_ref.deinit();
    const pl_ref = try dev.buffer(max_pslots * 4, opts);
    defer pl_ref.deinit();
    const po_new = try dev.buffer(max_pslots * hd * 4, opts);
    defer po_new.deinit();
    const pm_new = try dev.buffer(max_pslots * 4, opts);
    defer pm_new.deinit();
    const pl_new = try dev.buffer(max_pslots * 4, opts);
    defer pl_new.deinit();
    const rot_1p = try dev.buffer(max_rows * q_dim * 2, opts);
    defer rot_1p.deinit();
    const rot_g4 = try dev.buffer(max_rows * q_dim * 2, opts);
    defer rot_g4.deinit();
    const rot_g16 = try dev.buffer(max_rows * q_dim * 2, opts);
    defer rot_g16.deinit();
    const o_m = makeDummyOProj(suh_buf, q_dim, 512);

    const Case = struct { rows: u32, base_pos: u32, ring_mask: u32, window: u32, kv_stride: u32 };
    // Covers exact boundary transition at max_pos = 4094, 4095, 4096 (k_len = 4095, 4096, 4097) across odd/even widths.
    const cases = [_]Case{
        .{ .rows = 1, .base_pos = 4094, .ring_mask = 0, .window = 0, .kv_stride = max_ctx },
        .{ .rows = 1, .base_pos = 4095, .ring_mask = 0, .window = 0, .kv_stride = max_ctx },
        .{ .rows = 1, .base_pos = 4096, .ring_mask = 0, .window = 0, .kv_stride = max_ctx },
        .{ .rows = 3, .base_pos = 4094, .ring_mask = 0, .window = 0, .kv_stride = max_ctx },
        .{ .rows = 3, .base_pos = 4095, .ring_mask = 0, .window = 0, .kv_stride = max_ctx },
        .{ .rows = 15, .base_pos = 4092, .ring_mask = 0, .window = 0, .kv_stride = max_ctx },
        .{ .rows = 15, .base_pos = 4093, .ring_mask = 0, .window = 0, .kv_stride = max_ctx },
        .{ .rows = 16, .base_pos = 4091, .ring_mask = 0, .window = 0, .kv_stride = max_ctx },
        .{ .rows = 16, .base_pos = 4092, .ring_mask = 0, .window = 0, .kv_stride = max_ctx },
        .{ .rows = 15, .base_pos = 4128, .ring_mask = 0, .window = 0, .kv_stride = max_ctx },
        .{ .rows = 16, .base_pos = 4150, .ring_mask = 0, .window = 0, .kv_stride = max_ctx },
    };

    for (cases) |tc| {
        const tm = tm_buf.slice(mg.dflash2_tree.TreeRowMeta, tc.rows);
        var max_pos: u32 = tc.base_pos;
        for (0..tc.rows) |r| {
            if (r == 0) {
                tm[0] = .{ .slot = 0, .rope_pos = tc.base_pos, .cache_pos = tc.base_pos, .anc_mask = 1 };
            } else {
                const par = (r - 1) / 2;
                const dep = tm[par].rope_pos - tc.base_pos + 1;
                tm[r] = .{
                    .slot = 0,
                    .rope_pos = tc.base_pos + dep,
                    .cache_pos = tc.base_pos + @as(u32, @intCast(r)),
                    .anc_mask = tm[par].anc_mask | (@as(u32, 1) << @intCast(r)),
                };
                max_pos = @max(max_pos, tm[r].rope_pos);
            }
        }
        const is_full = (tc.ring_mask == 0);
        const k_len: u32 = if (is_full) (max_pos + 1) else @min(max_pos + 1, tc.window);
        const planned = fp_pipes.planGqa16Attn(true, true, n_heads, n_kv, hd, tc.ring_mask, tc.rows, k_len);
        // Preserves main's exact max_pos < 4096 (k_len <= 4096) cutoff onto 1-pass; >= 4096 onto split_gqa16.
        if (max_pos < 4096) {
            try std.testing.expect(planned == null);
        } else {
            try std.testing.expect(planned != null);
        }
        const plan = planned orelse mg.exl3_fuse.Pipelines.Gqa16Plan{
            .kind = .tree,
            .pipe = fp_pipes.tree_attn_split_gqa16,
            .splits = mg.round.max_splits,
            .tg_y = (tc.rows + 1) / 2,
            .threads = 256,
        };
        const ta = mg.kernels.TreeAttnArgs{ .rows = tc.rows, .n_heads = n_heads, .n_kv = n_kv, .head_dim = hd, .kv_stride_slot = tc.kv_stride, .ring_mask = tc.ring_mask, .window = tc.window, .splits = plan.splits, .sm_scale = sm_scale, .base_pos = tc.base_pos };

        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb_cmd = q_cmd.commandBufferUnretained();
            const enc = cb_cmd.compute(.serial);
            fp_pipes.treeAttn1PassRotIn(enc, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = tm_buf }, .{ .buf = g_buf }, o_m, .{ .buffer = rot_1p, .offset = 0 }, ta, is_full, k_len);
            fp_pipes.treeAttnSplitGqa4(enc, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = tm_buf }, .{ .buf = po_ref }, .{ .buf = pm_ref }, .{ .buf = pl_ref }, ta);
            fp_pipes.attnReduceRotIn(enc, .{ .buf = po_ref }, .{ .buf = pm_ref }, .{ .buf = pl_ref }, .{ .buf = g_buf }, o_m, .{ .buffer = rot_g4, .offset = 0 }, tc.rows, n_heads, plan.splits);
            mg.exl3_fuse.Pipelines.gqa16AttnSplit(plan, enc, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = tm_buf }, .{ .buf = po_new }, .{ .buf = pm_new }, .{ .buf = pl_new }, ta, n_kv);
            fp_pipes.attnReduceRotIn(enc, .{ .buf = po_new }, .{ .buf = pm_new }, .{ .buf = pl_new }, .{ .buf = g_buf }, o_m, .{ .buffer = rot_g16, .offset = 0 }, tc.rows, n_heads, plan.splits);
            enc.end();
            cb_cmd.commit();
            cb_cmd.wait();
            try std.testing.expect(cb_cmd.failure() == null);
        }

        const pslots = @as(usize, tc.rows) * n_heads * plan.splits;
        try std.testing.expectEqualSlices(u32, po_ref.slice(u32, pslots * hd), po_new.slice(u32, pslots * hd));
        try std.testing.expectEqualSlices(u32, pm_ref.slice(u32, pslots), pm_new.slice(u32, pslots));
        try std.testing.expectEqualSlices(u32, pl_ref.slice(u32, pslots), pl_new.slice(u32, pslots));
        // Full served output (reduce + OutGate + o_proj Hadamard rot_in) is 0-ULP byte-identical to both baselines!
        const rot_n = @as(usize, tc.rows) * q_dim;
        try std.testing.expectEqualSlices(u16, rot_g4.slice(u16, rot_n), rot_g16.slice(u16, rot_n));
        try std.testing.expectEqualSlices(u16, rot_1p.slice(u16, rot_n), rot_g16.slice(u16, rot_n));
    }

    // Planted negative control: corrupting parent bit on row 3 MUST change served rot_o bytes!
    const tm = tm_buf.slice(mg.dflash2_tree.TreeRowMeta, 16);
    tm[3].anc_mask ^= (1 << 1);
    const plan = fp_pipes.planGqa16Attn(true, true, n_heads, n_kv, hd, 0, 16, 4166).?;
    const ta_bad = mg.kernels.TreeAttnArgs{ .rows = 16, .n_heads = n_heads, .n_kv = n_kv, .head_dim = hd, .kv_stride_slot = max_ctx, .ring_mask = 0, .window = 0, .splits = plan.splits, .sm_scale = sm_scale, .base_pos = 4150 };
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb_cmd = q_cmd.commandBufferUnretained();
        const enc = cb_cmd.compute(.serial);
        mg.exl3_fuse.Pipelines.gqa16AttnSplit(plan, enc, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = tm_buf }, .{ .buf = po_new }, .{ .buf = pm_new }, .{ .buf = pl_new }, ta_bad, n_kv);
        fp_pipes.attnReduceRotIn(enc, .{ .buf = po_new }, .{ .buf = pm_new }, .{ .buf = pl_new }, .{ .buf = g_buf }, o_m, .{ .buffer = rot_g16, .offset = 0 }, 16, n_heads, plan.splits);
        enc.end();
        cb_cmd.commit();
        cb_cmd.wait();
        try std.testing.expect(cb_cmd.failure() == null);
    }
    try std.testing.expect(!std.mem.eql(u16, rot_g4.slice(u16, 16 * q_dim), rot_g16.slice(u16, 16 * q_dim)));
}

test "Muse Glimmer 0-ULP GQA=16 linear r1/r2 + attnReduceRotIn matches attn_decode_split & solo==batched across 1024 cutoff" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q_cmd = dev.queue4() catch try dev.queue();
    defer q_cmd.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();
    var fp_pipes = try mg.exl3_fuse.Pipelines.init(dev, lib);
    defer fp_pipes.deinit();

    const n_heads: u32 = 32;
    const n_kv: u32 = 2;
    const hd: u32 = 128;
    const q_dim: usize = n_heads * hd;
    const sm_scale: f32 = 1.0 / @sqrt(@as(f32, hd));
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    var prng = std.Random.DefaultPrng.init(0x1a5e_1616);
    const rng = prng.random();

    const max_rows: usize = 33;
    const slots_n: usize = 2;
    const stride_full: usize = 2200;
    const q_buf = try dev.buffer(max_rows * q_dim * 2, opts);
    defer q_buf.deinit();
    const g_buf = try dev.buffer(max_rows * q_dim * 2, opts);
    defer g_buf.deinit();
    const suh_buf = try dev.buffer(q_dim * 2, opts);
    defer suh_buf.deinit();
    const ao_buf = try dev.buffer(max_rows * q_dim * 2, opts);
    defer ao_buf.deinit();
    const k_buf = try dev.buffer(slots_n * stride_full * n_kv * hd * 2, opts);
    defer k_buf.deinit();
    const v_buf = try dev.buffer(slots_n * stride_full * n_kv * hd * 2, opts);
    defer v_buf.deinit();
    const mr_buf = try dev.buffer(max_rows * @sizeOf(mg.kernels.RowMeta), opts);
    defer mr_buf.deinit();
    fillRandomBf16(rng, q_buf.slice(u16, max_rows * q_dim), 0.7);
    fillRandomBf16(rng, g_buf.slice(u16, max_rows * q_dim), 0.8);
    for (suh_buf.slice(f16, q_dim)) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
    fillRandomBf16(rng, k_buf.slice(u16, slots_n * stride_full * n_kv * hd), 0.7);
    fillRandomBf16(rng, v_buf.slice(u16, slots_n * stride_full * n_kv * hd), 0.8);

    const max_pslots: usize = max_rows * n_heads * mg.round.max_splits;
    const po_ref = try dev.buffer(max_pslots * hd * 4, opts);
    defer po_ref.deinit();
    const pm_ref = try dev.buffer(max_pslots * 4, opts);
    defer pm_ref.deinit();
    const pl_ref = try dev.buffer(max_pslots * 4, opts);
    defer pl_ref.deinit();
    const po_new = try dev.buffer(max_pslots * hd * 4, opts);
    defer po_new.deinit();
    const pm_new = try dev.buffer(max_pslots * 4, opts);
    defer pm_new.deinit();
    const pl_new = try dev.buffer(max_pslots * 4, opts);
    defer pl_new.deinit();
    const rot_ref = try dev.buffer(max_rows * q_dim * 2, opts);
    defer rot_ref.deinit();
    const rot_new = try dev.buffer(max_rows * q_dim * 2, opts);
    defer rot_new.deinit();
    const o_m = makeDummyOProj(suh_buf, q_dim, 512);

    const Case = struct { rows: u32, single_slot: bool, ring_mask: u32, window: u32, kv_stride: u32, pos0: u32, pos1: u32 };
    const cases = [_]Case{
        // Mixed slots across 1024 cutoff (pos=200 vs 1500), plus single-slot r2 full & sliding ring wrap.
        .{ .rows = 3, .single_slot = false, .ring_mask = 0, .window = 0, .kv_stride = stride_full, .pos0 = 200, .pos1 = 1500 },
        .{ .rows = 16, .single_slot = true, .ring_mask = 0, .window = 0, .kv_stride = stride_full, .pos0 = 1200, .pos1 = 1200 },
        .{ .rows = 17, .single_slot = true, .ring_mask = 2047, .window = 1088, .kv_stride = 2048, .pos0 = 2040, .pos1 = 2040 },
        .{ .rows = 33, .single_slot = false, .ring_mask = 2047, .window = 1088, .kv_stride = 2048, .pos0 = 300, .pos1 = 2150 },
    };

    for (cases) |tc| {
        const mr = mr_buf.slice(mg.kernels.RowMeta, tc.rows);
        for (0..tc.rows) |r| {
            const s: u32 = if (tc.single_slot) 0 else @intCast(r & 1);
            mr[r] = .{ .slot = s, .pos = (if (s == 0) tc.pos0 else tc.pos1) + @as(u32, @intCast(if (tc.single_slot) r else (r / 2))) };
        }
        const plan = fp_pipes.planGqa16Attn(false, tc.single_slot, n_heads, n_kv, hd, tc.ring_mask, tc.rows, 2048).?;
        const aa = mg.kernels.AttnArgs{ .rows = tc.rows, .n_heads = n_heads, .n_kv = n_kv, .head_dim = hd, .kv_stride_slot = tc.kv_stride, .ring_mask = tc.ring_mask, .window = tc.window, .splits = plan.splits, .sm_scale = sm_scale };

        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb_cmd = q_cmd.commandBufferUnretained();
            const enc = cb_cmd.compute(.serial);
            enc.setPipeline(k.attn_decode_split);
            enc.setBuffer(q_buf, 0, 0);
            enc.setBuffer(k_buf, 0, 1);
            enc.setBuffer(v_buf, 0, 2);
            enc.setBuffer(mr_buf, 0, 3);
            enc.setBuffer(ao_buf, 0, 4);
            enc.setBuffer(po_ref, 0, 5);
            enc.setBuffer(pm_ref, 0, 6);
            enc.setBuffer(pl_ref, 0, 7);
            enc.setBuffer(g_buf, 0, 8);
            enc.setValue(aa, 9);
            enc.dispatchGroups(mtl.Size.of(n_heads / 4, tc.rows, aa.splits), mtl.Size.of(128, 1, 1));
            fp_pipes.attnReduceRotIn(enc, .{ .buf = po_ref }, .{ .buf = pm_ref }, .{ .buf = pl_ref }, .{ .buf = g_buf }, o_m, .{ .buffer = rot_ref, .offset = 0 }, tc.rows, n_heads, aa.splits);

            mg.exl3_fuse.Pipelines.gqa16AttnSplit(plan, enc, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = mr_buf }, .{ .buf = po_new }, .{ .buf = pm_new }, .{ .buf = pl_new }, aa, n_kv);
            fp_pipes.attnReduceRotIn(enc, .{ .buf = po_new }, .{ .buf = pm_new }, .{ .buf = pl_new }, .{ .buf = g_buf }, o_m, .{ .buffer = rot_new, .offset = 0 }, tc.rows, n_heads, plan.splits);
            enc.end();
            cb_cmd.commit();
            cb_cmd.wait();
            try std.testing.expect(cb_cmd.failure() == null);
        }

        const pslots = @as(usize, tc.rows) * n_heads * plan.splits;
        try std.testing.expectEqualSlices(u32, po_ref.slice(u32, pslots * hd), po_new.slice(u32, pslots * hd));
        try std.testing.expectEqualSlices(u32, pm_ref.slice(u32, pslots), pm_new.slice(u32, pslots));
        try std.testing.expectEqualSlices(u32, pl_ref.slice(u32, pslots), pl_new.slice(u32, pslots));
        try std.testing.expectEqualSlices(u16, rot_ref.slice(u16, @as(usize, tc.rows) * q_dim), rot_new.slice(u16, @as(usize, tc.rows) * q_dim));
    }

    // Cross-cutoff batch invariance: row 0 (pos=200 < 1024) solo vs batched with row 1 (pos=1500 >= 1024) is 0-ULP!
    {
        const mr = mr_buf.slice(mg.kernels.RowMeta, 2);
        mr[0] = .{ .slot = 0, .pos = 200 };
        mr[1] = .{ .slot = 1, .pos = 1500 };
        const plan2 = fp_pipes.planGqa16Attn(false, false, n_heads, n_kv, hd, 0, 2, 1501).?;
        const plan1 = fp_pipes.planGqa16Attn(false, true, n_heads, n_kv, hd, 0, 1, 201).?;
        const a2 = mg.kernels.AttnArgs{ .rows = 2, .n_heads = n_heads, .n_kv = n_kv, .head_dim = hd, .kv_stride_slot = stride_full, .ring_mask = 0, .window = 0, .splits = plan2.splits, .sm_scale = sm_scale };
        var a1 = a2;
        a1.rows = 1;
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb_cmd = q_cmd.commandBufferUnretained();
            const enc = cb_cmd.compute(.serial);
            mg.exl3_fuse.Pipelines.gqa16AttnSplit(plan2, enc, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = mr_buf }, .{ .buf = po_new }, .{ .buf = pm_new }, .{ .buf = pl_new }, a2, n_kv);
            fp_pipes.attnReduceRotIn(enc, .{ .buf = po_new }, .{ .buf = pm_new }, .{ .buf = pl_new }, .{ .buf = g_buf }, o_m, .{ .buffer = rot_new, .offset = 0 }, 2, n_heads, plan2.splits);
            mg.exl3_fuse.Pipelines.gqa16AttnSplit(plan1, enc, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = mr_buf }, .{ .buf = po_ref }, .{ .buf = pm_ref }, .{ .buf = pl_ref }, a1, n_kv);
            fp_pipes.attnReduceRotIn(enc, .{ .buf = po_ref }, .{ .buf = pm_ref }, .{ .buf = pl_ref }, .{ .buf = g_buf }, o_m, .{ .buffer = rot_ref, .offset = 0 }, 1, n_heads, plan1.splits);
            enc.end();
            cb_cmd.commit();
            cb_cmd.wait();
            try std.testing.expect(cb_cmd.failure() == null);
        }
        try std.testing.expectEqualSlices(u16, rot_ref.slice(u16, q_dim), rot_new.slice(u16, q_dim));
    }
}

test "Muse Glimmer 0-ULP 1-pass GQA-4 sliding tree attention matches baseline 1pass_rot_in byte-for-byte + control" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q_cmd = dev.queue4() catch try dev.queue();
    defer q_cmd.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var fp_pipes = try mg.exl3_fuse.Pipelines.init(dev, lib);
    defer fp_pipes.deinit();

    const n_heads: u32 = 32;
    const n_kv: u32 = 2;
    const hd: u32 = 128;
    const q_dim: usize = n_heads * hd;
    const ring: u32 = 4096;
    const win: u32 = 2048;
    const sm_scale: f32 = 1.0 / @sqrt(@as(f32, hd));
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    var prng = std.Random.DefaultPrng.init(0x511d_1604);
    const rng = prng.random();

    const max_rows: usize = 16;
    const q_buf = try dev.buffer(max_rows * q_dim * 2, opts);
    defer q_buf.deinit();
    const g_buf = try dev.buffer(max_rows * q_dim * 2, opts);
    defer g_buf.deinit();
    const suh_buf = try dev.buffer(q_dim * 2, opts);
    defer suh_buf.deinit();
    const k_buf = try dev.buffer(@as(usize, ring) * n_kv * hd * 2, opts);
    defer k_buf.deinit();
    const v_buf = try dev.buffer(@as(usize, ring) * n_kv * hd * 2, opts);
    defer v_buf.deinit();
    const tm_buf = try dev.buffer(max_rows * @sizeOf(mg.dflash2_tree.TreeRowMeta), opts);
    defer tm_buf.deinit();
    const rot_ref = try dev.buffer(max_rows * q_dim * 2, opts);
    defer rot_ref.deinit();
    const rot_g4 = try dev.buffer(max_rows * q_dim * 2, opts);
    defer rot_g4.deinit();

    fillRandomBf16(rng, q_buf.slice(u16, max_rows * q_dim), 0.7);
    fillRandomBf16(rng, g_buf.slice(u16, max_rows * q_dim), 0.8);
    fillRandomBf16(rng, k_buf.slice(u16, @as(usize, ring) * n_kv * hd), 0.7);
    fillRandomBf16(rng, v_buf.slice(u16, @as(usize, ring) * n_kv * hd), 0.8);

    const Case = struct { rows: u32, base_pos: u32, signs: bool };
    const cases = [_]Case{
        .{ .rows = 1, .base_pos = 512, .signs = false },
        .{ .rows = 3, .base_pos = 512, .signs = true },
        .{ .rows = 8, .base_pos = 1024, .signs = false },
        .{ .rows = 15, .base_pos = 2044, .signs = true },
        .{ .rows = 16, .base_pos = 4088, .signs = false },
    };

    for (cases) |tc| {
        if (tc.signs) {
            for (suh_buf.slice(u16, q_dim / 16)) |*x| x.* = rng.int(u16);
        } else {
            for (suh_buf.slice(f16, q_dim)) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
        }
        var o_m = makeDummyOProj(suh_buf, q_dim, 512);
        o_m.suh_format = if (tc.signs) .packed_signs else .f16;

        const tm = tm_buf.slice(mg.dflash2_tree.TreeRowMeta, tc.rows);
        for (0..tc.rows) |r| {
            if (r == 0) {
                tm[0] = .{ .slot = 0, .rope_pos = tc.base_pos, .cache_pos = tc.base_pos, .anc_mask = 1 };
            } else {
                const par = (r - 1) / 2;
                const dep = tm[par].rope_pos - tc.base_pos + 1;
                tm[r] = .{
                    .slot = 0,
                    .rope_pos = tc.base_pos + dep,
                    .cache_pos = tc.base_pos + @as(u32, @intCast(r)),
                    .anc_mask = tm[par].anc_mask | (@as(u32, 1) << @intCast(r)),
                };
            }
        }
        const ta = mg.kernels.TreeAttnArgs{
            .rows = tc.rows,
            .n_heads = n_heads,
            .n_kv = n_kv,
            .head_dim = hd,
            .kv_stride_slot = ring,
            .ring_mask = ring - 1,
            .window = win,
            .splits = @intFromBool(tc.signs),
            .sm_scale = sm_scale,
            .base_pos = tc.base_pos,
        };
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb_cmd = q_cmd.commandBufferUnretained();
            const enc = cb_cmd.compute(.serial);
            // Reference: untouched baseline GQA-2 1-pass kernel.
            enc.setPipeline(fp_pipes.tree_attn_1pass_rot_in);
            enc.setBuffer(q_buf, 0, 0);
            enc.setBuffer(k_buf, 0, 1);
            enc.setBuffer(v_buf, 0, 2);
            enc.setBuffer(tm_buf, 0, 3);
            enc.setBuffer(g_buf, 0, 4);
            enc.setBuffer(o_m.suh.buffer, o_m.suh.offset, 5);
            enc.setBuffer(rot_ref, 0, 6);
            enc.setValue(ta, 7);
            enc.dispatchGroups(mtl.Size.of(n_heads / 2, tc.rows, 1), mtl.Size.of(128, 1, 1));
            // Candidate: dispatched via treeAttn1PassRotIn -> tree_attn_1pass_gqa4_rot_in.
            const tc_k_len = @min(tc.base_pos + 1, win);
            fp_pipes.treeAttn1PassRotIn(enc, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = tm_buf }, .{ .buf = g_buf }, o_m, .{ .buffer = rot_g4, .offset = 0 }, ta, false, tc_k_len);
            enc.end();
            cb_cmd.commit();
            cb_cmd.wait();
            try std.testing.expect(cb_cmd.failure() == null);
        }
        try std.testing.expectEqualSlices(u16, rot_ref.slice(u16, @as(usize, tc.rows) * q_dim), rot_g4.slice(u16, @as(usize, tc.rows) * q_dim));
    }

    // Planted negative control: flipping ancestor bit on row 3 MUST change served rot_o bytes.
    const tm = tm_buf.slice(mg.dflash2_tree.TreeRowMeta, 16);
    tm[3].anc_mask ^= (1 << 1);
    const o_m = makeDummyOProj(suh_buf, q_dim, 512);
    const ta_bad = mg.kernels.TreeAttnArgs{
        .rows = 16,
        .n_heads = n_heads,
        .n_kv = n_kv,
        .head_dim = hd,
        .kv_stride_slot = ring,
        .ring_mask = ring - 1,
        .window = win,
        .splits = 0,
        .sm_scale = sm_scale,
        .base_pos = 4088,
    };
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb_cmd = q_cmd.commandBufferUnretained();
        const enc = cb_cmd.compute(.serial);
        fp_pipes.treeAttn1PassRotIn(enc, .{ .buf = q_buf }, .{ .buf = k_buf }, .{ .buf = v_buf }, .{ .buf = tm_buf }, .{ .buf = g_buf }, o_m, .{ .buffer = rot_g4, .offset = 0 }, ta_bad, false, win);
        enc.end();
        cb_cmd.commit();
        cb_cmd.wait();
        try std.testing.expect(cb_cmd.failure() == null);
    }
    try std.testing.expect(!std.mem.eql(u16, rot_ref.slice(u16, 16 * q_dim), rot_g4.slice(u16, 16 * q_dim)));
}
