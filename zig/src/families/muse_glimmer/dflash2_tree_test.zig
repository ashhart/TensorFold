//! Unit and live Metal 4 0-ULP bit-exactness tests for Muse Glimmer 1.5 Tree-DFlash2.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const gpu_full = mg.lanes_gpu_full;
const metallib_mod = @import("muse_glimmer_metallib");
const tree = mg.dflash2_tree;

const f32ToBf16 = mg.exl3_weights.f32ToBf16;

fn fillBf16(rng: std.Random, buf: mtl.Buffer, count: usize, scale: f32) void {
    for (buf.slice(u16, count)) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn allocExl3(
    a: std.mem.Allocator,
    dev: mtl.Device,
    owned: *std.ArrayList(mtl.Buffer),
    rng: std.Random,
    k_dim: usize,
    n_dim: usize,
    halves: u16,
    book: mg.exl3_weights.format.Codebook,
) !mg.exl3_weights.Exl3Mat {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const w = mg.exl3_weights.format.Width{ .halves = halves };
    const t_words = (k_dim / 16) * (n_dim / 16) * w.tileWords();
    const t_buf = try dev.buffer(t_words * 2, opts);
    try owned.append(a, t_buf);
    for (t_buf.slice(i16, t_words)) |*x| x.* = rng.int(i16);
    const suh_buf = try dev.buffer(k_dim * 2, opts);
    try owned.append(a, suh_buf);
    for (suh_buf.slice(f16, k_dim)) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.2);
    const svh_buf = try dev.buffer(n_dim * 2, opts);
    try owned.append(a, svh_buf);
    for (svh_buf.slice(f16, n_dim)) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.2);
    return .{
        .mat = .{
            .trellis = .{ .buffer = t_buf, .offset = 0 },
            .suh = .{ .buffer = suh_buf, .offset = 0 },
            .svh = .{ .buffer = svh_buf, .offset = 0 },
            .k = k_dim,
            .n = n_dim,
            .width = w,
            .codebook = book,
            .suh_format = .f16,
            .svh_format = .f16,
        },
    };
}

test "dflash2_tree: SplitMix64 keyed Gumbel uniform matches lanes.gpu_full bit-for-bit" {
    const seeds = [_]u64{ 0, 42, 0xdead_beef_cafe_babe, 123456789 };
    const positions = [_]u32{ 0, 1, 17, 4096, 131071 };
    const ids = [_]u32{ 0, 1, 7, 1024, 202047 };
    for (seeds) |seed| {
        for (positions) |pos| {
            const kb = tree.keyBase(seed, pos);
            for (ids) |id| {
                const got = tree.raceUniform(kb, id);
                const want = gpu_full.raceUniform(seed, pos, id);
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
    }
}

test "dflash2_tree: TreeMeta geometry, path validation, Calib, and anchored/coupled trees" {
    // Tree: 0 -> {1, 2}, 1 -> {3}, 2 -> {4, 5}, 4 -> {6}
    const parents = [_]i32{ -1, 0, 0, 1, 2, 2, 4 };
    try std.testing.expect(!tree.isChainParents(&parents));
    try std.testing.expect(tree.isChainParents(&.{ -1, 0, 1, 2 }));

    const tm = try tree.buildMeta(&parents, 10);
    try std.testing.expectEqual(@as(u32, 7), tm.rows);
    try std.testing.expectEqual(@as(u32, 3), tm.max_depth);
    try std.testing.expectEqual(@as(u32, 0b0000001), tm.anc_mask[0]);
    try std.testing.expectEqual(@as(u32, 0b0000101), tm.anc_mask[2]);
    try std.testing.expectEqual(@as(u32, 0b1010101), tm.anc_mask[6]);

    try tree.validatePath(&parents, &.{ 0, 2, 4, 6 });
    try std.testing.expect(!tree.isLinearPrefix(&.{ 0, 2, 4, 6 }));
    try std.testing.expect(tree.isLinearPrefix(&.{ 0, 1 }));
    try std.testing.expectError(error.MuseGlimmerInvalidTreePath, tree.validatePath(&parents, &.{ 0, 1, 4 }));

    // Build anchored tree on a branching probability lattice.
    const top: usize = 4;
    const slots: usize = 4;
    var cands = [_]u32{ 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 40, 41, 42, 43 };
    var probs: [slots * top * top]f32 = @splat(0.0);
    // Depth 0 from anchor (p=0): split 0.50 / 0.45 between tok 10 and tok 11.
    probs[0] = 0.50;
    probs[1] = 0.45;
    probs[2] = 0.05;
    // Depth 1 from p=0 (tok 10): 0.85 -> tok 20; from p=1 (tok 11): 0.90 -> tok 21.
    probs[(1 * top + 0) * top + 0] = 0.85;
    probs[(1 * top + 1) * top + 1] = 0.90;
    // Depth 2 from p=0 -> tok 30 (0.80); from p=1 -> tok 31 (0.85).
    probs[(2 * top + 0) * top + 0] = 0.80;
    probs[(2 * top + 1) * top + 1] = 0.85;

    var cal: tree.Calib = .{};
    const chain = [_]u32{ 10, 20, 30, 40 };
    const bt = tree.buildAnchoredTree(&chain, &cands, &probs, &cal, slots, top, 6, 100);
    try std.testing.expect(bt.len >= 4);
    try std.testing.expectEqual(@as(u32, 10), bt.tokens[0]);
    try std.testing.expectEqual(@as(i32, -1), bt.parents[0]);
    // Sibling 11 must appear as another root child (parent == -1).
    var saw_sibling = false;
    for (0..bt.len) |i| {
        if (bt.tokens[i] == 11 and bt.parents[i] == -1) saw_sibling = true;
    }
    try std.testing.expect(saw_sibling);

    // Coupled sampled tree is deterministic and valid.
    const gctx = tree.GumbelCtx{ .seed = 77, .pos0 = 25, .inv_t = 1.0 / 0.6, .top_p = 0.95, .min_log = -std.math.inf(f64), .top_k = 0 };
    const ct1 = tree.buildCoupledTree(gctx, &cands, &probs, &cal, slots, top, 6, 100);
    const ct2 = tree.buildCoupledTree(gctx, &cands, &probs, &cal, slots, top, 6, 100);
    try std.testing.expect(ct1.len >= 1);
    try std.testing.expectEqual(ct1.len, ct2.len);
    try std.testing.expectEqualSlices(u32, ct1.tokens[0..ct1.len], ct2.tokens[0..ct2.len]);
    try std.testing.expectEqualSlices(i32, ct1.parents[0..ct1.len], ct2.parents[0..ct2.len]);

    // Calib online observation shifts intercept upward on accept.
    const before = cal.intercepts[0];
    cal.observe(0, 0.5, true);
    try std.testing.expect(cal.intercepts[0] > before);
}

test "Muse Glimmer tree verify & KV compaction are 0-ULP bit-exact vs serial decode1 (BF16 & EXL3, ring wrap)" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();

    const a = std.testing.allocator;
    const H: u32 = 256;
    const I: u32 = 512;
    const NH: u32 = 4;
    const NKV: u32 = 2;
    const HD: u32 = 128;
    const Q_DIM: u32 = NH * HD;
    const KV_DIM: u32 = NKV * HD;
    const V: u32 = 64;
    const V_PAD: u32 = 128;

    var cfg = mg.config.Config{
        .layers = 2,
        .hidden = H,
        .intermediate = I,
        .n_heads = NH,
        .n_kv = NKV,
        .head_dim = HD,
        .vocab = V,
        .max_pos = 32,
        .sliding_window = 8,
        .rms_norm_eps = 1e-6,
        .post_norm_eps = 1e-5,
        .qk_scale_factor = 3.87,
        .output_multiplier = 0.2,
        .final_logit_softcapping = 20.0,
        .full_count = 1,
        .sliding_count = 1,
    };
    cfg.is_full[0] = false;
    cfg.is_full[1] = true;
    cfg.layer_kv_idx[0] = 0;
    cfg.layer_kv_idx[1] = 0;
    cfg.rope_theta[0] = 500000.0;
    cfg.rope_theta[1] = 0.0;

    // 8-node branching tree crossing ring_size=16 wrap at base_pos=12 (cache_pos 12..15, 0..3).
    const base_pos: u32 = 12;
    const prefix = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45 };
    const parents = [_]i32{ -1, 0, 0, 1, 2, 2, 4, 5 };
    const tree_toks = [_]u32{ 2, 14, 18, 26, 30, 34, 42, 46 };
    const win_path = [_]u32{ 0, 2, 5, 7 };
    const next_tok: u32 = 51;
    const tm = try tree.buildMeta(&parents, base_pos);

    for ([_]bool{ false, true }) |use_exl3| {
        if (use_exl3 and !dev.tensorUnits()) continue;
        var owned: std.ArrayList(mtl.Buffer) = .empty;
        defer {
            for (owned.items) |b| b.deinit();
            owned.deinit(a);
        }
        var prng = std.Random.DefaultPrng.init(if (use_exl3) 0x7E3E_E130 else 0x7E3E_BF16);
        const rng = prng.random();
        const mkBf = struct {
            fn go(al: std.mem.Allocator, d: mtl.Device, list: *std.ArrayList(mtl.Buffer), r: std.Random, cnt: usize, s: f32) !mg.store.Ref {
                const b = try d.buffer(cnt * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
                try list.append(al, b);
                fillBf16(r, b, cnt, s);
                return .{ .buf = b, .off = 0 };
            }
        }.go;

        const layers = try a.alloc(mg.weights.Layer, 2);
        defer a.free(layers);
        for (layers) |*lay| {
            lay.* = .{
                .input_norm = try mkBf(a, dev, &owned, rng, H, 0.2),
                .q_proj = if (use_exl3) .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, Q_DIM, 8, .mul1) } else .{ .bf16 = try mkBf(a, dev, &owned, rng, Q_DIM * H, 0.05) },
                .k_proj = if (use_exl3) .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, KV_DIM, 8, .mul1) } else .{ .bf16 = try mkBf(a, dev, &owned, rng, KV_DIM * H, 0.05) },
                .v_proj = if (use_exl3) .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, KV_DIM, 8, .mul1) } else .{ .bf16 = try mkBf(a, dev, &owned, rng, KV_DIM * H, 0.05) },
                .gate_proj = if (use_exl3) .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, Q_DIM, 8, .mul1) } else .{ .bf16 = try mkBf(a, dev, &owned, rng, Q_DIM * H, 0.05) },
                .o_proj = if (use_exl3) .{ .exl3 = try allocExl3(a, dev, &owned, rng, Q_DIM, H, 8, .mul1) } else .{ .bf16 = try mkBf(a, dev, &owned, rng, H * Q_DIM, 0.05) },
                .post_attn_norm = try mkBf(a, dev, &owned, rng, H, 0.2),
                .pre_ffn_norm = try mkBf(a, dev, &owned, rng, H, 0.2),
                .mlp_gate = if (use_exl3) .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, I, 8, .mul1) } else .{ .bf16 = try mkBf(a, dev, &owned, rng, I * H, 0.05) },
                .mlp_up = if (use_exl3) .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, I, 8, .mul1) } else .{ .bf16 = try mkBf(a, dev, &owned, rng, I * H, 0.05) },
                .mlp_down = if (use_exl3) .{ .exl3 = try allocExl3(a, dev, &owned, rng, I, H, 8, .mul1) } else .{ .bf16 = try mkBf(a, dev, &owned, rng, H * I, 0.05) },
                .post_ffn_norm = try mkBf(a, dev, &owned, rng, H, 0.2),
            };
        }
        var model = mg.weights.Model{
            .a = a,
            .c = cfg,
            .embed = try mkBf(a, dev, &owned, rng, V * H, 0.5),
            .final_norm = try mkBf(a, dev, &owned, rng, H, 1.0),
            .lm_head = if (use_exl3) .{ .exl3 = try allocExl3(a, dev, &owned, rng, H, V_PAD, 8, .mul1) } else .{ .bf16 = try mkBf(a, dev, &owned, rng, V * H, 0.05) },
            .layers = layers,
            .has_exl3 = use_exl3,
        };
        var ex_opt: ?mg.exl3.Gpu = null;
        defer if (ex_opt) |*ex| ex.deinit();
        if (use_exl3) {
            const mats = try model.collectExl3(a);
            defer a.free(mats);
            ex_opt = try mg.exl3.Gpu.initForModel(a, dev, q, mats);
        }
        const ex_ptr: ?*const mg.exl3.Gpu = if (ex_opt) |*ex| ex else null;
        const lstride = model.lmHeadStride();

        // 1. Run 12-token prefix + 1-shot 8-node branching tree verify.
        var st_tree = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 32, .ring_size = 16 });
        defer st_tree.deinit();
        var sc_tree = try mg.round.Scratch.initWithStride(dev, &cfg, 16, lstride);
        defer sc_tree.deinit();

        const runStep = struct {
            fn go(m: *const mg.weights.Model, kr: *const mg.kernels.Kernels, qu: mtl.Queue, ex: ?*const mg.exl3.Gpu, st: *mg.state.State, sc: *mg.round.Scratch, segs: []const mg.round.Segment, ids: []const u32, lrows: u32) !void {
                try sc.load(st, segs, ids);
                const cb = qu.commandBuffer();
                const e = cb.compute(.concurrent);
                mg.forward.encode(m, kr, st, sc, e, .{ .logits_rows = lrows, .exl3_gpu = ex });
                e.end();
                cb.commit();
                cb.wait();
                try std.testing.expect(cb.failure() == null);
            }
        }.go;

        try runStep(&model, &k, q, ex_ptr, &st_tree, &sc_tree, &.{.{ .slot = 0, .rows = base_pos }}, &prefix, 0);
        st_tree.advance(0, base_pos);

        try sc_tree.loadTree(&st_tree, 0, &tree_toks, &tm);
        {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            mg.forward.encode(&model, &k, &st_tree, &sc_tree, e, .{ .logits_rows = tree_toks.len, .exl3_gpu = ex_ptr });
            e.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);
        }
        const tree_logits = try a.dupe(f32, sc_tree.logits.slice(f32, tree_toks.len * lstride));
        defer a.free(tree_logits);

        // 2. Compare EVERY tree node r=0..7 against serial 1-token decode along its root-to-r path (0-ULP!).
        for (0..tree_toks.len) |r| {
            var path_buf: [8]u32 = undefined;
            var plen: usize = 0;
            var cur: i32 = @intCast(r);
            while (cur >= 0) : (cur = parents[@intCast(cur)]) {
                path_buf[plen] = @intCast(cur);
                plen += 1;
            }
            var st_ref = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 32, .ring_size = 16 });
            defer st_ref.deinit();
            var sc_ref = try mg.round.Scratch.initWithStride(dev, &cfg, 16, lstride);
            defer sc_ref.deinit();
            try runStep(&model, &k, q, ex_ptr, &st_ref, &sc_ref, &.{.{ .slot = 0, .rows = base_pos }}, &prefix, 0);
            st_ref.advance(0, base_pos);
            var step_i: usize = plen;
            while (step_i > 0) {
                step_i -= 1;
                const tok = tree_toks[path_buf[step_i]];
                try runStep(&model, &k, q, ex_ptr, &st_ref, &sc_ref, &.{.{ .slot = 0, .rows = 1 }}, &.{tok}, 1);
                st_ref.advance(0, 1);
            }
            const ref_row = sc_ref.logits.slice(f32, lstride)[0..V];
            const got_row = tree_logits[r * lstride ..][0..V];
            for (ref_row, got_row) |want, got| {
                // BF16 NAX ks4 and EXL3 NAX are 0-ULP invariant across rows 1..16 vs row 1.
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }

        // 3. Compact non-linear winning path [0, 2, 5, 7] across ring wrap, run next_tok, verify 0-ULP vs serial!
        var p16: [16]u32 = @splat(0);
        @memcpy(p16[0..win_path.len], &win_path);
        {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            k.treeCompactKv(e, .{ .buf = st_tree.full_k[0] }, .{ .buf = st_tree.full_v[0] }, .{
                .slot = 0,
                .kv_stride_slot = 32,
                .ring_mask = 0,
                .n_kv = NKV,
                .head_dim = HD,
                .base_pos = base_pos,
                .path_len = win_path.len,
                .path = p16,
            });
            k.treeCompactKv(e, .{ .buf = st_tree.slide_k[0] }, .{ .buf = st_tree.slide_v[0] }, .{
                .slot = 0,
                .kv_stride_slot = 16,
                .ring_mask = 15,
                .n_kv = NKV,
                .head_dim = HD,
                .base_pos = base_pos,
                .path_len = win_path.len,
                .path = p16,
            });
            e.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);
        }
        st_tree.advance(0, win_path.len);
        try runStep(&model, &k, q, ex_ptr, &st_tree, &sc_tree, &.{.{ .slot = 0, .rows = 1 }}, &.{next_tok}, 1);
        const got_after = sc_tree.logits.slice(f32, lstride)[0..V];

        var st_ser = try mg.state.State.init(a, dev, cfg, .{ .slots = 1, .max_ctx = 32, .ring_size = 16 });
        defer st_ser.deinit();
        var sc_ser = try mg.round.Scratch.initWithStride(dev, &cfg, 16, lstride);
        defer sc_ser.deinit();
        try runStep(&model, &k, q, ex_ptr, &st_ser, &sc_ser, &.{.{ .slot = 0, .rows = base_pos }}, &prefix, 0);
        st_ser.advance(0, base_pos);
        for (win_path) |r| {
            try runStep(&model, &k, q, ex_ptr, &st_ser, &sc_ser, &.{.{ .slot = 0, .rows = 1 }}, &.{tree_toks[r]}, 1);
            st_ser.advance(0, 1);
        }
        try runStep(&model, &k, q, ex_ptr, &st_ser, &sc_ser, &.{.{ .slot = 0, .rows = 1 }}, &.{next_tok}, 1);
        const want_after = sc_ser.logits.slice(f32, lstride)[0..V];
        for (want_after, got_after) |want, got| {
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }
    }
}

test "dflash2_tree: best-first DDTree preserves full depth 15 on confident chains and widens flat roots" {
    const top: usize = 4;
    const slots: usize = 15;
    var cands: [slots * top]u32 = undefined;
    var probs: [slots * top * top]f32 = @splat(0.0);
    var chain: [slots]u32 = undefined;
    for (0..slots) |pos| {
        chain[pos] = @intCast(100 + pos * 10);
        for (0..top) |c| cands[pos * top + c] = @intCast(100 + pos * 10 + c);
        for (0..top) |p| {
            const base = (pos * top + p) * top;
            // Moderately confident T=1 softmax (0.65 vs 0.20): greedy sharpening (beta=2.5) must keep full depth 15.
            probs[base + 0] = 0.65;
            probs[base + 1] = 0.20;
            probs[base + 2] = 0.10;
            probs[base + 3] = 0.05;
        }
    }
    const cal: tree.Calib = .{};
    const deep = tree.buildAnchoredTree(&chain, &cands, &probs, &cal, slots, top, 15, 1000);
    try std.testing.expectEqual(@as(usize, 15), deep.len);
    var max_d: u8 = 0;
    for (0..deep.len) |i| {
        if (deep.depths[i] > max_d) max_d = deep.depths[i];
        try std.testing.expect(deep.parents[i] < @as(i32, @intCast(i)));
    }
    try std.testing.expect(max_d >= 12);

    // Genuine coin-flip at pos=0 (0.48 vs 0.45): both root children and their continuations must be drafted.
    probs[0] = 0.48;
    probs[1] = 0.45;
    probs[2] = 0.05;
    probs[3] = 0.02;
    const branched = tree.buildAnchoredTree(&chain, &cands, &probs, &cal, slots, top, 15, 1000);
    try std.testing.expectEqual(@as(usize, 15), branched.len);
    var root_children: usize = 0;
    var sib_has_child = false;
    var sib_idx: ?i32 = null;
    for (0..branched.len) |i| {
        if (branched.parents[i] == -1) {
            root_children += 1;
            if (branched.tokens[i] == 101) sib_idx = @intCast(i);
        } else if (sib_idx != null and branched.parents[i] == sib_idx.?) {
            sib_has_child = true;
        }
    }
    try std.testing.expect(root_children >= 2);
    try std.testing.expect(sib_has_child);

    // Flat/uncertain root distribution: leaf-purity discount must allocate wider shallow coverage at root.
    for (0..slots) |pos| {
        for (0..top) |p| {
            const base = (pos * top + p) * top;
            probs[base + 0] = 0.36;
            probs[base + 1] = 0.30;
            probs[base + 2] = 0.22;
            probs[base + 3] = 0.12;
        }
    }
    const flat = tree.buildAnchoredTree(&chain, &cands, &probs, &cal, slots, top, 15, 1000);
    try std.testing.expectEqual(@as(usize, 15), flat.len);
    var flat_root: usize = 0;
    for (0..flat.len) |i| if (flat.parents[i] == -1) {
        flat_root += 1;
    };
    try std.testing.expect(flat_root >= 3);
}

test "dflash2_tree: buildAnchoredTree returns empty tree cleanly on degenerate all-zero or non-finite edge_probs" {
    const top: usize = 4;
    const slots: usize = 8;
    var cands: [slots * top]u32 = undefined;
    var chain: [slots]u32 = undefined;
    for (0..slots) |pos| {
        chain[pos] = @intCast(10 + pos);
        for (0..top) |c| cands[pos * top + c] = @intCast(10 + pos + c);
    }
    const cal: tree.Calib = .{};
    const zero_probs: [slots * top * top]f32 = @splat(0.0);
    const empty_zero = tree.buildAnchoredTree(&chain, &cands, &zero_probs, &cal, slots, top, 8, 1000);
    try std.testing.expectEqual(@as(usize, 0), empty_zero.len);
    try std.testing.expectEqual(@as(usize, 0), empty_zero.spine_len);

    const nan_probs: [slots * top * top]f32 = @splat(std.math.nan(f32));
    const empty_nan = tree.buildAnchoredTree(&chain, &cands, &nan_probs, &cal, slots, top, 8, 1000);
    try std.testing.expectEqual(@as(usize, 0), empty_nan.len);
    try std.testing.expectEqual(@as(usize, 0), empty_nan.spine_len);
}

test "dflash2_tree: tree vs linear Metal RoPE kernels are 0-ULP bitwise identical across thetas and positions" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();
    const df_lin = try mtl.Pipeline.init(dev, lib, "mg_df_qk_norm_rope_kv", false);
    defer df_lin.deinit();
    const df_tree = try mtl.Pipeline.init(dev, lib, "mg_tree_df_qk_norm_rope_kv", false);
    defer df_tree.deinit();

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const hd: u32 = 128;
    const ring_size: u32 = 32;
    const positions = [_]u32{ 0, 1, 13, 127, 1026, 4099, 8197, 16391 };
    const thetas = [_]f32{ 10000.0, 500000.0, 1_000_000.0 };
    const head_cfgs = [_][2]u32{ .{ 4, 1 }, .{ 8, 2 } };
    const DfArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, head_dim: u32, ring_size: u32, ring_mask: u32, slot: u32, pos0: u32, mode: u32, eps: f32, theta: f32 };
    const Tm = extern struct { slot: u32, rope_pos: u32, cache_pos: u32, anc_mask: u32 };

    var prng = std.Random.DefaultPrng.init(0xB17E_509E);
    const rng = prng.random();
    for (head_cfgs) |hc| {
        const nh = hc[0];
        const nkv = hc[1];
        const rows: u32 = @intCast(positions.len);
        const q_n: usize = @as(usize, rows) * nh * hd;
        const kv_n: usize = @as(usize, rows) * nkv * hd;
        const c_n: usize = @as(usize, ring_size) * nkv * hd;

        const q_src = try dev.buffer(q_n * 2, opts);
        defer q_src.deinit();
        const q_lin = try dev.buffer(q_n * 2, opts);
        defer q_lin.deinit();
        const q_tr = try dev.buffer(q_n * 2, opts);
        defer q_tr.deinit();
        const k_in = try dev.buffer(kv_n * 2, opts);
        defer k_in.deinit();
        const v_in = try dev.buffer(kv_n * 2, opts);
        defer v_in.deinit();
        const kw = try dev.buffer(hd * 2, opts);
        defer kw.deinit();
        const kc_lin = try dev.buffer(c_n * 2, opts);
        defer kc_lin.deinit();
        const vc_lin = try dev.buffer(c_n * 2, opts);
        defer vc_lin.deinit();
        const kc_tr = try dev.buffer(c_n * 2, opts);
        defer kc_tr.deinit();
        const vc_tr = try dev.buffer(c_n * 2, opts);
        defer vc_tr.deinit();
        const mrows = try dev.buffer(rows * @sizeOf(mg.kernels.RowMeta), opts);
        defer mrows.deinit();
        const trows = try dev.buffer(rows * @sizeOf(Tm), opts);
        defer trows.deinit();

        fillBf16(rng, q_src, q_n, 0.5);
        fillBf16(rng, k_in, kv_n, 0.5);
        fillBf16(rng, v_in, kv_n, 0.5);
        fillBf16(rng, kw, hd, 0.5);
        for (positions, 0..) |pos, r| {
            mrows.slice(mg.kernels.RowMeta, rows)[r] = .{ .slot = 0, .pos = pos };
            trows.slice(Tm, rows)[r] = .{ .slot = 0, .rope_pos = pos, .cache_pos = pos, .anc_mask = (@as(u32, 1) << @intCast(r)) };
        }

        for (thetas) |theta| {
            @memcpy(q_lin.contents()[0 .. q_n * 2], q_src.contents()[0 .. q_n * 2]);
            @memcpy(q_tr.contents()[0 .. q_n * 2], q_src.contents()[0 .. q_n * 2]);
            @memset(kc_lin.contents()[0 .. c_n * 2], 0);
            @memset(vc_lin.contents()[0 .. c_n * 2], 0);
            @memset(kc_tr.contents()[0 .. c_n * 2], 0);
            @memset(vc_tr.contents()[0 .. c_n * 2], 0);
            const args = mg.kernels.QkRopeArgs{ .rows = rows, .n_heads = nh, .n_kv = nkv, .head_dim = hd, .kv_stride_slot = ring_size, .ring_mask = ring_size - 1, .eps = 1e-6, .qk_scale = 3.87, .theta = theta };
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            k.qkNormRopeKv(e, .{ .buf = q_lin }, .{ .buf = k_in }, .{ .buf = v_in }, .{ .buf = kc_lin }, .{ .buf = vc_lin }, .{ .buf = mrows }, args);
            k.treeQkNormRopeKv(e, .{ .buf = q_tr }, .{ .buf = k_in }, .{ .buf = v_in }, .{ .buf = kc_tr }, .{ .buf = vc_tr }, .{ .buf = trows }, args);
            e.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);
            try std.testing.expectEqualSlices(u8, q_lin.contents()[0 .. q_n * 2], q_tr.contents()[0 .. q_n * 2]);
            try std.testing.expectEqualSlices(u8, kc_lin.contents()[0 .. c_n * 2], kc_tr.contents()[0 .. c_n * 2]);
            try std.testing.expectEqualSlices(u8, vc_lin.contents()[0 .. c_n * 2], vc_tr.contents()[0 .. c_n * 2]);

            @memset(kc_lin.contents()[0 .. c_n * 2], 0);
            @memset(vc_lin.contents()[0 .. c_n * 2], 0);
            @memset(kc_tr.contents()[0 .. c_n * 2], 0);
            @memset(vc_tr.contents()[0 .. c_n * 2], 0);
            const df_args = DfArgs{ .rows = rows, .n_heads = nh, .n_kv = nkv, .head_dim = hd, .ring_size = ring_size, .ring_mask = ring_size - 1, .slot = 0, .pos0 = 0, .mode = 0, .eps = 1e-6, .theta = theta };
            const cb2 = q.commandBuffer();
            const e2 = cb2.compute(.serial);
            e2.setPipeline(df_lin);
            e2.setBuffer(q_lin, 0, 0);
            e2.setBuffer(k_in, 0, 1);
            e2.setBuffer(v_in, 0, 2);
            e2.setBuffer(kw, 0, 3);
            e2.setBuffer(kw, 0, 4);
            e2.setBuffer(kc_lin, 0, 5);
            e2.setBuffer(vc_lin, 0, 6);
            e2.setBuffer(mrows, 0, 7);
            e2.setValue(df_args, 8);
            e2.dispatchGroups(mtl.Size.of(nkv, rows, 1), mtl.Size.of(64, 1, 1));
            e2.setPipeline(df_tree);
            e2.setBuffer(k_in, 0, 0);
            e2.setBuffer(v_in, 0, 1);
            e2.setBuffer(kw, 0, 2);
            e2.setBuffer(kc_tr, 0, 3);
            e2.setBuffer(vc_tr, 0, 4);
            e2.setBuffer(trows, 0, 5);
            e2.setValue(df_args, 6);
            e2.dispatchGroups(mtl.Size.of(nkv, rows, 1), mtl.Size.of(64, 1, 1));
            e2.end();
            cb2.commit();
            cb2.wait();
            try std.testing.expect(cb2.failure() == null);
            try std.testing.expectEqualSlices(u8, kc_lin.contents()[0 .. c_n * 2], kc_tr.contents()[0 .. c_n * 2]);
            try std.testing.expectEqualSlices(u8, vc_lin.contents()[0 .. c_n * 2], vc_tr.contents()[0 .. c_n * 2]);
        }
    }
}
