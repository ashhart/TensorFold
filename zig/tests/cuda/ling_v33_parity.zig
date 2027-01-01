//! `ling-v33-parity`: live CUDA parity for Ling-3.3 vision M-RoPE, CSA split-chunk, DSpark kernels, and grammar.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const ling = @import("ling_cuda");
const check = @import("check.zig");

const proj = ling.weights.proj;

fn bfToF64(u: u16) f64 {
    return @floatCast(@as(f32, @bitCast(@as(u32, u) << 16)));
}

fn f32ToBf(v: f32) u16 {
    return proj.toBf16(v);
}

fn makeBfProj(store: *proj.Store, pack: *const cuda.modelopt.Packer, s: cuda.Stream, rng: std.Random, n: usize, k: usize, scale: f32) !ling.weights.Proj {
    const host = try store.gpa.alloc(u16, n * k);
    defer store.gpa.free(host);
    for (host) |*x| x.* = f32ToBf((rng.float(f32) * 2.0 - 1.0) * scale);
    var src = try cuda.DeviceBuffer.fromHost(store.d, std.mem.sliceAsBytes(host));
    defer src.free();
    const out = try store.alloc(cuda.modelopt.padded(n) * k * 2, "v33_bf16");
    try pack.bf16Lane(s, src.ptr, out, n, k);
    try s.synchronize();
    return .{ .bf16 = cuda.modelopt.bf16Weight(out, n, k) };
}

/// Vision M-RoPE, splice_rows, and CSA M-RoPE split-chunk parity across frame_end=7 (direct + block_mla.block).
fn checkVisionAndCsaSplit(gpu: check.Gpu, m: *const ling.graph.Modules, s: cuda.Stream, pack: *const cuda.modelopt.Packer) !void {
    const gpa = gpu.gpa;
    var store: proj.Store = .{ .gpa = gpa, .d = gpu.d };
    defer store.deinit();
    const o: ling.graph.Ops = .{ .m = m, .s = s, .prompt = true, .part = 0 };

    // Centered 2x3 image at pos 1 -> frame_end=7, delta=-5, block 1 anchor 4 has H pos 2.
    const img = lanes.stream.Image{ .pixels = &.{}, .gh = 4, .gw = 6, .tokens = 6, .at = 1 };
    var pos3: [7 * 3]i32 = undefined;
    var delta: i32 = 0;
    ling.vision.Images.buildPos3(&.{img}, 2, true, &pos3, &delta);
    try check.expect(delta == -5 and pos3[4 * 3 + 1] == 2, "centered 2x3 image at pos 1 metadata", .{});
    const d_pos3 = try store.keep(std.mem.sliceAsBytes(&pos3), "pos3");

    // 1. tf_ling_mrope vs FP64 across rows 0..10 (straddling frame_end=7).
    const freqs = ling.ops.ropeFreqs(10000.0);
    const d_freq = try store.keep(std.mem.sliceAsBytes(&freqs), "freq");
    var rng = std.Random.DefaultPrng.init(0x3301);
    const rows_m: usize = 10;
    const heads_m: usize = 2;
    const hw_n: u32 = 20;
    const hx = try gpa.alloc(u16, rows_m * heads_m * 64);
    defer gpa.free(hx);
    for (hx) |*v| v.* = f32ToBf(rng.random().float(f32) * 2.0 - 1.0);
    const dx = try store.keep(std.mem.sliceAsBytes(hx), "mx");
    const dout = try store.alloc(hx.len * 2, "mout");
    const out_idx = store.buffers.items.len - 1;
    const p0_zero = [_]i32{0};
    const d_p0 = try store.keep(std.mem.sliceAsBytes(&p0_zero), "p0");
    try o.mrope(.{ .x = dx, .x_row = heads_m * 64, .x_head = 64, .out = dout, .o_row = heads_m * 64, .o_head = 64 }, rows_m, heads_m, d_p0, d_pos3, 7, delta, hw_n, d_freq);
    try s.synchronize();
    const got_m = try gpa.alloc(u16, hx.len);
    defer gpa.free(got_m);
    try store.buffers.items[out_idx].download(0, std.mem.sliceAsBytes(got_m));
    var worst_m: f64 = 0;
    for (0..rows_m) |r| for (0..heads_m) |h| for (0..32) |pi| {
        const axis: usize = if (pi < hw_n) (if ((pi & 1) == 0) 1 else 2) else 0;
        const rp: i64 = if (r < 7) pos3[r * 3 + axis] else @as(i64, @intCast(r)) + delta;
        const ang = @as(f64, freqs[pi]) * @as(f64, @floatFromInt(rp));
        const x0 = bfToF64(hx[(r * heads_m + h) * 64 + 2 * pi]);
        const x1 = bfToF64(hx[(r * heads_m + h) * 64 + 2 * pi + 1]);
        const w0 = x0 * @cos(ang) - x1 * @sin(ang);
        const w1 = x1 * @cos(ang) + x0 * @sin(ang);
        worst_m = @max(worst_m, @abs(bfToF64(got_m[(r * heads_m + h) * 64 + 2 * pi]) - w0));
        worst_m = @max(worst_m, @abs(bfToF64(got_m[(r * heads_m + h) * 64 + 2 * pi + 1]) - w1));
    };
    try check.expect(worst_m < 0.02, "tf_ling_mrope max abs err {e:.3} vs f64", .{worst_m});

    // 2. tf_ling_splice_rows bit-exact check (rows 1..7 spliced, rows 0 and 7 preserved).
    const hidden_s: usize = 64;
    const h_emb = try gpa.alloc(u16, 8 * hidden_s);
    defer gpa.free(h_emb);
    const h_vis = try gpa.alloc(u16, 6 * hidden_s);
    defer gpa.free(h_vis);
    for (h_emb, 0..) |*v, i| v.* = @intCast(0x3f80 + (i & 31));
    for (h_vis, 0..) |*v, i| v.* = @intCast(0x4100 + (i & 63));
    const h_map = [_]i32{ -1, 0, 1, 2, 3, 4, 5, -1 };
    const d_emb = try store.keep(std.mem.sliceAsBytes(h_emb), "semb");
    const emb_idx = store.buffers.items.len - 1;
    const d_vis = try store.keep(std.mem.sliceAsBytes(h_vis), "svis");
    const d_map = try store.keep(std.mem.sliceAsBytes(&h_map), "smap");
    try o.spliceRows(d_vis, d_emb, d_map, 8, hidden_s);
    try s.synchronize();
    const got_s = try gpa.alloc(u16, h_emb.len);
    defer gpa.free(got_s);
    try store.buffers.items[emb_idx].download(0, std.mem.sliceAsBytes(got_s));
    for (0..8) |r| {
        const want_row = if (h_map[r] >= 0) h_vis[@as(usize, @intCast(h_map[r])) * hidden_s ..][0..hidden_s] else h_emb[r * hidden_s ..][0..hidden_s];
        try check.expect(std.mem.eql(u16, got_s[r * hidden_s ..][0..hidden_s], want_row), "tf_ling_splice_rows row {d} exact", .{r});
    }

    // 3. Direct CSA update_keys check on exact (1.0, 0.0) pair -> bf16 0xbed5 0x3f69 vs planted 0x3f0a 0xbf57.
    var h_wk: [8 * 128]u16 = @splat(0);
    for (0..8) |r| h_wk[r * 128 + 0] = 0x3f80; // (1.0, 0.0) so rstd*sqrt(128) cancels with kn_w=1/sqrt(128)
    var h_knw: [128]f32 = @splat(1.0 / @sqrt(128.0));
    var h_knb: [128]f32 = @splat(0.0);
    var h_ape: [4 * 128]f32 = @splat(0.0);
    const d_wk = try store.keep(std.mem.sliceAsBytes(&h_wk), "cwk");
    const d_knw = try store.keep(std.mem.sliceAsBytes(&h_knw), "cknw");
    const d_knb = try store.keep(std.mem.sliceAsBytes(&h_knb), "cknb");
    const d_ape = try store.keep(std.mem.sliceAsBytes(&h_ape), "cape");
    const p7_arr = [_]i32{7};
    const d_p7 = try store.keep(std.mem.sliceAsBytes(&p7_arr), "p7");
    const runDirect = struct {
        fn go(op: ling.graph.Ops, st_p: *proj.Store, wk_p: u64, ape_p: u64, kw_p: u64, kb_p: u64, fr_p: u64, p0_p: u64, p7_p: u64, pos3_p: u64, split: bool, drop_pos3_on_tail: bool) ![2 * 128]u16 {
            const rk = try st_p.alloc(32 * 128 * 2, "rk");
            const rg = try st_p.alloc(32 * 128 * 2, "rg");
            const kc = try st_p.alloc(2 * 128 * 2, "kc");
            const kc_idx = st_p.buffers.items.len - 1;
            try st_p.buffers.items[kc_idx].fill8(0, op.s.handle);
            if (!split) {
                try op.csaUpdateKeys(wk_p, 0, ape_p, kw_p, kb_p, fr_p, p0_p, rk, rg, kc, 8, 2, 4, 0, false, false, 0.0, pos3_p, 7, -5, 20);
            } else {
                try op.csaUpdateKeys(wk_p, 0, ape_p, kw_p, kb_p, fr_p, p0_p, rk, rg, kc, 7, 2, 4, 0, false, false, 0.0, pos3_p, 7, -5, 20);
                try op.csaUpdateKeys(wk_p + 7 * 128 * 2, 0, ape_p, kw_p, kb_p, fr_p, p7_p, rk, rg, kc, 1, 2, 4, 0, false, false, 0.0, if (drop_pos3_on_tail) 0 else pos3_p, 7, -5, 20);
            }
            try op.s.synchronize();
            var out_kc: [2 * 128]u16 = undefined;
            try st_p.buffers.items[kc_idx].download(0, std.mem.sliceAsBytes(&out_kc));
            return out_kc;
        }
    }.go;
    const kc_whole = try runDirect(o, &store, d_wk, d_ape, d_knw, d_knb, d_freq, d_p0, d_p7, d_pos3, false, false);
    const kc_split = try runDirect(o, &store, d_wk, d_ape, d_knw, d_knb, d_freq, d_p0, d_p7, d_pos3, true, false);
    const kc_bug = try runDirect(o, &store, d_wk, d_ape, d_knw, d_knb, d_freq, d_p0, d_p7, d_pos3, true, true);
    try check.expect(std.mem.eql(u16, &kc_whole, &kc_split), "direct CSA update_keys chunk 0 vs split at 7 bit-exact", .{});
    try check.expect(kc_split[128] == 0xbed5 and kc_split[129] == 0x3f69, "CSA blk 1 H-pos=2 gives 0xbed5 0x3f69 (got 0x{x:0>4} 0x{x:0>4})", .{ kc_split[128], kc_split[129] });
    try check.expect(kc_bug[128] == 0x3f0a and kc_bug[129] == 0xbf57, "negative control dropping pos3 gives 0x3f0a 0xbf57 (got 0x{x:0>4} 0x{x:0>4})", .{ kc_bug[128], kc_bug[129] });

    // 4. Production block_mla.block split-chunk parity (chunk [0..8) vs [0..7) + [7..8) at frame_end=7).
    var cfg = std.mem.zeroes(ling.config.Config);
    cfg.hidden = 512;
    cfg.mla_heads = 4;
    cfg.kda_heads = 2;
    cfg.q_lora = 512;
    cfg.kv_lora = 512;
    cfg.nope = 128;
    cfg.v_dim = 128;
    cfg.rope_dim = 64;
    cfg.rope_theta = 10000.0;
    cfg.rope_style = .gptj;
    cfg.eps = 1e-6;
    cfg.experts = 4;
    cfg.topk = 2;
    cfg.dense_inter = 256;
    cfg.shared_inter = 128;
    cfg.moe_inter = 128;
    cfg.vocab = 256;
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 128;
    cfg.index_compress_ratio = 4;
    cfg.index_topk = 16;
    cfg.index_k_norm_eps = 1e-6;
    cfg.index_k_norm_layernorm = true;
    cfg.index_weighted_pooling = true;
    cfg.mrope_section = .{ 12, 10, 10 };

    const D: usize = 512;
    const H: usize = 4;
    const qk: usize = 192;
    const b_one = try gpa.alloc(u16, D);
    defer gpa.free(b_one);
    @memset(b_one, 0x3f80);
    const d_norm = try store.keep(std.mem.sliceAsBytes(b_one), "norm");
    const wk_abs = try gpa.alloc(u16, H * 128 * 512);
    defer gpa.free(wk_abs);
    const wv_abs = try gpa.alloc(u16, H * 128 * 512);
    defer gpa.free(wv_abs);
    for (wk_abs) |*v| v.* = f32ToBf((rng.random().float(f32) * 2 - 1) * 0.04);
    for (wv_abs) |*v| v.* = f32ToBf((rng.random().float(f32) * 2 - 1) * 0.04);
    const d_wk_abs = try store.keep(std.mem.sliceAsBytes(wk_abs), "wk_abs");
    const d_wv_abs = try store.keep(std.mem.sliceAsBytes(wv_abs), "wv_abs");
    const idx_w: ling.weights.Indexer = .{
        .wq_b = try makeBfProj(&store, pack, s, rng.random(), 4 * 128, D, 0.04),
        .wk = try makeBfProj(&store, pack, s, rng.random(), 128, D, 0.04),
        .weights_proj = try makeBfProj(&store, pack, s, rng.random(), 4, D, 0.04),
        .k_norm_w = d_knw,
        .k_norm_b = d_knb,
        .wk_gate = try makeBfProj(&store, pack, s, rng.random(), 128, D, 0.04),
        .wk_gate_ape = d_ape,
    };
    const mla_w: ling.weights.Mla = .{
        .q_a = try makeBfProj(&store, pack, s, rng.random(), D, D, 0.04),
        .q_a_norm = d_norm,
        .q_b = try makeBfProj(&store, pack, s, rng.random(), H * qk, D, 0.04),
        .kv_a = try makeBfProj(&store, pack, s, rng.random(), 576, D, 0.04),
        .kv_a_norm = d_norm,
        .wk = d_wk_abs,
        .wv = d_wv_abs,
        .gate = try makeBfProj(&store, pack, s, rng.random(), H, D, 0.04),
        .o = try makeBfProj(&store, pack, s, rng.random(), D, H * 128, 0.04),
        .indexer = idx_w,
    };
    var layers = [_]ling.weights.Layer{.{ .index = 0, .attn_norm = d_norm, .mlp_norm = d_norm, .mixer = .{ .mla = mla_w }, .ffn = .{ .dense = .{ .gate = mla_w.o, .up = mla_w.o, .down = mla_w.o } } }};
    var w: ling.weights.Weights = .{ .config = cfg, .store = .{ .gpa = gpa, .d = gpu.d }, .layers = &layers };
    var g = try ling.graph.Graph.init(gpa, gpu.d, m, s, &w);
    defer g.deinit();
    var buf = try ling.state.Buffers.init(gpu.d, m, &w, 8, false, 32, null);
    defer buf.deinit();
    var st_a = try ling.state.State.init(gpa, gpu.d, &g, 32);
    defer st_a.deinit();
    var st_b = try ling.state.State.init(gpa, gpu.d, &g, 32);
    defer st_b.deinit();
    try st_a.reset(s);
    try st_b.reset(s);
    for ([_]*ling.state.State{ &st_a, &st_b }) |st| {
        st.mrope_pos3 = d_pos3;
        st.mrope_frame_end = 7;
        st.mrope_delta = delta;
    }
    const h_in = try gpa.alloc(u16, 8 * D);
    defer gpa.free(h_in);
    for (h_in) |*v| v.* = f32ToBf((rng.random().float(f32) * 2 - 1) * 0.5);

    const ob: ling.graph.Ops = .{ .m = m, .s = s, .prompt = false, .part = buf.part };
    // Run A: single chunk [0..8).
    try gpu.d.check(gpu.d.api.cuMemcpyHtoDAsync_v2(buf.normed, h_in.ptr, h_in.len * 2, s.handle), "cuMemcpyHtoDAsync");
    try ling.block_mla.block(ob, &buf, mla_w, g.absorb[0], &g, 0, &.{.{ .st = &st_a, .row0 = 0, .rows = 8 }}, 8);
    try s.synchronize();
    const y_a = try gpa.alloc(u16, 8 * D);
    defer gpa.free(y_a);
    try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(y_a.ptr, buf.y, y_a.len * 2), "cuMemcpyDtoH");

    // Run B: chunk [0..7), then chunk [7..8) starting right at frame_end=7.
    try gpu.d.check(gpu.d.api.cuMemcpyHtoDAsync_v2(buf.normed, h_in.ptr, 7 * D * 2, s.handle), "cuMemcpyHtoDAsync");
    try ling.block_mla.block(ob, &buf, mla_w, g.absorb[0], &g, 0, &.{.{ .st = &st_b, .row0 = 0, .rows = 7 }}, 7);
    try st_b.setPos(s, 7);
    try gpu.d.check(gpu.d.api.cuMemcpyHtoDAsync_v2(buf.normed, h_in[7 * D ..].ptr, D * 2, s.handle), "cuMemcpyHtoDAsync");
    try ling.block_mla.block(ob, &buf, mla_w, g.absorb[0], &g, 0, &.{.{ .st = &st_b, .row0 = 0, .rows = 1 }}, 1);
    try s.synchronize();
    const y_b = try gpa.alloc(u16, D);
    defer gpa.free(y_b);
    try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(y_b.ptr, buf.y, y_b.len * 2), "cuMemcpyDtoH");

    var kca: [2 * 128]u16 = undefined;
    var kcb: [2 * 128]u16 = undefined;
    try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(&kca, st_a.idxCacheAt(0), kca.len * 2), "cuMemcpyDtoH");
    try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(&kcb, st_b.idxCacheAt(0), kcb.len * 2), "cuMemcpyDtoH");
    try check.expect(std.mem.eql(u16, &kca, &kcb), "block_mla.block CSA idx_k_cache bit-exact across split at frame_end=7", .{});
    try check.expect(std.mem.eql(u16, y_a[7 * D ..][0..D], y_b), "block_mla.block output row 7 bit-exact across split at frame_end=7", .{});
    std.debug.print("RESULT ling-v33-parity vision+csa_split: mrope_err={e:.3} splice=exact direct_blk1=0x{x:0>4},0x{x:0>4} neg_ctl=0x{x:0>4},0x{x:0>4} block_mla_split=bit_exact\n", .{ worst_m, kc_split[128], kc_split[129], kc_bug[128], kc_bug[129] });
}

/// DSpark CUDA kernels vs FP64: ring wraparound, bidirectional MLA attn+merge, Markov tie-break, confidence.
fn checkDsparkKernels(gpu: check.Gpu, m: *const ling.graph.Modules, s: cuda.Stream) !void {
    const gpa = gpu.gpa;
    var store: proj.Store = .{ .gpa = gpa, .d = gpu.d };
    defer store.deinit();
    var rng = std.Random.DefaultPrng.init(0x3302);

    // 1. kv_ring_write with wraparound + bidirectional mla_attn + mla_merge vs FP64.
    const ring_cap: usize = 16;
    const pos0: usize = 14;
    const write_rows: usize = 5;
    const h_lat = try gpa.alloc(u16, write_rows * 576);
    defer gpa.free(h_lat);
    for (h_lat) |*v| v.* = f32ToBf((rng.random().float(f32) * 2 - 1) * 0.6);
    const d_lat = try store.keep(std.mem.sliceAsBytes(h_lat), "dlat");
    const d_ring = try store.alloc(ring_cap * 576 * 2, "dring");
    const ring_idx = store.buffers.items.len - 1;
    try store.buffers.items[ring_idx].fill8(0, s.handle);
    const h_params = [_]i32{ @intCast(pos0), @intCast(pos0), @intCast(pos0 + write_rows), @intCast(pos0) };
    const d_params = try store.keep(std.mem.sliceAsBytes(&h_params), "dparams");
    {
        var a: cuda.Args = .{};
        inline for (.{ d_lat, d_ring }) |v| a.add(v);
        inline for (.{ write_rows, pos0, ring_cap }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(@as(u64, 0));
        try cuda.launch.launch(m.dspark_kv_write, .{ .grid = .{ .x = @intCast(write_rows) }, .block = .{ .x = 256 } }, s, &a);
    }
    try s.synchronize();
    const got_ring = try gpa.alloc(u16, ring_cap * 576);
    defer gpa.free(got_ring);
    try store.buffers.items[ring_idx].download(0, std.mem.sliceAsBytes(got_ring));
    for (0..write_rows) |r| {
        const slot = (pos0 + r) % ring_cap;
        try check.expect(std.mem.eql(u16, got_ring[slot * 576 ..][0..576], h_lat[r * 576 ..][0..576]), "dspark kv_ring_write wrap slot {d}", .{slot});
    }

    const B: usize = 3;
    const HR: usize = 4;
    const splits: usize = 8;
    const lo: usize = pos0;
    const hi: usize = pos0 + write_rows;
    const scale: f32 = @floatCast(1.0 / @sqrt(192.0));
    const h_qa = try gpa.alloc(u16, B * HR * 576);
    defer gpa.free(h_qa);
    for (h_qa) |*v| v.* = f32ToBf((rng.random().float(f32) * 2 - 1) * 0.5);
    const d_qa = try store.keep(std.mem.sliceAsBytes(h_qa), "dqa");
    const d_po = try store.alloc(B * HR * splits * 512 * 4, "dpo");
    const d_pm = try store.alloc(B * HR * splits * 4, "dpm");
    const d_pl = try store.alloc(B * HR * splits * 4, "dpl");
    const d_ol = try store.alloc(B * HR * 512 * 2, "dol");
    const ol_idx = store.buffers.items.len - 1;
    {
        var a: cuda.Args = .{};
        inline for (.{ d_qa, d_ring, d_po, d_pm, d_pl }) |v| a.add(v);
        inline for (.{ B, HR, lo, hi, ring_cap, splits }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(scale);
        a.add(@as(u64, 0));
        try cuda.launch.launch(m.dspark_mla_attn, .{ .grid = .{ .x = @intCast(HR), .y = @intCast(splits), .z = @intCast(B) }, .block = .{ .x = 256 } }, s, &a);
    }
    {
        var a: cuda.Args = .{};
        inline for (.{ d_po, d_pm, d_pl, d_ol }) |v| a.add(v);
        inline for (.{ B, HR, splits }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(m.dspark_mla_merge, .{ .grid = .{ .x = @intCast(HR), .y = @intCast(B) }, .block = .{ .x = 256 } }, s, &a);
    }
    try s.synchronize();
    const got_ol = try gpa.alloc(u16, B * HR * 512);
    defer gpa.free(got_ol);
    try store.buffers.items[ol_idx].download(0, std.mem.sliceAsBytes(got_ol));
    // Verify indirect (CUDA graph) params pointer matches direct path bit-for-bit.
    try store.buffers.items[ring_idx].fill8(0, s.handle);
    {
        var a: cuda.Args = .{};
        inline for (.{ d_lat, d_ring }) |v| a.add(v);
        inline for (.{ write_rows, @as(usize, 0), ring_cap }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(d_params);
        try cuda.launch.launch(m.dspark_kv_write, .{ .grid = .{ .x = @intCast(write_rows) }, .block = .{ .x = 256 } }, s, &a);
    }
    {
        var a: cuda.Args = .{};
        inline for (.{ d_qa, d_ring, d_po, d_pm, d_pl }) |v| a.add(v);
        inline for (.{ B, HR, @as(usize, 0), @as(usize, 0), ring_cap, splits }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(scale);
        a.add(d_params);
        try cuda.launch.launch(m.dspark_mla_attn, .{ .grid = .{ .x = @intCast(HR), .y = @intCast(splits), .z = @intCast(B) }, .block = .{ .x = 256 } }, s, &a);
    }
    {
        var a: cuda.Args = .{};
        inline for (.{ d_po, d_pm, d_pl, d_ol }) |v| a.add(v);
        inline for (.{ B, HR, splits }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(m.dspark_mla_merge, .{ .grid = .{ .x = @intCast(HR), .y = @intCast(B) }, .block = .{ .x = 256 } }, s, &a);
    }
    try s.synchronize();
    const got_ol_ind = try gpa.alloc(u16, B * HR * 512);
    defer gpa.free(got_ol_ind);
    try store.buffers.items[ol_idx].download(0, std.mem.sliceAsBytes(got_ol_ind));
    try check.expect(std.mem.eql(u16, got_ol, got_ol_ind), "dspark indirect params matches direct path bit-exact", .{});
    var worst_attn: f64 = 0;
    for (0..B) |r| for (0..HR) |h| {
        var sc: [write_rows]f64 = undefined;
        var mx: f64 = -std.math.inf(f64);
        for (0..write_rows) |ki| {
            const slot = (lo + ki) % ring_cap;
            var dot: f64 = 0;
            for (0..576) |d| dot += bfToF64(h_qa[(r * HR + h) * 576 + d]) * bfToF64(got_ring[slot * 576 + d]);
            sc[ki] = dot * scale;
            mx = @max(mx, sc[ki]);
        }
        var denom: f64 = 0;
        var wt: [write_rows]f64 = undefined;
        for (0..write_rows) |ki| {
            wt[ki] = @exp(sc[ki] - mx);
            denom += wt[ki];
        }
        for (0..512) |d| {
            var acc: f64 = 0;
            for (0..write_rows) |ki| acc += (wt[ki] / denom) * bfToF64(got_ring[((lo + ki) % ring_cap) * 576 + d]);
            worst_attn = @max(worst_attn, @abs(bfToF64(got_ol[(r * HR + h) * 512 + d]) - acc));
        }
    };
    try check.expect(worst_attn < 0.015, "dspark mla_attn+merge max abs err {e:.3} vs f64", .{worst_attn});

    // 2. markov_top1 + pick_merge (TP=1 & TP=2 merge, exact tie broken toward lowest global token id).
    const V: usize = 256;
    const VR: usize = 128;
    const h_lg = try gpa.alloc(u16, V);
    defer gpa.free(h_lg);
    const h_w1 = try gpa.alloc(u16, 4 * 256);
    defer gpa.free(h_w1);
    const h_w2 = try gpa.alloc(u16, V * 256);
    defer gpa.free(h_w2);
    @memset(h_lg, 0);
    @memset(h_w1, 0);
    @memset(h_w2, 0);
    h_w1[2 * 256 + 0] = 0x3f80; // prev=2 -> w1[2, 0] = 1.0
    h_lg[37] = f32ToBf(3.0);
    h_w2[37 * 256 + 0] = f32ToBf(2.0); // score 5.0 at id 37
    h_lg[190] = f32ToBf(3.0);
    h_w2[190 * 256 + 0] = f32ToBf(2.0); // exact tie 5.0 at id 190 -> must pick lowest id 37
    h_lg[100] = f32ToBf(4.5);
    const d_lg0 = try store.keep(std.mem.sliceAsBytes(h_lg[0..VR]), "lg0");
    const d_lg1 = try store.keep(std.mem.sliceAsBytes(h_lg[VR..V]), "lg1");
    const d_w1 = try store.keep(std.mem.sliceAsBytes(h_w1), "mw1");
    const d_w20 = try store.keep(std.mem.sliceAsBytes(h_w2[0 .. VR * 256]), "mw20");
    const d_w21 = try store.keep(std.mem.sliceAsBytes(h_w2[VR * 256 ..]), "mw21");
    var h_seq = [_]i32{ 2, -1 };
    const d_seq = try store.keep(std.mem.sliceAsBytes(&h_seq), "mseq");
    const seq_idx = store.buffers.items.len - 1;
    const d_bp = try store.alloc(4 * 16, "mbp");
    const d_pairs = try store.alloc(2 * 16, "mpairs");
    for (0..2) |rk| {
        var a: cuda.Args = .{};
        a.add(if (rk == 0) d_lg0 else d_lg1);
        a.add(d_w1);
        a.add(if (rk == 0) d_w20 else d_w21);
        a.add(d_seq);
        a.add(d_bp);
        inline for (.{ VR, rk * VR, @as(usize, 0) }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(m.dspark_markov_top1, .{ .grid = .{ .x = @intCast((VR + 63) / 64) }, .block = .{ .x = 256 } }, s, &a);
        var a1: cuda.Args = .{};
        a1.add(d_bp);
        a1.add(@as(c_int, @intCast((VR + 63) / 64)));
        a1.add(d_pairs + rk * 16);
        a1.add(@as(u64, 0));
        a1.add(@as(c_int, 0));
        try cuda.launch.launch(m.dspark_pick_merge, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &a1);
    }
    {
        var a2: cuda.Args = .{};
        a2.add(d_pairs);
        a2.add(@as(c_int, 2));
        a2.add(@as(u64, 0));
        a2.add(d_seq);
        a2.add(@as(c_int, 0));
        try cuda.launch.launch(m.dspark_pick_merge, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &a2);
    }
    try s.synchronize();
    try store.buffers.items[seq_idx].download(0, std.mem.sliceAsBytes(&h_seq));
    try check.expect(h_seq[1] == 37, "dspark markov tie-break picks lowest global id 37 (got {d})", .{h_seq[1]});

    // 3. dspark_conf (with_markov=1) vs FP64.
    const Hc: usize = 128;
    const h_xf = try gpa.alloc(u16, 2 * Hc);
    defer gpa.free(h_xf);
    const h_cw = try gpa.alloc(f32, Hc + 256);
    defer gpa.free(h_cw);
    for (h_xf) |*v| v.* = f32ToBf(rng.random().float(f32) * 2 - 1);
    for (h_cw) |*v| v.* = (rng.random().float(f32) * 2 - 1) * 0.2;
    const d_xf = try store.keep(std.mem.sliceAsBytes(h_xf), "cxf");
    const d_cw = try store.keep(std.mem.sliceAsBytes(h_cw), "ccw");
    const d_cf = try store.alloc(2 * 4, "ccf");
    const cf_idx = store.buffers.items.len - 1;
    const cb: f32 = 0.25;
    {
        var a: cuda.Args = .{};
        inline for (.{ d_xf, d_w1, d_seq, d_cw }) |v| a.add(v);
        a.add(cb);
        a.add(d_cf);
        inline for (.{ Hc, @as(usize, 256), @as(usize, 1), @as(usize, 1) }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(m.dspark_conf, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &a);
    }
    try s.synchronize();
    var got_cf: [2]f32 = undefined;
    try store.buffers.items[cf_idx].download(0, std.mem.sliceAsBytes(&got_cf));
    var acc_c: f64 = cb;
    for (0..Hc) |j| acc_c += bfToF64(h_xf[j]) * h_cw[j];
    for (0..256) |j| acc_c += bfToF64(h_w1[2 * 256 + j]) * h_cw[Hc + j];
    const want_cf: f64 = std.math.clamp(1.0 / (1.0 + @exp(-acc_c)), 0.001, 0.999);
    const cf_err = @abs(@as(f64, got_cf[0]) - want_cf);
    try check.expect(cf_err < 1e-4, "dspark_conf err {e:.3} vs f64", .{cf_err});
    std.debug.print("RESULT ling-v33-parity dspark: ring_wrap=exact attn_err={e:.3} markov_tie_id={d} conf_err={e:.3}\n", .{ worst_attn, h_seq[1], cf_err });
}

fn setMaskAllow(words: []u32, allowed: []const u32) void {
    @memset(words, 0);
    for (allowed) |tok| words[tok / 32] |= @as(u32, 1) << @intCast(tok % 32);
}

fn bestAllowed(logits_bf: []const u16, allowed: []const u32) u32 {
    var best_t = allowed[0];
    var best_v: f32 = @bitCast(@as(u32, logits_bf[best_t]) << 16);
    for (allowed[1..]) |tok| {
        const v: f32 = @bitCast(@as(u32, logits_bf[tok]) << 16);
        if (v > best_v or (v == best_v and tok < best_t)) {
            best_v = v;
            best_t = tok;
        }
    }
    return best_t;
}

/// Structured grammar CUDA path: redrawFirst (first_masked), verifyMasked, and verifyShared (greedy + sampled).
fn checkGrammarCuda(gpu: check.Gpu) !void {
    const gpa = gpu.gpa;
    const dir = "/tmp/tf_ling_v33_grammar_synth";
    const synth_args = [_][:0]const u8{ dir, "--format", "bf16", "--layers", "2" };
    try @import("ling_synth.zig").run(gpu, &synth_args);

    const e = try ling.engine.Engine.init(gpa, gpu.io, gpu.d, gpu.ctx, dir, .{ .capacity = 128, .prompt_rows = 64 });
    defer e.deinit();
    var ll: ling.lanes.Lanes = .{ .e = e };
    defer ll.deinit();
    const V: usize = e.c.vocab;
    const nwords = (V + 31) / 32;
    const prompt = [_]u32{ 5, 17, 42, 88, 123, 200, 311, 405 };

    // 1. first_masked / redrawFirst: forbid unmasked top token, allow 3 others -> exact highest allowed drawn.
    try e.bind(0);
    try e.begin(null);
    const first_unmasked = try e.prefill(&prompt, null, null, null);
    const h_pl = try gpa.alloc(u16, V);
    defer gpa.free(h_pl);
    try e.cur.prompt_logits.download(0, std.mem.sliceAsBytes(h_pl));
    const allow0 = [_]u32{ (first_unmasked + 7) % @as(u32, @intCast(V)), (first_unmasked + 31) % @as(u32, @intCast(V)), (first_unmasked + 99) % @as(u32, @intCast(V)) };
    const m0 = try gpa.alloc(u32, nwords);
    defer gpa.free(m0);
    setMaskAllow(m0, &allow0);
    const b0 = try ll.putBits(0, 1, m0);
    const first_masked = try e.redrawFirst(prompt.len, b0);
    const want0 = bestAllowed(h_pl, &allow0);
    try check.expect(first_masked == want0 and first_masked != first_unmasked, "redrawFirst drew {d} (want {d}, unmasked {d})", .{ first_masked, want0, first_unmasked });

    // 2. verifyMasked (3-row window, distinct mask per row) on slot 2 vs unmasked negative control on slot 0.
    const win = [_]u32{ first_masked, 12, 34 };
    var unmasked_out: [3]u32 = undefined;
    try e.verify(&win, &unmasked_out);
    const h_bd = try gpa.alloc(u16, 3 * V);
    defer gpa.free(h_bd);
    try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(h_bd.ptr, e.bd.logits, h_bd.len * 2), "cuMemcpyDtoH");

    const masks3 = try gpa.alloc(u32, 3 * nwords);
    defer gpa.free(masks3);
    var allow3: [3][3]u32 = undefined;
    for (0..3) |r| {
        for (0..3) |j| allow3[r][j] = (unmasked_out[r] + @as(u32, @intCast(11 + 29 * j + 7 * r))) % @as(u32, @intCast(V));
        setMaskAllow(masks3[r * nwords ..][0..nwords], &allow3[r]);
    }
    const b3 = try ll.putBits(0, 3, masks3);
    try e.bind(2);
    try e.begin(null);
    _ = try e.prefill(&prompt, null, null, null);
    var masked_out: [3]u32 = undefined;
    try e.verifyMasked(&win, b3, &masked_out);
    for (0..3) |r| {
        const want = bestAllowed(h_bd[r * V ..][0..V], &allow3[r]);
        try check.expect(masked_out[r] == want and masked_out[r] != unmasked_out[r], "verifyMasked row {d} drew {d} (want {d}, unmasked {d})", .{ r, masked_out[r], want, unmasked_out[r] });
    }

    // 3. Sampled verifyMasked respects grammar mask on every row.
    try e.bind(1);
    try e.begin(.{ .seed = 777, .temperature = 0.8, .top_p = 0.95, .min_p = 0, .top_k = 0 });
    _ = try e.prefill(&prompt, null, null, null);
    var samp_out: [3]u32 = undefined;
    try e.verifyMasked(&win, b3, &samp_out);
    for (0..3) |r| {
        const in_set = std.mem.indexOfScalar(u32, &allow3[r], samp_out[r]) != null;
        try check.expect(in_set, "sampled verifyMasked row {d} token {d} within allowed set", .{ r, samp_out[r] });
    }

    // 4. verifyShared with distinct per-stream grammar masks matches lone verifyMasked on fresh twin slots 3 & 4.
    try e.bind(3);
    try e.begin(null);
    _ = try e.prefill(&prompt, null, null, null);
    try e.bind(4);
    try e.begin(.{ .seed = 777, .temperature = 0.8, .top_p = 0.95, .min_p = 0, .top_k = 0 });
    _ = try e.prefill(&prompt, null, null, null);
    var sh0: [3]u32 = undefined;
    var sh1: [2]u32 = undefined;
    const allow_s1 = [_][2]u32{ .{ 15, 25 }, .{ 60, 70 } };
    const masks_s1 = try gpa.alloc(u32, 2 * nwords);
    defer gpa.free(masks_s1);
    for (0..2) |r| setMaskAllow(masks_s1[r * nwords ..][0..nwords], &allow_s1[r]);
    const bs0 = try ll.putBits(0, 3, masks3);
    const bs1 = try ll.putBits(3, 2, masks_s1);
    try e.verifyShared(&.{
        .{ .slot = 3, .ids = &win, .out = &sh0, .bits = bs0 },
        .{ .slot = 4, .ids = win[0..2], .out = &sh1, .bits = bs1 },
    });
    try check.expect(std.mem.eql(u32, &sh0, &masked_out), "verifyShared slot 3 masked tokens match lone verifyMasked", .{});
    for (0..2) |r| try check.expect(std.mem.indexOfScalar(u32, &allow_s1[r], sh1[r]) != null, "verifyShared slot 4 row {d} masked", .{r});
    std.debug.print("RESULT ling-v33-parity grammar: redrawFirst={d} (unmasked={d}) verifyMasked=3/3 sampled=3/3 verifyShared=2/2\n", .{ first_masked, first_unmasked });
}

pub fn run(gpu: check.Gpu) !void {
    var m = try ling.graph.Modules.load(gpu.d, gpu.ctx);
    defer m.deinit();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var pack = try cuda.modelopt.Packer.load(gpu.d);
    defer pack.unload();
    try checkVisionAndCsaSplit(gpu, &m, s, &pack);
    try checkDsparkKernels(gpu, &m, s);
    try checkGrammarCuda(gpu);
    try @import("ling_llada3_parity.zig").run(gpu, &m, s);
    check.pass("ling-v33-parity: vision M-RoPE, CSA split-chunk, DSpark kernels, CUDA grammar, and LLaDA3 kernels verified", .{});
}
