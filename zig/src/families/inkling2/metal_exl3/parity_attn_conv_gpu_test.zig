//! Metal GPU byte-equality tests and planted controls: OTF NAX attention (1b), 16-row MLP conv (1e), copy_u32.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const ap = @import("attention_plan.zig");
const attn_nax = @import("prefill_attn_nax.zig");
const pfc = @import("prefill_conv_fast.zig");
const u = @import("parity_gpu_util_test.zig");

const HEADS: u32 = 24;
const KV_HEADS: u32 = 8;
const D: usize = ap.head_dim;
const REL: usize = ap.d_rel;
const EXTENT: usize = ap.extent;

const AttnPrepPipes = struct {
    attn_lib: mtl.Library,
    prep: mtl.Pipeline,
    fuse_lib: mtl.Library,
    rel_v4r3: mtl.Pipeline,

    fn load(device: mtl.Device) !AttnPrepPipes {
        const attn_lib = try mtl.Library.fromSource(device, src.attention, mtl.CompileOptions.mlx());
        errdefer attn_lib.deinit();
        const prep = try mtl.Pipeline.init(device, attn_lib, "tf_ink2_prep", false);
        errdefer prep.deinit();
        const fuse_lib = try mtl.Library.fromSource(device, src.attention_prep_fuse, mtl.CompileOptions.mlx());
        errdefer fuse_lib.deinit();
        const rel_v4r3 = try mtl.Pipeline.init(device, fuse_lib, "tf_ink2_rel_table_from_raw_v4r3", false);
        return .{ .attn_lib = attn_lib, .prep = prep, .fuse_lib = fuse_lib, .rel_v4r3 = rel_v4r3 };
    }

    fn deinit(p: *AttnPrepPipes) void {
        p.rel_v4r3.deinit();
        p.fuse_lib.deinit();
        p.prep.deinit();
        p.attn_lib.deinit();
    }
};

const AttnKind = enum { sliding, global_direct, global_chunk };

fn runOtfAttnCase(
    device: mtl.Device,
    queue: mtl.Queue,
    prep_p: *const AttnPrepPipes,
    pn: *const attn_nax.Pipelines,
    kind: AttnKind,
    rows: u32,
    p0: u32,
    ring: u32,
    window: u32,
    chunk: u32,
    stride: u32,
    need: u32,
) !bool {
    const r: usize = rows;
    const is_global = window == 0;
    const prep_cfg = ap.Prep{ .qk_clip = 22.627417, .rel_clip = 8.0, .floor = 8192.0, .alpha = 0.1, .eps = 1e-6 };

    const q_raw = try u.fillBufBf16(device, r * HEADS * D, 0x1b01 + p0, 0.5);
    defer q_raw.deinit();
    const k_raw = try u.fillBufBf16(device, r * KV_HEADS * D, 0x1b02 + p0, 0.5);
    defer k_raw.deinit();
    const v_raw = try u.fillBufBf16(device, r * KV_HEADS * D, 0x1b03 + p0, 0.5);
    defer v_raw.deinit();
    const rel_raw = try u.fillBufBf16(device, r * HEADS * REL, 0x1b04 + p0, 0.5);
    defer rel_raw.deinit();
    const q_scale = try u.fillBufBf16(device, HEADS * D, 0x1b05, 1.0);
    defer q_scale.deinit();
    const rel_scale = try u.fillBufBf16(device, HEADS * REL, 0x1b06, 1.0);
    defer rel_scale.deinit();
    const rel_proj = try u.fillBufBf16(device, REL * EXTENT, 0x1b07, 0.25);
    defer rel_proj.deinit();
    const sink = try u.fillBufBf16(device, r * HEADS, 0x1b08 + p0, 0.5);
    defer sink.deinit();
    const gate = try u.fillBufBf16(device, r * HEADS * D, 0x1b09 + p0, 0.5);
    defer gate.deinit();

    // Seed exact BF16 subnormal witness on row 0 head 0 separating non-FMA (0x0001) from FMA (0x0002).
    const rel_raw_s = rel_raw.slice(u16, r * HEADS * REL);
    const rel_scale_s = rel_scale.slice(u16, HEADS * REL);
    const rel_proj_s = rel_proj.slice(u16, REL * EXTENT);
    for (0..REL) |j| {
        rel_scale_s[j] = 0x3f80;
        rel_raw_s[j] = switch (j) {
            0 => 0x1e40,
            1 => 0x9a80,
            2 => 0x1a00,
            else => 0x0000,
        };
        const pv: u16 = switch (j) {
            0 => 0x1e80,
            1, 2 => 0x1a00,
            else => 0x0000,
        };
        rel_proj_s[j * EXTENT + 0] = pv;
        rel_proj_s[j * EXTENT + 3] = pv;
        rel_proj_s[j * EXTENT + 7] = pv;
    }

    const pos_buf = try u.makeShared(device, r * 4);
    defer pos_buf.deinit();
    const seg_of_buf = try u.makeShared(device, r * 4);
    defer seg_of_buf.deinit();
    for (0..r) |i| {
        pos_buf.slice(i32, r)[i] = @intCast(p0 + @as(u32, @intCast(i)));
        seg_of_buf.slice(i32, r)[i] = 0;
    }
    const seg = [1]ap.Seg{.{ .row0 = 0, .n = @intCast(rows), .p0 = @intCast(p0), .off = 0 }};
    const segs_buf = try u.uploadSlice(device, ap.Seg, &seg);
    defer segs_buf.deinit();

    const kv_elems: usize = @as(usize, KV_HEADS) * ring * D;
    const kc = try u.fillBufBf16(device, kv_elems, 0x1b10 + p0, 0.5);
    defer kc.deinit();
    const vc = try u.fillBufBf16(device, kv_elems, 0x1b11 + p0, 0.5);
    defer vc.deinit();
    const q_prep = try u.makeShared(device, r * HEADS * D * 2);
    defer q_prep.deinit();
    const rel_prep = try u.makeShared(device, r * HEADS * REL * 2);
    defer rel_prep.deinit();
    const rel_tab = try u.makePrivate(device, r * HEADS * EXTENT * 2);
    defer rel_tab.deinit();

    const out_bytes = r * HEADS * D * 2;
    const po_bytes = r * HEADS * stride * D * 4;
    const pml_bytes = r * HEADS * stride * 8;
    const out_ref = try u.makeShared(device, out_bytes);
    defer out_ref.deinit();
    const out_otf = try u.makeShared(device, out_bytes);
    defer out_otf.deinit();
    const po_ref = try u.makeShared(device, po_bytes);
    defer po_ref.deinit();
    const po_otf = try u.makeShared(device, po_bytes);
    defer po_otf.deinit();
    const pml_ref = try u.makeShared(device, pml_bytes);
    defer pml_ref.deinit();
    const pml_otf = try u.makeShared(device, pml_bytes);
    defer pml_otf.deinit();

    const rr = ap.Rows{ .rows = rows, .heads = HEADS, .kv_heads = KV_HEADS, .last_pos = p0 + rows - 1, .streams = 1 };
    const layer = ap.Layer{ .window = window, .ring = ring, .chunk = chunk, .tau = is_global };
    const meta = attn_nax.RowMeta{
        .pos = .{ .buf = pos_buf },
        .seg_of = .{ .buf = seg_of_buf },
        .segs = .{ .buf = segs_buf },
    };
    const kv = attn_nax.Cache{ .k = .{ .buf = kc }, .v = .{ .buf = vc } };

    // Prep q_prep, rel_prep, and KV cache, then build materialized rel_tab via tf_ink2_rel_table_from_raw_v4r3.
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    e.setPipeline(prep_p.prep);
    for ([_]mtl.Buffer{ q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, pos_buf, seg_of_buf, segs_buf, q_prep, rel_prep, kc, vc }, 0..) |b, i|
        e.setBuffer(b, 0, i);
    e.setValue(ap.PrepArgs{
        .heads = HEADS,
        .kv_heads = KV_HEADS,
        .ring = ring,
        .global = @intFromBool(is_global),
        .qk_clip = prep_cfg.qk_clip,
        .rel_clip = prep_cfg.rel_clip,
        .floor_pos = prep_cfg.floor,
        .alpha = prep_cfg.alpha,
        .eps = prep_cfg.eps,
    }, 13);
    e.dispatchGroups(mtl.Size.of(rows, HEADS + 2 * KV_HEADS, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    e.setPipeline(prep_p.rel_v4r3);
    for ([_]mtl.Buffer{ rel_raw, rel_scale, pos_buf, rel_proj, rel_tab }, 0..) |b, i| e.setBuffer(b, 0, i);
    e.setValue(ap.RelTableFromRawV4Args{
        .rows = rows,
        .heads = HEADS,
        .global = @intFromBool(is_global),
        .rel_clip = prep_cfg.rel_clip,
        .floor_pos = prep_cfg.floor,
        .alpha = prep_cfg.alpha,
    }, 5);
    e.dispatchGroups(mtl.Size.of((rows * HEADS + 2) / 3, 1, 1), mtl.Size.of(ap.rel_table_v4_threads, 1, 1));
    e.barrier();

    switch (kind) {
        .sliding => {
            pn.encodeSliding(e, rr, layer, meta, .{ .buf = q_prep }, kv, .{ .buf = rel_tab }, .{ .buf = sink }, .{ .buf = gate }, .{ .buf = out_ref });
            pn.encodeSlidingOtf(e, rr, layer, meta, .{ .buf = q_prep }, kv, .{ .buf = rel_prep }, .{ .buf = rel_proj }, .{ .buf = sink }, .{ .buf = gate }, .{ .buf = out_otf });
        },
        .global_direct => {
            pn.encodeGlobalDirect(e, rr, layer, stride, meta, .{ .buf = q_prep }, kv, .{ .buf = rel_tab }, .{ .buf = sink }, .{ .buf = gate }, .{ .buf = out_ref }, .{ .buf = po_ref });
            pn.encodeGlobalDirectOtf(e, rr, layer, stride, meta, .{ .buf = q_prep }, kv, .{ .buf = rel_prep }, .{ .buf = rel_proj }, .{ .buf = sink }, .{ .buf = gate }, .{ .buf = out_otf }, .{ .buf = po_otf });
        },
        .global_chunk => {
            pn.encodeGlobalChunk(e, rr, layer, stride, need, meta, .{ .buf = q_prep }, kv, .{ .buf = rel_tab }, .{ .buf = po_ref }, .{ .buf = pml_ref });
            pn.encodeGlobalChunkOtf(e, rr, layer, stride, need, meta, .{ .buf = q_prep }, kv, .{ .buf = rel_prep }, .{ .buf = rel_proj }, .{ .buf = po_otf }, .{ .buf = pml_otf });
        },
    }
    e.end();
    try u.commitAndWait(cb);

    return switch (kind) {
        .sliding, .global_direct => u.bytesEqual(out_ref, out_otf, out_bytes),
        .global_chunk => u.bytesEqual(po_ref, po_otf, po_bytes) and u.bytesEqual(pml_ref, pml_otf, pml_bytes),
    };
}

fn loadPlantedPnax(a: std.mem.Allocator, device: mtl.Device, from: []const u8, to: []const u8) !attn_nax.Pipelines {
    const bad = try u.replaceOnce(a, src.prompt_attention_nax, from, to);
    defer a.free(bad);
    var lib = try mtl.Library.fromSource(device, bad, mtl.CompileOptions.mlx());
    errdefer lib.deinit();
    const s = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_sliding_nax", false);
    errdefer s.deinit();
    const gd = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_global_direct_nax", false);
    errdefer gd.deinit();
    const gc = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_global_chunk_nax", false);
    errdefer gc.deinit();
    const so = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_sliding_nax_otf", false);
    errdefer so.deinit();
    const gdo = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_global_direct_nax_otf", false);
    errdefer gdo.deinit();
    const gco = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_global_chunk_nax_otf", false);
    return .{ .lib = lib, .sliding = s, .global_direct = gd, .global_chunk = gc, .sliding_otf = so, .global_direct_otf = gdo, .global_chunk_otf = gco };
}

test "inkling2 exl3 parity 1b: OTF NAX attention matches rel_table across sliding wrap, edge tiles, global, controls" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();

    var prep_p = try AttnPrepPipes.load(device);
    defer prep_p.deinit();
    var pn = try attn_nax.Pipelines.load(device);
    defer pn.deinit();

    // Sliding ring wrap + window-start and causal slow edge tiles + non-multiple-of-32 pairs (71 * 3 = 213).
    try std.testing.expect(try runOtfAttnCase(device, queue, &prep_p, &pn, .sliding, 71, 1050, 1088, 1024, 1024, 1, 1));
    // Global direct: straddles dist=1024 slow edge, 1024-key fold, causal slow edge, partial tile.
    try std.testing.expect(try runOtfAttnCase(device, queue, &prep_p, &pn, .global_direct, 71, 1010, 2048, 0, 2048, 1, 1));
    // Global chunk (2 chunks): far loop, dist=1024 slow edge, near fast loop, fold, and chunk-1 causal edge.
    try std.testing.expect(try runOtfAttnCase(device, queue, &prep_p, &pn, .global_chunk, 71, 2030, 4096, 0, 2048, 2, 2));

    // Planted control 1: perturb slow-edge scalar evaluator ink_pnax_eval_rel1 -> all three kernels must fail.
    const a = std.testing.allocator;
    var pn_edge = try loadPlantedPnax(
        a,
        device,
        "acc += float(sv[k]) * float(proj[size_t(j4 * 4u + k) * PNAX_EXTENT + dist]);",
        "acc -= float(sv[k]) * float(proj[size_t(j4 * 4u + k) * PNAX_EXTENT + dist]);",
    );
    defer pn_edge.deinit();
    try std.testing.expect(!try runOtfAttnCase(device, queue, &prep_p, &pn_edge, .sliding, 71, 1050, 1088, 1024, 1024, 1, 1));
    try std.testing.expect(!try runOtfAttnCase(device, queue, &prep_p, &pn_edge, .global_direct, 71, 1010, 2048, 0, 2048, 1, 1));
    try std.testing.expect(!try runOtfAttnCase(device, queue, &prep_p, &pn_edge, .global_chunk, 71, 2030, 4096, 0, 2048, 2, 2));

    // Planted control 2: perturb fast-tile evaluator ink_pnax_eval_rel4_pair -> sliding must fail.
    var pn_fast = try loadPlantedPnax(
        a,
        device,
        "tv0 = bfloat4(bfloat(acc0[0]), bfloat(acc0[1]), bfloat(acc0[2]), bfloat(acc0[3]));",
        "tv0 = bfloat4(bfloat(acc0[3]), bfloat(acc0[1]), bfloat(acc0[2]), bfloat(acc0[0]));",
    );
    defer pn_fast.deinit();
    try std.testing.expect(!try runOtfAttnCase(device, queue, &prep_p, &pn_fast, .sliding, 71, 1050, 1088, 1024, 1024, 1, 1));
    std.debug.print("PASS inkling2 exl3 parity 1b: OTF NAX sliding(wrap)+global_direct+global_chunk match rel_table, controls red=true\n", .{});
}

fn runConv16Case(
    device: mtl.Device,
    queue: mtl.Queue,
    scalar_pipe: mtl.Pipeline,
    vec_pipe: mtl.Pipeline,
    rows: u32,
    channels: u32,
) !bool {
    const r: usize = rows;
    const ch: usize = channels;
    const hist = try u.fillBufBf16(device, 3 * ch, 0x1e01 + rows, 0.8);
    defer hist.deinit();
    const raw = try u.fillBufBf16(device, r * ch, 0x1e02 + rows, 0.8);
    defer raw.deinit();
    const weight = try u.fillBufBf16(device, ch * 4, 0x1e03, 0.5);
    defer weight.deinit();
    const partial = try u.fillBufF32(device, r * ch, 0x1e04 + rows, 0.9);
    defer partial.deinit();
    const out_scalar = try u.makeShared(device, r * ch * 2);
    defer out_scalar.deinit();
    const out_vec = try u.makeShared(device, r * ch * 2);
    defer out_vec.deinit();

    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    e.setPipeline(scalar_pipe);
    for ([_]mtl.Buffer{ hist, raw, weight, partial, out_scalar }, 0..) |b, i| e.setBuffer(b, 0, i);
    e.setValue(pfc.DirectConvArgs{ .rows = rows, .channels = channels, .boundary = 0, .pad = 0 }, 5);
    e.dispatchThreads(mtl.Size.of(channels, rows, 1), mtl.Size.of(64, 4, 1));

    e.setPipeline(vec_pipe);
    for ([_]mtl.Buffer{ hist, raw, weight, partial, out_vec }, 0..) |b, i| e.setBuffer(b, 0, i);
    e.setValue(pfc.DirectConvArgs{ .rows = rows, .channels = channels, .boundary = 0, .pad = 16 }, 5);
    e.dispatchThreads(mtl.Size.of(channels / 4, (rows + 15) / 16, 1), mtl.Size.of(64, 4, 1));
    e.end();
    try u.commitAndWait(cb);

    return u.bytesEqual(out_scalar, out_vec, r * ch * 2);
}

test "inkling2 exl3 parity 1e: 16-row vectorized MLP conv direct matches scalar on non-multiple-of-16 rows plus control" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var pipes = try pfc.Pipelines.load(device);
    defer pipes.deinit();
    for ([_]u32{ 37, 131 }) |rows| {
        try std.testing.expect(try runConv16Case(device, queue, pipes.conv_direct_mlp_partial, pipes.conv_direct_mlp_partial, rows, 2304));
    }

    // Planted control: break the sliding-window shift in the pad!=0 vectorized branch and confirm mismatch.
    const a = std.testing.allocator;
    const bad_src = try u.replaceOnce(a, src.prefill_conv_fast, "t0 = t1; t1 = t2; t2 = t3;", "t0 = t1; t1 = t2; t2 = t2;");
    defer a.free(bad_src);
    const bad_lib = try mtl.Library.fromSource(device, bad_src, mtl.CompileOptions.mlx());
    defer bad_lib.deinit();
    const bad_pipe = try mtl.Pipeline.init(device, bad_lib, "tf_ink2_conv_direct_mlp_partial", false);
    defer bad_pipe.deinit();
    try std.testing.expect(!try runConv16Case(device, queue, pipes.conv_direct_mlp_partial, bad_pipe, 37, 2304));
    std.debug.print("PASS inkling2 exl3 parity 1e: 16-row MLP conv direct matches scalar at rows=37,131, control red=true\n", .{});
}

test "inkling2 exl3 parity ask2: tf_ink2_copy_u32 preserves subnormals, sNaN, qNaN, and token IDs bit-exactly" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    const lib = try mtl.Library.fromSource(device, src.runtime, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const pipe = try mtl.Pipeline.init(device, lib, "tf_ink2_copy_u32", false);
    defer pipe.deinit();

    const RArgs = extern struct { count: u32, boundary: u32 };
    const words = [_]u32{
        0x0000_0000, 0x0000_0001, 0x007f_ffff, 0x8000_0000,
        0x8000_0001, 0x7f80_0001, 0x7fc0_0000, 0x7fff_ffff,
        0xff80_0001, 0xffff_ffff, 0x0003_0d79, 0x3f80_bf80,
    };
    const in_buf = try u.uploadSlice(device, u32, &words);
    defer in_buf.deinit();
    const out_buf = try u.makeShared(device, words.len * 4);
    defer out_buf.deinit();

    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(in_buf, 0, 0);
    e.setBuffer(out_buf, 0, 1);
    e.setValue(RArgs{ .count = words.len, .boundary = 0 }, 2);
    e.dispatchThreads(mtl.Size.of(words.len, 1, 1), mtl.Size.of(256, 1, 1));
    e.end();
    try u.commitAndWait(cb);
    try std.testing.expect(u.bytesEqual(in_buf, out_buf, words.len * 4));
    std.debug.print("PASS inkling2 exl3 parity ask2: tf_ink2_copy_u32 bit-exact on subnormals, sNaN, qNaN, and token IDs\n", .{});
}
