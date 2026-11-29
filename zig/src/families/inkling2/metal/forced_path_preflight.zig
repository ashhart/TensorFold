//! Real Metal kernel preflights for forced-path dispatch evidence.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const ap = @import("attention_plan.zig");
const attention = @import("attention.zig");
const st = @import("state.zig");
const small_model = @import("small_model.zig");
const sources = @import("inkling2_metal");
const frags = @import("../../../core/frags.zig");
const vision = @import("vision_gemm.zig");
const Mini = @import("model.zig").Model;
const experts = @import("experts.zig");
const draft_q4 = @import("draft_head_q4.zig");
const dspark = @import("dspark_kernels.zig");
const dflash2 = @import("dflash2_kernels.zig");
const tfq3 = @import("tfq3.zig");
const tfq5 = @import("../../../core/tfq5_metal.zig");
const exl3 = core.exl3_projection;
fn bf(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}
pub fn exl3Preflight(m: *small_model.Model, count: usize) ![]const u8 {
    if (count == 0 or count > 16) return error.BadExl3Rows;
    m.pipes.exl3.gpu_cores = 1;
    const k = 128;
    const n = 128;
    const d = m.device;
    const tb = try d.buffer(8 * 8 * 4 * 8 * 2, .shared);
    defer tb.deinit();
    const su = try d.buffer(k * 2, .shared);
    defer su.deinit();
    const sv = try d.buffer(n * 2, .shared);
    defer sv.deinit();
    const x = try d.buffer(count * k * 2, .shared);
    defer x.deinit();
    const y = try d.buffer(count * n * 2, .shared);
    defer y.deinit();
    const scratch = try d.buffer(try exl3.scratchBytes(k, n, count), .shared);
    defer scratch.deinit();
    for (tb.slice(u16, 8 * 8 * 4 * 8)) |*v| v.* = 0x1234;
    for (su.slice(f16, k)) |*v| v.* = 0.01;
    for (sv.slice(f16, n)) |*v| v.* = 0.02;
    for (x.slice(u16, count * k)) |*v| v.* = bf(0.03);
    const matrix: exl3.Matrix = .{ .trellis = .{ .buffer = tb }, .suh = .{ .buffer = su }, .svh = .{ .buffer = sv }, .k = k, .n = n, .width = .{ .halves = 4 }, .codebook = .mul1, .suh_format = .f16, .svh_format = .f16 };
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    try exl3.encode(&m.pipes.exl3, e, matrix, .{ .buffer = x }, .{ .buffer = y }, .{ .buffer = scratch }, .{ .count = count, .x_stride = k, .y_stride = n });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return switch (count) {
        1 => "tf_exl3_matmul_row",
        2 => "tf_exl3_matmul_rows1x2",
        3, 4 => "tf_exl3_matmul_rows1x4",
        5...8 => "tf_exl3_matmul_rows1x8",
        else => "tf_exl3_matmul_rows2x8",
    };
}
fn zeros(d: mtl.Device, bytes: usize) !mtl.Buffer {
    const b = try d.buffer(bytes, .shared);
    @memset(b.slice(u8, bytes), 0);
    return b;
}
pub fn expertPreflight(m: *Mini, value: []const u8) ![]const u8 {
    const op = std.meta.stringToEnum(experts.Operation, value) orelse return error.UnknownExpertKernel;
    const nv = std.mem.startsWith(u8, value, "nvfp4");
    const format: experts.Format = if (nv) .nvfp4 else .mxfp8;
    const call: experts.Call = .{ .rows = 1, .k = 64, .n = 64, .experts = 1, .topk = 1, .format = format };
    const d = m.device;
    const x = try zeros(d, 65536);
    defer x.deinit();
    const w = try zeros(d, 65536);
    defer w.deinit();
    const scales = try zeros(d, 65536);
    defer scales.deinit();
    const amax = try zeros(d, 256);
    defer amax.deinit();
    const denominator = try zeros(d, 256);
    defer denominator.deinit();
    denominator.slice(f32, 1)[0] = 1;
    const ids = try zeros(d, 256);
    defer ids.deinit();
    const weights = try zeros(d, 256);
    defer weights.deinit();
    const out = try zeros(d, 65536);
    defer out.deinit();
    const groups = try zeros(d, 4096);
    defer groups.deinit();
    const r: experts.Ref = .{ .buf = x };
    const wr: experts.Ref = .{ .buf = w };
    const sr: experts.Ref = .{ .buf = scales };
    const ar: experts.Ref = .{ .buf = amax };
    const dr: experts.Ref = .{ .buf = denominator };
    const ir: experts.Ref = .{ .buf = ids };
    const rr: experts.Ref = .{ .buf = weights };
    const yr: experts.Ref = .{ .buf = out };
    const gr: experts.Ref = .{ .buf = groups };
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    switch (op) {
        .nvfp4_gu => try experts.nvfp4Gu(&m.experts, e, r, wr, sr, ar, dr, ir, yr, call),
        .nvfp4_down => try experts.nvfp4Down(&m.experts, e, r, wr, sr, ar, dr, ir, yr, call),
        .mxfp8_gu => try experts.mxfp8Gu(&m.experts, e, r, wr, sr, ir, yr, call),
        .mxfp8_down => try experts.mxfp8Down(&m.experts, e, r, wr, sr, ir, yr, call),
        .nvfp4_quantize => try experts.nvfp4Quantize(&m.experts, e, wr, sr, ar, dr, yr, 2, 64),
        .mxfp8_quantize => try experts.mxfp8Quantize(&m.experts, e, wr, sr, yr, 2, 64),
        .combine => try experts.combine(&m.experts, e, r, ir, rr, yr, call),
        .expert_group => try experts.groupBuckets(&m.experts, e, ir, gr, call),
        .nvfp4_gu_grouped => {
            try experts.groupBuckets(&m.experts, e, ir, gr, call);
            try experts.nvfp4GuGrouped(&m.experts, e, r, wr, sr, ar, dr, gr, yr, call);
        },
        .nvfp4_down_grouped => {
            try experts.groupBuckets(&m.experts, e, ir, gr, call);
            try experts.nvfp4DownGrouped(&m.experts, e, r, wr, sr, ar, dr, gr, yr, call);
        },
        .mxfp8_gu_grouped => {
            try experts.groupBuckets(&m.experts, e, ir, gr, call);
            try experts.mxfp8GuGrouped(&m.experts, e, r, wr, sr, gr, yr, call);
        },
        .mxfp8_down_grouped => {
            try experts.groupBuckets(&m.experts, e, ir, gr, call);
            try experts.mxfp8DownGrouped(&m.experts, e, r, wr, sr, gr, yr, call);
        },
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return experts.function_names[@backingInt(op)];
}
pub fn tfq3Preflight(m: *Mini) !void {
    const d = m.device;
    const tables = try zeros(d, 65536);
    defer tables.deinit();
    const meta = try zeros(d, 65536);
    defer meta.deinit();
    const scales = try zeros(d, 65536);
    defer scales.deinit();
    const weights = try zeros(d, 65536);
    defer weights.deinit();
    const x = try zeros(d, 256);
    defer x.deinit();
    const ids = try zeros(d, 4);
    defer ids.deinit();
    const gu = try zeros(d, 256);
    defer gu.deinit();
    const down = try zeros(d, 256);
    defer down.deinit();
    const layer: tfq3.Layer = .{ .layer_idx = 0, .num_experts = 1, .hidden = 128, .inter = 128, .tables = tables, .meta = meta, .scales = scales, .weights = weights, .has_5b = false, .bytes = 0 };
    var pipes = try tfq3.Pipelines.load(d);
    defer pipes.deinit();
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    try pipes.dispatchWith(e, layer, .{ .buf = x }, .{ .buf = ids }, .{ .buf = gu }, .{ .buf = down }, 1, 1, 4, 25);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
}
pub fn tfq5Preflight(m: *Mini) !void {
    const d = m.device;
    const words = try zeros(d, 65536);
    defer words.deinit();
    const scales = try zeros(d, 65536);
    defer scales.deinit();
    const su_sv = try zeros(d, 65536);
    defer su_sv.deinit();
    const metas = try zeros(d, 65536);
    defer metas.deinit();
    const lut = try zeros(d, 65536);
    defer lut.deinit();
    const x = try zeros(d, 256);
    defer x.deinit();
    const ids = try zeros(d, 4);
    defer ids.deinit();
    const gu = try zeros(d, 256);
    defer gu.deinit();
    const down = try zeros(d, 256);
    defer down.deinit();
    const layer: tfq5.MoeLayer = .{ .words = .{ .buf = words }, .scales = .{ .buf = scales }, .su_sv = .{ .buf = su_sv }, .metas = .{ .buf = metas }, .lut_fp16 = .{ .buf = lut }, .num_experts = 1, .dims = 128, .inter = 128 };
    var pipes = try tfq5.MoePipelines.load(d);
    defer pipes.deinit();
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    try tfq5.encodeMoe(&pipes, e, layer, .{ .buf = x }, 128, .{ .buf = ids }, 1, .{ .buf = gu }, .{ .buf = down }, 1, 1, 1, .swiglu_softcap, 4, 25, false, false, false);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
}
pub fn drafterPreflight(m: *Mini, value: []const u8) ![]const u8 {
    const d = m.device;
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    if (std.mem.eql(u8, value, "dspark")) {
        var pipes = try dspark.Pipelines.load(d);
        defer pipes.deinit();
        const unembed = try zeros(d, 8 * 2304 * 2);
        defer unembed.deinit();
        const x = try zeros(d, 2304 * 2);
        defer x.deinit();
        const out = try zeros(d, 8 * 4);
        defer out.deinit();
        dspark.base(&pipes, e, .{ .buf = unembed }, .{ .buf = x }, .{ .buf = out }, 1, 8);
    } else if (std.mem.eql(u8, value, "dflash2")) {
        var pipes = try dflash2.Pipelines.load(d);
        defer pipes.deinit();
        const gate = try zeros(d, 256);
        defer gate.deinit();
        const up = try zeros(d, 256);
        defer up.deinit();
        const out = try zeros(d, 256);
        defer out.deinit();
        dflash2.siluMul(&pipes, e, .{ .buf = gate }, .{ .buf = up }, .{ .buf = out }, 128);
    } else return error.UnknownDrafter;
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return if (std.mem.eql(u8, value, "dspark")) dspark.Kind.base.symbol() else dflash2.Kind.silu_mul.symbol();
}
pub fn q4Preflight(m: *Mini) !void {
    var source: [8 * 64]u16 = @splat(bf(0.01));
    var head = try draft_q4.init(m.device, &source, 8, 64);
    defer head.deinit();
    const x = try zeros(m.device, 128);
    defer x.deinit();
    const out = try zeros(m.device, 32);
    defer out.deinit();
    const pipe = try draft_q4.loadPipeline(m.device);
    defer pipe.deinit();
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    draft_q4.tf_ink2_draft_head_q4_logits(pipe, e, &head, .{ .buf = x }, .{ .buf = out }, 1, false);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
}
pub fn attentionGqaPreflight(m: *@import("model.zig").Model) !void {
    const rows: ap.Rows = .{ .rows = 1, .last_pos = 1048575 };
    const layer = ap.Layer.global(4096);
    const stride = 64;
    const slots = @as(usize, rows.rows) * rows.heads * stride * ap.subs;
    const launch = try ap.attend(rows, layer, stride, slots);
    if (launch.path != .decode_gqa) return error.AttentionPathMismatch;
    const d = m.device;
    const q = try d.buffer(st.query_width * 2, .shared);
    defer q.deinit();
    const k = try d.buffer(4096 * st.kv_width * 2, .shared);
    defer k.deinit();
    const v = try d.buffer(4096 * st.kv_width * 2, .shared);
    defer v.deinit();
    const rel = try d.buffer(st.rel_width * 2, .shared);
    defer rel.deinit();
    const proj = try d.buffer(16 * 1024 * 2, .shared);
    defer proj.deinit();
    const po = try d.buffer(rows.heads * stride * ap.head_dim * 4, .shared);
    defer po.deinit();
    const pml = try d.buffer(rows.heads * stride * 8, .shared);
    defer pml.deinit();
    const sink = try d.buffer(rows.heads * 2, .shared);
    defer sink.deinit();
    const gate = try d.buffer(st.query_width * 2, .shared);
    defer gate.deinit();
    const out = try d.buffer(st.query_width * 2, .shared);
    defer out.deinit();
    const pos = try d.buffer(4, .shared);
    defer pos.deinit();
    const seg_of = try d.buffer(4, .shared);
    defer seg_of.deinit();
    const segs = try d.buffer(@sizeOf(ap.Seg), .shared);
    defer segs.deinit();
    @memset(q.slice(u16, st.query_width), bf(0.001));
    @memset(k.slice(u16, 4096 * st.kv_width), bf(0.001));
    @memset(v.slice(u16, 4096 * st.kv_width), bf(0.002));
    @memset(rel.slice(u16, st.rel_width), bf(0));
    @memset(proj.slice(u16, 16 * 1024), bf(0.001));
    @memset(gate.slice(u16, st.query_width), bf(0.5));
    pos.slice(i32, 1)[0] = @intCast(rows.last_pos);
    seg_of.slice(i32, 1)[0] = 0;
    segs.slice(ap.Seg, 1)[0] = .{ .row0 = 0, .n = 1, .p0 = @intCast(rows.last_pos), .off = 0 };
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    try attention.attend(&m.attention, e, rows, layer, stride, slots, .{ .pos = .{ .buf = pos }, .seg_of = .{ .buf = seg_of }, .segs = .{ .buf = segs } }, .{ .buf = q }, .{ .k = .{ .buf = k }, .v = .{ .buf = v } }, .{ .buf = rel }, .{ .buf = proj }, .{ .buf = po }, .{ .buf = pml }, .{ .buf = sink }, .{ .buf = gate }, .{ .buf = out });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
}
pub fn visionPreflight(gpa: std.mem.Allocator, m: *Mini, value: []const u8, kind_value: ?[]const u8) ![]const u8 {
    const kind = std.meta.stringToEnum(vision.Kind, kind_value orelse "bf16_nt") orelse return error.UnknownVisionKind;
    const rows_mode = kind_value == null and std.mem.eql(u8, value, "rows");
    const ragged_m = std.mem.eql(u8, value, "ragged_m") or std.mem.eql(u8, value, "ragged_m_n");
    const ragged_n = std.mem.eql(u8, value, "ragged_n") or std.mem.eql(u8, value, "ragged_m_n");
    const mrows: u32 = if (rows_mode) 8 else if (ragged_m) 65 else 64;
    const n: u32 = if (ragged_n) 129 else 128;
    const k: u32 = 256;
    const wide_a = kind == .score_nt;
    const wide_b = wide_a or kind == .prob_nn;
    const out32 = kind == .bf16f_nt or kind == .prob_nn;
    const d = m.device;
    const a = try d.buffer(@as(usize, mrows) * k * (if (wide_a) 4 else 2), .shared);
    defer a.deinit();
    const b = try d.buffer(@as(usize, n) * k * (if (wide_b) 4 else 2), .shared);
    defer b.deinit();
    const out = try d.buffer(@as(usize, mrows) * n * (if (out32) 4 else 2), .shared);
    defer out.deinit();
    if (wide_a) @memset(a.slice(f32, @as(usize, mrows) * k), 0.125) else @memset(a.slice(u16, @as(usize, mrows) * k), bf(0.125));
    if (wide_b) @memset(b.slice(f32, @as(usize, n) * k), 0.25) else @memset(b.slice(u16, @as(usize, n) * k), bf(0.25));
    const text = try frags.source(d, gpa, sources.vision);
    defer gpa.free(text);
    const lib = try mtl.Library.fromSource(d, text, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var gemm = try vision.Gemm.init(d, lib, &.{kind});
    defer gemm.deinit();
    if (kind_value == null) {
        if (gemm.rows) |p| p.deinit();
        gemm.rows = null;
        if (rows_mode) gemm.rows = try mtl.Pipeline.init(d, lib, "ik2_gemm_bf16_nt_rows", false);
    }
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    gemm.run(e, kind, .{ .buf = a }, .{ .buf = b }, .{ .buf = out }, .{ .m = mrows, .n = n, .k = k, .lda = k, .ldb = if (kind == .prob_nn) n else k, .ldd = n, .scale = if (kind == .score_nt) 0.125 else 1 });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    if (rows_mode) return "ik2_gemm_bf16_nt_rows";
    const suffix = if (mrows % 64 == 0 and n % 128 == 0) "11" else if (mrows % 64 == 0) "10" else if (n % 128 == 0) "01" else "00";
    switch (kind) {
        .score_nt => return "ik2_gemm_score_nt_00",
        .prob_nn => return "ik2_gemm_prob_nn_00",
        .bf16_nt => return if (std.mem.eql(u8, suffix, "11")) "ik2_gemm_bf16_nt_11" else if (std.mem.eql(u8, suffix, "10")) "ik2_gemm_bf16_nt_10" else if (std.mem.eql(u8, suffix, "01")) "ik2_gemm_bf16_nt_01" else "ik2_gemm_bf16_nt_00",
        .bf16f_nt => return if (std.mem.eql(u8, suffix, "11")) "ik2_gemm_bf16f_nt_11" else if (std.mem.eql(u8, suffix, "10")) "ik2_gemm_bf16f_nt_10" else if (std.mem.eql(u8, suffix, "01")) "ik2_gemm_bf16f_nt_01" else "ik2_gemm_bf16f_nt_00",
    }
}
