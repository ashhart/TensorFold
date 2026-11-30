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
pub var witness: ?[64]u8 = null;

pub fn reset() void {
    witness = null;
}

fn capture(out: mtl.Buffer, count: usize, wide: bool) !void {
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    for (0..count) |i| {
        const bits: u32 = if (wide) @bitCast(out.slice(f32, count)[i]) else @as(u32, out.slice(u16, count)[i]) << 16;
        if (!std.math.isFinite(@as(f32, @bitCast(bits)))) return error.NonFiniteProbe;
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, bits, .little);
        hash.update(&bytes);
    }
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    witness = std.fmt.bytesToHex(digest, .lower);
}

pub fn bind(gpa: std.mem.Allocator, prompt: []const u8) ![]u8 {
    return if (witness) |digest| std.fmt.allocPrint(gpa, "{s} {s}", .{ prompt, digest }) else gpa.dupe(u8, prompt);
}

fn complete(cb: anytype, e: anytype) !void {
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
}
fn bf(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}
fn zeros(d: mtl.Device, bytes: usize) !mtl.Buffer {
    const b = try d.buffer(bytes, mtl.ResourceOptions.shared);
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
    @memset(out.slice(u8, 64), 0xff);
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
        .expert_group => {
            try experts.groupBuckets(&m.experts, e, ir, gr, call);
            try experts.mxfp8GuGrouped(&m.experts, e, r, wr, sr, gr, yr, call);
        },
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
    try capture(out, 32, false);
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
    const table = tables.slice(u8, tfq3.tables_file_bytes);
    std.mem.writeInt(u32, table[0..4], tfq3.magic_tables, .little);
    std.mem.writeInt(u32, table[4..8], tfq3.format_version, .little);
    for (0..6) |i| std.mem.writeInt(u32, table[8 + i * 4 ..][0..4], @bitCast(@as(f32, 0.125)), .little);
    for (tables.slice(u16, tfq3.tables_bytes / 2)[32..]) |*value| value.* = @bitCast(@as(f16, 0.125));
    var expert = std.mem.zeroes(tfq3.ExpertMeta);
    expert.b_bits = 3;
    expert.up_word_off = 1536;
    expert.down_word_off = 3072;
    expert.up_sc_off = 1;
    expert.down_sc_off = 2;
    @memcpy(meta.slice(u8, @sizeOf(tfq3.ExpertMeta)), std.mem.asBytes(&expert));
    @memset(scales.slice(u16, 3), @bitCast(@as(f16, 1)));
    @memset(x.slice(u16, 128), bf(0.03125));
    @memset(down.slice(u8, 256), 0xff);
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    try pipes.dispatchWith(e, layer, .{ .buf = x }, .{ .buf = ids }, .{ .buf = gu }, .{ .buf = down }, 1, 1, 4, 25);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    try capture(down, 128, false);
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
    const format = @import("tfq3_format").tfq5;
    const canonical = format.buildCanonicalPwV5();
    @memcpy(lut.slice(u8, format.lut_fp16_bytes), std.mem.asBytes(&canonical.lut_fp16));
    var expert = std.mem.zeroes(format.ExpertMeta);
    const rate = try format.rateParams(10);
    expert.up_word_off = rate.block128_words;
    expert.down_word_off = 2 * rate.block128_words;
    expert.up_sc_off = 1;
    expert.down_sc_off = 2;
    expert.gate_rate_x2 = 10;
    expert.up_rate_x2 = 10;
    expert.down_rate_x2 = 10;
    @memcpy(metas.slice(u8, @sizeOf(format.ExpertMeta)), std.mem.asBytes(&expert));
    @memset(scales.slice(u16, 3), @bitCast(@as(f16, 1)));
    @memset(x.slice(u16, 128), bf(0.03125));
    @memset(down.slice(u8, 256), 0xff);
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    try tfq5.encodeMoe(&pipes, e, layer, .{ .buf = x }, 128, .{ .buf = ids }, 1, .{ .buf = gu }, .{ .buf = down }, 1, 1, 1, .swiglu_softcap, 4, 25, false, false, false);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    try capture(down, 128, false);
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
        @memset(unembed.slice(u16, 8 * 2304), bf(0.01));
        @memset(x.slice(u16, 2304), bf(0.03));
        @memset(out.slice(u8, 32), 0xff);
        dspark.base(&pipes, e, .{ .buf = unembed }, .{ .buf = x }, .{ .buf = out }, 1, 8);
        try complete(cb, e);
        try capture(out, 8, true);
        return dspark.Kind.base.symbol();
    } else if (std.mem.eql(u8, value, "dflash2")) {
        var pipes = try dflash2.Pipelines.load(d);
        defer pipes.deinit();
        const gate = try zeros(d, 256);
        defer gate.deinit();
        const up = try zeros(d, 256);
        defer up.deinit();
        const out = try zeros(d, 256);
        defer out.deinit();
        @memset(gate.slice(u16, 128), bf(0.125));
        @memset(up.slice(u16, 128), bf(0.25));
        @memset(out.slice(u8, 256), 0xff);
        dflash2.siluMul(&pipes, e, .{ .buf = gate }, .{ .buf = up }, .{ .buf = out }, 128);
        try complete(cb, e);
        try capture(out, 8, false);
        return dflash2.Kind.silu_mul.symbol();
    } else return error.UnknownDrafter;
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
    @memset(x.slice(u16, 64), bf(0.03));
    @memset(out.slice(u8, 32), 0xff);
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    draft_q4.tf_ink2_draft_head_q4_logits(pipe, e, &head, .{ .buf = x }, .{ .buf = out }, 1, false);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    try capture(out, 8, true);
}
pub fn attentionPreflight(m: *Mini, value: []const u8) !void {
    const scalar = std.mem.eql(u8, value, "decode");
    const gqa = std.mem.eql(u8, value, "decode_gqa");
    const sliding = std.mem.eql(u8, value, "sliding_prompt");
    if (!scalar and !gqa and !sliding and !std.mem.eql(u8, value, "prompt")) return error.UnknownAttentionPath;
    const count: u32 = if (scalar) 1 else 2;
    const kv_heads: u32 = if (scalar) 24 else 8;
    const rows: ap.Rows = .{ .rows = count, .kv_heads = kv_heads, .last_pos = 30 + count, .streams = if (scalar or gqa) 2 else 1 };
    const layer = if (sliding) ap.Layer.sliding(1024, count) else ap.Layer.global(4096);
    const stride: u32 = if (sliding) 5 else 1;
    const launch = try ap.attend(rows, layer, stride, 0);
    if (!std.mem.eql(u8, @tagName(launch.path), value)) return error.AttentionPathMismatch;
    const d = m.device;
    const q = try zeros(d, count * st.query_width * 2);
    defer q.deinit();
    const k = try zeros(d, 4096 * kv_heads * ap.head_dim * 2);
    defer k.deinit();
    const v = try zeros(d, 4096 * kv_heads * ap.head_dim * 2);
    defer v.deinit();
    const rel = try zeros(d, count * st.rel_width * 2);
    defer rel.deinit();
    const proj = try zeros(d, 16 * 1024 * 2);
    defer proj.deinit();
    const po = try zeros(d, count * rows.heads * stride * ap.head_dim * 4);
    defer po.deinit();
    const pml = try zeros(d, count * rows.heads * stride * 8);
    defer pml.deinit();
    const sink = try zeros(d, count * rows.heads * 2);
    defer sink.deinit();
    const gate = try zeros(d, count * st.query_width * 2);
    defer gate.deinit();
    const out = try zeros(d, count * st.query_width * 2);
    defer out.deinit();
    const pos = try zeros(d, count * 4);
    defer pos.deinit();
    const seg_of = try zeros(d, count * 4);
    defer seg_of.deinit();
    const segs = try zeros(d, @sizeOf(ap.Seg));
    defer segs.deinit();
    @memset(v.slice(u16, 4096 * kv_heads * ap.head_dim), bf(0.25));
    @memset(gate.slice(u16, count * st.query_width), bf(0.5));
    @memset(out.slice(u8, count * st.query_width * 2), 0xff);
    for (pos.slice(i32, count), 0..) |*p, i| p.* = @intCast(31 + i);
    segs.slice(ap.Seg, 1)[0] = .{ .row0 = 0, .n = @intCast(count), .p0 = 31, .off = 0 };
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    try attention.attend(&m.attention, e, rows, layer, stride, 0, .{ .pos = .{ .buf = pos }, .seg_of = .{ .buf = seg_of }, .segs = .{ .buf = segs } }, .{ .buf = q }, .{ .k = .{ .buf = k }, .v = .{ .buf = v } }, .{ .buf = rel }, .{ .buf = proj }, .{ .buf = po }, .{ .buf = pml }, .{ .buf = sink }, .{ .buf = gate }, .{ .buf = out });
    try complete(cb, e);
    try capture(out, st.query_width, false);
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
    const a = try d.buffer(@as(usize, mrows) * k * @as(usize, if (wide_a) 4 else 2), mtl.ResourceOptions.shared);
    defer a.deinit();
    const b = try d.buffer(@as(usize, n) * k * @as(usize, if (wide_b) 4 else 2), mtl.ResourceOptions.shared);
    defer b.deinit();
    const out = try d.buffer(@as(usize, mrows) * n * @as(usize, if (out32) 4 else 2), mtl.ResourceOptions.shared);
    defer out.deinit();
    if (wide_a) @memset(a.slice(f32, @as(usize, mrows) * k), 1) else @memset(a.slice(u16, @as(usize, mrows) * k), bf(0.125));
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
    @memset(out.slice(u8, @as(usize, mrows) * n * @as(usize, if (out32) 4 else 2)), 0xff);
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    gemm.run(e, kind, .{ .buf = a }, .{ .buf = b }, .{ .buf = out }, .{ .m = mrows, .n = n, .k = k, .lda = k, .ldb = if (kind == .prob_nn) n else k, .ldd = n, .scale = if (kind == .score_nt) 0.125 else 1 });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    try capture(out, 128, out32);
    if (rows_mode) return "ik2_gemm_bf16_nt_rows";
    const suffix = if (mrows % 64 == 0 and n % 128 == 0) "11" else if (mrows % 64 == 0) "10" else if (n % 128 == 0) "01" else "00";
    switch (kind) {
        .score_nt => return "ik2_gemm_score_nt_00",
        .prob_nn => return "ik2_gemm_prob_nn_00",
        .bf16_nt => return if (std.mem.eql(u8, suffix, "11")) "ik2_gemm_bf16_nt_11" else if (std.mem.eql(u8, suffix, "10")) "ik2_gemm_bf16_nt_10" else if (std.mem.eql(u8, suffix, "01")) "ik2_gemm_bf16_nt_01" else "ik2_gemm_bf16_nt_00",
        .bf16f_nt => return if (std.mem.eql(u8, suffix, "11")) "ik2_gemm_bf16f_nt_11" else if (std.mem.eql(u8, suffix, "10")) "ik2_gemm_bf16f_nt_10" else if (std.mem.eql(u8, suffix, "01")) "ik2_gemm_bf16f_nt_01" else "ik2_gemm_bf16f_nt_00",
    }
}

pub fn fusionPreflight(m: *Mini, value: []const u8) ![]const u8 {
    const glue = @import("glue.zig");
    const h = st.hidden;
    const partial = try zeros(m.device, h * 4);
    defer partial.deinit();
    const conv = try zeros(m.device, h * 2);
    defer conv.deinit();
    const blocks = try zeros(m.device, 4 * h * 2);
    defer blocks.deinit();
    const inv = try zeros(m.device, 16);
    defer inv.deinit();
    const query = try zeros(m.device, h * 4);
    defer query.deinit();
    const norm = try zeros(m.device, h * 2);
    defer norm.deinit();
    const p = try zeros(m.device, h * 2);
    defer p.deinit();
    const next = try zeros(m.device, h * 4);
    defer next.deinit();
    const ar = try zeros(m.device, h * 4);
    defer ar.deinit();
    const out = try zeros(m.device, h * 2);
    defer out.deinit();
    for (partial.slice(f32, h), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 31 + 1)) / 64;
    @memset(conv.slice(u16, h), bf(0.0625));
    @memset(norm.slice(u16, h), bf(1));
    @memset(out.slice(u8, h * 2), 0xff);
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    const R = glue.Ref;
    if (std.mem.eql(u8, value, "separate")) {
        e.setPipeline(m.runtime[@backingInt(@import("model.zig").RuntimeOp.mlp_partial)]);
        inline for (.{ partial, conv, p }, 0..) |buf, i| e.setBuffer(buf, 0, i);
        e.setValue(extern struct { count: u32, boundary: u32 }{ .count = h, .boundary = 0 }, 3);
        e.dispatchThreads(mtl.Size.of(h, 1, 1), mtl.Size.of(256, 1, 1));
        e.setPipeline(m.runtime[@backingInt(@import("model.zig").RuntimeOp.widen)]);
        e.setBuffer(p, 0, 0);
        e.setBuffer(next, 0, 1);
        e.setValue(extern struct { count: u32, boundary: u32 }{ .count = h, .boundary = 0 }, 2);
        e.dispatchThreads(mtl.Size.of(h, 1, 1), mtl.Size.of(256, 1, 1));
        glue.cachedAr(&m.glue, e, R{ .buf = blocks }, .{ .buf = next }, .{ .buf = inv }, .{ .buf = query }, .{ .buf = ar }, 1, 1);
    } else if (std.mem.eql(u8, value, "fused_ar")) {
        glue.mlpPartialAr(&m.glue, e, .{ .buf = partial }, .{ .buf = conv }, .{ .buf = blocks }, .{ .buf = inv }, .{ .buf = query }, .{ .buf = p }, .{ .buf = next }, .{ .buf = ar }, 1, 1, 1);
    } else if (std.mem.eql(u8, value, "fused_ar_norm")) {
        glue.mlpPartialArNorm(&m.glue, e, .{ .buf = partial }, .{ .buf = conv }, .{ .buf = blocks }, .{ .buf = inv }, .{ .buf = query }, .{ .buf = norm }, .{ .buf = p }, .{ .buf = next }, .{ .buf = out }, 1, 1);
    } else return error.UnknownFusion;
    if (!std.mem.eql(u8, value, "fused_ar_norm")) {
        e.setPipeline(m.norm);
        e.setBuffer(ar, 0, 0);
        e.setBuffer(norm, 0, 1);
        e.setValue(extern struct { rows: u32, width: u32, eps: f32 }{ .rows = 1, .width = h, .eps = 1e-6 }, 2);
        e.setBuffer(out, 0, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }
    try complete(cb, e);
    try capture(out, h, false);
    return value;
}
