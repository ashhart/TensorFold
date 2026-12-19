//! Pixtral 30-layer ViT vision encoder weights, scratch, and Metal 4 NAX forward pass for NemoChonk.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const config = @import("config.zig");
const store = @import("store.zig");
const kernels = @import("kernels.zig");
const pack = @import("weights_pack.zig");

const Config = config.Config;
const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;
const Packer = pack.Packer;
const shared_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const vis_patch_pad: u32 = 640; // ceil_64(3 * 14 * 14 = 588) for NAX BF16 GEMM
pub const max_vis_patches: u32 = 12100; // 110 x 110 (1540 / 14)

pub const VisionConfig = config.VisionConfig;

const ScatterVisArgs = extern struct { count: u32, D: u32, dst_off: u32, src_off: u32 };
const VisNormArgs = extern struct { rows: u32, D: u32, eps: f32 };
const VisAddArgs = extern struct { rows: u32, D: u32 };
const VisRopeArgs = extern struct { N: u32, H: u32, gw: u32, half_mode: u32, theta: f32 };
const VisAttnArgs = extern struct { N: u32, H: u32, scale: f32 };
const VisSwigluArgs = extern struct { N: u32, I: u32 };
const VisMergeArgs = extern struct { gh: u32, gw: u32, D: u32 };
const VisGeluArgs = extern struct { total4: u32 };

pub const VisionLayerWeights = struct {
    attn_norm: Ref,
    wqkv: DenseWeight, // [3*VD, VD] BF16
    wo: DenseWeight, // [VD, VD] BF16
    ffn_norm: Ref,
    w13: DenseWeight, // [2*VI, VD] BF16
    w2: DenseWeight, // [VD, VI] BF16
};

pub const VisionWeights = struct {
    patch_conv: DenseWeight, // [VD, vis_patch_pad] BF16
    ln_pre: Ref,
    layers: []VisionLayerWeights,
    pre_proj_norm: ?Ref = null,
    patch_merger: DenseWeight, // [VD, 4*VD] BF16
    adapter_in: DenseWeight, // [H, VD] BF16
    adapter_out: DenseWeight, // [H, H] BF16
};

pub const VisSpan = struct {
    at: u32,
    tokens: u32,
    src_off: u32,
};

pub const ScatterOpts = struct {
    emb: ?mtl.Buffer = null,
    spans: []const VisSpan = &.{},
    chunk_start: u32 = 0,
};

pub const SlotState = struct {
    emb: ?mtl.Buffer = null,
    spans: std.ArrayList(VisSpan) = .empty,
    encoded: bool = false,

    pub fn reset(s: *SlotState) void {
        s.spans.clearRetainingCapacity();
        s.encoded = false;
    }

    pub fn deinit(s: *SlotState, a: std.mem.Allocator) void {
        s.spans.deinit(a);
        if (s.emb) |b| b.deinit();
    }

    pub fn scatterOpts(s: *const SlotState, chunk_start: u32) ScatterOpts {
        return .{ .emb = s.emb, .spans = s.spans.items, .chunk_start = chunk_start };
    }
};

pub const VisScratch = struct {
    cap_patches: u32,
    pixels: mtl.Buffer,
    x: mtl.Buffer,
    norm: mtl.Buffer,
    qh: mtl.Buffer,
    kh: mtl.Buffer,
    vh: mtl.Buffer,
    ao: mtl.Buffer,
    work: mtl.Buffer,
    mid: mtl.Buffer,
    bytes: u64 = 0,

    fn mk(dev: mtl.Device, tot: *u64, bytes: usize) !mtl.Buffer {
        const aligned = (bytes + 63) & ~@as(usize, 63);
        const b = try dev.buffer(@max(aligned, 64), shared_opts);
        tot.* += aligned;
        return b;
    }

    pub fn init(dev: mtl.Device, vc: *const VisionConfig, hidden: u32, cap_patches: u32) !VisScratch {
        const N: usize = @max(cap_patches, 4);
        const VD: usize = vc.hidden;
        const VI: usize = vc.intermediate;
        var tot: u64 = 0;
        return .{
            .cap_patches = @intCast(N),
            .pixels = try mk(dev, &tot, N * vis_patch_pad * 2),
            .x = try mk(dev, &tot, N * VD * 2),
            .norm = try mk(dev, &tot, N * VD * 2),
            .qh = try mk(dev, &tot, N * VD * 2),
            .kh = try mk(dev, &tot, N * VD * 2),
            .vh = try mk(dev, &tot, N * VD * 2),
            .ao = try mk(dev, &tot, N * VD * 2),
            .work = try mk(dev, &tot, N * @max(3 * VD, 2 * VI) * 2),
            .mid = try mk(dev, &tot, N * @max(VI, @as(usize, hidden)) * 2),
            .bytes = tot,
        };
    }

    pub fn deinit(s: *VisScratch) void {
        inline for (.{ s.pixels, s.x, s.norm, s.qh, s.kh, s.vh, s.ao, s.work, s.mid }) |b| b.deinit();
    }

    pub fn buffers(s: *const VisScratch, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.appendSlice(a, &.{ s.pixels, s.x, s.norm, s.qh, s.kh, s.vh, s.ao, s.work, s.mid });
    }
};

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

pub fn loadWeights(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    c: *const Config,
    vc: *const VisionConfig,
    src: store.Source,
    packer: *Packer,
) !VisionWeights {
    const VD = vc.hidden;
    const VI = vc.intermediate;
    const H = c.hidden;
    const raw_pw: usize = 3 * @as(usize, vc.patch) * vc.patch;

    // Pad patch_conv [VD, 3, 14, 14] -> [VD, vis_patch_pad=640] BF16 in Private GPU buffer.
    const pc_t = try src.get("vision_encoder.patch_conv.weight", .bf16, &.{ VD, 3, vc.patch, vc.patch });
    const pc_bytes = @as(usize, VD) * vis_patch_pad * 2;
    const pc_stage = try device.buffer(pc_bytes, shared_opts);
    var pc_stage_owned = true;
    errdefer if (pc_stage_owned) pc_stage.deinit();
    const pc_src = pc_t.ref.buf.contents()[pc_t.ref.off..][0 .. @as(usize, VD) * raw_pw * 2];
    const pc_dst = pc_stage.contents()[0..pc_bytes];
    @memset(pc_dst, 0);
    for (0..VD) |r| {
        @memcpy(
            pc_dst[r * vis_patch_pad * 2 ..][0 .. raw_pw * 2],
            pc_src[r * raw_pw * 2 ..][0 .. raw_pw * 2],
        );
    }
    const pc_priv = try packer.owned.allocBuf(device, pc_bytes);
    try packer.staging.append(packer.gpa, pc_stage);
    pc_stage_owned = false;
    try packer.blits.append(packer.gpa, .{
        .src = .{ .buf = pc_stage, .off = 0 },
        .dst = .{ .buf = pc_priv, .off = 0 },
        .bytes = pc_bytes,
    });

    const ln_pre = try packer.copyPrivate(try src.get("vision_encoder.ln_pre.weight", .bf16, &.{VD}));
    const vlayers = try gpa.alloc(VisionLayerWeights, vc.layers);
    errdefer gpa.free(vlayers);

    var b: [128]u8 = undefined;
    for (0..vc.layers) |li| {
        const wq = try src.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wq.weight", .{li}), .bf16, &.{ VD, VD });
        const wk = try src.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wk.weight", .{li}), .bf16, &.{ VD, VD });
        const wv = try src.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wv.weight", .{li}), .bf16, &.{ VD, VD });
        const w1 = try src.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w1.weight", .{li}), .bf16, &.{ VI, VD });
        const w3 = try src.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w3.weight", .{li}), .bf16, &.{ VI, VD });
        vlayers[li] = .{
            .attn_norm = try packer.copyPrivate(try src.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention_norm.weight", .{li}), .bf16, &.{VD})),
            .wqkv = try packer.fused(&.{ wq, wk, wv }, VD),
            .wo = try packer.one(try src.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wo.weight", .{li}), .bf16, &.{ VD, VD })),
            .ffn_norm = try packer.copyPrivate(try src.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.ffn_norm.weight", .{li}), .bf16, &.{VD})),
            .w13 = try packer.fused(&.{ w1, w3 }, VD),
            .w2 = try packer.one(try src.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w2.weight", .{li}), .bf16, &.{ VD, VI })),
        };
    }

    const pre_proj: ?Ref = if (vc.pre_proj_norm)
        try packer.copyPrivate(try src.get("pre_mm_projector_norm.weight", .bf16, &.{VD}))
    else
        null;
    const merger = try packer.one(try src.get("patch_merger.merging_layer.weight", .bf16, &.{ VD, VD * 4 }));
    const a_in = try packer.one(try src.get("vision_language_adapter.w_in.weight", .bf16, &.{ H, VD }));
    const a_out = try packer.one(try src.get("vision_language_adapter.w_out.weight", .bf16, &.{ H, H }));
    return .{
        .patch_conv = .{ .w = .{ .buf = pc_priv }, .N = VD, .K = vis_patch_pad },
        .ln_pre = ln_pre,
        .layers = vlayers,
        .pre_proj_norm = pre_proj,
        .patch_merger = merger,
        .adapter_in = a_in,
        .adapter_out = a_out,
    };
}

pub fn encodeSlotImages(
    a: std.mem.Allocator,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    c: *const Config,
    vw: *const VisionWeights,
    vs: *VisScratch,
    vemb: mtl.Buffer,
    vis_spans: *std.ArrayList(VisSpan),
    vis_image_tokens: u32,
    healthy: *std.atomic.Value(bool),
    imgs: []const lanes.stream.Image,
    prompt_len: usize,
    skip_before: u32,
) !void {
    const vc = &(c.vision orelse return error.NemochonkTextOnly);
    vis_spans.clearRetainingCapacity();
    const raw_pw: usize = 3 * @as(usize, vc.patch) * vc.patch;
    var emb_cursor: u32 = 0;
    var cur_base: u32 = 0;
    var cur_off: u32 = 0;
    var cur_total: u32 = 0;
    var skip_cur = false;
    var last_end: usize = 0;
    for (imgs, 0..) |im, idx| {
        if (im.at < last_end or im.at > prompt_len or im.tokens > prompt_len - im.at) return error.BadImageSpan;
        last_end = @as(usize, im.at) + im.tokens;
        if (im.pixels.len > 0) {
            if (cur_off != cur_total) return error.BadImageSpan;
            if (im.gh < 2 or im.gw < 2 or (im.gh & 1) != 0 or (im.gw & 1) != 0 or im.gh > 110 or im.gw > 110) return error.BadImagePatches;
            const n_patches: u32 = im.gh * im.gw;
            if (n_patches > vs.cap_patches or im.pixels.len != @as(usize, n_patches) * raw_pw) return error.BadImagePatches;
            const total_tok: u32 = (im.gh / 2) * (im.gw / 2);
            var img_end: usize = last_end;
            for (imgs[idx + 1 ..]) |nxt| {
                if (nxt.pixels.len > 0) break;
                img_end = @max(img_end, @as(usize, nxt.at) + nxt.tokens);
            }
            skip_cur = (img_end <= skip_before);
            if (!skip_cur) {
                if (emb_cursor + total_tok > vis_image_tokens) return error.ImageTokensExceeded;
                try encodeVisionImage(queue, k, c, vc, vw, vs, vemb, emb_cursor, im.pixels, im.gh, im.gw, healthy);
                cur_base = emb_cursor;
                emb_cursor += total_tok;
            }
            cur_off = 0;
            cur_total = total_tok;
        }
        if (cur_off + im.tokens > cur_total) return error.BadImageSpan;
        if (!skip_cur) try vis_spans.append(a, .{ .at = im.at, .tokens = im.tokens, .src_off = cur_base + cur_off });
        cur_off += im.tokens;
    }
    if (cur_off != cur_total) return error.BadImageSpan;
}

pub fn encodeVisionImage(
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    c: *const Config,
    vc: *const VisionConfig,
    vw: *const VisionWeights,
    vs: *VisScratch,
    dst: mtl.Buffer,
    dst_tok_off: u32,
    pixels: []const f32,
    gh: u32,
    gw: u32,
    healthy: *std.atomic.Value(bool),
) !void {
    const N: u32 = gh * gw;
    const tokens: u32 = (gh / 2) * (gw / 2);
    const VD: u32 = vc.hidden;
    const VI: u32 = vc.intermediate;
    const H: u32 = vc.heads;
    const D: u32 = c.hidden;
    const raw_pw: usize = 3 * @as(usize, vc.patch) * vc.patch;
    const pad_pw: usize = vis_patch_pad;
    const p_dst = vs.pixels.slice(u16, @as(usize, N) * pad_pw);
    for (0..N) |r| {
        const srow = pixels[r * raw_pw .. (r + 1) * raw_pw];
        const drow = p_dst[r * pad_pw .. (r + 1) * pad_pw];
        for (0..raw_pw) |j| drow[j] = f32ToBf16(srow[j]);
        @memset(drow[raw_pw..pad_pw], 0);
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);

    // patch_conv + ln_pre
    k.dense(e, .{ .buf = vs.pixels }, vw.patch_conv, .{ .buf = vs.norm }, false, .{
        .K = vis_patch_pad,
        .N = VD,
        .rows = N,
        .x_stride = vis_patch_pad,
        .y_stride = VD,
    });
    e.barrier();
    visRmsNorm(k, e, .{ .buf = vs.norm }, vw.ln_pre, .{ .buf = vs.x }, N, VD, c.norm_eps);
    e.barrier();

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(vc.head_dim)));
    for (vw.layers) |*vl| {
        visRmsNorm(k, e, .{ .buf = vs.x }, vl.attn_norm, .{ .buf = vs.norm }, N, VD, c.norm_eps);
        e.barrier();
        k.dense(e, .{ .buf = vs.norm }, vl.wqkv, .{ .buf = vs.work }, false, .{
            .K = VD,
            .N = 3 * VD,
            .rows = N,
            .x_stride = VD,
            .y_stride = 3 * VD,
        });
        e.barrier();
        visRope2dPack(k, e, .{ .buf = vs.work }, .{ .buf = vs.qh }, .{ .buf = vs.kh }, .{ .buf = vs.vh }, N, H, gw, vc.rope_theta);
        e.barrier();
        visAttn(k, e, .{ .buf = vs.qh }, .{ .buf = vs.kh }, .{ .buf = vs.vh }, .{ .buf = vs.ao }, N, H, attn_scale);
        e.barrier();
        k.dense(e, .{ .buf = vs.ao }, vl.wo, .{ .buf = vs.work }, false, .{
            .K = VD,
            .N = VD,
            .rows = N,
            .x_stride = VD,
            .y_stride = VD,
        });
        e.barrier();
        visAddRmsNorm(k, e, .{ .buf = vs.x }, .{ .buf = vs.work }, vl.ffn_norm, .{ .buf = vs.norm }, N, VD, c.norm_eps);
        e.barrier();
        k.dense(e, .{ .buf = vs.norm }, vl.w13, .{ .buf = vs.work }, false, .{
            .K = VD,
            .N = 2 * VI,
            .rows = N,
            .x_stride = VD,
            .y_stride = 2 * VI,
        });
        e.barrier();
        visSwiglu(k, e, .{ .buf = vs.work }, .{ .buf = vs.mid }, N, VI);
        e.barrier();
        k.dense(e, .{ .buf = vs.mid }, vl.w2, .{ .buf = vs.ao }, false, .{
            .K = VI,
            .N = VD,
            .rows = N,
            .x_stride = VI,
            .y_stride = VD,
        });
        e.barrier();
        visAddInplace(k, e, .{ .buf = vs.x }, .{ .buf = vs.ao }, N, VD);
        e.barrier();
    }

    // pre_mm_projector_norm -> 2x2 channel-first patch_merger -> adapter_in -> gelu_tanh -> adapter_out
    const proj_in: mtl.Buffer = if (vw.pre_proj_norm) |pn| blk: {
        visRmsNorm(k, e, .{ .buf = vs.x }, pn, .{ .buf = vs.norm }, N, VD, c.norm_eps);
        e.barrier();
        break :blk vs.norm;
    } else vs.x;
    visPatchMerge(k, e, .{ .buf = proj_in }, .{ .buf = vs.work }, gh, gw, VD);
    e.barrier();
    k.dense(e, .{ .buf = vs.work }, vw.patch_merger, .{ .buf = vs.ao }, false, .{
        .K = VD * 4,
        .N = VD,
        .rows = tokens,
        .x_stride = VD * 4,
        .y_stride = VD,
    });
    e.barrier();
    k.dense(e, .{ .buf = vs.ao }, vw.adapter_in, .{ .buf = vs.mid }, false, .{
        .K = VD,
        .N = D,
        .rows = tokens,
        .x_stride = VD,
        .y_stride = D,
    });
    e.barrier();
    visGeluTanh(k, e, .{ .buf = vs.mid }, (tokens * D) / 4);
    e.barrier();
    k.dense(e, .{ .buf = vs.mid }, vw.adapter_out, .{ .buf = dst, .off = @as(usize, dst_tok_off) * D * 2 }, false, .{
        .K = D,
        .N = D,
        .rows = tokens,
        .x_stride = D,
        .y_stride = D,
    });

    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("nemochonk: vision encoder command buffer failed: {s}", .{msg});
        healthy.store(false, .release);
        return error.NemochonkGpuFailed;
    }
}

pub fn scatterSpans(
    k: *const kernels.Kernels,
    e: mtl.ComputeEncoder,
    streams: Ref,
    vis: ScatterOpts,
    rows: u32,
    D: u32,
) bool {
    const vemb = vis.emb orelse return false;
    if (vis.spans.len == 0) return false;
    const chunk_end = vis.chunk_start + rows;
    var any = false;
    for (vis.spans) |sp| {
        const s_beg = @max(vis.chunk_start, sp.at);
        const s_end = @min(chunk_end, sp.at + sp.tokens);
        if (s_end <= s_beg) continue;
        const count = s_end - s_beg;
        e.setPipeline(k.vis.scatter_vis_wide);
        e.setBuffer(vemb, 0, 0);
        e.setBuffer(streams.buf, streams.off, 1);
        e.setValue(ScatterVisArgs{
            .count = count,
            .D = D,
            .dst_off = s_beg - vis.chunk_start,
            .src_off = sp.src_off + (s_beg - sp.at),
        }, 2);
        e.dispatchGroups(mtl.Size.of((D / 8 + 255) / 256, count, 1), mtl.Size.of(256, 1, 1));
        any = true;
    }
    return any;
}

fn visRmsNorm(k: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, rows: u32, D: u32, eps: f32) void {
    e.setPipeline(k.vis.vis_rmsnorm);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setValue(VisNormArgs{ .rows = rows, .D = D, .eps = eps }, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn visAddRmsNorm(k: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, upd: Ref, w: Ref, y: Ref, rows: u32, D: u32, eps: f32) void {
    e.setPipeline(k.vis.vis_add_rmsnorm);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(upd.buf, upd.off, 1);
    e.setBuffer(w.buf, w.off, 2);
    e.setBuffer(y.buf, y.off, 3);
    e.setValue(VisNormArgs{ .rows = rows, .D = D, .eps = eps }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn visAddInplace(k: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, upd: Ref, rows: u32, D: u32) void {
    e.setPipeline(k.vis.vis_add_inplace);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(upd.buf, upd.off, 1);
    e.setValue(VisAddArgs{ .rows = rows, .D = D }, 2);
    e.dispatchGroups(mtl.Size.of((D / 4 + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
}

fn visRope2dPack(k: *const kernels.Kernels, e: mtl.ComputeEncoder, qkv: Ref, qh: Ref, kh: Ref, vh: Ref, N: u32, H: u32, gw: u32, theta: f32) void {
    e.setPipeline(k.vis.vis_rope2d_pack);
    e.setBuffer(qkv.buf, qkv.off, 0);
    e.setBuffer(qh.buf, qh.off, 1);
    e.setBuffer(kh.buf, kh.off, 2);
    e.setBuffer(vh.buf, vh.off, 3);
    e.setValue(VisRopeArgs{ .N = N, .H = H, .gw = gw, .half_mode = 0, .theta = theta }, 4);
    e.dispatchGroups(mtl.Size.of(N, H, 1), mtl.Size.of(64, 1, 1));
}

fn visAttn(k: *const kernels.Kernels, e: mtl.ComputeEncoder, qh: Ref, kh: Ref, vh: Ref, out: Ref, N: u32, H: u32, scale: f32) void {
    if (k.vis.vis_attn_nax) |p| if (N >= 16) {
        e.setPipeline(p);
        e.setBuffer(qh.buf, qh.off, 0);
        e.setBuffer(kh.buf, kh.off, 1);
        e.setBuffer(vh.buf, vh.off, 2);
        e.setBuffer(out.buf, out.off, 3);
        e.setValue(VisAttnArgs{ .N = N, .H = H, .scale = scale }, 4);
        e.dispatchGroups(mtl.Size.of((N + 63) / 64, H, 1), mtl.Size.of(128, 1, 1));
        return;
    };
    e.setPipeline(k.vis.vis_attn);
    e.setBuffer(qh.buf, qh.off, 0);
    e.setBuffer(kh.buf, kh.off, 1);
    e.setBuffer(vh.buf, vh.off, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.setValue(VisAttnArgs{ .N = N, .H = H, .scale = scale }, 4);
    e.dispatchGroups(mtl.Size.of((H + 3) / 4, N, 1), mtl.Size.of(128, 1, 1));
}

fn visSwiglu(k: *const kernels.Kernels, e: mtl.ComputeEncoder, gate_up: Ref, out: Ref, N: u32, I: u32) void {
    e.setPipeline(k.vis.vis_swiglu);
    e.setBuffer(gate_up.buf, gate_up.off, 0);
    e.setBuffer(out.buf, out.off, 1);
    e.setValue(VisSwigluArgs{ .N = N, .I = I }, 2);
    e.dispatchGroups(mtl.Size.of((I / 4 + 255) / 256, N, 1), mtl.Size.of(256, 1, 1));
}

fn visPatchMerge(k: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, out: Ref, gh: u32, gw: u32, D: u32) void {
    const tokens = (gh / 2) * (gw / 2);
    e.setPipeline(k.vis.vis_patch_merge);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(out.buf, out.off, 1);
    e.setValue(VisMergeArgs{ .gh = gh, .gw = gw, .D = D }, 2);
    e.dispatchGroups(mtl.Size.of((D * 4 + 255) / 256, tokens, 1), mtl.Size.of(256, 1, 1));
}

fn visGeluTanh(k: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, total4: u32) void {
    e.setPipeline(k.vis.vis_gelu_tanh);
    e.setBuffer(x.buf, x.off, 0);
    e.setValue(VisGeluArgs{ .total4 = total4 }, 1);
    e.dispatchGroups(mtl.Size.of((total4 + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @intCast((u >> 16) | 0x0040);
    const r = u +% 0x7FFF +% ((u >> 16) & 1);
    return @intCast(r >> 16);
}
