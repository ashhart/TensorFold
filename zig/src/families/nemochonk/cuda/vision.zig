// Pixtral 30-layer ViT vision encoder weights, lazy scratch, and CUDA SM12.1 forward pass for NemoChonk.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const config = @import("../config.zig");
const shards_mod = @import("shards.zig");
const kernels = @import("kernels.zig");
const vk = @import("vision_kernels.zig");
const geom = @import("vision_geometry.zig");
const wt = @import("weight_types.zig");

const Driver = cuda.Driver;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const HostBuffer = cuda.HostBuffer;
const Config = config.Config;
const VisionConfig = config.VisionConfig;
const Shards = shards_mod.Shards;
const Owned = wt.Owned;
const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;

pub const VisSpan = vk.VisSpan;
pub const ScatterOpts = vk.ScatterOpts;
pub const vis_head_dim = geom.vis_head_dim;
pub const vis_max_norm_dim = geom.vis_max_norm_dim;
pub const vis_patch_pad = geom.vis_patch_pad;
pub const max_vis_patches = geom.max_vis_patches;
pub const validateTower = geom.validateTower;
pub const validateGeometry = geom.validateGeometry;

pub const VisionLayerWeights = struct {
    attn_norm: Ref,
    wqkv: DenseWeight,
    wo: DenseWeight,
    ffn_norm: Ref,
    w13: DenseWeight,
    w2: DenseWeight,
};

pub const VisionWeights = struct {
    patch_conv: DenseWeight, // [VD, vis_patch_pad] BF16
    ln_pre: Ref,
    layers: []VisionLayerWeights,
    pre_proj_norm: ?Ref = null,
    patch_merger: DenseWeight,
    adapter_in: DenseWeight,
    adapter_out: DenseWeight,

    pub fn deinit(vw: *VisionWeights, gpa: std.mem.Allocator) void {
        gpa.free(vw.layers);
    }
};

pub const VisScratch = struct {
    d: *const Driver,
    cap_patches: u32,
    slab: DeviceBuffer,
    pixels: DeviceBuffer,
    x: DeviceBuffer,
    norm: DeviceBuffer,
    qh: DeviceBuffer,
    kh: DeviceBuffer,
    vh: DeviceBuffer,
    ao: DeviceBuffer,
    work: DeviceBuffer,
    mid: DeviceBuffer,
    h_pixels: HostBuffer,
    bytes: u64 = 0,

    pub fn bytesNeeded(vc: *const VisionConfig, hidden: u32, cap_patches: u32) !usize {
        return (try geom.scratchLayout(vc, hidden, cap_patches)).total;
    }

    pub fn init(d: *const Driver, vc: *const VisionConfig, hidden: u32, cap_patches: u32) !VisScratch {
        const l = try geom.scratchLayout(vc, hidden, cap_patches);
        var slab = try DeviceBuffer.alloc(d, l.total);
        errdefer slab.free();
        var h_pixels = try HostBuffer.alloc(d, l.specs[0]);
        errdefer h_pixels.free();
        const mk = struct {
            fn f(drv: *const Driver, base: u64, off: usize, sz: usize) DeviceBuffer {
                return .{ .d = drv, .ptr = base + off, .len = sz, .borrowed = true };
            }
        }.f;
        return .{
            .d = d,
            .cap_patches = @intCast(l.n),
            .slab = slab,
            .pixels = mk(d, slab.ptr, l.offs[0], l.specs[0]),
            .x = mk(d, slab.ptr, l.offs[1], l.specs[1]),
            .norm = mk(d, slab.ptr, l.offs[2], l.specs[2]),
            .qh = mk(d, slab.ptr, l.offs[3], l.specs[3]),
            .kh = mk(d, slab.ptr, l.offs[4], l.specs[4]),
            .vh = mk(d, slab.ptr, l.offs[5], l.specs[5]),
            .ao = mk(d, slab.ptr, l.offs[6], l.specs[6]),
            .work = mk(d, slab.ptr, l.offs[7], l.specs[7]),
            .mid = mk(d, slab.ptr, l.offs[8], l.specs[8]),
            .h_pixels = h_pixels,
            .bytes = l.total,
        };
    }

    pub fn deinit(s: *VisScratch) void {
        s.h_pixels.free();
        if (!s.slab.borrowed) s.slab.free();
    }
};

pub const VisionRuntime = struct {
    a: std.mem.Allocator,
    d: *const Driver,
    image_tokens: u32,
    emb: []DeviceBuffer,
    spans: []std.ArrayList(VisSpan),
    encoded: []bool,
    scratch: ?VisScratch = null,

    pub fn init(a: std.mem.Allocator, d: *const Driver, streams: u32, hidden: u32, image_tokens: u32) !VisionRuntime {
        if (streams == 0 or streams > 8 or hidden == 0 or (hidden % 8) != 0 or hidden > geom.vis_max_decoder_hidden or image_tokens == 0) {
            return error.UnsupportedNemochonkVisionGeometry;
        }
        const row_bytes = std.math.mul(usize, hidden, 2) catch return error.UnsupportedNemochonkVisionGeometry;
        const per_slot = std.math.mul(usize, image_tokens, row_bytes) catch return error.UnsupportedNemochonkVisionGeometry;
        const emb = try a.alloc(DeviceBuffer, streams);
        errdefer a.free(emb);
        var built: usize = 0;
        errdefer for (emb[0..built]) |*b| b.free();
        for (emb) |*b| {
            b.* = try DeviceBuffer.alloc(d, @max(per_slot, 64));
            built += 1;
        }
        const spans = try a.alloc(std.ArrayList(VisSpan), streams);
        errdefer a.free(spans);
        for (spans) |*sp| sp.* = .empty;
        const encoded = try a.alloc(bool, streams);
        errdefer a.free(encoded);
        @memset(encoded, false);
        return .{ .a = a, .d = d, .image_tokens = image_tokens, .emb = emb, .spans = spans, .encoded = encoded };
    }

    pub fn deinit(vr: *VisionRuntime) void {
        if (vr.scratch) |*vs| {
            vs.deinit();
            vr.scratch = null;
        }
        for (vr.spans) |*sp| sp.deinit(vr.a);
        vr.a.free(vr.spans);
        for (vr.emb) |*b| b.free();
        vr.a.free(vr.emb);
        vr.a.free(vr.encoded);
    }

    pub fn scratchCovers(cur_cap: u32, need_patches: u32) bool {
        return cur_cap >= need_patches;
    }

    fn ensureScratch(vr: *VisionRuntime, vc: *const VisionConfig, hidden: u32, need_patches: u32) !*VisScratch {
        if (vr.scratch) |*cur| {
            if (scratchCovers(cur.cap_patches, need_patches)) return cur;
            cur.deinit();
            vr.scratch = null;
        }
        vr.scratch = try VisScratch.init(vr.d, vc, hidden, need_patches);
        return &vr.scratch.?;
    }

    pub fn resetSlot(vr: *VisionRuntime, slot: u32) void {
        vr.spans[slot].clearRetainingCapacity();
        vr.encoded[slot] = false;
    }

    pub fn prepareSlot(
        vr: *VisionRuntime,
        stream: Stream,
        k: *const kernels.Kernels,
        c: *const Config,
        vw: *const VisionWeights,
        slot: u32,
        imgs: []const lanes.stream.Image,
        prompt_len: usize,
        skip_before: u32,
    ) !void {
        if (vr.encoded[slot] or imgs.len == 0) return;
        const vc = &(c.vision orelse return error.NemochonkTextOnly);
        try geom.validateGeometry(c, vc);
        var max_p: u32 = 4;
        for (imgs) |im| if (im.pixels.len > 0) {
            const grid = try geom.checkImageGrid(im.gh, im.gw, max_vis_patches, im.pixels.len);
            max_p = @max(max_p, grid.patches);
        };
        const vs = try vr.ensureScratch(vc, c.hidden, @min(max_p, max_vis_patches));
        _ = try encodeSlotImages(vr.a, stream, k, c, vw, vs, vr.emb[slot], &vr.spans[slot], vr.image_tokens, imgs, prompt_len, skip_before);
        vr.encoded[slot] = true;
    }

    pub fn scatterOpts(vr: *const VisionRuntime, slot: u32, chunk_start: u32) ScatterOpts {
        if (vr.spans[slot].items.len == 0) return .{};
        return .{ .emb = vr.emb[slot], .spans = vr.spans[slot].items, .chunk_start = chunk_start };
    }
};

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn loadBf16Tensor(gpa: std.mem.Allocator, d: *const Driver, stream: Stream, shards: *const Shards, owned: *Owned, h_stage: HostBuffer, loc: shards_mod.TensorLoc) !Ref {
    const sl = try owned.allocSlice(loc.bytes);
    const tmp = try gpa.alloc(u8, loc.bytes);
    defer gpa.free(tmp);
    try shards.readRange(loc.shard, loc.offset, tmp);
    var done: usize = 0;
    while (done < loc.bytes) {
        const ch = @min(h_stage.bytes.len, loc.bytes - done);
        if (done > 0) try stream.synchronize();
        @memcpy(h_stage.bytes[0..ch], tmp[done..][0..ch]);
        try d.check(d.api.cuMemcpyHtoDAsync_v2(sl.ptr + done, h_stage.bytes.ptr, ch, stream.handle), "cuMemcpyHtoDAsync");
        done += ch;
    }
    try stream.synchronize();
    return .{ .ptr = sl.ptr };
}

fn loadFusedBf16(gpa: std.mem.Allocator, d: *const Driver, stream: Stream, shards: *const Shards, owned: *Owned, h_stage: HostBuffer, locs: []const shards_mod.TensorLoc, K: u32) !DenseWeight {
    var total_N: u32 = 0;
    for (locs) |l| total_N += l.shape[0];
    const total_bytes = @as(usize, total_N) * K * 2;
    const sl = try owned.allocSlice(total_bytes);
    const tmp = try gpa.alloc(u8, total_bytes);
    defer gpa.free(tmp);
    var off: usize = 0;
    for (locs) |l| {
        try shards.readRange(l.shard, l.offset, tmp[off..][0..l.bytes]);
        off += l.bytes;
    }
    var done: usize = 0;
    while (done < total_bytes) {
        const ch = @min(h_stage.bytes.len, total_bytes - done);
        if (done > 0) try stream.synchronize();
        @memcpy(h_stage.bytes[0..ch], tmp[done..][0..ch]);
        try d.check(d.api.cuMemcpyHtoDAsync_v2(sl.ptr + done, h_stage.bytes.ptr, ch, stream.handle), "cuMemcpyHtoDAsync");
        done += ch;
    }
    try stream.synchronize();
    return .{ .bf16 = .{ .w = .{ .ptr = sl.ptr }, .N = total_N, .K = K } };
}

pub fn loadWeights(
    gpa: std.mem.Allocator,
    d: *const Driver,
    stream: Stream,
    c: *const Config,
    vc: *const VisionConfig,
    shards: *const Shards,
    owned: *Owned,
    h_stage: HostBuffer,
) !VisionWeights {
    try geom.validateGeometry(c, vc);
    const VD = vc.hidden;
    const VI = vc.intermediate;
    const H = c.hidden;
    const raw_pw: usize = geom.vis_patch_raw;

    // Pad patch_conv [VD, 3, 14, 14] -> [VD, vis_patch_pad=640] BF16 for cuBLAS Tensor Core GEMM.
    const pc_loc = try shards.get("vision_encoder.patch_conv.weight", .bf16, &.{ VD, 3, vc.patch, vc.patch });
    const pc_raw = try gpa.alloc(u8, pc_loc.bytes);
    defer gpa.free(pc_raw);
    try shards.readRange(pc_loc.shard, pc_loc.offset, pc_raw);
    const pc_bytes = @as(usize, VD) * vis_patch_pad * 2;
    const pc_pad = try gpa.alloc(u8, pc_bytes);
    defer gpa.free(pc_pad);
    @memset(pc_pad, 0);
    for (0..VD) |r| {
        @memcpy(pc_pad[r * vis_patch_pad * 2 ..][0 .. raw_pw * 2], pc_raw[r * raw_pw * 2 ..][0 .. raw_pw * 2]);
    }
    const pc_sl = try owned.allocSlice(pc_bytes);
    try d.check(d.api.cuMemcpyHtoDAsync_v2(pc_sl.ptr, pc_pad.ptr, pc_bytes, stream.handle), "cuMemcpyHtoDAsync");
    try stream.synchronize();

    const ln_pre = try loadBf16Tensor(gpa, d, stream, shards, owned, h_stage, try shards.get("vision_encoder.ln_pre.weight", .bf16, &.{VD}));
    const vlayers = try gpa.alloc(VisionLayerWeights, vc.layers);
    errdefer gpa.free(vlayers);

    var b: [160]u8 = undefined;
    for (0..vc.layers) |li| {
        const wq = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wq.weight", .{li}), .bf16, &.{ VD, VD });
        const wk = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wk.weight", .{li}), .bf16, &.{ VD, VD });
        const wv = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wv.weight", .{li}), .bf16, &.{ VD, VD });
        const wo = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wo.weight", .{li}), .bf16, &.{ VD, VD });
        const w1 = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w1.weight", .{li}), .bf16, &.{ VI, VD });
        const w3 = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w3.weight", .{li}), .bf16, &.{ VI, VD });
        const w2 = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w2.weight", .{li}), .bf16, &.{ VD, VI });
        vlayers[li] = .{
            .attn_norm = try loadBf16Tensor(gpa, d, stream, shards, owned, h_stage, try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention_norm.weight", .{li}), .bf16, &.{VD})),
            .wqkv = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{ wq, wk, wv }, VD),
            .wo = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{wo}, VD),
            .ffn_norm = try loadBf16Tensor(gpa, d, stream, shards, owned, h_stage, try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.ffn_norm.weight", .{li}), .bf16, &.{VD})),
            .w13 = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{ w1, w3 }, VD),
            .w2 = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{w2}, VI),
        };
    }

    const pre_proj: ?Ref = if (vc.pre_proj_norm)
        try loadBf16Tensor(gpa, d, stream, shards, owned, h_stage, try shards.get("pre_mm_projector_norm.weight", .bf16, &.{VD}))
    else
        null;
    const merger = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{try shards.get("patch_merger.merging_layer.weight", .bf16, &.{ VD, VD * 4 })}, VD * 4);
    const a_in = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{try shards.get("vision_language_adapter.w_in.weight", .bf16, &.{ H, VD })}, VD);
    const a_out = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{try shards.get("vision_language_adapter.w_out.weight", .bf16, &.{ H, H })}, H);

    return .{
        .patch_conv = .{ .bf16 = .{ .w = .{ .ptr = pc_sl.ptr }, .N = VD, .K = vis_patch_pad } },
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
    s: Stream,
    k: *const kernels.Kernels,
    c: *const Config,
    vw: *const VisionWeights,
    vs: *VisScratch,
    vemb: DeviceBuffer,
    vis_spans: *std.ArrayList(VisSpan),
    vis_image_tokens: u32,
    imgs: []const lanes.stream.Image,
    prompt_len: usize,
    skip_before: u32,
) !u32 {
    const vc = &(c.vision orelse return error.NemochonkTextOnly);
    try geom.validateGeometry(c, vc);
    vis_spans.clearRetainingCapacity();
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
            const grid = try geom.checkImageGrid(im.gh, im.gw, vs.cap_patches, im.pixels.len);
            const total_tok = grid.tokens;
            var img_end: usize = last_end;
            for (imgs[idx + 1 ..]) |nxt| {
                if (nxt.pixels.len > 0) break;
                img_end = @max(img_end, @as(usize, nxt.at) + nxt.tokens);
            }
            skip_cur = (img_end <= skip_before);
            if (!skip_cur) {
                const next_cursor = std.math.add(u32, emb_cursor, total_tok) catch return error.ImageTokensExceeded;
                if (next_cursor > vis_image_tokens) return error.ImageTokensExceeded;
                try encodeVisionImage(s, k, c, vc, vw, vs, vemb, emb_cursor, im.pixels, im.gh, im.gw);
                cur_base = emb_cursor;
                emb_cursor = next_cursor;
            }
            cur_off = 0;
            cur_total = total_tok;
        }
        const next_off = std.math.add(u32, cur_off, im.tokens) catch return error.BadImageSpan;
        if (next_off > cur_total) return error.BadImageSpan;
        if (!skip_cur) try vis_spans.append(a, .{ .at = im.at, .tokens = im.tokens, .src_off = cur_base + cur_off });
        cur_off = next_off;
    }
    if (cur_off != cur_total) return error.BadImageSpan;
    return emb_cursor;
}

pub fn encodeVisionImage(
    s: Stream,
    k: *const kernels.Kernels,
    c: *const Config,
    vc: *const VisionConfig,
    vw: *const VisionWeights,
    vs: *VisScratch,
    dst: DeviceBuffer,
    dst_tok_off: u32,
    pixels: []const f32,
    gh: u32,
    gw: u32,
) !void {
    try geom.validateGeometry(c, vc);
    const grid = try geom.checkImageGrid(gh, gw, vs.cap_patches, pixels.len);
    if (vw.layers.len != vc.layers) return error.UnsupportedNemochonkVisionGeometry;
    const N: u32 = grid.patches;
    const tokens: u32 = grid.tokens;
    const VD: u32 = vc.hidden;
    const VI: u32 = vc.intermediate;
    const H: u32 = vc.heads;
    const D: u32 = c.hidden;
    const raw_pw: usize = geom.vis_patch_raw;
    const pad_pw: usize = vis_patch_pad;
    const need_pix = @as(usize, N) * pad_pw * 2;
    const need_vd = @as(usize, N) * VD * 2;
    const need_work = @as(usize, N) * @max(3 * @as(usize, VD), 2 * @as(usize, VI)) * 2;
    const need_mid = @as(usize, N) * @max(@as(usize, VI), @as(usize, D)) * 2;
    if (vs.h_pixels.bytes.len < need_pix or vs.pixels.len < need_pix or vs.x.len < need_vd or vs.norm.len < need_vd or
        vs.qh.len < need_vd or vs.kh.len < need_vd or vs.vh.len < need_vd or vs.ao.len < need_vd or
        vs.work.len < need_work or vs.mid.len < need_mid) return error.BadImagePatches;
    const dst_end_tok = std.math.add(u32, dst_tok_off, tokens) catch return error.ImageTokensExceeded;
    const dst_need = std.math.mul(usize, dst_end_tok, @as(usize, D) * 2) catch return error.ImageTokensExceeded;
    if (dst.len < dst_need) return error.ImageTokensExceeded;
    const gelu_elems = std.math.mul(u32, tokens, D) catch return error.ImageTokensExceeded;
    const vf = &k.vis;

    const p_dst = vs.h_pixels.slice(u16)[0 .. @as(usize, N) * pad_pw];
    for (0..N) |r| {
        const srow = pixels[r * raw_pw .. (r + 1) * raw_pw];
        const drow = p_dst[r * pad_pw .. (r + 1) * pad_pw];
        for (0..raw_pw) |j| drow[j] = f32ToBf16(srow[j]);
        @memset(drow[raw_pw..pad_pw], 0);
    }
    try vs.d.check(vs.d.api.cuMemcpyHtoDAsync_v2(vs.pixels.ptr, p_dst.ptr, @as(usize, N) * pad_pw * 2, s.handle), "cuMemcpyHtoDAsync");

    try k.dense(s, Ref.fromBuf(vs.pixels), vw.patch_conv, Ref.fromBuf(vs.norm), false, .{
        .K = vis_patch_pad,
        .N = VD,
        .rows = N,
        .x_stride = vis_patch_pad,
        .y_stride = VD,
    });
    try vf.rmsNorm(s, Ref.fromBuf(vs.norm), vw.ln_pre, Ref.fromBuf(vs.x), N, VD, c.norm_eps);

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(vc.head_dim)));
    for (vw.layers) |*vl| {
        try vf.rmsNorm(s, Ref.fromBuf(vs.x), vl.attn_norm, Ref.fromBuf(vs.norm), N, VD, c.norm_eps);
        try k.dense(s, Ref.fromBuf(vs.norm), vl.wqkv, Ref.fromBuf(vs.work), false, .{
            .K = VD,
            .N = 3 * VD,
            .rows = N,
            .x_stride = VD,
            .y_stride = 3 * VD,
        });
        try vf.rope2dPack(s, Ref.fromBuf(vs.work), Ref.fromBuf(vs.qh), Ref.fromBuf(vs.kh), Ref.fromBuf(vs.vh), N, H, gw, vc.rope_theta);
        try vf.attn(s, Ref.fromBuf(vs.qh), Ref.fromBuf(vs.kh), Ref.fromBuf(vs.vh), Ref.fromBuf(vs.ao), N, H, attn_scale);
        try k.dense(s, Ref.fromBuf(vs.ao), vl.wo, Ref.fromBuf(vs.work), false, .{
            .K = VD,
            .N = VD,
            .rows = N,
            .x_stride = VD,
            .y_stride = VD,
        });
        try vf.addRmsNorm(s, Ref.fromBuf(vs.x), Ref.fromBuf(vs.work), vl.ffn_norm, Ref.fromBuf(vs.norm), N, VD, c.norm_eps);
        try k.dense(s, Ref.fromBuf(vs.norm), vl.w13, Ref.fromBuf(vs.work), false, .{
            .K = VD,
            .N = 2 * VI,
            .rows = N,
            .x_stride = VD,
            .y_stride = 2 * VI,
        });
        try vf.swiglu(s, Ref.fromBuf(vs.work), Ref.fromBuf(vs.mid), N, VI);
        try k.dense(s, Ref.fromBuf(vs.mid), vl.w2, Ref.fromBuf(vs.ao), false, .{
            .K = VI,
            .N = VD,
            .rows = N,
            .x_stride = VI,
            .y_stride = VD,
        });
        try vf.addInplace(s, Ref.fromBuf(vs.x), Ref.fromBuf(vs.ao), N, VD);
    }

    const proj_in: Ref = if (vw.pre_proj_norm) |pn| blk: {
        try vf.rmsNorm(s, Ref.fromBuf(vs.x), pn, Ref.fromBuf(vs.norm), N, VD, c.norm_eps);
        break :blk Ref.fromBuf(vs.norm);
    } else Ref.fromBuf(vs.x);
    try vf.patchMerge(s, proj_in, Ref.fromBuf(vs.work), gh, gw, VD);
    try k.dense(s, Ref.fromBuf(vs.work), vw.patch_merger, Ref.fromBuf(vs.ao), false, .{
        .K = VD * 4,
        .N = VD,
        .rows = tokens,
        .x_stride = VD * 4,
        .y_stride = VD,
    });
    try k.dense(s, Ref.fromBuf(vs.ao), vw.adapter_in, Ref.fromBuf(vs.mid), false, .{
        .K = VD,
        .N = D,
        .rows = tokens,
        .x_stride = VD,
        .y_stride = D,
    });
    try vf.geluTanh(s, Ref.fromBuf(vs.mid), gelu_elems / 4);
    try k.dense(s, Ref.fromBuf(vs.mid), vw.adapter_out, Ref.fromBuf(dst).at(@as(usize, dst_tok_off) * D * 2), false, .{
        .K = D,
        .N = D,
        .rows = tokens,
        .x_stride = D,
        .y_stride = D,
    });
    try s.synchronize();
}

pub fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @intCast((u >> 16) | 0x0040);
    const r = u +% 0x7FFF +% ((u >> 16) & 1);
    return @intCast(r >> 16);
}

test "VisScratch byte budget, scratch reuse predicate, and bf16 conversion" {
    const t = std.testing;
    const vc = VisionConfig{};
    const sz = try VisScratch.bytesNeeded(&vc, 3072, 1024);
    try t.expect(sz > 0 and sz % 256 == 0);
    try t.expect(VisionRuntime.scratchCovers(256, 64));
    try t.expect(VisionRuntime.scratchCovers(256, 256));
    try t.expect(!VisionRuntime.scratchCovers(256, 257));
    try t.expectEqual(@as(u16, 0x3F80), f32ToBf16(1.0));
    try t.expectEqual(@as(u16, 0xBF80), f32ToBf16(-1.0));
    try t.expectEqual(@as(u16, 0x0000), f32ToBf16(0.0));
}
