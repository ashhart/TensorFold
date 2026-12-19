//! MRT3 Metal weight loader: safetensors (F32->BF16 transpose for Depthformer, F32 for SpectroStream) + synthetic.
const std = @import("std");
const st = @import("core").safetensors;
const cfg = @import("../config.zig");
const names = @import("../names.zig");
const ref = @import("../reference.zig");
const gpu = @import("gpu.zig");

const Gpu = gpu.Gpu;

pub const AttnWeights = struct {
    pre_norm: u64,
    post_norm: u64,
    q_proj: u64,
    k_proj: u64,
    v_proj: u64,
    o_proj: u64,
    sinks: ?u64 = null,
};

pub const FfnWeights = struct {
    pre_norm: u64,
    post_norm: u64,
    w1: u64,
    b1: u64,
    w2: u64,
    b2: u64,
};

pub const LayerWeights = struct {
    self_attn: AttnWeights,
    cross_attn: ?AttnWeights = null,
    ffn: FfnWeights,
};

pub const DepthformerWeights = struct {
    c: cfg.Config,
    mulan_embed: u64,
    mulan_adapter: u64,
    regular_embed: u64,
    encoder_ln_scale: u64,
    encoder_ln_bias: u64,
    decoder_embed: u64,
    depth_adapter: u64,
    depth_ln_scale: u64,
    depth_ln_bias: u64,
    to_logits_w: u64,
    to_logits_b: u64,
    encoder: []LayerWeights,
    temporal: []LayerWeights,
    depth: []LayerWeights,
    total_bytes: usize = 0,

    pub fn deinit(self: *DepthformerWeights, gpa: std.mem.Allocator) void {
        gpa.free(self.encoder);
        gpa.free(self.temporal);
        gpa.free(self.depth);
    }
};

pub const ConvPair = struct { w: u64, b: u64 };

pub const SpectroStreamWeights = struct {
    enc: [24]ConvPair, // 48 encoder tensors paired (kernel, bias) matching names.ss_encoder_specs
    dec: [24]ConvPair, // 48 decoder tensors paired (kernel, bias) matching names.ss_decoder_specs
    quantizer: u64, // F32 [64, 1024, 256]
    total_bytes: usize = 0,
};

pub const AllWeights = struct {
    df: DepthformerWeights,
    ss: ?SpectroStreamWeights = null,

    pub fn deinit(self: *AllWeights, gpa: std.mem.Allocator) void {
        self.df.deinit(gpa);
    }
};

fn readF32Elem(t: st.Tensor, idx: usize) f32 {
    return switch (t.dtype) {
        .f32 => @bitCast(std.mem.readInt(u32, t.bytes[idx * 4 ..][0..4], .little)),
        .bf16 => ref.bf16ToF32(std.mem.readInt(u16, t.bytes[idx * 2 ..][0..2], .little)),
        else => unreachable,
    };
}

/// Copy a row-major tensor [rows, cols] unchanged into BF16 Metal buffer.
fn uploadBf16Direct(g: *Gpu, f: *const st.File, name: []const u8, elems: usize, bytes_acc: *usize) !u64 {
    const t = f.get(name) orelse return error.MissingTensor;
    const addr = try g.alloc(elems * 2);
    const dst = g.hostTyped(u16, addr, elems);
    for (0..elems) |i| dst[i] = ref.f32ToBf16(readF32Elem(t, i));
    bytes_acc.* += elems * 2;
    return addr;
}

/// Upload a JAX [in_dim, out_dim] matrix transposed to Metal row-major [out_dim, in_dim] in BF16.
fn uploadBf16Transposed(g: *Gpu, f: *const st.File, name: []const u8, in_dim: usize, out_dim: usize, bytes_acc: *usize) !u64 {
    const t = f.get(name) orelse return error.MissingTensor;
    const addr = try g.alloc(in_dim * out_dim * 2);
    const dst = g.hostTyped(u16, addr, in_dim * out_dim);
    for (0..in_dim) |i| {
        for (0..out_dim) |o| dst[o * in_dim + i] = ref.f32ToBf16(readF32Elem(t, i * out_dim + o));
    }
    bytes_acc.* += in_dim * out_dim * 2;
    return addr;
}

/// Upload an FP32 tensor unchanged (for LayerNorm scale/bias, sink_scalars, and SpectroStream weights).
fn uploadF32Direct(g: *Gpu, f: *const st.File, name: []const u8, elems: usize, bytes_acc: *usize) !u64 {
    const t = f.get(name) orelse return error.MissingTensor;
    const addr = try g.alloc(elems * 4);
    const dst = g.hostTyped(f32, addr, elems);
    for (0..elems) |i| dst[i] = readF32Elem(t, i);
    bytes_acc.* += elems * 4;
    return addr;
}

fn loadAttn(g: *Gpu, f: *const st.File, pref: []const u8, sub: []const u8, d: usize, heads: usize, has_sink: bool, acc: *usize) !AttnWeights {
    var b: [256]u8 = undefined;
    const k = struct {
        fn fmt(buf: []u8, p: []const u8, s: []const u8, tail: []const u8) []const u8 {
            return std.fmt.bufPrint(buf, "{s}/{s}/{s}", .{ p, s, tail }) catch unreachable;
        }
    }.fmt;
    return .{
        .pre_norm = try uploadBf16Direct(g, f, k(&b, pref, sub, "pre_norm/scale"), d, acc),
        .post_norm = try uploadBf16Direct(g, f, k(&b, pref, sub, "post_norm/scale"), d, acc),
        .q_proj = try uploadBf16Transposed(g, f, k(&b, pref, sub, "attention/query_projection/kernel"), d, d, acc),
        .k_proj = try uploadBf16Transposed(g, f, k(&b, pref, sub, "attention/key_projection/kernel"), d, d, acc),
        .v_proj = try uploadBf16Transposed(g, f, k(&b, pref, sub, "attention/value_projection/kernel"), d, d, acc),
        // output_projection/kernel is already [out_d, H, D] == [d, d] row-major for einsum '...nh,dnh->...d'.
        .o_proj = try uploadBf16Direct(g, f, k(&b, pref, sub, "output_projection/kernel"), d * d, acc),
        .sinks = if (has_sink) try uploadF32Direct(g, f, k(&b, pref, sub, "attention/sink_scalars"), heads, acc) else null,
    };
}

fn loadFfn(g: *Gpu, f: *const st.File, pref: []const u8, d: usize, ffn: usize, acc: *usize) !FfnWeights {
    var b: [256]u8 = undefined;
    const k = struct {
        fn fmt(buf: []u8, p: []const u8, tail: []const u8) []const u8 {
            return std.fmt.bufPrint(buf, "{s}/ffn/{s}", .{ p, tail }) catch unreachable;
        }
    }.fmt;
    return .{
        .pre_norm = try uploadBf16Direct(g, f, k(&b, pref, "pre_norm/scale"), d, acc),
        .post_norm = try uploadBf16Direct(g, f, k(&b, pref, "post_norm/scale"), d, acc),
        .w1 = try uploadBf16Transposed(g, f, k(&b, pref, "ffn_layer1/kernel"), d, ffn, acc),
        .b1 = try uploadBf16Direct(g, f, k(&b, pref, "ffn_layer1/bias"), ffn, acc),
        .w2 = try uploadBf16Transposed(g, f, k(&b, pref, "ffn_layer2/kernel"), ffn, d, acc),
        .b2 = try uploadBf16Direct(g, f, k(&b, pref, "ffn_layer2/bias"), d, acc),
    };
}

/// Load a full google/magenta-realtime-3 mrt3_base.safetensors file onto Metal (BF16 Depthformer + F32 SpectroStream).
pub fn loadSafetensors(gpa: std.mem.Allocator, io: std.Io, g: *Gpu, path: []const u8, c: cfg.Config, load_codec: bool) !AllWeights {
    var f = try st.File.open(gpa, io, path);
    defer f.closeCopied(io);
    _ = try names.validateHeader(&f.names, c);

    var acc: usize = 0;
    const enc = try gpa.alloc(LayerWeights, c.encoder_layers);
    errdefer gpa.free(enc);
    const tmp = try gpa.alloc(LayerWeights, c.temporal_layers);
    errdefer gpa.free(tmp);
    const dep = try gpa.alloc(LayerWeights, c.depth_layers);
    errdefer gpa.free(dep);

    var pbuf: [256]u8 = undefined;
    for (0..c.encoder_layers) |l| {
        const pref = std.fmt.bufPrint(&pbuf, "params/depthformer/encoder/body/transformer/x_layers_{d}", .{l}) catch unreachable;
        enc[l] = .{
            .self_attn = try loadAttn(g, &f, pref, "self_attention", c.model_dim, c.num_heads, true, &acc),
            .ffn = try loadFfn(g, &f, pref, c.model_dim, c.ffn_dim, &acc),
        };
    }
    for (0..c.temporal_layers) |l| {
        const pref = std.fmt.bufPrint(&pbuf, "params/depthformer/decoder/temporal_body/transformer/x_layers_{d}", .{l}) catch unreachable;
        tmp[l] = .{
            .self_attn = try loadAttn(g, &f, pref, "self_attention", c.model_dim, c.num_heads, true, &acc),
            .cross_attn = try loadAttn(g, &f, pref, "cross_attention", c.model_dim, c.num_heads, true, &acc),
            .ffn = try loadFfn(g, &f, pref, c.model_dim, c.ffn_dim, &acc),
        };
    }
    for (0..c.depth_layers) |l| {
        const pref = std.fmt.bufPrint(&pbuf, "params/depthformer/decoder/depth_body/transformer/x_layers_{d}", .{l}) catch unreachable;
        dep[l] = .{
            .self_attn = try loadAttn(g, &f, pref, "self_attention", c.depth_dim, c.depth_heads, false, &acc),
            .ffn = try loadFfn(g, &f, pref, c.depth_dim, c.depth_ffn_dim, &acc),
        };
    }

    const df = DepthformerWeights{
        .c = c,
        .mulan_embed = try uploadBf16Direct(g, &f, "params/depthformer/encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding", c.mulan_vocab * c.mulan_dim, &acc),
        .mulan_adapter = try uploadBf16Transposed(g, &f, "params/depthformer/encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel", c.mulan_dim, c.model_dim, &acc),
        .regular_embed = try uploadBf16Direct(g, &f, "params/depthformer/encoder/body/layers_1/branched_regular_embedder/regular_embedder/embedding", c.regular_vocab * c.model_dim, &acc),
        .encoder_ln_scale = try uploadF32Direct(g, &f, "params/depthformer/encoder/body/encoder_ln/scale", c.model_dim, &acc),
        .encoder_ln_bias = try uploadF32Direct(g, &f, "params/depthformer/encoder/body/encoder_ln/bias", c.model_dim, &acc),
        .decoder_embed = try uploadBf16Direct(g, &f, "params/depthformer/decoder/decoder_embedding/embedding/embedding", c.decoderVocab() * c.model_dim, &acc),
        .depth_adapter = try uploadBf16Transposed(g, &f, "params/depthformer/decoder/depth_body/depth_input_adapter/kernel", c.model_dim, c.depth_dim, &acc),
        .depth_ln_scale = try uploadF32Direct(g, &f, "params/depthformer/decoder/depth_body/final_ln/scale", c.depth_dim, &acc),
        .depth_ln_bias = try uploadF32Direct(g, &f, "params/depthformer/decoder/depth_body/final_ln/bias", c.depth_dim, &acc),
        .to_logits_w = try uploadBf16Transposed(g, &f, "params/depthformer/decoder/depth_body/to_logits/kernel", c.depth_dim, c.decoderVocab(), &acc),
        .to_logits_b = try uploadBf16Direct(g, &f, "params/depthformer/decoder/depth_body/to_logits/bias", c.decoderVocab(), &acc),
        .encoder = enc,
        .temporal = tmp,
        .depth = dep,
        .total_bytes = acc,
    };

    var ss: ?SpectroStreamWeights = null;
    if (load_codec) ss = try loadSpectroStream(g, &f);
    return .{ .df = df, .ss = ss };
}

fn specElems(shape: []const usize) usize {
    var n: usize = 1;
    for (shape) |d| n *= d;
    return n;
}

/// Upload an FP32 conv kernel [kt, kf, C_in, C_out] as coalesced [C_out, kt, kf, C_in] (optional spatial flip).
fn uploadConvF32Coalesced(g: *Gpu, f: *const st.File, name: []const u8, shape: []const usize, flip_hw: bool, bytes_acc: *usize) !u64 {
    const t = f.get(name) orelse return error.MissingTensor;
    const kt = shape[0];
    const kf = shape[1];
    const c_in = shape[2];
    const c_out = shape[3];
    const spatial_cin = kt * kf * c_in;
    const elems = spatial_cin * c_out;
    const addr = try g.alloc(elems * 4);
    const dst = g.hostTyped(f32, addr, elems);
    for (0..kt) |dt| {
        const sdt = if (flip_hw) (kt - 1 - dt) else dt;
        for (0..kf) |df| {
            const sdf = if (flip_hw) (kf - 1 - df) else df;
            for (0..c_in) |ci| {
                const src_sc = (sdt * kf + sdf) * c_in + ci;
                const dst_sc = (dt * kf + df) * c_in + ci;
                for (0..c_out) |co| dst[co * spatial_cin + dst_sc] = readF32Elem(t, src_sc * c_out + co);
            }
        }
    }
    bytes_acc.* += elems * 4;
    return addr;
}

fn loadSpectroStream(g: *Gpu, f: *const st.File) !SpectroStreamWeights {
    var out: SpectroStreamWeights = undefined;
    out.total_bytes = 0;
    var b: [256]u8 = undefined;
    for (0..24) |i| {
        const kw = names.ss_encoder_specs[2 * i];
        const kb = names.ss_encoder_specs[2 * i + 1];
        const wname = std.fmt.bufPrint(&b, "params/soundstream/encoder/{s}", .{kw.name}) catch unreachable;
        const w = try uploadConvF32Coalesced(g, f, wname, kw.shape, false, &out.total_bytes);
        const bname = std.fmt.bufPrint(&b, "params/soundstream/encoder/{s}", .{kb.name}) catch unreachable;
        const bias = try uploadF32Direct(g, f, bname, specElems(kb.shape), &out.total_bytes);
        out.enc[i] = .{ .w = w, .b = bias };
    }
    for (0..24) |i| {
        const kw = names.ss_decoder_specs[2 * i];
        const kb = names.ss_decoder_specs[2 * i + 1];
        const flip = std.mem.indexOf(u8, kw.name, "conv2dtranspose") != null;
        const wname = std.fmt.bufPrint(&b, "params/soundstream/decoder/{s}", .{kw.name}) catch unreachable;
        const w = try uploadConvF32Coalesced(g, f, wname, kw.shape, flip, &out.total_bytes);
        const bname = std.fmt.bufPrint(&b, "params/soundstream/decoder/{s}", .{kb.name}) catch unreachable;
        const bias = try uploadF32Direct(g, f, bname, specElems(kb.shape), &out.total_bytes);
        out.dec[i] = .{ .w = w, .b = bias };
    }
    out.quantizer = try uploadF32Direct(g, f, "params/soundstream/quantizer/embedding", cfg.num_quantizer_levels * cfg.codebook_size * cfg.quantizer_dim, &out.total_bytes);
    return out;
}

fn fillSynthBf16(g: *Gpu, elems: usize, scale: f32, rng: *std.Random.DefaultPrng, acc: *usize) !u64 {
    const addr = try g.alloc(elems * 2);
    const dst = g.hostTyped(u16, addr, elems);
    const r = rng.random();
    for (0..elems) |i| dst[i] = ref.f32ToBf16((r.float(f32) * 2.0 - 1.0) * scale);
    acc.* += elems * 2;
    return addr;
}

fn fillSynthOnesBf16(g: *Gpu, elems: usize, acc: *usize) !u64 {
    const addr = try g.alloc(elems * 2);
    const dst = g.hostTyped(u16, addr, elems);
    @memset(dst, ref.f32ToBf16(1.0));
    acc.* += elems * 2;
    return addr;
}

fn fillSynthF32(g: *Gpu, elems: usize, val: f32, acc: *usize) !u64 {
    const addr = try g.alloc(elems * 4);
    const dst = g.hostTyped(f32, addr, elems);
    @memset(dst, val);
    acc.* += elems * 4;
    return addr;
}

fn makeSynthAttn(g: *Gpu, d: usize, heads: usize, has_sink: bool, rng: *std.Random.DefaultPrng, acc: *usize) !AttnWeights {
    const sc: f32 = 0.02;
    return .{
        .pre_norm = try fillSynthOnesBf16(g, d, acc),
        .post_norm = try fillSynthOnesBf16(g, d, acc),
        .q_proj = try fillSynthBf16(g, d * d, sc, rng, acc),
        .k_proj = try fillSynthBf16(g, d * d, sc, rng, acc),
        .v_proj = try fillSynthBf16(g, d * d, sc, rng, acc),
        .o_proj = try fillSynthBf16(g, d * d, sc, rng, acc),
        .sinks = if (has_sink) try fillSynthF32(g, heads, 0.0, acc) else null,
    };
}

fn makeSynthFfn(g: *Gpu, d: usize, ffn: usize, rng: *std.Random.DefaultPrng, acc: *usize) !FfnWeights {
    const sc: f32 = 0.02;
    return .{
        .pre_norm = try fillSynthOnesBf16(g, d, acc),
        .post_norm = try fillSynthOnesBf16(g, d, acc),
        .w1 = try fillSynthBf16(g, d * ffn, sc, rng, acc),
        .b1 = try fillSynthBf16(g, ffn, 0.01, rng, acc),
        .w2 = try fillSynthBf16(g, ffn * d, sc, rng, acc),
        .b2 = try fillSynthBf16(g, d, 0.01, rng, acc),
    };
}

/// Deterministic synthetic weights on Metal (supports both tiny exactness tests and full 2.3B speed benchmarks).
pub fn initSynthetic(gpa: std.mem.Allocator, g: *Gpu, c: cfg.Config, seed: u64, with_codec: bool) !AllWeights {
    try c.validate();
    var rng = std.Random.DefaultPrng.init(seed);
    var acc: usize = 0;
    const enc = try gpa.alloc(LayerWeights, c.encoder_layers);
    errdefer gpa.free(enc);
    const tmp = try gpa.alloc(LayerWeights, c.temporal_layers);
    errdefer gpa.free(tmp);
    const dep = try gpa.alloc(LayerWeights, c.depth_layers);
    errdefer gpa.free(dep);
    for (0..c.encoder_layers) |l| enc[l] = .{
        .self_attn = try makeSynthAttn(g, c.model_dim, c.num_heads, true, &rng, &acc),
        .ffn = try makeSynthFfn(g, c.model_dim, c.ffn_dim, &rng, &acc),
    };
    for (0..c.temporal_layers) |l| tmp[l] = .{
        .self_attn = try makeSynthAttn(g, c.model_dim, c.num_heads, true, &rng, &acc),
        .cross_attn = try makeSynthAttn(g, c.model_dim, c.num_heads, true, &rng, &acc),
        .ffn = try makeSynthFfn(g, c.model_dim, c.ffn_dim, &rng, &acc),
    };
    for (0..c.depth_layers) |l| dep[l] = .{
        .self_attn = try makeSynthAttn(g, c.depth_dim, c.depth_heads, false, &rng, &acc),
        .ffn = try makeSynthFfn(g, c.depth_dim, c.depth_ffn_dim, &rng, &acc),
    };
    const df = DepthformerWeights{
        .c = c,
        .mulan_embed = try fillSynthBf16(g, c.mulan_vocab * c.mulan_dim, 0.05, &rng, &acc),
        .mulan_adapter = try fillSynthBf16(g, c.mulan_dim * c.model_dim, 0.02, &rng, &acc),
        .regular_embed = try fillSynthBf16(g, c.regular_vocab * c.model_dim, 0.05, &rng, &acc),
        .encoder_ln_scale = try fillSynthF32(g, c.model_dim, 1.0, &acc),
        .encoder_ln_bias = try fillSynthF32(g, c.model_dim, 0.0, &acc),
        .decoder_embed = try fillSynthBf16(g, c.decoderVocab() * c.model_dim, 0.02, &rng, &acc),
        .depth_adapter = try fillSynthBf16(g, c.model_dim * c.depth_dim, 0.02, &rng, &acc),
        .depth_ln_scale = try fillSynthF32(g, c.depth_dim, 1.0, &acc),
        .depth_ln_bias = try fillSynthF32(g, c.depth_dim, 0.0, &acc),
        .to_logits_w = try fillSynthBf16(g, c.depth_dim * c.decoderVocab(), 0.02, &rng, &acc),
        .to_logits_b = try fillSynthBf16(g, c.decoderVocab(), 0.01, &rng, &acc),
        .encoder = enc,
        .temporal = tmp,
        .depth = dep,
        .total_bytes = acc,
    };
    var ss: ?SpectroStreamWeights = null;
    if (with_codec) {
        var ssw: SpectroStreamWeights = undefined;
        ssw.total_bytes = 0;
        for (0..24) |i| {
            ssw.enc[i] = .{
                .w = try fillSynthF32(g, specElems(names.ss_encoder_specs[2 * i].shape), 0.005, &ssw.total_bytes),
                .b = try fillSynthF32(g, specElems(names.ss_encoder_specs[2 * i + 1].shape), 0.0, &ssw.total_bytes),
            };
            ssw.dec[i] = .{
                .w = try fillSynthF32(g, specElems(names.ss_decoder_specs[2 * i].shape), 0.005, &ssw.total_bytes),
                .b = try fillSynthF32(g, specElems(names.ss_decoder_specs[2 * i + 1].shape), 0.0, &ssw.total_bytes),
            };
        }
        ssw.quantizer = try fillSynthF32(g, cfg.num_quantizer_levels * cfg.codebook_size * cfg.quantizer_dim, 0.01, &ssw.total_bytes);
        ss = ssw;
    }
    return .{ .df = df, .ss = ss };
}
