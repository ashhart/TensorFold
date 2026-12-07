//! GLM-5.3 DFlash2 drafter config parser, safetensors loader, and GPU Q4_g32 weight quantizer.
const std = @import("std");
const mtl = @import("metal");
const ex = @import("../../core/exlr8.zig");
const cfg = @import("config.zig");
const st = ex.safetensors;

pub const max_layers = 8;
pub const max_taps = 8;
pub const max_block = 8;

/// DFlash2 drafter hyperparameters parsed from `dir/config.json`.
pub const Config = struct {
    layers: u32 = 6,
    heads: u32 = 64,
    kv_heads: u32 = 8,
    head_dim: u32 = 128,
    hidden: u32 = 6144,
    ffn: u32 = 12288,
    vocab: u32 = 154880,
    window: u32 = 2048,
    block: u32 = 8,
    mask: u32 = 154856,
    group: u32 = 16,
    rank: u32 = 256,
    top_k: u32 = 16,
    ntaps: u32 = 6,
    taps: [max_taps]u32 = .{ 5, 19, 33, 47, 61, 75, 0, 0 },
    eps: f32 = 1e-5,
    theta: f32 = 1e6,

    /// Rolling KV ring slots: sliding window + block, aligned to 128-key chunks.
    pub fn ring(c: *const Config) u32 {
        return std.mem.alignForward(u32, c.window + c.block, 128);
    }

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !Config {
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.BadDFlash2Config;
        const o = doc.value.object;
        const df = o.get("dflash_config") orelse return error.BadDFlash2Config;
        if (df != .object) return error.BadDFlash2Config;
        const d = df.object;
        const read = struct {
            fn u(m: std.json.ObjectMap, k: []const u8) !u32 {
                const v = m.get(k) orelse return error.BadDFlash2Config;
                if (v != .integer or v.integer <= 0) return error.BadDFlash2Config;
                return @intCast(v.integer);
            }
            fn f(m: std.json.ObjectMap, k: []const u8) !f32 {
                const v = m.get(k) orelse return error.BadDFlash2Config;
                return switch (v) {
                    .integer => |i| @floatFromInt(i),
                    .float => |q| @floatCast(q),
                    else => error.BadDFlash2Config,
                };
            }
        };
        const theta: f32 = if (o.get("rope_theta") != null)
            try read.f(o, "rope_theta")
        else if (o.get("rope_parameters")) |rp|
            (if (rp == .object) try read.f(rp.object, "rope_theta") else return error.BadDFlash2Config)
        else
            1e6;
        var c: Config = .{
            .layers = try read.u(o, "num_hidden_layers"),
            .heads = try read.u(o, "num_attention_heads"),
            .kv_heads = try read.u(o, "num_key_value_heads"),
            .head_dim = try read.u(o, "head_dim"),
            .hidden = try read.u(o, "hidden_size"),
            .ffn = try read.u(o, "intermediate_size"),
            .vocab = try read.u(o, "vocab_size"),
            .window = try read.u(o, "sliding_window"),
            .block = try read.u(d, "block_size"),
            .mask = try read.u(d, "mask_token_id"),
            .group = try read.u(d, "conv_group_size"),
            .rank = try read.u(d, "selector_rank"),
            .top_k = try read.u(d, "selector_top_k"),
            .eps = try read.f(o, "rms_norm_eps"),
            .theta = theta,
        };
        const taps = d.get("target_layer_ids") orelse return error.BadDFlash2Config;
        if (taps != .array or taps.array.items.len == 0 or taps.array.items.len > max_taps) return error.UnsupportedDFlash2;
        c.ntaps = @intCast(taps.array.items.len);
        for (taps.array.items, 0..) |x, i| {
            if (x != .integer or x.integer < 0) return error.BadDFlash2Config;
            c.taps[i] = @intCast(x.integer);
        }
        if (c.head_dim != 128 or c.layers > max_layers or c.block != max_block or c.rank != 256 or
            c.top_k != 16 or c.heads % c.kv_heads != 0 or c.hidden % c.group != 0 or c.hidden % 32 != 0)
        {
            return error.UnsupportedDFlash2;
        }
        if (c.mask >= c.vocab) return error.BadDFlash2Mask; // the block's mask rows read the embedding at this id
        return c;
    }
};

pub const Linear = struct {
    n: u32,
    k: u32,
    bf16: ?mtl.Buffer = null,
    q4: ?mtl.Buffer = null,
    sc: ?mtl.Buffer = null,

    pub fn deinit(l: *Linear) void {
        if (l.bf16) |b| b.deinit();
        if (l.q4) |b| b.deinit();
        if (l.sc) |b| b.deinit();
    }

    pub fn bytes(l: *const Linear) u64 {
        return (if (l.bf16) |b| b.length() else 0) + (if (l.q4) |b| b.length() else 0) + (if (l.sc) |b| b.length() else 0);
    }
};

pub const LayerW = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    q_norm: mtl.Buffer,
    k_norm: mtl.Buffer,
    attn_base: mtl.Buffer,
    mlp_base: mtl.Buffer,
    attn_proj: Linear,
    mlp_proj: Linear,
    qkv: Linear,
    o: Linear,
    gu: Linear,
    down: Linear,

    /// Layer `i`'s tensors, each refused unless it has its exact size; a failure frees what the layer already holds.
    fn load(device: mtl.Device, queue: mtl.Queue, qpipe: mtl.Pipeline, sf: *const st.File, i: usize, c: *const Config, bf16: bool) !LayerW {
        var nb: [128]u8 = undefined;
        const qw = c.heads * c.head_dim;
        const kvw = c.kv_heads * c.head_dim;
        const dyn_w = 4 * (c.hidden / c.group);
        const h: usize = c.hidden; // element counts in usize, so an oversized config cannot wrap a 32-bit product
        const in_norm = try uploadBuf(device, try needFmt(sf, &nb, i, "input_layernorm.weight", h));
        errdefer in_norm.deinit();
        const post_norm = try uploadBuf(device, try needFmt(sf, &nb, i, "post_attention_layernorm.weight", h));
        errdefer post_norm.deinit();
        const q_norm = try uploadBuf(device, try needFmt(sf, &nb, i, "self_attn.q_norm.weight", c.head_dim));
        errdefer q_norm.deinit();
        const k_norm = try uploadBuf(device, try needFmt(sf, &nb, i, "self_attn.k_norm.weight", c.head_dim));
        errdefer k_norm.deinit();
        // a base kernel holds two taps for each of the two branches a convolution reads
        const attn_base = try uploadBuf(device, try needFmt(sf, &nb, i, "attention_conv.base_kernel", 4 * h));
        errdefer attn_base.deinit();
        const mlp_base = try uploadBuf(device, try needFmt(sf, &nb, i, "mlp_conv.base_kernel", 4 * h));
        errdefer mlp_base.deinit();
        var attn_proj = try loadLinear(device, queue, qpipe, &.{try needFmt(sf, &nb, i, "attention_conv.kernel_projection.weight", dyn_w * h)}, dyn_w, c.hidden, bf16);
        errdefer attn_proj.deinit();
        var mlp_proj = try loadLinear(device, queue, qpipe, &.{try needFmt(sf, &nb, i, "mlp_conv.kernel_projection.weight", dyn_w * h)}, dyn_w, c.hidden, bf16);
        errdefer mlp_proj.deinit();
        const kb = try needFmt(sf, &nb, i, "self_attn.k_proj.weight", kvw * h);
        const vb = try needFmt(sf, &nb, i, "self_attn.v_proj.weight", kvw * h);
        var qkv = try loadLinear(device, queue, qpipe, &.{ try needFmt(sf, &nb, i, "self_attn.q_proj.weight", qw * h), kb, vb }, qw + 2 * kvw, c.hidden, bf16);
        errdefer qkv.deinit();
        var o = try loadLinear(device, queue, qpipe, &.{try needFmt(sf, &nb, i, "self_attn.o_proj.weight", h * qw)}, c.hidden, qw, bf16);
        errdefer o.deinit();
        var gu = try loadLinear(device, queue, qpipe, &.{ try needFmt(sf, &nb, i, "mlp.gate_proj.weight", h * c.ffn), try needFmt(sf, &nb, i, "mlp.up_proj.weight", h * c.ffn) }, 2 * c.ffn, c.hidden, bf16);
        errdefer gu.deinit();
        const down = try loadLinear(device, queue, qpipe, &.{try needFmt(sf, &nb, i, "mlp.down_proj.weight", h * c.ffn)}, c.hidden, c.ffn, bf16);
        return .{ .in_norm = in_norm, .post_norm = post_norm, .q_norm = q_norm, .k_norm = k_norm, .attn_base = attn_base, .mlp_base = mlp_base, .attn_proj = attn_proj, .mlp_proj = mlp_proj, .qkv = qkv, .o = o, .gu = gu, .down = down };
    }

    pub fn deinit(l: *LayerW) void {
        inline for (.{ l.in_norm, l.post_norm, l.q_norm, l.k_norm, l.attn_base, l.mlp_base }) |b| b.deinit();
        inline for (.{ &l.attn_proj, &l.mlp_proj, &l.qkv, &l.o, &l.gu, &l.down }) |x| x.deinit();
    }

    pub fn bytes(l: *const LayerW) u64 {
        var total: u64 = 0;
        inline for (.{ l.in_norm, l.post_norm, l.q_norm, l.k_norm, l.attn_base, l.mlp_base }) |b| total += b.length();
        inline for (.{ &l.attn_proj, &l.mlp_proj, &l.qkv, &l.o, &l.gu, &l.down }) |x| total += x.bytes();
        return total;
    }
};

pub const Weights = struct {
    fc: Linear,
    ctx_kv: Linear,
    hproj: Linear,
    hidden_norm: mtl.Buffer,
    norm: mtl.Buffer,
    k_norms: mtl.Buffer,
    pred: mtl.Buffer,
    succ: mtl.Buffer,
    layers: [max_layers]LayerW,
    nlayers: u32,
    bytes: u64,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, qpipe: mtl.Pipeline, dir: []const u8, c: *const Config, tc: *const cfg.Config, bf16: bool) !Weights {
        if (c.hidden != tc.hidden or c.vocab != tc.vocab) return error.DFlash2TargetMismatch;
        for (0..c.ntaps) |i| if (c.taps[i] >= tc.layers) return error.DFlash2TargetMismatch;
        const sf_path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
        defer gpa.free(sf_path);
        var sf = try st.File.open(gpa, io, sf_path);
        defer sf.closeCopied(io);
        const kvw = c.kv_heads * c.head_dim;
        const h: usize = c.hidden;
        // each step owns what it made until the whole set is returned: a later failure frees every earlier buffer
        var fc = try loadLinear(device, queue, qpipe, &.{try need(&sf, "fc.weight", h * h * c.ntaps)}, c.hidden, c.hidden * c.ntaps, bf16);
        errdefer fc.deinit();
        const hidden_norm = try uploadBuf(device, try need(&sf, "hidden_norm.weight", h));
        errdefer hidden_norm.deinit();
        const norm = try uploadBuf(device, try need(&sf, "norm.weight", h));
        errdefer norm.deinit();
        var hproj = try loadLinear(device, queue, qpipe, &.{try need(&sf, "candidate_selector.hidden_projection.weight", h * c.rank)}, c.rank, c.hidden, true);
        errdefer hproj.deinit();
        const pred = try uploadBuf(device, try need(&sf, "candidate_selector.predecessor_codebook", @as(usize, c.vocab) * c.rank));
        errdefer pred.deinit();
        const succ = try uploadBuf(device, try need(&sf, "candidate_selector.successor_codebook", @as(usize, c.vocab) * c.rank));
        errdefer succ.deinit();
        var layers: [max_layers]LayerW = undefined;
        var made: usize = 0;
        errdefer for (layers[0..made]) |*l| l.deinit();
        var ctx_slices: [max_layers * 2][]const u8 = undefined;
        const kn_buf = try gpa.alloc(u8, @as(usize, c.layers) * c.head_dim * 2);
        defer gpa.free(kn_buf);
        for (0..c.layers) |i| {
            var nb: [128]u8 = undefined;
            @memcpy(kn_buf[i * c.head_dim * 2 ..][0 .. c.head_dim * 2], try needFmt(&sf, &nb, i, "self_attn.k_norm.weight", c.head_dim));
            ctx_slices[2 * i] = try needFmt(&sf, &nb, i, "self_attn.k_proj.weight", kvw * h);
            ctx_slices[2 * i + 1] = try needFmt(&sf, &nb, i, "self_attn.v_proj.weight", kvw * h);
            layers[i] = try LayerW.load(device, queue, qpipe, &sf, i, c, bf16);
            made += 1;
        }
        var ctx_kv = try loadLinear(device, queue, qpipe, ctx_slices[0 .. 2 * c.layers], c.layers * 2 * kvw, c.hidden, bf16);
        errdefer ctx_kv.deinit();
        const k_norms = try uploadBuf(device, kn_buf);
        var total: u64 = fc.bytes() + ctx_kv.bytes() + hproj.bytes() + hidden_norm.length() + norm.length() + k_norms.length() + pred.length() + succ.length();
        for (layers[0..made]) |*l| total += l.bytes();
        return .{ .fc = fc, .ctx_kv = ctx_kv, .hproj = hproj, .hidden_norm = hidden_norm, .norm = norm, .k_norms = k_norms, .pred = pred, .succ = succ, .layers = layers, .nlayers = c.layers, .bytes = total };
    }

    pub fn deinit(w: *Weights) void {
        w.fc.deinit();
        w.ctx_kv.deinit();
        w.hproj.deinit();
        inline for (.{ w.hidden_norm, w.norm, w.k_norms, w.pred, w.succ }) |b| b.deinit();
        for (0..w.nlayers) |i| w.layers[i].deinit();
    }
};

/// A named BF16 tensor of exactly `elements` values; a missing name, another dtype or any other size is refused.
fn need(sf: *const st.File, name: []const u8, elements: usize) ![]const u8 {
    const t = sf.get(name) orelse return error.MissingDFlash2Tensor;
    if (t.dtype != .bf16) return error.BadDFlash2Dtype;
    if (t.numel() != elements or t.bytes.len != elements * 2) return error.BadDFlash2Shape;
    return t.bytes;
}

fn needFmt(sf: *const st.File, buf: []u8, layer: usize, suffix: []const u8, elements: usize) ![]const u8 {
    return need(sf, try std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ layer, suffix }), elements);
}

fn uploadBuf(device: mtl.Device, bytes: []const u8) !mtl.Buffer {
    const b = try device.buffer(@max(bytes.len, 16), mtl.ResourceOptions.shared);
    @memcpy(b.contents()[0..bytes.len], bytes);
    return b;
}

fn loadLinear(device: mtl.Device, queue: mtl.Queue, qpipe: mtl.Pipeline, chunks: []const []const u8, n: u32, k: u32, keep_bf16: bool) !Linear {
    var total: usize = 0;
    for (chunks) |ch| total += ch.len;
    if (total != @as(usize, n) * k * 2) return error.BadDFlash2Shape;
    const stage = try device.buffer(total, mtl.ResourceOptions.shared);
    var off: usize = 0;
    for (chunks) |ch| {
        @memcpy(stage.contents()[off..][0..ch.len], ch);
        off += ch.len;
    }
    if (keep_bf16) return .{ .n = n, .k = k, .bf16 = stage };
    defer stage.deinit();
    const ng: u32 = k / 32;
    const q4 = try device.buffer(@as(usize, n) * ng * 16, mtl.ResourceOptions.private);
    errdefer q4.deinit();
    const sc = try device.buffer(@as(usize, n) * ng * 2, mtl.ResourceOptions.private);
    errdefer sc.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const enc = cb.compute(.concurrent);
    enc.setPipeline(qpipe);
    enc.setBuffer(stage, 0, 0);
    enc.setValue([4]u32{ n, k, ng, 0 }, 1);
    enc.setBuffer(q4, 0, 2);
    enc.setBuffer(sc, 0, 3);
    enc.dispatchGroups(.{ .width = ng, .height = (n + 7) / 8 }, .{ .width = 256 });
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailure;
    return .{ .n = n, .k = k, .q4 = q4, .sc = sc };
}
