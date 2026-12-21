//! EXL3 (mcg/mul1/inst3) safetensors validator and GPU weight loader for Muse-Glimmer-1.5-30B CUDA.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");

const Config = cfg_mod.Config;
const DeviceBuffer = cuda.DeviceBuffer;
pub const Exl3Mat = cuda.exl3.Weight;
pub const Codebook = cuda.exl3.Codebook;

/// One linear projection: either verbatim BF16 or raw EXL3 trellis (`exl3_candidate.Matrix`).
pub const Linear = union(enum) {
    bf16: u64,
    exl3: Exl3Mat,
};

/// Device weights for one Muse-Glimmer transformer layer with BF16 norms and EXL3/BF16 projections.
pub const Exl3LayerWeights = struct {
    input_layernorm: u64 = 0,
    post_attention_layernorm: u64 = 0,
    pre_feedforward_layernorm: u64 = 0,
    post_feedforward_layernorm: u64 = 0,
    q_proj: Linear = .{ .bf16 = 0 },
    k_proj: Linear = .{ .bf16 = 0 },
    v_proj: Linear = .{ .bf16 = 0 },
    gate_proj: Linear = .{ .bf16 = 0 },
    o_proj: Linear = .{ .bf16 = 0 },
    mlp_gate_proj: Linear = .{ .bf16 = 0 },
    mlp_up_proj: Linear = .{ .bf16 = 0 },
    mlp_down_proj: Linear = .{ .bf16 = 0 },
};

pub const Exl3Weights = struct {
    gpa: std.mem.Allocator,
    embed_tokens: u64 = 0,
    embed_host: ?cuda.HostBuffer = null,
    final_norm: u64 = 0,
    lm_head: Linear = .{ .bf16 = 0 },
    layers: []Exl3LayerWeights = &.{},
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    device_bytes: u64 = 0,

    pub fn deinit(w: *Exl3Weights) void {
        if (w.embed_host) |*hb| hb.free();
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.layers.len > 0) w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn uploadRaw(w: *Exl3Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        var b = try DeviceBuffer.fromHost(d, bytes);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.device_bytes += bytes.len;
        return b.ptr;
    }

    fn uploadExpandedSigns(w: *Exl3Weights, d: *const cuda.Driver, packed_words: []const u8, count: usize) !u64 {
        if (count % 16 != 0 or packed_words.len != (count / 16) * 2) return error.InvalidShape;
        const expanded = try w.gpa.alloc(u8, count * 2);
        defer w.gpa.free(expanded);
        for (0..count) |i| {
            const word = std.mem.readInt(u16, packed_words[(i / 16) * 2 ..][0..2], .little);
            const val: u16 = if (word & (@as(u16, 1) << @intCast(i % 16)) != 0) 0xbc00 else 0x3c00;
            std.mem.writeInt(u16, expanded[i * 2 ..][0..2], val, .little);
        }
        return w.uploadRaw(d, expanded);
    }
};

fn findMeta(ck: *const core.Checkpoint, name: []const u8) ?@TypeOf(ck.files.items[0].names.values()[0]) {
    for (ck.files.items) |*f| {
        if (f.names.get(name)) |m| return m;
    }
    return null;
}

fn checkNorm(ck: *const core.Checkpoint, name: []const u8, h: usize) !u64 {
    const t = findMeta(ck, name) orelse return error.MissingTensor;
    if (t.dtype != .bf16 or t.rank != 1 or t.shape[0] != h) return error.InvalidShape;
    return try std.math.mul(u64, h, 2);
}

fn checkLinear(ck: *const core.Checkpoint, prefix: []const u8, n: usize, k: usize, allow_exl3: bool) !struct { tensors: usize, bytes: u64 } {
    var nb: [256]u8 = undefined;
    if (allow_exl3) {
        if (findMeta(ck, try std.fmt.bufPrint(&nb, "{s}.trellis", .{prefix}))) |tr| {
            if (tr.dtype != .i16 or tr.rank != 3 or k % 128 != 0 or n % 128 != 0) return error.InvalidShape;
            if (tr.shape[0] != k / 16 or tr.shape[1] != n / 16) return error.InvalidShape;
            if (tr.shape[2] == 0 or tr.shape[2] % 16 != 0) return error.UnsupportedDtype;
            const bits: u32 = @intCast(tr.shape[2] / 16);
            if (bits < 1 or bits > 8) return error.UnsupportedDtype;
            var tensors: usize = 1;
            const tr_bytes = (k / 16) * (n / 16) * 32 * @as(usize, bits);
            var bytes: u64 = @intCast(tr_bytes);
            if (findMeta(ck, try std.fmt.bufPrint(&nb, "{s}.suh", .{prefix}))) |suh| {
                if (suh.dtype != .f16 or suh.rank != 1 or suh.shape[0] != k) return error.InvalidShape;
                const svh = findMeta(ck, try std.fmt.bufPrint(&nb, "{s}.svh", .{prefix})) orelse return error.MissingTensor;
                if (svh.dtype != .f16 or svh.rank != 1 or svh.shape[0] != n) return error.InvalidShape;
                tensors += 2;
            } else {
                const su = findMeta(ck, try std.fmt.bufPrint(&nb, "{s}.su", .{prefix})) orelse return error.MissingTensor;
                if (su.dtype != .i16 or su.rank != 1 or su.shape[0] != k / 16) return error.InvalidShape;
                const sv = findMeta(ck, try std.fmt.bufPrint(&nb, "{s}.sv", .{prefix})) orelse return error.MissingTensor;
                if (sv.dtype != .i16 or sv.rank != 1 or sv.shape[0] != n / 16) return error.InvalidShape;
                tensors += 2;
            }
            bytes = try std.math.add(u64, bytes, try std.math.mul(u64, k + n, 2));
            var marker_count: usize = 0;
            for (core.exl3_load.markers) |m| {
                if (findMeta(ck, try std.fmt.bufPrint(&nb, "{s}.{s}", .{ prefix, m.name }))) |mt| {
                    const scalar_ok = mt.rank == 0 or (mt.rank == 1 and mt.shape[0] == 1);
                    if (mt.dtype != .i32 or !scalar_ok) return error.InvalidShape;
                    marker_count += 1;
                    tensors += 1;
                }
            }
            if (marker_count > 1) return error.InvalidShape;
            return .{ .tensors = tensors, .bytes = bytes };
        }
    }
    const wt = findMeta(ck, try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix})) orelse return error.MissingTensor;
    if (wt.dtype != .bf16 or wt.rank != 2 or wt.shape[0] != n or wt.shape[1] != k) return error.InvalidShape;
    return .{ .tensors = 1, .bytes = try std.math.mul(u64, try std.math.mul(u64, n, k), 2) };
}

/// Validate an EXL3 Muse-Glimmer safetensors manifest (text weights + norms, skipping vision) and sum device bytes.
pub fn validateExl3Checkpoint(cfg: *const Config, ck: *const core.Checkpoint) !layout.ManifestSummary {
    var ignored_vision: usize = 0;
    var total_tensors: usize = 0;
    for (ck.files.items) |*f| {
        for (f.names.keys()) |name| {
            if (layout.isVisionTensor(name)) {
                ignored_vision += 1;
            } else {
                total_tensors += 1;
            }
        }
    }

    const pfx = cfg.tensorPrefix();
    const h = cfg.hidden;
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    const inter = cfg.intermediate;
    var nb: [256]u8 = undefined;

    var text_tensors: usize = 0;
    var text_bytes: u64 = 0;

    const emb = try checkLinear(ck, try std.fmt.bufPrint(&nb, "{s}embed_tokens", .{pfx}), cfg.vocab, h, false);
    text_tensors += emb.tensors;
    // EXL3 embed_tokens is kept in zero-copy mapped host memory (0 VRAM) to leave room for 1M BF16 KV.

    const head = try checkLinear(ck, "lm_head", cfg.vocab, h, false);
    text_tensors += head.tensors;
    text_bytes = try std.math.add(u64, text_bytes, head.bytes);

    text_bytes = try std.math.add(u64, text_bytes, try checkNorm(ck, try std.fmt.bufPrint(&nb, "{s}norm.weight", .{pfx}), h));
    text_tensors += 1;

    for (0..cfg.layers) |li| {
        inline for (.{ "input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight" }) |nm| {
            text_bytes = try std.math.add(u64, text_bytes, try checkNorm(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.{s}", .{ pfx, li, nm }), h));
            text_tensors += 1;
        }
        const projs = [_]struct { suf: []const u8, n: usize, k: usize }{
            .{ .suf = "self_attn.q_proj", .n = q_dim, .k = h },
            .{ .suf = "self_attn.k_proj", .n = kv_dim, .k = h },
            .{ .suf = "self_attn.v_proj", .n = kv_dim, .k = h },
            .{ .suf = "self_attn.gate_proj", .n = q_dim, .k = h },
            .{ .suf = "self_attn.o_proj", .n = h, .k = q_dim },
            .{ .suf = "mlp.gate_proj", .n = inter, .k = h },
            .{ .suf = "mlp.up_proj", .n = inter, .k = h },
            .{ .suf = "mlp.down_proj", .n = h, .k = inter },
        };
        for (projs) |pr| {
            const r = try checkLinear(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.{s}", .{ pfx, li, pr.suf }), pr.n, pr.k, true);
            text_tensors += r.tensors;
            text_bytes = try std.math.add(u64, text_bytes, r.bytes);
        }
    }
    if (text_tensors != total_tensors) return error.UnexpectedTensor;
    return .{
        .text_tensors = text_tensors,
        .ignored_vision_tensors = ignored_vision,
        .text_bytes = text_bytes,
    };
}

fn loadNorm(
    w: *Exl3Weights,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    nb: *[256]u8,
    pfx: []const u8,
    li: usize,
    suffix: []const u8,
    h: usize,
) !u64 {
    const t = try ck.expect(try std.fmt.bufPrint(nb, "{s}layers.{d}.{s}", .{ pfx, li, suffix }), .bf16, &.{h});
    return w.uploadRaw(d, t.bytes);
}

fn loadCodebookMarker(ck: *core.Checkpoint, prefix: []const u8) !Codebook {
    var nb: [256]u8 = undefined;
    var book: Codebook = .inst3;
    var seen = false;
    for (core.exl3_load.markers) |m| {
        const name = try std.fmt.bufPrint(&nb, "{s}.{s}", .{ prefix, m.name });
        if (!ck.has(name)) continue;
        if (seen) return error.InvalidShape;
        const t = try ck.get(name);
        const scalar_ok = t.rank == 0 or (t.rank == 1 and t.shape[0] == 1);
        if (t.dtype != .i32 or !scalar_ok or t.bytes.len != 4) return error.InvalidShape;
        const val = std.mem.readInt(u32, t.bytes[0..4], .little);
        if (val != m.value) return error.InvalidShape;
        book = switch (m.codebook) {
            .inst3 => .inst3,
            .mcg => .mcg,
            .mul1 => .mul1,
        };
        seen = true;
    }
    return book;
}

fn loadLinear(
    w: *Exl3Weights,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    prefix: []const u8,
    n: usize,
    k: usize,
    allow_exl3: bool,
) !Linear {
    var nb: [256]u8 = undefined;
    if (allow_exl3) {
        const tr_name = try std.fmt.bufPrint(&nb, "{s}.trellis", .{prefix});
        if (ck.has(tr_name)) {
            const tr = try ck.get(tr_name);
            if (tr.dtype != .i16 or tr.rank != 3 or k % 128 != 0 or n % 128 != 0) return error.InvalidShape;
            if (tr.shape[0] != k / 16 or tr.shape[1] != n / 16 or tr.shape[2] == 0 or tr.shape[2] % 16 != 0) return error.InvalidShape;
            const bits: u32 = @intCast(tr.shape[2] / 16);
            if (bits < 1 or bits > 8) return error.UnsupportedDtype;
            const book = try loadCodebookMarker(ck, prefix);
            const trellis_ptr = try w.uploadRaw(d, tr.bytes);

            const suh_name = try std.fmt.bufPrint(&nb, "{s}.suh", .{prefix});
            const suh_ptr: u64 = if (ck.has(suh_name)) blk: {
                const suh = try ck.expect(suh_name, .f16, &.{k});
                break :blk try w.uploadRaw(d, suh.bytes);
            } else blk: {
                const su = try ck.expect(try std.fmt.bufPrint(&nb, "{s}.su", .{prefix}), .i16, &.{k / 16});
                break :blk try w.uploadExpandedSigns(d, su.bytes, k);
            };

            const svh_name = try std.fmt.bufPrint(&nb, "{s}.svh", .{prefix});
            const svh_ptr: u64 = if (ck.has(svh_name)) blk: {
                const svh = try ck.expect(svh_name, .f16, &.{n});
                break :blk try w.uploadRaw(d, svh.bytes);
            } else blk: {
                const sv = try ck.expect(try std.fmt.bufPrint(&nb, "{s}.sv", .{prefix}), .i16, &.{n / 16});
                break :blk try w.uploadExpandedSigns(d, sv.bytes, n);
            };

            const halves: u32 = bits * 2;
            const st = cuda.exl3.strides(k, n, halves, false);
            const mat: Exl3Mat = .{
                .trellis = trellis_ptr,
                .suh = suh_ptr,
                .svh = svh_ptr,
                .k = @intCast(k),
                .n = @intCast(n),
                .halves = halves,
                .codebook = book,
                .stride_k = st.k,
                .stride_nb = st.nb,
            };
            const p = cuda.exl3.planOf(mat);
            if ((k / 16) % (p.sk * p.wk) != 0) return error.InvalidShape;
            return .{ .exl3 = mat };
        }
    }
    const wt = try ck.expect(try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}), .bf16, &.{ n, k });
    return .{ .bf16 = try w.uploadRaw(d, wt.bytes) };
}

fn loadLayerLinear(
    w: *Exl3Weights,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    nb: *[256]u8,
    pfx: []const u8,
    li: usize,
    suffix: []const u8,
    n: usize,
    k: usize,
) !Linear {
    const prefix = try std.fmt.bufPrint(nb, "{s}layers.{d}.{s}", .{ pfx, li, suffix });
    return loadLinear(w, d, ck, prefix, n, k, true);
}

/// Upload BF16 embed/norms/lm_head and raw EXL3 layer trellises straight from safetensors (zero repack).
pub fn load(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    cfg: *const Config,
    ck: *core.Checkpoint,
) !Exl3Weights {
    var w: Exl3Weights = .{ .gpa = gpa };
    errdefer w.deinit();

    const pfx = cfg.tensorPrefix();
    const h = cfg.hidden;
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    const inter = cfg.intermediate;
    var nb: [256]u8 = undefined;

    const emb = try ck.expect(try std.fmt.bufPrint(&nb, "{s}embed_tokens.weight", .{pfx}), .bf16, &.{ cfg.vocab, h });
    if (cuda.HostBuffer.allocMapped(d, emb.bytes.len)) |hb_val| {
        var hb = hb_val;
        errdefer hb.free();
        @memcpy(hb.bytes, emb.bytes);
        w.embed_tokens = try hb.device();
        w.embed_host = hb;
    } else |_| {
        w.embed_tokens = try w.uploadRaw(d, emb.bytes);
    }
    const norm_t = try ck.expect(try std.fmt.bufPrint(&nb, "{s}norm.weight", .{pfx}), .bf16, &.{h});
    w.final_norm = try w.uploadRaw(d, norm_t.bytes);
    w.lm_head = try loadLinear(&w, d, ck, "lm_head", cfg.vocab, h, false);

    w.layers = try gpa.alloc(Exl3LayerWeights, cfg.layers);
    for (w.layers, 0..) |*ly, li| {
        ly.* = .{};
        ly.input_layernorm = try loadNorm(&w, d, ck, &nb, pfx, li, "input_layernorm.weight", h);
        ly.post_attention_layernorm = try loadNorm(&w, d, ck, &nb, pfx, li, "post_attention_layernorm.weight", h);
        ly.pre_feedforward_layernorm = try loadNorm(&w, d, ck, &nb, pfx, li, "pre_feedforward_layernorm.weight", h);
        ly.post_feedforward_layernorm = try loadNorm(&w, d, ck, &nb, pfx, li, "post_feedforward_layernorm.weight", h);
        ly.q_proj = try loadLayerLinear(&w, d, ck, &nb, pfx, li, "self_attn.q_proj", q_dim, h);
        ly.k_proj = try loadLayerLinear(&w, d, ck, &nb, pfx, li, "self_attn.k_proj", kv_dim, h);
        ly.v_proj = try loadLayerLinear(&w, d, ck, &nb, pfx, li, "self_attn.v_proj", kv_dim, h);
        ly.gate_proj = try loadLayerLinear(&w, d, ck, &nb, pfx, li, "self_attn.gate_proj", q_dim, h);
        ly.o_proj = try loadLayerLinear(&w, d, ck, &nb, pfx, li, "self_attn.o_proj", h, q_dim);
        ly.mlp_gate_proj = try loadLayerLinear(&w, d, ck, &nb, pfx, li, "mlp.gate_proj", inter, h);
        ly.mlp_up_proj = try loadLayerLinear(&w, d, ck, &nb, pfx, li, "mlp.up_proj", inter, h);
        ly.mlp_down_proj = try loadLayerLinear(&w, d, ck, &nb, pfx, li, "mlp.down_proj", h, inter);
    }
    return w;
}
