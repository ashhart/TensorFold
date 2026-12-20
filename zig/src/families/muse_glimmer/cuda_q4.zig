//! Streaming Meta fractional_q4 (gs=256) safetensors loader and GPU MMA tile repacker for Muse-Glimmer CUDA.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const q4k = @import("cuda_q4_kernels.zig");

const Config = cfg_mod.Config;
const DeviceBuffer = cuda.DeviceBuffer;

/// One MMA-repacked fractional_q4 matrix `[N, K]` (packed nibbles + fused fp16 scale/offset words).
pub const Q4Mat = struct {
    mma: u64 = 0,
    so: u64 = 0,
    n: u32 = 0,
    k: u32 = 0,
};

/// Raw un-repacked fractional_q4 embedding table `[vocab, hidden]` for row-gather lookup.
pub const Q4Embed = struct {
    packed_ptr: u64 = 0,
    scale_ptr: u64 = 0,
    offset_ptr: u64 = 0,
    vocab: u32 = 0,
    hidden: u32 = 0,
};

/// Device pointers for one dense Muse-Glimmer transformer layer in fractional_q4 + BF16 norms.
pub const Q4LayerWeights = struct {
    input_layernorm: u64 = 0,
    post_attention_layernorm: u64 = 0,
    pre_feedforward_layernorm: u64 = 0,
    post_feedforward_layernorm: u64 = 0,
    q_proj: Q4Mat = .{},
    k_proj: Q4Mat = .{},
    v_proj: Q4Mat = .{},
    gate_proj: Q4Mat = .{},
    o_proj: Q4Mat = .{},
    mlp_gate_proj: Q4Mat = .{},
    mlp_up_proj: Q4Mat = .{},
    mlp_down_proj: Q4Mat = .{},
};

/// Reusable small GPU staging buffers for strip-by-strip MMA repacking (~64 MiB peak overhead).
pub const RepackStage = struct {
    d: *const cuda.Driver,
    s: cuda.Stream,
    q4: *const q4k.Q4Ops,
    max_rows: usize,
    max_k: usize,
    packed_buf: DeviceBuffer,
    scale_buf: DeviceBuffer,
    offset_buf: DeviceBuffer,

    pub fn init(d: *const cuda.Driver, s: cuda.Stream, q4: *const q4k.Q4Ops, max_rows: usize, max_k: usize) !RepackStage {
        const rows = (max_rows + 7) & ~@as(usize, 7);
        var pb = try DeviceBuffer.alloc(d, rows * (max_k / 2));
        errdefer pb.free();
        var sb = try DeviceBuffer.alloc(d, rows * (max_k / cfg_mod.q4_group_size) * 2);
        errdefer sb.free();
        var ob = try DeviceBuffer.alloc(d, rows * (max_k / cfg_mod.q4_group_size) * 2);
        errdefer ob.free();
        return .{
            .d = d,
            .s = s,
            .q4 = q4,
            .max_rows = rows,
            .max_k = max_k,
            .packed_buf = pb,
            .scale_buf = sb,
            .offset_buf = ob,
        };
    }

    pub fn deinit(st: *RepackStage) void {
        st.offset_buf.free();
        st.scale_buf.free();
        st.packed_buf.free();
        st.* = undefined;
    }

    /// Load `<prefix>.weight_{packed,scale,offset}` from `ck`, repack on GPU into `dst_bufs`, and return `Q4Mat`.
    pub fn loadMat(
        st: *RepackStage,
        gpa: std.mem.Allocator,
        dst_bufs: *std.ArrayList(DeviceBuffer),
        device_bytes: *u64,
        ck: *core.Checkpoint,
        prefix: []const u8,
        n: usize,
        k: usize,
    ) !Q4Mat {
        if (k == 0 or k > st.max_k or k % cfg_mod.q4_group_size != 0) return error.InvalidShape;
        var nb: [256]u8 = undefined;
        const half_k = k / 2;
        const n_groups = k / cfg_mod.q4_group_size;

        const tp_name = try std.fmt.bufPrint(&nb, "{s}.weight_packed", .{prefix});
        const tp = try ck.expect(tp_name, .u8, &.{ n, half_k });
        const ts_name = try std.fmt.bufPrint(&nb, "{s}.weight_scale", .{prefix});
        const ts = try ck.expect(ts_name, .f16, &.{ n, n_groups });
        const to_name = try std.fmt.bufPrint(&nb, "{s}.weight_offset", .{prefix});
        const to = try ck.expect(to_name, .f16, &.{ n, n_groups });

        const n_pad: usize = (n + 7) & ~@as(usize, 7);
        const mma_bytes = n_pad * half_k;
        const so_bytes = n_pad * n_groups * 4;

        var mma_buf = try DeviceBuffer.alloc(st.d, mma_bytes);
        errdefer mma_buf.free();
        var so_buf = try DeviceBuffer.alloc(st.d, so_bytes);
        errdefer so_buf.free();

        var row_off: usize = 0;
        while (row_off < n) {
            const take = @min(st.max_rows, n - row_off);
            const p_off = row_off * half_k;
            const p_len = take * half_k;
            const s_off = row_off * n_groups * 2;
            const s_len = take * n_groups * 2;
            try st.d.check(st.d.api.cuMemcpyHtoD_v2(st.packed_buf.ptr, tp.bytes[p_off..].ptr, p_len), "cuMemcpyHtoD");
            try st.d.check(st.d.api.cuMemcpyHtoD_v2(st.scale_buf.ptr, ts.bytes[s_off..].ptr, s_len), "cuMemcpyHtoD");
            try st.d.check(st.d.api.cuMemcpyHtoD_v2(st.offset_buf.ptr, to.bytes[s_off..].ptr, s_len), "cuMemcpyHtoD");
            try st.q4.launchRepackMma(
                st.s,
                st.packed_buf.ptr,
                st.scale_buf.ptr,
                st.offset_buf.ptr,
                mma_buf.ptr,
                so_buf.ptr,
                @intCast(row_off),
                @intCast(take),
                @intCast(n),
                @intCast(k),
            );
            try st.s.synchronize();
            row_off += take;
        }

        try dst_bufs.append(gpa, mma_buf);
        errdefer _ = dst_bufs.pop();
        try dst_bufs.append(gpa, so_buf);
        device_bytes.* += @as(u64, mma_bytes) + @as(u64, so_bytes);
        return .{ .mma = mma_buf.ptr, .so = so_buf.ptr, .n = @intCast(n), .k = @intCast(k) };
    }
};

pub const Q4Weights = struct {
    gpa: std.mem.Allocator,
    embed: Q4Embed = .{},
    final_norm: u64 = 0,
    lm_head: Q4Mat = .{},
    layers: []Q4LayerWeights = &.{},
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    device_bytes: u64 = 0,

    pub fn deinit(w: *Q4Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.layers.len > 0) w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn uploadRaw(w: *Q4Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        var b = try DeviceBuffer.fromHost(d, bytes);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.device_bytes += bytes.len;
        return b.ptr;
    }
};

/// Validate a fractional_q4 safetensors checkpoint manifest (text modules + norms, skipping vision).
pub fn validateQ4Checkpoint(cfg: *const Config, ck: *const core.Checkpoint) !usize {
    var ignored_vision: usize = 0;
    for (ck.files.items) |*f| {
        for (f.names.keys()) |name| {
            if (layout.isVisionTensor(name)) ignored_vision += 1;
        }
    }
    const pfx = cfg.tensorPrefix();
    const h = cfg.hidden;
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    const inter = cfg.intermediate;
    var nb: [256]u8 = undefined;

    try checkQ4Module(ck, try std.fmt.bufPrint(&nb, "{s}embed_tokens", .{pfx}), cfg.vocab, h);
    try checkQ4Module(ck, "lm_head", cfg.vocab, h);
    try checkNorm(ck, try std.fmt.bufPrint(&nb, "{s}norm.weight", .{pfx}), h);
    for (0..cfg.layers) |li| {
        try checkNorm(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.input_layernorm.weight", .{ pfx, li }), h);
        try checkNorm(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, li }), h);
        try checkNorm(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.pre_feedforward_layernorm.weight", .{ pfx, li }), h);
        try checkNorm(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.post_feedforward_layernorm.weight", .{ pfx, li }), h);
        try checkQ4Module(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.q_proj", .{ pfx, li }), q_dim, h);
        try checkQ4Module(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.k_proj", .{ pfx, li }), kv_dim, h);
        try checkQ4Module(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.v_proj", .{ pfx, li }), kv_dim, h);
        try checkQ4Module(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.gate_proj", .{ pfx, li }), q_dim, h);
        try checkQ4Module(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.o_proj", .{ pfx, li }), h, q_dim);
        try checkQ4Module(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.gate_proj", .{ pfx, li }), inter, h);
        try checkQ4Module(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.up_proj", .{ pfx, li }), inter, h);
        try checkQ4Module(ck, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.down_proj", .{ pfx, li }), h, inter);
    }
    return ignored_vision;
}

fn findMeta(ck: *const core.Checkpoint, name: []const u8) ?@TypeOf(ck.files.items[0].names.values()[0]) {
    for (ck.files.items) |*f| {
        if (f.names.get(name)) |m| return m;
    }
    return null;
}

fn checkQ4Module(ck: *const core.Checkpoint, prefix: []const u8, n: usize, k: usize) !void {
    var nb: [256]u8 = undefined;
    const p = findMeta(ck, try std.fmt.bufPrint(&nb, "{s}.weight_packed", .{prefix})) orelse return error.MissingTensor;
    if (p.dtype != .u8 or p.rank != 2 or p.shape[0] != n or p.shape[1] != k / 2) return error.InvalidShape;
    const s = findMeta(ck, try std.fmt.bufPrint(&nb, "{s}.weight_scale", .{prefix})) orelse return error.MissingTensor;
    if (s.dtype != .f16 or s.rank != 2 or s.shape[0] != n or s.shape[1] != k / cfg_mod.q4_group_size) return error.InvalidShape;
    const o = findMeta(ck, try std.fmt.bufPrint(&nb, "{s}.weight_offset", .{prefix})) orelse return error.MissingTensor;
    if (o.dtype != .f16 or o.rank != 2 or o.shape[0] != n or o.shape[1] != k / cfg_mod.q4_group_size) return error.InvalidShape;
}

fn checkNorm(ck: *const core.Checkpoint, name: []const u8, h: usize) !void {
    const t = findMeta(ck, name) orelse return error.MissingTensor;
    if (t.dtype != .bf16 or t.rank != 1 or t.shape[0] != h) return error.InvalidShape;
}

/// Load and GPU-repack all 418 fractional_q4 LM modules + 209 BF16 norms straight from official Meta safetensors.
pub fn load(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    q4_ops: *const q4k.Q4Ops,
    cfg: *const Config,
    ck: *core.Checkpoint,
) !Q4Weights {
    var w: Q4Weights = .{ .gpa = gpa };
    errdefer w.deinit();

    const pfx = cfg.tensorPrefix();
    const h = cfg.hidden;
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    const inter = cfg.intermediate;
    const max_k = @max(@max(h, inter), q_dim);

    var stage = try RepackStage.init(d, s, q4_ops, 8192, max_k);
    defer stage.deinit();

    var nb: [256]u8 = undefined;
    // embed_tokens stays raw packed for direct row gather.
    {
        const ep = try ck.expect(try std.fmt.bufPrint(&nb, "{s}embed_tokens.weight_packed", .{pfx}), .u8, &.{ cfg.vocab, h / 2 });
        const es = try ck.expect(try std.fmt.bufPrint(&nb, "{s}embed_tokens.weight_scale", .{pfx}), .f16, &.{ cfg.vocab, h / cfg_mod.q4_group_size });
        const eo = try ck.expect(try std.fmt.bufPrint(&nb, "{s}embed_tokens.weight_offset", .{pfx}), .f16, &.{ cfg.vocab, h / cfg_mod.q4_group_size });
        w.embed = .{
            .packed_ptr = try w.uploadRaw(d, ep.bytes),
            .scale_ptr = try w.uploadRaw(d, es.bytes),
            .offset_ptr = try w.uploadRaw(d, eo.bytes),
            .vocab = @intCast(cfg.vocab),
            .hidden = @intCast(h),
        };
    }

    const norm_t = try ck.expect(try std.fmt.bufPrint(&nb, "{s}norm.weight", .{pfx}), .bf16, &.{h});
    w.final_norm = try w.uploadRaw(d, norm_t.bytes);
    w.lm_head = try stage.loadMat(gpa, &w.buffers, &w.device_bytes, ck, "lm_head", cfg.vocab, h);

    w.layers = try gpa.alloc(Q4LayerWeights, cfg.layers);
    for (w.layers, 0..) |*ly, li| {
        ly.* = .{};
        ly.input_layernorm = try loadNorm(&w, d, ck, &nb, pfx, li, "input_layernorm.weight", h);
        ly.post_attention_layernorm = try loadNorm(&w, d, ck, &nb, pfx, li, "post_attention_layernorm.weight", h);
        ly.pre_feedforward_layernorm = try loadNorm(&w, d, ck, &nb, pfx, li, "pre_feedforward_layernorm.weight", h);
        ly.post_feedforward_layernorm = try loadNorm(&w, d, ck, &nb, pfx, li, "post_feedforward_layernorm.weight", h);
        ly.q_proj = try loadLayerMat(&stage, &w, ck, &nb, pfx, li, "self_attn.q_proj", q_dim, h);
        ly.k_proj = try loadLayerMat(&stage, &w, ck, &nb, pfx, li, "self_attn.k_proj", kv_dim, h);
        ly.v_proj = try loadLayerMat(&stage, &w, ck, &nb, pfx, li, "self_attn.v_proj", kv_dim, h);
        ly.gate_proj = try loadLayerMat(&stage, &w, ck, &nb, pfx, li, "self_attn.gate_proj", q_dim, h);
        ly.o_proj = try loadLayerMat(&stage, &w, ck, &nb, pfx, li, "self_attn.o_proj", h, q_dim);
        ly.mlp_gate_proj = try loadLayerMat(&stage, &w, ck, &nb, pfx, li, "mlp.gate_proj", inter, h);
        ly.mlp_up_proj = try loadLayerMat(&stage, &w, ck, &nb, pfx, li, "mlp.up_proj", inter, h);
        ly.mlp_down_proj = try loadLayerMat(&stage, &w, ck, &nb, pfx, li, "mlp.down_proj", h, inter);
    }
    return w;
}

fn loadNorm(
    w: *Q4Weights,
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

fn loadLayerMat(
    st: *RepackStage,
    w: *Q4Weights,
    ck: *core.Checkpoint,
    nb: *[256]u8,
    pfx: []const u8,
    li: usize,
    suffix: []const u8,
    n: usize,
    k: usize,
) !Q4Mat {
    const prefix = try std.fmt.bufPrint(nb, "{s}layers.{d}.{s}", .{ pfx, li, suffix });
    return st.loadMat(w.gpa, &w.buffers, &w.device_bytes, ck, prefix, n, k);
}
