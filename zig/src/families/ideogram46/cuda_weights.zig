//! Direct safetensors weight loader for Ideogram 4.6 dev DiT on CUDA, with fused qkv / w13 and GPU NVFP4 quantization.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("config.zig");
const fp4 = @import("cuda_nvfp4.zig");

const H = cfg.hidden;
const F = cfg.mlp_width;
const A = cfg.adaln_dim;

pub const BlockWeights = struct {
    norm_1: u64,
    norm_2: u64,
    ffn_norm_1: u64,
    ffn_norm_2: u64,
    adaln_w: u64, // [4 * H, 512] bf16
    adaln_b: u64, // [4 * H] bf16
    norm_q: u64,
    norm_k: u64,
    qkv: u64,
    to_out: u64,
    w13: u64,
    w2: u64,
    qkv_fp4: ?fp4.Fp4Weight = null,
    to_out_fp4: ?fp4.Fp4Weight = null,
    w13_fp4: ?fp4.Fp4Weight = null,
    w2_fp4: ?fp4.Fp4Weight = null,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    ck: core.Checkpoint,
    precision: fp4.Precision = .bf16,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,

    input_proj_w: u64 = 0,
    input_proj_b: u64 = 0,
    ref_latent_proj_w: u64 = 0,
    ref_latent_proj_b: u64 = 0,
    llm_cond_norm: u64 = 0,
    llm_cond_proj_w: u64 = 0,
    llm_cond_proj_b: u64 = 0,
    t_mlp_in_w: u64 = 0,
    t_mlp_in_b: u64 = 0,
    t_mlp_out_w: u64 = 0,
    t_mlp_out_b: u64 = 0,
    adaln_proj_w: u64 = 0,
    adaln_proj_b: u64 = 0,
    img_ind_emb: u64 = 0,
    ref_ind_emb: u64 = 0,
    final_norm_mod_w: u64 = 0,
    final_norm_mod_b: u64 = 0,
    final_lin_w: u64 = 0,
    final_lin_b: u64 = 0,

    blocks: [cfg.layers]BlockWeights = undefined,
    bytes: u64 = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.ck.close();
        w.gpa.destroy(w);
    }

    fn allocBuf(w: *Weights, d: *const cuda.Driver, byte_len: usize) !cuda.DeviceBuffer {
        const b = try cuda.DeviceBuffer.alloc(d, byte_len);
        errdefer {
            var owned = b;
            owned.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += byte_len;
        return b;
    }

    fn take(w: *Weights, d: *const cuda.Driver, name: []const u8, shape: []const usize) !u64 {
        const t = try w.ck.get(name);
        if (t.dtype != .bf16 or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) {
            std.log.err("ideogram46: tensor {s} shape/dtype mismatch (rank={d})", .{ name, t.rank });
            return error.UnexpectedTensor;
        }
        const b = try cuda.DeviceBuffer.fromHost(d, t.bytes);
        errdefer {
            var owned = b;
            owned.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += b.len;
        return b.ptr;
    }

    fn takeFused(w: *Weights, d: *const cuda.Driver, s: cuda.Stream, names_list: []const []const u8, rows_each: usize, cols: usize) !u64 {
        const each_bytes = rows_each * cols * 2;
        const total = names_list.len * each_bytes;
        const b = try w.allocBuf(d, total);
        for (names_list, 0..) |nm, idx| {
            const t = try w.ck.get(nm);
            if (t.dtype != .bf16 or t.rank != 2 or t.shape[0] != rows_each or t.shape[1] != cols or t.bytes.len != each_bytes) {
                std.log.err("ideogram46: fused tensor {s} mismatch", .{nm});
                return error.UnexpectedTensor;
            }
            try b.uploadAsync(idx * each_bytes, t.bytes, s.handle);
        }
        return b.ptr;
    }

    fn quantizeOwnedBf16(w: *Weights, d: *const cuda.Driver, s: cuda.Stream, qk: *const fp4.QuantKernels, amax_u32: u64, bf16_ptr: u64, n: usize, kin: usize) !fp4.Fp4Weight {
        const q_buf = try w.allocBuf(d, n * kin / 2);
        const s_buf = try w.allocBuf(d, fp4.scaleBytes(n, kin));
        const t_buf = try w.allocBuf(d, 4);
        try qk.runAbsmax(d, s, bf16_ptr, amax_u32, n * kin);
        try qk.runQuant(s, bf16_ptr, amax_u32, 0, q_buf.ptr, s_buf.ptr, t_buf.ptr, 0, 0, n, kin, n);
        try s.synchronize();
        for (w.buffers.items, 0..) |buf, idx| {
            if (buf.ptr == bf16_ptr) {
                w.bytes -= buf.len;
                var old = w.buffers.swapRemove(idx);
                old.free();
                break;
            }
        }
        return .{ .q = q_buf.ptr, .s = s_buf.ptr, .t = t_buf.ptr, .n = n, .k = kin };
    }
};

pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    s: cuda.Stream,
    dit_dir: []const u8,
    precision: fp4.Precision,
    qk: ?*const fp4.QuantKernels,
) !*Weights {
    const w = try gpa.create(Weights);
    errdefer gpa.destroy(w);
    w.* = .{ .gpa = gpa, .ck = .{ .gpa = gpa, .io = io }, .precision = precision };
    errdefer {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(gpa);
        w.ck.close();
    }

    const shards = [_][]const u8{
        "diffusion_pytorch_model-00001-of-00002.safetensors",
        "diffusion_pytorch_model-00002-of-00002.safetensors",
    };
    for (shards) |sh| try w.ck.add(dit_dir, sh);

    w.input_proj_w = try w.take(d, "input_proj.weight", &.{ H, cfg.in_channels });
    w.input_proj_b = try w.take(d, "input_proj.bias", &.{H});
    w.ref_latent_proj_w = try w.take(d, "ref_latent_proj.weight", &.{ H, cfg.ref_in_channels });
    w.ref_latent_proj_b = try w.take(d, "ref_latent_proj.bias", &.{H});
    w.llm_cond_norm = try w.take(d, "llm_cond_norm.weight", &.{cfg.llm_features_dim});
    w.llm_cond_proj_w = try w.take(d, "llm_cond_proj.weight", &.{ H, cfg.llm_features_dim });
    w.llm_cond_proj_b = try w.take(d, "llm_cond_proj.bias", &.{H});

    w.t_mlp_in_w = try w.take(d, "t_embedding.mlp_in.weight", &.{ H, H });
    w.t_mlp_in_b = try w.take(d, "t_embedding.mlp_in.bias", &.{H});
    w.t_mlp_out_w = try w.take(d, "t_embedding.mlp_out.weight", &.{ H, H });
    w.t_mlp_out_b = try w.take(d, "t_embedding.mlp_out.bias", &.{H});
    w.adaln_proj_w = try w.take(d, "adaln_proj.weight", &.{ A, H });
    w.adaln_proj_b = try w.take(d, "adaln_proj.bias", &.{A});

    w.img_ind_emb = try w.take(d, "embed_image_indicator.weight", &.{ 2, H });
    w.ref_ind_emb = try w.take(d, "reference_latent_indicator.weight", &.{ 2, H });

    w.final_norm_mod_w = try w.take(d, "final_layer.adaln_modulation.weight", &.{ H, A });
    w.final_norm_mod_b = try w.take(d, "final_layer.adaln_modulation.bias", &.{H});
    w.final_lin_w = try w.take(d, "final_layer.linear.weight", &.{ cfg.in_channels, H });
    w.final_lin_b = try w.take(d, "final_layer.linear.bias", &.{cfg.in_channels});

    var amax_tmp = if (precision != .bf16) try cuda.DeviceBuffer.alloc(d, 4) else cuda.DeviceBuffer{ .d = d, .ptr = 0, .len = 0 };
    defer if (amax_tmp.ptr != 0) amax_tmp.free();

    var n0: [128]u8 = undefined;
    var n1: [128]u8 = undefined;
    var n2: [128]u8 = undefined;

    for (0..cfg.layers) |i| {
        const b = &w.blocks[i];
        b.* = .{
            .norm_1 = try w.take(d, try std.fmt.bufPrint(&n0, "layers.{d}.attention_norm1.weight", .{i}), &.{H}),
            .norm_2 = try w.take(d, try std.fmt.bufPrint(&n0, "layers.{d}.attention_norm2.weight", .{i}), &.{H}),
            .ffn_norm_1 = try w.take(d, try std.fmt.bufPrint(&n0, "layers.{d}.ffn_norm1.weight", .{i}), &.{H}),
            .ffn_norm_2 = try w.take(d, try std.fmt.bufPrint(&n0, "layers.{d}.ffn_norm2.weight", .{i}), &.{H}),
            .adaln_w = try w.take(d, try std.fmt.bufPrint(&n0, "layers.{d}.adaln_modulation.weight", .{i}), &.{ 4 * H, A }),
            .adaln_b = try w.take(d, try std.fmt.bufPrint(&n0, "layers.{d}.adaln_modulation.bias", .{i}), &.{4 * H}),
            .norm_q = try w.take(d, try std.fmt.bufPrint(&n0, "layers.{d}.attention.norm_q.weight", .{i}), &.{cfg.head_dim}),
            .norm_k = try w.take(d, try std.fmt.bufPrint(&n0, "layers.{d}.attention.norm_k.weight", .{i}), &.{cfg.head_dim}),
            .qkv = try w.takeFused(d, s, &.{
                try std.fmt.bufPrint(&n0, "layers.{d}.attention.to_q.weight", .{i}),
                try std.fmt.bufPrint(&n1, "layers.{d}.attention.to_k.weight", .{i}),
                try std.fmt.bufPrint(&n2, "layers.{d}.attention.to_v.weight", .{i}),
            }, H, H),
            .to_out = try w.take(d, try std.fmt.bufPrint(&n0, "layers.{d}.attention.to_out.0.weight", .{i}), &.{ H, H }),
            .w13 = try w.takeFused(d, s, &.{
                try std.fmt.bufPrint(&n0, "layers.{d}.feed_forward.w1.weight", .{i}),
                try std.fmt.bufPrint(&n1, "layers.{d}.feed_forward.w3.weight", .{i}),
            }, F, H),
            .w2 = try w.take(d, try std.fmt.bufPrint(&n0, "layers.{d}.feed_forward.w2.weight", .{i}), &.{ H, F }),
        };
        if (precision != .bf16) {
            const qkp = qk orelse return error.MissingQuantKernels;
            b.qkv_fp4 = try w.quantizeOwnedBf16(d, s, qkp, amax_tmp.ptr, b.qkv, 3 * H, H);
            b.qkv = 0;
            b.to_out_fp4 = try w.quantizeOwnedBf16(d, s, qkp, amax_tmp.ptr, b.to_out, H, H);
            b.to_out = 0;
            b.w13_fp4 = try w.quantizeOwnedBf16(d, s, qkp, amax_tmp.ptr, b.w13, 2 * F, H);
            b.w13 = 0;
            const keep_w2_bf16 = (precision == .nvfp4_sel) or (precision == .nvfp4_hybrid and (i < 2 or i >= cfg.layers - 2));
            if (!keep_w2_bf16) {
                b.w2_fp4 = try w.quantizeOwnedBf16(d, s, qkp, amax_tmp.ptr, b.w2, H, F);
                b.w2 = 0;
            }
        }
    }
    try s.synchronize();
    return w;
}
