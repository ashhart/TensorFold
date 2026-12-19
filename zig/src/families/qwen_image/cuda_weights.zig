//! Direct safetensors weight loader for Qwen-Image-2.1 DiT on CUDA (fused qkv/gate_up, LoRA merge, NVFP4 quant).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("config.zig");
const ks = @import("cuda_kernels.zig");
const fp4 = @import("cuda_nvfp4.zig");

const H = cfg.hidden;
const F = cfg.mlp_width;

pub const BlockWeights = struct {
    norm_q: u64,
    norm_k: u64,
    qkv: u64, // BF16 if null qkv_fp4
    to_out: u64,
    gate_up: u64,
    mlp_out: u64,
    qkv_fp4: ?fp4.Fp4Weight = null,
    to_out_fp4: ?fp4.Fp4Weight = null,
    gate_up_fp4: ?fp4.Fp4Weight = null,
    mlp_out_fp4: ?fp4.Fp4Weight = null,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    ck: core.Checkpoint,
    precision: fp4.Precision = .bf16,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    img_in: u64 = 0,
    text_norm: u64 = 0,
    txt_in_1: u64 = 0,
    txt_in_2: u64 = 0,
    t_lin1: u64 = 0,
    t_lin2: u64 = 0,
    modulation: u64 = 0,
    norm_out_lin: u64 = 0,
    proj_out: u64 = 0,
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
            std.log.err("qwen-image: tensor {s} shape/dtype mismatch", .{name});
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
                std.log.err("qwen-image: fused tensor {s} mismatch", .{nm});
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
        // Free original BF16 buffer from w.buffers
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

fn applyLora(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const ks.Kernels,
    gemms: *cuda.vit.Gemms,
    w: *Weights,
    lora_path: []const u8,
    lora_scale: f32,
) !void {
    var lck: core.Checkpoint = .{ .gpa = gpa, .io = io };
    defer lck.close();
    const dir = std.fs.path.dirname(lora_path) orelse ".";
    const base = std.fs.path.basename(lora_path);
    try lck.add(dir, base);

    const max_elems = 12288 * 4096;
    var a_f32_buf = try cuda.DeviceBuffer.alloc(d, 64 * 12288 * 4);
    defer a_f32_buf.free();
    var a_bf16_buf = try cuda.DeviceBuffer.alloc(d, 64 * 12288 * 2);
    defer a_bf16_buf.free();
    var b_f32_buf = try cuda.DeviceBuffer.alloc(d, 12288 * 64 * 4);
    defer b_f32_buf.free();
    var b_bf16_buf = try cuda.DeviceBuffer.alloc(d, 12288 * 64 * 2);
    defer b_bf16_buf.free();
    var delta_buf = try cuda.DeviceBuffer.alloc(d, max_elems * 4);
    defer delta_buf.free();

    const host_at = try gpa.alloc(f32, 64 * 12288);
    defer gpa.free(host_at);

    const targets = [_]struct { suffix: []const u8, n: usize, kin: usize }{
        .{ .suffix = "attn.to_q", .n = H, .kin = H },
        .{ .suffix = "attn.to_k", .n = H, .kin = H },
        .{ .suffix = "attn.to_v", .n = H, .kin = H },
        .{ .suffix = "attn.to_out.0", .n = H, .kin = H },
        .{ .suffix = "img_mlp.gate_layer", .n = F, .kin = H },
        .{ .suffix = "img_mlp.proj", .n = F, .kin = H },
        .{ .suffix = "img_mlp.out", .n = H, .kin = F },
    };

    var name_a: [160]u8 = undefined;
    var name_b: [160]u8 = undefined;
    var merged: usize = 0;

    for (0..cfg.layers) |layer| {
        const bw = w.blocks[layer];
        const dst_ptrs = [7]u64{
            bw.qkv,
            bw.qkv + H * H * 2,
            bw.qkv + 2 * H * H * 2,
            bw.to_out,
            bw.gate_up,
            bw.gate_up + F * H * 2,
            bw.mlp_out,
        };
        for (targets, dst_ptrs) |tgt, dst_ptr| {
            const ka = try std.fmt.bufPrint(&name_a, "transformer.transformer_blocks.{d}.{s}.lora_A.weight", .{ layer, tgt.suffix });
            const kb = try std.fmt.bufPrint(&name_b, "transformer.transformer_blocks.{d}.{s}.lora_B.weight", .{ layer, tgt.suffix });
            const ta = lck.get(ka) catch continue;
            const tb = try lck.get(kb);
            if (ta.rank != 2 or tb.rank != 2) return error.UnexpectedTensor;
            const rank = ta.shape[0];
            if (rank > 64 or ta.shape[1] != tgt.kin or tb.shape[0] != tgt.n or tb.shape[1] != rank) return error.UnexpectedTensor;

            if (tb.dtype == .f32) {
                try b_f32_buf.uploadAsync(0, tb.bytes, s.handle);
                try ks.castF32Bf16(k, s, b_f32_buf.ptr, b_bf16_buf.ptr, tgt.n * rank);
            } else if (tb.dtype == .bf16) {
                try b_bf16_buf.uploadAsync(0, tb.bytes, s.handle);
            } else return error.UnexpectedTensor;

            if (ta.dtype == .f32) {
                const asrc: []align(1) const f32 = @alignCast(std.mem.bytesAsSlice(f32, ta.bytes));
                for (0..tgt.kin) |col| {
                    for (0..rank) |r| host_at[col * rank + r] = asrc[r * tgt.kin + col];
                }
                try a_f32_buf.uploadAsync(0, std.mem.sliceAsBytes(host_at[0 .. tgt.kin * rank]), s.handle);
                try ks.castF32Bf16(k, s, a_f32_buf.ptr, a_bf16_buf.ptr, tgt.kin * rank);
            } else if (ta.dtype == .bf16) {
                const asrc: []align(1) const u16 = @alignCast(std.mem.bytesAsSlice(u16, ta.bytes));
                const dst16 = try gpa.alloc(u16, tgt.kin * rank);
                defer gpa.free(dst16);
                for (0..tgt.kin) |col| {
                    for (0..rank) |r| dst16[col * rank + r] = asrc[r * tgt.kin + col];
                }
                try a_bf16_buf.uploadAsync(0, std.mem.sliceAsBytes(dst16), s.handle);
            } else return error.UnexpectedTensor;

            try gemms.run(s, b_bf16_buf.ptr, a_bf16_buf.ptr, delta_buf.ptr, tgt.n, tgt.kin, rank, .f32);
            try ks.loraAdd(k, s, dst_ptr, delta_buf.ptr, tgt.n * tgt.kin, lora_scale);
            merged += 1;
        }
    }
    try s.synchronize();
    if (merged > 0) std.log.info("qwen-image: merged {d} LoRA tensors from {s} (scale={d:.2})", .{ merged, base, lora_scale });
}

pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const ks.Kernels,
    qk: ?*const fp4.QuantKernels,
    gemms: *cuda.vit.Gemms,
    dir: []const u8,
    precision: fp4.Precision,
    lora_path: ?[]const u8,
    lora_scale: f32,
) !*Weights {
    const w = try gpa.create(Weights);
    w.* = .{ .gpa = gpa, .ck = .{ .gpa = gpa, .io = io }, .precision = precision };
    errdefer w.deinit();

    try w.ck.add(dir, "diffusion_pytorch_model.safetensors");
    w.img_in = try w.take(d, "img_in.weight", &.{ H, cfg.channels });
    w.text_norm = try w.take(d, "txt_in.text_norm.weight", &.{H});
    w.txt_in_1 = try w.take(d, "txt_in.in_layer.weight", &.{ H, H });
    w.txt_in_2 = try w.take(d, "txt_in.out_layer.weight", &.{ H, H });
    w.t_lin1 = try w.take(d, "time_text_embed.timestep_embedder.linear_1.weight", &.{ H, cfg.time_dim });
    w.t_lin2 = try w.take(d, "time_text_embed.timestep_embedder.linear_2.weight", &.{ H, H });
    w.modulation = try w.take(d, "modulation.1.weight", &.{ 4 * H, H });
    w.norm_out_lin = try w.take(d, "norm_out.linear.weight", &.{ H, H });
    w.proj_out = try w.take(d, "proj_out.weight", &.{ cfg.channels, H });

    var nbuf: [128]u8 = undefined;
    var kq: [128]u8 = undefined;
    var kk: [128]u8 = undefined;
    var kv: [128]u8 = undefined;
    var kg: [128]u8 = undefined;
    var kp: [128]u8 = undefined;

    for (0..cfg.layers) |i| {
        w.blocks[i] = .{
            .norm_q = try w.take(d, try std.fmt.bufPrint(&nbuf, "transformer_blocks.{d}.attn.norm_q.weight", .{i}), &.{cfg.head_dim}),
            .norm_k = try w.take(d, try std.fmt.bufPrint(&nbuf, "transformer_blocks.{d}.attn.norm_k.weight", .{i}), &.{cfg.head_dim}),
            .qkv = try w.takeFused(d, s, &.{
                try std.fmt.bufPrint(&kq, "transformer_blocks.{d}.attn.to_q.weight", .{i}),
                try std.fmt.bufPrint(&kk, "transformer_blocks.{d}.attn.to_k.weight", .{i}),
                try std.fmt.bufPrint(&kv, "transformer_blocks.{d}.attn.to_v.weight", .{i}),
            }, H, H),
            .to_out = try w.take(d, try std.fmt.bufPrint(&nbuf, "transformer_blocks.{d}.attn.to_out.0.weight", .{i}), &.{ H, H }),
            .gate_up = try w.takeFused(d, s, &.{
                try std.fmt.bufPrint(&kg, "transformer_blocks.{d}.img_mlp.gate_layer.weight", .{i}),
                try std.fmt.bufPrint(&kp, "transformer_blocks.{d}.img_mlp.proj.weight", .{i}),
            }, F, H),
            .mlp_out = try w.take(d, try std.fmt.bufPrint(&nbuf, "transformer_blocks.{d}.img_mlp.out.weight", .{i}), &.{ H, F }),
        };
    }
    try s.synchronize();
    if (w.ck.unused() != 0) {
        std.log.err("qwen-image: {d} unused transformer tensors", .{w.ck.unused()});
        return error.UnexpectedTensors;
    }
    if (lora_path) |lp| try applyLora(gpa, io, d, s, k, gemms, w, lp, lora_scale);

    if (precision != .bf16) {
        const qkp = qk orelse return error.MissingQuantKernels;
        var amax_tmp = try cuda.DeviceBuffer.alloc(d, 4);
        defer amax_tmp.free();
        for (0..cfg.layers) |i| {
            w.blocks[i].qkv_fp4 = try w.quantizeOwnedBf16(d, s, qkp, amax_tmp.ptr, w.blocks[i].qkv, 3 * H, H);
            w.blocks[i].qkv = 0;
            w.blocks[i].to_out_fp4 = try w.quantizeOwnedBf16(d, s, qkp, amax_tmp.ptr, w.blocks[i].to_out, H, H);
            w.blocks[i].to_out = 0;
            w.blocks[i].gate_up_fp4 = try w.quantizeOwnedBf16(d, s, qkp, amax_tmp.ptr, w.blocks[i].gate_up, 2 * F, H);
            w.blocks[i].gate_up = 0;
            if (precision == .nvfp4 or (precision == .nvfp4_hybrid and i >= 2 and i < cfg.layers - 4)) {
                w.blocks[i].mlp_out_fp4 = try w.quantizeOwnedBf16(d, s, qkp, amax_tmp.ptr, w.blocks[i].mlp_out, H, F);
                w.blocks[i].mlp_out = 0;
            }
        }
    }
    return w;
}
