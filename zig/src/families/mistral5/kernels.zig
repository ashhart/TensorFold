//! CUDA kernel wrappers and cuBLASLt GEMM dispatcher for Mistral 5 NemoChonk (Wave 2: MTP + Draft-MXFP4 + Snapshots).
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;

pub const LinearWeight = struct {
    data: abi.DevicePtr = 0,
    scale: abi.DevicePtr = 0, // 0 => BF16, != 0 => MXFP8 (E4M3 + UE8M0)
};

pub const Mxfp4Weight = struct {
    codes: abi.DevicePtr = 0,
    scales: abi.DevicePtr = 0,
};

pub const Kernels = struct {
    driver: *const cuda.Driver,
    module: cuda.Module,
    lt: cuda.cublaslt.Library,
    lt_handle: cuda.cublaslt.Handle,
    lt_workspace: cuda.DeviceBuffer,
    dequant_scratch: cuda.DeviceBuffer,

    f_embed_wide_init: cuda.Function,
    f_wide_read_rms: cuda.Function,
    f_wide_write: cuda.Function,
    f_rms_norm: cuda.Function,
    f_layer_norm: cuda.Function,
    f_bf16_gemv: cuda.Function,
    f_bf16_gemv_f32: cuda.Function,
    f_bf16_gemv_m1: cuda.Function,
    f_bf16_gemv_f32_m1: cuda.Function,
    f_bf16_gemv_m4: cuda.Function,
    f_bf16_gemv_f32_m4: cuda.Function,
    f_bf16_gemv_m5: cuda.Function,
    f_bf16_gemv_f32_m5: cuda.Function,
    f_bf16_gemv_m6: cuda.Function,
    f_bf16_gemv_f32_m6: cuda.Function,
    f_bf16_gemv_m4_fused6: cuda.Function,
    f_mxfp8_gemv: cuda.Function,
    f_mxfp8_gemv_f32: cuda.Function,
    f_mxfp8_gemv_m1: cuda.Function,
    f_mxfp8_gemv_f32_m1: cuda.Function,
    f_mxfp8_gemv_m4: cuda.Function,
    f_mxfp8_gemv_f32_m4: cuda.Function,
    f_mxfp8_gemv_m5: cuda.Function,
    f_mxfp8_gemv_f32_m5: cuda.Function,
    f_mxfp8_gemv_m6: cuda.Function,
    f_mxfp8_gemv_f32_m6: cuda.Function,
    f_mxfp8_gemv_m4_fused4: cuda.Function,
    f_quant_bf16_to_mxfp8: cuda.Function,
    f_dequant_mxfp8_to_bf16: cuda.Function,
    f_clamped_relu2: cuda.Function,
    f_gdp_conv_silu: cuda.Function,
    f_gdp_conv_silu_snap: cuda.Function,
    f_gdp_householder3: cuda.Function,
    f_gdp_householder3_snap: cuda.Function,
    f_gdp_o_norm: cuda.Function,
    f_dsa_kv_write_fp8: cuda.Function,
    f_dsa_attn_fp8: cuda.Function,
    f_moe_route: cuda.Function,
    f_moe_mxfp4_fc1_act: cuda.Function,
    f_moe_mxfp4_fc2_part: cuda.Function,
    f_moe_reduce_rms: cuda.Function,
    f_moe_fill_resident_ptrs: cuda.Function,
    f_bf16_to_f32: cuda.Function,
    f_argmax_stage1: cuda.Function,
    f_argmax_stage2: cuda.Function,
    // Wave 2 MTP + Draft-MXFP4 + Rollback
    f_mtp_embed_concat_norm: cuda.Function,
    f_add_rms_norm: cuda.Function,
    f_quant_bf16_to_mxfp4: cuda.Function,
    f_mxfp4_gemv_f32: cuda.Function,
    f_copy_f32_strided: cuda.Function,
    f_copy_u16_strided: cuda.Function,
    f_moe_group_unique_resident: cuda.Function,
    f_moe_mxfp4_fc1_grouped: cuda.Function,
    f_moe_mxfp4_fc1_multi: cuda.Function,
    f_moe_mxfp4_fc2_grouped: cuda.Function,
    f_moe_mxfp4_fc2_multi: cuda.Function,
    f_moe_prefill_bucket: cuda.Function,
    f_moe_mxfp4_fc1_prefill: cuda.Function,
    f_moe_mxfp4_fc2_prefill: cuda.Function,
    // H2 (Signed Block-256 FWHT 2-Bit Lloyd-Max)
    f_signed_fwht256_bf16: cuda.Function,
    f_quant_mxfp4_to_h2: cuda.Function,
    f_moe_h2_fc1_act: cuda.Function,
    f_moe_h2_fc2_part: cuda.Function,
    f_moe_h2_fc1_grouped: cuda.Function,
    f_moe_h2_fc1_multi: cuda.Function,
    f_moe_h2_fc2_grouped: cuda.Function,
    f_moe_h2_fc2_multi: cuda.Function,
    f_moe_h2_fc1_prefill: cuda.Function,
    f_moe_h2_fc2_prefill: cuda.Function,
    // H3 (Signed Block-256 FWHT 3-Bit Lloyd-Max, 14.64 dB SQNR)
    f_quant_mxfp4_to_h3: cuda.Function,
    f_moe_h3_fc1_act: cuda.Function,
    f_moe_h3_fc2_part: cuda.Function,
    f_moe_h3_fc1_grouped: cuda.Function,
    f_moe_h3_fc1_multi: cuda.Function,
    f_moe_h3_fc2_grouped: cuda.Function,
    f_moe_h3_fc2_multi: cuda.Function,
    f_moe_h3_fc1_prefill: cuda.Function,
    f_moe_h3_fc2_prefill: cuda.Function,

    pub fn init(driver: *const cuda.Driver, fatbin_bytes: []const u8) !Kernels {
        const gpa = std.heap.c_allocator;
        const aligned = try gpa.alignedAlloc(u8, .@"8", fatbin_bytes.len);
        defer gpa.free(aligned);
        @memcpy(aligned, fatbin_bytes);

        const module = try cuda.Module.load(driver, aligned);
        errdefer {
            var m = module;
            m.unload();
        }

        const lt = try cuda.cublaslt.Library.open();
        var lt_handle: cuda.cublaslt.Handle = null;
        try lt.check(lt.api.cublasLtCreate(&lt_handle), "cublasLtCreate");
        const lt_ws = try cuda.DeviceBuffer.alloc(driver, 32 * 1024 * 1024);
        const dq_ws = try cuda.DeviceBuffer.alloc(driver, 256 * 1024 * 1024);

        return .{
            .driver = driver,
            .module = module,
            .lt = lt,
            .lt_handle = lt_handle,
            .lt_workspace = lt_ws,
            .dequant_scratch = dq_ws,
            .f_embed_wide_init = try module.function("m5_embed_wide_init"),
            .f_wide_read_rms = try module.function("m5_wide_read_rms"),
            .f_wide_write = try module.function("m5_wide_write"),
            .f_rms_norm = try module.function("m5_rms_norm"),
            .f_layer_norm = try module.function("m5_layer_norm"),
            .f_bf16_gemv = try module.function("m5_bf16_gemv"),
            .f_bf16_gemv_f32 = try module.function("m5_bf16_gemv_f32"),
            .f_bf16_gemv_m1 = try module.function("m5_bf16_gemv_m1"),
            .f_bf16_gemv_f32_m1 = try module.function("m5_bf16_gemv_f32_m1"),
            .f_bf16_gemv_m4 = try module.function("m5_bf16_gemv_m4"),
            .f_bf16_gemv_f32_m4 = try module.function("m5_bf16_gemv_f32_m4"),
            .f_bf16_gemv_m5 = try module.function("m5_bf16_gemv_m5"),
            .f_bf16_gemv_f32_m5 = try module.function("m5_bf16_gemv_f32_m5"),
            .f_bf16_gemv_m6 = try module.function("m5_bf16_gemv_m6"),
            .f_bf16_gemv_f32_m6 = try module.function("m5_bf16_gemv_f32_m6"),
            .f_bf16_gemv_m4_fused6 = try module.function("m5_bf16_gemv_m4_fused6"),
            .f_mxfp8_gemv = try module.function("m5_mxfp8_gemv"),
            .f_mxfp8_gemv_f32 = try module.function("m5_mxfp8_gemv_f32"),
            .f_mxfp8_gemv_m1 = try module.function("m5_mxfp8_gemv_m1"),
            .f_mxfp8_gemv_f32_m1 = try module.function("m5_mxfp8_gemv_f32_m1"),
            .f_mxfp8_gemv_m4 = try module.function("m5_mxfp8_gemv_m4"),
            .f_mxfp8_gemv_f32_m4 = try module.function("m5_mxfp8_gemv_f32_m4"),
            .f_mxfp8_gemv_m5 = try module.function("m5_mxfp8_gemv_m5"),
            .f_mxfp8_gemv_f32_m5 = try module.function("m5_mxfp8_gemv_f32_m5"),
            .f_mxfp8_gemv_m6 = try module.function("m5_mxfp8_gemv_m6"),
            .f_mxfp8_gemv_f32_m6 = try module.function("m5_mxfp8_gemv_f32_m6"),
            .f_mxfp8_gemv_m4_fused4 = try module.function("m5_mxfp8_gemv_m4_fused4"),
            .f_quant_bf16_to_mxfp8 = try module.function("m5_quant_bf16_to_mxfp8"),
            .f_dequant_mxfp8_to_bf16 = try module.function("m5_dequant_mxfp8_to_bf16"),
            .f_clamped_relu2 = try module.function("m5_clamped_relu2"),
            .f_gdp_conv_silu = try module.function("m5_gdp_conv_silu"),
            .f_gdp_conv_silu_snap = try module.function("m5_gdp_conv_silu_snap"),
            .f_gdp_householder3 = try module.function("m5_gdp_householder3"),
            .f_gdp_householder3_snap = try module.function("m5_gdp_householder3_snap"),
            .f_gdp_o_norm = try module.function("m5_gdp_o_norm"),
            .f_dsa_kv_write_fp8 = try module.function("m5_dsa_kv_write_fp8"),
            .f_dsa_attn_fp8 = try module.function("m5_dsa_attn_fp8"),
            .f_moe_route = try module.function("m5_moe_route"),
            .f_moe_mxfp4_fc1_act = try module.function("m5_moe_mxfp4_fc1_act"),
            .f_moe_mxfp4_fc2_part = try module.function("m5_moe_mxfp4_fc2_part"),
            .f_moe_reduce_rms = try module.function("m5_moe_reduce_rms"),
            .f_moe_fill_resident_ptrs = try module.function("m5_moe_fill_resident_ptrs"),
            .f_bf16_to_f32 = try module.function("m5_bf16_to_f32"),
            .f_argmax_stage1 = try module.function("m5_argmax_stage1"),
            .f_argmax_stage2 = try module.function("m5_argmax_stage2"),
            .f_mtp_embed_concat_norm = try module.function("m5_mtp_embed_concat_norm"),
            .f_add_rms_norm = try module.function("m5_add_rms_norm"),
            .f_quant_bf16_to_mxfp4 = try module.function("m5_quant_bf16_to_mxfp4"),
            .f_mxfp4_gemv_f32 = try module.function("m5_mxfp4_gemv_f32"),
            .f_copy_f32_strided = try module.function("m5_copy_f32_strided"),
            .f_copy_u16_strided = try module.function("m5_copy_u16_strided"),
            .f_moe_group_unique_resident = try module.function("m5_moe_group_unique_resident"),
            .f_moe_mxfp4_fc1_grouped = try module.function("m5_moe_mxfp4_fc1_grouped"),
            .f_moe_mxfp4_fc1_multi = try module.function("m5_moe_mxfp4_fc1_multi"),
            .f_moe_mxfp4_fc2_multi = try module.function("m5_moe_mxfp4_fc2_multi"),
            .f_moe_prefill_bucket = try module.function("m5_moe_prefill_bucket"),
            .f_moe_mxfp4_fc1_prefill = try module.function("m5_moe_mxfp4_fc1_prefill"),
            .f_moe_mxfp4_fc2_prefill = try module.function("m5_moe_mxfp4_fc2_prefill"),
            .f_signed_fwht256_bf16 = try module.function("m5_signed_fwht256_bf16"),
            .f_quant_mxfp4_to_h2 = try module.function("m5_quant_mxfp4_to_h2"),
            .f_moe_h2_fc1_act = try module.function("m5_moe_h2_fc1_act"),
            .f_moe_h2_fc2_part = try module.function("m5_moe_h2_fc2_part"),
            .f_moe_h2_fc1_grouped = try module.function("m5_moe_h2_fc1_grouped"),
            .f_moe_h2_fc1_multi = try module.function("m5_moe_h2_fc1_multi"),
            .f_moe_h2_fc2_grouped = try module.function("m5_moe_h2_fc2_grouped"),
            .f_moe_h2_fc2_multi = try module.function("m5_moe_h2_fc2_multi"),
            .f_moe_h2_fc1_prefill = try module.function("m5_moe_h2_fc1_prefill"),
            .f_moe_h2_fc2_prefill = try module.function("m5_moe_h2_fc2_prefill"),
            .f_quant_mxfp4_to_h3 = try module.function("m5_quant_mxfp4_to_h3"),
            .f_moe_h3_fc1_act = try module.function("m5_moe_h3_fc1_act"),
            .f_moe_h3_fc2_part = try module.function("m5_moe_h3_fc2_part"),
            .f_moe_h3_fc1_grouped = try module.function("m5_moe_h3_fc1_grouped"),
            .f_moe_h3_fc1_multi = try module.function("m5_moe_h3_fc1_multi"),
            .f_moe_h3_fc2_grouped = try module.function("m5_moe_h3_fc2_grouped"),
            .f_moe_h3_fc2_multi = try module.function("m5_moe_h3_fc2_multi"),
            .f_moe_h3_fc1_prefill = try module.function("m5_moe_h3_fc1_prefill"),
            .f_moe_h3_fc2_prefill = try module.function("m5_moe_h3_fc2_prefill"),
            .f_moe_mxfp4_fc2_grouped = blk: {
                const f = try module.function("m5_moe_mxfp4_fc2_grouped");
                try f.allowDynamicShared(65536);
                break :blk f;
            },
        };
    }

    pub fn deinit(self: *Kernels) void {
        self.dequant_scratch.free();
        self.lt_workspace.free();
        _ = self.lt.api.cublasLtDestroy(self.lt_handle);
        self.module.unload();
        self.* = undefined;
    }

    inline fn launch(f: cuda.Function, grid: cuda.Dim3, block: cuda.Dim3, args: *cuda.Args, stream: cuda.Stream) !void {
        try cuda.launch.launch(f, .{ .grid = grid, .block = block }, stream, args);
    }

    pub fn quantBf16ToMxfp8(self: *const Kernels, src: abi.DevicePtr, qscale_f32: abi.DevicePtr, dst_q: abi.DevicePtr, dst_s: abi.DevicePtr, num_elements: usize, stream: cuda.Stream) !void {
        const ng = num_elements / 32;
        var args: cuda.Args = .{};
        args.add(src);
        args.add(qscale_f32);
        args.add(dst_q);
        args.add(dst_s);
        args.add(@as(u64, @intCast(ng)));
        try launch(self.f_quant_bf16_to_mxfp8, .{ .x = @intCast((ng + 7) / 8) }, .{ .x = 256 }, &args, stream);
    }

    pub fn quantBf16ToMxfp4(self: *const Kernels, src: abi.DevicePtr, dst_codes: abi.DevicePtr, dst_scales: abi.DevicePtr, num_elements: usize, stream: cuda.Stream) !void {
        const ng = num_elements / 32;
        var args: cuda.Args = .{};
        args.add(src);
        args.add(dst_codes);
        args.add(dst_scales);
        args.add(@as(u64, @intCast(ng)));
        try launch(self.f_quant_bf16_to_mxfp4, .{ .x = @intCast((ng + 7) / 8) }, .{ .x = 256 }, &args, stream);
    }

    pub fn mxfp4GemvF32(self: *const Kernels, x: abi.DevicePtr, w: Mxfp4Weight, y: abi.DevicePtr, N: usize, K: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x);
        args.add(w.codes);
        args.add(w.scales);
        args.add(y);
        args.add(@as(i32, @intCast(N)));
        args.add(@as(i32, @intCast(K)));
        try launch(self.f_mxfp4_gemv_f32, .{ .x = @intCast((N + 7) / 8) }, .{ .x = 256 }, &args, stream);
    }

    pub fn embedWideInit(self: *const Kernels, tok_ids: abi.DevicePtr, emb: abi.DevicePtr, streams: abi.DevicePtr, embed_out: abi.DevicePtr, T: usize, D: usize, num_streams: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(tok_ids);
        args.add(emb);
        args.add(streams);
        args.add(embed_out);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(D)));
        args.add(@as(i32, @intCast(num_streams)));
        try launch(self.f_embed_wide_init, .{ .x = @intCast((D + 255) / 256), .y = @intCast(T) }, .{ .x = 256 }, &args, stream);
    }

    pub fn wideReadRms(self: *const Kernels, streams: abi.DevicePtr, read_logit: abi.DevicePtr, norm_w: abi.DevicePtr, out: abi.DevicePtr, T: usize, D: usize, num_streams: usize, eps: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(streams);
        args.add(read_logit);
        args.add(norm_w);
        args.add(out);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(D)));
        args.add(@as(i32, @intCast(num_streams)));
        args.add(eps);
        try launch(self.f_wide_read_rms, .{ .x = @intCast(T) }, .{ .x = 256 }, &args, stream);
    }

    pub fn wideWrite(self: *const Kernels, streams: abi.DevicePtr, upd1: abi.DevicePtr, upd2: abi.DevicePtr, write_logit: abi.DevicePtr, retention_logit: abi.DevicePtr, T: usize, D: usize, num_streams: usize, max_forget: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(streams);
        args.add(upd1);
        args.add(upd2);
        args.add(write_logit);
        args.add(retention_logit);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(D)));
        args.add(@as(i32, @intCast(num_streams)));
        args.add(max_forget);
        try launch(self.f_wide_write, .{ .x = @intCast((D + 255) / 256), .y = @intCast(T) }, .{ .x = 256 }, &args, stream);
    }

    pub fn rmsNorm(self: *const Kernels, in_ptr: abi.DevicePtr, weight: abi.DevicePtr, out_ptr: abi.DevicePtr, T: usize, D: usize, eps: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(in_ptr);
        args.add(weight);
        args.add(out_ptr);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(D)));
        args.add(eps);
        try launch(self.f_rms_norm, .{ .x = @intCast(T) }, .{ .x = 256 }, &args, stream);
    }

    pub fn mtpEmbedConcatNorm(self: *const Kernels, tok_ids: abi.DevicePtr, emb: abi.DevicePtr, h_in: abi.DevicePtr, norm_e: abi.DevicePtr, norm_h: abi.DevicePtr, out_2d: abi.DevicePtr, T: usize, D: usize, eps: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(tok_ids);
        args.add(emb);
        args.add(h_in);
        args.add(norm_e);
        args.add(norm_h);
        args.add(out_2d);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(D)));
        args.add(eps);
        try launch(self.f_mtp_embed_concat_norm, .{ .x = @intCast(T) }, .{ .x = 256 }, &args, stream);
    }

    pub fn addRmsNorm(self: *const Kernels, a: abi.DevicePtr, b: abi.DevicePtr, c: abi.DevicePtr, weight: abi.DevicePtr, res_out: abi.DevicePtr, norm_out: abi.DevicePtr, T: usize, D: usize, eps: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(a);
        args.add(b);
        args.add(c);
        args.add(weight);
        args.add(res_out);
        args.add(norm_out);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(D)));
        args.add(eps);
        try launch(self.f_add_rms_norm, .{ .x = @intCast(T) }, .{ .x = 256 }, &args, stream);
    }

    pub fn linear(self: *const Kernels, x: abi.DevicePtr, w: LinearWeight, y: abi.DevicePtr, M: usize, N: usize, K: usize, out_f32: bool, stream: cuda.Stream) !void {
        if (w.scale != 0) {
            if (M <= 8) {
                const warps: usize = if (N <= 256) 1 else 8;
                if ((K & 15) == 0 and (M == 1 or M == 4 or M == 5 or M == 6)) {
                    var args: cuda.Args = .{};
                    args.add(x); args.add(w.data); args.add(w.scale); args.add(y);
                    args.add(@as(i32, @intCast(N))); args.add(@as(i32, @intCast(K)));
                    const f = switch (M) {
                        1 => if (out_f32) self.f_mxfp8_gemv_f32_m1 else self.f_mxfp8_gemv_m1,
                        4 => if (out_f32) self.f_mxfp8_gemv_f32_m4 else self.f_mxfp8_gemv_m4,
                        5 => if (out_f32) self.f_mxfp8_gemv_f32_m5 else self.f_mxfp8_gemv_m5,
                        else => if (out_f32) self.f_mxfp8_gemv_f32_m6 else self.f_mxfp8_gemv_m6,
                    };
                    try launch(f, .{ .x = @intCast((N + warps - 1) / warps) }, .{ .x = @intCast(warps * 32) }, &args, stream);
                    return;
                }
                var args: cuda.Args = .{};
                args.add(x); args.add(w.data); args.add(w.scale); args.add(y);
                args.add(@as(i32, @intCast(M))); args.add(@as(i32, @intCast(N))); args.add(@as(i32, @intCast(K)));
                const f = if (out_f32) self.f_mxfp8_gemv_f32 else self.f_mxfp8_gemv;
                try launch(f, .{ .x = @intCast((N + warps - 1) / warps) }, .{ .x = @intCast(warps * 32) }, &args, stream);
                return;
            }
            const ng = (N * K) / 32;
            var dq_args: cuda.Args = .{};
            dq_args.add(w.data);
            dq_args.add(w.scale);
            dq_args.add(self.dequant_scratch.ptr);
            dq_args.add(@as(u64, @intCast(ng)));
            try launch(self.f_dequant_mxfp8_to_bf16, .{ .x = @intCast((ng + 7) / 8) }, .{ .x = 256 }, &dq_args, stream);
            return self.linearBf16Ptr(x, self.dequant_scratch.ptr, y, M, N, K, out_f32, stream);
        }
        return self.linearBf16Ptr(x, w.data, y, M, N, K, out_f32, stream);
    }

    pub fn linearBf16Ptr(self: *const Kernels, x: abi.DevicePtr, w: abi.DevicePtr, y: abi.DevicePtr, M: usize, N: usize, K: usize, out_f32: bool, stream: cuda.Stream) !void {
        if (M <= 8) {
            const warps: usize = if (N <= 256) 1 else 8;
            if ((K & 7) == 0 and (M == 1 or M == 4 or M == 5 or M == 6)) {
                var args: cuda.Args = .{};
                args.add(x); args.add(w); args.add(y);
                args.add(@as(i32, @intCast(N))); args.add(@as(i32, @intCast(K)));
                const f = switch (M) {
                    1 => if (out_f32) self.f_bf16_gemv_f32_m1 else self.f_bf16_gemv_m1,
                    4 => if (out_f32) self.f_bf16_gemv_f32_m4 else self.f_bf16_gemv_m4,
                    5 => if (out_f32) self.f_bf16_gemv_f32_m5 else self.f_bf16_gemv_m5,
                    else => if (out_f32) self.f_bf16_gemv_f32_m6 else self.f_bf16_gemv_m6,
                };
                try launch(f, .{ .x = @intCast((N + warps - 1) / warps) }, .{ .x = @intCast(warps * 32) }, &args, stream);
                return;
            }
            var args: cuda.Args = .{};
            args.add(x); args.add(w); args.add(y);
            args.add(@as(i32, @intCast(M))); args.add(@as(i32, @intCast(N))); args.add(@as(i32, @intCast(K)));
            const f = if (out_f32) self.f_bf16_gemv_f32 else self.f_bf16_gemv;
            try launch(f, .{ .x = @intCast((N + warps - 1) / warps) }, .{ .x = @intCast(warps * 32) }, &args, stream);
            return;
        }
        const out_dt: cuda.cublaslt.DataType = if (out_f32) .f32 else .bf16;
        var g = try cuda.cublaslt.Gemm.init(&self.lt, self.lt_handle, .{
            .ta = .t,
            .tb = .n,
            .m = @intCast(N),
            .n = @intCast(M),
            .k = @intCast(K),
            .a = .bf16,
            .b = .bf16,
            .c = out_dt,
            .lda = @intCast(K),
            .ldb = @intCast(K),
            .ldc = @intCast(N),
        }, self.lt_workspace.len);
        defer g.deinit();
        try g.run(1.0, w, x, 0.0, y, self.lt_workspace.ptr, self.lt_workspace.len, stream.handle);
    }


    pub fn linearBf16Fused6M4(
        self: *const Kernels, x: abi.DevicePtr,
        w0: abi.DevicePtr, y0: abi.DevicePtr, n0: usize,
        w1: abi.DevicePtr, y1: abi.DevicePtr, n1: usize,
        w2: abi.DevicePtr, y2: abi.DevicePtr, n2: usize,
        w3: abi.DevicePtr, y3: abi.DevicePtr, n3: usize,
        w4: abi.DevicePtr, y4: abi.DevicePtr, n4: usize,
        w5: abi.DevicePtr, y5: abi.DevicePtr, n5: usize,
        K: usize, stream: cuda.Stream,
    ) !void {
        const tot = n0 + n1 + n2 + n3 + n4 + n5;
        var args: cuda.Args = .{};
        args.add(x);
        args.add(w0); args.add(y0); args.add(@as(i32, @intCast(n0)));
        args.add(w1); args.add(y1); args.add(@as(i32, @intCast(n1)));
        args.add(w2); args.add(y2); args.add(@as(i32, @intCast(n2)));
        args.add(w3); args.add(y3); args.add(@as(i32, @intCast(n3)));
        args.add(w4); args.add(y4); args.add(@as(i32, @intCast(n4)));
        args.add(w5); args.add(y5); args.add(@as(i32, @intCast(n5)));
        args.add(@as(i32, @intCast(K)));
        const warps: usize = if (tot <= 256) 1 else 8;
        try launch(self.f_bf16_gemv_m4_fused6, .{ .x = @intCast((tot + warps - 1) / warps) }, .{ .x = @intCast(warps * 32) }, &args, stream);
    }

    pub fn linearMxfp8Fused4M4(
        self: *const Kernels, x: abi.DevicePtr,
        w0: LinearWeight, y0: abi.DevicePtr, n0: usize,
        w1: LinearWeight, y1: abi.DevicePtr, n1: usize,
        w2: LinearWeight, y2: abi.DevicePtr, n2: usize,
        w3: LinearWeight, y3: abi.DevicePtr, n3: usize,
        K: usize, stream: cuda.Stream,
    ) !void {
        const tot = n0 + n1 + n2 + n3;
        var args: cuda.Args = .{};
        args.add(x);
        args.add(w0.data); args.add(w0.scale); args.add(y0); args.add(@as(i32, @intCast(n0)));
        args.add(w1.data); args.add(w1.scale); args.add(y1); args.add(@as(i32, @intCast(n1)));
        args.add(w2.data); args.add(w2.scale); args.add(y2); args.add(@as(i32, @intCast(n2)));
        args.add(w3.data); args.add(w3.scale); args.add(y3); args.add(@as(i32, @intCast(n3)));
        args.add(@as(i32, @intCast(K)));
        try launch(self.f_mxfp8_gemv_m4_fused4, .{ .x = @intCast((tot + 7) / 8) }, .{ .x = 256 }, &args, stream);
    }

    pub fn clampedRelu2(self: *const Kernels, in_ptr: abi.DevicePtr, out_ptr: abi.DevicePtr, numel: usize, clamp_scale: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(in_ptr);
        args.add(out_ptr);
        args.add(@as(u64, @intCast(numel)));
        args.add(clamp_scale);
        try launch(self.f_clamped_relu2, .{ .x = @intCast((numel + 255) / 256) }, .{ .x = 256 }, &args, stream);
    }

    pub fn gdpConvSilu(self: *const Kernels, x: abi.DevicePtr, state: abi.DevicePtr, snap: abi.DevicePtr, weight: abi.DevicePtr, T: usize, C: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x);
        args.add(state);
        if (snap != 0) args.add(snap);
        args.add(weight);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(C)));
        try launch(if (snap != 0) self.f_gdp_conv_silu_snap else self.f_gdp_conv_silu, .{ .x = @intCast((C + 255) / 256) }, .{ .x = 256 }, &args, stream);
    }

    pub fn gdpHouseholder3(self: *const Kernels, q: abi.DevicePtr, k: abi.DevicePtr, v: abi.DevicePtr, decay_raw: abi.DevicePtr, beta_raw: abi.DevicePtr, a_log: abi.DevicePtr, dt_bias: abi.DevicePtr, state: abi.DevicePtr, snap: abi.DevicePtr, out: abi.DevicePtr, T: usize, n_heads: usize, num_hh: usize, has_lb: bool, lb: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(q);
        args.add(k);
        args.add(v);
        args.add(decay_raw);
        args.add(beta_raw);
        args.add(a_log);
        args.add(dt_bias);
        args.add(state);
        if (snap != 0) args.add(snap);
        args.add(out);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(n_heads)));
        args.add(@as(i32, @intCast(num_hh)));
        args.add(@as(i32, if (has_lb) 1 else 0));
        args.add(lb);
        try launch(if (snap != 0) self.f_gdp_householder3_snap else self.f_gdp_householder3, .{ .x = @intCast(n_heads), .y = 2 }, .{ .x = 128 }, &args, stream);
    }

    pub fn copyF32Strided(self: *const Kernels, snap_base: abi.DevicePtr, live_base: abi.DevicePtr, slot: usize, t_snap: usize, layer_elems: usize, num_layers: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(snap_base);
        args.add(live_base);
        args.add(@as(i32, @intCast(slot)));
        args.add(@as(i32, @intCast(t_snap)));
        args.add(@as(u64, @intCast(layer_elems)));
        args.add(@as(i32, @intCast(num_layers)));
        try launch(self.f_copy_f32_strided, .{ .x = @intCast((layer_elems + 255) / 256), .y = @intCast(num_layers) }, .{ .x = 256 }, &args, stream);
    }

    pub fn copyU16Strided(self: *const Kernels, snap_base: abi.DevicePtr, live_base: abi.DevicePtr, slot: usize, t_snap: usize, layer_elems: usize, num_layers: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(snap_base);
        args.add(live_base);
        args.add(@as(i32, @intCast(slot)));
        args.add(@as(i32, @intCast(t_snap)));
        args.add(@as(u64, @intCast(layer_elems)));
        args.add(@as(i32, @intCast(num_layers)));
        try launch(self.f_copy_u16_strided, .{ .x = @intCast((layer_elems + 255) / 256), .y = @intCast(num_layers) }, .{ .x = 256 }, &args, stream);
    }

    pub fn gdpONorm(self: *const Kernels, x: abi.DevicePtr, gate: abi.DevicePtr, weight: abi.DevicePtr, out: abi.DevicePtr, T: usize, n_v_heads: usize, head_v_dim: usize, eps: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x);
        args.add(gate);
        args.add(weight);
        args.add(out);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(n_v_heads)));
        args.add(@as(i32, @intCast(head_v_dim)));
        args.add(eps);
        try launch(self.f_gdp_o_norm, .{ .x = @intCast(n_v_heads), .y = @intCast(T) }, .{ .x = @intCast(head_v_dim) }, &args, stream);
    }

    pub fn dsaKvWriteFp8(self: *const Kernels, k: abi.DevicePtr, v: abi.DevicePtr, kv_cache: abi.DevicePtr, d_start_pos: abi.DevicePtr, T: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(k);
        args.add(v);
        args.add(kv_cache);
        args.add(d_start_pos);
        args.add(@as(i32, @intCast(T)));
        try launch(self.f_dsa_kv_write_fp8, .{ .x = @intCast(T) }, .{ .x = 128 }, &args, stream);
    }

    pub fn dsaAttnFp8(self: *const Kernels, q: abi.DevicePtr, kv_cache: abi.DevicePtr, topk_indices: abi.DevicePtr, out: abi.DevicePtr, T: usize, n_heads: usize, d_start_pos: abi.DevicePtr, topk: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(q);
        args.add(kv_cache);
        args.add(topk_indices);
        args.add(out);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(n_heads)));
        args.add(d_start_pos);
        args.add(@as(i32, @intCast(topk)));
        try launch(self.f_dsa_attn_fp8, .{ .x = @intCast(n_heads), .y = @intCast(T) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeRoute(self: *const Kernels, logits: abi.DevicePtr, bias: abi.DevicePtr, topk_ids: abi.DevicePtr, topk_weights: abi.DevicePtr, T: usize, E: usize, topk: usize, routed_scale: f32, bias_on_logits: bool, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(logits);
        args.add(bias);
        args.add(topk_ids);
        args.add(topk_weights);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(E)));
        args.add(@as(i32, @intCast(topk)));
        args.add(routed_scale);
        args.add(@as(i32, if (bias_on_logits) 1 else 0));
        try launch(self.f_moe_route, .{ .x = @intCast(T) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeFillResidentPtrs(self: *const Kernels, topk_ids: abi.DevicePtr, base_w1: abi.DevicePtr, stride_w1: usize, base_s1: abi.DevicePtr, stride_s1: usize, base_w2: abi.DevicePtr, stride_w2: usize, base_s2: abi.DevicePtr, stride_s2: usize, w1_ptrs: abi.DevicePtr, s1_ptrs: abi.DevicePtr, w2_ptrs: abi.DevicePtr, s2_ptrs: abi.DevicePtr, T_topk: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(topk_ids);
        args.add(base_w1);
        args.add(@as(u64, @intCast(stride_w1)));
        args.add(base_s1);
        args.add(@as(u64, @intCast(stride_s1)));
        args.add(base_w2);
        args.add(@as(u64, @intCast(stride_w2)));
        args.add(base_s2);
        args.add(@as(u64, @intCast(stride_s2)));
        args.add(w1_ptrs);
        args.add(s1_ptrs);
        args.add(w2_ptrs);
        args.add(s2_ptrs);
        args.add(@as(i32, @intCast(T_topk)));
        try launch(self.f_moe_fill_resident_ptrs, .{ .x = @intCast((T_topk + 63) / 64) }, .{ .x = 64 }, &args, stream);
    }

    pub fn moeMxfp4Fc1Act(self: *const Kernels, x_latent: abi.DevicePtr, w1_ptrs: abi.DevicePtr, s1_ptrs: abi.DevicePtr, mid_out: abi.DevicePtr, T_topk: usize, topk: usize, H_exp: usize, D_lat: usize, clamp_scale: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x_latent);
        args.add(w1_ptrs);
        args.add(s1_ptrs);
        args.add(mid_out);
        args.add(@as(i32, @intCast(T_topk)));
        args.add(@as(i32, @intCast(topk)));
        args.add(@as(i32, @intCast(H_exp)));
        args.add(@as(i32, @intCast(D_lat)));
        args.add(clamp_scale);
        try launch(self.f_moe_mxfp4_fc1_act, .{ .x = @intCast((H_exp + 7) / 8), .y = @intCast(T_topk) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeMxfp4Fc2Part(self: *const Kernels, mid_in: abi.DevicePtr, w2_ptrs: abi.DevicePtr, s2_ptrs: abi.DevicePtr, topk_weights: abi.DevicePtr, moe_part: abi.DevicePtr, T_topk: usize, D_lat: usize, H_exp: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(mid_in);
        args.add(w2_ptrs);
        args.add(s2_ptrs);
        args.add(topk_weights);
        args.add(moe_part);
        args.add(@as(i32, @intCast(T_topk)));
        args.add(@as(i32, @intCast(D_lat)));
        args.add(@as(i32, @intCast(H_exp)));
        try launch(self.f_moe_mxfp4_fc2_part, .{ .x = @intCast((D_lat + 7) / 8), .y = @intCast(T_topk) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeReduceRms(self: *const Kernels, moe_part: abi.DevicePtr, norm_w: abi.DevicePtr, out: abi.DevicePtr, T: usize, topk: usize, D_lat: usize, eps: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(moe_part);
        args.add(norm_w);
        args.add(out);
        args.add(@as(i32, @intCast(T)));
        args.add(@as(i32, @intCast(topk)));
        args.add(@as(i32, @intCast(D_lat)));
        args.add(eps);
        try launch(self.f_moe_reduce_rms, .{ .x = @intCast(T) }, .{ .x = 256 }, &args, stream);
    }

    pub fn bf16ToF32(self: *const Kernels, in_ptr: abi.DevicePtr, out_ptr: abi.DevicePtr, n: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(in_ptr);
        args.add(out_ptr);
        args.add(@as(u64, @intCast(n)));
        try launch(self.f_bf16_to_f32, .{ .x = @intCast((n + 255) / 256) }, .{ .x = 256 }, &args, stream);
    }

    pub fn argmaxF32(self: *const Kernels, logits: abi.DevicePtr, block_vals: abi.DevicePtr, block_idxs: abi.DevicePtr, out_id: abi.DevicePtr, V: usize, stream: cuda.Stream) !void {
        var a1: cuda.Args = .{};
        a1.add(logits);
        a1.add(block_vals);
        a1.add(block_idxs);
        a1.add(@as(i32, @intCast(V)));
        try launch(self.f_argmax_stage1, .{ .x = 64 }, .{ .x = 256 }, &a1, stream);

        var a2: cuda.Args = .{};
        a2.add(block_vals);
        a2.add(block_idxs);
        a2.add(out_id);
        a2.add(@as(i32, 64));
        try launch(self.f_argmax_stage2, .{ .x = 1 }, .{ .x = 64 }, &a2, stream);
    }

    pub fn moeGroupUniqueResident(self: *const Kernels, topk_ids: abi.DevicePtr, base_w1: abi.DevicePtr, stride_w1: usize, base_s1: abi.DevicePtr, stride_s1: usize, base_w2: abi.DevicePtr, stride_w2: usize, base_s2: abi.DevicePtr, stride_s2: usize, u_count: abi.DevicePtr, u_mask: abi.DevicePtr, u_slots: abi.DevicePtr, u_w1: abi.DevicePtr, u_s1: abi.DevicePtr, u_w2: abi.DevicePtr, u_s2: abi.DevicePtr, T: usize, topk: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(topk_ids);
        args.add(base_w1); args.add(@as(u64, @intCast(stride_w1)));
        args.add(base_s1); args.add(@as(u64, @intCast(stride_s1)));
        args.add(base_w2); args.add(@as(u64, @intCast(stride_w2)));
        args.add(base_s2); args.add(@as(u64, @intCast(stride_s2)));
        args.add(u_count); args.add(u_mask); args.add(u_slots);
        args.add(u_w1); args.add(u_s1); args.add(u_w2); args.add(u_s2);
        args.add(@as(i32, @intCast(T))); args.add(@as(i32, @intCast(topk)));
        try launch(self.f_moe_group_unique_resident, .{ .x = 1 }, .{ .x = 128 }, &args, stream);
    }

    pub fn moeMxfp4Fc1Grouped(self: *const Kernels, x_latent: abi.DevicePtr, u_count: abi.DevicePtr, u_mask: abi.DevicePtr, u_slots: abi.DevicePtr, u_w1: abi.DevicePtr, u_s1: abi.DevicePtr, mid_out: abi.DevicePtr, max_u: usize, H_exp: usize, D_lat: usize, clamp_scale: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x_latent); args.add(u_count); args.add(u_mask); args.add(u_slots);
        args.add(u_w1); args.add(u_s1); args.add(mid_out);
        args.add(@as(i32, @intCast(H_exp))); args.add(@as(i32, @intCast(D_lat))); args.add(clamp_scale);
        try launch(self.f_moe_mxfp4_fc1_grouped, .{ .x = @intCast((H_exp + 7) / 8), .y = @intCast(max_u) }, .{ .x = 256 }, &args, stream);
        try launch(self.f_moe_mxfp4_fc1_multi, .{ .x = @intCast((H_exp + 7) / 8), .y = @intCast(max_u / 2) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeMxfp4Fc2Grouped(self: *const Kernels, mid_in: abi.DevicePtr, u_count: abi.DevicePtr, u_mask: abi.DevicePtr, u_slots: abi.DevicePtr, u_w2: abi.DevicePtr, u_s2: abi.DevicePtr, topk_weights: abi.DevicePtr, moe_part: abi.DevicePtr, max_u: usize, D_lat: usize, H_exp: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(mid_in); args.add(u_count); args.add(u_mask); args.add(u_slots);
        args.add(u_w2); args.add(u_s2); args.add(topk_weights); args.add(moe_part);
        args.add(@as(i32, @intCast(D_lat))); args.add(@as(i32, @intCast(H_exp)));
        try launch(self.f_moe_mxfp4_fc2_grouped, .{ .x = @intCast((D_lat + 7) / 8), .y = @intCast(max_u) }, .{ .x = 256 }, &args, stream);
        try launch(self.f_moe_mxfp4_fc2_multi, .{ .x = @intCast((D_lat + 7) / 8), .y = @intCast(max_u / 2) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moePrefillBucket(self: *const Kernels, topk_ids: abi.DevicePtr, exp_counts: abi.DevicePtr, exp_offsets: abi.DevicePtr, active_exps: abi.DevicePtr, active_count: abi.DevicePtr, sorted_slots: abi.DevicePtr, total_slots: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(topk_ids); args.add(exp_counts); args.add(exp_offsets);
        args.add(active_exps); args.add(active_count); args.add(sorted_slots);
        args.add(@as(i32, @intCast(total_slots)));
        try launch(self.f_moe_prefill_bucket, .{ .x = 1 }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeMxfp4Fc1Prefill(self: *const Kernels, x_latent: abi.DevicePtr, active_exps: abi.DevicePtr, active_count: abi.DevicePtr, exp_offsets: abi.DevicePtr, sorted_slots: abi.DevicePtr, base_w1: abi.DevicePtr, stride_w1: usize, base_s1: abi.DevicePtr, stride_s1: usize, mid_out: abi.DevicePtr, H_exp: usize, D_lat: usize, topk: usize, clamp_scale: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x_latent); args.add(active_exps); args.add(active_count);
        args.add(exp_offsets); args.add(sorted_slots);
        args.add(base_w1); args.add(@as(u64, @intCast(stride_w1)));
        args.add(base_s1); args.add(@as(u64, @intCast(stride_s1)));
        args.add(mid_out);
        args.add(@as(i32, @intCast(H_exp))); args.add(@as(i32, @intCast(D_lat)));
        args.add(@as(i32, @intCast(topk))); args.add(clamp_scale);
        try launch(self.f_moe_mxfp4_fc1_prefill, .{ .x = @intCast((H_exp + 63) / 64), .y = 512 }, .{ .x = 128 }, &args, stream);
    }

    pub fn moeMxfp4Fc2Prefill(self: *const Kernels, mid_in: abi.DevicePtr, active_exps: abi.DevicePtr, active_count: abi.DevicePtr, exp_offsets: abi.DevicePtr, sorted_slots: abi.DevicePtr, base_w2: abi.DevicePtr, stride_w2: usize, base_s2: abi.DevicePtr, stride_s2: usize, topk_weights: abi.DevicePtr, moe_part: abi.DevicePtr, D_lat: usize, H_exp: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(mid_in); args.add(active_exps); args.add(active_count);
        args.add(exp_offsets); args.add(sorted_slots);
        args.add(base_w2); args.add(@as(u64, @intCast(stride_w2)));
        args.add(base_s2); args.add(@as(u64, @intCast(stride_s2)));
        args.add(topk_weights); args.add(moe_part);
        args.add(@as(i32, @intCast(D_lat))); args.add(@as(i32, @intCast(H_exp)));
        try launch(self.f_moe_mxfp4_fc2_prefill, .{ .x = @intCast((D_lat + 63) / 64), .y = 512 }, .{ .x = 128 }, &args, stream);
    }

    pub fn signedFwht256Bf16(self: *const Kernels, x: abi.DevicePtr, n_vecs: usize, K: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x);
        args.add(@as(i32, @intCast(n_vecs)));
        args.add(@as(i32, @intCast(K)));
        try launch(self.f_signed_fwht256_bf16, .{ .x = @intCast(K / 256), .y = @intCast(n_vecs) }, .{ .x = 256 }, &args, stream);
    }

    pub fn quantMxfp4ToH2(self: *const Kernels, w_mxfp4: abi.DevicePtr, s_mxfp4: abi.DevicePtr, out_codes: abi.DevicePtr, out_scales: abi.DevicePtr, rows: usize, K: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(w_mxfp4);
        args.add(s_mxfp4);
        args.add(out_codes);
        args.add(out_scales);
        args.add(@as(i32, @intCast(rows)));
        args.add(@as(i32, @intCast(K)));
        try launch(self.f_quant_mxfp4_to_h2, .{ .x = @intCast(rows) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeH2Fc1Act(self: *const Kernels, x_latent: abi.DevicePtr, w1_ptrs: abi.DevicePtr, s1_ptrs: abi.DevicePtr, mid_out: abi.DevicePtr, T_topk: usize, topk: usize, H_exp: usize, D_lat: usize, clamp_scale: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x_latent); args.add(w1_ptrs); args.add(s1_ptrs); args.add(mid_out);
        args.add(@as(i32, @intCast(T_topk))); args.add(@as(i32, @intCast(topk)));
        args.add(@as(i32, @intCast(H_exp))); args.add(@as(i32, @intCast(D_lat)));
        args.add(clamp_scale);
        try launch(self.f_moe_h2_fc1_act, .{ .x = @intCast((H_exp + 7) / 8), .y = @intCast(T_topk) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeH2Fc2Part(self: *const Kernels, mid_in: abi.DevicePtr, w2_ptrs: abi.DevicePtr, s2_ptrs: abi.DevicePtr, topk_weights: abi.DevicePtr, moe_part: abi.DevicePtr, T_topk: usize, D_lat: usize, H_exp: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(mid_in); args.add(w2_ptrs); args.add(s2_ptrs); args.add(topk_weights); args.add(moe_part);
        args.add(@as(i32, @intCast(T_topk))); args.add(@as(i32, @intCast(D_lat))); args.add(@as(i32, @intCast(H_exp)));
        try launch(self.f_moe_h2_fc2_part, .{ .x = @intCast((D_lat + 7) / 8), .y = @intCast(T_topk) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeH2Fc1Grouped(self: *const Kernels, x_latent: abi.DevicePtr, u_count: abi.DevicePtr, u_mask: abi.DevicePtr, u_slots: abi.DevicePtr, u_w1: abi.DevicePtr, u_s1: abi.DevicePtr, mid_out: abi.DevicePtr, max_u: usize, H_exp: usize, D_lat: usize, clamp_scale: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x_latent); args.add(u_count); args.add(u_mask); args.add(u_slots);
        args.add(u_w1); args.add(u_s1); args.add(mid_out);
        args.add(@as(i32, @intCast(H_exp))); args.add(@as(i32, @intCast(D_lat))); args.add(clamp_scale);
        try launch(self.f_moe_h2_fc1_grouped, .{ .x = @intCast((H_exp + 7) / 8), .y = @intCast(max_u) }, .{ .x = 256 }, &args, stream);
        try launch(self.f_moe_h2_fc1_multi, .{ .x = @intCast((H_exp + 7) / 8), .y = @intCast(max_u / 2) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeH2Fc2Grouped(self: *const Kernels, mid_in: abi.DevicePtr, u_count: abi.DevicePtr, u_mask: abi.DevicePtr, u_slots: abi.DevicePtr, u_w2: abi.DevicePtr, u_s2: abi.DevicePtr, topk_weights: abi.DevicePtr, moe_part: abi.DevicePtr, max_u: usize, D_lat: usize, H_exp: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(mid_in); args.add(u_count); args.add(u_mask); args.add(u_slots);
        args.add(u_w2); args.add(u_s2); args.add(topk_weights); args.add(moe_part);
        args.add(@as(i32, @intCast(D_lat))); args.add(@as(i32, @intCast(H_exp)));
        try launch(self.f_moe_h2_fc2_grouped, .{ .x = @intCast((D_lat + 7) / 8), .y = @intCast(max_u) }, .{ .x = 256 }, &args, stream);
        try launch(self.f_moe_h2_fc2_multi, .{ .x = @intCast((D_lat + 7) / 8), .y = @intCast(max_u / 2) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeH2Fc1Prefill(self: *const Kernels, x_latent: abi.DevicePtr, active_exps: abi.DevicePtr, active_count: abi.DevicePtr, exp_offsets: abi.DevicePtr, sorted_slots: abi.DevicePtr, base_w1: abi.DevicePtr, stride_w1: usize, base_s1: abi.DevicePtr, stride_s1: usize, mid_out: abi.DevicePtr, H_exp: usize, D_lat: usize, topk: usize, clamp_scale: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x_latent); args.add(active_exps); args.add(active_count);
        args.add(exp_offsets); args.add(sorted_slots);
        args.add(base_w1); args.add(@as(u64, @intCast(stride_w1)));
        args.add(base_s1); args.add(@as(u64, @intCast(stride_s1)));
        args.add(mid_out);
        args.add(@as(i32, @intCast(H_exp))); args.add(@as(i32, @intCast(D_lat))); args.add(@as(i32, @intCast(topk)));
        args.add(clamp_scale);
        try launch(self.f_moe_h2_fc1_prefill, .{ .x = @intCast((H_exp + 7) / 8), .y = 512 }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeH2Fc2Prefill(self: *const Kernels, mid_in: abi.DevicePtr, active_exps: abi.DevicePtr, active_count: abi.DevicePtr, exp_offsets: abi.DevicePtr, sorted_slots: abi.DevicePtr, base_w2: abi.DevicePtr, stride_w2: usize, base_s2: abi.DevicePtr, stride_s2: usize, topk_weights: abi.DevicePtr, moe_part: abi.DevicePtr, D_lat: usize, H_exp: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(mid_in); args.add(active_exps); args.add(active_count);
        args.add(exp_offsets); args.add(sorted_slots);
        args.add(base_w2); args.add(@as(u64, @intCast(stride_w2)));
        args.add(base_s2); args.add(@as(u64, @intCast(stride_s2)));
        args.add(topk_weights); args.add(moe_part);
        args.add(@as(i32, @intCast(D_lat))); args.add(@as(i32, @intCast(H_exp)));
        try launch(self.f_moe_h2_fc2_prefill, .{ .x = @intCast((D_lat + 7) / 8), .y = 512 }, .{ .x = 256 }, &args, stream);
    }

    pub fn quantMxfp4ToH3(self: *const Kernels, w_mxfp4: abi.DevicePtr, s_mxfp4: abi.DevicePtr, out_codes: abi.DevicePtr, out_scales: abi.DevicePtr, rows: usize, K: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(w_mxfp4); args.add(s_mxfp4); args.add(out_codes); args.add(out_scales);
        args.add(@as(i32, @intCast(rows))); args.add(@as(i32, @intCast(K)));
        try launch(self.f_quant_mxfp4_to_h3, .{ .x = @intCast(rows) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeH3Fc1Act(self: *const Kernels, x_latent: abi.DevicePtr, w1_ptrs: abi.DevicePtr, s1_ptrs: abi.DevicePtr, mid_out: abi.DevicePtr, T_topk: usize, topk: usize, H_exp: usize, D_lat: usize, clamp_scale: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x_latent); args.add(w1_ptrs); args.add(s1_ptrs); args.add(mid_out);
        args.add(@as(i32, @intCast(T_topk))); args.add(@as(i32, @intCast(topk)));
        args.add(@as(i32, @intCast(H_exp))); args.add(@as(i32, @intCast(D_lat)));
        args.add(clamp_scale);
        try launch(self.f_moe_h3_fc1_act, .{ .x = @intCast((H_exp + 31) / 32), .y = @intCast(T_topk) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeH3Fc2Part(self: *const Kernels, mid_in: abi.DevicePtr, w2_ptrs: abi.DevicePtr, s2_ptrs: abi.DevicePtr, topk_weights: abi.DevicePtr, moe_part: abi.DevicePtr, T_topk: usize, D_lat: usize, H_exp: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(mid_in); args.add(w2_ptrs); args.add(s2_ptrs); args.add(topk_weights); args.add(moe_part);
        args.add(@as(i32, @intCast(T_topk))); args.add(@as(i32, @intCast(D_lat))); args.add(@as(i32, @intCast(H_exp)));
        try launch(self.f_moe_h3_fc2_part, .{ .x = @intCast((D_lat + 15) / 16), .y = @intCast(T_topk) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeH3Fc1Grouped(self: *const Kernels, x_latent: abi.DevicePtr, u_count: abi.DevicePtr, u_mask: abi.DevicePtr, u_slots: abi.DevicePtr, u_w1: abi.DevicePtr, u_s1: abi.DevicePtr, mid_out: abi.DevicePtr, max_u: usize, H_exp: usize, D_lat: usize, clamp_scale: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x_latent); args.add(u_count); args.add(u_mask); args.add(u_slots);
        args.add(u_w1); args.add(u_s1); args.add(mid_out);
        args.add(@as(i32, @intCast(H_exp))); args.add(@as(i32, @intCast(D_lat))); args.add(clamp_scale);
        try launch(self.f_moe_h3_fc1_grouped, .{ .x = @intCast((H_exp + 31) / 32), .y = @intCast(max_u) }, .{ .x = 256 }, &args, stream);
        try launch(self.f_moe_h3_fc1_multi, .{ .x = @intCast((H_exp + 31) / 32), .y = @intCast(max_u / 2) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeH3Fc2Grouped(self: *const Kernels, mid_in: abi.DevicePtr, u_count: abi.DevicePtr, u_mask: abi.DevicePtr, u_slots: abi.DevicePtr, u_w2: abi.DevicePtr, u_s2: abi.DevicePtr, topk_weights: abi.DevicePtr, moe_part: abi.DevicePtr, max_u: usize, D_lat: usize, H_exp: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(mid_in); args.add(u_count); args.add(u_mask); args.add(u_slots);
        args.add(u_w2); args.add(u_s2); args.add(topk_weights); args.add(moe_part);
        args.add(@as(i32, @intCast(D_lat))); args.add(@as(i32, @intCast(H_exp)));
        try launch(self.f_moe_h3_fc2_grouped, .{ .x = @intCast((D_lat + 15) / 16), .y = @intCast(max_u) }, .{ .x = 256 }, &args, stream);
        try launch(self.f_moe_h3_fc2_multi, .{ .x = @intCast((D_lat + 15) / 16), .y = @intCast(max_u / 2) }, .{ .x = 256 }, &args, stream);
    }

    pub fn moeH3Fc1Prefill(self: *const Kernels, x_latent: abi.DevicePtr, active_exps: abi.DevicePtr, active_count: abi.DevicePtr, exp_offsets: abi.DevicePtr, sorted_slots: abi.DevicePtr, base_w1: abi.DevicePtr, stride_w1: usize, base_s1: abi.DevicePtr, stride_s1: usize, mid_out: abi.DevicePtr, H_exp: usize, D_lat: usize, topk: usize, clamp_scale: f32, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(x_latent); args.add(active_exps); args.add(active_count);
        args.add(exp_offsets); args.add(sorted_slots);
        args.add(base_w1); args.add(@as(u64, @intCast(stride_w1)));
        args.add(base_s1); args.add(@as(u64, @intCast(stride_s1)));
        args.add(mid_out);
        args.add(@as(i32, @intCast(H_exp))); args.add(@as(i32, @intCast(D_lat))); args.add(@as(i32, @intCast(topk)));
        args.add(clamp_scale);
        try launch(self.f_moe_h3_fc1_prefill, .{ .x = @intCast((H_exp + 63) / 64), .y = 512 }, .{ .x = 128 }, &args, stream);
    }

    pub fn moeH3Fc2Prefill(self: *const Kernels, mid_in: abi.DevicePtr, active_exps: abi.DevicePtr, active_count: abi.DevicePtr, exp_offsets: abi.DevicePtr, sorted_slots: abi.DevicePtr, base_w2: abi.DevicePtr, stride_w2: usize, base_s2: abi.DevicePtr, stride_s2: usize, topk_weights: abi.DevicePtr, moe_part: abi.DevicePtr, D_lat: usize, H_exp: usize, stream: cuda.Stream) !void {
        var args: cuda.Args = .{};
        args.add(mid_in); args.add(active_exps); args.add(active_count);
        args.add(exp_offsets); args.add(sorted_slots);
        args.add(base_w2); args.add(@as(u64, @intCast(stride_w2)));
        args.add(base_s2); args.add(@as(u64, @intCast(stride_s2)));
        args.add(topk_weights); args.add(moe_part);
        args.add(@as(i32, @intCast(D_lat))); args.add(@as(i32, @intCast(H_exp)));
        try launch(self.f_moe_h3_fc2_prefill, .{ .x = @intCast((D_lat + 63) / 64), .y = 512 }, .{ .x = 128 }, &args, stream);
    }
};
