//! Optional Q4 and NAX Metal 4 pipeline bundles for Qwen4 DFlash2.
pub const q4_names = [_][:0]const u8{
    "qwen4_df_quant_q4",     "qwen4_df_q4_gemv_r1",   "qwen4_df_q4_gemv_r4",
    "qwen4_df_q4_gemv_r8",   "qwen4_df_q4_ksplit_r1", "qwen4_df_q4_ksplit_r4",
    "qwen4_df_q4_ksplit_r8",
};
pub const q4_tg_threads = [_]usize{ 32, 128, 64, 64, 128, 128, 128 };
comptime {
    if (q4_tg_threads.len != q4_names.len) @compileError("dflash2 q4 tg_threads length mismatch");
}

pub fn Q4Pipes(comptime M: type) type {
    return struct {
        pipes: [q4_names.len]M.Pipeline = undefined,
        made: usize = 0,
        pub fn load(device: M.Device, q4_source: []const u8) !@This() {
            const lib = try M.Library.fromSourceNoLog(device, q4_source, M.CompileOptions.mlx());
            defer lib.deinit();
            var out: @This() = .{};
            errdefer out.deinit();
            for (q4_names, q4_tg_threads, 0..) |name, need, i| {
                const p = try M.Pipeline.initOptional(device, lib, name, false);
                out.pipes[i] = p;
                out.made += 1;
                if (p.simdWidth() != 32 or p.maxThreads() < need) return error.PipelineLimit;
            }
            return out;
        }
        pub fn deinit(p: *@This()) void {
            for (p.pipes[0..p.made]) |pipe| pipe.deinit();
        }
    };
}

pub fn Q4NaxPipes(comptime M: type) type {
    return struct {
        quant_g64: M.Pipeline,
        quant_g32: M.Pipeline,
        g64_sk4: M.Pipeline,
        g64_sk8: M.Pipeline,
        g32_sk4: M.Pipeline,
        g32_sk8: M.Pipeline,
        pub fn load(device: M.Device, q4_nax_source: []const u8) !@This() {
            if (!device.tensorUnits()) return error.Unsupported;
            const opts: M.CompileOptions = .{ .language = M.CompileOptions.mlx().language, .math_functions = .precise };
            const lib = try M.Library.fromSourceNoLog(device, q4_nax_source, opts);
            defer lib.deinit();
            const q64 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_quant_nax_g64", false);
            errdefer q64.deinit();
            const q32 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_quant_nax_g32", false);
            errdefer q32.deinit();
            const s64_4 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_g64_sk4", false);
            errdefer s64_4.deinit();
            const s64_8 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_g64_sk8", false);
            errdefer s64_8.deinit();
            const s32_4 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_g32_sk4", false);
            errdefer s32_4.deinit();
            const s32_8 = try M.Pipeline.initOptional(device, lib, "qwen4_q4_nax_g32_sk8", false);
            errdefer s32_8.deinit();
            if (q64.simdWidth() != 32 or q64.maxThreads() < 32 or q32.simdWidth() != 32 or q32.maxThreads() < 32) return error.PipelineLimit;
            if (s64_4.simdWidth() != 32 or s64_4.maxThreads() < 128 or s32_4.simdWidth() != 32 or s32_4.maxThreads() < 128) return error.PipelineLimit;
            if (s64_8.simdWidth() != 32 or s64_8.maxThreads() < 256 or s32_8.simdWidth() != 32 or s32_8.maxThreads() < 256) return error.PipelineLimit;
            return .{ .quant_g64 = q64, .quant_g32 = q32, .g64_sk4 = s64_4, .g64_sk8 = s64_8, .g32_sk4 = s32_4, .g32_sk8 = s32_8 };
        }
        pub fn deinit(p: *@This()) void {
            p.g32_sk8.deinit();
            p.g32_sk4.deinit();
            p.g64_sk8.deinit();
            p.g64_sk4.deinit();
            p.quant_g32.deinit();
            p.quant_g64.deinit();
        }
    };
}

pub fn NaxPipes(comptime M: type) type {
    return struct {
        bf16_to_f16: M.Pipeline,
        quant: M.Pipeline,
        head_topk: M.Pipeline,
        q4_quant: ?M.Pipeline = null,
        q4_head_topk: ?M.Pipeline = null,
        pub fn load(device: M.Device, q6_nax_source: []const u8, want_q4_head: bool) !@This() {
            if (!device.tensorUnits()) return error.Unsupported;
            const opts: M.CompileOptions = .{ .language = M.CompileOptions.mlx().language, .math_functions = .precise };
            const lib = try M.Library.fromSourceNoLog(device, q6_nax_source, opts);
            defer lib.deinit();
            const bf16_to_f16 = try M.Pipeline.initOptional(device, lib, "qwen4_df_bf16_to_f16", false);
            errdefer bf16_to_f16.deinit();
            if (bf16_to_f16.simdWidth() != 32 or bf16_to_f16.maxThreads() < 256) return error.PipelineLimit;
            const quant = try M.Pipeline.initOptional(device, lib, "qwen4_df_quant_q6_nax", false);
            errdefer quant.deinit();
            if (quant.simdWidth() != 32 or quant.maxThreads() < 32) return error.PipelineLimit;
            const head_topk = try M.Pipeline.initOptional(device, lib, "qwen4_df_q6_nax_head_topk", false);
            errdefer head_topk.deinit();
            if (head_topk.simdWidth() != 32 or head_topk.maxThreads() < 128) return error.PipelineLimit;
            var out: @This() = .{ .bf16_to_f16 = bf16_to_f16, .quant = quant, .head_topk = head_topk };
            if (want_q4_head) {
                if (M.Pipeline.initOptional(device, lib, "qwen4_df_quant_q4_nax", false)) |q4q| {
                    if (M.Pipeline.initOptional(device, lib, "qwen4_df_q4_nax_head_topk", false)) |q4h| {
                        if (q4q.simdWidth() == 32 and q4q.maxThreads() >= 32 and q4h.simdWidth() == 32 and q4h.maxThreads() >= 128) {
                            out.q4_quant = q4q;
                            out.q4_head_topk = q4h;
                        } else {
                            q4h.deinit();
                            q4q.deinit();
                        }
                    } else |_| q4q.deinit();
                } else |_| {}
            }
            return out;
        }
        pub fn deinit(p: *@This()) void {
            if (p.q4_head_topk) |h| h.deinit();
            if (p.q4_quant) |q| q.deinit();
            p.head_topk.deinit();
            p.quant.deinit();
            p.bf16_to_f16.deinit();
        }
    };
}
