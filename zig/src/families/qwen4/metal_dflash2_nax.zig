//! Metal 4 NAX Q6 and OTF-Q8 draft projections and fused head+topk for Qwen4 DFlash2.
const std = @import("std");

pub const q8_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/dflash2_q8.metal");
pub const q4_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/dflash2_q4.metal");
pub const q6_nax_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/dflash2_q6_nax.metal");
pub const q4_nax_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/q4_nax.metal");

pub const q8_head_chunks: u32 = 240;
pub const nax_head_chunks: u32 = 320;
pub const max_head_rows: u32 = 7;
pub const max_head_topk: u32 = 16;
pub const max_p2_candidates: u32 = 256 * 24;

pub const QuantArgs = extern struct { n: u32, k: u32 };
pub const Q4NaxQuantArgs = extern struct { n: u32, k: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const Q4NaxArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32, col_off: u32, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
pub const QArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32, col_off: u32, pad0: u32 };
pub const HeadTopkArgs = extern struct { rows: u32, n: u32, k: u32, chunks: u32, top: u32, pad0: u32 };
pub const TopkP2Args = extern struct { rows: u32, n: u32, k: u32 };
pub const RmsArgs = extern struct { rows: u32, heads: u32, dim: u32, eps: f32 };
pub const AttendArgs = extern struct { rows: u32, cap: u32, kept: u32, window: u32, causal: u32, scale: f32, begin: u64, end: u64, qh: u32, kvh: u32 };

const q_names = [_][:0]const u8{
    "qwen4_df_quant_q8",     "qwen4_df_q8_gemv_r1",   "qwen4_df_q8_gemv_r4",
    "qwen4_df_q8_gemv_r8",   "qwen4_df_q8_ksplit_r1", "qwen4_df_q8_ksplit_r4",
    "qwen4_df_q8_ksplit_r8", "qwen4_df_q8_head_topk", "qwen4_df_topk_p2",
    "qwen4_df_rms_fast",     "qwen4_df_attend_fast",
};
const q_tg_threads = [_]usize{ 32, 128, 64, 64, 128, 128, 128, 256, 256, 128, 128 };
comptime {
    if (q_tg_threads.len != q_names.len) @compileError("dflash2 q8 tg_threads length mismatch");
}
const QKernel = enum {
    quant_q8,
    q8_r1,
    q8_r4,
    q8_r8,
    q8_ks_r1,
    q8_ks_r4,
    q8_ks_r8,
    q8_head_topk,
    topk_p2,
    rms_fast,
    attend_fast,
};

const q4_names = [_][:0]const u8{
    "qwen4_df_quant_q4",     "qwen4_df_q4_gemv_r1",   "qwen4_df_q4_gemv_r4",
    "qwen4_df_q4_gemv_r8",   "qwen4_df_q4_ksplit_r1", "qwen4_df_q4_ksplit_r4",
    "qwen4_df_q4_ksplit_r8",
};
const q4_tg_threads = [_]usize{ 32, 128, 64, 64, 128, 128, 128 };
comptime {
    if (q4_tg_threads.len != q4_names.len) @compileError("dflash2 q4 tg_threads length mismatch");
}
pub const MatFmt = enum { q8, q4, q4_nax_g64, q4_nax_g32, q6_nax, q4_nax_head };

pub fn q8Bytes(n: usize, k: usize) usize {
    return n * k + n * (k / 64) * 4;
}

pub fn q6NaxBytes(n: usize, k: usize) usize {
    const nt = (n + 31) / 32;
    const kg = k / 64;
    return nt * kg * (64 * 16 + 32 * 16 + 8 * 8);
}

pub fn headChunks(n: u32, use_nax: bool) u32 {
    if (n == 0) return 0;
    return if (use_nax)
        @max(@as(u32, 1), @min(nax_head_chunks, (n + 31) / 32))
    else
        @max(@as(u32, 1), @min(q8_head_chunks, (n + 15) / 16));
}

pub fn headScratchBytes(hidden: usize, use_nax: bool) usize {
    const chunks: usize = if (use_nax) nax_head_chunks else q8_head_chunks;
    const xh: usize = if (use_nax) @as(usize, max_head_rows) * hidden * 2 else 0;
    const tv_ti: usize = 2 * @as(usize, max_head_rows) * chunks * max_head_topk * 4;
    const uv_ui: usize = 2 * @as(usize, max_head_rows) * max_head_topk * 4;
    return xh + tv_ti + uv_ui;
}

pub fn headBudgetBytes(vocab: usize, hidden: usize, use_nax: bool) usize {
    if (vocab == 0 or hidden == 0) return 0;
    if (use_nax and (hidden & 63) == 0) return q6NaxBytes(vocab, hidden) + headScratchBytes(hidden, true);
    if ((hidden & 255) == 0) return q8Bytes(vocab, hidden) + headScratchBytes(hidden, false);
    return 0;
}

pub fn Quant(comptime M: type) type {
    const B = @import("metal_storage.zig").Backend(M);
    const Scratch = @import("arena.zig").Arena(B);
    const T = Scratch.Tensor;
    const Q4Pipes = struct {
        pipes: [q4_names.len]M.Pipeline = undefined,
        made: usize = 0,
        fn load(device: M.Device) !@This() {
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
        fn deinit(p: *@This()) void {
            for (p.pipes[0..p.made]) |pipe| pipe.deinit();
        }
    };
    const Q4NaxPipes = struct {
        quant_g64: M.Pipeline,
        quant_g32: M.Pipeline,
        g64_sk4: M.Pipeline,
        g64_sk8: M.Pipeline,
        g32_sk4: M.Pipeline,
        g32_sk8: M.Pipeline,
        fn load(device: M.Device) !@This() {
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
        fn deinit(p: *@This()) void {
            p.g32_sk8.deinit();
            p.g32_sk4.deinit();
            p.g64_sk8.deinit();
            p.g64_sk4.deinit();
            p.quant_g32.deinit();
            p.quant_g64.deinit();
        }
    };
    const NaxPipes = struct {
        bf16_to_f16: M.Pipeline,
        quant: M.Pipeline,
        head_topk: M.Pipeline,
        q4_quant: ?M.Pipeline = null,
        q4_head_topk: ?M.Pipeline = null,
        fn load(device: M.Device, want_q4_head: bool) !@This() {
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
        fn deinit(p: *@This()) void {
            if (p.q4_head_topk) |h| h.deinit();
            if (p.q4_quant) |q| q.deinit();
            p.head_topk.deinit();
            p.quant.deinit();
            p.bf16_to_f16.deinit();
        }
    };
    return struct {
        const Self = @This();
        pub const QMat = struct { wq: B.Buffer, sc: B.Buffer, whi: ?B.Buffer = null, n: u32, k: u32, fmt: MatFmt = .q8 };
        const HeadState = struct {
            mat: QMat,
            xh: ?B.Buffer,
            tv: B.Buffer,
            ti: B.Buffer,
            uv: B.Buffer,
            ui: B.Buffer,
            chunks: u32,
            max_rows: u32,
            max_topk: u32,
        };
        a: std.mem.Allocator,
        b: *B,
        q_pipes: [q_names.len]M.Pipeline = undefined,
        q_pipes_made: usize = 0,
        nax: ?NaxPipes = null,
        q4: ?Q4Pipes = null,
        q4_nax: ?Q4NaxPipes = null,
        dflash_q4: u32 = 0,
        vocab_cap: u32 = 0,
        matrices: std.AutoHashMapUnmanaged(usize, QMat) = .empty,
        head: ?HeadState = null,
        allocs: std.ArrayList(B.Buffer) = .empty,

        pub fn load(a: std.mem.Allocator, b: *B) !Self {
            if (comptime @hasDecl(M, "objc") and @hasDecl(M.objc, "Pool")) {
                const pool = M.objc.Pool.push();
                defer pool.pop();
                return loadInner(a, b);
            }
            return loadInner(a, b);
        }

        fn loadInner(a: std.mem.Allocator, b: *B) !Self {
            var q: Self = .{ .a = a, .b = b };
            errdefer q.deinit();
            const opts: M.CompileOptions = .{ .language = M.CompileOptions.mlx().language, .math_functions = .precise };
            const lib = try M.Library.fromSource(b.device, q8_source, opts);
            defer lib.deinit();
            for (q_names, q_tg_threads, 0..) |name, need, i| {
                const p = try M.Pipeline.init(b.device, lib, name, false);
                q.q_pipes[i] = p;
                q.q_pipes_made += 1;
                if (p.simdWidth() != 32 or p.maxThreads() < need) return error.PipelineLimit;
            }
            const df_q4: u32 = @import("sys").environment.read(u32, "TF_QWEN4_DFLASH_Q4", 0) catch 0;
            const vocab_cap: u32 = @import("sys").environment.read(u32, "TF_QWEN4_DFLASH_VOCAB", 0) catch 0;
            q.dflash_q4 = df_q4;
            q.vocab_cap = vocab_cap;
            const want_q4_head = (df_q4 == 2 or df_q4 == 3 or df_q4 == 5 or df_q4 == 7);
            const want_q4_scalar = (df_q4 == 1 or df_q4 == 2);
            const want_q4_nax_body = (df_q4 >= 4 and df_q4 <= 7);
            q.nax = NaxPipes.load(b.device, want_q4_head) catch null;
            if (want_q4_scalar) q.q4 = Q4Pipes.load(b.device) catch null;
            if (want_q4_nax_body) q.q4_nax = Q4NaxPipes.load(b.device) catch null;
            if (df_q4 > 0 or vocab_cap > 0) {
                std.log.info("qwen4 dflash2: dflash_q4={d} (q4_body={}, q4_nax_body={}, q4_head={}) vocab_cap={d}", .{
                    df_q4,
                    q.q4 != null,
                    q.q4_nax != null,
                    if (q.nax) |np| np.q4_head_topk != null else false,
                    vocab_cap,
                });
            }
            return q;
        }

        pub fn deinit(q: *Self) void {
            q.b.drain() catch {};
            q.clear();
            q.matrices.deinit(q.a);
            q.allocs.deinit(q.a);
            if (q.q4_nax) |*qn| qn.deinit();
            if (q.q4) |*q4p| q4p.deinit();
            if (q.nax) |*n| n.deinit();
            for (q.q_pipes[0..q.q_pipes_made]) |p| p.deinit();
        }

        pub fn clear(q: *Self) void {
            for (q.allocs.items) |buf| q.b.release(buf);
            q.allocs.clearRetainingCapacity();
            q.matrices.clearRetainingCapacity();
            q.head = null;
        }

        pub fn usesNax(q: *const Self) bool {
            return q.nax != null and if (q.head) |h| (h.mat.fmt == .q6_nax or h.mat.fmt == .q4_nax_head) else false;
        }

        fn pipe(q: *const Self, k: QKernel) M.Pipeline {
            return q.q_pipes[@backingInt(k)];
        }

        fn own(q: *Self, buf: B.Buffer) !B.Buffer {
            errdefer q.b.release(buf);
            try q.allocs.append(q.a, buf);
            return buf;
        }

        pub fn beginQuant(q: *Self) !void {
            const commands = q.b.commands orelse return error.Qwen4CommandSessionMissing;
            try commands.begin();
        }

        pub fn abortQuant(q: *Self) void {
            if (q.b.commands) |commands| commands.discard();
        }

        pub fn finishQuant(q: *Self) !void {
            const commands = q.b.commands orelse return error.Qwen4CommandSessionMissing;
            const enc = try commands.encoder();
            enc.barrier();
            try commands.submit();
            try q.b.drain();
        }

        pub fn quantizeMatrix(q: *Self, key: usize, src: B.Buffer, n: u32, cols: u32) !bool {
            if (n == 0 or cols == 0 or (cols & 255) != 0) return false;
            const need = std.math.mul(usize, try std.math.mul(usize, n, cols), 2) catch return false;
            if (src.length() < need) return error.DraftOperatorShape;
            const enc = try (q.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            const mat = if (q.q4_nax != null and n > 640 and (n & 31) == 0 and cols >= 2048 and (cols & 63) == 0)
                try q.encodeQuantQ4Nax(enc, src, n, cols, q.dflash_q4 == 6 or q.dflash_q4 == 7)
            else if (q.q4 != null and (cols & 63) == 0)
                try q.encodeQuantQ4(enc, src, n, cols)
            else
                try q.encodeQuantQ8(enc, src, n, cols);
            try q.matrices.put(q.a, key, mat);
            return true;
        }

        pub fn quantizeHead(q: *Self, src: B.Buffer, n: u32, cols: u32, max_rows: u32, max_topk: u32) !bool {
            if (n == 0 or cols == 0 or max_rows == 0 or max_rows > max_head_rows) return false;
            if (max_topk == 0 or max_topk > max_head_topk) return false;
            const need = std.math.mul(usize, try std.math.mul(usize, n, cols), 2) catch return false;
            if (src.length() < need) return error.DraftOperatorShape;
            const n_eff: u32 = if (q.vocab_cap > 0 and q.vocab_cap < n) @max(@as(u32, 32), q.vocab_cap & ~@as(u32, 31)) else n;
            const use_nax = q.nax != null and (cols & 63) == 0;
            if (!use_nax and (cols & 255) != 0) return false;
            const chunks = headChunks(n_eff, use_nax);
            if (chunks == 0 or chunks * max_topk > max_p2_candidates) return false;
            const enc = try (q.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            const mat = if (use_nax)
                (if (q.nax.?.q4_quant != null and q.nax.?.q4_head_topk != null)
                    try q.encodeQuantQ4NaxHead(enc, src, n_eff, cols)
                else
                    try q.encodeQuantQ6Nax(enc, src, n_eff, cols))
            else
                try q.encodeQuantQ8(enc, src, n_eff, cols);
            const xh = if (use_nax) try q.own(try q.b.allocate(@as(usize, max_rows) * cols * 2)) else null;
            const chunk_bytes = @as(usize, max_rows) * chunks * max_topk * 4;
            const out_bytes = @as(usize, max_rows) * max_topk * 4;
            const tv = try q.own(try q.b.allocate(chunk_bytes));
            const ti = try q.own(try q.b.allocate(chunk_bytes));
            const uv = try q.own(try q.b.allocate(out_bytes));
            const ui = try q.own(try q.b.allocate(out_bytes));
            q.head = .{
                .mat = mat,
                .xh = xh,
                .tv = tv,
                .ti = ti,
                .uv = uv,
                .ui = ui,
                .chunks = chunks,
                .max_rows = max_rows,
                .max_topk = max_topk,
            };
            return true;
        }

        fn encodeQuantQ8(q: *Self, enc: M.ComputeEncoder, src: B.Buffer, n: u32, cols: u32) !QMat {
            const wq = try q.own(try q.b.allocate(@as(usize, n) * cols));
            const sc = try q.own(try q.b.allocate(@as(usize, n) * (@as(usize, cols) / 64) * 4));
            const args: QuantArgs = .{ .n = n, .k = cols };
            enc.setPipeline(q.pipe(.quant_q8));
            enc.setBuffer(src, 0, 0);
            enc.setBuffer(wq, 0, 1);
            enc.setBuffer(sc, 0, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(M.Size.of(cols / 64, n, 1), M.Size.of(32, 1, 1));
            return .{ .wq = wq, .sc = sc, .n = n, .k = cols, .fmt = .q8 };
        }

        fn encodeQuantQ4(q: *Self, enc: M.ComputeEncoder, src: B.Buffer, n: u32, cols: u32) !QMat {
            const wq = try q.own(try q.b.allocate(@as(usize, n) * (@as(usize, cols) / 2)));
            const sb = try q.own(try q.b.allocate(@as(usize, n) * (@as(usize, cols) / 64) * 4));
            const args: QuantArgs = .{ .n = n, .k = cols };
            enc.setPipeline(q.q4.?.pipes[0]);
            enc.setBuffer(src, 0, 0);
            enc.setBuffer(wq, 0, 1);
            enc.setBuffer(sb, 0, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(M.Size.of(cols / 64, n, 1), M.Size.of(32, 1, 1));
            return .{ .wq = wq, .sc = sb, .n = n, .k = cols, .fmt = .q4 };
        }

        fn encodeQuantQ4Nax(q: *Self, enc: M.ComputeEncoder, src: B.Buffer, n: u32, cols: u32, g32: bool) !QMat {
            const nt: usize = (@as(usize, n) + 31) / 32;
            const kg: usize = @as(usize, cols) / 64;
            const s_stride: usize = if (g32) 32 else 16;
            const wlo = try q.own(try q.b.allocate(nt * kg * 64 * 16));
            const sb = try q.own(try q.b.allocate(nt * kg * s_stride * 8));
            const args: Q4NaxQuantArgs = .{ .n = n, .k = cols };
            const qn = q.q4_nax.?;
            enc.setPipeline(if (g32) qn.quant_g32 else qn.quant_g64);
            enc.setBuffer(src, 0, 0);
            enc.setBuffer(wlo, 0, 1);
            enc.setBuffer(sb, 0, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(M.Size.of(kg, nt, 1), M.Size.of(32, 1, 1));
            return .{ .wq = wlo, .sc = sb, .n = n, .k = cols, .fmt = if (g32) .q4_nax_g32 else .q4_nax_g64 };
        }

        fn encodeQuantQ4NaxHead(q: *Self, enc: M.ComputeEncoder, src: B.Buffer, n: u32, cols: u32) !QMat {
            const nt: usize = (@as(usize, n) + 31) / 32;
            const kg: usize = @as(usize, cols) / 64;
            const wlo = try q.own(try q.b.allocate(nt * kg * 64 * 16));
            const sc = try q.own(try q.b.allocate(nt * kg * 8 * 8));
            const args: QuantArgs = .{ .n = n, .k = cols };
            enc.setPipeline(q.nax.?.q4_quant.?);
            enc.setBuffer(src, 0, 0);
            enc.setBuffer(wlo, 0, 1);
            enc.setBuffer(sc, 0, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(M.Size.of(kg, nt, 1), M.Size.of(32, 1, 1));
            return .{ .wq = wlo, .sc = sc, .n = n, .k = cols, .fmt = .q4_nax_head };
        }

        fn encodeQuantQ6Nax(q: *Self, enc: M.ComputeEncoder, src: B.Buffer, n: u32, cols: u32) !QMat {
            const nt: usize = (@as(usize, n) + 31) / 32;
            const kg: usize = @as(usize, cols) / 64;
            const wlo = try q.own(try q.b.allocate(nt * kg * 64 * 16));
            const whi = try q.own(try q.b.allocate(nt * kg * 32 * 16));
            const sc = try q.own(try q.b.allocate(nt * kg * 8 * 8));
            const args: QuantArgs = .{ .n = n, .k = cols };
            enc.setPipeline(q.nax.?.quant);
            enc.setBuffer(src, 0, 0);
            enc.setBuffer(wlo, 0, 1);
            enc.setBuffer(whi, 0, 2);
            enc.setBuffer(sc, 0, 3);
            enc.setValue(args, 4);
            enc.dispatchGroups(M.Size.of(kg, nt, 1), M.Size.of(32, 1, 1));
            return .{ .wq = wlo, .sc = sc, .whi = whi, .n = n, .k = cols, .fmt = .q6_nax };
        }

        fn checkTensor(t: T) !void {
            const bytes = t.bytes() catch return error.DraftOperatorShape;
            if (t.offset > t.buffer.length() or bytes > t.buffer.length() - t.offset) return error.DraftOperatorShape;
        }

        pub fn project(q: *Self, key: usize, x: T, scratch: *Scratch) !?T {
            const mat = q.matrices.get(key) orelse return null;
            try checkTensor(x);
            if (x.kind != .bf16 or x.rows == 0 or x.width != mat.k or (x.offset & 7) != 0) return error.DraftOperatorShape;
            const y = try scratch.take(x.rows, mat.n, .bf16);
            const enc = try (q.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            if (mat.fmt == .q4_nax_g64 or mat.fmt == .q4_nax_g32) {
                const qn = q.q4_nax.?;
                const use_sk8 = mat.n <= 6144;
                const p = if (mat.fmt == .q4_nax_g32)
                    (if (use_sk8) qn.g32_sk8 else qn.g32_sk4)
                else
                    (if (use_sk8) qn.g64_sk8 else qn.g64_sk4);
                var base_r: usize = 0;
                while (base_r < x.rows) : (base_r += 16) {
                    const chunk: u32 = @intCast(@min(@as(usize, 16), x.rows - base_r));
                    const nargs: Q4NaxArgs = .{ .rows = chunk, .n = mat.n, .k = mat.k, .ldy = mat.n, .col_off = 0 };
                    enc.setPipeline(p);
                    enc.setBuffer(x.buffer, x.offset + base_r * @as(usize, mat.k) * 2, 0);
                    enc.setBuffer(mat.wq, 0, 1);
                    enc.setBuffer(mat.sc, 0, 2);
                    enc.setBuffer(y.buffer, y.offset + base_r * @as(usize, mat.n) * 2, 3);
                    enc.setValue(nargs, 4);
                    enc.dispatchGroups(M.Size.of(@as(usize, mat.n) / 32, 1, 1), M.Size.of(if (use_sk8) 256 else 128, 1, 1));
                }
                enc.barrier();
                return y;
            }
            const args: QArgs = .{ .rows = @intCast(x.rows), .n = mat.n, .k = mat.k, .ldy = mat.n, .col_off = 0, .pad0 = 0 };
            const use_ks = mat.n <= 640;
            const p = if (mat.fmt == .q4) blk: {
                const q4p = q.q4.?;
                const idx: usize = (if (use_ks) @as(usize, 4) else @as(usize, 1)) +
                    (if (x.rows == 1) @as(usize, 0) else if (x.rows <= 4) @as(usize, 1) else @as(usize, 2));
                break :blk q4p.pipes[idx];
            } else if (use_ks)
                (if (x.rows == 1) q.pipe(.q8_ks_r1) else if (x.rows <= 4) q.pipe(.q8_ks_r4) else q.pipe(.q8_ks_r8))
            else
                (if (x.rows == 1) q.pipe(.q8_r1) else if (x.rows <= 4) q.pipe(.q8_r4) else q.pipe(.q8_r8));
            enc.setPipeline(p);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(mat.wq, 0, 1);
            enc.setBuffer(mat.sc, 0, 2);
            enc.setBuffer(y.buffer, y.offset, 3);
            enc.setValue(args, 4);
            if (use_ks) {
                enc.dispatchGroups(M.Size.of(mat.n, 1, 1), M.Size.of(128, 1, 1));
            } else if (x.rows == 1) {
                enc.dispatchGroups(M.Size.of((@as(usize, mat.n) + 7) / 8, 1, 1), M.Size.of(128, 1, 1));
            } else if (mat.n >= 2560 and p.maxThreads() >= 128) {
                enc.dispatchGroups(M.Size.of((@as(usize, mat.n) + 3) / 4, 1, 1), M.Size.of(128, 1, 1));
            } else {
                enc.dispatchGroups(M.Size.of((@as(usize, mat.n) + 1) / 2, 1, 1), M.Size.of(64, 1, 1));
            }
            enc.barrier();
            return y;
        }

        pub fn headTopk(q: *Self, x: T, kk: u32) !bool {
            const h = q.head orelse return false;
            try checkTensor(x);
            if (x.kind != .bf16 or x.rows == 0 or x.rows > h.max_rows or x.width != h.mat.k) return false;
            if (kk == 0 or kk > h.max_topk or (x.offset & 7) != 0) return false;
            const enc = try (q.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            const rows: u32 = @intCast(x.rows);
            const args: HeadTopkArgs = .{ .rows = rows, .n = h.mat.n, .k = h.mat.k, .chunks = h.chunks, .top = kk, .pad0 = 0 };
            if (h.mat.fmt == .q4_nax_head) {
                const nax = q.nax orelse return false;
                const q4h = nax.q4_head_topk orelse return false;
                const count4: u32 = @intCast((x.rows * x.width) >> 2);
                enc.setPipeline(nax.bf16_to_f16);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(h.xh.?, 0, 1);
                enc.setValue(count4, 2);
                enc.dispatchGroups(M.Size.of((@as(usize, count4) + 255) / 256, 1, 1), M.Size.of(256, 1, 1));
                enc.barrier();
                enc.setPipeline(q4h);
                enc.setBuffer(h.xh.?, 0, 0);
                enc.setBuffer(h.mat.wq, 0, 1);
                enc.setBuffer(h.mat.sc, 0, 2);
                enc.setBuffer(h.tv, 0, 3);
                enc.setBuffer(h.ti, 0, 4);
                enc.setValue(args, 5);
                enc.dispatchGroups(M.Size.of(h.chunks, 1, 1), M.Size.of(128, 1, 1));
                enc.barrier();
            } else if (h.mat.whi) |whi| if (q.nax) |nax| {
                const count4: u32 = @intCast((x.rows * x.width) >> 2);
                enc.setPipeline(nax.bf16_to_f16);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(h.xh.?, 0, 1);
                enc.setValue(count4, 2);
                enc.dispatchGroups(M.Size.of((@as(usize, count4) + 255) / 256, 1, 1), M.Size.of(256, 1, 1));
                enc.barrier();
                enc.setPipeline(nax.head_topk);
                enc.setBuffer(h.xh.?, 0, 0);
                enc.setBuffer(h.mat.wq, 0, 1);
                enc.setBuffer(whi, 0, 2);
                enc.setBuffer(h.mat.sc, 0, 3);
                enc.setBuffer(h.tv, 0, 4);
                enc.setBuffer(h.ti, 0, 5);
                enc.setValue(args, 6);
                enc.dispatchGroups(M.Size.of(h.chunks, 1, 1), M.Size.of(128, 1, 1));
                enc.barrier();
            } else return false else {
                enc.setPipeline(q.pipe(.q8_head_topk));
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(h.mat.wq, 0, 1);
                enc.setBuffer(h.mat.sc, 0, 2);
                enc.setBuffer(h.tv, 0, 3);
                enc.setBuffer(h.ti, 0, 4);
                enc.setValue(args, 5);
                enc.dispatchGroups(M.Size.of(h.chunks, 1, 1), M.Size.of(256, 1, 1));
                enc.barrier();
            }
            const p2: TopkP2Args = .{ .rows = rows, .n = h.chunks * kk, .k = kk };
            enc.setPipeline(q.pipe(.topk_p2));
            enc.setBuffer(h.tv, 0, 0);
            enc.setBuffer(h.ti, 0, 1);
            enc.setValue(p2, 2);
            enc.setBuffer(h.uv, 0, 3);
            enc.setBuffer(h.ui, 0, 4);
            enc.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(256, 1, 1));
            enc.barrier();
            return true;
        }

        pub fn readHeadTopk(q: *Self, rows: usize, kk: u32, ids: []u32, values: []f32) !void {
            const h = q.head orelse return error.DraftOperatorShape;
            if (rows == 0 or rows > h.max_rows or kk == 0 or kk > h.max_topk) return error.DraftOperatorShape;
            if (ids.len != rows * kk or values.len != ids.len) return error.DraftOperatorShape;
            try q.b.drain();
            const got_ids = h.ui.slice(u32, ids.len);
            const got_vals = h.uv.slice(f32, values.len);
            for (got_ids, got_vals, ids, values) |id, v, *dst_id, *dst_v| {
                if (id >= h.mat.n or !std.math.isFinite(v)) return error.DraftLatticeFinite;
                dst_id.* = id;
                dst_v.* = v;
            }
        }

        pub fn rmsFast(q: *Self, x: T, w: T, heads: u32, dim: u32, eps: f32, y: T) !bool {
            if ((dim & 3) != 0 or (x.offset & 7) != 0 or (y.offset & 7) != 0 or (w.offset & 15) != 0) return false;
            const enc = try (q.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            const args: RmsArgs = .{ .rows = @intCast(x.rows), .heads = heads, .dim = dim, .eps = eps };
            enc.setPipeline(q.pipe(.rms_fast));
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(w.buffer, w.offset, 1);
            enc.setBuffer(y.buffer, y.offset, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(M.Size.of(x.rows * heads, 1, 1), M.Size.of(128, 1, 1));
            enc.barrier();
            return true;
        }

        pub fn attendFast(q: *Self, q_t: T, k_t: T, v_t: T, rk: B.Buffer, rv: B.Buffer, args: AttendArgs, y: T) !bool {
            if ((q_t.offset & 7) != 0 or (k_t.offset & 7) != 0 or (v_t.offset & 7) != 0 or (y.offset & 7) != 0) return false;
            const enc = try (q.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            enc.setPipeline(q.pipe(.attend_fast));
            enc.setBuffer(q_t.buffer, q_t.offset, 0);
            enc.setBuffer(k_t.buffer, k_t.offset, 1);
            enc.setBuffer(v_t.buffer, v_t.offset, 2);
            enc.setBuffer(rk, 0, 3);
            enc.setBuffer(rv, 0, 4);
            enc.setValue(args, 5);
            enc.setBuffer(y.buffer, y.offset, 6);
            enc.dispatchGroups(M.Size.of(args.qh, args.rows, 1), M.Size.of(128, 1, 1));
            enc.barrier();
            return true;
        }
    };
}

/// CPU mirror of df_q6_frag_home for host verification of NAX Q6 fragment lane mapping.
fn fragHome(lane: u16) [2]u32 {
    return .{ @as(u32, (lane & 8) + ((lane & 1) << 2)), @as(u32, ((lane & 16) >> 2) | ((lane >> 1) & 3)) };
}

test "Qwen4 DFlash2 NAX/Q8 Metal sources keep bounded bindings and ABI layouts" {
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(QuantArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(QArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(HeadTopkArgs));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(TopkP2Args));
    try @import("metal_control.zig").audit(q8_source);
    try @import("metal_control.zig").audit(q6_nax_source);
    try std.testing.expect(nax_head_chunks * max_head_topk <= max_p2_candidates);
    try std.testing.expect(q8_head_chunks * max_head_topk <= max_p2_candidates);
}

test "Qwen4 DFlash2 NAX/Q8 chunks and budgets clamp small vocabs and preserve NAX/Q8 sizing" {
    try std.testing.expectEqual(@as(u32, 0), headChunks(0, true));
    try std.testing.expectEqual(@as(u32, 1), headChunks(16, true));
    try std.testing.expectEqual(@as(u32, 2), headChunks(64, true));
    try std.testing.expectEqual(@as(u32, nax_head_chunks), headChunks(248320, true));
    try std.testing.expectEqual(@as(u32, q8_head_chunks), headChunks(248320, false));
    try std.testing.expectEqual(@as(usize, 0), headBudgetBytes(248320, 96, true));
    try std.testing.expectEqual(@as(usize, 0), headBudgetBytes(248320, 128, false));
    try std.testing.expect(headBudgetBytes(248320, 2048, true) < headBudgetBytes(248320, 2048, false));
    try std.testing.expectEqual(@as(usize, 248320 * 2048 + 248320 * 32 * 4), q8Bytes(248320, 2048));
}

test "Qwen4 DFlash2 NAX Q6 fragment home mapping is bijective and shuffle peers align on hy" {
    var seen: [4][8]bool = @splat(@splat(false));
    for (0..32) |lane| {
        const h = fragHome(@intCast(lane));
        try std.testing.expect(h[0] < 16 and (h[0] & 3) == 0 and h[1] < 8);
        try std.testing.expect(!seen[h[0] / 4][h[1]]);
        seen[h[0] / 4][h[1]] = true;
        const hy = h[1];
        const hy_base = ((hy & 4) << 2) | ((hy & 3) << 1);
        for (0..4) |pass| {
            const src: u16 = @intCast(hy_base | ((pass & 2) << 2) | (pass & 1));
            const sh = fragHome(src);
            try std.testing.expectEqual(@as(u32, @intCast(pass * 4)), sh[0]);
            try std.testing.expectEqual(hy, sh[1]);
        }
    }
}
