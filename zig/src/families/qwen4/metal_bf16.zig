//! Fast Metal BF16 projections, fused HC boundary kernels, GPU argmax, and GPU-resident MTP MoE for Qwen4.
const std = @import("std");
const wo = @import("core").weight_only;
const Q8 = @import("metal_q8.zig").Cache;
const Q4 = @import("metal_q4.zig").Cache;

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/bf16_proj.metal") ++
    @embedFile("../../../kernels/metal/qwen4/bf16_proj_fused.metal");
pub const nax_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/bf16_nax.metal");

const Args = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    ldy: u32,
    col_off: u32,
    act_mode: u32 = 0,
    streams: u32 = 1,
    pad0: u32 = 0,
};
const HcNormArgs = extern struct { rows: u32, hidden: u32, streams: u32, eps: f32 };
const HcWbNormArgs = extern struct { rows: u32, hidden: u32, streams: u32, round_mid: u32, eps: f32, pad0: u32 = 0 };
const HcUpMixArgs = extern struct { rows: u32, hidden: u32, k: u32, streams: u32 };
const HcDownInjectArgs = extern struct { rows: u32, n_down: u32, n_inj: u32, k: u32, ldy_down: u32, ldy_inj: u32, streams: u32, pad0: u32 = 0 };
pub const MtpExpertDesc = extern struct { gate: u64, up: u64, down: u64 };
pub const MtpMoeArgs = extern struct { hidden: u32, inter: u32, num_experts: u32, top_k: u32 };

pub fn Kernels(comptime M: type) type {
    return struct {
        const Self = @This();
        const names = [_][]const u8{
            "qwen4_bf16_gemv_r1",
            "qwen4_bf16_gemv_r4",
            "qwen4_bf16_gemv_r8",
            "qwen4_bf16_gemv_r16",
            "qwen4_bf16_ksplit_r1",
            "qwen4_bf16_ksplit_r4",
            "qwen4_bf16_ksplit_r8",
            "qwen4_bf16_ksplit_r16",
            "qwen4_hc_norm_fused",
            "qwen4_hc_up_mix_r1",
            "qwen4_hc_up_mix_r4",
            "qwen4_hc_up_mix_r8",
            "qwen4_hc_up_mix_r16",
            "qwen4_bf16_argmax",
            "qwen4_mtp_route",
            "qwen4_mtp_moe_gu_swiglu",
            "qwen4_mtp_moe_down_combine",
            "qwen4_qsa_cache_write",
            "qwen4_hc_writeback_norm",
            "qwen4_qsa_merge_gated",
            "qwen4_bf16_gu_swiglu_r1",
            "qwen4_bf16_gu_swiglu_r4",
            "qwen4_bf16_gu_swiglu_r8",
            "qwen4_bf16_gu_swiglu_r16",
            "qwen4_hc_down_inject_ksplit_r1",
            "qwen4_hc_down_inject_ksplit_r4",
            "qwen4_hc_down_inject_ksplit_r8",
            "qwen4_hc_down_inject_ksplit_r16",
            "qwen4_embed_broadcast",
            "qwen4_hc_stream_mean",
        };
        const min_threads = [_]usize{
            128, 64,  64,  64,  128, 128, 128, 128, 256, 128, 64,  64,  64,  1024,
            32,  256, 256, 256, 256, 256, 128, 128, 128, 128, 128, 128, 128, 128,
            256, 256,
        };
        const NaxPipes = struct {
            gemm: M.Pipeline,
            gemm_sn: M.Pipeline,
            gu_swiglu: M.Pipeline,
            hc_up_mix: M.Pipeline,
            hc_down_inject: M.Pipeline,
            fn load(device: M.Device, metal4: bool) ?NaxPipes {
                if (comptime !@hasDecl(M.Device, "tensorUnits") or !@hasDecl(M.Library, "fromSourceNoLog") or !@hasDecl(M.Pipeline, "initOptional")) return null;
                if (!metal4 or !device.tensorUnits()) return null;
                const lib = M.Library.fromSourceNoLog(device, nax_source, M.CompileOptions.mlx()) catch return null;
                defer lib.deinit();
                const gemm = M.Pipeline.initOptional(device, lib, "qwen4_bf16_nax_gemm", false) catch return null;
                errdefer gemm.deinit();
                const gemm_sn = M.Pipeline.initOptional(device, lib, "qwen4_bf16_nax_gemm_sn", false) catch return null;
                errdefer gemm_sn.deinit();
                const gu_swiglu = M.Pipeline.initOptional(device, lib, "qwen4_bf16_gu_swiglu_nax", false) catch return null;
                errdefer gu_swiglu.deinit();
                const hc_up_mix = M.Pipeline.initOptional(device, lib, "qwen4_hc_up_mix_nax", false) catch return null;
                errdefer hc_up_mix.deinit();
                const hc_down_inject = M.Pipeline.initOptional(device, lib, "qwen4_hc_down_inject_nax", false) catch return null;
                errdefer hc_down_inject.deinit();
                if (gemm.maxThreads() < 128 or gemm_sn.maxThreads() < 128 or gu_swiglu.maxThreads() < 128 or hc_up_mix.maxThreads() < 128 or hc_down_inject.maxThreads() < 128) return null;
                return .{ .gemm = gemm, .gemm_sn = gemm_sn, .gu_swiglu = gu_swiglu, .hc_up_mix = hc_up_mix, .hc_down_inject = hc_down_inject };
            }
            fn deinit(n: *NaxPipes) void {
                n.hc_down_inject.deinit();
                n.hc_up_mix.deinit();
                n.gu_swiglu.deinit();
                n.gemm_sn.deinit();
                n.gemm.deinit();
            }
        };
        pipes: [names.len]M.Pipeline = undefined,
        nax: ?NaxPipes = null,
        q8: ?Q8(M) = null,
        q4: ?Q4(M) = null,
        count: usize = 0,

        pub fn load(device: M.Device, metal4: bool) !Self {
            if (comptime @hasDecl(M, "objc") and @hasDecl(M.objc, "Pool")) {
                const pool = M.objc.Pool.push();
                defer pool.pop();
                return loadInner(device, metal4);
            }
            return loadInner(device, metal4);
        }

        fn loadInner(device: M.Device, metal4: bool) !Self {
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            var out: Self = .{};
            errdefer out.deinit();
            for (names, min_threads, 0..) |name, need, i| {
                const pipe = try M.Pipeline.init(device, lib, name, false);
                out.pipes[i] = pipe;
                out.count += 1;
                if (pipe.simdWidth() != 32 or pipe.maxThreads() < need) return error.WeightOnlyThreads;
            }
            out.nax = NaxPipes.load(device, metal4);
            return out;
        }

        pub fn enableQ8(k: *Self, a: std.mem.Allocator, device: M.Device) void {
            if (k.q8 == null) k.q8 = Q8(M).load(a, device);
        }

        pub fn enableQ4(k: *Self, a: std.mem.Allocator, device: M.Device, mode: u32, nax_mode: u32) bool {
            if (k.q4 == null and mode > 0) k.q4 = Q4(M).load(a, device, mode, nax_mode);
            return k.q4 != null;
        }

        pub fn deinit(k: *Self) void {
            if (k.q4) |*q| q.deinit();
            if (k.q8) |*q| q.deinit();
            if (k.nax) |*n| n.deinit();
            for (k.pipes[0..k.count]) |pipe| pipe.deinit();
            k.* = undefined;
        }

        pub fn canHandle(p: wo.Params, x_offset: usize) bool {
            return p.format == .bf16 and p.k > 0 and @mod(p.k, 8) == 0 and (x_offset & 15) == 0;
        }

        pub fn encode(
            k: *Self,
            enc: M.ComputeEncoder,
            p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            w_buf: M.Buffer,
            y_buf: M.Buffer,
            y_off: usize,
            ldy: usize,
            col_off: usize,
            with_barrier: bool,
        ) void {
            k.encodeAct(enc, p, x_buf, x_off, w_buf, y_buf, y_off, ldy, col_off, 0, 1, with_barrier);
        }

        pub fn encodeAct(
            k: *Self,
            enc: M.ComputeEncoder,
            p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            w_buf: M.Buffer,
            y_buf: M.Buffer,
            y_off: usize,
            ldy: usize,
            col_off: usize,
            act_mode: u32,
            streams: u32,
            with_barrier: bool,
        ) void {
            const rows: u32 = @intCast(p.rows);
            const n: u32 = @intCast(p.n);
            const kdim: u32 = @intCast(p.k);
            const args: Args = .{
                .rows = rows,
                .n = n,
                .k = kdim,
                .ldy = @intCast(ldy),
                .col_off = @intCast(col_off),
                .act_mode = act_mode,
                .streams = streams,
            };
            if (rows >= 32 and n >= 32 and (y_off & 7) == 0) if (k.nax) |nax| {
                const small_n = n <= 512;
                enc.setPipeline(if (small_n) nax.gemm_sn else nax.gemm);
                enc.setBuffer(x_buf, x_off, 0);
                enc.setBuffer(w_buf, 0, 1);
                enc.setBuffer(y_buf, y_off, 2);
                enc.setBytes(std.mem.asBytes(&args), 3);
                if (small_n) {
                    enc.dispatchGroups(M.Size.of((@as(usize, n) + 63) / 64, (@as(usize, rows) + 63) / 64, 1), M.Size.of(128, 1, 1));
                } else {
                    enc.dispatchGroups(M.Size.of((@as(usize, n) + 127) / 128, (@as(usize, rows) + 63) / 64, 1), M.Size.of(128, 1, 1));
                }
                if (with_barrier) enc.barrier();
                return;
            };
            if (k.q4) |*q4| if (q4.tryEncodeAct(enc, p, x_buf, x_off, w_buf, y_buf, y_off, ldy, col_off, act_mode, streams, with_barrier)) return;
            if (k.q8) |*q8| if (q8.tryEncodeAct(enc, p, x_buf, x_off, w_buf, y_buf, y_off, ldy, col_off, act_mode, streams, with_barrier)) return;
            const use_ksplit = n <= 640 and kdim >= 1024;
            const row_idx: usize = if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else 3;
            const pipe_idx: usize = (if (use_ksplit) @as(usize, 4) else 0) + row_idx;
            const tg_threads: usize = if (use_ksplit or rows == 1) 128 else 64;
            const grid_x: usize = if (use_ksplit) @as(usize, n) else if (rows == 1) (@as(usize, n) + 7) / 8 else (@as(usize, n) + 1) / 2;
            const grid_y: usize = if (use_ksplit and row_idx == 3) (@as(usize, rows) + 15) / 16 else 1;
            enc.setPipeline(k.pipes[pipe_idx]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(y_buf, y_off, 2);
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(M.Size.of(grid_x, grid_y, 1), M.Size.of(tg_threads, 1, 1));
            if (with_barrier) enc.barrier();
        }

        pub fn encodeGuSwiglu(
            k: *Self,
            enc: M.ComputeEncoder,
            p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            wg_buf: M.Buffer,
            wu_buf: M.Buffer,
            act_buf: M.Buffer,
            act_off: usize,
            with_barrier: bool,
        ) void {
            const rows: u32 = @intCast(p.rows);
            const n: u32 = @intCast(p.n);
            const args: Args = .{ .rows = rows, .n = n, .k = @intCast(p.k), .ldy = n, .col_off = 0 };
            if (rows >= 32 and n >= 32 and (act_off & 7) == 0) if (k.nax) |nax| {
                enc.setPipeline(nax.gu_swiglu);
                enc.setBuffer(x_buf, x_off, 0);
                enc.setBuffer(wg_buf, 0, 1);
                enc.setBuffer(wu_buf, 0, 2);
                enc.setBuffer(act_buf, act_off, 3);
                enc.setBytes(std.mem.asBytes(&args), 4);
                enc.dispatchGroups(M.Size.of((@as(usize, n) + 63) / 64, (@as(usize, rows) + 63) / 64, 1), M.Size.of(128, 1, 1));
                if (with_barrier) enc.barrier();
                return;
            };
            if (k.q4) |*q4| if (q4.tryGuSwiglu(enc, p, x_buf, x_off, wg_buf, wu_buf, act_buf, act_off, with_barrier)) return;
            if (k.q8) |*q8| if (q8.tryGuSwiglu(enc, p, x_buf, x_off, wg_buf, wu_buf, act_buf, act_off, with_barrier)) return;
            const pipe_idx: usize = 20 + @as(usize, if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else 3);
            enc.setPipeline(k.pipes[pipe_idx]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(wg_buf, 0, 1);
            enc.setBuffer(wu_buf, 0, 2);
            enc.setBuffer(act_buf, act_off, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(M.Size.of(n, 1, 1), M.Size.of(128, 1, 1));
            if (with_barrier) enc.barrier();
        }

        pub fn encodeHcDownInject(
            k: *Self,
            enc: M.ComputeEncoder,
            down_p: wo.Params,
            inj_p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            w_down: M.Buffer,
            w_inj: M.Buffer,
            y_down: M.Buffer,
            y_down_off: usize,
            ldy_down: usize,
            y_inj: M.Buffer,
            y_inj_off: usize,
            ldy_inj: usize,
            streams: u32,
        ) void {
            const rows: u32 = @intCast(down_p.rows);
            const n_down: u32 = @intCast(down_p.n);
            const n_inj: u32 = @intCast(inj_p.n);
            const kdim: u32 = @intCast(down_p.k);
            const args: HcDownInjectArgs = .{
                .rows = rows,
                .n_down = n_down,
                .n_inj = n_inj,
                .k = kdim,
                .ldy_down = @intCast(ldy_down),
                .ldy_inj = @intCast(ldy_inj),
                .streams = streams,
            };
            if (rows >= 32 and n_down >= 32 and n_inj <= 64 and (y_down_off & 7) == 0 and (y_inj_off & 7) == 0) if (k.nax) |nax| {
                enc.setPipeline(nax.hc_down_inject);
                enc.setBuffer(x_buf, x_off, 0);
                enc.setBuffer(w_down, 0, 1);
                enc.setBuffer(w_inj, 0, 2);
                enc.setBuffer(y_down, y_down_off, 3);
                enc.setBuffer(y_inj, y_inj_off, 4);
                enc.setBytes(std.mem.asBytes(&args), 5);
                enc.dispatchGroups(M.Size.of((@as(usize, n_down) + 63) / 64 + 1, (@as(usize, rows) + 63) / 64, 1), M.Size.of(128, 1, 1));
                enc.barrier();
                return;
            };
            if (k.q4) |*q4| if (q4.tryHcDownInject(enc, down_p, inj_p, x_buf, x_off, w_down, w_inj, y_down, y_down_off, ldy_down, y_inj, y_inj_off, ldy_inj, streams)) return;
            if (k.q8) |*q8| if (q8.tryHcDownInject(enc, down_p, inj_p, x_buf, x_off, w_down, w_inj, y_down, y_down_off, ldy_down, y_inj, y_inj_off, ldy_inj, streams)) return;
            if (n_down <= 640 and kdim >= 1024) {
                const row_idx: usize = if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else 3;
                const grid_y: usize = if (row_idx == 3) (@as(usize, rows) + 15) / 16 else 1;
                enc.setPipeline(k.pipes[24 + row_idx]);
                enc.setBuffer(x_buf, x_off, 0);
                enc.setBuffer(w_down, 0, 1);
                enc.setBuffer(w_inj, 0, 2);
                enc.setBuffer(y_down, y_down_off, 3);
                enc.setBuffer(y_inj, y_inj_off, 4);
                enc.setBytes(std.mem.asBytes(&args), 5);
                enc.dispatchGroups(M.Size.of(@as(usize, n_down) + @as(usize, n_inj), grid_y, 1), M.Size.of(128, 1, 1));
                enc.barrier();
                return;
            }
            k.encodeAct(enc, down_p, x_buf, x_off, w_down, y_down, y_down_off, ldy_down, 0, 1, streams, false);
            k.encodeAct(enc, inj_p, x_buf, x_off, w_inj, y_inj, y_inj_off, ldy_inj, 0, 2, streams, true);
        }

        pub fn hcNormFused(k: *const Self, enc: M.ComputeEncoder, rows: usize, hidden: usize, streams: usize, eps: f32, h_buf: M.Buffer, h_off: usize, nw_buf: M.Buffer, y_buf: M.Buffer, y_off: usize) void {
            const args: HcNormArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .streams = @intCast(streams), .eps = eps };
            enc.setPipeline(k.pipes[8]);
            enc.setBuffer(h_buf, h_off, 0);
            enc.setBuffer(nw_buf, 0, 1);
            enc.setBuffer(y_buf, y_off, 2);
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(M.Size.of(streams, rows, 1), M.Size.of(256, 1, 1));
            enc.barrier();
        }

        pub fn hcUpMix(k: *Self, enc: M.ComputeEncoder, rows: usize, hidden: usize, kdim: usize, streams: usize, low_buf: M.Buffer, low_off: usize, w_buf: M.Buffer, normed_buf: M.Buffer, normed_off: usize, y_buf: M.Buffer, y_off: usize) void {
            const args: HcUpMixArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .k = @intCast(kdim), .streams = @intCast(streams) };
            if (rows >= 32 and hidden >= 32) if (k.nax) |nax| {
                enc.setPipeline(nax.hc_up_mix);
                enc.setBuffer(low_buf, low_off, 0);
                enc.setBuffer(w_buf, 0, 1);
                enc.setBuffer(normed_buf, normed_off, 2);
                enc.setBuffer(y_buf, y_off, 3);
                enc.setBytes(std.mem.asBytes(&args), 4);
                enc.dispatchGroups(M.Size.of((hidden + 63) / 64, (rows + 63) / 64, 1), M.Size.of(128, 1, 1));
                enc.barrier();
                return;
            };
            if (k.q4) |*q4| if (q4.tryHcUpMix(enc, rows, hidden, kdim, streams, low_buf, low_off, w_buf, normed_buf, normed_off, y_buf, y_off)) return;
            if (k.q8) |*q8| if (q8.tryHcUpMix(enc, rows, hidden, kdim, streams, low_buf, low_off, w_buf, normed_buf, normed_off, y_buf, y_off)) return;
            const pipe_idx: usize = if (rows == 1) 9 else if (rows <= 4) 10 else if (rows <= 8) 11 else 12;
            const tg_threads: usize = if (rows == 1) 128 else 64;
            const grid_x: usize = if (rows == 1) (hidden + 7) / 8 else (hidden + 1) / 2;
            enc.setPipeline(k.pipes[pipe_idx]);
            enc.setBuffer(low_buf, low_off, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(normed_buf, normed_off, 2);
            enc.setBuffer(y_buf, y_off, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(M.Size.of(grid_x, 1, 1), M.Size.of(tg_threads, 1, 1));
            enc.barrier();
        }

        pub fn qsaCachePipe(k: *const Self) M.Pipeline {
            return k.pipes[17];
        }

        pub fn qsaMergePipe(k: *const Self) M.Pipeline {
            return k.pipes[19];
        }

        pub fn embedBroadcast(k: *const Self, enc: M.ComputeEncoder, src: M.Buffer, src_off: usize, dst: M.Buffer, dst_off: usize, rows: usize, hidden: usize, streams: usize) void {
            const h8: u32 = @intCast(hidden / 8);
            const args = [4]u32{ h8, @intCast(streams), @intCast(rows), 0 };
            enc.setPipeline(k.pipes[28]);
            enc.setBuffer(src, src_off, 0);
            enc.setBuffer(dst, dst_off, 1);
            enc.setBytes(std.mem.asBytes(&args), 2);
            enc.dispatchGroups(M.Size.of((@as(usize, h8) + 255) / 256, rows, 1), M.Size.of(256, 1, 1));
            enc.barrier();
        }

        pub fn hcStreamMean(k: *const Self, enc: M.ComputeEncoder, h: M.Buffer, h_off: usize, dst: M.Buffer, dst_off: usize, rows: usize, hidden: usize, streams: usize) void {
            const args = [4]u32{ @intCast(hidden), @intCast(streams), @intCast(rows), 0 };
            enc.setPipeline(k.pipes[29]);
            enc.setBuffer(h, h_off, 0);
            enc.setBuffer(dst, dst_off, 1);
            enc.setBytes(std.mem.asBytes(&args), 2);
            enc.dispatchGroups(M.Size.of((hidden + 255) / 256, rows, 1), M.Size.of(256, 1, 1));
            enc.barrier();
        }

        pub fn hcWritebackNorm(
            k: *const Self,
            enc: M.ComputeEncoder,
            rows: usize,
            hidden: usize,
            streams: usize,
            round_mid: u32,
            eps: f32,
            h_buf: M.Buffer,
            h_off: usize,
            br_buf: M.Buffer,
            br_off: usize,
            inj_buf: M.Buffer,
            inj_off: usize,
            nw_buf: M.Buffer,
            normed_buf: M.Buffer,
        ) void {
            const args: HcWbNormArgs = .{
                .rows = @intCast(rows),
                .hidden = @intCast(hidden),
                .streams = @intCast(streams),
                .round_mid = round_mid,
                .eps = eps,
            };
            enc.setPipeline(k.pipes[18]);
            enc.setBuffer(h_buf, h_off, 0);
            enc.setBuffer(br_buf, br_off, 1);
            enc.setBuffer(inj_buf, inj_off, 2);
            enc.setBuffer(nw_buf, 0, 3);
            enc.setBuffer(normed_buf, 0, 4);
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(M.Size.of(streams, rows, 1), M.Size.of(256, 1, 1));
            enc.barrier();
        }

        pub fn bf16Argmax(k: *const Self, enc: M.ComputeEncoder, logits_buf: M.Buffer, logits_off: usize, out_buf: M.Buffer, out_off: usize, vocab: usize) void {
            const v: u32 = @intCast(vocab);
            enc.setPipeline(k.pipes[13]);
            enc.setBuffer(logits_buf, logits_off, 0);
            enc.setBuffer(out_buf, out_off, 1);
            enc.setBytes(std.mem.asBytes(&v), 2);
            enc.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(1024, 1, 1));
            enc.barrier();
        }

        pub fn mtpMoe(
            k: *const Self,
            enc: M.ComputeEncoder,
            x_buf: M.Buffer,
            x_off: usize,
            logits_buf: M.Buffer,
            logits_off: usize,
            table_buf: M.Buffer,
            res_ids: []const M.objc.Id,
            picks_buf: M.Buffer,
            picks_off: usize,
            wts_buf: M.Buffer,
            wts_off: usize,
            acts_buf: M.Buffer,
            acts_off: usize,
            shared_buf: M.Buffer,
            shared_off: usize,
            gate_buf: M.Buffer,
            gate_off: usize,
            out_buf: M.Buffer,
            out_off: usize,
            args: MtpMoeArgs,
        ) void {
            if (res_ids.len > 0) enc.useResources(res_ids, M.ResourceUsage.read);
            enc.setPipeline(k.pipes[14]);
            enc.setBuffer(logits_buf, logits_off, 0);
            enc.setBuffer(picks_buf, picks_off, 1);
            enc.setBuffer(wts_buf, wts_off, 2);
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(32, 1, 1));
            enc.barrier();
            enc.setPipeline(k.pipes[15]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(table_buf, 0, 1);
            enc.setBuffer(picks_buf, picks_off, 2);
            enc.setBuffer(acts_buf, acts_off, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(M.Size.of((@as(usize, args.inter) + 7) / 8, args.top_k, 1), M.Size.of(256, 1, 1));
            enc.barrier();
            enc.setPipeline(k.pipes[16]);
            enc.setBuffer(acts_buf, acts_off, 0);
            enc.setBuffer(table_buf, 0, 1);
            enc.setBuffer(picks_buf, picks_off, 2);
            enc.setBuffer(wts_buf, wts_off, 3);
            enc.setBuffer(shared_buf, shared_off, 4);
            enc.setBuffer(gate_buf, gate_off, 5);
            enc.setBuffer(out_buf, out_off, 6);
            enc.setBytes(std.mem.asBytes(&args), 7);
            enc.dispatchGroups(M.Size.of((@as(usize, args.hidden) + 7) / 8, 1, 1), M.Size.of(256, 1, 1));
            enc.barrier();
        }
    };
}
