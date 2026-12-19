//! CUDA GPU EXL3 quantizer engine: 2D FWHT, exact/SRAM/fast/beam Viterbi, block-LDL^T LDLQ, and cuBLAS X^T X.
const std = @import("std");
const cuda = @import("cuda");
pub const params = @import("params.zig");
pub const pack = @import("pack.zig");
pub const scales = @import("scales.zig");
pub const hessian = @import("hessian.zig");
pub const safetensors_writer = @import("safetensors_writer.zig");
pub const scale_opt = @import("scale_opt.zig");
const blas_metrics = @import("blas_metrics.zig");
const hessian_fast = @import("hessian_fast.zig");
const cuda_blas = @import("cuda_blas.zig");
const cuda_pipelines = @import("cuda_pipelines.zig");
const cuda_staging = @import("cuda_staging.zig");
const cd = @import("cuda_dispatch.zig");

/// Stateful CUDA EXL3 quantizer owning driver/context, pinned async staging pool, fatbin kernels, and cuBLAS/cuSOLVER.
pub const Quantizer = struct {
    gpa: std.mem.Allocator,
    driver: *cuda.Driver,
    ctx: cuda.Context,
    pool: cuda_staging.StagingPool,
    pipes: cuda_pipelines.Pipelines,
    cublas: ?cuda_blas.Cublas = null,
    cusolver: ?cuda_blas.Cusolver = null,
    lut_buf: cuda.DeviceBuffer,
    vram_total_bytes: usize = 0,
    default_workspace_mib: u32 = 512,

    /// Initializes the CUDA primary context, dual async streams, fatbin kernels, cuBLAS/cuSOLVER, and 768 KiB LUT.
    pub fn init(gpa: std.mem.Allocator, workspace_mib: u32) !Quantizer {
        const driver = try gpa.create(cuda.Driver);
        errdefer gpa.destroy(driver);
        driver.* = try cuda.Driver.open();
        errdefer driver.close();
        var ctx = try cuda.Context.shared(driver);
        errdefer ctx.deinit();
        var pool = try cuda_staging.StagingPool.init(driver);
        errdefer pool.deinit();
        var pipes = try cuda_pipelines.Pipelines.init(driver);
        errdefer pipes.deinit();
        var lut_buf = try cuda_pipelines.buildFastLutBuffer(gpa, driver);
        errdefer lut_buf.free();

        var cublas = cuda_blas.Cublas.open();
        if (cublas) |*cb| cb.setStream(pool.compute_stream) catch {
            cb.deinit();
            cublas = null;
        };
        errdefer if (cublas) |*cb| cb.deinit();

        var cusolver = cuda_blas.Cusolver.open();
        if (cusolver) |*cs| cs.setStream(pool.compute_stream) catch {
            cs.deinit();
            cusolver = null;
        };
        errdefer if (cusolver) |*cs| cs.deinit();

        const mem = ctx.memInfo() catch cuda.Context.MemInfo{ .free = 0, .total = 0 };
        const auto_mib: u32 = if (workspace_mib > 0)
            workspace_mib
        else if (mem.total >= 96 * @as(usize, 1024 * 1024 * 1024))
            2048
        else
            512;

        return .{
            .gpa = gpa,
            .driver = driver,
            .ctx = ctx,
            .pool = pool,
            .pipes = pipes,
            .cublas = cublas,
            .cusolver = cusolver,
            .lut_buf = lut_buf,
            .vram_total_bytes = mem.total,
            .default_workspace_mib = auto_mib,
        };
    }

    /// Releases all GPU buffers, pinned host buffers, cuBLAS/cuSOLVER handles, streams, and CUDA context.
    pub fn deinit(self: *Quantizer) void {
        self.ctx.makeCurrent() catch {};
        self.pool.deinit();
        self.lut_buf.free();
        if (self.cusolver) |*cs| cs.deinit();
        if (self.cublas) |*cb| cb.deinit();
        self.pipes.deinit();
        self.ctx.deinit();
        self.driver.close();
        self.gpa.destroy(self.driver);
        self.* = undefined;
    }

    fn ensureWorkspace(self: *Quantizer, batch_tiles: usize, cost_elem_bytes: usize, q_stride_bytes: usize, no_dram_cost: bool) !void {
        const pred_bytes = try std.math.mul(usize, try std.math.mul(usize, batch_tiles, 256), q_stride_bytes);
        if (!no_dram_cost) {
            const cost_bytes = try std.math.mul(usize, batch_tiles, params.num_states * cost_elem_bytes);
            _ = try self.pool.ensureDev(&self.pool.cost_a_buf, cost_bytes);
            _ = try self.pool.ensureDev(&self.pool.cost_b_buf, cost_bytes);
        }
        _ = try self.pool.ensureDev(&self.pool.pred_buf, pred_bytes);
    }

    fn chooseTileBatch(self: *const Quantizer, total_tiles: usize, cost_elem_bytes: usize, q_stride_bytes: usize, opts: params.Options) usize {
        if (opts.tile_batch > 0) return @max(@as(usize, 1), @min(total_tiles, @as(usize, opts.tile_batch)));
        const mib: usize = if (opts.workspace_mib > 0) opts.workspace_mib else self.default_workspace_mib;
        const no_dram_cost = opts.fast_sram or cd.sramExactIndex(opts.width.halves) != null;
        const per_tile = (if (no_dram_cost) @as(usize, 0) else 2 * params.num_states * cost_elem_bytes) + 256 * q_stride_bytes;
        const max_batch = @max(@as(usize, 1), (@max(mib, 16) * 1024 * 1024) / per_tile);
        if (total_tiles <= max_batch) return total_tiles;
        const waves = (total_tiles + max_batch - 1) / max_batch;
        return (total_tiles + waves - 1) / waves;
    }

    /// Computes H[k, k] = alpha * (X[m, k]^T @ X[m, k]) + beta * H[k, k] on GPU using cuBLAS TF32/FP32 Tensor Cores.
    pub fn hessianOuterF32(self: *Quantizer, x_mk: []const f32, m: usize, k: usize, h_kk_io: []f32, alpha: f32, beta: f32, use_tf32: bool) !void {
        try self.ctx.makeCurrent();
        if (m == 0 or k == 0 or x_mk.len != try std.math.mul(usize, m, k) or h_kk_io.len != try std.math.mul(usize, k, k)) {
            return error.InvalidShape;
        }
        const cb = &(self.cublas orelse return error.CublasUnavailable);
        const x_dev = try self.pool.ensureDev(&self.pool.x_outer_buf, x_mk.len * @sizeOf(f32));
        const h_dev = try self.pool.ensureDev(&self.pool.h_f32_buf, h_kk_io.len * @sizeOf(f32));
        try self.pool.uploadF32Async(x_dev, x_mk, self.pool.transfer_stream, false);
        if (beta != 0.0) try self.pool.uploadF32Async(h_dev, h_kk_io, self.pool.transfer_stream, true);
        try self.pool.syncTransferToCompute();
        try cb.setStream(self.pool.compute_stream);
        try cb.hessianOuterF32(x_dev.ptr, h_dev.ptr, m, k, alpha, beta, use_tf32);
        try self.pool.downloadF32Sync(h_dev, h_kk_io, true);
    }

    /// Runs a standalone 2D 128-point FWHT on [k, n] on GPU (for tests and reference parity checks).
    pub fn fwht2dGpu(self: *Quantizer, data: []f32, k: usize, n: usize, row_scale: ?[]const f32, col_scale: ?[]const f32, scale_mode: u32) !void {
        try self.ctx.makeCurrent();
        if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0 or data.len != k * n) return error.InvalidShape;
        if (row_scale) |rs| if (rs.len != n) return error.InvalidShape;
        if (col_scale) |cs| if (cs.len != k) return error.InvalidShape;

        const buf = try self.pool.ensureDev(&self.pool.w_rot_buf, data.len * @sizeOf(f32));
        try self.pool.uploadF32Async(buf, data, self.pool.compute_stream, false);
        var r_ptr: u64 = buf.ptr;
        if (row_scale) |rs| {
            const rb = try self.pool.ensureDev(&self.pool.svh_buf, rs.len * @sizeOf(f32));
            try self.pool.uploadF32Async(rb, rs, self.pool.compute_stream, true);
            r_ptr = rb.ptr;
        }
        var c_ptr: u64 = buf.ptr;
        if (col_scale) |cs| {
            const cb_buf = try self.pool.ensureDev(&self.pool.suh_buf, cs.len * @sizeOf(f32));
            try self.pool.uploadF32Async(cb_buf, cs, self.pool.compute_stream, true);
            c_ptr = cb_buf.ptr;
        }
        try cd.launchFwhtRows(&self.pipes, self.pool.compute_stream, buf.ptr, buf.ptr, r_ptr, k, n, if (row_scale != null) scale_mode else 0);
        try cd.launchFwhtCols(&self.pipes, self.pool.compute_stream, buf.ptr, buf.ptr, c_ptr, k, n, if (col_scale != null) scale_mode else 0);
        try self.pool.downloadF32Sync(buf, data, false);
    }

    /// Quantizes one [16, n] strip of rotated weights on GPU using exact 65,536-state Viterbi.
    pub fn quantizeStripGpu(self: *Quantizer, w_strip: []const f32, n: usize, width: params.Width, codebook: params.Codebook, trellis_out: []i16, w_hat_out: ?[]f32) !void {
        try self.ctx.makeCurrent();
        try params.validateWidth(width, codebook);
        if (n == 0 or n % 16 != 0 or w_strip.len != 16 * n) return error.InvalidShape;
        const tiles_n = n / 16;
        if (trellis_out.len != tiles_n * width.tileWords()) return error.InvalidShape;
        if (w_hat_out) |wh| if (wh.len != 16 * n) return error.InvalidShape;

        const q_stride: usize = @as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(width)));
        const q_stride_bytes = q_stride >> @intCast(cd.predPackShift(width));
        const cost_elem = cd.costElemBytes(width);
        const no_dram = cd.sramExactIndex(width.halves) != null;
        const batch = self.chooseTileBatch(tiles_n, cost_elem, q_stride_bytes, .{ .width = width, .codebook = codebook });
        try self.ensureWorkspace(batch, cost_elem, q_stride_bytes, no_dram);

        const in_dev = try self.pool.ensureDev(&self.pool.w_rot_buf, w_strip.len * @sizeOf(f32));
        const hat_dev = try self.pool.ensureDev(&self.pool.w_hat_buf, 16 * n * @sizeOf(f32));
        const trel_dev = try self.pool.ensureDev(&self.pool.trellis_buf, trellis_out.len * @sizeOf(i16));

        try self.pool.uploadF32Async(in_dev, w_strip, self.pool.compute_stream, false);
        const ca_ptr = if (self.pool.cost_a_buf) |b| b.ptr else 0;
        const cb_ptr = if (self.pool.cost_b_buf) |b| b.ptr else 0;
        try cd.launchViterbiStrip(&self.pipes, self.lut_buf.ptr, ca_ptr, cb_ptr, self.pool.pred_buf.?.ptr, self.pool.compute_stream, in_dev.ptr, hat_dev.ptr, trel_dev.ptr, n, 0, 0, 0, batch, width, codebook, q_stride, w_hat_out != null, false);
        try self.pool.downloadI16Sync(trel_dev, trellis_out, false);
        if (w_hat_out) |wh| try self.pool.downloadF32Sync(hat_dev, wh, true);
    }

    /// Quantizes one linear weight matrix [k_orig, n_orig] into an owned EXL3 QuantizedLayer.
    pub fn quantizeLayer(self: *Quantizer, gpa: std.mem.Allocator, w_kn: []const f32, k_orig: usize, n_orig: usize, h_kk: ?[]const f64, opts: params.Options) !params.QuantizedLayer {
        return self.quantizeLayerWithDeq(gpa, w_kn, k_orig, n_orig, h_kk, opts, null);
    }

    const HessianIn = union(enum) { f64: []const f64, f32: []const f32 };

    /// Quantizes one matrix and optionally copies the unrotated refitted [k_orig, n_orig] FP32 weight into `w_hat_out`.
    pub fn quantizeLayerWithDeq(self: *Quantizer, gpa: std.mem.Allocator, w_kn: []const f32, k_orig: usize, n_orig: usize, h_kk: ?[]const f64, opts: params.Options, w_hat_out: ?[]f32) !params.QuantizedLayer {
        return self.quantizeLayerCore(gpa, w_kn, k_orig, n_orig, if (h_kk) |h| .{ .f64 = h } else null, opts, w_hat_out);
    }

    /// Quantizes one matrix directly from an FP32 Hessian using GPU FWHT rotation and cuSOLVER Cholesky.
    pub fn quantizeLayerWithDeqF32(self: *Quantizer, gpa: std.mem.Allocator, w_kn: []const f32, k_orig: usize, n_orig: usize, h_kk_f32: ?[]const f32, opts: params.Options, w_hat_out: ?[]f32) !params.QuantizedLayer {
        return self.quantizeLayerCore(gpa, w_kn, k_orig, n_orig, if (h_kk_f32) |h| .{ .f32 = h } else null, opts, w_hat_out);
    }

    fn tryGpuCholeskyBlockLdl(self: *Quantizer, h_rot_f32_host: []const f32, work_f32_host: []f32, u_host: []f32, k_pad: usize, init_damp: f64) bool {
        const cs = &(self.cusolver orelse return false);
        if (k_pad < 512 or k_pad > std.math.maxInt(c_int)) return false;
        const mean_diag = hessian_fast.symmetrizeF32(h_rot_f32_host, work_f32_host, k_pad) orelse return false;
        if (!std.math.isFinite(mean_diag) or mean_diag <= 0.0) return false;
        const diag_add: f32 = @floatCast(init_damp * mean_diag);
        for (0..k_pad) |i| work_f32_host[i * k_pad + i] += diag_add;

        const d_mat = self.pool.ensureDev(&self.pool.h_rot_f32_buf, k_pad * k_pad * @sizeOf(f32)) catch return false;
        self.pool.uploadF32Async(d_mat, work_f32_host, self.pool.compute_stream, false) catch return false;
        cs.setStream(self.pool.compute_stream) catch return false;
        const lwork = cs.spotrfWorkElems(d_mat.ptr, k_pad) catch return false;
        const d_work = self.pool.ensureDev(&self.pool.solver_work_buf, lwork * @sizeOf(f32)) catch return false;
        const d_info = self.pool.ensureDev(&self.pool.solver_info_buf, @sizeOf(c_int)) catch return false;
        cs.spotrfLower(d_mat.ptr, k_pad, d_work.ptr, lwork, d_info.ptr) catch return false;

        var info_val: c_int = -1;
        d_info.download(0, std.mem.asBytes(&info_val)) catch return false;
        if (info_val != 0) return false;
        self.pool.downloadF32Sync(d_mat, work_f32_host, false) catch return false;

        const min_piv: f32 = @floatCast(1.0e-4 * @sqrt(mean_diag));
        for (0..k_pad) |i| {
            const d = work_f32_host[i * k_pad + i];
            if (!std.math.isFinite(d) or d <= min_piv) return false;
        }
        return hessian_fast.buildFeedbackUF32Into(work_f32_host, u_host, k_pad);
    }

    fn quantizeLayerCore(self: *Quantizer, gpa: std.mem.Allocator, w_kn: []const f32, k_orig: usize, n_orig: usize, h_in: ?HessianIn, opts: params.Options, w_hat_out: ?[]f32) !params.QuantizedLayer {
        try self.ctx.makeCurrent();
        try params.validateOptions(opts);
        if (w_hat_out) |dst| if (dst.len != try std.math.mul(usize, k_orig, n_orig)) return error.InvalidShape;
        const k_pad = try params.pad128(k_orig);
        const n_pad = try params.pad128(n_orig);

        var padded_owned: ?[]f32 = null;
        defer if (padded_owned) |p| gpa.free(p);
        const w_src: []const f32 = if (k_orig == k_pad and n_orig == n_pad) blk: {
            if (w_kn.len != try std.math.mul(usize, k_orig, n_orig)) return error.InvalidShape;
            break :blk w_kn;
        } else blk: {
            const p = try params.padMatrix(gpa, w_kn, k_orig, n_orig);
            padded_owned = p.data;
            break :blk p.data;
        };
        const total = k_pad * n_pad;

        const sc = try scale_opt.computeDoublyBalancedScales(gpa, w_src, k_pad, n_pad, n_orig, opts.codebook, opts.out_scales, opts.out_sens, opts.svh_gamma, opts.seed);
        errdefer {
            gpa.free(sc.suh);
            gpa.free(sc.svh);
        }
        if (opts.suh_alpha > 0.0) if (h_in) |hin| {
            const h_diag = try scale_opt.extractDiagF64(gpa, if (hin == .f64) hin.f64 else null, if (hin == .f32) hin.f32 else null, k_orig);
            defer gpa.free(h_diag);
            try scale_opt.applySuhSalience(gpa, sc.suh, k_orig, h_diag, opts.suh_alpha);
        };

        const suh_f32 = try gpa.alloc(f32, k_pad);
        defer gpa.free(suh_f32);
        const svh_f32 = try gpa.alloc(f32, n_pad);
        defer gpa.free(svh_f32);
        for (suh_f32, sc.suh) |*d, s| d.* = @floatCast(s);
        for (svh_f32, sc.svh) |*d, s| d.* = @floatCast(s);

        const suh_dev = try self.pool.ensureDev(&self.pool.suh_buf, k_pad * @sizeOf(f32));
        const svh_dev = try self.pool.ensureDev(&self.pool.svh_buf, n_pad * @sizeOf(f32));
        const w_rot_dev = try self.pool.ensureDev(&self.pool.w_rot_buf, total * @sizeOf(f32));
        try self.pool.uploadF32Async(suh_dev, suh_f32, self.pool.transfer_stream, false);
        try self.pool.uploadF32Async(svh_dev, svh_f32, self.pool.transfer_stream, false);
        try self.pool.uploadF32Async(w_rot_dev, w_src, self.pool.transfer_stream, true);
        try self.pool.syncTransferToCompute();

        var h_pad_owned: ?[]f64 = null;
        defer if (h_pad_owned) |hp| gpa.free(hp);
        var h_pad_slice: ?[]const f64 = null;
        var h_f32_ready = false;
        var ldl = hessian.LdlResult{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = true };
        defer ldl.deinit(gpa);
        var u_dev_opt: ?cuda.DeviceBuffer = null;

        if (h_in != null and h_in.? == .f32 and k_pad >= 512) {
            const h_raw = h_in.?.f32;
            if (h_raw.len != try std.math.mul(usize, k_orig, k_orig)) return error.InvalidShape;
            const kk = k_pad * k_pad;
            const h_host = try gpa.alloc(f32, kk);
            defer gpa.free(h_host);
            if (k_orig == k_pad) {
                blas_metrics.memcpyF32Parallel(h_host, h_raw);
            } else {
                @memset(h_host, 0.0);
                for (0..k_orig) |r| @memcpy(h_host[r * k_pad ..][0..k_orig], h_raw[r * k_orig ..][0..k_orig]);
                var diag_sum: f64 = 0.0;
                for (0..k_orig) |i| diag_sum += h_raw[i * k_orig + i];
                const d_fill: f32 = @floatCast(if (diag_sum > 0.0) diag_sum / @as(f64, @floatFromInt(k_orig)) else 1.0);
                for (k_orig..k_pad) |i| h_host[i * k_pad + i] = d_fill;
            }
            const hf_dev = try self.pool.ensureDev(&self.pool.h_f32_buf, kk * @sizeOf(f32));
            const h_rot_dev = try self.pool.ensureDev(&self.pool.h_rot_f32_buf, kk * @sizeOf(f32));
            const u_dev = try self.pool.ensureDev(&self.pool.u_buf, kk * @sizeOf(f32));
            u_dev_opt = u_dev;
            try self.pool.uploadF32Async(hf_dev, h_host, self.pool.compute_stream, false);
            try cd.launchFwhtRows(&self.pipes, self.pool.compute_stream, w_rot_dev.ptr, w_rot_dev.ptr, svh_dev.ptr, k_pad, n_pad, 2);
            try cd.launchFwhtCols(&self.pipes, self.pool.compute_stream, w_rot_dev.ptr, w_rot_dev.ptr, suh_dev.ptr, k_pad, n_pad, 2);
            try cd.launchFwhtRows(&self.pipes, self.pool.compute_stream, hf_dev.ptr, h_rot_dev.ptr, suh_dev.ptr, k_pad, k_pad, 1);
            try cd.launchFwhtCols(&self.pipes, self.pool.compute_stream, h_rot_dev.ptr, h_rot_dev.ptr, suh_dev.ptr, k_pad, k_pad, 1);
            h_f32_ready = true;

            const h_rot_host = try gpa.alloc(f32, kk);
            defer gpa.free(h_rot_host);
            try self.pool.downloadF32Sync(h_rot_dev, h_rot_host, false);
            const u_host = try gpa.alloc(f32, kk);
            defer gpa.free(u_host);
            if (self.tryGpuCholeskyBlockLdl(h_rot_host, h_host, u_host, k_pad, opts.damp)) {
                ldl = .{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = false };
            } else {
                const h_rot_f64 = try gpa.alloc(f64, kk);
                defer gpa.free(h_rot_f64);
                for (h_rot_f64, h_rot_host) |*d, v| d.* = v;
                const ldl_work = try gpa.alloc(f64, kk);
                defer gpa.free(ldl_work);
                ldl = try hessian.solveBlockLdlWithWork(gpa, h_rot_f64, ldl_work, k_pad, opts.damp, u_host);
            }
            if (!ldl.data_free) try self.pool.uploadF32Async(u_dev, u_host, self.pool.compute_stream, false);
        } else {
            if (h_in) |hin| {
                const h_f64_raw: []const f64 = switch (hin) {
                    .f64 => |s| s,
                    .f32 => |s| blk: {
                        const tmp = try gpa.alloc(f64, s.len);
                        for (tmp, s) |*d, v| d.* = v;
                        h_pad_owned = tmp;
                        break :blk tmp;
                    },
                };
                if (k_orig == k_pad) {
                    if (h_f64_raw.len != try std.math.mul(usize, k_pad, k_pad)) return error.InvalidShape;
                    h_pad_slice = h_f64_raw;
                } else {
                    const hp = try hessian.padHessian(gpa, h_f64_raw, k_orig);
                    if (h_pad_owned) |old| gpa.free(old);
                    h_pad_owned = hp.data;
                    h_pad_slice = hp.data;
                }
                const kk = k_pad * k_pad;
                const h_rot_f64 = try gpa.alloc(f64, kk);
                defer gpa.free(h_rot_f64);
                const u_host = try gpa.alloc(f32, kk);
                defer gpa.free(u_host);
                blas_metrics.rotateHessianParallel(h_pad_slice.?, sc.suh, k_pad, h_rot_f64);
                const ldl_work = try gpa.alloc(f64, kk);
                defer gpa.free(ldl_work);
                ldl = try hessian.solveBlockLdlWithWork(gpa, h_rot_f64, ldl_work, k_pad, opts.damp, u_host);
                if (!ldl.data_free) {
                    const u_dev = try self.pool.ensureDev(&self.pool.u_buf, kk * @sizeOf(f32));
                    u_dev_opt = u_dev;
                    try self.pool.uploadF32Async(u_dev, u_host, self.pool.compute_stream, false);
                }
            }
            try cd.launchFwhtRows(&self.pipes, self.pool.compute_stream, w_rot_dev.ptr, w_rot_dev.ptr, svh_dev.ptr, k_pad, n_pad, 2);
            try cd.launchFwhtCols(&self.pipes, self.pool.compute_stream, w_rot_dev.ptr, w_rot_dev.ptr, suh_dev.ptr, k_pad, n_pad, 2);
        }

        const q_stride: usize = if (opts.fast_sram) 4096 else @as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(opts.width)));
        const raw_q_bytes = q_stride >> @intCast(cd.predPackShift(opts.width));
        const q_stride_bytes: usize = if (opts.fast_sram and opts.width.halves >= 4 and opts.width.halves <= 10) @max(raw_q_bytes, 2048) else raw_q_bytes;
        const cost_elem = cd.costElemBytes(opts.width);
        const tiles_k = k_pad / params.tile_dim;
        const tiles_n = n_pad / params.tile_dim;
        const total_tiles = tiles_k * tiles_n;
        const ldlq_active = !ldl.data_free;
        const batch = self.chooseTileBatch(if (ldlq_active) tiles_n else total_tiles, cost_elem, q_stride_bytes, opts);
        const no_dram_cost = opts.fast_sram or cd.sramExactIndex(opts.width.halves) != null;
        try self.ensureWorkspace(batch, cost_elem, q_stride_bytes, no_dram_cost);

        const w_hat_dev = try self.pool.ensureDev(&self.pool.w_hat_buf, total * @sizeOf(f32));
        const trellis_len = total_tiles * opts.width.tileWords();
        const trellis_dev = try self.pool.ensureDev(&self.pool.trellis_buf, trellis_len * @sizeOf(i16));

        const use_gpu_refit = (h_f32_ready or h_pad_slice != null) and k_pad > 256;
        if (use_gpu_refit and !h_f32_ready) {
            const kk = k_pad * k_pad;
            const h_tmp = try gpa.alloc(f32, kk);
            defer gpa.free(h_tmp);
            blas_metrics.convertF64ToF32Parallel(h_pad_slice.?, h_tmp);
            const hf_dev = try self.pool.ensureDev(&self.pool.h_f32_buf, kk * @sizeOf(f32));
            try self.pool.uploadF32Async(hf_dev, h_tmp, self.pool.compute_stream, false);
        }

        const w_hat_host = try gpa.alloc(f32, total);
        defer gpa.free(w_hat_host);
        const trellis = try gpa.alloc(i16, trellis_len);
        errdefer gpa.free(trellis);

        const pctx = .{
            .w_src = w_src,
            .w_rot_dev = w_rot_dev,
            .w_hat_dev = w_hat_dev,
            .trellis_dev = trellis_dev,
            .suh_dev = suh_dev,
            .svh_dev = svh_dev,
            .u_dev_opt = u_dev_opt,
            .suh = sc.suh,
            .svh = sc.svh,
            .suh_f32 = suh_f32,
            .svh_f32 = svh_f32,
            .w_hat_host = w_hat_host,
            .k_pad = k_pad,
            .n_pad = n_pad,
            .k_orig = k_orig,
            .n_orig = n_orig,
            .q_stride = q_stride,
            .batch = batch,
            .ldlq_active = ldlq_active,
            .use_gpu_refit = use_gpu_refit,
            .h_pad_slice = h_pad_slice,
            .opts = opts,
        };

        var metrics = try self.runQuantPass(gpa, pctx);
        try self.pool.downloadI16Sync(trellis_dev, trellis, false);

        if (opts.refine_pass and opts.refit_svh and metrics.proxy_err > 1.0e-12) {
            const suh_best = try gpa.dupe(f16, sc.suh);
            defer gpa.free(suh_best);
            const svh_best = try gpa.dupe(f16, sc.svh);
            defer gpa.free(svh_best);
            var hat_best: ?[]f32 = null;
            defer if (hat_best) |hb| gpa.free(hb);
            if (w_hat_out != null) hat_best = try gpa.dupe(f32, w_hat_host);

            for (suh_f32, sc.suh) |*d, s| d.* = @floatCast(s);
            for (svh_f32, sc.svh) |*d, s| d.* = @floatCast(s);
            try self.pool.uploadF32Async(suh_dev, suh_f32, self.pool.compute_stream, false);
            try self.pool.uploadF32Async(svh_dev, svh_f32, self.pool.compute_stream, false);
            try self.pool.uploadF32Async(w_rot_dev, w_src, self.pool.compute_stream, true);
            try cd.launchFwhtRows(&self.pipes, self.pool.compute_stream, w_rot_dev.ptr, w_rot_dev.ptr, svh_dev.ptr, k_pad, n_pad, 2);
            try cd.launchFwhtCols(&self.pipes, self.pool.compute_stream, w_rot_dev.ptr, w_rot_dev.ptr, suh_dev.ptr, k_pad, n_pad, 2);

            const m2 = try self.runQuantPass(gpa, pctx);
            if (std.math.isFinite(m2.proxy_err) and m2.proxy_err < metrics.proxy_err) {
                metrics = m2;
                try self.pool.downloadI16Sync(trellis_dev, trellis, false);
            } else {
                @memcpy(sc.suh, suh_best);
                @memcpy(sc.svh, svh_best);
                if (hat_best) |hb| blas_metrics.memcpyF32Parallel(w_hat_host, hb);
            }
        }

        if (w_hat_out) |dst| {
            if (n_orig == n_pad) {
                blas_metrics.memcpyF32Parallel(dst, w_hat_host[0 .. k_orig * n_orig]);
            } else {
                for (0..k_orig) |r| @memcpy(dst[r * n_orig ..][0..n_orig], w_hat_host[r * n_pad ..][0..n_orig]);
            }
        }

        return .{
            .trellis = trellis,
            .suh = sc.suh,
            .svh = sc.svh,
            .k = k_pad,
            .n = n_pad,
            .width = opts.width,
            .codebook = opts.codebook,
            .stats = .{
                .k_orig = k_orig,
                .n_orig = n_orig,
                .k_pad = k_pad,
                .n_pad = n_pad,
                .rel_err = metrics.rel_err,
                .proxy_err = metrics.proxy_err,
                .snr_db = metrics.snr_db,
                .damp_used = ldl.damp_used,
                .data_free = !ldlq_active,
            },
        };
    }

    fn runQuantPass(self: *Quantizer, gpa: std.mem.Allocator, p: anytype) !scales.ErrorMetrics {
        const total = p.k_pad * p.n_pad;
        const tiles_k = p.k_pad / params.tile_dim;
        const total_tiles = tiles_k * (p.n_pad / params.tile_dim);
        const ca_ptr = if (self.pool.cost_a_buf) |b| b.ptr else 0;
        const cb_ptr = if (self.pool.cost_b_buf) |b| b.ptr else 0;
        const pred_ptr = self.pool.pred_buf.?.ptr;

        const w_rot_host = try gpa.alloc(f32, total);
        defer gpa.free(w_rot_host);
        try self.pool.downloadF32Sync(p.w_rot_dev, w_rot_host, false);

        const g_best = try cd.searchOptimalGScale(self.driver, self.pool.compute_stream, &self.pipes, self.lut_buf.ptr, ca_ptr, cb_ptr, pred_ptr, w_rot_host, p.k_pad, p.n_pad, p.batch, p.q_stride, p.opts, p.ldlq_active);
        scale_opt.applyGlobalScale(w_rot_host, p.svh, p.svh_f32, g_best);
        if (scale_opt.guardRotatedClipGroups(w_rot_host, p.svh, p.k_pad, p.n_pad, p.opts.codebook)) {
            for (p.svh_f32, p.svh) |*d, s| d.* = @floatCast(s);
        }
        try self.pool.uploadF32Async(p.svh_dev, p.svh_f32, self.pool.compute_stream, false);
        try self.pool.uploadF32Async(p.w_rot_dev, w_rot_host, self.pool.compute_stream, true);

        if (!p.ldlq_active) {
            const cb_id = cd.codebookId(p.opts.codebook);
            const pack_shift = cd.predPackShift(p.opts.width);
            var t0: usize = 0;
            while (t0 < total_tiles) {
                const cnt = @min(p.batch, total_tiles - t0);
                try cd.launchViterbi(&self.pipes, self.lut_buf.ptr, ca_ptr, cb_ptr, pred_ptr, self.pool.compute_stream, p.w_rot_dev.ptr, p.w_hat_dev.ptr, p.trellis_dev.ptr, .{
                    .n = @intCast(p.n_pad),
                    .strip_row = 0xFFFF_FFFF,
                    .hat_row = 0,
                    .tile_n_start = 0,
                    .batch_tiles = @intCast(cnt),
                    .halves = p.opts.width.halves,
                    .q_stride = @intCast(p.q_stride),
                    .trellis_base = @intCast(t0),
                    .write_deq = 1,
                    .codebook = cb_id,
                    .pred_pack_shift = pack_shift,
                }, p.opts.fast_sram);
                t0 += cnt;
            }
        } else {
            const t_dev = try self.pool.ensureDev(&self.pool.t_buf, total * @sizeOf(f32));
            try t_dev.copyFrom(0, p.w_rot_dev.ptr, total * @sizeOf(f32), self.pool.compute_stream.handle);
            var sb: usize = tiles_k / 8;
            while (sb > 0) {
                sb -= 1;
                try cd.launchLdlqSuperblock(&self.pipes, self.lut_buf.ptr, ca_ptr, cb_ptr, pred_ptr, self.pool.compute_stream, t_dev.ptr, p.u_dev_opt.?.ptr, p.w_rot_dev.ptr, p.w_hat_dev.ptr, p.trellis_dev.ptr, p.k_pad, p.n_pad, sb, p.batch, p.opts.width, p.opts.codebook, p.q_stride, p.opts.fast_sram);
            }
        }

        try cd.launchFwhtCols(&self.pipes, self.pool.compute_stream, p.w_hat_dev.ptr, p.w_hat_dev.ptr, p.suh_dev.ptr, p.k_pad, p.n_pad, 3);
        try cd.launchFwhtRows(&self.pipes, self.pool.compute_stream, p.w_hat_dev.ptr, p.w_hat_dev.ptr, p.svh_dev.ptr, p.k_pad, p.n_pad, 3);

        if (p.use_gpu_refit) {
            const hw_hat_dev = try self.pool.ensureDev(&self.pool.t_buf, total * @sizeOf(f32));
            const hw_dev = try self.pool.ensureDev(&self.pool.hw_buf, total * @sizeOf(f32));
            try self.pool.uploadF32Async(p.w_rot_dev, p.w_src, self.pool.compute_stream, false);
            if (self.cublas) |*cb| {
                try cb.setStream(self.pool.compute_stream);
                try cb.sgemmRowMajor(self.pool.h_f32_buf.?.ptr, p.w_hat_dev.ptr, hw_hat_dev.ptr, p.k_pad, p.n_pad, p.k_pad, 1.0, 0.0, false);
                try cb.sgemmRowMajor(self.pool.h_f32_buf.?.ptr, p.w_rot_dev.ptr, hw_dev.ptr, p.k_pad, p.n_pad, p.k_pad, 1.0, 0.0, false);
            } else {
                try cd.launchSgemmFallback(&self.pipes, self.pool.compute_stream, self.pool.h_f32_buf.?.ptr, p.w_hat_dev.ptr, hw_hat_dev.ptr, p.k_pad, p.n_pad);
                try cd.launchSgemmFallback(&self.pipes, self.pool.compute_stream, self.pool.h_f32_buf.?.ptr, p.w_rot_dev.ptr, hw_dev.ptr, p.k_pad, p.n_pad);
            }
            const hw_hat_host = try gpa.alloc(f32, total);
            defer gpa.free(hw_hat_host);
            const hw_host = try gpa.alloc(f32, total);
            defer gpa.free(hw_host);
            try self.pool.downloadF32Sync(p.w_hat_dev, p.w_hat_host, false);
            try self.pool.downloadF32Sync(hw_hat_dev, hw_hat_host, false);
            try self.pool.downloadF32Sync(hw_dev, hw_host, true);
            return blas_metrics.refitAndMetricsFromHw(gpa, p.w_src, p.w_hat_host, hw_hat_host, hw_host, p.svh, p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.opts.refit_svh);
        }

        try self.pool.downloadF32Sync(p.w_hat_dev, p.w_hat_host, false);
        if (p.h_pad_slice == null and total >= 65536) {
            return blas_metrics.refitAndMetricsDataFreeParallel(gpa, p.w_src, p.w_hat_host, p.svh, p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.opts.refit_svh);
        }
        if (p.opts.refit_svh) scales.refitSvh(p.w_src, p.w_hat_host, p.svh, p.k_pad, p.n_pad, p.h_pad_slice);
        return scales.computeErrorMetrics(p.w_src, p.w_hat_host, p.k_pad, p.n_pad, p.k_orig, p.n_orig, p.h_pad_slice);
    }
};
