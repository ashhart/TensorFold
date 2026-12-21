//! Native CUDA EXL3 quantizer engine: 2D FWHT, full-SRAM exact (1..8 bpw) + Beam Viterbi, and block-LDL^T LDLQ.
const std = @import("std");
const cuda = @import("cuda");
pub const params = @import("params.zig");
pub const pack = @import("pack.zig");
pub const scales = @import("scales.zig");
pub const hessian = @import("hessian.zig");
pub const safetensors_writer = @import("safetensors_writer.zig");
pub const scale_opt = @import("scale_opt.zig");
pub const block_order = @import("block_order.zig");
pub const prepared = @import("cuda_prepared.zig");
pub const batch_ops = @import("cuda_batch.zig");
pub const PreparedHessian = prepared.PreparedHessian;
const blas_metrics = @import("blas_metrics.zig");
const hessian_fast = @import("hessian_fast.zig");
const cuda_pipelines = @import("cuda_pipelines.zig");
const cd = @import("cuda_dispatch.zig");
const cg = @import("cuda_gsearch.zig");
const cp = @import("cuda_pass.zig");

const DevPtr = cuda.abi.DevicePtr;

/// Stateful CUDA EXL3 quantizer owning driver, primary context, stream, compiled fatbins, and reusable workspace.
pub const Quantizer = struct {
    gpa: std.mem.Allocator,
    driver: *cuda.Driver,
    ctx: cuda.Context,
    stream: cuda.Stream,
    pipes: cuda_pipelines.Pipelines,
    lut_buf: cuda.DeviceBuffer,
    lut_codebook: ?params.Codebook = null,
    default_workspace_mib: u32,

    pred_buf: ?cuda.DeviceBuffer = null,
    w_rot_buf: ?cuda.DeviceBuffer = null,
    w_hat_buf: ?cuda.DeviceBuffer = null,
    t_buf: ?cuda.DeviceBuffer = null,
    hw_buf: ?cuda.DeviceBuffer = null,
    trellis_buf: ?cuda.DeviceBuffer = null,
    suh_buf: ?cuda.DeviceBuffer = null,
    svh_buf: ?cuda.DeviceBuffer = null,
    u_buf: ?cuda.DeviceBuffer = null,
    h_f32_buf: ?cuda.DeviceBuffer = null,
    h_rot_f32_buf: ?cuda.DeviceBuffer = null,
    rw_buf: ?cuda.DeviceBuffer = null,
    gsearch: cg.Workspace = .{},

    w_rot_host: []f32 = &.{},
    w_hat_host: []f32 = &.{},
    tmp_host: []f32 = &.{},
    hw_host: []f32 = &.{},
    h_rot_host: []f32 = &.{},
    h_perm_host: []f32 = &.{},
    ldl_work_f32: []f32 = &.{},
    u_host: []f32 = &.{},
    h_rot_f64: []f64 = &.{},
    h_perm_f64: []f64 = &.{},
    ldl_work_f64: []f64 = &.{},

    /// Opens the CUDA driver, retains the active/device-0 primary context, and loads EXL3 quantizer fatbins.
    pub fn init(gpa: std.mem.Allocator, workspace_mib: u32) !Quantizer {
        const driver = try gpa.create(cuda.Driver);
        errdefer gpa.destroy(driver);
        driver.* = try cuda.Driver.open();
        errdefer driver.close();
        var ctx = try cuda.Context.shared(driver);
        errdefer ctx.deinit();
        var stream = try cuda.Stream.init(driver, true);
        errdefer stream.deinit();
        var pipes = try cuda_pipelines.Pipelines.init(driver);
        errdefer pipes.deinit();
        var lut_buf = try cuda.DeviceBuffer.alloc(driver, 65536 * @sizeOf(f32));
        errdefer lut_buf.free();
        return .{
            .gpa = gpa,
            .driver = driver,
            .ctx = ctx,
            .stream = stream,
            .pipes = pipes,
            .lut_buf = lut_buf,
            .default_workspace_mib = if (workspace_mib == 0) 512 else workspace_mib,
        };
    }

    pub fn deinit(self: *Quantizer) void {
        self.ctx.makeCurrent() catch {};
        self.stream.synchronize() catch {};
        self.gsearch.deinit(self.gpa);
        if (self.pred_buf) |*b| b.free();
        if (self.w_rot_buf) |*b| b.free();
        if (self.w_hat_buf) |*b| b.free();
        if (self.t_buf) |*b| b.free();
        if (self.hw_buf) |*b| b.free();
        if (self.trellis_buf) |*b| b.free();
        if (self.suh_buf) |*b| b.free();
        if (self.svh_buf) |*b| b.free();
        if (self.u_buf) |*b| b.free();
        if (self.h_f32_buf) |*b| b.free();
        if (self.h_rot_f32_buf) |*b| b.free();
        if (self.rw_buf) |*b| b.free();
        self.lut_buf.free();
        self.pipes.deinit();
        self.stream.deinit();
        self.ctx.deinit();
        self.driver.close();
        self.gpa.destroy(self.driver);
        if (self.w_rot_host.len > 0) self.gpa.free(self.w_rot_host);
        if (self.w_hat_host.len > 0) self.gpa.free(self.w_hat_host);
        if (self.tmp_host.len > 0) self.gpa.free(self.tmp_host);
        if (self.hw_host.len > 0) self.gpa.free(self.hw_host);
        if (self.h_rot_host.len > 0) self.gpa.free(self.h_rot_host);
        if (self.h_perm_host.len > 0) self.gpa.free(self.h_perm_host);
        if (self.ldl_work_f32.len > 0) self.gpa.free(self.ldl_work_f32);
        if (self.u_host.len > 0) self.gpa.free(self.u_host);
        if (self.h_rot_f64.len > 0) self.gpa.free(self.h_rot_f64);
        if (self.h_perm_f64.len > 0) self.gpa.free(self.h_perm_f64);
        if (self.ldl_work_f64.len > 0) self.gpa.free(self.ldl_work_f64);
        self.* = undefined;
    }

    pub fn ensureDev(self: *Quantizer, slot: *?cuda.DeviceBuffer, bytes: usize) !cuda.DeviceBuffer {
        const want = @max(bytes, 16);
        if (slot.*) |b| if (b.len >= want) return b;
        if (slot.*) |*b| b.free();
        slot.* = null;
        const b = try cuda.DeviceBuffer.alloc(self.driver, want);
        slot.* = b;
        return b;
    }

    pub fn ensureHostF32(self: *Quantizer, slot: *[]f32, len: usize) ![]f32 {
        if (slot.*.len >= len) return slot.*;
        if (slot.*.len > 0) self.gpa.free(slot.*);
        slot.* = &.{};
        slot.* = try self.gpa.alloc(f32, len);
        return slot.*;
    }

    pub fn ensureHostF64(self: *Quantizer, slot: *[]f64, len: usize) ![]f64 {
        if (slot.*.len >= len) return slot.*;
        if (slot.*.len > 0) self.gpa.free(slot.*);
        slot.* = &.{};
        slot.* = try self.gpa.alloc(f64, len);
        return slot.*;
    }

    pub fn uploadSliceAsync(self: *const Quantizer, dst: DevPtr, src: anytype) !void {
        try self.uploadSliceOnStream(dst, src, self.stream);
    }

    pub fn uploadSliceOnStream(self: *const Quantizer, dst: DevPtr, src: anytype, stream: cuda.Stream) !void {
        const bytes = std.mem.sliceAsBytes(src);
        if (bytes.len == 0) return;
        const view: cuda.DeviceBuffer = .{ .d = self.driver, .ptr = dst, .len = bytes.len, .borrowed = true };
        try view.uploadAsync(0, bytes, stream.handle);
    }

    pub fn downloadSliceAsync(self: *const Quantizer, dst: anytype, src: DevPtr) !void {
        try self.downloadSliceOnStream(dst, src, self.stream);
    }

    pub fn downloadSliceOnStream(self: *const Quantizer, dst: anytype, src: DevPtr, stream: cuda.Stream) !void {
        const bytes = std.mem.sliceAsBytes(dst);
        if (bytes.len == 0) return;
        const view: cuda.DeviceBuffer = .{ .d = self.driver, .ptr = src, .len = bytes.len, .borrowed = true };
        try view.downloadAsync(0, bytes, stream.handle);
    }

    pub fn copyDtoDAsync(self: *const Quantizer, dst: DevPtr, src: DevPtr, nbytes: usize) !void {
        if (nbytes == 0) return;
        try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(dst, src, nbytes, self.stream.handle), "cuMemcpyDtoDAsync");
    }

    pub fn ensureLut(self: *Quantizer, cb: params.Codebook) !void {
        if (self.lut_codebook == cb) return;
        try cd.launchBuildLut(&self.pipes, self.stream, self.lut_buf.ptr, cb);
        self.lut_codebook = cb;
    }

    pub fn chooseTileBatch(self: *const Quantizer, max_tiles: usize, pred_step_bytes: usize, opts: params.Options) usize {
        if (opts.tile_batch > 0) return @min(max_tiles, opts.tile_batch);
        const mib: usize = if (opts.workspace_mib > 0) opts.workspace_mib else self.default_workspace_mib;
        const budget = @max(mib, 64) * 1024 * 1024;
        const per_tile = @max(@as(usize, 1), 256 * pred_step_bytes);
        return @min(max_tiles, @max(@as(usize, 1), budget / per_tile));
    }

    pub fn ensurePredWorkspace(self: *Quantizer, batch_tiles: usize, pred_step_bytes: usize) !void {
        _ = try self.ensureDev(&self.pred_buf, batch_tiles * 256 * pred_step_bytes);
    }

    /// Runs GPU 2D 128-point normalized FWHT on a host `[k, n]` FP32 buffer (rows then cols).
    pub fn fwht2d(self: *Quantizer, data: []f32, k: usize, n: usize, row_scale: ?[]const f32, col_scale: ?[]const f32, scale_mode: u32) !void {
        if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0 or data.len != k * n) return error.InvalidShape;
        try self.ctx.makeCurrent();
        const buf = try self.ensureDev(&self.w_rot_buf, data.len * @sizeOf(f32));
        try self.uploadSliceAsync(buf.ptr, data);
        var r_ptr = buf.ptr;
        if (row_scale) |rs| {
            const rb = try self.ensureDev(&self.svh_buf, rs.len * @sizeOf(f32));
            try self.uploadSliceAsync(rb.ptr, rs);
            r_ptr = rb.ptr;
        }
        var c_ptr = buf.ptr;
        if (col_scale) |cs| {
            const cb = try self.ensureDev(&self.suh_buf, cs.len * @sizeOf(f32));
            try self.uploadSliceAsync(cb.ptr, cs);
            c_ptr = cb.ptr;
        }
        try cd.launchFwhtRows(&self.pipes, self.stream, buf.ptr, buf.ptr, r_ptr, k, n, if (row_scale != null) scale_mode else 0);
        try cd.launchFwhtCols(&self.pipes, self.stream, buf.ptr, buf.ptr, c_ptr, k, n, if (col_scale != null) scale_mode else 0);
        try self.downloadSliceAsync(data, buf.ptr);
        try self.stream.synchronize();
    }

    /// Quantizes `[k_orig, n_orig]` FP32 weights on CUDA (optional FP64 Hessian).
    pub fn quantizeLayer(
        self: *Quantizer,
        gpa: std.mem.Allocator,
        w_kn: []const f32,
        k_orig: usize,
        n_orig: usize,
        h_opt: ?[]const f64,
        opts: params.Options,
    ) !params.QuantizedLayer {
        return self.quantizeLayerWithDeq(gpa, w_kn, k_orig, n_orig, h_opt, opts, null);
    }

    /// Quantizes `[k_orig, n_orig]` FP32 weights on CUDA and optionally exports dequantized `w_hat_out`.
    pub fn quantizeLayerWithDeq(
        self: *Quantizer,
        gpa: std.mem.Allocator,
        w_kn: []const f32,
        k_orig: usize,
        n_orig: usize,
        h_opt: ?[]const f64,
        opts: params.Options,
        w_hat_out: ?[]f32,
    ) !params.QuantizedLayer {
        return self.quantizeImpl(gpa, w_kn, k_orig, n_orig, if (h_opt) |h| .{ .f64 = h } else null, opts, w_hat_out);
    }

    /// Quantizes `[k_orig, n_orig]` FP32 weights on CUDA with an FP32 Hessian rotated directly on GPU.
    pub fn quantizeLayerWithDeqF32(
        self: *Quantizer,
        gpa: std.mem.Allocator,
        w_kn: []const f32,
        k_orig: usize,
        n_orig: usize,
        h_f32_opt: ?[]const f32,
        opts: params.Options,
        w_hat_out: ?[]f32,
    ) !params.QuantizedLayer {
        return self.quantizeImpl(gpa, w_kn, k_orig, n_orig, if (h_f32_opt) |h| .{ .f32 = h } else null, opts, w_hat_out);
    }

    const HessianInput = union(enum) { f64: []const f64, f32: []const f32 };

    fn quantizeImpl(
        self: *Quantizer,
        gpa: std.mem.Allocator,
        w_kn: []const f32,
        k_orig: usize,
        n_orig: usize,
        h_in: ?HessianInput,
        opts: params.Options,
        w_hat_out: ?[]f32,
    ) !params.QuantizedLayer {
        try params.validateOptions(opts);
        try self.ctx.makeCurrent();
        if (w_hat_out) |dst| {
            if (dst.len != try std.math.mul(usize, k_orig, n_orig)) return error.InvalidShape;
        }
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

        const h_diag_s: ?[]f64 = if (opts.suh_alpha > 0.0 and h_in != null)
            try scale_opt.extractDiagF64(gpa, if (h_in.? == .f64) h_in.?.f64 else null, if (h_in.? == .f32) h_in.?.f32 else null, k_orig)
        else
            null;
        defer if (h_diag_s) |hd| gpa.free(hd);
        const sc = try scale_opt.computeDoublyBalancedScalesWeighted(gpa, w_src, k_pad, n_pad, k_orig, n_orig, opts.codebook, opts.out_scales, h_diag_s, opts.suh_alpha, opts.out_sens, opts.svh_gamma, opts.seed);
        const suh = sc.suh;
        const svh = sc.svh;
        errdefer gpa.free(suh);
        errdefer gpa.free(svh);
        const suh_orig_refine: ?[]f16 = if (opts.refine_pass and opts.refit_svh) try gpa.dupe(f16, suh) else null;
        defer if (suh_orig_refine) |s| gpa.free(s);

        const suh_f32 = try gpa.alloc(f32, k_pad);
        defer gpa.free(suh_f32);
        const svh_f32 = try gpa.alloc(f32, n_pad);
        defer gpa.free(svh_f32);
        for (suh_f32, suh) |*d, s| d.* = @floatCast(s);
        for (svh_f32, svh) |*d, s| d.* = @floatCast(s);

        try self.ensureLut(opts.codebook);
        const suh_dev = (try self.ensureDev(&self.suh_buf, k_pad * @sizeOf(f32))).ptr;
        const svh_dev = (try self.ensureDev(&self.svh_buf, n_pad * @sizeOf(f32))).ptr;
        const w_rot_dev = (try self.ensureDev(&self.w_rot_buf, total * @sizeOf(f32))).ptr;
        const w_hat_dev = (try self.ensureDev(&self.w_hat_buf, total * @sizeOf(f32))).ptr;
        try self.uploadSliceAsync(suh_dev, suh_f32);
        try self.uploadSliceAsync(svh_dev, svh_f32);
        try self.uploadSliceAsync(w_rot_dev, w_src);

        // Rotate W -> W_rot = H_128 D_u^{-1} W D_v^{-1} H_128 on CUDA.
        try cd.launchFwhtRows(&self.pipes, self.stream, w_rot_dev, w_rot_dev, svh_dev, k_pad, n_pad, 2);
        try cd.launchFwhtCols(&self.pipes, self.stream, w_rot_dev, w_rot_dev, suh_dev, k_pad, n_pad, 2);

        const kk = k_pad * k_pad;
        var h_pad_owned: ?[]f64 = null;
        defer if (h_pad_owned) |hp| gpa.free(hp);
        var h_pad_slice: ?[]const f64 = null;
        var h_f32_ready = false;
        var u_dev_opt: ?DevPtr = null;
        var rw_dev_opt: ?DevPtr = null;
        var perm_owned: ?[]usize = null;
        defer if (perm_owned) |p| gpa.free(p);
        var row_diag_owned: ?[]f32 = null;
        defer if (row_diag_owned) |rd| gpa.free(rd);
        var ldl = hessian.LdlResult{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = true };
        defer ldl.deinit(gpa);

        const w_rot_host = (try self.ensureHostF32(&self.w_rot_host, total))[0..total];
        try self.downloadSliceAsync(w_rot_host, w_rot_dev);

        if (h_in) |hin| {
            const h_f32_dev = (try self.ensureDev(&self.h_f32_buf, kk * @sizeOf(f32))).ptr;
            const h_rot_dev = (try self.ensureDev(&self.h_rot_f32_buf, kk * @sizeOf(f32))).ptr;
            const u_dev = (try self.ensureDev(&self.u_buf, kk * @sizeOf(f32))).ptr;
            const u_host = (try self.ensureHostF32(&self.u_host, kk))[0..kk];
            const rd_buf = try gpa.alloc(f32, k_pad);
            row_diag_owned = rd_buf;
            var rw_host_opt: ?[]f32 = null;
            defer if (rw_host_opt) |r| gpa.free(r);
            if (opts.intra_tile_weights) rw_host_opt = try gpa.alloc(f32, k_pad);

            if (hin == .f32 and k_pad >= 512) {
                const h_raw = hin.f32;
                if (h_raw.len != try std.math.mul(usize, k_orig, k_orig)) return error.InvalidShape;
                if (k_orig == k_pad) {
                    try self.uploadSliceAsync(h_f32_dev, h_raw);
                } else {
                    const h_tmp = (try self.ensureHostF32(&self.h_rot_host, kk))[0..kk];
                    @memset(h_tmp, 0.0);
                    for (0..k_orig) |r| @memcpy(h_tmp[r * k_pad ..][0..k_orig], h_raw[r * k_orig ..][0..k_orig]);
                    var dsum: f64 = 0.0;
                    for (0..k_orig) |i| dsum += h_raw[i * k_orig + i];
                    const dfill: f32 = @floatCast(if (dsum > 0.0) dsum / @as(f64, @floatFromInt(k_orig)) else 1.0);
                    for (k_orig..k_pad) |i| h_tmp[i * k_pad + i] = dfill;
                    try self.uploadSliceAsync(h_f32_dev, h_tmp);
                }
                h_f32_ready = true;
                try cd.launchFwhtRows(&self.pipes, self.stream, h_f32_dev, h_rot_dev, suh_dev, k_pad, k_pad, 1);
                try cd.launchFwhtCols(&self.pipes, self.stream, h_rot_dev, h_rot_dev, suh_dev, k_pad, k_pad, 1);
                const h_rot_host = (try self.ensureHostF32(&self.h_rot_host, kk))[0..kk];
                try self.downloadSliceAsync(h_rot_host, h_rot_dev);
                try self.stream.synchronize();

                var h_for_ldl: []const f32 = h_rot_host;
                if (opts.block_actorder and k_pad > params.tile_dim) {
                    const p = try block_order.computeStripPerm(gpa, null, h_rot_host, k_pad);
                    if (block_order.isNonTrivialPerm(p)) {
                        perm_owned = p;
                        const hp = (try self.ensureHostF32(&self.h_perm_host, kk))[0..kk];
                        block_order.permuteSymmetricStrips(f32, h_rot_host, hp, p, k_pad);
                        h_for_ldl = hp;
                    } else gpa.free(p);
                }
                block_order.extractRowDiagWeights(null, h_for_ldl, rd_buf, k_pad);
                const wf32 = (try self.ensureHostF32(&self.ldl_work_f32, kk))[0..kk];
                if (hessian_fast.trySolveBlockLdlF32DirectWithWeights(h_for_ldl, wf32, u_host, rw_host_opt, k_pad, opts.damp)) {
                    ldl = .{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = false };
                } else {
                    const h64_s = (try self.ensureHostF64(&self.h_rot_f64, kk))[0..kk];
                    for (h64_s, h_for_ldl) |*d, v| d.* = v;
                    const w64_s = (try self.ensureHostF64(&self.ldl_work_f64, kk))[0..kk];
                    ldl = try hessian.solveBlockLdlWithWorkAndWeights(gpa, h64_s, w64_s, k_pad, opts.damp, u_host, rw_host_opt);
                }
            } else {
                try self.stream.synchronize();
                var h_f64_tmp: ?[]f64 = null;
                defer if (h_f64_tmp) |b| gpa.free(b);
                const h_src64: []const f64 = switch (hin) {
                    .f64 => |s| s,
                    .f32 => |s| blk: {
                        const tmp = try gpa.alloc(f64, s.len);
                        if (k_orig == k_pad) {
                            h_pad_owned = tmp;
                        } else {
                            h_f64_tmp = tmp;
                        }
                        for (tmp, s) |*d, v| d.* = v;
                        break :blk tmp;
                    },
                };
                if (k_orig == k_pad) {
                    if (h_src64.len != kk) return error.InvalidShape;
                    h_pad_slice = h_src64;
                } else {
                    const ph = try hessian.padHessian(gpa, h_src64, k_orig);
                    h_pad_owned = ph.data;
                    h_pad_slice = ph.data;
                }
                const h_rot_s = (try self.ensureHostF64(&self.h_rot_f64, kk))[0..kk];
                blas_metrics.rotateHessianParallel(h_pad_slice.?, suh, k_pad, h_rot_s);
                var h_for_ldl64: []const f64 = h_rot_s;
                if (opts.block_actorder and k_pad > params.tile_dim) {
                    const p = try block_order.computeStripPerm(gpa, h_rot_s, null, k_pad);
                    if (block_order.isNonTrivialPerm(p)) {
                        perm_owned = p;
                        const hp64 = (try self.ensureHostF64(&self.h_perm_f64, kk))[0..kk];
                        block_order.permuteSymmetricStrips(f64, h_rot_s, hp64, p, k_pad);
                        h_for_ldl64 = hp64;
                    } else gpa.free(p);
                }
                block_order.extractRowDiagWeights(h_for_ldl64, null, rd_buf, k_pad);
                const wf32 = (try self.ensureHostF32(&self.ldl_work_f32, kk))[0..kk];
                if (hessian_fast.trySolveBlockLdlF32FastWithWeights(h_for_ldl64, wf32, u_host, rw_host_opt, k_pad, opts.damp)) {
                    ldl = .{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = false };
                } else {
                    const w64_s = (try self.ensureHostF64(&self.ldl_work_f64, kk))[0..kk];
                    ldl = try hessian.solveBlockLdlWithWorkAndWeights(gpa, h_for_ldl64, w64_s, k_pad, opts.damp, u_host, rw_host_opt);
                }
                if (k_pad > 256) {
                    const hf32_tmp = (try self.ensureHostF32(&self.h_rot_host, kk))[0..kk];
                    blas_metrics.convertF64ToF32Parallel(h_pad_slice.?, hf32_tmp);
                    try self.uploadSliceAsync(h_f32_dev, hf32_tmp);
                    h_f32_ready = true;
                }
            }
            if (!ldl.data_free) {
                try self.uploadSliceAsync(u_dev, u_host);
                u_dev_opt = u_dev;
                if (rw_host_opt) |rwh| {
                    const rwd = (try self.ensureDev(&self.rw_buf, k_pad * @sizeOf(f32))).ptr;
                    try self.uploadSliceAsync(rwd, rwh);
                    rw_dev_opt = rwd;
                }
            }
        } else {
            try self.stream.synchronize();
        }

        const pred_step_bytes = cd.predBytesPerStep(opts.width, opts.fast_sram);
        const tiles_k = k_pad / params.tile_dim;
        const tiles_n = n_pad / params.tile_dim;
        const total_tiles = tiles_k * tiles_n;
        const ldlq_active = !ldl.data_free;
        const batch_tiles = self.chooseTileBatch(if (ldlq_active) tiles_n else total_tiles, pred_step_bytes, opts);
        try self.ensurePredWorkspace(batch_tiles, pred_step_bytes);

        const trellis_len = total_tiles * opts.width.tileWords();
        const trellis_dev = (try self.ensureDev(&self.trellis_buf, trellis_len * @sizeOf(i16))).ptr;
        const w_hat_host = (try self.ensureHostF32(&self.w_hat_host, total))[0..total];
        const use_gpu_refit = h_f32_ready and k_pad > 256;

        const pctx: cp.PassCtx = .{
            .w_src = w_src,
            .w_rot_host = w_rot_host,
            .w_hat_host = w_hat_host,
            .w_rot_dev = w_rot_dev,
            .w_hat_dev = w_hat_dev,
            .trellis_dev = trellis_dev,
            .suh_dev = suh_dev,
            .svh_dev = svh_dev,
            .u_dev_opt = u_dev_opt,
            .rw_dev_opt = rw_dev_opt,
            .h_ref_dev_opt = if (use_gpu_refit) self.h_f32_buf.?.ptr else null,
            .perm = if (ldlq_active) perm_owned else null,
            .row_diag = row_diag_owned,
            .suh = suh,
            .svh = svh,
            .svh_f32 = svh_f32,
            .k_pad = k_pad,
            .n_pad = n_pad,
            .k_orig = k_orig,
            .n_orig = n_orig,
            .batch = batch_tiles,
            .ldlq_active = ldlq_active,
            .use_gpu_refit = use_gpu_refit,
            .allow_suh_refit = true,
            .h_pad_slice = h_pad_slice,
            .opts = opts,
        };
        const trellis = try gpa.alloc(i16, trellis_len);
        errdefer gpa.free(trellis);
        var metrics = try cp.runQuantPass(self, gpa, pctx, trellis);

        if (opts.refine_pass and opts.refit_svh and metrics.proxy_err > 1.0e-12) {
            const suh_best = try gpa.dupe(f16, suh);
            defer gpa.free(suh_best);
            const svh_best = try gpa.dupe(f16, svh);
            defer gpa.free(svh_best);
            const trel_cand = try gpa.alloc(i16, trellis_len);
            defer gpa.free(trel_cand);
            var hat_best: ?[]f32 = null;
            defer if (hat_best) |hb| gpa.free(hb);
            if (w_hat_out != null) hat_best = try gpa.dupe(f32, w_hat_host);
            @memcpy(suh, suh_orig_refine.?);
            for (suh_f32, suh) |*d, s| d.* = @floatCast(s);
            for (svh_f32, svh) |*d, s| d.* = @floatCast(s);
            try self.uploadSliceAsync(suh_dev, suh_f32);
            try self.uploadSliceAsync(svh_dev, svh_f32);
            try self.uploadSliceAsync(w_rot_dev, w_src);
            try cd.launchFwhtRows(&self.pipes, self.stream, w_rot_dev, w_rot_dev, svh_dev, k_pad, n_pad, 2);
            try cd.launchFwhtCols(&self.pipes, self.stream, w_rot_dev, w_rot_dev, suh_dev, k_pad, n_pad, 2);
            try self.downloadSliceAsync(w_rot_host, w_rot_dev);
            try self.stream.synchronize();
            const m2 = try cp.runQuantPass(self, gpa, pctx, trel_cand);
            if (std.math.isFinite(m2.proxy_err) and m2.proxy_err < metrics.proxy_err) {
                metrics = m2;
                @memcpy(trellis, trel_cand);
            } else {
                @memcpy(suh, suh_best);
                @memcpy(svh, svh_best);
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
            .suh = suh,
            .svh = svh,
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
                .data_free = ldl.data_free,
            },
        };
    }
};
