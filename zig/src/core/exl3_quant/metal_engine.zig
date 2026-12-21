//! Metal GPU EXL3 quantizer engine: Metal 4 queues, 2D FWHT, exact/fast-SRAM Viterbi, NAX LDLQ, and suh/svh refit.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
pub const params = @import("params.zig");
pub const pack = @import("pack.zig");
pub const scales = @import("scales.zig");
pub const hessian = @import("hessian.zig");
pub const safetensors_writer = @import("safetensors_writer.zig");
pub const scale_opt = @import("scale_opt.zig");
pub const block_order = @import("block_order.zig");
pub const metal_prepared = @import("metal_prepared.zig");
pub const metal_batch = @import("metal_batch.zig");
pub const prepared = metal_prepared;
pub const batch_ops = metal_batch;
pub const PreparedHessian = metal_prepared.PreparedHessian;
const blas_metrics = @import("blas_metrics.zig");
const hessian_fast = @import("hessian_fast.zig");
const metal_pipelines = @import("metal_pipelines.zig");
const md = @import("metal_dispatch.zig");
const mg = @import("metal_gsearch.zig");
const mp = @import("metal_pass.zig");

pub fn waitCommandBuffer(cb: mtl.CommandBuffer) !void {
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("exl3_quant Metal command buffer failed: {s}", .{msg});
        return error.MetalExecutionFailed;
    }
}

pub fn finishCommandBuffer(cb: mtl.CommandBuffer) !void {
    cb.commit();
    try waitCommandBuffer(cb);
}

/// Stateful Metal EXL3 quantizer owning compiled pipelines, codebook LUT, Metal 4 queue, and reusable workspace.
pub const Quantizer = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    wide_gpu: bool,
    cost_a_buf: ?mtl.Buffer = null,
    cost_b_buf: ?mtl.Buffer = null,
    pred_buf: ?mtl.Buffer = null,
    sg_scratch_buf: ?mtl.Buffer = null,
    suh_buf: ?mtl.Buffer = null,
    svh_buf: ?mtl.Buffer = null,
    w_rot_buf: ?mtl.Buffer = null,
    w_hat_buf: ?mtl.Buffer = null,
    trellis_buf: ?mtl.Buffer = null,
    t_buf: ?mtl.Buffer = null,
    u_buf: ?mtl.Buffer = null,
    h_rot_buf: ?mtl.Buffer = null,
    h_rot_f32_buf: ?mtl.Buffer = null,
    ldl_work_buf: ?mtl.Buffer = null,
    h_f32_buf: ?mtl.Buffer = null,
    hw_buf: ?mtl.Buffer = null,
    row_weights_buf: ?mtl.Buffer = null,
    h_perm_buf: ?mtl.Buffer = null,
    refit_stats_buf: ?mtl.Buffer = null,
    ratios_buf: ?mtl.Buffer = null,
    perm_u32_buf: ?mtl.Buffer = null,
    g_scales_buf: ?mtl.Buffer = null,
    suh_rhs_buf: ?mtl.Buffer = null,
    gram_buf: ?mtl.Buffer = null,
    gsearch: mg.Workspace = .{},
    default_workspace_mib: u32,

    /// Initializes the Metal device, Metal 4 queue (with Metal 3 fallback), shader pipelines, and L1-tiled LUT buffer.
    pub fn init(_: std.mem.Allocator, workspace_mib: u32) !Quantizer {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = device.queue4() catch try device.queue();
        errdefer queue.deinit();

        var pipes = try metal_pipelines.Pipelines.init(device);
        errdefer pipes.deinit();
        const lut_buf = try metal_pipelines.buildFastLutBuffer(device);
        errdefer lut_buf.deinit();
        const wide_gpu = device.tensorUnits() or device.maxWorkingSet() >= (48 << 30);

        return .{
            .device = device,
            .queue = queue,
            .pipes = pipes,
            .lut_buf = lut_buf,
            .wide_gpu = wide_gpu,
            .default_workspace_mib = if (workspace_mib == 0) 512 else workspace_mib,
        };
    }

    /// Releases all Metal pipelines, workspace buffers, queue, and device handles.
    pub fn deinit(self: *Quantizer) void {
        const bufs = [_]?mtl.Buffer{
            self.cost_a_buf,      self.cost_b_buf,   self.pred_buf,        self.sg_scratch_buf,
            self.suh_buf,         self.svh_buf,      self.w_rot_buf,       self.w_hat_buf,
            self.trellis_buf,     self.t_buf,        self.u_buf,           self.h_rot_buf,
            self.h_rot_f32_buf,   self.ldl_work_buf, self.h_f32_buf,       self.hw_buf,
            self.row_weights_buf, self.h_perm_buf,   self.refit_stats_buf, self.ratios_buf,
            self.perm_u32_buf,    self.g_scales_buf, self.suh_rhs_buf,     self.gram_buf,
        };
        for (bufs) |opt| if (opt) |b| b.deinit();
        self.gsearch.deinit();
        self.lut_buf.deinit();
        self.pipes.deinit();
        self.queue.deinit();
        self.device.deinit();
        self.* = undefined;
    }

    pub fn ensureBuf(self: *Quantizer, slot: *?mtl.Buffer, bytes: usize, opts: usize) !mtl.Buffer {
        const alloc_bytes = @max(bytes, 256);
        if (slot.*) |b| if (b.length() >= alloc_bytes) return b;
        if (slot.*) |b| b.deinit();
        slot.* = null;
        const b = try self.device.buffer(alloc_bytes, opts);
        slot.* = b;
        return b;
    }

    pub fn ensureWorkspace(self: *Quantizer, batch_tiles: usize, cost_elem_bytes: usize, q_stride_bytes: usize, no_dram_cost: bool) !void {
        const pred_bytes = try std.math.mul(usize, try std.math.mul(usize, batch_tiles, 256), q_stride_bytes);
        if (!no_dram_cost) {
            const cost_bytes = try std.math.mul(usize, batch_tiles, params.num_states * cost_elem_bytes);
            _ = try self.ensureBuf(&self.cost_a_buf, cost_bytes, mtl.ResourceOptions.private);
            _ = try self.ensureBuf(&self.cost_b_buf, cost_bytes, mtl.ResourceOptions.private);
        }
        _ = try self.ensureBuf(&self.pred_buf, pred_bytes, mtl.ResourceOptions.private);
        const sg_bytes = try std.math.mul(usize, @max(batch_tiles, 64), 64 * @sizeOf(f32));
        _ = try self.ensureBuf(&self.sg_scratch_buf, sg_bytes, mtl.ResourceOptions.private);
    }

    pub fn chooseTileBatch(self: *const Quantizer, total_tiles: usize, cost_elem_bytes: usize, q_stride_bytes: usize, opts: params.Options) usize {
        if (opts.tile_batch > 0) return @max(@as(usize, 1), @min(total_tiles, @as(usize, opts.tile_batch)));
        const mib: usize = if (opts.workspace_mib > 0) opts.workspace_mib else self.default_workspace_mib;
        const no_dram_cost = opts.fast_sram or md.hasSramExact(opts.width.halves);
        const per_tile = (if (no_dram_cost) @as(usize, 0) else 2 * params.num_states * cost_elem_bytes) + 256 * q_stride_bytes;
        const max_batch = @max(@as(usize, 1), (@max(mib, 16) * 1024 * 1024) / per_tile);
        if (total_tiles <= max_batch) return total_tiles;
        const waves = (total_tiles + max_batch - 1) / max_batch;
        return (total_tiles + waves - 1) / waves;
    }

    /// Picks workspace tile capacity for pred_buf so fused multi-candidate g-search saturates wide GPUs within budget.
    pub fn chooseWorkspaceTiles(self: *const Quantizer, batch: usize, q_stride_bytes: usize, opts: params.Options, no_dram_cost: bool) usize {
        if (!no_dram_cost or opts.tile_batch > 0) return batch;
        const mib: usize = if (opts.workspace_mib > 0) opts.workspace_mib else self.default_workspace_mib;
        const half_budget = (@max(mib, 32) / 2) * 1024 * 1024;
        const cap = half_budget / @max(256 * q_stride_bytes, 1);
        const target: usize = if (self.wide_gpu) 512 else 256;
        return @max(batch, @min(target, cap));
    }

    fn encodeFwhtRows(self: *const Quantizer, enc: mtl.ComputeEncoder, src: mtl.Buffer, dst: mtl.Buffer, scale_buf: mtl.Buffer, k: usize, n: usize, mode: u32) void {
        md.encodeFwhtRows(&self.pipes, enc, src, dst, scale_buf, k, n, mode);
    }

    fn encodeFwhtCols(self: *const Quantizer, enc: mtl.ComputeEncoder, src: mtl.Buffer, dst: mtl.Buffer, scale_buf: mtl.Buffer, k: usize, n: usize, mode: u32) void {
        md.encodeFwhtCols(&self.pipes, enc, src, dst, scale_buf, k, n, mode);
    }

    fn dispatchViterbi(self: *const Quantizer, enc: mtl.ComputeEncoder, w_in: mtl.Buffer, w_hat: mtl.Buffer, trellis: mtl.Buffer, args: md.ViterbiArgs, fast_sram: bool) void {
        md.dispatchViterbi(&self.pipes, self.lut_buf, self.cost_a_buf, self.cost_b_buf, self.pred_buf.?, self.sg_scratch_buf, null, enc, w_in, w_hat, trellis, args, fast_sram, self.wide_gpu);
    }

    fn encodeViterbiStrip(self: *const Quantizer, enc: mtl.ComputeEncoder, w_in: mtl.Buffer, w_hat: mtl.Buffer, trellis: mtl.Buffer, n: usize, strip_row: u32, hat_row: u32, tile_row_base: usize, batch: usize, width: params.Width, codebook: params.Codebook, q_stride: usize, write_deq: bool, fast_sram: bool) void {
        md.encodeViterbiStrip(&self.pipes, self.lut_buf, self.cost_a_buf, self.cost_b_buf, self.pred_buf.?, self.sg_scratch_buf, null, enc, w_in, w_hat, trellis, n, strip_row, hat_row, tile_row_base, batch, width, codebook, q_stride, write_deq, fast_sram, self.wide_gpu);
    }

    /// Runs GPU 2D 128-point normalized FWHT on a host [k, n] fp32 buffer (rows then cols).
    pub fn fwht2d(self: *Quantizer, data: []f32, k: usize, n: usize, row_scale: ?[]const f32, col_scale: ?[]const f32, scale_mode: u32) !void {
        if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0 or data.len != k * n) return error.InvalidShape;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const buf = try self.device.buffer(data.len * @sizeOf(f32), mtl.ResourceOptions.shared);
        defer buf.deinit();
        @memcpy(buf.slice(f32, data.len), data);

        var r_buf: ?mtl.Buffer = null;
        defer if (r_buf) |b| b.deinit();
        if (row_scale) |rs| {
            const b = try self.device.buffer(rs.len * @sizeOf(f32), mtl.ResourceOptions.shared);
            @memcpy(b.slice(f32, rs.len), rs);
            r_buf = b;
        }
        var c_buf: ?mtl.Buffer = null;
        defer if (c_buf) |b| b.deinit();
        if (col_scale) |cs| {
            const b = try self.device.buffer(cs.len * @sizeOf(f32), mtl.ResourceOptions.shared);
            @memcpy(b.slice(f32, cs.len), cs);
            c_buf = b;
        }

        const cmd = self.queue.commandBuffer();
        const enc = cmd.compute(.serial);
        self.encodeFwhtRows(enc, buf, buf, r_buf orelse buf, k, n, if (row_scale != null) scale_mode else 0);
        self.encodeFwhtCols(enc, buf, buf, c_buf orelse buf, k, n, if (col_scale != null) scale_mode else 0);
        enc.end();
        try finishCommandBuffer(cmd);
        @memcpy(data, buf.slice(f32, data.len));
    }

    /// Quantizes one [16, n] strip of rotated weights on GPU using exact 65,536-state Viterbi.
    pub fn quantizeStripGpu(self: *Quantizer, w_strip: []const f32, n: usize, width: params.Width, codebook: params.Codebook, trellis_out: []i16, w_hat_out: ?[]f32) !void {
        try params.validateWidth(width, codebook);
        if (n == 0 or n % 16 != 0 or w_strip.len != 16 * n) return error.InvalidShape;
        const tiles_n = n / 16;
        if (trellis_out.len != tiles_n * width.tileWords()) return error.InvalidShape;
        if (w_hat_out) |wh| if (wh.len != 16 * n) return error.InvalidShape;

        const q_stride: usize = @as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(width)));
        const q_stride_bytes = q_stride >> @intCast(md.predPackShift(width));
        const cost_elem = md.costElemBytes(width);
        const batch = self.chooseTileBatch(tiles_n, cost_elem, q_stride_bytes, .{ .width = width, .codebook = codebook });
        try self.ensureWorkspace(batch, cost_elem, q_stride_bytes, md.hasSramExact(width.halves));

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const in_buf = try self.device.buffer(w_strip.len * @sizeOf(f32), mtl.ResourceOptions.shared);
        defer in_buf.deinit();
        @memcpy(in_buf.slice(f32, w_strip.len), w_strip);
        const hat_buf = try self.device.buffer(16 * n * @sizeOf(f32), mtl.ResourceOptions.shared);
        defer hat_buf.deinit();
        const trel_buf = try self.device.buffer(trellis_out.len * @sizeOf(i16), mtl.ResourceOptions.shared);
        defer trel_buf.deinit();

        const cmd = self.queue.commandBuffer();
        const enc = cmd.compute(.serial);
        self.encodeViterbiStrip(enc, in_buf, hat_buf, trel_buf, n, 0, 0, 0, batch, width, codebook, q_stride, w_hat_out != null, false);
        enc.end();
        try finishCommandBuffer(cmd);

        @memcpy(trellis_out, trel_buf.slice(i16, trellis_out.len));
        if (w_hat_out) |wh| @memcpy(wh, hat_buf.slice(f32, wh.len));
    }

    /// Quantizes one linear weight matrix [k_orig, n_orig] into an owned EXL3 QuantizedLayer.
    pub fn quantizeLayer(
        self: *Quantizer,
        gpa: std.mem.Allocator,
        w_kn: []const f32,
        k_orig: usize,
        n_orig: usize,
        h_kk: ?[]const f64,
        opts: params.Options,
    ) !params.QuantizedLayer {
        return self.quantizeLayerWithDeq(gpa, w_kn, k_orig, n_orig, h_kk, opts, null);
    }

    const HessianIn = union(enum) { f64: []const f64, f32: []const f32 };

    /// Quantizes one matrix and optionally copies the unrotated refitted [k_orig, n_orig] FP32 weight into `w_hat_out`.
    pub fn quantizeLayerWithDeq(
        self: *Quantizer,
        gpa: std.mem.Allocator,
        w_kn: []const f32,
        k_orig: usize,
        n_orig: usize,
        h_kk: ?[]const f64,
        opts: params.Options,
        w_hat_out: ?[]f32,
    ) !params.QuantizedLayer {
        return self.quantizeLayerCore(gpa, w_kn, k_orig, n_orig, if (h_kk) |h| .{ .f64 = h } else null, opts, w_hat_out);
    }

    /// Quantizes one matrix directly from an FP32 Hessian using GPU FWHT rotation (zero FP64 upcast).
    pub fn quantizeLayerWithDeqF32(
        self: *Quantizer,
        gpa: std.mem.Allocator,
        w_kn: []const f32,
        k_orig: usize,
        n_orig: usize,
        h_kk_f32: ?[]const f32,
        opts: params.Options,
        w_hat_out: ?[]f32,
    ) !params.QuantizedLayer {
        return self.quantizeLayerCore(gpa, w_kn, k_orig, n_orig, if (h_kk_f32) |h| .{ .f32 = h } else null, opts, w_hat_out);
    }

    fn quantizeLayerCore(
        self: *Quantizer,
        gpa: std.mem.Allocator,
        w_kn: []const f32,
        k_orig: usize,
        n_orig: usize,
        h_in: ?HessianIn,
        opts: params.Options,
        w_hat_out: ?[]f32,
    ) !params.QuantizedLayer {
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

        const h_diag_s: ?[]f64 = if (opts.suh_alpha > 0.0 and h_in != null)
            try scale_opt.extractDiagF64(gpa, if (h_in.? == .f64) h_in.?.f64 else null, if (h_in.? == .f32) h_in.?.f32 else null, k_orig)
        else
            null;
        defer if (h_diag_s) |hd| gpa.free(hd);
        const sc = try scale_opt.computeDoublyBalancedScalesWeighted(gpa, w_src, k_pad, n_pad, k_orig, n_orig, opts.codebook, opts.out_scales, h_diag_s, opts.suh_alpha, opts.out_sens, opts.svh_gamma, opts.seed);
        errdefer {
            gpa.free(sc.suh);
            gpa.free(sc.svh);
        }
        const suh_orig_refine: ?[]f16 = if (opts.refine_pass and opts.refit_svh) try gpa.dupe(f16, sc.suh) else null;
        defer if (suh_orig_refine) |s| gpa.free(s);

        const outer_pool = mtl.objc.Pool.push();
        defer outer_pool.pop();
        const suh_buf = try self.ensureBuf(&self.suh_buf, k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
        for (suh_buf.slice(f32, k_pad), sc.suh) |*d, s| d.* = @floatCast(s);
        const svh_buf = try self.ensureBuf(&self.svh_buf, n_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
        for (svh_buf.slice(f32, n_pad), sc.svh) |*d, s| d.* = @floatCast(s);
        const w_rot_buf = try self.ensureBuf(&self.w_rot_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);

        var h_pad_owned: ?[]f64 = null;
        defer if (h_pad_owned) |hp| gpa.free(hp);
        var h_pad_slice: ?[]const f64 = null;
        var h_f32_ready = false;
        var ldl = hessian.LdlResult{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = true };
        defer ldl.deinit(gpa);
        var u_buf_opt: ?mtl.Buffer = null;
        var rw_buf_opt: ?mtl.Buffer = null;
        var perm_owned: ?[]usize = null;
        defer if (perm_owned) |p| gpa.free(p);
        var row_diag_owned: ?[]f32 = null;
        defer if (row_diag_owned) |rd| gpa.free(rd);
        var ldlq_drift: f32 = 1.0;

        const rw_slice: ?[]f32 = if (opts.intra_tile_weights and h_in != null) blk: {
            const rwb = try self.ensureBuf(&self.row_weights_buf, k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
            rw_buf_opt = rwb;
            break :blk rwb.slice(f32, k_pad);
        } else null;

        const use_gpu_h_f32 = (h_in != null and h_in.? == .f32 and k_pad >= 512 and builtin.os.tag == .macos);
        if (use_gpu_h_f32) {
            const h_raw = h_in.?.f32;
            if (h_raw.len != try std.math.mul(usize, k_orig, k_orig)) return error.InvalidShape;
            const kk = k_pad * k_pad;
            const hf = try self.ensureBuf(&self.h_f32_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
            const h_dst = hf.slice(f32, kk);
            if (k_orig == k_pad) {
                blas_metrics.memcpyF32Parallel(h_dst, h_raw);
            } else {
                @memset(h_dst, 0.0);
                for (0..k_orig) |r| @memcpy(h_dst[r * k_pad ..][0..k_orig], h_raw[r * k_orig ..][0..k_orig]);
                var diag_sum: f64 = 0.0;
                for (0..k_orig) |i| diag_sum += h_raw[i * k_orig + i];
                const d_fill: f32 = @floatCast(if (diag_sum > 0.0) diag_sum / @as(f64, @floatFromInt(k_orig)) else 1.0);
                for (k_orig..k_pad) |i| h_dst[i * k_pad + i] = d_fill;
            }
            const h_rot_f32 = try self.ensureBuf(&self.h_rot_f32_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
            const ub = try self.ensureBuf(&self.u_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
            u_buf_opt = ub;

            // CB1: GPU FWHT(H) overlapped with CPU upload of W into w_rot_buf.
            const cmd_h = self.queue.commandBuffer();
            const enc_h = cmd_h.compute(.serial);
            self.encodeFwhtRows(enc_h, hf, h_rot_f32, suh_buf, k_pad, k_pad, 1);
            self.encodeFwhtCols(enc_h, h_rot_f32, h_rot_f32, suh_buf, k_pad, k_pad, 1);
            enc_h.end();
            cmd_h.commit();
            blas_metrics.memcpyF32Parallel(w_rot_buf.slice(f32, total), w_src);
            try waitCommandBuffer(cmd_h);
            h_f32_ready = true;

            // CB2: GPU FWHT(W) overlapped with CPU 16-row strip actorder + Cholesky + LDLQ drift.
            const cmd_w = self.queue.commandBuffer();
            const enc_w = cmd_w.compute(.serial);
            self.encodeFwhtRows(enc_w, w_rot_buf, w_rot_buf, svh_buf, k_pad, n_pad, 2);
            self.encodeFwhtCols(enc_w, w_rot_buf, w_rot_buf, suh_buf, k_pad, n_pad, 2);
            enc_w.end();
            cmd_w.commit();
            var cmd_w_done = false;
            errdefer if (!cmd_w_done) cmd_w.wait();

            var h_for_ldl = h_rot_f32.slice(f32, kk);
            if (opts.block_actorder and k_pad > params.tile_dim) {
                const p = try block_order.computeStripPerm(gpa, null, h_for_ldl, k_pad);
                if (block_order.isNonTrivialPerm(p)) {
                    perm_owned = p;
                    const hp = try self.ensureBuf(&self.h_perm_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
                    block_order.permuteSymmetricStrips(f32, h_for_ldl, hp.slice(f32, kk), p, k_pad);
                    h_for_ldl = hp.slice(f32, kk);
                } else gpa.free(p);
            }
            row_diag_owned = try gpa.alloc(f32, k_pad);
            block_order.extractRowDiagWeights(null, h_for_ldl, row_diag_owned.?, k_pad);
            const work_f32 = try self.ensureBuf(&self.ldl_work_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
            if (hessian_fast.trySolveBlockLdlF32DirectWithWeights(h_for_ldl, work_f32.slice(f32, kk), ub.slice(f32, kk), rw_slice, k_pad, opts.damp)) {
                ldl = .{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = false };
            } else {
                const h_rot_f64 = try self.ensureBuf(&self.h_rot_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
                const h_rot_s = h_rot_f64.slice(f64, kk);
                for (h_rot_s, h_for_ldl) |*d, v| d.* = v;
                const ldl_work_f64 = try self.ensureBuf(&self.ldl_work_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
                ldl = try hessian.solveBlockLdlWithWorkAndWeights(gpa, h_rot_s, ldl_work_f64.slice(f64, kk), k_pad, opts.damp, ub.slice(f32, kk), rw_slice);
            }
            if (!ldl.data_free) {
                ldlq_drift = hessian_fast.computeLdlqDriftFactor(ub.slice(f32, kk), k_pad, opts.width);
            }
            cmd_w_done = true;
            try waitCommandBuffer(cmd_w);
        } else {
            blas_metrics.memcpyF32Parallel(w_rot_buf.slice(f32, total), w_src);
            const cmd_w = self.queue.commandBuffer();
            const enc_w = cmd_w.compute(.serial);
            self.encodeFwhtRows(enc_w, w_rot_buf, w_rot_buf, svh_buf, k_pad, n_pad, 2);
            self.encodeFwhtCols(enc_w, w_rot_buf, w_rot_buf, suh_buf, k_pad, n_pad, 2);
            enc_w.end();
            cmd_w.commit();
            var cmd_w_done = false;
            errdefer if (!cmd_w_done) cmd_w.wait();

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
                const h_rot_buf = try self.ensureBuf(&self.h_rot_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
                const ub = try self.ensureBuf(&self.u_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
                u_buf_opt = ub;
                var h_rot_slice = h_rot_buf.slice(f64, kk);
                blas_metrics.rotateHessianParallel(h_pad_slice.?, sc.suh, k_pad, h_rot_slice);
                if (opts.block_actorder and k_pad > params.tile_dim) {
                    const p = try block_order.computeStripPerm(gpa, h_rot_slice, null, k_pad);
                    if (block_order.isNonTrivialPerm(p)) {
                        perm_owned = p;
                        const hp = try self.ensureBuf(&self.h_perm_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
                        block_order.permuteSymmetricStrips(f64, h_rot_slice, hp.slice(f64, kk), p, k_pad);
                        h_rot_slice = hp.slice(f64, kk);
                    } else gpa.free(p);
                }
                row_diag_owned = try gpa.alloc(f32, k_pad);
                block_order.extractRowDiagWeights(h_rot_slice, null, row_diag_owned.?, k_pad);
                const h_f32_work = try self.ensureBuf(&self.h_f32_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
                if (hessian_fast.trySolveBlockLdlF32FastWithWeights(h_rot_slice, h_f32_work.slice(f32, kk), ub.slice(f32, kk), rw_slice, k_pad, opts.damp)) {
                    ldl = .{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = false };
                } else {
                    const ldl_work_buf = try self.ensureBuf(&self.ldl_work_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
                    ldl = try hessian.solveBlockLdlWithWorkAndWeights(gpa, h_rot_slice, ldl_work_buf.slice(f64, kk), k_pad, opts.damp, ub.slice(f32, kk), rw_slice);
                }
                if (!ldl.data_free) {
                    ldlq_drift = hessian_fast.computeLdlqDriftFactor(ub.slice(f32, kk), k_pad, opts.width);
                }
            }
            cmd_w_done = true;
            try waitCommandBuffer(cmd_w);
        }

        const q_stride: usize = if (opts.fast_sram) 4096 else @as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(opts.width)));
        const raw_q_bytes = q_stride >> @intCast(md.predPackShift(opts.width));
        const q_stride_bytes: usize = if (opts.fast_sram and opts.width.halves >= 4 and opts.width.halves <= 10) @max(raw_q_bytes, 2048) else raw_q_bytes;
        const cost_elem = md.costElemBytes(opts.width);
        const tiles_k = k_pad / params.tile_dim;
        const tiles_n = n_pad / params.tile_dim;
        const total_tiles = tiles_k * tiles_n;
        const ldlq_active = !ldl.data_free;
        const batch = self.chooseTileBatch(if (ldlq_active) tiles_n else total_tiles, cost_elem, q_stride_bytes, opts);
        const no_dram_cost = opts.fast_sram or md.hasSramExact(opts.width.halves);
        const ws_tiles = self.chooseWorkspaceTiles(batch, q_stride_bytes, opts, no_dram_cost);
        try self.ensureWorkspace(ws_tiles, cost_elem, q_stride_bytes, no_dram_cost);

        const w_hat_buf = try self.ensureBuf(&self.w_hat_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
        const trellis_len = total_tiles * opts.width.tileWords();
        const trellis_buf = try self.ensureBuf(&self.trellis_buf, trellis_len * @sizeOf(i16), mtl.ResourceOptions.shared);
        const use_gpu_refit = (h_f32_ready or h_pad_slice != null) and k_pad > 256 and builtin.os.tag == .macos;
        if (use_gpu_refit and !h_f32_ready) {
            const h_f32_buf = try self.ensureBuf(&self.h_f32_buf, k_pad * k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
            blas_metrics.convertF64ToF32Parallel(h_pad_slice.?, h_f32_buf.slice(f32, k_pad * k_pad));
        }

        const pctx: mp.PassCtx = .{
            .w_src = w_src,
            .w_rot_buf = w_rot_buf,
            .w_hat_buf = w_hat_buf,
            .trellis_buf = trellis_buf,
            .suh_buf = suh_buf,
            .svh_buf = svh_buf,
            .u_buf_opt = u_buf_opt,
            .rw_buf_opt = if (ldlq_active) rw_buf_opt else null,
            .h_ref_f32_opt = if (use_gpu_refit) self.h_f32_buf else null,
            .perm = if (ldlq_active) perm_owned else null,
            .row_diag = row_diag_owned,
            .suh = sc.suh,
            .svh = sc.svh,
            .k_pad = k_pad,
            .n_pad = n_pad,
            .k_orig = k_orig,
            .n_orig = n_orig,
            .q_stride = q_stride,
            .batch = batch,
            .ldlq_active = ldlq_active,
            .ldlq_drift = ldlq_drift,
            .use_gpu_refit = use_gpu_refit,
            .allow_suh_refit = true,
            .need_w_hat = w_hat_out != null,
            .h_pad_slice = h_pad_slice,
            .opts = opts,
        };
        const trellis = try gpa.alloc(i16, trellis_len);
        errdefer gpa.free(trellis);
        var metrics = try mp.runQuantPass(self, gpa, pctx, trellis);

        // Optional monotonic 2nd pass: re-rotate W with original suh (matching U) + refitted svh, keep lower proxy_err.
        if (opts.refine_pass and opts.refit_svh and metrics.proxy_err > 1.0e-12) {
            const suh_best = try gpa.dupe(f16, sc.suh);
            defer gpa.free(suh_best);
            const svh_best = try gpa.dupe(f16, sc.svh);
            defer gpa.free(svh_best);
            const trel_cand = try gpa.alloc(i16, trellis_len);
            defer gpa.free(trel_cand);
            var hat_best: ?[]f32 = null;
            defer if (hat_best) |hb| gpa.free(hb);
            if (w_hat_out != null) hat_best = try gpa.dupe(f32, w_hat_buf.slice(f32, total));

            @memcpy(sc.suh, suh_orig_refine.?);
            for (suh_buf.slice(f32, k_pad), sc.suh) |*d, s| d.* = @floatCast(s);
            for (svh_buf.slice(f32, n_pad), sc.svh) |*d, s| d.* = @floatCast(s);
            blas_metrics.memcpyF32Parallel(w_rot_buf.slice(f32, total), w_src);
            const rcmd = self.queue.commandBuffer();
            const renc = rcmd.compute(.serial);
            self.encodeFwhtRows(renc, w_rot_buf, w_rot_buf, svh_buf, k_pad, n_pad, 2);
            self.encodeFwhtCols(renc, w_rot_buf, w_rot_buf, suh_buf, k_pad, n_pad, 2);
            renc.end();
            try finishCommandBuffer(rcmd);

            const m2 = try mp.runQuantPass(self, gpa, pctx, trel_cand);
            if (std.math.isFinite(m2.proxy_err) and m2.proxy_err < metrics.proxy_err) {
                metrics = m2;
                @memcpy(trellis, trel_cand);
            } else {
                @memcpy(sc.suh, suh_best);
                @memcpy(sc.svh, svh_best);
                if (hat_best) |hb| blas_metrics.memcpyF32Parallel(w_hat_buf.slice(f32, total), hb);
            }
        }

        const w_hat_slice = w_hat_buf.slice(f32, total);
        if (w_hat_out) |dst| {
            if (n_orig == n_pad) {
                blas_metrics.memcpyF32Parallel(dst, w_hat_slice[0 .. k_orig * n_orig]);
            } else {
                for (0..k_orig) |r| @memcpy(dst[r * n_orig ..][0..n_orig], w_hat_slice[r * n_pad ..][0..n_orig]);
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
};
