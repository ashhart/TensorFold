//! Metal GPU EXL3 quantizer engine: 2D FWHT, 65,536-state factored Viterbi, and block-LDL^T LDLQ.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
pub const params = @import("params.zig");
pub const pack = @import("pack.zig");
pub const scales = @import("scales.zig");
pub const hessian = @import("hessian.zig");
pub const safetensors_writer = @import("safetensors_writer.zig");
const blas_metrics = @import("blas_metrics.zig");
const hessian_fast = @import("hessian_fast.zig");
const metal_pipelines = @import("metal_pipelines.zig");

const FwhtArgs = extern struct { k: u32, n: u32, scale_mode: u32, pad: u32 = 0 };
const LdlqArgs = extern struct { k: u32, n: u32, block_k: u32, hat_row: u32, row_start: u32 = 0, pad: [3]u32 = .{ 0, 0, 0 } };
const ViterbiArgs = extern struct {
    n: u32,
    strip_row: u32,
    hat_row: u32,
    tile_n_start: u32,
    batch_tiles: u32,
    halves: u32,
    q_stride: u32,
    trellis_base: u32,
    write_deq: u32,
    codebook: u32,
    pred_pack_shift: u32,
    pad2: u32 = 0,
};

comptime {
    if (@sizeOf(FwhtArgs) != 16) @compileError("FwhtArgs ABI size mismatch");
    if (@sizeOf(ViterbiArgs) != 48) @compileError("ViterbiArgs ABI size mismatch");
    if (@sizeOf(LdlqArgs) != 32) @compileError("LdlqArgs ABI size mismatch");
}

fn codebookId(cb: params.Codebook) u32 {
    return switch (cb) {
        .inst3 => 0,
        .mcg => 1,
        .mul1 => 2,
    };
}

fn predPackShift(width: params.Width) u32 {
    const max_k = params.maxStepBits(width);
    if (max_k <= 2) return 2;
    if (max_k <= 4) return 1;
    return 0;
}

fn costElemBytes(width: params.Width) usize {
    return if (width.halves > 8) @sizeOf(f32) else @sizeOf(u16);
}

fn finishCommandBuffer(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("exl3_quant Metal command buffer failed: {s}", .{msg});
        return error.MetalExecutionFailed;
    }
}

/// Stateful Metal EXL3 quantizer owning compiled pipelines, codebook LUT, and reusable DP workspace.
pub const Quantizer = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer = null,
    cost_b_buf: ?mtl.Buffer = null,
    pred_buf: ?mtl.Buffer = null,
    suh_buf: ?mtl.Buffer = null,
    svh_buf: ?mtl.Buffer = null,
    w_rot_buf: ?mtl.Buffer = null,
    w_hat_buf: ?mtl.Buffer = null,
    trellis_buf: ?mtl.Buffer = null,
    t_buf: ?mtl.Buffer = null,
    u_buf: ?mtl.Buffer = null,
    h_rot_buf: ?mtl.Buffer = null,
    ldl_work_buf: ?mtl.Buffer = null,
    h_f32_buf: ?mtl.Buffer = null,
    hw_buf: ?mtl.Buffer = null,
    default_workspace_mib: u32,

    /// Initializes the Metal device, command queue, shader pipelines, and L1-tiled codebook LUT buffer.
    pub fn init(_: std.mem.Allocator, workspace_mib: u32) !Quantizer {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();

        var pipes = try metal_pipelines.Pipelines.init(device);
        errdefer pipes.deinit();
        const lut_buf = try metal_pipelines.buildFastLutBuffer(device);
        errdefer lut_buf.deinit();

        return .{
            .device = device,
            .queue = queue,
            .pipes = pipes,
            .lut_buf = lut_buf,
            .default_workspace_mib = if (workspace_mib == 0) 512 else workspace_mib,
        };
    }

    /// Releases all Metal pipelines, workspace buffers, queue, and device handles.
    pub fn deinit(self: *Quantizer) void {
        const bufs = [_]?mtl.Buffer{
            self.cost_a_buf, self.cost_b_buf,   self.pred_buf,    self.suh_buf, self.svh_buf,
            self.w_rot_buf,  self.w_hat_buf,    self.trellis_buf, self.t_buf,   self.u_buf,
            self.h_rot_buf,  self.ldl_work_buf, self.h_f32_buf,   self.hw_buf,
        };
        for (bufs) |opt| if (opt) |b| b.deinit();
        self.lut_buf.deinit();
        self.pipes.deinit();
        self.queue.deinit();
        self.device.deinit();
        self.* = undefined;
    }

    fn ensureBuf(self: *Quantizer, slot: *?mtl.Buffer, bytes: usize, opts: usize) !mtl.Buffer {
        if (slot.*) |b| if (b.length() >= bytes) return b;
        if (slot.*) |b| b.deinit();
        slot.* = null;
        const b = try self.device.buffer(bytes, opts);
        slot.* = b;
        return b;
    }

    fn ensureWorkspace(self: *Quantizer, batch_tiles: usize, cost_elem_bytes: usize, q_stride_bytes: usize, fast_sram: bool) !void {
        const pred_bytes = try std.math.mul(usize, try std.math.mul(usize, batch_tiles, 256), q_stride_bytes);
        if (!fast_sram) {
            const cost_bytes = try std.math.mul(usize, batch_tiles, params.num_states * cost_elem_bytes);
            _ = try self.ensureBuf(&self.cost_a_buf, cost_bytes, mtl.ResourceOptions.private);
            _ = try self.ensureBuf(&self.cost_b_buf, cost_bytes, mtl.ResourceOptions.private);
        }
        _ = try self.ensureBuf(&self.pred_buf, pred_bytes, mtl.ResourceOptions.private);
    }

    fn chooseTileBatch(self: *const Quantizer, total_tiles: usize, cost_elem_bytes: usize, q_stride_bytes: usize, opts: params.Options) usize {
        if (opts.tile_batch > 0) return @max(@as(usize, 1), @min(total_tiles, @as(usize, opts.tile_batch)));
        const mib: usize = if (opts.workspace_mib > 0) opts.workspace_mib else self.default_workspace_mib;
        const per_tile = (if (opts.fast_sram) @as(usize, 0) else 2 * params.num_states * cost_elem_bytes) + 256 * q_stride_bytes;
        const max_batch = @max(@as(usize, 1), (@max(mib, 16) * 1024 * 1024) / per_tile);
        if (total_tiles <= max_batch) return total_tiles;
        const waves = (total_tiles + max_batch - 1) / max_batch;
        return (total_tiles + waves - 1) / waves;
    }

    fn encodeFwhtRows(self: *const Quantizer, enc: mtl.ComputeEncoder, src: mtl.Buffer, dst: mtl.Buffer, scale_buf: mtl.Buffer, k: usize, n: usize, mode: u32) void {
        enc.setPipeline(self.pipes.fwht_rows);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setBuffer(scale_buf, 0, 2);
        enc.setValue(FwhtArgs{ .k = @intCast(k), .n = @intCast(n), .scale_mode = mode }, 3);
        enc.dispatchGroups(.{ .width = n / 128, .height = k }, .{ .width = 32 });
    }

    fn encodeFwhtCols(self: *const Quantizer, enc: mtl.ComputeEncoder, src: mtl.Buffer, dst: mtl.Buffer, scale_buf: mtl.Buffer, k: usize, n: usize, mode: u32) void {
        enc.setPipeline(self.pipes.fwht_cols);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setBuffer(scale_buf, 0, 2);
        enc.setValue(FwhtArgs{ .k = @intCast(k), .n = @intCast(n), .scale_mode = mode }, 3);
        enc.dispatchGroups(.{ .width = (n + 31) / 32, .height = k / 128 }, .{ .width = 256 });
    }

    fn dispatchViterbi(self: *const Quantizer, enc: mtl.ComputeEncoder, w_in: mtl.Buffer, w_hat: mtl.Buffer, trellis: mtl.Buffer, args: ViterbiArgs, fast_sram: bool) void {
        if (fast_sram) {
            var tg_w: usize = 256;
            const pipe = if (args.halves == 8) blk: {
                if (args.batch_tiles <= 64) {
                    tg_w = 1024;
                    break :blk self.pipes.viterbi_fast_k4_1024;
                } else if (args.batch_tiles <= 160) {
                    tg_w = 512;
                    break :blk self.pipes.viterbi_fast_k4_512;
                }
                break :blk self.pipes.viterbi_fast_k4_256;
            } else if (args.halves == 10) blk: {
                if (args.batch_tiles <= 160) {
                    tg_w = 512;
                    break :blk self.pipes.viterbi_fast_k5_512;
                }
                break :blk self.pipes.viterbi_fast_k5_256;
            } else if (args.halves >= 8)
                self.pipes.viterbi_fast_ge4
            else
                self.pipes.viterbi_fast;
            enc.setPipeline(pipe);
            enc.setBuffer(w_in, 0, 0);
            enc.setBuffer(w_hat, 0, 1);
            enc.setBuffer(trellis, 0, 2);
            enc.setBuffer(self.pred_buf.?, 0, 3);
            enc.setValue(args, 4);
            if (args.halves >= 8) enc.setBuffer(self.lut_buf, 0, 5);
            enc.dispatchGroups(.{ .width = args.batch_tiles }, .{ .width = tg_w });
            return;
        }
        enc.setPipeline(if (args.halves > 8) self.pipes.viterbi_tiles_f32 else self.pipes.viterbi_tiles);
        enc.setBuffer(w_in, 0, 0);
        enc.setBuffer(w_hat, 0, 1);
        enc.setBuffer(trellis, 0, 2);
        enc.setBuffer(self.lut_buf, 0, 3);
        enc.setBuffer(self.cost_a_buf.?, 0, 4);
        enc.setBuffer(self.cost_b_buf.?, 0, 5);
        enc.setBuffer(self.pred_buf.?, 0, 6);
        enc.setValue(args, 7);
        enc.dispatchGroups(.{ .width = args.batch_tiles }, .{ .width = 256 });
    }

    fn encodeViterbiStrip(self: *const Quantizer, enc: mtl.ComputeEncoder, w_in: mtl.Buffer, w_hat: mtl.Buffer, trellis: mtl.Buffer, n: usize, strip_row: u32, hat_row: u32, tile_row_base: usize, batch: usize, width: params.Width, codebook: params.Codebook, q_stride: usize, write_deq: bool, fast_sram: bool) void {
        const tiles_n = n / params.tile_dim;
        var t0: usize = 0;
        while (t0 < tiles_n) : (t0 += batch) {
            const cnt = @min(batch, tiles_n - t0);
            self.dispatchViterbi(enc, w_in, w_hat, trellis, .{
                .n = @intCast(n),
                .strip_row = strip_row,
                .hat_row = hat_row,
                .tile_n_start = @intCast(t0),
                .batch_tiles = @intCast(cnt),
                .halves = width.halves,
                .q_stride = @intCast(q_stride),
                .trellis_base = @intCast(tile_row_base + t0),
                .write_deq = @intFromBool(write_deq),
                .codebook = codebookId(codebook),
                .pred_pack_shift = predPackShift(width),
            }, fast_sram);
        }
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
        const q_stride_bytes = q_stride >> @intCast(predPackShift(width));
        const cost_elem = costElemBytes(width);
        const batch = self.chooseTileBatch(tiles_n, cost_elem, q_stride_bytes, .{});
        try self.ensureWorkspace(batch, cost_elem, q_stride_bytes, false);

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
        try params.validateOptions(opts);
        if (w_hat_out) |dst| if (dst.len != try std.math.mul(usize, k_orig, n_orig)) return error.InvalidShape;
        const padded = try params.padMatrix(gpa, w_kn, k_orig, n_orig);
        defer gpa.free(padded.data);
        const k_pad = padded.k_pad;
        const n_pad = padded.n_pad;
        const total = k_pad * n_pad;

        var sc = try scales.computeScales(gpa, padded.data, k_pad, n_pad, opts.codebook, opts.out_scales, opts.seed);
        errdefer sc.deinit(gpa);

        var h_pad_owned: ?[]f64 = null;
        defer if (h_pad_owned) |hp| gpa.free(hp);
        var h_pad_slice: ?[]const f64 = null;
        var ldl = hessian.LdlResult{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = true };
        defer ldl.deinit(gpa);
        const outer_pool = mtl.objc.Pool.push();
        defer outer_pool.pop();
        var u_buf_opt: ?mtl.Buffer = null;

        if (h_kk) |h_raw| {
            if (k_orig == k_pad) {
                if (h_raw.len != try std.math.mul(usize, k_pad, k_pad)) return error.InvalidShape;
                h_pad_slice = h_raw;
            } else {
                const hp = try hessian.padHessian(gpa, h_raw, k_orig);
                h_pad_owned = hp.data;
                h_pad_slice = hp.data;
            }
            const kk = k_pad * k_pad;
            const h_rot_buf = try self.ensureBuf(&self.h_rot_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
            const ub = try self.ensureBuf(&self.u_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
            u_buf_opt = ub;
            const h_rot_slice = h_rot_buf.slice(f64, kk);
            blas_metrics.rotateHessianParallel(h_pad_slice.?, sc.suh, k_pad, h_rot_slice);
            const h_f32_work = try self.ensureBuf(&self.h_f32_buf, kk * @sizeOf(f32), mtl.ResourceOptions.shared);
            if (hessian_fast.trySolveBlockLdlF32Fast(h_rot_slice, h_f32_work.slice(f32, kk), ub.slice(f32, kk), k_pad, opts.damp)) {
                ldl = .{ .u = null, .k = k_pad, .damp_used = opts.damp, .data_free = false };
            } else {
                const ldl_work_buf = try self.ensureBuf(&self.ldl_work_buf, kk * @sizeOf(f64), mtl.ResourceOptions.shared);
                ldl = try hessian.solveBlockLdlWithWork(gpa, h_rot_slice, ldl_work_buf.slice(f64, kk), k_pad, opts.damp, ub.slice(f32, kk));
            }
        }

        const q_stride: usize = if (opts.fast_sram) 4096 else @as(usize, 1) << @intCast(16 - @as(u6, params.minStepBits(opts.width)));
        const q_stride_bytes = q_stride >> @intCast(predPackShift(opts.width));
        const cost_elem = costElemBytes(opts.width);
        const tiles_k = k_pad / params.tile_dim;
        const tiles_n = n_pad / params.tile_dim;
        const total_tiles = tiles_k * tiles_n;
        const ldlq_active = !ldl.data_free;
        const batch = self.chooseTileBatch(if (ldlq_active) tiles_n else total_tiles, cost_elem, q_stride_bytes, opts);
        try self.ensureWorkspace(batch, cost_elem, q_stride_bytes, opts.fast_sram);

        const suh_buf = try self.ensureBuf(&self.suh_buf, k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
        for (suh_buf.slice(f32, k_pad), sc.suh) |*d, s| d.* = @floatCast(s);
        const svh_buf = try self.ensureBuf(&self.svh_buf, n_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
        for (svh_buf.slice(f32, n_pad), sc.svh) |*d, s| d.* = @floatCast(s);
        const w_rot_buf = try self.ensureBuf(&self.w_rot_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
        @memcpy(w_rot_buf.slice(f32, total), padded.data);

        // Rotate W -> W_rot = H_K @ diag(suh)^-1 @ W @ diag(svh)^-1 @ H_N on GPU.
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cmd = self.queue.commandBuffer();
            const enc = cmd.compute(.serial);
            self.encodeFwhtRows(enc, w_rot_buf, w_rot_buf, svh_buf, k_pad, n_pad, 2);
            self.encodeFwhtCols(enc, w_rot_buf, w_rot_buf, suh_buf, k_pad, n_pad, 2);
            enc.end();
            try finishCommandBuffer(cmd);
        }
        if (scales.guardRotatedClip(w_rot_buf.slice(f32, total), sc.svh, k_pad, n_pad, opts.codebook) > 1.0) {
            for (svh_buf.slice(f32, n_pad), sc.svh) |*d, s| d.* = @floatCast(s);
        }

        var t_buf_opt: ?mtl.Buffer = null;
        if (ldlq_active) {
            const tb = try self.ensureBuf(&self.t_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
            @memcpy(tb.slice(f32, total), w_rot_buf.slice(f32, total));
            t_buf_opt = tb;
        }

        const w_hat_buf = try self.ensureBuf(&self.w_hat_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
        const trellis_len = total_tiles * opts.width.tileWords();
        const trellis_buf = try self.ensureBuf(&self.trellis_buf, trellis_len * @sizeOf(i16), mtl.ResourceOptions.shared);

        if (!ldlq_active) {
            // Data-free multi-strip batching across all K*N tiles saturates all GPU cores.
            const waves_per_cb: usize = @max(@as(usize, 1), @min(@as(usize, 8), 4096 / @max(batch, 1)));
            const cb_id = codebookId(opts.codebook);
            const pack_shift = predPackShift(opts.width);
            var t0: usize = 0;
            while (t0 < total_tiles) {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cmd = self.queue.commandBuffer();
                const enc = cmd.compute(.serial);
                var w_idx: usize = 0;
                while (t0 < total_tiles and w_idx < waves_per_cb) : (w_idx += 1) {
                    const cnt = @min(batch, total_tiles - t0);
                    self.dispatchViterbi(enc, w_rot_buf, w_hat_buf, trellis_buf, .{
                        .n = @intCast(n_pad),
                        .strip_row = 0xFFFF_FFFF,
                        .hat_row = 0,
                        .tile_n_start = 0,
                        .batch_tiles = @intCast(cnt),
                        .halves = opts.width.halves,
                        .q_stride = @intCast(q_stride),
                        .trellis_base = @intCast(t0),
                        .write_deq = 1,
                        .codebook = cb_id,
                        .pred_pack_shift = pack_shift,
                    }, opts.fast_sram);
                    t0 += cnt;
                }
                enc.end();
                try finishCommandBuffer(cmd);
            }
        } else {
            // 2-level blocked LDLQ: rank-16 updates inside 128-row superblocks + rank-128 MMA GEMM across superblocks.
            const num_super = tiles_k / 8;
            const super_per_cb: usize = @max(@as(usize, 1), @min(@as(usize, 4), 512 / @max(tiles_n, 1)));
            var sb: usize = num_super;
            while (sb > 0) {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cmd = self.queue.commandBuffer();
                const enc = cmd.compute(.serial);
                var chunk: usize = 0;
                while (sb > 0 and chunk < super_per_cb) : (chunk += 1) {
                    sb -= 1;
                    const sb_start = sb * 128;
                    var s: usize = 8;
                    while (s > 0) {
                        s -= 1;
                        const strip_idx = sb * 8 + s;
                        const strip_row: u32 = @intCast(strip_idx * params.tile_dim);
                        self.encodeViterbiStrip(enc, t_buf_opt.?, w_hat_buf, trellis_buf, n_pad, strip_row, strip_row, strip_idx * tiles_n, batch, opts.width, opts.codebook, q_stride, true, opts.fast_sram);
                        if (s > 0) {
                            const span = strip_row - @as(u32, @intCast(sb_start));
                            enc.setPipeline(self.pipes.ldlq_update);
                            enc.setBuffer(t_buf_opt.?, 0, 0);
                            enc.setBuffer(u_buf_opt.?, 0, 1);
                            enc.setBuffer(w_rot_buf, 0, 2);
                            enc.setBuffer(w_hat_buf, 0, 3);
                            enc.setValue(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = strip_row, .hat_row = strip_row, .row_start = @intCast(sb_start) }, 4);
                            enc.dispatchGroups(.{ .width = (n_pad + 31) / 32, .height = (span + 31) / 32 }, .{ .width = 256 });
                        }
                    }
                    if (sb > 0) {
                        enc.setPipeline(self.pipes.ldlq_update_128);
                        enc.setBuffer(t_buf_opt.?, 0, 0);
                        enc.setBuffer(u_buf_opt.?, 0, 1);
                        enc.setBuffer(w_rot_buf, 0, 2);
                        enc.setBuffer(w_hat_buf, 0, 3);
                        enc.setValue(LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = @intCast(sb_start), .hat_row = @intCast(sb_start) }, 4);
                        enc.dispatchGroups(.{ .width = n_pad / 64, .height = sb_start / 64 }, .{ .width = 256 });
                    }
                }
                enc.end();
                try finishCommandBuffer(cmd);
            }
        }

        const use_gpu_refit = h_pad_slice != null and k_pad > 256 and builtin.os.tag == .macos;
        var hw_hat_buf_opt: ?mtl.Buffer = null;
        var hw_buf_opt: ?mtl.Buffer = null;
        if (use_gpu_refit) {
            const h_f32_buf = try self.ensureBuf(&self.h_f32_buf, k_pad * k_pad * @sizeOf(f32), mtl.ResourceOptions.shared);
            blas_metrics.convertF64ToF32Parallel(h_pad_slice.?, h_f32_buf.slice(f32, k_pad * k_pad));
            @memcpy(w_rot_buf.slice(f32, total), padded.data);
            hw_hat_buf_opt = try self.ensureBuf(&self.t_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
            hw_buf_opt = try self.ensureBuf(&self.hw_buf, total * @sizeOf(f32), mtl.ResourceOptions.shared);
        }
        // Unrotate W_hat = diag(suh) @ H_K @ W_q @ H_N @ diag(svh) (and optionally compute H@W_hat, H@W_orig) on GPU.
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cmd = self.queue.commandBuffer();
            const enc = cmd.compute(.serial);
            self.encodeFwhtCols(enc, w_hat_buf, w_hat_buf, suh_buf, k_pad, n_pad, 3);
            self.encodeFwhtRows(enc, w_hat_buf, w_hat_buf, svh_buf, k_pad, n_pad, 3);
            if (use_gpu_refit) {
                const gemm_args = LdlqArgs{ .k = @intCast(k_pad), .n = @intCast(n_pad), .block_k = 0, .hat_row = 0 };
                enc.setPipeline(self.pipes.sgemm_nn);
                enc.setBuffer(self.h_f32_buf.?, 0, 0);
                enc.setBuffer(w_hat_buf, 0, 1);
                enc.setBuffer(hw_hat_buf_opt.?, 0, 2);
                enc.setValue(gemm_args, 3);
                enc.dispatchGroups(.{ .width = n_pad / 64, .height = k_pad / 64 }, .{ .width = 256 });
                enc.setBuffer(w_rot_buf, 0, 1);
                enc.setBuffer(hw_buf_opt.?, 0, 2);
                enc.dispatchGroups(.{ .width = n_pad / 64, .height = k_pad / 64 }, .{ .width = 256 });
            }
            enc.end();
            try finishCommandBuffer(cmd);
        }
        const w_hat_slice = w_hat_buf.slice(f32, total);
        const metrics = if (use_gpu_refit)
            try blas_metrics.refitAndMetricsFromHw(
                gpa,
                padded.data,
                w_hat_slice,
                hw_hat_buf_opt.?.slice(f32, total),
                hw_buf_opt.?.slice(f32, total),
                sc.svh,
                k_pad,
                n_pad,
                k_orig,
                n_orig,
                opts.refit_svh,
            )
        else if (h_pad_slice == null and total >= 65536)
            try blas_metrics.refitAndMetricsDataFreeParallel(gpa, padded.data, w_hat_slice, sc.svh, k_pad, n_pad, k_orig, n_orig, opts.refit_svh)
        else blk: {
            if (opts.refit_svh) scales.refitSvh(padded.data, w_hat_slice, sc.svh, k_pad, n_pad, h_pad_slice);
            break :blk scales.computeErrorMetrics(padded.data, w_hat_slice, k_pad, n_pad, k_orig, n_orig, h_pad_slice);
        };
        if (w_hat_out) |dst| {
            if (n_orig == n_pad) {
                @memcpy(dst, w_hat_slice[0 .. k_orig * n_orig]);
            } else {
                for (0..k_orig) |r| @memcpy(dst[r * n_orig ..][0..n_orig], w_hat_slice[r * n_pad ..][0..n_orig]);
            }
        }

        const trellis = try gpa.alloc(i16, trellis_len);
        errdefer gpa.free(trellis);
        @memcpy(trellis, trellis_buf.slice(i16, trellis_len));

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
