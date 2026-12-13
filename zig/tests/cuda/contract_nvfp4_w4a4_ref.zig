//! CUDA contract for tf_nvfp4_quant_act_b16 plus FP4-exact Gate 4 cancellation stress helpers for W4A4 experts.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const w4 = cuda.nvfp4_w4a4;

pub const QuantFault = enum { none, dropped_tail };

const quant_served = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 64 },
    .{ .rows = 17, .n = 128, .k = 128 },
    .{ .rows = 32, .n = 256, .k = 256 },
    .{ .rows = 130, .n = 512, .k = 256 },
};

fn noSums(_: c.Shape) usize {
    return 0;
}

pub fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

/// Decode one row of kernel-fragment NVFP4 codes [k/2], E4M3 block-16 scales [k/16], and inv_g back to f64 [k].
pub fn dequantRow(codes: []const u8, scales: []const u8, inv_g: f32, k: usize, out: []f64) void {
    const order = w4.reference.order;
    for (0..k / 16) |b| {
        const sf: f64 = @as(f64, w4.reference.e4m3(scales[b])) * @as(f64, inv_g);
        for (0..2) |tl| {
            const word = std.mem.readInt(u32, codes[b * 8 + 4 * tl ..][0..4], .little);
            for (order, 0..) |p, i| {
                const nib: u32 = (word >> @intCast(4 * i)) & 0xF;
                out[b * 16 + p + 4 * tl] = @as(f64, w4.reference.e2m1Value(nib)) * sf;
            }
        }
    }
}

/// FP4/E4M3-lossless Gate 4 stress fill (K >= 64, K % 64 == 0): exact +3584 sum in FP32, NaN in FP16, 0 in BF16.
pub fn fillW4a4Stress(x: []u16, codes: []u8, scales: []u8, globals: []f32, x_rows: usize, experts: usize, parts: usize, n: usize, k: usize) void {
    const zero = c.toBf16(0.0);
    @memset(x, zero);
    @memset(codes, 0);
    @memset(scales, 0);
    const s256 = w4.reference.e4m3Encode(256.0);
    const s1 = w4.reference.e4m3Encode(1.0);
    for (0..x_rows) |r| {
        for (0..8) |i| {
            x[r * k + i] = c.toBf16(336.0);
            x[r * k + 16 + i] = c.toBf16(336.0);
        }
        x[r * k + 8] = c.toBf16(28.0);
        if (k >= 64) {
            x[r * k + 32] = c.toBf16(24.0);
            x[r * k + 33] = c.toBf16(4.0);
        }
    }
    const per_c = n * (k / 2);
    const per_s = n * (k / 16);
    for (0..experts) |e| {
        globals[e * parts + 0] = 1.0 / 256.0;
        if (parts == 2) globals[e * parts + 1] = 1.0;
        const gc = codes[(e * parts + 0) * per_c ..][0..per_c];
        const gs = scales[(e * parts + 0) * per_s ..][0..per_s];
        for (0..n) |row| {
            gs[row * (k / 16) + 0] = s256;
            gs[row * (k / 16) + 1] = s256;
            // k=0..7: +6.0 (code 7); k=8: +0.5 (code 1); k=16..23: -6.0 (code 15)
            for (0..4) |bi| gc[row * (k / 2) + bi] = 0x77;
            gc[row * (k / 2) + 4] = 0x01;
            for (0..4) |bi| gc[row * (k / 2) + 8 + bi] = 0xFF;
        }
        if (parts == 2) {
            const uc = codes[(e * parts + 1) * per_c ..][0..per_c];
            const us = scales[(e * parts + 1) * per_s ..][0..per_s];
            for (0..n) |row| {
                us[row * (k / 16) + 2] = s1;
                // k=33 (nibble 1 of byte 16): x=4.0, w=+0.5*1.0 -> up_sum = 2.0 (exact)
                uc[row * (k / 2) + 16] = 0x10;
            }
        }
    }
}

pub const QuantCase = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    quant_fn: cuda.Function,
    fault: QuantFault = .none,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    stride: usize = 0,
    x_ptr: u64 = 0,
    codes_ptr: u64 = 0,
    scales_ptr: u64 = 0,
    inv_ptr: u64 = 0,
    x_h: []u16 = &.{},
    want_codes: []u8 = &.{},
    want_scales: []u8 = &.{},
    want_inv: []f32 = &.{},
    message: [160]u8 = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, quant_fn: cuda.Function, fault: QuantFault) QuantCase {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .quant_fn = quant_fn, .fault = fault };
    }

    pub fn deinit(self: *QuantCase) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(QuantCase);

    pub fn kernel(self: *QuantCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.fault == .dropped_tail) "control: CUDA nvfp4_w4a4 quant drops last row" else "cuda nvfp4_w4a4 tf_nvfp4_quant_act_b16",
                .accum = .none,
                .depth = noSums,
                .ops = 1,
                .out = .f32,
                .served = &quant_served,
                .tiles = .{ .{ .size = 8, .min = 1 }, .{ .size = 64, .min = 64, .step = 64 }, .{ .size = 64, .min = 64, .step = 64 } },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.fault == .none) null else .shapes,
        };
    }

    pub fn prepare(self: *QuantCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows == 0 or shape.k == 0 or shape.k % 64 != 0 or fill == .nonfinite) return false;
        self.shape = shape;
        self.stride = if (shape.rows > 1) shape.k + 64 else shape.k;
        const a = self.arena.allocator();
        self.x_h = try a.alloc(u16, shape.rows * self.stride);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x94a4);
        const rng = prng.random();
        for (self.x_h) |*v| v.* = c.toBf16((rng.float(f32) - 0.5) * 4.0);

        self.want_codes = try a.alloc(u8, shape.rows * (shape.k / 2));
        self.want_scales = try a.alloc(u8, shape.rows * (shape.k / 16));
        self.want_inv = try a.alloc(f32, shape.rows);
        const x_row = try a.alloc(f32, shape.k);
        const scratch = try a.alloc(u32, shape.k);
        for (0..shape.rows) |r| {
            for (0..shape.k) |kk| x_row[kk] = c.fromBf16(self.x_h[r * self.stride + kk]);
            self.want_inv[r] = w4.reference.quantRow(x_row, self.want_codes[r * (shape.k / 2) ..][0 .. shape.k / 2], self.want_scales[r * (shape.k / 16) ..][0 .. shape.k / 16], scratch);
        }

        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(self.x_h));
        self.inv_ptr = try self.rig.output(shape.rows * 4);
        self.codes_ptr = try self.rig.scratch(self.want_codes.len);
        self.scales_ptr = try self.rig.scratch(self.want_scales.len);
        return true;
    }

    pub fn run(self: *QuantCase) !void {
        const launch_rows = if (self.fault == .dropped_tail and self.shape.rows > 1) self.shape.rows - 1 else self.shape.rows;
        var args: cuda.launch.Args = .{};
        args.add(self.x_ptr);
        args.add(@as(i32, @intCast(self.stride)));
        args.add(@as(i32, @intCast(launch_rows)));
        args.add(@as(i32, @intCast(self.shape.k)));
        args.add(self.codes_ptr);
        args.add(self.scales_ptr);
        args.add(self.inv_ptr);
        const blocks: u32 = @intCast((launch_rows + w4.quant_rows_per_block - 1) / w4.quant_rows_per_block);
        try cuda.launch.launch(self.quant_fn, .{
            .grid = .{ .x = blocks, .y = 1, .z = 1 },
            .block = .{ .x = w4.quant_rows_per_block * 32, .y = 1, .z = 1 },
        }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *QuantCase, at: g.Gate) !?[]const u8 {
        if (at != .shapes) return null;
        const got_codes = try self.rig.bytes(self.codes_ptr, self.want_codes.len);
        for (got_codes, self.want_codes, 0..) |gc, wc, i| {
            if (gc != wc) return try std.fmt.bufPrint(&self.message, "quant code[{d}]: got 0x{x:0>2} vs ref 0x{x:0>2}", .{ i, gc, wc });
        }
        const got_scales = try self.rig.bytes(self.scales_ptr, self.want_scales.len);
        for (got_scales, self.want_scales, 0..) |gs, ws, i| {
            if (gs != ws) return try std.fmt.bufPrint(&self.message, "quant scale[{d}]: got 0x{x:0>2} vs ref 0x{x:0>2}", .{ i, gs, ws });
        }
        return null;
    }

    pub fn count(self: *QuantCase) usize {
        return self.shape.rows;
    }

    pub fn reference(self: *QuantCase, want: []f64, mag: []f64) !void {
        for (self.want_inv, 0..) |v, i| {
            want[i] = v;
            mag[i] = @abs(v);
        }
    }

    pub fn simulate(self: *QuantCase, _: c.Accum, _: g.Order, out: []f64) !void {
        for (self.want_inv, 0..) |v, i| out[i] = v;
    }
};
