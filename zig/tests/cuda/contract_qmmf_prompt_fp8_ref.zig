//! Shared E4M3/UE8M0 reference, E4M3-exact FP32 stress witness, and quantizer CUDA contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const pf8 = cuda.qmmf_prompt_fp8;

pub const pi16 = [16]usize{ 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15 };

pub fn fp8E8m0Exp(amax: f32) i32 {
    const p: f32 = @max(amax, 1e-30) * (1.0 / 448.0);
    const b: u32 = @bitCast(p);
    var e: i32 = @as(i32, @intCast((b >> 23) & 0xFF)) - 127 + @as(i32, if ((b & 0x7FFFFF) != 0) 1 else 0);
    if (e < -126) e = -126;
    if (e > 126) e = 126;
    return e;
}

pub fn pow2F32(e: i32) f32 {
    return @bitCast(@as(u32, @intCast(e + 127)) << 23);
}

pub fn e4m3Decode(byte: u8) f32 {
    const sign: f32 = if ((byte & 0x80) != 0) -1.0 else 1.0;
    const mag = byte & 0x7F;
    if (mag == 0x7F) return std.math.nan(f32);
    const exp_bits: u32 = mag >> 3;
    const mant: u32 = mag & 7;
    if (exp_bits == 0) return sign * @as(f32, @floatFromInt(mant)) * 0.001953125;
    const f_bits: u32 = ((exp_bits + 120) << 23) | (mant << 20);
    return sign * @as(f32, @bitCast(f_bits));
}

pub fn e4m3EncodeSatfinite(x: f32) u8 {
    if (std.math.isNan(x)) return 0x7F;
    const sign: u8 = if (std.math.signbit(x)) 0x80 else 0;
    const ax = @min(@abs(x), 448.0);
    var best_code: u8 = 0;
    var best_diff: f32 = std.math.inf(f32);
    var code: u8 = 0;
    while (code <= 0x7E) : (code += 1) {
        const v = e4m3Decode(code);
        const diff = @abs(ax - v);
        if (diff < best_diff or (diff == best_diff and (code & 1) == 0)) {
            best_diff = diff;
            best_code = code;
        }
    }
    return sign | best_code;
}

/// Exact host mirror of `tf_qmmf_quant_x_fp8_rowwise` (IEEE fmaxf ignores NaN, SATFINITE E4M3, pi16 layout).
pub fn quantXRef(x_bf16: []const u16, m: usize, k: usize, ldx: usize, out_fp8: []u8, out_scales: []u8) void {
    const k32 = k / 32;
    for (0..m) |row| {
        for (0..k32) |kb| {
            var vals: [32]f32 = undefined;
            var amax: f32 = 0;
            for (0..32) |i| {
                const v = c.fromBf16(x_bf16[row * ldx + kb * 32 + i]);
                vals[i] = v;
                const av = @abs(v);
                if (!std.math.isNan(av) and av > amax) amax = av;
            }
            const e = fp8E8m0Exp(amax);
            const inv = pow2F32(-e);
            out_scales[row * k32 + kb] = @intCast(e + 127);
            var qvals: [32]u8 = undefined;
            for (0..32) |i| qvals[i] = e4m3EncodeSatfinite(vals[i] * inv);
            for (0..2) |half| {
                for (0..16) |p| {
                    out_fp8[row * k + kb * 32 + half * 16 + p] = qvals[half * 16 + pi16[p]];
                }
            }
        }
    }
}

/// Dequantize a row-major block-32 E4M3 vector (in pi16 layout) back to float64.
pub fn dequantRow(row_fp8: []const u8, row_scales: []const u8, k: usize, dst: []f64) void {
    for (0..k / 32) |kb| {
        const s: f64 = pow2F32(@as(i32, row_scales[kb]) - 127);
        for (0..2) |half| {
            for (0..16) |p| {
                const b = row_fp8[kb * 32 + half * 16 + p];
                dst[kb * 32 + half * 16 + pi16[p]] = @as(f64, e4m3Decode(b)) * s;
            }
        }
    }
}

/// Quantize a BF16 [N, K] weight matrix to raw block-32 E4M3 codes, UE8M0 scales, and float64 dequantized values.
pub fn quantWeightRef(w_bf16: []const u16, n: usize, k: usize, raw_codes: []u8, raw_scales: []u8, deq: []f64) void {
    const k32 = k / 32;
    for (0..n) |row| {
        for (0..k32) |kb| {
            var amax: f32 = 0;
            for (0..32) |i| {
                const av = @abs(c.fromBf16(w_bf16[row * k + kb * 32 + i]));
                if (!std.math.isNan(av) and av > amax) amax = av;
            }
            const e = fp8E8m0Exp(amax);
            const inv = pow2F32(-e);
            const s: f64 = pow2F32(e);
            raw_scales[row * k32 + kb] = @intCast(e + 127);
            for (0..32) |i| {
                const code = e4m3EncodeSatfinite(c.fromBf16(w_bf16[row * k + kb * 32 + i]) * inv);
                raw_codes[row * k + kb * 32 + i] = code;
                deq[row * k + kb * 32 + i] = @as(f64, e4m3Decode(code)) * s;
            }
        }
    }
}

/// E4M3-exact cancellation stress fill (K >= 64, K % 64 == 0): exact -32 in FP32, overflows FP16, misses BF16 >= 256x.
pub fn fillFp8Stress(x_bf16: []u16, w_bf16: []u16, rows: usize, n: usize, k: usize) void {
    const half = k / 2;
    for (0..rows) |r| {
        for (0..half) |i| {
            x_bf16[r * k + i] = c.toBf16(256.0);
            x_bf16[r * k + half + i] = c.toBf16(if (i < 32) 288.0 else 256.0);
        }
    }
    for (0..n) |j| {
        @memset(w_bf16[j * k ..][0..k], 0);
        w_bf16[j * k + 0] = c.toBf16(1.0);
        w_bf16[j * k + half + 0] = c.toBf16(-1.0);
        for (32..half) |i| {
            w_bf16[j * k + i] = c.toBf16(16.0);
            w_bf16[j * k + half + i] = c.toBf16(-16.0);
        }
    }
}

pub const QuantFault = enum { none, dropped_tail };

const quant_served = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 64 },
    .{ .rows = 17, .n = 128, .k = 128 },
    .{ .rows = 256, .n = 256, .k = 256 },
    .{ .rows = 257, .n = 2048, .k = 2048 },
    .{ .rows = 512, .n = 2048, .k = 2048 },
};

fn noSums(_: c.Shape) usize {
    return 0;
}

pub const QuantCase = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    quant_fn: cuda.Function,
    fault: QuantFault = .none,
    rows: usize = 0,
    k: usize = 0,
    ldx: usize = 0,
    x_ptr: u64 = 0,
    outs: [2]u64 = @splat(0),
    lens: [2]usize = @splat(0),
    x_h: []u16 = &.{},
    seen: std.ArrayList(u8) = .empty,
    message: [160]u8 = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, quant_fn: cuda.Function, fault: QuantFault) QuantCase {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .quant_fn = quant_fn, .fault = fault };
    }
    pub fn deinit(self: *QuantCase) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.arena.deinit();
        self.rig.deinit();
    }
    pub fn kernel(self: *QuantCase) g.Kernel {
        return .{ .spec = .{
            .name = if (self.fault == .dropped_tail) "control: CUDA qmmf_prompt_fp8 quant_x drops last row" else "cuda qmmf_prompt_fp8 quant_x",
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .nan = .{ .stated = "NaN encodes to 0x7F while +/-Inf clamps UE8M0 to 0xFD and saturates E4M3 to +/-448" },
            .served = &quant_served,
            .tiles = .{ .{ .size = 64, .min = 1 }, .{ .size = 64, .min = 64, .step = 64 }, .{ .size = 64, .min = 64, .step = 64 } },
        }, .ctx = self, .vt = &vt, .control = if (self.fault == .none) null else .shapes };
    }
    const vt = g.hooks(QuantCase);

    pub fn prepare(self: *QuantCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows < 1 or shape.rows > 2048 or shape.k < 64 or shape.k % 64 != 0) return false;
        self.rows = shape.rows;
        self.k = shape.k;
        self.ldx = if (shape.rows % 2 == 1) shape.k + 64 else shape.k;
        const a = self.arena.allocator();
        self.x_h = try a.alloc(u16, self.rows * self.ldx);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.x_h) |*v| {
            const val = (rng.float(f32) * 2 - 1) * 3.0;
            v.* = if (val == 0) 0 else c.toBf16(val);
        }
        if (fill == .nonfinite) {
            self.x_h[0 * self.ldx + 3] = 0x7FC0; // positive qNaN
            if (self.rows > 1) self.x_h[1 * self.ldx + 7] = c.toBf16(std.math.inf(f32));
            if (self.rows > 2) self.x_h[2 * self.ldx + 11] = c.toBf16(-std.math.inf(f32));
        }
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(self.x_h));
        self.lens = .{ self.rows * self.k, self.rows * (self.k / 32) };
        self.outs[0] = try self.rig.output(self.lens[0]);
        self.outs[1] = try self.rig.output(self.lens[1]);
        return true;
    }

    pub fn run(self: *QuantCase) !void {
        const run_rows = if (self.fault == .dropped_tail and self.rows > 1) self.rows - 1 else self.rows;
        const total_blocks = run_rows * (self.k / 32);
        var q_args: cuda.Args = .{};
        q_args.add(self.x_ptr);
        q_args.add(self.outs[0]);
        q_args.add(self.outs[1]);
        q_args.add(@as(i32, @intCast(run_rows)));
        q_args.add(@as(i32, @intCast(self.k)));
        q_args.add(@as(i32, @intCast(self.ldx)));
        try cuda.launch.launch(self.quant_fn, .{ .grid = .{ .x = @intCast((total_blocks + 63) / 64) }, .block = .{ .x = 256 } }, self.rig.s, &q_args);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *QuantCase, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const a = self.arena.allocator();
        const want_fp8 = try a.alloc(u8, self.lens[0]);
        const want_sc = try a.alloc(u8, self.lens[1]);
        quantXRef(self.x_h, self.rows, self.k, self.ldx, want_fp8, want_sc);
        const got_fp8 = self.seen.items[0..self.lens[0]];
        const got_sc = self.seen.items[self.lens[0]..];
        for (got_sc, want_sc, 0..) |gb, wb, i| {
            if (gb != wb) return try std.fmt.bufPrint(&self.message, "x_scales[{d}] got 0x{x:0>2} want 0x{x:0>2}", .{ i, gb, wb });
        }
        for (got_fp8, want_fp8, 0..) |gb, wb, i| {
            if ((wb & 0x7F) == 0x7F and (gb & 0x7F) == 0x7F) continue;
            if (gb != wb) return try std.fmt.bufPrint(&self.message, "x_fp8[{d}] got 0x{x:0>2} want 0x{x:0>2}", .{ i, gb, wb });
        }
        return null;
    }

    pub fn count(self: *QuantCase) usize {
        return self.lens[0] + self.lens[1];
    }

    pub fn reference(_: *QuantCase, _: []f64, _: []f64) !void {}
};
