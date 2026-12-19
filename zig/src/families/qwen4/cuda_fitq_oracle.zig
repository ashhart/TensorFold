//! Host reference oracle for Qwen4 CUDA FITQ 1.0 projections, rotations, and two-node BF16 SiLU MoE experts.
const std = @import("std");
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const contract = @import("cuda_fitq_contract.zig");
const storage = @import("cuda_fitq_storage.zig");

pub const Act = struct {
    amax: f32,
    sum: i32,
};

pub fn bf2f(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn f2bf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

pub fn h2f(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn signBit(bits: ?[]const u8, i: usize) u32 {
    const b = bits orelse return 0;
    const word = std.mem.readInt(u32, b[4 * (i >> 5) ..][0..4], .little);
    return (word >> @intCast(i & 31)) & 1;
}

fn fnegIf(x: f32, bit: u32) f32 {
    return @bitCast(@as(u32, @bitCast(x)) ^ (bit << 31));
}

/// Unnormalised Sylvester FWHT in blocks of `b`, matching fitq_rot.cuh butterfly order.
pub fn fwhtF32(x: []f32, b: usize) void {
    var h: usize = 1;
    while (h < b) : (h <<= 1) {
        var i: usize = 0;
        while (i < x.len) : (i += 1) {
            if ((i & h) != 0) continue;
            const p = x[i];
            const c = x[i + h];
            x[i] = p + c;
            x[i + h] = p - c;
        }
    }
}

/// Unnormalised FWHT in binary64 for the CUDA epilogue reference.
pub fn fwhtF64(x: []f64, b: usize) void {
    var h: usize = 1;
    while (h < b) : (h <<= 1) {
        var i: usize = 0;
        while (i < x.len) : (i += 1) {
            if ((i & h) != 0) continue;
            const p = x[i];
            const c = x[i + h];
            x[i] = p + c;
            x[i + h] = p - c;
        }
    }
}

/// Bit-exact mirror of fitq_rot.cuh rot_row: bf16 -> sign flip -> FWHT -> A8 quant + absmax + sum.
pub fn rotA8(scratch: []f32, in_bf16: []const u16, rot_in: usize, sign_bits: ?[]const u8, xq: []i8) Act {
    const x = scratch[0..in_bf16.len];
    for (x, in_bf16, 0..) |*v, h, i| v.* = fnegIf(bf2f(h), signBit(sign_bits, i));
    fwhtF32(x, rot_in);
    var m: f32 = 0;
    for (x) |v| m = @max(m, if (std.math.isNan(v)) std.math.inf(f32) else @abs(v));
    const bad = std.math.isInf(m);
    const s: f32 = if (m > 0 and !bad) 127.0 / m else 0;
    var total: i32 = 0;
    for (x, xq[0..in_bf16.len]) |v, *o| {
        const b: u32 = @bitCast((if (bad) 0 else v) * s + 12582912.0);
        o.* = @bitCast(@as(u8, @truncate(b)));
        total += o.*;
    }
    return .{ .amax = if (bad) @bitCast(@as(u32, 0x7FFFFFFF)) else m, .sum = total };
}

/// Qwen4 two-node BF16 SiLU activation matching qwen4_hc.cu and cuda_fitq_activation.zig.
pub fn siluMulBf16(gate: u16, up: u16) u16 {
    const gf = bf2f(gate);
    const s = core.bf16_round.round32(gf / (1.0 + @exp(-gf)));
    return core.bf16_round.bits(s * bf2f(up));
}

/// CUDA FITQ 1.0 reference evaluator parameterized by the CUDA runtime module `C`.
pub fn Oracle(comptime C: type) type {
    const host = C.fitq.host;

    return struct {
        /// Evaluate one FITQ matrix record on `rows` BF16 activations, returning BF16 outputs `[rows][n]`.
        pub fn evalRecord(a: std.mem.Allocator, index: fq.Index, r: *const contract.Record, in_bf16: []const u16, rows: usize, out_bf16: []u16) !void {
            const n = r.shape[0];
            const k = r.shape[1];
            try contract.matrix(index, r, n, k);
            if (in_bf16.len != rows * k or out_bf16.len != rows * n) return error.FitqShape;
            const cd = try storage.code(C, r);
            const sign_bits: ?[]const u8 = if (r.rot_in > 1) blk: {
                var why: fq.Why = .{};
                const sr = (try index.lookup(r.sign_in orelse return error.FitqMissingPart, &why)) orelse return error.FitqMissingPart;
                break :blk sr.parts.bits;
            } else null;
            const out_sign_bits: ?[]const u8 = if (r.rot_out > 1) r.parts.out_signs else null;

            const q = try a.alloc(u8, n * k);
            defer a.free(q);
            const w = try a.alloc(f32, n * k);
            defer a.free(w);
            fq.decode.rows(r, 0, n, q, w);

            const scratch = try a.alloc(f32, k);
            defer a.free(scratch);
            const xq = try a.alloc(i8, k);
            defer a.free(xq);
            const z = try a.alloc(f64, n);
            defer a.free(z);

            const unit: f64 = if (r.kind == .plain8) 1.0 else r.unit;
            const g: f64 = @as(f64, host.scale(unit, @intCast(r.rot_in), @intCast(r.rot_out)));
            const c_val = cd.centre();

            for (0..rows) |t| {
                const act = rotA8(scratch, in_bf16[t * k ..][0..k], r.rot_in, sign_bits, xq);
                const cx_f32: f32 = c_val * @as(f32, @floatFromInt(act.sum));
                const cx: f64 = @as(f64, cx_f32);
                const amax: f64 = @as(f64, act.amax);
                for (0..n) |row| {
                    var acc: i64 = 0;
                    for (q[row * k ..][0..k], xq) |qv, xv| acc += @as(i64, qv) * xv;
                    const diff = @as(f64, @as(f32, @floatFromInt(acc))) - cx;
                    const sr = h2f(std.mem.readInt(u16, r.parts.s_row[2 * row ..][0..2], .little));
                    z[row] = diff * amax * g * sr;
                }
                if (r.rot_out > 1) fwhtF64(z, r.rot_out);
                for (0..n) |row| {
                    const signed_v: f64 = if (signBit(out_sign_bits, row) != 0) -z[row] else z[row];
                    out_bf16[t * n + row] = f2bf(@floatCast(signed_v));
                }
            }
        }

        /// Evaluate a fused or split FITQ projection (`second != null` concatenates gate and up output halves).
        pub fn evalProjection(a: std.mem.Allocator, index: fq.Index, proj: contract.Projection, in_bf16: []const u16, rows: usize, out_bf16: []u16) !void {
            const n0 = proj.first.shape[0];
            if (proj.second == null) return evalRecord(a, index, proj.first, in_bf16, rows, out_bf16);
            const r1 = proj.second.?;
            const n1 = r1.shape[0];
            const total = n0 + n1;
            if (out_bf16.len != rows * total) return error.FitqShape;
            const half0 = try a.alloc(u16, rows * n0);
            defer a.free(half0);
            const half1 = try a.alloc(u16, rows * n1);
            defer a.free(half1);
            try evalRecord(a, index, proj.first, in_bf16, rows, half0);
            try evalRecord(a, index, r1, in_bf16, rows, half1);
            for (0..rows) |t| {
                @memcpy(out_bf16[t * total ..][0..n0], half0[t * n0 ..][0..n0]);
                @memcpy(out_bf16[t * total + n0 ..][0..n1], half1[t * n1 ..][0..n1]);
            }
        }

        /// Evaluate one Qwen4 routed MoE expert: gate_up -> two-node BF16 SiLU -> down.
        pub fn evalMoeExpert(a: std.mem.Allocator, index: fq.Index, exp: contract.Expert, in_bf16: []const u16, rows: usize, out_bf16: []u16) !void {
            const gu_n = exp.gu.n();
            if (gu_n % 2 != 0) return error.FitqShape;
            const width = gu_n / 2;
            const gu_out = try a.alloc(u16, rows * gu_n);
            defer a.free(gu_out);
            try evalProjection(a, index, exp.gu, in_bf16, rows, gu_out);
            const act_out = try a.alloc(u16, rows * width);
            defer a.free(act_out);
            for (0..rows) |t| {
                const row_gu = gu_out[t * gu_n ..][0..gu_n];
                for (0..width) |j| act_out[t * width + j] = siluMulBf16(row_gu[j], row_gu[width + j]);
            }
            try evalProjection(a, index, exp.down, act_out, rows, out_bf16);
        }

        /// Cross-check unrotated FITQ record against direct decoded FP32 weights on A8-quantized activations.
        pub fn evalDirectFp32(a: std.mem.Allocator, r: *const contract.Record, in_bf16: []const u16, out_f64: []f64) !void {
            const n = r.shape[0];
            const k = r.shape[1];
            if (r.rot_in != 1 or r.rot_out != 1 or in_bf16.len != k or out_f64.len != n) return error.FitqShape;
            const q = try a.alloc(u8, n * k);
            defer a.free(q);
            const w = try a.alloc(f32, n * k);
            defer a.free(w);
            fq.decode.rows(r, 0, n, q, w);
            const scratch = try a.alloc(f32, k);
            defer a.free(scratch);
            const xq = try a.alloc(i8, k);
            defer a.free(xq);
            const act = rotA8(scratch, in_bf16, 1, null, xq);
            const step = @as(f64, act.amax) / 127.0;
            for (0..n) |row| {
                var sum: f64 = 0;
                for (0..k) |j| sum += @as(f64, w[row * k + j]) * (@as(f64, @floatFromInt(xq[j])) * step);
                out_f64[row] = sum;
            }
        }
    };
}
