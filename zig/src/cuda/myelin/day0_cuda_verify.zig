//! Strict 0-ULP GPU verifier and A-B-B-A CUDA event micro-benchmarker for all 8 Day-0 OpenKinds (<= 4 MiB budget).
const std = @import("std");
const abi = @import("../abi.zig");
const Driver = @import("../driver.zig").Driver;
const Function = @import("../module.zig").Function;
const Stream = @import("../stream.zig").Stream;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const launch = @import("../launch.zig");
const ls = @import("launch_spec.zig");
const sandbox = @import("sandbox.zig");
const dk = @import("day0_cuda_kernels.zig");
const dq = @import("day0_cuda_quant_kernels.zig");
const dp = @import("day0_cuda_prefill_kernels.zig");
const cg = @import("day0_cuda_codegen.zig");
const seq = @import("day0_cuda_verify_seq.zig");
const Allocator = std.mem.Allocator;

/// Bounded verification weight budget (4 MiB) so background evolution never stalls active serving traffic.
pub const max_verify_weight_bytes: usize = 4 << 20;

pub const VerifyReport = struct {
    passed_exact: bool,
    max_ulp: u16 = 0,
    max_abs_err: f32 = 0,
    first_bad_idx: usize = 0,
};

pub const BaselineSet = struct {
    qmv: Function,
    qmm: Function,
    gemv: Function,
    gemm: Function,
    add_norm: Function,
    attn: Function,
    prefill: Function,
    deltanet: ?Function = null,
    gate_up: ?Function = null,
    moe_bf16: ?Function = null,

    pub fn forKind(self: BaselineSet, kind: cg.OpenKind) !Function {
        return switch (kind) {
            .day0_qmv => self.qmv,
            .day0_qmm => self.qmm,
            .day0_gemv => self.gemv,
            .day0_gemm => self.gemm,
            .day0_add_norm => self.add_norm,
            .day0_attn => self.attn,
            .day0_prefill => self.prefill,
            .day0_deltanet => self.deltanet orelse error.MissingBaseline,
            .day0_gate_up => self.gate_up orelse error.MissingBaseline,
            .day0_moe_bf16 => self.moe_bf16 orelse error.MissingBaseline,
        };
    }
};

/// Caps output rows N so verification weights never exceed `max_verify_weight_bytes` (4 MiB).
pub fn capNByBudget(key: cg.OpenKey) u32 {
    const k = @max(key.k, 32);
    const n = @max(key.n, 1);
    return switch (key.kind) {
        .day0_gemv, .day0_gemm => blk: {
            const row_bytes: usize = @as(usize, k) * 2;
            const max_rows: usize = @max(1, max_verify_weight_bytes / row_bytes);
            break :blk @intCast(@min(@as(usize, n), max_rows));
        },
        .day0_gate_up, .day0_moe_bf16 => blk: {
            const row_bytes: usize = @as(usize, k) * 4;
            const max_rows: usize = @max(1, max_verify_weight_bytes / row_bytes);
            break :blk @intCast(@min(@as(usize, n), max_rows));
        },
        .day0_qmv, .day0_qmm => blk: {
            const bits: usize = if (key.bits > 0) key.bits else 4;
            const group: usize = if (key.group > 0) key.group else 64;
            const row_bytes: usize = (@as(usize, k) * bits) / 8 + 4 * @max(1, @as(usize, k) / group);
            const max_rows: usize = @max(1, max_verify_weight_bytes / @max(1, row_bytes));
            break :blk @intCast(@min(@as(usize, n), max_rows));
        },
        .day0_add_norm => @min(n, 16),
        .day0_attn, .day0_prefill => @min(n, 32),
        .day0_deltanet => @min(n, 128),
    };
}

/// Ordered IEEE-754 BF16 ULP distance (0 iff identical bit pattern; NaNs report max u16).
pub fn bf16UlpDiff(a: u16, b: u16) u16 {
    if (a == b) return 0;
    if ((a & 0x7FFF) > 0x7F80 or (b & 0x7FFF) > 0x7F80) return std.math.maxInt(u16);
    const oa: i32 = if ((a & 0x8000) != 0) -@as(i32, a & 0x7FFF) else @as(i32, a);
    const ob: i32 = if ((b & 0x8000) != 0) -@as(i32, b & 0x7FFF) else @as(i32, b);
    return @intCast(@min(@abs(oa - ob), std.math.maxInt(u16)));
}

/// Strict 0-ULP exact byte check; any single-bit or 1-ULP difference fails closed with diagnostics.
pub fn verifyOutputsExact(ref: []const u8, cand: []const u8) VerifyReport {
    if (ref.len != cand.len) return .{ .passed_exact = false, .max_ulp = std.math.maxInt(u16) };
    if (std.mem.eql(u8, ref, cand)) return .{ .passed_exact = true };
    var max_ulp: u16 = 0;
    var max_err: f32 = 0;
    var first_bad: usize = ref.len;
    var i: usize = 0;
    while (i + 1 < ref.len) : (i += 2) {
        const ra = std.mem.readInt(u16, ref[i..][0..2], .little);
        const rb = std.mem.readInt(u16, cand[i..][0..2], .little);
        if (ra != rb) {
            if (first_bad == ref.len) first_bad = i / 2;
            max_ulp = @max(max_ulp, bf16UlpDiff(ra, rb));
            const fa: f32 = @bitCast(@as(u32, ra) << 16);
            const fb: f32 = @bitCast(@as(u32, rb) << 16);
            const diff = @abs(fa - fb);
            if (std.math.isFinite(diff)) max_err = @max(max_err, diff);
        }
    }
    if (first_bad == ref.len) first_bad = ref.len - 1;
    return .{ .passed_exact = false, .max_ulp = @max(max_ulp, 1), .max_abs_err = max_err, .first_bad_idx = first_bad };
}

pub fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const round = ((bits >> 16) & 1) + 0x7FFF;
    return @intCast((bits +% round) >> 16);
}

pub fn fillDetBf16(dst: []u16, seed: u64, scale: f32) void {
    var s = seed | 1;
    for (dst) |*slot| {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const raw = s *% 0x2545F4914F6CDD1D;
        const unit: f32 = (@as(f32, @floatFromInt(raw & 0xFFFF)) / 32767.5) - 1.0;
        slot.* = f32ToBf16(unit * scale);
    }
}

pub fn fillDetF32(dst: []f32, seed: u64, scale: f32) void {
    var s = seed | 1;
    for (dst) |*slot| {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const raw = s *% 0x2545F4914F6CDD1D;
        const unit: f32 = (@as(f32, @floatFromInt(raw & 0xFFFF)) / 32767.5) - 1.0;
        slot.* = unit * scale;
    }
}

pub fn fillDetU32(dst: []u32, seed: u64) void {
    var s = seed | 1;
    for (dst) |*slot| {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        slot.* = @truncate(s *% 0x2545F4914F6CDD1D);
    }
}

/// Runs strict 0-ULP GPU verification + interleaved A-B-B-A CUDA event micro-benchmark on real silicon.
pub fn verifyOpenCandidate(
    gpa: Allocator,
    d: *const Driver,
    stream: Stream,
    bases: BaselineSet,
    key: cg.OpenKey,
    cand_func: Function,
    cand_launch: cg.Day0LaunchSpec,
    reps: usize,
) !sandbox.EvalOutcome {
    const base_func = try bases.forKind(key.kind);
    return switch (key.kind) {
        .day0_qmv => verifyQmv(gpa, d, stream, base_func, cand_func, cand_launch, key, reps),
        .day0_qmm => verifyQmm(gpa, d, stream, base_func, cand_func, cand_launch, key, reps),
        .day0_gemv => verifyGemv(gpa, d, stream, base_func, cand_func, cand_launch, key, reps),
        .day0_gemm => verifyGemm(gpa, d, stream, base_func, cand_func, cand_launch, key, reps),
        .day0_add_norm => seq.verifyAddNorm(gpa, d, stream, base_func, cand_func, cand_launch, key, reps),
        .day0_attn => seq.verifyAttn(gpa, d, stream, base_func, cand_func, cand_launch, key, reps),
        .day0_prefill => seq.verifyPrefill(gpa, d, stream, base_func, cand_func, cand_launch, key, reps),
        .day0_deltanet => seq.verifyDeltaNet(gpa, d, stream, base_func, cand_func, cand_launch, key, reps),
        .day0_gate_up => seq.verifyGateUp(gpa, d, stream, base_func, cand_func, cand_launch, key, reps),
        .day0_moe_bf16 => seq.verifyMoeBf16(gpa, d, stream, base_func, cand_func, cand_launch, key, reps),
    };
}

pub fn uploadBf16(gpa: Allocator, d: *const Driver, count: usize, seed: u64, scale: f32) !DeviceBuffer {
    const h = try gpa.alloc(u16, count);
    defer gpa.free(h);
    fillDetBf16(h, seed, scale);
    var dev = try DeviceBuffer.alloc(d, count * 2);
    errdefer dev.free();
    try dev.upload(0, std.mem.sliceAsBytes(h));
    return dev;
}

pub fn uploadF32(gpa: Allocator, d: *const Driver, count: usize, seed: u64, scale: f32) !DeviceBuffer {
    const h = try gpa.alloc(f32, count);
    defer gpa.free(h);
    fillDetF32(h, seed, scale);
    var dev = try DeviceBuffer.alloc(d, count * 4);
    errdefer dev.free();
    try dev.upload(0, std.mem.sliceAsBytes(h));
    return dev;
}

pub fn uploadU32(gpa: Allocator, d: *const Driver, count: usize, seed: u64) !DeviceBuffer {
    const h = try gpa.alloc(u32, count);
    defer gpa.free(h);
    fillDetU32(h, seed);
    var dev = try DeviceBuffer.alloc(d, count * 4);
    errdefer dev.free();
    try dev.upload(0, std.mem.sliceAsBytes(h));
    return dev;
}

fn verifyQmv(gpa: Allocator, d: *const Driver, s: Stream, base_f: Function, cand_f: Function, cl: cg.Day0LaunchSpec, key: cg.OpenKey, reps: usize) !sandbox.EvalOutcome {
    const k = @max(key.k, 64);
    const n = capNByBudget(key);
    const bits: u32 = if (key.bits > 0) key.bits else 4;
    const grp: u32 = if (key.group > 0) key.group else 64;
    const nw: usize = (@as(usize, k) * bits) / 32;
    const ng: usize = k / grp;
    var x = try uploadBf16(gpa, d, k, 0x101, 0.5);
    defer x.free();
    var w = try uploadU32(gpa, d, @as(usize, n) * nw, 0x102);
    defer w.free();
    var sc = try uploadBf16(gpa, d, @as(usize, n) * ng, 0x103, 0.05);
    defer sc.free();
    var bi = try uploadBf16(gpa, d, @as(usize, n) * ng, 0x104, 0.02);
    defer bi.free();
    var y = try DeviceBuffer.alloc(d, @as(usize, n) * 2);
    defer y.free();
    const ref_h = try gpa.alloc(u8, @as(usize, n) * 2);
    defer gpa.free(ref_h);
    const cand_h = try gpa.alloc(u8, @as(usize, n) * 2);
    defer gpa.free(cand_h);
    const args: dq.QmvArgs = .{ .n = n, .k = k, .bits = bits, .group = grp, .has_bias = 0 };
    const Runner = struct {
        s: Stream,
        x: u64,
        w: u64,
        sc: u64,
        bi: u64,
        y: DeviceBuffer,
        args: dq.QmvArgs,
        cand_h: abi.Function,
        cand_cols: u32,
        pub fn runExact(self: @This(), f: Function, sp: ls.LaunchSpec, dst: []u8) !void {
            try self.runTimed(f, sp, 1);
            try self.s.synchronize();
            try self.y.download(0, dst);
        }
        pub fn runTimed(self: @This(), f: Function, sp: ls.LaunchSpec, r: usize) !void {
            const blk = sp.resolveBlock(128, 1, 1);
            const cols: u32 = if (f.handle == self.cand_h) self.cand_cols else 1;
            const rows_per_blk = @max(1, (blk.x / 32) * cols);
            const grid: abi.Dim3 = .{ .x = (self.args.n + rows_per_blk - 1) / rows_per_blk };
            var la: launch.Args = .{};
            inline for (.{ self.x, self.w, self.sc, self.bi, @as(u64, 0), self.y.ptr, self.args }) |v| la.add(v);
            for (0..r) |_| try launch.launch(f, .{ .grid = grid, .block = blk, .shared = sp.smem_bytes }, self.s, &la);
        }
    };
    const runner: Runner = .{ .s = s, .x = x.ptr, .w = w.ptr, .sc = sc.ptr, .bi = bi.ptr, .y = y, .args = args, .cand_h = cand_f.handle, .cand_cols = cl.cols_per_warp };
    return sandbox.verifyAndBenchCuda(d, s, runner, base_f, .{}, cand_f, cl.base, ref_h, cand_h, reps);
}

fn verifyQmm(gpa: Allocator, d: *const Driver, s: Stream, base_f: Function, cand_f: Function, cl: cg.Day0LaunchSpec, key: cg.OpenKey, reps: usize) !sandbox.EvalOutcome {
    const m: u32 = 16;
    const k = @max(key.k, 64);
    const n = capNByBudget(key);
    const bits: u32 = if (key.bits > 0) key.bits else 4;
    const grp: u32 = if (key.group > 0) key.group else 64;
    const nw: usize = (@as(usize, k) * bits) / 32;
    const ng: usize = k / grp;
    var x = try uploadBf16(gpa, d, @as(usize, m) * k, 0x201, 0.5);
    defer x.free();
    var w = try uploadU32(gpa, d, @as(usize, n) * nw, 0x202);
    defer w.free();
    var sc = try uploadBf16(gpa, d, @as(usize, n) * ng, 0x203, 0.05);
    defer sc.free();
    var bi = try uploadBf16(gpa, d, @as(usize, n) * ng, 0x204, 0.02);
    defer bi.free();
    var y = try DeviceBuffer.alloc(d, @as(usize, m) * n * 2);
    defer y.free();
    const ref_h = try gpa.alloc(u8, @as(usize, m) * n * 2);
    defer gpa.free(ref_h);
    const cand_h = try gpa.alloc(u8, @as(usize, m) * n * 2);
    defer gpa.free(cand_h);
    const args: dq.QmmArgs = .{ .m = m, .n = n, .k = k, .bits = bits, .group = grp, .has_bias = 0 };
    const Runner = struct {
        s: Stream,
        x: u64,
        w: u64,
        sc: u64,
        bi: u64,
        y: DeviceBuffer,
        args: dq.QmmArgs,
        cand_h: abi.Function,
        cand_cols: u32,
        cand_tm: u32,
        pub fn runExact(self: @This(), f: Function, sp: ls.LaunchSpec, dst: []u8) !void {
            try self.runTimed(f, sp, 1);
            try self.s.synchronize();
            try self.y.download(0, dst);
        }
        pub fn runTimed(self: @This(), f: Function, sp: ls.LaunchSpec, r: usize) !void {
            const blk = sp.resolveBlock(128, 1, 1);
            const is_c = f.handle == self.cand_h;
            const cols: u32 = if (is_c) self.cand_cols else 1;
            const tm: u32 = if (is_c) self.cand_tm else 4;
            const cols_blk = @max(1, (blk.x / 32) * cols);
            const grid: abi.Dim3 = .{ .x = (self.args.n + cols_blk - 1) / cols_blk, .y = (self.args.m + tm - 1) / tm };
            var la: launch.Args = .{};
            inline for (.{ self.x, self.w, self.sc, self.bi, @as(u64, 0), self.y.ptr, self.args }) |v| la.add(v);
            for (0..r) |_| try launch.launch(f, .{ .grid = grid, .block = blk, .shared = sp.smem_bytes }, self.s, &la);
        }
    };
    const runner: Runner = .{ .s = s, .x = x.ptr, .w = w.ptr, .sc = sc.ptr, .bi = bi.ptr, .y = y, .args = args, .cand_h = cand_f.handle, .cand_cols = cl.cols_per_warp, .cand_tm = cl.tile_m };
    return sandbox.verifyAndBenchCuda(d, s, runner, base_f, .{}, cand_f, cl.base, ref_h, cand_h, reps);
}

fn verifyGemv(gpa: Allocator, d: *const Driver, s: Stream, base_f: Function, cand_f: Function, cl: cg.Day0LaunchSpec, key: cg.OpenKey, reps: usize) !sandbox.EvalOutcome {
    const k = @max(key.k, 64);
    const n = capNByBudget(key);
    var x = try uploadBf16(gpa, d, k, 0x301, 0.5);
    defer x.free();
    var w = try uploadBf16(gpa, d, @as(usize, n) * k, 0x302, 0.25);
    defer w.free();
    var y = try DeviceBuffer.alloc(d, @as(usize, n) * 2);
    defer y.free();
    const ref_h = try gpa.alloc(u8, @as(usize, n) * 2);
    defer gpa.free(ref_h);
    const cand_h = try gpa.alloc(u8, @as(usize, n) * 2);
    defer gpa.free(cand_h);
    const args: dk.GemvArgs = .{ .n = n, .k = k, .has_bias = 0 };
    const Runner = struct {
        s: Stream,
        x: u64,
        w: u64,
        y: DeviceBuffer,
        args: dk.GemvArgs,
        cand_h: abi.Function,
        cand_cols: u32,
        pub fn runExact(self: @This(), f: Function, sp: ls.LaunchSpec, dst: []u8) !void {
            try self.runTimed(f, sp, 1);
            try self.s.synchronize();
            try self.y.download(0, dst);
        }
        pub fn runTimed(self: @This(), f: Function, sp: ls.LaunchSpec, r: usize) !void {
            const blk = sp.resolveBlock(128, 1, 1);
            const cols: u32 = if (f.handle == self.cand_h) self.cand_cols else 1;
            const rows_blk = @max(1, (blk.x / 32) * cols);
            const grid: abi.Dim3 = .{ .x = (self.args.n + rows_blk - 1) / rows_blk };
            var la: launch.Args = .{};
            inline for (.{ self.x, self.w, @as(u64, 0), self.y.ptr, self.args }) |v| la.add(v);
            for (0..r) |_| try launch.launch(f, .{ .grid = grid, .block = blk, .shared = sp.smem_bytes }, self.s, &la);
        }
    };
    const runner: Runner = .{ .s = s, .x = x.ptr, .w = w.ptr, .y = y, .args = args, .cand_h = cand_f.handle, .cand_cols = cl.cols_per_warp };
    return sandbox.verifyAndBenchCuda(d, s, runner, base_f, .{}, cand_f, cl.base, ref_h, cand_h, reps);
}

fn verifyGemm(gpa: Allocator, d: *const Driver, s: Stream, base_f: Function, cand_f: Function, cl: cg.Day0LaunchSpec, key: cg.OpenKey, reps: usize) !sandbox.EvalOutcome {
    const m: u32 = 32;
    const k = @max(key.k, 64);
    const n = capNByBudget(key);
    var x = try uploadBf16(gpa, d, @as(usize, m) * k, 0x401, 0.5);
    defer x.free();
    var w = try uploadBf16(gpa, d, @as(usize, n) * k, 0x402, 0.25);
    defer w.free();
    var y = try DeviceBuffer.alloc(d, @as(usize, m) * n * 2);
    defer y.free();
    const ref_h = try gpa.alloc(u8, @as(usize, m) * n * 2);
    defer gpa.free(ref_h);
    const cand_h = try gpa.alloc(u8, @as(usize, m) * n * 2);
    defer gpa.free(cand_h);
    const args: dp.GemmArgs = .{ .m = m, .n = n, .k = k, .has_bias = 0 };
    const Runner = struct {
        s: Stream,
        x: u64,
        w: u64,
        y: DeviceBuffer,
        args: dp.GemmArgs,
        cand_h: abi.Function,
        tm: u32,
        tn: u32,
        pub fn runExact(self: @This(), f: Function, sp: ls.LaunchSpec, dst: []u8) !void {
            try self.runTimed(f, sp, 1);
            try self.s.synchronize();
            try self.y.download(0, dst);
        }
        pub fn runTimed(self: @This(), f: Function, sp: ls.LaunchSpec, r: usize) !void {
            const blk = sp.resolveBlock(128, 1, 1);
            const is_c = f.handle == self.cand_h;
            const tm: u32 = if (is_c) self.tm else 32;
            const tn: u32 = if (is_c) self.tn else 32;
            const grid: abi.Dim3 = .{ .x = (self.args.n + tn - 1) / tn, .y = (self.args.m + tm - 1) / tm };
            var la: launch.Args = .{};
            inline for (.{ self.x, self.w, @as(u64, 0), self.y.ptr, self.args }) |v| la.add(v);
            for (0..r) |_| try launch.launch(f, .{ .grid = grid, .block = blk, .shared = sp.smem_bytes }, self.s, &la);
        }
    };
    const runner: Runner = .{ .s = s, .x = x.ptr, .w = w.ptr, .y = y, .args = args, .cand_h = cand_f.handle, .tm = cl.tile_m, .tn = cl.tile_n };
    return sandbox.verifyAndBenchCuda(d, s, runner, base_f, .{}, cand_f, cl.base, ref_h, cand_h, reps);
}
