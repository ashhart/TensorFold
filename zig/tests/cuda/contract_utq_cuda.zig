//! UTQ CUDA projection, CPU-reference trellis parity, and row-invariance kernels under the contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const fast = @import("contract_utq_fast_cuda.zig");
const moe = @import("contract_utq_moe_cuda.zig");
const pe = @import("contract_utq_per_expert_cuda.zig");
const aux = @import("contract_utq_aux_cuda.zig");
const hcn = @import("contract_utq_hcn_cuda.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Dense = core.contract.dense.Dense;
const utq = core.utq;
const uc = cuda.utq.Backend(utq);

const gs64_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 32, .k = 128 },
    .{ .rows = 1, .n = 256, .k = 2048 },
    .{ .rows = 4, .n = 32, .k = 128 },
    .{ .rows = 8, .n = 4, .k = 2048 },
    .{ .rows = 2, .n = 32, .k = 4096 },
    .{ .rows = 32, .n = 64, .k = 128 },
};
const trellis_ref_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 128 },
    .{ .rows = 4, .n = 64, .k = 128 },
    .{ .rows = 2, .n = 64, .k = 4096 },
};
const dense_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 128 },
    .{ .rows = 4, .n = 64, .k = 128 },
    .{ .rows = 8, .n = 64, .k = 128 },
    .{ .rows = 9, .n = 64, .k = 128 },
    .{ .rows = 16, .n = 64, .k = 128 },
};

fn depthOf(s: c.Shape) usize {
    return s.k;
}

fn noSums(_: c.Shape) usize {
    return 0;
}

/// CPU reference decode of a TILE_32x8 cb0 r4 (2.0 bpw) word ring matching UtqTileLoader<4>.
pub fn decodeCb0R4Tile(tile_words: []const u32, lane: usize, lut: []const u8, scale: f64, dst_row: []f64) void {
    const b0: usize = 16 + 16 * lane + 2;
    const widx: usize = b0 >> 5;
    const off: u5 = @intCast(b0 & 31);
    const t0: u32 = tile_words[if (widx == 0) 15 else widx - 1];
    const t1: u32 = if (widx < 16) tile_words[widx] else 0;
    const lo32: u32 = if (off == 0) t0 else (t0 >> off) | (t1 << @intCast(32 - @as(u6, off)));
    const hi32: u32 = t1 >> off;
    const shifts = [_]u6{ 0, 2, 4, 6, 8, 10, 12, 14 };
    for (shifts, 0..) |sh, j| {
        const st16: u32 = if (sh + 16 <= 32)
            (lo32 >> @intCast(sh)) & 0xFFFF
        else if (sh >= 32)
            (hi32 >> @intCast(sh - 32)) & 0xFFFF
        else
            ((lo32 >> @intCast(sh)) | (hi32 << @intCast(32 - sh))) & 0xFFFF;
        const h: u32 = st16 *% 0x6B859E4D;
        const q: i8 = @bitCast(lut[h >> 25]);
        dst_row[j] = (@as(f64, @floatFromInt(q)) / 128.0) * scale;
    }
}

/// Apply packed 1-bit signs and orthonormal FWHT-128 in float64 to one BF16 input row.
pub fn rotateRowF64(x_bf16: []const u16, signs: []const u32, out_rot: []f64) !void {
    const signs_bytes = std.mem.sliceAsBytes(signs);
    for (x_bf16, 0..) |xb, k| {
        out_rot[k] = @as(f64, c.fromBf16(xb)) * utq.format.signsSignF64(signs_bytes, k);
    }
    try utq.format.fwht128BlocksF64(out_rot);
}

/// Fill BF16 inputs for a rotated kernel nonfinite gate so FWHT produces finite, NaN, +Inf, and -Inf cleanly.
pub fn fillRotatedNonfinite(x_bf16: []u16, rows: usize, k: usize, r: std.Random) void {
    for (0..rows) |row| {
        const dst = x_bf16[row * k ..][0..k];
        if (row == 1) {
            for (dst) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 2.0);
            dst[0] = 0x7fc1;
        } else if (row == 2) {
            @memset(dst, 0);
            dst[0] = 0x7f80;
        } else if (row == 3) {
            @memset(dst, 0);
            dst[0] = 0xff80;
        } else {
            for (dst) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 2.0);
        }
    }
}

pub const Gs64Case = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    kernels: *const uc.Kernels,
    d: ?Dense = null,
    w_ptr: u64 = 0,
    s_ptr: u64 = 0,
    x_ptr: u64 = 0,
    p_ptr: u64 = 0,
    p_len: usize = 0,
    out_ptr: u64 = 0,

    pub fn deinit(self: *Gs64Case) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(Gs64Case);

    pub fn kernel(self: *Gs64Case) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .f32,
                .depth = depthOf,
                .out = .bf16,
                .nan = .propagate,
                .served = &gs64_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *Gs64Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 64 != 0) return false;
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        d.fillX(fill, seed, 2);
        const wk = shape.n * shape.k;
        const groups = shape.k / 64;
        const sk = shape.n * groups;
        const host_w = try a.alloc(i8, wk);
        defer a.free(host_w);
        const host_s = try a.alloc(f16, sk);
        defer a.free(host_s);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545143);
        const r = prng.random();
        if (fill == .stress) {
            @memset(host_s, @as(f16, 1.0));
            const half = shape.k / 2;
            for (0..shape.n) |col| {
                for (0..shape.k) |kk| {
                    const idx = if (kk < half) kk else kk - half;
                    const mag: i8 = @intCast(1 + (idx * 7 + col) % 6);
                    const w: i8 = if (kk < half) mag else -mag;
                    host_w[col * shape.k + kk] = w;
                    d.w[col * shape.k + kk] = @floatFromInt(w);
                }
            }
        } else {
            for (host_s) |*v| v.* = @floatCast(0.01 + r.float(f32) * 0.05);
            for (0..shape.n) |col| {
                for (0..shape.k) |kk| {
                    const mag: i8 = r.intRangeAtMost(i8, 1, 120);
                    const w: i8 = if (r.boolean()) mag else -mag;
                    host_w[col * shape.k + kk] = w;
                    const sc: f64 = @floatCast(host_s[col * groups + kk / 64]);
                    d.w[col * shape.k + kk] = @as(f64, @floatFromInt(w)) * sc;
                }
            }
        }
        self.w_ptr = try self.rig.input(std.mem.sliceAsBytes(host_w));
        self.s_ptr = try self.rig.input(std.mem.sliceAsBytes(host_s));
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(d.x));
        const plan = try cuda.utq.gs64Plan(@intCast(shape.rows), @intCast(shape.n), @intCast(shape.k));
        self.p_len = @max(plan.partial_bytes, 64);
        self.p_ptr = try self.rig.scratch(self.p_len);
        self.out_ptr = try self.rig.output(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *Gs64Case) !void {
        const sh = self.d.?.shape;
        const k: u32 = @intCast(if (self.control and sh.k > 64) sh.k - 64 else sh.k);
        try self.kernels.launchInt8Gs64Bf16(self.rig.s, self.w_ptr, self.s_ptr, self.x_ptr, self.out_ptr, self.p_ptr, self.p_len, @intCast(sh.rows), @intCast(sh.n), k);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Gs64Case) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *Gs64Case, want: []f64, mag: []f64) !void {
        return self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *Gs64Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.d.?.simulate(acc, order, out);
    }
};

pub const TrellisCpuRefCase = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    kernels: *const uc.Kernels,
    lut_ptr: u64,
    d: ?Dense = null,
    w_ptr: u64 = 0,
    s_ptr: u64 = 0,
    bad_s_ptr: u64 = 0,
    x_ptr: u64 = 0,
    p_ptr: u64 = 0,
    out_ptr: u64 = 0,

    pub fn deinit(self: *TrellisCpuRefCase) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(TrellisCpuRefCase);

    pub fn kernel(self: *TrellisCpuRefCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .f32,
                .depth = depthOf,
                .out = .bf16,
                .nan = .propagate,
                .served = &trellis_ref_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *TrellisCpuRefCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n % 32 != 0 or shape.k % 128 != 0) return false;
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        d.fillX(fill, seed, 1);
        const n_rt = shape.n / 32;
        const n_cb = shape.k / 8;
        const words = try a.alloc(u32, n_rt * n_cb * 16);
        defer a.free(words);
        const scales = try a.alloc(f32, shape.n);
        defer a.free(scales);
        const bad_scales = try a.alloc(f32, shape.n);
        defer a.free(bad_scales);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545145);
        const r = prng.random();
        if (fill == .stress) {
            @memset(words, 0xFFFF_FFFF);
            @memset(scales, 128.0);
            for (0..shape.rows) |row| {
                for (shape.k / 2..shape.k) |kk| {
                    d.x[row * shape.k + kk] = c.toBf16(-c.fromBf16(d.x[row * shape.k + kk]));
                }
            }
        } else if (fill == .nonfinite) {
            @memset(words, 0xFFFF_FFFF);
            for (scales) |*v| v.* = if (r.boolean()) 0.04 else -0.04;
        } else {
            for (words) |*v| v.* = r.int(u32);
            for (scales) |*v| v.* = 0.02 + r.float(f32) * 0.04;
        }
        for (bad_scales, scales) |*b, s| b.* = s * 1.25;
        const lut = utq.luts.canonical_blob[utq.CodebookId.gauss128_i8.offset()..][0..128];
        for (0..n_rt) |rt| {
            for (0..n_cb) |cb| {
                const tile = words[(rt * n_cb + cb) * 16 ..][0..16];
                for (0..32) |lane| {
                    const row = rt * 32 + lane;
                    decodeCb0R4Tile(tile, lane, lut, @floatCast(scales[row]), d.w[row * shape.k + cb * 8 ..][0..8]);
                }
            }
        }
        self.w_ptr = try self.rig.input(std.mem.sliceAsBytes(words));
        self.s_ptr = try self.rig.input(std.mem.sliceAsBytes(scales));
        self.bad_s_ptr = try self.rig.input(std.mem.sliceAsBytes(bad_scales));
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(d.x));
        const split = uc.pickSplitK(@intCast(shape.n), @intCast(shape.k));
        self.p_ptr = try self.rig.scratch(shape.rows * shape.n * split * @sizeOf(f32));
        self.out_ptr = try self.rig.output(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *TrellisCpuRefCase) !void {
        const sh = self.d.?.shape;
        const w: uc.DenseWeight = .{
            .words = self.w_ptr,
            .scales = if (self.control) self.bad_s_ptr else self.s_ptr,
            .signs = 0,
            .lut_i8 = self.lut_ptr + utq.CodebookId.gauss128_i8.offset(),
            .n = @intCast(sh.n),
            .k = @intCast(sh.k),
            .eff_n = @intCast(sh.n),
            .eff_k = @intCast(sh.k),
            .bpw_x2 = 4,
            .codebook = .gauss128_i8,
            .num_experts = 1,
            .signs_shared = true,
        };
        try self.kernels.launchDense(self.rig.s, w, self.x_ptr, self.p_ptr, self.out_ptr, @intCast(sh.rows));
        try self.rig.s.synchronize();
    }

    pub fn count(self: *TrellisCpuRefCase) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *TrellisCpuRefCase, want: []f64, mag: []f64) !void {
        return self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *TrellisCpuRefCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.d.?.simulate(acc, order, out);
    }
};

pub const DenseRowInvCase = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    kernels: *const uc.Kernels,
    lut_ptr: u64,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    w_ptr: u64 = 0,
    s_ptr: u64 = 0,
    x_ptr: u64 = 0,
    x_bad_ptr: u64 = 0,
    p_ptr: u64 = 0,
    out_ptr: u64 = 0,
    out_len: usize = 0,
    base_ptr: u64 = 0,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *DenseRowInvCase) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    const vt = g.hooks(DenseRowInvCase);

    pub fn kernel(self: *DenseRowInvCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "multi-row M=1..16 dec1 matches per-row M=1 byte for byte" },
                .replaces = "row-by-row utq_dense_dec_cb0_r4_b1 at M=1",
                .served = &dense_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *DenseRowInvCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n % 32 != 0 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545144);
        const r = prng.random();
        const words = try a.alloc(u32, (shape.n / 32) * (shape.k / 8) * 16);
        defer a.free(words);
        for (words) |*v| v.* = r.int(u32);
        const scales = try a.alloc(f32, shape.n);
        defer a.free(scales);
        for (scales) |*v| v.* = 0.02 + r.float(f32) * 0.04;
        const x = try a.alloc(u16, shape.rows * shape.k);
        defer a.free(x);
        for (x) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 2.0);
        if (fill == .nonfinite) x[shape.k * (shape.rows - 1) + 3] = 0x7fc1;
        const x_bad = try a.dupe(u16, x);
        defer a.free(x_bad);
        if (shape.rows > 1) @memcpy(x_bad[0..shape.k], x[shape.k .. 2 * shape.k]);
        self.w_ptr = try self.rig.input(std.mem.sliceAsBytes(words));
        self.s_ptr = try self.rig.input(std.mem.sliceAsBytes(scales));
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(x));
        self.x_bad_ptr = try self.rig.input(std.mem.sliceAsBytes(x_bad));
        const split = uc.pickSplitK(@intCast(shape.n), @intCast(shape.k));
        self.p_ptr = try self.rig.scratch(shape.rows * shape.n * split * @sizeOf(f32));
        self.out_len = shape.rows * shape.n * 2;
        self.out_ptr = try self.rig.output(self.out_len);
        self.base_ptr = try self.rig.scratch(self.out_len);
        return true;
    }

    fn weight(self: *const DenseRowInvCase) uc.DenseWeight {
        return .{
            .words = self.w_ptr,
            .scales = self.s_ptr,
            .signs = 0,
            .lut_i8 = self.lut_ptr + utq.CodebookId.gauss128_i8.offset(),
            .n = @intCast(self.shape.n),
            .k = @intCast(self.shape.k),
            .eff_n = @intCast(self.shape.n),
            .eff_k = @intCast(self.shape.k),
            .bpw_x2 = 4,
            .codebook = .gauss128_i8,
            .num_experts = 1,
            .signs_shared = true,
        };
    }

    pub fn run(self: *DenseRowInvCase) !void {
        const x_in = if (self.control and self.shape.rows > 1) self.x_bad_ptr else self.x_ptr;
        try self.kernels.launchDense(self.rig.s, self.weight(), x_in, self.p_ptr, self.out_ptr, @intCast(self.shape.rows));
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *DenseRowInvCase) ![]const u8 {
        const w = self.weight();
        for (0..self.shape.rows) |row| {
            try self.kernels.launchDense(self.rig.s, w, self.x_ptr + row * self.shape.k * 2, self.p_ptr, self.base_ptr + row * self.shape.n * 2, 1);
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base_ptr, self.out_len);
    }

    pub fn check(self: *DenseRowInvCase, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.replaced();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "batch output differs from M=1 at byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
    }

    pub fn count(self: *DenseRowInvCase) usize {
        return self.out_len;
    }

    pub fn reference(_: *DenseRowInvCase, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

pub const Suite = struct {
    prefill: @import("contract_utq_prefill_cuda.zig").Cases = .{},
    accel: ?@import("contract_utq_batch_cuda.zig").AccelCases = null,
    kernels: uc.Kernels,
    hc_mod: cuda.Module,
    proj_mod: cuda.Module,
    lut_buf: cuda.DeviceBuffer,
    gs64: [2]Gs64Case = undefined,
    trellis_ref: [2]TrellisCpuRefCase = undefined,
    dense: [2]DenseRowInvCase = undefined,
    prefill_tc: [2]fast.FastPrefillCpuRefCase = undefined,
    prefill_deq: [2]fast.FastPrefillCpuRefCase = undefined,
    prefill_inv: [2]aux.PrefillRowInvCase = undefined,
    fast_rot_ref: [2]fast.FastRotCpuRefCase = undefined,
    fast_rot: [2]fast.FastRotRowInvCase = undefined,
    fast_moe_ref: [2]moe.FastMoeCpuRefCase = undefined,
    fast_moe: [2]moe.FastMoeRowInvCase = undefined,
    pe_decode: [2]pe.PerExpertCpuRefCase = undefined,
    pe_prefill: [2]pe.PerExpertCpuRefCase = undefined,
    bf16_pair: [4]aux.Bf16PairCpuRefCase = undefined,
    route_parity: [2]aux.RouteRankedParityCase = undefined,
    mix_parity: [2]aux.MixParityCase = undefined,
    hcn_down: [2]hcn.HcnDownInjGs64Case = undefined,
    hcn_up: [2]hcn.HcnUpMixGs64Case = undefined,
    stream: cuda.Stream,

    pub fn create(a: std.mem.Allocator, gpu: tc.Gpu, stream: cuda.Stream, out: *std.ArrayList(g.Kernel)) !*Suite {
        const self = try a.create(Suite);
        errdefer a.destroy(self);
        var kernels = try uc.Kernels.load(gpu.d);
        errdefer kernels.unload();
        var hc_mod = try cuda.Module.load(gpu.d, cuda.kernels.qwen4_hc);
        errdefer hc_mod.unload();
        var proj_mod = try cuda.Module.load(gpu.d, cuda.kernels.qwen4_projection);
        errdefer proj_mod.unload();
        var lut_buf = try cuda.DeviceBuffer.alloc(gpu.d, utq.luts.canonical_blob.len);
        errdefer lut_buf.free();
        try lut_buf.upload(0, utq.luts.canonical_blob);
        self.* = .{ .kernels = kernels, .hc_mod = hc_mod, .proj_mod = proj_mod, .lut_buf = lut_buf, .stream = stream };
        try self.kernels.loadDecodeAccelerators();
        const has_accel = cuda.utq.supportsDecodeAccelerators(try gpu.d.currentCapability());
        const q4_route = try self.hc_mod.function("q4_route_ranked");
        const q4_mix = try self.hc_mod.function("q4_mix_exl3");
        const utq_mix = try self.kernels.mod.function("utq_qwen4_mix");
        const hcn_down_fn = try self.proj_mod.function("tf_qwen4_hcn_downinj_gs64_m1");
        const hcn_up_fn = try self.proj_mod.function("tf_qwen4_hcn_upmix_gs64_m1");
        const rig: rig_.Rig = .{ .gpu = gpu, .s = stream };
        self.gs64 = .{
            .{ .rig = rig, .name = "utq utq_int8_gs64_bf16", .kernels = &self.kernels },
            .{ .rig = rig, .name = "control: utq_int8_gs64_bf16 drops last group", .control = true, .kernels = &self.kernels },
        };
        self.trellis_ref = .{
            .{ .rig = rig, .name = "utq utq_dense_dec_cb0_r4_b1 cpu-ref", .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
            .{ .rig = rig, .name = "control: utq_dense_dec_cb0_r4_b1 wrong scale", .control = true, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
        };
        self.dense = .{
            .{ .rig = rig, .name = "utq utq_dense_dec_cb0_r4_b1 row-invariant", .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
            .{ .rig = rig, .name = "control: utq_dense_dec_cb0_r4_b1 wrong row", .control = true, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
        };
        self.prefill_tc = .{
            .{ .rig = rig, .name = "utq utq_pre_bf16_cb0_r4 cpu-ref", .mode = .tc, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
            .{ .rig = rig, .name = "control: utq_pre_bf16_cb0_r4 wrong scale", .mode = .tc, .control = true, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
        };
        self.prefill_deq = .{
            .{ .rig = rig, .name = "utq utq_deq_bf16_cb0_r4 + bf16_gemm cpu-ref", .mode = .deq, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
            .{ .rig = rig, .name = "control: utq_deq_bf16_cb0_r4 wrong scale", .mode = .deq, .control = true, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
        };
        self.prefill_inv = .{
            .{ .rig = rig, .name = "utq utq_pre_bf16+deq_gemm_cb0_r4 row-invariant", .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
            .{ .rig = rig, .name = "control: utq_pre_bf16+deq_gemm_cb0_r4 wrong row", .control = true, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
        };
        self.fast_rot_ref = .{
            .{ .rig = rig, .name = "utq utq_dense_rot1+rot2_cb0_r4_b1 cpu-ref", .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
            .{ .rig = rig, .name = "control: utq_dense_rot1+rot2_cb0_r4_b1 wrong scale", .control = true, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
        };
        self.fast_rot = .{
            .{ .rig = rig, .name = "utq utq_dense_rot1_cb0_r4_b1 row-invariant", .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
            .{ .rig = rig, .name = "control: utq_dense_rot1_cb0_r4_b1 wrong row", .control = true, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
        };
        self.fast_moe_ref = .{
            .{ .rig = rig, .name = "utq utq_moe_gu+down_cb0_r4_b1 cpu-ref", .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
            .{ .rig = rig, .name = "control: utq_moe_gu+down_cb0_r4_b1 wrong scale", .control = true, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
        };
        self.fast_moe = .{
            .{ .rig = rig, .name = "utq utq_moe_gu+down_cb0_r4_b1 row-invariant", .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
            .{ .rig = rig, .name = "control: utq_moe_gu+down_cb0_r4_b1 wrong row", .control = true, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
        };
        self.pe_decode = .{
            .{ .rig = rig, .name = "utq utq_dec_sk per-expert K=2..5 mixed-cb cpu-ref", .mode = .decode, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
            .{ .rig = rig, .name = "control: utq_dec_sk per-expert wrong scale", .mode = .decode, .control = true, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
        };
        self.pe_prefill = .{
            .{ .rig = rig, .name = "utq utq_pre_bf16 per-expert K=2..5 mixed-cb cpu-ref", .mode = .prefill, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
            .{ .rig = rig, .name = "control: utq_pre_bf16 per-expert wrong scale", .mode = .prefill, .control = true, .kernels = &self.kernels, .lut_ptr = self.lut_buf.ptr },
        };
        self.bf16_pair = .{
            .{ .rig = rig, .name = "utq utq_bf16_pair_m1 cpu-ref", .kernels = &self.kernels },
            .{ .rig = rig, .name = "control: utq_bf16_pair_m1 wrong weight", .control = true, .kernels = &self.kernels },
            .{ .rig = rig, .name = "utq utq_bf16_pair_m8", .reuse_rows = true, .kernels = &self.kernels },
            .{ .rig = rig, .name = "control: utq_bf16_pair_m8 wrong weight", .reuse_rows = true, .control = true, .kernels = &self.kernels },
        };
        self.route_parity = .{
            .{ .rig = rig, .name = "utq utq_route_ranked", .utq_fn = self.kernels.fast.route_ranked, .ref_fn = q4_route },
            .{ .rig = rig, .name = "control: utq_route_ranked mutated logit", .control = true, .utq_fn = self.kernels.fast.route_ranked, .ref_fn = q4_route },
        };
        self.mix_parity = .{
            .{ .rig = rig, .name = "utq utq_qwen4_mix", .utq_fn = utq_mix, .ref_fn = q4_mix },
            .{ .rig = rig, .name = "control: utq_qwen4_mix mutated gate", .control = true, .utq_fn = utq_mix, .ref_fn = q4_mix },
        };
        self.hcn_down = .{
            .{ .rig = rig, .name = "utq tf_qwen4_hcn_downinj_gs64_m1 cpu-ref", .fn_down = hcn_down_fn },
            .{ .rig = rig, .name = "control: utq tf_qwen4_hcn_downinj_gs64_m1 wrong scale", .control = true, .fn_down = hcn_down_fn },
        };
        self.hcn_up = .{
            .{ .rig = rig, .name = "utq tf_qwen4_hcn_upmix_gs64_m1 cpu-ref", .fn_up = hcn_up_fn },
            .{ .rig = rig, .name = "control: utq tf_qwen4_hcn_upmix_gs64_m1 wrong scale", .control = true, .fn_up = hcn_up_fn },
        };
        inline for (.{ "gs64", "trellis_ref", "dense", "prefill_tc", "prefill_deq", "prefill_inv", "fast_rot_ref", "fast_rot", "fast_moe_ref", "fast_moe", "pe_decode", "pe_prefill", "bf16_pair", "route_parity", "mix_parity", "hcn_down", "hcn_up" }) |f| {
            for (&@field(self, f)) |*case| try out.append(a, case.kernel());
        }
        try self.prefill.append(a, out, rig, &self.kernels, self.lut_buf.ptr);
        if (has_accel) {
            const f = self.kernels.fast;
            if (self.kernels.mixed_lookup == null or self.kernels.mixed_grouped == null or
                f.batch2 == null or f.batch4 == null or f.batch4_w8 == null or f.batch8 == null)
                return error.MissingKernelSymbol;
            self.accel = .{};
            try self.accel.?.append(a, out, rig, &self.kernels, self.lut_buf.ptr);
        }
        return self;
    }

    pub fn destroy(self: *Suite, a: std.mem.Allocator) void {
        self.stream.synchronize() catch return;
        inline for (.{ "gs64", "trellis_ref", "dense", "prefill_tc", "prefill_deq", "prefill_inv", "fast_rot_ref", "fast_rot", "fast_moe_ref", "fast_moe", "pe_decode", "pe_prefill", "bf16_pair", "route_parity", "mix_parity", "hcn_down", "hcn_up" }) |f| {
            for (&@field(self, f)) |*case| case.deinit();
        }
        self.prefill.deinit();
        if (self.accel) |*cases| cases.deinit();
        self.lut_buf.free();
        self.proj_mod.unload();
        self.hc_mod.unload();
        self.kernels.unload();
        a.destroy(self);
    }
};
