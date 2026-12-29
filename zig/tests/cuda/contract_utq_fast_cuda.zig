//! Fast UTQ CUDA prefill (TC + dequant GEMM), inline-Hadamard dense, and slabbed row-invariance contracts.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const base = @import("contract_utq_cuda.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Dense = core.contract.dense.Dense;
const utq = core.utq;
const uc = cuda.utq.Backend(utq);

const prefill_tc_shapes = [_]c.Shape{
    .{ .rows = 16, .n = 128, .k = 128 },
    .{ .rows = 64, .n = 128, .k = 256 },
    .{ .rows = 4, .n = 128, .k = 4096 },
};
const prefill_deq_shapes = [_]c.Shape{
    .{ .rows = 32, .n = 128, .k = 128 },
    .{ .rows = 64, .n = 128, .k = 256 },
    .{ .rows = 128, .n = 128, .k = 256 },
    .{ .rows = 4, .n = 128, .k = 4096 },
};
const fast_rot_ref_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 128 },
    .{ .rows = 4, .n = 64, .k = 2048 },
    .{ .rows = 2, .n = 8192, .k = 2048 },
    .{ .rows = 1, .n = 64, .k = 4096 },
};
const fast_rot_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 128 },
    .{ .rows = 4, .n = 64, .k = 2048 },
    .{ .rows = 8, .n = 64, .k = 2048 },
    .{ .rows = 9, .n = 64, .k = 2048 },
    .{ .rows = 16, .n = 64, .k = 2048 },
    .{ .rows = 17, .n = 64, .k = 2048 },
    .{ .rows = 64, .n = 64, .k = 2048 },
};

fn depthOf(s: c.Shape) usize {
    return s.k;
}

fn noSums(_: c.Shape) usize {
    return 0;
}

pub const FastPrefillCpuRefCase = struct {
    pub const Mode = enum { tc, deq };
    rig: rig_.Rig,
    name: []const u8,
    mode: Mode,
    control: bool = false,
    kernels: *const uc.Kernels,
    lut_ptr: u64,
    d: ?Dense = null,
    w_ptr: u64 = 0,
    s_ptr: u64 = 0,
    bad_s_ptr: u64 = 0,
    x_ptr: u64 = 0,
    deq_ptr: u64 = 0,
    out_ptr: u64 = 0,

    pub fn deinit(self: *FastPrefillCpuRefCase) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(FastPrefillCpuRefCase);

    pub fn kernel(self: *FastPrefillCpuRefCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .f32,
                .depth = depthOf,
                .out = .bf16,
                .nan = .propagate,
                .served = if (self.mode == .tc) &prefill_tc_shapes else &prefill_deq_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *FastPrefillCpuRefCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n % 32 != 0 or shape.k % 128 != 0) return false;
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
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545147);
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
                    base.decodeCb0R4Tile(tile, lane, lut, @floatCast(scales[row]), d.w[row * shape.k + cb * 8 ..][0..8]);
                }
            }
        }
        self.w_ptr = try self.rig.input(std.mem.sliceAsBytes(words));
        self.s_ptr = try self.rig.input(std.mem.sliceAsBytes(scales));
        self.bad_s_ptr = try self.rig.input(std.mem.sliceAsBytes(bad_scales));
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(d.x));
        self.deq_ptr = try self.rig.scratch(shape.n * shape.k * 2);
        self.out_ptr = try self.rig.output(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *FastPrefillCpuRefCase) !void {
        const sh = self.d.?.shape;
        const sc = if (self.control) self.bad_s_ptr else self.s_ptr;
        const lut = self.lut_ptr + utq.CodebookId.gauss128_i8.offset();
        const rows: u32 = @intCast(sh.rows);
        const n: u32 = @intCast(sh.n);
        const k: u32 = @intCast(sh.k);
        if (self.mode == .tc) {
            try self.kernels.launchPrefillBf16(self.rig.s, .gauss128_i8, 4, self.w_ptr, sc, self.x_ptr, 0, 0, lut, n, k, (rows + 63) / 64, self.out_ptr, rows, 0, 0);
        } else {
            const idx = uc.pairIndex(.gauss128_i8, 4).?;
            var da: cuda.Args = .{};
            inline for (.{ self.w_ptr, @as(u64, 0), lut, self.deq_ptr, @as(u32, 0), n, k }) |v| da.add(v);
            try cuda.launch.launch(self.kernels.deq_bf16[idx], .{ .grid = .{ .x = k >> 7, .y = n >> 5 }, .block = .{ .x = 128 } }, self.rig.s, &da);
            try self.kernels.launchBf16Gemm(self.rig.s, self.x_ptr, self.deq_ptr, sc, self.out_ptr, rows, n, k, n, 0);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *FastPrefillCpuRefCase) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *FastPrefillCpuRefCase, want: []f64, mag: []f64) !void {
        return self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *FastPrefillCpuRefCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.d.?.simulate(acc, order, out);
    }
};

/// Float64 CPU-ref check for inline-Hadamard utq_dense_rot1 (n=64) and utq_dense_rot2 (n=8192 -> n_rt=256).
pub const FastRotCpuRefCase = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    kernels: *const uc.Kernels,
    lut_ptr: u64,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    w_f64: []f64 = &.{},
    x_rot_f64: []f64 = &.{},
    w_ptr: u64 = 0,
    s_ptr: u64 = 0,
    bad_s_ptr: u64 = 0,
    signs_ptr: u64 = 0,
    x_ptr: u64 = 0,
    p_ptr: u64 = 0,
    out_ptr: u64 = 0,

    pub fn deinit(self: *FastRotCpuRefCase) void {
        const a = self.rig.gpu.gpa;
        if (self.w_f64.len > 0) a.free(self.w_f64);
        if (self.x_rot_f64.len > 0) a.free(self.x_rot_f64);
        self.w_f64 = &.{};
        self.x_rot_f64 = &.{};
        self.rig.deinit();
    }

    const vt = g.hooks(FastRotCpuRefCase);

    pub fn kernel(self: *FastRotCpuRefCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .f32,
                .depth = depthOf,
                .ops = 16,
                .out = .bf16,
                .nan = .propagate,
                .served = &fast_rot_ref_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *FastRotCpuRefCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n % 32 != 0 or shape.k % 128 != 0 or shape.k > 4096) return false;
        const a = self.rig.gpu.gpa;
        if (self.w_f64.len > 0) a.free(self.w_f64);
        if (self.x_rot_f64.len > 0) a.free(self.x_rot_f64);
        self.w_f64 = &.{};
        self.x_rot_f64 = &.{};
        self.rig.reset();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545152);
        const r = prng.random();
        const n_rt = shape.n / 32;
        const n_cb = shape.k / 8;
        const words = try a.alloc(u32, n_rt * n_cb * 16);
        defer a.free(words);
        const scales = try a.alloc(f32, shape.n);
        defer a.free(scales);
        const bad_scales = try a.alloc(f32, shape.n);
        defer a.free(bad_scales);
        const signs = try a.alloc(u32, shape.k / 32);
        defer a.free(signs);
        const x = try a.alloc(u16, shape.rows * shape.k);
        defer a.free(x);
        if (fill == .stress) {
            @memset(words, 0xFFFF_FFFF);
            @memset(scales, 128.0);
            @memset(signs, 0);
            const half_blks = (shape.k / 128) / 2;
            for (0..shape.rows) |row| {
                for (0..shape.k) |kk| {
                    const blk = kk / 128;
                    const pos = kk % 128;
                    const p = if (blk < half_blks) blk else blk - half_blks;
                    const m: f32 = @floatFromInt(1 + (p * 7) % 16);
                    const v: f32 = if (pos == 0) (if (blk < half_blks) 16.0 * m else -(16.0 * m + (if (p == 0) @as(f32, 0.125) else 0.0))) else 0.0;
                    x[row * shape.k + kk] = c.toBf16(v);
                }
            }
        } else if (fill == .nonfinite) {
            @memset(words, 0xFFFF_FFFF);
            for (scales) |*v| v.* = if (r.boolean()) 0.04 else -0.04;
            @memset(signs, 0);
            base.fillRotatedNonfinite(x, shape.rows, shape.k, r);
        } else {
            for (words) |*v| v.* = r.int(u32);
            for (scales) |*v| v.* = 0.02 + r.float(f32) * 0.04;
            for (signs) |*v| v.* = r.int(u32);
            for (x) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 2.0);
        }
        for (bad_scales, scales) |*b, s| b.* = s * 1.25;
        self.w_f64 = try a.alloc(f64, shape.n * shape.k);
        const lut = utq.luts.canonical_blob[utq.CodebookId.gauss128_i8.offset()..][0..128];
        for (0..n_rt) |rt| {
            for (0..n_cb) |cb| {
                const tile = words[(rt * n_cb + cb) * 16 ..][0..16];
                for (0..32) |lane| {
                    const row = rt * 32 + lane;
                    base.decodeCb0R4Tile(tile, lane, lut, @floatCast(scales[row]), self.w_f64[row * shape.k + cb * 8 ..][0..8]);
                }
            }
        }
        self.x_rot_f64 = try a.alloc(f64, shape.rows * shape.k);
        for (0..shape.rows) |row| {
            const dst = self.x_rot_f64[row * shape.k ..][0..shape.k];
            try base.rotateRowF64(x[row * shape.k ..][0..shape.k], signs, dst);
            // Match utq_rot_slice_to_smem's BF16 shared-memory rounding point.
            for (dst) |*v| v.* = @floatCast(c.fromBf16(c.toBf16(@floatCast(v.*))));
        }
        self.w_ptr = try self.rig.input(std.mem.sliceAsBytes(words));
        self.s_ptr = try self.rig.input(std.mem.sliceAsBytes(scales));
        self.bad_s_ptr = try self.rig.input(std.mem.sliceAsBytes(bad_scales));
        self.signs_ptr = try self.rig.input(std.mem.sliceAsBytes(signs));
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(x));
        const split = @TypeOf(self.kernels.fast).pickDenseM1SplitK(@intCast(n_rt), @intCast(shape.k));
        self.p_ptr = try self.rig.scratch(@max(shape.rows * shape.n * split * @sizeOf(f32), 64));
        self.out_ptr = try self.rig.output(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *FastRotCpuRefCase) !void {
        const w: uc.DenseWeight = .{
            .words = self.w_ptr,
            .scales = if (self.control) self.bad_s_ptr else self.s_ptr,
            .signs = self.signs_ptr,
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
        try self.kernels.fast.launchFusedDenseRotM1(self.kernels.dense_splitk_reduce, self.rig.s, &.{w}, &.{0}, w.n, self.x_ptr, self.p_ptr, self.out_ptr, @intCast(self.shape.rows));
        try self.rig.s.synchronize();
    }

    pub fn count(self: *FastRotCpuRefCase) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *FastRotCpuRefCase, want: []f64, mag: []f64) !void {
        for (0..self.shape.rows) |row| {
            const xr = self.x_rot_f64[row * self.shape.k ..][0..self.shape.k];
            for (0..self.shape.n) |col| {
                const wr = self.w_f64[col * self.shape.k ..][0..self.shape.k];
                var sum: f64 = 0;
                var m: f64 = 0;
                for (xr, wr) |xv, wv| {
                    const p = xv * wv;
                    sum += p;
                    m += @abs(p);
                }
                want[row * self.shape.n + col] = sum;
                mag[row * self.shape.n + col] = m;
            }
        }
    }

    pub fn simulate(self: *FastRotCpuRefCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.rig.gpu.gpa;
        const terms = try a.alloc(f64, self.shape.k);
        defer a.free(terms);
        for (0..self.shape.rows) |row| {
            const xr = self.x_rot_f64[row * self.shape.k ..][0..self.shape.k];
            for (0..self.shape.n) |col| {
                const wr = self.w_f64[col * self.shape.k ..][0..self.shape.k];
                for (terms, xr, wr) |*dst, xv, wv| dst.* = xv * wv;
                out[row * self.shape.n + col] = core.contract.rows.sumIn(acc, order, terms);
            }
        }
    }
};

pub const FastRotRowInvCase = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    kernels: *const uc.Kernels,
    lut_ptr: u64,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    w_ptr: u64 = 0,
    s_ptr: u64 = 0,
    signs_ptr: u64 = 0,
    x_ptr: u64 = 0,
    x_bad_ptr: u64 = 0,
    p_ptr: u64 = 0,
    out_ptr: u64 = 0,
    out_len: usize = 0,
    base_ptr: u64 = 0,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *FastRotRowInvCase) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    const vt = g.hooks(FastRotRowInvCase);

    pub fn kernel(self: *FastRotRowInvCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "multi-row M=1..16 and slabbed verify M=17..64 rot1 match per-row M=1 byte for byte" },
                .replaces = "row-by-row utq_dense_rot1_cb0_r4_b1 at M=1",
                .served = &fast_rot_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *FastRotRowInvCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 64 or shape.n % 32 != 0 or shape.k % 128 != 0 or shape.k > 4096) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545148);
        const r = prng.random();
        const words = try a.alloc(u32, (shape.n / 32) * (shape.k / 8) * 16);
        defer a.free(words);
        for (words) |*v| v.* = r.int(u32);
        const scales = try a.alloc(f32, shape.n);
        defer a.free(scales);
        for (scales) |*v| v.* = 0.02 + r.float(f32) * 0.04;
        const signs = try a.alloc(u32, shape.k / 32);
        defer a.free(signs);
        for (signs) |*v| v.* = r.int(u32);
        const x = try a.alloc(u16, shape.rows * shape.k);
        defer a.free(x);
        for (x) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 2.0);
        if (fill == .nonfinite) x[shape.k * (shape.rows - 1) + 3] = 0x7fc1;
        const x_bad = try a.dupe(u16, x);
        defer a.free(x_bad);
        if (shape.rows > 1) @memcpy(x_bad[0..shape.k], x[shape.k .. 2 * shape.k]);
        self.w_ptr = try self.rig.input(std.mem.sliceAsBytes(words));
        self.s_ptr = try self.rig.input(std.mem.sliceAsBytes(scales));
        self.signs_ptr = try self.rig.input(std.mem.sliceAsBytes(signs));
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(x));
        self.x_bad_ptr = try self.rig.input(std.mem.sliceAsBytes(x_bad));
        const split = @TypeOf(self.kernels.fast).pickDenseM1SplitK(@intCast(shape.n / 32), @intCast(shape.k));
        self.p_ptr = try self.rig.scratch(@max(@min(shape.rows, 16) * shape.n * split * @sizeOf(f32), 64));
        self.out_len = shape.rows * shape.n * 2;
        self.out_ptr = try self.rig.output(self.out_len);
        self.base_ptr = try self.rig.scratch(self.out_len);
        return true;
    }

    fn weight(self: *const FastRotRowInvCase) uc.DenseWeight {
        return .{
            .words = self.w_ptr,
            .scales = self.s_ptr,
            .signs = self.signs_ptr,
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

    pub fn run(self: *FastRotRowInvCase) !void {
        const w = self.weight();
        const x_in = if (self.control and self.shape.rows > 1) self.x_bad_ptr else self.x_ptr;
        var from: usize = 0;
        while (from < self.shape.rows) : (from += 16) {
            const slab: u32 = @intCast(@min(@as(usize, 16), self.shape.rows - from));
            try self.kernels.fast.launchFusedDenseRotM1(self.kernels.dense_splitk_reduce, self.rig.s, &.{w}, &.{0}, w.n, x_in + from * self.shape.k * 2, self.p_ptr, self.out_ptr + from * self.shape.n * 2, slab);
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *FastRotRowInvCase) ![]const u8 {
        const w = self.weight();
        for (0..self.shape.rows) |row| {
            try self.kernels.fast.launchFusedDenseRotM1(self.kernels.dense_splitk_reduce, self.rig.s, &.{w}, &.{0}, w.n, self.x_ptr + row * self.shape.k * 2, self.p_ptr, self.base_ptr + row * self.shape.n * 2, 1);
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base_ptr, self.out_len);
    }

    pub fn check(self: *FastRotRowInvCase, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.replaced();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "fast rot batch output differs from M=1 at byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
    }

    pub fn count(self: *FastRotRowInvCase) usize {
        return self.out_len;
    }

    pub fn reference(_: *FastRotRowInvCase, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};
