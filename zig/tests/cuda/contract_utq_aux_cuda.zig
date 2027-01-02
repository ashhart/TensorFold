//! Auxiliary UTQ CUDA contract cases: BF16 pair CPU-ref and 0-ULP route/mix parity against qwen4_hc.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Dense = core.contract.dense.Dense;
const utq = core.utq;
const uc = cuda.utq.Backend(utq);

const bf16_pair_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 257, .k = 2048 },
    .{ .rows = 4, .n = 257, .k = 2048 },
    .{ .rows = 9, .n = 257, .k = 2048 },
    .{ .rows = 16, .n = 257, .k = 2048 },
    .{ .rows = 1, .n = 257, .k = 4096 },
};
const route_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 256, .k = 1 },
    .{ .rows = 4, .n = 256, .k = 1 },
    .{ .rows = 16, .n = 256, .k = 1 },
    .{ .rows = 64, .n = 256, .k = 1 },
};
const mix_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 2048, .k = 8 },
    .{ .rows = 4, .n = 2048, .k = 8 },
    .{ .rows = 16, .n = 2048, .k = 8 },
};
const prefill_inv_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 128, .k = 256 },
    .{ .rows = 7, .n = 128, .k = 256 },
    .{ .rows = 16, .n = 128, .k = 256 },
    .{ .rows = 17, .n = 128, .k = 256 },
    .{ .rows = 63, .n = 128, .k = 256 },
    .{ .rows = 64, .n = 128, .k = 256 },
    .{ .rows = 65, .n = 128, .k = 256 },
    .{ .rows = 129, .n = 128, .k = 256 },
};

fn depthOf(s: c.Shape) usize {
    return s.k;
}

fn noSums(_: c.Shape) usize {
    return 0;
}

/// Float64 CPU-ref check for utq_bf16_pair_m1 at Qwen4 router + shared_router (256 + 1, k=2048).
pub const Bf16PairCpuRefCase = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    kernels: *const uc.Kernels,
    reuse_rows: bool = false,
    base_ptr: u64 = 0,
    d: ?Dense = null,
    wa_ptr: u64 = 0,
    wb_ptr: u64 = 0,
    bad_wb_ptr: u64 = 0,
    x_ptr: u64 = 0,
    out_ptr: u64 = 0,

    pub fn deinit(self: *Bf16PairCpuRefCase) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(Bf16PairCpuRefCase);

    pub fn kernel(self: *Bf16PairCpuRefCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .f32,
                .depth = depthOf,
                .out = .bf16,
                .nan = .propagate,
                .served = &bf16_pair_shapes,
                .replaces = if (self.reuse_rows) "utq_bf16_pair_m1" else null,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *Bf16PairCpuRefCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != 257 or shape.k % 8 != 0) return false;
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        d.fillX(fill, seed, if (fill == .stress) 2 else 1);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545161);
        const r = prng.random();
        const wa = try a.alloc(u16, 256 * shape.k);
        defer a.free(wa);
        const wb = try a.alloc(u16, 1 * shape.k);
        defer a.free(wb);
        const bad_wb = try a.alloc(u16, 1 * shape.k);
        defer a.free(bad_wb);
        if (fill == .stress) {
            const half = shape.k / 2;
            for (0..256) |col| for (0..shape.k) |kk| {
                const idx = if (kk < half) kk else kk - half;
                const mag: f32 = @floatFromInt(1 + (idx * 7 + col) % 6);
                const v: f32 = if (kk < half) mag else -mag;
                wa[col * shape.k + kk] = c.toBf16(v);
                d.w[col * shape.k + kk] = v;
            };
            for (0..shape.k) |kk| {
                const idx = if (kk < half) kk else kk - half;
                const mag: f32 = @floatFromInt(1 + (idx * 7 + 256) % 6);
                const v: f32 = if (kk < half) mag else -mag;
                wb[kk] = c.toBf16(v);
                d.w[256 * shape.k + kk] = v;
            }
        } else {
            for (wa, 0..) |*dst, idx| {
                const v = if (fill == .nonfinite) (if (r.boolean()) @as(f32, 0.25) else -0.25) else (r.float(f32) - 0.5) * 0.5;
                dst.* = c.toBf16(v);
                d.w[idx] = c.fromBf16(dst.*);
            }
            for (wb, 0..) |*dst, idx| {
                const v = if (fill == .nonfinite) @as(f32, 0.25) else (r.float(f32) - 0.5) * 0.5;
                dst.* = c.toBf16(v);
                d.w[256 * shape.k + idx] = c.fromBf16(dst.*);
            }
        }
        for (bad_wb, wb) |*dst, src| dst.* = c.toBf16(-c.fromBf16(src));
        self.wa_ptr = try self.rig.input(std.mem.sliceAsBytes(wa));
        self.wb_ptr = try self.rig.input(std.mem.sliceAsBytes(wb));
        self.bad_wb_ptr = try self.rig.input(std.mem.sliceAsBytes(bad_wb));
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(d.x));
        self.out_ptr = try self.rig.output(shape.rows * 257 * 2);
        if (self.reuse_rows) self.base_ptr = try self.rig.scratch(shape.rows * 257 * 2);
        return true;
    }

    fn launch(self: *Bf16PairCpuRefCase, reuse: bool, wb: u64, out: u64) !void {
        const sh = self.d.?.shape;
        var fast = self.kernels.fast;
        if (reuse and fast.bf16_pair_m8 == null) return error.MissingKernelSymbol;
        if (!reuse) fast.bf16_pair_m8 = null;
        try fast.launchBf16PairM1(self.rig.s, self.x_ptr, self.wa_ptr, wb, out, out + 256 * 2, 256, 1, @intCast(sh.k), @intCast(sh.rows), 257, 257);
    }

    pub fn run(self: *Bf16PairCpuRefCase) !void {
        try self.launch(self.reuse_rows, if (self.control) self.bad_wb_ptr else self.wb_ptr, self.out_ptr);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Bf16PairCpuRefCase) ![]const u8 {
        try self.launch(false, self.wb_ptr, self.base_ptr);
        return self.rig.bytes(self.base_ptr, self.count() * 2);
    }

    pub fn count(self: *Bf16PairCpuRefCase) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *Bf16PairCpuRefCase, want: []f64, mag: []f64) !void {
        return self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *Bf16PairCpuRefCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.d.?.simulate(acc, order, out);
    }
};

/// 0-ULP bit-exact parity: utq_route_ranked replacing upstream q4_route_ranked (picks + weights).
pub const RouteRankedParityCase = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    utq_fn: cuda.Function,
    ref_fn: cuda.Function,
    rows: usize = 0,
    logits_ptr: u64 = 0,
    bad_logits_ptr: u64 = 0,
    out_ptr: u64 = 0,
    out_len: usize = 0,
    base_ptr: u64 = 0,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *RouteRankedParityCase) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    const vt = g.hooks(RouteRankedParityCase);

    pub fn kernel(self: *RouteRankedParityCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "utq_route_ranked picks and weights equal q4_route_ranked byte for byte on ties, +/-0, NaN, and +/-Inf" },
                .replaces = "q4_route_ranked",
                .served = &route_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *RouteRankedParityCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n != 256) return false;
        self.rig.reset();
        self.rows = shape.rows;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545162);
        const r = prng.random();
        const logits = try a.alloc(u16, shape.rows * 256);
        defer a.free(logits);
        for (logits) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 6.0);
        logits[3] = logits[2];
        logits[4] = 0x0000;
        logits[5] = 0x8000;
        if (fill == .nonfinite and shape.rows >= 4) {
            logits[1 * 256 + 7] = 0x7fc1;
            logits[2 * 256 + 11] = 0x7f80;
            logits[3 * 256 + 19] = 0xff80;
        }
        const bad = try a.dupe(u16, logits);
        defer a.free(bad);
        bad[0] = c.toBf16(100.0);
        self.logits_ptr = try self.rig.input(std.mem.sliceAsBytes(logits));
        self.bad_logits_ptr = try self.rig.input(std.mem.sliceAsBytes(bad));
        self.out_len = shape.rows * 8 * (@sizeOf(i32) + @sizeOf(u16));
        self.out_ptr = try self.rig.output(self.out_len);
        self.base_ptr = try self.rig.scratch(self.out_len);
        return true;
    }

    fn launchOne(self: *RouteRankedParityCase, f: cuda.Function, lptr: u64, dst: u64) !void {
        const picks_bytes = self.rows * 8 * @sizeOf(i32);
        var a: cuda.Args = .{};
        inline for (.{ lptr, dst, dst + picks_bytes }) |v| a.add(v);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(self.rows) }, .block = .{ .x = 256 } }, self.rig.s, &a);
    }

    pub fn run(self: *RouteRankedParityCase) !void {
        try self.launchOne(self.utq_fn, if (self.control) self.bad_logits_ptr else self.logits_ptr, self.out_ptr);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *RouteRankedParityCase) ![]const u8 {
        try self.launchOne(self.ref_fn, self.logits_ptr, self.base_ptr);
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base_ptr, self.out_len);
    }

    pub fn check(self: *RouteRankedParityCase, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.replaced();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "utq_route_ranked differs from q4_route_ranked at byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
    }

    pub fn count(self: *RouteRankedParityCase) usize {
        return self.out_len;
    }

    pub fn reference(_: *RouteRankedParityCase, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

/// 0-ULP bit-exact parity: utq_qwen4_mix replacing upstream q4_mix_exl3.
pub const MixParityCase = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    utq_fn: cuda.Function,
    ref_fn: cuda.Function,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    experts_ptr: u64 = 0,
    weights_ptr: u64 = 0,
    shared_ptr: u64 = 0,
    gate_ptr: u64 = 0,
    bad_gate_ptr: u64 = 0,
    out_ptr: u64 = 0,
    out_len: usize = 0,
    base_ptr: u64 = 0,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *MixParityCase) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    const vt = g.hooks(MixParityCase);

    pub fn kernel(self: *MixParityCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "utq_qwen4_mix equals q4_mix_exl3 byte for byte including non-finite inputs" },
                .replaces = "q4_mix_exl3",
                .served = &mix_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *MixParityCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k != 8) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545163);
        const r = prng.random();
        const experts = try a.alloc(f32, shape.rows * 8 * shape.n);
        defer a.free(experts);
        for (experts) |*v| v.* = (r.float(f32) - 0.5) * 2.0;
        const weights = try a.alloc(u16, shape.rows * 8);
        defer a.free(weights);
        for (weights) |*v| v.* = c.toBf16(0.05 + r.float(f32) * 0.25);
        const shared = try a.alloc(u16, shape.rows * shape.n);
        defer a.free(shared);
        for (shared) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 2.0);
        const gate = try a.alloc(u16, shape.rows);
        defer a.free(gate);
        for (gate) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 4.0);
        if (fill == .nonfinite) {
            experts[3] = std.math.nan(f32);
            shared[7] = 0x7f80;
        }
        const bad_gate = try a.dupe(u16, gate);
        defer a.free(bad_gate);
        bad_gate[0] = c.toBf16(c.fromBf16(gate[0]) + 4.0);
        self.experts_ptr = try self.rig.input(std.mem.sliceAsBytes(experts));
        self.weights_ptr = try self.rig.input(std.mem.sliceAsBytes(weights));
        self.shared_ptr = try self.rig.input(std.mem.sliceAsBytes(shared));
        self.gate_ptr = try self.rig.input(std.mem.sliceAsBytes(gate));
        self.bad_gate_ptr = try self.rig.input(std.mem.sliceAsBytes(bad_gate));
        self.out_len = shape.rows * shape.n * 2;
        self.out_ptr = try self.rig.output(self.out_len);
        self.base_ptr = try self.rig.scratch(self.out_len);
        return true;
    }

    pub fn run(self: *MixParityCase) !void {
        const d: u32 = @intCast(self.shape.n);
        var a: cuda.Args = .{};
        inline for (.{ self.experts_ptr, self.weights_ptr, self.shared_ptr, if (self.control) self.bad_gate_ptr else self.gate_ptr, self.out_ptr, d, @as(u64, 0) }) |v| a.add(v);
        try cuda.launch.launch(self.utq_fn, .{ .grid = .{ .x = (d + 127) / 128, .y = @intCast(self.shape.rows) }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *MixParityCase) ![]const u8 {
        const d: u32 = @intCast(self.shape.n);
        var a: cuda.Args = .{};
        inline for (.{ self.experts_ptr, self.weights_ptr, self.shared_ptr, self.gate_ptr, self.base_ptr, d }) |v| a.add(v);
        try cuda.launch.launch(self.ref_fn, .{ .grid = .{ .x = (d + 127) / 128, .y = @intCast(self.shape.rows) }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base_ptr, self.out_len);
    }

    pub fn check(self: *MixParityCase, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.replaced();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "utq_qwen4_mix differs from q4_mix_exl3 at byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
    }

    pub fn count(self: *MixParityCase) usize {
        return self.out_len;
    }

    pub fn reference(_: *MixParityCase, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

/// Proves prompt-path launchDensePrefill (pre_bf16 at M<64, deq+gemm at M>=64) matches M=1 byte for byte.
pub const PrefillRowInvCase = struct {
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
    deq_ptr: u64 = 0,
    deq_bytes: usize = 0,
    out_ptr: u64 = 0,
    out_len: usize = 0,
    base_ptr: u64 = 0,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *PrefillRowInvCase) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    const vt = g.hooks(PrefillRowInvCase);

    pub fn kernel(self: *PrefillRowInvCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "prompt launchDensePrefill M=1..129 (pre_bf16 and deq+gemm) matches M=1 byte for byte" },
                .replaces = "row-by-row utq_pre_bf16_cb0_r4 at M=1",
                .served = &prefill_inv_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *PrefillRowInvCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n % 32 != 0 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x5554514F);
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
        self.deq_bytes = shape.n * shape.k * 2;
        self.deq_ptr = try self.rig.scratch(self.deq_bytes);
        self.out_len = shape.rows * shape.n * 2;
        self.out_ptr = try self.rig.output(self.out_len);
        self.base_ptr = try self.rig.scratch(self.out_len);
        return true;
    }

    fn weight(self: *const PrefillRowInvCase) uc.DenseWeight {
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

    pub fn run(self: *PrefillRowInvCase) !void {
        const w = self.weight();
        const x_in = if (self.control and self.shape.rows > 1) self.x_bad_ptr else self.x_ptr;
        try self.kernels.launchDensePrefill(self.rig.s, w, x_in, self.deq_ptr, self.deq_bytes, self.out_ptr, @intCast(self.shape.rows), w.n, 0);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *PrefillRowInvCase) ![]const u8 {
        const w = self.weight();
        for (0..self.shape.rows) |row| {
            try self.kernels.launchPrefillBf16(self.rig.s, w.codebook, w.bpw_x2, w.words, w.scales, self.x_ptr + row * self.shape.k * 2, 0, 0, w.lut_i8, w.n, w.k, 1, self.base_ptr + row * self.shape.n * 2, 1, 0, 0);
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base_ptr, self.out_len);
    }

    pub fn check(self: *PrefillRowInvCase, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.replaced();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "prefill output differs from M=1 at byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
    }

    pub fn count(self: *PrefillRowInvCase) usize {
        return self.out_len;
    }

    pub fn reference(_: *PrefillRowInvCase, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};
