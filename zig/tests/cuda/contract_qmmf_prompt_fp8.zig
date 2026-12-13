//! Normal CUDA contracts covering tf_qmmf_quant_x_fp8_rowwise and all four sm_120a W8A8 FP8 GEMMs.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_qmmf_prompt_fp8_ref.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const q = cuda.qmmf;
const pf8 = cuda.qmmf_prompt_fp8;

pub const GemmFault = enum { none, scale, tail };

const gemm_served = [_]c.Shape{
    .{ .rows = 256, .n = 64, .k = 64 },
    .{ .rows = 257, .n = 192, .k = 128 },
    .{ .rows = 384, .n = 256, .k = 256 },
    .{ .rows = 512, .n = 256, .k = 2048 },
};

fn depth(s: c.Shape) usize {
    return s.k / 32 + 16;
}

pub const GemmCase = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    set: pf8.Set,
    mode: q.Mode,
    format: q.Out,
    fault: GemmFault = .none,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    stress_fill: bool = false,
    x_ptr: u64 = 0,
    out_ptr: u64 = 0,
    scratch_ptr: u64 = 0,
    scratch_bytes: usize = 0,
    w: q.Weight = undefined,
    x_h: []u16 = &.{},
    w_bf16_h: []u16 = &.{},
    w_deq_h: []f64 = &.{},
    seen: std.ArrayList(u8) = .empty,
    message: [160]u8 = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, set: pf8.Set, mode: q.Mode, format: q.Out, fault: GemmFault) GemmCase {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .set = set, .mode = mode, .format = format, .fault = fault };
    }
    pub fn deinit(self: *GemmCase) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.arena.deinit();
        self.rig.deinit();
    }
    pub fn kernel(self: *GemmCase) g.Kernel {
        const mname = if (self.mode == .mxfp8) "mxfp8" else "bf16";
        const oname = if (self.format == .f32) "f32" else "bf16";
        const name = switch (self.fault) {
            .scale => if (self.mode == .mxfp8) "control: CUDA qmmf_prompt_fp8 mxfp8 scale 2x" else "control: CUDA qmmf_prompt_fp8 bf16 scale 2x",
            .tail => if (self.mode == .mxfp8) "control: CUDA qmmf_prompt_fp8 mxfp8 tail row" else "control: CUDA qmmf_prompt_fp8 bf16 tail row",
            .none => if (self.mode == .mxfp8) (if (self.format == .f32) "cuda qmmf_prompt_fp8 mxfp8 f32" else "cuda qmmf_prompt_fp8 mxfp8 bf16") else (if (self.format == .f32) "cuda qmmf_prompt_fp8 bf16 f32" else "cuda qmmf_prompt_fp8 bf16 bf16"),
        };
        _ = mname;
        _ = oname;
        return .{ .spec = .{
            .name = name,
            .accum = .f32,
            .depth = depth,
            .ops = 1,
            .out = if (self.format == .f32) .f32 else .bf16,
            .nan = .{ .stated = "NaN in x encodes to E4M3 NaN and propagates across its output row; +/-Inf saturates via SATFINITE; finite rows stay finite" },
            .served = &gemm_served,
            .tiles = .{ .{ .size = 128, .min = 1 }, .{ .size = 64, .min = 64, .step = 64 }, .{ .size = 64, .min = 64, .step = 64 } },
        }, .ctx = self, .vt = &vt, .control = if (self.fault == .none) null else .shapes };
    }
    const vt = g.hooks(GemmCase);

    fn elemBytes(self: *const GemmCase) usize {
        return if (self.format == .f32) 4 else 2;
    }

    pub fn prepare(self: *GemmCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows < 1 or shape.rows > 2048 or shape.n < 64 or shape.n % 64 != 0 or shape.k < 64 or shape.k % 64 != 0) return false;
        self.shape = shape;
        self.stress_fill = fill == .stress;
        const a = self.arena.allocator();
        self.x_h = try a.alloc(u16, shape.rows * shape.k);
        self.w_bf16_h = try a.alloc(u16, shape.n * shape.k);
        self.w_deq_h = try a.alloc(f64, shape.n * shape.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.x_h) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 1.5);
        for (self.w_bf16_h) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 1.5);
        if (fill == .stress) ref.fillFp8Stress(self.x_h, self.w_bf16_h, shape.rows, shape.n, shape.k);
        if (fill == .nonfinite) {
            self.x_h[0 * shape.k + 5] = 0x7FC0;
            if (shape.rows > 1) self.x_h[1 * shape.k + 7] = c.toBf16(std.math.inf(f32));
            if (shape.rows > 2) self.x_h[2 * shape.k + 9] = c.toBf16(-std.math.inf(f32));
        }

        const raw_codes = try a.alloc(u8, shape.n * shape.k);
        const raw_scales = try a.alloc(u8, shape.n * (shape.k / 32));
        ref.quantWeightRef(self.w_bf16_h, shape.n, shape.k, raw_codes, raw_scales, self.w_deq_h);
        const npad = cuda.fp8.padded(shape.n);
        if (self.mode == .mxfp8) {
            const p_codes = try a.alloc(u8, npad * shape.k);
            const p_scales = try a.alloc(u8, npad * (shape.k / 32));
            cuda.fp8.packCodes(p_codes, raw_codes, shape.n, shape.k);
            cuda.mxfp8.packScales(p_scales, raw_scales, shape.n, shape.k);
            const codes_ptr = try self.rig.input(p_codes);
            const scales_ptr = try self.rig.input(p_scales);
            self.w = .{ .mode = .mxfp8, .codes = codes_ptr, .scales = scales_ptr, .n = shape.n, .k = shape.k, .npad = npad, .scale = 1.0 };
        } else {
            const p_bf16 = try a.alloc(u16, npad * shape.k);
            q.packBf16(p_bf16, self.w_bf16_h, shape.n, shape.k);
            const codes_ptr = try self.rig.input(std.mem.sliceAsBytes(p_bf16));
            self.w = .{ .mode = .bf16, .codes = codes_ptr, .scales = 0, .n = shape.n, .k = shape.k, .npad = npad, .scale = 1.0 };
        }
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(self.x_h));
        self.out_ptr = try self.rig.output(self.count() * self.elemBytes());
        const lay = pf8.scratchLayout(shape.rows, shape.k) orelse return false;
        self.scratch_bytes = lay.total_bytes;
        self.scratch_ptr = try self.rig.scratch(self.scratch_bytes);
        return true;
    }

    pub fn run(self: *GemmCase) !void {
        var w = self.w;
        if (self.fault == .scale) w.scale *= 2.0;
        const m = if (self.fault == .tail and self.shape.rows > 1) self.shape.rows - 1 else self.shape.rows;
        if (m >= pf8.min_rows) {
            var set = self.set;
            set.scratch_ptr = self.scratch_ptr;
            set.scratch_bytes = self.scratch_bytes;
            const lane: q.Lane = .{
                .mod = undefined,
                .fns = undefined,
                .f32_fns = undefined,
                .reduce = undefined,
                .half = undefined,
                .prompt_fp8 = set,
                .clusters = true,
            };
            const launched = try pf8.tryLaunch(lane, self.rig.s, self.x_ptr, self.shape.k, m, w, self.out_ptr, self.format);
            if (!launched) return error.PromptFp8NotSelected;
        } else {
            const lay = pf8.scratchLayout(m, w.k).?;
            const x_fp8_ptr = self.scratch_ptr;
            const x_scales_ptr = self.scratch_ptr + lay.scales_offset;
            const total_blocks = m * (w.k / 32);
            var q_args: cuda.Args = .{};
            q_args.add(self.x_ptr);
            q_args.add(x_fp8_ptr);
            q_args.add(x_scales_ptr);
            q_args.add(@as(i32, @intCast(m)));
            q_args.add(@as(i32, @intCast(w.k)));
            q_args.add(@as(i32, @intCast(w.k)));
            try cuda.launch.launch(self.set.quant_x, .{ .grid = .{ .x = @intCast((total_blocks + 63) / 64) }, .block = .{ .x = 256 } }, self.rig.s, &q_args);
            const rows_t = (m + 127) / 128;
            const cols_t = (w.n + 127) / 128;
            const band = @max(1, @min(rows_t, (12 << 20) / (128 * w.k)));
            var g_args: cuda.Args = .{};
            g_args.add(x_fp8_ptr);
            g_args.add(x_scales_ptr);
            g_args.add(w.codes);
            if (w.mode == .mxfp8) g_args.add(w.scales);
            g_args.add(w.scale);
            g_args.add(self.out_ptr);
            for ([_]usize{ m, w.n, w.k, w.npad, band }) |v| g_args.add(@as(i32, @intCast(v)));
            const f = if (w.mode == .mxfp8) self.set.mxfp8[@backingInt(self.format)] else self.set.bf16[@backingInt(self.format)];
            const smem = if (w.mode == .mxfp8) pf8.mxfp8_smem_bytes else pf8.bf16_smem_bytes;
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows_t * cols_t) }, .block = .{ .x = 256 }, .shared = smem }, self.rig.s, &g_args);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *GemmCase) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn check(self: *GemmCase, gate: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const elem: c.Elem = if (self.format == .f32) .f32 else .bf16;
        if (gate == .nonfinite) {
            for (0..self.shape.n) |j| {
                if (!std.math.isNan(c.read(elem, self.seen.items, j))) return try std.fmt.bufPrint(&self.message, "row 0 col {d} did not propagate NaN", .{j});
            }
            for (3..self.shape.rows) |r| {
                for (0..self.shape.n) |j| {
                    if (!std.math.isFinite(c.read(elem, self.seen.items, r * self.shape.n + j))) return try std.fmt.bufPrint(&self.message, "finite row {d} col {d} became nonfinite", .{ r, j });
                }
            }
            return null;
        }
        const a = self.arena.allocator();
        const x_fp8 = try a.alloc(u8, self.shape.rows * self.shape.k);
        const x_sc = try a.alloc(u8, self.shape.rows * (self.shape.k / 32));
        ref.quantXRef(self.x_h, self.shape.rows, self.shape.k, self.shape.k, x_fp8, x_sc);
        const x_deq_row = try a.alloc(f64, self.shape.k);
        var dot_ab: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        for (0..self.shape.rows) |r| {
            ref.dequantRow(x_fp8[r * self.shape.k ..][0..self.shape.k], x_sc[r * (self.shape.k / 32) ..][0 .. self.shape.k / 32], self.shape.k, x_deq_row);
            for (0..self.shape.n) |j| {
                var want_q: f64 = 0;
                var want_exact: f64 = 0;
                var mag: f64 = 0;
                const w_row = self.w_deq_h[j * self.shape.k ..][0..self.shape.k];
                for (0..self.shape.k) |kk| {
                    const prod = x_deq_row[kk] * w_row[kk];
                    want_q += prod;
                    mag += @abs(prod);
                    want_exact += @as(f64, c.fromBf16(self.x_h[r * self.shape.k + kk])) * @as(f64, c.fromBf16(self.w_bf16_h[j * self.shape.k + kk]));
                }
                const got = c.read(elem, self.seen.items, r * self.shape.n + j);
                if (!std.math.isFinite(got)) return try std.fmt.bufPrint(&self.message, "nonfinite output at ({d},{d})", .{ r, j });
                const out_u: f64 = if (self.format == .f32) 1e-4 else 0x1p-7;
                const allow = 2e-4 * mag + out_u * @abs(want_q) + 1e-3;
                if (@abs(got - want_q) > allow) return try std.fmt.bufPrint(&self.message, "({d},{d}) got {e:.5} vs W8A8 ref {e:.5} (allow {e:.3})", .{ r, j, got, want_q, allow });
                dot_ab += got * want_exact;
                na += got * got;
                nb += want_exact * want_exact;
            }
        }
        const cos = dot_ab / (@sqrt(na * nb) + 1e-30);
        if (cos < 0.99) return try std.fmt.bufPrint(&self.message, "W8A8 vs exact FP64 cosine {d:.5} below 0.99", .{cos});
        return null;
    }

    pub fn reference(self: *GemmCase, want: []f64, mag: []f64) !void {
        for (0..self.shape.rows) |r| {
            for (0..self.shape.n) |j| {
                var sum: f64 = 0;
                var m_acc: f64 = 0;
                for (0..self.shape.k) |kk| {
                    const prod = @as(f64, c.fromBf16(self.x_h[r * self.shape.k + kk])) * @as(f64, c.fromBf16(self.w_bf16_h[j * self.shape.k + kk]));
                    sum += prod;
                    m_acc += @abs(prod);
                }
                want[r * self.shape.n + j] = sum;
                mag[r * self.shape.n + j] = m_acc;
            }
        }
    }

    pub fn simulate(self: *GemmCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        const terms = try self.arena.allocator().alloc(f64, self.shape.k);
        for (0..self.shape.rows) |r| {
            for (0..self.shape.n) |j| {
                for (0..self.shape.k) |kk| {
                    terms[kk] = @as(f64, c.fromBf16(self.x_h[r * self.shape.k + kk])) * @as(f64, c.fromBf16(self.w_bf16_h[j * self.shape.k + kk]));
                }
                out[r * self.shape.n + j] = core.contract.rows.sumIn(acc, order, terms);
            }
        }
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    active: bool = false,
    set: pf8.Set = undefined,
    quants: [2]ref.QuantCase = undefined,
    gemms: [8]GemmCase = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.* = .{ .a = a };
        if (!pf8.supported(try gpu.ctx.capability()) or cuda.kernels.qmmf_prompt_fp8_sm120.len == 0) return self;
        var mod = try cuda.Module.load(gpu.d, cuda.kernels.qmmf_prompt_fp8_sm120);
        errdefer mod.unload();
        const quant_x = try mod.function(pf8.quant_x_symbol);
        var mxfp8: [2]cuda.Function = undefined;
        for (&mxfp8, pf8.mxfp8_symbols) |*f, name| {
            const fn_ = try mod.function(name);
            try fn_.allowDynamicShared(pf8.mxfp8_smem_bytes);
            f.* = fn_;
        }
        var bf16: [2]cuda.Function = undefined;
        for (&bf16, pf8.bf16_symbols) |*f, name| {
            const fn_ = try mod.function(name);
            try fn_.allowDynamicShared(pf8.bf16_smem_bytes);
            f.* = fn_;
        }
        self.set = .{ .mod = mod, .quant_x = quant_x, .mxfp8 = mxfp8, .bf16 = bf16 };
        self.quants = .{ .init(gpu, s, quant_x, .none), .init(gpu, s, quant_x, .dropped_tail) };
        self.gemms = .{
            .init(gpu, s, self.set, .mxfp8, .bf16, .none),
            .init(gpu, s, self.set, .mxfp8, .f32, .none),
            .init(gpu, s, self.set, .bf16, .bf16, .none),
            .init(gpu, s, self.set, .bf16, .f32, .none),
            .init(gpu, s, self.set, .mxfp8, .bf16, .scale),
            .init(gpu, s, self.set, .mxfp8, .f32, .tail),
            .init(gpu, s, self.set, .bf16, .bf16, .scale),
            .init(gpu, s, self.set, .bf16, .f32, .tail),
        };
        self.active = true;
        errdefer self.deinitCases();
        for (&self.quants) |*item| try kernels.append(a, item.kernel());
        for (&self.gemms) |*item| try kernels.append(a, item.kernel());
        return self;
    }

    fn deinitCases(self: *Set) void {
        for (&self.quants) |*item| item.deinit();
        for (&self.gemms) |*item| item.deinit();
    }

    pub fn deinit(self: *Set) void {
        if (self.active) {
            self.deinitCases();
            self.set.unload();
        }
        self.a.destroy(self);
    }
};

pub fn run(gpu: check_.Gpu) !void {
    try check_.expect(pf8.supported(try gpu.ctx.capability()), "qmmf_prompt_fp8 requires sm_120 or sm_121", .{});
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const set = try Set.init(gpu, stream, gpu.gpa, &list);
    defer set.deinit();
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, list.items, 0x50463801, &tally);
    std.debug.print("SUMMARY qmmf_prompt_fp8 gates 1-4: {d} pass, {d} fail; {d} controls red, {d} missed\n", .{ tally.passed, tally.failed, tally.caught, tally.missed });
    try check_.expect(tally.problems() == 0, "qmmf_prompt_fp8 contract gates failed", .{});
}
