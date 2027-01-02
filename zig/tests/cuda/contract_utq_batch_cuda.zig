//! SM120/SM121 UTQ decode replacements compared with the original per-row and per-pair launches.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Rig = @import("contract_rig.zig").Rig;
const MixedLookupCase = @import("contract_utq_per_expert_cuda.zig").MixedLookupCase;
const MixedGroupedCase = @import("contract_utq_grouped_cuda.zig").MixedGroupedCase;
const c = core.contract.spec;
const g = core.contract.gates;
const utq = core.utq;
const uc = cuda.utq.Backend(utq);
const Fast = @FieldType(uc.Kernels, "fast");

const Mode = enum {
    b2_w4,
    b4_w4,
    b4_w8,
    b8_w8,

    fn plan(mode: Mode) cuda.utq.reuse.DenseBatch {
        return switch (mode) {
            .b2_w4 => .b2_w4,
            .b4_w4 => .b4_w4,
            .b4_w8 => .b4_w8,
            .b8_w8 => .b8_w8,
        };
    }

    fn served(mode: Mode) []const c.Shape {
        return switch (mode) {
            .b2_w4 => &.{
                .{ .rows = 8, .n = 512, .k = 2048 },
                .{ .rows = 2, .n = 4096, .k = 2048 },
                .{ .rows = 2, .n = 1024, .k = 2048 },
                .{ .rows = 3, .n = 512, .k = 2048 },
                .{ .rows = 7, .n = 512, .k = 2048 },
                .{ .rows = 2, .n = 2048, .k = 4096 },
                .{ .rows = 3, .n = 2048, .k = 512 },
                .{ .rows = 16, .n = 2048, .k = 512 },
            },
            .b4_w4 => &.{
                .{ .rows = 3, .n = 4096, .k = 2048 },
                .{ .rows = 7, .n = 4096, .k = 2048 },
                .{ .rows = 16, .n = 4096, .k = 2048 },
                .{ .rows = 5, .n = 1024, .k = 2048 },
                .{ .rows = 16, .n = 1024, .k = 2048 },
                .{ .rows = 9, .n = 512, .k = 2048 },
                .{ .rows = 16, .n = 512, .k = 2048 },
                .{ .rows = 5, .n = 2048, .k = 4096 },
                .{ .rows = 16, .n = 2048, .k = 4096 },
            },
            .b4_w8 => &.{
                .{ .rows = 2, .n = 8192, .k = 2048 },
                .{ .rows = 3, .n = 8192, .k = 2048 },
                .{ .rows = 4, .n = 12288, .k = 2048 },
                .{ .rows = 3, .n = 16384, .k = 2048 },
                .{ .rows = 2, .n = 248320, .k = 2048 },
                .{ .rows = 3, .n = 248320, .k = 2048 },
            },
            .b8_w8 => &.{
                .{ .rows = 5, .n = 8192, .k = 2048 },
                .{ .rows = 8, .n = 8192, .k = 2048 },
                .{ .rows = 15, .n = 8192, .k = 2048 },
                .{ .rows = 6, .n = 12288, .k = 2048 },
                .{ .rows = 16, .n = 12288, .k = 2048 },
                .{ .rows = 7, .n = 16384, .k = 2048 },
                .{ .rows = 16, .n = 16384, .k = 2048 },
                .{ .rows = 5, .n = 248320, .k = 2048 },
                .{ .rows = 8, .n = 248320, .k = 2048 },
                .{ .rows = 16, .n = 248320, .k = 2048 },
            },
        };
    }
};

fn depth(s: c.Shape) usize {
    return s.k;
}

const DenseBatchCase = struct {
    rig: Rig,
    kernels: *const uc.Kernels,
    lut_ptr: u64,
    mode: Mode,
    name: []const u8,
    control: bool,
    rows: u32 = 0,
    split: u32 = 0,
    single: uc.DenseWeight = undefined,
    fused: [2]uc.DenseWeight = undefined,
    x_ptr: u64 = 0,
    x_bad_ptr: u64 = 0,
    partial: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    plane: usize = 0,
    out_len: usize = 0,

    const vt = g.hooks(DenseBatchCase);

    fn kernel(self: *DenseBatchCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = depth,
                .out = .raw,
                .nan = .{ .stated = "CB2/R8..12 projections match the single-row launches byte for byte" },
                .replaces = "row-by-row utq_dense_rot1/utq_dense_rot2 at CB2/R8..12",
                .served = self.mode.served(),
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *DenseBatchCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        self.rows = if (self.mode == .b4_w8 and fill == .nonfinite and shape.rows > 4) 4 else @intCast(shape.rows);
        const rows_u: usize = self.rows;
        self.split = Fast.pickDenseM1SplitK(@intCast(shape.n / 32), @intCast(shape.k));
        const rates = [_]u8{ 8, 9, 10, 11, 12 };
        const rate: u8 = rates[@intCast((seed ^ rows_u ^ (shape.n >> 5)) % rates.len)];
        const words_per_tile = (shape.k / 8) * utq.format.tileWords(rate);
        const words = try a.alloc(u32, (shape.n / 32) * words_per_tile);
        defer a.free(words);
        r.bytes(std.mem.sliceAsBytes(words));
        const scales = try a.alloc(f32, shape.n);
        defer a.free(scales);
        for (scales) |*v| v.* = 0.02 + r.float(f32) * 0.04;
        const signs = try a.alloc(u32, shape.k / 32);
        defer a.free(signs);
        r.bytes(std.mem.sliceAsBytes(signs));
        const x = try a.alloc(u16, rows_u * shape.k);
        defer a.free(x);
        for (x) |*v| v.* = c.toBf16(r.float(f32) - 0.5);
        if (fill == .nonfinite) {
            x[0] = 0x7fc1;
            if (rows_u > 1) x[shape.k] = 0x7f80;
            if (rows_u > 2) x[2 * shape.k] = 0xff80;
        }
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(x));
        if (self.control) {
            @memcpy(x[0..shape.k], x[shape.k..][0..shape.k]);
            self.x_bad_ptr = try self.rig.input(std.mem.sliceAsBytes(x));
        }
        self.single = .{
            .words = try self.rig.input(std.mem.sliceAsBytes(words)),
            .scales = try self.rig.input(std.mem.sliceAsBytes(scales)),
            .signs = try self.rig.input(std.mem.sliceAsBytes(signs)),
            .lut_i8 = self.lut_ptr + utq.CodebookId.gauss1024_i8.offset(),
            .n = @intCast(shape.n),
            .k = @intCast(shape.k),
            .eff_n = @intCast(shape.n),
            .eff_k = @intCast(shape.k),
            .bpw_x2 = rate,
            .codebook = .gauss1024_i8,
            .num_experts = 1,
            .signs_shared = true,
        };
        self.plane = rows_u * shape.n * @sizeOf(u16);
        self.out_len = self.plane;
        // Reuse the same packed matrix as two projections, with independent row and scale origins.
        const first: u32 = switch (shape.n) {
            1024 => 512,
            12288, 16384 => 8192,
            else => 0,
        };
        if (first != 0) {
            self.fused = @splat(self.single);
            self.fused[0].n = first;
            self.fused[0].eff_n = first;
            self.fused[1].n -= first;
            self.fused[1].eff_n -= first;
            self.fused[1].words += (first / 32) * words_per_tile * @sizeOf(u32);
            self.fused[1].scales += first * @sizeOf(f32);
            self.out_len += self.plane;
            if (first == 512) self.out_len += self.plane / 2;
        }
        self.partial = try self.rig.scratch(rows_u * shape.n * self.split * @sizeOf(f32));
        self.out = try self.rig.output(self.out_len);
        self.base = try self.rig.scratch(self.out_len);
        return true;
    }

    fn project(self: *DenseBatchCase, fast: *const Fast, x: u64, output: u64, row: usize, rows: u32) !void {
        const reduce = self.kernels.dense_splitk_reduce;
        const s = self.rig.s;
        const w = self.single;
        const dst = output + row * w.n * 2;
        try fast.launchFusedDenseRotM1(reduce, s, &.{w}, &.{0}, w.n, x, self.partial, dst, rows);
        if (self.out_len == self.plane) return;
        const cols = [_]u32{ 0, self.fused[0].n };
        try fast.launchFusedDenseRotM1(reduce, s, &self.fused, &cols, w.n, x, self.partial, dst + self.plane, rows);
        if (w.n == 1024) {
            const swiglu = output + 2 * self.plane + row * self.fused[0].n * 2;
            try fast.launchSharedGateUpSwigluM1(s, self.fused[0], self.fused[1], x, self.partial, swiglu, rows);
        }
    }

    pub fn run(self: *DenseBatchCase) !void {
        var accel = self.kernels.fast;
        const handle = switch (self.mode) {
            .b2_w4 => accel.batch2,
            .b4_w4 => accel.batch4,
            .b4_w8 => accel.batch4_w8,
            .b8_w8 => accel.batch8,
        };
        const expected = self.mode.plan();
        if (handle == null or cuda.utq.reuse.denseBatch(&[_]uc.DenseWeight{self.single}, self.rows, self.split) != expected)
            return error.AcceleratorNotUsed;
        if (self.out_len > self.plane and cuda.utq.reuse.denseBatch(&self.fused, self.rows, self.split) != expected)
            return error.AcceleratorNotUsed;
        accel.dense_rot1 = @splat(.{ .d = self.rig.gpu.d, .handle = null });
        accel.dense_rot2 = @splat(.{ .d = self.rig.gpu.d, .handle = null });
        try self.project(&accel, if (self.control) self.x_bad_ptr else self.x_ptr, self.out, 0, self.rows);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *DenseBatchCase) ![]const u8 {
        var original = self.kernels.fast;
        original.batch2 = null;
        original.batch4 = null;
        original.batch4_w8 = null;
        original.batch8 = null;
        for (0..self.rows) |row| {
            try self.project(&original, self.x_ptr + row * self.single.k * 2, self.base, row, 1);
        }
        return self.rig.bytes(self.base, self.out_len);
    }

    pub fn check(self: *DenseBatchCase, _: g.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, try self.rig.outputBytes(), try self.replaced())) return "dense batch changed a row";
        return null;
    }

    pub fn count(self: *const DenseBatchCase) usize {
        return self.out_len;
    }

    pub fn reference(_: *DenseBatchCase, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

pub const AccelCases = struct {
    pe_mixed: [2]MixedLookupCase = undefined,
    pe_grouped: [2]MixedGroupedCase = undefined,
    batch_b2: [2]DenseBatchCase = undefined,
    batch_b4: [2]DenseBatchCase = undefined,
    batch_b4_w8: [2]DenseBatchCase = undefined,
    batch_b8: [2]DenseBatchCase = undefined,

    pub fn append(
        self: *AccelCases,
        a: std.mem.Allocator,
        out: *std.ArrayList(g.Kernel),
        rig: Rig,
        kernels: *const uc.Kernels,
        lut_ptr: u64,
    ) !void {
        for (&self.pe_mixed, 0..) |*case, i| {
            case.* = .{ .rig = rig, .kernels = kernels, .lut_ptr = lut_ptr, .control = i == 1 };
            try out.append(a, case.kernel());
        }
        for (&self.pe_grouped, 0..) |*case, i| {
            case.* = .{ .rig = rig, .kernels = kernels, .lut_ptr = lut_ptr, .control = i == 1 };
            try out.append(a, case.kernel());
        }
        inline for (.{ Mode.b2_w4, Mode.b4_w4, Mode.b4_w8, Mode.b8_w8 }, .{ &self.batch_b2, &self.batch_b4, &self.batch_b4_w8, &self.batch_b8 }) |mode, cases| {
            const symbol = "utq_batch_" ++ @tagName(mode);
            for (cases, 0..) |*case, i| {
                case.* = .{
                    .rig = rig,
                    .kernels = kernels,
                    .lut_ptr = lut_ptr,
                    .mode = mode,
                    .name = if (i == 1) "control: " ++ symbol ++ " wrong row" else "utq " ++ symbol,
                    .control = i == 1,
                };
                try out.append(a, case.kernel());
            }
        }
    }

    pub fn deinit(self: *AccelCases) void {
        inline for (.{ &self.pe_mixed, &self.pe_grouped, &self.batch_b2, &self.batch_b4, &self.batch_b4_w8, &self.batch_b8 }) |cases| {
            for (cases) |*case| case.rig.deinit();
        }
    }
};
