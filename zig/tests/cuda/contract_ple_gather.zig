//! Numerical contract registration for gemma4_ple_gather.cu (BF16/FP16 fused gather and unfused replacement).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const g4 = @import("gemma4_cuda");

const c = core.contract.spec;
const g = core.contract.gates;
const rows = core.contract.rows;
const bfr = core.bf16_round;
const contract = core.gemma4_ple_gather;

pub const Which = enum { bf16, f16, control_token };

const width = contract.width;
const vocab_n: u32 = 64;
const chain = 10; // 4 values a thread, 5 butterfly steps, the two warps' sum
const why = "fused gather preserves the 256-wide FP32 sum of squares and BF16 rounding points; FP16 accumulation overflows";

const served = [_]c.Shape{
    .{ .rows = 512, .n = 42 * width, .k = width },
    .{ .rows = 128, .n = 35 * width, .k = width },
    .{ .rows = 17, .n = 3 * width, .k = width },
    .{ .rows = 1, .n = 1 * width, .k = width },
};

fn depth(_: c.Shape) usize {
    return chain;
}

pub fn spec(which: Which) c.Spec {
    return .{
        .name = switch (which) {
            .bf16 => "cuda gemma4_ple_gather tf_gemma4_ple_gather_bf16 (Gemma 4 fused BF16 PLE gather)",
            .f16 => "cuda gemma4_ple_gather tf_gemma4_ple_gather_f16 (Gemma 4 fused FP16 PLE gather)",
            .control_token => "control: tf_gemma4_ple_gather_bf16 with wrong token scale",
        },
        .nan = .{ .stated = "output classes match float64; NaN payload and sign are unspecified" },
        .accum = .f32,
        .depth = depth,
        .ops = 8,
        .mids = 6,
        .out = .bf16,
        .tiles = .{ .{}, .{ .size = width, .step = width, .min = width }, .{} },
        .served = &served,
        .sums = .{ .f16 = 20, .bf16 = 0, .why = why, .exact = true },
    };
}

pub fn control(which: Which) ?g.Gate {
    return if (which == .control_token) .shapes else null;
}

fn dtypeOf(which: Which) contract.Dtype {
    return if (which == .f16) .f16 else .bf16;
}

fn storedBits(d: contract.Dtype, v: f32) u16 {
    return switch (d) {
        .bf16 => bfr.bits(v),
        .f16 => @bitCast(@as(f16, @floatCast(v))),
    };
}

fn layoutFor(which: Which, parts: usize) ?contract.Layout {
    if (parts == 0 or parts > 42) return null;
    const variant: contract.Variant = if (parts == 35) .e2b else .e4b;
    const layers = contract.geometry(variant).layers;
    if (parts > layers) return null;
    const first: u32 = if (parts < layers) layers - @as(u32, @intCast(parts)) else 0;
    const pad: u64 = if (parts < layers) 16 else 0;
    return .{
        .variant = variant,
        .dtype = dtypeOf(which),
        .vocab = vocab_n,
        .stride = @as(u64, layers) * width + pad,
        .first = first,
        .count = @intCast(parts),
    };
}

pub const Gather = struct {
    rig: rig_.Rig,
    which: Which,
    k: *const g4.ple_gather.PleGather,
    rows_k: *const g4.ple.PleRows,
    arena: ?std.heap.ArenaAllocator = null,
    layout: contract.Layout = undefined,
    rows_n: usize = 0,
    parts: usize = 0,
    ids: []u32 = &.{},
    p_bits: []u16 = &.{},
    table_bits: []u16 = &.{},
    w_bits: []u16 = &.{},
    p: []f64 = &.{},
    t: []f64 = &.{},
    w: []f64 = &.{},
    sc: contract.Scalars = undefined,
    dev_ids: u64 = 0,
    dev_p: u64 = 0,
    dev_table: u64 = 0,
    dev_w: u64 = 0,
    dev_out: u64 = 0,
    dev_fault: u64 = 0,
    dev_base_t: u64 = 0,
    dev_base_out: u64 = 0,
    table_bytes: u64 = 0,
    terms: []f64 = &.{},
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Gather) void {
        if (self.arena) |*x| x.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(Gather);

    pub fn kernel(self: *Gather) g.Kernel {
        return .{ .spec = spec(self.which), .ctx = self, .vt = &vt, .control = control(self.which) };
    }

    pub fn prepare(self: *Gather, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.k != width or shape.n % width != 0 or shape.n == 0 or shape.rows == 0) return false;
        const parts = shape.n / width;
        const l = layoutFor(self.which, parts) orelse return false;
        self.rig.reset();
        if (self.arena) |*x| x.deinit();
        self.arena = std.heap.ArenaAllocator.init(self.rig.gpu.gpa);
        const al = self.arena.?.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.layout = l;
        self.rows_n = shape.rows;
        self.parts = parts;
        const n = shape.rows * shape.n;
        const tbl_len: usize = @intCast(l.vocab * l.stride);
        self.ids = try al.alloc(u32, shape.rows);
        self.p_bits = try al.alloc(u16, n);
        self.table_bits = try al.alloc(u16, tbl_len);
        self.w_bits = try al.alloc(u16, width);
        self.p = try al.alloc(f64, n);
        self.t = try al.alloc(f64, n);
        self.w = try al.alloc(f64, width);
        self.sc = contract.scalars(l.variant);

        for (self.ids, 0..) |*id, i| id.* = if (i == 0) l.vocab - 1 else rng.uintLessThan(u32, l.vocab);
        for (self.p_bits, 0..) |*h, i| {
            const v = (rng.float(f32) * 2 - 1) * 4 * (if (i % 64 == 7) @as(f32, 30) else 1);
            h.* = bfr.bits(v);
        }
        for (self.table_bits) |*h| h.* = storedBits(l.dtype, (rng.float(f32) * 2 - 1) * 0.1);
        for (self.w_bits) |*h| h.* = bfr.bits(0.5 + rng.float(f32));

        if (fill == .nonfinite) {
            if (shape.rows > 0) self.p_bits[width / 3] = 0x7fc0;
            if (shape.rows > 1) {
                const pos: usize = @intCast(self.ids[1] * l.stride + l.first * width + width / 2);
                self.table_bits[pos] = if (l.dtype == .bf16) 0x7f80 else 0x7c00;
            }
            if (shape.rows > 2) self.p_bits[2 * shape.n + shape.n - 1] = 0xff80;
        }
        if (fill == .stress) {
            for (self.p_bits) |*h| h.* = bfr.bits(@as(f32, @floatFromInt(rng.uintLessThan(u32, 129))) - 64);
            @memset(self.table_bits, 0);
            @memset(self.w_bits, bfr.bits(1));
            self.sc = .{ .scale = 1, .token = 1, .mix = 1, .eps = 1e-6 };
        }

        const span = l.count * width;
        for (self.p, self.p_bits) |*dst, h| dst.* = bfr.value(h);
        for (self.w, self.w_bits) |*dst, h| dst.* = bfr.value(h);
        for (self.ids, 0..) |id, r| {
            const src = self.table_bits[@intCast(id * l.stride + l.first * width)..][0..span];
            for (self.t[r * span ..][0..span], src) |*dst, h| dst.* = contract.widen(l.dtype, h);
        }

        self.dev_ids = try self.rig.input(std.mem.sliceAsBytes(self.ids));
        self.dev_p = try self.rig.input(std.mem.sliceAsBytes(self.p_bits));
        self.dev_table = try self.rig.input(std.mem.sliceAsBytes(self.table_bits));
        self.dev_w = try self.rig.input(std.mem.sliceAsBytes(self.w_bits));
        self.table_bytes = self.table_bits.len * 2;
        self.dev_out = try self.rig.output(n * 2);
        self.dev_fault = try self.rig.scratch(4);
        self.dev_base_t = try self.rig.scratch(n * 2);
        self.dev_base_out = try self.rig.scratch(n * 2);
        return true;
    }

    pub fn run(self: *Gather) !void {
        const s = self.rig.s;
        const zero: u32 = 0;
        try self.rig.gpu.d.check(
            self.rig.gpu.d.api.cuMemcpyHtoDAsync_v2(self.dev_fault, &zero, 4, s.handle),
            "cuMemcpyHtoDAsync",
        );
        var sc = self.sc;
        if (self.which == .control_token) sc.token = 1;
        const dev: contract.Device = .{
            .ids = self.dev_ids,
            .p = self.dev_p,
            .table = self.dev_table,
            .w = self.dev_w,
            .out = self.dev_out,
            .fault = self.dev_fault,
            .table_bytes = self.table_bytes,
        };
        try self.k.run(s, dev, self.layout, self.rows_n, sc);
        try s.synchronize();
    }

    pub fn count(self: *const Gather) usize {
        return self.rows_n * self.parts * width;
    }

    fn points(self: *const Gather, sum: anytype, out: []f64, terms: ?[]f64) !void {
        const al = self.rig.gpu.gpa;
        const x = try al.alloc(f64, width);
        defer al.free(x);
        const sq = try al.alloc(f64, width);
        defer al.free(sq);
        const bf = bfr.bf16;
        for (0..self.rows_n * self.parts) |j| {
            const at = j * width;
            for (x, sq, self.p[at..][0..width]) |*v, *q, pv| {
                v.* = bf(pv * self.sc.scale);
                q.* = v.* * v.*;
            }
            const ss = sum.of(sq);
            const inv = 1.0 / @sqrt(ss / width + @as(f64, self.sc.eps));
            for (out[at..][0..width], x, self.w, self.t[at..][0..width], at..) |*o, v, wv, tv, i| {
                const y = bf(wv * bf(v * inv));
                const tt = bf(tv * self.sc.token);
                o.* = bf(bf(y + tt) * self.sc.mix);
                if (terms) |m| m[i] = (@abs(y) + @abs(tt)) * self.sc.mix;
            }
        }
    }

    const Exact = struct {
        fn of(_: Exact, v: []const f64) f64 {
            var s: f64 = 0;
            for (v) |x| s += x;
            return s;
        }
    };

    const Sim = struct {
        acc: c.Accum,
        order: rows.Order,
        fn of(s: Sim, v: []const f64) f64 {
            return rows.sumIn(s.acc, s.order, v);
        }
    };

    pub fn reference(self: *Gather, want: []f64, mag: []f64) !void {
        self.terms = try self.arena.?.allocator().alloc(f64, want.len);
        try self.points(Exact{}, want, self.terms);
        for (mag, want) |*m, v| m.* = @abs(v);
    }

    pub fn bounds(self: *Gather, want: []const f64, _: []const f64, allow: []f64) !void {
        for (allow, want, self.terms) |*a, v, m| a.* = 0x1p-7 * (3 * m + 2 * @abs(v)) + 0x1p-133;
    }

    pub fn simulate(self: *Gather, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.points(Sim{ .acc = acc, .order = order }, out, null);
    }

    /// Unfused baseline: for BF16 runs actual tf_gemma4_ple_rows over gathered rows; for FP16 runs contract.unfused.
    pub fn replaced(self: *Gather) ![]const u8 {
        const al = self.arena.?.allocator();
        const n = self.count();
        const span = self.layout.count * width;
        if (self.layout.dtype == .bf16) {
            const gathered = try al.alloc(u16, n);
            for (self.ids, 0..) |id, r| {
                @memcpy(
                    gathered[r * span ..][0..span],
                    self.table_bits[@intCast(id * self.layout.stride + self.layout.first * width)..][0..span],
                );
            }
            try self.rig.gpu.d.check(
                self.rig.gpu.d.api.cuMemcpyHtoDAsync_v2(self.dev_base_t, gathered.ptr, n * 2, self.rig.s.handle),
                "cuMemcpyHtoDAsync",
            );
            const ps: g4.ple.Scalars = .{ .scale = self.sc.scale, .token = self.sc.token, .mix = self.sc.mix, .eps = self.sc.eps };
            try self.rows_k.run(self.rig.s, self.dev_p, self.dev_base_t, self.dev_w, self.dev_base_out, self.rows_n, self.parts, ps);
            try self.rig.s.synchronize();
            return self.rig.bytes(self.dev_base_out, n * 2);
        }
        const want = try al.alloc(u16, n);
        try contract.unfused(al, self.layout, self.ids, self.p_bits, self.table_bits, self.w_bits, want, self.sc);
        return std.mem.sliceAsBytes(want);
    }

    pub fn check(self: *Gather, at: g.Gate) !?[]const u8 {
        if (at != .shapes and at != .nonfinite) return null;
        if (!try self.rig.intact()) return "gather changed buffer guards";
        const fbytes = try self.rig.bytes(self.dev_fault, 4);
        const word = std.mem.readInt(u32, fbytes[0..4], .little);
        if (word != 0) return try std.fmt.bufPrint(&self.msg, "unexpected fault word {d} on valid ids", .{word});
        const al = self.arena.?.allocator();
        const n = self.count();
        const got = try al.alloc(u16, n);
        @memcpy(std.mem.sliceAsBytes(got), try self.rig.bytes(self.dev_out, n * 2));
        const want = try al.alloc(f64, n);
        const mag = try al.alloc(f64, n);
        const allow = try al.alloc(f64, n);
        try self.reference(want, mag);
        if (at == .nonfinite) {
            var planted: usize = 0;
            for (got, want, 0..) |h, v, i| {
                const expected = c.classOf(v);
                if (expected != .finite) planted += 1;
                if (c.classOf(bfr.value(h)) != expected)
                    return try std.fmt.bufPrint(&self.msg, "out[{d}] has wrong nonfinite class", .{i});
            }
            if (planted == 0 or planted == n) return "nonfinite fixture needs finite and nonfinite outputs";
            return null;
        }
        try self.bounds(want, mag, allow);
        for (got, want, allow, 0..) |h, v, lim, i| {
            const d = @abs(@as(f64, bfr.value(h)) - v);
            if (!(d <= lim)) return try std.fmt.bufPrint(&self.msg, "out[{d}] = {e} vs f64 {e}", .{ i, bfr.value(h), v });
        }
        const base = try self.replaced();
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(got), base)) {
            return try std.fmt.bufPrint(&self.msg, "fused output differs from unfused baseline", .{});
        }
        return null;
    }
};

pub const Group = struct {
    gather: g4.ple_gather.PleGather,
    each: [std.enums.values(Which).len]Gather,

    pub fn init(self: *Group, a: std.mem.Allocator, gpu: anytype, s: cuda.Stream, rows_k: *const g4.ple.PleRows, kernels: *std.ArrayList(g.Kernel)) !void {
        try kernels.ensureUnusedCapacity(a, std.enums.values(Which).len);
        self.bind(try g4.ple_gather.PleGather.load(gpu.d), gpu, s, rows_k, kernels);
    }

    fn bind(self: *Group, loaded: g4.ple_gather.PleGather, gpu: anytype, s: cuda.Stream, rows_k: *const g4.ple.PleRows, kernels: *std.ArrayList(g.Kernel)) void {
        self.* = .{ .gather = loaded, .each = undefined };
        for (std.enums.values(Which), &self.each) |w, *item| {
            item.* = .{ .rig = .{ .gpu = gpu, .s = s }, .which = w, .k = &self.gather, .rows_k = rows_k };
        }
        for (&self.each) |*item| kernels.appendAssumeCapacity(item.kernel());
    }

    pub fn deinit(self: *Group) void {
        for (&self.each) |*item| item.deinit();
        self.gather.unload();
    }
};

test "fused PLE gather: contract runner specs, layouts, accumulator controls, and VTable hooks" {
    const t = std.testing;
    try t.expectEqual(@as(?g.Gate, null), control(.bf16));
    try t.expectEqual(@as(?g.Gate, null), control(.f16));
    try t.expectEqual(@as(?g.Gate, .shapes), control(.control_token));
    try t.expect(std.mem.indexOf(u8, spec(.bf16).name, "tf_gemma4_ple_gather_bf16") != null);
    try t.expect(std.mem.indexOf(u8, spec(.f16).name, "tf_gemma4_ple_gather_f16") != null);
    try t.expect(Gather.vt.replaced != null);
    try t.expect(Gather.vt.simulate != null);
    try t.expect(Gather.vt.bounds != null);
    try t.expect(Gather.vt.check != null);

    // Shape, slice, and stride envelopes cover E4B (42), E2B (35), and padded sub-slices.
    const e4b = layoutFor(.bf16, 42).?;
    try t.expectEqual(contract.Variant.e4b, e4b.variant);
    try t.expectEqual(@as(u32, 0), e4b.first);
    try t.expectEqual(@as(u64, 42 * width), e4b.stride);
    const e2b = layoutFor(.f16, 35).?;
    try t.expectEqual(contract.Variant.e2b, e2b.variant);
    try t.expectEqual(contract.Dtype.f16, e2b.dtype);
    const sub = layoutFor(.bf16, 3).?;
    try t.expectEqual(@as(u32, 39), sub.first);
    try t.expectEqual(@as(u64, 42 * width + 16), sub.stride);
    try t.expectEqual(@as(?contract.Layout, null), layoutFor(.bf16, 0));
    try t.expectEqual(@as(?contract.Layout, null), layoutFor(.bf16, 43));

    // Gate 4 accumulator control: integer squares sum exactly in f32 and overflow f16.
    var terms: [width]f64 = undefined;
    var prng = std.Random.DefaultPrng.init(0x706c65);
    for (&terms) |*x| {
        const v: f64 = @as(f64, @floatFromInt(prng.random().uintLessThan(u32, 129))) - 64;
        x.* = v * v;
    }
    for (std.enums.values(rows.Order)) |o| {
        const exact = Gather.Exact.of(.{}, &terms);
        try t.expectEqual(exact, (Gather.Sim{ .acc = .f32, .order = o }).of(&terms));
        try t.expect(std.math.isInf((Gather.Sim{ .acc = .f16, .order = o }).of(&terms)));
    }
}

test "fused PLE gather: retained registrations point into their final owner" {
    const a = std.testing.allocator;
    const group = try a.create(Group);
    defer a.destroy(group);
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    try kernels.ensureUnusedCapacity(a, std.enums.values(Which).len);
    var d: cuda.Driver = undefined;
    const gpu: @import("check.zig").Gpu = .{ .d = &d, .ctx = undefined, .gpa = a, .io = std.testing.io };
    const rows_k: g4.ple.PleRows = undefined;
    group.bind(undefined, gpu, .{ .d = &d, .handle = null }, &rows_k, &kernels);
    for (kernels.items, &group.each) |k, *item| {
        try std.testing.expectEqual(@intFromPtr(item), @intFromPtr(k.ctx));
        try std.testing.expectEqual(&group.gather, item.k);
        item.rows_n = 3;
        item.parts = 2;
        try std.testing.expectEqual(@as(usize, 6 * width), k.vt.count(k.ctx));
    }
}

test "fused PLE gather: actual nonfinite hook rejects zeroed output and fault words" {
    const Fake = struct {
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = 0;
            return 0;
        }
        fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = 0;
            return 0;
        }
        fn copy(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) cuda.abi.Result {
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrFromInt(src))[0..n]);
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuStreamSynchronize = Fake.sync;
    d.api.cuMemcpyDtoH_v2 = Fake.copy;
    d.api.cuCtxGetDevice = Fake.device;
    d.api.cuDeviceGetAttribute = Fake.attribute;
    var p: [2 * width]f64 = @splat(1);
    p[0] = std.math.nan(f64);
    const table: [2 * width]f64 = @splat(0);
    const w: [width]f64 = @splat(1);
    var out: [2 * width]u16 = @splat(0);
    @memset(out[0..width], 0x7fc0);
    var fault: u32 = 0;
    var x: Gather = .{
        .rig = .{ .gpu = .{ .d = &d, .ctx = undefined, .gpa = std.testing.allocator, .io = std.testing.io }, .s = .{ .d = &d, .handle = null } },
        .which = .bf16,
        .k = undefined,
        .rows_k = undefined,
        .arena = std.heap.ArenaAllocator.init(std.testing.allocator),
        .rows_n = 2,
        .parts = 1,
        .p = &p,
        .t = @constCast(&table),
        .w = @constCast(&w),
        .sc = .{ .scale = 1, .token = 1, .mix = 1, .eps = 1e-6 },
        .dev_out = @intFromPtr(&out),
        .dev_fault = @intFromPtr(&fault),
    };
    defer x.deinit();
    const k = x.kernel();
    try std.testing.expect(try k.vt.check.?(k.ctx, .nonfinite) == null);
    @memset(&out, 0);
    try std.testing.expect(try k.vt.check.?(k.ctx, .nonfinite) != null);
    fault = 1;
    try std.testing.expect(try k.vt.check.?(k.ctx, .nonfinite) != null);
}
