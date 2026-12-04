//! Inkling 2's XPU DSpark kernels under the contract: the case every op shares (rig, kernels, buffers, gate hooks).
const std = @import("std");
const core = @import("core");
const Xd = @import("inkling2_xpu").dspark;
const rig_ = @import("contract_rig.zig");
const shim = @import("contract_inkling2_dev.zig");
pub const probe = @import("contract_probe.zig");

pub const ref = core.inkling2_attn_ref;
pub const c = core.spec;
pub const g = core.gates;
pub const D = Xd.Dspark(shim);
pub const Ptr = Xd.Ptr;

pub const Op = enum { mix, addnorm, embed, prep, attn, silu, rnn, gates, step };
/// What gate 3 compares with: the host model; the frozen baseline's bytes; each row alone.
pub const Mode = enum { reference, frozen, rows };
/// A planted fault: the image it is built in (contract_inkling2_dspark_controls.cl).
pub const Plant = enum { none, sum, add, silu, gate, tie, merge, math };
pub const Options = struct { op: Op, mode: Mode = .reference, plant: Plant = .none };
pub const Kind = enum { f32, bf16, i32 };

pub const nan_rule = "a NaN or infinity flows through each op as the host model of the card's arithmetic does, and the bytes " ++
    "equal the baseline's on the planted inputs, NaN payload included";

/// Mini's drafter as the kernels are built for it (Geometry.fromConfig on the real config gives the same).
pub const geometry: Xd.Geometry = .{
    .hidden = 2304,
    .inter = 9216,
    .layers = 3,
    .rank = 256,
    .window = 1024,
    .vocab = 201024,
    .unpadded_vocab = 200058,
    .local = .{ true, false, true, false, false, false, false, false },
    .tap_ids = .{ 5, 23, 41, 48, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    .tap_count = 4,
};

pub const Case = struct {
    rig: rig_.Rig,
    o: Options,
    kern: D.Kernels,
    base: ?D.Kernels,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    prng: std.Random.DefaultPrng = undefined,
    in: [12]Ptr = @splat(null),
    out: [5]Ptr = @splat(null),
    alt: [5]Ptr = @splat(null),
    nout: usize = 0,
    len: [5]usize = @splat(0),
    kind: [5]Kind = @splat(.bf16),
    init_bytes: [5][]align(8) u8 = @splat(&.{}), // an output a kernel updates in place starts as these bytes
    host: [12][]align(8) u8 = @splat(&.{}),
    nhost: usize = 0,
    cat: std.ArrayList(u8) = .empty,
    junk: Ptr = null, // the scratch the work before each run reads and writes
    tmp: [2]Ptr = @splat(null), // an op's own scratch (the attention's partials)
    msg: [240]u8 = undefined,

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, o: Options) !Case {
        const img: rig_.Image = switch (o.plant) {
            .none => .dsp,
            .sum => .ds_sum,
            .add => .ds_add,
            .silu => .ds_silu,
            .gate => .ds_gate,
            .tie => .ds_tie,
            .merge => .ds_merge,
            .math => .ds_math,
        };
        var kern = try D.Kernels.load(&dev.ctx, rig_.blob(img), geometry);
        errdefer kern.unload();
        const base: ?D.Kernels = if (o.mode == .frozen) try D.Kernels.load(&dev.ctx, rig_.blob(.dsp_up), geometry) else null;
        return .{ .rig = .{ .a = a, .dev = dev }, .o = o, .kern = kern, .base = base };
    }

    pub fn deinit(self: *Case) void {
        self.free();
        self.cat.deinit(self.rig.a);
        self.rig.deinit();
        if (self.base) |*b| b.unload();
        self.kern.unload();
    }

    pub fn free(self: *Case) void {
        for (self.host[0..self.nhost]) |h| self.rig.a.free(h);
        for (self.init_bytes[0..self.nout]) |b| if (b.len > 0) self.rig.a.free(b);
        self.init_bytes = @splat(&.{});
        self.nhost = 0;
        self.nout = 0;
    }

    pub fn stream(self: *const Case) @TypeOf(self.rig.dev.s) {
        return self.rig.dev.s;
    }

    pub fn rand(self: *Case) std.Random {
        return self.prng.random();
    }

    /// Host bytes kept for the reference (freed with the case's next prepare), as a typed slice.
    pub fn keep(self: *Case, comptime T: type, n: usize) ![]T {
        const buf = try self.rig.a.alignedAlloc(T, .@"8", n);
        self.host[self.nhost] = @alignCast(std.mem.sliceAsBytes(buf));
        self.nhost += 1;
        return buf;
    }

    pub fn upload(self: *Case, slot: usize, data: anytype) !void {
        self.in[slot] = try self.rig.input(std.mem.sliceAsBytes(data));
    }

    /// An output of `n` elements of `kind`, and its twin in scratch for the other kernels (poisoned before they run).
    pub fn output(self: *Case, kind: Kind, n: usize) !void {
        const bytes = n * @as(usize, if (kind == .bf16) 2 else 4);
        self.out[self.nout] = try self.rig.output(bytes);
        self.alt[self.nout] = try self.rig.scratch(bytes);
        self.len[self.nout] = bytes;
        self.kind[self.nout] = kind;
        self.nout += 1;
    }

    /// The same, for a buffer the kernel reads and updates: it starts as `data` on every run and every twin.
    pub fn inplace(self: *Case, comptime T: type, data: []const T) !void {
        const kind: Kind = switch (T) {
            u16 => .bf16,
            i32 => .i32,
            else => .f32,
        };
        const slot = self.nout;
        try self.output(kind, data.len);
        const copy = try self.rig.a.alignedAlloc(u8, .@"8", self.len[slot]);
        @memcpy(copy, std.mem.sliceAsBytes(data));
        self.init_bytes[slot] = copy;
    }

    fn seedInPlace(self: *Case, dst: [5]Ptr) !void {
        for (self.init_bytes[0..self.nout], dst[0..self.nout]) |b, p| if (b.len > 0) try self.rig.put(p, b);
    }

    pub fn begin(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !void {
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        self.prng = std.Random.DefaultPrng.init(seed);
        // the work before a run: a norm on junk, whose local memory and registers the run must not inherit
        const bytes = 8 * 2304 * 2 * 4;
        self.junk = try self.rig.scratch(bytes);
        const noise = try self.rig.a.alloc(u16, bytes / 2);
        defer self.rig.a.free(noise);
        for (noise) |*v| v.* = toBf(@floatCast(self.prng.random().floatNorm(f64)));
        try self.rig.put(self.junk, std.mem.sliceAsBytes(noise));
    }

    /// dsp_addnorm on the junk, queued before a launch: a result must not depend on the kernel that ran before it.
    pub fn parasite(self: *Case, k: *const D.Kernels) !void {
        const row = 8 * 2304 * 2;
        try D.addnorm(k, self.stream(), .{ .rows = 8, .x = self.junk, .resid = Xd.at(self.junk, row), .w = Xd.at(self.junk, 2 * row), .out = Xd.at(self.junk, 3 * row), .add = true });
    }

    pub fn fail(self: *Case, comptime fmt: []const u8, args: anytype) ?[]const u8 {
        return std.fmt.bufPrint(&self.msg, fmt, args) catch "a check failed";
    }

    pub fn bf(h: u16) f64 {
        return ref.bf(h);
    }

    pub fn bits(x: f64) u16 {
        return ref.bits(x);
    }

    pub const bf32 = probe.bf32;
    pub const toBf = probe.toBf;
    pub const bfr = probe.bfr;
    pub const reduce16 = probe.reduce16;

    /// What the card's `f` makes of each input, built in the DSpark module as the kernels are.
    pub fn card(self: *Case, f: enum { exp, exp2, cos, sin, rsqrt, tanh }, in: []const f32, out: []f32) !void {
        std.debug.assert(in.len == out.len);
        if (in.len == 0) return;
        const name: [:0]const u8 = switch (f) {
            .exp => "probe_exp",
            .exp2 => "probe_exp2",
            .cos => "probe_cos",
            .sin => "probe_sin",
            .rsqrt => "probe_rsqrt",
            .tanh => "probe_tanh",
        };
        var k = try self.rig.dev.kernel(.probe_dsp, name, .{ 16, 1, 1 });
        defer k.deinit();
        const x = try self.rig.scratch(in.len * 4);
        const y = try self.rig.scratch(in.len * 4);
        try self.rig.put(x, std.mem.sliceAsBytes(in));
        try self.rig.launch(k, .{ @intCast((in.len + 15) / 16), 1, 1 }, .{ x, y, @as(i32, @intCast(in.len)) });
        @memcpy(std.mem.sliceAsBytes(out), try self.rig.bytes(y, in.len * 4));
    }

    /// Element j of `bytes` read as `kind`, as float64.
    pub fn elem(kind: Kind, bytes: []const u8, j: usize) f64 {
        return switch (kind) {
            .f32 => @as(f32, @bitCast(std.mem.readInt(u32, bytes[4 * j ..][0..4], .little))),
            .i32 => @floatFromInt(std.mem.readInt(i32, bytes[4 * j ..][0..4], .little)),
            .bf16 => c.fromBf16(std.mem.readInt(u16, bytes[2 * j ..][0..2], .little)),
        };
    }

    fn width(k: Kind) usize {
        return if (k == .bf16) 2 else 4;
    }

    /// Slot i against a host model of the card's arithmetic: bit for bit, a zero with its sign, NaN with NaN.
    pub fn exact(self: *Case, out: []const u8, slot: usize, want: []const f64, what: []const u8) ?[]const u8 {
        var off: usize = 0;
        for (self.len[0..slot]) |l| off += l;
        for (want, 0..) |w, j| {
            const got = elem(self.kind[slot], out[off..], j);
            if (std.math.isNan(got) and std.math.isNan(w)) continue;
            if (got != w or std.math.signbit(got) != std.math.signbit(w))
                return self.fail("{s}[{d}] is {e} where the host model of the device's arithmetic gives {e}", .{ what, j, got, w });
        }
        return null;
    }

    pub fn count(self: *const Case) usize {
        var n: usize = 0;
        for (self.len[0..self.nout], self.kind[0..self.nout]) |l, k| n += l / width(k);
        return n;
    }

    pub fn nonFinite(self: *const Case, out: []const u8) usize {
        var n: usize = 0;
        var off: usize = 0;
        for (self.len[0..self.nout], self.kind[0..self.nout]) |l, k| {
            if (k != .i32) for (0..l / width(k)) |j| {
                if (!std.math.isFinite(elem(k, out[off..], j))) n += 1;
            };
            off += l;
        }
        return n;
    }

    pub fn poison(self: *Case, p: Ptr, n: usize) !void {
        const buf = try self.rig.a.alloc(u8, n);
        defer self.rig.a.free(buf);
        @memset(buf, 0xff);
        try self.rig.put(p, buf);
    }

    /// The twins' bytes as the host holds them after the other kernels wrote them (appended to `cat` in slot order).
    pub fn gatherAlt(self: *Case) !void {
        self.cat.clearRetainingCapacity();
        for (self.alt[0..self.nout], self.len[0..self.nout]) |p, l| try self.cat.appendSlice(self.rig.a, try self.rig.bytes(p, l));
    }

    const norms = @import("contract_inkling2_dspark_norms.zig");
    const attn_k = @import("contract_inkling2_dspark_attn.zig");
    const head = @import("contract_inkling2_dspark_head.zig");

    fn ns(comptime op: Op) type {
        return switch (op) {
            .mix => norms.mix,
            .addnorm => norms.addnorm,
            .embed => norms.embed,
            .prep => attn_k.prep,
            .attn => attn_k.attn,
            .silu => head.silu,
            .rnn => head.rnn,
            .gates => head.gates,
            .step => head.step,
        };
    }

    pub fn served(op: Op) []const c.Shape {
        return switch (op) {
            inline else => |o| ns(o).served(),
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0) return false;
        try self.begin(shape, fill, seed);
        switch (self.o.op) {
            inline else => |op| return ns(op).prepare(self),
        }
    }

    pub fn run(self: *Case) !void {
        try self.seedInPlace(self.out);
        try self.parasite(&self.kern);
        switch (self.o.op) {
            inline else => |op| try ns(op).launch(self, &self.kern, self.out),
        }
        try self.rig.dev.s.synchronize();
    }

    /// The baseline's bytes on the same inputs (the frozen kernels), or each row apart.
    pub fn replaced(self: *Case) ![]const u8 {
        switch (self.o.mode) {
            .frozen => {
                for (self.alt[0..self.nout], self.len[0..self.nout]) |p, l| try self.poison(p, l);
                try self.seedInPlace(self.alt);
                try self.parasite(&self.base.?);
                switch (self.o.op) {
                    inline else => |op| try ns(op).launch(self, &self.base.?, self.alt),
                }
                try self.rig.dev.s.synchronize();
                try self.gatherAlt();
            },
            .rows, .reference => {
                self.cat.clearRetainingCapacity();
                switch (self.o.op) {
                    inline else => |op| try ns(op).apart(self),
                }
            },
        }
        return self.cat.items;
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.NoFloat64Arm;
    }

    /// The host model; else the baseline's or each row's bytes, with non-finite outputs planted.
    pub fn check(self: *Case, at_: g.Gate) !?[]const u8 {
        if (self.o.mode == .reference) switch (self.o.op) {
            inline else => |op| return ns(op).refCheck(self, at_),
        };
        const out = try self.rig.outputBytes();
        const out_copy = try self.rig.a.dupe(u8, out);
        defer self.rig.a.free(out_copy);
        const want = try self.replaced();
        if (!std.mem.eql(u8, out_copy, want)) {
            const who = if (self.o.mode == .frozen) "baseline's" else "one-row launch's";
            return self.fail("bytes differ from the {s} from byte {d}", .{ who, std.mem.indexOfDiff(u8, out_copy, want).? });
        }
        if (at_ == .nonfinite and self.nonFinite(out_copy) == 0) return "the planted values give no non-finite output: no proof";
        return null;
    }
};

fn stressed(rng: std.Random, f: f64, stress: bool) f64 {
    return if (stress) f * std.math.pow(f64, 2, @floatFromInt(rng.intRangeAtMost(i32, -18, 18))) else f;
}

/// bf16 values: normal, with subnormals and zeros among them, or (stress) over a wide range of exponents.
pub fn fillBf(rng: std.Random, v: []u16, scale: f64, stress: bool) void {
    for (v) |*x| {
        x.* = Case.bits(stressed(rng, scale * rng.floatNorm(f64), stress));
        switch (rng.uintLessThan(u32, 40)) {
            0 => x.* = @intCast(1 + rng.uintLessThan(u32, 127)), // a subnormal
            1 => x.* = @intCast(0x8000 | (1 + rng.uintLessThan(u32, 127))),
            2 => x.* = if (rng.boolean()) 0 else 0x8000,
            else => {},
        }
    }
}

pub fn fillF32(rng: std.Random, v: []f32, scale: f64, stress: bool) void {
    for (v) |*x| {
        x.* = @floatCast(stressed(rng, scale * rng.floatNorm(f64), stress));
        if (rng.uintLessThan(u32, 50) == 0) x.* = if (rng.boolean()) 0 else -0.0;
    }
}

/// A work-group's sum as blk_sum adds it: each sub-group by the card's butterfly, then the partials in order.
pub fn wgSum(items: []const f32) f32 {
    var total: f32 = 0;
    for (0..items.len / 16) |sg| total += Case.reduce16(items[sg * 16 ..][0..16].*);
    return total;
}
