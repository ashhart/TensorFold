//! Clef-2's stream expansion, lexical add, residual injection and final BF16 conversion.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const common = @import("contract_clef_common.zig");

fn depth(s: c.Shape) usize {
    return s.k - 1;
}

fn shapes(comptime n: usize, comptime k: usize) []const c.Shape {
    return &.{
        .{ .rows = 5, .n = n, .k = k },
        .{ .rows = 17, .n = n, .k = k },
        .{ .rows = 8192, .n = n, .k = k },
    };
}

pub const Case = struct {
    pub const Which = enum { embed, add, cast, inject_first, inject_bf16, inject_f32 };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    f: cuda.Function,
    which: Which,
    control: bool,
    n: usize = 0,
    h: []f32 = &.{},
    x: []f32 = &.{},
    coeff: []u16 = &.{},
    initial: u64 = 0,
    input: u64 = 0,
    scale: u64 = 0,
    out: u64 = 0,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        const symbol = switch (which) {
            .inject_first => contract.registry.clefSymbol("residual.inject_bf16"),
            inline else => |op| contract.registry.clefSymbol("residual." ++ @tagName(op)),
        };
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .f = try module.function(symbol), .which = which, .control = control };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn injecting(self: *const Case) bool {
        return self.which == .inject_first or self.which == .inject_bf16 or self.which == .inject_f32;
    }

    fn spec(self: *const Case) c.Spec {
        const sum = self.which == .add or self.injecting();
        const first = self.which == .inject_first;
        const name: []const u8 = switch (self.which) {
            .inject_first => if (self.control) "control clef_cuda residual.inject_bf16 skips first rounding" else "clef_cuda residual.inject_bf16 first",
            inline .inject_bf16, .inject_f32 => |op| if (self.control) "control clef_cuda residual." ++ @tagName(op) ++ " rounds late layer" else "clef_cuda residual." ++ @tagName(op),
            inline else => |op| if (self.control) "control clef_cuda residual." ++ @tagName(op) ++ " omits final block" else "clef_cuda residual." ++ @tagName(op),
        };
        return .{
            .name = name,
            .accum = if (sum) .f32 else .none,
            .depth = depth,
            .out = if (self.which == .cast) .bf16 else .f32,
            .store = if (first) .bf16 else null,
            .in_place = sum,
            .tiles = .{ .{ .size = 1 }, .{}, .{} },
            .served = if (sum) shapes(8192, 2) else if (self.which == .cast) shapes(2048, 1) else shapes(8192, 1),
            .sums = if (first) .{ .bf16 = 0, .why = "first-layer residuals round immediately to BF16 after the two-term sum" } else .{},
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn count(self: *Case) usize {
        return self.n;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 8192 or shape.n != self.spec().served[0].n or shape.k != self.spec().served[0].k) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        const a = self.arena.allocator();
        self.n = shape.rows * shape.n;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.x = try a.alloc(f32, if (self.which == .add) self.n else shape.rows * 2048);
        for (self.x) |*v| v.* = if (fill == .stress) 1 else 4 * rng.float(f32) - 2;
        if (fill == .nonfinite) {
            self.x[0] = std.math.nan(f32);
            self.x[2048] = std.math.inf(f32);
            self.x[4096] = -std.math.inf(f32);
            self.x[6144] = std.math.inf(f32);
            self.x[6145] = -std.math.inf(f32);
        }
        if (self.which == .cast) {
            self.x[1] = 1 + 1.0 / 256.0;
            self.x[2] = 1 + 3.0 / 256.0;
        }
        if (self.which == .embed or self.which == .inject_bf16 or self.which == .inject_first) {
            const bits = try a.alloc(u16, self.x.len);
            for (bits, self.x) |*b, *x| {
                b.* = c.toBf16(x.*);
                x.* = c.fromBf16(b.*);
            }
            self.input = try self.rig.input(std.mem.sliceAsBytes(bits));
        } else self.input = try self.rig.input(std.mem.sliceAsBytes(self.x));
        if (self.spec().in_place) {
            self.h = try a.alloc(f32, self.n);
            for (self.h) |*v| {
                const x = if (fill == .stress) @as(f32, 65536) else rng.float(f32) * 2 - 1;
                v.* = if (self.which == .inject_first) c.fromBf16(c.toBf16(x)) else x;
            }
            if (fill == .nonfinite) self.h[3 * shape.n] = -std.math.inf(f32);
            self.initial = try self.rig.input(std.mem.sliceAsBytes(self.h));
        }
        if (self.injecting()) {
            self.coeff = try a.alloc(u16, shape.rows * 4);
            for (self.coeff) |*v| v.* = c.toBf16(if (fill == .stress) 1 else rng.float(f32) * 2);
            if (fill == .nonfinite) self.coeff[3 * 4] = c.toBf16(1);
            self.scale = try self.rig.input(std.mem.sliceAsBytes(self.coeff));
        }
        self.out = try self.rig.output(self.n * c.size(self.spec().out));
        return true;
    }

    pub fn run(self: *Case) !void {
        if (self.spec().in_place) try common.copy(&self.rig, self.out, self.initial, self.n * 4);
        const blocks = self.n / 256 - @as(usize, @intFromBool(self.control and !self.injecting()));
        switch (self.which) {
            .embed, .cast => try common.launch(&self.rig, self.f, blocks, 1, 256, .{ self.input, self.out }),
            .add => try common.launch(&self.rig, self.f, blocks, 1, 256, .{ self.out, self.input }),
            else => {
                const first: u8 = @intFromBool((self.which == .inject_first) != self.control);
                try common.launch(&self.rig, self.f, blocks, 1, 256, .{ self.out, self.input, self.scale, first });
            },
        }
    }

    fn value(self: *const Case, i: usize, acc: c.Accum) f64 {
        if (self.which == .cast) return common.bf(self.x[i]);
        const j = (i / 8192) * 2048 + i % 2048;
        if (self.which == .embed) return self.x[j];
        var term: f64 = if (self.which == .add) self.x[i] else @as(f64, self.x[j]) * c.fromBf16(self.coeff[i / 2048]);
        if (self.injecting()) term = if (self.which == .inject_f32) common.narrow(term, .f32) else common.bf(term);
        const sum = common.narrow(common.narrow(self.h[i], acc) + common.narrow(term, acc), acc);
        return if (self.which == .inject_first) common.bf(sum) else sum;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*w, *m, i| {
            w.* = self.value(i, .none);
            m.* = if (self.spec().in_place) @abs(self.h[i]) + @abs(w.* - self.h[i]) else 0;
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, _: g.Order, out: []f64) !void {
        for (out, 0..) |*x, i| x.* = self.value(i, acc);
    }

    /// Compare in place to avoid three record-sized float64 buffers for the 8192-token envelope.
    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        const elem = self.spec().out;
        for (0..self.n) |i| {
            const want = self.value(i, .f32);
            const got = c.read(elem, out, i);
            if (gate == .nonfinite) {
                if (c.classOf(want) != c.classOf(got)) return "residual output changed a nonfinite class";
            } else if (want != got) return "residual value differs at a stream or rounding boundary";
        }
        return null;
    }
};
