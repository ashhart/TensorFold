//! Looped Qwen3.8 adapter glue (entry, mixer, LoRA): every output's bits against the host replay in loop_ref.zig.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const ref = cuda.kernels.loop_ref;
const d = 5120; // Qwen3.8-27B's hidden width
const rank = 128; // the entry's and mixers' rank
const lora_rank = 16;
const lora_in = 17408; // down_proj's input, the widest a LoRA reads
const stride = 2 * d; // a fused projection's row; the LoRA's slice starts mid-row
const eps: f32 = 1e-5;
const match_eps: f32 = 1e-6;
const Kind = enum { down_entry, down_mix, entry, mix, lora_down, lora_up, sum };
const shapes = [_]c.Shape{
    .{ .rows = 1, .n = d, .k = d },  .{ .rows = 2, .n = d, .k = d },
    .{ .rows = 7, .n = d, .k = d },  .{ .rows = 16, .n = d, .k = d },
    .{ .rows = 33, .n = d, .k = d },
};
fn depth(_: c.Shape) usize {
    return 0;
}
fn name(kind: Kind) []const u8 {
    return switch (kind) {
        .down_entry => "cuda qwen35_loop down entry",
        .down_mix => "cuda qwen35_loop down mixer",
        .entry => "cuda qwen35_loop entry",
        .mix => "cuda qwen35_loop mix",
        .lora_down => "cuda qwen35_loop lora down",
        .lora_up => "cuda qwen35_loop lora up",
        .sum => "cuda qwen35_loop sum",
    };
}
fn spec(kind: Kind) c.Spec {
    return .{ .name = name(kind), .accum = .none, .depth = depth, .out = .raw, .in_place = kind == .mix or kind == .lora_up or kind == .sum, .served = &shapes, .nan = .{ .stated = "FP32 host replay in the kernel's order, NaNs by class" } };
}
fn bfBits(rng: std.Random) u16 {
    return c.toBf16(@as(f32, @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 513))) - 256)) / 128.0);
}
// Host sizes and offsets are computed checked: an overflow is an error, not a wrapped index.
fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b);
}
fn off(row: usize, width: usize, col: usize) !usize {
    return std.math.add(usize, try mul(row, width), col);
}
fn small(rng: std.Random) f32 {
    return @as(f32, @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 129))) - 64)) / 256.0;
}
fn bfAt(b: []const u8, i: usize) !u16 {
    return std.mem.readInt(u16, b[try mul(i, 2)..][0..2], .little);
}
fn f32at(b: []const u8, i: usize) !f32 {
    return @bitCast(std.mem.readInt(u32, b[try mul(i, 4)..][0..4], .little));
}
fn sameBf(bits: u16, want: f32) bool {
    return bits == c.toBf16(want) or (std.math.isNan(c.fromBf16(bits)) and std.math.isNan(want));
}
fn sameF(a: f32, b: f32) bool {
    return @as(u32, @bitCast(a)) == @as(u32, @bitCast(b)) or (std.math.isNan(a) and std.math.isNan(b));
}

test "loop FP32 comparison rejects positive zero against negative zero" {
    try std.testing.expect(!sameF(@bitCast(@as(u32, 0x00000000)), @bitCast(@as(u32, 0x80000000))));
}

test "loop FP32 comparison rejects negative zero against positive zero" {
    try std.testing.expect(!sameF(@bitCast(@as(u32, 0x80000000)), @bitCast(@as(u32, 0x00000000))));
}

test "loop FP32 comparison preserves finite bits and infinity signs" {
    const bits = [_]u32{ 0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x00000001, 0x80000001, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000 };
    for (bits) |value| try std.testing.expect(sameF(@bitCast(value), @bitCast(value)));
    try std.testing.expect(!sameF(@bitCast(@as(u32, 0x3f800000)), @bitCast(@as(u32, 0x3f800001))));
    try std.testing.expect(!sameF(@bitCast(@as(u32, 0x3f800001)), @bitCast(@as(u32, 0x3f800000))));
    try std.testing.expect(!sameF(std.math.inf(f32), -std.math.inf(f32)));
    try std.testing.expect(!sameF(-std.math.inf(f32), std.math.inf(f32)));
}

test "loop FP32 comparison matches NaNs by class only" {
    const nans = [_]u32{ 0x7fc00000, 0x7fc00001, 0xffc12345, 0x7f800001, 0xff800001 };
    for (nans) |a| {
        for (nans) |b| try std.testing.expect(sameF(@bitCast(a), @bitCast(b)));
        for ([_]f32{ 0.0, -0.0, 1.0, std.math.inf(f32), -std.math.inf(f32) }) |value| {
            try std.testing.expect(!sameF(@bitCast(a), value));
            try std.testing.expect(!sameF(value, @bitCast(a)));
        }
    }
}

const Case = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    kind: Kind,
    rows: usize = 0,
    n: usize = 0, // rows plus the guard row past them
    // Host copies (bf16 bits for activations, FP32 for the rest); every kind uses the ones it reads.
    x: []u16 = &.{},
    y: []u16 = &.{},
    w0: []f32 = &.{},
    w1: []f32 = &.{},
    mat: []f32 = &.{},
    u: []f32 = &.{},
    g0: []f32 = &.{},
    g1: []f32 = &.{},
    mat_bf: []u16 = &.{},
    dev: [9]u64 = @splat(0),
    msg: [200]u8 = undefined,
    const vt = g.hooks(Case);
    fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.kind), .ctx = self, .vt = &vt, .control = null };
    }
    fn free(self: *Case) void {
        const a = self.rig.gpu.gpa;
        inline for (.{ "x", "y", "w0", "w1", "mat", "u", "g0", "g1", "mat_bf" }) |field| {
            a.free(@field(self, field));
            @field(self, field) = &.{};
        }
    }
    fn deinit(self: *Case) void {
        self.free();
        self.rig.deinit();
    }
    fn fill32(a: std.mem.Allocator, n: usize, rng: std.Random) ![]f32 {
        const out = try a.alloc(f32, n);
        for (out) |*v| v.* = small(rng);
        return out;
    }
    fn fillBf(a: std.mem.Allocator, n: usize, rng: std.Random) ![]u16 {
        const out = try a.alloc(u16, n);
        for (out) |*v| v.* = bfBits(rng);
        return out;
    }
    fn in_(self: *Case, s: anytype) !u64 {
        return self.rig.input(std.mem.sliceAsBytes(s));
    }
    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n != d or shape.k != d or shape.rows == 0 or shape.rows > 64) return false;
        self.rig.reset();
        self.free();
        const a = self.rig.gpu.gpa;
        const n = try std.math.add(usize, shape.rows, 1);
        self.n = n;
        self.rows = shape.rows;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const width: usize = switch (self.kind) {
            .lora_down => lora_in,
            .lora_up => stride,
            else => d,
        };
        self.x = try fillBf(a, try mul(n, width), rng);
        self.y = try fillBf(a, try mul(n, d), rng);
        self.w0 = try fill32(a, d, rng);
        self.w1 = try fill32(a, d, rng);
        self.g0 = try fill32(a, d, rng);
        self.g1 = try fill32(a, d, rng);
        self.u = try fill32(a, try mul(n, rank), rng);
        self.mat = try fill32(a, @max(rank * 2 * d, d * rank), rng);
        self.mat_bf = try fillBf(a, @max(lora_in * lora_rank, lora_rank * d), rng);
        if (fill == .nonfinite) {
            const specials = [_]u16{ 0x7fc0, 0x7f80, 0xff80 };
            for (specials, 0..) |v, i| if (i < self.rows) {
                self.x[try off(i, width, 7)] = v;
            };
        }
        const params = [3]i32{ 0, 0, @intCast(self.rows) };
        self.dev[8] = try self.in_(&params);
        switch (self.kind) {
            .down_entry, .down_mix => {
                self.dev[0] = try self.in_(self.x);
                self.dev[1] = try self.in_(self.w0);
                self.dev[2] = if (self.kind == .down_entry) try self.in_(self.y) else 0;
                self.dev[3] = try self.in_(self.w1);
                self.dev[4] = try self.in_(self.mat);
                self.dev[5] = try self.rig.output(try mul(try mul(n, rank), 4));
            },
            .entry => {
                self.dev[0] = try self.in_(self.y); // anchor
                self.dev[1] = try self.in_(self.x); // s_prev
                self.dev[2] = try self.in_(self.w0);
                self.dev[3] = try self.in_(self.u);
                self.dev[4] = try self.in_(self.mat);
                self.dev[5] = try self.in_(self.g0);
                self.dev[6] = try self.in_(self.g1);
                self.dev[7] = try self.rig.output(try mul(try mul(n, d), 2));
            },
            .mix => {
                self.dev[0] = try self.rig.output(try mul(try mul(n, d), 2));
                self.dev[1] = try self.in_(self.u);
                self.dev[2] = try self.in_(self.mat);
                self.dev[3] = try self.in_(self.g0);
                self.dev[4] = try self.in_(self.g1);
            },
            .lora_down => {
                self.dev[0] = try self.in_(self.x);
                self.dev[1] = try self.in_(self.mat_bf);
                self.dev[2] = try self.rig.output(try mul(try mul(n, lora_rank), 2));
            },
            .sum => {
                self.dev[0] = try self.rig.output(try mul(try mul(n, d), 2)); // h, summed in place
                self.dev[1] = try self.in_(self.y);
            },
            .lora_up => {
                self.dev[0] = try self.rig.output(try mul(try mul(n, stride), 2));
                self.dev[1] = try self.in_(self.y[0..try mul(n, lora_rank)]);
                self.dev[2] = try self.in_(self.mat_bf);
            },
        }
        return true;
    }
    fn upload(self: *Case, ptr: u64, bytes: []const u8) !void {
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = ptr, .len = bytes.len }).upload(0, bytes);
    }
    pub fn run(self: *Case) !void {
        var a: cuda.Args = .{};
        const p = self.dev[8];
        switch (self.kind) {
            .down_entry, .down_mix => {
                for (self.dev[0..6]) |ptr| a.add(ptr);
                a.add(@as(c_int, d));
                a.add(@as(c_int, rank));
                a.add(eps);
            },
            .entry => {
                for (self.dev[0..8]) |ptr| a.add(ptr);
                a.add(@as(c_int, d));
                a.add(@as(c_int, rank));
                a.add(eps);
                a.add(match_eps);
            },
            .mix => {
                try self.upload(self.dev[0], std.mem.sliceAsBytes(self.x[0..try mul(self.n, d)]));
                for (self.dev[0..5]) |ptr| a.add(ptr);
                a.add(@as(c_int, d));
                a.add(@as(c_int, rank));
            },
            .lora_down => {
                for (self.dev[0..3]) |ptr| a.add(ptr);
                a.add(@as(c_int, lora_in));
                a.add(@as(c_int, lora_rank));
            },
            .sum => {
                try self.upload(self.dev[0], std.mem.sliceAsBytes(self.x[0..try mul(self.n, d)]));
                a.add(self.dev[0]);
                a.add(self.dev[1]);
                a.add(self.dev[0]);
                a.add(@as(c_int, d));
            },
            .lora_up => {
                try self.upload(self.dev[0], std.mem.sliceAsBytes(self.x[0..try mul(self.n, stride)]));
                for (self.dev[0..3]) |ptr| a.add(ptr);
                a.add(@as(c_int, d));
                a.add(@as(c_int, lora_rank));
                a.add(@as(c_int, stride));
                a.add(@as(c_int, d));
            },
        }
        a.add(p);
        const grid: cuda.launch.Dim3 = switch (self.kind) {
            .down_entry, .down_mix => .{ .x = @intCast(self.rows + 1), .y = rank },
            .lora_down => .{ .x = @intCast(self.rows + 1), .y = lora_rank },
            else => .{ .x = @intCast(self.rows + 1) },
        };
        try cuda.launch.launch(self.f, .{ .grid = grid, .block = .{ .x = 256 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }
    pub fn count(self: *Case) usize {
        return mul(self.rows, d) catch unreachable; // prepare refuses more than 64 rows
    }
    pub fn reference(_: *Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    fn fail(self: *Case, row: usize, col: usize, what: []const u8) !?[]const u8 {
        return try std.fmt.bufPrint(&self.msg, "row {d} column {d}: {s}", .{ row, col, what });
    }
    fn floats(a: std.mem.Allocator, bits: []const u16) ![]f32 {
        const out = try a.alloc(f32, bits.len);
        for (out, bits) |*v, b| v.* = c.fromBf16(b);
        return out;
    }
    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const out = try self.rig.outputBytes();
        const x = try floats(a, self.x);
        defer a.free(x);
        const y = try floats(a, self.y);
        defer a.free(y);
        const mb = try floats(a, self.mat_bf);
        defer a.free(mb);
        var row_out: [stride]f32 = undefined;
        var u_row: [rank]f32 = undefined;
        var t_row: [lora_rank]f32 = undefined;
        for (0..self.rows) |row| switch (self.kind) {
            .down_entry, .down_mix => {
                const two = self.kind == .down_entry;
                ref.down(x[try off(row, d, 0)..][0..d], self.w0, if (two) y[try off(row, d, 0)..][0..d] else null, self.w1, self.mat, rank, eps, &u_row);
                for (u_row, 0..) |v, k| if (!sameF(try f32at(out, try off(row, rank, k)), v)) return self.fail(row, k, "down differs");
            },
            .entry => {
                ref.entry(y[try off(row, d, 0)..][0..d], x[try off(row, d, 0)..][0..d], self.w0, self.u[try off(row, rank, 0)..][0..rank], self.mat, self.g0, self.g1, eps, match_eps, row_out[0..d]);
                for (row_out[0..d], 0..) |v, i| if (!sameBf(try bfAt(out, try off(row, d, i)), v)) return self.fail(row, i, "entry differs");
            },
            .mix => {
                @memcpy(row_out[0..d], x[try off(row, d, 0)..][0..d]);
                ref.mix(row_out[0..d], self.u[try off(row, rank, 0)..][0..rank], self.mat, self.g0, self.g1);
                for (row_out[0..d], 0..) |v, i| if (!sameBf(try bfAt(out, try off(row, d, i)), v)) return self.fail(row, i, "mix differs");
            },
            .lora_down => {
                ref.loraDown(x[try off(row, lora_in, 0)..][0..lora_in], mb, lora_rank, &t_row);
                for (t_row, 0..) |v, k| if (!sameBf(try bfAt(out, try off(row, lora_rank, k)), v)) return self.fail(row, k, "lora down differs");
            },
            .sum => {
                for (0..d) |i| if (!sameBf(try bfAt(out, try off(row, d, i)), x[try off(row, d, i)] + y[try off(row, d, i)])) return self.fail(row, i, "sum differs");
            },
            .lora_up => {
                @memcpy(row_out[0..stride], x[try off(row, stride, 0)..][0..stride]);
                ref.loraUp(&row_out, d, d, y[try off(row, lora_rank, 0)..][0..lora_rank], mb);
                for (row_out, 0..) |v, i| if (!sameBf(try bfAt(out, try off(row, stride, i)), v)) return self.fail(row, i, "lora up differs");
            },
        };
        const last = self.rows;
        switch (self.kind) {
            .down_entry, .down_mix => if (!std.mem.allEqual(u8, out[try off(last, rank * 4, 0)..][0 .. rank * 4], 0xff)) return self.fail(last, 0, "past-row u changed"),
            .entry => if (!std.mem.allEqual(u8, out[try off(last, d * 2, 0)..][0 .. d * 2], 0xff)) return self.fail(last, 0, "past-row out changed"),
            .mix => for (0..d) |i| if (try bfAt(out, try off(last, d, i)) != self.x[try off(last, d, i)]) return self.fail(last, i, "past-row x changed"),
            .sum => for (0..d) |i| if (try bfAt(out, try off(last, d, i)) != self.x[try off(last, d, i)]) return self.fail(last, i, "past-row h changed"),
            .lora_down => if (!std.mem.allEqual(u8, out[try off(last, lora_rank * 2, 0)..][0 .. lora_rank * 2], 0xff)) return self.fail(last, 0, "past-row t changed"),
            .lora_up => for (0..stride) |i| if (try bfAt(out, try off(last, stride, i)) != self.x[try off(last, stride, i)]) return self.fail(last, i, "past-row out changed"),
        }
        return null;
    }
};

pub const Set = struct {
    module: ?cuda.Module = null,
    cases: [7]Case = undefined,
    count: usize = 0,
    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        self.module = try cuda.Module.load(gpu.d, cuda.kernels.qwen35_loop);
        const symbols = [_][:0]const u8{ "qwen35_loop_down", "qwen35_loop_down", "qwen35_loop_entry", "qwen35_loop_mix", "qwen35_loop_lora_down", "qwen35_loop_lora_up", "qwen35_loop_sum" };
        inline for (std.meta.tags(Kind), symbols) |kind, symbol| {
            const item = &self.cases[self.count];
            item.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = try self.module.?.function(symbol), .kind = kind };
            self.count += 1;
            try kernels.append(gpu.gpa, item.kernel());
        }
    }
    pub fn deinit(self: *Set) void {
        for (self.cases[0..self.count]) |*item| item.deinit();
        if (self.module) |*module| module.unload();
    }
};
