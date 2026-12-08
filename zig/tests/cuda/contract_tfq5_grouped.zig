//! The grouped TFQ5 experts under the contract on CUDA: the per-pair kernels' bytes, each with a dropped-item control.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const fmt = cuda.tfq3_format.tfq5;
const prompt = cuda.tfq5_prompt;

const experts: u32 = 3;
const top_k: u32 = 2;
const stride: u32 = 3; // two routed picks and one skipped slot a row
const flags: u32 = 6; // bf16 x, fp32 ey and activations, as Flash Next runs them
const rule = "as the per-pair kernel it replaces gives them: NaN and infinite inputs";
/// Each expert's gate, up and down rates: all eight between them.
const rates = [experts][3]u32{ .{ 10, 4, 7 }, .{ 3, 9, 5 }, .{ 6, 8, 10 } };

pub const Op = enum { gu, down };

fn noDepth(_: c.Shape) usize {
    return 0;
}

/// shape.rows token rows, shape.n outputs and shape.k inputs a pair; Qwen4-35B-A3B's experts are 512 by 2,048.
pub fn spec(op: Op, dropped: bool) c.Spec {
    const names = [_][]const u8{ "cuda flashnext tfq5 grouped gate / up tf_tfq5_moe_gu_grouped + tf_tfq5_moe_finish_grouped", "cuda flashnext tfq5 grouped down tf_tfq5_moe_down_grouped" };
    const faults = [_][]const u8{ "cuda flashnext tfq5 control: grouped gate / up, one item short", "cuda flashnext tfq5 control: grouped down, one item short" };
    const i: usize = @backingInt(op);
    const gu = &[_]c.Shape{ .{ .rows = 17, .n = 512, .k = 2048 }, .{ .rows = 65, .n = 512, .k = 2048 }, .{ .rows = 300, .n = 512, .k = 2048 } };
    const dn = &[_]c.Shape{ .{ .rows = 17, .n = 2048, .k = 512 }, .{ .rows = 65, .n = 2048, .k = 512 }, .{ .rows = 300, .n = 2048, .k = 512 } };
    const edge: c.Tile = .{ .size = 128, .step = 128, .min = 128 };
    return .{ .name = if (dropped) faults[i] else names[i], .accum = .none, .depth = noDepth, .out = .f32, .replaces = if (op == .gu) "tf_tfq5_moe_gu_swiglu" else "tf_tfq5_moe_down", .nan = .{ .stated = rule }, .tiles = .{ .{ .size = prompt.tile, .step = 1, .min = 1 }, edge, edge }, .served = if (op == .gu) gu else dn };
}

/// One grouped launch on a host-built plan, and the per-pair launch it replaces on the same inputs.
pub const Grouped = struct {
    rig: rig_.Rig,
    op: Op,
    dropped: bool,
    fns: prompt.Grouped,
    old: cuda.Function,
    shape: c.Shape = undefined,
    items: u32 = 0,
    dev: [10]u64 = @splat(0), // words, scales, su_sv, metas, lut, x, picks, items, counts, members
    out: u64 = 0,
    base: u64 = 0,
    sums: u64 = 0,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Grouped) void {
        self.rig.deinit();
    }

    const vt = g.hooks(Grouped);

    pub fn kernel(self: *Grouped) g.Kernel {
        return .{ .spec = spec(self.op, self.dropped), .ctx = self, .vt = &vt, .control = if (self.dropped) .shapes else null };
    }

    fn dims(self: *Grouped) u32 {
        return @intCast(if (self.op == .gu) self.shape.k else self.shape.n);
    }

    fn inter(self: *Grouped) u32 {
        return @intCast(if (self.op == .gu) self.shape.n else self.shape.k);
    }

    pub fn prepare(self: *Grouped, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const d = self.dims();
        const n = self.inter();
        // three experts at mixed rates: gate, up, down each its own words, scales, su and sv (the second shares su)
        var metas: [experts]fmt.ExpertMeta = undefined;
        var words: u64 = 0;
        const block: u32 = @intCast(fmt.matScales(n, d));
        const vec: u32 = 3 * (d + n);
        for (&metas, rates, 0..) |*m, r, e| {
            m.* = std.mem.zeroes(fmt.ExpertMeta);
            m.gate_rate_x2 = r[0];
            m.up_rate_x2 = r[1];
            m.down_rate_x2 = r[2];
            m.gate_word_off = words;
            words += try fmt.tensorU32Words(n, d, r[0]);
            m.up_word_off = words;
            words += try fmt.tensorU32Words(n, d, r[1]);
            m.down_word_off = words;
            words += try fmt.tensorU32Words(d, n, r[2]);
            const sc: u32 = @intCast(e * 3 * block);
            m.gate_sc_off = sc;
            m.up_sc_off = sc + block;
            m.down_sc_off = sc + 2 * block;
            const v: u32 = @intCast(e * vec);
            m.gate_su_off = v;
            m.gate_sv_off = v + d;
            m.up_su_off = if (e == 1) v else v + d + n;
            m.up_sv_off = v + 2 * d + n;
            m.down_su_off = v + 2 * d + 2 * n;
            m.down_sv_off = v + 2 * d + 3 * n;
            m.flags = if (e == 2) 0x2A else 0x3F;
        }
        const w = try a.alloc(u32, @intCast(words));
        defer a.free(w);
        for (w) |*v| v.* = rng.int(u32);
        const sc = try a.alloc(f16, experts * 3 * block);
        defer a.free(sc);
        for (sc) |*v| v.* = @floatCast(rng.float(f32) * 0.2 + 0.01);
        const sv = try a.alloc(f16, experts * vec);
        defer a.free(sv);
        for (sv) |*v| v.* = if (rng.boolean()) 1 else -1;
        var lut: [2048]f16 = undefined;
        for (&lut) |*v| v.* = @floatCast(rng.float(f32) * 3 - 1.5);
        const pairs = shape.rows * stride;
        const pick = try a.alloc(i32, pairs);
        defer a.free(pick);
        for (0..shape.rows) |r| {
            const first = rng.uintLessThan(u32, experts);
            pick[r * stride] = @intCast(first);
            pick[r * stride + 1] = @intCast((first + 1 + rng.uintLessThan(u32, experts - 1)) % experts);
            pick[r * stride + 2] = experts;
        }
        // the router's plan: experts in id order, each one's pairs in pair order, cut into items
        var items: std.ArrayList(i32) = .empty;
        defer items.deinit(a);
        var members: std.ArrayList(i32) = .empty;
        defer members.deinit(a);
        for (0..experts) |e| {
            var held: usize = 0;
            for (pick, 0..) |p, at| if (p == e) {
                if (held % prompt.tile == 0) try items.appendSlice(a, &.{ @intCast(e), @intCast(members.items.len), 0 });
                try members.append(a, @intCast(at));
                items.items[items.items.len - 1] += 1;
                held += 1;
            };
        }
        self.items = @intCast(items.items.len / 3);
        const counts = [1]i32{@intCast(self.items - @intFromBool(self.dropped))};
        // inputs: gate / up reads a token's bf16 row, down a routed pair's fp32 activations
        const gu = self.op == .gu;
        const x_len = if (gu) shape.rows * shape.k else shape.rows * top_k * shape.k;
        const x = try a.alloc(u32, x_len);
        defer a.free(x);
        for (x) |*v| v.* = @bitCast(rng.float(f32) * 2 - 1);
        if (fill == .nonfinite) {
            x[3] = @bitCast(std.math.nan(f32));
            if (x_len > shape.k + 5) x[shape.k + 5] = @bitCast(std.math.inf(f32));
            if (x_len > 2 * shape.k + 9) x[2 * shape.k + 9] = @bitCast(-std.math.inf(f32));
        }
        if (gu) for (x[0 .. x_len / 2], 0..) |*v, i| {
            v.* = @as(u32, c.toBf16(@bitCast(x[2 * i]))) | (@as(u32, c.toBf16(@bitCast(x[2 * i + 1]))) << 16);
        };
        const rig = &self.rig;
        const xb = if (gu) std.mem.sliceAsBytes(x[0 .. x_len / 2]) else std.mem.sliceAsBytes(x);
        self.dev = .{
            try rig.input(std.mem.sliceAsBytes(w)),
            try rig.input(std.mem.sliceAsBytes(sc)),
            try rig.input(std.mem.sliceAsBytes(sv)),
            try rig.input(std.mem.asBytes(&metas)),
            try rig.input(std.mem.asBytes(&lut)),
            try rig.input(xb),
            try rig.input(std.mem.sliceAsBytes(pick)),
            try rig.input(std.mem.sliceAsBytes(items.items)),
            try rig.input(std.mem.sliceAsBytes(&counts)),
            try rig.input(std.mem.sliceAsBytes(members.items)),
        };
        self.out = try rig.output(self.count() * 4);
        self.base = try rig.scratch(self.count() * 4);
        self.sums = try rig.scratch(shape.rows * top_k * 2 * @as(usize, n) * 4);
        return true;
    }

    pub fn count(self: *Grouped) usize {
        const s = self.shape;
        return if (self.op == .gu) s.rows * top_k * s.n else s.rows * stride * s.n;
    }

    /// prompt.launch's kernels on one chunk: gate / up sums then finish into act, or down into ey.
    pub fn run(self: *Grouped) !void {
        const s = self.shape;
        const dv = self.dev;
        var a: cuda.Args = .{};
        if (self.op == .gu) {
            inline for (.{ dv[0], dv[1], dv[2], dv[3], dv[4], dv[5], dv[7], dv[8], dv[9], self.sums }) |v| a.add(v);
            inline for (.{ self.dims(), self.inter(), experts, top_k, stride, self.dims(), @as(u32, 1), flags }) |v| a.add(v);
            try cuda.launch.launch(self.fns.gu, .{ .grid = .{ .x = @intCast(s.n / 128 * 2), .y = self.items + 2 }, .block = .{ .x = 256 } }, self.rig.s, &a);
            var b: cuda.Args = .{};
            inline for (.{ dv[2], dv[3], dv[6], self.sums, self.out, self.base }) |v| b.add(v);
            inline for (.{ self.dims(), self.inter(), experts, top_k, stride, stride, @backingInt(fmt.MoeActMode.swiglu_plain) }) |v| b.add(v);
            inline for (.{ @as(f32, 0), @as(f32, 0), flags }) |v| b.add(v);
            try cuda.launch.launch(self.fns.finish, .{ .grid = .{ .x = @intCast(s.n / 128), .y = @intCast(s.rows * top_k) }, .block = .{ .x = 32 } }, self.rig.s, &b);
        } else {
            inline for (.{ dv[0], dv[1], dv[2], dv[3], dv[4], dv[5], dv[7], dv[8], dv[9], self.out }) |v| a.add(v);
            inline for (.{ self.dims(), self.inter(), experts, top_k, stride, stride, flags }) |v| a.add(v);
            try cuda.launch.launch(self.fns.down, .{ .grid = .{ .x = @intCast(s.n / 128), .y = self.items + 2 }, .block = .{ .x = 256 } }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    /// The per-pair kernel as tfq5.Kernels.moe launches it, into a buffer poisoned as the rig's output is.
    pub fn replaced(self: *Grouped) ![]const u8 {
        const s = self.shape;
        const dv = self.dev;
        const poison: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.base, .len = self.count() * 4 };
        try poison.fill8(0xff, self.rig.s.handle);
        var a: cuda.Args = .{};
        inline for (.{ dv[0], dv[1], dv[2], dv[3], dv[4], dv[5], dv[6], self.base }) |v| a.add(v);
        inline for (.{ self.dims(), self.inter(), experts, top_k, stride }) |v| a.add(v);
        if (self.op == .gu) {
            a.add(self.dims());
            a.add(@backingInt(fmt.MoeActMode.swiglu_plain));
            inline for (.{ @as(f32, 0), @as(f32, 0) }) |v| a.add(v);
        } else a.add(stride);
        a.add(flags);
        try cuda.launch.launch(self.old, .{ .grid = .{ .x = @intCast(s.n / 128), .y = @intCast(s.rows * top_k) }, .block = .{ .x = 256 } }, self.rig.s, &a);
        return self.rig.bytes(self.base, self.count() * 4);
    }

    /// Gate 1: the per-pair kernel's bytes, with some routed output non-finite: the planted values.
    pub fn check(self: *Grouped, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from the per-pair kernel's", .{ at, got.len });
        const row_len = self.shape.n;
        for (0..self.count()) |i| {
            if (self.op == .down and (i / row_len) % stride >= top_k) continue;
            if (c.classOf(c.read(.f32, got, i)) != .finite) return null;
        }
        return try std.fmt.bufPrint(&self.msg, "no routed output is non-finite: the planted values prove nothing", .{});
    }

    /// Never asked: a replacement's gates 1 and 3 compare bytes, and it declares no sums for gate 4.
    pub fn reference(_: *Grouped, _: []f64, _: []f64) !void {
        return error.ReplacementHasNoFloat64Reference;
    }
};

/// The two grouped launches, then each launched one item short as its planted control.
pub const Set = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    tests: [4]Grouped,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.tfq5);
        errdefer self.mod.unload();
        const fns = try prompt.Grouped.init(self.mod);
        for (&self.tests, 0..) |*t, i| {
            const op: Op = if (i % 2 == 0) .gu else .down;
            const old = try self.mod.function(if (op == .gu) "tf_tfq5_moe_gu_swiglu" else "tf_tfq5_moe_down");
            t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .op = op, .dropped = i >= 2, .fns = fns, .old = old };
        }
        errdefer for (&self.tests) |*t| t.deinit();
        for (&self.tests) |*t| try list.append(a, t.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.tests) |*t| t.deinit();
        self.mod.unload();
        self.a.destroy(self);
    }
};
