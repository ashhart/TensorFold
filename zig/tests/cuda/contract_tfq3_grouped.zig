//! The grouped TFQ3 experts under the contract on CUDA: the per-pair kernels' bytes, each with a dropped-item control.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const data = @import("tfq3_test_data.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const fmt = cuda.tfq3_format;
const groups = cuda.tfq3_groups;

const experts: u32 = 3;
const top_k: u32 = 2;
const stride: u32 = 3; // two routed picks and one skipped slot a row
const rule = "as the per-pair kernel it replaces gives them: NaN and infinite inputs";

pub const Op = enum { gu, down };
pub const Entry = struct { op: Op, rows: usize };
pub const entries = [_]Entry{ .{ .op = .gu, .rows = groups.narrow_rows }, .{ .op = .gu, .rows = groups.wide_rows }, .{ .op = .down, .rows = groups.narrow_rows }, .{ .op = .down, .rows = groups.wide_rows } };

fn noDepth(_: c.Shape) usize {
    return 0;
}

/// shape.rows token rows, shape.n outputs and shape.k inputs a pair; Flash Next's layer is 2,560 by 640.
pub fn spec(e: Entry, dropped: bool) c.Spec {
    const names = [_][]const u8{ "cuda flashnext tfq3 grouped gate / up tf_tfq3_moe_gu_swiglu_grouped8", "cuda flashnext tfq3 grouped gate / up tf_tfq3_moe_gu_swiglu_grouped16", "cuda flashnext tfq3 grouped down tf_tfq3_moe_down_grouped8", "cuda flashnext tfq3 grouped down tf_tfq3_moe_down_grouped16" };
    const faults = [_][]const u8{ "cuda flashnext tfq3 control: grouped8 gate / up, one item short", "cuda flashnext tfq3 control: grouped16 gate / up, one item short", "cuda flashnext tfq3 control: grouped8 down, one item short", "cuda flashnext tfq3 control: grouped16 down, one item short" };
    const i = @as(usize, @backingInt(e.op)) * 2 + @intFromBool(e.rows == groups.wide_rows);
    const gu = &[_]c.Shape{ .{ .rows = 17, .n = 640, .k = 2560 }, .{ .rows = 64, .n = 640, .k = 2560 }, .{ .rows = 300, .n = 640, .k = 2560 } };
    const dn = &[_]c.Shape{ .{ .rows = 17, .n = 2560, .k = 640 }, .{ .rows = 64, .n = 2560, .k = 640 }, .{ .rows = 300, .n = 2560, .k = 640 } };
    const edge: c.Tile = .{ .size = 128, .step = 128, .min = 128 };
    return .{ .name = if (dropped) faults[i] else names[i], .accum = .none, .depth = noDepth, .out = if (e.op == .gu) .f16 else .f32, .replaces = if (e.op == .gu) "tf_tfq3_moe_gu_swiglu" else "tf_tfq3_moe_down", .nan = .{ .stated = rule }, .tiles = .{ .{ .size = e.rows, .step = 1, .min = 1 }, edge, edge }, .served = if (e.op == .gu) gu else dn };
}

/// One grouped launch on a host-built plan, and the per-pair launch it replaces on the same inputs.
pub const Grouped = struct {
    rig: rig_.Rig,
    entry: Entry,
    dropped: bool,
    f: cuda.Function,
    old: cuda.Function,
    shape: c.Shape = undefined,
    items: u32 = 0,
    dev: [9]u64 = @splat(0), // words, scales, metas, tables, x, picks, items, counts, members
    out: u64 = 0,
    base: u64 = 0,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Grouped) void {
        self.rig.deinit();
    }

    const vt = g.hooks(Grouped);

    pub fn kernel(self: *Grouped) g.Kernel {
        return .{ .spec = spec(self.entry, self.dropped), .ctx = self, .vt = &vt, .control = if (self.dropped) .shapes else null };
    }

    pub fn prepare(self: *Grouped, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n: u32 = @intCast(shape.n);
        const k: u32 = @intCast(shape.k);
        const matrices: u32 = if (self.entry.op == .gu) 2 else 1;
        // experts of 3, 4 and 5 bits, each its own words and scales
        var metas: [experts]fmt.TfpwExpertMeta = undefined;
        var words: u64 = 0;
        const block: u32 = @intCast(fmt.tensorScales(n, k));
        for (&metas, 0..) |*m, i| {
            const bits: u32 = @intCast(i + 3);
            const size = fmt.tensorWords(n, k, bits);
            m.* = std.mem.zeroes(fmt.TfpwExpertMeta);
            m.b_bits = bits;
            const sc: u32 = @intCast(i * 2 * block);
            m.gate_word_off = words;
            m.down_word_off = words;
            m.gate_sc_off = sc;
            m.down_sc_off = sc;
            m.up_word_off = words + (matrices - 1) * size;
            m.up_sc_off = sc + (matrices - 1) * block;
            words += matrices * size;
        }
        const w = try a.alloc(u32, @intCast(words));
        defer a.free(w);
        for (w) |*v| v.* = rng.int(u32);
        const sc = try a.alloc(f16, experts * 2 * block);
        defer a.free(sc);
        for (sc) |*v| v.* = @floatCast(rng.float(f32) * 0.2 + 0.01);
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
                if (held % self.entry.rows == 0) try items.appendSlice(a, &.{ @intCast(e), @intCast(members.items.len), 0 });
                try members.append(a, @intCast(at));
                items.items[items.items.len - 1] += 1;
                held += 1;
            };
        }
        self.items = @intCast(items.items.len / 3);
        const counts = [1]i32{@intCast(self.items - @intFromBool(self.dropped))};
        // inputs: gate / up reads a token's row, down a routed pair's
        const x_rows = if (self.entry.op == .gu) shape.rows else shape.rows * top_k;
        const x = try a.alloc(f16, x_rows * shape.k);
        defer a.free(x);
        for (x) |*v| v.* = @floatCast(rng.float(f32) * 2 - 1);
        if (fill == .nonfinite) {
            x[3] = std.math.nan(f16);
            if (x_rows > 1) x[shape.k + 5] = std.math.inf(f16);
            if (x_rows > 2) {
                x[2 * shape.k + 7] = std.math.inf(f16);
                x[2 * shape.k + 9] = -std.math.inf(f16);
            }
        }
        const tables = data.tables();
        const rig = &self.rig;
        self.dev = .{ try rig.input(std.mem.sliceAsBytes(w)), try rig.input(std.mem.sliceAsBytes(sc)), try rig.input(std.mem.asBytes(&metas)), try rig.input(&tables), try rig.input(std.mem.sliceAsBytes(x)), try rig.input(std.mem.sliceAsBytes(pick)), try rig.input(std.mem.sliceAsBytes(items.items)), try rig.input(std.mem.sliceAsBytes(&counts)), try rig.input(std.mem.sliceAsBytes(members.items)) };
        self.out = try rig.output(self.bytes());
        self.base = try rig.scratch(self.bytes());
        return true;
    }

    pub fn count(self: *Grouped) usize {
        const s = self.shape;
        return if (self.entry.op == .gu) s.rows * top_k * s.n else s.rows * stride * s.n;
    }

    fn bytes(self: *Grouped) usize {
        return self.count() * @as(usize, if (self.entry.op == .gu) 2 else 4);
    }

    /// groups.Experts.run's launch: grid (inter / 128 or dims / 128, items and two past them), block 256.
    pub fn run(self: *Grouped) !void {
        const s = self.shape;
        const gu = self.entry.op == .gu;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.dev[4], self.dev[6], self.dev[7], self.dev[8], self.out }) |v| a.add(v);
        const dims: usize = if (gu) s.k else s.n;
        const inter: usize = if (gu) s.n else s.k;
        for ([_]usize{ dims, inter, top_k, stride }) |v| a.add(@as(u32, @intCast(v)));
        if (gu) {
            a.add(@as(f32, 0));
            a.add(@as(u32, 1));
        } else {
            a.add(@as(u32, stride));
            a.add(@as(u32, 1));
        }
        const shared = groups.sharedBytes(self.entry.rows, if (gu) 2 else 1);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(s.n / 128), .y = self.items + 2 }, .block = .{ .x = 256 }, .shared = shared }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    /// The per-pair kernel as tfq3.Kernels.moe launches it, into a buffer poisoned as the rig's output is.
    pub fn replaced(self: *Grouped) ![]const u8 {
        const s = self.shape;
        const gu = self.entry.op == .gu;
        const poison: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.base, .len = self.bytes() };
        try poison.fill8(0xff, self.rig.s.handle);
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.dev[4], self.dev[5], self.base }) |v| a.add(v);
        const dims: usize = if (gu) s.k else s.n;
        const inter: usize = if (gu) s.n else s.k;
        for ([_]usize{ dims, inter, experts, top_k, stride }) |v| a.add(@as(u32, @intCast(v)));
        if (gu) {
            a.add(@as(f32, 0));
            a.add(@as(u32, 1));
        } else {
            a.add(@as(u32, stride));
            a.add(@as(u32, 1));
        }
        try cuda.launch.launch(self.old, .{ .grid = .{ .x = @intCast(s.n / 128), .y = @intCast(s.rows * top_k) }, .block = .{ .x = 256 } }, self.rig.s, &a);
        return self.rig.bytes(self.base, self.bytes());
    }

    /// Gate 1: the per-pair kernel's bytes, with some routed output non-finite: the planted values.
    pub fn check(self: *Grouped, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from the per-pair kernel's", .{ at, got.len });
        const out: c.Elem = if (self.entry.op == .gu) .f16 else .f32;
        const row_len = self.shape.n;
        for (0..self.count()) |i| {
            if (self.entry.op == .down and (i / row_len) % stride >= top_k) continue;
            if (c.classOf(c.read(out, got, i)) != .finite) return null;
        }
        return try std.fmt.bufPrint(&self.msg, "no routed output is non-finite: the planted values prove nothing", .{});
    }

    /// Never asked: a replacement's gates 1 and 3 compare bytes, and it declares no sums for gate 4.
    pub fn reference(_: *Grouped, _: []f64, _: []f64) !void {
        return error.ReplacementHasNoFloat64Reference;
    }
};

/// The four grouped kernels, then each launched one item short as its planted control.
pub const Set = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    tests: [entries.len * 2]Grouped,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.tfq3_moe);
        errdefer self.mod.unload();
        const served = [entries.len][:0]const u8{ "tf_tfq3_moe_gu_swiglu_grouped8", "tf_tfq3_moe_gu_swiglu_grouped16", "tf_tfq3_moe_down_grouped8", "tf_tfq3_moe_down_grouped16" };
        for (&self.tests, 0..) |*t, i| {
            const j = i % entries.len;
            const e = entries[j];
            const f = try self.mod.function(served[j]);
            const shared = groups.sharedBytes(e.rows, if (e.op == .gu) 2 else 1);
            if (shared > 49_152) try f.allowDynamicShared(shared);
            const old = try self.mod.function(if (e.op == .gu) "tf_tfq3_moe_gu_swiglu" else "tf_tfq3_moe_down");
            t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .dropped = i >= entries.len, .f = f, .old = old };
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
