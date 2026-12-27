//! ERNIE 5.5's VHA (ernie5_5/hca.cu) under the contract: o + V (U^T o) against float64, and its two ranks' parts.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5").hca_cuda;
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const rows_ = contract.rows;
const hh = ernie.hca;

const nh = hh.vha_heads;
const nr = hh.vha_rank;

/// A planted fault (control entries): o left out of o + V (U^T o), or U and V read rank-major.
pub const Fault = enum { none, no_skip, transposed };

pub const Entry = struct { name: []const u8, symbol: [:0]const u8, fault: Fault = .none };

pub const entries = [_]Entry{
    .{ .name = "cuda ernie5_5 hca tf_ernie55_vha (a token's 64 heads mixed at rank 16, o + V (U^T o) in fp32, one rounding)", .symbol = "tf_ernie55_vha" },
    .{ .name = "control: ernie5_5 vha without o, the identity of I + V U^T", .symbol = "tf_ctl_ernie55_vha_no_skip", .fault = .no_skip },
    .{ .name = "control: ernie5_5 vha reading U and V rank-major", .symbol = "tf_ctl_ernie55_vha_transposed", .fault = .transposed },
};

/// tokens, the width, the heads: a decode token, a few, a prompt chunk at HCA's 512, and DSA's 256.
pub const served = &[_]c.Shape{ .{ .rows = 1, .n = hh.head_dim, .k = nh }, .{ .rows = 4, .n = hh.head_dim, .k = nh }, .{ .rows = 64, .n = hh.head_dim, .k = nh }, .{ .rows = 4, .n = 256, .k = nh } };

/// z's 64 terms, then V z's 16 and o.
fn depth(_: c.Shape) usize {
    return nh + nr + 1;
}

pub fn spec(e: Entry) c.Spec {
    const tiles = [3]c.Tile{ .{}, .{ .size = ernie.threads }, .{} };
    return .{ .name = e.name, .accum = .f32, .depth = depth, .out = .bf16, .tiles = tiles, .served = if (e.fault == .none) served else served[0..1] };
}

pub const Vha = struct {
    rig: rig_.Rig,
    entry: Entry,
    f: cuda.Function,
    shape: c.Shape = undefined,
    lost: f32 = 24, // gate 4: head 1's value, lost to 2^20 in bf16
    o: []u16 = &.{}, // [rows][64][d], bf16
    u: [nh * nr]f64 = undefined, // bf16 values, [64][16]
    v: [nh * nr]f64 = undefined,
    dev: [3]u64 = @splat(0), // o, U, V
    out: u64 = 0,

    const vt = g.hooks(Vha);

    pub fn kernel(self: *Vha) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.fault == .none) null else .shapes };
    }

    pub fn deinit(self: *Vha) void {
        self.rig.gpu.gpa.free(self.o);
        self.o = &.{};
        self.rig.deinit();
    }

    /// o [-1, 1), U and V [-1/4, 1/4); stress: U 1, V 1/16, a dim's heads 2^20, `lost`, -2^20, 1/4 (z `lost` + 15.25).
    pub fn prepare(self: *Vha, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k != nh) return false;
        hh.vhaCheck(shape.rows, shape.n) catch return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        a.free(self.o);
        self.o = &.{};
        self.shape = shape;
        const d = shape.n;
        self.o = try a.alloc(u16, shape.rows * nh * d);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        var u16s: [2][nh * nr]u16 = undefined;
        for (&u16s, [2]*[nh * nr]f64{ &self.u, &self.v }, [2]f32{ 1, 1.0 / 16.0 }) |*bits, vals, stress| for (bits, vals) |*b, *x| {
            b.* = c.toBf16(if (fill == .stress) stress else (rng.float(f32) * 2 - 1) / 4);
            x.* = c.fromBf16(b.*);
        };
        if (fill == .stress) {
            for (0..shape.rows) |r| for (0..nh) |i| {
                const x: f32 = switch (i) {
                    0 => 0x1p20,
                    1 => self.lost,
                    2 => -0x1p20,
                    else => 0.25,
                };
                @memset(self.o[(r * nh + i) * d ..][0..d], c.toBf16(x));
            };
        } else for (self.o) |*x| {
            x.* = c.toBf16(rng.float(f32) * 2 - 1);
        }
        if (fill == .nonfinite) {
            const planted = [_]struct { usize, f32 }{ .{ 3, std.math.nan(f32) }, .{ nh * d + 7, std.math.inf(f32) }, .{ self.o.len - 1, -std.math.inf(f32) } };
            for (planted) |p| if (p[0] < self.o.len) {
                self.o[p[0]] = c.toBf16(p[1]);
            };
        }
        self.dev = .{ try self.rig.input(std.mem.sliceAsBytes(self.o)), try self.rig.input(std.mem.sliceAsBytes(&u16s[0])), try self.rig.input(std.mem.sliceAsBytes(&u16s[1])) };
        self.out = try self.rig.output(self.o.len * 2);
        return true;
    }

    pub fn run(self: *Vha) !void {
        try ernie.vhaWith(self.f, self.rig.s, self.dev[0], self.dev[1], self.dev[2], self.out, self.shape.rows, self.shape.n);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Vha) usize {
        return self.o.len;
    }

    /// Token r's heads at dim col, as f64.
    fn column(self: *Vha, r: usize, col: usize, x: *[nh]f64) void {
        const d = self.shape.n;
        for (x, 0..) |*v, i| v.* = c.fromBf16(self.o[(r * nh + i) * d + col]);
    }

    /// hca.vha in float64; mag: |o_h| plus V's terms' |V_hr| times z_r's terms' sum of |U_kr o_k|.
    pub fn reference(self: *Vha, want: []f64, mag: []f64) !void {
        const d = self.shape.n;
        var x: [nh]f64 = undefined;
        var t: [nh]f64 = undefined;
        var y: [nh]f64 = undefined;
        for (0..self.shape.rows) |r| for (0..d) |col| {
            self.column(r, col, &x);
            hh.vha(&x, &self.u, &self.v, hh.exact, &t, &y);
            var zm: [nr]f64 = @splat(0);
            for (&zm, 0..) |*m, k| {
                for (x, 0..) |a, i| m.* += @abs(self.u[i * nr + k] * a);
            }
            for (y, x, 0..) |w, a, i| {
                var m: f64 = @abs(a);
                for (zm, 0..) |z, k| m += @abs(self.v[i * nr + k]) * z;
                want[(r * nh + i) * d + col] = w;
                mag[(r * nh + i) * d + col] = m;
            }
        };
    }

    /// hca.vha with z's and V z's sums in `acc`, in `order`.
    pub fn simulate(self: *Vha, acc: c.Accum, order: g.Order, out: []f64) !void {
        const sim = struct {
            acc: c.Accum,
            order: g.Order,
            pub fn of(s: @This(), t: []const f64) f64 {
                return rows_.sumIn(s.acc, s.order, t);
            }
        }{ .acc = acc, .order = order };
        const d = self.shape.n;
        var x: [nh]f64 = undefined;
        var t: [nh]f64 = undefined;
        var y: [nh]f64 = undefined;
        for (0..self.shape.rows) |r| for (0..d) |col| {
            self.column(r, col, &x);
            hh.vha(&x, &self.u, &self.v, sim, &t, &y);
            for (y, 0..) |w, i| out[(r * nh + i) * d + col] = w;
        };
    }
};

/// A planted fault of the two-rank form (its controls), in the launches only: the parts run as they are.
pub const Plant = enum { none, no_reduce, at16, swapped, next_row };

/// Each rank's own heads with z summed between, or one rank's rows with both halves in place, turned back or not.
pub const Form = enum { parts, halves, turned };

pub const SplitEntry = struct { name: []const u8, plant: Plant = .none, form: Form = .parts };

pub const splits = [_]SplitEntry{
    .{ .name = "cuda ernie5_5 hca tf_ernie55_vha_z_part and tf_ernie55_vha_out_part (two ranks of 32 heads, z summed between)" },
    .{ .name = "control: ernie5_5 vha at two ranks without the all-reduce, each rank's outputs from its own z", .plant = .no_reduce },
    .{ .name = "control: ernie5_5 vha at two ranks split at head 16, not 32", .plant = .at16 },
    .{ .name = "cuda ernie5_5 hca tf_ernie55_vha_halves (both halves of the heads over the same rows, in place)", .form = .halves },
    .{ .name = "control: ernie5_5 tf_ernie55_vha_halves with the halves swapped", .form = .halves, .plant = .swapped },
    .{ .name = "cuda ernie5_5 hca tf_ernie55_vha_halves_back (the same, then the rope's dims turned back)", .form = .turned },
    .{ .name = "control: ernie5_5 tf_ernie55_vha_halves_back turning at the next row's position", .form = .turned, .plant = .next_row },
};

/// Few rows, and a rank's rows of a full prompt chunk; turned back at HCA's 512 dims alone.
pub const own_rows = &[_]c.Shape{ .{ .rows = 9, .n = hh.head_dim, .k = nh }, .{ .rows = 1024, .n = hh.head_dim, .k = nh }, .{ .rows = 9, .n = 256, .k = nh }, .{ .rows = 1024, .n = 256, .k = nh } };

pub fn splitSpec(e: SplitEntry) c.Spec {
    const tiles = [3]c.Tile{ .{}, .{ .size = ernie.threads }, .{} };
    const list = switch (e.form) {
        .parts => served,
        .halves => own_rows,
        .turned => own_rows[0..2],
    };
    var x: c.Spec = .{ .name = e.name, .accum = .f32, .depth = depth, .out = .bf16, .tiles = tiles, .replaces = "tf_ernie55_vha", .nan = .{ .stated = "tf_ernie55_vha's bytes, non-finite outputs included" }, .served = if (e.plant == .none) list else list[0..1] };
    if (e.form == .turned) {
        x.replaces = "tf_ernie55_vha + tf_ernie55_inv_rope";
        x.ops = 3;
        x.mids = 1;
    }
    return x;
}

/// tf_ernie55_vha's bytes from two halves: a rank's z each, added in fp32 on the host, or both in place at once.
pub const Split = struct {
    rig: rig_.Rig,
    entry: SplitEntry,
    whole: Vha, // tf_ernie55_vha on the same inputs: the bytes to equal, the float64 reference and gate 4's sums
    fz: cuda.Function,
    fo: cuda.Function,
    both: cuda.Function, // tf_ernie55_vha_halves, or its _back when turned
    inv: cuda.Function,
    cut: usize = nh / 2, // rank 0's heads, 0 .. cut; rank 1's, cut .. 64
    o: [2]u64 = @splat(0), // each rank's o, [rows][n][d]
    u: u64 = 0, // [64][16] bf16: a rank's rows from its first head
    v: u64 = 0,
    z: [2]u64 = @splat(0), // each rank's z, fp32 [rows x d][16]
    zs: u64 = 0, // their sum
    part: [2]u64 = @splat(0), // each rank's outputs, [rows][n][d]
    turn: ernie.Turn = undefined,
    turned: u64 = 0, // tf_ernie55_vha's outputs turned back
    out: u64 = 0, // [rows][64][d]
    msg: [160]u8 = undefined,

    const vt = g.hooks(Split);

    pub fn kernel(self: *Split) g.Kernel {
        return .{ .spec = splitSpec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.plant == .none) null else .shapes };
    }

    pub fn deinit(self: *Split) void {
        self.whole.deinit();
        self.rig.deinit();
    }

    fn first(self: *const Split, r: usize) usize {
        return if (r == 0) 0 else self.cut;
    }

    fn heads(self: *const Split, r: usize) usize {
        return if (r == 0) self.cut else nh - self.cut;
    }

    /// tf_ernie55_vha's inputs (Vha.prepare), each rank's heads of o copied apart, U and V whole.
    pub fn prepare(self: *Split, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (self.entry.form == .turned and shape.n != hh.head_dim) return false;
        if (!try self.whole.prepare(shape, fill, seed)) return false;
        self.rig.reset();
        self.cut = if (self.entry.plant == .at16) 16 else nh / 2;
        const a = self.rig.gpu.gpa;
        const rows = shape.rows;
        const d = shape.n;
        for (0..2) |r| {
            const n = self.heads(r);
            const mine = try a.alloc(u16, rows * n * d);
            defer a.free(mine);
            for (0..rows) |t| for (0..n) |h| @memcpy(mine[(t * n + h) * d ..][0..d], self.whole.o[(t * nh + self.first(r) + h) * d ..][0..d]);
            self.o[r] = try self.rig.input(std.mem.sliceAsBytes(mine));
            self.z[r] = try self.rig.scratch(rows * d * nr * 4);
            self.part[r] = try self.rig.scratch(mine.len * 2);
        }
        var bits: [2][nh * nr]u16 = undefined;
        for (&bits, [2]*const [nh * nr]f64{ &self.whole.u, &self.whole.v }) |*b, vals| for (b, vals) |*x, y| {
            x.* = c.toBf16(@floatCast(y));
        };
        self.u = try self.rig.input(std.mem.sliceAsBytes(&bits[0]));
        self.v = try self.rig.input(std.mem.sliceAsBytes(&bits[1]));
        self.zs = try self.rig.scratch(rows * d * nr * 4);
        if (self.entry.form == .turned) {
            const pos = [2]i32{ 4093, 4094 };
            // gate 4's sums hold at a zero angle
            const freq: [32]f32 = if (fill == .stress) @splat(0) else core.rope_yarn.yarn(160000, 16, 65536).freq;
            self.turn = .{ .freq = try self.rig.input(std.mem.sliceAsBytes(&freq)), .pos = try self.rig.input(std.mem.sliceAsBytes(&pos)) };
            self.turned = try self.rig.scratch(self.whole.o.len * 2);
        }
        self.out = try self.rig.output(self.whole.o.len * 2);
        return true;
    }

    fn upload(self: *Split, ptr: u64, data: []const u8) !void {
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = ptr, .len = data.len }).upload(0, data);
    }

    /// Both halves at once: the kernel mixes them in place, so each run starts from o again.
    fn runHalves(self: *Split) !void {
        const rows = self.whole.shape.rows;
        const d = self.whole.shape.n;
        for (0..2) |r| try self.upload(self.part[r], try self.rig.bytes(self.o[if (self.entry.plant == .swapped) 1 - r else r], rows * nh / 2 * d * 2));
        const back: ?ernie.Turn = if (self.entry.form == .turned) .{ .freq = self.turn.freq, .pos = self.turn.pos + @as(u64, if (self.entry.plant == .next_row) 4 else 0) } else null;
        try ernie.halvesWith(self.both, self.rig.s, self.part, self.u, self.v, rows, d, back);
    }

    pub fn run(self: *Split) !void {
        if (self.entry.form != .parts) {
            try self.runHalves();
            return self.join();
        }
        const rows = self.whole.shape.rows;
        const d = self.whole.shape.n;
        const s = self.rig.s;
        const a = self.rig.gpu.gpa;
        for (0..2) |r| try ernie.vhaZPartWith(self.fz, s, self.o[r], self.u + self.first(r) * nr * 2, self.z[r], rows, d, self.heads(r));
        const zn = rows * d * nr;
        if (self.entry.plant != .no_reduce) {
            const sum = try a.alloc(f32, zn);
            defer a.free(sum);
            @memcpy(std.mem.sliceAsBytes(sum), try self.rig.bytes(self.z[0], zn * 4));
            const hi = try a.alloc(f32, zn);
            defer a.free(hi);
            @memcpy(std.mem.sliceAsBytes(hi), try self.rig.bytes(self.z[1], zn * 4));
            for (sum, hi) |*x, y| x.* += y;
            try self.upload(self.zs, std.mem.sliceAsBytes(sum));
        }
        for (0..2) |r| {
            const zr = if (self.entry.plant == .no_reduce) self.z[r] else self.zs;
            try ernie.vhaOutPartWith(self.fo, s, self.o[r], self.v + self.first(r) * nr * 2, zr, self.part[r], rows, d, self.heads(r));
        }
        try self.join();
    }

    /// The two parts' heads into out, in the whole's order.
    fn join(self: *Split) !void {
        const rows = self.whole.shape.rows;
        const d = self.whole.shape.n;
        const a = self.rig.gpu.gpa;
        const all = try a.alloc(u16, rows * nh * d);
        defer a.free(all);
        for (0..2) |r| {
            const n = self.heads(r);
            const mine = try a.alloc(u16, rows * n * d);
            defer a.free(mine);
            @memcpy(std.mem.sliceAsBytes(mine), try self.rig.bytes(self.part[r], mine.len * 2));
            for (0..rows) |t| for (0..n) |h| @memcpy(all[(t * nh + self.first(r) + h) * d ..][0..d], mine[(t * n + h) * d ..][0..d]);
        }
        try self.upload(self.out, std.mem.sliceAsBytes(all));
        try self.rig.s.synchronize();
    }

    /// The kernel it replaces on the same inputs.
    pub fn replaced(self: *Split) ![]const u8 {
        try self.whole.run();
        if (self.entry.form != .turned) return self.whole.rig.bytes(self.whole.out, self.whole.count() * 2);
        try ernie.invRopeWith(self.inv, self.rig.s, self.whole.out, self.turn.freq, self.turn.pos, self.turned, self.whole.shape.rows);
        return self.rig.bytes(self.turned, self.whole.count() * 2);
    }

    /// Gate 1: tf_ernie55_vha's bytes, with some output non-finite so the planted values reach it.
    pub fn check(self: *Split, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from {s}'s", .{ at, got.len, splitSpec(self.entry).replaces.? });
        for (0..self.count()) |i| if (c.classOf(c.read(.bf16, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    pub fn count(self: *Split) usize {
        return self.whole.count();
    }

    pub fn reference(self: *Split, want: []f64, mag: []f64) !void {
        return self.whole.reference(want, mag);
    }

    pub fn simulate(self: *Split, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.whole.simulate(acc, order, out);
    }
};

/// Every registration, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    hca: ernie.Hca,
    items: [entries.len]Vha = undefined,
    two: [splits.len]Split = undefined,

    /// The set, its kernels appended to `list` (each control after the kernel it breaks).
    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var m = try ernie.Hca.load(gpu.d);
        errdefer m.unload();
        set.* = .{ .gpa = gpu.gpa, .hca = m };
        for (&set.items, entries) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .f = try set.hca.mod.function(e.symbol) };
        const fz = try set.hca.mod.function("tf_ernie55_vha_z_part");
        const fo = try set.hca.mod.function("tf_ernie55_vha_out_part");
        const both = [2]cuda.Function{ try set.hca.mod.function("tf_ernie55_vha_halves"), try set.hca.mod.function("tf_ernie55_vha_halves_back") };
        const inv = try set.hca.mod.function("tf_ernie55_inv_rope");
        for (&set.two, splits) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .whole = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = entries[0], .f = set.items[0].f, .lost = if (e.form == .turned) 96 else 24 }, .fz = fz, .fo = fo, .both = both[@intFromBool(e.form == .turned)], .inv = inv };
        for (&set.items) |*x| try list.append(a, x.kernel());
        for (&set.two) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.items) |*x| x.deinit();
        for (&set.two) |*x| x.deinit();
        set.hca.unload();
        set.gpa.destroy(set);
    }
};

/// VHA's gates 1-4 and its controls alone.
pub fn run(gpu: check_.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try Set.init(gpu, s, a, &list);
    defer set.deinit();
    const gathered = try @import("contract_ernie5_5_vha_gathered.zig").Set.init(gpu, s, a, &list, &set.hca);
    defer gathered.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x766861, &t);
    std.debug.print("SUMMARY ernie5_5 vha: {d} kernels, {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: {d} red as planted, {d} missed\n", .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed });
    try check_.expect(t.problems() == 0, "ernie5_5-vha contract: {d} gate failures, {d} controls missed", .{ t.failed, t.missed });
}

test "every control is named one, and only the controls plant a fault" {
    for (entries) |e| try std.testing.expectEqual(e.fault != .none, std.mem.startsWith(u8, e.name, "control: "));
    for (splits) |e| try std.testing.expectEqual(e.plant != .none, std.mem.startsWith(u8, e.name, "control: "));
    for (splits) |e| if (e.form == .turned) for (splitSpec(e).served) |x| try std.testing.expectEqual(@as(usize, hh.head_dim), x.n);
}

test "the served shapes fit the launch, at HCA's 512 and DSA's 256 dims" {
    for (served) |x| try hh.vhaCheck(x.rows, x.n);
    try std.testing.expectEqual(@as(usize, hh.head_dim), served[0].n);
    try std.testing.expectEqual(@as(usize, 256), served[served.len - 1].n);
}

test "gate 4's column: z exact, fp32 within the output's rounding in every order, bf16's lose the 24 (over 100x), fp16's overflow" {
    var x: [nh]f64 = undefined;
    for (&x, 0..) |*v, i| v.* = switch (i) {
        0 => 0x1p20,
        1 => 24,
        2 => -0x1p20,
        else => 0.25,
    };
    const u: [nh * nr]f64 = @splat(1);
    const v: [nh * nr]f64 = @splat(1.0 / 16.0);
    var t: [nh]f64 = undefined;
    var want: [nh]f64 = undefined;
    var got: [nh]f64 = undefined;
    hh.vha(&x, &u, &v, hh.exact, &t, &want);
    try std.testing.expectEqual(@as(f64, 39.5), want[3]);
    const s = spec(entries[0]);
    inline for (.{ c.Accum.f32, c.Accum.bf16, c.Accum.f16 }) |acc| for ([_]g.Order{ .sequential, .pairwise, .strided }) |order| {
        const sim = struct {
            order: g.Order,
            pub fn of(q: @This(), terms: []const f64) f64 {
                return rows_.sumIn(acc, q.order, terms);
            }
        }{ .order = order };
        hh.vha(&x, &u, &v, sim, &t, &got);
        for (got, want) |a, w| {
            const miss = @abs(a - w) / c.boundExact(s, w);
            switch (acc) {
                .f32 => try std.testing.expect(miss <= 1),
                else => {},
            }
        }
        const miss3 = if (std.math.isFinite(got[3])) @abs(got[3] - want[3]) / c.boundExact(s, want[3]) else std.math.inf(f64);
        if (acc != .f32) try std.testing.expect(miss3 >= 100);
    };
}
