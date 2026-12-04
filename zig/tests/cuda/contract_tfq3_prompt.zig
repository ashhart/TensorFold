//! TFQ3 prompt members keep each original row's bytes, including NaNs, non-owned picks and native route plans.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const gpu_ = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;
const Meta = cuda.tfq3_format.TfpwExpertMeta;

const experts = 3;
const top_k = 2;
const stride = top_k + 1;
const Kind = enum { up, down };
const shapes = [_]c.Shape{
    .{ .rows = 65, .n = 512, .k = 4096 },
    .{ .rows = 1536, .n = 512, .k = 4096 },
    .{ .rows = 2048, .n = 512, .k = 4096 },
    .{ .rows = 17, .n = 128, .k = 256 },
};
const down_shapes = blk: {
    var out: [shapes.len]c.Shape = undefined;
    for (shapes, &out) |sh, *v| v.* = .{ .rows = sh.rows, .n = sh.k, .k = sh.n };
    break :blk out;
};
fn depth(_: c.Shape) usize {
    return 0;
}

// Synthetic finite codebooks keep this backend gate independent of any downloaded checkpoint.
fn tables(a: std.mem.Allocator) ![]u8 {
    const out = try a.alloc(u8, 16384);
    errdefer a.free(out);
    @memset(out, 0);
    std.mem.writeInt(u32, out[0..4], 0x33565750, .little);
    std.mem.writeInt(u32, out[4..8], 3, .little);
    for (0..6) |i| std.mem.writeInt(u32, out[8 + i * 4 ..][0..4], @bitCast(@as(f32, 1)), .little);
    var prng = std.Random.DefaultPrng.init(0x63c0de);
    const rng = prng.random();
    var at: usize = 64;
    while (at < 10816) : (at += 2) {
        const h: f16 = @floatCast(rng.float(f32) * 2 - 1);
        std.mem.writeInt(u16, out[at..][0..2], @bitCast(h), .little);
    }
    for (0..3 * 64) |i| {
        const start = 9280 + i * 8;
        std.mem.writeInt(u16, out[start..][0..2], 0x3c00, .little);
        std.mem.writeInt(u16, out[start + 2 ..][0..2], 0x3c00, .little);
    }
    try cuda.tfq3_format.validateTables(out);
    return out;
}

const Case = struct {
    rig: Rig,
    group: *Group,
    kind: Kind,
    split_picks: bool,
    control: bool,
    fixed4: bool,
    shape: c.Shape = undefined,
    layer: cuda.tfq3.MoeLayer = undefined,
    input: u64 = 0,
    picks: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    plan: cuda.grouped.Plan = undefined,

    fn deinit(self: *Case) void {
        self.rig.deinit();
    }

    fn spec(self: *const Case) c.Spec {
        const name = if (self.kind == .up)
            (if (self.control) "control: tfq3 prompt GU drops a member group" else "cuda tfq3 prompt GU byte replacement")
        else
            (if (self.control) "control: tfq3 prompt down drops a member group" else "cuda tfq3 prompt down byte replacement");
        // This registration compares complete FP32 chains to their predecessors rather than changing their sums.
        return .{ .name = name, .accum = .none, .depth = depth, .out = .raw, .replaces = if (self.kind == .up) "tf_tfq3_moe_gu_swiglu" else "tf_tfq3_moe_down", .nan = .{ .stated = "every byte equals the original row kernel on the same non-finite inputs" }, .tiles = .{ .{ .size = 16 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } }, .served = if (self.kind == .up) &shapes else &down_shapes };
    }

    const vt = g.hooks(Case);

    fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn prepare(self: *Case, sh: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (sh.rows == 0 or sh.n % 128 != 0 or sh.k % 128 != 0) return false;
        self.rig.reset();
        self.shape = sh;
        const a = self.rig.gpu.gpa;
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const temp = arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const dims = if (self.kind == .up) sh.k else sh.n;
        const inter = if (self.kind == .up) sh.n else sh.k;
        var weights: std.ArrayList(u32) = .empty;
        var scales: std.ArrayList(u16) = .empty;
        var metas: [experts]Meta = undefined;
        for (&metas, 0..) |*m, e| {
            const bits: usize = if (self.fixed4) 4 else 3 + e;
            const words = dims * inter * bits / 32;
            const ns = dims / 128 * (inter / 128);
            m.* = std.mem.zeroes(Meta);
            m.b_bits = @intCast(bits);
            m.gate_word_off = weights.items.len;
            m.up_word_off = weights.items.len + words;
            m.down_word_off = weights.items.len + 2 * words;
            m.gate_sc_off = @intCast(scales.items.len);
            m.up_sc_off = @intCast(scales.items.len + ns);
            m.down_sc_off = @intCast(scales.items.len + 2 * ns);
            for (0..3 * words) |_| try weights.append(temp, rng.int(u32));
            for (0..3 * ns) |_| {
                const h: f16 = @floatCast(0.012 + rng.float(f32) * 0.01);
                try scales.append(temp, @bitCast(h));
            }
        }
        self.layer = .{
            .weights = try self.rig.input(std.mem.sliceAsBytes(weights.items)),
            .scales = try self.rig.input(std.mem.sliceAsBytes(scales.items)),
            .metas = try self.rig.input(std.mem.asBytes(&metas)),
            .tables = try self.rig.input(self.group.tables),
            .dims = @intCast(dims),
            .inter = @intCast(inter),
            .experts = experts,
            .uniform_bits = cuda.tfq3_format.uniformBits(&metas),
        };
        const input_width = if (self.kind == .up) dims else top_k * inter;
        const x = try temp.alloc(u16, sh.rows * input_width);
        for (x) |*v| {
            const h: f16 = @floatCast((rng.float(f32) - 0.5) * 0.1);
            v.* = @bitCast(h);
        }
        if (fill == .nonfinite) {
            const special = [_]u16{ 0x7e00, 0x7c00, 0xfc00, 0x8000 };
            for (special, 0..) |v, r| if (r < sh.rows) {
                x[r * input_width + 19] = v;
            };
        }
        self.input = try self.rig.input(std.mem.sliceAsBytes(x));
        const picks = try temp.alloc(i32, sh.rows * stride);
        for (0..sh.rows) |r| {
            for (0..top_k) |slot| {
                picks[r * stride + slot] = if (self.split_picks and (r + slot) % 5 == 0) -1 else @intCast((r + slot) % experts);
            }
            picks[r * stride + top_k] = experts;
        }
        self.picks = try self.rig.input(std.mem.sliceAsBytes(picks));
        const pairs = sh.rows * stride;
        const items = cuda.grouped.maxItems(pairs, experts, 16);
        const blocks = (pairs + 1023) / 1024;
        self.plan = .{ .members = try self.rig.scratch(pairs * 4), .items = try self.rig.scratch(items * 3 * 4), .counts = try self.rig.scratch(8), .rank = try self.rig.scratch(pairs * 4), .hist = try self.rig.scratch(blocks * (experts + 1) * 4) };
        self.out = try self.rig.output(self.bytes());
        self.base = try self.rig.scratch(self.bytes());
        return true;
    }

    fn bytes(self: *const Case) usize {
        return self.shape.rows * top_k * (if (self.kind == .up) self.layer.inter * 2 else self.layer.dims * 4);
    }

    fn launch(self: *Case, candidate: bool, out: u64) !void {
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemsetD8Async(out, 0, self.bytes(), self.rig.s.handle), "cuMemsetD8Async");
        const l = self.layer;
        var args: cuda.Args = .{};
        for ([_]u64{ l.weights, l.scales, l.metas, l.tables, self.input }) |p| args.add(p);
        if (candidate) {
            try self.group.router.route(self.rig.s, self.picks, self.shape.rows * stride, experts, 16, self.plan);
            for ([_]u64{ self.plan.items, self.plan.counts, self.plan.members }) |p| args.add(p);
        } else args.add(self.picks);
        args.add(out);
        for ([_]u32{ l.dims, l.inter, experts, top_k, stride }) |v| args.add(v);
        if (self.kind == .up) {
            args.add(@as(f32, 7));
            args.add(@as(u32, 0));
        } else {
            args.add(@as(u32, top_k));
            args.add(@as(u32, 1));
        }
        const fi: usize = @intFromBool(self.kind == .down);
        const f = if (candidate) (if (l.uniform_bits == 4) self.group.fixed[fi] else self.group.current[fi]) else self.group.baseline[fi];
        const nx = if (self.kind == .up) l.inter / 128 else l.dims / 128;
        const items = cuda.grouped.maxItems(self.shape.rows * stride, experts, 16);
        const groups: u32 = 16 / cuda.tfq3.Prompt.group_rows;
        try cuda.launch.launch(f, .{ .grid = .{ .x = nx, .y = @intCast(if (candidate) groups - @intFromBool(self.control) else self.shape.rows * top_k), .z = @intCast(if (candidate) items else 1) }, .block = .{ .x = 256 } }, self.rig.s, &args);
    }

    pub fn run(self: *Case) !void {
        try self.launch(true, self.out);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        try self.launch(false, self.base);
        return self.rig.bytes(self.base, self.bytes());
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const got = try self.rig.gpu.gpa.dupe(u8, try self.rig.outputBytes());
        defer self.rig.gpu.gpa.free(got);
        return if (std.mem.eql(u8, got, try self.replaced())) null else "original row bytes differ";
    }

    pub fn count(self: *Case) usize {
        return self.bytes();
    }
    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.ReplacementHasBaseline;
    }
};

pub const Group = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    plan_mod: cuda.Module,
    tables: []u8,
    router: cuda.grouped.Router,
    current: [2]cuda.Function,
    baseline: [2]cuda.Function,
    fixed: [2]cuda.Function,
    cases: [12]Case = undefined,

    pub fn create(a: std.mem.Allocator, gpu: gpu_.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        self.a = a;
        self.tables = try tables(a);
        errdefer a.free(self.tables);
        try cuda.tfq3_format.validateTables(self.tables);
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.tfq3_moe);
        errdefer self.mod.unload();
        self.plan_mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
        errdefer self.plan_mod.unload();
        self.router = try cuda.grouped.Router.resolve(self.plan_mod);
        self.current = .{ try self.mod.function("tf_tfq3_moe_prompt_gu"), try self.mod.function("tf_tfq3_moe_prompt_down") };
        self.fixed = .{ try self.mod.function("tf_tfq3_moe_prompt_gu_4b"), try self.mod.function("tf_tfq3_moe_prompt_down_4b") };
        self.baseline = .{ try self.mod.function("tf_tfq3_moe_gu_swiglu"), try self.mod.function("tf_tfq3_moe_down") };
        for (&self.cases, 0..) |*x, i| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .group = self, .kind = if (i % 2 == 0) .up else .down, .split_picks = i % 6 >= 2 and i % 6 < 4, .control = i % 6 >= 4, .fixed4 = i >= 6 };
        errdefer for (&self.cases) |*x| x.deinit();
        for (&self.cases) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Group) void {
        for (&self.cases) |*x| x.deinit();
        self.mod.unload();
        self.plan_mod.unload();
        self.a.free(self.tables);
        self.a.destroy(self);
    }
};
