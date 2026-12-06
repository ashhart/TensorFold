//! TFQ3 prompt items keep every member's bytes of the per-pair kernels: 3/4/5-bit and mixed experts, four routings.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const gpu_ = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;
const Meta = cuda.tfq3_format.TfpwExpertMeta;
const tile = cuda.tfq3.Prompt.plan_tile;

const Kind = enum { up, down };
pub const Bits = enum(u32) { mixed = 0, three = 3, four = 4, five = 5 };
pub const Routing = enum { uniform, skewed, concentrated, tp_rank0 };

// GLM-5.3-Flash, Qwen3.8-Flash-Next and Inkling-2-Mini routed experts (n = inter, k = dims), then a small one.
pub const Model = struct { inter: usize, dims: usize, experts: usize, top_k: usize };
const models = [_]Model{
    .{ .inter = 2048, .dims = 4096, .experts = 288, .top_k = 8 },
    .{ .inter = 640, .dims = 2560, .experts = 512, .top_k = 10 },
    .{ .inter = 1152, .dims = 2304, .experts = 128, .top_k = 8 },
};
const shapes = [_]c.Shape{
    .{ .rows = 2048, .n = 2048, .k = 4096 }, .{ .rows = 300, .n = 2048, .k = 4096 }, .{ .rows = 77, .n = 2048, .k = 4096 },
    .{ .rows = 2048, .n = 640, .k = 2560 },  .{ .rows = 257, .n = 640, .k = 2560 },  .{ .rows = 17, .n = 640, .k = 2560 },
    .{ .rows = 2048, .n = 1152, .k = 2304 }, .{ .rows = 333, .n = 1152, .k = 2304 }, .{ .rows = 1, .n = 1152, .k = 2304 },
    .{ .rows = 200, .n = 384, .k = 256 },
};
const down_shapes = blk: {
    var out: [shapes.len]c.Shape = undefined;
    for (shapes, &out) |sh, *v| v.* = .{ .rows = sh.rows, .n = sh.k, .k = sh.n };
    break :blk out;
};
fn depth(_: c.Shape) usize {
    return 0;
}

fn model(inter: usize, dims: usize) Model {
    for (models) |m| if (m.inter == inter and m.dims == dims) return m;
    return .{ .inter = inter, .dims = dims, .experts = 6, .top_k = 3 };
}

fn bitsOf(b: Bits, e: usize) u32 {
    if (b != .mixed) return @backingInt(b);
    return switch ((e *% 2654435761) >> 13 & 3) {
        0 => 3,
        3 => 5,
        else => 4,
    };
}

// Synthetic finite codebooks keep this backend gate independent of any downloaded checkpoint.
pub fn tables(a: std.mem.Allocator) ![]u8 {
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

// One word set per width; every expert gets its own scales, so a member read under another expert differs.
pub const Experts = struct { words: []u32, scales: []u16, metas: []Meta };
pub fn experts(temp: std.mem.Allocator, rng: std.Random, which: Bits, dims: usize, inter: usize, count: usize) !Experts {
    const ns = dims / 128 * (inter / 128);
    var at: [6]usize = @splat(0);
    var weights: std.ArrayList(u32) = .empty;
    for ([_]u32{ 3, 4, 5 }) |bits| {
        at[bits] = weights.items.len;
        const words = 3 * dims * inter * bits / 32;
        if (which == .mixed or @backingInt(which) == bits) for (0..words) |_| try weights.append(temp, rng.int(u32));
    }
    const metas = try temp.alloc(Meta, count);
    const scales = try temp.alloc(u16, 3 * ns * count);
    for (metas, 0..) |*meta, e| {
        const bits = bitsOf(which, e);
        const words = dims * inter * bits / 32;
        meta.* = std.mem.zeroes(Meta);
        meta.b_bits = bits;
        meta.gate_word_off = at[bits];
        meta.up_word_off = at[bits] + words;
        meta.down_word_off = at[bits] + 2 * words;
        meta.gate_sc_off = @intCast(3 * ns * e);
        meta.up_sc_off = @intCast(3 * ns * e + ns);
        meta.down_sc_off = @intCast(3 * ns * e + 2 * ns);
    }
    for (scales) |*v| {
        const h: f16 = @floatCast(0.012 + rng.float(f32) * 0.01);
        v.* = @bitCast(h);
    }
    return .{ .words = weights.items, .scales = scales, .metas = metas };
}

// Each row's routed experts; the shared slot holds `experts`, which the router skips as the GLM path does.
pub fn route(picks: []i32, rows: usize, m: Model, how: Routing, rng: std.Random, temp: std.mem.Allocator) !void {
    const stride = m.top_k + 1;
    const weight = try temp.alloc(f64, m.experts);
    for (weight) |*w| w.* = if (how == .uniform) 0 else rng.floatNorm(f64) * 0.8;
    const key = try temp.alloc(f64, m.experts);
    const order = try temp.alloc(u32, m.experts);
    for (0..rows) |r| {
        const row = picks[r * stride ..][0..stride];
        row[m.top_k] = @intCast(m.experts);
        if (how == .concentrated) {
            for (row[0..m.top_k], 0..) |*p, s| p.* = @intCast((s + r) % m.top_k);
            continue;
        }
        for (key, weight, order, 0..) |*k, w, *o, e| {
            k.* = w - @log(-@log(rng.float(f64) * (1 - 1e-12) + 1e-12));
            o.* = @intCast(e);
        }
        std.mem.sortUnstable(u32, order, key, struct {
            fn more(kk: []f64, x: u32, y: u32) bool {
                return kk[x] > kk[y];
            }
        }.more);
        for (row[0..m.top_k], order[0..m.top_k]) |*p, e| p.* = if (how == .tp_rank0 and e >= m.experts / 2) -1 else @intCast(e);
    }
}

const Case = struct {
    rig: Rig,
    group: *Group,
    kind: Kind,
    bits: Bits,
    routing: Routing,
    control: bool,
    name: []const u8 = "",
    shape: c.Shape = undefined,
    m: Model = undefined,
    layer: cuda.tfq3.MoeLayer = undefined,
    input: u64 = 0,
    picks: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    plan: cuda.grouped.Plan = undefined,

    fn deinit(self: *Case) void {
        self.rig.deinit();
    }

    fn outF32(self: *const Case) bool {
        return self.routing == .uniform or self.routing == .skewed;
    }

    fn spec(self: *const Case) c.Spec {
        // This registration compares complete FP32 chains to their predecessors rather than changing their sums.
        return .{ .name = self.name, .accum = .none, .depth = depth, .out = .raw, .replaces = if (self.kind == .up) "tf_tfq3_moe_gu_swiglu" else "tf_tfq3_moe_down", .nan = .{ .stated = "every byte equals the original row kernel on the same non-finite inputs" }, .tiles = .{ .{ .size = tile }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } }, .served = if (self.kind == .up) &shapes else &down_shapes };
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
        self.m = model(inter, dims);
        const m = self.m;
        const ex = try experts(temp, rng, self.bits, dims, inter, m.experts);
        self.layer = .{
            .weights = try self.rig.input(std.mem.sliceAsBytes(ex.words)),
            .scales = try self.rig.input(std.mem.sliceAsBytes(ex.scales)),
            .metas = try self.rig.input(std.mem.sliceAsBytes(ex.metas)),
            .tables = try self.rig.input(self.group.tables),
            .dims = @intCast(dims),
            .inter = @intCast(inter),
            .experts = @intCast(m.experts),
        };
        const input_width = if (self.kind == .up) dims else m.top_k * inter;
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
        const stride = m.top_k + 1;
        const picks = try temp.alloc(i32, sh.rows * stride);
        try route(picks, sh.rows, m, self.routing, rng, temp);
        self.picks = try self.rig.input(std.mem.sliceAsBytes(picks));
        const pairs = sh.rows * stride;
        const items = cuda.grouped.maxItems(pairs, m.experts, tile);
        const blocks = (pairs + 1023) / 1024;
        self.plan = .{ .members = try self.rig.scratch(pairs * 4), .items = try self.rig.scratch(items * 3 * 4), .counts = try self.rig.scratch(8), .rank = try self.rig.scratch(pairs * 4), .hist = try self.rig.scratch(blocks * (m.experts + 1) * 4) };
        self.out = try self.rig.output(self.bytes());
        self.base = try self.rig.scratch(self.bytes());
        return true;
    }

    fn bytes(self: *const Case) usize {
        const per: usize = if (self.kind == .up) self.layer.inter * 2 else self.layer.dims * @as(usize, if (self.outF32()) 4 else 2);
        return self.shape.rows * self.m.top_k * per;
    }

    fn launch(self: *Case, candidate: bool, out: u64) !void {
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemsetD8Async(out, 0, self.bytes(), self.rig.s.handle), "cuMemsetD8Async");
        const l = self.layer;
        const top_k: u32 = @intCast(self.m.top_k);
        const stride = top_k + 1;
        var args: cuda.Args = .{};
        for ([_]u64{ l.weights, l.scales, l.metas, l.tables, self.input }) |p| args.add(p);
        if (candidate) {
            try self.group.router.route(self.rig.s, self.picks, self.shape.rows * stride, l.experts, tile, self.plan);
            for ([_]u64{ self.plan.items, self.plan.counts, self.plan.members }) |p| args.add(p);
        } else args.add(self.picks);
        args.add(out);
        for ([_]u32{ l.dims, l.inter, l.experts, top_k, stride }) |v| args.add(v);
        if (self.kind == .up) {
            const glm = self.routing == .uniform or self.routing == .concentrated;
            args.add(@as(f32, if (glm) 7 else 0));
            args.add(@as(u32, if (glm) 0 else 1));
        } else {
            args.add(top_k);
            args.add(@as(u32, @intFromBool(self.outF32())));
        }
        const fi: usize = @intFromBool(self.kind == .down);
        const f = if (!candidate) self.group.baseline[fi] else if (self.control) self.group.reversed[fi] else self.group.current[fi];
        const nx = if (self.kind == .up) l.inter / 128 else l.dims / 128;
        const items = cuda.grouped.maxItems(self.shape.rows * stride, l.experts, tile);
        const shared: u32 = if (!candidate) 0 else if (self.kind == .up) cuda.tfq3.Prompt.gate_up_shared else cuda.tfq3.Prompt.down_shared;
        const grid: cuda.launch.Dim3 = if (candidate) .{ .x = nx, .y = @intCast(items), .z = 1 } else .{ .x = nx, .y = @intCast(self.shape.rows * top_k), .z = 1 };
        try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = 256 }, .shared = shared }, self.rig.s, &args);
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

const n_cases = 2 * 4 * 4 + 2;

pub const Group = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    plan_mod: cuda.Module,
    tables: []u8,
    router: cuda.grouped.Router,
    current: [2]cuda.Function,
    reversed: [2]cuda.Function,
    baseline: [2]cuda.Function,
    names: [n_cases][]u8 = undefined,
    cases: [n_cases]Case = undefined,

    pub fn create(a: std.mem.Allocator, gpu: gpu_.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        self.a = a;
        self.tables = try tables(a);
        errdefer a.free(self.tables);
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.tfq3_moe);
        errdefer self.mod.unload();
        self.plan_mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
        errdefer self.plan_mod.unload();
        self.router = try cuda.grouped.Router.resolve(self.plan_mod);
        const k = (try cuda.tfq3.Prompt.Kernels.resolve(self.mod)) orelse return error.Tfq3PromptUnavailable;
        self.current = .{ k.gate_up, k.down };
        self.reversed = .{ try self.mod.function("tf_tfq3_moe_prompt_gu_reversed"), try self.mod.function("tf_tfq3_moe_prompt_down_reversed") };
        for (self.reversed, [_]u32{ cuda.tfq3.Prompt.gate_up_shared, cuda.tfq3.Prompt.down_shared }) |f, shared| try f.allowDynamicShared(shared);
        self.baseline = .{ try self.mod.function("tf_tfq3_moe_gu_swiglu"), try self.mod.function("tf_tfq3_moe_down") };
        var made: usize = 0;
        errdefer for (self.names[0..made]) |n| a.free(n);
        for (&self.cases, &self.names, 0..) |*x, *name, i| {
            const kind: Kind = if (i % 2 == 0) .up else .down;
            const control = i >= n_cases - 2;
            const widths = [_]Bits{ .three, .four, .five, .mixed };
            const bits: Bits = if (control) .four else widths[(i / 2) % 4];
            const routing: Routing = if (control) .skewed else @fromBackingInt(@intCast((i / 8) % 4));
            name.* = if (control)
                try std.fmt.allocPrint(a, "control: tfq3 prompt {s} with each 4-column chain reversed", .{if (kind == .up) "GU" else "down"})
            else
                try std.fmt.allocPrint(a, "cuda tfq3 prompt {s} {t} bits, {t} routing", .{ if (kind == .up) "GU" else "down", bits, routing });
            made += 1;
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .group = self, .kind = kind, .bits = bits, .routing = routing, .control = control, .name = name.* };
        }
        errdefer for (&self.cases) |*x| x.deinit();
        for (&self.cases) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Group) void {
        for (&self.cases) |*x| x.deinit();
        for (self.names) |n| self.a.free(n);
        self.mod.unload();
        self.plan_mod.unload();
        self.a.free(self.tables);
        self.a.destroy(self);
    }
};
