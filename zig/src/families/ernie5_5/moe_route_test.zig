//! The router's launch from the config through a recording driver, and Model.init's refusal of other router geometry.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const config_edit = @import("config_edit.zig");
const forward = @import("forward.zig");
const model = @import("model.zig");
const moe_cuda = @import("cuda_moe.zig");
const weights = @import("weights.zig");

const t = std.testing;
const abi = cuda.abi;
const Weight = cuda.qmmf.Weight;
const Edit = config_edit.Edit;

/// ernie5_5-model's three layers: HCA with the dense feed-forward, then HCA and DSA with MoE.
const three = [_]Edit{
    .{ "num_hidden_layers", "3" },         .{ "compress_ratios", "[128, 128, -2]" },
    .{ "first_k_dense_replace", "1" },     .{ "vocab_size", "2048" },
    .{ "dspark_target_layer_ids", "[2]" },
};

fn parsed(a: std.mem.Allocator, edits: []const Edit) !config.Config {
    var p: config.Problem = .{};
    return config.parse(a, try config_edit.edited(a, edits), &p);
}

/// One tf_ernie55_route launch's grid, block and arguments; the picks written as the kernel writes them.
const Rec = struct {
    var calls: usize = 0;
    var grid: [3]u32 = @splat(0);
    var block: [3]u32 = @splat(0);
    var args: [7]u64 = @splat(0);

    fn launch(_: abi.Function, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, _: u32, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        // logits, ls, bias, scale, ids, wts as 8 bytes, then k as 4
        for (&args, 0..) |*v, i| {
            const p: [*]const u8 = @ptrCast(params.?[i].?);
            v.* = if (i == 6) std.mem.readInt(u32, p[0..4], .little) else std.mem.readInt(u64, p[0..8], .little);
        }
        grid = .{ gx, gy, gz };
        block = .{ bx, by, bz };
        calls += 1;
        // as moe.cu: block r writes its k picks and weights at r * k
        const ids: [*]i32 = @ptrFromInt(args[4]);
        const wts: [*]f32 = @ptrFromInt(args[5]);
        for (0..gx) |r| for (0..args[6]) |j| {
            ids[r * args[6] + j] = @intCast(j);
            wts[r * args[6] + j] = 0.5;
        };
        return abi.success;
    }
};

const Rig = struct {
    d: cuda.Driver,
    moe: moe_cuda.Moe,
    w: weights.Moe,

    fn init(r: *Rig) void {
        r.d = undefined;
        r.d.api.cuLaunchKernel = Rec.launch;
        r.moe = .{ .mod = undefined, .route_fn = .{ .d = &r.d, .handle = @ptrFromInt(0x40) } };
        r.w = undefined;
        r.w.bias = 0xb1a5;
        r.w.rscale = 0x5ca1e;
    }

    fn kernels(r: *const Rig) forward.MoeKernels {
        return .{ .moe = &r.moe, .glue = undefined, .ex = undefined, .plan = undefined };
    }

    fn stream(r: *const Rig) cuda.Stream {
        return .{ .d = &r.d, .handle = @ptrFromInt(0x1234) };
    }

    fn bufs(ids: []i32, wts: []f32) forward.MoeBufs {
        var b: forward.MoeBufs = undefined;
        b.logits = 0x10000;
        b.ids = @intFromPtr(ids.ptr);
        b.wts = @intFromPtr(wts.ptr);
        return b;
    }
};

test "a top-1 router launches k 1 at logit rows 1,024 apart and writes rows x 1 picks, nothing past them" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const c = try parsed(arena.allocator(), &.{.{ "num_experts_per_tok", "1" }});
    try t.expectEqual(@as(u32, 512), c.moe.experts);
    try t.expectEqual(@as(u32, 1), c.moe.topk);
    var rig: Rig = undefined;
    rig.init();
    for ([_]usize{ 1, 2 }) |rows| {
        // the model's ids and wts hold rows x topk; the guard after them must stay as it was
        var ids: [2 + 32]i32 = @splat(-7);
        var wts: [2 + 32]f32 = @splat(-7);
        Rec.calls = 0;
        try forward.routerPicks(rig.kernels(), rig.stream(), &c, &rig.w, Rig.bufs(&ids, &wts), rows);
        try t.expectEqual(@as(usize, 1), Rec.calls);
        for (ids[0..rows], wts[0..rows]) |id, v| {
            try t.expectEqual(@as(i32, 0), id);
            try t.expectEqual(@as(f32, 0.5), v);
        }
        for (ids[rows..], wts[rows..]) |id, v| {
            try t.expectEqual(@as(i32, -7), id);
            try t.expectEqual(@as(f32, -7), v);
        }
        try t.expectEqual([3]u32{ @intCast(rows), 1, 1 }, Rec.grid);
        try t.expectEqual([3]u32{ moe_cuda.threads, 1, 1 }, Rec.block);
        try t.expectEqual([7]u64{ 0x10000, 1024, 0xb1a5, 0x5ca1e, @intFromPtr(&ids), @intFromPtr(&wts), 1 }, Rec.args);
    }
}

test "the release router's launch is the one before the config's top k: k 10, logit rows 1,024 apart" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try parsed(a, &.{});
    var rig: Rig = undefined;
    rig.init();
    for ([_]usize{ 1, 2, 256 }) |rows| {
        const ids = try a.alloc(i32, rows * 10);
        const wts = try a.alloc(f32, rows * 10);
        const b = Rig.bufs(ids, wts);
        Rec.calls = 0;
        try rig.moe.picks(rig.stream(), b.logits, rig.w.bias, rig.w.rscale, b.ids, b.wts, .{ .rows = rows });
        const grid = Rec.grid;
        const block = Rec.block;
        const args = Rec.args;
        try forward.routerPicks(rig.kernels(), rig.stream(), &c, &rig.w, b, rows);
        try t.expectEqual(@as(usize, 2), Rec.calls);
        try t.expectEqual(grid, Rec.grid);
        try t.expectEqual(block, Rec.block);
        try t.expectEqual(args, Rec.args);
        try t.expectEqual(@as(u64, 10), Rec.args[6]);
    }
}

/// Device allocations Model.init asked for; each answered NOT_READY, which fails the call without a log line.
const Dev = struct {
    var allocs: usize = 0;
    fn alloc(_: *abi.DevicePtr, _: usize) callconv(.c) abi.Result {
        allocs += 1;
        return abi.error_not_ready;
    }
};

const zw: Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 0, .k = 0, .npad = 0, .sk = 1 };
var one_wa = [1]Weight{zw};

/// A layer part with every lane weight empty (no split-K partials), the rest left undefined.
fn blank(comptime T: type) T {
    var v: T = undefined;
    inline for (@typeInfo(T).@"struct".field_names) |name| {
        const F = @FieldType(T, name);
        if (F == Weight) {
            @field(v, name) = zw;
        } else if (F == [2]Weight) {
            @field(v, name) = @splat(zw);
        } else if (F == []Weight) {
            @field(v, name) = &one_wa;
        }
    }
    return v;
}

const Init = struct { err: anyerror, device: usize, host: usize };

/// Model.init over `edits` of the three layers with a driver that refuses every allocation.
fn initWith(edits: []const Edit) !Init {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var all: std.ArrayList(Edit) = .empty;
    try all.appendSlice(a, &three);
    try all.appendSlice(a, edits);
    const c = try parsed(a, all.items);
    try t.expectEqual(@as(u32, 3), c.layers);
    const layer: weights.Layer = .{ .attention = .{ .hca = blank(weights.Hca) }, .ffn = .{ .moe = blank(weights.Moe) }, .hyper = undefined };
    var layers: [3]weights.Layer = @splat(layer);
    const w: weights.Weights = .{ .gpa = a, .config = c, .layers = &layers, .head = zw };
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Dev.alloc;
    var k: model.Kernels = undefined;
    k.lane.clusters = false;
    var fa: t.FailingAllocator = .init(t.allocator, .{});
    Dev.allocs = 0;
    if (model.Model.init(fa.allocator(), &d, .{ .d = &d, .handle = null }, &w, &k, 4, 64, false)) |got| {
        var m = got;
        m.deinit();
        return error.TestUnexpectedResult;
    } else |e| {
        try t.expectEqual(fa.allocations, fa.deallocations);
        return .{ .err = e, .device = Dev.allocs, .host = fa.allocations };
    }
}

test "Model.init refuses a router other than 512 experts or past the kernel's top k before it allocates anything" {
    // controls: the release router and a top-1 one go on to the device's first allocation
    try t.expectEqual(Init{ .err = error.NotReady, .device = 1, .host = 0 }, try initWith(&.{}));
    try t.expectEqual(Init{ .err = error.NotReady, .device = 1, .host = 0 }, try initWith(&.{.{ "num_experts_per_tok", "1" }}));
    try t.expectEqual(Init{ .err = error.MoeExperts, .device = 0, .host = 0 }, try initWith(&.{.{ "n_routed_experts", "256" }}));
    try t.expectEqual(Init{ .err = error.MoeExperts, .device = 0, .host = 0 }, try initWith(&.{.{ "n_routed_experts", "1024" }}));
    try t.expectEqual(Init{ .err = error.RouteShape, .device = 0, .host = 0 }, try initWith(&.{.{ "num_experts_per_tok", "33" }}));
}
