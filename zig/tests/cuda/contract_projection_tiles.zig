//! Force each projection tile, including those occupancy would skip on the test GPU.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const wo = core.weight_only;
const api = core.weight_only_cuda_adapter(wo, cuda);
const common = core.weight_only_contract;
const gates = core.contract.gates;
const Shape = core.contract.spec.Shape;
const RigType = @import("contract_rig.zig").Rig;
const names = api.f16_names ++ api.wide_names[1..].* ++ api.wide4_names ++ api.split_names[0..2].*;
pub const count = names.len * 2;
pub const Case = common.Case(core.contract, Backend);

fn dispatch(f: cuda.Function, r: *RigType, grid: [3]usize, threads: usize, values: anytype) !void {
    var args: cuda.Args = .{};
    inline for (values) |v| args.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = @intCast(threads) } }, r.s, &args);
}

const Backend = struct {
    pub const Rig = RigType;
    pub const name = "cuda projection tile";
    kernels: *api.Kernels,
    index: usize,
    label: [128]u8 = undefined,
    shapes: [3]Shape = undefined,
    x: u64 = 0,
    w: u64 = 0,
    xp: u64 = 0,
    wp: u64 = 0,
    sums: u64 = 0,
    projected: u64 = 0,
    out: u64 = 0,
    baseline: u64 = 0,

    pub fn bind(b: *Backend, r: *Rig, f: common.Fixture) !void {
        const sizes = try wo.validate(f.p);
        b.x = try r.input(std.mem.sliceAsBytes(f.x));
        b.w = try r.input(f.weight);
        b.out = try r.output(sizes.out);
        b.projected = try r.scratch(sizes.out);
        b.baseline = try r.scratch(sizes.out);
        if (b.index >= 10) b.xp = try r.scratch(sizes.x);
        if (b.index >= 14 and b.index < 18) b.wp = try r.scratch(sizes.weight);
        if (b.index >= 18) b.sums = try r.scratch(sizes.out * 2 * @as(usize, @intCast(@divExact(f.p.k, 64))));
    }

    fn permute(b: *Backend, r: *Rig, src: u64, dst: u64, rows: c_int, k: c_int) !void {
        const elements: usize = @intCast(rows * k);
        try dispatch(b.kernels.wide_fns[0], r, .{ (elements + 255) / 256, 1, 1 }, 256, .{ src, dst, rows, k });
    }

    pub fn launchTile(b: *Backend, r: *Rig, p: wo.Params) !void {
        const i = b.index;
        const m: usize = @intCast(p.rows);
        const n: usize = @intCast(p.n);
        if (i < 10) {
            const tile = @as(usize, 1) << @intCast(i % 5);
            const warps: usize = if (n > 512) 4 else 1;
            const cols = if (i < 5) warps else 2 * warps;
            try dispatch(b.kernels.f16_fns[i], r, .{ (n + cols - 1) / cols, (m + tile - 1) / tile, 1 }, warps * 32, .{ b.x, b.w, @as(u64, 0), @as(u64, 0), b.projected, p, @as(c_int, 0) });
            return;
        }
        try b.permute(r, b.x, b.xp, p.rows, p.k);
        if (i >= 18) {
            const plan = wo.splitSlice(p, m);
            try dispatch(b.kernels.split_fns[i - 18], r, .{ plan.grid_x, plan.grid_y, plan.grid_z }, plan.threads, .{ b.xp, b.w, b.sums, p.rows, p.n, p.k });
            try dispatch(b.kernels.split_fns[2], r, .{ plan.finish_blocks, 1, 1 }, 256, .{ b.sums, b.projected, @as(c_int, @intCast(plan.cells)), @as(c_int, @intCast(plan.grid_z)) });
            return;
        }
        const packed_weights = i >= 14;
        if (packed_weights) try b.permute(r, b.w, b.wp, p.n, p.k);
        const tile = if (packed_weights) wo.wide4_tile_rows[(i - 14) / 2] else wo.wide_tile_rows[(i - 10) / 2];
        const cols: usize = if (packed_weights) 128 else 64;
        const f = if (packed_weights) b.kernels.wide4_fns[i - 14] else b.kernels.wide_fns[i - 9];
        try dispatch(f, r, .{ (m + tile - 1) / tile, (n + cols - 1) / cols, 1 }, 128, .{ b.xp, if (packed_weights) b.wp else b.w, b.projected, p.rows, p.n, p.k });
    }

    pub fn launch(b: *Backend, r: *Rig, p: wo.Params, control: common.Control, _: c_int) !void {
        var actual = p;
        // Leave the final projected row poisoned before the column copy.
        if (control == .tail and p.rows > 1) actual.rows -= 1;
        try b.launchTile(r, actual);
        const pack = try b.kernels.module.function("tf_qwen4_pack_columns");
        try dispatch(pack, r, .{ @intCast(@divTrunc(p.n + 255, 256)), @intCast(p.rows), 1 }, 256, .{ b.projected, b.out, p.n, p.n, @as(c_int, 0) });
        try r.s.synchronize();
    }
};

fn replaced(ctx: *anyopaque) ![]const u8 {
    const c: *Case = @ptrCast(@alignCast(ctx));
    const b = &c.backend;
    const p = c.fixture.p;
    try dispatch(b.kernels.fns[0], &c.rig, .{ @intCast(@divTrunc(p.n + 3, 4)), @intCast(p.rows), 1 }, 128, .{ b.x, b.w, @as(u64, 0), @as(u64, 0), b.baseline, p, @as(c_int, 0) });
    return c.rig.bytes(b.baseline, (try wo.validate(p)).out);
}

fn prepare(ctx: *anyopaque, shape: Shape, fill: gates.Fill, seed: u64) !bool {
    const c: *Case = @ptrCast(@alignCast(ctx));
    if (shape.k % step(c.backend.index) != 0) return false;
    return c.prepare(shape, fill, seed);
}

fn step(i: usize) usize {
    return if (i < 5) 512 else if (i < 10) 256 else 64;
}

const vt = blk: {
    var v = gates.hooks(Case);
    v.prepare = prepare;
    v.replaced = replaced;
    break :blk v;
};

pub fn collect(a: std.mem.Allocator, gpu: @import("check.zig").Gpu, stream: cuda.Stream, kernels: *api.Kernels, cases: *[count]Case, out: *std.ArrayList(gates.Kernel)) !void {
    if (!kernels.hasWide4() or !kernels.hasSplit() or kernels.f16_count != api.f16_names.len) return error.MissingProjectionTiles;
    for (cases, 0..) |*c, idx| {
        const i = idx / 2;
        const fault = idx % 2 == 1;
        const k = step(i);
        const m = if (i < 10) @as(usize, 1) << @intCast(i % 5) else if (i < 14) wo.wide_tile_rows[(i - 10) / 2] else if (i < 18) wo.wide4_tile_rows[(i - 14) / 2] else 16;
        const n: usize = if (i < 10) (if (i < 5) 4 else 8) else if (i >= 14 and i < 18) 128 else 64;
        c.* = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .backend = .{ .kernels = kernels, .index = i }, .format = if (i < 10 or i % 2 == 1) .f16 else .bf16, .control = if (fault) .tail else .production };
        const b = &c.backend;
        b.shapes = .{ .{ .rows = m + 1, .n = n + 1, .k = k }, .{ .rows = 17, .n = if (i >= 18) 255 else 513, .k = 2048 }, .{ .rows = 33, .n = 7, .k = 8192 } };
        var kernel = c.kernel();
        kernel.spec.name = try std.fmt.bufPrint(&b.label, "cuda projection tile {s}{s}", .{ names[i], if (fault) " control: missing last row" else "" });
        kernel.spec.served = &b.shapes;
        kernel.spec.tiles = .{ .{ .size = m }, .{ .size = n }, .{ .size = k, .step = k, .min = k } };
        kernel.spec.replaces = "tf_qwen4_projection";
        kernel.vt = &vt;
        try out.append(a, kernel);
    }
}
