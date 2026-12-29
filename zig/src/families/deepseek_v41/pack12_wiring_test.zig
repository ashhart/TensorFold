//! TF_DSV41_PACK12's launches: unset, those of the tree before it; set, another kernel and weight, nothing else.
const std = @import("std");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const block = @import("block.zig");
const calls = @import("block_calls.zig");
const Config = @import("config.zig").Config;
const rp = dk.replay;
const mhc = dk.ops.mhc;
const rg = dk.ops.rg;
const t = std.testing;

/// An address for a tensor: its own terabyte by name, the offset inside kept.
fn addr(x: calls.Tensor) u64 {
    const name = switch (x.role) {
        .weight, .buf => |r| r,
        .empty => return 0,
    };
    return (1 << 60) + ((std.hash.Wyhash.hash(3, name) & 0xffffff) << 32) + @as(u64, @intCast(x.offset));
}

fn arg(a: std.mem.Allocator, x: calls.Arg) !rp.Arg {
    return switch (x) {
        .i => |v| .{ .int = v },
        .f => |v| .{ .float = v },
        .b => |v| .{ .boolean = v },
        .none => .none,
        .t, .opaque_table => |v| .{ .tensor = .{ .ptr = addr(v), .dtype = std.meta.stringToEnum(rp.DType, @tagName(v.dt)).?, .shape = v.shape, .stride = v.stride } },
        .list => |l| blk: {
            const out = try a.alloc(rp.Arg, l.len);
            for (l, out) |v, *q| q.* = try arg(a, v);
            break :blk .{ .list = out };
        },
    };
}

/// One launch as the driver gets it. Bytes no kernel has a name for are cleared.
const Launch = struct { f: usize, grid: [3]c_uint, threads: c_uint, shared: c_uint, args: [224]u8 };

const Fake = struct {
    var list: std.ArrayList(Launch) = .empty;
    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, smem: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const h = @intFromPtr(f.?);
        const p: [*]const u8 = @ptrCast(args.?[0].?);
        var l: Launch = .{ .f = h, .grid = .{ gx, gy, gz }, .threads = bx * by * bz, .shared = smem, .args = @splat(0) };
        const len: usize = if (h < 200) @sizeOf(mhc.Args) else if (h < 300) @offsetOf(dk.ops.mhc_pf.Args, "R") + 4 else @sizeOf(rg.Args);
        @memcpy(l.args[0..len], p[0..len]);
        if (h < 200) @memset(l.args[@offsetOf(mhc.Args, "iters") + 4 .. @offsetOf(mhc.Args, "spin")], 0);
        if (h < 200) @memset(l.args[@offsetOf(mhc.Args, "defer") + 4 .. @sizeOf(mhc.Args)], 0);
        list.append(t.allocator, l) catch return 1;
        return cuda.abi.success;
    }
};

fn handle(d: *const cuda.Driver, h: usize) cuda.Function {
    return .{ .d = d, .handle = @ptrFromInt(h) };
}

/// Every kernel the router's and the mHC sites' launches can pick, each under its own number.
fn kernels(d: *const cuda.Driver) dk.Kernels {
    var k: dk.Kernels = undefined;
    for (&k.ops.mhc, 0..) |*row, i| for (row, 0..) |*f, j| {
        f.* = handle(d, 100 + 10 * i + j);
    };
    k.ops.mhc_coef = handle(d, 130);
    for (&k.ops.mhc_pf, 0..) |*f, i| f.* = handle(d, 200 + i);
    for (&k.ops.gemv, 0..) |*row, i| for (row, 0..) |*f, j| {
        f.* = handle(d, 300 + 10 * i + j);
    };
    for (&k.ops.narrow, 0..) |*row, i| for (row, 0..) |*f, j| {
        f.* = handle(d, 400 + 10 * i + j);
    };
    return k;
}

const rows = [_]i64{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 32, 33, 64 };

fn options(i: usize) block.Options {
    const pages = @divExact(1 << 20, block.Pool.page);
    var o: block.Options = .{ .world = 2, .rank = 1, .limit = 1 << 20, .rope_rows = (1 << 20) + 2048, .branches = true, .r1 = true, .taps = true, .pool = .{ .comp_pages = pages + 1, .ik_pages = pages + 1, .pts = pages } };
    if (i != 1) o.mhc_defer = true;
    if (i == 2) o.r1 = false;
    return o;
}

const Call = struct { ext: []const u8, func: []const u8, args: []const rp.Arg };

/// The router's and the mHC sites' calls of a decode window.
fn window(a: std.mem.Allocator, o: block.Options, n: i64) ![]const Call {
    const cfg: Config = .{};
    const w = try @import("prefill_heads_test.zig").widths(a);
    var out: std.ArrayList(Call) = .empty;
    for (try block.emit(a, &cfg, &w, o, &.{ 0, 2, 5, 20 }, n, 2048, true)) |*c| {
        if (!std.mem.startsWith(u8, c.name, "tf_dsv41_mhc_") and !std.mem.startsWith(u8, c.name, "tf_dsv41_router_gemv_")) continue;
        const args = try a.alloc(rp.Arg, c.args.len);
        for (c.args, args) |v, *q| q.* = try arg(a, v.arg);
        const dot = std.mem.indexOfScalar(u8, c.name, '.').?;
        try out.append(a, .{ .ext = c.name[0..dot], .func = c.name[dot + 1 ..], .args = args });
    }
    return out.items;
}

fn play(k: *dk.Kernels, d: *cuda.Driver, list: []const Call) !void {
    Fake.list.clearRetainingCapacity();
    var scratch: rp.Scratch = .{ .ptr = 0, .len = 0 };
    for (list) |c| try t.expect(try rp.call(k, .{ .d = d, .handle = null }, c.ext, c.func, c.args, &.{}, &scratch));
}

fn driver() cuda.Driver {
    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernel = Fake.launch;
    return d;
}

test "pack12 set: only launches using twins change kernel, weight address and router tile geometry" {
    defer Fake.list.clearAndFree(t.allocator);
    var d = driver();
    var k = kernels(&d);
    var set: dk.pack12.Set = .{ .f = undefined };
    defer set.twins.deinit(t.allocator);
    for (&set.f.gate, 0..) |*f, i| f.* = handle(&d, 600 + i);
    for (&set.f.mixer, 0..) |*f, i| f.* = handle(&d, 150 + i);
    var seen: [3]usize = @splat(0); // launches on a packed gate, on a packed mixer, the same as before
    for (0..3) |i| for (rows) |r| for (1..4) |bits| {
        const parts: dk.pack12.Parts = @bitCast(@as(u2, @intCast(bits)));
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const list = try window(arena.allocator(), options(i), r);
        set.twins.clearRetainingCapacity();
        for (list) |c| {
            const gate = std.mem.eql(u8, c.func, "route");
            if (!(gate and parts.gates) and !(parts.mixers and std.mem.eql(u8, c.ext, "tf_dsv41_mhc_cuda_v1") and std.mem.eql(u8, c.func, "run"))) continue;
            const w = c.args[if (gate) 1 else 6].tensor.ptr;
            if (w != 0) try set.twins.put(t.allocator, w, .{ .at = w + 4096, .bytes = 0, .plain = 0, .lines = if (gate) 0 else 2 });
        }
        k.ops.pack12 = null;
        try play(&k, &d, list);
        const before = try arena.allocator().dupe(Launch, Fake.list.items);
        k.ops.pack12 = &set;
        try play(&k, &d, list);
        try t.expectEqual(before.len, Fake.list.items.len);
        for (before, Fake.list.items) |was, now| {
            var want = was;
            if (parts.gates and was.f >= 400 and was.f < 510) { // every launch of the narrow kernel: 1 to 16 rows
                const rt = rg.rts[(was.f - 400) / 10];
                for (dk.pack12.row_tiles, 600..) |tile, h| if (tile[0] == rt) {
                    want.f = h;
                    want.threads = 32 * tile[1];
                    const experts: u32 = @intCast(@as(*align(1) rg.Args, @ptrCast(want.args[0..@sizeOf(rg.Args)])).E);
                    want.grid[0] = (experts + tile[1] - 1) / tile[1];
                };
                const a: *align(1) rg.Args = @ptrCast(want.args[0..@sizeOf(rg.Args)]);
                a.w += 4096;
                seen[0] += 1;
            } else if (parts.mixers and (was.f == 110 or was.f == 112 or was.f == 114)) { // R1's boundaries that project, BF16
                want.f = 150 + (was.f - 110) / 2;
                const a: *align(1) mhc.Args = @ptrCast(want.args[0..@sizeOf(mhc.Args)]);
                a.@"fn" += 4096;
                a.lines = 2;
                seen[1] += 1;
            } else seen[2] += 1;
            try t.expectEqualDeep(want, now);
        }
    };
    for (seen) |n| try t.expect(n > 0);
}

test "pack12 set: a prompt's last rows, two warps a block in BF16, cover every expert once on the packed kernel" {
    defer Fake.list.clearAndFree(t.allocator);
    var d = driver();
    var k = kernels(&d);
    var set: dk.pack12.Set = .{ .f = undefined };
    defer set.twins.deinit(t.allocator);
    for (&set.f.gate, 0..) |*f, i| f.* = handle(&d, 600 + i);
    try set.twins.put(t.allocator, 4096, .{ .at = 8192, .bytes = 0, .plain = 0 });
    k.ops.pack12 = &set;
    for (rg.rts) |rt| for ([_]c_int{ 128, 384 }) |E| {
        Fake.list.clearRetainingCapacity();
        const a: rg.Args = .{ .w = 4096, .xs = rg.D, .R = @intCast(rt), .E = E, .K = 6, .slots = 7 };
        try k.others(.{ .d = &d, .handle = null }).route(a, rt, 2, 0, @intCast(rt * @as(u32, @intCast(E))), 1);
        const l = Fake.list.items[0];
        const tile = dk.pack12.row_tiles[l.f - 600];
        try t.expectEqual(rt, tile[0]);
        try t.expectEqual(32 * tile[1], l.threads);
        try t.expectEqual([3]c_uint{ @as(c_uint, @intCast(E)) / tile[1], 1, 1 }, l.grid);
    };
}
