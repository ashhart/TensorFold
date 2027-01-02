//! gfx12 WMMA tile for 4-bit affine products of 16..64 rows outside lane rounds (drafter frame/absorb).

const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const hl = @import("../launch.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const affine = @import("affine.zig");

const Error = runtime.Error;

pub const min_rows = 16;
pub const most_rows = 64;
/// kAw12Waves: the waves a block splits K over.
const waves = 8;
/// Columns a wave carries in 16-column tiles, and the code groups the tile has code for.
const col_tiles = [_]usize{ 1, 2, 4 };
const groups = [_]u16{ 32, 64, 128 };

/// Whether the tile takes a product of `m` rows (a drafter's from one): 4-bit codes in groups of 32, 64 or 128.
pub fn takes(m: usize, k: usize, bits: u8, group: u16, draft: bool) bool {
    return m >= @as(usize, if (draft) 1 else min_rows) and m <= most_rows and bits == 4 and std.mem.indexOfScalar(u16, &groups, group) != null and
        k % group == 0 and k / group >= waves;
}

/// 16-column tiles a wave carries: four on wide outputs, two on long K or mid widths, one past 32 rows or to 16.
pub fn colTiles(m: usize, n: usize, k: usize) usize {
    if (m > 32 or m <= 16) return 1;
    if (n >= 8192) return 4;
    if (n >= 4096 or k >= 4096) return 2;
    return 1;
}

/// Rows a gate and up pair takes in one launch with silu(gate) * up as its epilogue.
pub const pair_rows = 32;

pub const RmsDynConvPrev = extern struct {
    x: u64,
    dyn: u64,
    base: u64,
    res: u64,
    norm_w: u64,
    h_out: u64,
    flags: u64,
    eps: f32,
    pad: i32 = 0,
};

pub const Functions = struct {
    f: [4][col_tiles.len][groups.len]?Function,
    pair: [2][groups.len]Function,
    dynconv: [groups.len]Function,
    rms_dynconv: [groups.len]Function,
    n1_rms_dynconv: [groups.len]Function,
    /// Max co-resident workgroups per cooperative grid (0 when cooperative launch is unavailable).
    coop_rms_dynconv: [groups.len]u32 = @splat(0),
    coop_n1_rms_dynconv: [groups.len]u32 = @splat(0),
    /// Device arrival flags for cooperative spin-barrier conv/RMS kernels (0 until initFlags).
    flags: u64 = 0,

    const flags_cap: usize = 256;

    pub fn initFlags(fs: *Functions, r: *const runtime.Runtime) Error!void {
        var ptr: ?*anyopaque = null;
        if (r.api.hipMalloc(&ptr, flags_cap * @sizeOf(u32)) != 0) return error.HipFailed;
        errdefer _ = r.api.hipFree(ptr);
        if (r.api.hipMemset(ptr, 0, flags_cap * @sizeOf(u32)) != 0) return error.HipFailed;
        fs.flags = @intFromPtr(ptr);
    }

    pub fn deinitFlags(fs: *Functions, r: *const runtime.Runtime) void {
        if (fs.flags != 0) {
            _ = r.api.hipFree(@ptrFromInt(fs.flags));
            fs.flags = 0;
        }
    }

    pub fn load(m: Module) Error!Functions {
        var fs: Functions = .{ .f = @splat(@splat(@splat(null))), .pair = undefined, .dynconv = undefined, .rms_dynconv = undefined, .n1_rms_dynconv = undefined };
        inline for (groups, 0..) |g, gi| {
            fs.dynconv[gi] = try m.function(std.fmt.comptimePrint("tf_affine_wmma12_m1_dynconv_g{d}", .{g}));
            fs.rms_dynconv[gi] = try m.function(std.fmt.comptimePrint("tf_affine_wmma12_m1_rms_dynconv_g{d}", .{g}));
            fs.n1_rms_dynconv[gi] = try m.function(std.fmt.comptimePrint("tf_affine_wmma12_m1_n1_rms_dynconv_g{d}", .{g}));
            fs.coop_rms_dynconv[gi] = cooperativeCapacity(m.r, fs.rms_dynconv[gi]);
            fs.coop_n1_rms_dynconv[gi] = cooperativeCapacity(m.r, fs.n1_rms_dynconv[gi]);
        }
        inline for (1..3) |mt| inline for (groups, 0..) |g, gi| {
            fs.pair[mt - 1][gi] = try m.function(std.fmt.comptimePrint("tf_affine_wmma12_m{d}_pair_g{d}", .{ mt, g }));
        };
        inline for (1..5) |mt| inline for (col_tiles, 0..) |nt, ni| inline for (groups, 0..) |g, gi| {
            if (mt <= 2 or nt == 1) fs.f[mt - 1][ni][gi] = try m.function(std.fmt.comptimePrint("tf_affine_wmma12_m{d}_n{d}_g{d}", .{ mt, nt, g }));
        };
        return fs;
    }

    /// `a` (or the sides of a group, `sides.count` > 0, `a.n` their widest) over `a.m` rows in one launch.
    pub fn go(fs: *const Functions, r: *const runtime.Runtime, a: affine.Arg, sides_in: affine.StreamSides, s: abi.Stream) Error!void {
        const m: usize = @intCast(a.m);
        const mt = (m + 15) / 16;
        var nt = colTiles(m, @intCast(a.n), @intCast(a.k));
        if (a.group == 64 and a.scale.kind == 3) {
            if (sides_in.count == 0) {
                if (a.n <= 0 or @mod(a.n, 16) != 0) return error.Invalid;
                while (nt > 1 and @mod(a.n, @as(c_int, @intCast(16 * nt))) != 0) nt /= 2;
            } else for (0..@intCast(sides_in.count)) |i| {
                const sn = sides_in.n[i];
                if (sn <= 0 or @mod(sn, 16) != 0) return error.Invalid;
                while (nt > 1 and @mod(sn, @as(c_int, @intCast(16 * nt))) != 0) nt /= 2;
            }
        }
        const ni = std.mem.indexOfScalar(usize, &col_tiles, nt).?;
        const gi = std.mem.indexOfScalar(u16, &groups, @intCast(a.group)) orelse return error.Invalid;
        const f = fs.f[mt - 1][ni][gi] orelse return error.Invalid;
        const per: c_int = @intCast(16 * nt);
        var sides = sides_in;
        var blocks: c_int = 0;
        if (sides.count == 0) {
            blocks = @divTrunc(a.n + per - 1, per);
        } else for (0..@intCast(sides.count)) |i| {
            sides.first[i] = blocks;
            blocks += @divTrunc(sides.n[i] + per - 1, per);
            sides.first[i + 1] = blocks;
        }
        if (s == util.counting) return;
        var args: hl.Args = .{};
        try args.add(a);
        try args.add(sides);
        try hl.launch(f, .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = 32 * waves } }, .{ .r = r, .handle = s }, &args);
    }

    /// silu(x gate) * up over `a.m` rows (`pair_rows` at most) in one launch: sides 0 and 1 gate and up, out side 0's.
    pub fn goPair(fs: *const Functions, r: *const runtime.Runtime, a: affine.Arg, sides: affine.StreamSides, s: abi.Stream) Error!void {
        const m: usize = @intCast(a.m);
        if (m == 0 or m > pair_rows or sides.count != 2 or sides.n[0] != sides.n[1]) return error.Invalid;
        const gi = std.mem.indexOfScalar(u16, &groups, @intCast(a.group)) orelse return error.Invalid;
        const f = fs.pair[(m - 1) / 16][gi];
        if (s == util.counting) return;
        var args: hl.Args = .{};
        try args.add(a);
        try args.add(sides);
        const blocks: u32 = @intCast(@divTrunc(sides.n[0] + 15, 16));
        try hl.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 32 * waves } }, .{ .r = r, .handle = s }, &args);
    }

    /// Fused conv projection + dyn_conv(branch=0) -> `xin` and branch=1 -> `a.out16` (`dyn`) in one launch (M <= 16).
    pub fn goDynConv(fs: *const Functions, r: *const runtime.Runtime, a: affine.Arg, base: u64, xin: u64, conv_group: usize, block_rows: usize, s: abi.Stream) Error!void {
        const m: usize = @intCast(a.m);
        const k: usize = @intCast(a.k);
        const conv_groups = @divExact(k, conv_group);
        if (m == 0 or m > 16 or conv_groups % 16 != 0 or @as(usize, @intCast(a.n)) != 4 * conv_groups) return error.Invalid;
        const gi = std.mem.indexOfScalar(u16, &groups, @intCast(a.group)) orelse return error.Invalid;
        if (s == util.counting) return;
        var args: hl.Args = .{};
        try args.add(a);
        try args.add(base);
        try args.add(xin);
        try args.add(@as(c_int, @intCast(conv_group)));
        try args.add(@as(c_int, @intCast(block_rows)));
        const blocks: u32 = @intCast(2 * (conv_groups / 16));
        try hl.launch(fs.dynconv[gi], .{ .grid = .{ .x = blocks }, .block = .{ .x = 32 * waves } }, .{ .r = r, .handle = s }, &args);
    }

    /// Max co-resident 256T blocks for a spin-barrier kernel, or 0 if cooperative launch is unsupported.
    pub fn cooperativeCapacity(r: *const runtime.Runtime, f: Function) u32 {
        var count: c_int = 0;
        if (r.api.hipGetDeviceCount(&count) != 0 or count <= 0) return 0;
        var min_cus: u32 = std.math.maxInt(u32);
        for (0..@intCast(count)) |dev| {
            var coop: c_int = 0;
            var cus: c_int = 0;
            if (r.api.hipDeviceGetAttribute(&coop, .cooperative_launch, @intCast(dev)) != 0 or coop == 0) return 0;
            if (r.api.hipDeviceGetAttribute(&cus, .multiprocessor_count, @intCast(dev)) != 0 or cus <= 0) return 0;
            min_cus = @min(min_cus, @as(u32, @intCast(cus)));
        }
        const active = f.occupancy(32 * waves, 0) catch return 0;
        if (active == 0) return 0;
        return std.math.mul(u32, min_cus, active) catch std.math.maxInt(u32);
    }

    /// True when `s` is not recording a HIP graph and `blocks` fits in the proven cooperative co-resident grid.
    pub fn canCooperative(r: *const runtime.Runtime, s: abi.Stream, cap: u32, blocks: usize) bool {
        if (blocks == 0 or blocks > cap) return false;
        if (s == util.counting) return true;
        var status: abi.CaptureStatus = .none;
        if (r.api.hipStreamIsCapturing(s, &status) != 0 or status != .none) return false;
        return true;
    }

    /// Whether `rms_dynconv` for `group` and `blocks` satisfies the cooperative producer-progress precondition.
    pub fn fitsRmsDynConv(fs: *const Functions, r: *const runtime.Runtime, group: u16, blocks: usize, s: abi.Stream) bool {
        const gi = std.mem.indexOfScalar(u16, &groups, group) orelse return false;
        return canCooperative(r, s, fs.coop_rms_dynconv[gi], blocks);
    }

    /// Whether `n1_rms_dynconv` for `group` and `blocks` satisfies the cooperative producer-progress precondition.
    pub fn fitsN1RmsDynConv(fs: *const Functions, r: *const runtime.Runtime, group: u16, blocks: usize, s: abi.Stream) bool {
        const gi = std.mem.indexOfScalar(u16, &groups, group) orelse return false;
        return canCooperative(r, s, fs.coop_n1_rms_dynconv[gi], blocks);
    }

    /// Fused prev dyn_conv(b1)+res+RMSNorm -> `a.x` + conv proj + dyn_conv(b0) -> `xin` (cooperative co-resident grid).
    pub fn goRmsDynConv(fs: *const Functions, r: *const runtime.Runtime, a: affine.Arg, p: RmsDynConvPrev, base: u64, xin: u64, conv_group: usize, block_rows: usize, s: abi.Stream) Error!void {
        const m: usize = @intCast(a.m);
        const k: usize = @intCast(a.k);
        const conv_groups = @divExact(k, conv_group);
        const blocks = 4 * (conv_groups / 16);
        if (m == 0 or m > 16 or m > blocks or blocks > 32 or k > 2048 or conv_groups % 16 != 0 or @as(usize, @intCast(a.n)) != 4 * conv_groups or p.flags == 0) return error.Invalid;
        const gi = std.mem.indexOfScalar(u16, &groups, @intCast(a.group)) orelse return error.Invalid;
        if (!canCooperative(r, s, fs.coop_rms_dynconv[gi], blocks)) return error.Invalid;
        if (s == util.counting) return;
        var args: hl.Args = .{};
        try args.add(a);
        try args.add(p);
        try args.add(base);
        try args.add(xin);
        try args.add(@as(c_int, @intCast(conv_group)));
        try args.add(@as(c_int, @intCast(block_rows)));
        try hl.launch(fs.rms_dynconv[gi], .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = 32 * waves }, .cooperative = true }, .{ .r = r, .handle = s }, &args);
    }

    /// Fused m1_n1 BF16 projection + rms_dynconv or tail in one cooperative co-resident launch.
    pub fn goN1RmsDynConv(fs: *const Functions, r: *const runtime.Runtime, proj: affine.Arg, conv: affine.Arg, p: RmsDynConvPrev, base: u64, xin: u64, conv_group: usize, block_rows: usize, s: abi.Stream) Error!void {
        const m: usize = @intCast(proj.m);
        const n: usize = @intCast(proj.n);
        const blocks = (n + 15) / 16;
        if (m == 0 or m > 16 or n == 0 or n > 2048 or blocks > 128 or p.flags == 0) return error.Invalid;
        if (conv.words != 0) {
            const k: usize = @intCast(conv.k);
            const conv_groups = @divExact(k, conv_group);
            const tail = 4 * (conv_groups / 16);
            if (k != n or conv_groups % 16 != 0 or m > tail or tail > 32 or tail > blocks or @as(usize, @intCast(conv.n)) != 4 * conv_groups or conv.group != proj.group) return error.Invalid;
        } else if (m > blocks) return error.Invalid;
        const gi = std.mem.indexOfScalar(u16, &groups, @intCast(proj.group)) orelse return error.Invalid;
        if (!canCooperative(r, s, fs.coop_n1_rms_dynconv[gi], blocks)) return error.Invalid;
        if (s == util.counting) return;
        var args: hl.Args = .{};
        try args.add(proj);
        try args.add(conv);
        try args.add(p);
        try args.add(base);
        try args.add(xin);
        try args.add(@as(c_int, @intCast(conv_group)));
        try args.add(@as(c_int, @intCast(block_rows)));
        try hl.launch(fs.n1_rms_dynconv[gi], .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = 32 * waves }, .cooperative = true }, .{ .r = r, .handle = s }, &args);
    }
};

test "the WMMA tile takes 16 to 64 rows (a drafter's from one) of 4-bit codes in whole groups, a group a wave at least" {
    try std.testing.expect(takes(16, 2048, 4, 64, false) and takes(64, 10240, 4, 32, false) and takes(33, 6144, 4, 128, false));
    try std.testing.expect(!takes(15, 2048, 4, 64, false) and !takes(65, 2048, 4, 64, true) and !takes(16, 2048, 8, 64, true));
    try std.testing.expect(!takes(16, 2048, 4, 48, false) and !takes(16, 448, 4, 64, false));
    try std.testing.expect(takes(1, 2048, 4, 64, true) and takes(7, 10240, 4, 64, true) and !takes(0, 2048, 4, 64, true));
}

test "a wave carries one column tile past 32 rows or to 16, more on wide or long products between" {
    try std.testing.expectEqual(@as(usize, 1), colTiles(48, 12288, 2048));
    try std.testing.expectEqual(@as(usize, 4), colTiles(32, 12288, 2048));
    try std.testing.expectEqual(@as(usize, 2), colTiles(17, 2048, 10240));
    try std.testing.expectEqual(@as(usize, 1), colTiles(16, 12288, 10240));
    try std.testing.expectEqual(@as(usize, 1), colTiles(17, 2048, 2048));
}

test "cooperative grid guard enforces producer co-residency, cooperative launch support and non-capture" {
    const Mock = struct {
        var coop_ok: c_int = 1;
        var cus: c_int = 32;
        var active: c_int = 2;
        var capture: abi.CaptureStatus = .none;
        var coop_called: bool = false;
        fn devCount(out: *c_int) callconv(.c) abi.Result {
            out.* = 1;
            return 0;
        }
        fn attr(out: *c_int, key: abi.DeviceAttribute, _: c_int) callconv(.c) abi.Result {
            out.* = switch (key) {
                .cooperative_launch => coop_ok,
                .multiprocessor_count => cus,
                else => 0,
            };
            return 0;
        }
        fn occ(out: *c_int, _: abi.Function, _: c_int, _: usize) callconv(.c) abi.Result {
            out.* = active;
            return 0;
        }
        fn isCap(_: abi.Stream, out: *abi.CaptureStatus) callconv(.c) abi.Result {
            out.* = capture;
            return 0;
        }
        fn launchCoop(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            coop_called = true;
            return 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipGetDeviceCount = Mock.devCount;
    r.api.hipDeviceGetAttribute = Mock.attr;
    r.api.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor = Mock.occ;
    r.api.hipStreamIsCapturing = Mock.isCap;
    r.api.hipModuleLaunchCooperativeKernel = Mock.launchCoop;
    const f: Function = .{ .r = &r, .handle = @ptrFromInt(64) };
    const cap = Functions.cooperativeCapacity(&r, f);
    try std.testing.expectEqual(@as(u32, 64), cap);
    try std.testing.expect(Functions.canCooperative(&r, @ptrFromInt(32), cap, 64));
    try std.testing.expect(!Functions.canCooperative(&r, @ptrFromInt(32), cap, 65));
    Mock.capture = .active;
    try std.testing.expect(!Functions.canCooperative(&r, @ptrFromInt(32), cap, 32));
    Mock.capture = .none;
    Mock.coop_ok = 0;
    try std.testing.expectEqual(@as(u32, 0), Functions.cooperativeCapacity(&r, f));
    Mock.coop_ok = 1;
    var fs: Functions = .{ .f = @splat(@splat(@splat(null))), .pair = undefined, .dynconv = undefined, .rms_dynconv = @splat(f), .n1_rms_dynconv = @splat(f), .coop_rms_dynconv = @splat(cap), .coop_n1_rms_dynconv = @splat(cap) };
    const a: affine.Arg = .{ .x = 16, .words = 16, .scale = .{ .p = 16, .kind = 1 }, .bias = .{ .p = 16, .kind = 1 }, .out = 0, .out16 = 16, .m = 8, .n = 256, .k = 1024, .bits = 4, .group = 64, .fp16 = 0 };
    const p: RmsDynConvPrev = .{ .x = 16, .dyn = 16, .base = 16, .res = 16, .norm_w = 16, .h_out = 16, .flags = 16, .eps = 1e-6 };
    Mock.coop_called = false;
    try fs.goRmsDynConv(&r, a, p, 16, 16, 16, 8, @ptrFromInt(32));
    try std.testing.expect(Mock.coop_called);
    fs.coop_rms_dynconv = @splat(15);
    try std.testing.expectError(error.Invalid, fs.goRmsDynConv(&r, a, p, 16, 16, 16, 8, @ptrFromInt(32)));
}

test "packed go steps column tiles down on partial tails (N % 32 == 16) and rejects unaligned N" {
    const Mock = struct {
        var last_fn: ?abi.Function = null;
        var last_gx: c_uint = 0;
        fn launch(f: abi.Function, gx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            last_fn = f;
            last_gx = gx;
            return 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipModuleLaunchKernel = Mock.launch;
    const h1: abi.Function = @ptrFromInt(0x100);
    const h2: abi.Function = @ptrFromInt(0x200);
    const h4: abi.Function = @ptrFromInt(0x400);
    var fs: Functions = .{ .f = @splat(@splat(@splat(null))), .pair = undefined, .dynconv = undefined, .rms_dynconv = undefined, .n1_rms_dynconv = undefined };
    fs.f[1][0][1] = .{ .r = &r, .handle = h1 };
    fs.f[1][1][1] = .{ .r = &r, .handle = h2 };
    fs.f[1][2][1] = .{ .r = &r, .handle = h4 };
    const st: abi.Stream = @ptrFromInt(32);
    var a: affine.Arg = .{ .x = 16, .words = 16, .scale = .{ .p = 16, .kind = 3 }, .bias = .{ .p = 16, .kind = 3 }, .out = 0, .out16 = 16, .m = 21, .n = 48, .k = 4096, .bits = 4, .group = 64, .fp16 = 0 };
    try fs.go(&r, a, .{}, st);
    try std.testing.expectEqual(@as(?abi.Function, h1), Mock.last_fn);
    try std.testing.expectEqual(@as(c_uint, 3), Mock.last_gx);
    a.scale.kind = 1;
    try fs.go(&r, a, .{}, st);
    try std.testing.expectEqual(@as(?abi.Function, h2), Mock.last_fn);
    try std.testing.expectEqual(@as(c_uint, 2), Mock.last_gx);
    a.scale.kind = 3;
    a.n = 8224;
    try fs.go(&r, a, .{}, st);
    try std.testing.expectEqual(@as(?abi.Function, h2), Mock.last_fn);
    try std.testing.expectEqual(@as(c_uint, 257), Mock.last_gx);
    a.n = 4096;
    const sides: affine.StreamSides = .{ .count = 2, .n = .{ 4096, 48, 0, 0 } };
    try fs.go(&r, a, sides, st);
    try std.testing.expectEqual(@as(?abi.Function, h1), Mock.last_fn);
    try std.testing.expectEqual(@as(c_uint, 259), Mock.last_gx);
    a.n = 40;
    try std.testing.expectError(error.Invalid, fs.go(&r, a, .{}, st));
    const bad_sides: affine.StreamSides = .{ .count = 2, .n = .{ 64, 40, 0, 0 } };
    try std.testing.expectError(error.Invalid, fs.go(&r, a, bad_sides, st));
}
