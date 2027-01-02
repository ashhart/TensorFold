//! GLM-5.3-Flash's affine 4-bit matmul for the draft head (the Python family's qmm.matmul, tile 2) and its tiling.

const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");

/// qmm_group.cu's tile-2 instantiation (LaneTile<64, 16, 64, 1, 4, 8>, bf16 out), as zig/kernels/cuda exports it.
const group_symbol = "_ZN12tf_qmm_group12group_kernelILi64ELi16ELi64ELi1ELi4ELi8ELb0ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfNS_5PartsEiiiii";
const group_smem: u32 = 35328; // LaneTile<64, 16, 64, 1, 4, 8>::SMEM

/// qmm_group.cu's Part and Parts, passed by value: four projections at most, one used here.
const Part = extern struct { w: u64, scales: u64, biases: u64, out: u64, n: c_int, npad: c_int, sk: c_int, tiles: c_int, first: c_int };
const Parts = extern struct { p: [4]Part, count: c_int };

comptime {
    std.debug.assert(@sizeOf(Part) == 56 and @sizeOf(Parts) == 232);
}

/// A tiled 4-bit matrix [n][k] (shared.Q4): packed words, (k / 64, npad) bf16 scales and biases, npad = n up to 128s.
pub const Q4 = struct { w: u64, s: u64, b: u64, n: usize, k: usize, npad: usize };

pub const Kernels = struct {
    group: cuda.Function,
    pack_dense: cuda.Function,
    transpose: cuda.Function,
    gb10: bool, // kept for layout compatibility; PDL follows clusters (sm_90+) and TF_GLM_PDL
    clusters: bool = true, // distributed-smem split-K clusters and PDL in qmm_group.cu need sm_90+

    /// From the qmm_group and affine4_pack modules.
    pub fn load(group: cuda.Module, ops: cuda.Module, ctx: *const cuda.Context) !Kernels {
        const major = try ctx.attribute(.compute_capability_major);
        const minor = try ctx.attribute(.compute_capability_minor);
        const k: Kernels = .{
            .group = try group.function(group_symbol),
            .pack_dense = try ops.function("tf_pack_dense"),
            .transpose = try ops.function("tf_transpose_pad16"),
            .gb10 = major == 12 and minor == 1,
            .clusters = major >= 9,
        };
        try k.group.allowDynamicShared(group_smem);
        return k;
    }
};

pub fn npadOf(n: usize) usize {
    return (n + 127) / 128 * 128;
}

/// Device bytes of a Q4's words, scales and biases.
pub fn bytes(n: usize, k: usize) [3]usize {
    const p = npadOf(n);
    return .{ p * k / 2, k / 64 * p * 2, k / 64 * p * 2 };
}

/// qmm.split_k: K slices fixed by the weight's shape, never by the row count.
pub fn splitK(n: usize, k: usize) usize {
    const tiles = (n + 63) / 64;
    const groups = k / 64;
    var sk: usize = 1;
    while (sk < 8 and tiles * sk < 192 and groups % (sk * 2) == 0 and groups / (sk * 2) >= 8) sk *= 2;
    return sk;
}

/// qmm.split_k gated on cluster support (sm_90+): qmm_group's sk > 1 path traps below sm_90.
pub fn splitKFor(n: usize, k: usize, clusters: bool) usize {
    return if (clusters) splitK(n, k) else 1;
}

/// shared.pack: MLX words i32 [n][k/8] and bf16 scales and biases [n][k/64] -> `q` (caller's buffers, `bytes` long).
pub fn pack(ks: *const Kernels, stream: cuda.Stream, words: u64, scales: u64, biases: u64, q: Q4) !void {
    const kg = q.k / 64;
    const total: u64 = @as(u64, q.npad / 64) * kg * 512;
    var a: cuda.Args = .{};
    a.add(words);
    for ([_]usize{ q.n, q.k / 8, kg }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(q.w);
    a.add(@as(c_longlong, @intCast(total)));
    try cuda.launch.launch(ks.pack_dense, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
    for ([_]u64{ scales, biases }, [_]u64{ q.s, q.b }) |src, dst| {
        var t: cuda.Args = .{};
        t.add(src);
        for ([_]usize{ q.n, kg, q.npad }) |v| t.add(@as(c_int, @intCast(v)));
        t.add(dst);
        const cells = @as(u64, kg) * q.npad;
        try cuda.launch.launch(ks.transpose, .{ .grid = .{ .x = @intCast((cells + 255) / 256) }, .block = .{ .x = 256 } }, stream, &t);
    }
}

/// qmm.matmul of a Q4 (tile 2, up to 16 rows): x bf16 (`ldx` apart), group sums xs fp32 [rows][k/64] -> out bf16.
pub fn matmul(ks: *const Kernels, stream: cuda.Stream, x: u64, ldx: usize, xs: u64, q: Q4, out: u64, rows: usize) !void {
    if (rows == 0 or rows > 16) return error.WindowTooWide;
    const sk = splitKFor(q.n, q.k, ks.clusters);
    const tiles = (q.n + 63) / 64;
    var parts: Parts = std.mem.zeroes(Parts);
    parts.count = 1;
    parts.p[0] = .{ .w = q.w, .scales = q.s, .biases = q.b, .out = out, .n = @intCast(q.n), .npad = @intCast(q.npad), .sk = @intCast(sk), .tiles = @intCast(tiles), .first = 0 };
    const rows_t = (rows + 15) / 16;
    const clusters = rows_t * tiles; // one part: a cluster is the sk K slices of one column tile
    var a: cuda.Args = .{};
    a.add(x);
    a.add(xs);
    a.add(parts);
    for ([_]usize{ rows, q.k, if (rows == 1) q.k else ldx, rows_t, sk }) |v| a.add(@as(c_int, @intCast(v))); // M, K, ldx, rows_t, C
    const cfg: cuda.Config = .{
        .grid = .{ .x = @intCast(clusters * sk) },
        .block = .{ .x = 128 },
        .shared = group_smem,
        .cluster = if (sk > 1) .{ .x = @intCast(sk) } else null,
        .pdl = ks.clusters and cuda_pdl.on(),
    };
    try cuda.launch.launch(ks.group, cfg, stream, &a);
}

test "the draft head's shape takes one K slice; npad rounds to 128s" {
    try std.testing.expectEqual(@as(usize, 1), splitK(77440, 4096));
    try std.testing.expectEqual(@as(usize, 77440), npadOf(77440));
    try std.testing.expectEqual(@as(usize, 51712), npadOf(51627));
}

test "pre-sm_90 GPUs disable cluster split-K on DFlash2 shapes while sm_90+ keeps splitK" {
    try std.testing.expectEqual(@as(usize, 8), splitKFor(1024, 4096, true));
    try std.testing.expectEqual(@as(usize, 8), splitKFor(2048, 4096, true));
    try std.testing.expectEqual(@as(usize, 4), splitKFor(4096, 4096, true));
    try std.testing.expectEqual(@as(usize, 4), splitKFor(4096, 20480, true));
    try std.testing.expectEqual(@as(usize, 2), splitKFor(6144, 4096, true));
    try std.testing.expectEqual(@as(usize, 1), splitKFor(77440, 4096, true));
    try std.testing.expectEqual(@as(usize, 1), splitKFor(1024, 4096, false));
    try std.testing.expectEqual(@as(usize, 1), splitKFor(2048, 4096, false));
    try std.testing.expectEqual(@as(usize, 1), splitKFor(4096, 4096, false));
    try std.testing.expectEqual(@as(usize, 1), splitKFor(4096, 20480, false));
    try std.testing.expectEqual(@as(usize, 1), splitKFor(6144, 4096, false));
    try std.testing.expectEqual(@as(usize, 1), splitKFor(77440, 4096, false));
}

test "Kernels.load gates cluster split-K on compute capability major >= 9" {
    const Fake = struct {
        var major: c_int = 0;
        var minor: c_int = 0;

        fn getAttr(out: *c_int, attr: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = switch (attr) {
                .compute_capability_major => major,
                .compute_capability_minor => minor,
                else => 0,
            };
            return cuda.abi.success;
        }

        fn getFunc(out: *cuda.abi.Function, _: cuda.abi.Module, _: [*:0]const u8) callconv(.c) cuda.abi.Result {
            out.* = @ptrFromInt(1);
            return cuda.abi.success;
        }

        fn setAttr(_: cuda.abi.Function, _: cuda.abi.FunctionAttribute, _: c_int) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
    };
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuDeviceGetAttribute = Fake.getAttr;
    d.api.cuModuleGetFunction = Fake.getFunc;
    d.api.cuFuncSetAttribute = Fake.setAttr;
    const mod: cuda.Module = .{ .d = &d, .handle = @ptrFromInt(1) };
    const ctx: cuda.Context = .{ .d = &d, .device = 0, .handle = @ptrFromInt(1) };

    for ([_]struct { maj: c_int, min: c_int, clusters: bool, gb10: bool }{
        .{ .maj = 8, .min = 0, .clusters = false, .gb10 = false },
        .{ .maj = 8, .min = 9, .clusters = false, .gb10 = false },
        .{ .maj = 9, .min = 0, .clusters = true, .gb10 = false },
        .{ .maj = 12, .min = 0, .clusters = true, .gb10 = false },
        .{ .maj = 12, .min = 1, .clusters = true, .gb10 = true },
    }) |tc| {
        Fake.major = tc.maj;
        Fake.minor = tc.min;
        const ks = try Kernels.load(mod, mod, &ctx);
        try std.testing.expectEqual(tc.clusters, ks.clusters);
        try std.testing.expectEqual(tc.gb10, ks.gb10);
    }
}

test "q4.matmul uses plain sk=1 launch without clusters and clustered split-K with clusters" {
    const Seen = struct {
        var plain: usize = 0;
        var extended: usize = 0;
        var grid_x: c_uint = 0;
        var cluster_x: c_uint = 0;
        var pdl_attr: c_int = 0;
        var part_sk: c_int = 0;
        var arg_c: c_int = 0;

        fn reset() void {
            plain = 0;
            extended = 0;
            grid_x = 0;
            cluster_x = 0;
            pdl_attr = 0;
            part_sk = 0;
            arg_c = 0;
        }

        fn recordArgs(params: ?[*]?*anyopaque) void {
            const p = params orelse return;
            const parts: *const Parts = @ptrCast(@alignCast(p[2].?));
            const c_val: *const c_int = @ptrCast(@alignCast(p[7].?));
            part_sk = parts.p[0].sk;
            arg_c = c_val.*;
        }

        fn run(_: cuda.abi.Function, gx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            plain += 1;
            grid_x = gx;
            cluster_x = 0;
            recordArgs(params);
            return cuda.abi.success;
        }

        fn ex(c: *const cuda.abi.LaunchConfig, _: cuda.abi.Function, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            extended += 1;
            grid_x = c.grid_x;
            cluster_x = 0;
            if (c.attrs) |attrs| for (attrs[0..c.num_attrs]) |at| {
                if (at.id == .cluster_dimension) cluster_x = at.value.cluster_dim.x;
                if (at.id == .programmatic_stream_serialization) pdl_attr = at.value.int;
            };
            recordArgs(params);
            return cuda.abi.success;
        }
    };
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    d.api.cuLaunchKernel = Seen.run;
    d.api.cuLaunchKernelEx = Seen.ex;
    const f: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(10) };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const weight: Q4 = .{ .w = 0x1000, .s = 0x2000, .b = 0x3000, .n = 1024, .k = 4096, .npad = 1024 };

    Seen.reset();
    const no_cluster: Kernels = .{ .group = f, .pack_dense = f, .transpose = f, .gb10 = false, .clusters = false };
    try matmul(&no_cluster, stream, 0x4000, 4096, 0x5000, weight, 0x6000, 1);
    try std.testing.expectEqual(@as(usize, 1), Seen.plain);
    try std.testing.expectEqual(@as(usize, 0), Seen.extended);
    try std.testing.expectEqual(@as(c_uint, 16), Seen.grid_x);
    try std.testing.expectEqual(@as(c_uint, 0), Seen.cluster_x);
    try std.testing.expectEqual(@as(c_int, 1), Seen.part_sk);
    try std.testing.expectEqual(@as(c_int, 1), Seen.arg_c);

    Seen.reset();
    const with_cluster: Kernels = .{ .group = f, .pack_dense = f, .transpose = f, .gb10 = false, .clusters = true };
    try matmul(&with_cluster, stream, 0x4000, 4096, 0x5000, weight, 0x6000, 1);
    try std.testing.expectEqual(@as(usize, 0), Seen.plain);
    try std.testing.expectEqual(@as(usize, 1), Seen.extended);
    try std.testing.expectEqual(@as(c_uint, 128), Seen.grid_x);
    try std.testing.expectEqual(@as(c_uint, 8), Seen.cluster_x);
    try std.testing.expectEqual(@as(c_int, @intFromBool(cuda_pdl.on())), Seen.pdl_attr);
    try std.testing.expectEqual(@as(c_int, 8), Seen.part_sk);
    try std.testing.expectEqual(@as(c_int, 8), Seen.arg_c);

    // Draft head (sk=1) also enables sm_90+/sm_120 PDL when clusters=true and cuda_pdl.on().
    const head: Q4 = .{ .w = 0x1000, .s = 0x2000, .b = 0x3000, .n = 77440, .k = 4096, .npad = 77440 };
    Seen.reset();
    try matmul(&with_cluster, stream, 0x4000, 4096, 0x5000, head, 0x6000, 1);
    if (cuda_pdl.on()) {
        try std.testing.expectEqual(@as(usize, 0), Seen.plain);
        try std.testing.expectEqual(@as(usize, 1), Seen.extended);
        try std.testing.expectEqual(@as(c_int, 1), Seen.pdl_attr);
    } else {
        try std.testing.expectEqual(@as(usize, 1), Seen.plain);
        try std.testing.expectEqual(@as(usize, 0), Seen.extended);
    }
    try std.testing.expectEqual(@as(c_uint, 0), Seen.cluster_x);
    try std.testing.expectEqual(@as(c_int, 1), Seen.part_sk);

    Seen.reset();
    try matmul(&no_cluster, stream, 0x4000, 4096, 0x5000, head, 0x6000, 1);
    try std.testing.expectEqual(@as(usize, 1), Seen.plain);
    try std.testing.expectEqual(@as(usize, 0), Seen.extended);
    try std.testing.expectEqual(@as(c_int, 0), Seen.pdl_attr);
}
