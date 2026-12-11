//! exl3_promptd.cu: prompt rows in decode's bytes, its own image, loaded only by Dense.promptExact (deep prefill).
const std = @import("std");
const candidate = @import("exl3_candidate.zig");
const driver = @import("driver.zig");
const abi = @import("abi.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const exl3 = @import("exl3.zig");

/// exl3_promptd.cu's TfExl3Chains: where exl3_linear.cu cuts the K sum (k tiles a chain, chains a split).
pub const ChainsArgs = extern struct { per: u32, wk: u32 };

/// The image's entry points by codebook, resolved in this order.
pub const symbols = [_][:0]const u8{ "tf_exl3_promptd_0", "tf_exl3_promptd_1", "tf_exl3_promptd_2" };

pub const Promptd = struct {
    mod: module.Module,
    fns: [3]module.Function,

    pub fn load(d: *const driver.Driver, image: []const u8) !Promptd {
        var mod = try module.Module.load(d, image);
        errdefer mod.unload();
        var p: Promptd = .{ .mod = mod, .fns = undefined };
        for (&p.fns, symbols) |*f, name| f.* = try mod.function(name);
        return p;
    }

    pub fn unload(p: *Promptd) void {
        p.mod.unload();
    }

    /// Prompt rows with `Linear.matmul`'s bytes at any row count, through `k`'s rotated-row scratch.
    pub fn run(p: *const Promptd, k: *const candidate.Kernels, s: stream_.Stream, rot_in: module.Function, x: u64, m: candidate.Matrix, out: u64, count: usize, f32_out: bool, plan_sk: u32, plan_wk: u32) !void {
        const elem: usize = if (f32_out) 4 else 2;
        try m.check();
        if (m.k > k.k_max) return error.Exl3InputsOverScratch;
        if (plan_sk == 0 or plan_wk == 0 or (m.k / 16) % (plan_sk * plan_wk) != 0) return error.Exl3Shape;
        const chains: ChainsArgs = .{ .per = @intCast(m.k / 16 / plan_sk / plan_wk), .wk = plan_wk };
        const chunk = candidate.prompt_chunk;
        var at: usize = 0;
        while (at < count) : (at += chunk) {
            const r = @min(chunk, count - at);
            var ra: launch_.Args = .{};
            ra.add(x + at * m.k * 2);
            ra.add(m.suh);
            ra.add(k.rotated.ptr);
            ra.add(@as(i32, 1)); // bf16 rows
            ra.add(@as(i32, @intCast(r)));
            ra.add(@as(i32, @intCast(m.k)));
            try launch_.launch(rot_in, .{ .grid = .{ .x = @intCast((m.k / 128 + 3) / 4), .y = @intCast(r), .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &ra);
            var a: launch_.Args = .{};
            a.add(k.rotated.ptr);
            a.add(@as(u32, @intCast(r)));
            a.add(m.trellis);
            a.add(m.svh);
            a.add(matrixArgs(m));
            a.add(chains);
            a.add(out + at * m.n * elem);
            a.add(@as(u32, @intFromBool(f32_out)));
            try launch_.launch(p.fns[@backingInt(m.codebook)], .{ .grid = .{ .x = @intCast(m.n / 128), .y = @intCast((r + 63) / 64), .z = 1 }, .block = .{ .x = 256 } }, s, &a);
        }
    }
};

/// exl3_candidate.zig's private Matrix.args, field for field, so that file stays main's.
fn matrixArgs(m: candidate.Matrix) candidate.MatrixArgs {
    return .{ .k = @intCast(m.k), .n = @intCast(m.n), .bits = m.bits, .tiles_n = @intCast(m.n / 16), .split = @intCast(candidate.split(m.k, m.n)) };
}

/// Dense.promptExact: the decode kernel's rotation, chains and epilogue; the first call loads this image.
pub fn promptExact(de: *exl3.Dense, s: stream_.Stream, w: exl3.Weight, x: u64, rows: usize, y: u64, yd: exl3.DType) !void {
    const m = try exl3.Dense.candidateWeight(w);
    if (yd == .f16) return error.CandidateFormat;
    const plan = exl3.planOf(w);
    if (exl3.variantIndex(w.halves, w.codebook, plan.wk) == null) return error.UnsupportedExl3Width;
    try de.candidates(w.k);
    if (de.promptd == null) {
        if (!kernels.available) return error.BuiltWithoutKernels;
        de.promptd = try Promptd.load(de.d, kernels.exl3_promptd);
    }
    return de.promptd.?.run(&de.candidate_k.?, s, de.lin.rot_in, x, m, y, rows, yd == .f32, plan.sk, plan.wk);
}

const Trace = struct {
    var names: [16][]const u8 = undefined;
    var lookups: usize = 0;
    var loads: usize = 0;
    var unloads: usize = 0;

    fn reset() void {
        lookups = 0;
        loads = 0;
        unloads = 0;
    }

    fn load(m: *abi.Module, _: ?*const anyopaque) callconv(.c) abi.Result {
        loads += 1;
        m.* = @ptrFromInt(0x1000);
        return 0;
    }

    fn function(f: *abi.Function, _: abi.Module, name: [*:0]const u8) callconv(.c) abi.Result {
        names[lookups] = std.mem.span(name);
        lookups += 1;
        f.* = @ptrFromInt(0x2000 + lookups);
        return 0;
    }

    fn unload(_: abi.Module) callconv(.c) abi.Result {
        unloads += 1;
        return 0;
    }

    fn alloc(p: *abi.DevicePtr, _: usize) callconv(.c) abi.Result {
        p.* = 256;
        return 0;
    }

    fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
        return 0;
    }

    fn memset(_: abi.DevicePtr, _: c_uint, _: usize) callconv(.c) abi.Result {
        return 0;
    }

    fn driverOf() driver.Driver {
        var d: driver.Driver = undefined;
        d.api.cuModuleLoadData = load;
        d.api.cuModuleGetFunction = function;
        d.api.cuModuleUnload = unload;
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemsetD32_v2 = memset;
        return d;
    }
};

test "exl3 promptd: the candidate resolver looks up main's ten entries and no tf_exl3_promptd_*" {
    const d = Trace.driverOf();
    Trace.reset();
    var k = try candidate.Kernels.resolve(&d, .{ .d = &d, .handle = @ptrFromInt(0x1000) }, 128);
    defer k.deinit();
    try std.testing.expectEqual(@as(usize, 10), Trace.lookups);
    for (Trace.names[0..Trace.lookups]) |name| try std.testing.expect(!std.mem.startsWith(u8, name, "tf_exl3_promptd_"));
    try std.testing.expectEqual(@as(usize, 0), Trace.loads);
}

test "exl3 promptd: its own image loads once and resolves the three codebooks' entries in order" {
    const d = Trace.driverOf();
    Trace.reset();
    const image: [8]u8 align(8) = @splat(1);
    var p = try Promptd.load(&d, &image);
    try std.testing.expectEqual(@as(usize, 1), Trace.loads);
    try std.testing.expectEqual(symbols.len, Trace.lookups);
    for (symbols, Trace.names[0..symbols.len]) |want, got| try std.testing.expectEqualStrings(want, got);
    p.unload();
    try std.testing.expectEqual(@as(usize, 1), Trace.unloads);
}
