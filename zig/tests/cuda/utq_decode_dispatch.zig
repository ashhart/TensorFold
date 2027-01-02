//! Host-side driver double for Qwen4's CUDA dispatch paths.
const std = @import("std");
const t = std.testing;
const C = @import("cuda");
const abi = C.abi;
const utq = @import("core").utq;
const U = C.utq.Backend(utq);
const Params = ?[*]?*anyopaque;

const Recorder = struct {
    const Launch = struct { id: usize, x: u32, y: u32, z: u32, threads: u32 };
    const names = .{ "utq_mixed_lookup_64", "utq_mixed_grouped_64", "utq_batch_b2_w4", "utq_batch_b4_w4", "utq_batch_b4_w8", "utq_batch_b8_w8" };
    var capability: c_int = 120;
    var missing: u6 = 0;
    var queries: u32 = 0;
    var unavailable = false;
    var blocked = false;
    var calls: usize = 0;
    var first: Launch = undefined;

    fn device(dev: *c_int) callconv(.c) abi.Result {
        dev.* = 3;
        return abi.success;
    }

    fn attribute(value: *c_int, attr: abi.DeviceAttribute, dev: c_int) callconv(.c) abi.Result {
        if (dev != 3) return abi.error_not_ready;
        value.* = switch (attr) {
            .compute_capability_major => @divTrunc(capability, 10),
            .compute_capability_minor => @rem(capability, 10),
            else => return abi.error_not_ready,
        };
        return abi.success;
    }

    fn symbol(handle: *abi.Function, _: abi.Module, name: [*:0]const u8) callconv(.c) abi.Result {
        queries += 1;
        if (unavailable) return abi.error_not_ready;
        inline for (names, 0..) |expected, i| {
            if (std.mem.eql(u8, std.mem.span(name), expected)) {
                if (missing & (1 << i) != 0) return abi.error_not_found;
                handle.* = @ptrFromInt(i + 1);
                return abi.success;
            }
        }
        return abi.error_not_ready;
    }

    fn launch(
        f: abi.Function,
        x: u32,
        y: u32,
        z: u32,
        threads: u32,
        _: u32,
        _: u32,
        _: u32,
        _: abi.Stream,
        _: Params,
        _: Params,
    ) callconv(.c) abi.Result {
        if (calls == 0) first = .{ .id = @intFromPtr(f), .x = x, .y = y, .z = z, .threads = threads };
        calls += 1;
        return if (blocked) abi.error_not_ready else abi.success;
    }

    fn init(d: *C.Driver, k: *U.Kernels) void {
        queries = 0;
        calls = 0;
        blocked = false;
        unavailable = false;
        d.api.cuCtxGetDevice = device;
        d.api.cuDeviceGetAttribute = attribute;
        d.api.cuModuleGetFunction = symbol;
        d.api.cuLaunchKernel = launch;
        k.d = d;
        k.mod = .{ .d = d, .handle = @ptrFromInt(0x10) };
        k.mixed_lookup = null;
        k.mixed_grouped = null;
        k.fast.batch2 = null;
        k.fast.batch4 = null;
        k.fast.batch4_w8 = null;
        k.fast.batch8 = null;
    }
};

test "CUDA UTQ resolves optional symbols independently on SM120 and SM121" {
    var d: C.Driver = undefined;
    var k: U.Kernels = undefined;
    for ([_]c_int{ 80, 86, 89, 90, 110, 120, 121 }) |sm| {
        const supported = sm == 120 or sm == 121;
        try t.expectEqual(supported, C.utq.supportsDecodeAccelerators(@intCast(sm)));
        Recorder.capability = sm;
        for (0..64) |mask| {
            Recorder.init(&d, &k);
            Recorder.missing = @intCast(mask);
            try k.loadDecodeAccelerators();
            try t.expectEqual(@as(u32, if (supported) 6 else 0), Recorder.queries);
            for ([_]?C.Function{ k.mixed_lookup, k.mixed_grouped, k.fast.batch2, k.fast.batch4, k.fast.batch4_w8, k.fast.batch8 }, 0..) |f, i| {
                const present = supported and (mask & (@as(usize, 1) << @intCast(i))) == 0;
                try t.expectEqual(present, f != null);
                if (f) |value| try t.expectEqual(i + 1, @intFromPtr(value.handle));
            }
        }
    }
    for ([_]c_int{ 120, 121 }) |sm| {
        Recorder.init(&d, &k);
        Recorder.capability = sm;
        Recorder.unavailable = true;
        try t.expectError(error.NotReady, k.loadDecodeAccelerators());
    }
}

test "CUDA UTQ reuses dense weights with original grids on fallback and propagates launch errors" {
    var d: C.Driver = undefined;
    var k: U.Kernels = undefined;
    const stream: C.Stream = .{ .d = &d, .handle = null };
    const old: C.Function = .{ .d = &d, .handle = @ptrFromInt(7) };
    const w: U.DenseWeight = .{
        .words = 0x10,
        .scales = 0x20,
        .signs = 0x30,
        .lut_i8 = 0x10000,
        .n = 248320,
        .k = 2048,
        .eff_n = 248320,
        .eff_k = 2048,
        .bpw_x2 = 10,
        .codebook = .gauss1024_i8,
        .num_experts = 1,
        .signs_shared = true,
    };
    const pair_idx = U.pairIndex(w.codebook, w.bpw_x2).?;
    for ([_]c_int{ 120, 121 }) |sm| {
        Recorder.capability = sm;
        for ([_]u6{ 0, 48 }) |missing| {
            Recorder.init(&d, &k);
            Recorder.missing = missing;
            try k.loadDecodeAccelerators();
            k.fast.dense_rot2[pair_idx] = old;
            for ([_]u32{ 1, 2, 3, 4, 5, 7, 8, 15, 16 }) |rows| {
                Recorder.calls = 0;
                try k.fast.launchFusedDenseRotM1(old, stream, &.{w}, &.{0}, w.n, 1, 2, 3, rows);
                const reuse = missing == 0 and rows >= 2;
                const expected: Recorder.Launch = .{
                    .id = if (!reuse) 7 else if (rows <= 4) 5 else 6,
                    .x = if (reuse) 7760 else 3880,
                    .y = if (!reuse) rows else if (rows <= 4) 1 else (rows + 7) / 8,
                    .z = 1,
                    .threads = 256,
                };
                try t.expectEqual(expected, Recorder.first);
                try t.expectEqual(@as(usize, 1), Recorder.calls);
            }
            Recorder.calls = 0;
            Recorder.blocked = true;
            try t.expectError(error.NotReady, k.fast.launchFusedDenseRotM1(old, stream, &.{w}, &.{0}, w.n, 1, 2, 3, 8));
            try t.expectEqual(@as(usize, 1), Recorder.calls);
            try t.expectEqual(@as(u32, 6), Recorder.queries);
        }
    }
    // Verify 4-warp b2/b4 accelerators on SM121 and baseline-only dispatch on non-SM12x devices.
    Recorder.init(&d, &k);
    Recorder.capability = 121;
    Recorder.missing = 0;
    try k.loadDecodeAccelerators();
    k.fast.dense_rot1[pair_idx] = old;
    k.fast.dense_rot2[pair_idx] = old;
    var w4 = w;
    w4.n = 4096;
    w4.eff_n = 4096;
    Recorder.calls = 0;
    try k.fast.launchFusedDenseRotM1(old, stream, &.{w4}, &.{0}, w4.n, 1, 2, 3, 8);
    try t.expectEqual(Recorder.Launch{ .id = 4, .x = 128, .y = 2, .z = 2, .threads = 128 }, Recorder.first);
    try t.expectEqual(@as(usize, 2), Recorder.calls);
    var w2 = w;
    w2.n = 512;
    w2.eff_n = 512;
    Recorder.calls = 0;
    try k.fast.launchFusedDenseRotM1(old, stream, &.{w2}, &.{0}, w2.n, 1, 2, 3, 8);
    try t.expectEqual(Recorder.Launch{ .id = 3, .x = 16, .y = 4, .z = 8, .threads = 128 }, Recorder.first);
    try t.expectEqual(@as(usize, 2), Recorder.calls);
    for ([_]c_int{ 80, 90, 110 }) |sm| {
        Recorder.init(&d, &k);
        Recorder.capability = sm;
        Recorder.missing = 0;
        try k.loadDecodeAccelerators();
        k.fast.dense_rot2[pair_idx] = old;
        try k.fast.launchFusedDenseRotM1(old, stream, &.{w}, &.{0}, w.n, 1, 2, 3, 8);
        try t.expectEqual(Recorder.Launch{ .id = 7, .x = 3880, .y = 8, .z = 1, .threads = 256 }, Recorder.first);
        try t.expectEqual(@as(usize, 1), Recorder.calls);
        try t.expectEqual(@as(u32, 0), Recorder.queries);
    }
}

test "CUDA UTQ mixed experts launch once and decline absent symbols or incompatible geometry" {
    var d: C.Driver = undefined;
    var k: U.Kernels = undefined;
    const stream: C.Stream = .{ .d = &d, .handle = null };
    var w: U.MoeWeight = .{
        .words = 0x10,
        .scales = 0x20,
        .signs = 0x30,
        .lut_i8 = 0x10000,
        .n = 512,
        .k = 2048,
        .eff_n = 512,
        .eff_k = 2048,
        .bpw_x2 = 5,
        .codebook = .gauss128_i8,
        .num_experts = 256,
        .signs_shared = true,
        .e_rate_cb = 0x100,
        .e_word_off = 0x200,
        .pair_mask = 0x1c,
    };
    const bit = utq.plan.pairBit;
    const r3 = @as(u32, 1) << bit(.gauss128_i8, 3).?;
    const r4 = @as(u32, 1) << bit(.gauss128_i8, 4).?;
    const a = @as(u32, 1) << bit(.gauss128_i8, 5).?;
    const b = @as(u32, 1) << bit(.gauss128_i8, 6).?;
    const c = @as(u32, 1) << bit(.gauss128_i8, 7).?;
    const d8 = @as(u32, 1) << bit(.gauss1024_i8, 8).?;
    const d9 = @as(u32, 1) << bit(.gauss1024_i8, 9).?;
    const d10 = @as(u32, 1) << bit(.gauss1024_i8, 10).?;
    try t.expectEqual(r3 | r4 | a | b | c | d8 | d9 | d10, U.mixed_supported_mask);
    for ([_]c_int{ 120, 121 }) |sm| {
        w.pair_mask = 0x1c;
        Recorder.init(&d, &k);
        Recorder.capability = sm;
        Recorder.missing = 1;
        try k.loadDecodeAccelerators();
        try t.expect(!try k.tryMixedLookup(stream, w, 1, 2, 3, 128, 8));
        Recorder.missing = 0;
        try k.loadDecodeAccelerators();
        try t.expect(!try k.tryMixedLookup(stream, w, 1, 2, 3, 128, 4));
        w.pair_mask = 0x38;
        try t.expect(!try k.tryMixedLookup(stream, w, 1, 2, 3, 128, 8));
        try t.expectEqual(@as(usize, 0), Recorder.calls);
        for ([_]u32{ r3 | a | b, r4 | a | b, r4 | b | c, a | b, c | d8 | d10, a | b | c, a | c | d8, b | c | d8, b | d8 | d9, c | d8 | d9 }) |mask| {
            w.pair_mask = mask;
            Recorder.calls = 0;
            try t.expect(try k.tryMixedLookup(stream, w, 1, 2, 3, 128, 8));
            try t.expectEqual(Recorder.Launch{ .id = 1, .x = 8, .y = 128, .z = 8, .threads = 256 }, Recorder.first);
            try t.expectEqual(@as(usize, 1), Recorder.calls);
        }
        Recorder.blocked = true;
        try t.expectError(error.NotReady, k.tryMixedLookup(stream, w, 1, 2, 3, 128, 8));
        try t.expectEqual(@as(usize, 2), Recorder.calls);
    }
    w.pair_mask = a | b | c;
    Recorder.init(&d, &k);
    Recorder.capability = 110;
    Recorder.missing = 0;
    try k.loadDecodeAccelerators();
    try t.expect(!try k.tryMixedLookup(stream, w, 1, 2, 3, 128, 8));
    try t.expectEqual(@as(usize, 0), Recorder.calls);
    try t.expectEqual(@as(u32, 0), Recorder.queries);
}

test "CUDA UTQ prefill bounds strips by scratch, the cache budget and grid.y" {
    const tile = 32 * 2048 * 2;
    try t.expectEqual(0, U.denseStripRows(512, 2048, tile - 1));
    try t.expectEqual(32, U.denseStripRows(512, 2048, tile));
    try t.expectEqual(64, U.denseStripRows(512, 2048, 3 * tile - 1));
    try t.expectEqual(512, U.denseStripRows(512, 2048, 16 * tile));
    try t.expectEqual(8192, U.denseStripRows(248320, 2048, 256 << 20));
    try t.expectEqual(65535 * 32, U.denseStripRows(65536 * 32, 128, 1 << 30));
    try t.expectEqual(0, U.denseStripRows(513, 2048, 1 << 20));
    try t.expectEqual(0, U.denseStripRows(512, 0, 1 << 20));
    try t.expectEqual(0, U.denseStripRows(512, 192, 1 << 20));
}
