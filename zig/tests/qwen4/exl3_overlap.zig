//! CUDA dispatch and failure cleanup on a mock driver.
const Failure = enum { none, stream, persistent };
fn cleanupCase(mode: Failure) !void {
    const t = @import("std").testing;
    const family = @import("qwen4").family;
    const C = @import("cuda");
    const G = family.cuda_gpu.Gpu(C);
    const S = family.arena.Arena(G.Storage);
    const M = family.model.Model(G.Storage);
    const probe = struct {
        var step: usize = 0;
        var failure: Failure = .none;
        var contexts: usize = 0;
        var freed: usize = 0;
        fn record(_: C.abi.Event, st: C.abi.Stream) callconv(.c) C.abi.Result {
            @import("std").debug.assert(@intFromPtr(st) == 1 and step == 0);
            step += 1;
            return 0;
        }
        fn wait(st: C.abi.Stream, _: C.abi.Event, _: c_uint) callconv(.c) C.abi.Result {
            @import("std").debug.assert(@intFromPtr(st) == 2 and step == 1);
            step += 1;
            return 0;
        }
        fn launch(_: C.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, st: C.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) C.abi.Result {
            @import("std").debug.assert(@intFromPtr(st) == 2 and step == 2);
            step += 1;
            return C.abi.error_not_ready;
        }
        fn sync(st: C.abi.Stream) callconv(.c) C.abi.Result {
            if (@intFromPtr(st) == 1) return 0;
            @import("std").debug.assert(@intFromPtr(st) == 2 and step == 3);
            step += 1;
            return if (failure == .none) 0 else C.abi.error_not_ready;
        }
        fn contextSync() callconv(.c) C.abi.Result {
            contexts += 1;
            return if (failure == .persistent) C.abi.error_not_ready else 0;
        }
        fn bind(_: C.abi.Context) callconv(.c) C.abi.Result {
            return 0;
        }
        fn free(_: C.abi.DevicePtr) callconv(.c) C.abi.Result {
            freed += 1;
            return 0;
        }
    };
    var drv: C.Driver = .{ .lib = undefined, .api = undefined };
    drv.api.cuEventRecord = probe.record;
    drv.api.cuStreamWaitEvent = probe.wait;
    drv.api.cuLaunchKernel = probe.launch;
    drv.api.cuStreamSynchronize = probe.sync;
    drv.api.cuCtxSynchronize = probe.contextSync;
    drv.api.cuCtxSetCurrent = probe.bind;
    drv.api.cuMemFree_v2 = probe.free;
    probe.step = 0;
    probe.contexts = 0;
    probe.freed = 0;
    probe.failure = mode;
    const old_source = C.copy_source.current();
    const old_launch = C.launch.currentContext();
    defer {
        C.copy_source.setCurrent(old_source);
        C.launch.setCurrentContext(old_launch);
    }
    var context: C.Context = .{ .d = &drv, .device = 0, .handle = @ptrFromInt(0xd00) };
    var backend: G.Storage = .{ .driver = &drv, .context = &context, .stream = .{ .d = &drv, .handle = @ptrFromInt(1) } };
    const buffer: C.DeviceBuffer = .{ .d = &drv, .len = 1 << 20, .ptr = 0x1000 };
    var scratch: S = .{ .backend = &backend, .buffer = buffer, .capacity = buffer.len };
    var cfg: family.Config = undefined;
    cfg.intermediate = 512;
    cfg.experts = 256;
    cfg.top_k = 8;
    cfg.hidden = 2048;
    var g: G = .{ .c = &cfg, .backend = &backend, .rounding = .native };
    var l: M.Layer = undefined;
    var w: M.Matrix = .{ .weight = buffer, .biases = buffer, .scales = buffer, .params = undefined, .exl3_halves = 14 };
    w.params.n = 512;
    w.params.k = 2048;
    var down = w;
    down.params.n = 2048;
    down.params.k = 512;
    var sr = w;
    sr.params.n = 1;
    sr.exl3_halves = 0;
    l.dense = .{ .gate = w, .up = w, .down = down };
    l.shared_router = sr;
    const x = try scratch.take(2, 2048, .bf16);
    const scores = try scratch.take(2, 256, .bf16);
    const at = scratch.used;
    try t.expect((try g.pairedExperts(&scratch, 0, &l, x, scores)) == null);
    g.exl3 = @as(@typeInfo(@TypeOf(g.exl3)).optional.child, undefined);
    var layers: [1]C.exl3_experts.Layer = undefined;
    layers[0].dims = 2048;
    layers[0].experts = 256;
    g.exl3.?.layers = &layers;
    g.exl3.?.scratch.slots = 8;
    g.exl3.?.dense.implementation = .reference;
    g.exl3.?.items = null;
    g.exl3.?.route = .{ .d = &drv, .handle = @ptrFromInt(9) };
    g.exl3.?.lane = null;
    try t.expect((try g.pairedExperts(&scratch, 0, &l, x, scores)) == null);
    g.exl3.?.lane = .{ .stream = .{ .d = &drv, .handle = @ptrFromInt(2) }, .ready = .{ .d = &drv, .handle = @ptrFromInt(3) }, .done = .{ .d = &drv, .handle = @ptrFromInt(4) } };
    try t.expect((try g.pairedExperts(&scratch, 0, &l, x, scores)) == null);
    try t.expectEqual(at, scratch.used);
    l.dense.?.gate.exl3_halves = 12;
    l.dense.?.up.exl3_halves = 12;
    try t.expectError(error.NotReady, g.pairedExperts(&scratch, 0, &l, x, scores));
    try t.expectEqual(4, probe.step);
    if (mode == .stream) try t.expectEqual(@as(usize, 1), probe.contexts);
    if (mode == .persistent) {
        const retained = scratch.used;
        try t.expectError(error.Qwen4UnprovedCompletion, backend.drain());
        try t.expectError(error.Qwen4UnprovedCompletion, scratch.rewind(at));
        try t.expectError(error.Qwen4UnprovedCompletion, scratch.take(1, 1, .bf16));
        try t.expectError(error.Qwen4UnprovedCompletion, scratch.close());
        try t.expectError(error.Qwen4UnprovedCompletion, g.pairedExperts(&scratch, 0, &l, x, scores));
        try t.expectError(error.Qwen4UnprovedCompletion, g.close());
        try t.expectEqual(retained, scratch.used);
        try t.expectEqual(@as(usize, 0), probe.freed);
        try t.expectEqual(@as(usize, 1), probe.contexts);
        try t.expectEqual(4, probe.step);
    }
}
test "Qwen4 EXL3 production path: fallback, rollback, and side launch refusal" {
    try cleanupCase(.none);
}
test "Qwen4 EXL3 production path: failed stream completion uses checked owning-context fallback" {
    try cleanupCase(.stream);
}
test "Qwen4 EXL3 production path: persistent cleanup failure retains scratch and weights" {
    try cleanupCase(.persistent);
}

test "Qwen4 EXL3 compile actual load and close" {
    const std = @import("std");
    const family = @import("qwen4").family;
    const Gpu = family.cuda_gpu.Gpu(@import("cuda"));
    const Probe = struct {
        fn run(gpu: *Gpu, placed: *family.device_weights.Placed(Gpu.Storage), problem: *family.Problem) !void {
            try gpu.loadExl3(placed.a, placed.reader, &placed.matrices, 768, problem);
            try gpu.close();
        }
    };
    std.mem.doNotOptimizeAway(&Probe.run);
}
