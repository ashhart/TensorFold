//! Mock CUDA driver hooks for host-only Qwen4 UTQ dispatch tests.
const std = @import("std");
const family = @import("qwen4").family;
const C = @import("cuda");

const abi = C.abi;
pub var grouped: u32 = 0;
pub var prefill: u32 = 0;
pub var decode: u32 = 0;
pub var gs64: u32 = 0;
pub var rotated: u32 = 0;
pub var dense_dec1: u32 = 0;
pub var dense_dec1_gy: u32 = 0;
pub var dense_dec1_gz: u32 = 0;
pub var dense_dec1_bx: u32 = 0;
pub var fast_rot: u32 = 0;
pub var fast_rot_gy: u32 = 0;
pub var fast_rot_gz: u32 = 0;
pub var fast_swiglu: u32 = 0;
pub var fast_swiglu_gy: u32 = 0;
pub var fast_bf16_pair: u32 = 0;
pub var fast_bf16_pair_gy: u32 = 0;
pub var fast_moe: u32 = 0;
pub var fast_moe_gy: u32 = 0;
pub var mapped: bool = false;
pub var reductions: u32 = 0;
pub var ragged: u32 = 0;

pub fn resetFast() void {
    rotated = 0;
    fast_rot = 0;
    fast_rot_gy = 0;
    fast_rot_gz = 0;
    fast_swiglu = 0;
    fast_swiglu_gy = 0;
    fast_bf16_pair = 0;
    fast_bf16_pair_gy = 0;
    fast_moe = 0;
    fast_moe_gy = 0;
}

pub fn symbol(out: *abi.Function, _: abi.Module, key: [*:0]const u8) callconv(.c) abi.Result {
    const name = std.mem.span(key);
    if (std.mem.startsWith(u8, name, "utq_moe_gu_") or std.mem.startsWith(u8, name, "utq_moe_down_")) {
        out.* = @ptrFromInt(11);
        return 0;
    }
    if (std.mem.startsWith(u8, name, "utq_dense_rot1_") or std.mem.startsWith(u8, name, "utq_dense_rot2_")) {
        out.* = @ptrFromInt(12);
        return 0;
    }
    if (std.mem.eql(u8, name, "utq_dense_splitk_reduce_swiglu_bf16")) {
        out.* = @ptrFromInt(13);
        return 0;
    }
    if (std.mem.eql(u8, name, "utq_bf16_pair_m1") or std.mem.eql(u8, name, "utq_bf16_pair_m8")) {
        out.* = @ptrFromInt(14);
        return 0;
    }
    if (std.mem.eql(u8, name, "utq_prefill_mixed_bf16")) {
        out.* = @ptrFromInt(2);
        return 0;
    }
    const tags = [_][]const u8{ "utq_build_expert_tiles", "utq_pre_bf16_", "utq_dec_sk_", "utq_int8_gs64_", "utq_qwen4_mix", "utq_splitk_reduce" };
    for (tags, 1..) |tag, i| {
        if (std.mem.startsWith(u8, name, tag)) {
            out.* = @ptrFromInt(i);
            return 0;
        }
    }
    if (std.mem.startsWith(u8, name, "utq_dense_dec_") and std.mem.endsWith(u8, name, "_b1")) {
        out.* = @ptrFromInt(8);
        return 0;
    }
    out.* = @ptrFromInt(@as(usize, if (std.mem.eql(u8, name, "utq_prep_dense_bf16")) 7 else 15));
    return 0;
}

pub fn launch(f: abi.Function, _: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
    const tag = @intFromPtr(f);
    if (tag == 2 or tag == 3) {
        const i: usize = if (tag == 2) 10 else 11;
        const rates = @as(*const u64, @ptrCast(@alignCast(args.?[i].?))).*;
        const offsets = @as(*const u64, @ptrCast(@alignCast(args.?[i + 1].?))).*;
        if ((rates == 0) != (offsets == 0)) return 1;
        if (rates != 0) ragged += 1;
    }
    switch (tag) {
        1 => grouped += 1,
        2 => prefill += 1,
        3 => decode += 1,
        11 => {
            decode += 1;
            fast_moe += 1;
            fast_moe_gy = gy;
        },
        4 => gs64 += 1,
        5 => mapped = @as(*const u64, @ptrCast(@alignCast(args.?[6].?))).* != 0,
        6 => reductions += 1,
        7 => rotated += 1,
        8 => {
            dense_dec1 += 1;
            dense_dec1_gy = gy;
            dense_dec1_gz = gz;
            dense_dec1_bx = bx;
        },
        12 => {
            fast_rot += 1;
            fast_rot_gy = gy;
            fast_rot_gz = gz;
        },
        13 => {
            fast_swiglu += 1;
            fast_swiglu_gy = gy;
        },
        14 => {
            fast_bf16_pair += 1;
            fast_bf16_pair_gy = gy;
        },
        else => {},
    }
    return 0;
}

pub fn buffer(d: *C.Driver, ptr: u64, len: usize) C.DeviceBuffer {
    return .{ .d = d, .ptr = ptr, .len = len, .borrowed = true };
}

pub fn tensor(d: *C.Driver, rows: usize, cols: usize, kind: family.arena.Kind) family.arena.Arena(family.cuda_storage.Backend(C)).Tensor {
    const n = rows * cols * kind.bytes();
    return .{ .buffer = buffer(d, 0x80000000, n), .rows = rows, .width = cols, .kind = kind, .offset = 0, .allocation_bytes = n };
}

const Overlap = struct {
    var log: [64]u8 = undefined;
    var count: usize = 0;
    var fail_shared = false;
    var routed_rot: u64 = 0;
    var shared_part: u64 = 0;
    var shared_rotation: u64 = 0;

    fn note(code: u8) abi.Result {
        log[count] = code;
        count += 1;
        return 0;
    }

    fn record(e: abi.Event, st: abi.Stream) callconv(.c) abi.Result {
        return note(if (@intFromPtr(e) == 3 and @intFromPtr(st) == 1) 'F' else if (@intFromPtr(e) == 4 and @intFromPtr(st) == 2) 'S' else '?');
    }

    fn wait(st: abi.Stream, e: abi.Event, _: c_uint) callconv(.c) abi.Result {
        return note(if (@intFromPtr(e) == 3 and @intFromPtr(st) == 2) 'W' else if (@intFromPtr(e) == 4 and @intFromPtr(st) == 1) 'J' else '?');
    }

    fn sync(st: abi.Stream) callconv(.c) abi.Result {
        return note(if (@intFromPtr(st) == 2) 'D' else '?');
    }

    fn enqueue(f: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, st: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        const tag = @intFromPtr(f);
        if (@intFromPtr(st) == 2) {
            if (tag == 3) routed_rot = @as(*const u64, @ptrCast(@alignCast(args.?[2].?))).*;
            return note('r');
        }
        if (@intFromPtr(st) != 1) return note('?');
        if (tag == 5) return note('M');
        if (tag == 7) {
            shared_rotation = @as(*const u64, @ptrCast(@alignCast(args.?[2].?))).*;
            return abi.error_not_ready;
        }
        if (tag == 13) {
            shared_part = @as(*const u64, @ptrCast(@alignCast(args.?[0].?))).*;
            if (fail_shared) return abi.error_not_ready;
        }
        return note('s');
    }
};

pub fn checkOverlap(d: *C.Driver, c: *const family.Config, u: anytype) !void {
    const t = std.testing;
    const G = family.cuda_gpu.Gpu(C);
    const Model = family.model.Model(G.Storage);
    d.api.cuEventRecord = Overlap.record;
    d.api.cuStreamWaitEvent = Overlap.wait;
    d.api.cuStreamSynchronize = Overlap.sync;
    d.api.cuLaunchKernel = Overlap.enqueue;
    defer d.api.cuLaunchKernel = launch;
    var backend: G.Storage = .{ .driver = d, .stream = C.Stream.borrowed(d, @ptrFromInt(1)) };
    var scratch: family.arena.Arena(G.Storage) = .{ .backend = &backend, .buffer = buffer(d, 0xb0000000, 1 << 20), .capacity = 1 << 20 };
    var g: G = .{ .backend = &backend, .c = c, .rounding = .native, .utq = u.* };
    g.setUtqVerify(true);
    const w: Model.Matrix = .{
        .params = .{ .rows = 1, .n = 512, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .f16 },
        .weight = buffer(d, 0xc0000000, 1 << 20),
        .scales = buffer(d, 0xd0000000, 1 << 16),
        .biases = undefined,
        .utq_name = "lm_head",
    };
    var sr = w;
    sr.utq_name = null;
    sr.utq_int8_gs64 = true;
    sr.params.n = 1;
    var down = sr;
    down.params.n = 2048;
    down.params.k = 512;
    var layer: Model.Layer = undefined;
    layer.dense = .{ .gate = w, .up = w, .down = down };
    layer.shared_router = sr;
    const x = tensor(d, 16, c.hidden, .bf16);
    const scores = tensor(d, 16, c.experts, .bf16);
    Overlap.count = 0;
    try t.expect(try g.pairedExperts(&scratch, 0, &layer, x, scores) == null);
    try t.expectEqual(0, scratch.used + Overlap.count);
    g.utq.?.lane = .{ .stream = C.Stream.borrowed(d, @ptrFromInt(2)), .ready = .{ .d = d, .handle = @ptrFromInt(3) }, .done = .{ .d = d, .handle = @ptrFromInt(4) } };
    for ([_]bool{ false, true }) |fail| {
        Overlap.fail_shared = fail;
        Overlap.count = 0;
        try scratch.rewind(0);
        const result = g.pairedExperts(&scratch, 0, &layer, x, scores);
        if (fail) try t.expectError(error.NotReady, result) else try t.expect(try result != null);
        const events = Overlap.log[0..Overlap.count];
        try t.expect(std.mem.startsWith(u8, events, "FWr"));
        const signal = std.mem.indexOfScalar(u8, events, 'S') orelse return error.MissingSignal;
        try t.expect(std.mem.allEqual(u8, events[2..signal], 'r'));
        try t.expectEqualStrings(if (fail) "SsssD" else "SsssssJM", events[signal..]);
        try t.expectEqual(u.x_rot.ptr, Overlap.routed_rot);
        try t.expectEqual(u.shared_partial.ptr, Overlap.shared_part);
        try t.expect(u.shared_partial.ptr != u.partial.ptr and u.shared_rot.ptr != u.x_rot.ptr);
        try t.expectEqual(u.partial.ptr, g.utq.?.partial.ptr);
        try t.expectEqual(u.x_rot.ptr, g.utq.?.x_rot.ptr);
    }
    // Small prompt slices rotate separately. Stop at the first shared rotation.
    g.setUtqVerify(false);
    try scratch.rewind(0);
    Overlap.count = 0;
    try t.expectError(error.NotReady, g.pairedExperts(&scratch, 0, &layer, x, scores));
    try t.expectEqual(u.shared_rot.ptr, Overlap.shared_rotation);
    try t.expectEqual(u.x_rot.ptr, g.utq.?.x_rot.ptr);
    try t.expectEqual('D', Overlap.log[Overlap.count - 1]);
}
