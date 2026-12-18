//! The DSpark draft's init at each failing allocation: every device buffer it made is freed, none left to a leak.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const model = @import("model.zig");
const weights = @import("weights.zig");
const dspark = @import("dspark.zig");
const t = std.testing;

/// A driver whose device memory is the testing allocator's: a buffer never freed is a leak it reports.
const Fake = struct {
    var held: [64][]u8 = undefined;
    var n: usize = 0;

    fn alloc(p: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
        if (n == held.len) return cuda.abi.error_not_ready;
        const b = t.allocator.alloc(u8, len) catch return cuda.abi.error_not_ready;
        held[n] = b;
        n += 1;
        p.* = @intFromPtr(b.ptr);
        return 0;
    }

    fn free(p: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        for (held[0..n], 0..) |b, i| {
            if (@intFromPtr(b.ptr) != p) continue;
            t.allocator.free(b);
            n -= 1;
            held[i] = held[n];
            return 0;
        }
        return cuda.abi.error_not_ready;
    }

    fn copy(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn context() callconv(.c) cuda.abi.Result {
        return 0;
    }
};

test "the DSpark draft's init frees its device buffers at any failed allocation, the fold scale's before its append" {
    try checkDraft(false);
    try checkDraft(true);
}

fn checkDraft(split: bool) !void {
    var problem: config.Problem = .{};
    const c = try config.parse(t.allocator, @import("config_edit.zig").release_json, &problem);
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Fake.alloc;
    d.api.cuMemFree_v2 = Fake.free;
    d.api.cuMemcpyHtoD_v2 = Fake.copy;
    d.api.cuStreamSynchronize = Fake.sync;
    d.api.cuCtxSynchronize = Fake.context;
    Fake.n = 0;
    const lin: cuda.qmmf.Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 256, .k = 256, .npad = 256 };
    const w: weights.Weights = .{ .gpa = t.allocator, .config = c, .head = lin, .draft = .{
        .layers = &.{},
        .proj = lin,
        .proj_norm = 0,
        .norm = 0,
        .fold_fnw = 0,
        .fold_base = 0,
        .fold_scale = 1,
        .w1 = 0,
        .w2 = lin,
        .confidence = 0,
    } };
    var k: model.Kernels = undefined;
    k.lane.clusters = false; // partBytes reads only this of the lane
    var m: model.Model = undefined;
    m.d = &d;
    m.w = &w;
    m.k = &k;
    m.rows = model.window_rows;
    m.split = split;
    m.hb = std.mem.zeroes(@TypeOf(m.hb));
    m.hb.qrn = 1;
    if (!split) m.hb.q = 2;
    var fail: usize = 0;
    while (true) : (fail += 1) {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail });
        var x = dspark.Draft.init(failing.allocator(), &m) catch |e| {
            if (e != error.OutOfMemory) return e;
            try t.expectEqual(@as(usize, 0), Fake.n); // index 0 is the fold scale's append
            continue;
        };
        try t.expectEqual(m.hb.qrn, x.hb.qrn);
        if (split) {
            try t.expect(x.hb.q != 0 and x.hb.y != 0 and x.hb.halves != 0);
            try t.expect(m.hb.q == 0 and m.hb.halves == 0);
        } else {
            try t.expectEqual(m.hb.q, x.hb.q);
        }
        x.deinit();
        try t.expectEqual(@as(usize, 0), Fake.n);
        try t.expect(fail > 0);
        break;
    }
}
