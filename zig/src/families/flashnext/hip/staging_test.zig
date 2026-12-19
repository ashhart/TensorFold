//! The prompt staging's reservation: a chunk's stage holds the MTP head's uploads after it, or falls back below.
const std = @import("std");
const hip = @import("hip");
const forward = @import("forward.zig");

const t = std.testing;

/// A staging over test memory, the upper half's window as `Engine.promptMarked` opens it.
fn upper(bytes: []u8, head_rows: usize) forward.Host {
    return .{ .gpa = t.allocator, .d = undefined, .staging = .{ .r = undefined, .bytes = bytes }, .tables = undefined, .used = bytes.len / 2, .limit = bytes.len, .head_rows = head_rows };
}

test "Flash Next staging: every stage it accepts takes the MTP head's ids and positions after it, the witness refused" {
    const len = 64 << 20;
    const bytes = try t.allocator.alloc(u8, len);
    defer t.allocator.free(bytes);
    const rows = 1603; // 6412 bytes an upload
    const ids = try t.allocator.alloc(i32, rows);
    defer t.allocator.free(ids);
    @memset(ids, 7);
    var arena = hip.Arena.counting();
    const o: hip.ops.Ops = .{ .l = undefined, .bf16 = true, .stream = hip.counting, .arena = &arena };
    // a stage ending at each aligned offset of the top 20000 bytes: accepted, the head's two `put`s then land inside
    var refused: usize = 0;
    var end: usize = len - 20000;
    while (end <= len) : (end += 16) {
        var h = upper(bytes, rows);
        if (!h.stageFits(end)) {
            refused += 1;
            continue;
        }
        h.used = end;
        _ = try h.put(o, std.mem.sliceAsBytes(ids));
        _ = try h.put(o, std.mem.sliceAsBytes(ids));
    }
    try t.expect(refused > 0);
    // the review's witness: a stage 6416 bytes below the top, whose second head upload would end 6412 bytes past it
    const witness = len - 6416;
    try t.expectEqual(@as(usize, len + 6412), forward.headUploadsEnd(witness, rows));
    try t.expect(!upper(bytes, rows).stageFits(witness));
    try t.expect(upper(bytes, 0).stageFits(witness)); // with no head after it the same stage fits, as before
    // its fallback: the lower region from 0, synchronized, where stage and uploads fit
    var low = upper(bytes, rows);
    low.used = 0;
    try t.expect(low.stageFits(len / 2));
}

/// HIP calls that touch no device: the stream reports idle, and a sync or an upload fails when asked to.
const Fake = struct {
    threadlocal var fail_sync = false;
    threadlocal var fail_upload = false;
    threadlocal var syncs: usize = 0;
    threadlocal var uploads: usize = 0;

    fn query(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
        return 0;
    }
    fn sync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
        syncs += 1;
        return @intFromBool(fail_sync);
    }
    fn upload(_: hip.abi.DevicePtr, _: [*]const u8, _: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        uploads += 1;
        return @intFromBool(fail_upload);
    }
};

/// Engine state read before promptMarked's first launch: 16 n-gram heads over eight prompt rows.
fn promptOnce(bytes: []u8, sync_fails: bool, upload_fails: bool) !void {
    const Engine = @import("engine.zig").Engine;
    var runtime: hip.runtime.Runtime = undefined;
    runtime.api.hipStreamQuery = Fake.query;
    runtime.api.hipStreamSynchronize = Fake.sync;
    runtime.api.hipMemcpyHtoDAsync = Fake.upload;
    var ref: @import("../config.zig").PleRef = .{ .eos = 99, .multipliers = .{ 3, 5, 7 }, .sizes = @splat(11), .offsets = @splat(0) };
    for (&ref.offsets, 0..) |*x, i| x.* = @intCast(i * 11);
    var tabs: @import("tables.zig").Tables = undefined;
    tabs.rows.dims = 2;
    tabs.rows.bits = 4;
    tabs.rows.group = 2;
    tabs.rows.table_dtype = .bf16;
    tabs.fp8 = null;
    tabs.hasher = .{ .ref = ref, .per = 8 };
    const e = try t.allocator.create(Engine);
    defer t.allocator.destroy(e);
    e.stopped = false;
    e.tail = null;
    e.anchor = null;
    e.weights.model.anchor = null;
    e.weights.model.dims.streams = 2;
    e.weights.model.dims.vocab = 16;
    e.weights.model.dims.index_ratio = 4;
    e.weights.model.dims.ple_dim = 32;
    e.weights.model.ple.layer = 1;
    e.weights.model.mtp = null;
    e.weights.model.taps = .{};
    e.host = .{ .gpa = t.allocator, .d = &runtime, .staging = .{ .r = undefined, .bytes = bytes }, .tables = &tabs };
    e.stream = .{ .r = &runtime, .handle = null };
    e.arena = hip.Arena.counting();
    e.stage_from = 0;
    e.act = .bf16;
    var c: @import("cache.zig").Caches = undefined;
    c.len = 0;
    c.history = .{ 99, 99 };
    c.paged = null;
    c.host_kv = null;
    Fake.fail_sync = sync_fails;
    Fake.fail_upload = upload_fails;
    Fake.syncs = 0;
    Fake.uploads = 0;
    _ = try e.promptMarked(&c, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, &.{});
}

test "Flash Next staging: a deferred stage's n-gram ids are freed once when the sync before the forward fails" {
    const bytes = try t.allocator.alloc(u8, 1 << 16);
    defer t.allocator.free(bytes);
    // the testing allocator fails the test on a leak and on a second free
    try t.expectError(error.HipFailed, promptOnce(bytes, true, false));
    try t.expectEqual(@as(usize, 1), Fake.syncs);
    try t.expectEqual(@as(usize, 0), Fake.uploads); // the forward never started: the ids were this call's to free
}

test "Flash Next staging: a deferred stage's n-gram ids are freed once when the forward's first upload fails" {
    const bytes = try t.allocator.alloc(u8, 1 << 16);
    defer t.allocator.free(bytes);
    try t.expectError(error.HipFailed, promptOnce(bytes, false, true));
    try t.expectEqual(@as(usize, 1), Fake.syncs);
    try t.expectEqual(@as(usize, 1), Fake.uploads); // the forward took the stage and freed the ids itself
}
