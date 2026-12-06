//! A prompt's staged n-gram ids (`Staged.later`) on a HIP runtime over host memory: freed once whatever fails.
const std = @import("std");
const hip = @import("hip");
const forward = @import("forward.zig");
const model = @import("model.zig");
const ngram = @import("ngram.zig");

const abi = hip.abi;

/// HIP over host memory whose syncs or uploads fail; it counts the uploads tried.
const Fake = struct {
    threadlocal var fail_sync = false;
    threadlocal var uploads: usize = 0;

    fn sync(_: abi.Stream) callconv(.c) abi.Result {
        return @intFromBool(fail_sync);
    }
    fn upload(_: abi.DevicePtr, _: [*]const u8, _: usize, _: abi.Stream) callconv(.c) abi.Result {
        uploads += 1;
        return 1;
    }

    fn runtime() hip.Runtime {
        var r: hip.Runtime = undefined;
        r.api.hipStreamSynchronize = sync;
        r.api.hipMemcpyHtoDAsync = upload;
        return r;
    }
};

/// A prompt chunk of `rows` tokens through `forward.runPrompt`, staged during the last forward with ids left to `run`.
fn runPrompt(r: *const hip.Runtime, rows: usize) !usize {
    var staging: [256]u8 = undefined;
    const m: model.Model = undefined;
    var arena = hip.Arena.counting();
    var host: forward.Host = .{
        .gpa = std.testing.allocator,
        .d = r,
        .staging = .{ .r = r, .bytes = &staging },
        .used = 128,
        .tables = undefined,
    };
    const o: hip.ops.Ops = .{ .l = undefined, .bf16 = true, .stream = null, .arena = &arena };
    const tokens = [_]u32{ 7, 8, 9, 10 };
    const segs = [_]forward.Seg{.{ .c = undefined, .tokens = tokens[0..rows], .pos = 0 }};
    const ids = try std.testing.allocator.alloc([ngram.heads]u32, rows);
    const first: forward.Staged = .{ .from = 128, .len = 96, .words = 64, .later = ids };
    var from: usize = 0;
    _ = try forward.runPrompt(o, &m, &host, .{ .r = r, .handle = null }, &segs, first, &from);
    return from;
}

test "Flash Next prompt staging: a failed sync frees the ids staged for the n-gram layer, before any upload" {
    const r = Fake.runtime();
    Fake.fail_sync = true;
    defer Fake.fail_sync = false;
    Fake.uploads = 0;
    try std.testing.expectError(error.HipFailed, runPrompt(&r, 4));
    try std.testing.expectEqual(@as(usize, 0), Fake.uploads);
}

test "Flash Next prompt staging: a forward failing past the hand-off frees the staged ids once, in run" {
    const r = Fake.runtime();
    Fake.fail_sync = false;
    Fake.uploads = 0;
    try std.testing.expectError(error.HipFailed, runPrompt(&r, 3));
    try std.testing.expectEqual(@as(usize, 1), Fake.uploads);
}
