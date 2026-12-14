//! Host tests for TF_GLM_DFLASH2_ONE_SYNC readback wait ordering and rank agreement.
const std = @import("std");
const glm = @import("glm");
const cuda = @import("cuda");
const t = std.testing;

const Readback = struct {
    syncs: usize,
    copies: usize,
    cand: [8]i32,
    gh: [4]f32,
    operations: [4]Operation,
    operation_count: usize,
};

const Operation = enum { candidate_wait, candidate_copy, hidden_wait, hidden_copy };

const Recording = struct {
    var bytes: [256]u8 = undefined;
    var syncs: usize = 0;
    var copies: usize = 0;
    var operations: [4]Operation = undefined;
    var operation_count: usize = 0;
    var ready_to_read: bool = false;
    fn append(op: Operation) bool {
        if (operation_count == operations.len) return false;
        operations[operation_count] = op;
        operation_count += 1;
        return true;
    }
    fn wait(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        if (!append(if (syncs == 0) .candidate_wait else .hidden_wait)) return 1;
        syncs += 1;
        ready_to_read = true;
        return cuda.abi.success;
    }
    fn get(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) cuda.abi.Result {
        if (!ready_to_read) return 1;
        if (!append(if (copies == 0) .candidate_copy else .hidden_copy)) return 1;
        const out: [*]u8 = @ptrCast(dst.?);
        const in: [*]const u8 = @ptrFromInt(src);
        @memcpy(out[0..n], in[0..n]);
        copies += 1;
        return cuda.abi.success;
    }
    fn errorText(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "DFlash2 read before producer wait";
        return cuda.abi.success;
    }
    fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return cuda.abi.success;
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0; // discrete: the actual wrapper takes its direct device-to-host branch
        return cuda.abi.success;
    }
};
fn recordReadback(one_sync: bool) !Readback {
    Recording.syncs = 0;
    Recording.copies = 0;
    Recording.operation_count = 0;
    Recording.ready_to_read = false;
    for (&Recording.bytes, 0..) |*b, i| b.* = @truncate(i);
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemcpyDtoH_v2 = Recording.get;
    d.api.cuGetErrorName = Recording.errorText;
    d.api.cuGetErrorString = Recording.errorText;
    d.api.cuStreamSynchronize = Recording.wait;
    d.api.cuCtxGetDevice = Recording.device;
    d.api.cuDeviceGetAttribute = Recording.attribute;
    d.func_name = null;
    cuda.download_stage.forget();
    defer cuda.download_stage.forget();
    var dr: glm.dflash.Drafter = undefined;
    const e = struct { d: *const cuda.Driver, stream: cuda.Stream, group: ?*cuda.tp_group.Group = null }{ .d = &d, .stream = .{ .d = &d, .handle = null } };
    var out: Readback = undefined;
    try glm.dflash_block.downloadResults(&dr, &e, std.mem.sliceAsBytes(&out.cand), @intFromPtr(&Recording.bytes), std.mem.sliceAsBytes(&out.gh), @intFromPtr(&Recording.bytes) + 64, one_sync);
    out.syncs = Recording.syncs;
    out.copies = Recording.copies;
    out.operations = Recording.operations;
    out.operation_count = Recording.operation_count;
    return out;
}

test "glm dflash: one rank-0 result readback sync preserves every host byte" {
    const before = try recordReadback(false);
    const after = try recordReadback(true);
    try t.expectEqualSlices(Operation, &.{ .candidate_wait, .candidate_copy, .hidden_wait, .hidden_copy }, before.operations[0..before.operation_count]);
    try t.expectEqualSlices(Operation, &.{ .candidate_wait, .candidate_copy, .hidden_copy }, after.operations[0..after.operation_count]);
    try t.expectEqual(@as(usize, 2), before.syncs);
    try t.expectEqual(@as(usize, 1), after.syncs);
    try t.expectEqual(@as(usize, 2), before.copies);
    try t.expectEqual(@as(usize, 2), after.copies);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&before.cand), std.mem.sliceAsBytes(&after.cand));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&before.gh), std.mem.sliceAsBytes(&after.gh));
    try t.expectEqualSlices(u8, Recording.bytes[0..32], std.mem.sliceAsBytes(&after.cand));
    try t.expectEqualSlices(u8, Recording.bytes[64..80], std.mem.sliceAsBytes(&after.gh));
}

test "glm dflash: one-sync is strict 0 or 1 and every rank agrees" {
    const Reader = struct {
        var value: ?[]const u8 = null;
        fn get(name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_GLM_DFLASH2_ONE_SYNC")) value else null;
        }
    };
    var problem: []const u8 = "";
    for ([_]?[]const u8{ null, "", "0" }) |value| {
        Reader.value = value;
        try t.expect(!(try glm.ranks.Settings.read(Reader.get, &problem)).dflash2_one_sync);
    }
    Reader.value = "1";
    const on = try glm.ranks.Settings.read(Reader.get, &problem);
    try t.expect(on.dflash2_one_sync);
    Reader.value = "2";
    try t.expectError(error.BadSetting, glm.ranks.Settings.read(Reader.get, &problem));
    try t.expectEqualStrings("TF_GLM_DFLASH2_ONE_SYNC: 0 or 1", problem);
    const different = [_]glm.ranks.Fingerprint{
        glm.ranks.Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)),
        glm.ranks.Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)),
    };
    try t.expectEqual(glm.ranks.Mismatch{ .field = .dflash2_one_sync, .rank = 1 }, glm.ranks.mismatch(&different).?);
    const same = [_]glm.ranks.Fingerprint{
        glm.ranks.Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)),
        glm.ranks.Fingerprint.of(2, 1, on, 8192, true, @splat(0), @splat(0), @splat(0)),
    };
    try t.expect(glm.ranks.mismatch(&same) == null);
}
