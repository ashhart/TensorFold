//! Shared MTP's actual row-draw launches and uploads recorded without executing a CUDA kernel.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm");
const t = std.testing;
const Params = ?[*]?*anyopaque;
const abi = cuda.abi;
const Record = struct {
    const Call = struct { function: usize, x: u32, y: u32, args: [7]u64 };
    var calls: [4]Call = undefined;
    var count: usize = 0;
    var uploads: [2]usize = undefined;
    var uploaded: usize = 0;
    var syncs: usize = 0;
    var downloads: usize = 0;
    var pinned: [4]?[]align(16) u8 = @splat(null);
    fn get(comptime T: type, params: Params, i: usize) T {
        return @as(*align(1) const T, @ptrCast(params.?[i].?)).*;
    }
    fn launch(f: abi.Function, x: c_uint, y: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, p: Params, _: Params) callconv(.c) abi.Result {
        const id = @intFromPtr(f);
        const n: usize = if (id == 2 or id == 3) 5 else 7;
        var c: Call = .{ .function = id, .x = x, .y = y, .args = @splat(0) };
        for (0..n) |i| c.args[i] = if (i == 1 or (id == 1 and i == 4)) get(u32, p, i) else get(u64, p, i);
        calls[count] = c;
        count += 1;
        return 0;
    }
    fn upload(dst: u64, src: ?*const anyopaque, n: usize, _: abi.Stream) callconv(.c) abi.Result {
        uploads[uploaded] = n;
        uploaded += 1;
        @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn hostAlloc(out: *?*anyopaque, n: usize, _: c_uint) callconv(.c) abi.Result {
        for (&pinned) |*slot| if (slot.* == null) {
            const bytes = t.allocator.alignedAlloc(u8, .@"16", n) catch return 1;
            slot.* = bytes;
            out.* = bytes.ptr;
            return 0;
        };
        return 1;
    }
    fn hostFree(ptr: ?*anyopaque) callconv(.c) abi.Result {
        for (&pinned) |*slot| if (slot.*) |bytes| {
            if (@intFromPtr(bytes.ptr) != @intFromPtr(ptr.?)) continue;
            t.allocator.free(bytes);
            slot.* = null;
            return 0;
        };
        return 1;
    }
    fn create(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
        out.* = @ptrFromInt(1);
        return 0;
    }
    fn eventRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
    fn event(_: abi.Event) callconv(.c) abi.Result {
        return 0;
    }
    fn sync(_: abi.Stream) callconv(.c) abi.Result {
        syncs += 1;
        return 0;
    }
    fn download(_: ?*anyopaque, _: u64, _: usize) callconv(.c) abi.Result {
        downloads += 1;
        return 0;
    }
    fn function(d: *const cuda.Driver, id: usize) cuda.Function {
        return .{ .d = d, .handle = @ptrFromInt(id) };
    }
};

test "GLM shared sampler: one position per row, exact rules, inherited dispatch and caller-owned barrier" {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Record.launch;
    d.api.cuMemcpyHtoDAsync_v2 = Record.upload;
    d.api.cuMemHostAlloc = Record.hostAlloc;
    d.api.cuMemFreeHost = Record.hostFree;
    d.api.cuEventCreate = Record.create;
    d.api.cuEventRecord = Record.eventRecord;
    d.api.cuEventQuery = Record.event;
    d.api.cuEventSynchronize = Record.event;
    d.api.cuEventDestroy_v2 = Record.event;
    d.api.cuStreamSynchronize = Record.sync;
    d.api.cuMemcpyDtoH_v2 = Record.download;
    const firsts = [_]u64{ 1031203, 17, 1 };
    const rules = [_]glm.sampler.Rule{
        glm.sampler.rule(.{ .seed = 7719, .temperature = 0.7, .top_k = 20 }),
        glm.sampler.rule(.{ .seed = 91, .temperature = 0.5, .top_k = 8 }),
        glm.sampler.rule(.{ .seed = 83, .temperature = 1, .top_k = 40 }),
    };
    for (0..3) |mode| {
        var actual_rules: [3]glm.sampler.Rule = undefined;
        var actual_meta: [3]i32 = @splat(-1);
        var s: glm.sampler.Sampler = undefined;
        s.rows = 3;
        s.vocab = 17000;
        s.full = .{ .d = &d, .ptr = 0x1000, .len = 3 * s.vocab * 2 };
        s.rule = .{ .d = &d, .ptr = @intFromPtr(&actual_rules), .len = @sizeOf(@TypeOf(actual_rules)) };
        s.meta = .{ .d = &d, .ptr = @intFromPtr(&actual_meta), .len = @sizeOf(@TypeOf(actual_meta)) };
        s.tok = .{ .d = &d, .ptr = 0x2000, .len = 12 };
        s.stage = .{ .d = &d, .ptr = 0x3000, .len = 3 * cuda.sample.Draws.row_scratch };
        const unused = Record.function(&d, 1);
        s.draws = .{ .draw_fn = unused, .draw_ids_fn = unused, .logprob_rows_fn = unused, .topk_slices_fn = unused, .topk_merge_fn = unused, .draw_rows_fn = if (mode == 2) null else Record.function(&d, 2), .slices = if (mode == 0) .{ Record.function(&d, 3), Record.function(&d, 4) } else null };
        Record.count = 0;
        Record.uploaded = 0;
        Record.syncs = 0;
        Record.downloads = 0;
        try s.launchMany(.{ .d = &d, .handle = null }, &rules, &firsts);
        try t.expectEqualSlices(glm.sampler.Rule, &rules, &actual_rules);
        try t.expectEqualSlices(i32, &.{ 1031202, 16, 0 }, &actual_meta);
        try t.expectEqualSlices(usize, &.{ @sizeOf(@TypeOf(rules)), 3 * @sizeOf(i32) }, Record.uploads[0..Record.uploaded]);
        try t.expectEqual(@as(usize, 0), Record.syncs);
        try t.expectEqual(@as(usize, 0), Record.downloads);
        try t.expectEqual(@as(usize, if (mode == 0) 2 else if (mode == 1) 1 else 3), Record.count);
        const first = Record.calls[0];
        try t.expectEqual(@as(usize, if (mode == 0) 3 else if (mode == 1) 2 else 1), first.function);
        try t.expectEqual(@as(u32, if (mode == 2) 1 else 3), first.x);
        try t.expectEqual(@as(u32, if (mode == 0) 3 else 1), first.y);
        if (mode == 2) for (Record.calls[0..Record.count], 0..) |call, i| {
            try t.expectEqual(s.rule.ptr + i * @sizeOf(glm.sampler.Rule), call.args[2]);
            try t.expectEqual(s.meta.ptr + i * @sizeOf(i32), call.args[3]);
            try t.expectEqual(s.tok.ptr + i * 4, call.args[5]);
            try t.expectEqual(@as(u64, 0), call.args[6]);
        };
        try s.launchMany(.{ .d = &d, .handle = null }, &.{}, &.{});
        try t.expectEqual(@as(usize, 2), Record.uploaded);
        try cuda.copy_source.synchronizeStream(&d, null);
        cuda.copy_source.dropSpares(&d, cuda.copy_source.current());
    }
}
