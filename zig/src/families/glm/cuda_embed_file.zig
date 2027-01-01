//! TF_GLM_EMBED_FILE: the token table stays in its checkpoint file, and the host sends the GPU each pass's rows from it.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const core = @import("core");
const safetensors = core.safetensors;
const glue = @import("cuda_glue.zig");

/// The embed kernel of `n` tokens: by `ids` from a loaded table, or the rows sent for them, from sent row `at` on.
pub fn embed(set: glue.Set, stream: cuda.Stream, w: anytype, ids: u64, at: usize, out: u64, n: usize, d: usize, copies: usize) !void {
    const t = if (w.table) |*x| x else return glue.embedB16(set, stream, ids, w.embed, out, n, d, copies);
    return glue.embedB16(set, stream, try t.order.?.at(at * 4), t.sent.?.ptr, out, n, d, copies);
}

/// Tensor `name`'s table left in `ck`'s file where host and GPU share one memory, or null to load it.
pub fn find(d: *const cuda.Driver, ck: *core.Checkpoint, name: []const u8, t: safetensors.Tensor) ?Table {
    if (t.dtype != .bf16 or ck.entropy != null or ck.coded != null) return null;
    const table = Table.open(d, ck.locate(name) catch return null, t.dim(1) * 2) catch return null;
    std.log.info("glm: the token table's {d} MiB stay in the checkpoint file (TF_GLM_EMBED_FILE=0 loads them)", .{table.rows.len >> 20});
    return table;
}

pub const Table = struct {
    map: []align(std.heap.page_size_min) const u8,
    rows: []const u8, // the table's bytes in it
    row: usize, // bytes a token's row takes
    sent: ?cuda.DeviceBuffer = null, // the rows of the pass at hand, in its order
    order: ?cuda.DeviceBuffer = null, // i32 0, 1, ..: what the embed kernel takes for ids there

    /// `at` mapped as a table of `row`-byte rows, on a GPU that shares the host's page tables.
    pub fn open(d: *const cuda.Driver, at: safetensors.Location, row: usize) !Table {
        if (comptime builtin.os.tag == .windows) return error.TableNotReadable; // no mmap
        var shared: c_int = 0;
        var dev: cuda.abi.Device = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        try d.check(d.api.cuDeviceGetAttribute(&shared, .pageable_memory_access_uses_host_page_tables, dev), "cuDeviceGetAttribute");
        if (shared == 0) return error.TableNotReadable;
        return view(at.file.handle, at.offset, at.len, row);
    }

    fn view(file: std.posix.fd_t, offset: u64, len: usize, row: usize) !Table {
        if (row == 0 or len == 0 or len % row != 0 or offset % 2 != 0) return error.UnexpectedTensor; // bf16 values
        const lo = std.mem.alignBackward(u64, offset, std.heap.pageSize());
        const skip: usize = @intCast(offset - lo);
        const all = try std.posix.mmap(null, skip + len, .{ .READ = true }, .{ .TYPE = .SHARED }, file, lo);
        return .{ .map = all, .rows = all[skip..], .row = row };
    }

    /// Room on the GPU for `most` rows at once.
    pub fn room(t: *Table, gpa: std.mem.Allocator, d: *const cuda.Driver, most: usize) !void {
        const ids = try gpa.alloc(i32, most);
        defer gpa.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(i);
        t.sent = try cuda.DeviceBuffer.alloc(d, most * t.row);
        t.order = try cuda.DeviceBuffer.alloc(d, most * 4);
        try t.order.?.upload(0, std.mem.sliceAsBytes(ids));
    }

    pub fn close(t: *Table) void {
        for ([_]*?cuda.DeviceBuffer{ &t.sent, &t.order }) |b| if (b.*) |*x| x.free();
        if (comptime builtin.os.tag != .windows) std.posix.munmap(t.map);
        t.* = undefined;
    }

    /// All of it read once: a token new to a chat would wait for an SSD gone idle. Files read later can push it out.
    pub fn warm(t: *const Table) void {
        touch(@intFromPtr(t.map.ptr), t.map.len);
    }

    /// The pages row `id` lies on.
    fn pages(t: *const Table, id: usize) struct { usize, usize } {
        const page = std.heap.pageSize();
        const at = @intFromPtr(t.rows.ptr) + id * t.row;
        const lo = std.mem.alignBackward(usize, at, page);
        return .{ lo, std.mem.alignForward(usize, at + t.row, page) - lo };
    }

    /// `ids`' rows, in their order, into `to`: asked for together first, for those the OS took back.
    fn gather(t: *const Table, ids: []const i32, to: []u8) void {
        if (comptime builtin.os.tag == .linux) for (ids) |id| {
            const lo, const len = t.pages(@intCast(id));
            _ = std.c.madvise(@ptrFromInt(lo), len, std.c.MADV.WILLNEED); // advice: refused, the copy below waits alone
        };
        for (ids, 0..) |id, i| @memcpy(to[i * t.row ..][0..t.row], t.rows[@as(usize, @intCast(id)) * t.row ..][0..t.row]);
    }

    /// Checked `ids`' rows to the GPU, from sent row `at` on. No kernel may read the map: its pages come and go.
    pub fn send(t: *const Table, d: *const cuda.Driver, ids: []const i32, at: usize, stream: cuda.Stream) !void {
        const to = t.sent orelse return error.TableNotReadable;
        var s = try cuda.copy_source.Stage.temporary(d, ids.len * t.row);
        defer s.deinit();
        t.gather(ids, s.buf.?.bytes[0..s.used]);
        try s.copyTo(to, at * t.row, stream);
        s.abandon();
    }

    /// A byte of each page from `lo` on, read by this core.
    fn touch(lo: usize, len: usize) void {
        var at = lo;
        while (at < lo + len) : (at += std.heap.pageSize()) _ = @as(*const volatile u8, @ptrFromInt(at)).*;
    }
};

test "GLM embedding: a table left in its file maps its own rows at any even offset, and other shapes are refused" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(t.io, "t", .{ .read = true });
    defer file.close(t.io);
    var bytes: [9002 + 3 * 6000]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @truncate(i * 7 + i / 251);
    try file.writeStreamingAll(t.io, &bytes);
    for ([_]usize{ 0, 2, 4096, 9002 }) |offset| {
        var x = try Table.view(file.handle, offset, 3 * 6000, 6000);
        defer x.close();
        x.warm();
        var got: [3 * 6000]u8 = undefined;
        x.gather(&.{ 2, 0, 2 }, &got);
        for ([_]usize{ 2, 0, 2 }, 0..) |id, i| try t.expectEqualSlices(u8, bytes[offset + id * 6000 ..][0..6000], got[i * 6000 ..][0..6000]);
        try t.expectEqualSlices(u8, bytes[offset..][0 .. 3 * 6000], x.rows);
        const first = @intFromPtr(x.rows.ptr);
        try t.expectEqual(@intFromPtr(x.map.ptr) + offset % std.heap.pageSize(), first);
        const lo, const len = x.pages(2);
        try t.expect(lo % std.heap.pageSize() == 0 and lo <= first + 12000 and lo + len >= first + 18000 and lo + len < first + 18000 + std.heap.pageSize());
    }
    try t.expectError(error.UnexpectedTensor, Table.view(file.handle, 3, 6000, 6000));
    try t.expectError(error.UnexpectedTensor, Table.view(file.handle, 0, 6001, 6000));
}

test "GLM embedding: a bf16 table stays in its file where the GPU reads the host's pages; every other one is loaded" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    const Gpu = struct {
        var shares: c_int = 1;
        fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = 0;
            return 0;
        }
        fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = shares;
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuCtxGetDevice = Gpu.device;
    d.api.cuDeviceGetAttribute = Gpu.attribute;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const head = std.fmt.comptimePrint("{s: <128}", .{
        \\{"b":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]},"f":{"dtype":"F32","shape":[2,4],"data_offsets":[16,48]}}
    });
    const data = std.mem.toBytes(std.mem.nativeToLittle(u64, head.len)) ++ head ++ "the bf16 table's.and thirty-two bytes of float32";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = data });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var ck = try core.Checkpoint.openModelPrefix(t.allocator, t.io, dir, null);
    var open = true;
    defer if (open) ck.close();
    const b = try ck.get("b");
    const f = try ck.get("f");
    var x = find(&d, &ck, "b", b).?;
    defer x.close();
    try t.expectEqual(8, x.row);
    try t.expect(find(&d, &ck, "f", f) == null); // not as the kernel reads it
    Gpu.shares = 0; // a discrete card
    defer Gpu.shares = 1;
    try t.expect(find(&d, &ck, "b", b) == null);
    ck.close();
    open = false;
    try t.expectEqualStrings("the bf16 table's", x.rows); // the map outlives the file's handle
}

test "GLM embedding: the host sends the rows of each upload of token ids, and no kernel reads the file's pages" {
    inline for (.{ "cuda_forward_stage.zig", "cuda_forward.zig", "cuda_mtp_shared.zig", "cuda_prompt_pair.zig", "dflash.zig" }) |name| {
        const src = @embedFile(name);
        const upload = std.mem.indexOf(u8, src, "std.mem.sliceAsBytes(ids").?;
        try std.testing.expect(std.mem.indexOf(u8, src[0..upload], "t.send(") != null);
    }
    inline for (.{ "cuda_forward.zig", "cuda_forward_pair.zig", "cuda_mtp_shared.zig", "dflash_block.zig" }) |name| {
        const src = @embedFile(name);
        try std.testing.expectEqual(1 + @as(usize, @intFromBool(std.mem.eql(u8, name, "cuda_forward.zig"))), std.mem.count(u8, src, "embed_file.embed("));
        try std.testing.expectEqual(0, std.mem.count(u8, src, "embedB16(") + std.mem.count(u8, src, "w.embed,"));
    }
}
