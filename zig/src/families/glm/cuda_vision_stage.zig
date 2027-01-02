//! The GLM vision tower's weights off the device, staged a unit at a time into one device slot, in the pass's order.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const names_mod = @import("vision_names.zig");

/// A tensor kept off the device: its name after the tower's prefix, and its bytes in mapped host memory or in a file.
pub const Entry = struct { name: []const u8, at: u64 = 0, len: usize, file: ?struct { at: core.safetensors.Location, turn: ?[2]usize } = null };
/// A tensor mapped from its file; `turn`: the two axes of a conv kernel the tower reads the other way round.
const File = struct { bytes: []const u8, turn: ?[2]usize };
/// Device memory lent to a pass: the prompt's working buffers, which hold nothing from one prompt step to the next.
pub const Room = struct { ptr: u64, len: usize };
const Copy = struct { src: u64, dst: u64, len: usize, file: ?File };

/// `at`'s bytes mapped apart from the checkpoint, which closes after the load; deinit unmaps them.
fn view(at: core.safetensors.Location) ![]const u8 {
    if (comptime @import("builtin").os.tag == .windows) return error.NoMmap;
    const lo = std.mem.alignBackward(u64, at.offset, std.heap.pageSize());
    const skip: usize = @intCast(at.offset - lo);
    return (try std.posix.mmap(null, skip + at.len, .{ .READ = true }, .{ .TYPE = .SHARED }, at.file.handle, lo))[skip..];
}

fn unmap(bytes: []const u8) void {
    if (comptime @import("builtin").os.tag == .windows) return;
    const lo = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), std.heap.pageSize());
    std.posix.munmap(@as([*]align(std.heap.page_size_min) const u8, @ptrFromInt(lo))[0 .. @intFromPtr(bytes.ptr) + bytes.len - lo]);
}

/// A pass's units: the patch embedding, each block, the post-norm and downsample, the merger's projection, its MLP.
pub fn count(depth: usize) usize {
    return depth + 4;
}

/// The unit a tensor belongs to; a name no pass reads stays with the patch embedding.
pub fn unitOf(name: []const u8, depth: usize) usize {
    if (std.mem.startsWith(u8, name, "blocks.")) {
        const rest = name["blocks.".len..];
        const end = std.mem.indexOfScalar(u8, rest, '.') orelse return 0;
        const i = std.fmt.parseInt(usize, rest[0..end], 10) catch return 0;
        return if (i < depth) 1 + i else 0;
    }
    if (std.mem.startsWith(u8, name, "post_layernorm.") or std.mem.startsWith(u8, name, "downsample.")) return depth + 1;
    if (std.mem.startsWith(u8, name, "merger.proj.") or std.mem.startsWith(u8, name, "merger.post_projection_norm."))
        return depth + 2;
    if (std.mem.startsWith(u8, name, "merger.")) return depth + 3;
    return 0;
}

pub const Stage = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    slot: u64,
    own: ?cuda.DeviceBuffer, // the slot where no room was lent
    rest: ?Room, // the lent room past the slot
    units: [][]Copy,

    /// A slot for the largest unit, in `room` if it fits; each entry's address in `names` becomes its place in it.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, entries: []const Entry, names: *std.StringHashMap(u64), depth: usize, room: ?Room) !Stage {
        const n = count(depth);
        const sizes = try gpa.alloc(u64, n);
        defer gpa.free(sizes);
        const counts = try gpa.alloc(usize, n);
        defer gpa.free(counts);
        @memset(sizes, 0);
        @memset(counts, 0);
        for (entries) |e| {
            const u = unitOf(e.name, depth);
            sizes[u] += std.mem.alignForward(u64, e.len, 256);
            counts[u] += 1;
        }
        const most: usize = @intCast(std.mem.max(u64, sizes));
        const lent = if (room) |r| (if (most <= r.len) r else null) else null;
        const units = try gpa.alloc([]Copy, n);
        for (units) |*u| u.* = &.{};
        var s: Stage = .{ .gpa = gpa, .d = d, .slot = if (lent) |r| r.ptr else 0, .own = null, .rest = if (lent) |r| .{ .ptr = r.ptr + most, .len = r.len - most } else null, .units = units };
        errdefer s.deinit();
        if (lent == null) {
            s.own = try cuda.DeviceBuffer.alloc(d, most);
            s.slot = s.own.?.ptr;
        }
        for (s.units, counts) |*u, c| {
            u.* = try gpa.alloc(Copy, c);
            @memset(u.*, .{ .src = 0, .dst = 0, .len = 0, .file = null });
        }
        @memset(sizes, 0);
        @memset(counts, 0);
        for (entries) |e| {
            const u = unitOf(e.name, depth);
            const dst = s.slot + sizes[u];
            const file: ?File = if (e.file) |f| .{ .bytes = try view(f.at), .turn = f.turn } else null;
            s.units[u][counts[u]] = .{ .src = e.at, .dst = dst, .len = e.len, .file = file };
            try names.put(e.name, dst);
            sizes[u] += std.mem.alignForward(u64, e.len, 256);
            counts[u] += 1;
        }
        return s;
    }

    pub fn deinit(s: *Stage) void {
        for (s.units) |u| {
            for (u) |c| if (c.file) |f| unmap(f.bytes);
            s.gpa.free(u);
        }
        s.gpa.free(s.units);
        if (s.own) |*b| b.free();
    }

    /// Unit `u`'s copies, after the work on `stream` that read the slot before and ahead of its own.
    pub fn bring(s: *const Stage, stream: cuda.Stream, u: usize) !void {
        if (s.units[u].len == 0) return;
        if (s.units[u][0].file != null) {
            if (u == 0) s.ahead();
            try stream.synchronize(); // a file's bytes go to the slot at once, in no stream's order
        }
        for (s.units[u]) |c| if (c.file) |f| try s.read(c.dst, f) else try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(c.dst, c.src, c.len, stream.handle), "cuMemcpyDtoDAsync");
    }

    /// `bytes` of the lent room past the slot, or null where it has fewer.
    pub fn lend(s: *const Stage, bytes: usize) ?u64 {
        const r = s.rest orelse return null;
        return if (bytes <= r.len) r.ptr else null;
    }

    /// Every unit's pages asked of the disk as a pass begins, so the later ones come in while it works on the first.
    fn ahead(s: *const Stage) void {
        const page = std.heap.pageSize();
        for (s.units) |unit| for (unit) |c| if (c.file) |f| {
            const lo = std.mem.alignBackward(usize, @intFromPtr(f.bytes.ptr), page);
            core.safetensors.mapped_rows.willNeed(null, lo, std.mem.alignForward(usize, @intFromPtr(f.bytes.ptr) + f.bytes.len, page) - lo);
        };
    }

    fn read(s: *const Stage, dst: u64, f: File) !void {
        const ab = f.turn orelse return cuda.copy_source.synchronousCopy(s.d, dst, f.bytes, s.gpa);
        const turned = try s.gpa.alloc(u16, f.bytes.len / 2);
        defer s.gpa.free(turned);
        names_mod.transposeRows(turned, std.mem.bytesAsSlice(u16, @as([]align(1) const u8, f.bytes)), ab[0], ab[1]);
        try cuda.copy_source.synchronousCopy(s.d, dst, std.mem.sliceAsBytes(turned), s.gpa);
    }
};

test "vision units follow a pass: embedding, each block, post-norm and downsample, merger projection, merger MLP" {
    try std.testing.expectEqual(@as(usize, 0), unitOf("patch_embed.proj.weight", 24));
    try std.testing.expectEqual(@as(usize, 1), unitOf("blocks.0.attn.qkv.weight", 24));
    try std.testing.expectEqual(@as(usize, 24), unitOf("blocks.23.mlp.down_proj.bias", 24));
    try std.testing.expectEqual(@as(usize, 25), unitOf("downsample.weight", 24));
    try std.testing.expectEqual(@as(usize, 25), unitOf("post_layernorm.weight", 24));
    try std.testing.expectEqual(@as(usize, 26), unitOf("merger.proj.weight", 24));
    try std.testing.expectEqual(@as(usize, 26), unitOf("merger.post_projection_norm.bias", 24));
    try std.testing.expectEqual(@as(usize, 27), unitOf("merger.gate_proj.weight", 24));
    try std.testing.expectEqual(@as(usize, 0), unitOf("blocks.99.norm1.weight", 24));
    try std.testing.expectEqual(@as(usize, 28), count(24));
}

test "vision units from a checkpoint's file: each reaches the slot as the tower reads it, in lent memory where the slot fits" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    const Gpu = struct {
        var mem: [2][1024]u8 align(256) = @splat(@splat(0)); // lent, and its own
        var allocated: usize = 0;
        fn alloc(out: *u64, _: usize) callconv(.c) cuda.abi.Result {
            out.* = @intFromPtr(&mem[1]);
            allocated += 1;
            return 0;
        }
        fn free(_: u64) callconv(.c) cuda.abi.Result {
            allocated -= 1;
            return 0;
        }
        fn put(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
            @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
            return 0;
        }
        fn wait(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Gpu.alloc;
    d.api.cuMemFree_v2 = Gpu.free;
    d.api.cuMemcpyHtoD_v2 = Gpu.put;
    d.api.cuStreamSynchronize = Gpu.wait;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(t.io, "t", .{ .read = true });
    var bytes: [5000]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @truncate(i * 7 + i / 251);
    try file.writeStreamingAll(t.io, &bytes);
    const entries = [_]Entry{
        .{ .name = "blocks.0.norm1.weight", .len = 300, .file = .{ .at = .{ .file = file, .offset = 10, .len = 300 }, .turn = null } },
        .{ .name = "downsample.weight", .len = 24, .file = .{ .at = .{ .file = file, .offset = 4098, .len = 24 }, .turn = .{ 2, 3 } } },
    };
    for ([_]usize{ 511, 1024 }) |len| {
        var names = std.StringHashMap(u64).init(t.allocator);
        defer names.deinit();
        var s = try Stage.init(t.allocator, &d, &entries, &names, 24, .{ .ptr = @intFromPtr(&Gpu.mem[0]), .len = len });
        defer s.deinit();
        if (len == 1024) file.close(t.io); // the maps outlive the checkpoint
        const at = &Gpu.mem[@intFromBool(len < 512)];
        try t.expectEqual(@intFromPtr(at), names.get("blocks.0.norm1.weight").?);
        try t.expectEqual(@intFromPtr(at), names.get("downsample.weight").?);
        try t.expectEqual(@as(usize, if (len < 512) 1 else 0), Gpu.allocated);
        try t.expectEqual(@as(?u64, if (len < 512) null else @intFromPtr(at) + 512), s.lend(512));
        try t.expectEqual(@as(?u64, null), s.lend(513));
        const stream: cuda.Stream = .{ .d = &d, .handle = null };
        try s.bring(stream, 1);
        try t.expectEqualSlices(u8, bytes[10..310], at[0..300]);
        try s.bring(stream, 25);
        for (0..2) |row| for (0..2) |i| for (0..3) |j| // [2][3] as stored, [3][2] as read
            try t.expectEqualSlices(u8, bytes[4098 + 2 * (row * 6 + i * 3 + j) ..][0..2], at[2 * (row * 6 + j * 2 + i) ..][0..2]);
    }
    try t.expectEqual(@as(usize, 0), Gpu.allocated);
}
