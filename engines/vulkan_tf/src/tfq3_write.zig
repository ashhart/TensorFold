const std = @import("std");
const builtin = @import("builtin");
const tfq3 = @import("tfq3.zig");

const is_windows = builtin.os.tag == .windows;
const page_size = tfq3.page_size;
const block_size = tfq3.block_size;
const magic_tfpn = tfq3.magic_tfpn;
const format_version_v4 = tfq3.format_version_v4;
const align16K = tfq3.align16K;
const TfpnHeader = tfq3.TfpnHeader;
const TfpnTensorMeta = tfq3.TfpnTensorMeta;

const win = struct {
    const HANDLE = *anyopaque;
    const BOOL = i32;
    const DWORD = u32;
    const GENERIC_WRITE: DWORD = 0x40000000;
    const CREATE_ALWAYS: DWORD = 2;
    const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    const INVALID_HANDLE_VALUE: usize = std.math.maxInt(usize);

    const WIN32_FIND_DATAA = extern struct {
        dwFileAttributes: DWORD,
        ftCreationTime: [2]DWORD,
        ftLastAccessTime: [2]DWORD,
        ftLastWriteTime: [2]DWORD,
        nFileSizeHigh: DWORD,
        nFileSizeLow: DWORD,
        dwReserved0: DWORD,
        dwReserved1: DWORD,
        cFileName: [260]u8,
        cAlternateFileName: [14]u8,
    };

    extern "kernel32" fn FindFirstFileA(lpFileName: [*:0]const u8, lpFindFileData: *WIN32_FIND_DATAA) callconv(.winapi) HANDLE;
    extern "kernel32" fn FindNextFileA(hFindFile: HANDLE, lpFindFileData: *WIN32_FIND_DATAA) callconv(.winapi) BOOL;
    extern "kernel32" fn FindClose(hFindFile: HANDLE) callconv(.winapi) BOOL;
    extern "kernel32" fn CreateFileA(
        lpFileName: [*:0]const u8,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) HANDLE;
    extern "kernel32" fn WriteFile(
        hFile: HANDLE,
        lpBuffer: [*]const u8,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
};

const posix = struct {
    const O_WRONLY: c_int = 1;
    const O_CREAT: c_int = if (builtin.os.tag == .macos) 0x0200 else 0o100;
    const O_TRUNC: c_int = if (builtin.os.tag == .macos) 0x0400 else 0o1000;

    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
    extern "c" fn close(fd: c_int) c_int;
};

const StreamWriter = struct {
    win_h: if (is_windows) win.HANDLE else void = if (is_windows) undefined else {},
    fd: if (is_windows) void else c_int = if (is_windows) {} else -1,

    fn create(a: std.mem.Allocator, path: []const u8) !StreamWriter {
        const zpath = try a.dupeSentinel(u8, path, 0);
        defer a.free(zpath);
        if (comptime is_windows) {
            const h = win.CreateFileA(zpath.ptr, win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
            if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.Tfq3WriteFailed;
            return .{ .win_h = h };
        } else {
            const fd = posix.open(zpath.ptr, posix.O_WRONLY | posix.O_CREAT | posix.O_TRUNC, @as(c_uint, 0o644));
            if (fd < 0) return error.Tfq3WriteFailed;
            return .{ .fd = fd };
        }
    }

    fn writeAll(self: *StreamWriter, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            if (comptime is_windows) {
                const chunk: u32 = @intCast(@min(bytes.len - off, 64 * 1024 * 1024));
                var written: u32 = 0;
                if (win.WriteFile(self.win_h, bytes.ptr + off, chunk, &written, null) == 0 or written == 0) {
                    return error.Tfq3WriteFailed;
                }
                off += written;
            } else {
                const chunk = @min(bytes.len - off, 64 * 1024 * 1024);
                const n = posix.write(self.fd, bytes.ptr + off, chunk);
                if (n <= 0) return error.Tfq3WriteFailed;
                off += @intCast(n);
            }
        }
    }

    fn writeZeros(self: *StreamWriter, count: usize) !void {
        if (count == 0) return;
        const zeros: [page_size]u8 = @splat(0);
        var rem = count;
        while (rem > 0) {
            const step = @min(rem, zeros.len);
            try self.writeAll(zeros[0..step]);
            rem -= step;
        }
    }

    fn close(self: *StreamWriter) void {
        if (comptime is_windows) {
            _ = win.CloseHandle(self.win_h);
        } else {
            _ = posix.close(self.fd);
        }
    }
};

pub fn listTffpwFiles(a: std.mem.Allocator, dir: []const u8) ![][]u8 {
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |n| a.free(n);
        out.deinit(a);
    }

    if (comptime is_windows) {
        const pattern = try std.fmt.allocPrint(a, "{s}\\*.tffpw", .{dir});
        defer a.free(pattern);
        const zpat = try a.dupeSentinel(u8, pattern, 0);
        defer a.free(zpat);

        var fd_data: win.WIN32_FIND_DATAA = std.mem.zeroes(win.WIN32_FIND_DATAA);
        const h = win.FindFirstFileA(zpat.ptr, &fd_data);
        if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return out.toOwnedSlice(a);
        defer _ = win.FindClose(h);

        while (true) {
            const name = std.mem.sliceTo(&fd_data.cFileName, 0);
            if (name.len > 0 and name[0] != '.' and std.mem.endsWith(u8, name, ".tffpw")) {
                try out.ensureUnusedCapacity(a, 1);
                out.appendAssumeCapacity(try a.dupe(u8, name));
            }
            if (win.FindNextFileA(h, &fd_data) == 0) break;
        }
    } else {
        const zdir = try a.dupeSentinel(u8, dir, 0);
        defer a.free(zdir);
        const dp = std.c.opendir(zdir.ptr) orelse return out.toOwnedSlice(a);
        defer _ = std.c.closedir(dp);

        while (std.c.readdir(dp)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (name.len > 0 and name[0] != '.' and std.mem.endsWith(u8, name, ".tffpw")) {
                try out.ensureUnusedCapacity(a, 1);
                out.appendAssumeCapacity(try a.dupe(u8, name));
            }
        }
    }

    std.mem.sort([]u8, out.items, {}, struct {
        fn lt(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);
    return out.toOwnedSlice(a);
}

pub fn hasTfq3Files(a: std.mem.Allocator, dir: []const u8) bool {
    const names = listTffpwFiles(a, dir) catch return false;
    defer {
        for (names) |n| a.free(n);
        a.free(names);
    }
    return names.len > 0;
}

// Write a 16 KiB-aligned TFPN v4 shard containing metadata, f16 scales, f16 biases, and packed u32 weights.
pub fn writeTfpnV4Shard(
    a: std.mem.Allocator,
    path: []const u8,
    metas: []const TfpnTensorMeta,
    scales: []const u16,
    biases: []const u16,
    weights: []const u32,
) !usize {
    if (scales.len != biases.len) return error.Tfq3BadBounds;

    const off_meta: usize = @sizeOf(TfpnHeader);
    const meta_bytes = metas.len * @sizeOf(TfpnTensorMeta);
    const off_scales: usize = align16K(off_meta + meta_bytes);
    const sc_bytes = scales.len * @sizeOf(u16);
    const sc_span = align16K(@max(sc_bytes, page_size));
    const off_biases: usize = off_scales + sc_span;
    const off_weights: usize = off_biases + sc_span;
    const wt_bytes = weights.len * @sizeOf(u32);
    const wt_span = align16K(@max(wt_bytes, page_size));
    const file_len = off_weights + wt_span;

    const hdr = TfpnHeader{
        .magic = magic_tfpn,
        .version = format_version_v4,
        .num_tensors = @intCast(metas.len),
        .block_size = block_size,
        .off_meta = @intCast(off_meta),
        .off_scales = @intCast(off_scales),
        .off_weights = @intCast(off_weights),
        .total_scale_halfs = @intCast(scales.len),
        .total_weight_words = @intCast(weights.len),
        .off_biases = @intCast(off_biases),
    };

    var sw = try StreamWriter.create(a, path);
    defer sw.close();

    try sw.writeAll(std.mem.asBytes(&hdr));
    if (meta_bytes > 0) try sw.writeAll(std.mem.sliceAsBytes(metas));
    try sw.writeZeros(off_scales - (off_meta + meta_bytes));

    if (sc_bytes > 0) try sw.writeAll(std.mem.sliceAsBytes(scales));
    try sw.writeZeros(off_biases - (off_scales + sc_bytes));

    if (sc_bytes > 0) try sw.writeAll(std.mem.sliceAsBytes(biases));
    try sw.writeZeros(off_weights - (off_biases + sc_bytes));

    if (wt_bytes > 0) try sw.writeAll(std.mem.sliceAsBytes(weights));
    try sw.writeZeros(file_len - (off_weights + wt_bytes));

    return file_len;
}

test "listTffpwFiles skips dotfile packs such as macOS AppleDouble ._ files" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "model_tfq3-00001.tffpw", "._model_tfq3-00001.tffpw", ".partial.tffpw" }) |name| {
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = name, .data = "x" });
    }
    const a = std.testing.allocator;
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    const names = try listTffpwFiles(a, dir);
    defer {
        for (names) |n| a.free(n);
        a.free(names);
    }
    try std.testing.expectEqual(@as(usize, 1), names.len);
    try std.testing.expectEqualStrings("model_tfq3-00001.tffpw", names[0]);

    // A directory holding only an AppleDouble twin is not a TFQ3 model, rather than a load-aborting bad magic.
    try tmp.dir.deleteFile(std.testing.io, "model_tfq3-00001.tffpw");
    try tmp.dir.deleteFile(std.testing.io, ".partial.tffpw");
    var apple_double: [4096]u8 = @splat(0);
    std.mem.writeInt(u32, apple_double[0..4], 0x00051607, .big);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "._model_tfq3-00001.tffpw", .data = &apple_double });
    try std.testing.expect(!hasTfq3Files(a, dir));
    try std.testing.expect((try tfq3.Store.open(a, undefined, dir, false)) == null);
}
