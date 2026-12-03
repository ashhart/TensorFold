// Persistent 4 KiB-aligned .vktf pre-packed QK4 tile cache for zero-repack Vulkan loads.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const gpu = @import("gpu.zig");
const cfg_mod = @import("config.zig");
const kpack = @import("kernels_pack.zig");

const is_windows = builtin.os.tag == .windows;

pub const page_size: usize = 4096;
pub const cache_magic: [8]u8 = "VKTF0001".*;
pub const cache_version: u32 = 1;
pub const max_name_len: usize = 96;
pub const FORMAT_QK4_256: u32 = 0;

pub const Error = error{
    CacheDisabled,
    CacheWriteFailed,
    CacheRenameFailed,
    InvalidHeader,
    InvalidEntry,
    NameTooLong,
    OutOfMemory,
};

pub const FileHeader = extern struct {
    magic: [8]u8 = cache_magic,
    version: u32 = cache_version,
    flags: u32 = 0,
    fingerprint: u64 = 0,
    num_entries: u32 = 0,
    tile_elems: u32 = kpack.QK4_TILE_ELEMS,
    tile_bytes: u32 = kpack.QK4_TILE_BYTES,
    _pad0: u32 = 0,
    data_offset: u64 = 0,
    data_bytes: u64 = 0,
    total_file_bytes: u64 = 0,
};

pub const TensorEntry = extern struct {
    name: [max_name_len]u8 = @splat(0),
    data_off: u64 = 0,
    byte_len: u64 = 0,
    n: u32 = 0,
    k: u32 = 0,
    format: u32 = FORMAT_QK4_256,
    reserved: u32 = 0,

    pub fn nameSlice(self: *align(1) const TensorEntry) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }
};

comptime {
    if (@sizeOf(FileHeader) != 64) @compileError("FileHeader size mismatch");
    if (@sizeOf(TensorEntry) != 128) @compileError("TensorEntry size mismatch");
}

pub const CachedTensor = struct {
    ref: gpu.BufferRef,
    n: u32,
    k: u32,
    byte_len: usize,
    format: u32 = FORMAT_QK4_256,
};

const win = struct {
    const HANDLE = *anyopaque;
    const BOOL = i32;
    const DWORD = u32;
    const GENERIC_READ: DWORD = 0x80000000;
    const GENERIC_WRITE: DWORD = 0x40000000;
    const FILE_SHARE_READ: DWORD = 0x00000001;
    const CREATE_ALWAYS: DWORD = 2;
    const OPEN_EXISTING: DWORD = 3;
    const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    const FILE_FLAG_SEQUENTIAL_SCAN: DWORD = 0x08000000;
    const FILE_BEGIN: DWORD = 0;
    const MOVEFILE_REPLACE_EXISTING: DWORD = 0x00000001;
    const INVALID_HANDLE_VALUE: usize = std.math.maxInt(usize);

    extern "kernel32" fn CreateFileA(
        lpFileName: [*:0]const u8,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) HANDLE;
    extern "kernel32" fn ReadFile(
        hFile: HANDLE,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: DWORD,
        lpNumberOfBytesRead: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn SetFilePointerEx(
        hFile: HANDLE,
        liDistanceToMove: i64,
        lpNewFilePointer: ?*i64,
        dwMoveMethod: DWORD,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn WriteFile(
        hFile: HANDLE,
        lpBuffer: [*]const u8,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    extern "kernel32" fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *i64) callconv(.winapi) BOOL;
    extern "kernel32" fn MoveFileExA(lpExistingFileName: [*:0]const u8, lpNewFileName: [*:0]const u8, dwFlags: DWORD) callconv(.winapi) BOOL;
    extern "kernel32" fn DeleteFileA(lpFileName: [*:0]const u8) callconv(.winapi) BOOL;
    extern "kernel32" fn GetCurrentProcessId() callconv(.winapi) DWORD;
};

const posix = struct {
    const O_RDONLY: c_int = 0;
    const O_WRONLY: c_int = 1;
    const O_CREAT: c_int = if (builtin.os.tag == .macos) 0x0200 else 0o100;
    const O_TRUNC: c_int = if (builtin.os.tag == .macos) 0x0400 else 0o1000;
    const SEEK_SET: c_int = 0;
    const SEEK_END: c_int = 2;

    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
    extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
    extern "c" fn rename(old_path: [*:0]const u8, new_path: [*:0]const u8) c_int;
    extern "c" fn unlink(path: [*:0]const u8) c_int;
    extern "c" fn getpid() c_int;
};

pub fn align4K(n: usize) usize {
    return (n + page_size - 1) & ~(page_size - 1);
}

fn fnvUpdate(h: *u64, bytes: []const u8) void {
    var x = h.*;
    for (bytes) |byte| {
        x ^= @as(u64, byte);
        x *%= 0x100000001b3;
    }
    h.* = x;
}

fn fileSizeOpt(a: std.mem.Allocator, path: []const u8) ?u64 {
    const zpath = a.dupeSentinel(u8, path, 0) catch return null;
    defer a.free(zpath);
    if (comptime is_windows) {
        const f = win.CreateFileA(zpath.ptr, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
        if (@intFromPtr(f) == win.INVALID_HANDLE_VALUE) return null;
        defer _ = win.CloseHandle(f);
        var sz: i64 = 0;
        if (win.GetFileSizeEx(f, &sz) == 0 or sz < 0) return null;
        return @intCast(sz);
    } else {
        const fd = posix.open(zpath.ptr, posix.O_RDONLY);
        if (fd < 0) return null;
        defer _ = posix.close(fd);
        const sz = posix.lseek(fd, 0, posix.SEEK_END);
        if (sz < 0) return null;
        return @intCast(sz);
    }
}

fn currentPid() u32 {
    if (comptime is_windows) return win.GetCurrentProcessId();
    const pid = posix.getpid();
    return if (pid >= 0) @intCast(pid) else 0;
}

fn atomicRename(a: std.mem.Allocator, src: []const u8, dst: []const u8) !void {
    const zsrc = try a.dupeSentinel(u8, src, 0);
    defer a.free(zsrc);
    const zdst = try a.dupeSentinel(u8, dst, 0);
    defer a.free(zdst);
    if (comptime is_windows) {
        if (win.MoveFileExA(zsrc.ptr, zdst.ptr, win.MOVEFILE_REPLACE_EXISTING) == 0) {
            _ = win.DeleteFileA(zsrc.ptr);
            return error.CacheRenameFailed;
        }
    } else {
        if (posix.rename(zsrc.ptr, zdst.ptr) != 0) {
            _ = posix.unlink(zsrc.ptr);
            return error.CacheRenameFailed;
        }
    }
}

fn removeFile(a: std.mem.Allocator, path: []const u8) void {
    const zpath = a.dupeSentinel(u8, path, 0) catch return;
    defer a.free(zpath);
    if (comptime is_windows) {
        _ = win.DeleteFileA(zpath.ptr);
    } else {
        _ = posix.unlink(zpath.ptr);
    }
}

const StreamFile = struct {
    win_h: if (is_windows) win.HANDLE else void = if (is_windows) undefined else {},
    fd: if (is_windows) void else c_int = if (is_windows) {} else -1,

    fn create(a: std.mem.Allocator, path: []const u8) !StreamFile {
        const zpath = try a.dupeSentinel(u8, path, 0);
        defer a.free(zpath);
        if (comptime is_windows) {
            const h = win.CreateFileA(zpath.ptr, win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
            if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.CacheWriteFailed;
            return .{ .win_h = h };
        } else {
            const fd = posix.open(zpath.ptr, posix.O_WRONLY | posix.O_CREAT | posix.O_TRUNC, @as(c_uint, 0o644));
            if (fd < 0) return error.CacheWriteFailed;
            return .{ .fd = fd };
        }
    }

    fn writeAll(self: *StreamFile, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            if (comptime is_windows) {
                const chunk: u32 = @intCast(@min(bytes.len - off, 64 * 1024 * 1024));
                var written: u32 = 0;
                if (win.WriteFile(self.win_h, bytes.ptr + off, chunk, &written, null) == 0 or written == 0) {
                    return error.CacheWriteFailed;
                }
                off += written;
            } else {
                const chunk = @min(bytes.len - off, 64 * 1024 * 1024);
                const n = posix.write(self.fd, bytes.ptr + off, chunk);
                if (n <= 0) return error.CacheWriteFailed;
                off += @intCast(n);
            }
        }
    }

    fn close(self: *StreamFile) void {
        if (comptime is_windows) {
            _ = win.CloseHandle(self.win_h);
        } else {
            _ = posix.close(self.fd);
        }
    }
};

const ReadStreamFile = struct {
    win_h: if (is_windows) win.HANDLE else void = if (is_windows) undefined else {},
    fd: if (is_windows) void else c_int = if (is_windows) {} else -1,
    total_size: u64 = 0,

    fn open(a: std.mem.Allocator, path: []const u8) ?ReadStreamFile {
        const zpath = a.dupeSentinel(u8, path, 0) catch return null;
        defer a.free(zpath);
        if (comptime is_windows) {
            const h = win.CreateFileA(
                zpath.ptr,
                win.GENERIC_READ,
                win.FILE_SHARE_READ,
                null,
                win.OPEN_EXISTING,
                win.FILE_ATTRIBUTE_NORMAL | win.FILE_FLAG_SEQUENTIAL_SCAN,
                null,
            );
            if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return null;
            var sz: i64 = 0;
            if (win.GetFileSizeEx(h, &sz) == 0 or sz <= 0) {
                _ = win.CloseHandle(h);
                return null;
            }
            return .{ .win_h = h, .total_size = @intCast(sz) };
        } else {
            const fd = posix.open(zpath.ptr, posix.O_RDONLY);
            if (fd < 0) return null;
            const sz = posix.lseek(fd, 0, posix.SEEK_END);
            if (sz <= 0 or posix.lseek(fd, 0, posix.SEEK_SET) < 0) {
                _ = posix.close(fd);
                return null;
            }
            return .{ .fd = fd, .total_size = @intCast(sz) };
        }
    }

    fn seek(self: *ReadStreamFile, offset: u64) bool {
        if (comptime is_windows) {
            return win.SetFilePointerEx(self.win_h, @intCast(offset), null, win.FILE_BEGIN) != 0;
        } else {
            return posix.lseek(self.fd, @intCast(offset), posix.SEEK_SET) >= 0;
        }
    }

    fn readExact(self: *ReadStreamFile, dst: []u8) bool {
        var off: usize = 0;
        while (off < dst.len) {
            if (comptime is_windows) {
                const chunk: u32 = @intCast(@min(dst.len - off, 64 * 1024 * 1024));
                var got: u32 = 0;
                if (win.ReadFile(self.win_h, dst.ptr + off, chunk, &got, null) == 0 or got == 0) return false;
                off += got;
            } else {
                const chunk = @min(dst.len - off, 64 * 1024 * 1024);
                const n = posix.read(self.fd, dst.ptr + off, chunk);
                if (n <= 0) return false;
                off += @intCast(n);
            }
        }
        return true;
    }

    fn close(self: *ReadStreamFile) void {
        if (comptime is_windows) {
            _ = win.CloseHandle(self.win_h);
        } else {
            _ = posix.close(self.fd);
        }
    }
};

pub fn isDisabled() bool {
    if (os.getEnv("VULKAN_TF_NO_PACK")) |s| {
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    }
    if (os.getEnv("VULKAN_TF_NO_CACHE")) |s| {
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    }
    return false;
}

pub fn computeFingerprint(a: std.mem.Allocator, model_dir: []const u8, c: cfg_mod.ModelConfig) u64 {
    var h: u64 = 0xcbf29ce484222325;
    fnvUpdate(&h, &cache_magic);
    const ver = cache_version;
    const te = kpack.QK4_TILE_ELEMS;
    const tb = kpack.QK4_TILE_BYTES;
    fnvUpdate(&h, std.mem.asBytes(&ver));
    fnvUpdate(&h, std.mem.asBytes(&te));
    fnvUpdate(&h, std.mem.asBytes(&tb));
    fnvUpdate(&h, model_dir);
    fnvUpdate(&h, std.mem.asBytes(&c.num_layers));
    fnvUpdate(&h, std.mem.asBytes(&c.hidden_size));
    fnvUpdate(&h, std.mem.asBytes(&c.intermediate_size));
    fnvUpdate(&h, std.mem.asBytes(&c.vocab_size));
    fnvUpdate(&h, std.mem.asBytes(&c.bits));
    fnvUpdate(&h, std.mem.asBytes(&c.group_size));
    const arch_u32: u32 = @backingInt(c.arch);
    fnvUpdate(&h, std.mem.asBytes(&arch_u32));

    // Include config.json bytes and shard sizes for automatic cache invalidation.
    if (std.fs.path.join(a, &.{ model_dir, "config.json" })) |p| {
        defer a.free(p);
        if (os.mapFile(a, p)) |raw| {
            defer os.unmapFile(raw);
            fnvUpdate(&h, raw);
        } else |_| {}
    } else |_| {}

    const probes = [_][]const u8{
        "model.safetensors.index.json",
        "model.safetensors",
        "model-00001-of-00002.safetensors",
        "model-00001-of-00004.safetensors",
        "model-00001-of-00008.safetensors",
    };
    for (probes) |name| {
        if (std.fs.path.join(a, &.{ model_dir, name })) |p| {
            defer a.free(p);
            if (fileSizeOpt(a, p)) |sz| {
                fnvUpdate(&h, name);
                fnvUpdate(&h, std.mem.asBytes(&sz));
            }
        } else |_| {}
    }
    return h;
}

pub fn computeGgufFingerprint(gguf_path: []const u8, file_size: u64, c: cfg_mod.ModelConfig) u64 {
    var h: u64 = 0xcbf29ce484222325;
    fnvUpdate(&h, &cache_magic);
    const ver = cache_version;
    const te = kpack.QK4_TILE_ELEMS;
    const tb = kpack.QK4_TILE_BYTES;
    fnvUpdate(&h, std.mem.asBytes(&ver));
    fnvUpdate(&h, std.mem.asBytes(&te));
    fnvUpdate(&h, std.mem.asBytes(&tb));
    fnvUpdate(&h, "gguf_std_v1");
    fnvUpdate(&h, gguf_path);
    fnvUpdate(&h, std.mem.asBytes(&file_size));
    fnvUpdate(&h, std.mem.asBytes(&c.num_layers));
    fnvUpdate(&h, std.mem.asBytes(&c.hidden_size));
    fnvUpdate(&h, std.mem.asBytes(&c.intermediate_size));
    fnvUpdate(&h, std.mem.asBytes(&c.vocab_size));
    fnvUpdate(&h, std.mem.asBytes(&c.num_heads));
    fnvUpdate(&h, std.mem.asBytes(&c.num_kv_heads));
    fnvUpdate(&h, std.mem.asBytes(&c.head_dim));
    fnvUpdate(&h, std.mem.asBytes(&c.n_routed_experts));
    fnvUpdate(&h, std.mem.asBytes(&c.moe_intermediate_size));
    return h;
}

pub fn cacheFilePath(a: std.mem.Allocator, fingerprint: u64) ![]u8 {
    var base_owned: ?[]u8 = null;
    defer if (base_owned) |b| a.free(b);

    const pack_dir: []u8 = if (os.getEnv("VULKAN_TF_CACHE_DIR")) |ev|
        try std.fs.path.join(a, &.{ ev, "pack_cache" })
    else blk: {
        const cdir = try os.getCacheDir(a);
        base_owned = cdir;
        break :blk try std.fs.path.join(a, &.{ cdir, "pack_cache" });
    };
    defer a.free(pack_dir);
    os.ensureDir(a, pack_dir);

    var fname_buf: [32]u8 = undefined;
    const fname = std.fmt.bufPrint(&fname_buf, "{x:0>16}.vktf", .{fingerprint}) catch unreachable;
    return std.fs.path.join(a, &.{ pack_dir, fname });
}

pub fn validateMapped(bytes: []const u8, expected_fingerprint: ?u64) Error!struct {
    hdr: FileHeader,
    entries: []align(1) const TensorEntry,
} {
    if (bytes.len < @sizeOf(FileHeader)) return error.InvalidHeader;
    const hdr = std.mem.bytesToValue(FileHeader, bytes[0..@sizeOf(FileHeader)]);
    if (!std.mem.eql(u8, &hdr.magic, &cache_magic)) return error.InvalidHeader;
    if (hdr.version != cache_version) return error.InvalidHeader;
    if (hdr.tile_elems != kpack.QK4_TILE_ELEMS or hdr.tile_bytes != kpack.QK4_TILE_BYTES) return error.InvalidHeader;
    if (expected_fingerprint) |fp| {
        if (hdr.fingerprint != fp) return error.InvalidHeader;
    }
    if (hdr.data_offset % page_size != 0 or hdr.data_bytes % page_size != 0) return error.InvalidHeader;
    if (hdr.total_file_bytes > bytes.len) return error.InvalidHeader;
    if (hdr.data_offset > bytes.len or hdr.data_bytes > bytes.len - hdr.data_offset) return error.InvalidHeader;

    const entries_off: usize = @sizeOf(FileHeader);
    const entries_bytes: usize = @as(usize, hdr.num_entries) * @sizeOf(TensorEntry);
    if (entries_off + entries_bytes > hdr.data_offset) return error.InvalidHeader;

    const entries = std.mem.bytesAsSlice(TensorEntry, bytes[entries_off .. entries_off + entries_bytes]);
    for (entries) |*e| {
        if (e.data_off % page_size != 0) return error.InvalidEntry;
        if (e.data_off > hdr.data_bytes or e.byte_len > hdr.data_bytes - e.data_off) return error.InvalidEntry;
        if (e.nameSlice().len == 0) return error.InvalidEntry;
    }
    return .{ .hdr = hdr, .entries = entries };
}

pub const PackCache = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    fingerprint: u64,
    mmap_bytes: ?[]const u8 = null,
    buffers: std.ArrayList(gpu.Buffer) = .empty,
    entries: std.StringHashMapUnmanaged(CachedTensor) = .empty,
    total_bytes: usize = 0,
    zero_copy_bytes: usize = 0,

    pub fn tryLoad(a: std.mem.Allocator, ctx: *gpu.Context, model_dir: []const u8, c: cfg_mod.ModelConfig, force_zero_copy: bool) ?PackCache {
        if (isDisabled()) return null;
        const fp = computeFingerprint(a, model_dir, c);
        const path = cacheFilePath(a, fp) catch return null;
        defer a.free(path);
        return tryLoadPath(a, ctx, path, fp, force_zero_copy);
    }

    pub fn tryLoadGguf(a: std.mem.Allocator, ctx: *gpu.Context, gguf_path: []const u8, file_size: u64, c: cfg_mod.ModelConfig, force_zero_copy: bool) ?PackCache {
        if (isDisabled()) return null;
        const fp = computeGgufFingerprint(gguf_path, file_size, c);
        const path = cacheFilePath(a, fp) catch return null;
        defer a.free(path);
        return tryLoadPath(a, ctx, path, fp, force_zero_copy);
    }

    pub fn tryLoadPath(a: std.mem.Allocator, ctx: *gpu.Context, path: []const u8, expected_fingerprint: ?u64, force_zero_copy: bool) ?PackCache {
        if (!force_zero_copy and (is_windows or !ctx.caps.is_uma or !ctx.caps.has_ext_host_mem)) {
            return tryLoadPathStreaming(a, ctx, path, expected_fingerprint);
        }
        const mapped = os.mapFile(a, path) catch return null;
        const parsed = validateMapped(mapped, expected_fingerprint) catch {
            os.unmapFile(mapped);
            return null;
        };
        const hdr = parsed.hdr;
        const entries = parsed.entries;

        var cache = PackCache{
            .a = a,
            .ctx = ctx,
            .fingerprint = hdr.fingerprint,
            .mmap_bytes = mapped,
        };
        errdefer cache.deinit();

        if (entries.len == 0 or hdr.data_bytes == 0) {
            os.unmapFile(mapped);
            cache.mmap_bytes = null;
            return cache;
        }

        const data_off: usize = @intCast(hdr.data_offset);
        const data_bytes: usize = @intCast(hdr.data_bytes);
        const max_alloc: usize = if (ctx.caps.max_alloc_bytes > 0)
            @intCast(@min(ctx.caps.max_alloc_bytes, @as(u64, 1024 * 1024 * 1024)))
        else
            1024 * 1024 * 1024;
        const max_slab = @max(page_size, max_alloc & ~(page_size - 1));

        // Group entries into 4 KiB-aligned GPU slabs, preferring zero-copy host import on UMA.
        var used_zero_copy = false;
        var idx: usize = 0;
        while (idx < entries.len) {
            const slab_start: usize = @intCast(entries[idx].data_off);
            var slab_end: usize = align4K(slab_start + @as(usize, @intCast(entries[idx].byte_len)));
            var next_idx = idx + 1;
            while (next_idx < entries.len) : (next_idx += 1) {
                const e_end = align4K(@as(usize, @intCast(entries[next_idx].data_off)) + @as(usize, @intCast(entries[next_idx].byte_len)));
                if (e_end - slab_start > max_slab) break;
                slab_end = @max(slab_end, e_end);
            }
            const slab_len = @min(slab_end, data_bytes) - slab_start;
            const host_ptr = mapped.ptr + data_off + slab_start;

            var buf_opt: ?gpu.Buffer = null;
            if (ctx.caps.is_uma and ctx.caps.has_ext_host_mem) {
                buf_opt = if (force_zero_copy)
                    ctx.tryAllocBufferNoCopy(host_ptr, slab_len)
                else
                    ctx.tryAllocBufferNoCopyDeviceLocal(host_ptr, slab_len);
                if (buf_opt != null) {
                    used_zero_copy = true;
                    cache.zero_copy_bytes += slab_len;
                }
            }
            const buf = buf_opt orelse blk: {
                const db = ctx.allocDeviceBuffer(slab_len) catch {
                    cache.deinit();
                    return null;
                };
                ctx.upload(db, 0, host_ptr[0..slab_len]) catch {
                    ctx.freeBuffer(db);
                    cache.deinit();
                    return null;
                };
                break :blk db;
            };
            cache.buffers.append(a, buf) catch {
                ctx.freeBuffer(buf);
                cache.deinit();
                return null;
            };
            cache.total_bytes += buf.len;

            for (entries[idx..next_idx]) |*e| {
                const rel_off: usize = @as(usize, @intCast(e.data_off)) - slab_start;
                const key = a.dupe(u8, e.nameSlice()) catch {
                    cache.deinit();
                    return null;
                };
                cache.entries.put(a, key, .{
                    .ref = buf.view(rel_off),
                    .n = e.n,
                    .k = e.k,
                    .byte_len = @intCast(e.byte_len),
                    .format = e.format,
                }) catch {
                    a.free(key);
                    cache.deinit();
                    return null;
                };
            }
            idx = next_idx;
        }

        if (!used_zero_copy) {
            os.unmapFile(mapped);
            cache.mmap_bytes = null;
        }
        return cache;
    }

    fn tryLoadPathStreaming(a: std.mem.Allocator, ctx: *gpu.Context, path: []const u8, expected_fingerprint: ?u64) ?PackCache {
        var rf = ReadStreamFile.open(a, path) orelse return null;
        defer rf.close();

        if (rf.total_size < @sizeOf(FileHeader)) return null;
        var hdr_raw: [@sizeOf(FileHeader)]u8 = undefined;
        if (!rf.readExact(&hdr_raw)) return null;
        const hdr = std.mem.bytesToValue(FileHeader, &hdr_raw);
        if (!std.mem.eql(u8, &hdr.magic, &cache_magic)) return null;
        if (hdr.version != cache_version) return null;
        if (hdr.tile_elems != kpack.QK4_TILE_ELEMS or hdr.tile_bytes != kpack.QK4_TILE_BYTES) return null;
        if (expected_fingerprint) |fp| {
            if (hdr.fingerprint != fp) return null;
        }
        if (hdr.data_offset % page_size != 0 or hdr.data_bytes % page_size != 0) return null;
        if (hdr.total_file_bytes > rf.total_size) return null;
        if (hdr.data_offset > rf.total_size or hdr.data_bytes > rf.total_size - hdr.data_offset) return null;

        const entries_bytes: usize = @as(usize, hdr.num_entries) * @sizeOf(TensorEntry);
        if (@sizeOf(FileHeader) + entries_bytes > hdr.data_offset) return null;

        const entries_raw = a.alloc(u8, entries_bytes) catch return null;
        defer a.free(entries_raw);
        if (entries_bytes > 0 and !rf.readExact(entries_raw)) return null;

        const entries = std.mem.bytesAsSlice(TensorEntry, entries_raw);
        for (entries) |*e| {
            if (e.data_off % page_size != 0) return null;
            if (e.data_off > hdr.data_bytes or e.byte_len > hdr.data_bytes - e.data_off) return null;
            if (e.nameSlice().len == 0) return null;
        }

        var cache = PackCache{
            .a = a,
            .ctx = ctx,
            .fingerprint = hdr.fingerprint,
        };
        errdefer cache.deinit();

        if (entries.len == 0 or hdr.data_bytes == 0) return cache;

        const data_off: u64 = hdr.data_offset;
        const data_bytes: usize = @intCast(hdr.data_bytes);
        const max_alloc: usize = if (ctx.caps.max_alloc_bytes > 0)
            @intCast(@min(ctx.caps.max_alloc_bytes, @as(u64, 1024 * 1024 * 1024)))
        else
            1024 * 1024 * 1024;
        const max_slab = @max(page_size, max_alloc & ~(page_size - 1));

        // Stream 32 MiB sequential ReadFile chunks into HOST_CACHED staging then GPU-copy into DEVICE_LOCAL VRAM.
        const stage_bytes: usize = @min(data_bytes, 32 * 1024 * 1024);
        var staging: ?gpu.Buffer = null;
        defer if (staging) |sb| ctx.freeBuffer(sb);

        var idx: usize = 0;
        while (idx < entries.len) {
            const slab_start: usize = @intCast(entries[idx].data_off);
            var slab_end: usize = align4K(slab_start + @as(usize, @intCast(entries[idx].byte_len)));
            var next_idx = idx + 1;
            while (next_idx < entries.len) : (next_idx += 1) {
                const e_end = align4K(@as(usize, @intCast(entries[next_idx].data_off)) + @as(usize, @intCast(entries[next_idx].byte_len)));
                if (e_end - slab_start > max_slab) break;
                slab_end = @max(slab_end, e_end);
            }
            const slab_len = @min(slab_end, data_bytes) - slab_start;

            const db = ctx.allocDeviceBuffer(slab_len) catch {
                cache.deinit();
                return null;
            };
            if (!rf.seek(data_off + @as(u64, slab_start))) {
                ctx.freeBuffer(db);
                cache.deinit();
                return null;
            }
            if (db.ptr != null and db.host_cached) {
                if (!rf.readExact(db.ptr.?[0..slab_len])) {
                    ctx.freeBuffer(db);
                    cache.deinit();
                    return null;
                }
            } else {
                const sb = staging orelse blk: {
                    const allocated = ctx.allocHostBuffer(stage_bytes) catch {
                        ctx.freeBuffer(db);
                        cache.deinit();
                        return null;
                    };
                    if (allocated.ptr == null) {
                        ctx.freeBuffer(allocated);
                        ctx.freeBuffer(db);
                        cache.deinit();
                        return null;
                    }
                    staging = allocated;
                    break :blk allocated;
                };
                var off: usize = 0;
                while (off < slab_len) {
                    const chunk = @min(slab_len - off, sb.len);
                    if (!rf.readExact(sb.ptr.?[0..chunk])) {
                        ctx.freeBuffer(db);
                        cache.deinit();
                        return null;
                    }
                    ctx.copyFromHostStaging(db, off, sb, chunk) catch {
                        ctx.freeBuffer(db);
                        cache.deinit();
                        return null;
                    };
                    off += chunk;
                }
            }

            cache.buffers.append(a, db) catch {
                ctx.freeBuffer(db);
                cache.deinit();
                return null;
            };
            cache.total_bytes += db.len;

            for (entries[idx..next_idx]) |*e| {
                const rel_off: usize = @as(usize, @intCast(e.data_off)) - slab_start;
                const key = a.dupe(u8, e.nameSlice()) catch {
                    cache.deinit();
                    return null;
                };
                cache.entries.put(a, key, .{
                    .ref = db.view(rel_off),
                    .n = e.n,
                    .k = e.k,
                    .byte_len = @intCast(e.byte_len),
                    .format = e.format,
                }) catch {
                    a.free(key);
                    cache.deinit();
                    return null;
                };
            }
            idx = next_idx;
        }
        return cache;
    }

    pub fn get(self: *const PackCache, name: []const u8) ?CachedTensor {
        return self.entries.get(name);
    }

    pub fn count(self: *const PackCache) usize {
        return self.entries.count();
    }

    pub fn deinit(self: *PackCache) void {
        var it = self.entries.keyIterator();
        while (it.next()) |k| self.a.free(k.*);
        self.entries.deinit(self.a);
        for (self.buffers.items) |b| self.ctx.freeBuffer(b);
        self.buffers.deinit(self.a);
        if (self.mmap_bytes) |m| {
            os.unmapFile(m);
            self.mmap_bytes = null;
        }
    }
};

const PendingTensor = struct {
    name: []u8,
    n: u32,
    k: u32,
    format: u32,
    data: []u8,
};

pub const Writer = struct {
    a: std.mem.Allocator,
    items: std.ArrayList(PendingTensor) = .empty,

    pub fn init(a: std.mem.Allocator) Writer {
        return .{ .a = a };
    }

    pub fn deinit(self: *Writer) void {
        for (self.items.items) |it| {
            self.a.free(it.name);
            self.a.free(it.data);
        }
        self.items.deinit(self.a);
    }

    pub fn addBytes(self: *Writer, name: []const u8, n: u32, k: u32, format: u32, data: []const u8) !void {
        if (name.len == 0 or name.len >= max_name_len) return error.NameTooLong;
        const name_copy = try self.a.dupe(u8, name);
        errdefer self.a.free(name_copy);
        const data_copy = try self.a.dupe(u8, data);
        errdefer self.a.free(data_copy);
        try self.items.append(self.a, .{
            .name = name_copy,
            .n = n,
            .k = k,
            .format = format,
            .data = data_copy,
        });
    }

    pub fn addGpuBuffer(self: *Writer, ctx: *gpu.Context, name: []const u8, n: u32, k: u32, buf: gpu.Buffer, byte_off: usize, byte_len: usize) !void {
        if (name.len == 0 or name.len >= max_name_len) return error.NameTooLong;
        const name_copy = try self.a.dupe(u8, name);
        errdefer self.a.free(name_copy);
        const data_copy = try self.a.alloc(u8, byte_len);
        errdefer self.a.free(data_copy);
        try ctx.download(buf, byte_off, data_copy);
        try self.items.append(self.a, .{
            .name = name_copy,
            .n = n,
            .k = k,
            .format = FORMAT_QK4_256,
            .data = data_copy,
        });
    }

    pub fn save(self: *const Writer, model_dir: []const u8, c: cfg_mod.ModelConfig) !void {
        if (isDisabled()) return;
        const fp = computeFingerprint(self.a, model_dir, c);
        const dst_path = try cacheFilePath(self.a, fp);
        defer self.a.free(dst_path);
        try self.saveToPath(dst_path, fp);
    }

    pub fn saveGguf(self: *const Writer, gguf_path: []const u8, file_size: u64, c: cfg_mod.ModelConfig) !void {
        if (isDisabled()) return;
        const fp = computeGgufFingerprint(gguf_path, file_size, c);
        const dst_path = try cacheFilePath(self.a, fp);
        defer self.a.free(dst_path);
        try self.saveToPath(dst_path, fp);
    }

    pub fn saveToPath(self: *const Writer, dst_path: []const u8, fingerprint: u64) !void {
        if (std.fs.path.dirname(dst_path)) |parent| {
            os.ensureDir(self.a, parent);
        }
        const tmp_path = try std.fmt.allocPrint(self.a, "{s}.tmp.{d}", .{ dst_path, currentPid() });
        defer self.a.free(tmp_path);

        const n_entries = self.items.items.len;
        const raw_hdr_len = @sizeOf(FileHeader) + n_entries * @sizeOf(TensorEntry);
        const data_offset = align4K(raw_hdr_len);

        const hdr_buf = try self.a.alloc(u8, data_offset);
        defer self.a.free(hdr_buf);
        @memset(hdr_buf, 0);

        const entries_ptr: [*]TensorEntry = @ptrCast(@alignCast(hdr_buf.ptr + @sizeOf(FileHeader)));
        var cur_data_off: usize = 0;
        for (self.items.items, 0..) |it, i| {
            var e = TensorEntry{
                .data_off = @intCast(cur_data_off),
                .byte_len = @intCast(it.data.len),
                .n = it.n,
                .k = it.k,
                .format = it.format,
            };
            @memcpy(e.name[0..it.name.len], it.name);
            entries_ptr[i] = e;
            cur_data_off += align4K(it.data.len);
        }

        const hdr: *FileHeader = @ptrCast(@alignCast(hdr_buf.ptr));
        hdr.* = .{
            .fingerprint = fingerprint,
            .num_entries = @intCast(n_entries),
            .data_offset = @intCast(data_offset),
            .data_bytes = @intCast(cur_data_off),
            .total_file_bytes = @intCast(data_offset + cur_data_off),
        };

        var f = try StreamFile.create(self.a, tmp_path);
        errdefer {
            f.close();
            removeFile(self.a, tmp_path);
        }

        try f.writeAll(hdr_buf);
        const pad_zeros: [page_size]u8 = @splat(0);
        for (self.items.items) |it| {
            if (it.data.len > 0) try f.writeAll(it.data);
            const rem = align4K(it.data.len) - it.data.len;
            if (rem > 0) try f.writeAll(pad_zeros[0..rem]);
        }
        f.close();
        try atomicRename(self.a, tmp_path, dst_path);
    }
};

test "vktf pack cache write and validate round-trip" {
    const a = std.testing.allocator;
    const path = "/tmp/vktf_pack_cache_test.vktf";
    defer removeFile(a, path);

    var w = Writer.init(a);
    defer w.deinit();

    var tile0: [kpack.QK4_TILE_BYTES]u8 = undefined;
    for (&tile0, 0..) |*b, i| b.* = @truncate(i * 7 + 3);
    var tile1: [kpack.QK4_TILE_BYTES * 2]u8 = undefined;
    for (&tile1, 0..) |*b, i| b.* = @truncate(i * 13 + 5);

    try w.addBytes("layers.0.self_attn.q_proj", 1, 256, FORMAT_QK4_256, &tile0);
    try w.addBytes("layers.0.mlp.down_proj", 2, 256, FORMAT_QK4_256, &tile1);

    const fp: u64 = 0x123456789ABCDEF0;
    try w.saveToPath(path, fp);

    const mapped = try os.mapFile(a, path);
    defer os.unmapFile(mapped);

    const parsed = try validateMapped(mapped, fp);
    try std.testing.expectEqual(@as(u32, 2), parsed.hdr.num_entries);
    try std.testing.expectEqual(@as(u64, page_size), parsed.hdr.data_offset);
    try std.testing.expectEqual(@as(u64, page_size * 2), parsed.hdr.data_bytes);
    try std.testing.expectEqualStrings("layers.0.self_attn.q_proj", parsed.entries[0].nameSlice());
    try std.testing.expectEqualStrings("layers.0.mlp.down_proj", parsed.entries[1].nameSlice());

    const base: usize = @intCast(parsed.hdr.data_offset);
    const s0 = mapped[base + @as(usize, @intCast(parsed.entries[0].data_off)) ..][0..tile0.len];
    const s1 = mapped[base + @as(usize, @intCast(parsed.entries[1].data_off)) ..][0..tile1.len];
    try std.testing.expectEqualSlices(u8, &tile0, s0);
    try std.testing.expectEqualSlices(u8, &tile1, s1);
    try std.testing.expectError(error.InvalidHeader, validateMapped(mapped, fp ^ 1));
}

test "vktf pack cache validateMapped refuses offsets whose sums wrap u64" {
    const a = std.testing.allocator;
    const buf = try a.alloc(u8, 3 * page_size);
    defer a.free(buf);
    @memset(buf, 0);

    const good = FileHeader{
        .data_offset = page_size,
        .data_bytes = 2 * page_size,
        .total_file_bytes = 3 * page_size,
    };
    @memcpy(buf[0..@sizeOf(FileHeader)], std.mem.asBytes(&good));
    _ = try validateMapped(buf, null);

    const bad_headers = [_]FileHeader{
        // data_offset + data_bytes wraps u64 back inside the file
        .{ .data_offset = std.math.maxInt(u64) - page_size + 1, .data_bytes = 2 * page_size, .total_file_bytes = 3 * page_size },
        // data_bytes so large the checked sum wraps to a small value
        .{ .data_offset = page_size, .data_bytes = std.math.maxInt(u64) - page_size + 1, .total_file_bytes = 3 * page_size },
    };
    for (bad_headers) |h| {
        @memcpy(buf[0..@sizeOf(FileHeader)], std.mem.asBytes(&h));
        try std.testing.expectError(error.InvalidHeader, validateMapped(buf, null));
    }

    // a tensor entry whose data_off + byte_len wraps below data_bytes
    @memcpy(buf[0..@sizeOf(FileHeader)], std.mem.asBytes(&FileHeader{
        .num_entries = 1,
        .data_offset = page_size,
        .data_bytes = 2 * page_size,
        .total_file_bytes = 3 * page_size,
    }));
    var e = TensorEntry{ .data_off = std.math.maxInt(u64) - page_size + 1, .byte_len = page_size };
    @memcpy(e.name[0..4], "wk.0");
    @memcpy(buf[@sizeOf(FileHeader)..][0..@sizeOf(TensorEntry)], std.mem.asBytes(&e));
    try std.testing.expectError(error.InvalidEntry, validateMapped(buf, null));
}

test "computeGgufFingerprint determinism and field sensitivity" {
    const base_cfg = cfg_mod.ModelConfig{
        .hidden_size = 4096,
        .intermediate_size = 14336,
        .num_layers = 32,
        .vocab_size = 128256,
        .num_heads = 32,
        .num_kv_heads = 8,
        .head_dim = 128,
        .n_routed_experts = 0,
        .moe_intermediate_size = 0,
        .rms_eps = 1e-5,
        .rope_dims = 128,
        .rope_theta = 500_000.0,
    };

    const fp0 = computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, base_cfg);
    const fp0_repeat = computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, base_cfg);
    try std.testing.expect(fp0 != 0);
    try std.testing.expectEqual(fp0, fp0_repeat);

    const fp_path = computeGgufFingerprint("/models/llama3-8b-q8_0.gguf", 4_920_000_000, base_cfg);
    try std.testing.expect(fp0 != fp_path);

    const fp_size = computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_001, base_cfg);
    try std.testing.expect(fp0 != fp_size);

    var c_layers = base_cfg;
    c_layers.num_layers = 28;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_layers));

    var c_hidden = base_cfg;
    c_hidden.hidden_size = 2048;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_hidden));

    var c_inter = base_cfg;
    c_inter.intermediate_size = 11008;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_inter));

    var c_vocab = base_cfg;
    c_vocab.vocab_size = 151936;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_vocab));

    var c_heads = base_cfg;
    c_heads.num_heads = 16;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_heads));

    var c_kv = base_cfg;
    c_kv.num_kv_heads = 4;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_kv));

    var c_hd = base_cfg;
    c_hd.head_dim = 64;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_hd));

    var c_exp = base_cfg;
    c_exp.n_routed_experts = 8;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_exp));

    var c_moe_i = base_cfg;
    c_moe_i.moe_intermediate_size = 768;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_moe_i));

    _ = &PackCache.tryLoadGguf;
    _ = &Writer.saveGguf;
}
