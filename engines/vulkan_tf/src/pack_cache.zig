// Persistent 4 KiB-aligned .vktf pre-packed QK4 tile cache for zero-repack Vulkan loads.
pub const std = @import("std");
pub const builtin = @import("builtin");
pub const os = @import("os.zig");
pub const gpu = @import("gpu.zig");
pub const cfg_mod = @import("config.zig");
pub const kpack = @import("kernels_pack.zig");

pub const is_windows = builtin.os.tag == .windows;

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

pub const win = @import("pack_cache_io.zig").win;
pub const posix = @import("pack_cache_io.zig").posix;
pub fn align4K(n: usize) usize {
    return (n + page_size - 1) & ~(page_size - 1);
}

pub const fnvUpdate = @import("pack_cache_fingerprint.zig").fnvUpdate;
pub const fileSizeOpt = @import("pack_cache_io.zig").fileSizeOpt;
pub const currentPid = @import("pack_cache_io.zig").currentPid;
pub const atomicRename = @import("pack_cache_io.zig").atomicRename;
pub const removeFile = @import("pack_cache_io.zig").removeFile;
pub const StreamFile = @import("pack_cache_io.zig").StreamFile;
pub const ReadStreamFile = @import("pack_cache_io.zig").ReadStreamFile;
pub fn isDisabled() bool {
    if (os.getEnv("VULKAN_TF_NO_PACK")) |s| {
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    }
    if (os.getEnv("VULKAN_TF_NO_CACHE")) |s| {
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    }
    return false;
}

pub const computeFingerprint = @import("pack_cache_fingerprint.zig").computeFingerprint;
pub const computeGgufFingerprint = @import("pack_cache_fingerprint.zig").computeGgufFingerprint;
pub const cacheFilePath = @import("pack_cache_fingerprint.zig").cacheFilePath;
pub const packCachePath = @import("pack_cache_fingerprint.zig").packCachePath;
pub const cacheFileIn = @import("pack_cache_fingerprint.zig").fileIn;

pub fn validateHeader(hdr: FileHeader, total_size: u64, expected_fingerprint: ?u64) Error!usize {
    if (!std.mem.eql(u8, &hdr.magic, &cache_magic)) return error.InvalidHeader;
    if (hdr.version != cache_version) return error.InvalidHeader;
    if (hdr.tile_elems != kpack.QK4_TILE_ELEMS or hdr.tile_bytes != kpack.QK4_TILE_BYTES) return error.InvalidHeader;
    if (expected_fingerprint) |fp| {
        if (hdr.fingerprint != fp) return error.InvalidHeader;
    }
    if (hdr.data_offset % page_size != 0 or hdr.data_bytes % page_size != 0) return error.InvalidHeader;
    if (hdr.total_file_bytes > total_size) return error.InvalidHeader;
    if (hdr.data_offset > total_size or hdr.data_bytes > total_size - hdr.data_offset) return error.InvalidHeader;
    if (hdr.data_bytes > std.math.maxInt(usize)) return error.InvalidHeader;

    const entries_bytes = std.math.mul(usize, @as(usize, hdr.num_entries), @sizeOf(TensorEntry)) catch return error.InvalidHeader;
    const entries_end = std.math.add(usize, @sizeOf(FileHeader), entries_bytes) catch return error.InvalidHeader;
    if (entries_end > hdr.data_offset) return error.InvalidHeader;
    return entries_bytes;
}

pub fn validateEntries(hdr: FileHeader, entries: []align(1) const TensorEntry) Error!void {
    var prev_off: u64 = 0;
    for (entries) |*e| {
        if (e.data_off % page_size != 0) return error.InvalidEntry;
        if (e.data_off < prev_off) return error.InvalidEntry;
        if (e.data_off > hdr.data_bytes or e.byte_len > hdr.data_bytes - e.data_off) return error.InvalidEntry;
        if (e.nameSlice().len == 0) return error.InvalidEntry;
        prev_off = e.data_off;
    }
}

pub fn validateMapped(bytes: []const u8, expected_fingerprint: ?u64) Error!struct {
    hdr: FileHeader,
    entries: []align(1) const TensorEntry,
} {
    if (bytes.len < @sizeOf(FileHeader)) return error.InvalidHeader;
    const hdr = std.mem.bytesToValue(FileHeader, bytes[0..@sizeOf(FileHeader)]);
    const entries_bytes = try validateHeader(hdr, bytes.len, expected_fingerprint);
    const entries_off: usize = @sizeOf(FileHeader);
    const entries = std.mem.bytesAsSlice(TensorEntry, bytes[entries_off .. entries_off + entries_bytes]);
    try validateEntries(hdr, entries);
    return .{ .hdr = hdr, .entries = entries };
}

pub fn cachePlacementError(ctx: *gpu.Context, err: anyerror, needed: usize) anyerror {
    if (err == error.OutOfDeviceMemory) {
        if (ctx.last_memory_failure != null) {
            var failure = ctx.last_memory_failure.?;
            failure.operation = .cache;
            ctx.recordMemoryFailure(failure);
        } else ctx.noteMemoryFailure(.cache, ctx.requested_context, needed);
        return error.OutOfDeviceMemory;
    }
    std.debug.print("Warm pack cache placement failed ({s}, {d} bytes); repacking was not attempted.\n", .{ @errorName(err), needed });
    return err;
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

    pub const tryLoad = @import("pack_cache_read.zig").Methods.tryLoad;
    pub const tryLoadGguf = @import("pack_cache_read.zig").Methods.tryLoadGguf;
    pub const tryLoadPath = @import("pack_cache_read.zig").Methods.tryLoadPath;
    pub const tryLoadPathChecked = @import("pack_cache_read.zig").Methods.tryLoadPathChecked;
    pub const tryLoadPathStreaming = @import("pack_cache_read.zig").Methods.tryLoadPathStreaming;
    pub const shouldUseStreamingCache = @import("pack_cache_read.zig").shouldUseStreamingCache;
    pub fn get(self: *const PackCache, name: []const u8) ?CachedTensor {
        return self.entries.get(name);
    }

    pub fn count(self: *const PackCache) usize {
        return self.entries.count();
    }

    pub fn putEntry(self: *PackCache, name: []const u8, val: CachedTensor) !void {
        if (self.entries.getPtr(name)) |existing| {
            existing.* = val;
            return;
        }
        const key = try self.a.dupe(u8, name);
        self.entries.putNoClobber(self.a, key, val) catch |err| {
            self.a.free(key);
            return err;
        };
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

pub const PendingTensor = @import("pack_cache_write.zig").PendingTensor;
pub const Writer = @import("pack_cache_write.zig").Writer;
test {
    _ = @import("pack_cache_test.zig");
}
