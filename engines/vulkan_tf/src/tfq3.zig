// Native TensorFold TFQ3 (.tffpw) reader, writer, profile selector, and Vulkan GPU loader.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const gpu = @import("gpu.zig");

const is_windows = builtin.os.tag == .windows;

pub const page_size: usize = 16384;
pub const block_size: u32 = 32;
pub const fwht_size: u32 = 128;
pub const magic_pwv3: u32 = 0x33565750;
pub const magic_tfpn: u32 = 0x4E504654;
pub const magic_tfpw: u32 = 0x57504654;
pub const format_version_v3: u32 = 3;
pub const format_version_v4: u32 = 4;
pub const flag_fwht128: u32 = 1 << 0;

pub const Error = error{
    Tfq3Truncated,
    Tfq3BadMagic,
    Tfq3BadVersion,
    Tfq3Unaligned,
    Tfq3BadBounds,
    Tfq3BadTensorMeta,
    Tfq3DuplicateTensor,
    Tfq3WriteFailed,
    UnsupportedProfile,
    OutOfMemory,
};

pub const Profile = enum {
    p3b,
    p3_5b,
    p4b,
    p5b,

    pub fn parse(s: []const u8) ?Profile {
        if (std.mem.eql(u8, s, "3b") or std.mem.eql(u8, s, "3")) return .p3b;
        if (std.mem.eql(u8, s, "3.5b") or std.mem.eql(u8, s, "3.5")) return .p3_5b;
        if (std.mem.eql(u8, s, "4b") or std.mem.eql(u8, s, "4")) return .p4b;
        if (std.mem.eql(u8, s, "5b") or std.mem.eql(u8, s, "5")) return .p5b;
        return null;
    }

    pub fn defaultBits(self: Profile) u32 {
        return switch (self) {
            .p3b => 3,
            .p3_5b => 3,
            .p4b => 4,
            .p5b => 5,
        };
    }

    pub fn bitsForModule(self: Profile, canon_name: []const u8, head_bits_override: u32) u32 {
        if (std.mem.eql(u8, canon_name, "lm_head")) {
            if (head_bits_override != 0) return head_bits_override;
            return @max(self.defaultBits(), 4);
        }
        return switch (self) {
            .p3b => 3,
            .p4b => 4,
            .p5b => 5,
            .p3_5b => blk: {
                const is_mlp = std.mem.indexOf(u8, canon_name, ".mlp.") != null or
                    std.mem.indexOf(u8, canon_name, ".feed_forward.") != null or
                    std.mem.endsWith(u8, canon_name, ".gate_proj") or
                    std.mem.endsWith(u8, canon_name, ".up_proj") or
                    std.mem.endsWith(u8, canon_name, ".down_proj");
                break :blk if (is_mlp) @as(u32, 3) else @as(u32, 4);
            },
        };
    }
};

pub const TfpnHeader = extern struct {
    magic: u32 = magic_tfpn,
    version: u32 = format_version_v4,
    num_tensors: u32 = 0,
    block_size: u32 = block_size,
    off_meta: u64 = 0,
    off_scales: u64 = 0,
    off_weights: u64 = 0,
    total_scale_halfs: u64 = 0,
    total_weight_words: u64 = 0,
    off_biases: u64 = 0,
};

pub const TfpnTensorMeta = extern struct {
    name: [80]u8 = @splat(0),
    R: u32 = 0,
    C: u32 = 0,
    b_bits: u32 = 3,
    sc_off: u32 = 0,
    word_off: u64 = 0,
    word_count: u64 = 0,
    snr_db: f32 = 0.0,
    flags: u32 = flag_fwht128,
    pad: [2]u32 = .{ 0, 0 },

    pub fn nameSlice(self: *align(1) const TfpnTensorMeta) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }
};

pub const TfpwHeader = extern struct {
    magic: u32 = magic_tfpw,
    version: u32 = format_version_v4,
    layer_idx: u32 = 0,
    num_experts: u32 = 0,
    num_tensors: u32 = 0,
    hidden_size: u32 = 0,
    moe_inter: u32 = 0,
    reserved0: u32 = 0,
    raw_fp8_bytes: u64 = 0,
    stream_words: u64 = 0,
    scale_halfs: u64 = 0,
    off_meta: u64 = 0,
    off_scales: u64 = 0,
    off_weights: u64 = 0,
    reserved1: [4]u64 = @splat(0),
    meta_tag: [32]u8 = @splat(0),
};

pub const TfpwExpertMeta = extern struct {
    b_bits: u32 = 3,
    heat_rank: u32 = 0,
    gate_word_off: u64 = 0,
    up_word_off: u64 = 0,
    down_word_off: u64 = 0,
    gate_sc_off: u32 = 0,
    up_sc_off: u32 = 0,
    down_sc_off: u32 = 0,
    gate_snr_db: f32 = 0.0,
    up_snr_db: f32 = 0.0,
    down_snr_db: f32 = 0.0,
    reserved: [2]u32 = .{ 0, 0 },
};

comptime {
    if (@sizeOf(TfpnHeader) != 64) @compileError("TfpnHeader size mismatch");
    if (@sizeOf(TfpnTensorMeta) != 128) @compileError("TfpnTensorMeta size mismatch");
    if (@sizeOf(TfpwHeader) != 144) @compileError("TfpwHeader size mismatch");
    if (@sizeOf(TfpwExpertMeta) != 64) @compileError("TfpwExpertMeta size mismatch");
}

pub const Tfq3Linear = struct {
    w_u32: gpu.BufferRef,
    scales_f16: gpu.BufferRef,
    biases_f16: gpu.BufferRef,
    n: u32,
    k: u32,
    bits: u8,
    fwht_rotated: bool = true,
};

pub fn align16K(n: usize) usize {
    return (n + page_size - 1) & ~(page_size - 1);
}

pub fn expectedScaleCount(n: usize, k: usize) usize {
    return n * (k / block_size);
}

pub fn expectedWordCount(n: usize, k: usize, bits: u32) usize {
    return n * (k / block_size) * bits;
}

pub fn canonicalModule(raw: []const u8) []const u8 {
    var s = raw;
    if (std.mem.endsWith(u8, s, ".weight")) s = s[0 .. s.len - ".weight".len];
    const prefixes = [_][]const u8{
        "language_model.model.",
        "model.language_model.",
        "language_model.",
        "model.",
        "backbone.",
    };
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, s, p)) return s[p.len..];
    }
    return s;
}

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
            if (std.mem.endsWith(u8, name, ".tffpw")) {
                try out.append(a, try a.dupe(u8, name));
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
            if (std.mem.endsWith(u8, name, ".tffpw")) {
                try out.append(a, try a.dupe(u8, name));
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

pub const ParsedShard = struct {
    hdr: TfpnHeader,
    metas: []align(1) const TfpnTensorMeta,
    scales: []align(1) const u16,
    biases: []align(1) const u16,
    weights: []align(1) const u32,
};

pub fn parseTfpnV4Bytes(bytes: []const u8) Error!ParsedShard {
    if (bytes.len < @sizeOf(TfpnHeader)) return error.Tfq3Truncated;
    const hdr = std.mem.bytesToValue(TfpnHeader, bytes[0..@sizeOf(TfpnHeader)]);
    if (hdr.magic != magic_tfpn) return error.Tfq3BadMagic;
    if (hdr.version != format_version_v4) return error.Tfq3BadVersion;
    if (hdr.block_size != block_size) return error.Tfq3BadVersion;
    if (hdr.off_scales % 4096 != 0 or hdr.off_biases % 4096 != 0 or hdr.off_weights % 4096 != 0) {
        return error.Tfq3Unaligned;
    }
    if (hdr.off_meta < @sizeOf(TfpnHeader)) return error.Tfq3BadBounds;

    const meta_off: usize = @intCast(hdr.off_meta);
    const meta_bytes = @as(usize, hdr.num_tensors) * @sizeOf(TfpnTensorMeta);
    const sc_off: usize = @intCast(hdr.off_scales);
    const bi_off: usize = @intCast(hdr.off_biases);
    const wt_off: usize = @intCast(hdr.off_weights);

    if (meta_off > sc_off or meta_bytes > sc_off - meta_off) return error.Tfq3BadBounds;
    if (sc_off > bi_off or hdr.total_scale_halfs > (bi_off - sc_off) / @sizeOf(u16)) return error.Tfq3BadBounds;
    if (bi_off > wt_off or hdr.total_scale_halfs > (wt_off - bi_off) / @sizeOf(u16)) return error.Tfq3BadBounds;
    if (wt_off > bytes.len or hdr.total_weight_words > (bytes.len - wt_off) / @sizeOf(u32)) return error.Tfq3BadBounds;

    const sc_bytes = @as(usize, @intCast(hdr.total_scale_halfs)) * @sizeOf(u16);
    const wt_bytes = @as(usize, @intCast(hdr.total_weight_words)) * @sizeOf(u32);

    const metas = std.mem.bytesAsSlice(TfpnTensorMeta, bytes[meta_off .. meta_off + meta_bytes]);
    for (metas) |*m| {
        if ((m.b_bits != 3 and m.b_bits != 4 and m.b_bits != 5) or
            m.R == 0 or m.C == 0 or (m.C % block_size) != 0)
        {
            return error.Tfq3BadTensorMeta;
        }
        const exp_sc: u64 = @intCast(expectedScaleCount(m.R, m.C));
        const exp_wd: u64 = @intCast(expectedWordCount(m.R, m.C, m.b_bits));
        if (m.word_count != exp_wd) return error.Tfq3BadTensorMeta;
        if (@as(u64, m.sc_off) + exp_sc > hdr.total_scale_halfs) return error.Tfq3BadBounds;
        if (m.word_off > hdr.total_weight_words or m.word_count > hdr.total_weight_words - m.word_off) return error.Tfq3BadBounds;
    }

    return .{
        .hdr = hdr,
        .metas = metas,
        .scales = std.mem.bytesAsSlice(u16, bytes[sc_off .. sc_off + sc_bytes]),
        .biases = std.mem.bytesAsSlice(u16, bytes[bi_off .. bi_off + sc_bytes]),
        .weights = std.mem.bytesAsSlice(u32, bytes[wt_off .. wt_off + wt_bytes]),
    };
}

const LoadedShard = struct {
    mapped: ?[]const u8 = null,
    scales_buf: gpu.Buffer,
    biases_buf: gpu.Buffer,
    weights_buf: gpu.Buffer,
    metas: []TfpnTensorMeta,
};

const IndexEntry = struct {
    shard_idx: usize,
    meta_idx: usize,
};

fn uploadOrImportRegion(ctx: *gpu.Context, host_ptr: [*]const u8, aligned_len: usize, force_zero_copy: bool, used_zc: *bool, zc_bytes: *usize) !gpu.Buffer {
    if (ctx.caps.is_uma and ctx.caps.has_ext_host_mem) {
        const zc_opt = if (force_zero_copy)
            ctx.tryAllocBufferNoCopy(host_ptr, aligned_len)
        else
            ctx.tryAllocBufferNoCopyDeviceLocal(host_ptr, aligned_len);
        if (zc_opt) |buf| {
            used_zc.* = true;
            zc_bytes.* += aligned_len;
            return buf;
        }
    }
    const db = try ctx.allocDeviceBuffer(aligned_len);
    errdefer ctx.freeBuffer(db);
    try ctx.upload(db, 0, host_ptr[0..aligned_len]);
    return db;
}

pub const Store = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    shards: std.ArrayList(LoadedShard) = .empty,
    index: std.StringHashMapUnmanaged(IndexEntry) = .empty,
    total_bytes: usize = 0,
    zero_copy_bytes: usize = 0,

    pub fn open(a: std.mem.Allocator, ctx: *gpu.Context, dir: []const u8, force_zero_copy: bool) !?Store {
        const names = try listTffpwFiles(a, dir);
        defer {
            for (names) |n| a.free(n);
            a.free(names);
        }
        if (names.len == 0) return null;

        var store = Store{ .a = a, .ctx = ctx };
        errdefer store.deinit();

        for (names) |fname| {
            const spath = try std.fs.path.join(a, &.{ dir, fname });
            defer a.free(spath);

            const mapped = try os.mapFile(a, spath);
            var keep_map = true;
            defer if (!keep_map) os.unmapFile(mapped);

            if (mapped.len < @sizeOf(TfpnHeader)) {
                keep_map = false;
                return error.Tfq3Truncated;
            }
            const magic = std.mem.readInt(u32, mapped[0..4], .little);
            if (magic == magic_tfpw) {
                keep_map = false;
                continue;
            }
            const parsed = try parseTfpnV4Bytes(mapped);
            const hdr = parsed.hdr;

            const metas_copy = try a.alloc(TfpnTensorMeta, parsed.metas.len);
            errdefer a.free(metas_copy);
            @memcpy(std.mem.sliceAsBytes(metas_copy), std.mem.sliceAsBytes(parsed.metas));

            const sc_off: usize = @intCast(hdr.off_scales);
            const bi_off: usize = @intCast(hdr.off_biases);
            const wt_off: usize = @intCast(hdr.off_weights);
            const sc_len = align16K(@max(@as(usize, @intCast(hdr.total_scale_halfs)) * 2, 4096));
            const wt_len = align16K(@max(@as(usize, @intCast(hdr.total_weight_words)) * 4, 4096));
            if (sc_off + sc_len > bi_off or bi_off + sc_len > wt_off or wt_off + wt_len > mapped.len) {
                keep_map = false;
                return error.Tfq3BadBounds;
            }

            var used_zc = false;
            const sc_buf = try uploadOrImportRegion(ctx, mapped.ptr + sc_off, sc_len, force_zero_copy, &used_zc, &store.zero_copy_bytes);
            errdefer ctx.freeBuffer(sc_buf);
            const bi_buf = try uploadOrImportRegion(ctx, mapped.ptr + bi_off, sc_len, force_zero_copy, &used_zc, &store.zero_copy_bytes);
            errdefer ctx.freeBuffer(bi_buf);
            const wt_buf = try uploadOrImportRegion(ctx, mapped.ptr + wt_off, wt_len, force_zero_copy, &used_zc, &store.zero_copy_bytes);
            errdefer ctx.freeBuffer(wt_buf);

            const si = store.shards.items.len;
            try store.shards.append(a, .{
                .mapped = if (used_zc) mapped else null,
                .scales_buf = sc_buf,
                .biases_buf = bi_buf,
                .weights_buf = wt_buf,
                .metas = metas_copy,
            });
            if (!used_zc) keep_map = false;
            store.total_bytes += sc_buf.len + bi_buf.len + wt_buf.len;

            for (store.shards.items[si].metas, 0..) |*m, mi| {
                const key = canonicalModule(m.nameSlice());
                const gop = try store.index.getOrPut(a, key);
                if (gop.found_existing) return error.Tfq3DuplicateTensor;
                gop.value_ptr.* = .{ .shard_idx = si, .meta_idx = mi };
            }
        }

        if (store.shards.items.len == 0) {
            store.deinit();
            return null;
        }
        return store;
    }

    pub fn find(self: *const Store, module: []const u8, n: usize, k: usize) ?Tfq3Linear {
        const lin = self.findAny(module) orelse return null;
        if (lin.n != n or lin.k != k) return null;
        return lin;
    }

    pub fn findAny(self: *const Store, module: []const u8) ?Tfq3Linear {
        const key = canonicalModule(module);
        const e = self.index.get(key) orelse return null;
        const sh = &self.shards.items[e.shard_idx];
        const m = &sh.metas[e.meta_idx];
        return .{
            .w_u32 = sh.weights_buf.view(@intCast(m.word_off * @sizeOf(u32))),
            .scales_f16 = sh.scales_buf.view(@as(usize, m.sc_off) * @sizeOf(u16)),
            .biases_f16 = sh.biases_buf.view(@as(usize, m.sc_off) * @sizeOf(u16)),
            .n = m.R,
            .k = m.C,
            .bits = @intCast(m.b_bits),
            .fwht_rotated = (m.flags & flag_fwht128) != 0,
        };
    }

    pub fn count(self: *const Store) usize {
        return self.index.count();
    }

    pub fn deinit(self: *Store) void {
        self.index.deinit(self.a);
        for (self.shards.items) |sh| {
            self.ctx.freeBuffer(sh.weights_buf);
            self.ctx.freeBuffer(sh.biases_buf);
            self.ctx.freeBuffer(sh.scales_buf);
            self.a.free(sh.metas);
            if (sh.mapped) |m| os.unmapFile(m);
        }
        self.shards.deinit(self.a);
    }
};

test "tfq3 tffpw v4 shard write, parse, and profile checks" {
    const a = std.testing.allocator;
    const path = "/tmp/vktf_tfq3_test.tffpw";
    defer if (comptime !is_windows) {
        _ = std.c.unlink(path);
    };

    try std.testing.expectEqual(Profile.p3_5b, Profile.parse("3.5b").?);
    try std.testing.expectEqual(@as(u32, 3), Profile.p3_5b.bitsForModule("layers.0.mlp.gate_proj", 0));
    try std.testing.expectEqual(@as(u32, 4), Profile.p3_5b.bitsForModule("layers.0.self_attn.q_proj", 0));
    try std.testing.expectEqual(@as(u32, 4), Profile.p3b.bitsForModule("lm_head", 0));
    try std.testing.expectEqualStrings("layers.0.mlp.up_proj", canonicalModule("language_model.model.layers.0.mlp.up_proj.weight"));

    const r: u32 = 4;
    const c: u32 = 128;
    const n_blocks = expectedScaleCount(r, c);
    const n_words = expectedWordCount(r, c, 3);

    var meta = TfpnTensorMeta{
        .R = r,
        .C = c,
        .b_bits = 3,
        .sc_off = 0,
        .word_off = 0,
        .word_count = n_words,
        .snr_db = 18.5,
        .flags = flag_fwht128,
    };
    const mname = "layers.0.mlp.gate_proj";
    @memcpy(meta.name[0..mname.len], mname);

    const scales = try a.alloc(u16, n_blocks);
    defer a.free(scales);
    const biases = try a.alloc(u16, n_blocks);
    defer a.free(biases);
    const weights = try a.alloc(u32, n_words);
    defer a.free(weights);
    for (scales, 0..) |*s, i| s.* = @truncate(0x3800 + i);
    for (biases, 0..) |*b, i| b.* = @truncate(0xB800 + i);
    for (weights, 0..) |*w, i| w.* = @truncate(0x12345678 ^ (i *% 2654435761));

    const written = try writeTfpnV4Shard(a, path, &.{meta}, scales, biases, weights);
    try std.testing.expectEqual(@as(usize, 0), written % page_size);

    const mapped = try os.mapFile(a, path);
    defer os.unmapFile(mapped);
    try std.testing.expectEqual(written, mapped.len);

    const parsed = try parseTfpnV4Bytes(mapped);
    try std.testing.expectEqual(@as(u32, 1), parsed.hdr.num_tensors);
    try std.testing.expectEqualStrings(mname, parsed.metas[0].nameSlice());
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(scales), std.mem.sliceAsBytes(parsed.scales));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(biases), std.mem.sliceAsBytes(parsed.biases));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(weights), std.mem.sliceAsBytes(parsed.weights));
}

test "tfq3 TFPN v4 header: bounds checks refuse offsets whose sums wrap u64" {
    const a = std.testing.allocator;
    const buf = try a.alloc(u8, 4 * page_size);
    defer a.free(buf);
    @memset(buf, 0);

    const good = TfpnHeader{
        .off_meta = @sizeOf(TfpnHeader),
        .off_scales = page_size,
        .off_biases = 2 * page_size,
        .off_weights = 3 * page_size,
        .total_weight_words = page_size / @sizeOf(u32),
    };
    @memcpy(buf[0..@sizeOf(TfpnHeader)], std.mem.asBytes(&good));
    _ = try parseTfpnV4Bytes(buf);

    const bad_headers = [_]TfpnHeader{
        // meta table end wraps u64 back below off_scales
        .{ .num_tensors = 1, .off_meta = std.math.maxInt(u64) - @sizeOf(TfpnTensorMeta) + 1, .off_scales = page_size, .off_biases = 2 * page_size, .off_weights = 3 * page_size, .total_weight_words = page_size / @sizeOf(u32) },
        // total_scale_halfs * 2 wraps to zero
        .{ .off_meta = @sizeOf(TfpnHeader), .off_scales = page_size, .off_biases = 2 * page_size, .off_weights = 3 * page_size, .total_scale_halfs = @as(u64, 1) << 63, .total_weight_words = page_size / @sizeOf(u32) },
        // total_weight_words * 4 wraps to zero
        .{ .off_meta = @sizeOf(TfpnHeader), .off_scales = page_size, .off_biases = 2 * page_size, .off_weights = 3 * page_size, .total_weight_words = @as(u64, 1) << 62 },
        // off_weights + wt_bytes wraps to an in-file offset
        .{ .off_meta = @sizeOf(TfpnHeader), .off_scales = page_size, .off_biases = 2 * page_size, .off_weights = std.math.maxInt(u64) - page_size + 1, .total_weight_words = page_size / @sizeOf(u32) },
    };
    for (bad_headers) |h| {
        @memcpy(buf[0..@sizeOf(TfpnHeader)], std.mem.asBytes(&h));
        try std.testing.expectError(error.Tfq3BadBounds, parseTfpnV4Bytes(buf));
    }

    // a tensor's word_off + word_count wraps below total_weight_words
    const hw = TfpnHeader{
        .num_tensors = 1,
        .off_meta = @sizeOf(TfpnHeader),
        .off_scales = page_size,
        .off_biases = 2 * page_size,
        .off_weights = 3 * page_size,
        .total_scale_halfs = expectedScaleCount(128, 128),
        .total_weight_words = page_size / @sizeOf(u32),
    };
    @memcpy(buf[0..@sizeOf(TfpnHeader)], std.mem.asBytes(&hw));
    const wc: u64 = @intCast(expectedWordCount(128, 128, 4));
    const meta = TfpnTensorMeta{
        .R = 128,
        .C = 128,
        .b_bits = 4,
        .word_off = std.math.maxInt(u64) - wc + 1,
        .word_count = wc,
    };
    @memcpy(buf[@sizeOf(TfpnHeader)..][0..@sizeOf(TfpnTensorMeta)], std.mem.asBytes(&meta));
    try std.testing.expectError(error.Tfq3BadBounds, parseTfpnV4Bytes(buf));
}
