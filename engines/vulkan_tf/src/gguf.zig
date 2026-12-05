// Streaming GGUF v2/v3 parser, GGML block dequantizer, and multi-threaded QK4/QK3 repacker.
const std = @import("std");
const builtin = @import("builtin");

const is_windows = builtin.os.tag == .windows;

pub const QK4_256_TILE_ELEMS: u32 = 256;
pub const QK4_256_TILE_BYTES: u32 = 144;
pub const QK4_256_HEADER_BYTES: u32 = 16;

pub const QK4_128_TILE_ELEMS: u32 = 128;
pub const QK4_128_TILE_BYTES: u32 = 72;
pub const QK4_128_HEADER_BYTES: u32 = 8;

pub const QK3_128_TILE_ELEMS: u32 = 128;
pub const QK3_128_TILE_BYTES: u32 = 56;
pub const QK3_128_HEADER_BYTES: u32 = 8;
pub const QK3_128_SUBBLOCK_BYTES: u32 = 28;

pub const FORMAT_QK4_128: u32 = 1;
pub const FORMAT_QK3_128: u32 = 2;

const MAX_STREAM_CHUNK: usize = 64 * 1024 * 1024;
const HEADER_BUF_BYTES: usize = 256 * 1024;
const MAX_META_ARRAY_LEN: u64 = 1_048_576;
const MAX_THREADS: usize = 16;

pub fn qk4_256ByteSize(n: usize, k: usize) usize {
    return n * (k / QK4_256_TILE_ELEMS) * QK4_256_TILE_BYTES;
}

pub fn qk4_128ByteSize(n: usize, k: usize) usize {
    return n * (k / QK4_128_TILE_ELEMS) * QK4_128_TILE_BYTES;
}

pub fn qk3_128ByteSize(n: usize, k: usize) usize {
    return n * (k / QK3_128_TILE_ELEMS) * QK3_128_TILE_BYTES;
}

pub fn isGgufPath(path: []const u8) bool {
    if (path.len < 5) return false;
    return std.ascii.eqlIgnoreCase(path[path.len - 5 ..], ".gguf");
}

pub fn isInkling2Arch(arch: []const u8) bool {
    return std.mem.eql(u8, arch, "inkling2_loop") or std.mem.eql(u8, arch, "inkling2");
}

pub fn isInkling2File(a: std.mem.Allocator, path: []const u8) bool {
    if (!isGgufPath(path)) return false;
    var gf = GgufFile.open(a, path) catch return false;
    defer gf.close();
    const arch = gf.getString("general.architecture") orelse return false;
    return isInkling2Arch(arch);
}

pub const Error = error{
    FileNotFound,
    IoFailed,
    EmptyFile,
    UnexpectedEof,
    InvalidMagic,
    UnsupportedVersion,
    InvalidMetadata,
    InvalidAlignment,
    InvalidTensorDims,
    InvalidTensorSize,
    OutOfBounds,
    UnsupportedGgmlType,
    MissingTokenizer,
    InvalidShape,
    BufferSizeMismatch,
    OutOfMemory,
};

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    bf16 = 30,
    _,

    pub fn blockElems(self: GgmlType) ?u64 {
        return switch (@backingInt(self)) {
            0, 1, 24, 25, 26, 27, 28, 30 => 1,
            2, 3, 6, 7, 8, 9, 20, 39 => 32,
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 29, 34, 35 => 256,
            else => null,
        };
    }

    pub fn blockBytes(self: GgmlType) ?u64 {
        return switch (@backingInt(self)) {
            0 => 4,
            1 => 2,
            2 => 18,
            3 => 20,
            6 => 22,
            7 => 24,
            8 => 34,
            9 => 36,
            10 => 84,
            11 => 110,
            12 => 144,
            13 => 176,
            14 => 210,
            15 => 292,
            16 => 66,
            17 => 74,
            18 => 98,
            19 => 50,
            20 => 18,
            21 => 110,
            22 => 82,
            23 => 136,
            24 => 1,
            25 => 2,
            26 => 4,
            27 => 8,
            28 => 8,
            29 => 56,
            30 => 2,
            34 => 54,
            35 => 66,
            39 => 17,
            else => null,
        };
    }

    pub fn canDequant(self: GgmlType) bool {
        return switch (self) {
            .f32, .f16, .bf16, .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q4_k, .q5_k, .q6_k => true,
            _ => false,
        };
    }
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64,
    ggml_type: GgmlType,
    data_offset: u64,
    byte_len: u64,

    pub fn elemCount(self: TensorInfo) u64 {
        if (self.n_dims == 0) return 0;
        var n: u64 = 1;
        for (0..@min(self.n_dims, 4)) |d| n *= self.dims[d];
        return n;
    }

    pub fn rowCount(self: TensorInfo) usize {
        if (self.n_dims == 0) return 0;
        if (self.n_dims == 1) return 1;
        var rows: u64 = 1;
        for (1..@min(self.n_dims, 4)) |d| rows *= self.dims[d];
        return @intCast(rows);
    }
};

pub const TokenizerData = struct {
    tokens: [][]u8,
    token_types: []i32,
    scores: []f32,
    merges: [][]u8,
    eos_id: u32,
    bos_id: ?u32,
    pre: []u8,
    model_type: []u8,
    add_space_prefix: ?bool,
    token_arena: ?[]u8 = null,
    merge_arena: ?[]u8 = null,

    pub fn deinit(self: *TokenizerData, a: std.mem.Allocator) void {
        if (self.token_arena) |buf| {
            a.free(buf);
        } else {
            for (self.tokens) |t| a.free(t);
        }
        a.free(self.tokens);
        a.free(self.token_types);
        if (self.scores.len > 0) a.free(self.scores);
        if (self.merge_arena) |buf| {
            a.free(buf);
        } else {
            for (self.merges) |m| a.free(m);
        }
        a.free(self.merges);
        a.free(self.pre);
        a.free(self.model_type);
    }
};

const GgufValType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool_ = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
    _,

    fn fixedByteSize(self: GgufValType) ?u64 {
        return switch (self) {
            .uint8, .int8, .bool_ => 1,
            .uint16, .int16 => 2,
            .uint32, .int32, .float32 => 4,
            .uint64, .int64, .float64 => 8,
            else => null,
        };
    }
};

const MetaValue = union(enum) {
    u64_val: u64,
    i64_val: i64,
    f32_val: f32,
    f64_val: f64,
    bool_val: bool,
    string_val: []u8,
    bool_array: []bool,
    u32_array: []u32,

    fn deinit(self: MetaValue, a: std.mem.Allocator) void {
        switch (self) {
            .string_val => |s| a.free(s),
            .bool_array => |s| a.free(s),
            .u32_array => |s| a.free(s),
            else => {},
        }
    }
};

const ArrayLoc = struct {
    offset: u64,
    byte_len: u64,
    count: u64,
    elem_type: GgufValType,
};

const win = struct {
    const HANDLE = *anyopaque;
    const BOOL = i32;
    const DWORD = u32;
    const GENERIC_READ: DWORD = 0x80000000;
    const FILE_SHARE_READ: DWORD = 0x00000001;
    const OPEN_EXISTING: DWORD = 3;
    const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    const FILE_FLAG_SEQUENTIAL_SCAN: DWORD = 0x08000000;
    const FILE_BEGIN: DWORD = 0;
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
    extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    extern "kernel32" fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *i64) callconv(.winapi) BOOL;
    extern "kernel32" fn SetFilePointerEx(
        hFile: HANDLE,
        liDistanceToMove: i64,
        lpNewFilePointer: ?*i64,
        dwMoveMethod: DWORD,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn ReadFile(
        hFile: HANDLE,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: DWORD,
        lpNumberOfBytesRead: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
};

const posix = struct {
    const O_RDONLY: c_int = 0;
    const SEEK_END: c_int = 2;

    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
};

const RawFile = struct {
    win_h: if (is_windows) ?win.HANDLE else void = if (is_windows) null else {},
    fd: if (is_windows) void else c_int = if (is_windows) {} else -1,
    size: u64 = 0,

    fn open(a: std.mem.Allocator, path: []const u8) Error!RawFile {
        const zpath = try a.dupeSentinel(u8, path, 0);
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
            if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
            var sz: i64 = 0;
            if (win.GetFileSizeEx(h, &sz) == 0 or sz < 0) {
                _ = win.CloseHandle(h);
                return error.IoFailed;
            }
            if (sz == 0) {
                _ = win.CloseHandle(h);
                return error.EmptyFile;
            }
            return .{ .win_h = h, .size = @intCast(sz) };
        } else {
            const fd = posix.open(zpath.ptr, posix.O_RDONLY);
            if (fd < 0) return error.FileNotFound;
            const sz = posix.lseek(fd, 0, posix.SEEK_END);
            if (sz < 0) {
                _ = posix.close(fd);
                return error.IoFailed;
            }
            if (sz == 0) {
                _ = posix.close(fd);
                return error.EmptyFile;
            }
            return .{ .fd = fd, .size = @intCast(sz) };
        }
    }

    fn close(self: *RawFile) void {
        if (comptime is_windows) {
            if (self.win_h) |h| {
                _ = win.CloseHandle(h);
                self.win_h = null;
            }
        } else {
            if (self.fd >= 0) {
                _ = posix.close(self.fd);
                self.fd = -1;
            }
        }
    }

    fn readAt(self: *RawFile, offset: u64, dst: []u8) Error!void {
        if (offset > self.size or dst.len > self.size - offset) return error.UnexpectedEof;
        if (dst.len == 0) return;

        if (comptime is_windows) {
            const h = self.win_h orelse return error.IoFailed;
            if (offset > std.math.maxInt(i64)) return error.OutOfBounds;
            if (win.SetFilePointerEx(h, @intCast(offset), null, win.FILE_BEGIN) == 0) {
                return error.IoFailed;
            }
            var off: usize = 0;
            while (off < dst.len) {
                const chunk: u32 = @intCast(@min(dst.len - off, MAX_STREAM_CHUNK));
                var got: u32 = 0;
                if (win.ReadFile(h, dst.ptr + off, chunk, &got, null) == 0 or got == 0) {
                    return error.IoFailed;
                }
                off += got;
            }
        } else {
            if (self.fd < 0) return error.IoFailed;
            var off: usize = 0;
            while (off < dst.len) {
                const cur_pos = offset + @as(u64, off);
                if (cur_pos > std.math.maxInt(i64)) return error.OutOfBounds;
                const chunk = @min(dst.len - off, MAX_STREAM_CHUNK);
                const n = posix.pread(self.fd, dst.ptr + off, chunk, @intCast(cur_pos));
                if (n <= 0) return error.IoFailed;
                off += @intCast(n);
            }
        }
    }
};

const BufferedReader = struct {
    file: *RawFile,
    buf: []u8,
    file_pos: u64 = 0,
    pos: usize = 0,
    len: usize = 0,

    fn currentOffset(self: *const BufferedReader) u64 {
        return self.file_pos + @as(u64, self.pos);
    }

    fn remainingFile(self: *const BufferedReader) u64 {
        const cur = self.currentOffset();
        return if (cur <= self.file.size) self.file.size - cur else 0;
    }

    fn refill(self: *BufferedReader) Error!void {
        const cur = self.currentOffset();
        if (cur >= self.file.size) return error.UnexpectedEof;
        const to_read: usize = @intCast(@min(@as(u64, self.buf.len), self.file.size - cur));
        try self.file.readAt(cur, self.buf[0..to_read]);
        self.file_pos = cur;
        self.pos = 0;
        self.len = to_read;
    }

    fn readBytes(self: *BufferedReader, dst: []u8) Error!void {
        if (dst.len == 0) return;
        const avail = self.len - self.pos;
        if (dst.len <= avail) {
            @memcpy(dst, self.buf[self.pos .. self.pos + dst.len]);
            self.pos += dst.len;
            return;
        }
        var out_off: usize = 0;
        if (avail > 0) {
            @memcpy(dst[0..avail], self.buf[self.pos..self.len]);
            self.pos = self.len;
            out_off = avail;
        }
        const rem = dst.len - out_off;
        if (rem >= self.buf.len) {
            const cur = self.currentOffset();
            try self.file.readAt(cur, dst[out_off..]);
            self.file_pos = cur + @as(u64, rem);
            self.pos = 0;
            self.len = 0;
            return;
        }
        while (out_off < dst.len) {
            try self.refill();
            const take = @min(dst.len - out_off, self.len - self.pos);
            @memcpy(dst[out_off .. out_off + take], self.buf[self.pos .. self.pos + take]);
            self.pos += take;
            out_off += take;
        }
    }

    fn readInt(self: *BufferedReader, comptime T: type) Error!T {
        const n = @sizeOf(T);
        if (self.len - self.pos >= n) {
            const val = std.mem.readInt(T, self.buf[self.pos..][0..n], .little);
            self.pos += n;
            return val;
        }
        var raw: [n]u8 = undefined;
        try self.readBytes(&raw);
        return std.mem.readInt(T, &raw, .little);
    }

    fn readF32(self: *BufferedReader) Error!f32 {
        return @bitCast(try self.readInt(u32));
    }

    fn readF64(self: *BufferedReader) Error!f64 {
        return @bitCast(try self.readInt(u64));
    }

    fn skip(self: *BufferedReader, n: u64) Error!void {
        if (n == 0) return;
        const avail: u64 = self.len - self.pos;
        if (n <= avail) {
            self.pos += @intCast(n);
            return;
        }
        const cur = self.currentOffset();
        const target = std.math.add(u64, cur, n) catch return error.UnexpectedEof;
        if (target > self.file.size) return error.UnexpectedEof;
        self.file_pos = target;
        self.pos = 0;
        self.len = 0;
    }

    fn readStringAlloc(self: *BufferedReader, a: std.mem.Allocator) Error![]u8 {
        const slen = try self.readInt(u64);
        if (slen > self.remainingFile()) return error.UnexpectedEof;
        if (slen > std.math.maxInt(usize)) return error.InvalidMetadata;
        const out = try a.alloc(u8, @intCast(slen));
        errdefer a.free(out);
        try self.readBytes(out);
        return out;
    }

    fn skipString(self: *BufferedReader) Error!void {
        const slen = try self.readInt(u64);
        try self.skip(slen);
    }
};

pub const GgufFile = struct {
    a: std.mem.Allocator,
    file: RawFile,
    version: u32 = 0,
    alignment: u64 = 32,
    tensor_data_offset: u64 = 0,
    meta: std.StringHashMapUnmanaged(MetaValue) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,
    tokens_loc: ?ArrayLoc = null,
    token_type_loc: ?ArrayLoc = null,
    scores_loc: ?ArrayLoc = null,
    merges_loc: ?ArrayLoc = null,

    pub fn open(a: std.mem.Allocator, path: []const u8) Error!GgufFile {
        var gf = GgufFile{
            .a = a,
            .file = try RawFile.open(a, path),
        };
        errdefer gf.close();

        const buf = try a.alloc(u8, HEADER_BUF_BYTES);
        defer a.free(buf);
        var reader = BufferedReader{ .file = &gf.file, .buf = buf };

        var magic: [4]u8 = undefined;
        try reader.readBytes(&magic);
        if (!std.mem.eql(u8, &magic, "GGUF")) return error.InvalidMagic;

        const version = try reader.readInt(u32);
        if (version != 2 and version != 3) return error.UnsupportedVersion;
        gf.version = version;

        const tensor_count = try reader.readInt(u64);
        const kv_count = try reader.readInt(u64);
        if (kv_count > gf.file.size or tensor_count > gf.file.size) return error.UnexpectedEof;

        const kv_usize: usize = std.math.cast(usize, kv_count) orelse return error.InvalidMetadata;
        for (0..kv_usize) |_| {
            try gf.parseKvEntry(&reader);
        }

        if (gf.getU32("general.alignment")) |al| {
            if (al == 0) return error.InvalidAlignment;
            gf.alignment = al;
        }

        const tc_usize: usize = std.math.cast(usize, tensor_count) orelse return error.InvalidMetadata;
        const tc_u32: u32 = std.math.cast(u32, tc_usize) orelse return error.InvalidMetadata;
        var raw_tensors = try a.alloc(TensorInfo, tc_usize);
        var parsed_count: usize = 0;
        errdefer {
            for (raw_tensors[0..parsed_count]) |ti| a.free(ti.name);
            a.free(raw_tensors);
        }

        for (0..tc_usize) |i| {
            const name = try reader.readStringAlloc(a);
            errdefer a.free(name);
            const n_dims = try reader.readInt(u32);
            if (n_dims > 4) return error.InvalidTensorDims;
            var dims: [4]u64 = if (n_dims == 0) .{ 0, 0, 0, 0 } else .{ 1, 1, 1, 1 };
            for (0..n_dims) |d| {
                dims[d] = try reader.readInt(u64);
            }
            const gtype: GgmlType = @fromBackingInt(@intCast(try reader.readInt(u32)));
            const rel_off = try reader.readInt(u64);
            const byte_len = try computeTensorByteLen(n_dims, dims, gtype);
            raw_tensors[i] = .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .ggml_type = gtype,
                .data_offset = rel_off,
                .byte_len = byte_len,
            };
            parsed_count += 1;
        }

        const hdr_end = reader.currentOffset();
        const rem = hdr_end % gf.alignment;
        const data_base = if (rem == 0) hdr_end else (std.math.add(u64, hdr_end, gf.alignment - rem) catch return error.InvalidAlignment);
        if (data_base > gf.file.size) return error.UnexpectedEof;
        gf.tensor_data_offset = data_base;

        for (raw_tensors) |*ti| {
            const abs_off = std.math.add(u64, data_base, ti.data_offset) catch return error.OutOfBounds;
            const end_off = std.math.add(u64, abs_off, ti.byte_len) catch return error.OutOfBounds;
            if (end_off > gf.file.size) return error.UnexpectedEof;
            ti.data_offset = abs_off;
        }

        try gf.tensors.ensureTotalCapacity(a, tc_u32);
        for (raw_tensors) |ti| {
            if (gf.tensors.fetchPutAssumeCapacity(ti.name, ti)) |old| {
                a.free(old.key);
            }
        }
        // Ownership of each tensor name moved into gf.tensors; free only the temporary slice.
        parsed_count = 0;
        a.free(raw_tensors);

        return gf;
    }

    pub fn close(self: *GgufFile) void {
        var mit = self.meta.iterator();
        while (mit.next()) |e| {
            self.a.free(e.key_ptr.*);
            e.value_ptr.deinit(self.a);
        }
        self.meta.deinit(self.a);

        var tit = self.tensors.keyIterator();
        while (tit.next()) |k| self.a.free(k.*);
        self.tensors.deinit(self.a);

        self.file.close();
    }

    pub fn fileSize(self: *const GgufFile) u64 {
        return self.file.size;
    }

    pub fn getString(self: *const GgufFile, key: []const u8) ?[]const u8 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .string_val => |s| s,
            else => null,
        };
    }

    pub fn getU32(self: *const GgufFile, key: []const u8) ?u32 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .u64_val => |x| if (x <= std.math.maxInt(u32)) @intCast(x) else null,
            .i64_val => |x| if (x >= 0 and x <= std.math.maxInt(u32)) @intCast(x) else null,
            else => null,
        };
    }

    pub fn getI32(self: *const GgufFile, key: []const u8) ?i32 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .i64_val => |x| if (x >= std.math.minInt(i32) and x <= std.math.maxInt(i32)) @intCast(x) else null,
            .u64_val => |x| if (x <= std.math.maxInt(i32)) @intCast(x) else null,
            else => null,
        };
    }

    pub fn getF32(self: *const GgufFile, key: []const u8) ?f32 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .f32_val => |x| x,
            .f64_val => |x| @floatCast(x),
            .u64_val => |x| @floatFromInt(x),
            .i64_val => |x| @floatFromInt(x),
            else => null,
        };
    }

    pub fn getF64(self: *const GgufFile, key: []const u8) ?f64 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .f64_val => |x| x,
            .f32_val => |x| @floatCast(x),
            .u64_val => |x| @floatFromInt(x),
            .i64_val => |x| @floatFromInt(x),
            else => null,
        };
    }

    pub fn getBool(self: *const GgufFile, key: []const u8) ?bool {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .bool_val => |b| b,
            else => null,
        };
    }

    pub fn getBoolArray(self: *const GgufFile, key: []const u8) ?[]const bool {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .bool_array => |s| s,
            else => null,
        };
    }

    pub fn getU32Array(self: *const GgufFile, key: []const u8) ?[]const u32 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .u32_array => |s| s,
            else => null,
        };
    }

    pub fn getTensor(self: *const GgufFile, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn readTokenizer(self: *GgufFile, a: std.mem.Allocator) Error!TokenizerData {
        const tok_loc = self.tokens_loc orelse return error.MissingTokenizer;
        if (tok_loc.elem_type != .string) return error.InvalidMetadata;

        const tok_parsed = try self.readStringArraySlab(a, tok_loc);
        errdefer {
            a.free(tok_parsed.arena);
            a.free(tok_parsed.slices);
        }

        const n_tokens = tok_parsed.slices.len;
        const token_types = try a.alloc(i32, n_tokens);
        errdefer a.free(token_types);

        if (self.token_type_loc) |tt_loc| {
            if (tt_loc.count != n_tokens) return error.InvalidMetadata;
            if (tt_loc.elem_type != .int32 and tt_loc.elem_type != .uint32) return error.InvalidMetadata;
            const raw_bytes = try a.alloc(u8, @intCast(tt_loc.byte_len));
            defer a.free(raw_bytes);
            try self.file.readAt(tt_loc.offset, raw_bytes);
            for (0..n_tokens) |i| {
                token_types[i] = std.mem.readInt(i32, raw_bytes[i * 4 ..][0..4], .little);
            }
        } else {
            @memset(token_types, 1);
        }

        var scores: []f32 = &.{};
        errdefer if (scores.len > 0) a.free(scores);
        if (self.scores_loc) |s_loc| {
            if (s_loc.elem_type == .float32 and s_loc.count == n_tokens and s_loc.byte_len == @as(u64, n_tokens) * 4) {
                if (n_tokens > 0) {
                    scores = try a.alloc(f32, n_tokens);
                    const raw_bytes = try a.alloc(u8, @intCast(s_loc.byte_len));
                    defer a.free(raw_bytes);
                    try self.file.readAt(s_loc.offset, raw_bytes);
                    for (0..n_tokens) |i| {
                        scores[i] = @bitCast(std.mem.readInt(u32, raw_bytes[i * 4 ..][0..4], .little));
                    }
                }
            }
        }

        var merges: [][]u8 = undefined;
        var merge_arena: ?[]u8 = null;
        if (self.merges_loc) |m_loc| {
            if (m_loc.elem_type != .string) return error.InvalidMetadata;
            const m_parsed = try self.readStringArraySlab(a, m_loc);
            merges = m_parsed.slices;
            merge_arena = m_parsed.arena;
        } else {
            merges = try a.alloc([]u8, 0);
        }
        errdefer {
            if (merge_arena) |buf| a.free(buf);
            a.free(merges);
        }

        const pre = try a.dupe(u8, self.getString("tokenizer.ggml.pre") orelse "");
        errdefer a.free(pre);

        const model_type = try a.dupe(u8, self.getString("tokenizer.ggml.model") orelse "");
        errdefer a.free(model_type);

        return .{
            .tokens = tok_parsed.slices,
            .token_types = token_types,
            .scores = scores,
            .merges = merges,
            .eos_id = self.getU32("tokenizer.ggml.eos_token_id") orelse 0,
            .bos_id = self.getU32("tokenizer.ggml.bos_token_id"),
            .pre = pre,
            .model_type = model_type,
            .add_space_prefix = self.getBool("tokenizer.ggml.add_space_prefix"),
            .token_arena = tok_parsed.arena,
            .merge_arena = merge_arena,
        };
    }

    pub fn readTensorRaw(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo) Error![]u8 {
        const len: usize = std.math.cast(usize, t.byte_len) orelse return error.OutOfMemory;
        const dst = try a.alloc(u8, len);
        errdefer a.free(dst);
        try self.readTensorRawSlice(t, 0, dst);
        return dst;
    }

    pub fn readTensorRawSlice(self: *GgufFile, t: TensorInfo, byte_off: u64, dst: []u8) Error!void {
        const end = std.math.add(u64, byte_off, @as(u64, dst.len)) catch return error.OutOfBounds;
        if (end > t.byte_len) return error.OutOfBounds;
        const file_off = std.math.add(u64, t.data_offset, byte_off) catch return error.OutOfBounds;
        try self.file.readAt(file_off, dst);
    }

    pub fn readTensorAsF32(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo) Error![]f32 {
        if (!t.ggml_type.canDequant()) return error.UnsupportedGgmlType;
        const n_elems = t.elemCount();
        const n_usize: usize = std.math.cast(usize, n_elems) orelse return error.OutOfMemory;
        const out = try a.alloc(f32, n_usize);
        errdefer a.free(out);
        if (n_usize == 0) return out;

        if (t.ggml_type == .f32 and builtin.cpu.arch.endian() == .little) {
            if (t.byte_len != n_elems * 4) return error.InvalidTensorSize;
            try self.readTensorRawSlice(t, 0, std.mem.sliceAsBytes(out));
            return out;
        }

        const blk_elems: usize = @intCast(t.ggml_type.blockElems() orelse return error.UnsupportedGgmlType);
        const blk_bytes: usize = @intCast(t.ggml_type.blockBytes() orelse return error.UnsupportedGgmlType);
        if (n_usize % blk_elems != 0) return error.InvalidTensorSize;
        const total_blocks = n_usize / blk_elems;
        if (@as(u64, total_blocks) * @as(u64, blk_bytes) != t.byte_len) return error.InvalidTensorSize;

        const batch_blocks = @min(total_blocks, @max(@as(usize, 1), MAX_STREAM_CHUNK / blk_bytes));
        const raw_buf = try a.alloc(u8, batch_blocks * blk_bytes);
        defer a.free(raw_buf);

        var blk_done: usize = 0;
        while (blk_done < total_blocks) {
            const cur_blocks = @min(batch_blocks, total_blocks - blk_done);
            const raw_slice = raw_buf[0 .. cur_blocks * blk_bytes];
            try self.readTensorRawSlice(t, @as(u64, blk_done) * @as(u64, blk_bytes), raw_slice);
            dequantBlocksToF32(t.ggml_type, raw_slice, out[blk_done * blk_elems ..][0 .. cur_blocks * blk_elems]);
            blk_done += cur_blocks;
        }
        return out;
    }

    pub fn readTensorAsF16(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo) Error![]u16 {
        if (!t.ggml_type.canDequant()) return error.UnsupportedGgmlType;
        const n_elems = t.elemCount();
        const n_usize: usize = std.math.cast(usize, n_elems) orelse return error.OutOfMemory;
        const out = try a.alloc(u16, n_usize);
        errdefer a.free(out);
        if (n_usize == 0) return out;

        if (t.ggml_type == .f16 and builtin.cpu.arch.endian() == .little) {
            if (t.byte_len != n_elems * 2) return error.InvalidTensorSize;
            try self.readTensorRawSlice(t, 0, std.mem.sliceAsBytes(out));
            return out;
        }

        const blk_elems: usize = @intCast(t.ggml_type.blockElems() orelse return error.UnsupportedGgmlType);
        const blk_bytes: usize = @intCast(t.ggml_type.blockBytes() orelse return error.UnsupportedGgmlType);
        if (n_usize % blk_elems != 0) return error.InvalidTensorSize;
        const total_blocks = n_usize / blk_elems;
        if (@as(u64, total_blocks) * @as(u64, blk_bytes) != t.byte_len) return error.InvalidTensorSize;

        const batch_blocks = @min(total_blocks, @max(@as(usize, 1), MAX_STREAM_CHUNK / blk_bytes));
        const raw_buf = try a.alloc(u8, batch_blocks * blk_bytes);
        defer a.free(raw_buf);

        var tmp_f32: [256]f32 = undefined;
        var blk_done: usize = 0;
        while (blk_done < total_blocks) {
            const cur_blocks = @min(batch_blocks, total_blocks - blk_done);
            const raw_slice = raw_buf[0 .. cur_blocks * blk_bytes];
            try self.readTensorRawSlice(t, @as(u64, blk_done) * @as(u64, blk_bytes), raw_slice);
            for (0..cur_blocks) |bi| {
                const elem_base = (blk_done + bi) * blk_elems;
                dequantSingleBlock(t.ggml_type, raw_slice[bi * blk_bytes ..][0..blk_bytes], tmp_f32[0..blk_elems]);
                for (0..blk_elems) |j| {
                    out[elem_base + j] = f32ToF16Bits(tmp_f32[j]);
                }
            }
            blk_done += cur_blocks;
        }
        return out;
    }

    pub fn packTensorToQk4_256(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo, dst: []u8) Error!void {
        try self.packTensorInternal(a, t, dst, .qk4_256);
    }

    pub fn packTensorToQk4_128(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo, dst: []u8) Error!void {
        try self.packTensorInternal(a, t, dst, .qk4_128);
    }

    pub fn packTensorToQk3_128(self: *GgufFile, a: std.mem.Allocator, t: TensorInfo, dst: []u8) Error!void {
        try self.packTensorInternal(a, t, dst, .qk3_128);
    }

    pub fn packFusedToQk4_256(self: *GgufFile, a: std.mem.Allocator, tensors: []const TensorInfo, dst: []u8) Error!void {
        if (tensors.len == 0) {
            if (dst.len != 0) return error.BufferSizeMismatch;
            return;
        }
        const k0 = tensors[0].dims[0];
        if (k0 == 0 or (k0 % QK4_256_TILE_ELEMS) != 0) return error.InvalidShape;
        const k_usize: usize = @intCast(k0);

        var total_bytes: usize = 0;
        for (tensors) |t| {
            if (t.n_dims == 0 or t.dims[0] != k0) return error.InvalidShape;
            total_bytes += qk4_256ByteSize(t.rowCount(), k_usize);
        }
        if (dst.len != total_bytes) return error.BufferSizeMismatch;

        var dst_off: usize = 0;
        for (tensors) |t| {
            const seg_bytes = qk4_256ByteSize(t.rowCount(), k_usize);
            try self.packTensorToQk4_256(a, t, dst[dst_off .. dst_off + seg_bytes]);
            dst_off += seg_bytes;
        }
    }

    pub fn packFusedToQk3_128(self: *GgufFile, a: std.mem.Allocator, tensors: []const TensorInfo, dst: []u8) Error!void {
        if (tensors.len == 0) {
            if (dst.len != 0) return error.BufferSizeMismatch;
            return;
        }
        const k0 = tensors[0].dims[0];
        if (k0 == 0 or (k0 % QK3_128_TILE_ELEMS) != 0) return error.InvalidShape;
        const k_usize: usize = @intCast(k0);

        var total_bytes: usize = 0;
        for (tensors) |t| {
            if (t.n_dims == 0 or t.dims[0] != k0) return error.InvalidShape;
            total_bytes += qk3_128ByteSize(t.rowCount(), k_usize);
        }
        if (dst.len != total_bytes) return error.BufferSizeMismatch;

        var dst_off: usize = 0;
        for (tensors) |t| {
            const seg_bytes = qk3_128ByteSize(t.rowCount(), k_usize);
            try self.packTensorToQk3_128(a, t, dst[dst_off .. dst_off + seg_bytes]);
            dst_off += seg_bytes;
        }
    }

    fn packTensorInternal(
        self: *GgufFile,
        a: std.mem.Allocator,
        t: TensorInfo,
        dst: []u8,
        comptime mode: PackMode,
    ) Error!void {
        const tile_elems: u32 = mode.tileElems();
        const tile_bytes: u32 = mode.tileBytes();
        if (!t.ggml_type.canDequant()) return error.UnsupportedGgmlType;
        if (t.n_dims == 0) return error.InvalidShape;
        const k_u64 = t.dims[0];
        if (k_u64 == 0 or (k_u64 % tile_elems) != 0) return error.InvalidShape;
        const k: usize = @intCast(k_u64);
        const total_rows = t.rowCount();
        const tiles_per_row = k / tile_elems;
        const row_dst_bytes = tiles_per_row * tile_bytes;
        const expected_dst = total_rows * row_dst_bytes;
        if (dst.len != expected_dst) return error.BufferSizeMismatch;
        if (total_rows == 0) return;

        const blk_elems: usize = @intCast(t.ggml_type.blockElems() orelse return error.UnsupportedGgmlType);
        const blk_bytes: usize = @intCast(t.ggml_type.blockBytes() orelse return error.UnsupportedGgmlType);
        if (k % blk_elems != 0) return error.InvalidShape;
        const row_raw_bytes = (k / blk_elems) * blk_bytes;
        if (@as(u64, total_rows) * @as(u64, row_raw_bytes) != t.byte_len) return error.InvalidTensorSize;

        const batch_rows = @min(total_rows, @max(@as(usize, 1), MAX_STREAM_CHUNK / row_raw_bytes));
        const raw_buf = try a.alloc(u8, batch_rows * row_raw_bytes);
        defer a.free(raw_buf);

        const cpus = std.Thread.getCpuCount() catch 4;
        const max_threads: usize = @min(@max(cpus, 1), MAX_THREADS);

        var row_base: usize = 0;
        while (row_base < total_rows) {
            const cur_rows = @min(batch_rows, total_rows - row_base);
            const raw_slice = raw_buf[0 .. cur_rows * row_raw_bytes];
            try self.readTensorRawSlice(t, @as(u64, row_base) * @as(u64, row_raw_bytes), raw_slice);
            const dst_slice = dst[row_base * row_dst_bytes ..][0 .. cur_rows * row_dst_bytes];

            const n_threads: usize = if (cur_rows >= 64) @min(max_threads, cur_rows / 16) else 1;
            if (n_threads <= 1) {
                repackRowsDispatch(mode, .{
                    .ggml_type = t.ggml_type,
                    .raw = raw_slice,
                    .dst = dst_slice,
                    .k = k,
                    .row_raw_bytes = row_raw_bytes,
                    .row_dst_bytes = row_dst_bytes,
                    .row_start = 0,
                    .row_end = cur_rows,
                });
            } else {
                var threads: [MAX_THREADS]?std.Thread = @splat(null);
                const chunk = (cur_rows + n_threads - 1) / n_threads;
                for (1..n_threads) |ti| {
                    const rs = ti * chunk;
                    if (rs >= cur_rows) break;
                    const re = @min(cur_rows, rs + chunk);
                    const wctx = RepackWorkerCtx{
                        .ggml_type = t.ggml_type,
                        .raw = raw_slice,
                        .dst = dst_slice,
                        .k = k,
                        .row_raw_bytes = row_raw_bytes,
                        .row_dst_bytes = row_dst_bytes,
                        .row_start = rs,
                        .row_end = re,
                    };
                    threads[ti] = std.Thread.spawn(.{}, repackWorkerEntry(mode), .{wctx}) catch blk: {
                        repackRowsDispatch(mode, wctx);
                        break :blk null;
                    };
                }
                // Run the first slice on the calling thread while workers execute in parallel.
                repackRowsDispatch(mode, .{
                    .ggml_type = t.ggml_type,
                    .raw = raw_slice,
                    .dst = dst_slice,
                    .k = k,
                    .row_raw_bytes = row_raw_bytes,
                    .row_dst_bytes = row_dst_bytes,
                    .row_start = 0,
                    .row_end = @min(cur_rows, chunk),
                });
                for (threads) |th_opt| {
                    if (th_opt) |th| th.join();
                }
            }
            row_base += cur_rows;
        }
    }

    fn putMeta(self: *GgufFile, key: []u8, val: MetaValue) Error!void {
        if (try self.meta.fetchPut(self.a, key, val)) |old| {
            self.a.free(old.key);
            old.value.deinit(self.a);
        }
    }

    fn parseKvEntry(self: *GgufFile, reader: *BufferedReader) Error!void {
        const key = try reader.readStringAlloc(self.a);
        var key_owned = true;
        errdefer if (key_owned) self.a.free(key);

        const vtype: GgufValType = @fromBackingInt(@intCast(try reader.readInt(u32)));
        switch (vtype) {
            .uint8 => {
                const v = try reader.readInt(u8);
                key_owned = false;
                try self.putMeta(key, .{ .u64_val = v });
            },
            .int8 => {
                const v = try reader.readInt(i8);
                key_owned = false;
                try self.putMeta(key, .{ .i64_val = v });
            },
            .uint16 => {
                const v = try reader.readInt(u16);
                key_owned = false;
                try self.putMeta(key, .{ .u64_val = v });
            },
            .int16 => {
                const v = try reader.readInt(i16);
                key_owned = false;
                try self.putMeta(key, .{ .i64_val = v });
            },
            .uint32 => {
                const v = try reader.readInt(u32);
                key_owned = false;
                try self.putMeta(key, .{ .u64_val = v });
            },
            .int32 => {
                const v = try reader.readInt(i32);
                key_owned = false;
                try self.putMeta(key, .{ .i64_val = v });
            },
            .uint64 => {
                const v = try reader.readInt(u64);
                key_owned = false;
                try self.putMeta(key, .{ .u64_val = v });
            },
            .int64 => {
                const v = try reader.readInt(i64);
                key_owned = false;
                try self.putMeta(key, .{ .i64_val = v });
            },
            .float32 => {
                const v = try reader.readF32();
                key_owned = false;
                try self.putMeta(key, .{ .f32_val = v });
            },
            .float64 => {
                const v = try reader.readF64();
                key_owned = false;
                try self.putMeta(key, .{ .f64_val = v });
            },
            .bool_ => {
                const b = try reader.readInt(u8);
                key_owned = false;
                try self.putMeta(key, .{ .bool_val = b != 0 });
            },
            .string => {
                const s = try reader.readStringAlloc(self.a);
                errdefer self.a.free(s);
                key_owned = false;
                try self.putMeta(key, .{ .string_val = s });
            },
            .array => {
                const elem_type: GgufValType = @fromBackingInt(@intCast(try reader.readInt(u32)));
                const count = try reader.readInt(u64);
                const start_off = reader.currentOffset();

                if (std.mem.eql(u8, key, "tokenizer.ggml.tokens")) {
                    try skipArrayBody(reader, elem_type, count);
                    self.tokens_loc = .{
                        .offset = start_off,
                        .byte_len = reader.currentOffset() - start_off,
                        .count = count,
                        .elem_type = elem_type,
                    };
                    self.a.free(key);
                    key_owned = false;
                    return;
                }
                if (std.mem.eql(u8, key, "tokenizer.ggml.token_type")) {
                    try skipArrayBody(reader, elem_type, count);
                    self.token_type_loc = .{
                        .offset = start_off,
                        .byte_len = reader.currentOffset() - start_off,
                        .count = count,
                        .elem_type = elem_type,
                    };
                    self.a.free(key);
                    key_owned = false;
                    return;
                }
                if (std.mem.eql(u8, key, "tokenizer.ggml.scores")) {
                    try skipArrayBody(reader, elem_type, count);
                    self.scores_loc = .{
                        .offset = start_off,
                        .byte_len = reader.currentOffset() - start_off,
                        .count = count,
                        .elem_type = elem_type,
                    };
                    self.a.free(key);
                    key_owned = false;
                    return;
                }
                if (std.mem.eql(u8, key, "tokenizer.ggml.merges")) {
                    try skipArrayBody(reader, elem_type, count);
                    self.merges_loc = .{
                        .offset = start_off,
                        .byte_len = reader.currentOffset() - start_off,
                        .count = count,
                        .elem_type = elem_type,
                    };
                    self.a.free(key);
                    key_owned = false;
                    return;
                }

                if (elem_type == .bool_ and count <= MAX_META_ARRAY_LEN) {
                    const n: usize = @intCast(count);
                    const arr = try self.a.alloc(bool, n);
                    errdefer self.a.free(arr);
                    for (0..n) |i| arr[i] = (try reader.readInt(u8)) != 0;
                    key_owned = false;
                    try self.putMeta(key, .{ .bool_array = arr });
                    return;
                }

                if (count <= MAX_META_ARRAY_LEN and isIntArrayType(elem_type)) {
                    const n: usize = @intCast(count);
                    const arr = try self.a.alloc(u32, n);
                    errdefer self.a.free(arr);
                    for (0..n) |i| {
                        arr[i] = try readIntElemAsU32(reader, elem_type);
                    }
                    key_owned = false;
                    try self.putMeta(key, .{ .u32_array = arr });
                    return;
                }

                try skipArrayBody(reader, elem_type, count);
                self.a.free(key);
                key_owned = false;
            },
            _ => return error.InvalidMetadata,
        }
    }

    fn readStringArraySlab(
        self: *GgufFile,
        a: std.mem.Allocator,
        loc: ArrayLoc,
    ) Error!struct { slices: [][]u8, arena: []u8 } {
        const arena_len: usize = std.math.cast(usize, loc.byte_len) orelse return error.OutOfMemory;
        const count: usize = std.math.cast(usize, loc.count) orelse return error.OutOfMemory;
        const arena = try a.alloc(u8, arena_len);
        errdefer a.free(arena);
        try self.file.readAt(loc.offset, arena);

        const slices = try a.alloc([]u8, count);
        errdefer a.free(slices);

        var off: usize = 0;
        for (0..count) |i| {
            if (off + 8 > arena.len) return error.UnexpectedEof;
            const slen_u64 = std.mem.readInt(u64, arena[off..][0..8], .little);
            off += 8;
            const slen: usize = std.math.cast(usize, slen_u64) orelse return error.InvalidMetadata;
            if (slen > arena.len - off) return error.UnexpectedEof;
            slices[i] = arena[off .. off + slen];
            off += slen;
        }
        return .{ .slices = slices, .arena = arena };
    }
};

fn isIntArrayType(t: GgufValType) bool {
    return switch (t) {
        .uint8, .int8, .uint16, .int16, .uint32, .int32, .uint64, .int64 => true,
        else => false,
    };
}

fn readIntElemAsU32(reader: *BufferedReader, t: GgufValType) Error!u32 {
    return switch (t) {
        .uint8 => try reader.readInt(u8),
        .int8 => @bitCast(@as(i32, try reader.readInt(i8))),
        .uint16 => try reader.readInt(u16),
        .int16 => @bitCast(@as(i32, try reader.readInt(i16))),
        .uint32 => try reader.readInt(u32),
        .int32 => @bitCast(try reader.readInt(i32)),
        .uint64 => @truncate(try reader.readInt(u64)),
        .int64 => @truncate(@as(u64, @bitCast(try reader.readInt(i64)))),
        else => error.InvalidMetadata,
    };
}

fn skipArrayBody(reader: *BufferedReader, elem_type: GgufValType, count: u64) Error!void {
    if (elem_type.fixedByteSize()) |esz| {
        const total = std.math.mul(u64, count, esz) catch return error.InvalidMetadata;
        try reader.skip(total);
        return;
    }
    switch (elem_type) {
        .string => {
            var i: u64 = 0;
            while (i < count) : (i += 1) {
                try reader.skipString();
            }
        },
        .array => {
            var i: u64 = 0;
            while (i < count) : (i += 1) {
                const sub_type: GgufValType = @fromBackingInt(@intCast(try reader.readInt(u32)));
                const sub_count = try reader.readInt(u64);
                try skipArrayBody(reader, sub_type, sub_count);
            }
        },
        else => return error.InvalidMetadata,
    }
}

fn computeTensorByteLen(n_dims: u32, dims: [4]u64, gtype: GgmlType) Error!u64 {
    if (n_dims == 0) return 0;
    const blk_elems = gtype.blockElems() orelse return 0;
    const blk_bytes = gtype.blockBytes() orelse return 0;
    const k = dims[0];
    if (k % blk_elems != 0) return error.InvalidTensorSize;
    const row_bytes = std.math.mul(u64, k / blk_elems, blk_bytes) catch return error.InvalidTensorSize;
    var rows: u64 = 1;
    for (1..n_dims) |d| {
        rows = std.math.mul(u64, rows, dims[d]) catch return error.InvalidTensorSize;
    }
    return std.math.mul(u64, rows, row_bytes) catch return error.InvalidTensorSize;
}

inline fn readF16AsF32(src: *const [2]u8) f32 {
    const bits = std.mem.readInt(u16, src, .little);
    return @floatCast(@as(f16, @bitCast(bits)));
}

inline fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

inline fn getScaleMinK4(j: usize, q: *const [12]u8) struct { sc: u8, m: u8 } {
    if (j < 4) {
        return .{
            .sc = q[j] & 63,
            .m = q[j + 4] & 63,
        };
    }
    return .{
        .sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
        .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
    };
}

pub fn dequantQ4_0Block(src: *const [18]u8, dst: *[32]f32) void {
    const d = readF16AsF32(src[0..2]);
    const qs = src[2..18];
    for (0..16) |j| {
        const b = qs[j];
        const x0: i32 = @as(i32, b & 0x0F) - 8;
        const x1: i32 = @as(i32, b >> 4) - 8;
        dst[j] = @as(f32, @floatFromInt(x0)) * d;
        dst[j + 16] = @as(f32, @floatFromInt(x1)) * d;
    }
}

pub fn dequantQ4_1Block(src: *const [20]u8, dst: *[32]f32) void {
    const d = readF16AsF32(src[0..2]);
    const m = readF16AsF32(src[2..4]);
    const qs = src[4..20];
    for (0..16) |j| {
        const b = qs[j];
        dst[j] = @as(f32, @floatFromInt(b & 0x0F)) * d + m;
        dst[j + 16] = @as(f32, @floatFromInt(b >> 4)) * d + m;
    }
}

pub fn dequantQ5_0Block(src: *const [22]u8, dst: *[32]f32) void {
    const d = readF16AsF32(src[0..2]);
    const qh = std.mem.readInt(u32, src[2..6], .little);
    const qs = src[6..22];
    for (0..16) |j| {
        const b = qs[j];
        const xh0: u32 = ((qh >> @intCast(j)) & 1) << 4;
        const xh1: u32 = ((qh >> @intCast(j + 16)) & 1) << 4;
        const x0: i32 = @as(i32, @intCast((@as(u32, b & 0x0F)) | xh0)) - 16;
        const x1: i32 = @as(i32, @intCast((@as(u32, b >> 4)) | xh1)) - 16;
        dst[j] = @as(f32, @floatFromInt(x0)) * d;
        dst[j + 16] = @as(f32, @floatFromInt(x1)) * d;
    }
}

pub fn dequantQ5_1Block(src: *const [24]u8, dst: *[32]f32) void {
    const d = readF16AsF32(src[0..2]);
    const m = readF16AsF32(src[2..4]);
    const qh = std.mem.readInt(u32, src[4..8], .little);
    const qs = src[8..24];
    for (0..16) |j| {
        const b = qs[j];
        const xh0: u32 = ((qh >> @intCast(j)) & 1) << 4;
        const xh1: u32 = ((qh >> @intCast(j + 16)) & 1) << 4;
        const x0: u32 = (@as(u32, b & 0x0F)) | xh0;
        const x1: u32 = (@as(u32, b >> 4)) | xh1;
        dst[j] = @as(f32, @floatFromInt(x0)) * d + m;
        dst[j + 16] = @as(f32, @floatFromInt(x1)) * d + m;
    }
}

pub fn dequantQ8_0Block(src: *const [34]u8, dst: *[32]f32) void {
    const d = readF16AsF32(src[0..2]);
    for (0..32) |j| {
        const q: i8 = @bitCast(src[2 + j]);
        dst[j] = @as(f32, @floatFromInt(q)) * d;
    }
}

pub fn dequantQ4_KBlock(src: *const [144]u8, dst: *[256]f32) void {
    const d = readF16AsF32(src[0..2]);
    const dmin = readF16AsF32(src[2..4]);
    const scales: *const [12]u8 = src[4..16];
    const qs = src[16..144];
    for (0..4) |chunk| {
        const is = chunk * 2;
        const sm1 = getScaleMinK4(is, scales);
        const sm2 = getScaleMinK4(is + 1, scales);
        const d1 = d * @as(f32, @floatFromInt(sm1.sc));
        const m1 = dmin * @as(f32, @floatFromInt(sm1.m));
        const d2 = d * @as(f32, @floatFromInt(sm2.sc));
        const m2 = dmin * @as(f32, @floatFromInt(sm2.m));
        const q_ptr = qs[chunk * 32 ..][0..32];
        const out_base = chunk * 64;
        for (0..32) |l| {
            dst[out_base + l] = d1 * @as(f32, @floatFromInt(q_ptr[l] & 0x0F)) - m1;
        }
        for (0..32) |l| {
            dst[out_base + 32 + l] = d2 * @as(f32, @floatFromInt(q_ptr[l] >> 4)) - m2;
        }
    }
}

pub fn dequantQ5_KBlock(src: *const [176]u8, dst: *[256]f32) void {
    const d = readF16AsF32(src[0..2]);
    const dmin = readF16AsF32(src[2..4]);
    const scales: *const [12]u8 = src[4..16];
    const qh = src[16..48];
    const qs = src[48..176];
    for (0..4) |chunk| {
        const is = chunk * 2;
        const sm1 = getScaleMinK4(is, scales);
        const sm2 = getScaleMinK4(is + 1, scales);
        const d1 = d * @as(f32, @floatFromInt(sm1.sc));
        const m1 = dmin * @as(f32, @floatFromInt(sm1.m));
        const d2 = d * @as(f32, @floatFromInt(sm2.sc));
        const m2 = dmin * @as(f32, @floatFromInt(sm2.m));
        const mask_lo: u8 = @as(u8, 1) << @intCast(chunk * 2);
        const mask_hi: u8 = @as(u8, 2) << @intCast(chunk * 2);
        const q_ptr = qs[chunk * 32 ..][0..32];
        const out_base = chunk * 64;
        for (0..32) |l| {
            const h1: u8 = if ((qh[l] & mask_lo) != 0) 16 else 0;
            dst[out_base + l] = d1 * @as(f32, @floatFromInt((q_ptr[l] & 0x0F) + h1)) - m1;
        }
        for (0..32) |l| {
            const h2: u8 = if ((qh[l] & mask_hi) != 0) 16 else 0;
            dst[out_base + 32 + l] = d2 * @as(f32, @floatFromInt((q_ptr[l] >> 4) + h2)) - m2;
        }
    }
}

pub fn dequantQ6_KBlock(src: *const [210]u8, dst: *[256]f32) void {
    const ql = src[0..128];
    const qh = src[128..192];
    const sc = src[192..208];
    const d = readF16AsF32(src[208..210]);
    for (0..2) |half| {
        const n = half * 128;
        const ql_p = ql[half * 64 ..][0..64];
        const qh_p = qh[half * 32 ..][0..32];
        const sc_p = sc[half * 8 ..][0..8];
        for (0..32) |l| {
            const is = l / 16;
            const q1: i32 = @as(i32, @intCast((ql_p[l] & 0x0F) | (((qh_p[l] >> 0) & 3) << 4))) - 32;
            const q2: i32 = @as(i32, @intCast((ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4))) - 32;
            const q3: i32 = @as(i32, @intCast((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4))) - 32;
            const q4: i32 = @as(i32, @intCast((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4))) - 32;
            const s0: i8 = @bitCast(sc_p[is + 0]);
            const s2: i8 = @bitCast(sc_p[is + 2]);
            const s4: i8 = @bitCast(sc_p[is + 4]);
            const s6: i8 = @bitCast(sc_p[is + 6]);
            dst[n + l + 0] = d * @as(f32, @floatFromInt(s0)) * @as(f32, @floatFromInt(q1));
            dst[n + l + 32] = d * @as(f32, @floatFromInt(s2)) * @as(f32, @floatFromInt(q2));
            dst[n + l + 64] = d * @as(f32, @floatFromInt(s4)) * @as(f32, @floatFromInt(q3));
            dst[n + l + 96] = d * @as(f32, @floatFromInt(s6)) * @as(f32, @floatFromInt(q4));
        }
    }
}

fn dequantSingleBlock(gt: GgmlType, src: []const u8, dst: []f32) void {
    switch (gt) {
        .f32 => dst[0] = @bitCast(std.mem.readInt(u32, src[0..4], .little)),
        .f16 => dst[0] = readF16AsF32(src[0..2]),
        .bf16 => dst[0] = @bitCast(@as(u32, std.mem.readInt(u16, src[0..2], .little)) << 16),
        .q4_0 => dequantQ4_0Block(src[0..18], dst[0..32]),
        .q4_1 => dequantQ4_1Block(src[0..20], dst[0..32]),
        .q5_0 => dequantQ5_0Block(src[0..22], dst[0..32]),
        .q5_1 => dequantQ5_1Block(src[0..24], dst[0..32]),
        .q8_0 => dequantQ8_0Block(src[0..34], dst[0..32]),
        .q4_k => dequantQ4_KBlock(src[0..144], dst[0..256]),
        .q5_k => dequantQ5_KBlock(src[0..176], dst[0..256]),
        .q6_k => dequantQ6_KBlock(src[0..210], dst[0..256]),
        _ => unreachable,
    }
}

fn dequantBlocksToF32(gt: GgmlType, src: []const u8, dst: []f32) void {
    switch (gt) {
        .f32 => {
            for (0..dst.len) |i| {
                dst[i] = @bitCast(std.mem.readInt(u32, src[i * 4 ..][0..4], .little));
            }
        },
        .f16 => {
            for (0..dst.len) |i| {
                dst[i] = readF16AsF32(src[i * 2 ..][0..2]);
            }
        },
        .bf16 => {
            for (0..dst.len) |i| {
                dst[i] = @bitCast(@as(u32, std.mem.readInt(u16, src[i * 2 ..][0..2], .little)) << 16);
            }
        },
        .q4_0 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 18;
            }) dequantQ4_0Block(src[bi..][0..18], dst[i..][0..32]);
        },
        .q4_1 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 20;
            }) dequantQ4_1Block(src[bi..][0..20], dst[i..][0..32]);
        },
        .q5_0 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 22;
            }) dequantQ5_0Block(src[bi..][0..22], dst[i..][0..32]);
        },
        .q5_1 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 24;
            }) dequantQ5_1Block(src[bi..][0..24], dst[i..][0..32]);
        },
        .q8_0 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 34;
            }) dequantQ8_0Block(src[bi..][0..34], dst[i..][0..32]);
        },
        .q4_k => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 256;
                bi += 144;
            }) dequantQ4_KBlock(src[bi..][0..144], dst[i..][0..256]);
        },
        .q5_k => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 256;
                bi += 176;
            }) dequantQ5_KBlock(src[bi..][0..176], dst[i..][0..256]);
        },
        .q6_k => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 256;
                bi += 210;
            }) dequantQ6_KBlock(src[bi..][0..210], dst[i..][0..256]);
        },
        _ => unreachable,
    }
}

fn packGroup64(vals: *const [64]f32, hdr_dst: *[4]u8, pay_dst: *[32]u8) void {
    var vmin: f32 = vals[0];
    var vmax: f32 = vals[0];
    for (vals[1..]) |v| {
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const raw_scale = (vmax - vmin) / 15.0;
    const sc_h: f16 = if (raw_scale < 1e-12)
        0.0
    else
        @floatCast(std.math.clamp(raw_scale, 0.0, 65504.0));
    const bi_h: f16 = @floatCast(std.math.clamp(vmin, -65504.0, 65504.0));
    const s_f: f32 = @floatCast(sc_h);
    const b_f: f32 = @floatCast(bi_h);

    const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
    std.mem.writeInt(u32, hdr_dst, hdr, .little);

    if (s_f <= 0.0) {
        @memset(pay_dst, 0);
        return;
    }

    const inv_s: f32 = 1.0 / s_f;
    for (0..8) |wi| {
        var word: u32 = 0;
        inline for (0..8) |ni| {
            const w = vals[wi * 8 + ni];
            const q: u32 = @intFromFloat(@round(std.math.clamp((w - b_f) * inv_s, 0.0, 15.0)));
            word |= (q & 0xF) << @intCast(ni * 4);
        }
        std.mem.writeInt(u32, pay_dst[wi * 4 ..][0..4], word, .little);
    }
}

fn packQk4_256Tile(vals: *const [256]f32, dst: *[QK4_256_TILE_BYTES]u8) void {
    inline for (0..4) |sub| {
        packGroup64(
            vals[sub * 64 ..][0..64],
            dst[sub * 4 ..][0..4],
            dst[QK4_256_HEADER_BYTES + sub * 32 ..][0..32],
        );
    }
}

fn packQk4_128Tile(vals: *const [128]f32, dst: *[QK4_128_TILE_BYTES]u8) void {
    inline for (0..2) |sub| {
        packGroup64(
            vals[sub * 64 ..][0..64],
            dst[sub * 4 ..][0..4],
            dst[QK4_128_HEADER_BYTES + sub * 32 ..][0..32],
        );
    }
}

pub fn fwht128InPlace(v: *[128]f32) void {
    const V4 = @Vector(4, f32);
    comptime var step: usize = 1;
    inline while (step < 4) : (step *= 2) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    inline while (step < 128) : (step *= 2) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            var j: usize = 0;
            while (j < step) : (j += 4) {
                const a: V4 = v[i + j ..][0..4].*;
                const b: V4 = v[i + j + step ..][0..4].*;
                v[i + j ..][0..4].* = a + b;
                v[i + j + step ..][0..4].* = a - b;
            }
        }
    }
    const vscale: V4 = @splat(0.08838834764831845);
    var k: usize = 0;
    while (k < 128) : (k += 4) {
        const x: V4 = v[k..][0..4].*;
        v[k..][0..4].* = x * vscale;
    }
}

fn packChunk32Qk3(q: *const [32]u32, dst: *[12]u8) void {
    var w0: u32 = (q[30] & 3) << 30;
    var w1: u32 = (q[31] & 3) << 30;
    var w2: u32 = (((q[30] >> 2) & 1) << 30) | (((q[31] >> 2) & 1) << 31);
    inline for (0..10) |i| {
        const sh: u5 = @intCast(3 * i);
        w0 |= (q[i] & 7) << sh;
        w1 |= (q[10 + i] & 7) << sh;
        w2 |= (q[20 + i] & 7) << sh;
    }
    std.mem.writeInt(u32, dst[0..4], w0, .little);
    std.mem.writeInt(u32, dst[4..8], w1, .little);
    std.mem.writeInt(u32, dst[8..12], w2, .little);
}

fn packGroup64Qk3(vals: *const [64]f32, sub_dst: *[QK3_128_SUBBLOCK_BYTES]u8) void {
    const V4 = @Vector(4, f32);
    const V4U = @Vector(4, u32);
    const vzero: V4 = @splat(0.0);
    const vseven: V4 = @splat(7.0);

    var vmin_v: V4 = vals[0..4].*;
    var vmax_v: V4 = vmin_v;
    var vsum_w: V4 = vmin_v;
    var vsum_ww: V4 = vmin_v * vmin_v;
    var idx: usize = 4;
    while (idx < 64) : (idx += 4) {
        const wv: V4 = vals[idx..][0..4].*;
        vmin_v = @min(vmin_v, wv);
        vmax_v = @max(vmax_v, wv);
        vsum_w += wv;
        vsum_ww += wv * wv;
    }
    const vmin: f32 = @reduce(.Min, vmin_v);
    const vmax: f32 = @reduce(.Max, vmax_v);
    const sum_w: f32 = @reduce(.Add, vsum_w);
    const sum_ww: f32 = @reduce(.Add, vsum_ww);

    const raw_scale = (vmax - vmin) / 7.0;
    if (raw_scale < 1e-12) {
        const sc_h: f16 = 0.0;
        const bi_h: f16 = @floatCast(std.math.clamp(vmin, -65504.0, 65504.0));
        const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
        std.mem.writeInt(u32, sub_dst[0..4], hdr, .little);
        @memset(sub_dst[4..28], 0);
        return;
    }

    // Fast 2-clip LSQ refit with analytical O(1) MSE keeps SNR >= 15.3 dB at minimal CPU cost.
    const mu: f32 = sum_w * (1.0 / 64.0);
    const mid: f32 = 0.5 * (vmin + vmax);
    const half0: f32 = 0.5 * (vmax - vmin);

    var best_mse: f32 = std.math.inf(f32);
    var best_sc_h: f16 = @floatCast(std.math.clamp(raw_scale, 0.0, 65504.0));
    var best_bi_h: f16 = @floatCast(std.math.clamp(vmin, -65504.0, 65504.0));

    const clip_fracs = [_]f32{ 0.92, 0.78 };
    for (clip_fracs) |cf| {
        const c_half = half0 * cf;
        const s0 = (2.0 * c_half) / 7.0;
        if (s0 <= 1e-12) continue;
        const b0 = mid - c_half;
        const vb0: V4 = @splat(b0);
        const vinv0: V4 = @splat(1.0 / s0);

        var vsq: V4 = vzero;
        var vsqq: V4 = vzero;
        var vsqw: V4 = vzero;
        var k: usize = 0;
        while (k < 64) : (k += 4) {
            const wv: V4 = vals[k..][0..4].*;
            const qv = @round(@min(@max((wv - vb0) * vinv0, vzero), vseven));
            vsq += qv;
            vsqq += qv * qv;
            vsqw += qv * wv;
        }
        const sum_q: f32 = @reduce(.Add, vsq);
        const sum_qq: f32 = @reduce(.Add, vsqq);
        const sum_qw: f32 = @reduce(.Add, vsqw);
        const qm = sum_q * (1.0 / 64.0);
        const den = sum_qq - 64.0 * qm * qm;

        var sc_h: f16 = @floatCast(std.math.clamp(s0, 0.0, 65504.0));
        var bi_h: f16 = @floatCast(std.math.clamp(b0, -65504.0, 65504.0));
        if (den > 1e-6) {
            const num = sum_qw - 64.0 * qm * mu;
            const s2_h: f16 = @floatCast(std.math.clamp(num / den, 0.0, 65504.0));
            const s2_f: f32 = @floatCast(s2_h);
            if (s2_f > 0.0) {
                sc_h = s2_h;
                bi_h = @floatCast(std.math.clamp(mu - s2_f * qm, -65504.0, 65504.0));
            }
        }
        const s_f: f32 = @floatCast(sc_h);
        const b_f: f32 = @floatCast(bi_h);
        const mse = sum_ww + s_f * s_f * sum_qq + 64.0 * b_f * b_f + 2.0 * s_f * b_f * sum_q - 2.0 * s_f * sum_qw - 2.0 * b_f * sum_w;
        if (mse < best_mse) {
            best_mse = mse;
            best_sc_h = sc_h;
            best_bi_h = bi_h;
        }
    }

    const s_f: f32 = @floatCast(best_sc_h);
    const b_f: f32 = @floatCast(best_bi_h);
    const hdr: u32 = @as(u32, @as(u16, @bitCast(best_sc_h))) | (@as(u32, @as(u16, @bitCast(best_bi_h))) << 16);
    std.mem.writeInt(u32, sub_dst[0..4], hdr, .little);

    if (s_f <= 0.0) {
        @memset(sub_dst[4..28], 0);
        return;
    }

    const vb: V4 = @splat(b_f);
    const vinv: V4 = @splat(1.0 / s_f);
    var q_all: [64]u32 = undefined;
    var k: usize = 0;
    while (k < 64) : (k += 4) {
        const wv: V4 = vals[k..][0..4].*;
        const qv = @round(@min(@max((wv - vb) * vinv, vzero), vseven));
        const qi: V4U = @intFromFloat(qv);
        q_all[k..][0..4].* = qi;
    }
    packChunk32Qk3(q_all[0..32], sub_dst[4..16]);
    packChunk32Qk3(q_all[32..64], sub_dst[16..28]);
}

fn packQk3_128Tile(vals: *[128]f32, dst: *[QK3_128_TILE_BYTES]u8) void {
    fwht128InPlace(vals);
    packGroup64Qk3(vals[0..64], dst[0..28]);
    packGroup64Qk3(vals[64..128], dst[28..56]);
}

const PackMode = enum {
    qk4_256,
    qk4_128,
    qk3_128,

    fn tileElems(comptime self: PackMode) u32 {
        return switch (self) {
            .qk4_256 => QK4_256_TILE_ELEMS,
            .qk4_128 => QK4_128_TILE_ELEMS,
            .qk3_128 => QK3_128_TILE_ELEMS,
        };
    }

    fn tileBytes(comptime self: PackMode) u32 {
        return switch (self) {
            .qk4_256 => QK4_256_TILE_BYTES,
            .qk4_128 => QK4_128_TILE_BYTES,
            .qk3_128 => QK3_128_TILE_BYTES,
        };
    }
};

const RepackWorkerCtx = struct {
    ggml_type: GgmlType,
    raw: []const u8,
    dst: []u8,
    k: usize,
    row_raw_bytes: usize,
    row_dst_bytes: usize,
    row_start: usize,
    row_end: usize,
};

fn repackWorkerEntry(comptime mode: PackMode) fn (RepackWorkerCtx) void {
    return struct {
        fn run(ctx: RepackWorkerCtx) void {
            repackRowsDispatch(mode, ctx);
        }
    }.run;
}

fn repackRowsDispatch(comptime mode: PackMode, ctx: RepackWorkerCtx) void {
    switch (ctx.ggml_type) {
        .f32 => repackTypedRows(.f32, mode, ctx),
        .f16 => repackTypedRows(.f16, mode, ctx),
        .bf16 => repackTypedRows(.bf16, mode, ctx),
        .q4_0 => repackTypedRows(.q4_0, mode, ctx),
        .q4_1 => repackTypedRows(.q4_1, mode, ctx),
        .q5_0 => repackTypedRows(.q5_0, mode, ctx),
        .q5_1 => repackTypedRows(.q5_1, mode, ctx),
        .q8_0 => repackTypedRows(.q8_0, mode, ctx),
        .q4_k => repackTypedRows(.q4_k, mode, ctx),
        .q5_k => repackTypedRows(.q5_k, mode, ctx),
        .q6_k => repackTypedRows(.q6_k, mode, ctx),
        _ => unreachable,
    }
}

fn repackTypedRows(
    comptime gt: GgmlType,
    comptime mode: PackMode,
    ctx: RepackWorkerCtx,
) void {
    const blk_elems: usize = comptime @intCast(gt.blockElems().?);
    const blk_bytes: usize = comptime @intCast(gt.blockBytes().?);
    const tile_bytes: usize = comptime mode.tileBytes();

    if (comptime mode == .qk4_256) {
        const tiles_per_row = ctx.k / QK4_256_TILE_ELEMS;
        const tile_raw_bytes: usize = comptime (QK4_256_TILE_ELEMS / blk_elems) * blk_bytes;
        var vals: [256]f32 = undefined;
        for (ctx.row_start..ctx.row_end) |r| {
            const row_raw = ctx.raw[r * ctx.row_raw_bytes ..][0..ctx.row_raw_bytes];
            const row_dst = ctx.dst[r * ctx.row_dst_bytes ..][0..ctx.row_dst_bytes];
            for (0..tiles_per_row) |ti| {
                dequantBlocksToF32(gt, row_raw[ti * tile_raw_bytes ..][0..tile_raw_bytes], &vals);
                packQk4_256Tile(&vals, row_dst[ti * tile_bytes ..][0..QK4_256_TILE_BYTES]);
            }
        }
    } else if (comptime blk_elems <= 128) {
        const tiles_per_row = ctx.k / 128;
        const tile_raw_bytes: usize = comptime (128 / blk_elems) * blk_bytes;
        var vals: [128]f32 = undefined;
        for (ctx.row_start..ctx.row_end) |r| {
            const row_raw = ctx.raw[r * ctx.row_raw_bytes ..][0..ctx.row_raw_bytes];
            const row_dst = ctx.dst[r * ctx.row_dst_bytes ..][0..ctx.row_dst_bytes];
            for (0..tiles_per_row) |ti| {
                dequantBlocksToF32(gt, row_raw[ti * tile_raw_bytes ..][0..tile_raw_bytes], &vals);
                if (comptime mode == .qk4_128) {
                    packQk4_128Tile(&vals, row_dst[ti * tile_bytes ..][0..QK4_128_TILE_BYTES]);
                } else {
                    packQk3_128Tile(&vals, row_dst[ti * tile_bytes ..][0..QK3_128_TILE_BYTES]);
                }
            }
        }
    } else {
        // K-quant block covers 256 weights = 2 consecutive 128-element tiles.
        const blocks_per_row = ctx.k / 256;
        var vals: [256]f32 = undefined;
        for (ctx.row_start..ctx.row_end) |r| {
            const row_raw = ctx.raw[r * ctx.row_raw_bytes ..][0..ctx.row_raw_bytes];
            const row_dst = ctx.dst[r * ctx.row_dst_bytes ..][0..ctx.row_dst_bytes];
            for (0..blocks_per_row) |bi| {
                dequantBlocksToF32(gt, row_raw[bi * blk_bytes ..][0..blk_bytes], &vals);
                if (comptime mode == .qk4_128) {
                    packQk4_128Tile(vals[0..128], row_dst[(bi * 2) * tile_bytes ..][0..QK4_128_TILE_BYTES]);
                    packQk4_128Tile(vals[128..256], row_dst[(bi * 2 + 1) * tile_bytes ..][0..QK4_128_TILE_BYTES]);
                } else {
                    packQk3_128Tile(vals[0..128], row_dst[(bi * 2) * tile_bytes ..][0..QK3_128_TILE_BYTES]);
                    packQk3_128Tile(vals[128..256], row_dst[(bi * 2 + 1) * tile_bytes ..][0..QK3_128_TILE_BYTES]);
                }
            }
        }
    }
}

fn dequantQk3_128TileForTest(tile: *const [QK3_128_TILE_BYTES]u8, out: *[128]f32) void {
    var v4s: [4][4]u32 = undefined;
    for (0..4) |c| {
        const chunk_off = (c >> 1) * QK3_128_SUBBLOCK_BYTES + (c & 1) * 12;
        for (0..4) |wi| {
            v4s[c][wi] = std.mem.readInt(u32, tile[chunk_off + wi * 4 ..][0..4], .little);
        }
    }
    for (0..4) |c| {
        const hdr = v4s[c & ~@as(usize, 1)][0];
        const sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr)))));
        const bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr >> 16)))));
        const w0 = v4s[c][1];
        const w1 = v4s[c][2];
        const w2 = v4s[c][3];
        const base = c * 32;
        for (0..10) |i| {
            const sh: u5 = @intCast(3 * i);
            out[base + i] = sc * @as(f32, @floatFromInt((w0 >> sh) & 7)) + bi;
            out[base + 10 + i] = sc * @as(f32, @floatFromInt((w1 >> sh) & 7)) + bi;
            out[base + 20 + i] = sc * @as(f32, @floatFromInt((w2 >> sh) & 7)) + bi;
        }
        const q30: u32 = (w0 >> 30) | ((w2 >> 28) & 4);
        const q31: u32 = (w1 >> 30) | ((w2 >> 29) & 4);
        out[base + 30] = sc * @as(f32, @floatFromInt(q30)) + bi;
        out[base + 31] = sc * @as(f32, @floatFromInt(q31)) + bi;
    }
}

fn dequantQk4_256TileForTest(tile: *const [QK4_256_TILE_BYTES]u8, out: *[256]f32) void {
    for (0..4) |sub| {
        const hdr = std.mem.readInt(u32, tile[sub * 4 ..][0..4], .little);
        const sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr)))));
        const bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr >> 16)))));
        for (0..8) |wi| {
            const word = std.mem.readInt(u32, tile[QK4_256_HEADER_BYTES + (sub * 8 + wi) * 4 ..][0..4], .little);
            for (0..8) |ni| {
                const q: u32 = (word >> @intCast(ni * 4)) & 0xF;
                out[sub * 64 + wi * 8 + ni] = sc * @as(f32, @floatFromInt(q)) + bi;
            }
        }
    }
}

fn dequantQk4_128TileForTest(tile: *const [QK4_128_TILE_BYTES]u8, out: *[128]f32) void {
    for (0..2) |sub| {
        const hdr = std.mem.readInt(u32, tile[sub * 4 ..][0..4], .little);
        const sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr)))));
        const bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr >> 16)))));
        for (0..8) |wi| {
            const word = std.mem.readInt(u32, tile[QK4_128_HEADER_BYTES + (sub * 8 + wi) * 4 ..][0..4], .little);
            for (0..8) |ni| {
                const q: u32 = (word >> @intCast(ni * 4)) & 0xF;
                out[sub * 64 + wi * 8 + ni] = sc * @as(f32, @floatFromInt(q)) + bi;
            }
        }
    }
}

const TestWriter = struct {
    a: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,

    fn deinit(self: *TestWriter) void {
        self.buf.deinit(self.a);
    }

    fn writeBytes(self: *TestWriter, bytes: []const u8) !void {
        try self.buf.appendSlice(self.a, bytes);
    }

    fn writeInt(self: *TestWriter, comptime T: type, v: T) !void {
        var tmp: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &tmp, v, .little);
        try self.buf.appendSlice(self.a, &tmp);
    }

    fn writeStr(self: *TestWriter, s: []const u8) !void {
        try self.writeInt(u64, s.len);
        try self.writeBytes(s);
    }

    fn alignTo(self: *TestWriter, al: usize) !void {
        const rem = self.buf.items.len % al;
        if (rem != 0) {
            const pad = al - rem;
            for (0..pad) |_| try self.buf.append(self.a, 0);
        }
    }
};

fn testWriteFile(a: std.mem.Allocator, path: []const u8, bytes: []const u8) !void {
    const zpath = try a.dupeSentinel(u8, path, 0);
    defer a.free(zpath);
    if (comptime is_windows) {
        const w = struct {
            const GENERIC_WRITE: u32 = 0x40000000;
            const CREATE_ALWAYS: u32 = 2;
            extern "kernel32" fn CreateFileA([*:0]const u8, u32, u32, ?*anyopaque, u32, u32, ?win.HANDLE) callconv(.winapi) win.HANDLE;
            extern "kernel32" fn WriteFile(win.HANDLE, [*]const u8, u32, *u32, ?*anyopaque) callconv(.winapi) i32;
        };
        const h = w.CreateFileA(zpath.ptr, w.GENERIC_WRITE, 0, null, w.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
        if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.IoFailed;
        defer _ = win.CloseHandle(h);
        var off: usize = 0;
        while (off < bytes.len) {
            const chunk: u32 = @intCast(@min(bytes.len - off, MAX_STREAM_CHUNK));
            var wrote: u32 = 0;
            if (w.WriteFile(h, bytes.ptr + off, chunk, &wrote, null) == 0 or wrote == 0) return error.IoFailed;
            off += wrote;
        }
    } else {
        const p = struct {
            const O_WRONLY: c_int = 1;
            const O_CREAT: c_int = if (builtin.os.tag == .macos) 0x0200 else 0o100;
            const O_TRUNC: c_int = if (builtin.os.tag == .macos) 0x0400 else 0o1000;
            extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
        };
        const fd = posix.open(zpath.ptr, p.O_WRONLY | p.O_CREAT | p.O_TRUNC, @as(c_uint, 0o644));
        if (fd < 0) return error.IoFailed;
        defer _ = posix.close(fd);
        var off: usize = 0;
        while (off < bytes.len) {
            const n = p.write(fd, bytes.ptr + off, bytes.len - off);
            if (n <= 0) return error.IoFailed;
            off += @intCast(n);
        }
    }
}

fn testDeleteFile(a: std.mem.Allocator, path: []const u8) void {
    const zpath = a.dupeSentinel(u8, path, 0) catch return;
    defer a.free(zpath);
    if (comptime is_windows) {
        const w = struct {
            extern "kernel32" fn DeleteFileA([*:0]const u8) callconv(.winapi) i32;
        };
        _ = w.DeleteFileA(zpath.ptr);
    } else {
        const p = struct {
            extern "c" fn unlink([*:0]const u8) c_int;
        };
        _ = p.unlink(zpath.ptr);
    }
}

test "isGgufPath and QK4 size helpers" {
    try std.testing.expect(isGgufPath("Inkling-2-Mini-Q4_K_M.gguf"));
    try std.testing.expect(isGgufPath("MODEL.GGUF"));
    try std.testing.expect(isGgufPath("/tmp/a.GgUf"));
    try std.testing.expect(!isGgufPath(".ggu"));
    try std.testing.expect(!isGgufPath("model.safetensors"));
    try std.testing.expectEqual(@as(usize, 1), FORMAT_QK4_128);
    try std.testing.expectEqual(@as(usize, 128), QK4_128_TILE_ELEMS);
    try std.testing.expectEqual(@as(usize, 72), QK4_128_TILE_BYTES);
    try std.testing.expectEqual(@as(usize, 2304 * 9 * 72), qk4_128ByteSize(2304, 1152));
    try std.testing.expectEqual(@as(usize, 2304 * 9 * 144), qk4_256ByteSize(2304, 2304));
}

test "GGML exact block dequantizers" {
    // Q4_0: d=0.5, qs[j] has lo=j%16, hi=(15-j)%16.
    var q4_0_blk: [18]u8 = undefined;
    std.mem.writeInt(u16, q4_0_blk[0..2], f32ToF16Bits(0.5), .little);
    for (0..16) |j| {
        q4_0_blk[2 + j] = @as(u8, @intCast(j)) | (@as(u8, @intCast(15 - j)) << 4);
    }
    var out32: [32]f32 = undefined;
    dequantQ4_0Block(&q4_0_blk, &out32);
    for (0..16) |j| {
        try std.testing.expectApproxEqAbs((@as(f32, @floatFromInt(@as(i32, @intCast(j)) - 8))) * 0.5, out32[j], 1e-6);
        try std.testing.expectApproxEqAbs((@as(f32, @floatFromInt(@as(i32, @intCast(15 - j)) - 8))) * 0.5, out32[j + 16], 1e-6);
    }

    // Q4_1: d=0.25, m=-1.5.
    var q4_1_blk: [20]u8 = undefined;
    std.mem.writeInt(u16, q4_1_blk[0..2], f32ToF16Bits(0.25), .little);
    std.mem.writeInt(u16, q4_1_blk[2..4], f32ToF16Bits(-1.5), .little);
    for (0..16) |j| q4_1_blk[4 + j] = @as(u8, @intCast(j)) | (@as(u8, @intCast((j + 3) & 0xF)) << 4);
    dequantQ4_1Block(&q4_1_blk, &out32);
    for (0..16) |j| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(j)) * 0.25 - 1.5, out32[j], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt((j + 3) & 0xF)) * 0.25 - 1.5, out32[j + 16], 1e-6);
    }

    // Q5_0: d=0.5, qh toggles high bit on odd lo and even hi.
    var q5_0_blk: [22]u8 = undefined;
    std.mem.writeInt(u16, q5_0_blk[0..2], f32ToF16Bits(0.5), .little);
    const qh5: u32 = 0x5555_AAAA;
    std.mem.writeInt(u32, q5_0_blk[2..6], qh5, .little);
    for (0..16) |j| q5_0_blk[6 + j] = @as(u8, @intCast(j)) | (@as(u8, @intCast(15 - j)) << 4);
    dequantQ5_0Block(&q5_0_blk, &out32);
    for (0..16) |j| {
        const q0: i32 = @intCast(j | (((qh5 >> @intCast(j)) & 1) << 4));
        const q1: i32 = @intCast((15 - j) | (((qh5 >> @intCast(j + 16)) & 1) << 4));
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(q0 - 16)) * 0.5, out32[j], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(q1 - 16)) * 0.5, out32[j + 16], 1e-6);
    }

    // Q5_1: d=0.25, m=2.0.
    var q5_1_blk: [24]u8 = undefined;
    std.mem.writeInt(u16, q5_1_blk[0..2], f32ToF16Bits(0.25), .little);
    std.mem.writeInt(u16, q5_1_blk[2..4], f32ToF16Bits(2.0), .little);
    std.mem.writeInt(u32, q5_1_blk[4..8], qh5, .little);
    for (0..16) |j| q5_1_blk[8 + j] = @as(u8, @intCast(j)) | (@as(u8, @intCast(15 - j)) << 4);
    dequantQ5_1Block(&q5_1_blk, &out32);
    for (0..16) |j| {
        const q0: u32 = @intCast(j | (((qh5 >> @intCast(j)) & 1) << 4));
        const q1: u32 = @intCast((15 - j) | (((qh5 >> @intCast(j + 16)) & 1) << 4));
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(q0)) * 0.25 + 2.0, out32[j], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(q1)) * 0.25 + 2.0, out32[j + 16], 1e-6);
    }

    // Q8_0: d=0.125, signed i8 weights -16..15.
    var q8_0_blk: [34]u8 = undefined;
    std.mem.writeInt(u16, q8_0_blk[0..2], f32ToF16Bits(0.125), .little);
    for (0..32) |j| q8_0_blk[2 + j] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(j)) - 16)));
    dequantQ8_0Block(&q8_0_blk, &out32);
    for (0..32) |j| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(@as(i32, @intCast(j)) - 16)) * 0.125, out32[j], 1e-6);
    }

    // Q4_K: test all 8 sub-scales including 6-bit packed high scales (j=4..7).
    var q4_k_blk: [144]u8 = @splat(0);
    std.mem.writeInt(u16, q4_k_blk[0..2], f32ToF16Bits(0.5), .little);
    std.mem.writeInt(u16, q4_k_blk[2..4], f32ToF16Bits(0.25), .little);
    const sc8 = [8]u8{ 3, 7, 11, 15, 21, 35, 49, 62 };
    const m8 = [8]u8{ 2, 4, 6, 8, 19, 33, 47, 61 };
    for (0..4) |j| {
        q4_k_blk[4 + j] = (sc8[j] & 63) | ((sc8[j + 4] >> 4) << 6);
        q4_k_blk[4 + j + 4] = (m8[j] & 63) | ((m8[j + 4] >> 4) << 6);
        q4_k_blk[4 + j + 8] = (sc8[j + 4] & 0x0F) | ((m8[j + 4] & 0x0F) << 4);
    }
    for (0..128) |i| {
        q4_k_blk[16 + i] = @as(u8, @intCast(i & 0x0F)) | (@as(u8, @intCast((i + 5) & 0x0F)) << 4);
    }
    var out256: [256]f32 = undefined;
    dequantQ4_KBlock(&q4_k_blk, &out256);
    for (0..4) |chunk| {
        const d1 = 0.5 * @as(f32, @floatFromInt(sc8[chunk * 2]));
        const mm1 = 0.25 * @as(f32, @floatFromInt(m8[chunk * 2]));
        const d2 = 0.5 * @as(f32, @floatFromInt(sc8[chunk * 2 + 1]));
        const mm2 = 0.25 * @as(f32, @floatFromInt(m8[chunk * 2 + 1]));
        for (0..32) |l| {
            const idx = chunk * 32 + l;
            const lo = idx & 0x0F;
            const hi = (idx + 5) & 0x0F;
            try std.testing.expectApproxEqAbs(d1 * @as(f32, @floatFromInt(lo)) - mm1, out256[chunk * 64 + l], 1e-5);
            try std.testing.expectApproxEqAbs(d2 * @as(f32, @floatFromInt(hi)) - mm2, out256[chunk * 64 + 32 + l], 1e-5);
        }
    }

    // Q5_K: reuse exact scale packing and verify 5th high bit from qh.
    var q5_k_blk: [176]u8 = @splat(0);
    std.mem.writeInt(u16, q5_k_blk[0..2], f32ToF16Bits(0.5), .little);
    std.mem.writeInt(u16, q5_k_blk[2..4], f32ToF16Bits(0.25), .little);
    @memcpy(q5_k_blk[4..16], q4_k_blk[4..16]);
    for (0..32) |l| q5_k_blk[16 + l] = @truncate(l * 37 + 11);
    @memcpy(q5_k_blk[48..176], q4_k_blk[16..144]);
    dequantQ5_KBlock(&q5_k_blk, &out256);
    for (0..4) |chunk| {
        const d1 = 0.5 * @as(f32, @floatFromInt(sc8[chunk * 2]));
        const mm1 = 0.25 * @as(f32, @floatFromInt(m8[chunk * 2]));
        const d2 = 0.5 * @as(f32, @floatFromInt(sc8[chunk * 2 + 1]));
        const mm2 = 0.25 * @as(f32, @floatFromInt(m8[chunk * 2 + 1]));
        const mask_lo: u8 = @as(u8, 1) << @intCast(chunk * 2);
        const mask_hi: u8 = @as(u8, 2) << @intCast(chunk * 2);
        for (0..32) |l| {
            const idx = chunk * 32 + l;
            const lo = (idx & 0x0F) + (if ((q5_k_blk[16 + l] & mask_lo) != 0) @as(usize, 16) else 0);
            const hi = ((idx + 5) & 0x0F) + (if ((q5_k_blk[16 + l] & mask_hi) != 0) @as(usize, 16) else 0);
            try std.testing.expectApproxEqAbs(d1 * @as(f32, @floatFromInt(lo)) - mm1, out256[chunk * 64 + l], 1e-5);
            try std.testing.expectApproxEqAbs(d2 * @as(f32, @floatFromInt(hi)) - mm2, out256[chunk * 64 + 32 + l], 1e-5);
        }
    }

    // Q6_K: signed i8 scales, 2 halves, 2-bit high bits in qh, d at offset 208.
    var q6_k_blk: [210]u8 = @splat(0);
    for (0..128) |i| q6_k_blk[i] = @truncate((i * 13 + 7) & 0xFF);
    for (0..64) |i| q6_k_blk[128 + i] = @truncate((i * 29 + 3) & 0xFF);
    for (0..16) |i| q6_k_blk[192 + i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i)) - 8)));
    std.mem.writeInt(u16, q6_k_blk[208..210], f32ToF16Bits(0.25), .little);
    dequantQ6_KBlock(&q6_k_blk, &out256);
    for (0..2) |half| {
        const ql_p = q6_k_blk[half * 64 ..][0..64];
        const qh_p = q6_k_blk[128 + half * 32 ..][0..32];
        const sc_p = q6_k_blk[192 + half * 8 ..][0..8];
        for (0..32) |l| {
            const is = l / 16;
            const q1: i32 = @as(i32, @intCast((ql_p[l] & 0x0F) | (((qh_p[l] >> 0) & 3) << 4))) - 32;
            const q2: i32 = @as(i32, @intCast((ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4))) - 32;
            const q3: i32 = @as(i32, @intCast((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4))) - 32;
            const q4: i32 = @as(i32, @intCast((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4))) - 32;
            const e0 = 0.25 * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 0])))) * @as(f32, @floatFromInt(q1));
            const e1 = 0.25 * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 2])))) * @as(f32, @floatFromInt(q2));
            const e2 = 0.25 * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 4])))) * @as(f32, @floatFromInt(q3));
            const e3 = 0.25 * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 6])))) * @as(f32, @floatFromInt(q4));
            try std.testing.expectApproxEqAbs(e0, out256[half * 128 + l + 0], 1e-5);
            try std.testing.expectApproxEqAbs(e1, out256[half * 128 + l + 32], 1e-5);
            try std.testing.expectApproxEqAbs(e2, out256[half * 128 + l + 64], 1e-5);
            try std.testing.expectApproxEqAbs(e3, out256[half * 128 + l + 96], 1e-5);
        }
    }
}

test "QK4_256 and QK4_128 group-64 packing round-trip" {
    var vals256: [256]f32 = undefined;
    // Sub-group 0: constant value to test zero-scale guard.
    for (0..64) |i| vals256[i] = -3.25;
    // Sub-groups 1..3: exact multiples of 0.125 spanning 15 steps so quantization is exact.
    for (0..64) |i| vals256[64 + i] = -2.0 + @as(f32, @floatFromInt(i % 16)) * 0.25;
    for (0..64) |i| vals256[128 + i] = 1.0 + @as(f32, @floatFromInt((i * 3) % 16)) * 0.5;
    for (0..64) |i| vals256[192 + i] = -0.5 + @as(f32, @floatFromInt(15 - (i % 16))) * 0.125;

    var tile256: [QK4_256_TILE_BYTES]u8 = undefined;
    packQk4_256Tile(&vals256, &tile256);
    var rec256: [256]f32 = undefined;
    dequantQk4_256TileForTest(&tile256, &rec256);
    for (0..256) |i| {
        try std.testing.expectApproxEqAbs(vals256[i], rec256[i], 1e-3);
    }

    var tile128: [QK4_128_TILE_BYTES]u8 = undefined;
    packQk4_128Tile(vals256[64..192], &tile128);
    var rec128: [128]f32 = undefined;
    dequantQk4_128TileForTest(&tile128, &rec128);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(vals256[64 + i], rec128[i], 1e-3);
    }
}

test "GGUF v3 end-to-end streaming parser, tokenizer, dequant, and multi-threaded QK4 packing" {
    const a = std.testing.allocator;
    const path = "/tmp/vulkan_tf_gguf_v3_test.gguf";
    defer testDeleteFile(a, path);

    var w = TestWriter{ .a = a };
    defer w.deinit();

    // Header: GGUF v3, 7 tensors, 14 metadata KVs.
    try w.writeBytes("GGUF");
    try w.writeInt(u32, 3);
    try w.writeInt(u64, 7);
    try w.writeInt(u64, 14);

    // 1. general.architecture (string)
    try w.writeStr("general.architecture");
    try w.writeInt(u32, @backingInt(GgufValType.string));
    try w.writeStr("inkling2_loop");

    // 2. general.alignment (u32 = 64)
    try w.writeStr("general.alignment");
    try w.writeInt(u32, @backingInt(GgufValType.uint32));
    try w.writeInt(u32, 64);

    // 3. i32 metadata
    try w.writeStr("inkling2_loop.signed_val");
    try w.writeInt(u32, @backingInt(GgufValType.int32));
    try w.writeInt(i32, -42);

    // 4. f32 metadata
    try w.writeStr("inkling2_loop.attention.layer_norm_rms_epsilon");
    try w.writeInt(u32, @backingInt(GgufValType.float32));
    try w.writeInt(u32, @bitCast(@as(f32, 1e-6)));

    // 5. bool metadata
    try w.writeStr("inkling2_loop.loop.varying");
    try w.writeInt(u32, @backingInt(GgufValType.bool_));
    try w.writeInt(u8, 0);

    // 6. bool array
    try w.writeStr("inkling2_loop.attention.sliding_window_pattern");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.bool_));
    try w.writeInt(u64, 4);
    try w.writeBytes(&.{ 1, 1, 0, 1 });

    // 7. i32 array (verify getU32Array converts cleanly)
    try w.writeStr("inkling2_loop.layer_ids");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.int32));
    try w.writeInt(u64, 3);
    try w.writeInt(i32, 6);
    try w.writeInt(i32, 18);
    try w.writeInt(i32, 24);

    // 8. tokenizer.ggml.tokens (deferred string array)
    try w.writeStr("tokenizer.ggml.tokens");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.string));
    try w.writeInt(u64, 4);
    try w.writeStr("hello");
    try w.writeStr(" world");
    try w.writeStr("<|end_message|>");
    try w.writeStr("<|message_user|>");

    // 9. tokenizer.ggml.token_type (deferred i32 array)
    try w.writeStr("tokenizer.ggml.token_type");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.int32));
    try w.writeInt(u64, 4);
    try w.writeInt(i32, 1);
    try w.writeInt(i32, 1);
    try w.writeInt(i32, 3);
    try w.writeInt(i32, 4);

    // 10. tokenizer.ggml.merges (deferred string array)
    try w.writeStr("tokenizer.ggml.merges");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.string));
    try w.writeInt(u64, 2);
    try w.writeStr("h e");
    try w.writeStr("he llo");

    // 11. tokenizer.ggml.scores (skipped float32 array)
    try w.writeStr("tokenizer.ggml.scores");
    try w.writeInt(u32, @backingInt(GgufValType.array));
    try w.writeInt(u32, @backingInt(GgufValType.float32));
    try w.writeInt(u64, 4);
    for (0..4) |_| try w.writeInt(u32, 0);

    // 12. tokenizer.ggml.eos_token_id
    try w.writeStr("tokenizer.ggml.eos_token_id");
    try w.writeInt(u32, @backingInt(GgufValType.uint32));
    try w.writeInt(u32, 2);

    // 13. tokenizer.ggml.bos_token_id
    try w.writeStr("tokenizer.ggml.bos_token_id");
    try w.writeInt(u32, @backingInt(GgufValType.uint32));
    try w.writeInt(u32, 3);

    // 14. tokenizer.ggml.pre
    try w.writeStr("tokenizer.ggml.pre");
    try w.writeInt(u32, @backingInt(GgufValType.string));
    try w.writeStr("o200k");

    // Prepare 7 synthetic tensor payloads aligned to 64 bytes.
    const t0_len: u64 = 16 * 4;
    const t0_off: u64 = 0;

    // t1: 2D BF16 [256, 80] (triggers multi-threaded packTensorToQk4_256)
    const t1_rows: u64 = 80;
    const t1_len: u64 = t1_rows * 256 * 2;
    const t1_off: u64 = std.mem.alignForward(u64, t0_off + t0_len, 64);

    // t2: 2D Q4_K [256, 2]
    const t2_len: u64 = 2 * 144;
    const t2_off: u64 = std.mem.alignForward(u64, t1_off + t1_len, 64);

    // t3: 2D F16 [256, 3] (for packFusedToQk4_256 with t2!)
    const t3_len: u64 = 3 * 256 * 2;
    const t3_off: u64 = std.mem.alignForward(u64, t2_off + t2_len, 64);

    // t4: 3D Q8_0 [384, 2, 2] (4 total rows, K=384=3*128 for packTensorToQk4_128!)
    const t4_len: u64 = 4 * (384 / 32) * 34;
    const t4_off: u64 = std.mem.alignForward(u64, t3_off + t3_len, 64);

    // t5: 3D Q5_0 [384, 2, 2] (4 total rows, K=384 for packTensorToQk4_128!)
    const t5_len: u64 = 4 * (384 / 32) * 22;
    const t5_off: u64 = std.mem.alignForward(u64, t4_off + t4_len, 64);

    // t6: 2D Q6_K [256, 2] (also verify K-quant -> QK4_128 path!)
    const t6_len: u64 = 2 * 210;
    const t6_off: u64 = std.mem.alignForward(u64, t5_off + t5_len, 64);

    // Tensor info table
    try w.writeStr("norm.weight");
    try w.writeInt(u32, 1);
    try w.writeInt(u64, 16);
    try w.writeInt(u32, @backingInt(GgmlType.f32));
    try w.writeInt(u64, t0_off);

    try w.writeStr("mt.bf16");
    try w.writeInt(u32, 2);
    try w.writeInt(u64, 256);
    try w.writeInt(u64, t1_rows);
    try w.writeInt(u32, @backingInt(GgmlType.bf16));
    try w.writeInt(u64, t1_off);

    try w.writeStr("proj.q4k");
    try w.writeInt(u32, 2);
    try w.writeInt(u64, 256);
    try w.writeInt(u64, 2);
    try w.writeInt(u32, @backingInt(GgmlType.q4_k));
    try w.writeInt(u64, t2_off);

    try w.writeStr("proj.f16");
    try w.writeInt(u32, 2);
    try w.writeInt(u64, 256);
    try w.writeInt(u64, 3);
    try w.writeInt(u32, @backingInt(GgmlType.f16));
    try w.writeInt(u64, t3_off);

    try w.writeStr("exp.down_q8");
    try w.writeInt(u32, 3);
    try w.writeInt(u64, 384);
    try w.writeInt(u64, 2);
    try w.writeInt(u64, 2);
    try w.writeInt(u32, @backingInt(GgmlType.q8_0));
    try w.writeInt(u64, t4_off);

    try w.writeStr("exp.down_q5");
    try w.writeInt(u32, 3);
    try w.writeInt(u64, 384);
    try w.writeInt(u64, 2);
    try w.writeInt(u64, 2);
    try w.writeInt(u32, @backingInt(GgmlType.q5_0));
    try w.writeInt(u64, t5_off);

    try w.writeStr("out.q6k");
    try w.writeInt(u32, 2);
    try w.writeInt(u64, 256);
    try w.writeInt(u64, 2);
    try w.writeInt(u32, @backingInt(GgmlType.q6_k));
    try w.writeInt(u64, t6_off);

    try w.alignTo(64);
    const data_start = w.buf.items.len;

    // t0: 16 f32s
    for (0..16) |i| {
        const v: f32 = @as(f32, @floatFromInt(i)) * 0.5 - 3.0;
        try w.writeInt(u32, @bitCast(v));
    }

    // t1: 80 x 256 bf16
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t1_off, w.buf.items.len);
    for (0..t1_rows) |r| {
        for (0..256) |c| {
            const v: f32 = -1.0 + @as(f32, @floatFromInt((r + c) % 16)) * 0.125;
            const bits: u32 = @bitCast(v);
            try w.writeInt(u16, @truncate(bits >> 16));
        }
    }

    // t2: 2 x Q4_K
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t2_off, w.buf.items.len);
    for (0..2) |r| {
        var blk: [144]u8 = @splat(0);
        std.mem.writeInt(u16, blk[0..2], f32ToF16Bits(0.125), .little);
        std.mem.writeInt(u16, blk[2..4], f32ToF16Bits(0.25), .little);
        for (0..4) |j| {
            blk[4 + j] = @intCast(j + 1 + r);
            blk[8 + j] = @intCast(j + 2);
            blk[12 + j] = @intCast(((j + 1) & 0xF) | (((j + 2) & 0xF) << 4));
        }
        for (0..128) |i| blk[16 + i] = @truncate((i + r * 3) & 0xFF);
        try w.writeBytes(&blk);
    }

    // t3: 3 x 256 f16
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t3_off, w.buf.items.len);
    for (0..3) |r| {
        for (0..256) |c| {
            const v: f32 = -0.5 + @as(f32, @floatFromInt((r * 5 + c) % 16)) * 0.125;
            try w.writeInt(u16, f32ToF16Bits(v));
        }
    }

    // t4: 4 x 12 blocks of Q8_0
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t4_off, w.buf.items.len);
    for (0..4 * 12) |bi| {
        var blk: [34]u8 = undefined;
        std.mem.writeInt(u16, blk[0..2], f32ToF16Bits(0.0625), .little);
        for (0..32) |j| blk[2 + j] = @bitCast(@as(i8, @intCast(@as(i32, @intCast((bi + j) % 31)) - 15)));
        try w.writeBytes(&blk);
    }

    // t5: 4 x 12 blocks of Q5_0
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t5_off, w.buf.items.len);
    for (0..4 * 12) |bi| {
        var blk: [22]u8 = undefined;
        std.mem.writeInt(u16, blk[0..2], f32ToF16Bits(0.125), .little);
        std.mem.writeInt(u32, blk[2..6], @as(u32, @truncate(bi * 0x0101_0101)), .little);
        for (0..16) |j| blk[6 + j] = @truncate((bi + j * 17) & 0xFF);
        try w.writeBytes(&blk);
    }

    // t6: 2 x Q6_K
    try w.alignTo(64);
    try std.testing.expectEqual(data_start + t6_off, w.buf.items.len);
    for (0..2) |r| {
        var blk: [210]u8 = undefined;
        for (0..128) |i| blk[i] = @truncate((i * 7 + r * 11) & 0xFF);
        for (0..64) |i| blk[128 + i] = @truncate((i * 19 + r) & 0xFF);
        for (0..16) |i| blk[192 + i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i % 7)) - 3)));
        std.mem.writeInt(u16, blk[208..210], f32ToF16Bits(0.0625), .little);
        try w.writeBytes(&blk);
    }

    try testWriteFile(a, path, w.buf.items);

    var gf = try GgufFile.open(a, path);
    defer gf.close();

    try std.testing.expectEqual(@as(u64, w.buf.items.len), gf.fileSize());
    try std.testing.expectEqualStrings("inkling2_loop", gf.getString("general.architecture").?);
    try std.testing.expectEqual(@as(u32, 64), gf.getU32("general.alignment").?);
    try std.testing.expectEqual(@as(i32, -42), gf.getI32("inkling2_loop.signed_val").?);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-6), gf.getF32("inkling2_loop.attention.layer_norm_rms_epsilon").?, 1e-9);
    try std.testing.expectEqual(false, gf.getBool("inkling2_loop.loop.varying").?);
    try std.testing.expectEqualSlices(bool, &.{ true, true, false, true }, gf.getBoolArray("inkling2_loop.attention.sliding_window_pattern").?);
    try std.testing.expectEqualSlices(u32, &.{ 6, 18, 24 }, gf.getU32Array("inkling2_loop.layer_ids").?);

    // Deferred tokenizer streaming check.
    var tok = try gf.readTokenizer(a);
    defer tok.deinit(a);
    try std.testing.expectEqual(@as(usize, 4), tok.tokens.len);
    try std.testing.expectEqualStrings("hello", tok.tokens[0]);
    try std.testing.expectEqualStrings(" world", tok.tokens[1]);
    try std.testing.expectEqualStrings("<|end_message|>", tok.tokens[2]);
    try std.testing.expectEqualStrings("<|message_user|>", tok.tokens[3]);
    try std.testing.expectEqualSlices(i32, &.{ 1, 1, 3, 4 }, tok.token_types);
    try std.testing.expectEqual(@as(usize, 2), tok.merges.len);
    try std.testing.expectEqualStrings("h e", tok.merges[0]);
    try std.testing.expectEqualStrings("he llo", tok.merges[1]);
    try std.testing.expectEqual(@as(u32, 2), tok.eos_id);
    try std.testing.expectEqual(@as(?u32, 3), tok.bos_id);
    try std.testing.expectEqualStrings("o200k", tok.pre);

    // Raw & F32 & F16 reads.
    const t0 = gf.getTensor("norm.weight").?;
    const t0_f32 = try gf.readTensorAsF32(a, t0);
    defer a.free(t0_f32);
    const t0_f16 = try gf.readTensorAsF16(a, t0);
    defer a.free(t0_f16);
    for (0..16) |i| {
        const exp: f32 = @as(f32, @floatFromInt(i)) * 0.5 - 3.0;
        try std.testing.expectApproxEqAbs(exp, t0_f32[i], 1e-6);
        try std.testing.expectEqual(f32ToF16Bits(exp), t0_f16[i]);
    }
    const t0_raw = try gf.readTensorRaw(a, t0);
    defer a.free(t0_raw);
    try std.testing.expectEqual(@as(usize, 64), t0_raw.len);

    // Multi-threaded BF16 -> QK4_256 packing check.
    const t1 = gf.getTensor("mt.bf16").?;
    const t1_ref = try gf.readTensorAsF32(a, t1);
    defer a.free(t1_ref);
    const t1_packed = try a.alloc(u8, qk4_256ByteSize(t1.rowCount(), @intCast(t1.dims[0])));
    defer a.free(t1_packed);
    try gf.packTensorToQk4_256(a, t1, t1_packed);
    for (0..t1.rowCount()) |r| {
        var rec: [256]f32 = undefined;
        dequantQk4_256TileForTest(t1_packed[r * QK4_256_TILE_BYTES ..][0..QK4_256_TILE_BYTES], &rec);
        for (0..256) |c| {
            try std.testing.expectApproxEqAbs(t1_ref[r * 256 + c], rec[c], 1e-2);
        }
    }

    // Fused Q4_K + F16 -> QK4_256 packing check.
    const t2 = gf.getTensor("proj.q4k").?;
    const t3 = gf.getTensor("proj.f16").?;
    const t2_ref = try gf.readTensorAsF32(a, t2);
    defer a.free(t2_ref);
    const t3_ref = try gf.readTensorAsF32(a, t3);
    defer a.free(t3_ref);
    const fused_dst = try a.alloc(u8, qk4_256ByteSize(5, 256));
    defer a.free(fused_dst);
    try gf.packFusedToQk4_256(a, &.{ t2, t3 }, fused_dst);
    for (0..5) |r| {
        var rec: [256]f32 = undefined;
        dequantQk4_256TileForTest(fused_dst[r * QK4_256_TILE_BYTES ..][0..QK4_256_TILE_BYTES], &rec);
        const ref_row = if (r < 2) t2_ref[r * 256 ..][0..256] else t3_ref[(r - 2) * 256 ..][0..256];
        var max_range: f32 = 0.0;
        for (ref_row) |v| max_range = @max(max_range, @abs(v));
        const tol = @max(0.05, max_range * 0.1);
        for (0..256) |c| {
            try std.testing.expectApproxEqAbs(ref_row[c], rec[c], tol);
        }
    }

    // 3D Q8_0 and Q5_0 -> QK4_128 packing check (K=384 = 3 tiles, 4 total rows).
    for ([_][]const u8{ "exp.down_q8", "exp.down_q5" }) |name| {
        const te = gf.getTensor(name).?;
        try std.testing.expectEqual(@as(u32, 3), te.n_dims);
        try std.testing.expectEqual(@as(usize, 4), te.rowCount());
        const ref = try gf.readTensorAsF32(a, te);
        defer a.free(ref);
        const dst128 = try a.alloc(u8, qk4_128ByteSize(te.rowCount(), @intCast(te.dims[0])));
        defer a.free(dst128);
        try gf.packTensorToQk4_128(a, te, dst128);
        for (0..4) |r| {
            for (0..3) |ti| {
                var rec: [128]f32 = undefined;
                dequantQk4_128TileForTest(dst128[(r * 3 + ti) * QK4_128_TILE_BYTES ..][0..QK4_128_TILE_BYTES], &rec);
                const ref_tile = ref[r * 384 + ti * 128 ..][0..128];
                var rmin = ref_tile[0];
                var rmax = ref_tile[0];
                for (ref_tile[1..]) |v| {
                    if (v < rmin) rmin = v;
                    if (v > rmax) rmax = v;
                }
                const tol = @max(0.02, (rmax - rmin) / 25.0);
                for (0..128) |c| {
                    try std.testing.expectApproxEqAbs(ref_tile[c], rec[c], tol);
                }
            }
        }
    }

    // Q6_K -> QK4_128 check (256-elem K-block splits cleanly into 2 QK4_128 tiles).
    const t6 = gf.getTensor("out.q6k").?;
    try std.testing.expectEqual(t6_len, t6.byte_len);
    const t6_ref = try gf.readTensorAsF32(a, t6);
    defer a.free(t6_ref);
    const t6_128 = try a.alloc(u8, qk4_128ByteSize(2, 256));
    defer a.free(t6_128);
    try gf.packTensorToQk4_128(a, t6, t6_128);
    for (0..2) |r| {
        for (0..2) |ti| {
            var rec: [128]f32 = undefined;
            dequantQk4_128TileForTest(t6_128[(r * 2 + ti) * QK4_128_TILE_BYTES ..][0..QK4_128_TILE_BYTES], &rec);
            const ref_tile = t6_ref[r * 256 + ti * 128 ..][0..128];
            var rmin = ref_tile[0];
            var rmax = ref_tile[0];
            for (ref_tile[1..]) |v| {
                if (v < rmin) rmin = v;
                if (v > rmax) rmax = v;
            }
            const tol = @max(0.02, (rmax - rmin) / 25.0);
            for (0..128) |c| {
                try std.testing.expectApproxEqAbs(ref_tile[c], rec[c], tol);
            }
        }
    }

    // Multi-threaded BF16 -> QK3_128, 3D Q8_0/Q5_0 -> QK3_128, Q6_K -> QK3_128, and fused Q4_K+F16 -> QK3_128.
    const t1_qk3 = try a.alloc(u8, qk3_128ByteSize(t1.rowCount(), @intCast(t1.dims[0])));
    defer a.free(t1_qk3);
    try gf.packTensorToQk3_128(a, t1, t1_qk3);
    for (0..t1.rowCount()) |r| {
        for (0..2) |ti| {
            var rec: [128]f32 = undefined;
            dequantQk3_128TileForTest(t1_qk3[(r * 2 + ti) * QK3_128_TILE_BYTES ..][0..QK3_128_TILE_BYTES], &rec);
            fwht128InPlace(&rec);
            const ref_tile = t1_ref[r * 256 + ti * 128 ..][0..128];
            var mse: f64 = 0.0;
            var pwr: f64 = 0.0;
            for (0..128) |c| {
                const d = @as(f64, ref_tile[c]) - @as(f64, rec[c]);
                mse += d * d;
                pwr += @as(f64, ref_tile[c]) * @as(f64, ref_tile[c]);
            }
            try std.testing.expect(mse < pwr * 0.15);
        }
    }

    const fused_qk3 = try a.alloc(u8, qk3_128ByteSize(5, 256));
    defer a.free(fused_qk3);
    try gf.packFusedToQk3_128(a, &.{ t2, t3 }, fused_qk3);
    for (0..5) |r| {
        const ref_row = if (r < 2) t2_ref[r * 256 ..][0..256] else t3_ref[(r - 2) * 256 ..][0..256];
        for (0..2) |ti| {
            var rec: [128]f32 = undefined;
            dequantQk3_128TileForTest(fused_qk3[(r * 2 + ti) * QK3_128_TILE_BYTES ..][0..QK3_128_TILE_BYTES], &rec);
            fwht128InPlace(&rec);
            var mse: f64 = 0.0;
            var pwr: f64 = 0.0;
            for (0..128) |c| {
                const d = @as(f64, ref_row[ti * 128 + c]) - @as(f64, rec[c]);
                mse += d * d;
                pwr += @as(f64, ref_row[ti * 128 + c]) * @as(f64, ref_row[ti * 128 + c]);
            }
            try std.testing.expect(mse < pwr * 0.15);
        }
    }

    for ([_][]const u8{ "exp.down_q8", "exp.down_q5", "out.q6k" }) |name| {
        const te = gf.getTensor(name).?;
        const k_dim: usize = @intCast(te.dims[0]);
        const n_tiles_row = k_dim / QK3_128_TILE_ELEMS;
        const ref = try gf.readTensorAsF32(a, te);
        defer a.free(ref);
        const dst_q3 = try a.alloc(u8, qk3_128ByteSize(te.rowCount(), k_dim));
        defer a.free(dst_q3);
        try gf.packTensorToQk3_128(a, te, dst_q3);
        var total_err2: f64 = 0.0;
        var total_pwr: f64 = 0.0;
        for (0..te.rowCount()) |r| {
            for (0..n_tiles_row) |ti| {
                var rec: [128]f32 = undefined;
                dequantQk3_128TileForTest(dst_q3[(r * n_tiles_row + ti) * QK3_128_TILE_BYTES ..][0..QK3_128_TILE_BYTES], &rec);
                fwht128InPlace(&rec);
                for (0..128) |c| {
                    const rv = ref[r * k_dim + ti * 128 + c];
                    const d = @as(f64, rv) - @as(f64, rec[c]);
                    total_err2 += d * d;
                    total_pwr += @as(f64, rv) * @as(f64, rv);
                }
            }
        }
        try std.testing.expect(total_err2 < total_pwr * 0.1);
    }
}

test "FWHT-128 involution and QK3_128 round-trip Gaussian dot SNR" {
    try std.testing.expectEqual(@as(u32, 128), QK3_128_TILE_ELEMS);
    try std.testing.expectEqual(@as(u32, 56), QK3_128_TILE_BYTES);
    try std.testing.expectEqual(@as(u32, 2), FORMAT_QK3_128);
    try std.testing.expectEqual(@as(usize, 2304 * 9 * 56), qk3_128ByteSize(2304, 1152));
    try std.testing.expectEqual(@as(usize, 2304 * 18 * 56), qk3_128ByteSize(2304, 2304));

    var prng = std.Random.DefaultPrng.init(0x5EED_1283);
    const rand = prng.random();

    // Verify Sylvester H_128 matrix equality, involution, and inner-product preservation.
    var orig: [128]f32 = undefined;
    var x_vec: [128]f32 = undefined;
    for (0..128) |i| {
        orig[i] = rand.floatNorm(f32);
        x_vec[i] = rand.floatNorm(f32);
    }
    var rot = orig;
    fwht128InPlace(&rot);

    const inv_s128: f64 = 1.0 / @sqrt(128.0);
    for (0..128) |i| {
        var acc: f64 = 0.0;
        for (0..128) |j| {
            const sign: f64 = if ((@popCount(i & j) & 1) == 0) 1.0 else -1.0;
            acc += sign * @as(f64, orig[j]);
        }
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc * inv_s128)), rot[i], 1e-5);
    }

    var x_rot = x_vec;
    fwht128InPlace(&x_rot);
    var dot_orig: f64 = 0.0;
    var dot_rot: f64 = 0.0;
    for (0..128) |i| {
        dot_orig += @as(f64, orig[i]) * @as(f64, x_vec[i]);
        dot_rot += @as(f64, rot[i]) * @as(f64, x_rot[i]);
    }
    try std.testing.expectApproxEqAbs(dot_orig, dot_rot, 1e-4);

    var back = rot;
    fwht128InPlace(&back);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(orig[i], back[i], 1e-6);
    }

    // Constant vector test exercises zero-scale guard in rotated group 1 (64..127 are all 0).
    var const_v: [128]f32 = @splat(1.25);
    var const_tile: [QK3_128_TILE_BYTES]u8 = undefined;
    packQk3_128Tile(&const_v, &const_tile);
    var const_rec: [128]f32 = undefined;
    dequantQk3_128TileForTest(&const_tile, &const_rec);
    fwht128InPlace(&const_rec);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 1.25), const_rec[i], 1e-2);
    }

    // Gaussian matrix weight + dot-product SNR check (3-bit uniform g64 with 3-clip LSQ hits ~15.35 dB).
    var x256: [256]f32 = undefined;
    for (0..256) |i| x256[i] = rand.floatNorm(f32);
    var x256_rot = x256;
    fwht128InPlace(x256_rot[0..128]);
    fwht128InPlace(x256_rot[128..256]);

    var w_sig: f64 = 0.0;
    var w_err: f64 = 0.0;
    var sig_pwr: f64 = 0.0;
    var err_pwr: f64 = 0.0;
    for (0..1024) |_| {
        var row: [256]f32 = undefined;
        for (0..256) |c| row[c] = rand.floatNorm(f32);

        var y_ref: f64 = 0.0;
        for (0..256) |c| y_ref += @as(f64, row[c]) * @as(f64, x256[c]);

        var y_q: f64 = 0.0;
        for (0..2) |ti| {
            var w_in: [128]f32 = row[ti * 128 ..][0..128].*;
            var tile: [QK3_128_TILE_BYTES]u8 = undefined;
            packQk3_128Tile(&w_in, &tile);
            var w_dec: [128]f32 = undefined;
            dequantQk3_128TileForTest(&tile, &w_dec);
            for (0..128) |c| {
                const wr = w_in[c];
                const dw = @as(f64, wr) - @as(f64, w_dec[c]);
                w_sig += @as(f64, wr) * @as(f64, wr);
                w_err += dw * dw;
                y_q += @as(f64, w_dec[c]) * @as(f64, x256_rot[ti * 128 + c]);
            }
        }
        const diff = y_ref - y_q;
        sig_pwr += y_ref * y_ref;
        err_pwr += diff * diff;
    }
    const weight_snr_db = 10.0 * @log10(w_sig / w_err);
    const dot_snr_db = 10.0 * @log10(sig_pwr / err_pwr);
    try std.testing.expect(weight_snr_db >= 15.3);
    try std.testing.expect(dot_snr_db > 14.8);

    // Outlier resilience: FWHT-128 keeps SNR > 15 dB even with 20x sparse spikes.
    var out_sig: f64 = 0.0;
    var out_err: f64 = 0.0;
    for (0..512) |_| {
        var row: [256]f32 = undefined;
        for (0..256) |c| row[c] = rand.floatNorm(f32);
        row[0] += 20.0;
        row[137] -= 20.0;
        var y_ref: f64 = 0.0;
        for (0..256) |c| y_ref += @as(f64, row[c]) * @as(f64, x256[c]);
        var y_q: f64 = 0.0;
        for (0..2) |ti| {
            var w_in: [128]f32 = row[ti * 128 ..][0..128].*;
            var tile: [QK3_128_TILE_BYTES]u8 = undefined;
            packQk3_128Tile(&w_in, &tile);
            var w_dec: [128]f32 = undefined;
            dequantQk3_128TileForTest(&tile, &w_dec);
            for (0..128) |c| {
                y_q += @as(f64, w_dec[c]) * @as(f64, x256_rot[ti * 128 + c]);
            }
        }
        const diff = y_ref - y_q;
        out_sig += y_ref * y_ref;
        out_err += diff * diff;
    }
    const outlier_snr_db = 10.0 * @log10(out_sig / out_err);
    try std.testing.expect(outlier_snr_db > 15.0);
}

test "QK3_128 v2 packed-3-bit chunk and v4u32 offset layout" {
    // Verify all 32 weights including every (q[30], q[31]) combination across 0..7.
    for (0..8) |v30| {
        for (0..8) |v31| {
            var q: [32]u32 = undefined;
            for (0..30) |i| q[i] = @intCast((i * 5 + v30 * 3 + v31) % 8);
            q[30] = @intCast(v30);
            q[31] = @intCast(v31);

            var raw: [12]u8 = undefined;
            packChunk32Qk3(&q, &raw);
            const w0 = std.mem.readInt(u32, raw[0..4], .little);
            const w1 = std.mem.readInt(u32, raw[4..8], .little);
            const w2 = std.mem.readInt(u32, raw[8..12], .little);

            for (0..10) |i| {
                const sh: u5 = @intCast(3 * i);
                try std.testing.expectEqual(q[i], (w0 >> sh) & 7);
                try std.testing.expectEqual(q[10 + i], (w1 >> sh) & 7);
                try std.testing.expectEqual(q[20 + i], (w2 >> sh) & 7);
            }
            const dec30: u32 = (w0 >> 30) | ((w2 >> 28) & 4);
            const dec31: u32 = (w1 >> 30) | ((w2 >> 29) & 4);
            try std.testing.expectEqual(q[30], dec30);
            try std.testing.expectEqual(q[31], dec31);
        }
    }

    // Verify exact v4u32 loads at byte offsets 0, 12, 28, 40 match [hdr0, c0, c1, hdr1, c2, c3].
    var vals: [128]f32 = undefined;
    for (0..64) |i| vals[i] = -2.0 + @as(f32, @floatFromInt(i % 8)) * 0.5;
    for (0..64) |i| vals[64 + i] = 1.0 + @as(f32, @floatFromInt((i * 3 + 1) % 8)) * 0.25;

    var tile: [QK3_128_TILE_BYTES]u8 = undefined;
    packGroup64Qk3(vals[0..64], tile[0..28]);
    packGroup64Qk3(vals[64..128], tile[28..56]);

    const hdr0 = std.mem.readInt(u32, tile[0..4], .little);
    const hdr1 = std.mem.readInt(u32, tile[28..32], .little);
    const exp_hdr0: u32 = @as(u32, f32ToF16Bits(0.5)) | (@as(u32, f32ToF16Bits(-2.0)) << 16);
    const exp_hdr1: u32 = @as(u32, f32ToF16Bits(0.25)) | (@as(u32, f32ToF16Bits(1.0)) << 16);
    try std.testing.expectEqual(exp_hdr0, hdr0);
    try std.testing.expectEqual(exp_hdr1, hdr1);

    const offsets = [_]usize{ 0, 12, 28, 40 };
    var v4s: [4][4]u32 = undefined;
    for (offsets, 0..) |off, c| {
        try std.testing.expectEqual((c >> 1) * 28 + (c & 1) * 12, off);
        try std.testing.expect(off + 16 <= QK3_128_TILE_BYTES);
        for (0..4) |w| v4s[c][w] = std.mem.readInt(u32, tile[off + w * 4 ..][0..4], .little);
    }
    try std.testing.expectEqual(hdr0, v4s[0][0]);
    try std.testing.expectEqual(v4s[0][3], v4s[1][0]);
    try std.testing.expectEqual(hdr1, v4s[2][0]);
    try std.testing.expectEqual(v4s[2][3], v4s[3][0]);

    var rec: [128]f32 = undefined;
    dequantQk3_128TileForTest(&tile, &rec);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(vals[i], rec[i], 1e-4);
    }
}

test "GGUF v2 and malformed header error handling without leaks" {
    const a = std.testing.allocator;
    const path = "/tmp/vulkan_tf_gguf_v2_err_test.gguf";
    defer testDeleteFile(a, path);

    // Valid minimal GGUF v2 file with 0 tensors, 1 KV.
    var w = TestWriter{ .a = a };
    defer w.deinit();
    try w.writeBytes("GGUF");
    try w.writeInt(u32, 2);
    try w.writeInt(u64, 0);
    try w.writeInt(u64, 1);
    try w.writeStr("general.name");
    try w.writeInt(u32, @backingInt(GgufValType.string));
    try w.writeStr("tiny_v2");
    try w.alignTo(32);
    try testWriteFile(a, path, w.buf.items);

    var gf = try GgufFile.open(a, path);
    defer gf.close();
    try std.testing.expectEqual(@as(u32, 2), gf.version);
    try std.testing.expectEqualStrings("tiny_v2", gf.getString("general.name").?);
    try std.testing.expectError(error.MissingTokenizer, gf.readTokenizer(a));

    // Invalid magic.
    try testWriteFile(a, path, "NOPE\x03\x00\x00\x00");
    try std.testing.expectError(error.InvalidMagic, GgufFile.open(a, path));

    // Unsupported version (v1).
    try testWriteFile(a, path, "GGUF\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
    try std.testing.expectError(error.UnsupportedVersion, GgufFile.open(a, path));

    // Truncated after 1 valid KV (must free KV without leaking!).
    var bad = TestWriter{ .a = a };
    defer bad.deinit();
    try bad.writeBytes("GGUF");
    try bad.writeInt(u32, 3);
    try bad.writeInt(u64, 1);
    try bad.writeInt(u64, 2);
    try bad.writeStr("keep.me");
    try bad.writeInt(u32, @backingInt(GgufValType.string));
    try bad.writeStr("allocated_value");
    try bad.writeStr("truncated.key");
    try testWriteFile(a, path, bad.buf.items);
    try std.testing.expectError(error.UnexpectedEof, GgufFile.open(a, path));

    // Out-of-bounds second tensor offset after a valid first tensor (must not double-free or leak).
    var oob = TestWriter{ .a = a };
    defer oob.deinit();
    try oob.writeBytes("GGUF");
    try oob.writeInt(u32, 3);
    try oob.writeInt(u64, 2);
    try oob.writeInt(u64, 0);
    try oob.writeStr("t_ok");
    try oob.writeInt(u32, 1);
    try oob.writeInt(u64, 4);
    try oob.writeInt(u32, @backingInt(GgmlType.f32));
    try oob.writeInt(u64, 0);
    try oob.writeStr("t_oob");
    try oob.writeInt(u32, 1);
    try oob.writeInt(u64, 4);
    try oob.writeInt(u32, @backingInt(GgmlType.f32));
    try oob.writeInt(u64, 4096);
    try oob.alignTo(32);
    for (0..16) |_| try oob.writeInt(u8, 0);
    try testWriteFile(a, path, oob.buf.items);
    try std.testing.expectError(error.UnexpectedEof, GgufFile.open(a, path));
}

test "isInkling2Arch, isInkling2File, getF64, and tokenizer scores/model_type/add_space_prefix" {
    try std.testing.expect(isInkling2Arch("inkling2_loop"));
    try std.testing.expect(isInkling2Arch("inkling2"));
    try std.testing.expect(!isInkling2Arch("llama"));
    try std.testing.expect(!isInkling2Arch("qwen2"));
    try std.testing.expect(!isInkling2Arch("gemma2"));
    try std.testing.expect(!isInkling2Arch(""));

    const a = std.testing.allocator;
    try std.testing.expect(!isInkling2File(a, "/tmp/not_a_gguf_dir"));
    try std.testing.expect(!isInkling2File(a, "/tmp/vulkan_tf_missing_gguf_test.gguf"));

    const path_ink = "/tmp/vulkan_tf_gguf_ink2_detect.gguf";
    defer testDeleteFile(a, path_ink);
    {
        var w = TestWriter{ .a = a };
        defer w.deinit();
        try w.writeBytes("GGUF");
        try w.writeInt(u32, 3);
        try w.writeInt(u64, 0);
        try w.writeInt(u64, 1);
        try w.writeStr("general.architecture");
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeStr("inkling2_loop");
        try w.alignTo(32);
        try testWriteFile(a, path_ink, w.buf.items);
        try std.testing.expect(isInkling2File(a, path_ink));
    }
    {
        var w = TestWriter{ .a = a };
        defer w.deinit();
        try w.writeBytes("GGUF");
        try w.writeInt(u32, 3);
        try w.writeInt(u64, 0);
        try w.writeInt(u64, 1);
        try w.writeStr("general.architecture");
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeStr("inkling2");
        try w.alignTo(32);
        try testWriteFile(a, path_ink, w.buf.items);
        try std.testing.expect(isInkling2File(a, path_ink));
    }

    const path_spm = "/tmp/vulkan_tf_gguf_spm_meta_test.gguf";
    defer testDeleteFile(a, path_spm);
    {
        var w = TestWriter{ .a = a };
        defer w.deinit();
        try w.writeBytes("GGUF");
        try w.writeInt(u32, 3);
        try w.writeInt(u64, 0);
        try w.writeInt(u64, 9);

        try w.writeStr("general.architecture");
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeStr("llama");

        try w.writeStr("test.f64");
        try w.writeInt(u32, @backingInt(GgufValType.float64));
        try w.writeInt(u64, @bitCast(@as(f64, 1_000_000.123456789)));

        try w.writeStr("test.f32");
        try w.writeInt(u32, @backingInt(GgufValType.float32));
        try w.writeInt(u32, @bitCast(@as(f32, 500_000.0)));

        try w.writeStr("test.u64");
        try w.writeInt(u32, @backingInt(GgufValType.uint64));
        try w.writeInt(u64, 10_000_000_000);

        try w.writeStr("test.i64");
        try w.writeInt(u32, @backingInt(GgufValType.int64));
        try w.writeInt(i64, -123_456_789);

        try w.writeStr("tokenizer.ggml.model");
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeStr("llama");

        try w.writeStr("tokenizer.ggml.add_space_prefix");
        try w.writeInt(u32, @backingInt(GgufValType.bool_));
        try w.writeInt(u8, 0);

        try w.writeStr("tokenizer.ggml.tokens");
        try w.writeInt(u32, @backingInt(GgufValType.array));
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeInt(u64, 3);
        try w.writeStr("<unk>");
        try w.writeStr("\xE2\x96\x81hello");
        try w.writeStr("\xE2\x96\x81world");

        try w.writeStr("tokenizer.ggml.scores");
        try w.writeInt(u32, @backingInt(GgufValType.array));
        try w.writeInt(u32, @backingInt(GgufValType.float32));
        try w.writeInt(u64, 3);
        try w.writeInt(u32, @bitCast(@as(f32, 0.0)));
        try w.writeInt(u32, @bitCast(@as(f32, -1.25)));
        try w.writeInt(u32, @bitCast(@as(f32, -3.5)));

        try w.alignTo(32);
        try testWriteFile(a, path_spm, w.buf.items);
    }

    try std.testing.expect(!isInkling2File(a, path_spm));

    var gf = try GgufFile.open(a, path_spm);
    defer gf.close();
    try std.testing.expectEqual(@as(f64, 1_000_000.123456789), gf.getF64("test.f64").?);
    try std.testing.expectEqual(@as(f64, 500_000.0), gf.getF64("test.f32").?);
    try std.testing.expectEqual(@as(f64, 10_000_000_000.0), gf.getF64("test.u64").?);
    try std.testing.expectEqual(@as(f64, -123_456_789.0), gf.getF64("test.i64").?);
    try std.testing.expectEqual(@as(?f64, null), gf.getF64("general.architecture"));
    try std.testing.expectEqual(@as(?f64, null), gf.getF64("missing.key"));

    var td = try gf.readTokenizer(a);
    defer td.deinit(a);
    try std.testing.expectEqualStrings("llama", td.model_type);
    try std.testing.expectEqual(@as(?bool, false), td.add_space_prefix);
    try std.testing.expectEqual(@as(usize, 3), td.scores.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), td.scores[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.25), td.scores[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -3.5), td.scores[2], 1e-6);

    // Verify fallback defaults when model_type, add_space_prefix, and valid scores are absent.
    const path_def = "/tmp/vulkan_tf_gguf_spm_def_test.gguf";
    defer testDeleteFile(a, path_def);
    {
        var w = TestWriter{ .a = a };
        defer w.deinit();
        try w.writeBytes("GGUF");
        try w.writeInt(u32, 3);
        try w.writeInt(u64, 0);
        try w.writeInt(u64, 2);

        try w.writeStr("tokenizer.ggml.tokens");
        try w.writeInt(u32, @backingInt(GgufValType.array));
        try w.writeInt(u32, @backingInt(GgufValType.string));
        try w.writeInt(u64, 2);
        try w.writeStr("a");
        try w.writeStr("b");

        try w.writeStr("tokenizer.ggml.scores");
        try w.writeInt(u32, @backingInt(GgufValType.array));
        try w.writeInt(u32, @backingInt(GgufValType.float32));
        try w.writeInt(u64, 1);
        try w.writeInt(u32, @bitCast(@as(f32, -0.5)));

        try w.alignTo(32);
        try testWriteFile(a, path_def, w.buf.items);
    }

    var gf_def = try GgufFile.open(a, path_def);
    defer gf_def.close();
    var td_def = try gf_def.readTokenizer(a);
    defer td_def.deinit(a);
    try std.testing.expectEqualStrings("", td_def.model_type);
    try std.testing.expectEqual(@as(?bool, null), td_def.add_space_prefix);
    try std.testing.expectEqual(@as(usize, 0), td_def.scores.len);
}
