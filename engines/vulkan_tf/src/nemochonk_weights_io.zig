//! NemoChonk streaming single-pass safetensors shard reader, slab arena, and exact BF16 + MXFP4 loader.
const std = @import("std");
const builtin = @import("builtin");
const gpu = @import("gpu.zig");
const os = @import("os.zig");

const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;

pub const DenseWeight = struct {
    ref: BufferRef,
    N: u32,
    K: u32,
};

pub const SlabArena = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    slabs: std.ArrayList(Buffer) = .empty,
    cur: ?Buffer = null,
    off: usize = 0,
    total_bytes: u64 = 0,
    slab_size: usize = 256 * 1024 * 1024,

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context) SlabArena {
        return .{ .a = a, .ctx = ctx };
    }

    pub fn deinit(self: *SlabArena) void {
        for (self.slabs.items) |b| self.ctx.freeBuffer(b);
        self.slabs.deinit(self.a);
    }

    fn align64(n: usize) !usize {
        const sum = std.math.add(usize, n, 63) catch return error.AllocFailed;
        return sum & ~@as(usize, 63);
    }

    pub fn alloc(self: *SlabArena, byte_len: usize) !struct { buf: Buffer, off: usize, ref: BufferRef } {
        const need = try align64(@max(byte_len, 64));
        if (need > self.slab_size) {
            const buf = try self.ctx.allocDeviceBuffer(need);
            errdefer self.ctx.freeBuffer(buf);
            try self.slabs.append(self.a, buf);
            self.total_bytes += buf.len;
            return .{ .buf = buf, .off = 0, .ref = buf.view(0) };
        }
        if (self.cur == null or need > self.cur.?.len - self.off) {
            const buf = try self.ctx.allocDeviceBuffer(self.slab_size);
            errdefer self.ctx.freeBuffer(buf);
            try self.slabs.append(self.a, buf);
            self.cur = buf;
            self.off = 0;
            self.total_bytes += buf.len;
        }
        const cur = self.cur.?;
        const off = self.off;
        self.off += need;
        return .{ .buf = cur, .off = off, .ref = cur.view(off) };
    }
};

pub const ShardReader = struct {
    const is_windows = builtin.os.tag == .windows;
    const win = struct {
        const HANDLE = *anyopaque;
        const INVALID_HANDLE_VALUE: usize = @bitCast(@as(isize, -1));
        const GENERIC_READ: u32 = 0x80000000;
        const FILE_SHARE_READ: u32 = 1;
        const OPEN_EXISTING: u32 = 3;
        const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x08000000;
        extern "kernel32" fn CreateFileA([*:0]const u8, u32, u32, ?*anyopaque, u32, u32, ?HANDLE) callconv(.winapi) HANDLE;
        extern "kernel32" fn GetFileSizeEx(HANDLE, *i64) callconv(.winapi) c_int;
        extern "kernel32" fn SetFilePointerEx(HANDLE, i64, ?*i64, u32) callconv(.winapi) c_int;
        extern "kernel32" fn ReadFile(HANDLE, [*]u8, u32, *u32, ?*anyopaque) callconv(.winapi) c_int;
        extern "kernel32" fn CloseHandle(HANDLE) callconv(.winapi) c_int;
    };
    const posix = struct {
        extern "c" fn open([*:0]const u8, c_int, ...) c_int;
        extern "c" fn close(c_int) c_int;
        extern "c" fn lseek(c_int, i64, c_int) i64;
        extern "c" fn pread(c_int, [*]u8, usize, i64) isize;
    };

    handle: if (is_windows) win.HANDLE else c_int,
    len: usize,
    cur_pos: usize = 0,

    pub fn open(a: std.mem.Allocator, path: []const u8) !ShardReader {
        const z = try a.dupeSentinel(u8, path, 0);
        defer a.free(z);
        if (comptime is_windows) {
            const h = win.CreateFileA(z.ptr, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_FLAG_SEQUENTIAL_SCAN, null);
            if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
            var sz: i64 = 0;
            if (win.GetFileSizeEx(h, &sz) == 0 or sz <= 0) {
                _ = win.CloseHandle(h);
                return error.IoFailed;
            }
            return .{ .handle = h, .len = @intCast(sz), .cur_pos = 0 };
        } else {
            const fd = posix.open(z.ptr, 0);
            if (fd < 0) return error.FileNotFound;
            const sz = posix.lseek(fd, 0, 2);
            if (sz <= 0) {
                _ = posix.close(fd);
                return error.IoFailed;
            }
            return .{ .handle = fd, .len = @intCast(sz), .cur_pos = 0 };
        }
    }

    pub fn close(self: *ShardReader) void {
        if (comptime is_windows) {
            _ = win.CloseHandle(self.handle);
        } else {
            _ = posix.close(self.handle);
        }
    }

    pub fn readAt(self: *ShardReader, off: usize, dst: []u8) !void {
        if (off > self.len or dst.len > self.len - off) return error.InvalidCheckpoint;
        if (comptime is_windows) {
            if (self.cur_pos != off) {
                if (win.SetFilePointerEx(self.handle, @intCast(off), null, 0) == 0) return error.IoFailed;
                self.cur_pos = off;
            }
            var done: usize = 0;
            while (done < dst.len) {
                const want: u32 = @intCast(@min(dst.len - done, 64 * 1024 * 1024));
                var got: u32 = 0;
                if (win.ReadFile(self.handle, dst.ptr + done, want, &got, null) == 0 or got == 0) return error.IoFailed;
                done += got;
                self.cur_pos += got;
            }
        } else {
            var done: usize = 0;
            while (done < dst.len) {
                const n = posix.pread(self.handle, dst.ptr + done, dst.len - done, @intCast(off + done));
                if (n <= 0) return error.IoFailed;
                done += @intCast(n);
            }
        }
    }
};

pub const TensorLoc = struct {
    shard_idx: u32,
    file_off: usize,
    byte_len: usize,
};

pub const ShardMeta = struct {
    arena: std.heap.ArenaAllocator,
    paths: std.ArrayList([]const u8) = .empty,
    locs: std.StringHashMapUnmanaged(TensorLoc) = .empty,

    fn isTextTensor(name: []const u8) bool {
        if (std.mem.startsWith(u8, name, "vision_encoder.")) return false;
        if (std.mem.startsWith(u8, name, "vision_language_adapter.")) return false;
        if (std.mem.startsWith(u8, name, "patch_merger.")) return false;
        if (std.mem.startsWith(u8, name, "mm_projector.")) return false;
        if (std.mem.startsWith(u8, name, "model.visual.")) return false;
        return true;
    }

    pub fn open(gpa: std.mem.Allocator, dir: []const u8) !ShardMeta {
        var sm = ShardMeta{ .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer sm.deinit();
        const a = sm.arena.allocator();

        const index_bytes_opt: ?[]const u8 = blk: {
            const p1 = try std.fs.path.join(a, &.{ dir, "consolidated.safetensors.index.json" });
            if (os.mapFile(gpa, p1)) |b1| break :blk b1 else |_| {}
            const p2 = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
            if (os.mapFile(gpa, p2)) |b2| break :blk b2 else |_| {}
            break :blk null;
        };
        if (index_bytes_opt == null) {
            const single = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
            try sm.paths.append(a, single);
            try sm.scanHeader(gpa, single, 0, null);
            return sm;
        }
        const index_bytes = index_bytes_opt.?;
        defer os.unmapFile(index_bytes);

        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, index_bytes, .{});
        if (parsed != .object) return error.InvalidCheckpoint;
        const wm = parsed.object.get("weight_map") orelse return error.InvalidCheckpoint;
        if (wm != .object) return error.InvalidCheckpoint;

        var seen: std.StringHashMapUnmanaged(void) = .empty;
        var it = wm.object.iterator();
        while (it.next()) |entry| {
            if (!isTextTensor(entry.key_ptr.*)) continue;
            if (entry.value_ptr.* != .string) return error.InvalidCheckpoint;
            const fname = entry.value_ptr.string;
            if (seen.contains(fname)) continue;
            try seen.put(a, fname, {});
            const sp = try std.fs.path.join(a, &.{ dir, fname });
            const sidx: u32 = @intCast(sm.paths.items.len);
            try sm.paths.append(a, sp);
            try sm.scanHeader(gpa, sp, sidx, .{ .map = &wm.object, .file = fname });
        }
        return sm;
    }

    const Indexed = struct { map: *const std.json.ObjectMap, file: []const u8 };

    fn scanHeader(self: *ShardMeta, gpa: std.mem.Allocator, path: []const u8, sidx: u32, indexed: ?Indexed) !void {
        var rd = try ShardReader.open(gpa, path);
        defer rd.close();
        var len_buf: [8]u8 = undefined;
        try rd.readAt(0, &len_buf);
        const hlen = std.math.cast(usize, std.mem.readInt(u64, &len_buf, .little)) orelse return error.InvalidCheckpoint;
        if (rd.len < 8 or hlen == 0 or hlen > rd.len - 8) return error.InvalidCheckpoint;

        const hdr_bytes = try gpa.alloc(u8, hlen);
        defer gpa.free(hdr_bytes);
        try rd.readAt(8, hdr_bytes);

        const a = self.arena.allocator();
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, hdr_bytes, .{});
        if (parsed != .object) return error.InvalidCheckpoint;

        const data_base = 8 + hlen;
        var it = parsed.object.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__") or !isTextTensor(name)) continue;
            // A linked base shard can still contain an older copy of an indexed projection.
            if (indexed) |index| {
                const owner = index.map.get(name) orelse continue;
                if (owner != .string) return error.InvalidCheckpoint;
                if (!std.mem.eql(u8, owner.string, index.file)) continue;
            }
            if (entry.value_ptr.* != .object) continue;
            const offs = entry.value_ptr.object.get("data_offsets") orelse continue;
            if (offs != .array or offs.array.items.len != 2) continue;
            if (offs.array.items[0] != .integer or offs.array.items[1] != .integer) return error.InvalidCheckpoint;
            const s0 = std.math.cast(usize, offs.array.items[0].integer) orelse return error.InvalidCheckpoint;
            const s1 = std.math.cast(usize, offs.array.items[1].integer) orelse return error.InvalidCheckpoint;
            if (s1 < s0 or s1 > rd.len - data_base) return error.InvalidCheckpoint;
            try self.locs.put(a, try a.dupe(u8, name), .{
                .shard_idx = sidx,
                .file_off = data_base + s0,
                .byte_len = s1 - s0,
            });
        }
    }

    pub fn find(self: *const ShardMeta, name: []const u8, expected_bytes: usize) !TensorLoc {
        const loc = self.locs.get(name) orelse {
            std.debug.print("nemochonk: missing tensor {s}\n", .{name});
            return error.MissingTensor;
        };
        if (expected_bytes > 0 and loc.byte_len != expected_bytes) {
            std.debug.print("nemochonk: tensor {s} size mismatch: got {d}, want {d}\n", .{ name, loc.byte_len, expected_bytes });
            return error.TensorShapeMismatch;
        }
        return loc;
    }

    pub fn deinit(self: *ShardMeta) void {
        self.arena.deinit();
    }
};

pub const ShortlistTee = struct {
    vocab_to_slot: []const u32, // 0xFFFFFFFF = not in shortlist
    row_bytes: usize,
    dst_buf: Buffer,
};

pub const CopyJob = struct {
    shard_idx: u32,
    src_off: usize,
    len: usize,
    dst_buf: Buffer,
    dst_off: usize,
    tee: ?ShortlistTee = null,
    host_dst: ?[]u8 = null,
};

pub const StreamPlanner = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    arena: *SlabArena,
    meta: *const ShardMeta,
    copies: std.ArrayList(CopyJob) = .empty,

    pub fn deinit(self: *StreamPlanner) void {
        self.copies.deinit(self.a);
    }

    pub fn scheduleRaw(self: *StreamPlanner, name: []const u8, expected_bytes: usize) !BufferRef {
        return self.scheduleRawHost(name, expected_bytes, null);
    }

    pub fn scheduleRawHost(self: *StreamPlanner, name: []const u8, expected_bytes: usize, host_dst: ?[]u8) !BufferRef {
        const loc = try self.meta.find(name, expected_bytes);
        const slot = try self.arena.alloc(loc.byte_len);
        try self.copies.append(self.a, .{
            .shard_idx = loc.shard_idx,
            .src_off = loc.file_off,
            .len = loc.byte_len,
            .dst_buf = slot.buf,
            .dst_off = slot.off,
            .host_dst = host_dst,
        });
        return slot.ref;
    }

    pub fn scheduleToBuf(self: *StreamPlanner, name: []const u8, expected_bytes: usize, dst_buf: Buffer, dst_off: usize) !void {
        const loc = try self.meta.find(name, expected_bytes);
        try self.copies.append(self.a, .{
            .shard_idx = loc.shard_idx,
            .src_off = loc.file_off,
            .len = loc.byte_len,
            .dst_buf = dst_buf,
            .dst_off = dst_off,
        });
    }

    pub fn scheduleToBufWithTee(
        self: *StreamPlanner,
        name: []const u8,
        expected_bytes: usize,
        dst_buf: Buffer,
        dst_off: usize,
        tee: ?ShortlistTee,
    ) !void {
        const loc = try self.meta.find(name, expected_bytes);
        try self.copies.append(self.a, .{
            .shard_idx = loc.shard_idx,
            .src_off = loc.file_off,
            .len = loc.byte_len,
            .dst_buf = dst_buf,
            .dst_off = dst_off,
            .tee = tee,
        });
    }

    pub fn denseBytes(rows: u32, K: u32) usize {
        return @as(usize, rows) * K * 2;
    }

    pub fn scheduleDense(self: *StreamPlanner, name: []const u8, N: u32, K: u32) !DenseWeight {
        const bytes = denseBytes(N, K);
        const slot = try self.arena.alloc(bytes);
        try self.scheduleToBuf(name, bytes, slot.buf, slot.off);
        return .{ .ref = slot.ref, .N = N, .K = K };
    }

    pub fn scheduleFused(self: *StreamPlanner, items: []const struct { name: []const u8, rows: u32 }, K: u32) !DenseWeight {
        var total_N: u32 = 0;
        for (items) |it| total_N += it.rows;
        const slot = try self.arena.alloc(denseBytes(total_N, K));
        var cur_off = slot.off;
        for (items) |it| {
            const bytes = denseBytes(it.rows, K);
            try self.scheduleToBuf(it.name, bytes, slot.buf, cur_off);
            cur_off += bytes;
        }
        return .{ .ref = slot.ref, .N = total_N, .K = K };
    }

    fn uploadSlice(ctx: *gpu.Context, buf: Buffer, off: usize, data: []const u8) !void {
        if (buf.ptr) |ptr| {
            @memcpy(ptr[off .. off + data.len], data);
            ctx.flushMapped(buf, off, data.len);
        } else {
            try ctx.upload(buf, off, data);
        }
    }

    /// Execute ALL scheduled exact BF16 & native MXFP4 copies in ONE ascending ReadFile pass per shard!
    pub fn executeStreaming(self: *StreamPlanner) !void {
        const bounce = try self.a.alloc(u8, 16 * 1024 * 1024);
        defer self.a.free(bounce);

        const CopyRef = struct { src_off: usize, idx: usize };
        const Less = struct {
            fn lt(_: void, lhs: CopyRef, rhs: CopyRef) bool {
                return lhs.src_off < rhs.src_off;
            }
        };

        var ops: std.ArrayList(CopyRef) = .empty;
        defer ops.deinit(self.a);

        for (self.meta.paths.items, 0..) |path, sidx_usize| {
            const sidx: u32 = @intCast(sidx_usize);
            ops.clearRetainingCapacity();
            for (self.copies.items, 0..) |cj, idx| {
                if (cj.shard_idx == sidx) try ops.append(self.a, .{ .src_off = cj.src_off, .idx = idx });
            }
            if (ops.items.len == 0) continue;
            std.mem.sort(CopyRef, ops.items, {}, Less.lt);

            var rd = try ShardReader.open(self.a, path);
            defer rd.close();

            for (ops.items) |op| {
                const cj = self.copies.items[op.idx];
                if (cj.tee) |tee| {
                    // Align chunk size to exact whole rows so ASCII_32K draft shortlist tees cleanly from cached.
                    const chunk_rows = @max(@as(usize, 1), bounce.len / tee.row_bytes);
                    const chunk_bytes = chunk_rows * tee.row_bytes;
                    var done: usize = 0;
                    var row_cur: usize = 0;
                    while (done < cj.len) {
                        const n = @min(chunk_bytes, cj.len - done);
                        try rd.readAt(cj.src_off + done, bounce[0..n]);
                        try uploadSlice(self.ctx, cj.dst_buf, cj.dst_off + done, bounce[0..n]);
                        const nrows = n / tee.row_bytes;
                        for (0..nrows) |ri| {
                            const slot = tee.vocab_to_slot[row_cur + ri];
                            if (slot != 0xFFFFFFFF) {
                                const src_row = bounce[ri * tee.row_bytes .. (ri + 1) * tee.row_bytes];
                                try uploadSlice(self.ctx, tee.dst_buf, @as(usize, slot) * tee.row_bytes, src_row);
                            }
                        }
                        row_cur += nrows;
                        done += n;
                    }
                } else {
                    var done: usize = 0;
                    while (done < cj.len) {
                        const n = @min(bounce.len, cj.len - done);
                        try rd.readAt(cj.src_off + done, bounce[0..n]);
                        if (cj.host_dst) |hd| {
                            if (done + n <= hd.len) @memcpy(hd[done .. done + n], bounce[0..n]);
                        }
                        try uploadSlice(self.ctx, cj.dst_buf, cj.dst_off + done, bounce[0..n]);
                        done += n;
                    }
                }
            }
        }
    }
};
