//! Direct safetensors header index and thread-safe POSIX pread loader for GLM-5.4 (zero 780 GB mmap).
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const st = @import("core_bridge").safetensors;

extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;
extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;

const f_nocache_macos: c_int = 48;

pub const TensorLoc = struct {
    file_idx: u16,
    file_offset: u64,
    byte_len: u64,
    dtype: st.DType,
    rank: u8,
    shape: [5]u32 = .{ 1, 1, 1, 1, 1 },

    pub fn expect(self: TensorLoc, dtype: st.DType, want: []const u32) !void {
        if (self.dtype != dtype or self.rank != want.len) return error.TensorShape;
        for (want, 0..) |d, i| if (self.shape[i] != d) return error.TensorShape;
    }

    pub fn expectAny(self: TensorLoc, want: []const u32) !void {
        if (self.rank != want.len) return error.TensorShape;
        for (want, 0..) |d, i| if (self.shape[i] != d) return error.TensorShape;
    }
};

const ShardFile = struct {
    path: [:0]const u8,
    fd: c_int = -1,
    size: u64 = 0,
    map: ?mtl.MappedFile = null,
    buf: ?mtl.Buffer = null,
};

/// Parse 1-based shard index from `model-NNNNN-of-MMMMM.safetensors`.
pub fn shardNumber(path: []const u8) ?u32 {
    const base = std.fs.path.basename(path);
    const pfx = "model-";
    if (!std.mem.startsWith(u8, base, pfx)) return null;
    const rest = base[pfx.len..];
    const dash = std.mem.indexOfScalar(u8, rest, '-') orelse return null;
    return std.fmt.parseInt(u32, rest[0..dash], 10) catch null;
}

/// Deterministic zero-overlap 2-rank shard partition for EP=2 (~47% Rank 0, ~53% Rank 1).
pub fn isRank0EpShard(path: []const u8) bool {
    const n = shardNumber(path) orelse return true;
    return ((n % 4) < 2) and ((n % 32) != 1);
}

pub const Shards = struct {
    arena: std.heap.ArenaAllocator,
    files: std.ArrayListUnmanaged(ShardFile) = .empty,
    where: std.StringHashMapUnmanaged(TensorLoc) = .empty,

    fn raiseNofileLimit() void {
        if (builtin.os.tag != .macos and builtin.os.tag != .linux) return;
        var lim: std.c.rlimit = undefined;
        if (std.c.getrlimit(.NOFILE, &lim) != 0) return;
        const want: @TypeOf(lim.cur) = @min(lim.max, 4096);
        if (lim.cur < want) {
            lim.cur = want;
            _ = std.c.setrlimit(.NOFILE, &lim);
        }
    }

    fn tensorLayerIndex(name: []const u8) ?u32 {
        const needle = ".layers.";
        const pos = std.mem.indexOf(u8, name, needle) orelse return null;
        const rest = name[pos + needle.len ..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        return std.fmt.parseInt(u32, rest[0..dot], 10) catch null;
    }

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Shards {
        return openFiltered(gpa, io, dir, null, null);
    }

    /// Open checkpoint shards; when layer_lo/layer_hi are set, only open shards holding those layers.
    pub fn openEpRank1(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer_lo: u32, layer_hi: u32) !Shards {
        return openFilteredEx(gpa, io, dir, layer_lo, layer_hi, true);
    }

    pub fn openFiltered(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer_lo: ?u32, layer_hi: ?u32) !Shards {
        return openFilteredEx(gpa, io, dir, layer_lo, layer_hi, false);
    }

    fn openFilteredEx(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer_lo: ?u32, layer_hi: ?u32, ep_rank1_only: bool) !Shards {
        raiseNofileLimit();
        var s: Shards = .{ .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer s.deinit();
        const a = s.arena.allocator();

        const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        const idx_bytes = std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(64 << 20)) catch |err| switch (err) {
            error.FileNotFound => {
                const single = try std.fs.path.joinZ(a, &.{ dir, "model.safetensors" });
                try s.addShard(a, single);
                return s;
            },
            else => return err,
        };

        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, idx_bytes, .{}) catch return error.BadIndex;
        if (parsed != .object) return error.BadIndex;
        const wm = parsed.object.get("weight_map") orelse return error.BadIndex;
        if (wm != .object) return error.BadIndex;

        var seen = std.StringHashMapUnmanaged(void).empty;
        for (wm.object.keys(), wm.object.values()) |key, val| {
            if (val != .string) return error.BadIndex;
            if (layer_lo != null or layer_hi != null) {
                const li = tensorLayerIndex(key) orelse continue;
                if (layer_lo) |lo| if (li < lo) continue;
                if (layer_hi) |hi| if (li >= hi) continue;
            }
            if (ep_rank1_only and (std.mem.indexOf(u8, key, ".mlp.experts.") == null or isRank0EpShard(val.string))) continue;
            const gop = try seen.getOrPut(a, val.string);
            if (!gop.found_existing) {
                const full = try std.fs.path.joinZ(a, &.{ dir, val.string });
                try s.addShard(a, full);
            }
        }
        return s;
    }

    fn addShard(s: *Shards, a: std.mem.Allocator, path: [:0]const u8) !void {
        var fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.OpenShardFailed;
        errdefer if (fd >= 0) {
            _ = std.c.close(fd);
        };

        var st_buf: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st_buf) != 0) return error.StatFailed;
        const file_size: u64 = std.math.cast(u64, st_buf.size) orelse return error.BadSafetensors;
        if (file_size < 8) return error.BadSafetensors;

        var len_buf: [8]u8 = undefined;
        try preadExactFd(fd, 0, &len_buf);
        const hlen = try st.headerSize(std.mem.readInt(u64, &len_buf, .little), file_size);
        const hdr_bytes = try a.alloc(u8, hlen);
        defer a.free(hdr_bytes);
        try preadExactFd(fd, 8, hdr_bytes);

        const data_off: u64 = 8 + @as(u64, hlen);
        const data_len: usize = std.math.cast(usize, file_size - data_off) orelse return error.BadSafetensors;
        var header = try st.parseHeader(a, hdr_bytes, data_len);
        defer header.deinit(a);

        const fidx: u16 = std.math.cast(u16, s.files.items.len) orelse return error.TooManyShards;
        try s.files.append(a, .{ .path = path, .fd = fd, .size = file_size });
        fd = -1; // ownership moved to s.files; s.deinit() closes it on subsequent error

        for (header.keys(), header.values()) |name, entry| {
            if (entry.rank > 5) return error.TensorShape;
            var loc: TensorLoc = .{
                .file_idx = fidx,
                .file_offset = data_off + @as(u64, entry.begin),
                .byte_len = @as(u64, entry.end - entry.begin),
                .dtype = entry.dtype,
                .rank = entry.rank,
            };
            for (0..entry.rank) |i| {
                loc.shape[i] = std.math.cast(u32, entry.shape[i]) orelse return error.TensorShape;
            }
            const gop = try s.where.getOrPut(a, name);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = loc;
        }
    }

    /// Zero-copy mmap + MTLBuffer(NoCopy) for one shard so pinned weights use clean file-backed pages.
    pub fn ensureMapped(s: *Shards, device: mtl.Device, file_idx: u16) !mtl.Buffer {
        if (file_idx >= s.files.items.len) return error.BadShardIndex;
        const f = &s.files.items[file_idx];
        if (f.buf) |b| return b;
        const map = try mtl.MappedFile.open(f.path.ptr);
        errdefer map.deinit();
        const buf = try device.bufferNoCopy(map.bytes.ptr, map.bytes.len, mtl.ResourceOptions.shared_untracked);
        f.map = map;
        f.buf = buf;
        return buf;
    }

    /// Enable macOS F_NOCACHE on unmapped shard FDs so cold-expert pread never evicts mapped loop pages.
    pub fn setNoCache(s: *Shards, on: bool) void {
        if (builtin.os.tag != .macos) return;
        const val: c_int = if (on) 1 else 0;
        for (s.files.items) |f| {
            if (f.fd >= 0 and f.buf == null) _ = fcntl(f.fd, f_nocache_macos, val);
        }
    }

    pub fn lookup(s: *const Shards, name: []const u8) ?TensorLoc {
        return s.where.get(name);
    }

    pub fn get(s: *const Shards, name: []const u8, dtype: st.DType, shape: []const u32) !TensorLoc {
        const loc = s.where.get(name) orelse {
            std.log.err("glm_loop: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        loc.expect(dtype, shape) catch |err| {
            std.log.err("glm_loop: tensor {s} is {s} {any}, expected {s} {any}", .{
                name, @tagName(loc.dtype), loc.shape[0..loc.rank], @tagName(dtype), shape,
            });
            return err;
        };
        return loc;
    }

    pub fn getOptional(s: *const Shards, name: []const u8, dtype: st.DType, shape: []const u32) !?TensorLoc {
        const loc = s.where.get(name) orelse return null;
        try loc.expect(dtype, shape);
        return loc;
    }

    pub fn readExact(s: *const Shards, loc: TensorLoc, dst: []u8) !void {
        if (dst.len != loc.byte_len) return error.ReadLengthMismatch;
        if (loc.file_idx >= s.files.items.len) return error.BadShardIndex;
        const f = s.files.items[loc.file_idx];
        if (loc.file_offset > f.size or loc.byte_len > f.size - loc.file_offset) return error.OutOfBounds;
        try preadExactFd(f.fd, loc.file_offset, dst);
    }

    pub fn deinit(s: *Shards) void {
        for (s.files.items) |*f| {
            if (f.buf) |b| b.deinit();
            if (f.map) |m| m.deinit();
            if (f.fd >= 0) _ = std.c.close(f.fd);
        }
        s.arena.deinit();
    }
};

fn preadExactFd(fd: c_int, start_off: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const off = std.math.cast(i64, start_off + done) orelse return error.OutOfBounds;
        const n = pread(fd, dst.ptr + done, dst.len - done, off);
        if (n < 0) {
            const err = std.c.errno(n);
            if (err == .INTR) continue;
            return error.ReadFailed;
        }
        if (n == 0) return error.ShortRead;
        done += @intCast(n);
    }
}
