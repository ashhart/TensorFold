//! Page-cache-evicting indexed .safetensors shard reader for large single-Mac GLM-5.3 checkpoints.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const st = @import("../../core/safetensors.zig");
const ckpt = @import("../../core/checkpoint.zig");
const file_cache = @import("../../core/checkpoint_file_cache.zig");

pub const TensorLoc = struct {
    shard: u32,
    offset: u64,
    len: usize,
    dtype: st.DType,
    rank: u8,
    shape: [st.max_rank]usize,

    pub fn is(self: TensorLoc, dtype: st.DType, shape: []const usize) bool {
        if (self.dtype != dtype or self.rank != shape.len) return false;
        for (shape, 0..) |d, i| if (self.shape[i] != d) return false;
        return true;
    }
};

/// O(1) indexed, page-cache-evicting (.safetensors) shard reader for huge checkpoints on unified memory.
pub const ShardReader = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    fds: []platform.c.fd_t,
    touched: []bool,
    index: std.StringHashMapUnmanaged(TensorLoc) = .empty,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !ShardReader {
        const paths = try ckpt.shardFiles(gpa, io, dir);
        defer ckpt.freeShardFiles(gpa, paths);

        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const fds = try gpa.alloc(platform.c.fd_t, paths.len);
        errdefer gpa.free(fds);
        const touched = try gpa.alloc(bool, paths.len);
        errdefer gpa.free(touched);
        @memset(touched, false);
        var opened: usize = 0;
        errdefer for (fds[0..opened]) |fd| {
            _ = platform.c.close(fd);
        };

        var index: std.StringHashMapUnmanaged(TensorLoc) = .empty;
        errdefer index.deinit(gpa);

        for (paths, 0..) |path, s_idx| {
            const fd = platform.c.open(path.ptr, .{ .ACCMODE = .RDONLY });
            if (fd < 0) return error.OpenShardFailed;
            fds[s_idx] = fd;
            opened += 1;

            if (builtin.os.tag == .macos) {
                // Evict any stale file-cache pages already resident from HF download or prior runs.
                file_cache.release(fd);
                // Bypass the macOS unified buffer cache on all subsequent pread calls.
                if (platform.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1)) < 0) {
                    std.log.warn("glm_dsa (EXL3): fcntl(F_NOCACHE) failed for shard {d}", .{s_idx});
                }
            }

            const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
            if (end < 8) return error.BadSafetensors;
            const file_len: usize = @intCast(end);

            var hlen_bytes: [8]u8 = undefined;
            try preadAll(fd, &hlen_bytes, 0);
            const hlen: usize = std.mem.readInt(u64, &hlen_bytes, .little);
            if (hlen == 0 or 8 + hlen > file_len) return error.BadSafetensors;

            const json_buf = try gpa.alloc(u8, hlen);
            defer gpa.free(json_buf);
            try preadAll(fd, json_buf, 8);

            var hdr = try st.parseHeader(aa, json_buf, file_len - 8 - hlen);
            try index.ensureUnusedCapacity(gpa, @intCast(hdr.count()));
            var it = hdr.iterator();
            while (it.next()) |kv| {
                const e = kv.value_ptr.*;
                index.putAssumeCapacity(kv.key_ptr.*, .{
                    .shard = @intCast(s_idx),
                    .offset = 8 + hlen + e.begin,
                    .len = e.end - e.begin,
                    .dtype = e.dtype,
                    .rank = e.rank,
                    .shape = e.shape,
                });
            }
        }

        std.log.info("glm_dsa (EXL3): indexed {d} tensors across {d} shards (msync cache eviction enabled)", .{ index.count(), fds.len });
        return .{ .gpa = gpa, .arena = arena, .fds = fds, .touched = touched, .index = index };
    }

    pub fn deinit(self: *ShardReader) void {
        self.evictTouched();
        for (self.fds) |fd| _ = platform.c.close(fd);
        self.gpa.free(self.fds);
        self.gpa.free(self.touched);
        self.index.deinit(self.gpa);
        self.arena.deinit();
    }

    /// Evict file-cache pages for every shard read since the last call (keeps macOS UBC near 0 GiB).
    pub fn evictTouched(self: *ShardReader) void {
        for (self.touched, 0..) |*t, i| {
            if (!t.*) continue;
            file_cache.release(self.fds[i]);
            t.* = false;
        }
    }

    pub fn has(self: *const ShardReader, name: []const u8) bool {
        return self.index.contains(name);
    }

    pub fn get(self: *const ShardReader, name: []const u8) !TensorLoc {
        return self.index.get(name) orelse {
            std.log.err("glm_dsa (EXL3): missing tensor {s}", .{name});
            return error.MissingTensor;
        };
    }

    pub fn expect(self: *const ShardReader, name: []const u8, dtype: st.DType, shape: []const usize) !TensorLoc {
        const loc = try self.get(name);
        if (!loc.is(dtype, shape)) {
            std.log.err("glm_dsa (EXL3): {s} unexpected dtype/shape", .{name});
            return error.UnexpectedTensor;
        }
        return loc;
    }

    pub fn readInto(self: *ShardReader, loc: TensorLoc, dst: []u8) !void {
        if (dst.len != loc.len) return error.UnexpectedTensor;
        try preadAll(self.fds[loc.shard], dst, loc.offset);
        self.touched[loc.shard] = true;
    }
};

fn preadAll(fd: platform.c.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const chunk = @min(dst.len - done, 256 * 1024 * 1024);
        const n = platform.c.pread(fd, dst.ptr + done, chunk, @intCast(offset + done));
        if (n < 0) {
            const err = std.posix.errno(n);
            if (err == .INTR) continue;
            return error.ReadShardFailed;
        }
        if (n == 0) return error.UnexpectedEof;
        done += @intCast(n);
    }
}

test "TensorLoc.is validates dtype, rank and dimensions" {
    var shape: [st.max_rank]usize = @splat(0);
    shape[0] = 6144;
    shape[1] = 1536;
    const loc: TensorLoc = .{ .shard = 0, .offset = 0, .len = 6144 * 1536 * 2, .dtype = .bf16, .rank = 2, .shape = shape };
    try std.testing.expect(loc.is(.bf16, &.{ 6144, 1536 }));
    try std.testing.expect(!loc.is(.f16, &.{ 6144, 1536 }));
    try std.testing.expect(!loc.is(.bf16, &.{6144}));
    try std.testing.expect(!loc.is(.bf16, &.{ 6144, 1535 }));
}
