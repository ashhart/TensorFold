//! Fast multi-shard Safetensors reader with POSIX pread across shards.
const std = @import("std");
const config = @import("config.zig");
const Allocator = std.mem.Allocator;

pub const DType = enum {
    bf16,
    f32,
    u8,
    f16,
    f8_e4m3,
    other,
};

pub const TensorInfo = struct {
    shard_idx: u16,
    dtype: DType,
    data_offset: u64, // absolute byte offset inside shard file
    nbytes: u64,
    rank: u8,
    shape: [4]u64,
};

pub const Shard = struct {
    path: []u8,
    fd: std.c.fd_t,
    data_base: u64,
};

pub const SafetensorsIndex = struct {
    gpa: Allocator,
    shards: []Shard,
    tensors: std.StringHashMapUnmanaged(TensorInfo),

    pub fn open(gpa: Allocator, model_dir: []const u8) !SafetensorsIndex {
        const idx_path = try std.fs.path.join(gpa, &.{ model_dir, "consolidated.safetensors.index.json" });
        defer gpa.free(idx_path);
        const idx_bytes = try config.readFileAlloc(gpa, idx_path);
        defer gpa.free(idx_bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, idx_bytes, .{});
        defer parsed.deinit();
        const wmap = parsed.value.object.get("weight_map").?.object;

        // Collect unique shard filenames
        var shard_names: std.StringHashMapUnmanaged(u16) = .empty;
        defer shard_names.deinit(gpa);
        var shard_list: std.ArrayListUnmanaged(Shard) = .empty;
        errdefer {
            for (shard_list.items) |s| {
                _ = std.c.close(s.fd);
                gpa.free(s.path);
            }
            shard_list.deinit(gpa);
        }

        var it = wmap.iterator();
        while (it.next()) |entry| {
            const fname = entry.value_ptr.string;
            if (!shard_names.contains(fname)) {
                const full = try std.fs.path.join(gpa, &.{ model_dir, fname });
                const c_full = try gpa.dupeSentinel(u8, full, 0);
                defer gpa.free(c_full);
                const fd = std.c.open(c_full.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
                if (fd < 0) {
                    gpa.free(full);
                    return error.ShardOpenFailed;
                }
                const sidx: u16 = @intCast(shard_list.items.len);
                try shard_list.append(gpa, .{ .path = full, .fd = fd, .data_base = 0 });
                try shard_names.put(gpa, fname, sidx);
            }
        }

        var tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty;
        errdefer {
            var kit = tensors.keyIterator();
            while (kit.next()) |k| gpa.free(k.*);
            tensors.deinit(gpa);
        }
        try tensors.ensureTotalCapacity(gpa, @intCast(wmap.count()));

        // Parse each shard's 8-byte header length + JSON header
        for (shard_list.items, 0..) |*sh, sidx| {
            var len_buf: [8]u8 = undefined;
            if (std.c.pread(sh.fd, &len_buf, 8, 0) != 8) return error.HeaderReadFailed;
            const hlen = std.mem.readInt(u64, &len_buf, .little);
            sh.data_base = 8 + hlen;

            const hbuf = try gpa.alloc(u8, @intCast(hlen));
            defer gpa.free(hbuf);
            var off: usize = 0;
            while (off < hbuf.len) {
                const n = std.c.pread(sh.fd, hbuf.ptr + off, hbuf.len - off, @intCast(8 + off));
                if (n <= 0) return error.HeaderReadFailed;
                off += @intCast(n);
            }

            const hp = try std.json.parseFromSlice(std.json.Value, gpa, hbuf, .{});
            defer hp.deinit();
            var hit = hp.value.object.iterator();
            while (hit.next()) |entry| {
                const name = entry.key_ptr.*;
                if (std.mem.eql(u8, name, "__metadata__")) continue;
                const obj = entry.value_ptr.object;
                const dt_str = obj.get("dtype").?.string;
                const dt: DType = if (std.mem.eql(u8, dt_str, "BF16"))
                    .bf16
                else if (std.mem.eql(u8, dt_str, "F32"))
                    .f32
                else if (std.mem.eql(u8, dt_str, "U8"))
                    .u8
                else if (std.mem.eql(u8, dt_str, "F16"))
                    .f16
                else if (std.mem.eql(u8, dt_str, "F8_E4M3"))
                    .f8_e4m3
                else
                    .other;

                const offs = obj.get("data_offsets").?.array.items;
                const start: u64 = @intCast(offs[0].integer);
                const end: u64 = @intCast(offs[1].integer);

                const sh_arr = obj.get("shape").?.array.items;
                var shape = [4]u64{ 0, 0, 0, 0 };
                const rank: u8 = @intCast(@min(sh_arr.len, 4));
                for (0..rank) |ri| shape[ri] = @intCast(sh_arr[ri].integer);

                const name_dup = try gpa.dupe(u8, name);
                try tensors.put(gpa, name_dup, .{
                    .shard_idx = @intCast(sidx),
                    .dtype = dt,
                    .data_offset = sh.data_base + start,
                    .nbytes = end - start,
                    .rank = rank,
                    .shape = shape,
                });
            }
        }

        return .{
            .gpa = gpa,
            .shards = try shard_list.toOwnedSlice(gpa),
            .tensors = tensors,
        };
    }

    pub fn deinit(self: *SafetensorsIndex) void {
        var kit = self.tensors.keyIterator();
        while (kit.next()) |k| self.gpa.free(k.*);
        self.tensors.deinit(self.gpa);
        for (self.shards) |s| {
            _ = std.c.close(s.fd);
            self.gpa.free(s.path);
        }
        self.gpa.free(self.shards);
        self.* = undefined;
    }

    pub fn get(self: *const SafetensorsIndex, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    /// Thread-safe pread of an entire tensor into `dst` (dst.len must == info.nbytes).
    pub fn readInto(self: *const SafetensorsIndex, info: TensorInfo, dst: []u8) !void {
        if (dst.len != info.nbytes) return error.SizeMismatch;
        const fd = self.shards[info.shard_idx].fd;
        var off: usize = 0;
        while (off < dst.len) {
            const n = std.c.pread(fd, dst.ptr + off, dst.len - off, @intCast(info.data_offset + off));
            if (n <= 0) return error.PreadFailed;
            off += @intCast(n);
        }
    }
};
