// Sequential streaming safetensors shard reader with POSIX_FADV_DONTNEED page-cache dropping (keeps WSL2 vmmemWSL
const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys").c;
const st = @import("core").safetensors;
const config = @import("../config.zig");

const linux_fadvise = struct {
    extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
};

const POSIX_FADV_DONTNEED: c_int = 4;
const max_pread: usize = 1 << 30;

pub const DType = enum {
    bf16,
    f16,
    i16,
    i32,
    f32,
    u8,

    pub fn size(d: DType) usize {
        return switch (d) {
            .bf16, .f16, .i16 => 2,
            .f32, .i32 => 4,
            .u8 => 1,
        };
    }
};

pub const TensorLoc = struct {
    shard: u32,
    offset: u64,
    bytes: usize,
    dtype: DType,
    shape: [4]u32,
    rank: u8,

    pub fn expect(t: TensorLoc, dtype: DType, shape: []const u32) !void {
        if (t.dtype != dtype or t.rank != shape.len or !std.mem.eql(u32, t.shape[0..t.rank], shape)) {
            if (!builtin.is_test) std.log.err("nemochonk_cuda: tensor is {s} {any}, expected {s} {any}", .{ @tagName(t.dtype), t.shape[0..t.rank], @tagName(dtype), shape });
            return error.TensorShape;
        }
    }
};

pub const ShardFile = struct {
    path: [:0]const u8,
    fd: sys.fd_t = -1,
    file_size: u64 = 0,
};

pub fn isTextTensor(name: []const u8) bool {
    if (std.mem.startsWith(u8, name, "vision_encoder.")) return false;
    if (std.mem.startsWith(u8, name, "patch_merger.")) return false;
    if (std.mem.startsWith(u8, name, "pre_mm_projector_norm.")) return false;
    if (std.mem.startsWith(u8, name, "vision_language_adapter.")) return false;
    if (std.mem.startsWith(u8, name, "mm_embeddings.")) return false;
    return true;
}

fn preadAll(fd: sys.fd_t, buf: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const at = std.math.add(u64, offset, done) catch return error.ShardReadFailed;
        const off = std.math.cast(sys.off_t, at) orelse return error.ShardReadFailed;
        const n = sys.pread(fd, buf.ptr + done, @min(buf.len - done, max_pread), off);
        if (n < 0 and sys.errno(n) == .INTR) continue;
        if (n <= 0) return error.ShardReadFailed;
        done += @intCast(n);
    }
}

pub const Shards = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    dir: []const u8 = "",
    cfg: config.Config = .{},
    files: std.ArrayList(ShardFile) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorLoc) = .empty,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Shards {
        return openWith(gpa, io, dir, false);
    }

    pub fn openWith(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, load_vision: bool) !Shards {
        var s = Shards{ .gpa = gpa, .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer s.deinit();
        const a = s.arena.allocator();
        s.dir = try a.dupe(u8, dir);

        const cfg_path = try std.fs.path.join(a, &.{ dir, "params.json" });
        const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(16 << 20));
        s.cfg = try config.parse(a, cfg_text);

        const index_text = blk: {
            const p1 = try std.fs.path.join(a, &.{ dir, "consolidated.safetensors.index.json" });
            break :blk std.Io.Dir.cwd().readFileAlloc(io, p1, a, .limited(st.index.max_bytes)) catch |err| switch (err) {
                error.FileNotFound => {
                    const p2 = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
                    break :blk try std.Io.Dir.cwd().readFileAlloc(io, p2, a, .limited(st.index.max_bytes));
                },
                else => return err,
            };
        };

        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, index_text, .{});
        const map = try st.index.weightMap(parsed);

        var file_of = std.StringHashMapUnmanaged(u32){};
        for (map.keys(), map.values()) |name, value| {
            if (!load_vision and !isTextTensor(name)) continue;
            const fname = value.string;
            const gop = try file_of.getOrPut(a, fname);
            if (!gop.found_existing) {
                gop.value_ptr.* = @intCast(s.files.items.len);
                const full_z = try std.fs.path.joinZ(a, &.{ dir, fname });
                try s.files.append(a, .{ .path = full_z });
            }
        }

        // Open each shard fd and parse ONLY its small JSON header (never mmaps the 59 GiB!).
        for (s.files.items, 0..) |*f, shard_idx| {
            const fd = sys.open(f.path.ptr, .{ .ACCMODE = .RDONLY });
            if (fd < 0) {
                std.log.err("nemochonk_cuda: cannot open shard {s}", .{f.path});
                return error.ShardOpenFailed;
            }
            f.fd = fd;
            const stat = try std.Io.Dir.cwd().statFile(io, std.mem.sliceTo(f.path, 0), .{});
            f.file_size = stat.size;
            if (f.file_size < 8) return error.BadSafetensors;

            var hdr_len_bytes: [8]u8 = undefined;
            try preadAll(fd, &hdr_len_bytes, 0);
            const hdr_len = try st.headerSize(std.mem.readInt(u64, &hdr_len_bytes, .little), @intCast(f.file_size));
            const data_off: u64 = 8 + hdr_len;
            const hdr_buf = try gpa.alloc(u8, hdr_len);
            defer gpa.free(hdr_buf);
            try preadAll(fd, hdr_buf, 8);
            if (builtin.os.tag == .linux) _ = linux_fadvise.posix_fadvise(fd, 0, @intCast(data_off), POSIX_FADV_DONTNEED);

            const header = try st.parseHeader(a, hdr_buf, @intCast(f.file_size - data_off));
            for (header.keys(), header.values()) |key, value| {
                if (!load_vision and !isTextTensor(key)) continue;
                // A prepared checkpoint can redirect a dense tensor while retaining this shard for experts.
                const owner = map.get(key) orelse continue;
                if ((file_of.get(owner.string) orelse return error.BadIndex) != shard_idx) continue;
                if (value.rank > 4) continue;
                const dt: DType = switch (value.dtype) {
                    .bf16 => .bf16,
                    .f16 => .f16,
                    .i16 => .i16,
                    .i32 => .i32,
                    .f32 => .f32,
                    .u8 => .u8,
                    else => continue,
                };
                var loc: TensorLoc = .{
                    .shard = @intCast(shard_idx),
                    .offset = data_off + value.begin,
                    .bytes = value.end - value.begin,
                    .dtype = dt,
                    .shape = .{ 1, 1, 1, 1 },
                    .rank = value.rank,
                };
                for (value.shape[0..value.rank], 0..) |dim, i| {
                    loc.shape[i] = std.math.cast(u32, dim) orelse return error.BadSafetensors;
                }
                const slot = try s.tensors.getOrPut(a, key);
                if (slot.found_existing) return error.DuplicateTensor;
                slot.value_ptr.* = loc;
            }
        }
        return s;
    }

    pub fn get(s: *const Shards, name: []const u8, dtype: DType, shape: []const u32) !TensorLoc {
        const loc = s.tensors.get(name) orelse {
            if (!builtin.is_test) std.log.err("nemochonk_cuda: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        if (shape.len > 0) try loc.expect(dtype, shape) else if (loc.dtype != dtype) return error.TensorShape;
        return loc;
    }

    pub fn getOptional(s: *const Shards, name: []const u8, dtype: DType, shape: []const u32) !?TensorLoc {
        const loc = s.tensors.get(name) orelse return null;
        if (shape.len > 0) try loc.expect(dtype, shape) else if (loc.dtype != dtype) return error.TensorShape;
        return loc;
    }

    pub fn hasExl3(s: *const Shards) bool {
        var it = s.tensors.keyIterator();
        while (it.next()) |k| {
            if (std.mem.endsWith(u8, k.*, ".trellis") or std.mem.endsWith(u8, k.*, ".experts.active_i")) return true;
        }
        return false;
    }

    pub fn readRangeSingle(s: *const Shards, shard: u32, offset: u64, dst: []u8) !void {
        try preadAll(s.files.items[shard].fd, dst, offset);
    }

    pub fn readRange(s: *const Shards, shard: u32, offset: u64, dst: []u8) !void {
        const fd = s.files.items[shard].fd;
        if (dst.len < 4 * 1024 * 1024) {
            try preadAll(fd, dst, offset);
            return;
        }
        const n_threads = 4;
        const Worker = struct {
            fd: sys.fd_t,
            buf: []u8,
            off: u64,
            ok: bool = false,
            fn run(w: *@This()) void {
                preadAll(w.fd, w.buf, w.off) catch return;
                w.ok = true;
            }
        };
        const chunk = (dst.len + n_threads - 1) / n_threads;
        var ws: [n_threads]Worker = undefined;
        var threads: [n_threads - 1]?std.Thread = .{ null, null, null };
        for (0..n_threads) |i| {
            const b0 = @min(i * chunk, dst.len);
            const b1 = @min(b0 + chunk, dst.len);
            ws[i] = .{ .fd = fd, .buf = dst[b0..b1], .off = offset + b0 };
        }
        for (0..n_threads - 1) |i| {
            if (ws[i + 1].buf.len > 0) {
                threads[i] = std.Thread.spawn(.{}, Worker.run, .{&ws[i + 1]}) catch null;
                if (threads[i] == null) ws[i + 1].run();
            } else {
                ws[i + 1].ok = true;
            }
        }
        ws[0].run();
        for (threads) |mt| if (mt) |t| t.join();
        for (ws) |w| if (!w.ok) return error.ShardReadFailed;
    }

    pub fn dropShardUpTo(s: *const Shards, shard: u32, end_off: u64) void {
        if (builtin.os.tag == .linux) {
            const fd = s.files.items[shard].fd;
            const len: i64 = @intCast(end_off & ~@as(u64, 4095));
            if (fd >= 0 and len > 0) _ = linux_fadvise.posix_fadvise(fd, 0, len, POSIX_FADV_DONTNEED);
        }
    }

    pub fn dropShardCache(s: *const Shards, shard: u32) void {
        if (builtin.os.tag == .linux) {
            const fd = s.files.items[shard].fd;
            if (fd >= 0) _ = linux_fadvise.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }

    pub fn deinit(s: *Shards) void {
        for (s.files.items) |*f| {
            if (f.fd >= 0) {
                if (builtin.os.tag == .linux) _ = linux_fadvise.posix_fadvise(f.fd, 0, 0, POSIX_FADV_DONTNEED);
                _ = sys.close(f.fd);
                f.fd = -1;
            }
        }
        s.arena.deinit();
    }
};

test "preadAll reads positional ranges and refuses past EOF" {
    std.testing.refAllDecls(Shards);
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data = "0123456789abcdef";
    try tmp.dir.writeFile(io, .{ .sub_path = "shard.bin", .data = data });
    const path = try tmp.dir.realPathFileAlloc(io, "shard.bin", a);
    defer a.free(path);
    const z = try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    const fd = sys.open(z, .{ .ACCMODE = .RDONLY });
    try std.testing.expect(fd >= 0);
    defer _ = sys.close(fd);

    var head: [6]u8 = undefined;
    try preadAll(fd, &head, 0);
    try std.testing.expectEqualStrings("012345", &head);

    var mid: [5]u8 = undefined;
    try preadAll(fd, &mid, 7);
    try std.testing.expectEqualStrings("789ab", &mid);

    var tail: [4]u8 = undefined;
    try std.testing.expectError(error.ShardReadFailed, preadAll(fd, &tail, data.len - 2));
    try std.testing.expectError(error.ShardReadFailed, preadAll(fd, &tail, std.math.maxInt(u64)));
}
