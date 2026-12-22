//! Zero-copy safetensors shard loader for official Mistral 5 consolidated checkpoints (`params.json` +
const std = @import("std");
const mtl = @import("metal");
const st = @import("core_bridge").safetensors;
const config = @import("config.zig");
const store = @import("store.zig");
const sys = @import("sys").c;
const Stage = @import("shard_stage.zig").Stage(mtl.Device, mtl.Buffer, mtl.ResourceOptions.shared);

const Entry = struct {
    offset: usize,
    bytes: usize,
    dtype: st.DType,
    shape: [4]u32,
    rank: u8,
};

const File = struct {
    path: [:0]const u8,
    map: ?mtl.MappedFile = null,
    fd: ?sys.fd_t = null, // staged reads
    buffer: ?mtl.Buffer = null,
    entries: std.StringHashMapUnmanaged(Entry) = .empty,
};

fn isWantedTensor(name: []const u8, include_vision: bool) bool {
    if (std.mem.startsWith(u8, name, "vision_encoder.")) return include_vision;
    if (std.mem.startsWith(u8, name, "patch_merger.")) return include_vision;
    if (std.mem.startsWith(u8, name, "pre_mm_projector_norm.")) return include_vision;
    if (std.mem.startsWith(u8, name, "vision_language_adapter.")) return include_vision;
    if (std.mem.startsWith(u8, name, "mm_embeddings.")) return false;
    return true;
}

/// Bytes before the first tensor, from a file's first 8 and its size.
fn dataStart(first: *const [8]u8, size: usize) !usize {
    const data = 8 + try st.headerSize(std.mem.readInt(u64, first, .little), size);
    if (data % 8 != 0) return error.MisalignedShard;
    return data;
}

/// `bytes`: the file up to its first tensor.
fn parseShardHeader(a: std.mem.Allocator, bytes: []const u8, size: usize, include_vision: bool) !std.StringHashMapUnmanaged(Entry) {
    const data = bytes.len;
    const header = try st.parseHeader(a, bytes[8..], size - data);
    var out: std.StringHashMapUnmanaged(Entry) = .empty;
    for (header.keys(), header.values()) |key, value| {
        if (!isWantedTensor(key, include_vision)) continue;
        if (value.rank > 4) continue;
        if (value.dtype != .bf16 and value.dtype != .f16 and value.dtype != .i16 and value.dtype != .i32 and value.dtype != .f32 and value.dtype != .u8) continue;
        var entry: Entry = .{
            .offset = data + value.begin,
            .bytes = value.end - value.begin,
            .dtype = value.dtype,
            .shape = .{ 1, 1, 1, 1 },
            .rank = value.rank,
        };
        for (value.shape[0..value.rank], 0..) |dim, i| {
            entry.shape[i] = std.math.cast(u32, dim) orelse return error.BadSafetensors;
        }
        if (entry.offset % entry.dtype.size() != 0) return error.MisalignedTensor;
        const slot = try out.getOrPut(a, key);
        if (slot.found_existing) return error.DuplicateTensor;
        slot.value_ptr.* = entry;
    }
    return out;
}

fn readAll(fd: sys.fd_t, to: []u8, at: usize) !void {
    var done: usize = 0;
    while (done < to.len) {
        const n = sys.pread(fd, to.ptr + done, @min(to.len - done, 1 << 30), @intCast(at + done));
        if (n < 0 and std.posix.errno(n) == .INTR) continue;
        if (n <= 0) return error.ShardRead;
        done += @intCast(n);
    }
}

pub const Shards = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    device: mtl.Device,
    dir: []const u8 = "",
    cfg: config.Config = .{},
    files: std.ArrayList(File) = .empty,
    where: std.StringHashMapUnmanaged(u32) = .empty,
    include_vision: bool = false,
    /// Tensors are read into staging memory for a copy, past the file cache; null: the files are mapped for the GPU.
    stage: ?Stage = null,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, staged: bool) !Shards {
        return openWith(gpa, io, device, dir, false, staged);
    }

    pub fn openWith(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        dir: []const u8,
        include_vision: bool,
        staged: bool,
    ) !Shards {
        var s = Shards{ .gpa = gpa, .arena = std.heap.ArenaAllocator.init(gpa), .device = device, .include_vision = include_vision };
        if (staged) s.stage = .{ .a = gpa, .device = device };
        errdefer s.deinit();
        const a = s.arena.allocator();
        s.dir = try a.dupe(u8, dir);

        const cfg_path = try std.fs.path.join(a, &.{ dir, "params.json" });
        const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(16 << 20));
        s.cfg = try config.parse(a, cfg_text);

        // Official Mistral consolidated index, falling back to model.safetensors.index.json.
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
            if (!isWantedTensor(name, include_vision)) continue;
            const fname = value.string;
            const gop = try file_of.getOrPut(a, fname);
            if (!gop.found_existing) {
                gop.value_ptr.* = @intCast(s.files.items.len);
                try s.files.append(a, .{ .path = try std.fs.path.joinZ(a, &.{ dir, fname }) });
            }
            const slot = try s.where.getOrPut(a, name);
            if (slot.found_existing) return error.DuplicateTensor;
            slot.value_ptr.* = gop.value_ptr.*;
        }
        return s;
    }

    fn loadFile(s: *Shards, i: u32) !*File {
        const f = &s.files.items[i];
        if (f.buffer != null or f.fd != null) return f;
        const a = s.arena.allocator();
        if (s.stage != null) {
            const fd = sys.open(f.path, .{ .ACCMODE = .RDONLY });
            if (fd < 0) return error.ShardOpen;
            errdefer _ = sys.close(fd);
            _ = sys.fcntl(fd, sys.F.NOCACHE, @as(c_int, 1)); // else the file cache holds the model a second time
            const end = sys.lseek(fd, 0, sys.SEEK.END);
            if (end < 8) return error.BadSafetensors;
            const size: usize = @intCast(end);
            var first: [8]u8 = undefined;
            try readAll(fd, &first, 0);
            const head = try s.gpa.alloc(u8, try dataStart(&first, size));
            defer s.gpa.free(head);
            try readAll(fd, head, 0);
            f.entries = try parseShardHeader(a, head, size, s.include_vision);
            f.fd = fd;
            return f;
        }
        const map = try mtl.MappedFile.open(f.path);
        errdefer map.deinit();
        if (map.size < 8) return error.BadSafetensors;
        f.entries = try parseShardHeader(a, map.bytes[0..try dataStart(map.bytes[0..8], map.size)], map.size, s.include_vision);
        f.buffer = try s.device.bufferNoCopy(map.bytes.ptr, map.bytes.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        f.map = map;
        return f;
    }

    pub fn source(s: *Shards) store.Source {
        return .{ .ptr = s, .getFn = getFn, .flushedFn = flushed };
    }

    fn flushed(ptr: *anyopaque, last: bool) void {
        const s: *Shards = @ptrCast(@alignCast(ptr));
        if (s.stage) |*stage| if (last) stage.deinit() else stage.flushed();
    }

    fn getFn(ptr: *anyopaque, name: []const u8, dtype: store.DType, shape: []const u32, optional: bool) anyerror!?store.Tensor {
        const s: *Shards = @ptrCast(@alignCast(ptr));
        const i = s.where.get(name) orelse {
            if (optional) return null;
            std.log.err("nemochonk: index missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        const f = try s.loadFile(i);
        const e = f.entries.get(name) orelse {
            if (optional) return null;
            std.log.err("nemochonk: shard {s} missing tensor {s}", .{ f.path, name });
            return error.MissingTensor;
        };
        const dt: store.DType = switch (e.dtype) {
            .bf16 => .bf16,
            .f16 => .f16,
            .i16 => .i16,
            .i32 => .i32,
            .f32 => .f32,
            .u8 => .u8,
            else => return error.UnsupportedDType,
        };
        const ref: store.Ref = if (s.stage) |*stage| blk: {
            const part = try stage.take(e.bytes);
            try readAll(f.fd.?, part.bytes, e.offset);
            break :blk .{ .buf = part.buf, .off = part.off };
        } else .{ .buf = f.buffer.?, .off = e.offset };
        const t = store.Tensor{
            .ref = ref,
            .dtype = dt,
            .shape = e.shape,
            .rank = e.rank,
        };
        if (shape.len > 0) {
            t.expect(dtype, shape) catch |err| {
                std.log.err("nemochonk: shape mismatch for {s}", .{name});
                return err;
            };
        } else if (t.dtype != dtype) {
            return error.TensorShape;
        }
        return t;
    }

    pub fn buffers(s: *const Shards, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        for (s.files.items) |f| if (f.buffer) |b| try out.append(a, b);
    }

    pub fn totalMappedBytes(s: *const Shards) u64 {
        var total: u64 = 0;
        for (s.files.items) |f| if (f.map) |m| {
            total += m.size;
        };
        return total;
    }

    pub fn deinit(s: *Shards) void {
        for (s.files.items) |*f| {
            if (f.buffer) |b| b.deinit();
            if (f.map) |*m| m.deinit();
            if (f.fd) |fd| _ = sys.close(fd);
        }
        if (s.stage) |*stage| stage.deinit();
        s.arena.deinit();
    }
};
