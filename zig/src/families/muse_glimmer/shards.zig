//! Zero-copy mmap safetensors shard loader for Muse Glimmer 1.5 BF16 checkpoints.
const std = @import("std");
const mtl = @import("metal");
const st = @import("core_bridge").safetensors;
const config = @import("config.zig");
const store = @import("store.zig");

const Entry = struct {
    offset: usize,
    bytes: usize,
    dtype: st.DType,
    shape: [3]u32,
    rank: u8,
};

const File = struct {
    path: [:0]const u8,
    map: ?mtl.MappedFile = null,
    buffer: ?mtl.Buffer = null,
    entries: std.StringHashMapUnmanaged(Entry) = .empty,
};

fn isWantedTensor(name: []const u8, include_vision: bool) bool {
    if (std.mem.eql(u8, name, "lm_head.weight")) return true;
    if (std.mem.startsWith(u8, name, "model.language_model.")) return true;
    if (std.mem.startsWith(u8, name, "model.embed_tokens.") or
        std.mem.startsWith(u8, name, "model.layers.") or
        std.mem.startsWith(u8, name, "model.norm.")) return true;
    if (include_vision) {
        if (std.mem.startsWith(u8, name, "model.vision_tower.") or
            std.mem.startsWith(u8, name, "model.vision_adapter.") or
            std.mem.startsWith(u8, name, "model.vision_projection.")) return true;
    }
    return false;
}

fn parseShardHeader(a: std.mem.Allocator, bytes: []const u8, include_vision: bool) !std.StringHashMapUnmanaged(Entry) {
    if (bytes.len < 8) return error.BadSafetensors;
    const header_len = try st.headerSize(std.mem.readInt(u64, bytes[0..8], .little), bytes.len);
    const data = 8 + header_len;
    if (data % 8 != 0) return error.MisalignedShard;
    const header = try st.parseHeader(a, bytes[8..data], bytes.len - data);
    var out: std.StringHashMapUnmanaged(Entry) = .empty;
    for (header.keys(), header.values()) |key, value| {
        if (!isWantedTensor(key, include_vision)) continue;
        if (value.rank > 3) continue;
        if (value.dtype != .bf16 and value.dtype != .f32 and value.dtype != .u8) continue;
        var entry: Entry = .{
            .offset = data + value.begin,
            .bytes = value.end - value.begin,
            .dtype = value.dtype,
            .shape = .{ 1, 1, 1 },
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

pub const Shards = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    device: mtl.Device,
    dir: []const u8 = "",
    cfg: config.Config = .{},
    include_vision: bool = false,
    files: std.ArrayList(File) = .empty,
    where: std.StringHashMapUnmanaged(u32) = .empty,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8) !Shards {
        return openOpts(gpa, io, device, dir, false);
    }

    pub fn openOpts(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, include_vision: bool) !Shards {
        var s = Shards{
            .gpa = gpa,
            .arena = std.heap.ArenaAllocator.init(gpa),
            .device = device,
            .include_vision = include_vision,
        };
        errdefer s.deinit();
        const a = s.arena.allocator();
        s.dir = try a.dupe(u8, dir);
        s.cfg = try config.Config.loadFromDir(a, io, dir);

        const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        const index_text: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(st.index.max_bytes)) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };

        if (index_text) |txt| {
            const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, txt, .{});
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
        } else {
            const single = try std.fs.path.joinZ(a, &.{ dir, "model.safetensors" });
            try s.files.append(a, .{ .path = single });
            const f = try s.loadFile(0);
            var it = f.entries.keyIterator();
            while (it.next()) |kp| {
                try s.where.put(a, kp.*, 0);
            }
        }
        return s;
    }

    fn loadFile(s: *Shards, i: u32) !*File {
        const f = &s.files.items[i];
        if (f.buffer != null) return f;
        const a = s.arena.allocator();
        const map = try mtl.MappedFile.open(f.path);
        errdefer map.deinit();
        f.entries = try parseShardHeader(a, map.bytes[0..map.size], s.include_vision);
        f.buffer = try s.device.bufferNoCopy(map.bytes.ptr, map.bytes.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        f.map = map;
        return f;
    }

    pub fn source(s: *Shards) store.Source {
        return .{ .ptr = s, .getFn = getFn };
    }

    fn getFn(ptr: *anyopaque, name: []const u8, dtype: store.DType, shape: []const u32, optional: bool) anyerror!?store.Tensor {
        const s: *Shards = @ptrCast(@alignCast(ptr));
        const i = s.where.get(name) orelse {
            if (optional) return null;
            std.log.err("muse_glimmer: index missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        const f = try s.loadFile(i);
        const e = f.entries.get(name) orelse {
            if (optional) return null;
            std.log.err("muse_glimmer: shard {s} missing tensor {s}", .{ f.path, name });
            return error.MissingTensor;
        };
        const dt: store.DType = switch (e.dtype) {
            .bf16 => .bf16,
            .f32 => .f32,
            .u8 => .u8,
            else => return error.UnsupportedDType,
        };
        const t = store.Tensor{
            .ref = .{ .buf = f.buffer.?, .off = e.offset },
            .dtype = dt,
            .shape = e.shape,
            .rank = e.rank,
        };
        if (shape.len > 0) {
            try t.expect(dtype, shape);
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
        }
        s.arena.deinit();
    }
};
