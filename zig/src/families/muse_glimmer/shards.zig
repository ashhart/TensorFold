//! Safetensors shard loader (zero-copy mmap for aligned shards, 256B split copy for unaligned EXL3 shards).
const std = @import("std");
const mtl = @import("metal");
const st = @import("core_bridge").safetensors;
const config = @import("config.zig");
const store = @import("store.zig");

const copy_align: usize = 256;

const BufKind = enum(u8) { other, trellis, embed };

const Entry = struct {
    offset: usize,
    bytes: usize,
    dtype: st.DType,
    shape: [3]u32,
    rank: u8,
    buf_kind: BufKind = .other,
    in_mmap: bool = false,
};

const File = struct {
    path: [:0]const u8,
    map: ?mtl.MappedFile = null,
    buffer: ?mtl.Buffer = null,
    trellis_buf: ?mtl.Buffer = null,
    embed_buf: ?mtl.Buffer = null,
    embed_base: usize = 0,
    loaded: bool = false,
    loaded_bytes: u64 = 0,
    entries: std.StringHashMapUnmanaged(Entry) = .empty,
};

fn isEmbedWeight(name: []const u8) bool {
    return std.mem.eql(u8, name, "model.language_model.embed_tokens.weight") or
        std.mem.eql(u8, name, "model.embed_tokens.weight");
}

fn isWantedTensor(name: []const u8, include_vision: bool) bool {
    if (std.mem.startsWith(u8, name, "lm_head.")) return true;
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

fn wantDType(dt: st.DType) bool {
    return switch (dt) {
        .bf16, .f16, .f32, .i16, .i32, .u8 => true,
        else => false,
    };
}

fn makeEntry(offset: usize, value: st.Entry, buf_kind: BufKind, in_mmap: bool) !Entry {
    var entry: Entry = .{
        .offset = offset,
        .bytes = value.end - value.begin,
        .dtype = value.dtype,
        .shape = .{ 1, 1, 1 },
        .rank = value.rank,
        .buf_kind = buf_kind,
        .in_mmap = in_mmap,
    };
    for (value.shape[0..value.rank], 0..) |dim, i| {
        entry.shape[i] = std.math.cast(u32, dim) orelse return error.BadSafetensors;
    }
    return entry;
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
        if (f.loaded) return f;
        const a = s.arena.allocator();
        const map = try mtl.MappedFile.open(f.path);
        var keep_map = true;
        defer if (!keep_map) map.deinit();
        errdefer if (keep_map) map.deinit();

        const bytes = map.bytes[0..map.size];
        if (bytes.len < 8) return error.BadSafetensors;
        const header_len = try st.headerSize(std.mem.readInt(u64, bytes[0..8], .little), bytes.len);
        const data = 8 + header_len;
        const header = try st.parseHeader(a, bytes[8..data], bytes.len - data);

        var aligned = (data % 8 == 0);
        if (aligned) {
            for (header.keys(), header.values()) |key, value| {
                if (!isWantedTensor(key, s.include_vision) or value.rank > 3 or !wantDType(value.dtype)) continue;
                const req_align: usize = if (value.dtype == .bf16 and value.rank >= 2) 8 else value.dtype.size();
                if ((data + value.begin) % req_align != 0) {
                    aligned = false;
                    break;
                }
            }
        }

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        var out: std.StringHashMapUnmanaged(Entry) = .empty;
        if (aligned) {
            for (header.keys(), header.values()) |key, value| {
                if (!isWantedTensor(key, s.include_vision) or value.rank > 3 or !wantDType(value.dtype)) continue;
                const slot = try out.getOrPut(a, key);
                if (slot.found_existing) return error.DuplicateTensor;
                slot.value_ptr.* = try makeEntry(data + value.begin, value, .other, true);
            }
            f.entries = out;
            f.buffer = try s.device.bufferNoCopy(map.bytes.ptr, map.bytes.len, opts);
            f.map = map;
            f.loaded_bytes = map.size;
            f.loaded = true;
            return f;
        }

        // Unaligned shard (common in ExLlamaV3 save_file): keep embed_tokens zero-copy mmap, split-copy the rest.
        var other_bytes: usize = 0;
        var trellis_bytes: usize = 0;
        var embed_bytes: usize = 0;
        var embed_lo: usize = 0;
        var embed_hi: usize = 0;
        var has_embed = false;
        const page = std.heap.pageSize();
        for (header.keys(), header.values()) |key, value| {
            if (!isWantedTensor(key, s.include_vision) or value.rank > 3 or !wantDType(value.dtype)) continue;
            const len = value.end - value.begin;
            if (isEmbedWeight(key) and value.dtype == .bf16) {
                has_embed = true;
                embed_bytes += len;
                embed_lo = std.mem.alignBackward(usize, data + value.begin, page);
                embed_hi = @min(map.bytes.len, std.mem.alignForward(usize, data + value.end, page));
            } else if (std.mem.endsWith(u8, key, ".trellis")) {
                trellis_bytes = std.mem.alignForward(usize, trellis_bytes, copy_align) + len;
            } else {
                other_bytes = std.mem.alignForward(usize, other_bytes, copy_align) + len;
            }
        }
        const other_buf: ?mtl.Buffer = if (other_bytes > 0) try s.device.buffer(other_bytes, opts) else null;
        errdefer if (other_buf) |b| b.deinit();
        const trellis_buf: ?mtl.Buffer = if (trellis_bytes > 0) try s.device.buffer(trellis_bytes, opts) else null;
        errdefer if (trellis_buf) |b| b.deinit();
        const embed_buf: ?mtl.Buffer = if (has_embed) try s.device.bufferNoCopy(map.bytes.ptr + embed_lo, embed_hi - embed_lo, opts) else null;
        errdefer if (embed_buf) |b| b.deinit();

        var o_cur: usize = 0;
        var t_cur: usize = 0;
        for (header.keys(), header.values()) |key, value| {
            if (!isWantedTensor(key, s.include_vision) or value.rank > 3 or !wantDType(value.dtype)) continue;
            const len = value.end - value.begin;
            const slot = try out.getOrPut(a, key);
            if (slot.found_existing) return error.DuplicateTensor;
            if (isEmbedWeight(key) and value.dtype == .bf16) {
                slot.value_ptr.* = try makeEntry((data + value.begin) - embed_lo, value, .embed, true);
                continue;
            }
            const src_slice = bytes[data + value.begin .. data + value.end];
            const is_tr = std.mem.endsWith(u8, key, ".trellis");
            const off = if (is_tr) blk: {
                const pos = std.mem.alignForward(usize, t_cur, copy_align);
                @memcpy(trellis_buf.?.contents()[pos..][0..len], src_slice);
                t_cur = pos + len;
                break :blk pos;
            } else blk: {
                const pos = std.mem.alignForward(usize, o_cur, copy_align);
                @memcpy(other_buf.?.contents()[pos..][0..len], src_slice);
                o_cur = pos + len;
                break :blk pos;
            };
            slot.value_ptr.* = try makeEntry(off, value, if (is_tr) .trellis else .other, false);
        }

        if (has_embed) {
            store.evictMmapPages(bytes);
            f.map = map;
        } else {
            keep_map = false;
        }
        f.entries = out;
        f.buffer = other_buf;
        f.trellis_buf = trellis_buf;
        f.embed_buf = embed_buf;
        f.embed_base = embed_lo;
        f.loaded_bytes = other_bytes + trellis_bytes + embed_bytes;
        f.loaded = true;
        return f;
    }

    pub fn source(s: *Shards) store.Source {
        return .{ .ptr = s, .getFn = getFn };
    }

    fn getFn(ptr: *anyopaque, name: []const u8, dtype: ?store.DType, shape: []const u32, optional: bool) anyerror!?store.Tensor {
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
            .f16 => .f16,
            .f32 => .f32,
            .i16 => .i16,
            .i32 => .i32,
            .u8 => .u8,
            else => return error.UnsupportedDType,
        };
        const buf = (switch (e.buf_kind) {
            .other => f.buffer,
            .trellis => f.trellis_buf,
            .embed => f.embed_buf,
        }) orelse return error.MissingTensor;
        const host_slice = if (e.in_mmap) blk: {
            const base = if (e.buf_kind == .embed) f.embed_base else 0;
            break :blk f.map.?.bytes[base + e.offset ..][0..e.bytes];
        } else buf.contents()[e.offset .. e.offset + e.bytes];
        const t = store.Tensor{
            .ref = .{ .buf = buf, .off = e.offset },
            .dtype = dt,
            .shape = e.shape,
            .rank = e.rank,
            .host = host_slice,
            .host_is_mmap = e.in_mmap,
        };
        if (dtype) |want_dt| {
            if (shape.len > 0) {
                try t.expect(want_dt, shape);
            } else if (t.dtype != want_dt) {
                return error.TensorShape;
            }
        } else if (shape.len > 0) {
            if (t.rank != shape.len or !std.mem.eql(u32, t.shape[0..t.rank], shape)) {
                std.log.err("muse_glimmer tensor {s} shape is {any}, expected {any}", .{ name, t.shape[0..t.rank], shape });
                return error.TensorShape;
            }
        }
        return t;
    }

    /// Releases copied raw trellis buffers after every EXL3 matrix has been repacked into Metal 4 NAX slabs.
    pub fn releaseTrellisBuffers(s: *Shards) void {
        for (s.files.items) |*f| {
            if (f.trellis_buf) |b| {
                b.deinit();
                f.trellis_buf = null;
            }
        }
    }

    pub fn buffers(s: *const Shards, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        for (s.files.items) |f| {
            if (f.buffer) |b| try out.append(a, b);
            if (f.trellis_buf) |b| try out.append(a, b);
            if (f.embed_buf) |b| try out.append(a, b);
        }
    }

    pub fn totalMappedBytes(s: *const Shards) u64 {
        var total: u64 = 0;
        for (s.files.items) |f| total += f.loaded_bytes;
        return total;
    }

    pub fn deinit(s: *Shards) void {
        for (s.files.items) |*f| {
            if (f.trellis_buf) |b| b.deinit();
            if (f.buffer) |b| b.deinit();
            if (f.embed_buf) |b| b.deinit();
            if (f.map) |*m| m.deinit();
        }
        s.arena.deinit();
    }
};
