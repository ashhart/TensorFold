//! Safetensors shard loader (zero-copy mmap for aligned shards, 256B split copy for unaligned EXL3 shards).
const std = @import("std");
const mtl = @import("metal");
const st = @import("core_bridge").safetensors;
const config = @import("config.zig");
const store = @import("store.zig");
const exl3 = @import("exl3.zig");
const exl3_w = @import("exl3_weights.zig");
const sioq_w = @import("sioq_weights.zig");

const copy_align: usize = 256;

const BufKind = enum(u8) { other, trellis, embed, repacked };

const Entry = struct {
    offset: usize,
    bytes: usize,
    dtype: st.DType,
    shape: [3]u32,
    rank: u8,
    buf_kind: BufKind = .other,
    in_mmap: bool = false,
    repacked_buf: ?mtl.Buffer = null,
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
    repack_gpu: ?*exl3.Gpu = null,
    repack_queue: ?mtl.Queue = null,
    keep_lm_head_raw: bool = false,
    files: std.ArrayList(File) = .empty,
    where: std.StringHashMapUnmanaged(u32) = .empty,
    sioq_store: ?sioq_w.SioqStore = null,

    /// Enables per-shard streaming EXL3 NAX repack into <=1 GiB private slabs inside an inner autorelease pool.
    pub fn enableStreamingNax(s: *Shards, gpu: *exl3.Gpu, queue: mtl.Queue, keep_lm_head_raw: bool) void {
        s.repack_gpu = gpu;
        s.repack_queue = queue;
        s.keep_lm_head_raw = keep_lm_head_raw;
    }

    pub fn disableStreamingNax(s: *Shards) void {
        s.repack_gpu = null;
        s.repack_queue = null;
        s.keep_lm_head_raw = false;
    }

    fn detectShardCodebook(
        s: *const Shards,
        header: anytype,
        data: usize,
        bytes: []const u8,
        prefix: []const u8,
    ) ?exl3_w.format.Codebook {
        var book: exl3_w.format.Codebook = .inst3;
        var seen = false;
        var nb: [256]u8 = undefined;
        for (exl3_w.exl3_load.markers) |m| {
            const name = std.fmt.bufPrint(&nb, "{s}.{s}", .{ prefix, m.name }) catch return null;
            if (header.get(name)) |val| {
                if (seen or val.dtype != .i32 or (val.end - val.begin) != 4) return null;
                const raw = bytes[data + val.begin .. data + val.end];
                if (std.mem.readInt(u32, raw[0..4], .little) != m.value) return null;
                book = switch (m.codebook) {
                    .inst3 => .inst3,
                    .mcg => .mcg,
                    .mul1 => .mul1,
                };
                seen = true;
            } else if (s.where.contains(name)) {
                return null;
            }
        }
        return book;
    }

    fn canStreamRepack(
        s: *const Shards,
        header: anytype,
        data: usize,
        bytes: []const u8,
        key: []const u8,
        val: st.Entry,
    ) bool {
        if (!std.mem.endsWith(u8, key, ".trellis") or val.dtype != .i16 or val.rank != 3) return false;
        if (std.mem.startsWith(u8, key, "model.vision_")) return false;
        if (s.keep_lm_head_raw and std.mem.eql(u8, key, "lm_head.trellis")) return false;
        const k = std.math.mul(usize, val.shape[0], 16) catch return false;
        const n = std.math.mul(usize, val.shape[1], 16) catch return false;
        if (k == 0 or n == 0 or (k % 128) != 0 or (n % 32) != 0) return false;
        if (val.shape[2] == 0 or (val.shape[2] % 8) != 0) return false;
        const halves = std.math.cast(u16, val.shape[2] / 8) orelse return false;
        const expect_bytes = (k / 16) * (n / 16) * @as(usize, halves) * 16;
        if ((val.end - val.begin) != expect_bytes) return false;
        const prefix = key[0 .. key.len - ".trellis".len];
        const book = s.detectShardCodebook(header, data, bytes, prefix) orelse return false;
        return exl3_w.nax.FastKind.from(book, halves) != null;
    }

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
        if (sioq_w.dirHasSioq(io, a, dir)) {
            s.sioq_store = try sioq_w.SioqStore.open(gpa, device, dir);
            s.cfg.quant = .sioq;
            return s;
        }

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

        // Unaligned shard: keep embed zero-copy, stream-repack eligible trellis in <=1 GiB batches.
        store.adviseSequential(bytes);
        const do_stream = if (s.repack_gpu) |g| (g.nax != null and s.repack_queue != null) else false;
        var stream_idx: std.ArrayList(usize) = .empty;
        defer stream_idx.deinit(s.gpa);

        var other_bytes: usize = 0;
        var trellis_bytes: usize = 0;
        var streamed_bytes: usize = 0;
        var embed_bytes: usize = 0;
        var embed_lo: usize = 0;
        var embed_hi: usize = 0;
        var has_embed = false;
        const page = std.heap.pageSize();
        const hkeys = header.keys();
        const hvals = header.values();
        for (hkeys, hvals, 0..) |key, value, hi| {
            if (!isWantedTensor(key, s.include_vision) or value.rank > 3 or !wantDType(value.dtype)) continue;
            const len = value.end - value.begin;
            if (isEmbedWeight(key) and value.dtype == .bf16) {
                has_embed = true;
                embed_bytes += len;
                embed_lo = std.mem.alignBackward(usize, data + value.begin, page);
                embed_hi = @min(map.bytes.len, std.mem.alignForward(usize, data + value.end, page));
            } else if (do_stream and s.canStreamRepack(header, data, bytes, key, value)) {
                try stream_idx.append(s.gpa, hi);
                streamed_bytes += len;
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
        var stream_cursor: usize = 0;
        for (hkeys, hvals, 0..) |key, value, hi| {
            if (!isWantedTensor(key, s.include_vision) or value.rank > 3 or !wantDType(value.dtype)) continue;
            if (stream_cursor < stream_idx.items.len and stream_idx.items[stream_cursor] == hi) {
                stream_cursor += 1;
                continue;
            }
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

        if (stream_idx.items.len > 0) {
            const gpu = s.repack_gpu.?;
            const queue = s.repack_queue.?;
            var batch_items: std.ArrayList(exl3.StreamItem) = .empty;
            defer batch_items.deinit(s.gpa);
            var si: usize = 0;
            while (si < stream_idx.items.len) {
                batch_items.clearRetainingCapacity();
                var end = si;
                var total: usize = 0;
                while (end < stream_idx.items.len) : (end += 1) {
                    const v = hvals[stream_idx.items[end]];
                    const len = v.end - v.begin;
                    const off = std.mem.alignForward(usize, total, copy_align);
                    if (end > si and off + len > exl3.slab_cap) break;
                    try batch_items.append(s.gpa, .{
                        .src_off = off,
                        .dst_off = off,
                        .k = v.shape[0] * 16,
                        .n = v.shape[1] * 16,
                        .halves = @intCast(v.shape[2] / 8),
                    });
                    total = off + len;
                }
                const batch_pool = mtl.objc.Pool.push();
                defer batch_pool.pop();
                const tmp_src = try s.device.buffer(total, opts);
                defer tmp_src.deinit();
                const dst_ptr = tmp_src.contents();
                for (stream_idx.items[si..end], batch_items.items) |hi, bi| {
                    const v = hvals[hi];
                    @memcpy(dst_ptr[bi.src_off..][0 .. v.end - v.begin], bytes[data + v.begin .. data + v.end]);
                }
                const slab = try gpu.repackStreamBatch(s.device, queue, tmp_src, total, batch_items.items);
                for (stream_idx.items[si..end], batch_items.items) |hi, bi| {
                    const slot = try out.getOrPut(a, hkeys[hi]);
                    if (slot.found_existing) return error.DuplicateTensor;
                    var entry = try makeEntry(bi.dst_off, hvals[hi], .repacked, false);
                    entry.repacked_buf = slab;
                    slot.value_ptr.* = entry;
                }
                si = end;
            }
        }

        store.evictMmapPages(bytes);
        if (has_embed) {
            f.map = map;
        } else {
            keep_map = false;
        }
        f.entries = out;
        f.buffer = other_buf;
        f.trellis_buf = trellis_buf;
        f.embed_buf = embed_buf;
        f.embed_base = embed_lo;
        f.loaded_bytes = other_bytes + trellis_bytes + streamed_bytes + embed_bytes;
        f.loaded = true;
        return f;
    }

    pub fn source(s: *Shards) store.Source {
        if (s.sioq_store) |*sq| return sq.source();
        return .{ .ptr = s, .getFn = getFn };
    }

    pub fn sioqStore(s: *Shards) ?*sioq_w.SioqStore {
        if (s.sioq_store) |*sq| return sq;
        return null;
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
            .repacked => e.repacked_buf,
        }) orelse return error.MissingTensor;
        const host_slice: ?[]const u8 = if (e.buf_kind == .repacked)
            null
        else if (e.in_mmap) blk: {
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
            .repacked_nax = (e.buf_kind == .repacked),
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
        if (s.sioq_store) |*sq| {
            try sq.appendBuffers(a, out);
            return;
        }
        for (s.files.items) |f| {
            if (f.buffer) |b| try out.append(a, b);
            if (f.trellis_buf) |b| try out.append(a, b);
            if (f.embed_buf) |b| try out.append(a, b);
        }
    }

    pub fn totalMappedBytes(s: *const Shards) u64 {
        if (s.sioq_store) |*sq| return sq.total_bytes;
        var total: u64 = 0;
        for (s.files.items) |f| total += f.loaded_bytes;
        return total;
    }

    pub fn deinit(s: *Shards) void {
        if (s.sioq_store) |*sq| sq.deinit();
        for (s.files.items) |*f| {
            if (f.trellis_buf) |b| b.deinit();
            if (f.buffer) |b| b.deinit();
            if (f.embed_buf) |b| b.deinit();
            if (f.map) |*m| m.deinit();
        }
        s.arena.deinit();
    }
};
