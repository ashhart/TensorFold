//! Safetensors shard reader and BF16/FP8/quantized linear loaders for Ling native graphs.
const std = @import("std");
const mtl = @import("metal");
const st = @import("safetensors");
const kernels = @import("native_kernels.zig");

pub fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

const ShardFile = struct {
    path: [:0]const u8,
    map: ?mtl.MappedFile = null,
    header_data: usize = 0,
    entries: std.StringHashMapUnmanaged(st.Entry) = .empty,
};

/// On-demand sharded (or single-file) safetensors reader with bounded mapped-file window so loading never doubles RAM.
pub const Reader = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    files: std.ArrayList(ShardFile) = .empty,
    where: std.StringHashMapUnmanaged(u32) = .empty,
    open_ring: [4]?u32 = .{ null, null, null, null },
    ring_next: usize = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Reader {
        var r = Reader{ .a = gpa, .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer r.deinit();
        const a = r.arena.allocator();
        const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(st.index.max_bytes))) |index_bytes| {
            const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, index_bytes, .{});
            const map = try st.index.weightMap(parsed);
            var file_of: std.StringHashMapUnmanaged(u32) = .empty;
            for (map.keys(), map.values()) |name, val| {
                const fname = val.string;
                const gop = try file_of.getOrPut(a, fname);
                if (!gop.found_existing) {
                    gop.value_ptr.* = @intCast(r.files.items.len);
                    try r.files.append(a, .{ .path = try std.fs.path.joinZ(a, &.{ dir, fname }) });
                }
                const slot = try r.where.getOrPut(a, name);
                if (slot.found_existing) return error.DuplicateTensor;
                slot.value_ptr.* = gop.value_ptr.*;
            }
        } else |_| {
            const single = try std.fs.path.joinZ(a, &.{ dir, "model.safetensors" });
            try r.files.append(a, .{ .path = single });
            const f = try r.ensureOpen(0);
            var it = f.entries.keyIterator();
            while (it.next()) |kp| try r.where.put(a, kp.*, 0);
        }
        return r;
    }

    pub fn contains(r: *const Reader, name: []const u8) bool {
        return r.where.contains(name);
    }

    pub fn ensureOpen(r: *Reader, idx: u32) !*ShardFile {
        const f = &r.files.items[idx];
        if (f.map != null) return f;
        // Evict oldest mapped shard if ring slot occupied (keeps peak mmap <= 4 shards).
        if (r.open_ring[r.ring_next]) |old_idx| {
            if (old_idx != idx) {
                var old = &r.files.items[old_idx];
                if (old.map) |m| {
                    m.deinit();
                    old.map = null;
                }
            }
        }
        const map = try mtl.MappedFile.open(f.path);
        errdefer map.deinit();
        if (f.entries.count() == 0) {
            if (map.size < 8) return error.BadSafetensors;
            const hlen = try st.headerSize(std.mem.readInt(u64, map.bytes[0..8], .little), map.size);
            const data = 8 + hlen;
            const parsed = try st.parseHeader(r.arena.allocator(), map.bytes[8..data], map.size - data);
            var entries: std.StringHashMapUnmanaged(st.Entry) = .empty;
            try entries.ensureTotalCapacity(r.arena.allocator(), @intCast(parsed.count()));
            for (parsed.keys(), parsed.values()) |k, v| entries.putAssumeCapacity(k, v);
            f.header_data = data;
            f.entries = entries;
        }
        f.map = map;
        r.open_ring[r.ring_next] = idx;
        r.ring_next = (r.ring_next + 1) % r.open_ring.len;
        return f;
    }

    pub const Slice = struct { entry: st.Entry, bytes: []const u8 };

    pub fn get(r: *Reader, name: []const u8) !Slice {
        const idx = r.where.get(name) orelse {
            std.log.err("ling: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        const f = try r.ensureOpen(idx);
        const e = f.entries.get(name) orelse {
            std.log.err("ling: tensor {s} missing from shard header {s}", .{ name, f.path });
            return error.MissingTensor;
        };
        const base = f.header_data;
        return .{ .entry = e, .bytes = f.map.?.bytes[base + e.begin .. base + e.end] };
    }

    pub fn deinit(r: *Reader) void {
        for (r.files.items) |*f| {
            if (f.map) |m| m.deinit();
            f.map = null;
        }
        r.arena.deinit();
    }
};

pub const QuantKind = enum(u8) { none, q8, q4, q4_g64 };

pub const Linear = struct {
    bf16: mtl.Buffer,
    wq: ?mtl.Buffer = null,
    sc: ?mtl.Buffer = null,
    kind: QuantKind = .none,
};

pub const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub fn allocBuf(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, bytes: usize) !mtl.Buffer {
    const b = try device.buffer(@max(bytes, 16), opts);
    errdefer b.deinit();
    try owned.append(gpa, b);
    return b;
}

pub fn loadRawCopy(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, r: *Reader, name: []const u8, expect_dtype: st.DType, expect_bytes: usize) !mtl.Buffer {
    const sl = try r.get(name);
    if (sl.entry.dtype != expect_dtype or sl.bytes.len != expect_bytes) {
        std.log.err("ling: bad tensor {s} (got dtype {s} bytes {d}, want {s} {d})", .{ name, @tagName(sl.entry.dtype), sl.bytes.len, @tagName(expect_dtype), expect_bytes });
        return error.BadTensorShape;
    }
    const b = try allocBuf(owned, gpa, device, expect_bytes);
    @memcpy(b.contents()[0..expect_bytes], sl.bytes);
    return b;
}

pub fn loadF32Widened(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, r: *Reader, name: []const u8, count: usize) !mtl.Buffer {
    const sl = try r.get(name);
    const b = try allocBuf(owned, gpa, device, count * 4);
    const dst = b.slice(f32, count);
    switch (sl.entry.dtype) {
        .f32 => {
            if (sl.bytes.len != count * 4) return error.BadTensorShape;
            @memcpy(std.mem.sliceAsBytes(dst), sl.bytes);
        },
        .bf16 => {
            if (sl.bytes.len != count * 2) return error.BadTensorShape;
            const src = std.mem.bytesAsSlice(u16, sl.bytes);
            for (src, dst) |h, *f| f.* = @bitCast(@as(u32, h) << 16);
        },
        else => return error.UnsupportedDType,
    }
    return b;
}

/// Read a [N, K] linear weight (BF16 or FP8 block128) into a row-major BF16 destination region.
pub fn fillRowMajorBf16(
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    r: *Reader,
    module: []const u8,
    N: u32,
    K: u32,
    dst: mtl.Buffer,
    dst_off: usize,
) !void {
    var wbuf: [256]u8 = undefined;
    const wname = try std.fmt.bufPrint(&wbuf, "{s}.weight", .{module});
    const sl = try r.get(wname);
    const expected_elems = @as(usize, N) * K;
    if (sl.entry.rank != 2 or sl.entry.shape[0] != N or sl.entry.shape[1] != K) {
        std.log.err("ling: bad linear shape {s}: got [{d}, {d}], want [{d}, {d}]", .{ wname, sl.entry.shape[0], sl.entry.shape[1], N, K });
        return error.BadTensorShape;
    }
    const out_bytes = expected_elems * 2;
    if (sl.entry.dtype == .bf16) {
        @memcpy(dst.contents()[dst_off..][0..out_bytes], sl.bytes);
        return;
    } else if (sl.entry.dtype == .f8_e4m3) {
        var sbuf: [256]u8 = undefined;
        const sname = try std.fmt.bufPrint(&sbuf, "{s}.weight_scale_inv", .{module});
        const ssl = try r.get(sname);
        if (ssl.entry.dtype != .f32) return error.UnsupportedDType;
        const w_gpu = try device.buffer(expected_elems, opts);
        defer w_gpu.deinit();
        @memcpy(w_gpu.contents()[0..expected_elems], sl.bytes);
        const s_gpu = try device.buffer(ssl.bytes.len, opts);
        defer s_gpu.deinit();
        @memcpy(s_gpu.contents()[0..ssl.bytes.len], ssl.bytes);
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        k.fp8Dequant(e, .{ .buf = w_gpu }, .{ .buf = s_gpu }, .{ .buf = dst, .off = dst_off }, N, K);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailed;
        return;
    }
    return error.UnsupportedDType;
}

/// Build BF16 (row-major when NAX is available, else interleaved) + optional Q8/Q4/Q4_g64 decode weight.
pub fn buildLinearFromRowMajor(
    owned: *std.ArrayList(mtl.Buffer),
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    row_major: mtl.Buffer,
    reuse_row_major: bool,
    N: u32,
    K: u32,
    req_quant: QuantKind,
) !Linear {
    const elems = @as(usize, N) * K;
    const bf16 = if (reuse_row_major) row_major else try allocBuf(owned, gpa, device, elems * 2);
    const eff_quant: QuantKind = if (req_quant != .none and (K % 256) == 0) req_quant else .none;
    var wq: ?mtl.Buffer = null;
    var sc: ?mtl.Buffer = null;
    switch (eff_quant) {
        .none => {},
        .q8 => {
            wq = try allocBuf(owned, gpa, device, elems);
            sc = try allocBuf(owned, gpa, device, @as(usize, N) * (K / 64) * 4);
        },
        .q4 => {
            wq = try allocBuf(owned, gpa, device, elems / 2);
            sc = try allocBuf(owned, gpa, device, @as(usize, N) * (K / 32) * 4);
        },
        .q4_g64 => {
            wq = try allocBuf(owned, gpa, device, elems / 2);
            sc = try allocBuf(owned, gpa, device, @as(usize, N) * (K / 64) * 4);
        },
    }
    if (reuse_row_major and eff_quant == .none) {
        return .{ .bf16 = bf16, .wq = null, .sc = null, .kind = .none };
    }
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    if (!reuse_row_major) k.interleaved(e, .{ .buf = row_major }, .{ .buf = bf16 }, N, K);
    switch (eff_quant) {
        .none => {},
        .q8 => k.quantQ8(e, .{ .buf = row_major }, .{ .buf = wq.? }, .{ .buf = sc.? }, N, K),
        .q4 => k.quantQ4(e, .{ .buf = row_major }, .{ .buf = wq.? }, .{ .buf = sc.? }, N, K),
        .q4_g64 => k.quantQ4g64(e, .{ .buf = row_major }, .{ .buf = wq.? }, .{ .buf = sc.? }, N, K),
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return .{ .bf16 = bf16, .wq = wq, .sc = sc, .kind = eff_quant };
}

/// Load a [N, K] linear weight (BF16 or FP8 block128), row-major when NAX is active or interleaved otherwise.
pub fn loadLinear(
    owned: *std.ArrayList(mtl.Buffer),
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    r: *Reader,
    module: []const u8,
    N: u32,
    K: u32,
    quant: QuantKind,
) !Linear {
    const out_bytes = @as(usize, N) * K * 2;
    if (k.bf16_nax != null) {
        const dst = try allocBuf(owned, gpa, device, out_bytes);
        try fillRowMajorBf16(device, queue, k, r, module, N, K, dst, 0);
        return buildLinearFromRowMajor(owned, gpa, device, queue, k, dst, true, N, K, quant);
    }
    const stage = try device.buffer(out_bytes, opts);
    defer stage.deinit();
    try fillRowMajorBf16(device, queue, k, r, module, N, K, stage, 0);
    return buildLinearFromRowMajor(owned, gpa, device, queue, k, stage, false, N, K, quant);
}

/// Load a row-major (non-interleaved) [N, K] BF16 linear weight (e.g. MLA kv_b_proj).
pub fn loadRowMajorLinear(
    owned: *std.ArrayList(mtl.Buffer),
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    r: *Reader,
    module: []const u8,
    N: u32,
    K: u32,
) !mtl.Buffer {
    const dst = try allocBuf(owned, gpa, device, @as(usize, N) * K * 2);
    try fillRowMajorBf16(device, queue, k, r, module, N, K, dst, 0);
    return dst;
}

/// Load and vertically stack KDA [q_proj; k_proj; v_proj] into one [3*W, H] Linear weight.
pub fn loadStackedQkv(
    owned: *std.ArrayList(mtl.Buffer),
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    r: *Reader,
    li: usize,
    W: u32,
    H: u32,
    quant: QuantKind,
) !Linear {
    const part_bytes = @as(usize, W) * H * 2;
    var pbuf: [192]u8 = undefined;
    if (k.bf16_nax != null) {
        const dst = try allocBuf(owned, gpa, device, part_bytes * 3);
        try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_proj", .{li}), W, H, dst, 0);
        try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.k_proj", .{li}), W, H, dst, part_bytes);
        try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.v_proj", .{li}), W, H, dst, part_bytes * 2);
        return buildLinearFromRowMajor(owned, gpa, device, queue, k, dst, true, 3 * W, H, quant);
    }
    const stage = try device.buffer(part_bytes * 3, opts);
    defer stage.deinit();
    try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_proj", .{li}), W, H, stage, 0);
    try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.k_proj", .{li}), W, H, stage, part_bytes);
    try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.v_proj", .{li}), W, H, stage, part_bytes * 2);
    return buildLinearFromRowMajor(owned, gpa, device, queue, k, stage, false, 3 * W, H, quant);
}
