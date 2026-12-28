//! Lossless safetensors reader (LRU shard cache, zero use-after-unmap) and tensor loaders for Ling Metal.
const std = @import("std");
const mtl = @import("metal");
const st = @import("safetensors");
const config = @import("config.zig");
const kernels = @import("native_kernels.zig");
const tfq6 = @import("native_tfq6.zig");

const Config = config.Config;
pub const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
pub const max_open_shards: usize = 8;

pub fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

/// A matrix as the rounds take it: BF16, or up to three TFQ6 matrices stacked by rows (KDA's q, k and v).
pub const Linear = union(enum) {
    bf16: mtl.Buffer,
    tfq6: Tfq6,

    pub const Tfq6 = struct { parts: [3]tfq6.Matrix, n: u32 };
};

pub const Bf16Experts = struct {
    slab: mtl.Buffer,
    desc: mtl.Buffer,
};

pub const Fp8Experts = struct {
    slab: mtl.Buffer,
    desc: mtl.Buffer,
    expert_lo: u32,
    expert_hi: u32,
};

/// Pure LRU slot selector for bounded shard mmap caching (tested without files or Metal).
pub const LruCache = struct {
    slots: [max_open_shards]?u32 = @splat(null),
    ticks: [max_open_shards]u64 = @splat(0),
    clock: u64 = 1,

    pub fn touchOrEvict(self: *LruCache, idx: u32) struct { hit: bool, evicted: ?u32 } {
        const now = self.clock;
        self.clock += 1;
        for (&self.slots, &self.ticks) |*s, *tk| {
            if (s.* == idx) {
                tk.* = now;
                return .{ .hit = true, .evicted = null };
            }
        }
        var victim: usize = 0;
        var oldest: u64 = std.math.maxInt(u64);
        for (self.slots, self.ticks, 0..) |s, tk, i| {
            if (s == null) {
                self.slots[i] = idx;
                self.ticks[i] = now;
                return .{ .hit = false, .evicted = null };
            }
            if (tk < oldest) {
                oldest = tk;
                victim = i;
            }
        }
        const evicted = self.slots[victim];
        self.slots[victim] = idx;
        self.ticks[victim] = now;
        return .{ .hit = false, .evicted = evicted };
    }
};

const ShardFile = struct {
    path: [:0]const u8,
    map: ?mtl.MappedFile = null,
    header_data: usize = 0,
    entries: std.StringHashMapUnmanaged(st.Entry) = .empty,
};

/// On-demand sharded safetensors reader with an 8-shard LRU mmap window.
pub const Reader = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    files: std.ArrayList(ShardFile) = .empty,
    where: std.StringHashMapUnmanaged(u32) = .empty,
    lru: LruCache = .{},
    /// A TFQ6 pack's dense shards: a matrix found there is taken from there, the rest from the safetensors.
    tfq6: ?*tfq6.Dense = null,
    why: config.Why = .{},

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

    fn ensureOpen(r: *Reader, idx: u32) !*ShardFile {
        const f = &r.files.items[idx];
        const res = r.lru.touchOrEvict(idx);
        if (res.hit and f.map != null) return f;
        if (res.evicted) |old_idx| {
            if (old_idx != idx) {
                var old = &r.files.items[old_idx];
                if (old.map) |m| {
                    m.deinit();
                    old.map = null;
                }
            }
        }
        if (f.map != null) return f;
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
        return f;
    }

    pub const Slice = struct { entry: st.Entry, bytes: []const u8 };

    /// Return a borrowed view valid until the next `get` call (callers must copy before calling `get` again).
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
pub fn fillRowMajorBf16(device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, r: *Reader, module: []const u8, N: u32, K: u32, dst: mtl.Buffer, dst_off: usize) !void {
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
        if (sl.bytes.len != out_bytes) return error.BadTensorShape;
        @memcpy(dst.contents()[dst_off..][0..out_bytes], sl.bytes);
        return;
    }
    if (sl.entry.dtype == .f8_e4m3) {
        if (sl.bytes.len != expected_elems) return error.BadTensorShape;
        const w_gpu = try device.buffer(expected_elems, opts);
        defer w_gpu.deinit();
        @memcpy(w_gpu.contents()[0..expected_elems], sl.bytes);
        var sbuf: [256]u8 = undefined;
        const sname = try std.fmt.bufPrint(&sbuf, "{s}.weight_scale_inv", .{module});
        const ssl = try r.get(sname);
        if (ssl.entry.dtype != .f32) return error.UnsupportedDType;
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

fn finalizeLinear(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, row_major: mtl.Buffer, reuse_row_major: bool, N: u32, K: u32) !Linear {
    if (reuse_row_major) return .{ .bf16 = row_major };
    const bf16 = try allocBuf(owned, gpa, device, @as(usize, N) * K * 2);
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    k.interleaved(e, .{ .buf = row_major }, .{ .buf = bf16 }, N, K);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return .{ .bf16 = bf16 };
}

/// `modules` stacked by rows from the TFQ6 shards, null when they hold none of them; some but not all is refused.
pub fn tfq6Stack(r: *Reader, modules: []const []const u8, N: u32, K: u32) !?Linear {
    const dense = r.tfq6 orelse return null;
    var parts: Linear.Tfq6 = .{ .parts = undefined, .n = 0 };
    for (modules) |module| if (try dense.find(module, N, K, &r.why)) |m| {
        parts.parts[parts.n] = m;
        parts.n += 1;
    };
    if (parts.n == modules.len) return .{ .tfq6 = parts };
    if (parts.n != 0) {
        r.why.set("Ling: {s} and the matrices stacked with it must all be TFQ6 or all be in the safetensors", .{modules[0]});
        return error.IncompleteTfq6Pack;
    }
    var buf: [256]u8 = undefined;
    for (modules) |module| if (!r.contains(try std.fmt.bufPrint(&buf, "{s}.weight", .{module}))) {
        r.why.set("Ling: the TFQ6 pack is incomplete: {s} is in neither the TFQ6 files nor the safetensors", .{module});
        return error.IncompleteTfq6Pack;
    };
    return null;
}

/// Refuses `module` as a TFQ6 matrix: the kernels that read it take BF16 only.
pub fn plainOnly(r: *Reader, module: []const u8, N: u32, K: u32) !void {
    if (try tfq6Stack(r, &.{module}, N, K) == null) return;
    r.why.set("Ling: {s} is read as BF16 only; leave it out of the TFQ6 files", .{module});
    return error.UnsupportedTfq6Module;
}

pub fn loadLinear(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, r: *Reader, module: []const u8, N: u32, K: u32) !Linear {
    if (try tfq6Stack(r, &.{module}, N, K)) |w| return w;
    const out_bytes = @as(usize, N) * K * 2;
    if (k.bf16_nax != null) {
        const dst = try allocBuf(owned, gpa, device, out_bytes);
        try fillRowMajorBf16(device, queue, k, r, module, N, K, dst, 0);
        return .{ .bf16 = dst };
    }
    const stage = try device.buffer(out_bytes, opts);
    defer stage.deinit();
    try fillRowMajorBf16(device, queue, k, r, module, N, K, stage, 0);
    return finalizeLinear(owned, gpa, device, queue, k, stage, false, N, K);
}

pub fn loadRowMajorLinear(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, r: *Reader, module: []const u8, N: u32, K: u32) !mtl.Buffer {
    try plainOnly(r, module, N, K);
    const dst = try allocBuf(owned, gpa, device, @as(usize, N) * K * 2);
    try fillRowMajorBf16(device, queue, k, r, module, N, K, dst, 0);
    return dst;
}

pub fn loadStackedQkv(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, r: *Reader, li: usize, W: u32, H: u32) !Linear {
    const part_bytes = @as(usize, W) * H * 2;
    var pbuf: [192]u8 = undefined;
    if (r.tfq6 != null) {
        var names: [3][64]u8 = undefined;
        var modules: [3][]const u8 = undefined;
        for ("qkv", &names, &modules) |x, *name, *module| module.* = try std.fmt.bufPrint(name, "model.layers.{d}.attention.{c}_proj", .{ li, x });
        if (try tfq6Stack(r, &modules, W, H)) |w| return w;
    }
    if (k.bf16_nax != null) {
        const dst = try allocBuf(owned, gpa, device, part_bytes * 3);
        try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_proj", .{li}), W, H, dst, 0);
        try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.k_proj", .{li}), W, H, dst, part_bytes);
        try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.v_proj", .{li}), W, H, dst, part_bytes * 2);
        return .{ .bf16 = dst };
    }
    const stage = try device.buffer(part_bytes * 3, opts);
    defer stage.deinit();
    try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_proj", .{li}), W, H, stage, 0);
    try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.k_proj", .{li}), W, H, stage, part_bytes);
    try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.v_proj", .{li}), W, H, stage, part_bytes * 2);
    return finalizeLinear(owned, gpa, device, queue, k, stage, false, 3 * W, H);
}

/// Pack Ling-3.3 absorbed w_kc [H, nope, kv_lora] and w_vc [H, kv_lora, v_dim] into kvb [H*(nope+v_dim), kv_lora].
pub fn loadKvbFromWkcWvc(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, r: *Reader, c: *const Config, li: usize) !mtl.Buffer {
    const heads: usize = c.mla_heads;
    const nope: usize = c.nope;
    const v_dim: usize = c.v_dim;
    const kv_lora: usize = c.kv_lora;
    const per_head_rows = nope + v_dim;
    const dst = try allocBuf(owned, gpa, device, heads * per_head_rows * kv_lora * 2);
    const dst_u16 = dst.slice(u16, heads * per_head_rows * kv_lora);

    var pbuf: [192]u8 = undefined;
    {
        const kc_sl = try r.get(try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.w_kc", .{li}));
        if (kc_sl.entry.dtype != .bf16 or kc_sl.entry.rank != 3 or kc_sl.entry.shape[0] != heads or kc_sl.entry.shape[1] != nope or kc_sl.entry.shape[2] != kv_lora or kc_sl.bytes.len != heads * nope * kv_lora * 2) return error.BadTensorShape;
        const kc_u16 = std.mem.bytesAsSlice(u16, kc_sl.bytes);
        for (0..heads) |h| {
            const dst_h = dst_u16[h * per_head_rows * kv_lora ..];
            @memcpy(dst_h[0 .. nope * kv_lora], kc_u16[h * nope * kv_lora ..][0 .. nope * kv_lora]);
        }
    }
    {
        const vc_sl = try r.get(try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.w_vc", .{li}));
        if (vc_sl.entry.dtype != .bf16 or vc_sl.entry.rank != 3 or vc_sl.entry.shape[0] != heads or vc_sl.entry.shape[1] != kv_lora or vc_sl.entry.shape[2] != v_dim or vc_sl.bytes.len != heads * kv_lora * v_dim * 2) return error.BadTensorShape;
        const vc_u16 = std.mem.bytesAsSlice(u16, vc_sl.bytes);
        for (0..heads) |h| {
            const dst_h = dst_u16[h * per_head_rows * kv_lora ..];
            const vc_h = vc_u16[h * kv_lora * v_dim ..][0 .. kv_lora * v_dim];
            const v_dst = dst_h[nope * kv_lora ..][0 .. v_dim * kv_lora];
            for (0..kv_lora) |rr| {
                for (0..v_dim) |dd| v_dst[dd * kv_lora + rr] = vc_h[rr * v_dim + dd];
            }
        }
    }
    return dst;
}

pub fn loadBf16Layer(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, r: *Reader, c: *const Config, layer: usize) !Bf16Experts {
    const gu_bytes = @as(usize, c.moe_inter) * c.hidden * 2;
    const dn_bytes = @as(usize, c.hidden) * c.moe_inter * 2;
    const per_expert = align16(gu_bytes) * 2 + align16(dn_bytes);
    const slab = try allocBuf(owned, gpa, device, per_expert * c.experts);
    const desc_buf = try allocBuf(owned, gpa, device, @as(usize, c.experts) * @sizeOf(kernels.Bf16ExpertDesc));
    const descs = desc_buf.slice(kernels.Bf16ExpertDesc, c.experts);
    const base = slab.gpuAddress();
    const mem = slab.contents();
    var stem_buf: [192]u8 = undefined;
    var key_buf: [224]u8 = undefined;
    for (0..c.experts) |e| {
        const g_off = e * per_expert;
        const u_off = g_off + align16(gu_bytes);
        const d_off = u_off + align16(gu_bytes);
        descs[e] = .{ .gate = base + g_off, .up = base + u_off, .down = base + d_off };
        const parts = [_]struct { name: []const u8, off: usize, N: u32, K: u32 }{
            .{ .name = "gate_proj", .off = g_off, .N = c.moe_inter, .K = c.hidden },
            .{ .name = "up_proj", .off = u_off, .N = c.moe_inter, .K = c.hidden },
            .{ .name = "down_proj", .off = d_off, .N = c.hidden, .K = c.moe_inter },
        };
        for (parts) |p| {
            const stem = try std.fmt.bufPrint(&stem_buf, "model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, e, p.name });
            const sl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.weight", .{stem}));
            const bytes = @as(usize, p.N) * p.K * 2;
            if (sl.entry.dtype == .bf16) {
                if (sl.bytes.len != bytes) return error.BadTensorShape;
                @memcpy(mem[p.off..][0..bytes], sl.bytes);
            } else if (sl.entry.dtype == .f8_e4m3) {
                const w_gpu = try device.buffer(sl.bytes.len, opts);
                defer w_gpu.deinit();
                @memcpy(w_gpu.contents()[0..sl.bytes.len], sl.bytes);
                const ssl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.weight_scale_inv", .{stem}));
                if (ssl.entry.dtype != .f32) return error.UnsupportedDType;
                const s_gpu = try device.buffer(ssl.bytes.len, opts);
                defer s_gpu.deinit();
                @memcpy(s_gpu.contents()[0..ssl.bytes.len], ssl.bytes);
                const cb = queue.commandBuffer();
                const enc = cb.compute(.serial);
                k.fp8Dequant(enc, .{ .buf = w_gpu }, .{ .buf = s_gpu }, .{ .buf = slab, .off = p.off }, p.N, p.K);
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) return error.GpuFailed;
            } else return error.UnsupportedDType;
        }
    }
    return .{ .slab = slab, .desc = desc_buf };
}

pub fn loadFp8Layer(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, r: *Reader, c: *const Config, layer: usize, expert_lo: u32, expert_hi: u32) !Fp8Experts {
    if (expert_lo > expert_hi or expert_hi > c.experts or expert_hi - expert_lo > 512) return error.BadTensorShape;
    const local_n: usize = expert_hi - expert_lo;
    if (local_n == 0) {
        return .{ .slab = try allocBuf(owned, gpa, device, 16), .desc = try allocBuf(owned, gpa, device, 16), .expert_lo = expert_lo, .expert_hi = expert_hi };
    }
    const gu_w_bytes = @as(usize, c.moe_inter) * c.hidden;
    const gu_s_rows = (c.moe_inter + 127) / 128;
    const gu_s_cols = (c.hidden + 127) / 128;
    const gu_s_bytes = @as(usize, gu_s_rows) * gu_s_cols * 4;
    const dn_w_bytes = @as(usize, c.hidden) * c.moe_inter;
    const dn_s_bytes = @as(usize, gu_s_cols) * gu_s_rows * 4;
    const per_expert = (align16(gu_w_bytes) + align16(gu_s_bytes)) * 2 + align16(dn_w_bytes) + align16(dn_s_bytes);
    const slab = try allocBuf(owned, gpa, device, per_expert * local_n);
    const desc_buf = try allocBuf(owned, gpa, device, local_n * @sizeOf(kernels.Fp8ExpertDesc));
    const descs = desc_buf.slice(kernels.Fp8ExpertDesc, local_n);
    const base = slab.gpuAddress();
    const mem = slab.contents();
    var stem_buf: [192]u8 = undefined;
    var key_buf: [224]u8 = undefined;
    for (0..local_n) |le| {
        const e: usize = expert_lo + le;
        const gw_off = le * per_expert;
        const gs_off = gw_off + align16(gu_w_bytes);
        const uw_off = gs_off + align16(gu_s_bytes);
        const us_off = uw_off + align16(gu_w_bytes);
        const dw_off = us_off + align16(gu_s_bytes);
        const ds_off = dw_off + align16(dn_w_bytes);
        descs[le] = .{ .gate_w = base + gw_off, .gate_s = base + gs_off, .up_w = base + uw_off, .up_s = base + us_off, .down_w = base + dw_off, .down_s = base + ds_off };
        const parts = [_]struct { name: []const u8, w_off: usize, s_off: usize, N: u32, K: u32, s_bytes: usize }{
            .{ .name = "gate_proj", .w_off = gw_off, .s_off = gs_off, .N = c.moe_inter, .K = c.hidden, .s_bytes = gu_s_bytes },
            .{ .name = "up_proj", .w_off = uw_off, .s_off = us_off, .N = c.moe_inter, .K = c.hidden, .s_bytes = gu_s_bytes },
            .{ .name = "down_proj", .w_off = dw_off, .s_off = ds_off, .N = c.hidden, .K = c.moe_inter, .s_bytes = dn_s_bytes },
        };
        for (parts) |p| {
            const stem = try std.fmt.bufPrint(&stem_buf, "model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, e, p.name });
            const w_bytes = @as(usize, p.N) * p.K;
            {
                const wsl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.weight", .{stem}));
                if (wsl.entry.dtype != .f8_e4m3 or wsl.entry.rank != 2 or wsl.entry.shape[0] != p.N or wsl.entry.shape[1] != p.K or wsl.bytes.len != w_bytes) return error.BadTensorShape;
                @memcpy(mem[p.w_off..][0..w_bytes], wsl.bytes);
            }
            {
                const ssl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.weight_scale_inv", .{stem}));
                if (ssl.entry.dtype != .f32 or ssl.bytes.len != p.s_bytes) return error.BadTensorShape;
                @memcpy(mem[p.s_off..][0..p.s_bytes], ssl.bytes);
            }
        }
    }
    return .{ .slab = slab, .desc = desc_buf, .expert_lo = expert_lo, .expert_hi = expert_hi };
}

test "LruCache promotes hits so recently accessed shards are not evicted" {
    const t = std.testing;
    var lru = LruCache{};
    for (0..max_open_shards) |i| {
        const r = lru.touchOrEvict(@intCast(i));
        try t.expect(!r.hit);
        try t.expectEqual(@as(?u32, null), r.evicted);
    }
    const hit0 = lru.touchOrEvict(0);
    try t.expect(hit0.hit);
    try t.expectEqual(@as(?u32, null), hit0.evicted);
    const miss = lru.touchOrEvict(99);
    try t.expect(!miss.hit);
    try t.expectEqual(@as(?u32, 1), miss.evicted);
}

test {
    _ = @import("native_graph_io_test.zig");
}
