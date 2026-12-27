//! The weight loaders shared state: the pack context (cache, pinned staging, TFQ stores) and the device weight arena.
const weights = @import("weights.zig");
const gpu = @import("gpu.zig");
const kpack = @import("kernels_pack.zig");
const pcache = @import("pack_cache.zig");
const std = @import("std");
const tfq3 = @import("tfq3.zig");
const tfq5 = @import("tfq5.zig");
const Buffer = weights.Buffer;
const BufferRef = weights.BufferRef;
const ExtShard = weights.ExtShard;
const LinearWeight = weights.LinearWeight;
const align64 = weights.align64;

test "FX119 cache dimensions wider than u32 refuse before allocation" {
    const wide: usize = @as(usize, std.math.maxInt(u32)) + 1;
    const cases = [_][2]usize{ .{ wide, 64 }, .{ 64, wide }, .{ std.math.maxInt(usize), 64 }, .{ 64, std.math.maxInt(usize) } };
    for (cases) |dims| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
        var ctx: gpu.Context = undefined;
        var pack = PackContext{
            .a = failing.allocator(),
            .ctx = &ctx,
            .writer = pcache.Writer.init(failing.allocator()),
            .writer_ok = true,
            .writer_bytes = 7,
        };
        defer pack.writer.deinit();
        pack.recordCacheBytes("w", dims[0], dims[1], &.{ 0x12, 0x34 });
        try std.testing.expect(!pack.writer_ok);
        try std.testing.expectEqual(@as(usize, 7), pack.writer_bytes);
        try std.testing.expectEqual(@as(usize, 0), pack.writer.items.items.len);
        try std.testing.expect(!failing.has_induced_failure);
    }
}

test "FX119 valid cache dimensions retain exact descriptors payloads and prior records" {
    var ctx: gpu.Context = undefined;
    var pack = PackContext{
        .a = std.testing.allocator,
        .ctx = &ctx,
        .writer = pcache.Writer.init(std.testing.allocator),
        .writer_ok = true,
    };
    defer pack.writer.deinit();
    const payload = [_]u8{ 0, 1, 127, 255 };
    pack.recordCacheBytes("w", std.math.maxInt(u32), std.math.maxInt(u32), &payload);
    pack.recordCacheBytes("empty", 0, 0, &.{});
    try std.testing.expect(pack.writer_ok);
    try std.testing.expectEqual(@as(usize, 4), pack.writer_bytes);
    try std.testing.expectEqual(@as(usize, 2), pack.writer.items.items.len);
    const entry = pack.writer.items.items[0];
    try std.testing.expectEqualStrings("w", entry.name);
    try std.testing.expectEqual(std.math.maxInt(u32), entry.n);
    try std.testing.expectEqual(std.math.maxInt(u32), entry.k);
    try std.testing.expectEqual(pcache.FORMAT_QK4_256, entry.format);
    try std.testing.expectEqualSlices(u8, &payload, entry.data);
    pack.recordCacheBytes("bad", @as(usize, std.math.maxInt(u32)) + 1, 64, &payload);
    try std.testing.expect(!pack.writer_ok);
    try std.testing.expectEqual(@as(usize, 2), pack.writer.items.items.len);
    try std.testing.expectEqual(@as(usize, 4), pack.writer_bytes);
    try std.testing.expectEqualSlices(u8, &payload, pack.writer.items.items[0].data);
}

test "FX119 cache writer allocation failures preserve accounting and release partial copies" {
    for (0..3) |fail_index| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        var ctx: gpu.Context = undefined;
        var pack = PackContext{
            .a = failing.allocator(),
            .ctx = &ctx,
            .writer = pcache.Writer.init(failing.allocator()),
            .writer_ok = true,
            .writer_bytes = 7,
        };
        defer pack.writer.deinit();
        pack.recordCacheBytes("w", 2, 64, &.{ 0x12, 0x34 });
        try std.testing.expect(!pack.writer_ok);
        try std.testing.expect(failing.has_induced_failure);
        try std.testing.expectEqual(@as(usize, 7), pack.writer_bytes);
        try std.testing.expectEqual(@as(usize, 0), pack.writer.items.items.len);
    }
}

pub const PackContext = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    allow_pack: bool = true,
    cache: ?*const pcache.PackCache = null,
    tfq3_store: ?*const tfq3.Store = null,
    tfq5_store: ?*const tfq5.Store = null,
    writer: pcache.Writer,
    writer_ok: bool = false,
    pipes: [3][2]?gpu.Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    packed_count: usize = 0,
    cache_hits: usize = 0,
    tfq3_hits: usize = 0,
    tfq5_hits: usize = 0,
    writer_bytes: usize = 0,

    pub fn deinit(self: *PackContext) void {
        for (0..3) |gi| {
            for (0..2) |bi| {
                if (self.pipes[gi][bi]) |p| self.ctx.destroyPipeline(p);
            }
        }
        self.writer.deinit();
    }

    pub fn findTfq5(self: *PackContext, canon_key: []const u8, n: usize, k: usize) ?LinearWeight {
        const ts = self.tfq5_store orelse return null;
        const mat = ts.findDense(canon_key, n, k) orelse return null;
        self.tfq5_hits += 1;
        return .{
            .kind = .tfq5,
            .w = mat.w_u32,
            .scales = mat.scales_f16,
            .n = mat.orig_R,
            .k = mat.orig_C,
            .group_size = 128,
            .scale_is_bf16 = false,
            .bits = @intCast(mat.rate_x2),
            .fwht_rotated = true,
            .tfq5_mat = mat,
        };
    }

    pub fn hasTfq5Layer(self: *const PackContext, li: usize, mod: []const u8, n: usize, k: usize) bool {
        const ts = self.tfq5_store orelse return false;
        var kb: [160]u8 = undefined;
        const key = std.fmt.bufPrint(&kb, "layers.{d}.{s}", .{ li, mod }) catch return false;
        return ts.findDense(key, n, k) != null;
    }

    pub fn findTfq3(self: *PackContext, canon_key: []const u8, n: usize, k: usize) ?LinearWeight {
        const ts = self.tfq3_store orelse return null;
        const tl = ts.find(canon_key, n, k) orelse return null;
        self.tfq3_hits += 1;
        return .{
            .kind = .tfq3,
            .w = tl.w_u32,
            .scales = tl.scales_f16,
            .biases = tl.biases_f16,
            .n = tl.n,
            .k = tl.k,
            .group_size = tfq3.block_size,
            .scale_is_bf16 = false,
            .bits = tl.bits,
            .fwht_rotated = tl.fwht_rotated,
        };
    }

    pub fn hasTfq3Layer(self: *const PackContext, li: usize, mod: []const u8, n: usize, k: usize) bool {
        const ts = self.tfq3_store orelse return false;
        var kb: [160]u8 = undefined;
        const key = std.fmt.bufPrint(&kb, "layers.{d}.{s}", .{ li, mod }) catch return false;
        return ts.find(key, n, k) != null;
    }

    pub fn findCachedQk4(self: *PackContext, canon_key: []const u8, n: usize, k: usize) ?BufferRef {
        if (canon_key.len == 0) return null;
        const pc = self.cache orelse return null;
        const ct = pc.get(canon_key) orelse return null;
        if (ct.format != pcache.FORMAT_QK4_256 or ct.n != n or ct.k != k) return null;
        if (ct.byte_len < kpack.qk4ByteSize(n, k)) return null;
        self.packed_count += 1;
        self.cache_hits += 1;
        return ct.ref;
    }

    pub fn recordCacheBytes(self: *PackContext, canon_key: []const u8, n: usize, k: usize, buf: []const u8) void {
        const max_cache_writer_bytes: usize = 16 * 1024 * 1024 * 1024;
        if (self.writer_ok and canon_key.len > 0 and canon_key.len < pcache.max_name_len and buf.len <= max_cache_writer_bytes and self.writer_bytes <= max_cache_writer_bytes - buf.len) {
            const cache_n = std.math.cast(u32, n) orelse {
                self.writer_ok = false;
                return;
            };
            const cache_k = std.math.cast(u32, k) orelse {
                self.writer_ok = false;
                return;
            };
            if (self.writer.addBytes(canon_key, cache_n, cache_k, pcache.FORMAT_QK4_256, buf)) {
                self.writer_bytes += buf.len;
            } else |_| {
                self.writer_ok = false;
            }
        }
    }

    pub fn getPackPipe(self: *PackContext, gs: u16, is_bf16: bool) !gpu.Pipeline {
        const gi: usize = switch (gs) {
            32 => 0,
            64 => 1,
            128 => 2,
            else => return error.UnsupportedGroupSize,
        };
        const bi: usize = if (is_bf16) 1 else 0;
        if (self.pipes[gi][bi]) |p| return p;
        const spv_words = try kpack.buildPackQk4(self.a, gs, is_bf16);
        defer self.a.free(spv_words);
        const p = try self.ctx.createPipeline(spv_words, "pack_qk4", false);
        self.pipes[gi][bi] = p;
        return p;
    }

    pub fn packQ4BytesToQk4(
        self: *PackContext,
        arena: *WeightArena,
        canon_key: []const u8,
        w_bytes: []const u8,
        s_bytes: []const u8,
        b_bytes: []const u8,
        n: usize,
        k: usize,
        gs: u16,
        scale_is_bf16: bool,
    ) !BufferRef {
        const pipe = try self.getPackPipe(gs, scale_is_bf16);
        const qk4_bytes = kpack.qk4ByteSize(n, k);

        var tmp_w: ?Buffer = null;
        defer if (tmp_w) |b| self.ctx.freeBuffer(b);
        var tmp_s: ?Buffer = null;
        defer if (tmp_s) |b| self.ctx.freeBuffer(b);
        var tmp_b: ?Buffer = null;
        defer if (tmp_b) |b| self.ctx.freeBuffer(b);

        const w_ref = arena.findExtView(w_bytes) orelse blk: {
            const b = try self.ctx.allocDeviceBuffer(@max(w_bytes.len, 16));
            errdefer self.ctx.freeBuffer(b);
            try self.ctx.upload(b, 0, w_bytes);
            tmp_w = b;
            break :blk b.view(0);
        };
        const s_ref = arena.findExtView(s_bytes) orelse blk: {
            const b = try self.ctx.allocDeviceBuffer(@max(s_bytes.len, 16));
            errdefer self.ctx.freeBuffer(b);
            try self.ctx.upload(b, 0, s_bytes);
            tmp_s = b;
            break :blk b.view(0);
        };
        const b_ref = arena.findExtView(b_bytes) orelse blk: {
            const b = try self.ctx.allocDeviceBuffer(@max(b_bytes.len, 16));
            errdefer self.ctx.freeBuffer(b);
            try self.ctx.upload(b, 0, b_bytes);
            tmp_b = b;
            break :blk b.view(0);
        };

        const out_buf = try self.ctx.allocDeviceBuffer(align64(@max(qk4_bytes, 64)));
        errdefer self.ctx.freeBuffer(out_buf);

        const total_tiles: u32 = @intCast(kpack.qk4TileCount(n, k));
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipe);
        enc.setRef(w_ref, 0);
        enc.setRef(s_ref, 1);
        enc.setRef(b_ref, 2);
        enc.setBuffer(out_buf, 0, 3);
        enc.setU32Pair(@intCast(k), @intCast(n), 4);
        enc.dispatchGroups(kpack.ceilDiv(total_tiles, kpack.PACK_WG_SIZE), 1, 1);
        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();

        try arena.buffers.append(arena.a, out_buf);
        arena.total_bytes += out_buf.len;
        self.packed_count += 1;

        // Cap in-RAM .vktf writer staging at 16 GiB so giant models never OOM during first-load cache write.
        const max_cache_writer_bytes: usize = 16 * 1024 * 1024 * 1024;
        if (self.writer_ok and canon_key.len > 0 and canon_key.len < pcache.max_name_len and
            qk4_bytes <= max_cache_writer_bytes and self.writer_bytes <= max_cache_writer_bytes - qk4_bytes)
        {
            const n_u32 = std.math.cast(u32, n);
            const k_u32 = std.math.cast(u32, k);
            if (n_u32 != null and k_u32 != null) {
                if (self.writer.addGpuBuffer(self.ctx, canon_key, n_u32.?, k_u32.?, out_buf, 0, qk4_bytes)) {
                    self.writer_bytes += qk4_bytes;
                } else |_| {
                    self.writer_ok = false;
                }
            } else {
                self.writer_ok = false;
            }
        }

        return out_buf.view(0);
    }
};

pub const WeightArena = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    buffers: std.ArrayList(Buffer) = .empty,
    ext_shards: std.ArrayList(ExtShard) = .empty,
    cur_slab: ?Buffer = null,
    cur_off: usize = 0,
    slab_cap: usize,
    remaining_hint: usize = 0,
    used_ext_host: bool = false,
    total_bytes: usize = 0,
    zero_copy_bytes: usize = 0,

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, total_hint: usize) WeightArena {
        const max_alloc: usize = if (ctx.caps.max_alloc_bytes > 0)
            @intCast(@min(ctx.caps.max_alloc_bytes, @as(u64, std.math.maxInt(usize))))
        else
            64 * 1024 * 1024;
        const half_max = max_alloc / 2;
        const cap = @min(@as(usize, 64 * 1024 * 1024), @max(@as(usize, 16 * 1024 * 1024), half_max));
        return .{
            .a = a,
            .ctx = ctx,
            .slab_cap = cap,
            .remaining_hint = total_hint,
        };
    }

    pub fn setRemainingHint(self: *WeightArena, rem: usize, has_ext: bool) void {
        self.remaining_hint = rem;
        self.used_ext_host = has_ext;
    }

    pub fn deinit(self: *WeightArena) void {
        for (self.buffers.items) |b| self.ctx.freeBuffer(b);
        self.buffers.deinit(self.a);
        self.ext_shards.deinit(self.a);
    }

    pub fn tryImportShards(self: *WeightArena, maps: []const []const u8, allow_non_device_local: bool) bool {
        const align_req: usize = @intCast(@max(self.ctx.caps.min_host_ptr_align, 4096));
        const max_alloc: usize = if (self.ctx.caps.max_alloc_bytes > 0)
            @intCast(@min(self.ctx.caps.max_alloc_bytes, @as(u64, 1024 * 1024 * 1024)))
        else
            1024 * 1024 * 1024;
        const max_chunk = max_alloc & ~(align_req - 1);
        if (max_chunk < align_req) return false;

        var any_ext = false;
        for (maps) |m| {
            var off: usize = 0;
            while (off < m.len) {
                const rem = (m.len - off) & ~(align_req - 1);
                if (rem < align_req) break;
                const chunk = @min(rem, max_chunk);
                const ptr = m.ptr + off;
                if ((@intFromPtr(ptr) % align_req) != 0) break;
                const buf = if (allow_non_device_local)
                    self.ctx.tryAllocBufferNoCopy(ptr, chunk) orelse break
                else
                    self.ctx.tryAllocBufferNoCopyDeviceLocal(ptr, chunk) orelse break;
                self.buffers.append(self.a, buf) catch {
                    self.ctx.freeBuffer(buf);
                    return any_ext;
                };
                self.total_bytes += buf.len;
                self.zero_copy_bytes += buf.len;
                any_ext = true;
                self.ext_shards.append(self.a, .{
                    .base = @intFromPtr(ptr),
                    .len = chunk,
                    .buf = buf,
                }) catch return any_ext;
                off += chunk;
            }
        }
        return any_ext;
    }

    pub fn findExtView(self: *const WeightArena, bytes: []const u8) ?BufferRef {
        if (bytes.len == 0) return null;
        const p = @intFromPtr(bytes.ptr);
        for (self.ext_shards.items) |sh| {
            if (p >= sh.base and bytes.len <= sh.len and p - sh.base <= sh.len - bytes.len) {
                return sh.buf.view(p - sh.base);
            }
        }
        return null;
    }

    pub fn uploadRaw(self: *WeightArena, bytes: []const u8) !BufferRef {
        if (self.findExtView(bytes)) |ref| return ref;
        return self.uploadBytes(bytes);
    }

    pub fn nextSlabSize(self: *const WeightArena, need: usize) usize {
        if (self.remaining_hint > 0) {
            const raw = self.remaining_hint +| (self.remaining_hint / 16) +| (512 * 1024);
            const with_headroom = if (raw > std.math.maxInt(usize) - 63) self.slab_cap else align64(raw);
            return @min(self.slab_cap, @max(need, with_headroom));
        }
        const tail_floor: usize = if (self.used_ext_host) 256 * 1024 else 4 * 1024 * 1024;
        return @min(self.slab_cap, @max(need, tail_floor));
    }

    pub fn uploadBytes(self: *WeightArena, bytes: []const u8) !BufferRef {
        const need = align64(@max(bytes.len, 16));
        if (need > self.slab_cap) {
            const buf = try self.ctx.allocDeviceBuffer(need);
            errdefer self.ctx.freeBuffer(buf);
            if (bytes.len > 0) try self.ctx.upload(buf, 0, bytes);
            try self.buffers.append(self.a, buf);
            self.total_bytes += buf.len;
            self.remaining_hint -|= buf.len;
            return buf.view(0);
        }
        if (self.cur_slab == null or self.cur_off + need > self.cur_slab.?.len) {
            const slab_size = self.nextSlabSize(need);
            const slab = try self.ctx.allocDeviceBuffer(slab_size);
            errdefer self.ctx.freeBuffer(slab);
            try self.buffers.append(self.a, slab);
            self.total_bytes += slab.len;
            self.remaining_hint -|= slab.len;
            self.cur_slab = slab;
            self.cur_off = 0;
        }
        const off = self.cur_off;
        const slab = self.cur_slab.?;
        if (bytes.len > 0) try self.ctx.upload(slab, off, bytes);
        self.cur_off += need;
        return slab.view(off);
    }
};

test "WeightArena nextSlabSize and findExtView resist usize overflow near maxInt" {
    const a = std.testing.allocator;
    var ctx: gpu.Context = undefined;
    const cap: usize = 64 * 1024 * 1024;
    var arena = WeightArena{
        .a = a,
        .ctx = &ctx,
        .slab_cap = cap,
        .remaining_hint = std.math.maxInt(usize),
    };
    defer arena.ext_shards.deinit(a);

    try std.testing.expectEqual(cap, arena.nextSlabSize(4096));
    arena.remaining_hint = std.math.maxInt(usize) - 16;
    try std.testing.expectEqual(cap, arena.nextSlabSize(4096));

    // Normal remaining_hint values retain exact aligned headroom sizing.
    arena.remaining_hint = 1024 * 1024;
    const expected = align64(arena.remaining_hint + (arena.remaining_hint / 16) + (512 * 1024));
    try std.testing.expectEqual(expected, arena.nextSlabSize(4096));

    // Overflowing shard end must never panic or falsely match an unrelated slice.
    var backing: [128]u8 = @splat(0x5a);
    const good_base = @intFromPtr(&backing[0]);
    try arena.ext_shards.append(a, .{
        .base = std.math.maxInt(usize) - 64,
        .len = 256,
        .buf = .{ .len = 256 },
    });
    try arena.ext_shards.append(a, .{
        .base = good_base,
        .len = backing.len,
        .buf = .{ .gpu_addr = 0x1000, .len = backing.len },
    });
    const hit = arena.findExtView(backing[16..48]) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 0x1010), hit.gpu_addr);
    var outside: [16]u8 = @splat(0);
    try std.testing.expect(arena.findExtView(&outside) == null);
}
