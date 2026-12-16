//! A Qwen-VL prompt's image rows on the device for a family that runs the shared tower: its plan, features and splice.
//! V16.6 extensions (each gated by an opt-in `TF_THOR_V166_*` env flag; unset/0 preserves Step-0 behavior):
//! - `TF_THOR_V166_FRAME_LRU_MB=<N>` (default capacity `256` MiB when enabled; `0`/unset disables):
//!   GPU device frame-embedding LRU cache keyed by exact 128-bit full-content hash + `(gh, gw, out_hidden, mode, len, ctx)`.
//!   Copies hits via async `cuMemcpyDtoDAsync_v2` and runs the vision tower ONLY on uncached miss frames.
//! - `TF_THOR_V166_MEDIA_POOL=1`: Persistent reusable GPU `Media` `{features, src, rope}` buffer pool + async H2D on stream.
//! - `TF_THOR_V166_MAX_PATCHES=<P>` (e.g. `40960`): Configurable multi-frame batch patch cap (clamped to `[vision.max_patches, 65536]`).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const vision = @import("qwen_cuda.zig");

/// The image rows one request holds in all (each image keeps one tower call's 4,096 at most).
pub const max_image_tokens = 16384;
pub const default_lru_cap_mb: usize = 256;
pub const max_lru_cap_mb: usize = 2048;
pub const max_batch_patches_ceiling: usize = vision.max_batch_patches_ceiling;
pub const max_pool_slots: usize = 4;

pub const Limits = struct { image_tokens: u32 = 4096, max_images: u32 = 4, video_tokens: u32 = 0, max_videos: u32 = 0, max_frames: u32 = 0 };
pub fn checkLimits(l: Limits) !void {
    if (l.image_tokens == 0 or l.image_tokens > max_image_tokens or l.max_images == 0 or l.max_images > 64)
        return error.BadImageLimits;
}

pub const Run = extern struct {
    at: u32,
    gh: u32,
    gw: u32,
    pub fn tokens(r: Run) usize {
        return @as(usize, r.gh / 2) * (r.gw / 2);
    }
    pub fn patches(r: Run) usize {
        return @as(usize, r.gh) * r.gw;
    }
};

/// Effective run-count ceiling: images plus video frame pairs when video input is enabled.
fn maxRuns(l: Limits) usize {
    const vid_pairs: usize = if (l.video_tokens > 0 and l.max_videos > 0 and l.max_frames > 0)
        @as(usize, l.max_videos) * ((@as(usize, l.max_frames) + 1) / 2)
    else
        0;
    return @as(usize, l.max_images) + vid_pairs;
}

/// Effective token ceiling: images plus video token budget when video input is enabled.
fn maxRows(l: Limits) usize {
    return @as(usize, l.image_tokens) + if (l.video_tokens > 0) @as(usize, l.video_tokens) else 0;
}

// ---------------------------------------------------------------------------
// V16.6 Env Flag Parsers (pure & testable; unset/0 = Step-0 invariant)
// ---------------------------------------------------------------------------

pub fn parseBoolEnv(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

pub fn parseLruCapBytes(raw: ?[]const u8) usize {
    const s = raw orelse return 0;
    if (s.len == 0 or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"))
        return 0;
    if (std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on"))
        return default_lru_cap_mb << 20;
    const mb = std.fmt.parseInt(usize, s, 10) catch return 0;
    if (mb == 0) return 0;
    const capped: usize = @min(mb, max_lru_cap_mb);
    return capped << 20;
}

pub fn parseMaxBatchPatches(raw: ?[]const u8) usize {
    return vision.parseMaxBatchPatches(raw);
}

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    const p = std.c.getenv(name) orelse return null;
    return std.mem.span(p);
}

fn frameLruCapBytes() usize {
    return parseLruCapBytes(envSlice("TF_THOR_V166_FRAME_LRU_MB"));
}

fn mediaPoolEnabled() bool {
    return parseBoolEnv(envSlice("TF_THOR_V166_MEDIA_POOL"));
}

fn lruLogEnabled() bool {
    return parseBoolEnv(envSlice("TF_THOR_V166_FRAME_LRU_LOG"));
}

pub fn v19LruFastEnabled() bool {
    return parseBoolEnv(envSlice("TF_THOR_V19_VIDEO_LRU_FAST"));
}

pub fn v191PoolFastEnabled() bool {
    return parseBoolEnv(envSlice("TF_THOR_V191_VIDEO_POOL_FAST"));
}

pub fn maxBatchPatches() usize {
    return parseMaxBatchPatches(envSlice("TF_THOR_V166_MAX_PATCHES"));
}

// ---------------------------------------------------------------------------
// Portable Sync Primitive (same Zig 0.17 idiom as cuda/copy_source_sync.zig)
// ---------------------------------------------------------------------------

var sync_backend: std.Io.Threaded = .init_single_threaded;

const SyncMutex = struct {
    inner: std.Io.Mutex = .init,
    fn lock(m: *SyncMutex) void {
        m.inner.lockUncancelable(sync_backend.io());
    }
    fn unlock(m: *SyncMutex) void {
        m.inner.unlock(sync_backend.io());
    }
};

// ---------------------------------------------------------------------------
// V16.6-C1: 256 MiB GPU Device Frame Embedding LRU Cache
// ---------------------------------------------------------------------------

/// Exact 128-bit content-addressed key for a single image or temporal video frame pair.
/// Hashes 100% of payload bytes with two independent Wyhash seeds + exact byte length +
/// grid dimensions + output width + temporal/input mode + tower context tag.
pub const FrameKey = struct {
    h_lo: u64,
    h_hi: u64,
    gh: u32,
    gw: u32,
    out_hidden: u32,
    mode: u32, // 0 = pixels_f32, 1 = raw_jpeg, 2 = raw_rgb_single, 3 = raw_rgb_pair
    payload_len: u64,
    ctx_tag: usize,
};

const seed_lo: u64 = 0x243f6a8885a308d3;
const seed_hi: u64 = 0x13198a2e03707344;

inline fn feedDual(lo: *std.hash.Wyhash, hi: *std.hash.Wyhash, bytes: []const u8) void {
    lo.update(bytes);
    hi.update(bytes);
}

inline fn feedDualU64(lo: *std.hash.Wyhash, hi: *std.hash.Wyhash, v: u64) void {
    const b = std.mem.asBytes(&v);
    lo.update(b);
    hi.update(b);
}

pub fn computeFrameKey(im: lanes.stream.Image, out_hidden: usize, ctx_tag: usize) ?FrameKey {
    if (im.tokens == 0 or out_hidden == 0) return null;
    var lo = std.hash.Wyhash.init(seed_lo);
    var hi = std.hash.Wyhash.init(seed_hi);
    feedDualU64(&lo, &hi, im.gh);
    feedDualU64(&lo, &hi, im.gw);
    feedDualU64(&lo, &hi, out_hidden);
    feedDualU64(&lo, &hi, im.hash);

    var mode: u32 = 0;
    var payload_len: u64 = 0;

    if (im.raw) |raw| {
        switch (raw) {
            .jpeg => |jb| {
                if (jb.bytes.len == 0) return null;
                mode = 1;
                payload_len = jb.bytes.len;
                feedDualU64(&lo, &hi, mode);
                feedDualU64(&lo, &hi, jb.width);
                feedDualU64(&lo, &hi, jb.height);
                feedDualU64(&lo, &hi, jb.bytes.len);
                feedDual(&lo, &hi, jb.bytes);
            },
            .rgb => |rb| {
                if (rb.frame0.len == 0) return null;
                if (rb.stride == 0 and rb.frame0.len >= 96 and std.mem.eql(u8, rb.frame0[0..8], "TFNVDEC1")) {
                    // V19 Stage A1 O(1) key: PairHeader already embeds full 128-bit AnnexB Wyhash + pair indices.
                    mode = 4;
                    payload_len = rb.frame0.len;
                    feedDualU64(&lo, &hi, mode);
                    feedDualU64(&lo, &hi, rb.width);
                    feedDualU64(&lo, &hi, rb.height);
                    feedDual(&lo, &hi, rb.frame0);
                } else {
                    mode = if (rb.frame1 != null) 3 else 2;
                    const f1_len: u64 = if (rb.frame1) |f1| f1.len else 0;
                    payload_len = @as(u64, rb.frame0.len) + f1_len;
                    feedDualU64(&lo, &hi, mode);
                    feedDualU64(&lo, &hi, rb.width);
                    feedDualU64(&lo, &hi, rb.height);
                    feedDualU64(&lo, &hi, rb.stride);
                    feedDualU64(&lo, &hi, rb.frame0.len);
                    feedDual(&lo, &hi, rb.frame0);
                    feedDualU64(&lo, &hi, f1_len);
                    if (rb.frame1) |f1| feedDual(&lo, &hi, f1);
                }
            },
        }
    } else {
        if (im.pixels.len == 0) return null;
        const px_bytes = std.mem.sliceAsBytes(im.pixels);
        mode = 0;
        payload_len = px_bytes.len;
        feedDualU64(&lo, &hi, mode);
        feedDualU64(&lo, &hi, px_bytes.len);
        feedDual(&lo, &hi, px_bytes);
    }

    return .{
        .h_lo = lo.final(),
        .h_hi = hi.final(),
        .gh = im.gh,
        .gw = im.gw,
        .out_hidden = @intCast(out_hidden),
        .mode = mode,
        .payload_len = payload_len,
        .ctx_tag = ctx_tag,
    };
}

pub const LruStats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    recycled: u64 = 0,
    live_bytes: usize = 0,
    live_entries: usize = 0,
    cap_bytes: usize = 0,
};

pub const FrameEmbeddingLru = struct {
    const FreeSpan = struct { off: usize, len: usize };
    const Node = struct {
        key: FrameKey,
        buf: cuda.DeviceBuffer,
        slab_backed: bool = false,
        slab_off: usize = 0,
        slab_alloc_len: usize = 0,
        prev: ?*Node = null,
        next: ?*Node = null,
    };

    gpa: std.mem.Allocator,
    driver: ?*const cuda.Driver = null,
    cap_bytes: usize = 0,
    live_bytes: usize = 0,
    map: std.AutoHashMapUnmanaged(FrameKey, *Node) = .empty,
    head: ?*Node = null, // MRU
    tail: ?*Node = null, // LRU
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    recycled: u64 = 0,
    logged_init: bool = false,
    // V19 Stage A3: pre-carved contiguous GPU slab + async background populate stream (0 per-frame cuMemAlloc_v2!).
    slab: ?cuda.DeviceBuffer = null,
    free_spans: std.ArrayList(FreeSpan) = .empty,
    lru_stream: ?cuda.Stream = null,
    vit_done_ev: cuda.abi.Event = null,
    lru_done_ev: cuda.abi.Event = null,
    has_async_writes: bool = false,

    pub fn init(gpa: std.mem.Allocator, cap_bytes: usize) FrameEmbeddingLru {
        return .{ .gpa = gpa, .cap_bytes = cap_bytes };
    }

    fn destroyAsyncState(self: *FrameEmbeddingLru) void {
        if (self.driver) |d| {
            if (self.lru_done_ev) |ev| {
                _ = d.api.cuEventSynchronize(ev);
                _ = d.api.cuEventDestroy_v2(ev);
                self.lru_done_ev = null;
            }
            if (self.vit_done_ev) |ev| {
                _ = d.api.cuEventDestroy_v2(ev);
                self.vit_done_ev = null;
            }
        }
        if (self.lru_stream) |*st| {
            st.deinit();
            self.lru_stream = null;
        }
        self.has_async_writes = false;
    }

    fn freeSlab(self: *FrameEmbeddingLru) void {
        if (self.slab) |*sb| {
            sb.free();
            self.slab = null;
        }
        self.free_spans.clearRetainingCapacity();
    }

    pub fn deinit(self: *FrameEmbeddingLru) void {
        self.clear();
        self.map.deinit(self.gpa);
        self.free_spans.deinit(self.gpa);
        self.* = .{ .gpa = self.gpa, .cap_bytes = 0 };
    }

    pub fn clear(self: *FrameEmbeddingLru) void {
        self.destroyAsyncState();
        var cur = self.head;
        while (cur) |node| {
            const nxt = node.next;
            if (!node.slab_backed) node.buf.free();
            self.gpa.destroy(node);
            cur = nxt;
        }
        self.head = null;
        self.tail = null;
        self.live_bytes = 0;
        self.map.clearRetainingCapacity();
        self.freeSlab();
        self.driver = null;
    }

    fn ensureFastSlab(self: *FrameEmbeddingLru, driver: *const cuda.Driver) !void {
        if (self.cap_bytes == 0) return;
        if (self.slab == null or self.slab.?.len != self.cap_bytes) {
            if (self.head != null) self.clear();
            self.driver = driver;
            self.slab = try cuda.DeviceBuffer.alloc(driver, self.cap_bytes);
            self.free_spans.clearRetainingCapacity();
            try self.free_spans.append(self.gpa, .{ .off = 0, .len = self.cap_bytes });
        }
        if (self.lru_stream == null) {
            self.lru_stream = try cuda.Stream.init(driver, true);
        }
        if (self.vit_done_ev == null) {
            try driver.check(driver.api.cuEventCreate(&self.vit_done_ev, cuda.abi.event_disable_timing), "cuEventCreate(lru_vit)");
        }
        if (self.lru_done_ev == null) {
            try driver.check(driver.api.cuEventCreate(&self.lru_done_ev, cuda.abi.event_disable_timing), "cuEventCreate(lru_done)");
        }
    }

    fn slabAlloc(self: *FrameEmbeddingLru, aligned_len: usize) ?usize {
        for (self.free_spans.items, 0..) |*sp, i| {
            if (sp.len >= aligned_len) {
                const off = sp.off;
                if (sp.len == aligned_len) {
                    _ = self.free_spans.orderedRemove(i);
                } else {
                    sp.off += aligned_len;
                    sp.len -= aligned_len;
                }
                return off;
            }
        }
        return null;
    }

    fn slabFree(self: *FrameEmbeddingLru, off: usize, aligned_len: usize) void {
        if (aligned_len == 0) return;
        var pos: usize = 0;
        while (pos < self.free_spans.items.len and self.free_spans.items[pos].off < off) : (pos += 1) {}
        self.free_spans.insert(self.gpa, pos, .{ .off = off, .len = aligned_len }) catch return;
        if (pos + 1 < self.free_spans.items.len) {
            const cur = self.free_spans.items[pos];
            const nxt = self.free_spans.items[pos + 1];
            if (cur.off + cur.len == nxt.off) {
                self.free_spans.items[pos].len += nxt.len;
                _ = self.free_spans.orderedRemove(pos + 1);
            }
        }
        if (pos > 0) {
            const prev = self.free_spans.items[pos - 1];
            const cur = self.free_spans.items[pos];
            if (prev.off + prev.len == cur.off) {
                self.free_spans.items[pos - 1].len += cur.len;
                _ = self.free_spans.orderedRemove(pos);
            }
        }
    }

    pub fn reconfigure(self: *FrameEmbeddingLru, driver: *const cuda.Driver, cap_bytes: usize) void {
        if (self.driver != null and self.driver.? != driver) {
            self.clear();
        }
        self.driver = driver;
        self.cap_bytes = cap_bytes;
        if (!self.logged_init and cap_bytes > 0) {
            self.logged_init = true;
            std.log.info("qwen vision: V16.6 GPU Frame Embedding LRU active ({d} MiB cap)", .{cap_bytes >> 20});
        }
    }

    pub fn stats(self: *const FrameEmbeddingLru) LruStats {
        return .{
            .hits = self.hits,
            .misses = self.misses,
            .evictions = self.evictions,
            .recycled = self.recycled,
            .live_bytes = self.live_bytes,
            .live_entries = self.map.count(),
            .cap_bytes = self.cap_bytes,
        };
    }

    fn unlink(self: *FrameEmbeddingLru, node: *Node) void {
        if (node.prev) |p| p.next = node.next else self.head = node.next;
        if (node.next) |n| n.prev = node.prev else self.tail = node.prev;
        node.prev = null;
        node.next = null;
    }

    fn pushFront(self: *FrameEmbeddingLru, node: *Node) void {
        node.prev = null;
        node.next = self.head;
        if (self.head) |h| h.prev = node else self.tail = node;
        self.head = node;
    }

    fn touch(self: *FrameEmbeddingLru, node: *Node) void {
        if (self.head == node) return;
        self.unlink(node);
        self.pushFront(node);
    }

    /// Look up cached device pointer for `key` with exact expected byte size; promotes to MRU on hit.
    pub fn lookup(self: *FrameEmbeddingLru, driver: *const cuda.Driver, key: FrameKey, expected_bytes: usize) ?u64 {
        if (self.cap_bytes == 0 or self.driver != driver) return null;
        const node = self.map.get(key) orelse return null;
        if (node.buf.len != expected_bytes) return null;
        self.touch(node);
        self.hits += 1;
        return node.buf.ptr;
    }

    /// Insert using pre-carved contiguous GPU slab (ZERO per-frame cuMemAlloc_v2!) on `copy_stream`.
    pub fn putSlab(
        self: *FrameEmbeddingLru,
        driver: *const cuda.Driver,
        hit_stream: cuda.Stream,
        copy_stream: cuda.Stream,
        key: FrameKey,
        src_dev_ptr: u64,
        byte_len: usize,
        sync_before_evict: *bool,
    ) !void {
        if (self.cap_bytes == 0 or byte_len == 0 or byte_len > self.cap_bytes) return;
        if (self.driver != null and self.driver.? != driver) self.clear();
        self.driver = driver;
        if (self.map.get(key)) |existing| {
            self.touch(existing);
            return;
        }
        try self.ensureFastSlab(driver);
        const aligned_len = (byte_len + 255) & ~@as(usize, 255);
        if (aligned_len > self.cap_bytes) return;
        const slab_base = self.slab.?.ptr;

        var slot_off = self.slabAlloc(aligned_len);
        while (slot_off == null) {
            const victim = self.tail orelse break;
            if (sync_before_evict.*) {
                try hit_stream.synchronize();
                sync_before_evict.* = false;
            }
            if (self.has_async_writes) {
                if (self.lru_done_ev) |ev| {
                    try driver.check(driver.api.cuEventSynchronize(ev), "cuEventSynchronize(lru_evict)");
                }
                self.has_async_writes = false;
            }
            _ = self.map.remove(victim.key);
            self.unlink(victim);
            self.live_bytes -= victim.buf.len;
            self.evictions += 1;
            if (victim.slab_backed) {
                self.slabFree(victim.slab_off, victim.slab_alloc_len);
                self.recycled += 1;
            } else {
                victim.buf.free();
            }
            self.gpa.destroy(victim);
            slot_off = self.slabAlloc(aligned_len);
        }
        const off = slot_off orelse return;
        const dst_ptr = slab_base + off;
        try driver.check(
            driver.api.cuMemcpyDtoDAsync_v2(dst_ptr, src_dev_ptr, byte_len, copy_stream.handle),
            "cuMemcpyDtoDAsync(lru_put_slab)",
        );
        const node = try self.gpa.create(Node);
        errdefer {
            self.slabFree(off, aligned_len);
            self.gpa.destroy(node);
        }
        node.* = .{
            .key = key,
            .buf = .{ .d = driver, .ptr = dst_ptr, .len = byte_len },
            .slab_backed = true,
            .slab_off = off,
            .slab_alloc_len = aligned_len,
        };
        try self.map.put(self.gpa, key, node);
        self.pushFront(node);
        self.live_bytes += byte_len;
    }

    /// Insert or refresh a device embedding slice into LRU via async D2D copy on `stream`.
    /// Synchronizes `stream` once before recycling/freeing an evicted buffer if `sync_before_evict.*` is true.
    pub fn put(
        self: *FrameEmbeddingLru,
        driver: *const cuda.Driver,
        stream: cuda.Stream,
        key: FrameKey,
        src_dev_ptr: u64,
        byte_len: usize,
        sync_before_evict: *bool,
    ) !void {
        if (self.cap_bytes == 0 or byte_len == 0 or byte_len > self.cap_bytes) return;
        if (self.driver != null and self.driver.? != driver) self.clear();
        self.driver = driver;

        // Duplicate frame inside the same batch: already cached, just promote.
        if (self.map.get(key)) |existing| {
            self.touch(existing);
            return;
        }

        // Evict LRU tail entries until there is room; recycle an exact-size DeviceBuffer if evicted!
        var recycled_buf: ?cuda.DeviceBuffer = null;
        errdefer if (recycled_buf) |*rb| rb.free();

        while (self.live_bytes + byte_len > self.cap_bytes) {
            const victim = self.tail orelse break;
            if (sync_before_evict.*) {
                try stream.synchronize();
                sync_before_evict.* = false;
            }
            _ = self.map.remove(victim.key);
            self.unlink(victim);
            self.live_bytes -= victim.buf.len;
            self.evictions += 1;
            if (victim.slab_backed) {
                self.slabFree(victim.slab_off, victim.slab_alloc_len);
            } else if (recycled_buf == null and victim.buf.len == byte_len) {
                recycled_buf = victim.buf;
                self.recycled += 1;
            } else {
                victim.buf.free();
            }
            self.gpa.destroy(victim);
        }

        var buf = if (recycled_buf) |rb| blk: {
            recycled_buf = null;
            break :blk rb;
        } else try cuda.DeviceBuffer.alloc(driver, byte_len);
        errdefer buf.free();

        try driver.check(
            driver.api.cuMemcpyDtoDAsync_v2(buf.ptr, src_dev_ptr, byte_len, stream.handle),
            "cuMemcpyDtoDAsync(lru_put)",
        );

        const node = try self.gpa.create(Node);
        errdefer self.gpa.destroy(node);
        node.* = .{ .key = key, .buf = buf };

        try self.map.put(self.gpa, key, node);
        self.pushFront(node);
        self.live_bytes += byte_len;
    }
};

var global_lru_mu: SyncMutex = .{};
var global_lru: FrameEmbeddingLru = .{ .gpa = std.heap.page_allocator };

pub fn globalLruStats() LruStats {
    global_lru_mu.lock();
    defer global_lru_mu.unlock();
    return global_lru.stats();
}

// ---------------------------------------------------------------------------
// V16.6-C3: Persistent Reusable GPU Media Output/Meta Buffer Pool
// ---------------------------------------------------------------------------

pub const MediaPool = struct {
    pub const Slot = struct {
        driver: *const cuda.Driver,
        features: cuda.DeviceBuffer,
        src: cuda.DeviceBuffer,
        rope: cuda.DeviceBuffer,
    };

    slots: [max_pool_slots]?Slot = @splat(null),
    count: usize = 0,
    scatter_driver: ?*const cuda.Driver = null,
    scatter_stage: ?cuda.DeviceBuffer = null,
    alloc_hits: u64 = 0,
    alloc_misses: u64 = 0,

    fn roundUp(need: usize, gran: usize) usize {
        return std.mem.alignForward(usize, @max(need, gran), gran);
    }

    fn ensureBuf(driver: *const cuda.Driver, buf: *cuda.DeviceBuffer, need: usize, gran: usize) !bool {
        if (buf.len >= need and buf.ptr != 0) return true;
        if (buf.ptr != 0) buf.free();
        buf.* = try cuda.DeviceBuffer.alloc(driver, roundUp(need, gran));
        return false;
    }

    pub fn acquire(self: *MediaPool, driver: *const cuda.Driver, need_feat: usize, need_src: usize, need_rope: usize) !Slot {
        // Pop matching idle slot (LIFO for best cache locality).
        var found_idx: ?usize = null;
        var i: usize = self.count;
        while (i > 0) {
            i -= 1;
            if (self.slots[i]) |s| {
                if (s.driver == driver) {
                    found_idx = i;
                    break;
                }
            }
        }
        if (found_idx) |idx| {
            var slot = self.slots[idx].?;
            // Compact array
            var j = idx;
            while (j + 1 < self.count) : (j += 1) self.slots[j] = self.slots[j + 1];
            self.slots[self.count - 1] = null;
            self.count -= 1;

            errdefer {
                slot.features.free();
                slot.src.free();
                slot.rope.free();
            }
            const h_f = try ensureBuf(driver, &slot.features, need_feat, 64 << 10);
            const h_s = try ensureBuf(driver, &slot.src, need_src, 4 << 10);
            const h_r = try ensureBuf(driver, &slot.rope, need_rope, 4 << 10);
            if (h_f and h_s and h_r) self.alloc_hits += 1 else self.alloc_misses += 1;
            return slot;
        }

        self.alloc_misses += 1;
        var f = try cuda.DeviceBuffer.alloc(driver, roundUp(need_feat, 64 << 10));
        errdefer f.free();
        var s = try cuda.DeviceBuffer.alloc(driver, roundUp(need_src, 4 << 10));
        errdefer s.free();
        var r = try cuda.DeviceBuffer.alloc(driver, roundUp(need_rope, 4 << 10));
        errdefer r.free();
        return .{ .driver = driver, .features = f, .src = s, .rope = r };
    }

    pub fn release(self: *MediaPool, slot: Slot) void {
        if (self.count < max_pool_slots) {
            self.slots[self.count] = slot;
            self.count += 1;
            return;
        }
        var drop = slot;
        drop.features.free();
        drop.src.free();
        drop.rope.free();
    }

    pub fn acquireScatter(self: *MediaPool, driver: *const cuda.Driver, need: usize) !cuda.DeviceBuffer {
        if (self.scatter_stage) |*st| {
            if (self.scatter_driver == driver and st.len >= need) {
                const out = st.*;
                self.scatter_stage = null;
                self.scatter_driver = null;
                return out;
            }
            st.free();
            self.scatter_stage = null;
            self.scatter_driver = null;
        }
        return cuda.DeviceBuffer.alloc(driver, roundUp(need, 64 << 10));
    }

    pub fn releaseScatter(self: *MediaPool, driver: *const cuda.Driver, buf: cuda.DeviceBuffer) void {
        if (self.scatter_stage == null) {
            self.scatter_driver = driver;
            self.scatter_stage = buf;
            return;
        }
        var drop = buf;
        drop.free();
    }

    pub fn deinit(self: *MediaPool) void {
        for (0..self.count) |i| {
            if (self.slots[i]) |*s| {
                s.features.free();
                s.src.free();
                s.rope.free();
                self.slots[i] = null;
            }
        }
        self.count = 0;
        if (self.scatter_stage) |*st| {
            st.free();
            self.scatter_stage = null;
            self.scatter_driver = null;
        }
    }
};

var global_pool_mu: SyncMutex = .{};
var global_pool: MediaPool = .{};

fn uploadAsyncChunked(driver: *const cuda.Driver, stream: cuda.Stream, dst: u64, bytes: []const u8) !void {
    if (bytes.len == 0) return;
    const max_chunk: usize = 16 << 20;
    var off: usize = 0;
    while (off < bytes.len) {
        const chunk = @min(max_chunk, bytes.len - off);
        try cuda.copy_source.enqueue(driver, dst + off, bytes[off..][0..chunk], stream);
        off += chunk;
    }
}

// ---------------------------------------------------------------------------
// Plan, Placeholders, Layout, Encoder, View, Media
// ---------------------------------------------------------------------------

pub const Plan = struct {
    a: std.mem.Allocator,
    runs: []Run,
    src: []i32,
    pos: []i32,
    delta: i32,
    rows: usize,
    pub fn init(a: std.mem.Allocator, n: usize, runs: []const Run, limits: Limits) !Plan {
        try checkLimits(limits);
        const run_cap = maxRuns(limits);
        const row_cap = maxRows(limits);
        if (n == 0 or n > std.math.maxInt(i32) / 3 or runs.len == 0 or runs.len > run_cap)
            return error.BadImageCount;
        var end: usize = 0;
        var rows: usize = 0;
        for (runs) |r| {
            if (r.gh == 0 or r.gw == 0 or r.gh > 4096 or r.gw > 4096 or r.gh % 2 != 0 or r.gw % 2 != 0 or
                r.patches() > vision.max_patches or r.tokens() > row_cap) return error.BadImageGrid;
            if (r.at == 0 or r.at <= end or r.at >= n or r.tokens() >= n - r.at) return error.BadImagePlaceholders;
            end = r.at + r.tokens();
            rows += r.tokens();
            if (rows > row_cap) return error.BadImageGrid;
        }
        const rr = try a.dupe(Run, runs);
        errdefer a.free(rr);
        const src = try a.alloc(i32, n);
        errdefer a.free(src);
        const pos = try a.alloc(i32, 3 * n);
        errdefer a.free(pos);
        return .{ .a = a, .runs = rr, .src = src, .pos = pos, .delta = layout(n, rr, src, pos), .rows = rows };
    }
    pub fn deinit(p: *Plan) void {
        p.a.free(p.runs);
        p.a.free(p.src);
        p.a.free(p.pos);
    }
};

pub fn placeholders(a: std.mem.Allocator, c: vision.Config, ids: []const u32, images: []const lanes.stream.Image, l: Limits) !Plan {
    try checkLimits(l);
    if (images.len == 0 or images.len > maxRuns(l)) return error.BadImageCount;
    const runs = try a.alloc(Run, images.len);
    defer a.free(runs);
    for (images, 0..) |im, i| runs[i] = .{ .at = im.at, .gh = im.gh, .gw = im.gw };
    var p = try Plan.init(a, ids.len, runs, l);
    errdefer p.deinit();
    var j: usize = 0;
    for (ids, 0..) |id, at| {
        if (j < p.runs.len and at == p.runs[j].at) {
            const r = p.runs[j];
            const im = images[j];
            if (im.tokens != r.tokens()) return error.BadImagePatches;
            if (im.raw == null and im.pixels.len != r.patches() * vision.patch_width) return error.BadImagePatches;
            if (ids[at - 1] != c.vision_start or ids[at + r.tokens()] != c.vision_end) return error.BadImagePlaceholders;
            // an image group's rows are <|image_pad|>; a video group's are <|video_pad|>
            const mark = ids[at];
            if (mark != c.image_token and (c.video_token == null or mark != c.video_token.?))
                return error.BadImagePlaceholders;
            for (ids[at..][0..r.tokens()]) |x| if (x != mark) return error.BadImagePlaceholders;
            j += 1;
        }
        if ((id == c.image_token or (c.video_token != null and id == c.video_token.?)) and p.src[at] < 0)
            return error.BadImagePlaceholders;
    }
    return p;
}

pub fn layout(n: usize, runs: []const Run, src: []i32, pos: []i32) i32 {
    @memset(src, -1);
    var next: i32 = 0;
    var cursor: usize = 0;
    var row: i32 = 0;
    for (runs) |img| {
        const begin = img.at;
        const h: usize = img.gh / 2;
        const w: usize = img.gw / 2;
        for (cursor..begin) |r| {
            const v = next + @as(i32, @intCast(r - cursor));
            for (0..3) |a| pos[a * n + r] = v;
        }
        const base = next + @as(i32, @intCast(begin - cursor));
        for (0..h * w) |k| {
            const r = begin + k;
            pos[r] = base;
            pos[n + r] = base + @as(i32, @intCast(k / w));
            pos[2 * n + r] = base + @as(i32, @intCast(k % w));
            src[r] = row;
            row += 1;
        }
        next = base + @as(i32, @intCast(@max(h, w)));
        cursor = begin + h * w;
    }
    for (cursor..n) |r| {
        const v = next + @as(i32, @intCast(r - cursor));
        for (0..3) |a| pos[a * n + r] = v;
    }
    return next - @as(i32, @intCast(cursor));
}

pub const Encoder = struct {
    ctx: *anyopaque,
    config: vision.Config,
    driver: *const cuda.Driver,
    stream: cuda.Stream,
    splice: cuda.Function,
    encode: *const fn (*anyopaque, []const f32, []const vision.Grid, u64) anyerror!void,
    encode_batch: ?*const fn (*anyopaque, []const []const f32, []const vision.Grid, u64) anyerror!void = null,
    encode_batch_images: ?*const fn (*anyopaque, []const lanes.stream.Image, u64) anyerror!void = null,
};

pub const View = struct {
    features: u64,
    src: u64,
    rope: u64,
    n: usize,
    delta: i32,
    width: usize,
    splice_fn: cuda.Function,
    // Logical rows retain cache indices. M-RoPE changes the angle alone.
    pub fn inject(m: View, s: cuda.Stream, out: u64, at: usize, rows: usize, copies: usize) !void {
        if (at >= m.n or rows == 0) return;
        var args: cuda.Args = .{};
        args.add(m.features);
        args.add(m.src);
        args.add(out);
        args.add(@as(i32, @intCast(at)));
        args.add(@as(i32, @intCast(m.n)));
        args.add(@as(i32, @intCast(m.width)));
        args.add(@as(i32, @intCast(copies)));
        try cuda.launch.launch(m.splice_fn, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((m.width * copies + 255) / 256), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
    }
};

fn dispatchEncode(a: std.mem.Allocator, enc: Encoder, batch: []const lanes.stream.Image, dst_dev: u64, width: usize) !void {
    if (batch.len == 0) return;
    if (enc.encode_batch_images) |batch_img_fn| {
        try batch_img_fn(enc.ctx, batch, dst_dev);
        return;
    }
    if (enc.encode_batch) |batch_fn| {
        const chunks = try a.alloc([]const f32, batch.len);
        defer a.free(chunks);
        const grids = try a.alloc(vision.Grid, batch.len);
        defer a.free(grids);
        for (batch, 0..) |im, i| {
            chunks[i] = im.pixels;
            grids[i] = .{ .h = im.gh, .w = im.gw };
        }
        try batch_fn(enc.ctx, chunks, grids, dst_dev);
        return;
    }
    var row_off: usize = 0;
    for (batch) |im| {
        try enc.encode(enc.ctx, im.pixels, &.{.{ .h = im.gh, .w = im.gw }}, dst_dev + row_off * width * 2);
        row_off += im.tokens;
    }
}

pub const Media = struct {
    plan: Plan,
    features: cuda.DeviceBuffer,
    src: cuda.DeviceBuffer,
    rope: cuda.DeviceBuffer,
    width: usize,
    splice: cuda.Function,
    pooled: bool = false,
    pool_owner: ?*MediaPool = null,
    lru_wait_ev: cuda.abi.Event = null,

    pub fn allocate(p: Plan, enc: Encoder) !Media {
        return allocateInner(p, enc, null, false);
    }

    fn allocateInner(p: Plan, enc: Encoder, pool: ?*MediaPool, async_on_stream: bool) !Media {
        var plan = p;
        errdefer plan.deinit();
        const need_f = p.rows * enc.config.out_hidden * 2;
        const need_src = p.src.len * 4;
        const need_rope = p.pos.len * 4;
        var f: cuda.DeviceBuffer = undefined;
        var src: cuda.DeviceBuffer = undefined;
        var rope: cuda.DeviceBuffer = undefined;
        var pooled = false;
        if (pool) |mp| {
            const slot = blk: {
                if (mp == &global_pool) {
                    global_pool_mu.lock();
                    defer global_pool_mu.unlock();
                    break :blk try mp.acquire(enc.driver, need_f, need_src, need_rope);
                } else {
                    break :blk try mp.acquire(enc.driver, need_f, need_src, need_rope);
                }
            };
            f = slot.features;
            src = slot.src;
            rope = slot.rope;
            pooled = true;
        } else {
            f = try cuda.DeviceBuffer.alloc(enc.driver, need_f);
            errdefer f.free();
            src = try cuda.DeviceBuffer.alloc(enc.driver, need_src);
            errdefer src.free();
            rope = try cuda.DeviceBuffer.alloc(enc.driver, need_rope);
        }
        errdefer if (pooled) {
            const mp = pool.?;
            const slot: MediaPool.Slot = .{ .driver = enc.driver, .features = f, .src = src, .rope = rope };
            if (mp == &global_pool) {
                global_pool_mu.lock();
                defer global_pool_mu.unlock();
                mp.release(slot);
            } else {
                mp.release(slot);
            }
        } else {
            rope.free();
            src.free();
            f.free();
        };
        if (async_on_stream) {
            uploadAsyncChunked(enc.driver, enc.stream, src.ptr, std.mem.sliceAsBytes(p.src)) catch |e| {
                @import("qwen_completion.zig").drain(enc.driver, enc.stream);
                return e;
            };
            uploadAsyncChunked(enc.driver, enc.stream, rope.ptr, std.mem.sliceAsBytes(p.pos)) catch |e| {
                @import("qwen_completion.zig").drain(enc.driver, enc.stream);
                return e;
            };
        } else {
            // each upload waits on the default stream; one whose wait fails drains it before the frees above run
            try @import("qwen_completion.zig").upload(src, 0, std.mem.sliceAsBytes(p.src));
            try @import("qwen_completion.zig").upload(rope, 0, std.mem.sliceAsBytes(p.pos));
        }
        return .{
            .plan = p,
            .features = f,
            .src = src,
            .rope = rope,
            .width = enc.config.out_hidden,
            .splice = enc.splice,
            .pooled = pooled,
            .pool_owner = pool,
        };
    }

    /// The plan from every image; the tower skips images ending by `from`, rows a kept state holds (never spliced).
    pub fn init(a: std.mem.Allocator, enc: Encoder, ids: []const u32, images: []const lanes.stream.Image, l: Limits, from: usize) !Media {
        const use_pool = mediaPoolEnabled();
        const lru_cap = frameLruCapBytes();
        const mp: ?*MediaPool = if (use_pool) &global_pool else null;
        if (lru_cap > 0) {
            return initWithOptions(a, enc, ids, images, l, from, mp, &global_lru, lru_cap, maxBatchPatches(), true);
        }
        return initWithOptions(a, enc, ids, images, l, from, mp, null, 0, maxBatchPatches(), false);
    }

    /// Internal/testable entry point allowing explicit MediaPool, FrameEmbeddingLru, and batch patch limit.
    pub fn initWithOptions(
        a: std.mem.Allocator,
        enc: Encoder,
        ids: []const u32,
        images: []const lanes.stream.Image,
        l: Limits,
        from: usize,
        pool: ?*MediaPool,
        lru: ?*FrameEmbeddingLru,
        lru_cap_bytes: usize,
        batch_patch_limit: usize,
        lock_global_lru: bool,
    ) !Media {
        const plan = try placeholders(a, enc.config, ids, images, l);
        var m = try allocateInner(plan, enc, pool, pool != null);
        errdefer m.deinit();
        errdefer @import("qwen_completion.zig").drain(enc.driver, enc.stream);

        const patch_limit = @max(batch_patch_limit, vision.max_patches);

        if (lru != null and lru_cap_bytes > 0) {
            try m.encodeWithLru(a, enc, images, from, pool, lru.?, lru_cap_bytes, patch_limit, lock_global_lru);
            if (!v191PoolFastEnabled()) try enc.stream.synchronize();
            return m;
        }

        // Baseline / Step-0 batched dispatch (with optional TF_THOR_V166_MAX_PATCHES packing).
        if (enc.encode_batch_images) |batch_img_fn| {
            var batch: std.ArrayList(lanes.stream.Image) = .empty;
            defer batch.deinit(a);
            var row: usize = 0;
            var batch_row0: usize = 0;
            var batch_patches: usize = 0;
            for (images) |im| {
                const keep = @as(usize, im.at) + im.tokens > from;
                const im_patches = @as(usize, im.gh) * im.gw;
                if (!keep or (batch.items.len > 0 and batch_patches + im_patches > patch_limit)) {
                    if (batch.items.len > 0) {
                        try batch_img_fn(enc.ctx, batch.items, m.features.ptr + batch_row0 * m.width * 2);
                        batch.clearRetainingCapacity();
                        batch_patches = 0;
                    }
                }
                if (keep) {
                    if (batch.items.len == 0) batch_row0 = row;
                    try batch.append(a, im);
                    batch_patches += im_patches;
                }
                row += im.tokens;
            }
            if (batch.items.len > 0) {
                try batch_img_fn(enc.ctx, batch.items, m.features.ptr + batch_row0 * m.width * 2);
            }
        } else if (enc.encode_batch) |batch_fn| {
            var chunks: std.ArrayList([]const f32) = .empty;
            defer chunks.deinit(a);
            var grids: std.ArrayList(vision.Grid) = .empty;
            defer grids.deinit(a);
            var row: usize = 0;
            var batch_row0: usize = 0;
            var batch_patches: usize = 0;
            for (images) |im| {
                const keep = @as(usize, im.at) + im.tokens > from;
                const im_patches = @as(usize, im.gh) * im.gw;
                if (!keep or (chunks.items.len > 0 and batch_patches + im_patches > patch_limit)) {
                    if (chunks.items.len > 0) {
                        try batch_fn(enc.ctx, chunks.items, grids.items, m.features.ptr + batch_row0 * m.width * 2);
                        chunks.clearRetainingCapacity();
                        grids.clearRetainingCapacity();
                        batch_patches = 0;
                    }
                }
                if (keep) {
                    if (chunks.items.len == 0) batch_row0 = row;
                    try chunks.append(a, im.pixels);
                    try grids.append(a, .{ .h = im.gh, .w = im.gw });
                    batch_patches += im_patches;
                }
                row += im.tokens;
            }
            if (chunks.items.len > 0) {
                try batch_fn(enc.ctx, chunks.items, grids.items, m.features.ptr + batch_row0 * m.width * 2);
            }
        } else {
            var row: usize = 0;
            for (images) |im| {
                if (@as(usize, im.at) + im.tokens > from) try enc.encode(enc.ctx, im.pixels, &.{.{ .h = im.gh, .w = im.gw }}, m.features.ptr + row * m.width * 2);
                row += im.tokens;
            }
        }
        try enc.stream.synchronize();
        return m;
    }

    fn encodeWithLru(
        m: *Media,
        a: std.mem.Allocator,
        enc: Encoder,
        images: []const lanes.stream.Image,
        from: usize,
        pool: ?*MediaPool,
        lru: *FrameEmbeddingLru,
        lru_cap_bytes: usize,
        patch_limit: usize,
        lock_global: bool,
    ) !void {
        const n_imgs = images.len;
        const keys = try a.alloc(?FrameKey, n_imgs);
        defer a.free(keys);
        const byte_offs = try a.alloc(usize, n_imgs);
        defer a.free(byte_offs);
        const byte_lens = try a.alloc(usize, n_imgs);
        defer a.free(byte_lens);
        const keep_mask = try a.alloc(bool, n_imgs);
        defer a.free(keep_mask);
        const is_hit = try a.alloc(bool, n_imgs);
        defer a.free(is_hit);
        @memset(is_hit, false);

        const ctx_tag = @intFromPtr(enc.ctx);
        var row: usize = 0;
        for (images, 0..) |im, i| {
            const keep = @as(usize, im.at) + im.tokens > from;
            keep_mask[i] = keep;
            byte_offs[i] = row * m.width * 2;
            byte_lens[i] = @as(usize, im.tokens) * m.width * 2;
            keys[i] = if (keep) computeFrameKey(im, m.width, ctx_tag) else null;
            row += im.tokens;
        }

        // Phase 1: Look up cached frames under lock and enqueue fast async D2D copies into m.features.
        var req_hits: usize = 0;
        var req_misses: usize = 0;
        var miss_indices: std.ArrayList(usize) = .empty;
        defer miss_indices.deinit(a);
        {
            if (lock_global) global_lru_mu.lock();
            defer if (lock_global) global_lru_mu.unlock();
            lru.reconfigure(enc.driver, lru_cap_bytes);
            var waited_async_lru = false;
            for (0..n_imgs) |i| {
                if (!keep_mask[i]) continue;
                if (keys[i]) |k| {
                    if (lru.lookup(enc.driver, k, byte_lens[i])) |cached_ptr| {
                        if (!waited_async_lru and lru.has_async_writes) {
                            if (lru.lru_done_ev) |ev| {
                                try enc.driver.check(enc.driver.api.cuStreamWaitEvent(enc.stream.handle, ev, 0), "cuStreamWaitEvent(lru_hit)");
                            }
                            waited_async_lru = true;
                        }
                        try enc.driver.check(
                            enc.driver.api.cuMemcpyDtoDAsync_v2(m.features.ptr + byte_offs[i], cached_ptr, byte_lens[i], enc.stream.handle),
                            "cuMemcpyDtoDAsync(lru_hit)",
                        );
                        is_hit[i] = true;
                        req_hits += 1;
                        continue;
                    }
                    lru.misses += 1;
                }
                try miss_indices.append(a, i);
                req_misses += 1;
            }
        }

        // Phase 2: Run Vision Tower ONLY on uncached miss frames, packing up to `patch_limit`.
        if (miss_indices.items.len > 0) {
            var batch_imgs: std.ArrayList(lanes.stream.Image) = .empty;
            defer batch_imgs.deinit(a);
            var batch_idx: std.ArrayList(usize) = .empty;
            defer batch_idx.deinit(a);

            var mi: usize = 0;
            while (mi < miss_indices.items.len) {
                batch_imgs.clearRetainingCapacity();
                batch_idx.clearRetainingCapacity();
                var batch_patches: usize = 0;
                var batch_bytes: usize = 0;
                while (mi < miss_indices.items.len) {
                    const idx = miss_indices.items[mi];
                    const im = images[idx];
                    const im_patches = @as(usize, im.gh) * im.gw;
                    if (batch_imgs.items.len > 0 and batch_patches + im_patches > patch_limit) break;
                    try batch_imgs.append(a, im);
                    try batch_idx.append(a, idx);
                    batch_patches += im_patches;
                    batch_bytes += byte_lens[idx];
                    mi += 1;
                }

                // Check if this miss batch occupies a single contiguous byte span in m.features.
                var contiguous = true;
                const first_off = byte_offs[batch_idx.items[0]];
                var expected_off = first_off;
                for (batch_idx.items) |idx| {
                    if (byte_offs[idx] != expected_off) {
                        contiguous = false;
                        break;
                    }
                    expected_off += byte_lens[idx];
                }

                if (contiguous) {
                    // Zero staging buffer, zero scatter copy: write straight into m.features!
                    try dispatchEncode(a, enc, batch_imgs.items, m.features.ptr + first_off, m.width);
                } else {
                    // Non-contiguous misses: run 1 batched ViT pass into pooled staging, then scatter via D2D!
                    var stage = if (pool) |mp| blk: {
                        if (mp == &global_pool) {
                            global_pool_mu.lock();
                            defer global_pool_mu.unlock();
                            break :blk try mp.acquireScatter(enc.driver, batch_bytes);
                        } else {
                            break :blk try mp.acquireScatter(enc.driver, batch_bytes);
                        }
                    } else try cuda.DeviceBuffer.alloc(enc.driver, batch_bytes);
                    var stage_released = false;
                    errdefer if (!stage_released) {
                        @import("qwen_completion.zig").drain(enc.driver, enc.stream);
                        if (pool) |mp| {
                            if (mp == &global_pool) {
                                global_pool_mu.lock();
                                defer global_pool_mu.unlock();
                                mp.releaseScatter(enc.driver, stage);
                            } else {
                                mp.releaseScatter(enc.driver, stage);
                            }
                        } else stage.free();
                    };

                    try dispatchEncode(a, enc, batch_imgs.items, stage.ptr, m.width);
                    var stage_off: usize = 0;
                    for (batch_idx.items) |idx| {
                        const blen = byte_lens[idx];
                        try enc.driver.check(
                            enc.driver.api.cuMemcpyDtoDAsync_v2(m.features.ptr + byte_offs[idx], stage.ptr + stage_off, blen, enc.stream.handle),
                            "cuMemcpyDtoDAsync(lru_scatter)",
                        );
                        stage_off += blen;
                    }
                    // Ensure scatter D2D completes before staging buffer is returned/freed.
                    try enc.stream.synchronize();
                    if (pool) |mp| {
                        if (mp == &global_pool) {
                            global_pool_mu.lock();
                            defer global_pool_mu.unlock();
                            mp.releaseScatter(enc.driver, stage);
                        } else {
                            mp.releaseScatter(enc.driver, stage);
                        }
                    } else {
                        stage.free();
                    }
                    stage_released = true;
                }
            }

            // Phase 3: Populate LRU with newly computed miss embeddings.
            // V19 Stage A3: pre-carved GPU slab (0 per-frame cuMemAlloc_v2) + async background lru_stream!
            var need_sync_before_evict = (req_hits > 0);
            const use_fast_lru = v19LruFastEnabled();
            {
                if (lock_global) global_lru_mu.lock();
                defer if (lock_global) global_lru_mu.unlock();
                if (use_fast_lru) {
                    try lru.ensureFastSlab(enc.driver);
                    const lru_s = lru.lru_stream.?;
                    try enc.driver.check(enc.driver.api.cuEventRecord(lru.vit_done_ev, enc.stream.handle), "cuEventRecord(lru_vit)");
                    try enc.driver.check(enc.driver.api.cuStreamWaitEvent(lru_s.handle, lru.vit_done_ev, 0), "cuStreamWaitEvent(lru_pop)");
                    for (miss_indices.items) |idx| {
                        if (keys[idx]) |k| {
                            try lru.putSlab(enc.driver, enc.stream, lru_s, k, m.features.ptr + byte_offs[idx], byte_lens[idx], &need_sync_before_evict);
                        }
                    }
                    try enc.driver.check(enc.driver.api.cuEventRecord(lru.lru_done_ev, lru_s.handle), "cuEventRecord(lru_done)");
                    lru.has_async_writes = true;
                    m.lru_wait_ev = lru.lru_done_ev;
                } else {
                    for (miss_indices.items) |idx| {
                        if (keys[idx]) |k| {
                            try lru.put(enc.driver, enc.stream, k, m.features.ptr + byte_offs[idx], byte_lens[idx], &need_sync_before_evict);
                        }
                    }
                }
            }
        }

        if (lruLogEnabled()) {
            const st = blk: {
                if (lock_global) global_lru_mu.lock();
                defer if (lock_global) global_lru_mu.unlock();
                break :blk lru.stats();
            };
            std.log.info(
                "qwen vision LRU: req hits={d} misses={d} | total hits={d} misses={d} evict={d} recycle={d} live={d:.1}/{d} MiB ({d} entries)",
                .{
                    req_hits,
                    req_misses,
                    st.hits,
                    st.misses,
                    st.evictions,
                    st.recycled,
                    @as(f64, @floatFromInt(st.live_bytes)) / (1024.0 * 1024.0),
                    st.cap_bytes >> 20,
                    st.live_entries,
                },
            );
        }
    }

    pub fn view(m: *const Media) View {
        return .{ .features = m.features.ptr, .src = m.src.ptr, .rope = m.rope.ptr, .n = m.plan.src.len, .delta = m.plan.delta, .width = m.width, .splice_fn = m.splice };
    }

    pub fn deinit(m: *Media) void {
        if (m.lru_wait_ev) |ev| {
            _ = m.features.d.api.cuEventSynchronize(ev);
            m.lru_wait_ev = null;
        }
        if (m.pooled) {
            if (m.pool_owner) |mp| {
                const slot: MediaPool.Slot = .{ .driver = m.features.d, .features = m.features, .src = m.src, .rope = m.rope };
                if (mp == &global_pool) {
                    global_pool_mu.lock();
                    defer global_pool_mu.unlock();
                    mp.release(slot);
                } else {
                    mp.release(slot);
                }
            } else {
                m.features.free();
                m.src.free();
                m.rope.free();
            }
        } else {
            m.features.free();
            m.src.free();
            m.rope.free();
        }
        m.plan.deinit();
    }
};

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "an image plan bounds its grids, counts and limits, and lays out interleaved M-RoPE positions" {
    const a = std.testing.allocator;
    var p = try Plan.init(a, 12, &.{.{ .at = 2, .gh = 4, .gw = 6 }}, .{});
    defer p.deinit();
    try std.testing.expectEqualSlices(i32, &.{ -1, -1, 0, 1, 2, 3, 4, 5, -1, -1, -1, -1 }, p.src);
    try std.testing.expectEqual(@as(i32, -3), p.delta);
    try std.testing.expectEqual(@as(i32, 2), p.pos[2]);
    try std.testing.expectEqual(@as(i32, 3), p.pos[12 + 5]);
    try std.testing.expectEqual(@as(i32, 4), p.pos[24 + 4]);
    try std.testing.expectError(error.BadImageGrid, Plan.init(a, 12, &.{.{ .at = 2, .gh = 3, .gw = 4 }}, .{}));
    try std.testing.expectError(error.BadImageGrid, Plan.init(a, 12, &.{.{ .at = 2, .gh = 4096, .gw = 4096 }}, .{}));
    try std.testing.expectError(error.BadImagePlaceholders, Plan.init(a, 5, &.{.{ .at = 2, .gh = 4, .gw = 4 }}, .{}));
    try std.testing.expectError(error.BadImageCount, Plan.init(a, 20, &.{ .{ .at = 2, .gh = 2, .gw = 2 }, .{ .at = 8, .gh = 2, .gw = 2 } }, .{ .max_images = 1 }));
    try std.testing.expectError(error.BadImageLimits, checkLimits(.{ .max_images = 65 }));
    try std.testing.expectError(error.BadImageLimits, checkLimits(.{ .image_tokens = max_image_tokens + 1 }));
    try checkLimits(.{ .image_tokens = max_image_tokens, .max_images = 64 });
}

test "a request's images share the configured token budget, each at most one tower call's" {
    const a = std.testing.allocator;
    const runs = [_]Run{ .{ .at = 2, .gh = 128, .gw = 128 }, .{ .at = 5000, .gh = 128, .gw = 128 }, .{ .at = 9500, .gh = 128, .gw = 128 } };
    var p = try Plan.init(a, 14000, &runs, .{ .image_tokens = max_image_tokens, .max_images = 4 });
    defer p.deinit();
    try std.testing.expectEqual(@as(usize, 3 * 4096), p.rows);
    try std.testing.expectEqual(@as(i32, 2 * 4096), p.src[9500]);
    try std.testing.expectError(error.BadImageGrid, Plan.init(a, 14000, &runs, .{ .max_images = 4 }));
    try std.testing.expectError(error.BadImageGrid, Plan.init(a, 14000, &.{.{ .at = 2, .gh = 130, .gw = 128 }}, .{ .image_tokens = max_image_tokens }));
}

test "V16.6 env parsers clamp safely and stay Step-0 off when unset" {
    try std.testing.expect(!parseBoolEnv(null));
    try std.testing.expect(!parseBoolEnv("0"));
    try std.testing.expect(parseBoolEnv("1"));
    try std.testing.expect(parseBoolEnv("true"));
    try std.testing.expectEqual(@as(usize, 0), parseLruCapBytes(null));
    try std.testing.expectEqual(@as(usize, 0), parseLruCapBytes("0"));
    try std.testing.expectEqual(@as(usize, 256 << 20), parseLruCapBytes("256"));
    try std.testing.expectEqual(@as(usize, 256 << 20), parseLruCapBytes("on"));
    try std.testing.expectEqual(@as(usize, max_lru_cap_mb << 20), parseLruCapBytes("999999"));
    try std.testing.expectEqual(@as(usize, vision.max_patches), parseMaxBatchPatches(null));
    try std.testing.expectEqual(@as(usize, vision.max_patches), parseMaxBatchPatches("1000"));
    try std.testing.expectEqual(@as(usize, 40960), parseMaxBatchPatches("40960"));
    try std.testing.expectEqual(@as(usize, max_batch_patches_ceiling), parseMaxBatchPatches("999999"));
}

test "V16.6 FrameEmbeddingLru hit/miss/sliding/scatter/eviction/collision-resistance and MediaPool reuse" {
    const a = std.testing.allocator;

    // Host-RAM-backed mock CUDA driver so D2D copies transfer real bytes we verify bit-for-bit!
    const MockDev = struct {
        const AllocRec = struct { base: [*]align(16) u8, len: usize };
        var allocs: std.AutoHashMapUnmanaged(u64, AllocRec) = .empty;
        var live_allocs: usize = 0;
        var total_allocs: usize = 0;
        var d2d_copies: usize = 0;

        fn reset() void {
            allocs = .empty;
            live_allocs = 0;
            total_allocs = 0;
            d2d_copies = 0;
        }
        fn deinitAll() void {
            var it = allocs.valueIterator();
            while (it.next()) |rec| std.testing.allocator.free(rec.base[0..rec.len]);
            allocs.deinit(std.testing.allocator);
        }
        fn dalloc(out: *u64, n: usize) callconv(.c) c_int {
            const bytes = std.testing.allocator.alignedAlloc(u8, .@"16", @max(n, 16)) catch return 2;
            @memset(bytes, 0);
            const addr = @intFromPtr(bytes.ptr);
            allocs.put(std.testing.allocator, addr, .{ .base = bytes.ptr, .len = bytes.len }) catch {
                std.testing.allocator.free(bytes);
                return 2;
            };
            live_allocs += 1;
            total_allocs += 1;
            out.* = addr;
            return 0;
        }
        fn dfree(ptr: u64) callconv(.c) c_int {
            if (allocs.fetchRemove(ptr)) |kv| {
                std.testing.allocator.free(kv.value.base[0..kv.value.len]);
                live_allocs -= 1;
            }
            return 0;
        }
        fn htod(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) c_int {
            if (n > 0) @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
            return 0;
        }
        fn htodAsync(dst: u64, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
            if (n > 0) @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
            return 0;
        }
        fn dtodAsync(dst: u64, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
            if (n > 0) @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrFromInt(src))[0..n]);
            d2d_copies += 1;
            return 0;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
            return 0;
        }
        fn ctxSync() callconv(.c) c_int {
            return 0;
        }
        fn hostAlloc(out: *?*anyopaque, n: usize, _: c_uint) callconv(.c) c_int {
            const bytes = std.testing.allocator.alignedAlloc(u8, .@"16", n + 16) catch return 2;
            std.mem.writeInt(usize, bytes[0..@sizeOf(usize)], n + 16, .little);
            out.* = bytes.ptr + 16;
            return 0;
        }
        fn hostFree(ptr: ?*anyopaque) callconv(.c) c_int {
            const base: [*]align(16) u8 = @alignCast(@as([*]u8, @ptrCast(ptr.?)) - 16);
            const n = std.mem.readInt(usize, base[0..@sizeOf(usize)], .little);
            std.testing.allocator.free(base[0..n]);
            return 0;
        }
        fn evCreate(out: *cuda.abi.Event, _: c_uint) callconv(.c) c_int {
            out.* = @ptrFromInt(1);
            return 0;
        }
        fn evRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) c_int {
            return 0;
        }
        fn evQuery(_: cuda.abi.Event) callconv(.c) c_int {
            return 0;
        }
        fn evDestroy(_: cuda.abi.Event) callconv(.c) c_int {
            return 0;
        }
    };

    MockDev.reset();
    defer MockDev.deinitAll();

    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = MockDev.dalloc;
    d.api.cuMemFree_v2 = MockDev.dfree;
    d.api.cuMemcpyHtoD_v2 = MockDev.htod;
    d.api.cuMemcpyHtoDAsync_v2 = MockDev.htodAsync;
    d.api.cuMemcpyDtoDAsync_v2 = MockDev.dtodAsync;
    d.api.cuStreamSynchronize = MockDev.sync;
    d.api.cuCtxSynchronize = MockDev.ctxSync;
    d.api.cuMemHostAlloc = MockDev.hostAlloc;
    d.api.cuMemFreeHost = MockDev.hostFree;
    d.api.cuEventCreate = MockDev.evCreate;
    d.api.cuEventRecord = MockDev.evRecord;
    d.api.cuEventQuery = MockDev.evQuery;
    d.api.cuEventDestroy_v2 = MockDev.evDestroy;

    const FakeTower = struct {
        out_hidden: usize,
        batch_calls: usize = 0,
        encoded_items: usize = 0,
        fn encode(_: *anyopaque, _: []const f32, _: []const vision.Grid, _: u64) anyerror!void {
            return error.Unexpected;
        }
        fn encodeBatchImages(ptr: *anyopaque, imgs: []const lanes.stream.Image, out: u64) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.batch_calls += 1;
            self.encoded_items += imgs.len;
            var off: usize = 0;
            for (imgs) |im| {
                const blen = @as(usize, im.tokens) * self.out_hidden * 2;
                const tag: u8 = im.raw.?.jpeg.bytes[0];
                @memset(@as([*]u8, @ptrFromInt(out + off))[0..blen], tag);
                off += blen;
            }
        }
    };

    const out_h: usize = 32; // 1 token = 64 bytes
    const frame_bytes: usize = 1 * out_h * 2;
    var tower: FakeTower = .{ .out_hidden = out_h };
    const cfg: vision.Config = .{ .hidden = 64, .heads = 1, .depth = 1, .intermediate = 64, .out_hidden = out_h, .image_token = 50, .video_token = 51, .vision_start = 52, .vision_end = 53 };
    const enc: Encoder = .{
        .ctx = &tower,
        .config = cfg,
        .driver = &d,
        .stream = .{ .d = &d, .handle = @ptrFromInt(0xe0) },
        .splice = .{ .d = &d, .handle = null },
        .encode = FakeTower.encode,
        .encode_batch_images = FakeTower.encodeBatchImages,
    };

    // Build 6 distinct JPEG payloads (distinct first byte = 0x10..0x15)
    var payloads: [6][16]u8 = undefined;
    for (0..6) |k| {
        @memset(&payloads[k], @intCast(0x10 + k));
        payloads[k][15] = @intCast(k);
    }

    const makeImg = struct {
        fn f(at: u32, bytes: []const u8) lanes.stream.Image {
            return .{
                .pixels = &.{},
                .gh = 2,
                .gw = 2,
                .at = at,
                .tokens = 1,
                .hash = bytes[0],
                .raw = .{ .jpeg = .{ .bytes = bytes, .width = 32, .height = 32 } },
            };
        }
    }.f;

    // 4-frame prompt layout: [7, 52, 50, 53, 52, 50, 53, 52, 50, 53, 52, 50, 53, 9]
    const ids = [_]u32{ 7, 52, 50, 53, 52, 50, 53, 52, 50, 53, 52, 50, 53, 9 };
    const lims: Limits = .{ .image_tokens = 64, .max_images = 8 };

    // LRU capacity = exactly 4 frames (so 5th distinct frame triggers eviction + slab reuse!)
    var lru = FrameEmbeddingLru.init(a, 4 * frame_bytes);
    defer lru.deinit();
    var pool: MediaPool = .{};
    defer pool.deinit();

    // 1. Cold request [f0, f1, f2, f3] -> 0 hits, 4 misses in 1 batched call.
    const req1 = [_]lanes.stream.Image{
        makeImg(2, &payloads[0]),
        makeImg(5, &payloads[1]),
        makeImg(8, &payloads[2]),
        makeImg(11, &payloads[3]),
    };
    var m1 = try Media.initWithOptions(a, enc, &ids, &req1, lims, 0, &pool, &lru, 4 * frame_bytes, 40960, false);
    try std.testing.expectEqual(@as(usize, 1), tower.batch_calls);
    try std.testing.expectEqual(@as(usize, 4), tower.encoded_items);
    for (0..4) |slot| {
        const slice = @as([*]const u8, @ptrFromInt(m1.features.ptr + slot * frame_bytes))[0..frame_bytes];
        try std.testing.expectEqual(@as(u8, @intCast(0x10 + slot)), slice[0]);
        try std.testing.expectEqual(@as(u8, @intCast(0x10 + slot)), slice[frame_bytes - 1]);
    }
    m1.deinit();
    const allocs_after_m1 = MockDev.total_allocs;

    // 2. Sliding window [f1, f2, f3, f4] -> 3 HITS + 1 MISS (evicts f0 and recycles its DeviceBuffer!).
    //    Also tests MediaPool reuse: 0 new cuMemAlloc for Media {features, src, rope}!
    const req2 = [_]lanes.stream.Image{
        makeImg(2, &payloads[1]),
        makeImg(5, &payloads[2]),
        makeImg(8, &payloads[3]),
        makeImg(11, &payloads[4]),
    };
    var m2 = try Media.initWithOptions(a, enc, &ids, &req2, lims, 0, &pool, &lru, 4 * frame_bytes, 40960, false);
    try std.testing.expectEqual(@as(usize, 2), tower.batch_calls);
    try std.testing.expectEqual(@as(usize, 5), tower.encoded_items); // only f4 encoded!
    try std.testing.expectEqual(allocs_after_m1, MockDev.total_allocs); // ZERO new cuMemAlloc (pool + LRU slab recycle)!
    try std.testing.expectEqual(@as(u64, 1), lru.evictions);
    try std.testing.expectEqual(@as(u64, 1), lru.recycled);
    try std.testing.expectEqual(@as(u64, 1), pool.alloc_hits);
    const expect2 = [_]u8{ 0x11, 0x12, 0x13, 0x14 };
    for (expect2, 0..) |tag, slot| {
        const slice = @as([*]const u8, @ptrFromInt(m2.features.ptr + slot * frame_bytes))[0..frame_bytes];
        try std.testing.expectEqual(tag, slice[0]);
    }
    m2.deinit();

    // 3. Scattered misses [f2(hit), f0(miss), f4(hit), f5(miss)] -> 2 hits, 2 misses batched in 1 call + scattered!
    const req3 = [_]lanes.stream.Image{
        makeImg(2, &payloads[2]),
        makeImg(5, &payloads[0]),
        makeImg(8, &payloads[4]),
        makeImg(11, &payloads[5]),
    };
    var m3 = try Media.initWithOptions(a, enc, &ids, &req3, lims, 0, &pool, &lru, 4 * frame_bytes, 40960, false);
    try std.testing.expectEqual(@as(usize, 3), tower.batch_calls); // single batched scatter call!
    try std.testing.expectEqual(@as(usize, 7), tower.encoded_items); // only f0 & f5 encoded!
    const expect3 = [_]u8{ 0x12, 0x10, 0x14, 0x15 };
    for (expect3, 0..) |tag, slot| {
        const slice = @as([*]const u8, @ptrFromInt(m3.features.ptr + slot * frame_bytes))[0..frame_bytes];
        try std.testing.expectEqual(tag, slice[0]);
        try std.testing.expectEqual(tag, slice[frame_bytes - 1]);
    }
    try std.testing.expect(lru.live_bytes <= lru.cap_bytes);
    m3.deinit();

    // 4. Collision resistance: 1-bit flip in JPEG payload or different grid produces distinct FrameKey!
    var flipped = payloads[2];
    flipped[7] ^= 0x01;
    const k_orig = computeFrameKey(makeImg(2, &payloads[2]), out_h, 1).?;
    const k_flip = computeFrameKey(makeImg(2, &flipped), out_h, 1).?;
    try std.testing.expect(!std.meta.eql(k_orig, k_flip));
    var diff_grid = makeImg(2, &payloads[2]);
    diff_grid.gw = 4;
    const k_grid = computeFrameKey(diff_grid, out_h, 1).?;
    try std.testing.expect(!std.meta.eql(k_orig, k_grid));

    // 5. Clean teardown releases 100% of GPU device allocations (0 leaks!).
    lru.deinit();
    pool.deinit();
    try std.testing.expectEqual(@as(usize, 0), MockDev.live_allocs);
}

test {
    _ = @import("qwen_cuda_nvjpeg.zig");
}
