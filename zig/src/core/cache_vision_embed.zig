//! Content-addressed SHA-256 vision embedding cache with bounded O(1) LRU, pin leases, and fail-closed integrity.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const Digest = [Sha256.digest_length]u8;

/// Domain tag bound ahead of every content-addressed embedding key.
pub const key_domain = "tensorfold.cache_vision_embed.key.v1\x00";

/// Domain tag bound ahead of every stored payload integrity checksum.
pub const payload_domain = "tensorfold.cache_vision_embed.payload.v1\x00";

/// Domain tag bound ahead of canonical pixel-normalization digests.
pub const norm_domain = "tensorfold.cache_vision_embed.pixel_norm.v1\x00";

/// Payload storage alignment for zero-copy typed views and wide vector loads.
pub const payload_alignment: std.mem.Alignment = .@"64";

/// Exact scalar element type of cached vision patch embeddings.
pub const DtypeTag = enum(u8) {
    bf16 = 1,
    f16 = 2,
    f32 = 3,
    f64 = 4,

    pub fn byteSize(self: DtypeTag) usize {
        return switch (self) {
            .bf16, .f16 => 2,
            .f32 => 4,
            .f64 => 8,
        };
    }
};

pub const Error = error{
    InvalidGeometry,
    EmptyPayload,
    PayloadSizeMismatch,
    KeyCollision,
    BitExactMismatch,
    BudgetPinned,
    CorruptEntryPinned,
    OutOfMemory,
};

pub const PutStatus = enum { inserted, already_present, disabled, too_large };

/// Compute the raw SHA-256 digest of an arbitrary byte slice.
pub fn hashBytes(bytes: []const u8) Digest {
    var h = Sha256.init(.{});
    h.update(bytes);
    return h.finalResult();
}

/// Compute a domain-separated, length-prefixed SHA-256 digest.
pub fn hashDomain(comptime domain: []const u8, bytes: []const u8) Digest {
    var h = Sha256.init(.{});
    h.update(domain);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, bytes.len, .little);
    h.update(&len_buf);
    h.update(bytes);
    return h.finalResult();
}

/// Hash canonical RGB normalization and resize parameters by exact IEEE-754 bit representation.
pub fn hashPixelNorm(mean: [3]f32, std_dev: [3]f32, rescale_factor: f32, resize_mode: u32) Digest {
    var buf: [32]u8 = undefined;
    for (0..3) |i| std.mem.writeInt(u32, buf[i * 4 ..][0..4], @as(u32, @bitCast(mean[i])), .little);
    for (0..3) |i| std.mem.writeInt(u32, buf[12 + i * 4 ..][0..4], @as(u32, @bitCast(std_dev[i])), .little);
    std.mem.writeInt(u32, buf[24..28], @as(u32, @bitCast(rescale_factor)), .little);
    std.mem.writeInt(u32, buf[28..32], resize_mode, .little);
    return hashDomain(norm_domain, &buf);
}

/// Compute the integrity SHA-256 checksum binding an embedding payload to its key digest and exact byte length.
pub fn computePayloadDigest(key_digest: Digest, payload: []const u8) Digest {
    var h = Sha256.init(.{});
    h.update(payload_domain);
    h.update(&key_digest);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, payload.len, .little);
    h.update(&len_buf);
    h.update(payload);
    return h.finalResult();
}

/// All nine inputs that uniquely determine bit-exact vision-encoder output bytes.
pub const KeySpec = struct {
    raw_image_sha256: Digest,
    weight_revision_sha256: Digest,
    vision_grid_w: u32,
    vision_grid_h: u32,
    patch_size: u32,
    hidden_dim: u32,
    dtype_tag: DtypeTag,
    pixel_norm_digest: Digest,
    rope_or_pos_digest: Digest,

    pub fn validate(self: KeySpec) Error!void {
        if (self.vision_grid_w == 0 or self.vision_grid_h == 0 or self.patch_size == 0 or self.hidden_dim == 0)
            return error.InvalidGeometry;
        _ = std.math.mul(usize, self.hidden_dim, self.dtype_tag.byteSize()) catch return error.InvalidGeometry;
    }

    pub fn rowBytes(self: KeySpec) Error!usize {
        try self.validate();
        return std.math.mul(usize, self.hidden_dim, self.dtype_tag.byteSize()) catch return error.InvalidGeometry;
    }

    pub fn computeDigest(self: KeySpec) Digest {
        var h = Sha256.init(.{});
        h.update(key_domain);
        h.update(&self.raw_image_sha256);
        h.update(&self.weight_revision_sha256);
        var geom: [17]u8 = undefined;
        std.mem.writeInt(u32, geom[0..4], self.vision_grid_w, .little);
        std.mem.writeInt(u32, geom[4..8], self.vision_grid_h, .little);
        std.mem.writeInt(u32, geom[8..12], self.patch_size, .little);
        std.mem.writeInt(u32, geom[12..16], self.hidden_dim, .little);
        geom[16] = @backingInt(self.dtype_tag);
        h.update(&geom);
        h.update(&self.pixel_norm_digest);
        h.update(&self.rope_or_pos_digest);
        return h.finalResult();
    }

    pub fn eql(a: KeySpec, b: KeySpec) bool {
        return std.mem.eql(u8, &a.raw_image_sha256, &b.raw_image_sha256) and
            std.mem.eql(u8, &a.weight_revision_sha256, &b.weight_revision_sha256) and
            a.vision_grid_w == b.vision_grid_w and a.vision_grid_h == b.vision_grid_h and
            a.patch_size == b.patch_size and a.hidden_dim == b.hidden_dim and a.dtype_tag == b.dtype_tag and
            std.mem.eql(u8, &a.pixel_norm_digest, &b.pixel_norm_digest) and
            std.mem.eql(u8, &a.rope_or_pos_digest, &b.rope_or_pos_digest);
    }
};

/// Verified content-addressed key storing both the SHA-256 digest and full KeySpec for collision defense.
pub const Key = struct {
    spec: KeySpec,
    digest: Digest,

    pub fn init(spec: KeySpec) Error!Key {
        try spec.validate();
        return .{ .spec = spec, .digest = spec.computeDigest() };
    }

    pub fn fromRawImage(
        raw_image_bytes: []const u8,
        weight_revision_sha256: Digest,
        vision_grid_w: u32,
        vision_grid_h: u32,
        patch_size: u32,
        hidden_dim: u32,
        dtype_tag: DtypeTag,
        pixel_norm_digest: Digest,
        rope_or_pos_digest: Digest,
    ) Error!Key {
        return init(.{
            .raw_image_sha256 = hashBytes(raw_image_bytes),
            .weight_revision_sha256 = weight_revision_sha256,
            .vision_grid_w = vision_grid_w,
            .vision_grid_h = vision_grid_h,
            .patch_size = patch_size,
            .hidden_dim = hidden_dim,
            .dtype_tag = dtype_tag,
            .pixel_norm_digest = pixel_norm_digest,
            .rope_or_pos_digest = rope_or_pos_digest,
        });
    }

    pub fn eql(a: Key, b: Key) bool {
        return std.mem.eql(u8, &a.digest, &b.digest) and a.spec.eql(b.spec);
    }
};

/// Active pinned borrow of a verified cached embedding; caller must call Cache.release when prefill completes.
pub const Lease = struct {
    key: Key,
    payload: []align(payload_alignment.toByteUnits()) const u8,
    token_count: u32,
    payload_sha256: Digest,
    encode_ns: u64,
    entry_ptr: *const anyopaque,

    pub fn asBytes(self: Lease) []align(payload_alignment.toByteUnits()) const u8 {
        return self.payload;
    }

    pub fn asSlice(self: Lease, comptime T: type) []const T {
        std.debug.assert(@sizeOf(T) == self.key.spec.dtype_tag.byteSize());
        return std.mem.bytesAsSlice(T, self.payload);
    }
};

/// Deterministic snapshot of cache counters and current byte residency.
pub const Telemetry = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    pinned_entries: usize = 0,
    resident_bytes: usize = 0,
    budget_bytes: usize = 0,
    saved_encode_ns: u64 = 0,
    entry_count: usize = 0,
    pinned_bytes: usize = 0,
    integrity_failures: u64 = 0,
};

const Entry = struct {
    key: Key,
    payload: []align(payload_alignment.toByteUnits()) u8,
    expected_bytes: usize,
    charged_bytes: usize,
    token_count: u32,
    payload_sha256: Digest,
    encode_ns: u64,
    pin_count: u32 = 0,
    corrupt: bool = false,
    in_pinned_list: bool = false,
    prev: ?*Entry = null,
    next: ?*Entry = null,

    fn verifyIntegrity(self: *const Entry) bool {
        if (self.corrupt or self.payload.len != self.expected_bytes) return false;
        const actual = computePayloadDigest(self.key.digest, self.payload);
        return std.mem.eql(u8, &actual, &self.payload_sha256);
    }
};

const List = struct {
    head: ?*Entry = null,
    tail: ?*Entry = null,

    fn pushFront(self: *List, e: *Entry) void {
        std.debug.assert(e.prev == null and e.next == null);
        e.next = self.head;
        if (self.head) |h| h.prev = e else self.tail = e;
        self.head = e;
    }

    fn unlink(self: *List, e: *Entry) void {
        if (e.prev) |p| p.next = e.next else self.head = e.next;
        if (e.next) |n| n.prev = e.prev else self.tail = e.prev;
        e.prev = null;
        e.next = null;
    }

    fn moveToFront(self: *List, e: *Entry) void {
        if (self.head == e) return;
        self.unlink(e);
        self.pushFront(e);
    }
};

/// Metadata bytes charged per cached entry in addition to its payload length.
pub const entry_overhead: usize = @sizeOf(Entry) + @sizeOf(Digest) + @sizeOf(*Entry);

/// Total budget bytes charged for a cached embedding payload of `payload_len` bytes.
pub fn entryCharge(payload_len: usize) usize {
    return payload_len +| entry_overhead;
}

/// Bounded host-RAM content-addressed cache of verified vision-encoder patch embeddings.
pub const Cache = struct {
    allocator: Allocator,
    max_bytes: usize,
    resident_bytes: usize = 0,
    pinned_bytes: usize = 0,
    pinned_entries: usize = 0,
    index: std.AutoHashMapUnmanaged(Digest, *Entry) = .empty,
    lru: List = .{},
    pinned: List = .{},
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    saved_encode_ns: u64 = 0,
    integrity_failures: u64 = 0,
    on_before_free_for_test: if (@import("builtin").is_test) ?*const fn (ctx: *anyopaque, payload: []const u8) void else void = if (@import("builtin").is_test) null else {},
    on_before_free_ctx_for_test: if (@import("builtin").is_test) ?*anyopaque else void = if (@import("builtin").is_test) null else {},

    pub fn init(allocator: Allocator, max_bytes: usize) Cache {
        return .{ .allocator = allocator, .max_bytes = max_bytes };
    }

    pub fn deinit(self: *Cache) void {
        for ([_]?*Entry{ self.lru.head, self.pinned.head }) |start| {
            var it = start;
            while (it) |e| {
                it = e.next;
                self.scrubAndFree(e);
            }
        }
        self.index.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn enabled(self: *const Cache) bool {
        return self.max_bytes > 0;
    }

    pub fn count(self: *const Cache) usize {
        return self.index.count();
    }

    pub fn telemetry(self: *const Cache) Telemetry {
        return .{
            .hits = self.hits,
            .misses = self.misses,
            .evictions = self.evictions,
            .pinned_entries = self.pinned_entries,
            .resident_bytes = self.resident_bytes,
            .budget_bytes = self.max_bytes,
            .saved_encode_ns = self.saved_encode_ns,
            .entry_count = self.index.count(),
            .pinned_bytes = self.pinned_bytes,
            .integrity_failures = self.integrity_failures,
        };
    }

    /// Store bit-exact vision embeddings under `key`, evicting unpinned LRU entries in O(1) each as needed.
    pub fn put(self: *Cache, key: Key, payload: []const u8, encode_ns: u64) Error!PutStatus {
        const row_bytes = try key.spec.rowBytes();
        if (payload.len == 0) return error.EmptyPayload;
        if (payload.len % row_bytes != 0) return error.PayloadSizeMismatch;
        const rows_usize = payload.len / row_bytes;
        if (rows_usize > std.math.maxInt(u32)) return error.InvalidGeometry;
        const token_count: u32 = @intCast(rows_usize);
        if (self.max_bytes == 0) return .disabled;
        if (self.index.get(key.digest)) |existing| {
            if (!existing.key.eql(key)) return error.KeyCollision;
            if (!existing.verifyIntegrity()) {
                self.integrity_failures += 1;
                if (existing.pin_count > 0) {
                    existing.corrupt = true;
                    return error.CorruptEntryPinned;
                }
                self.evictUnpinned(existing);
            } else {
                if (!std.mem.eql(u8, existing.payload, payload)) return error.BitExactMismatch;
                if (!existing.in_pinned_list) self.lru.moveToFront(existing);
                if (existing.encode_ns == 0 and encode_ns > 0) existing.encode_ns = encode_ns;
                return .already_present;
            }
        }
        const need = entryCharge(payload.len);
        if (need > self.max_bytes) return .too_large;
        if (self.pinned_bytes > self.max_bytes - need) return error.BudgetPinned;
        const payload_sha256 = computePayloadDigest(key.digest, payload);
        const copy = try self.allocator.alignedAlloc(u8, payload_alignment, payload.len);
        errdefer self.allocator.free(copy);
        const entry = try self.allocator.create(Entry);
        errdefer self.allocator.destroy(entry);
        try self.index.ensureUnusedCapacity(self.allocator, 1);
        @memcpy(copy, payload);
        entry.* = .{
            .key = key,
            .payload = copy,
            .expected_bytes = payload.len,
            .charged_bytes = need,
            .token_count = token_count,
            .payload_sha256 = payload_sha256,
            .encode_ns = encode_ns,
        };
        while (self.resident_bytes > self.max_bytes - need) {
            self.evictUnpinned(self.lru.tail orelse unreachable);
        }
        self.index.putAssumeCapacityNoClobber(key.digest, entry);
        self.lru.pushFront(entry);
        self.resident_bytes += need;
        return .inserted;
    }

    /// Borrow a pinned, checksum-verified embedding lease for `key`, or return null on miss or corruption.
    pub fn acquire(self: *Cache, key: Key) ?Lease {
        if (self.max_bytes == 0) return null;
        const e = self.index.get(key.digest) orelse {
            self.misses += 1;
            return null;
        };
        if (!e.key.eql(key)) {
            self.misses += 1;
            return null;
        }
        if (!e.verifyIntegrity()) {
            self.misses += 1;
            self.integrity_failures += 1;
            if (e.pin_count == 0) self.evictUnpinned(e) else e.corrupt = true;
            return null;
        }
        if (e.pin_count == std.math.maxInt(u32)) {
            self.misses += 1;
            return null;
        }
        if (e.pin_count == 0) {
            std.debug.assert(!e.in_pinned_list);
            self.lru.unlink(e);
            self.pinned.pushFront(e);
            e.in_pinned_list = true;
            self.pinned_entries += 1;
            self.pinned_bytes += e.charged_bytes;
        }
        e.pin_count += 1;
        self.hits += 1;
        self.saved_encode_ns +|= e.encode_ns;
        return .{
            .key = e.key,
            .payload = e.payload,
            .token_count = e.token_count,
            .payload_sha256 = e.payload_sha256,
            .encode_ns = e.encode_ns,
            .entry_ptr = e,
        };
    }

    /// Release an active lease; when its last pin drops, return it to MRU or scrub if marked corrupt.
    pub fn release(self: *Cache, lease: Lease) void {
        const e = self.index.get(lease.key.digest) orelse unreachable;
        std.debug.assert(@as(*const anyopaque, e) == lease.entry_ptr and e.pin_count > 0 and e.in_pinned_list);
        e.pin_count -= 1;
        if (e.pin_count == 0) {
            self.pinned.unlink(e);
            e.in_pinned_list = false;
            self.pinned_entries -= 1;
            self.pinned_bytes -= e.charged_bytes;
            if (e.corrupt) {
                std.debug.assert(self.index.remove(e.key.digest));
                self.resident_bytes -= e.charged_bytes;
                self.evictions += 1;
                self.scrubAndFree(e);
            } else {
                self.lru.pushFront(e);
            }
        }
    }

    /// Drop an unpinned entry by key with zero-on-evict; returns false if missing, disabled, or pinned.
    pub fn remove(self: *Cache, key: Key) bool {
        if (self.max_bytes == 0) return false;
        const e = self.index.get(key.digest) orelse return false;
        if (!e.key.eql(key) or e.pin_count > 0) return false;
        self.evictUnpinned(e);
        return true;
    }

    /// Evict and zero all unpinned entries while leaving actively leased entries intact.
    pub fn clear(self: *Cache) void {
        while (self.lru.tail) |e| self.evictUnpinned(e);
    }

    /// Copy unpinned LRU key digests from most-recently-used to least-recently-used into `out`.
    pub fn lruOrder(self: *const Cache, out: []Digest) []Digest {
        var n: usize = 0;
        var it = self.lru.head;
        while (it) |e| : (it = e.next) {
            if (n == out.len) break;
            out[n] = e.key.digest;
            n += 1;
        }
        return out[0..n];
    }

    /// Test-only hook to flip one stored payload bit and verify fail-closed integrity detection.
    pub fn corruptPayloadByteForTest(self: *Cache, key: Key, byte_index: usize) bool {
        if (!@import("builtin").is_test) @compileError("corruptPayloadByteForTest is test-only");
        const e = self.index.get(key.digest) orelse return false;
        if (!e.key.eql(key) or byte_index >= e.payload.len) return false;
        e.payload[byte_index] ^= 0x01;
        return true;
    }

    /// Test-only hook to flip one stored checksum bit and verify fail-closed integrity detection.
    pub fn corruptChecksumByteForTest(self: *Cache, key: Key, byte_index: usize) bool {
        if (!@import("builtin").is_test) @compileError("corruptChecksumByteForTest is test-only");
        const e = self.index.get(key.digest) orelse return false;
        if (!e.key.eql(key) or byte_index >= e.payload_sha256.len) return false;
        e.payload_sha256[byte_index] ^= 0x80;
        return true;
    }

    /// Test-only hook to simulate a torn length header and verify fail-closed integrity detection.
    pub fn corruptExpectedLengthForTest(self: *Cache, key: Key, new_expected: usize) bool {
        if (!@import("builtin").is_test) @compileError("corruptExpectedLengthForTest is test-only");
        const e = self.index.get(key.digest) orelse return false;
        if (!e.key.eql(key)) return false;
        e.expected_bytes = new_expected;
        return true;
    }

    /// Test-only hook to inspect freed payload bytes immediately after secureZero and before allocator.free.
    pub fn setBeforeFreeObserverForTest(self: *Cache, ctx: ?*anyopaque, cb: ?*const fn (ctx: *anyopaque, payload: []const u8) void) void {
        if (!@import("builtin").is_test) @compileError("setBeforeFreeObserverForTest is test-only");
        self.on_before_free_ctx_for_test = ctx;
        self.on_before_free_for_test = cb;
    }

    fn evictUnpinned(self: *Cache, e: *Entry) void {
        std.debug.assert(e.pin_count == 0 and !e.in_pinned_list);
        self.lru.unlink(e);
        std.debug.assert(self.index.remove(e.key.digest));
        self.resident_bytes -= e.charged_bytes;
        self.evictions += 1;
        self.scrubAndFree(e);
    }

    fn scrubAndFree(self: *Cache, e: *Entry) void {
        std.crypto.secureZero(u8, e.payload);
        if (@import("builtin").is_test) {
            if (self.on_before_free_for_test) |cb| cb(self.on_before_free_ctx_for_test.?, e.payload);
        }
        self.allocator.free(e.payload);
        std.crypto.secureZero(u8, std.mem.asBytes(&e.payload_sha256));
        std.crypto.secureZero(u8, std.mem.asBytes(&e.key));
        self.allocator.destroy(e);
    }
};
