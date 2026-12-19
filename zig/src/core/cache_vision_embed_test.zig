//! Tests for the content-addressed SHA-256 vision embedding cache.
const std = @import("std");
const ve = @import("cache_vision_embed.zig");
const t = std.testing;
const Sha256 = std.crypto.hash.sha2.Sha256;

fn fillDigest(seed: u8) ve.Digest {
    return @splat(seed);
}

fn baseSpec(image: []const u8) ve.KeySpec {
    return .{
        .raw_image_sha256 = ve.hashBytes(image),
        .weight_revision_sha256 = fillDigest(0x11),
        .vision_grid_w = 16,
        .vision_grid_h = 12,
        .patch_size = 14,
        .hidden_dim = 4,
        .dtype_tag = .f32,
        .pixel_norm_digest = ve.hashPixelNorm(.{ 0.485, 0.456, 0.406 }, .{ 0.229, 0.224, 0.225 }, 1.0 / 255.0, 2),
        .rope_or_pos_digest = fillDigest(0x33),
    };
}

fn makeKey(image: []const u8) ve.Key {
    return ve.Key.init(baseSpec(image)) catch unreachable;
}

fn makePayload(seed: u8) [64]u8 {
    var out: [64]u8 = undefined;
    for (&out, 0..) |*b, i| b.* = (seed +% @as(u8, @intCast(i)) *% 29) | 0x01;
    return out;
}

const ZeroObserver = struct {
    payload_frees: usize = 0,
    nonzero_bytes: usize = 0,

    fn observe(ctx: *anyopaque, payload: []const u8) void {
        const self: *ZeroObserver = @ptrCast(@alignCast(ctx));
        self.payload_frees += 1;
        for (payload) |b| self.nonzero_bytes += @intFromBool(b != 0);
    }
};

test "media prefix: vision embed cache key binds all 9 content-addressed fields without collisions" {
    const img = "screenshot-frame-bytes-\x00\xff";
    const spec = baseSpec(img);
    const key = try ve.Key.init(spec);
    var h = Sha256.init(.{});
    h.update(ve.key_domain);
    h.update(&spec.raw_image_sha256);
    h.update(&spec.weight_revision_sha256);
    var geom: [17]u8 = undefined;
    std.mem.writeInt(u32, geom[0..4], spec.vision_grid_w, .little);
    std.mem.writeInt(u32, geom[4..8], spec.vision_grid_h, .little);
    std.mem.writeInt(u32, geom[8..12], spec.patch_size, .little);
    std.mem.writeInt(u32, geom[12..16], spec.hidden_dim, .little);
    geom[16] = @backingInt(spec.dtype_tag);
    h.update(&geom);
    h.update(&spec.pixel_norm_digest);
    h.update(&spec.rope_or_pos_digest);
    try t.expectEqualSlices(u8, &h.finalResult(), &key.digest);
    const raw_k = try ve.Key.fromRawImage(img, spec.weight_revision_sha256, spec.vision_grid_w, spec.vision_grid_h, spec.patch_size, spec.hidden_dim, spec.dtype_tag, spec.pixel_norm_digest, spec.rope_or_pos_digest);
    try t.expect(key.eql(raw_k));

    var seen: std.ArrayList(ve.Digest) = .empty;
    defer seen.deinit(t.allocator);
    try seen.append(t.allocator, key.digest);
    var variants: [12]ve.KeySpec = @splat(spec);
    variants[0].raw_image_sha256 = ve.hashBytes("screenshot-frame-bytes-\x00\xfe");
    variants[1].raw_image_sha256 = ve.hashBytes("");
    variants[2].weight_revision_sha256[31] ^= 0x01;
    variants[3].vision_grid_w += 1;
    variants[4].vision_grid_h += 1;
    variants[5].vision_grid_w = spec.vision_grid_h;
    variants[5].vision_grid_h = spec.vision_grid_w;
    variants[6].patch_size = 16;
    variants[7].hidden_dim = 8;
    variants[8].dtype_tag = .bf16;
    variants[9].dtype_tag = .f16;
    variants[10].pixel_norm_digest = ve.hashPixelNorm(.{ 0.5, 0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, 1.0 / 255.0, 2);
    variants[11].rope_or_pos_digest[0] ^= 0x80;
    for (variants) |v| try seen.append(t.allocator, (try ve.Key.init(v)).digest);
    var s_f64 = spec;
    s_f64.dtype_tag = .f64;
    try seen.append(t.allocator, (try ve.Key.init(s_f64)).digest);
    var s_mode = spec;
    s_mode.pixel_norm_digest = ve.hashPixelNorm(.{ 0.485, 0.456, 0.406 }, .{ 0.229, 0.224, 0.225 }, 1.0 / 255.0, 3);
    try seen.append(t.allocator, (try ve.Key.init(s_mode)).digest);
    for (seen.items, 0..) |a, i| for (seen.items[i + 1 ..]) |b| try t.expect(!std.mem.eql(u8, &a, &b));
}

test "media prefix: vision embed cache byte-exact roundtrip preserves IEEE bit patterns and alignment" {
    var cache = ve.Cache.init(t.allocator, 1 << 20);
    defer cache.deinit();
    const bits = [_]u32{ 0x7fc00001, 0xffbfffff, 0x80000000, 0x00000000, 0x00000001, 0x807fffff, 0x7f800000, 0xff800000, 0x3f800000, 0xbf800001, 0x7f7fffff, 0x00800000, 0x7fa00000, 0xdeadbeef, 0x01234567, 0x89abcdef };
    var mutable_rows: [16]u32 = bits;
    const key = makeKey("exact-png");
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(key, std.mem.sliceAsBytes(&mutable_rows), 4_200_000));
    mutable_rows[0] = 0;

    const lease1 = cache.acquire(key) orelse return error.TestUnexpectedResult;
    try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(&bits), lease1.asBytes()));
    try t.expectEqual(@as(usize, 0), @intFromPtr(lease1.payload.ptr) % 64);
    try t.expectEqual(@as(u32, 4), lease1.token_count);
    try t.expectEqual(@as(u64, 4_200_000), lease1.encode_ns);
    for (lease1.asSlice(f32), bits) |f, b| try t.expectEqual(b, @as(u32, @bitCast(f)));

    const lease2 = cache.acquire(key) orelse return error.TestUnexpectedResult;
    try t.expectEqual(lease1.payload.ptr, lease2.payload.ptr);
    cache.release(lease1);
    cache.release(lease2);

    const stats = cache.telemetry();
    try t.expectEqual(@as(u64, 2), stats.hits);
    try t.expectEqual(@as(u64, 0), stats.misses);
    try t.expectEqual(@as(u64, 8_400_000), stats.saved_encode_ns);
    try t.expectEqual(@as(usize, 0), stats.pinned_entries);
    try t.expectEqual(ve.entryCharge(64), stats.resident_bytes);
}

test "media prefix: vision embed cache isolates cross-model, cross-resolution, cross-dtype, and cross-norm lookups" {
    var cache = ve.Cache.init(t.allocator, 1 << 20);
    defer cache.deinit();
    const spec = baseSpec("shared-screenshot");
    const k_base = try ve.Key.init(spec);
    const p_base = makePayload(1);
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(k_base, &p_base, 1_000));

    var s_model = spec;
    s_model.weight_revision_sha256 = fillDigest(0x99);
    var s_res = spec;
    s_res.vision_grid_w = 32;
    var s_patch = spec;
    s_patch.patch_size = 16;
    var s_dtype = spec;
    s_dtype.dtype_tag = .bf16;
    var s_norm = spec;
    s_norm.pixel_norm_digest = fillDigest(0x77);
    var s_rope = spec;
    s_rope.rope_or_pos_digest = fillDigest(0x88);
    const k_model = try ve.Key.init(s_model);
    const k_dtype = try ve.Key.init(s_dtype);
    for ([_]ve.Key{ k_model, try ve.Key.init(s_res), try ve.Key.init(s_patch), k_dtype, try ve.Key.init(s_norm), try ve.Key.init(s_rope) }) |other| {
        try t.expectEqual(@as(?ve.Lease, null), cache.acquire(other));
    }
    try t.expectEqual(@as(u64, 6), cache.telemetry().misses);

    const p_model = makePayload(2);
    const p_dtype = makePayload(3);
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(k_model, &p_model, 2_000));
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(k_dtype, &p_dtype, 3_000));
    const l_base = cache.acquire(k_base) orelse return error.TestUnexpectedResult;
    defer cache.release(l_base);
    const l_model = cache.acquire(k_model) orelse return error.TestUnexpectedResult;
    defer cache.release(l_model);
    const l_dtype = cache.acquire(k_dtype) orelse return error.TestUnexpectedResult;
    defer cache.release(l_dtype);
    try t.expect(std.mem.eql(u8, &p_base, l_base.payload));
    try t.expect(std.mem.eql(u8, &p_model, l_model.payload));
    try t.expect(std.mem.eql(u8, &p_dtype, l_dtype.payload));
    try t.expectEqual(@as(u32, 8), l_dtype.token_count);
}

test "media prefix: vision embed cache deterministic LRU eviction order and refresh on acquire-release" {
    const budget = 3 * ve.entryCharge(64);
    var cache = ve.Cache.init(t.allocator, budget);
    defer cache.deinit();
    const p = makePayload(7);
    const ka = makeKey("a");
    const kb = makeKey("b");
    const kc = makeKey("c");
    const kd = makeKey("d");
    const ke = makeKey("e");
    for ([_]ve.Key{ ka, kb, kc }) |k| try t.expectEqual(ve.PutStatus.inserted, try cache.put(k, &p, 100));

    const la = cache.acquire(ka) orelse return error.TestUnexpectedResult;
    cache.release(la);
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(kd, &p, 100));
    try t.expectEqual(@as(?ve.Lease, null), cache.acquire(kb));

    var order_buf: [8]ve.Digest = undefined;
    try t.expectEqualSlices(ve.Digest, &[_]ve.Digest{ kd.digest, ka.digest, kc.digest }, cache.lruOrder(&order_buf));

    var wide: [128]u8 = @splat(0x5a);
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(ke, &wide, 200));
    try t.expectEqual(@as(usize, 2), cache.count());
    try t.expectEqual(@as(?ve.Lease, null), cache.acquire(kc));
    try t.expectEqual(@as(?ve.Lease, null), cache.acquire(ka));
    try t.expect(cache.telemetry().resident_bytes <= budget);
    try t.expectEqual(@as(u64, 3), cache.telemetry().evictions);

    var huge: [4096]u8 = @splat(0x22);
    try t.expectEqual(ve.PutStatus.too_large, try cache.put(makeKey("huge"), &huge, 500));
    try t.expectEqual(@as(usize, 2), cache.count());
}

test "media prefix: vision embed cache active lease pin protection skips pinned and returns BudgetPinned" {
    var cache = ve.Cache.init(t.allocator, 2 * ve.entryCharge(64));
    defer cache.deinit();
    const pa = makePayload(11);
    const pb = makePayload(12);
    const pc = makePayload(13);
    const pd = makePayload(14);
    const ka = makeKey("a");
    const kb = makeKey("b");
    const kc = makeKey("c");
    const kd = makeKey("d");

    _ = try cache.put(ka, &pa, 50);
    _ = try cache.put(kb, &pb, 50);
    const la1 = cache.acquire(ka) orelse return error.TestUnexpectedResult;
    const la2 = cache.acquire(ka) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(usize, 1), cache.telemetry().pinned_entries);
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(kc, &pc, 50));
    try t.expectEqual(@as(?ve.Lease, null), cache.acquire(kb));
    try t.expect(std.mem.eql(u8, &pa, la1.payload));

    const lc = cache.acquire(kc) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(usize, 2), cache.telemetry().pinned_entries);
    try t.expectError(error.BudgetPinned, cache.put(kd, &pd, 50));
    try t.expectEqual(@as(usize, 2), cache.count());
    try t.expect(!cache.remove(ka));
    cache.clear();
    try t.expectEqual(@as(usize, 2), cache.count());

    cache.release(la1);
    try t.expectEqual(@as(usize, 2), cache.telemetry().pinned_entries);
    try t.expectError(error.BudgetPinned, cache.put(kd, &pd, 50));
    cache.release(la2);
    try t.expectEqual(@as(usize, 1), cache.telemetry().pinned_entries);
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(kd, &pd, 50));
    try t.expectEqual(@as(?ve.Lease, null), cache.acquire(ka));
    try t.expect(std.mem.eql(u8, &pc, lc.payload));

    cache.release(lc);
    try t.expect(cache.remove(kc));
    cache.clear();
    const end = cache.telemetry();
    try t.expect(end.entry_count == 0 and end.resident_bytes == 0 and end.pinned_entries == 0);
}

test "media prefix: vision embed cache zero-on-evict scrubs freed payload memory" {
    var zero_check: ZeroObserver = .{};
    var cache = ve.Cache.init(t.allocator, 2 * ve.entryCharge(64));
    cache.setBeforeFreeObserverForTest(&zero_check, ZeroObserver.observe);
    const pa = makePayload(21);
    const pb = makePayload(22);
    const pc = makePayload(23);
    const pd = makePayload(24);
    _ = try cache.put(makeKey("z-a"), &pa, 10);
    _ = try cache.put(makeKey("z-b"), &pb, 10);
    _ = try cache.put(makeKey("z-c"), &pc, 10);
    try t.expectEqual(@as(usize, 1), zero_check.payload_frees);
    try t.expect(cache.remove(makeKey("z-b")));
    try t.expectEqual(@as(usize, 2), zero_check.payload_frees);
    _ = try cache.put(makeKey("z-d"), &pd, 10);
    const pinned = cache.acquire(makeKey("z-d")) orelse return error.TestUnexpectedResult;
    cache.clear();
    try t.expectEqual(@as(usize, 3), zero_check.payload_frees);
    cache.release(pinned);
    cache.deinit();
    try t.expectEqual(@as(usize, 4), zero_check.payload_frees);
    try t.expectEqual(@as(usize, 0), zero_check.nonzero_bytes);
}

test "media prefix: vision embed cache fail-closed integrity miss on corrupted payload, checksum, or torn length" {
    var zero_check: ZeroObserver = .{};
    var cache = ve.Cache.init(t.allocator, 1 << 16);
    defer cache.deinit();
    cache.setBeforeFreeObserverForTest(&zero_check, ZeroObserver.observe);
    const pa = makePayload(31);
    const pb = makePayload(32);
    const pc = makePayload(33);
    const pd = makePayload(34);
    const ka = makeKey("corrupt-payload");
    const kb = makeKey("corrupt-digest");
    const kc = makeKey("corrupt-length");
    const kd = makeKey("corrupt-reput");
    _ = try cache.put(ka, &pa, 900);
    _ = try cache.put(kb, &pb, 900);
    _ = try cache.put(kc, &pc, 900);
    _ = try cache.put(kd, &pd, 900);

    try t.expect(cache.corruptPayloadByteForTest(ka, 17));
    try t.expectEqual(@as(?ve.Lease, null), cache.acquire(ka));
    try t.expectEqual(@as(u64, 1), cache.telemetry().integrity_failures);
    try t.expectEqual(@as(u64, 1), cache.telemetry().evictions);
    try t.expectEqual(@as(u64, 0), cache.telemetry().saved_encode_ns);
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(ka, &pa, 900));
    const recovered = cache.acquire(ka) orelse return error.TestUnexpectedResult;
    try t.expect(std.mem.eql(u8, &pa, recovered.payload));
    cache.release(recovered);

    try t.expect(cache.corruptChecksumByteForTest(kb, 0));
    try t.expectEqual(@as(?ve.Lease, null), cache.acquire(kb));
    try t.expect(cache.corruptExpectedLengthForTest(kc, 48));
    try t.expectEqual(@as(?ve.Lease, null), cache.acquire(kc));
    try t.expect(cache.corruptPayloadByteForTest(kd, 0));
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(kd, &pd, 900));
    const fresh_d = cache.acquire(kd) orelse return error.TestUnexpectedResult;
    try t.expect(std.mem.eql(u8, &pd, fresh_d.payload));
    cache.release(fresh_d);
    try t.expectEqual(@as(u64, 4), cache.telemetry().integrity_failures);
    try t.expectEqual(@as(usize, 0), zero_check.nonzero_bytes);
}

test "media prefix: vision embed cache pinned corruption defers quarantine until final lease release" {
    var zero_check: ZeroObserver = .{};
    var cache = ve.Cache.init(t.allocator, 1 << 16);
    defer cache.deinit();
    cache.setBeforeFreeObserverForTest(&zero_check, ZeroObserver.observe);
    const pa = makePayload(41);
    const ka = makeKey("pinned-corrupt");
    _ = try cache.put(ka, &pa, 777);

    const active = cache.acquire(ka) orelse return error.TestUnexpectedResult;
    try t.expect(cache.corruptPayloadByteForTest(ka, 3));
    try t.expectEqual(@as(?ve.Lease, null), cache.acquire(ka));
    try t.expectEqual(@as(usize, 1), cache.telemetry().pinned_entries);
    try t.expectEqual(@as(u64, 0), cache.telemetry().evictions);
    try t.expectError(error.CorruptEntryPinned, cache.put(ka, &pa, 777));

    cache.release(active);
    const after = cache.telemetry();
    try t.expect(after.pinned_entries == 0 and after.entry_count == 0 and after.resident_bytes == 0);
    try t.expectEqual(@as(u64, 1), after.evictions);
    try t.expectEqual(@as(usize, 1), zero_check.payload_frees);
    try t.expectEqual(@as(usize, 0), zero_check.nonzero_bytes);
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(ka, &pa, 777));
    const clean = cache.acquire(ka) orelse return error.TestUnexpectedResult;
    try t.expect(std.mem.eql(u8, &pa, clean.payload));
    cache.release(clean);
}

test "media prefix: vision embed cache zero-budget disabled mode has 0 B allocation overhead" {
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var cache = ve.Cache.init(failing.allocator(), 0);
    defer cache.deinit();
    try t.expect(!cache.enabled());
    const p = makePayload(51);
    const k = makeKey("disabled");
    try t.expectEqual(ve.PutStatus.disabled, try cache.put(k, &p, 500));
    try t.expectEqual(@as(?ve.Lease, null), cache.acquire(k));
    try t.expect(!cache.remove(k));
    cache.clear();
    const s = cache.telemetry();
    try t.expect(s.budget_bytes == 0 and s.resident_bytes == 0 and s.entry_count == 0 and s.hits == 0 and s.misses == 0);
    try t.expectEqual(@as(usize, 0), failing.allocations);
}

test "media prefix: vision embed cache rejects invalid geometry, size mismatch, bit-exact conflict, and forged digest" {
    var bad = baseSpec("geom");
    bad.vision_grid_w = 0;
    try t.expectError(error.InvalidGeometry, ve.Key.init(bad));
    bad = baseSpec("geom");
    bad.vision_grid_h = 0;
    try t.expectError(error.InvalidGeometry, ve.Key.init(bad));
    bad = baseSpec("geom");
    bad.patch_size = 0;
    try t.expectError(error.InvalidGeometry, ve.Key.init(bad));
    bad = baseSpec("geom");
    bad.hidden_dim = 0;
    try t.expectError(error.InvalidGeometry, ve.Key.init(bad));

    var cache = ve.Cache.init(t.allocator, 1 << 16);
    defer cache.deinit();
    const kx = makeKey("x");
    const ky = makeKey("y");
    const px = makePayload(61);
    try t.expectError(error.EmptyPayload, cache.put(kx, &.{}, 10));
    try t.expectError(error.PayloadSizeMismatch, cache.put(kx, px[0..60], 10));
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(kx, &px, 0));
    try t.expectEqual(ve.PutStatus.inserted, try cache.put(ky, &px, 10));
    try t.expectEqual(ve.PutStatus.already_present, try cache.put(kx, &px, 555));
    var order_buf: [2]ve.Digest = undefined;
    try t.expectEqualSlices(u8, &kx.digest, &cache.lruOrder(&order_buf)[0]);
    var mutated = px;
    mutated[63] ^= 0x01;
    try t.expectError(error.BitExactMismatch, cache.put(kx, &mutated, 10));
    var forged = ky;
    forged.digest = kx.digest;
    try t.expectError(error.KeyCollision, cache.put(forged, &px, 10));
    try t.expectEqual(@as(?ve.Lease, null), cache.acquire(forged));
    const hit = cache.acquire(kx) orelse return error.TestUnexpectedResult;
    try t.expect(std.mem.eql(u8, &px, hit.payload));
    try t.expectEqual(@as(u64, 555), hit.encode_ns);
    cache.release(hit);
}

fn fillAndEvictOom(a: std.mem.Allocator) !void {
    var cache = ve.Cache.init(a, 2 * ve.entryCharge(64));
    defer cache.deinit();
    const p = makePayload(71);
    for ([_][]const u8{ "a", "b", "c", "d" }) |name| _ = try cache.put(makeKey(name), &p, 10);
    try t.expectEqual(@as(usize, 2), cache.count());
}

test "media prefix: vision embed cache allocation failures preserve resident entries without leaks" {
    try t.checkAllAllocationFailures(t.allocator, fillAndEvictOom, .{});
    const pa = makePayload(72);
    const pb = makePayload(73);
    const pc = makePayload(74);
    var fail_offset: usize = 0;
    while (true) : (fail_offset += 1) {
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = std.math.maxInt(usize) });
        var cache = ve.Cache.init(failing.allocator(), 2 * ve.entryCharge(64));
        defer cache.deinit();
        _ = try cache.put(makeKey("a"), &pa, 10);
        _ = try cache.put(makeKey("b"), &pb, 10);
        failing.fail_index = failing.alloc_index + fail_offset;
        const result = cache.put(makeKey("c"), &pc, 10);
        if (result) |status| {
            try t.expectEqual(ve.PutStatus.inserted, status);
            try t.expectEqual(@as(?ve.Lease, null), cache.acquire(makeKey("a")));
            break;
        } else |err| try t.expectEqual(error.OutOfMemory, err);
        try t.expectEqual(@as(usize, 2), cache.count());
        try t.expectEqual(2 * ve.entryCharge(64), cache.telemetry().resident_bytes);
        const la = cache.acquire(makeKey("a")) orelse return error.TestUnexpectedResult;
        try t.expect(std.mem.eql(u8, &pa, la.payload));
        cache.release(la);
        const lb = cache.acquire(makeKey("b")) orelse return error.TestUnexpectedResult;
        try t.expect(std.mem.eql(u8, &pb, lb.payload));
        cache.release(lb);
    }
    try t.expect(fail_offset >= 2);
}

const RefModel = struct {
    const Slot = struct { id: u8, len: usize, encode_ns: u64, pins: u32 };
    lru: std.ArrayList(Slot) = .empty,
    pinned: std.ArrayList(Slot) = .empty,
    budget: usize,
    resident: usize = 0,
    pinned_bytes: usize = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    saved_encode_ns: u64 = 0,

    fn find(list: []const Slot, id: u8) ?usize {
        for (list, 0..) |s, i| if (s.id == id) return i;
        return null;
    }

    fn put(self: *RefModel, a: std.mem.Allocator, id: u8, len: usize, encode_ns: u64) ve.Error!ve.PutStatus {
        if (find(self.lru.items, id)) |i| {
            var s = self.lru.orderedRemove(i);
            if (s.encode_ns == 0 and encode_ns > 0) s.encode_ns = encode_ns;
            self.lru.appendAssumeCapacity(s);
            return .already_present;
        }
        if (find(self.pinned.items, id)) |i| {
            if (self.pinned.items[i].encode_ns == 0 and encode_ns > 0) self.pinned.items[i].encode_ns = encode_ns;
            return .already_present;
        }
        const need = ve.entryCharge(len);
        if (need > self.budget) return .too_large;
        if (self.pinned_bytes > self.budget - need) return error.BudgetPinned;
        while (self.resident > self.budget - need) {
            self.resident -= ve.entryCharge(self.lru.orderedRemove(0).len);
            self.evictions += 1;
        }
        try self.lru.append(a, .{ .id = id, .len = len, .encode_ns = encode_ns, .pins = 0 });
        self.resident += need;
        return .inserted;
    }
};

test "media prefix: vision embed cache telemetry counters and seeded reference LRU equivalence" {
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x5eed_c0de_2026);
    const rng = prng.random();
    const budget = 5 * ve.entryCharge(256);
    var cache = ve.Cache.init(a, budget);
    defer cache.deinit();
    var model: RefModel = .{ .budget = budget };
    defer model.lru.deinit(a);
    defer model.pinned.deinit(a);
    try model.lru.ensureTotalCapacity(a, 64);
    try model.pinned.ensureTotalCapacity(a, 64);
    var leases: std.ArrayList(struct { id: u8, lease: ve.Lease }) = .empty;
    defer leases.deinit(a);
    var data: [1024]u8 = undefined;
    rng.bytes(&data);

    for (0..3000) |_| {
        const id = rng.uintLessThan(u8, 20);
        const img = [_]u8{id};
        const key = makeKey(&img);
        const len = 64 * (1 + @as(usize, id % 10));
        const encode_ns: u64 = 1_000 + @as(u64, id) * 100;
        switch (rng.uintLessThan(u8, 10)) {
            0...3 => try t.expectEqual(model.put(a, id, len, encode_ns), cache.put(key, data[id..][0..len], encode_ns)),
            4...6 => {
                const got = cache.acquire(key);
                if (RefModel.find(model.lru.items, id)) |i| {
                    var slot = model.lru.orderedRemove(i);
                    slot.pins = 1;
                    model.pinned.appendAssumeCapacity(slot);
                    model.pinned_bytes += ve.entryCharge(slot.len);
                    model.hits += 1;
                    model.saved_encode_ns +|= slot.encode_ns;
                    const lease = got orelse return error.TestUnexpectedResult;
                    try t.expect(std.mem.eql(u8, data[id..][0..len], lease.payload));
                    try leases.append(a, .{ .id = id, .lease = lease });
                } else if (RefModel.find(model.pinned.items, id)) |i| {
                    model.pinned.items[i].pins += 1;
                    model.hits += 1;
                    model.saved_encode_ns +|= model.pinned.items[i].encode_ns;
                    const lease = got orelse return error.TestUnexpectedResult;
                    try t.expect(std.mem.eql(u8, data[id..][0..len], lease.payload));
                    try leases.append(a, .{ .id = id, .lease = lease });
                } else {
                    model.misses += 1;
                    try t.expectEqual(@as(?ve.Lease, null), got);
                }
            },
            7...8 => if (leases.items.len > 0) {
                const held = leases.swapRemove(rng.uintLessThan(usize, leases.items.len));
                cache.release(held.lease);
                const i = RefModel.find(model.pinned.items, held.id).?;
                model.pinned.items[i].pins -= 1;
                if (model.pinned.items[i].pins == 0) {
                    const slot = model.pinned.orderedRemove(i);
                    model.pinned_bytes -= ve.entryCharge(slot.len);
                    model.lru.appendAssumeCapacity(slot);
                }
            },
            else => {
                const dropped = if (RefModel.find(model.lru.items, id)) |i| blk: {
                    model.resident -= ve.entryCharge(model.lru.orderedRemove(i).len);
                    model.evictions += 1;
                    break :blk true;
                } else false;
                try t.expectEqual(dropped, cache.remove(key));
            },
        }
        const s = cache.telemetry();
        try t.expect(s.resident_bytes == model.resident and s.pinned_bytes == model.pinned_bytes and s.resident_bytes <= budget);
        try t.expect(s.pinned_entries == model.pinned.items.len and s.entry_count == model.lru.items.len + model.pinned.items.len);
        try t.expect(s.hits == model.hits and s.misses == model.misses and s.evictions == model.evictions and s.saved_encode_ns == model.saved_encode_ns);
        var buf: [64]ve.Digest = undefined;
        const order = cache.lruOrder(&buf);
        try t.expectEqual(model.lru.items.len, order.len);
        for (order, 0..) |d, k| {
            const want_img = [_]u8{model.lru.items[model.lru.items.len - 1 - k].id};
            try t.expectEqualSlices(u8, &makeKey(&want_img).digest, &d);
        }
    }
    for (leases.items) |held| cache.release(held.lease);
}
