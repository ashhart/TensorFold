//! Slice 1 NVMe KV Brain tests: 72K edit diff, UTF-8 safety, seals, restart, corruption, LRU/pins and OOM.
const std = @import("std");
const kb = @import("kv_brain.zig");
const t = std.testing;

const a = t.allocator;
const io = t.io;

fn digestFill(seed: u8) kb.Digest {
    var out: kb.Digest = undefined;
    for (&out, 0..) |*b, i| b.* = seed +% @as(u8, @intCast(i)) *% 19;
    return out;
}

pub fn baseSeal(recurrent_bytes: u64) kb.ModelSeal {
    return .{
        .weight_revision = digestFill(0x11),
        .tokenizer = digestFill(0x22),
        .extra_fingerprint = digestFill(0x33),
        .arch_id = 7,
        .kv_quant_kind = 2,
        .rope_kind = 1,
        .rope_theta_bits = @bitCast(@as(f64, 1_000_000.0)),
        .loop_gear = 4,
        .head_dim = 128,
        .kv_heads = 8,
        .layers = 48,
        .recurrent_state_bytes = recurrent_bytes,
    };
}

fn fillPattern(buf: []u8, seed: u8) void {
    for (buf, 0..) |*b, i| {
        b.* = seed +% @as(u8, @intCast((i * 131 + 17) & 0xff));
    }
}

pub fn tmpStorePath(tmp: *std.testing.TmpDir, sub: []const u8) ![]u8 {
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    return kb.store.joinStorePath(a, base, sub);
}

test "kv brain: exact 72K-token edit-prefix diff and rolling Merkle chain alignment" {
    const prompt_len: usize = 72_000;
    const block_tokens: u32 = 64;
    const cached = try a.alloc(u32, prompt_len);
    defer a.free(cached);
    const edited = try a.alloc(u32, prompt_len);
    defer a.free(edited);
    for (cached, 0..) |*tok, i| tok.* = @intCast((i * 31 + 7) % 128_000);
    @memcpy(edited, cached);
    edited[71_950] ^= 0x55aa;
    const m1 = try kb.merkle.longestMatchingPrefix(cached, edited, block_tokens, null);
    try t.expectEqual(@as(usize, 71_950), m1.first_diff_token);
    try t.expectEqual(@as(usize, 71_936), m1.checkpoint_tokens);
    try t.expectEqual(@as(usize, 1124), m1.checkpoint_blocks);
    try t.expectEqual(@as(usize, 0), m1.utf8_stepbacks);
    @memcpy(edited, cached);
    edited[71_935] ^= 1;
    const m2 = try kb.merkle.longestMatchingPrefix(cached, edited, block_tokens, null);
    try t.expectEqual(@as(usize, 71_935), m2.first_diff_token);
    try t.expectEqual(@as(usize, 71_872), m2.checkpoint_tokens);
    try t.expectEqual(@as(usize, 1123), m2.checkpoint_blocks);
    const seal = baseSeal(0);
    const c_chain = try kb.merkle.computeBlockChain(a, seal, block_tokens, cached);
    defer a.free(c_chain);
    const e_chain = try kb.merkle.computeBlockChain(a, seal, block_tokens, edited);
    defer a.free(e_chain);
    try t.expectEqual(@as(usize, 1125), c_chain.len);
    for (0..m2.checkpoint_blocks) |idx| {
        try t.expect(c_chain[idx].eql(e_chain[idx]));
    }
    try t.expect(!std.mem.eql(u8, &c_chain[m2.checkpoint_blocks].digest, &e_chain[m2.checkpoint_blocks].digest));
    try t.expect(!std.mem.eql(u8, &c_chain[1124].digest, &e_chain[1124].digest));
}

test "kv brain: UTF-8 multi-byte token-merge boundary safety prevents mid-codepoint checkpoints" {
    const block_tokens: u32 = 4;
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    var ends: [12]usize = undefined;
    var cached: [12]u32 = undefined;
    for (0..12) |i| cached[i] = @intCast(100 + i);
    for (0..4) |i| {
        try text.append(a, 'a');
        ends[i] = text.items.len;
    }
    for (4..7) |i| {
        try text.append(a, 'b');
        ends[i] = text.items.len;
    }
    try text.appendSlice(a, "\xf0\x9f");
    ends[7] = text.items.len;
    try text.appendSlice(a, "\x9a\x80");
    ends[8] = text.items.len;
    try text.appendSlice(a, "\xe4\xb8\xad");
    ends[9] = text.items.len;
    try text.appendSlice(a, "\xc3\xa9");
    ends[10] = text.items.len;
    try text.append(a, 'z');
    ends[11] = text.items.len;
    try t.expect(kb.merkle.isUtf8CodepointBoundary(text.items, ends[3]));
    try t.expect(!kb.merkle.isUtf8CodepointBoundary(text.items, ends[7]));
    try t.expect(kb.merkle.isUtf8CodepointBoundary(text.items, ends[8]));
    try t.expect(kb.merkle.isUtf8CodepointBoundary(text.items, ends[11]));
    var edited = cached;
    edited[9] = 999;
    const map: kb.Utf8BoundaryMap = .{ .bytes = text.items, .token_end_bytes = &ends };
    const matched = try kb.merkle.longestMatchingPrefix(&cached, &edited, block_tokens, map);
    try t.expectEqual(@as(usize, 9), matched.first_diff_token);
    try t.expectEqual(@as(usize, 4), matched.checkpoint_tokens);
    try t.expectEqual(@as(usize, 1), matched.checkpoint_blocks);
    try t.expectEqual(@as(usize, 1), matched.utf8_stepbacks);
    const identical = try kb.merkle.longestMatchingPrefix(&cached, &cached, block_tokens, map);
    try t.expectEqual(@as(usize, 12), identical.checkpoint_tokens);
    try t.expectEqual(@as(usize, 0), identical.utf8_stepbacks);
    const bad_map: kb.Utf8BoundaryMap = .{ .bytes = text.items, .token_end_bytes = ends[0..10] };
    try t.expectError(error.InvalidUtf8BoundaryMap, kb.merkle.longestMatchingPrefix(&cached, &edited, block_tokens, bad_map));
}

test "kv brain: weight-revision, tokenizer, loop-gear and RoPE seal mismatches are refused" {
    const s0 = baseSeal(0);
    const d0 = s0.canonicalDigest();
    var variants: [9]kb.ModelSeal = @splat(s0);
    variants[0].weight_revision[0] ^= 1;
    variants[1].tokenizer[31] ^= 0x80;
    variants[2].loop_gear += 1;
    variants[3].rope_kind += 1;
    variants[4].rope_theta_bits ^= 1;
    variants[5].kv_quant_kind += 1;
    variants[6].arch_id += 1;
    variants[7].layers += 1;
    variants[8].extra_fingerprint[15] ^= 0x40;
    for (variants) |v| {
        try t.expect(!s0.eql(v));
        try t.expect(!std.mem.eql(u8, &d0, &v.canonicalDigest()));
    }
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpStorePath(&tmp, "seal-store");
    defer a.free(root);
    var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = 1 << 20 });
    defer store.deinit();
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const chain = try kb.merkle.computeBlockChain(a, s0, 4, &tokens);
    defer a.free(chain);
    var kv_data: [64]u8 = undefined;
    fillPattern(&kv_data, 0x2a);
    try t.expectEqual(kb.PutOutcome.stored, try store.put(s0, chain[0], &kv_data, &.{}));
    const wrong_weight_chain = try kb.merkle.computeBlockChain(a, variants[0], 4, &tokens);
    defer a.free(wrong_weight_chain);
    try t.expect(!std.mem.eql(u8, &chain[0].digest, &wrong_weight_chain[0].digest));
    try t.expectEqual(kb.RestoreResult.miss_cold, try store.restore(a, variants[0], wrong_weight_chain[0], .{}));
    try t.expectEqual(kb.RestoreResult.miss_stale, try store.restore(a, variants[1], chain[0], .{}));
    try t.expectEqual(@as(u64, 1), store.telemetry.stale_misses);
    try t.expectEqual(@as(usize, 0), store.count());
    try t.expectEqual(kb.PutOutcome.stored, try store.put(s0, chain[0], &kv_data, &.{}));
    try t.expectEqual(kb.RestoreResult.miss_stale, try store.restore(a, variants[2], chain[0], .{}));
    try t.expectEqual(@as(u64, 2), store.telemetry.stale_misses);
}

test "kv brain: cross-restart persistence restores bit-exact KV and GDN/Mamba recurrent state" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpStorePath(&tmp, "restart-store");
    defer a.free(root);
    const rec_len: usize = 256;
    const seal = baseSeal(rec_len);
    const tokens = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120 };
    const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
    defer a.free(chain);
    var kv0: [512]u8 = undefined;
    var kv1: [512]u8 = undefined;
    var rec0: [rec_len]u8 = undefined;
    var rec1: [rec_len]u8 = undefined;
    fillPattern(&kv0, 0x11);
    fillPattern(&kv1, 0x77);
    fillPattern(&rec0, 0xa5);
    fillPattern(&rec1, 0x5a);
    const special_bits = [_]u32{ 0x7fc00001, 0x80000000, 0x00000001, 0xff800000 };
    @memcpy(kv1[0..16], std.mem.sliceAsBytes(&special_bits));
    @memcpy(rec1[0..16], std.mem.sliceAsBytes(&special_bits));
    {
        var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = 1 << 20 });
        defer store.deinit();
        try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[0], &kv0, &rec0));
        try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[1], &kv1, &rec1));
        try store.writeManifestSnapshot();
        try t.expectEqual(@as(usize, 2), store.count());
    }
    var reopened = try kb.KvBrainStore.openExisting(a, io, root, .{ .max_bytes = 1 << 20 });
    defer reopened.deinit();
    try t.expectEqual(@as(usize, 2), reopened.count());
    var edited = tokens;
    edited[9] = 9999;
    var restored = try kb.restoreEditedPrefix(&reopened, a, seal, 4, &tokens, &edited, null, .{});
    defer restored.deinit(a);
    try t.expectEqual(@as(usize, 2), restored.restored_blocks);
    try t.expectEqual(@as(usize, 8), restored.restored_tokens);
    try t.expect(restored.last_block != null);
    try t.expectEqualSlices(u8, &kv1, restored.last_block.?.kv_bytes);
    try t.expectEqualSlices(u8, &rec1, restored.last_block.?.recurrent_bytes);
    try t.expectEqual(@as(u64, 1), reopened.telemetry.restore_hits);
    try t.expectEqual(@as(u64, kv1.len + rec1.len), reopened.telemetry.restore_bytes);
}

test "kv brain: 1-byte truncation, 1-bit KV/recurrent/header corruption and stale version return clean miss" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpStorePath(&tmp, "corrupt-store");
    defer a.free(root);
    const seal = baseSeal(64);
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
    const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
    defer a.free(chain);
    var kv: [128]u8 = undefined;
    var rec: [64]u8 = undefined;
    fillPattern(&kv, 0x33);
    fillPattern(&rec, 0x44);
    var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = 1 << 20 });
    defer store.deinit();
    for (chain) |k| try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, k, &kv, &rec));
    var dir = try std.Io.Dir.cwd().openDir(io, root, .{});
    defer dir.close(io);
    const f0 = kb.store.blockFileName(chain[0].digest);
    const raw0 = try dir.readFileAlloc(io, &f0, a, .limited(1 << 20));
    defer a.free(raw0);
    try dir.writeFile(io, .{ .sub_path = &f0, .data = raw0[0 .. raw0.len - 1] });
    try t.expectEqual(kb.RestoreResult.miss_corrupt, try store.restore(a, seal, chain[0], .{}));
    try t.expectError(error.FileNotFound, dir.statFile(io, &f0, .{}));
    const f1 = kb.store.blockFileName(chain[1].digest);
    const raw1 = try dir.readFileAlloc(io, &f1, a, .limited(1 << 20));
    defer a.free(raw1);
    raw1[kb.manifest.header_size + 5] ^= 0x01;
    try dir.writeFile(io, .{ .sub_path = &f1, .data = raw1 });
    try t.expectEqual(kb.RestoreResult.miss_corrupt, try store.restore(a, seal, chain[1], .{}));
    try t.expectError(error.FileNotFound, dir.statFile(io, &f1, .{}));
    const f2 = kb.store.blockFileName(chain[2].digest);
    const raw2 = try dir.readFileAlloc(io, &f2, a, .limited(1 << 20));
    defer a.free(raw2);
    raw2[kb.manifest.header_size + kv.len + 3] ^= 0x80;
    try dir.writeFile(io, .{ .sub_path = &f2, .data = raw2 });
    try t.expectEqual(kb.RestoreResult.miss_corrupt, try store.restore(a, seal, chain[2], .{}));
    const f3 = kb.store.blockFileName(chain[3].digest);
    const raw3 = try dir.readFileAlloc(io, &f3, a, .limited(1 << 20));
    defer a.free(raw3);
    raw3[2] ^= 0xff;
    try dir.writeFile(io, .{ .sub_path = &f3, .data = raw3 });
    try t.expectEqual(kb.RestoreResult.miss_corrupt, try store.restore(a, seal, chain[3], .{}));
    const f4 = kb.store.blockFileName(chain[4].digest);
    const stale_env = try kb.manifest.encodeEnvelopeWithVersion(a, 99, seal, chain[4], &kv, &rec);
    defer a.free(stale_env);
    try dir.writeFile(io, .{ .sub_path = &f4, .data = stale_env });
    try t.expectEqual(kb.RestoreResult.miss_stale, try store.restore(a, seal, chain[4], .{}));
    try t.expectEqual(@as(u64, 4), store.telemetry.corrupt_misses);
    try t.expectEqual(@as(u64, 1), store.telemetry.stale_misses);
    try t.expectEqual(@as(usize, 0), store.count());
    try dir.writeFile(io, .{ .sub_path = "kvb-torn.tmp", .data = "partial" });
    try dir.writeFile(io, .{ .sub_path = &f0, .data = "tiny" });
    var rescanned = try kb.KvBrainStore.openExisting(a, io, root, .{ .max_bytes = 1 << 20 });
    defer rescanned.deinit();
    try t.expectEqual(@as(usize, 0), rescanned.count());
    try t.expectEqual(@as(u64, 2), rescanned.telemetry.corrupt_unlinked);
}

test "kv brain: bounded LRU eviction respects pinned snapshots and enforces byte budget" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpStorePath(&tmp, "lru-store");
    defer a.free(root);
    const seal = baseSeal(0);
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
    defer a.free(chain);
    var kv: [256]u8 = undefined;
    fillPattern(&kv, 0x91);
    const one_size: u64 = kb.manifest.header_size + kv.len;
    var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = one_size * 2 });
    defer store.deinit();
    try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[0], &kv, &.{}));
    try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[1], &kv, &.{}));
    try t.expect(store.pin(chain[0].digest));
    try t.expectEqual(@as(usize, 1), store.pinnedCount());
    try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[2], &kv, &.{}));
    try t.expectEqual(kb.RestoreResult.miss_cold, try store.restore(a, seal, chain[1], .{}));
    var hit0 = try store.restore(a, seal, chain[0], .{});
    defer switch (hit0) {
        .hit => |*blk| blk.deinit(a),
        else => {},
    };
    try t.expect(hit0 == .hit);
    try t.expect(store.pin(chain[2].digest));
    try t.expectEqual(kb.PutOutcome.no_room, try store.put(seal, chain[3], &kv, &.{}));
    try t.expectEqual(@as(usize, 2), store.count());
    try t.expect(store.used_bytes <= store.max_bytes);
    try t.expect(store.unpin(chain[0].digest));
    try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[3], &kv, &.{}));
    try t.expectEqual(kb.RestoreResult.miss_cold, try store.restore(a, seal, chain[0], .{}));
    try t.expectEqual(@as(u64, 2), store.telemetry.evicted_blocks);
    try t.expectEqual(one_size * 2, store.telemetry.evicted_bytes);
    try t.expect(store.unpin(chain[2].digest));
}

test "kv brain: per-request bypass_cache audit flag skips restore without poisoning counters" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpStorePath(&tmp, "bypass-store");
    defer a.free(root);
    const seal = baseSeal(0);
    const tokens = [_]u32{ 42, 43, 44, 45 };
    const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
    defer a.free(chain);
    var kv: [128]u8 = undefined;
    fillPattern(&kv, 0x5c);
    var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = 1 << 20 });
    defer store.deinit();
    try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[0], &kv, &.{}));
    const bypassed = try store.restore(a, seal, chain[0], .{ .bypass_cache = true });
    try t.expectEqual(kb.RestoreResult.miss_bypass, bypassed);
    try t.expectEqual(@as(u64, 1), store.telemetry.bypass_misses);
    try t.expectEqual(@as(u64, 0), store.telemetry.restore_hits);
    try t.expectEqual(@as(u64, 0), store.telemetry.restore_bytes);
    try t.expectEqual(@as(u64, 0), store.telemetry.cold_misses);
    var normal = try store.restore(a, seal, chain[0], .{ .bypass_cache = false });
    defer switch (normal) {
        .hit => |*blk| blk.deinit(a),
        else => {},
    };
    try t.expect(normal == .hit);
    try t.expectEqualSlices(u8, &kv, normal.hit.kv_bytes);
    try t.expectEqual(@as(u64, 1), store.telemetry.restore_hits);
    try t.expectEqual(@as(u64, kv.len), store.telemetry.restore_bytes);
}

test "kv brain: FailingAllocator(resize_fail_index=0) zero-leak OOM and path separator safety" {
    const seal = baseSeal(16);
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var kv: [64]u8 = undefined;
    var rec: [16]u8 = undefined;
    fillPattern(&kv, 0x61);
    fillPattern(&rec, 0x62);
    const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
    defer a.free(chain);
    const joined = try kb.store.joinStorePath(a, "cache-root", &kb.store.blockFileName(chain[0].digest));
    defer a.free(joined);
    try t.expect(std.mem.indexOfScalar(u8, joined, std.fs.path.sep) != null);
    try t.expect(std.mem.endsWith(u8, joined, ".kvb"));
    for (0..6) |fail_idx| {
        var fa = t.FailingAllocator.init(a, .{ .fail_index = fail_idx, .resize_fail_index = 0 });
        if (kb.merkle.computeBlockChain(fa.allocator(), seal, 4, &tokens)) |c| {
            fa.allocator().free(c);
        } else |err| try t.expectEqual(error.OutOfMemory, err);
        if (kb.manifest.encodeEnvelope(fa.allocator(), seal, chain[0], &kv, &rec)) |env| {
            fa.allocator().free(env);
        } else |err| try t.expectEqual(error.OutOfMemory, err);
    }
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpStorePath(&tmp, "oom-store");
    defer a.free(root);
    {
        var seed_store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = 1 << 20 });
        defer seed_store.deinit();
        try t.expectEqual(kb.PutOutcome.stored, try seed_store.put(seal, chain[0], &kv, &rec));
    }
    for (0..12) |fail_idx| {
        var fa = t.FailingAllocator.init(a, .{ .fail_index = fail_idx, .resize_fail_index = 0 });
        if (kb.KvBrainStore.openExisting(fa.allocator(), io, root, .{ .max_bytes = 1 << 20 })) |open_val| {
            var opened = open_val;
            defer opened.deinit();
            if (opened.put(seal, chain[1], &kv, &rec)) |_| {} else |err| try t.expectEqual(error.OutOfMemory, err);
            if (opened.restore(fa.allocator(), seal, chain[0], .{})) |res_val| {
                var res = res_val;
                switch (res) {
                    .hit => |*blk| blk.deinit(fa.allocator()),
                    else => {},
                }
            } else |err| try t.expectEqual(error.OutOfMemory, err);
        } else |err| try t.expectEqual(error.OutOfMemory, err);
    }
}
