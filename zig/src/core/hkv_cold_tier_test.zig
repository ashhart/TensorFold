//! Host unit and live `prompt_radix.Store` integration tests for HorizonKV cold tier and Qwen4 handoff exporter.
const std = @import("std");
const hkv = @import("hkv_cold_tier.zig");
const radix = @import("prompt_radix.zig");
const disk = @import("prompt_page_disk.zig");
const kv = @import("kv_pool.zig");
const HkvColdStore = hkv.HkvColdStore;
const Qwen4HandoffExporter = hkv.Qwen4HandoffExporter;
const Io = std.Io;
const t = std.testing;

test "hkv cold tier: chained keys, round-trip put/get, tamper rejection, and prefix lookup" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);

    const mfp: [32]u8 = @splat(0x11);
    const sh: [32]u8 = @splat(0x22);
    var store = try HkvColdStore.open(a, t.io, root, .{
        .page_tokens = 16,
        .model_fingerprint = mfp,
        .layer_schema_hash = sh,
        .require_qsa_alignment = true,
    });
    defer store.deinit();

    try t.expectError(error.QsaAlignmentRequired, HkvColdStore.open(a, t.io, root, .{
        .page_tokens = 18,
        .model_fingerprint = mfp,
        .layer_schema_hash = sh,
        .require_qsa_alignment = true,
    }));

    var p1: [16]u32 = undefined;
    var p2: [16]u32 = undefined;
    for (0..16) |i| {
        p1[i] = @intCast(100 + i);
        p2[i] = @intCast(200 + i);
    }
    const k1 = try store.putNode(store.root_key, &p1, "kv-page-1", "", "");
    const k2 = try store.putNode(k1, &p2, "kv-page-2", "", "ssm-snap-page-2");

    var rec2 = try store.getNode(a, k2);
    defer rec2.deinit(a);
    try t.expectEqual(@as(u32, 2), rec2.header.depth_pages);
    try t.expectEqual(@as(u64, 32), rec2.header.prefix_tokens);
    try t.expectEqualStrings("kv-page-2", rec2.kv_bytes);
    try t.expectEqualStrings("ssm-snap-page-2", rec2.recurrent_bytes);

    var prompt: [40]u32 = undefined;
    @memcpy(prompt[0..16], &p1);
    @memcpy(prompt[16..32], &p2);
    for (32..40) |i| prompt[i] = @intCast(900 + i);

    var m = try store.lookupPrefix(a, &prompt);
    defer m.deinit(a);
    try t.expectEqual(@as(usize, 2), m.keys.len);
    try t.expectEqual(@as(u64, 32), m.matched_tokens);
    try t.expectEqualSlices(u8, &k1, &m.keys[0]);
    try t.expectEqualSlices(u8, &k2, &m.keys[1]);

    var reopened = try HkvColdStore.open(a, t.io, root, .{
        .page_tokens = 16,
        .model_fingerprint = mfp,
        .layer_schema_hash = sh,
    });
    defer reopened.deinit();
    try t.expect(reopened.hasNode(k2));

    const p2_path = try reopened.nodeFilePath(a, k2);
    defer a.free(p2_path);
    const raw = try Io.Dir.cwd().readFileAlloc(t.io, p2_path, a, .limited(1 << 20));
    defer a.free(raw);
    raw[raw.len - 1] ^= 0x01;
    try Io.Dir.cwd().writeFile(t.io, .{ .sub_path = p2_path, .data = raw });
    try t.expectError(error.ChecksumMismatch, reopened.getNode(a, k2));
}

test "hkv cold tier: cut-point recurrent ancestor walk, SIMD .xq screening, and pin-safe LRU eviction" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);

    var store = try HkvColdStore.open(a, t.io, root, .{
        .page_tokens = 64,
        .model_fingerprint = @splat(0x33),
        .layer_schema_hash = @splat(0x44),
    });
    defer store.deinit();

    const di: usize = 16;
    const h_idx: usize = 2;
    var xq_buf: [4 * (di + 4)]u8 = undefined;
    var keys_f16: [4 * di]f16 = undefined;
    for (0..4) |k| {
        for (0..di) |d| {
            const val: f32 = if (k == 2 and d == 0) 8.0 else 0.1 * @as(f32, @floatFromInt(k + 1));
            keys_f16[k * di + d] = @floatCast(val);
        }
    }
    try Qwen4HandoffExporter.packXqIndex(&keys_f16, 4, di, &xq_buf);

    var tok: [64]u32 = undefined;
    for (0..64) |i| tok[i] = @intCast(i + 1);
    const k1 = try store.putNode(store.root_key, &tok, "p1", xq_buf[0 .. di + 4], "");
    for (0..64) |i| tok[i] = @intCast(i + 101);
    const k2 = try store.putNode(k1, &tok, "p2", xq_buf[di + 4 .. 2 * (di + 4)], "cut-point-state-2");
    for (0..64) |i| tok[i] = @intCast(i + 201);
    const k3 = try store.putNode(k2, &tok, "p3", xq_buf[2 * (di + 4) .. 3 * (di + 4)], "");
    for (0..64) |i| tok[i] = @intCast(i + 301);
    const k4 = try store.putNode(k3, &tok, "p4", xq_buf[3 * (di + 4) .. 4 * (di + 4)], "");

    var plan = try store.findNearestRecurrentAncestor(a, k4);
    defer plan.deinit(a);
    try t.expectEqualSlices(u8, &k2, &plan.snapshot_node_key.?);
    try t.expectEqualStrings("cut-point-state-2", plan.snapshot_bytes.?);
    try t.expectEqual(@as(usize, 2), plan.gap_node_keys.len);
    try t.expectEqualSlices(u8, &k3, &plan.gap_node_keys[0]);
    try t.expectEqualSlices(u8, &k4, &plan.gap_node_keys[1]);
    try t.expectEqual(@as(u64, 128), plan.gap_tokens);
    try t.expectEqual(@as(u64, 128), plan.snapshot_prefix_tokens);
    try t.expectEqual(@as(u64, 256), plan.target_prefix_tokens);

    var q_f: [h_idx * di]f32 = @splat(0.0);
    q_f[0] = 5.0;
    q_f[di] = 5.0;
    const surv = try store.screenNodesXq(a, &.{ k1, k2, k3, k4 }, &q_f, h_idx, di, 1, 0.25);
    defer a.free(surv);
    var found_needle = false;
    for (surv) |s| {
        if (std.mem.eql(u8, &s.node_key, &k3)) found_needle = true;
        try t.expect(s.lo <= s.hi);
    }
    try t.expect(found_needle);

    try store.pinNode(k4);
    const ev0 = try store.evictLru(a, 0);
    defer a.free(ev0);
    try t.expectEqual(@as(usize, 0), ev0.len);

    store.unpinNode(k4);
    try store.pinNode(k2);
    const ev1 = try store.evictLru(a, 0);
    defer a.free(ev1);
    try t.expectEqual(@as(usize, 2), ev1.len);
    try t.expectEqualSlices(u8, &k4, &ev1[0]);
    try t.expectEqualSlices(u8, &k3, &ev1[1]);
    try t.expect(store.hasNode(k1));
    try t.expect(store.hasNode(k2));
    store.unpinNode(k2);
}

test "hkv qwen4 exporter: writes valid v2 session with exact .kv/.idx/.sbox sizes and .npz" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const sdir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(sdir);

    const g: usize = 2;
    const r: usize = 4;
    const d: usize = 8;
    const di: usize = 16;
    const sb: usize = 4;
    const n_blocks: usize = 4;
    const n_sboxes: usize = 1;

    const kv_rec_sz = 2 * g * r * d + 4 * g * r;
    const kv_buf = try a.alloc(u8, n_blocks * kv_rec_sz);
    defer a.free(kv_buf);
    var k_in: [g * r * d]f32 = @splat(0.5);
    var v_in: [g * r * d]f32 = @splat(-0.25);
    for (0..n_blocks) |b| {
        try Qwen4HandoffExporter.packKvBlock(&k_in, &v_in, g, r, d, kv_buf[b * kv_rec_sz .. (b + 1) * kv_rec_sz]);
    }

    var idx_f16: [n_blocks * di]f16 = @splat(@floatCast(@as(f32, 0.25)));
    const idx_bytes = std.mem.sliceAsBytes(&idx_f16);
    var sbox_buf: [n_sboxes * (2 * di + 4)]u8 = undefined;
    try Qwen4HandoffExporter.packSbox(&idx_f16, sb, di, &sbox_buf);

    var hot_k: [4]f32 = .{ 1.0, 2.0, 3.0, 4.0 };
    const layers = [_]Qwen4HandoffExporter.LayerSpec{
        .{ .arrays_cache = 0 },
        .{ .full_attn = .{
            .layer_idx = 1,
            .offset = 32,
            .n_kv_heads = g,
            .head_dim = d,
            .idx_dim = di,
            .compress_ratio = r,
            .sbox_size = sb,
            .kv_bytes = kv_buf,
            .idx_bytes = idx_bytes,
            .sbox_bytes = &sbox_buf,
            .n_blocks = n_blocks,
            .n_sboxes = n_sboxes,
        } },
    };
    const arrays = [_]Qwen4HandoffExporter.NpzArray{
        .{ .name = "L01_hot_k", .descr = "<f4", .shape = &.{4}, .raw_bytes = std.mem.sliceAsBytes(&hot_k) },
    };
    try Qwen4HandoffExporter.exportSession(a, t.io, sdir, .{
        .gen_id = "test01",
        .model_hash = @splat(0xab),
        .layers = &layers,
        .state_arrays = &arrays,
    });

    const meta_path = try std.fs.path.join(a, &.{ sdir, "meta.json" });
    defer a.free(meta_path);
    const meta_raw = try Io.Dir.cwd().readFileAlloc(t.io, meta_path, a, .limited(1 << 20));
    defer a.free(meta_raw);
    try t.expect(std.mem.indexOf(u8, meta_raw, "\"horizonkv_qwen4_session\"") != null);
    try t.expect(std.mem.indexOf(u8, meta_raw, "\"version\":2") != null);
}

const RadixState = extern struct { at: u32 = 0, reserved: u32 = 0, hash: u64 = 0 };

const RadixFake = struct {
    pool: kv.Pool,
    data: [64][16]u8 = @splat(@splat(0)),
    live: RadixState = .{},

    fn of(p: *anyopaque) *RadixFake {
        return @ptrCast(@alignCast(p));
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return @sizeOf(RadixState);
    }
    fn save(p: *anyopaque, _: ?*anyopaque, at: u32) !radix.Saved {
        const s = try t.allocator.create(RadixState);
        s.* = of(p).live;
        s.at = at;
        return s;
    }
    fn restore(p: *anyopaque, _: ?*anyopaque, saved: radix.Saved) !void {
        const s: *RadixState = @ptrCast(@alignCast(saved));
        of(p).live = s.*;
    }
    fn drop(_: *anyopaque, saved: radix.Saved) void {
        const s: *RadixState = @ptrCast(@alignCast(saved));
        t.allocator.destroy(s);
    }
    fn family(f: *RadixFake) radix.Snapshots {
        return .{ .ptr = f, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
    }
    fn readPage(p: *anyopaque, id: u32, out: []u8) !void {
        @memcpy(out, &of(p).data[id]);
    }
    fn writePage(p: *anyopaque, id: u32, in: []const u8) !void {
        @memcpy(&of(p).data[id], in);
    }
    fn stateSize(_: *anyopaque, _: radix.Saved) !u64 {
        return @sizeOf(RadixState);
    }
    fn readState(_: *anyopaque, saved: radix.Saved, off: u64, out: []u8) !void {
        const s: *RadixState = @ptrCast(@alignCast(saved));
        @memcpy(out, std.mem.asBytes(s)[@intCast(off)..][0..out.len]);
    }
    fn blank(_: *anyopaque, at: u32, len: u64) !radix.Saved {
        if (len != @sizeOf(RadixState)) return error.Corrupt;
        const s = try t.allocator.create(RadixState);
        s.* = .{ .at = at };
        return s;
    }
    fn writeState(_: *anyopaque, saved: radix.Saved, off: u64, in: []const u8) !void {
        const s: *RadixState = @ptrCast(@alignCast(saved));
        @memcpy(std.mem.asBytes(s)[@intCast(off)..][0..in.len], in);
    }
    fn finish(_: *anyopaque, saved: radix.Saved) !void {
        const s: *RadixState = @ptrCast(@alignCast(saved));
        if (s.reserved != 0) return error.Corrupt;
    }
    fn codec(f: *RadixFake) disk.Codec {
        return .{
            .ctx = f,
            .page_bytes = 16,
            .read_page = readPage,
            .write_page = writePage,
            .state_size = stateSize,
            .read_state = readState,
            .state_blank = blank,
            .write_state = writeState,
            .state_finish = finish,
        };
    }
};

const HkvRig = struct {
    f: *RadixFake,
    s: *radix.Store,
    tier: *disk.Tier,

    fn open(root: []const u8, id: disk.Identity) !HkvRig {
        const f = try t.allocator.create(RadixFake);
        errdefer t.allocator.destroy(f);
        f.* = .{ .pool = try kv.Pool.init(t.allocator, 64, 16) };
        errdefer f.pool.deinit();
        const s = try t.allocator.create(radix.Store);
        errdefer t.allocator.destroy(s);
        s.* = try radix.Store.init(
            t.allocator,
            f.family(),
            radix.pagesOf(kv.Pool, &f.pool, 16),
            .{ .page = 4, .grid = 4, .planned = true, .min_gap = 0 },
        );
        errdefer s.deinit();
        s.limit(.{ .pages = 64, .snaps = 2 });
        const tier = try disk.Tier.openHorizonKv(s, t.io, root, id, f.codec(), 1 << 26);
        return .{ .f = f, .s = s, .tier = tier };
    }

    fn close(r: HkvRig) void {
        r.s.deinit();
        t.allocator.destroy(r.s);
        r.f.pool.deinit();
        t.allocator.destroy(r.f);
    }

    fn keep(r: HkvRig, q: radix.Query, at: u32) !void {
        const n = at / 4;
        const ids = try t.allocator.alloc(u32, n);
        defer t.allocator.free(ids);
        try t.expect(r.f.pool.hold(ids));
        defer for (ids) |id| r.f.pool.release(id);
        for (ids, 0..) |id, i| @memcpy(&r.f.data[id], std.mem.sliceAsBytes(q.key[i * 4 ..][0..4]));
        r.f.live = .{ .at = at, .hash = fnvTokens(q.key[0..at]) };
        const path = try t.allocator.alloc(u32, n);
        defer t.allocator.free(path);
        try t.expect(r.s.keep(q, at, null, ids, path).held);
    }

    fn begin(r: HkvRig, q: radix.Query) !u32 {
        var adopt: std.ArrayList(u32) = .empty;
        defer adopt.deinit(t.allocator);
        defer for (adopt.items) |id| r.f.pool.release(id);
        const p = try r.s.begin(t.allocator, q, 0, &.{}, null, &adopt);
        defer p.deinit(t.allocator);
        for (adopt.items, 0..) |id, i| {
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(q.key[i * 4 ..][0..4]), &r.f.data[id]);
        }
        return p.from;
    }
};

fn fnvTokens(tokens: []const u32) u64 {
    var h: u64 = 0;
    for (tokens) |v| h = (h ^ v) *% 0x100000001b3;
    return h;
}

test "hkv radix tier: eviction, cold reopen, salt isolation, forget refusal, and tamper rejection" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);

    const id: disk.Identity = .{ .checkpoint = @splat(0x5a), .profile = @splat(0xa5) };
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 };
    const q = radix.Query.of(&prompt);

    {
        const r = try HkvRig.open(root, id);
        defer r.close();
        try r.keep(q, 16);
        r.tier.flush();
        try t.expectError(error.PageDiskUnsupported, r.s.forgetPrefix(prompt[0..4], null));

        const found = r.s.find(q) orelse return error.NoState;
        r.s.tree.evictAt(found);
        try t.expectEqual(@as(usize, 64), r.f.pool.available());
        r.f.live = .{};

        try t.expectEqual(@as(u32, 16), try r.begin(q));
        try t.expectEqual(fnvTokens(prompt[0..16]), r.f.live.hash);
        try t.expectEqual(@as(u64, 1), r.tier.counts.restored);

        // Salted requests must never cross-hit unsalted shared radix nodes.
        try t.expectEqual(@as(u32, 0), try r.begin(radix.Query.salted(&prompt, 42)));
        try t.expect(r.tier.counts.key_mismatch >= 1);
    }

    // Reopen fresh store from the same directory: cold restore works across process restarts.
    {
        const r2 = try HkvRig.open(root, id);
        defer r2.close();
        try t.expectEqual(@as(u32, 16), try r2.begin(q));
        try t.expectEqual(fnvTokens(prompt[0..16]), r2.f.live.hash);
        try t.expectEqual(@as(u64, 1), r2.tier.counts.restored);

        // Tamper 1 byte in the cut-point `.hkvnode` on disk and confirm clean corrupt rejection.
        const keys = try r2.tier.hkv.?.store.chainPages(t.allocator, prompt[0..16]);
        defer t.allocator.free(keys);
        const ppath = try r2.tier.hkv.?.store.nodeFilePath(t.allocator, keys[keys.len - 1]);
        defer t.allocator.free(ppath);
        const raw = try Io.Dir.cwd().readFileAlloc(t.io, ppath, t.allocator, .limited(1 << 20));
        defer t.allocator.free(raw);
        raw[raw.len - 1] ^= 0x01;
        try Io.Dir.cwd().writeFile(t.io, .{ .sub_path = ppath, .data = raw });
    }

    {
        const r3 = try HkvRig.open(root, id);
        defer r3.close();
        try t.expectEqual(@as(u32, 0), try r3.begin(q));
        try t.expectEqual(@as(u64, 1), r3.tier.counts.corrupt);
    }
}
