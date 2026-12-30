//! Host tests for live lossless KV compression across RAM prompt-cache, rows_read_cache, and NVMe disk tiers.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const comp = @import("prompt_cache_compress.zig");
const ram = @import("prompt_cache_ram_compress.zig");
const rows = @import("rows_store.zig");
const image = rows.image;
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const t = std.testing;

const Rng = struct {
    state: u64,
    fn next(self: *Rng) u64 {
        var s = self.state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.state = s;
        return s;
    }
    fn gaussian(self: *Rng) f64 {
        var sum: f64 = 0;
        for (0..12) |_| sum += @as(f64, @floatFromInt(self.next() >> 11)) * (1.0 / 9007199254740992.0);
        return sum - 6.0;
    }
};

fn fillKvTensor(raw: []u8, dtype: comp.Dtype, seed: u64) void {
    var rng: Rng = .{ .state = seed };
    switch (dtype) {
        .bf16, .auto => {
            for (0..raw.len / 2) |i| {
                const v: f32 = @floatCast(rng.gaussian() * 0.5);
                var w: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
                if (i == 0) w = 0x8000;
                if (i == 1) w = 0x7fc1;
                if (i == 2) w = 0xff80;
                if (i == 3) w = 0x0001;
                std.mem.writeInt(u16, raw[2 * i ..][0..2], w, .little);
            }
        },
        .fp16 => {
            for (0..raw.len / 2) |i| {
                const v: f16 = @floatCast(rng.gaussian() * 0.5);
                var w: u16 = @bitCast(v);
                if (i == 0) w = 0x8000;
                if (i == 1) w = 0x7e05;
                if (i == 2) w = 0xfc00;
                if (i == 3) w = 0x0001;
                std.mem.writeInt(u16, raw[2 * i ..][0..2], w, .little);
            }
        },
        .fp32 => {
            for (0..raw.len / 4) |i| {
                const v: f32 = @floatCast(rng.gaussian() * 0.5);
                var bits: u32 = @bitCast(v);
                if (i % 4 != 0) bits &= 0xffff_0000;
                if (i == 0) bits = 0x8000_0000;
                if (i == 1) bits = 0x7fc0_1234;
                if (i == 2) bits = 0xff80_0000;
                std.mem.writeInt(u32, raw[4 * i ..][0..4], bits, .little);
            }
        },
    }
}

/// Realistic BF16 KV rows family for testing RAM and NVMe lossless compression with bit-exact checks.
const KvFake = struct {
    gpa: std.mem.Allocator,
    prompt: []const u32 = &.{},
    at: u32 = 0,
    sum: u64 = 0,
    restored_ok: bool = true,
    row_bytes: u32 = 256,

    const Kept = struct { at: u32, img: []u8 };

    fn snapshots(self: *KvFake) pc.Snapshots {
        return .{
            .ptr = self,
            .vtable = &.{
                .bytes = bytesFn,
                .save = saveFn,
                .restore = restoreFn,
                .drop = dropFn,
                .rows = &.{ .parts = partsFn, .gather = gatherFn, .blank = blankFn, .scatter = scatterFn },
            },
        };
    }

    fn of(ptr: *anyopaque) *KvFake {
        return @ptrCast(@alignCast(ptr));
    }

    fn imageBytes(self: *const KvFake, at: u32) usize {
        return 16 + @as(usize, at) * self.row_bytes;
    }

    fn build(self: *const KvFake, at: u32, out: []u8) void {
        var sum: u64 = 0;
        for (self.prompt[0..at]) |tok| sum = sum *% 31 +% tok;
        std.mem.writeInt(u64, out[0..8], at, .little);
        std.mem.writeInt(u64, out[8..16], sum, .little);
        var rng: Rng = .{ .state = sum ^ 0x9e3779b97f4a7c15 };
        const kv_slice = out[16..];
        for (0..kv_slice.len / 2) |i| {
            const v: f32 = @floatCast(rng.gaussian() * 0.25);
            const w: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
            std.mem.writeInt(u16, kv_slice[2 * i ..][0..2], w, .little);
        }
    }

    fn bytesFn(ptr: *anyopaque, at: u32) u64 {
        return of(ptr).imageBytes(at);
    }

    fn saveFn(ptr: *anyopaque, _: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const self = of(ptr);
        const k = try self.gpa.create(Kept);
        errdefer self.gpa.destroy(k);
        k.* = .{ .at = at, .img = try self.gpa.alloc(u8, self.imageBytes(at)) };
        self.build(at, k.img);
        return k;
    }

    fn restoreFn(ptr: *anyopaque, _: ?*anyopaque, saved: pc.Saved) anyerror!void {
        const self = of(ptr);
        const k: *const Kept = @ptrCast(@alignCast(saved));
        const want = try self.gpa.alloc(u8, self.imageBytes(k.at));
        defer self.gpa.free(want);
        self.build(k.at, want);
        self.restored_ok = self.restored_ok and std.mem.eql(u8, want, k.img);
        self.at = k.at;
        self.sum = std.mem.readInt(u64, k.img[8..16], .little);
    }

    fn dropFn(ptr: *anyopaque, saved: pc.Saved) void {
        const self = of(ptr);
        const k: *Kept = @ptrCast(@alignCast(saved));
        self.gpa.free(k.img);
        self.gpa.destroy(k);
    }

    fn partsFn(ptr: *anyopaque, at: u32, out: *std.ArrayList(image.Part), a: std.mem.Allocator) anyerror!void {
        const self = of(ptr);
        try out.append(a, .{ .bytes = 16 });
        try out.append(a, .{ .bytes = @as(u64, at) * self.row_bytes, .row = self.row_bytes });
    }

    fn gatherFn(_: *anyopaque, saved: pc.Saved, ranges: []const image.Range, out: []u8) anyerror!void {
        const k: *const Kept = @ptrCast(@alignCast(saved));
        var pos: usize = 0;
        for (ranges) |r| {
            const len: usize = @intCast(r.len);
            @memcpy(out[pos..][0..len], k.img[@intCast(r.off)..][0..len]);
            pos += len;
        }
    }

    fn blankFn(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
        const self = of(ptr);
        const k = try self.gpa.create(Kept);
        errdefer self.gpa.destroy(k);
        k.* = .{ .at = at, .img = try self.gpa.alloc(u8, self.imageBytes(at)) };
        @memset(k.img, 0xdd);
        return k;
    }

    fn scatterFn(_: *anyopaque, saved: pc.Saved, ranges: []const image.Range, in: []const u8) anyerror!void {
        const k: *Kept = @ptrCast(@alignCast(saved));
        var pos: usize = 0;
        for (ranges) |r| {
            const len: usize = @intCast(r.len);
            @memcpy(k.img[@intCast(r.off)..][0..len], in[pos..][0..len]);
            pos += len;
        }
    }

    fn pass(self: *KvFake, s: *pc.Store, plan: pc.Plan) u64 {
        if (plan.from == 0) {
            self.at = 0;
            self.sum = 0;
        }
        var mi: usize = 0;
        for (self.prompt[plan.from..]) |tok| {
            self.sum = self.sum *% 31 +% tok;
            self.at += 1;
            while (mi < plan.marks.len and plan.marks[mi] < self.at) mi += 1;
            if (mi < plan.marks.len and plan.marks[mi] == self.at) _ = s.keep(self.prompt, self.at, null, &.{}, &.{});
        }
        return self.sum;
    }
};

test "prompt_cache_compress: bit-exact BF16, FP16, FP32, and auto round-trip with real compression" {
    const a = t.allocator;
    const size = 128 * 1024;
    const raw = try a.alloc(u8, size);
    defer a.free(raw);
    const decoded = try a.alloc(u8, size);
    defer a.free(decoded);

    for ([_]comp.Dtype{ .bf16, .fp16, .fp32, .auto }, 0..) |dtype, idx| {
        fillKvTensor(raw, dtype, 0x1001 + idx * 313);
        var stored = try comp.StoredPayload.encode(a, raw, dtype, true);
        defer stored.deinit(a);
        try t.expect(stored.compressed);
        try t.expect(stored.storedBytes() < raw.len);
        if (dtype == .bf16 or dtype == .auto) {
            try t.expect(raw.len * 100 >= stored.storedBytes() * 145);
        } else if (dtype == .fp32) {
            try t.expect(raw.len * 100 >= stored.storedBytes() * 135);
        } else {
            try t.expect(raw.len * 100 >= stored.storedBytes() * 112);
        }
        @memset(decoded, 0xaa);
        try stored.restoreInto(decoded);
        try t.expectEqualSlices(u8, raw, decoded);
    }
}

test "prompt_cache_compress: incompressible random noise falls back to literal without expanding bytes" {
    const a = t.allocator;
    const raw = try a.alloc(u8, 64 * 1024);
    defer a.free(raw);
    var rng: Rng = .{ .state = 0xdead_beef_cafe_babe };
    for (raw) |*b| b.* = @truncate(rng.next());

    try t.expectEqual(@as(?[]u8, null), try comp.encodeCompressed(a, raw, .auto));
    var stored = try comp.StoredPayload.encode(a, raw, .auto, true);
    defer stored.deinit(a);
    try t.expect(!stored.compressed);
    try t.expectEqual(raw.len, stored.storedBytes());

    const restored = try stored.restoreAlloc(a);
    defer a.free(restored);
    try t.expectEqualSlices(u8, raw, restored);
}

test "prompt_cache_compress: corruption fails closed and clears output on compressed and literal frames" {
    const a = t.allocator;
    const raw = try a.alloc(u8, 32 * 1024);
    defer a.free(raw);
    const out = try a.alloc(u8, raw.len);
    defer a.free(out);
    fillKvTensor(raw, .bf16, 0x4242);

    var stored = try comp.StoredPayload.encode(a, raw, .bf16, true);
    defer stored.deinit(a);
    try t.expect(stored.compressed);

    for ([_]usize{ 0, 4, 8, 20, 24, comp.header_bytes + 4, stored.data.len - 1 }) |flip_at| {
        const tampered = try a.dupe(u8, stored.data);
        defer a.free(tampered);
        tampered[flip_at] ^= 0x01;
        @memset(out, 0xcc);
        try t.expect(if (comp.decodeInto(tampered, out)) |_| false else |_| true);
        try t.expect(std.mem.allEqual(u8, out, 0));
    }
    const truncated = stored.data[0 .. stored.data.len - 1];
    @memset(out, 0xcc);
    try t.expect(if (comp.decodeInto(truncated, out)) |_| false else |_| true);
    try t.expect(std.mem.allEqual(u8, out, 0));

    var lit = try comp.StoredPayload.encode(a, raw, .bf16, false);
    defer lit.deinit(a);
    try t.expect(!lit.compressed);
    lit.data[100] ^= 0x80;
    @memset(out, 0xcc);
    try t.expectError(error.RawChecksumMismatch, lit.restoreInto(out));
    try t.expect(std.mem.allEqual(u8, out, 0));
}

test "prompt_cache_compress: compressed RAM store fits >= 1.5x more warm sessions and fails closed on bit-flip" {
    const a = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    const session_tokens: u32 = 256;
    const raw_one: u64 = 16 + @as(u64, session_tokens) * 256;
    const budget: u64 = raw_one * 2 + 1024;
    const rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 1 };

    var prompts: [4][]u32 = undefined;
    for (0..4) |s_idx| {
        prompts[s_idx] = try tmp.alloc(u32, session_tokens + 8);
        for (prompts[s_idx], 0..) |*tok, i| tok.* = @intCast(1000 + s_idx * 5000 + i);
    }

    var raw_fake: KvFake = .{ .gpa = a };
    var raw_adapter = ram.CompressedSnapshots.init(a, raw_fake.snapshots(), .bf16, false);
    var raw_store = pc.Store.init(a, raw_adapter.snapshots(), rules, budget);
    defer raw_store.deinit();
    for (prompts) |p| {
        raw_fake.prompt = p;
        const plan = try raw_store.begin(tmp, p, session_tokens, &.{}, &.{}, null, &.{});
        _ = raw_fake.pass(&raw_store, plan);
    }
    try t.expectEqual(@as(usize, 2), raw_store.entries.items.len);

    var comp_fake: KvFake = .{ .gpa = a };
    var comp_adapter = ram.CompressedSnapshots.init(a, comp_fake.snapshots(), .bf16, true);
    var comp_store = pc.Store.init(a, comp_adapter.snapshots(), rules, budget);
    defer comp_store.deinit();
    for (prompts) |p| {
        comp_fake.prompt = p;
        const plan = try comp_store.begin(tmp, p, session_tokens, &.{}, &.{}, null, &.{});
        _ = comp_fake.pass(&comp_store, plan);
    }
    try t.expect(comp_store.entries.items.len >= 3);
    try t.expect(comp_store.held <= comp_store.budget);
    try t.expect(comp_adapter.stats.raw_bytes_total * 100 >= comp_adapter.stats.stored_bytes_total * 145);

    for (prompts[prompts.len - comp_store.entries.items.len ..]) |p| {
        comp_fake.prompt = p;
        const plan = try comp_store.begin(tmp, p, session_tokens, &.{}, &.{}, null, &.{});
        try t.expectEqual(session_tokens, plan.from);
        _ = comp_fake.pass(&comp_store, plan);
    }
    try t.expect(comp_fake.restored_ok);

    // Corrupt one kept compressed RAM entry: restore must fail closed, evict it cleanly, and fall back to cold prefill.
    const victim_entry = comp_store.entries.items[0];
    const victim_prompt = prompts[prompts.len - comp_store.entries.items.len];
    const saved_ptr: *ram.CompressedEntry = @ptrCast(@alignCast(victim_entry.saved));
    saved_ptr.payload.data[saved_ptr.payload.data.len / 2] ^= 0xff;
    comp_fake.prompt = victim_prompt;
    const recovered = try comp_store.begin(tmp, victim_prompt, session_tokens, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 0), recovered.from);
    try t.expectEqual(@as(u64, 1), comp_adapter.stats.corrupt_refusals);
    try t.expectEqual(@as(u64, 1), comp_store.counts.failed);
    _ = comp_fake.pass(&comp_store, recovered);
    try t.expect(comp_fake.restored_ok);
}

test "durable point: compressed RAM keep publishes a ticket" {
    const a = t.allocator;
    var dir_buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, "/tmp/tf-kv-comp-point-{d}", .{platform.c.getpid()});
    defer rmTree(dir);
    var prompt: [512]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(2000 + i);
    var f: KvFake = .{ .gpa = a, .prompt = &prompt };
    var adapter = ram.CompressedSnapshots.init(a, f.snapshots(), .bf16, true);
    const family = adapter.snapshots();
    const r = try rows.Rows.open(a, family, .{
        .sync_writes = true,
        .root = dir,
        .identity = 41,
        .cap = 1 << 30,
        .floor = 0,
        .daily = 1 << 30,
    });
    defer r.deinit();
    var s = pc.Store.init(a, family, .{ .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    defer s.deinit();
    s.disk = r;
    const kept = @import("prompt_cache_keep.zig").keepBornPoint(&s, &prompt, prompt.len, prompt.len, null, &.{}, &.{});
    try t.expect(kept.ok and kept.ticket != null);
    const ticket = kept.ticket.?;
    try t.expectEqual(rows.write.Touch.pending, rows.write.touchPoint(r, ticket));
    while (rows.write.step(r)) {}
    try t.expectEqual(rows.write.Touch.found, rows.write.touchPoint(r, ticket));
}

test "prompt_cache_compress: NVMe rows_store compresses blocks, reads legacy uncompressed, and evicts corrupt files" {
    const a = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    var dir_buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, "/tmp/tf-kv-comp-disk-{d}", .{platform.c.getpid()});
    defer rmTree(dir);
    const rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 1 };

    const p1 = try tmp.alloc(u32, 600);
    for (p1, 0..) |*tok, i| tok.* = @intCast(2000 + i);
    const p2 = try tmp.alloc(u32, 600);
    for (p2, 0..) |*tok, i| tok.* = @intCast(9000 + i);

    var compressed_disk_bytes: u64 = 0;
    const raw_expected: u64 = 16 + 512 * 256;
    {
        var f: KvFake = .{ .gpa = a, .prompt = p1 };
        const r = try rows.Rows.open(a, f.snapshots(), .{
            .sync_writes = true,
            .root = dir,
            .identity = 41,
            .cap = 1 << 30,
            .floor = 0,
            .daily = 1 << 30,
            .compress = true,
        });
        defer r.deinit();
        var s = pc.Store.init(a, f.snapshots(), rules, 1 << 28);
        defer s.deinit();
        s.disk = r;
        const plan = try s.begin(tmp, p1, 512, &.{}, &.{}, null, &.{});
        _ = f.pass(&s, plan);
        while (rows.write.step(r)) {}
        compressed_disk_bytes = r.held();
        try t.expect(compressed_disk_bytes < raw_expected);
        try t.expect(raw_expected * 100 >= compressed_disk_bytes * 145);
    }

    // Write a second conversation with compress = false (legacy uncompressed format) in the same directory.
    {
        var f: KvFake = .{ .gpa = a, .prompt = p2 };
        const r = try rows.Rows.open(a, f.snapshots(), .{
            .sync_writes = true,
            .root = dir,
            .identity = 41,
            .cap = 1 << 30,
            .floor = 0,
            .daily = 1 << 30,
            .compress = false,
        });
        defer r.deinit();
        var s = pc.Store.init(a, f.snapshots(), rules, 1 << 28);
        defer s.deinit();
        s.disk = r;
        const plan = try s.begin(tmp, p2, 512, &.{}, &.{}, null, &.{});
        _ = f.pass(&s, plan);
        while (rows.write.step(r)) {}
    }

    // Reopen with default-off compression and verify both compressed and raw files still restore bit-exact.
    {
        var f: KvFake = .{ .gpa = a };
        const r = try rows.Rows.open(a, f.snapshots(), .{
            .sync_writes = true,
            .root = dir,
            .identity = 41,
            .cap = 1 << 30,
            .floor = 0,
            .daily = 1 << 30,
        });
        defer r.deinit();
        r.read_cache.configured = true;
        r.read_cache.floor_bytes = 64;
        r.read_cache.test_gauge = struct {
            fn avail() ?u64 {
                return 1 << 30;
            }
        }.avail;
        var s = pc.Store.init(a, f.snapshots(), rules, 1 << 28);
        defer s.deinit();
        s.disk = r;

        f.prompt = p1;
        const hit1 = try s.begin(tmp, p1, 512, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 512), hit1.from);
        _ = f.pass(&s, hit1);
        try t.expect(f.restored_ok);
        try t.expect(r.read_cache.raw_bytes > 0);
        try t.expectEqual(r.read_cache.raw_bytes, r.read_cache.stored_bytes);

        f.prompt = p2;
        const hit2 = try s.begin(tmp, p2, 512, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 512), hit2.from);
        _ = f.pass(&s, hit2);
        try t.expect(f.restored_ok);

        // Corrupt every RAM read_cache entry and confirm fail-closed eviction + clean SSD fallback.
        var it = r.read_cache.entries.valueIterator();
        while (it.next()) |cached_entry| cached_entry.stored.data[0] ^= 0xff;
        s.clear();
        s.disk = r;
        f.prompt = p1;
        const hit3 = try s.begin(tmp, p1, 512, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 512), hit3.from);
        try t.expect(r.read_cache.corrupt_evictions >= 1);
        _ = f.pass(&s, hit3);
        try t.expect(f.restored_ok);

        // Corrupt every compressed .blk file on disk and confirm fail-closed miss + state eviction.
        var blk_it = r.blocks.keyIterator();
        while (blk_it.next()) |stem| {
            var path_buf: [1200]u8 = undefined;
            const blk_path = try rows.file.path(&path_buf, r.dir, &rows.chain.hex(stem.*), ".blk", false);
            const fd = platform.c.open(blk_path, .{ .ACCMODE = .RDWR }, @as(platform.c.mode_t, 0));
            try t.expect(fd >= 0);
            defer _ = platform.c.close(fd);
            var byte: [1]u8 = undefined;
            try t.expectEqual(@as(isize, 1), platform.c.pread(fd, &byte, 1, 12));
            byte[0] ^= 0x55;
            try t.expectEqual(@as(isize, 1), platform.c.pwrite(fd, &byte, 1, 12));
        }
        r.read_cache.clear(a);
        s.clear();
        s.disk = r;
        f.prompt = p1;
        const miss_after_corrupt = try s.begin(tmp, p1, 512, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 0), miss_after_corrupt.from);
        try t.expect(r.counts.failed >= 1);
        _ = f.pass(&s, miss_after_corrupt);
        try t.expect(f.restored_ok);
    }
}

test "prompt_cache_compress: async sliced NVMe write and background prefetch restore compressed KV bit-exact" {
    const a = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    var dir_buf: [160]u8 = undefined;
    const base = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
    const root = try std.fmt.bufPrint(&dir_buf, "{s}/tf-pcc-async-{d}", .{ base, platform.c.getpid() });
    rmTree(root);
    defer rmTree(root);
    const rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 1 };
    const p1 = try tmp.alloc(u32, 600);
    for (p1, 0..) |*tok, i| tok.* = @intCast(5000 + i);
    const raw_expected: u64 = 16 + 512 * 256;
    var f: KvFake = .{ .gpa = a, .prompt = p1 };
    const r = try rows.Rows.open(a, f.snapshots(), .{
        .root = root,
        .identity = 91,
        .cap = 1 << 28,
        .floor = 0,
        .daily = 1 << 30,
        .sync_writes = false,
        .compress = true,
    });
    defer r.deinit();
    var s = pc.Store.init(a, f.snapshots(), rules, 1 << 28);
    defer s.deinit();
    s.disk = r;
    const plan = try s.begin(tmp, p1, 512, &.{}, &.{}, null, &.{});
    _ = f.pass(&s, plan);
    const deadline = @import("rows_test_wait.zig").deadline();
    while (r.states.items.len == 0) {
        if (rows.write.nowNs() >= deadline) return error.WriterTimedOut;
        if (rows.write.ready(r)) _ = rows.write.step(r) else rows.write.io.nap();
    }
    try t.expect(r.held() * 100 <= raw_expected * 75);

    s.clear();
    s.disk = r;
    const prefetch = @import("rows_prefetch.zig");
    const pf = try prefetch.make(r, t.io, .{ .reads = 2 });
    const st_name = pf.start(r, 0) orelse return error.NotReadAhead;
    while (pf.pending(st_name)) {
        if (rows.write.nowNs() >= deadline) return error.WaitTimedOut;
        rows.write.io.nap();
    }
    f.prompt = p1;
    const hit = try s.begin(tmp, p1, 512, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 512), hit.from);
    _ = f.pass(&s, hit);
    try t.expect(f.restored_ok);
    try t.expectEqual(@as(u64, 1), pf.counts.used);
}

test "prompt_cache_compress: auto dtype encodes the 16-bit winner once when the fp32 trial loses" {
    const a = t.allocator;
    const size = 64 * 1024;
    const raw = try a.alloc(u8, size);
    defer a.free(raw);
    var rng: Rng = .{ .state = 0x5eed_c0de };
    // Mixing uniform words into a bf16 band puts the 16-bit arm in the 85..100% band: fp32 trial fires and loses.
    for (0..size / 2) |i| {
        const w: u16 = if (rng.next() % 3 == 0) @truncate(rng.next()) else 0x3d00 | @as(u16, @truncate(rng.next()));
        std.mem.writeInt(u16, raw[2 * i ..][0..2], w, .little);
    }
    comp.page_encodes = 0;
    const encoded = (try comp.encodeCompressed(a, raw, .auto)).?;
    defer a.free(encoded);
    try t.expectEqual(@as(usize, 3), comp.page_encodes);
    const decoded = try a.alloc(u8, size);
    defer a.free(decoded);
    try t.expectEqual(size, try comp.decodeInto(encoded, decoded));
    try t.expectEqualSlices(u8, raw, decoded);
}
