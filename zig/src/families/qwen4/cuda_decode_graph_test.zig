//! Host unit tests for Qwen4 CUDA decode and multi-row verify graph keys, bucketing, draw safety, and reclaim.
const std = @import("std");
const cfg = @import("config.zig");
const dg = @import("cuda_decode_graph.zig");
const bucketStart = dg.bucketStart;
const bucketStartRows = dg.bucketStartRows;
const keyFor = dg.keyFor;
const keyForRows = dg.keyForRows;
const projMode = dg.projMode;
const syncLogitsOffset = dg.syncLogitsOffset;
const pruneLogitsOffsets = dg.pruneLogitsOffsets;
const encodeNonGreedyDraw = dg.encodeNonGreedyDraw;

test "Qwen4 CUDA: M=1 decode graph bucket keys and zero-copy state ping-pong parity" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), bucketStart(0, 65536, 512, 4));
    try t.expectEqual(@as(usize, 2050), bucketStart(2050, 65536, 512, 4));
    try t.expectEqual(@as(usize, 3071), bucketStart(2051, 65536, 512, 4));
    try t.expectEqual(@as(usize, 3071), bucketStart(3071, 65536, 512, 4));
    try t.expectEqual(@as(usize, 4095), bucketStart(3072, 65536, 512, 4));
    try t.expectEqual(@as(usize, 65535), bucketStart(65535, 65536, 512, 4));

    const k0 = keyFor(0x1000, 0, 10, 65536, 512, 4, 0x3000, 0, 0x2000, 16);
    const k1 = keyFor(0x1000, 0, 500, 65536, 512, 4, 0x3000, 0, 0x2000, 16);
    try t.expectEqual(k0, k1);
    const k_p1 = keyFor(0x1000, 1, 500, 65536, 512, 4, 0x3000, 0, 0x2000, 16);
    try t.expect(!std.meta.eql(k0, k_p1));
    const k_scr = keyFor(0x1000, 0, 10, 65536, 512, 4, 0x4000, 0, 0x2000, 16);
    try t.expect(!std.meta.eql(k0, k_scr));
    const ks0 = keyFor(0x1000, 0, 2051, 65536, 512, 4, 0x3000, 0, 0x2000, 16);
    const ks1 = keyFor(0x1000, 0, 3071, 65536, 512, 4, 0x3000, 0, 0x2000, 16);
    try t.expectEqual(ks0, ks1);
    try t.expectEqual(@as(u8, 1), ks0.sparse);
    try t.expectEqual(@as(u32, 768), ks0.score_stride);

    // 256K QSA geometry with >= 256 chunks must not overflow GraphKey.chunks.
    const k256 = keyFor(0x1000, 0, 130560, 262144, 32768, 4, 0x3000, 0, 0x2000, 0);
    try t.expectEqual(@as(u32, 256), k256.chunks);
    const k512 = keyFor(0x1000, 0, 262143, 262144, 65536, 4, 0x3000, 0, 0x2000, 0);
    try t.expectEqual(@as(u32, 512), k512.chunks);
    try t.expect(!std.meta.eql(k256, k512));

    const DummyB = struct {
        pub const Buffer = usize;
        copies: usize = 0,
        pub fn allocationBytes(n: usize) !u64 {
            return n;
        }
        pub fn allocate(_: *@This(), _: usize) !Buffer {
            return 1;
        }
        pub fn zero(_: *@This(), _: Buffer, _: usize, _: usize) !void {}
        pub fn copy(self: *@This(), _: Buffer, _: usize, _: Buffer, _: usize, _: usize) !void {
            self.copies += 1;
        }
        pub fn drain(_: *@This()) !void {}
        pub fn release(_: *@This(), _: Buffer) void {}
    };
    var prob: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/tiny-dense.json"), &prob);
    defer c.deinit();
    var b: DummyB = .{};
    var st = try @import("state.zig").State(DummyB).open(t.allocator, &b, &c, 64, 16, std.math.maxInt(u64));
    defer st.close() catch unreachable;
    try st.reset();
    const base_off = st.currentOffset();
    try st.beginInPlace();
    try t.expectEqual(@as(usize, 0), b.copies);
    for (0..st.layers()) |li| try st.captured(li);
    try st.advanced(&.{1});
    try st.keep(1);
    try t.expectEqual(@as(usize, 0), b.copies);
    try t.expectEqual(@as(u1, 1), st.parityBit());
    try t.expectEqual(base_off + 2 * st.layout.state_bytes, st.currentOffset());
    try st.beginInPlace();
    try st.abort();
    try t.expectEqual(@as(u1, 1), st.parityBit());
    try t.expectEqual(@as(usize, 0), b.copies);
    try st.begin(2);
    try t.expectEqual(@as(u1, 0), st.parityBit());
    try t.expectEqual(@as(usize, 2), b.copies);
}

test "Qwen4 CUDA: non-greedy decode graph draw preserves raw slot.last across mutating callback" {
    const t = std.testing;
    const MemB = struct {
        pub const Buffer = []u8;
        a: std.mem.Allocator,
        pub fn allocationBytes(n: usize) !u64 {
            return n;
        }
        pub fn allocate(self: *@This(), n: usize) !Buffer {
            const buf = try self.a.alloc(u8, n);
            @memset(buf, 0);
            return buf;
        }
        pub fn copy(_: *@This(), dst: Buffer, dst_off: usize, src: Buffer, src_off: usize, n: usize) !void {
            @memcpy(dst[dst_off..][0..n], src[src_off..][0..n]);
        }
        pub fn release(self: *@This(), buf: Buffer) void {
            self.a.free(buf);
        }
    };
    const Arena = @import("arena.zig").Arena(MemB);
    var b: MemB = .{ .a = t.allocator };
    var scratch = try Arena.open(&b, 64, 64);
    defer scratch.releaseDrained();
    const last = try b.allocate(16);
    defer b.release(last);
    std.mem.writeInt(u16, last[0..2], 0x4000, .little);
    std.mem.writeInt(u16, last[2..4], 0x3f80, .little);

    const FakeGpu = struct {};
    const FakeEngine = struct {
        c: struct { vocab: usize = 8 } = .{},
        plan: struct { last_logits: usize = 16 } = .{},
        backend: *MemB,
        scratch: *Arena,
        gpu: FakeGpu = .{},
    };
    var eng: FakeEngine = .{ .backend = &b, .scratch = &scratch };
    var slot = .{ .last = last };
    const MutDraw = struct {
        saw: u16 = 0,
        pub fn encode(self: *@This(), _: *FakeGpu, logits: Arena.Tensor, _: []const u8) !void {
            self.saw = std.mem.readInt(u16, logits.buffer[logits.offset..][0..2], .little);
            std.mem.writeInt(u16, logits.buffer[logits.offset..][0..2], 0xff80, .little);
        }
    };
    var draw: MutDraw = .{};
    const items = [_]u8{0};
    try encodeNonGreedyDraw(&eng, &slot, &items, &draw);
    try t.expectEqual(@as(u16, 0x4000), draw.saw);
    try t.expectEqual(@as(u16, 0x4000), std.mem.readInt(u16, slot.last[0..2], .little));
    try t.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, slot.last[2..4], .little));
}

test "Qwen4 CUDA: idle reclaim clears cached decode graphs before freeing scratch" {
    const t = std.testing;
    const FakeBackend = struct {
        pub const Buffer = u64;
        next_ptr: u64 = 0x1000,
        released: usize = 0,
        pub fn drain(_: *@This()) !void {}
        pub fn allocate(self: *@This(), _: usize) !Buffer {
            const p = self.next_ptr;
            self.next_ptr += 0x1000;
            return p;
        }
        pub fn release(self: *@This(), _: Buffer) void {
            self.released += 1;
        }
    };
    const FakeState = struct {
        released: bool = false,
        pub fn isReleased(self: *const @This()) bool {
            return self.released;
        }
        pub fn releaseIdleDrained(self: *@This()) void {
            self.released = true;
        }
        pub fn restoreIdle(self: *@This()) !void {
            self.released = false;
        }
    };
    const FakeSlot = struct {
        leased: bool = false,
        has_logits: bool = false,
        rows: ?u64 = null,
        rows_end: usize = 0,
        last: u64 = 0x500,
        state: FakeState = .{},
    };
    const FakeGpu = struct {
        cleared: usize = 0,
        pub fn clearDecodeGraphDrained(self: *@This()) void {
            self.cleared += 1;
        }
    };
    const FakeEngine = struct {
        backend: *FakeBackend,
        gpu: FakeGpu = .{},
        scratch: @import("arena.zig").Arena(FakeBackend),
        slots: []FakeSlot,
        created: usize,
        features: bool = false,
        plan: struct { last_logits: usize = 16 } = .{},
        pub fn healthy(_: *const @This()) bool {
            return true;
        }
        pub fn featureRows(_: *const @This()) usize {
            return 0;
        }
        pub fn featureRowBytes(_: *const @This()) usize {
            return 0;
        }
    };
    var b: FakeBackend = .{};
    var slots = [_]FakeSlot{.{}};
    var e: FakeEngine = .{
        .backend = &b,
        .scratch = .{ .backend = &b, .buffer = try b.allocate(64), .capacity = 64 },
        .slots = &slots,
        .created = 1,
    };
    const p0 = e.scratch.buffer;
    try @import("idle_buffers.zig").reclaim(&e, false);
    try t.expectEqual(@as(usize, 1), e.gpu.cleared);
    try @import("idle_buffers.zig").restore(&e, &slots[0]);
    const p1 = e.scratch.buffer;
    try t.expect(p1 != p0);
    const k0 = keyFor(0x1000, 0, 10, 65536, 512, 4, p0, 0, 0x2000, 0);
    const k1 = keyFor(0x1000, 0, 10, 65536, 512, 4, p1, 0, 0x2000, 0);
    try t.expect(!std.meta.eql(k0, k1));
    e.scratch.releaseDrained();
}

test "Qwen4 CUDA: multi-row verify graph bucketStartRows and keyForRows isolate rows and taps" {
    const t = std.testing;
    // Dense range (live <= 2051): bucketStartRows preserves base_pos; sparse aligns live to 1024.
    try t.expectEqual(@as(usize, 0), bucketStartRows(0, 8, 65536, 512, 4));
    try t.expectEqual(@as(usize, 2043), bucketStartRows(2043, 8, 65536, 512, 4));
    try t.expectEqual(@as(usize, 3064), bucketStartRows(2044, 8, 65536, 512, 4));
    try t.expectEqual(@as(usize, 3064), bucketStartRows(3064, 8, 65536, 512, 4));
    try t.expectEqual(@as(usize, 4088), bucketStartRows(3065, 8, 65536, 512, 4));
    try t.expectEqual(@as(usize, 65528), bucketStartRows(65528, 8, 65536, 512, 4));

    const kr1 = keyForRows(0x1000, 0, 1, 10, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 0, false, 0);
    const kr8 = keyForRows(0x1000, 0, 8, 10, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 0, false, 0);
    const kr8_same_bucket = keyForRows(0x1000, 0, 8, 490, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 0, false, 0);
    const kr8_taps = keyForRows(0x1000, 0, 8, 10, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 5, false, 0);
    const kr8_p1 = keyForRows(0x1000, 1, 8, 10, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 5, false, 0);
    try t.expect(!std.meta.eql(kr1, kr8));
    try t.expectEqual(kr8, kr8_same_bucket);
    try t.expect(!std.meta.eql(kr8, kr8_taps));
    try t.expect(!std.meta.eql(kr8_taps, kr8_p1));
    try t.expectEqual(@as(u8, 8), kr8_taps.rows);
    try t.expectEqual(@as(u8, 5), kr8_taps.taps);

    const ksp_a = keyForRows(0x1000, 0, 8, 2044, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 5, false, 0);
    const ksp_b = keyForRows(0x1000, 0, 8, 3064, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 5, false, 0);
    try t.expectEqual(ksp_a, ksp_b);
    try t.expectEqual(@as(u8, 1), ksp_a.sparse);
    try t.expectEqual(@as(u32, 768), ksp_a.score_stride);
}

test "Qwen4 CUDA: verify graph keys isolate projection and UTQ verify modes" {
    const t = std.testing;
    const m00 = projMode(false, false);
    const m10 = projMode(true, false);
    const m01 = projMode(false, true);
    const m11 = projMode(true, true);
    const keys = [_]dg.Key{
        keyForRows(0x1000, 0, 8, 10, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 5, false, m00),
        keyForRows(0x1000, 0, 8, 10, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 5, false, m10),
        keyForRows(0x1000, 0, 8, 10, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 5, false, m01),
        keyForRows(0x1000, 0, 8, 10, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 5, false, m11),
    };
    for (keys, 0..) |ka, i| {
        for (keys[i + 1 ..]) |kb| try t.expect(!std.meta.eql(ka, kb));
    }
}

test "Qwen4 CUDA: logits_offsets tracks cached executable lifecycle across eager, eviction, refresh, and clear" {
    const t = std.testing;
    const Held = struct { key: dg.Key, used: u64 };
    var held: std.AutoHashMapUnmanaged(dg.Key, Held) = .empty;
    defer held.deinit(t.allocator);
    var offsets: std.AutoHashMapUnmanaged(dg.Key, usize) = .empty;
    defer offsets.deinit(t.allocator);

    // Eager-only passes (not in held_map) must never grow logits_offsets.
    for (0..200) |i| {
        const k = keyForRows(0x1000 + i * 16, 0, 4, 10, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 5, false, projMode(true, false));
        try syncLogitsOffset(t.allocator, &offsets, &held, k, 128 + i);
        try t.expectEqual(@as(usize, 0), offsets.count());
    }

    // Populate up to 64 cached entries, simulate shed() of oldest 16, and verify offsets stays bounded <= 64.
    for (0..128) |i| {
        var k = keyForRows(0x1000 + i * 16, 0, 4, 10, 65536, 512, 4, 0x3000, 0x2000, 0, 0, 5, false, projMode(true, false));
        if (held.count() >= 64) {
            for (0..16) |_| {
                var oldest: ?dg.Key = null;
                var min_used: u64 = std.math.maxInt(u64);
                var it = held.iterator();
                while (it.next()) |e| if (e.value_ptr.used < min_used) {
                    min_used = e.value_ptr.used;
                    oldest = e.key_ptr.*;
                };
                _ = held.remove(oldest.?);
            }
        }
        var slot = k;
        slot.moving = 0;
        try held.put(t.allocator, slot, .{ .key = k, .used = i + 1 });
        try syncLogitsOffset(t.allocator, &offsets, &held, k, 4096 + i * 64);
        try t.expectEqual(held.count(), offsets.count());
        try t.expect(offsets.count() <= 64);
        try t.expectEqual(@as(?usize, 4096 + i * 64), offsets.get(k));
        // Refresh with updated moving field replaces the previous key entry cleanly.
        const old_k = k;
        k.moving = 99;
        held.getPtr(slot).?.key = k;
        try syncLogitsOffset(t.allocator, &offsets, &held, k, 8192 + i * 64);
        try t.expect(offsets.get(old_k) == null);
        try t.expectEqual(@as(?usize, 8192 + i * 64), offsets.get(k));
        try t.expectEqual(held.count(), offsets.count());
    }

    // Clear (clearOn / clearDecodeGraphDrained) drops all cached offsets.
    held.clearRetainingCapacity();
    pruneLogitsOffsets(&offsets, &held);
    try t.expectEqual(@as(usize, 0), offsets.count());
}

test "Qwen4 CUDA: graph PLE staging cap matches Staging.plan and TF_QWEN4_PLE_STAGING_BYTES" {
    const t = std.testing;
    const ple_rows = @import("cuda_ple_rows.zig");
    const MockC = struct {
        pub const copy_source = struct {
            pub const Stage = struct {
                pub const Buffer = struct { bytes: []u8 };
                pub const minimum_capacity: usize = 4096;
                buf: ?Buffer = null,
                pub fn deinit(s: *@This()) void {
                    s.buf = null;
                }
            };
        };
    };
    const S = ple_rows.Staging(MockC);
    const cases = [_]struct { limit: usize, dim: usize, want: usize }{
        .{ .limit = 4096, .dim = 2048, .want = 1 },
        .{ .limit = 8192, .dim = 2048, .want = 1 },
        .{ .limit = 16384, .dim = 2048, .want = 2 },
        .{ .limit = 32768, .dim = 2048, .want = 4 },
        .{ .limit = 65536, .dim = 2048, .want = 8 },
        .{ .limit = 8 << 20, .dim = 2048, .want = 1024 },
        .{ .limit = 8192, .dim = 4096, .want = 1 },
        .{ .limit = 16384, .dim = 4096, .want = 1 },
        .{ .limit = 32768, .dim = 4096, .want = 2 },
    };
    for (cases) |c| {
        try t.expectEqual(c.want, dg.pleStagingRows(c.limit, c.dim));
        const st: S = .{ .limit = c.limit };
        const p = try st.plan(c.dim * @sizeOf(u16));
        try t.expectEqual(c.want, p.rows);
    }
    try t.expectEqual(@as(usize, 0), dg.pleStagingRows(2048, 2048));
    try t.expectEqual(@as(usize, 0), dg.pleStagingRows(4096, 0));
    try t.expectEqual(@as(usize, 0), dg.pleStagingRows(4096, std.math.maxInt(usize)));

    var measured: S = .{};
    var first: [4096]u8 = undefined;
    var second: [8192]u8 = undefined;
    measured.slots[0].buf = .{ .bytes = &first };
    measured.observe();
    try t.expectEqual(@as(usize, first.len), measured.highWater());
    measured.slots[1].buf = .{ .bytes = &second };
    measured.observe();
    try t.expectEqual(@as(usize, first.len + second.len), measured.highWater());
}

test "Qwen4 CUDA: per-width decode graph stats track captures, updates, and replays across w=1..8" {
    const t = std.testing;
    var empty: dg.WidthStats = .{};
    var buf: [256]u8 = undefined;
    try t.expectEqualStrings("", empty.format(&buf));

    // Distinct per-width captures, updates, and replays catch any width-index or field swap.
    var stats: dg.WidthStats = .{};
    for (1..dg.max_rows + 1) |w| stats.add(w, w * 2, w * 3, w * 10);
    stats.add(3, 1, 1, 5);
    stats.add(0, 9, 9, 9);
    stats.add(dg.max_rows + 1, 9, 9, 9);
    try t.expectEqualStrings(
        " w1=2/3/10 w2=4/6/20 w3=7/10/35 w4=8/12/40 w5=10/15/50 w6=12/18/60 w7=14/21/70 w8=16/24/80",
        stats.format(&buf),
    );

    var sparse: dg.WidthStats = .{};
    sparse.add(2, 3, 1, 14);
    sparse.add(8, 2, 0, 29);
    try t.expectEqualStrings(" w2=3/1/14 w8=2/0/29", sparse.format(&buf));
}

test "Qwen4 CUDA: pleStagingFits and canRunGraph decline widths above TF_QWEN4_PLE_STAGING_BYTES" {
    const t = std.testing;
    const Cfg = struct { hidden: usize = 2048, streams: usize = 4, ple_count: usize = 1, ple_dim: usize = 2048 };
    const NoFieldGpu = struct { c: *const Cfg };
    const VoidStageGpu = struct { c: *const Cfg, ple_staging: void = {} };
    const FakeGpu = struct {
        pub const kind: @import("native_admission.zig").Backend = .cuda;
        pub const has_decode_graph = true;
        c: *const Cfg,
        hc_opt: struct { embed_bcast: ?u32 = 1 } = .{},
        profile: ?u32 = null,
        prompt_active: bool = false,
        ple_staging: struct { limit: usize },
    };
    const FakeSlot = struct { state: struct { vision: ?u32 = null } = .{} };
    const FakeEngine = struct {
        gpu: FakeGpu,
        c: Cfg,
        plan: struct { rows: usize = 8 } = .{},
        trace: ?u32 = null,
        loop4hc: ?u32 = null,
        hc_cascade: ?u32 = null,
        features: bool = false,
        ok: bool = true,
        pub fn healthy(self: *const @This()) bool {
            return self.ok;
        }
    };

    const base_cfg: Cfg = .{};
    const no_field: NoFieldGpu = .{ .c = &base_cfg };
    const void_stage: VoidStageGpu = .{ .c = &base_cfg };
    for (1..dg.max_rows + 1) |rows| {
        try t.expect(!dg.pleStagingFits(&no_field, rows));
        try t.expect(!dg.pleStagingFits(&void_stage, rows));
    }

    // Limit 4096 (1 slot x 1 row) fits w=1 only; limit 32768 (2 slots x 4 rows) fits w=1..4 only.
    const cap_cases = [_]struct { limit: usize, max_fit: usize }{
        .{ .limit = 2048, .max_fit = 0 },
        .{ .limit = 4096, .max_fit = 1 },
        .{ .limit = 8192, .max_fit = 1 },
        .{ .limit = 16384, .max_fit = 2 },
        .{ .limit = 32768, .max_fit = 4 },
        .{ .limit = 65536, .max_fit = 8 },
    };
    var slot: FakeSlot = .{};
    var eng: FakeEngine = .{ .c = base_cfg, .gpu = .{ .c = &base_cfg, .ple_staging = .{ .limit = 4096 } } };
    eng.gpu.c = &eng.c;
    for (cap_cases) |cc| {
        eng.gpu.ple_staging.limit = cc.limit;
        for (1..dg.max_rows + 1) |rows| {
            const want = rows <= cc.max_fit;
            try t.expectEqual(want, dg.pleStagingFits(&eng.gpu, rows));
            try t.expectEqual(want, try dg.canRunGraph(&eng, &slot, rows, true));
        }
        try t.expectEqual(1 <= cc.max_fit, try dg.canRunGraph(&eng, &slot, 1, false));
    }

    // Out-of-range widths, prompt_active, features on M=1, and unhealthy engine fail or decline cleanly.
    eng.gpu.ple_staging.limit = 65536;
    try t.expect(!try dg.canRunGraph(&eng, &slot, 0, true));
    try t.expect(!try dg.canRunGraph(&eng, &slot, dg.max_rows + 1, true));
    eng.gpu.prompt_active = true;
    try t.expect(!try dg.canRunGraph(&eng, &slot, 4, true));
    eng.gpu.prompt_active = false;
    eng.features = true;
    try t.expect(!try dg.canRunGraph(&eng, &slot, 1, false));
    try t.expect(try dg.canRunGraph(&eng, &slot, 4, true));
    eng.ok = false;
    try t.expectError(error.Qwen4EngineFailed, dg.canRunGraph(&eng, &slot, 4, true));
    eng.ok = true;

    // Legacy optional vision blocks the graph gate.
    slot.state.vision = 1;
    try t.expect(!try dg.canRunGraph(&eng, &slot, 4, true));
    slot.state.vision = null;

    // Split frame-rotation states exposing `hasFrameRotation()` and `visionValue()` also refuse cleanly.
    const RotatedSlot = struct {
        state: struct {
            vision: enum { none, payload, rotated } = .none,
            has_vision: ?u32 = null,
            pub fn hasFrameRotation(s: *const @This()) bool {
                return s.vision == .rotated;
            }
            pub fn visionValue(s: *const @This()) ?u32 {
                return s.has_vision;
            }
        } = .{},
    };
    var rot: RotatedSlot = .{};
    try t.expect(try dg.canRunGraph(&eng, &rot, 4, true));
    rot.state.vision = .rotated;
    try t.expect(!try dg.canRunGraph(&eng, &rot, 4, true));
    rot.state.vision = .payload;
    rot.state.has_vision = 7;
    try t.expect(!try dg.canRunGraph(&eng, &rot, 4, true));
    rot.state.vision = .none;
    rot.state.has_vision = null;
    try t.expect(try dg.canRunGraph(&eng, &rot, 4, true));

    // Non-PLE models (ple_count == 0) bypass the PLE staging budget gate cleanly.
    eng.c.ple_count = 0;
    eng.gpu.ple_staging.limit = 0;
    try t.expect(try dg.canRunGraph(&eng, &slot, 8, true));
    eng.features = false;
    try t.expect(try dg.canRunGraph(&eng, &slot, 1, false));
}
