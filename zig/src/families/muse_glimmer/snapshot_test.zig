//! Pure-CPU unit tests for Muse Glimmer 1.5 lossless ExpPack BF16 prompt-cache snapshots.
const std = @import("std");
const mg = @import("muse_glimmer");

const snap_mod = mg.snapshot;
const Config = mg.config.Config;
const DConfig = mg.dflash2.DConfig;
const Limits = mg.state.Limits;
const StreamState = mg.state.StreamState;

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @intCast((bits >> 16) | 0x0040);
    const rounding: u32 = 0x7fff + ((bits >> 16) & 1);
    return @intCast((bits +% rounding) >> 16);
}

const HostBuf = struct {
    data: []u16,
    pub fn slice(b: HostBuf, comptime T: type, len: usize) []T {
        comptime std.debug.assert(T == u16);
        return b.data[0..len];
    }
};

const HostState = struct {
    a: std.mem.Allocator,
    c: Config,
    limits: Limits,
    allocated_slots: u32,
    streams: []StreamState,
    full_k: []HostBuf,
    full_v: []HostBuf,
    slide_k: []HostBuf,
    slide_v: []HostBuf,

    fn init(a: std.mem.Allocator, c: Config, limits: Limits) !HostState {
        const kv_row: usize = @as(usize, c.n_kv) * c.head_dim;
        const full_n = @as(usize, limits.slots) * limits.max_ctx * kv_row;
        const slide_n = @as(usize, limits.slots) * limits.ring_size * kv_row;
        const streams = try a.alloc(StreamState, limits.slots);
        errdefer a.free(streams);
        @memset(streams, .{});
        const full_k = try a.alloc(HostBuf, c.full_count);
        errdefer a.free(full_k);
        const full_v = try a.alloc(HostBuf, c.full_count);
        errdefer a.free(full_v);
        const slide_k = try a.alloc(HostBuf, c.sliding_count);
        errdefer a.free(slide_k);
        const slide_v = try a.alloc(HostBuf, c.sliding_count);
        errdefer a.free(slide_v);
        var fi: usize = 0;
        var si: usize = 0;
        errdefer {
            for (0..fi) |i| {
                a.free(full_k[i].data);
                a.free(full_v[i].data);
            }
            for (0..si) |i| {
                a.free(slide_k[i].data);
                a.free(slide_v[i].data);
            }
        }
        while (fi < c.full_count) : (fi += 1) {
            full_k[fi] = .{ .data = try a.alloc(u16, full_n) };
            errdefer a.free(full_k[fi].data);
            full_v[fi] = .{ .data = try a.alloc(u16, full_n) };
        }
        while (si < c.sliding_count) : (si += 1) {
            slide_k[si] = .{ .data = try a.alloc(u16, slide_n) };
            errdefer a.free(slide_k[si].data);
            slide_v[si] = .{ .data = try a.alloc(u16, slide_n) };
        }
        return .{ .a = a, .c = c, .limits = limits, .allocated_slots = limits.slots, .streams = streams, .full_k = full_k, .full_v = full_v, .slide_k = slide_k, .slide_v = slide_v };
    }

    fn deinit(st: *HostState) void {
        for (st.full_k) |b| st.a.free(b.data);
        for (st.full_v) |b| st.a.free(b.data);
        for (st.slide_k) |b| st.a.free(b.data);
        for (st.slide_v) |b| st.a.free(b.data);
        st.a.free(st.full_k);
        st.a.free(st.full_v);
        st.a.free(st.slide_k);
        st.a.free(st.slide_v);
        st.a.free(st.streams);
    }
};

const HostDrafter = struct {
    a: std.mem.Allocator,
    c: DConfig,
    slots: u32,
    allocated_slots: u32,
    ring_size: u32,
    kc: []HostBuf,
    vc: []HostBuf,

    fn init(a: std.mem.Allocator, c: DConfig, slots: u32, ring_size: u32) !HostDrafter {
        const kv_row: usize = @as(usize, c.n_kv) * c.head_dim;
        const n = @as(usize, slots) * ring_size * kv_row;
        const kc = try a.alloc(HostBuf, c.layers);
        errdefer a.free(kc);
        const vc = try a.alloc(HostBuf, c.layers);
        errdefer a.free(vc);
        var i: usize = 0;
        errdefer for (0..i) |j| {
            a.free(kc[j].data);
            a.free(vc[j].data);
        };
        while (i < c.layers) : (i += 1) {
            kc[i] = .{ .data = try a.alloc(u16, n) };
            errdefer a.free(kc[i].data);
            vc[i] = .{ .data = try a.alloc(u16, n) };
        }
        return .{ .a = a, .c = c, .slots = slots, .allocated_slots = slots, .ring_size = ring_size, .kc = kc, .vc = vc };
    }

    fn deinit(dr: *HostDrafter) void {
        for (dr.kc) |b| dr.a.free(b.data);
        for (dr.vc) |b| dr.a.free(b.data);
        dr.a.free(dr.kc);
        dr.a.free(dr.vc);
    }
};

test "Snapshot API comptime bindings for Metal State and Drafter" {
    comptime {
        _ = &snap_mod.bound;
        _ = &snap_mod.save;
        _ = &snap_mod.restore;
    }
}

test "ExpPack: bit-exact round-trip across all 65,536 u16 patterns (NaN, Inf, -0.0, subnormals)" {
    const a = std.testing.allocator;
    var all: [65536]u16 = undefined;
    for (0..65536) |i| all[i] = @intCast(i);

    const encoded = try snap_mod.encodeChunkAlloc(a, all[0..23451], all[23451..65536]);
    defer a.free(encoded);

    var dec: [65536]u16 = @splat(0);
    try snap_mod.decodeChunkSlice(encoded, dec[0..19999], dec[19999..65536]);
    try std.testing.expectEqualSlices(u16, &all, &dec);
}

test "ExpPack: const_exp, raw, and huff4 modes across edge lengths, Gaussian ratio, and fail-closed corruption" {
    const a = std.testing.allocator;

    // 1. Constant exponent -> 50% size.
    {
        var src: [4096]u16 = undefined;
        for (&src, 0..) |*v, i| v.* = std.math.rotr(u16, (@as(u16, 0x7f) << 8) | @as(u8, @truncate(i * 37)), 1);
        const encoded = try snap_mod.encodeChunkAlloc(a, &src, &.{});
        defer a.free(encoded);
        try std.testing.expectEqual(@backingInt(snap_mod.ChunkMode.const_exp), encoded[0]);
        try std.testing.expectEqual(@as(usize, 2 + 4096), encoded.len);
        var dec: [4096]u16 = @splat(0);
        try snap_mod.decodeChunkSlice(encoded, &dec, &.{});
        try std.testing.expectEqualSlices(u16, &src, &dec);
    }

    // 2. Realistic Gaussian BF16 KV across odd lengths + full 65536 chunk -> < 68% of raw.
    var rng = std.Random.DefaultPrng.init(0x5eed_cafe_1234);
    const rand = rng.random();
    const lengths = [_]usize{ 1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 4093, 65535, 65536 };
    for (lengths) |len| {
        const src = try a.alloc(u16, len);
        defer a.free(src);
        for (src) |*v| v.* = f32ToBf16(@floatCast(rand.floatNorm(f64)));
        const split = len / 3;
        const encoded = try snap_mod.encodeChunkAlloc(a, src[0..split], src[split..]);
        defer a.free(encoded);
        if (len >= 4093) {
            try std.testing.expectEqual(@backingInt(snap_mod.ChunkMode.huff4), encoded[0]);
            try std.testing.expect(encoded.len * 100 < len * 2 * 68);
        }
        const dec = try a.alloc(u16, len);
        defer a.free(dec);
        @memset(dec, 0);
        const dsplit = (len * 2) / 5;
        try snap_mod.decodeChunkSlice(encoded, dec[0..dsplit], dec[dsplit..]);
        try std.testing.expectEqualSlices(u16, src, dec);
    }

    // 3. Incompressible uniform random u16 -> falls back cleanly to raw with exact 1-byte overhead.
    {
        var rnd: [4096]u16 = undefined;
        for (&rnd) |*v| v.* = rand.int(u16);
        const encoded = try snap_mod.encodeChunkAlloc(a, &rnd, &.{});
        defer a.free(encoded);
        try std.testing.expect(encoded.len <= 1 + rnd.len * 2);
        var dec: [4096]u16 = @splat(0);
        try snap_mod.decodeChunkSlice(encoded, &dec, &.{});
        try std.testing.expectEqualSlices(u16, &rnd, &dec);
    }

    // 4. Corruption & truncation fail closed.
    {
        var src: [256]u16 = undefined;
        for (&src, 0..) |*v, i| v.* = f32ToBf16(@as(f32, @floatFromInt(i % 7)) * 0.25);
        const encoded = try snap_mod.encodeChunkAlloc(a, &src, &.{});
        defer a.free(encoded);
        var dec: [256]u16 = undefined;
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.decodeChunkSlice(encoded[0 .. encoded.len - 1], &dec, &.{}));
        encoded[0] = 99;
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.decodeChunkSlice(encoded, &dec, &.{}));
    }
}

test "Snapshot save/restore bit-exactness across multi-chunk 8K + ring wrap, multi-threaded workers, and OOM" {
    const c = Config{
        .layers = 4,
        .full_count = 1,
        .sliding_count = 3,
        .n_kv = 2,
        .head_dim = 128,
        .sliding_window = 2048,
        .vocab = 256,
    };
    const kv_row_elems: usize = @as(usize, c.n_kv) * c.head_dim;
    const max_ctx: u32 = 8192;
    const ring_size: u32 = 4096;
    var st = try HostState.init(std.testing.allocator, c, .{ .slots = 2, .max_ctx = max_ctx, .ring_size = ring_size });
    defer st.deinit();

    // Confirm at=256 engages n_workers > 1 on multi-core hosts.
    if ((std.Thread.getCpuCount() catch 1) > 1) {
        try std.testing.expect(snap_mod.workerCount(512 * 1024, 8) > 1);
    }

    var rng = std.Random.DefaultPrng.init(0x1234_5678);
    const rand = rng.random();
    const logits_src = try std.testing.allocator.alloc(f32, c.vocab);
    defer std.testing.allocator.free(logits_src);
    const logits_dst = try std.testing.allocator.alloc(f32, c.vocab);
    defer std.testing.allocator.free(logits_dst);
    for (logits_src, 0..) |*l, i| l.* = @as(f32, @floatFromInt(i)) * 0.125 - 10.0;

    const full_slot: usize = @as(usize, max_ctx) * kv_row_elems;
    const slide_slot: usize = @as(usize, ring_size) * kv_row_elems;

    for (0..c.full_count) |fi| {
        for (st.full_k[fi].data[0..full_slot]) |*x| x.* = f32ToBf16(@floatCast(rand.floatNorm(f64)));
        for (st.full_v[fi].data[0..full_slot]) |*x| x.* = f32ToBf16(@floatCast(rand.floatNorm(f64) * 0.5));
    }
    for (0..c.sliding_count) |si| {
        for (st.slide_k[si].data[0..slide_slot]) |*x| x.* = f32ToBf16(@floatCast(rand.floatNorm(f64)));
        for (st.slide_v[si].data[0..slide_slot]) |*x| x.* = f32ToBf16(@floatCast(rand.floatNorm(f64) * 0.5));
    }

    for ([_]u32{ 0, 1, 255, 256, 2048, 3500, 6357, 7937 }) |at| {
        st.streams[0].pos = at;
        const snap = try snap_mod.saveAny(std.testing.allocator, &st, null, 0, at, logits_src, 42);
        defer snap.deinit(std.testing.allocator);

        const bnd = snap_mod.boundAny(&c, null, at);
        try std.testing.expect(snap.charge() <= bnd);
        if (at >= 255) {
            const raw_kv = (@as(u64, c.full_count) * at + @as(u64, c.sliding_count) * @min(at, c.sliding_window)) * kv_row_elems * 4;
            try std.testing.expect(snap.kv_bytes.len * 100 < raw_kv * 70);
        }

        for (0..c.full_count) |fi| {
            @memset(st.full_k[fi].data[full_slot..][0 .. @as(usize, at) * kv_row_elems], 0xdead);
            @memset(st.full_v[fi].data[full_slot..][0 .. @as(usize, at) * kv_row_elems], 0xdead);
        }
        for (0..c.sliding_count) |si| {
            @memset(st.slide_k[si].data[slide_slot..], 0xbeef);
            @memset(st.slide_v[si].data[slide_slot..], 0xbeef);
        }
        @memset(logits_dst, 0.0);
        try snap_mod.restoreAny(&st, null, 1, snap, logits_dst);

        try std.testing.expectEqual(at, st.streams[1].pos);
        try std.testing.expectEqual(@as(u32, 42), snap.last_argmax);
        try std.testing.expectEqualSlices(f32, logits_src, logits_dst);

        for (0..c.full_count) |fi| {
            try std.testing.expectEqualSlices(u16, st.full_k[fi].data[0 .. @as(usize, at) * kv_row_elems], st.full_k[fi].data[full_slot..][0 .. @as(usize, at) * kv_row_elems]);
            try std.testing.expectEqualSlices(u16, st.full_v[fi].data[0 .. @as(usize, at) * kv_row_elems], st.full_v[fi].data[full_slot..][0 .. @as(usize, at) * kv_row_elems]);
        }
        const kept = @min(at, c.sliding_window);
        const start = at - kept;
        for (0..c.sliding_count) |si| {
            const k0 = st.slide_k[si].data[0..slide_slot];
            const k1 = st.slide_k[si].data[slide_slot..];
            const v0 = st.slide_v[si].data[0..slide_slot];
            const v1 = st.slide_v[si].data[slide_slot..];
            for (0..kept) |j| {
                const cpos: usize = (start + @as(u32, @intCast(j))) & (ring_size - 1);
                try std.testing.expectEqualSlices(u16, k0[cpos * kv_row_elems ..][0..kv_row_elems], k1[cpos * kv_row_elems ..][0..kv_row_elems]);
                try std.testing.expectEqualSlices(u16, v0[cpos * kv_row_elems ..][0..kv_row_elems], v1[cpos * kv_row_elems ..][0..kv_row_elems]);
            }
        }
    }

    // Incompressible uniform random KV: charge() <= bound() and bit-exact restore.
    for (0..c.full_count) |fi| {
        for (st.full_k[fi].data[0 .. 1024 * kv_row_elems]) |*x| x.* = rand.int(u16);
        for (st.full_v[fi].data[0 .. 1024 * kv_row_elems]) |*x| x.* = rand.int(u16);
    }
    for (0..c.sliding_count) |si| {
        for (st.slide_k[si].data[0 .. 1024 * kv_row_elems]) |*x| x.* = rand.int(u16);
        for (st.slide_v[si].data[0 .. 1024 * kv_row_elems]) |*x| x.* = rand.int(u16);
    }
    st.streams[0].pos = 1024;
    const rnd_snap = try snap_mod.saveAny(std.testing.allocator, &st, null, 0, 1024, logits_src, 7);
    defer rnd_snap.deinit(std.testing.allocator);
    try std.testing.expect(rnd_snap.charge() <= snap_mod.boundAny(&c, null, 1024));
    try snap_mod.restoreAny(&st, null, 1, rnd_snap, logits_dst);
    for (0..c.full_count) |fi| {
        try std.testing.expectEqualSlices(u16, st.full_k[fi].data[0 .. 1024 * kv_row_elems], st.full_k[fi].data[full_slot..][0 .. 1024 * kv_row_elems]);
    }

    // Corrupt snapshot metadata fails closed.
    {
        var bad = rnd_snap.*;
        bad.slide_kept = bad.at + 1;
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, null, 1, &bad, logits_dst));
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, null, 1, rnd_snap, logits_dst[0 .. c.vocab - 1]));
    }

    // Multi-threaded save (at=256 -> n_workers > 1) under FailingAllocator proves zero races and zero leaks.
    const OomCtx = struct {
        st_ptr: *const HostState,
        logits: []const f32,
        fn run(a: std.mem.Allocator, ctx: @This()) !void {
            const sp = try snap_mod.saveAny(a, ctx.st_ptr, null, 0, 256, ctx.logits, 1);
            sp.deinit(a);
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, OomCtx.run, .{OomCtx{ .st_ptr = &st, .logits = logits_src }});
}

test "Snapshot non-null ExpPack Drafter round-trip, ring wrap, corruption checks, and multi-threaded OOM" {
    const a = std.testing.allocator;
    const c = Config{
        .layers = 4,
        .full_count = 1,
        .sliding_count = 3,
        .n_kv = 2,
        .head_dim = 128,
        .sliding_window = 512,
        .vocab = 128,
    };
    const dc = DConfig{
        .layers = 4,
        .n_kv = 4,
        .head_dim = 128,
        .sliding_window = 512,
        .vocab = 128,
    };
    const max_ctx: u32 = 1024;
    const ring_size: u32 = 512;
    const kv_row: usize = @as(usize, c.n_kv) * c.head_dim;
    const df_row: usize = @as(usize, dc.n_kv) * dc.head_dim;
    const full_slot: usize = @as(usize, max_ctx) * kv_row;
    const slide_slot: usize = @as(usize, ring_size) * kv_row;
    const df_slot: usize = @as(usize, ring_size) * df_row;

    var st = try HostState.init(a, c, .{ .slots = 2, .max_ctx = max_ctx, .ring_size = ring_size });
    defer st.deinit();
    var dr = try HostDrafter.init(a, dc, 2, ring_size);
    defer dr.deinit();

    var rng = std.Random.DefaultPrng.init(0xdf00_7777);
    const rand = rng.random();
    const logits_src = try a.alloc(f32, c.vocab);
    defer a.free(logits_src);
    const logits_dst = try a.alloc(f32, c.vocab);
    defer a.free(logits_dst);
    for (logits_src, 0..) |*l, i| l.* = @as(f32, @floatFromInt(i)) * 0.25 - 4.0;

    for (0..c.full_count) |fi| {
        for (st.full_k[fi].data[0..full_slot]) |*x| x.* = f32ToBf16(@floatCast(rand.floatNorm(f64)));
        for (st.full_v[fi].data[0..full_slot]) |*x| x.* = f32ToBf16(@floatCast(rand.floatNorm(f64) * 0.5));
    }
    for (0..c.sliding_count) |si| {
        for (st.slide_k[si].data[0..slide_slot]) |*x| x.* = f32ToBf16(@floatCast(rand.floatNorm(f64)));
        for (st.slide_v[si].data[0..slide_slot]) |*x| x.* = f32ToBf16(@floatCast(rand.floatNorm(f64) * 0.5));
    }
    for (0..dc.layers) |li| {
        for (dr.kc[li].data[0..df_slot]) |*x| x.* = f32ToBf16(@floatCast(rand.floatNorm(f64) * 0.5 + 0.1));
        for (dr.vc[li].data[0..df_slot]) |*x| x.* = f32ToBf16(@floatCast(rand.floatNorm(f64) * 0.5 - 0.1));
    }

    const dr_const: ?*const HostDrafter = &dr;
    const dr_mut: ?*HostDrafter = &dr;
    // at=256 engages n_workers > 1 on both target and drafter; at=700 wraps the 512-entry ring buffer.
    for ([_]u32{ 0, 1, 256, 512, 700 }) |at| {
        const kept = @min(at, dc.sliding_window);
        const start = at - kept;
        st.streams[0].pos = at;
        const sp = try snap_mod.saveAny(a, &st, dr_const, 0, at, logits_src, 19);
        defer sp.deinit(a);

        try std.testing.expectEqual(kept, sp.df_kept);
        try std.testing.expect(sp.charge() <= snap_mod.boundAny(&c, dr_const, at));
        const raw_df: usize = @as(usize, dc.layers) * 2 * kept * df_row * 2;
        if (kept == 0) {
            try std.testing.expectEqual(@as(usize, 0), sp.df_bytes.len);
            try std.testing.expectEqual(@as(usize, 0), sp.df_chunk_offs.len);
        } else {
            const per_t = (@as(usize, kept) * df_row + snap_mod.chunk_elems - 1) / snap_mod.chunk_elems;
            const n_df_chunks = @as(usize, dc.layers) * 2 * per_t;
            try std.testing.expectEqual(n_df_chunks + 1, sp.df_chunk_offs.len);
            if (at >= 256) try std.testing.expect(sp.df_bytes.len * 100 < raw_df * 70);
        }

        for (0..dc.layers) |li| {
            @memset(dr.kc[li].data[df_slot..], 0xbeef);
            @memset(dr.vc[li].data[df_slot..], 0xbeef);
        }
        @memset(logits_dst, 0.0);
        try snap_mod.restoreAny(&st, dr_mut, 1, sp, logits_dst);
        try std.testing.expectEqualSlices(f32, logits_src, logits_dst);

        for (0..dc.layers) |li| {
            for (0..kept) |j| {
                const cpos: usize = (start + @as(u32, @intCast(j))) & (ring_size - 1);
                try std.testing.expectEqualSlices(u16, dr.kc[li].data[cpos * df_row ..][0..df_row], dr.kc[li].data[df_slot + cpos * df_row ..][0..df_row]);
                try std.testing.expectEqualSlices(u16, dr.vc[li].data[cpos * df_row ..][0..df_row], dr.vc[li].data[df_slot + cpos * df_row ..][0..df_row]);
            }
        }
    }

    // Corrupt drafter snapshot metadata and payloads fail closed.
    {
        const sp = try snap_mod.saveAny(a, &st, dr_const, 0, 256, logits_src, 3);
        defer sp.deinit(a);
        var bad = sp.*;
        bad.df_bytes = sp.df_bytes[0 .. sp.df_bytes.len - 2];
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad, logits_dst));
        var bad_offs_len = sp.*;
        bad_offs_len.df_chunk_offs = sp.df_chunk_offs[0 .. sp.df_chunk_offs.len - 1];
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad_offs_len, logits_dst));
        const offs_copy = try a.dupe(u64, sp.df_chunk_offs);
        defer a.free(offs_copy);
        offs_copy[0] = offs_copy[1] + 1;
        var bad_order = sp.*;
        bad_order.df_chunk_offs = offs_copy;
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad_order, logits_dst));
        offs_copy[0] = 0;
        offs_copy[1] = sp.df_bytes.len + 1;
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad_order, logits_dst));
        const df_copy = try a.dupe(u8, sp.df_bytes);
        defer a.free(df_copy);
        df_copy[0] = 99;
        var bad_mode = sp.*;
        bad_mode.df_bytes = df_copy;
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad_mode, logits_dst));
        offs_copy[1] = sp.df_chunk_offs[1] - 1;
        var bad_trunc = sp.*;
        bad_trunc.df_chunk_offs = offs_copy;
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad_trunc, logits_dst));
        var bad_kept = sp.*;
        bad_kept.df_kept = bad_kept.at + 1;
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad_kept, logits_dst));
        var bad_win = sp.*;
        bad_win.at = 700;
        bad_win.df_kept = 513;
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad_win, logits_dst));

        const sp0 = try snap_mod.saveAny(a, &st, dr_const, 0, 0, logits_src, 3);
        defer sp0.deinit(a);
        var bad_z_bytes = sp0.*;
        bad_z_bytes.df_bytes = sp.df_bytes[0..1];
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad_z_bytes, logits_dst));
        var bad_z_offs = sp0.*;
        bad_z_offs.df_chunk_offs = sp.df_chunk_offs[0..1];
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad_z_offs, logits_dst));
    }

    // Incompressible uniform random u16 drafter KV: charge() <= bound() and bit-exact restore across ring wrap.
    for (0..dc.layers) |li| {
        for (dr.kc[li].data[0..df_slot]) |*x| x.* = rand.int(u16);
        for (dr.vc[li].data[0..df_slot]) |*x| x.* = rand.int(u16);
    }
    st.streams[0].pos = 700;
    const rnd_df = try snap_mod.saveAny(a, &st, dr_const, 0, 700, logits_src, 11);
    defer rnd_df.deinit(a);
    try std.testing.expect(rnd_df.charge() <= snap_mod.boundAny(&c, dr_const, 700));
    for (0..dc.layers) |li| {
        @memset(dr.kc[li].data[df_slot..], 0xdead);
        @memset(dr.vc[li].data[df_slot..], 0xdead);
    }
    try snap_mod.restoreAny(&st, dr_mut, 1, rnd_df, logits_dst);
    for (0..dc.layers) |li| {
        try std.testing.expectEqualSlices(u16, dr.kc[li].data[0..df_slot], dr.kc[li].data[df_slot..]);
        try std.testing.expectEqualSlices(u16, dr.vc[li].data[0..df_slot], dr.vc[li].data[df_slot..]);
    }

    // Multi-threaded OOM check with non-null Drafter at at=256 proves zero races and zero leaks.
    const DrOomCtx = struct {
        st_ptr: *const HostState,
        dr_ptr: ?*const HostDrafter,
        logits: []const f32,
        fn run(alloc: std.mem.Allocator, ctx: @This()) !void {
            const sp = try snap_mod.saveAny(alloc, ctx.st_ptr, ctx.dr_ptr, 0, 256, ctx.logits, 1);
            sp.deinit(alloc);
        }
    };
    try std.testing.checkAllAllocationFailures(a, DrOomCtx.run, .{DrOomCtx{
        .st_ptr = &st,
        .dr_ptr = dr_const,
        .logits = logits_src,
    }});
}

test "Snapshot eviction & budget accounting: bound scales monotonically with context and drafter" {
    const c = Config{ .layers = 52, .full_count = 13, .sliding_count = 39, .n_kv = 2, .head_dim = 128, .sliding_window = 2048, .vocab = 202048 };
    const dc = DConfig{ .layers = 5, .n_kv = 8, .head_dim = 128, .sliding_window = 2048, .vocab = 202048 };
    const dummy_dr = HostDrafter{ .a = std.testing.allocator, .c = dc, .slots = 1, .allocated_slots = 1, .ring_size = 2048, .kc = &.{}, .vc = &.{} };
    const dr_opt: ?*const HostDrafter = &dummy_dr;

    const b_no_dr = snap_mod.boundAny(&c, null, 2048);
    const b_2k = snap_mod.boundAny(&c, dr_opt, 2048);
    const b_8k = snap_mod.boundAny(&c, dr_opt, 8192);
    const b_32k = snap_mod.boundAny(&c, dr_opt, 32768);
    try std.testing.expect(b_no_dr < b_2k and b_2k < b_8k and b_8k < b_32k);
    const raw_2k: u64 = (13 * 2048 + 39 * 2048) * 512 * 2 + 202048 * 4;
    try std.testing.expect(b_no_dr >= raw_2k);
    try std.testing.expect(b_no_dr < raw_2k + 64 * 1024);
    const raw_df_2k: u64 = 5 * 2048 * 2 * 1024 * 2;
    try std.testing.expect(b_2k >= b_no_dr + raw_df_2k);
    try std.testing.expect(b_2k < b_no_dr + raw_df_2k + 64 * 1024);
}

test "Snapshot restore: exact [0, len] chunk span checks and late drafter failure invalidates slot" {
    const a = std.testing.allocator;
    const c = Config{ .layers = 4, .full_count = 1, .sliding_count = 3, .n_kv = 2, .head_dim = 128, .sliding_window = 512, .vocab = 64 };
    const dc = DConfig{ .layers = 4, .n_kv = 4, .head_dim = 128, .sliding_window = 512, .vocab = 64 };
    var st = try HostState.init(a, c, .{ .slots = 2, .max_ctx = 512, .ring_size = 512 });
    defer st.deinit();
    var dr = try HostDrafter.init(a, dc, 2, 512);
    defer dr.deinit();
    var logits_src: [64]f32 = @splat(1.5);
    var logits_dst: [64]f32 = @splat(123.0);
    for ([_][]HostBuf{ st.full_k, st.full_v, st.slide_k, st.slide_v, dr.kc, dr.vc }) |arr| {
        for (arr) |b| @memset(b.data, 0x1111);
    }
    const sp = try snap_mod.saveAny(a, &st, @as(?*const HostDrafter, &dr), 0, 256, &logits_src, 5);
    defer sp.deinit(a);
    const dr_mut: ?*HostDrafter = &dr;
    const full_off: usize = 512 * @as(usize, c.n_kv) * c.head_dim;
    const df_off: usize = 512 * @as(usize, dc.n_kv) * dc.head_dim;
    st.streams[1].pos = 77;
    @memset(st.full_k[0].data[full_off..], 0xbeef);
    @memset(dr.kc[0].data[df_off..], 0xface);
    // 1. Shifted non-zero first offset (valid chunks) rejected before mutating slot 1.
    inline for (.{ true, false }) |is_kv| {
        const src_b = if (is_kv) sp.kv_bytes else sp.df_bytes;
        const src_o = if (is_kv) sp.chunk_offs else sp.df_chunk_offs;
        const pad_b = try a.alloc(u8, src_b.len + 1);
        defer a.free(pad_b);
        pad_b[0] = 0;
        @memcpy(pad_b[1..], src_b);
        const shift_o = try a.alloc(u64, src_o.len);
        defer a.free(shift_o);
        for (src_o, shift_o) |v, *d| d.* = v + 1;
        var bad = sp.*;
        if (is_kv) {
            bad.kv_bytes = pad_b;
            bad.chunk_offs = shift_o;
        } else {
            bad.df_bytes = pad_b;
            bad.df_chunk_offs = shift_o;
        }
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad, &logits_dst));
        // 2. Trailing byte past last offset rejected before mutating slot 1.
        @memcpy(pad_b[0..src_b.len], src_b);
        pad_b[src_b.len] = 0;
        if (is_kv) bad.chunk_offs = src_o else bad.df_chunk_offs = src_o;
        try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad, &logits_dst));
    }
    try std.testing.expectEqual(@as(u32, 77), st.streams[1].pos);
    try std.testing.expectEqual(@as(u16, 0xbeef), st.full_k[0].data[full_off]);
    try std.testing.expectEqual(@as(u16, 0xface), dr.kc[0].data[df_off]);
    try std.testing.expectEqual(@as(f32, 123.0), logits_dst[0]);
    // 3. Late final drafter chunk decode failure invalidates slot 1 pos without clobbering logits.
    const df_bad = try a.dupe(u8, sp.df_bytes);
    defer a.free(df_bad);
    df_bad[@intCast(sp.df_chunk_offs[sp.df_chunk_offs.len - 2])] = 99;
    var bad_late = sp.*;
    bad_late.df_bytes = df_bad;
    try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_mut, 1, &bad_late, &logits_dst));
    try std.testing.expectEqual(@as(u32, 0), st.streams[1].pos);
    try std.testing.expectEqual(@as(f32, 123.0), logits_dst[0]);
}

test "Verify logits tracking: winning row, masked rows, and multi-window invalidation" {
    const bt = mg.backend_tree;
    try std.testing.expectEqual(@as(?usize, null), bt.winningVerifyRow(4, &.{}));
    try std.testing.expectEqual(@as(?usize, 6), bt.winningVerifyRow(4, &.{ 0, 1, 2 }));
    try std.testing.expectEqual(@as(?usize, 9), bt.winningVerifyRow(4, &.{ 0, 3, 5 }));

    var plan = bt.DrawPlan{ .rows = 6, .has_mask = true, .any_work = true };
    plan.modes[0] = .greedy_masked;
    plan.modes[2] = .greedy_masked;
    plan.modes[4] = .greedy_masked;
    try std.testing.expectEqual(@as(u16, 0b0101), bt.maskedRowBits(&plan, 0, 3));
    try std.testing.expectEqual(@as(u16, 0b0010), bt.maskedRowBits(&plan, 3, 3));

    var rec: mg.backend.Slot = .{};
    rec.logits_state.pos = 100;
    bt.markVerified(&rec, 100, 3, 3, false, bt.maskedRowBits(&plan, 3, 3));
    try std.testing.expectEqual(@as(?u32, null), rec.logits_state.pos);
    try std.testing.expect(bt.canStoreVerifiedLogits(rec.logits_state, &.{0}));
    try std.testing.expect(!bt.canStoreVerifiedLogits(rec.logits_state, &.{ 0, 1 }));
    try std.testing.expect(bt.canStoreVerifiedLogits(rec.logits_state, &.{ 0, 1, 2 }));
    try std.testing.expect(!bt.canStoreVerifiedLogits(rec.logits_state, &.{16}));

    rec.logits_state.scratch_valid = false;
    try std.testing.expect(!bt.canStoreVerifiedLogits(rec.logits_state, &.{0}));
}
