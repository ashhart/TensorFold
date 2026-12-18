//! LFM3's full-attention KV on the Intel GPU, with TF_XPU_LFM3_KV_GROW=1 grown on demand up to the context.
const std = @import("std");
const environment = @import("sys").environment;
const cfg = @import("config.zig");
const model = @import("xpu_model.zig");

/// Full-attention KV slots a stream starts with (the context's when smaller): 48 MiB a stream, not 384 at 32768.
pub const start_slots: u32 = 4096;

/// TF_XPU_LFM3_KV_GROW: unset or 0 keeps main's KV, 1 grows it on demand; any other text is refused by name.
pub fn growFlag(raw: ?[]const u8) environment.Error!bool {
    return environment.value(bool, "TF_XPU_LFM3_KV_GROW", raw, false);
}

/// A new stream's full-attention slots: `slots`, else kv.start_slots when `m.grow`, else the context's (main's).
pub fn fullSlots(m: anytype, slots: ?u32) u32 {
    return @min(slots orelse if (m.grow) start_slots else m.cap, m.cap);
}

/// Slots for `need` positions: `have` doubled until they hold it, at most `cap` (forwardSegs refuses need > cap).
pub fn grown(have: u32, need: u32, cap: u32) u32 {
    var n: u64 = @max(have, 1);
    while (n < need) n *= 2;
    return @intCast(@min(n, cap));
}

/// A layer's KV slots in a new stream: a full layer's `full`, a sliding ring whole unless `slots` caps it.
pub fn slotsOf(a: model.Attn, slots: ?u32, full: u32) usize {
    return if (a.window == 0) full else @min(slots orelse a.ring, a.ring);
}

/// Device bytes Model.newSeqSlots(slots) allocates.
pub fn seqBytes(m: anytype, slots: ?u32) u64 {
    var n: u64 = 0;
    const full = fullSlots(m, slots);
    for (m.layers) |ly| n += if (ly.mixer == .attn) 2 * slotsOf(ly.mixer.attn, slots, full) * model.slot_bytes else model.conv_bytes + model.ext_bytes;
    return n;
}

/// `q`'s full-attention KV holding `need` positions when `m.grow` (keys keep their slots, the ring stays the context).
pub fn fit(m: anytype, q: anytype, need: u32, slot_bytes: usize) !void {
    if (!m.grow or need <= q.slots) return;
    const want = grown(q.slots, need, m.cap);
    // a buffer at a time, freed once its copy is done; a failed allocation leaves each at least q.slots slots
    for (m.layers, 0..) |ly, i| if (ly.mixer == .attn and ly.mixer.attn.window == 0) {
        for ([2]*@TypeOf(q.kc[i]){ &q.kc[i], &q.vc[i] }) |b| {
            var nb = m.r.alloc(want * slot_bytes) catch return error.KvCannotGrow;
            errdefer nb.free();
            try m.r.copy(nb, b.*, q.slots * slot_bytes);
            try m.r.sync();
            b.free();
            b.* = nb;
        }
    };
    q.slots = want;
}

/// Host memory standing in for the device: a copy is pending until `sync`, and freeing a buffer then is a bug.
const Fake = struct {
    gpa: std.mem.Allocator,
    pending: bool = false,
    freed_pending: bool = false,
    live: usize = 0,
    fail_at: ?usize = null, // the allocation that fails (0: the first)
    allocs: usize = 0,
    plant_no_sync: bool = false,

    const B = struct {
        f: *Fake,
        mem: []u8,
        fn free(b: *B) void {
            if (b.f.pending) b.f.freed_pending = true;
            b.f.live -= 1;
            b.f.gpa.free(b.mem);
        }
    };

    fn alloc(f: *Fake, n: usize) !B {
        defer f.allocs += 1;
        if (f.fail_at == f.allocs) return error.OutOfDeviceMemory;
        f.live += 1;
        return .{ .f = f, .mem = try f.gpa.alloc(u8, n) };
    }

    fn copy(f: *Fake, dst: B, src: B, n: usize) !void {
        @memcpy(dst.mem[0..n], src.mem[0..n]);
        f.pending = true;
    }

    fn sync(f: *Fake) !void {
        if (!f.plant_no_sync) f.pending = false;
    }
};

const FakeModel = struct { layers: []model.Layer, r: *Fake, cap: u32, grow: bool = true };

fn fakeModel(layers: *[cfg.layers]model.Layer, r: *Fake, cap: u32) FakeModel {
    for (layers, cfg.schedule) |*ly, kind| {
        const ring: u32 = if (kind == .sliding_attention) @intCast(cfg.ring(128)) else cap;
        ly.mixer = if (kind == .conv) .{ .conv = undefined } else .{ .attn = .{ .q = undefined, .k = undefined, .v = undefined, .g = undefined, .o = undefined, .qn = undefined, .kn = undefined, .ring = ring, .window = @intCast(kind.window()) } };
    }
    return .{ .layers = layers, .r = r, .cap = cap };
}

const FakeSeq = struct {
    kc: [cfg.layers]Fake.B = undefined,
    vc: [cfg.layers]Fake.B = undefined,
    slots: u32,

    // each full layer's slot s holds byte (layer * 7 + s) in K, one more in V; sliding layers are never touched
    fn init(f: *Fake, slots: u32, slot: usize) !FakeSeq {
        var q: FakeSeq = .{ .slots = slots };
        for (cfg.schedule, 0..) |kind, i| if (kind != .conv) {
            q.kc[i] = try f.alloc(slots * slot);
            q.vc[i] = try f.alloc(slots * slot);
            for (0..slots) |s| {
                @memset(q.kc[i].mem[s * slot ..][0..slot], @truncate(i * 7 + s));
                @memset(q.vc[i].mem[s * slot ..][0..slot], @truncate(i * 7 + s + 1));
            }
        };
        return q;
    }

    fn deinit(q: *FakeSeq) void {
        for (cfg.schedule, 0..) |kind, i| if (kind != .conv) {
            q.kc[i].free();
            q.vc[i].free();
        };
    }

    fn expectSlots(q: *const FakeSeq, upto: u32, slot: usize) !void {
        for (cfg.schedule, 0..) |kind, i| if (kind != .conv) {
            const want: usize = if (kind == .full_attention) q.slots else 4;
            try std.testing.expectEqual(want * slot, q.kc[i].mem.len);
            for (0..upto) |s| {
                try std.testing.expectEqual(@as(u8, @truncate(i * 7 + s)), q.kc[i].mem[s * slot]);
                try std.testing.expectEqual(@as(u8, @truncate(i * 7 + s + 1)), q.vc[i].mem[s * slot + slot - 1]);
            }
        };
    }
};

test "lfm3 kv growth: slots double up to the context, written slots copied, old buffers freed after the copy" {
    try std.testing.expectEqual(@as(u32, 4096), grown(4096, 4096, 32768));
    try std.testing.expectEqual(@as(u32, 8192), grown(4096, 4097, 32768));
    try std.testing.expectEqual(@as(u32, 32768), grown(4096, 20000, 32768));
    try std.testing.expectEqual(@as(u32, 5000), grown(4096, 4097, 5000)); // a context that is no power of two
    try std.testing.expectEqual(@as(u32, 1), grown(0, 1, 32768));
    const slot = 3;
    var f: Fake = .{ .gpa = std.testing.allocator };
    var layers: [cfg.layers]model.Layer = undefined;
    const m = fakeModel(&layers, &f, 64);
    var q = try FakeSeq.init(&f, 4, slot);
    defer q.deinit();
    const live = f.live;
    try fit(m, &q, 4, slot); // fits: nothing moves
    try std.testing.expectEqual(@as(u32, 4), q.slots);
    try fit(m, &q, 9, slot);
    try std.testing.expectEqual(@as(u32, 16), q.slots);
    try q.expectSlots(4, slot);
    try std.testing.expectEqual(live, f.live);
    try std.testing.expect(!f.freed_pending);
    try fit(m, &q, 64, slot);
    try std.testing.expectEqual(@as(u32, 64), q.slots);
    try q.expectSlots(4, slot);
    // a failed allocation refuses by name and leaves every buffer at least as large as the slots it reports
    var big = try FakeSeq.init(&f, 4, slot);
    defer big.deinit();
    const m2 = fakeModel(&layers, &f, 128);
    f.fail_at = f.allocs + 3;
    try std.testing.expectError(error.KvCannotGrow, fit(m2, &big, 5, slot));
    try std.testing.expectEqual(@as(u32, 4), big.slots);
    for (cfg.schedule, 0..) |kind, i| if (kind == .full_attention) try std.testing.expect(big.kc[i].mem.len >= 4 * slot);
    f.fail_at = null;
    try fit(m2, &big, 5, slot);
    try big.expectSlots(4, slot);
    try std.testing.expect(!f.freed_pending);
}

test "lfm3 kv growth: a plant that frees before the copy is done is seen" {
    var f: Fake = .{ .gpa = std.testing.allocator, .plant_no_sync = true };
    var layers: [cfg.layers]model.Layer = undefined;
    var q = try FakeSeq.init(&f, 2, 1);
    defer q.deinit();
    try fit(fakeModel(&layers, &f, 8), &q, 3, 1);
    try std.testing.expect(f.freed_pending);
}

test "lfm3 kv growth flag: TF_XPU_LFM3_KV_GROW unset and 0 keep main's KV, 1 opts in, other text is refused by name" {
    try std.testing.expect(!try growFlag(null));
    try std.testing.expect(!try growFlag("0"));
    try std.testing.expect(try growFlag("1"));
    for ([_][]const u8{ "", " ", "off", "false", "no", "on", "true", "yes", "2", " 0", "0 ", "01" }) |raw|
        try std.testing.expectError(error.InvalidEnvironment, growFlag(raw));
    const why = try environment.describe(std.testing.allocator, "TF_XPU_LFM3_KV_GROW", "on");
    defer std.testing.allocator.free(why);
    try std.testing.expect(std.mem.indexOf(u8, why, "TF_XPU_LFM3_KV_GROW=\"on\"") != null);
}

test "lfm3 kv growth off: unset or 0 sizes a new stream to the context as main did, and fit never moves a buffer" {
    var f: Fake = .{ .gpa = std.testing.allocator };
    var layers: [cfg.layers]model.Layer = undefined;
    for ([_]?[]const u8{ null, "0" }) |raw| {
        var m = fakeModel(&layers, &f, 32768);
        m.grow = try growFlag(raw);
        // main's newSeqSlots: every attention layer min(slots orelse ring, ring) slots, a full layer's ring the context
        for ([_]?u32{ null, 16, 40000 }) |slots| {
            var want: u64 = 0;
            for (m.layers) |ly| want += if (ly.mixer == .attn) 2 * @as(u64, @min(slots orelse ly.mixer.attn.ring, ly.mixer.attn.ring)) * model.slot_bytes else model.conv_bytes + model.ext_bytes;
            try std.testing.expectEqual(want, seqBytes(&m, slots));
        }
        try std.testing.expectEqual(@as(u32, 32768), fullSlots(&m, null));
        // a stream past its slots (snapRestore's and forwardSegs' calls) is left alone: no allocation, copy or free
        var q = try FakeSeq.init(&f, 4, 1);
        defer q.deinit();
        const allocs = f.allocs;
        try fit(&m, &q, 9, 1);
        try std.testing.expectEqual(@as(u32, 4), q.slots);
        try std.testing.expectEqual(allocs, f.allocs);
        try q.expectSlots(4, 1);
    }
}
