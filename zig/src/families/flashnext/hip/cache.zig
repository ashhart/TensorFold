//! A stream's state on a rank: sparse layers' keys, DeltaNet states, the n-gram tail; a window's per-row snapshots.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const kv_host = @import("kv_host.zig");
const kv_pages = @import("kv_pages.zig");

const Dims = model.Dims;

/// Most rows a verified window holds: the pending token and up to seven drafts (copies use the width; MTP drafts 3).
pub const max_window = 8;

/// Where the bytes of one sparse layer's caches start, and their strides.
pub const SparseView = struct { k: u64, v: u64, raw: u64, pooled: u64 };

/// Where one DeltaNet layer's conv tail (fp32 (taps - 1, channels)) and recurrent state (fp32) live.
pub const LinearView = struct { conv: u64, state: u64 };

pub const Layout = struct {
    sparse: usize,
    linear: usize,
    act: usize,
    cap: usize,
    kv_bytes: usize,
    raw_bytes: usize,
    pooled_bytes: usize,
    conv_bytes: usize,
    state_bytes: usize,
    tail_rows: usize,
    tail_bytes: usize,
    kv_heads: usize,
    head_dim: usize,
    index_dim: usize,
    ratio: usize,

    pub fn of(d: Dims, kinds: []const bool, cap: usize, act: model.Kind) Layout {
        var sparse: usize = 0;
        for (kinds) |linear| sparse += @intFromBool(!linear);
        const a = act.size();
        const blocks = cap / d.index_ratio + 1;
        return .{
            .sparse = sparse,
            .linear = kinds.len - sparse,
            .act = a,
            .cap = cap,
            .kv_bytes = d.kv_heads * cap * d.head_dim * a,
            .raw_bytes = cap * d.index_dim * a,
            .pooled_bytes = blocks * d.index_dim * a,
            .conv_bytes = (d.conv - 1) * d.convWidth() * 4,
            .state_bytes = d.value_heads * d.key_dim * d.value_dim * 4,
            .tail_rows = d.ngram * (d.ple_taps - 1),
            .tail_bytes = d.ngram * (d.ple_taps - 1) * d.wide() * a,
            .kv_heads = d.kv_heads,
            .head_dim = d.head_dim,
            .index_dim = d.index_dim,
            .ratio = d.index_ratio,
        };
    }

    pub fn sparseBytes(l: Layout) usize {
        return 2 * l.kv_bytes + l.raw_bytes + l.pooled_bytes;
    }

    fn linearBytes(l: Layout) usize {
        return l.conv_bytes + l.state_bytes;
    }

    /// Device bytes of the caches past the sparse layers (linear, then the n-gram tail); also a side buffer's size.
    pub fn restBytes(l: Layout) usize {
        return l.linear * l.linearBytes() + l.tail_bytes;
    }

    /// Device bytes of a stream's caches at `cap` positions.
    pub fn bytes(l: Layout) usize {
        return l.sparse * l.sparseBytes() + l.linear * l.linearBytes() + l.tail_bytes;
    }

    /// Bytes of the state after `at` positions: the sparse layers' first `at` rows, the rest whole.
    pub fn stateBytes(l: Layout, at: usize) usize {
        const sparse_rows = 2 * l.kv_heads * at * l.head_dim * l.act + at * l.index_dim * l.act +
            at / l.ratio * l.index_dim * l.act;
        return l.sparse * sparse_rows + l.linear * l.linearBytes() + l.tail_bytes;
    }

    /// Device bytes of a window's snapshots: every DeltaNet layer's conv tail and state after each row.
    pub fn windowBytes(l: Layout) usize {
        return max_window * l.linear * l.linearBytes();
    }

    /// Device bytes of the n-gram conv's input over a window: the tail, then the window's rows.
    pub fn cinBytes(l: Layout) usize {
        return l.tail_bytes + max_window * (l.tail_bytes / l.tail_rows);
    }
};

pub const Caches = struct {
    layout: Layout,
    /// Each layer's place among its kind (sparse or linear).
    slot: []usize,
    linear: []bool,
    mem: hip.DeviceBuffer,
    /// Snapshots of the last window: every linear layer's conv tails (a row each), then their states (a row each).
    window: hip.DeviceBuffer,
    /// The n-gram conv's input over the last window (the tail, then its rows): a keep takes its new tail from it.
    cin: hip.DeviceBuffer,
    /// Positions kept, and complete blocks pooled in every sparse layer.
    len: usize = 0,
    pooled: usize = 0,
    /// The n-gram history: the last tokens before the next row (eos before any).
    history: [2]i64,
    /// The slot these caches fill in the engine's pool (every rank's the same): a round's graph is keyed by it.
    id: u32 = 0,
    /// `mem` as a reserved range on the shared pool's pages (null: one allocation of its own).
    paged: ?*kv_pages.Slot = null,
    /// Mapped host storage for sparse KV/index/pooled buffers on `kv=host` (null: device VRAM).
    host_kv: ?kv_host.Storage = null,
    /// A drafter's tap ring (`ringBytes` + 8-byte self-pointer descriptor at `tap_desc`); null without a drafter.
    tap: ?hip.DeviceBuffer = null,
    tap_desc: u64 = 0,

    pub fn init(
        gpa: std.mem.Allocator,
        d: *const hip.Runtime,
        dims: Dims,
        kinds: []const bool,
        cap: usize,
        act: model.Kind,
        eos: i64,
    ) !Caches {
        return initWith(gpa, d, dims, kinds, cap, act, eos, 0, null);
    }

    /// Stream caches, optionally backed by `pages` and a tap ring when `tap_ring_bytes` is nonzero.
    pub fn initWith(
        gpa: std.mem.Allocator,
        d: *const hip.Runtime,
        dims: Dims,
        kinds: []const bool,
        cap: usize,
        act: model.Kind,
        eos: i64,
        tap_ring_bytes: usize,
        pages: ?*kv_pages.Shared,
    ) !Caches {
        const layout = Layout.of(dims, kinds, cap, act);
        const slot = try gpa.alloc(usize, kinds.len);
        errdefer gpa.free(slot);
        var counts: [2]usize = .{ 0, 0 };
        for (kinds, slot) |linear, *s| {
            s.* = counts[@intFromBool(linear)];
            counts[@intFromBool(linear)] += 1;
        }
        const linear = try gpa.dupe(bool, kinds);
        errdefer gpa.free(linear);
        const paged = if (pages) |pg| try kv_pages.Slot.init(pg, layout) else null;
        errdefer if (paged) |p| p.deinit();
        var mem = if (paged) |p|
            hip.DeviceBuffer{ .r = d, .ptr = @ptrFromInt(p.base), .len = layout.bytes() }
        else
            try hip.DeviceBuffer.alloc(d, layout.bytes());
        errdefer if (paged == null) mem.free();
        if (paged != null) try zeroRest(mem, layout) else try mem.fill8(0);
        var window = try hip.DeviceBuffer.alloc(d, @max(layout.windowBytes(), 4));
        errdefer window.free();
        var cin = try hip.DeviceBuffer.alloc(d, layout.cinBytes());
        errdefer cin.free();
        var c: Caches = .{
            .layout = layout,
            .slot = slot,
            .linear = linear,
            .mem = mem,
            .window = window,
            .cin = cin,
            .history = .{ eos, eos },
            .paged = paged,
        };
        if (tap_ring_bytes > 0) try c.attachTap(d, tap_ring_bytes);
        return c;
    }

    /// Stream caches backed by mapped host memory for sparse KV (`kv=host`) and device VRAM for linear state.
    pub fn initHost(
        gpa: std.mem.Allocator,
        d: *const hip.Runtime,
        l: *const hip.Launcher,
        stream: hip.Stream,
        dims: Dims,
        kinds: []const bool,
        cap: usize,
        act: model.Kind,
        eos: i64,
        tap_ring_bytes: usize,
    ) !Caches {
        const layout = Layout.of(dims, kinds, cap, act);
        const slot = try gpa.alloc(usize, kinds.len);
        errdefer gpa.free(slot);
        var counts: [2]usize = .{ 0, 0 };
        for (kinds, slot) |linear, *s| {
            s.* = counts[@intFromBool(linear)];
            counts[@intFromBool(linear)] += 1;
        }
        const linear = try gpa.dupe(bool, kinds);
        errdefer gpa.free(linear);
        const sparse_total = layout.sparse * layout.sparseBytes();
        var host_kv: ?kv_host.Storage = if (sparse_total > 0) try kv_host.Storage.init(d, l, stream, sparse_total) else null;
        errdefer if (host_kv) |*h| h.deinit();
        var mem = try hip.DeviceBuffer.alloc(d, @max(layout.restBytes(), 4));
        errdefer mem.free();
        try mem.fill8(0);
        var window = try hip.DeviceBuffer.alloc(d, @max(layout.windowBytes(), 4));
        errdefer window.free();
        var cin = try hip.DeviceBuffer.alloc(d, layout.cinBytes());
        errdefer cin.free();
        var c: Caches = .{
            .layout = layout,
            .slot = slot,
            .linear = linear,
            .mem = mem,
            .window = window,
            .cin = cin,
            .history = .{ eos, eos },
            .host_kv = host_kv,
        };
        if (tap_ring_bytes > 0) try c.attachTap(d, tap_ring_bytes);
        return c;
    }

    /// Zeros only linear conv/recurrent states and the n-gram tail; paged sparse KV/indexer pages clear on map.
    fn zeroRest(mem: hip.DeviceBuffer, l: Layout) !void {
        const off = l.sparse * l.sparseBytes();
        const n = l.restBytes();
        if (n == 0) return;
        try hip.runtime.check(mem.r.api.hipMemset(@ptrFromInt(mem.base() + off), 0, n));
        try hip.runtime.check(mem.r.api.hipStreamSynchronize(null));
    }

    /// The state of fresh caches again, the memory kept: zeros, no positions, eos before any row.
    pub fn reset(c: *Caches, eos: i64) !void {
        if (c.host_kv) |*h| {
            h.reset();
            try c.mem.fill8(0);
        } else if (c.paged != null) {
            try zeroRest(c.mem, c.layout);
        } else {
            try c.mem.fill8(0);
        }
        c.len = 0;
        c.pooled = 0;
        c.history = .{ eos, eos };
    }

    /// Before a forward writes rows [pos, pos + rows): a paged range's pages mapped.
    pub fn prepareWrite(c: *const Caches, pos: usize, rows: usize) !void {
        if (c.paged) |p| try p.cover(pos + rows);
    }

    /// Device bytes reserved for a tap ring of `ring_bytes` plus its trailing 8-byte device descriptor.
    pub fn tapBytes(ring_bytes: usize) usize {
        return if (ring_bytes == 0) 0 else std.mem.alignForward(usize, ring_bytes, 8) + 8;
    }

    /// Initializes stream caches and attaches a tap ring when `tap_ring_bytes` is nonzero.
    pub fn initWithTap(
        gpa: std.mem.Allocator,
        d: *const hip.Runtime,
        dims: Dims,
        kinds: []const bool,
        cap: usize,
        act: hip.ops.Kind,
        eos: i64,
        tap_ring_bytes: usize,
    ) !Caches {
        return initWith(gpa, d, dims, kinds, cap, act, eos, tap_ring_bytes, null);
    }

    /// Allocates this stream's tap ring (`bytes`) with a trailing 8-byte device descriptor pointing to its base.
    pub fn attachTap(c: *Caches, d: *const hip.Runtime, bytes: usize) !void {
        if (bytes == 0 or c.tap != null) return;
        const aligned = std.mem.alignForward(usize, bytes, 8);
        var buf = try hip.DeviceBuffer.alloc(d, tapBytes(bytes));
        errdefer buf.free();
        try buf.fill8(0);
        const base = buf.base();
        try buf.upload(aligned, std.mem.asBytes(&base));
        c.tap = buf;
        c.tap_desc = base + aligned;
    }

    pub fn deinit(c: *Caches, gpa: std.mem.Allocator) void {
        if (c.tap) |*t| t.free();
        c.cin.free();
        c.window.free();
        if (c.paged) |p| p.deinit() else c.mem.free();
        if (c.host_kv) |*h| h.deinit();
        gpa.free(c.slot);
        gpa.free(c.linear);
        c.* = undefined;
    }

    /// Device-accessible base address of the sparse KV/index/pooled region (`host_kv.dev` on `kv=host`).
    pub fn sparseBase(c: *const Caches) u64 {
        return if (c.host_kv) |h| h.dev else c.mem.base();
    }

    /// Device-accessible base address of linear conv/state and the n-gram tail (`mem.base()` on `kv=host`).
    pub fn restBase(c: *const Caches) u64 {
        return if (c.host_kv != null) c.mem.base() else c.mem.base() + c.layout.sparse * c.layout.sparseBytes();
    }

    pub fn sparse(c: *const Caches, layer: usize) SparseView {
        const l = c.layout;
        const at = c.sparseBase() + c.slot[layer] * l.sparseBytes();
        return .{
            .k = at,
            .v = at + l.kv_bytes,
            .raw = at + 2 * l.kv_bytes,
            .pooled = at + 2 * l.kv_bytes + l.raw_bytes,
        };
    }

    pub fn linearAt(c: *const Caches, layer: usize) LinearView {
        const l = c.layout;
        const at = c.restBase() + c.slot[layer] * l.linearBytes();
        return .{ .conv = at, .state = at + l.conv_bytes };
    }

    /// Linear layer `layer`'s conv and state in a side buffer at `side` laid out as the caches past the sparse layers.
    pub fn sideLinear(c: *const Caches, side: u64, layer: usize) LinearView {
        const l = c.layout;
        const at = side + c.slot[layer] * l.linearBytes();
        return .{ .conv = at, .state = at + l.conv_bytes };
    }

    /// The n-gram tail in such a side buffer.
    pub fn sideTail(c: *const Caches, side: u64) u64 {
        const l = c.layout;
        return side + l.linear * l.linearBytes();
    }

    /// The n-gram conv's tail rows (act dtype, (tail_rows, W)).
    pub fn tail(c: *const Caches) u64 {
        const l = c.layout;
        return c.restBase() + l.linear * l.linearBytes();
    }

    /// Row `row` of the window's snapshots of linear layer `layer`; a layer's rows consecutive, as the kernels write.
    pub fn snapshot(c: *const Caches, layer: usize, row: usize) LinearView {
        const l = c.layout;
        const n = c.slot[layer] * max_window + row;
        const states = c.window.base() + l.linear * max_window * l.conv_bytes;
        return .{ .conv = c.window.base() + n * l.conv_bytes, .state = states + n * l.state_bytes };
    }
};

/// Streams' caches by slot, made once and kept: a slot's buffers never change, so the graphs naming them stay valid.
pub const Pool = struct {
    slots: std.ArrayList(?Caches) = .empty,
    /// Each slot's buffers as made (zeros: none yet), leased or not: caches made elsewhere never take a slot's graphs.
    made: std.ArrayList([4]u64) = .empty,
    /// The pages every slot's KV maps from when the caches are paged (kv_pages.zig), made before any slot.
    pages: ?*kv_pages.Shared = null,

    /// Slot `slot`'s caches, fresh (`maker.caches(cap)` makes them the first time); a failed reset keeps them there.
    pub fn lease(
        p: *Pool,
        gpa: std.mem.Allocator,
        slot: u32,
        s: hip.Stream,
        eos: i64,
        cap: usize,
        maker: anytype,
    ) !Caches {
        try p.make(gpa, slot, cap, maker);
        const held = &p.slots.items[slot];
        try s.synchronize();
        try held.*.?.reset(eos);
        const c = held.*.?;
        held.* = null;
        return c;
    }

    /// Slot `slot`'s caches made if not yet: by its first lease, or ahead of it (at load).
    pub fn make(p: *Pool, gpa: std.mem.Allocator, slot: u32, cap: usize, maker: anytype) !void {
        while (p.slots.items.len <= slot) try p.slots.append(gpa, null);
        while (p.made.items.len <= slot) try p.made.append(gpa, .{ 0, 0, 0, 0 });
        const held = &p.slots.items[slot];
        if (held.* != null) return;
        held.* = try maker.caches(cap);
        held.*.?.id = slot;
        p.made.items[slot] = buffersOf(&held.*.?);
    }

    /// A finished stream's caches back to their slot, the pages it grew into back to the pool.
    pub fn unlease(p: *Pool, c: Caches) void {
        if (c.paged) |s| s.release();
        p.slots.items[c.id] = c;
    }

    /// Whether `c` holds the buffers its slot was made with, the ones a graph keyed by that slot names.
    pub fn holds(p: *const Pool, c: *const Caches) bool {
        if (c.id >= p.made.items.len) return false;
        return std.mem.eql(u64, &p.made.items[c.id], &buffersOf(c));
    }

    fn buffersOf(c: *const Caches) [4]u64 {
        return .{ c.mem.base(), if (c.host_kv) |h| h.dev else 0, c.window.base(), c.cin.base() };
    }

    /// Drops idle pooled caches and recorded buffer addresses so later leases reallocate with current settings.
    pub fn clear(p: *Pool, gpa: std.mem.Allocator) void {
        for (p.slots.items) |*c| {
            if (c.*) |*x| x.deinit(gpa);
            c.* = null;
        }
        p.slots.clearRetainingCapacity();
        p.made.clearRetainingCapacity();
    }

    pub fn deinit(p: *Pool, gpa: std.mem.Allocator) void {
        p.clear(gpa);
        p.slots.deinit(gpa);
        p.made.deinit(gpa);
        if (p.pages) |s| s.deinit();
    }
};

test "a stream's bytes at tp 4: 12 sparse layers' caches, 36 DeltaNet states and the n-gram tail" {
    const config = @import("../config.zig");
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const d = try Dims.of(&c, 4);
    var kinds: [48]bool = undefined;
    for (&kinds, 0..) |*k, i| k.* = (try c.kind(i)) == .linear_attention;
    const l = Layout.of(d, &kinds, 4096, .f16);
    try std.testing.expectEqual(@as(usize, 12), l.sparse);
    try std.testing.expectEqual(@as(usize, 36), l.linear);
    const per_layer = 2 * 4096 * 256 * 2 + 4096 * 128 * 2 + 1025 * 128 * 2;
    const linear = 3 * 2560 * 4 + 12 * 128 * 128 * 4;
    try std.testing.expectEqual(@as(usize, 12 * per_layer + 36 * linear + 9 * 10240 * 2), l.bytes());
}

test "a window's snapshots hold eight rows at tp 4: the pending token and seven copied or drafted ones" {
    const config = @import("../config.zig");
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const d = try Dims.of(&c, 4);
    var kinds: [48]bool = undefined;
    for (&kinds, 0..) |*k, i| k.* = (try c.kind(i)) == .linear_attention;
    const l = Layout.of(d, &kinds, 4096, .f16);
    const linear = 3 * 2560 * 4 + 12 * 128 * 128 * 4;
    try std.testing.expectEqual(@as(usize, 8 * 36 * linear), l.windowBytes());
    try std.testing.expectEqual(l.tail_bytes + 8 * (l.tail_bytes / l.tail_rows), l.cinBytes());
}

test "Pool.clear frees idle cached slots and invalidates recorded buffer identities" {
    const State = struct {
        var frees: usize = 0;
        fn free(_: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
            frees += 1;
            return 0;
        }
    };
    State.frees = 0;
    var r: hip.Runtime = undefined;
    r.api.hipFree = State.free;

    const gpa = std.testing.allocator;
    const Maker = struct {
        r: *const hip.Runtime,
        gpa: std.mem.Allocator,
        made: usize = 0,
        pub fn caches(m: *@This(), _: usize) !Caches {
            m.made += 1;
            const base = m.made * 0x10000;
            return .{
                .layout = undefined,
                .slot = try m.gpa.alloc(usize, 1),
                .linear = try m.gpa.alloc(bool, 1),
                .mem = .{ .r = m.r, .ptr = @ptrFromInt(base + 0x1000), .len = 0 },
                .window = .{ .r = m.r, .ptr = @ptrFromInt(base + 0x2000), .len = 0 },
                .cin = .{ .r = m.r, .ptr = @ptrFromInt(base + 0x3000), .len = 0 },
                .history = .{ 0, 0 },
                .tap = if (m.made == 2) .{ .r = m.r, .ptr = @ptrFromInt(base + 0x4000), .len = 0 } else null,
                .tap_desc = if (m.made == 2) base + 0x4008 else 0,
            };
        }
    };

    var pool: Pool = .{};
    defer pool.deinit(gpa);
    var maker: Maker = .{ .r = &r, .gpa = gpa };
    try pool.make(gpa, 0, 64, &maker);
    const first = pool.slots.items[0].?;
    try std.testing.expect(pool.holds(&first));
    try std.testing.expectEqual(@as(u64, 0), first.tap_desc);

    pool.clear(gpa);
    try std.testing.expectEqual(@as(usize, 0), pool.slots.items.len);
    try std.testing.expectEqual(@as(usize, 0), pool.made.items.len);
    try std.testing.expect(!pool.holds(&first));
    try std.testing.expectEqual(@as(usize, 3), State.frees);

    try pool.make(gpa, 0, 64, &maker);
    const second = pool.slots.items[0].?;
    try std.testing.expect(pool.holds(&second));
    try std.testing.expect(!pool.holds(&first));
    try std.testing.expect(second.tap_desc != 0);
}
