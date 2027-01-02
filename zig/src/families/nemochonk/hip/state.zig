//! Exact per-stream GDP and DSA storage. The backing slab can be device memory or mapped host memory.
const std = @import("std");
const hip = @import("hip");
const c = @import("config.zig");
const abi = @import("abi.zig");

const heads = 24;
const dk = 128;
const dv = 64;
const updates = 3;
const channels = dk + updates * (dk + dv);
pub const recurrent_bytes = heads * dv * dk * 4;
pub const conv_bytes = heads * 3 * channels * 2;
const log_g = abi.log_rows * heads * 4;
const log_k = log_g * updates * dk;
const log_u = log_g * updates * dv;
const log_x = abi.log_rows * heads * channels * 2;
pub const gdp_bytes = c.gdp_count * (recurrent_bytes + conv_bytes + log_g + log_k + log_u + log_x);
pub const kv_bytes = 2 * 256 * 2;
pub const ix_bytes = @sizeOf(abi.IndexKey);
pub const token_bytes = kv_bytes + ix_bytes;
pub const tree_bytes = 15 * (recurrent_bytes + conv_bytes) + 4096;

/// Byte range in the enclosing slab. Empty ranges never name storage.
pub const Span = struct {
    off: u64,
    len: u64,

    pub fn address(s: Span, base: u64) !u64 {
        if (s.len == 0) return 0;
        const max = std.math.maxInt(u64);
        if (s.off > max - base or s.len > max - base - s.off) return error.BadCacheRange;
        return base + s.off;
    }
};

/// All callers bound rows and slots before sizing. Both the allocator and the dry run use this same cursor.
pub const Cursor = struct {
    bytes: u64 = 0,

    pub fn take(cur: *Cursor, n: u64) Span {
        const part: Span = .{ .off = cur.bytes, .len = n };
        cur.bytes += std.mem.alignForward(u64, n, 256);
        return part;
    }
};

pub const GdpArena = struct {
    S: Span,
    conv: Span,
    log_g: Span,
    log_k: Span,
    log_u: Span,
    log_x: Span,
};

pub const DsaArena = struct {
    kv: Span,
    ix: Span,
};

/// Slot-major, linear addressing within each plane. A virtual page boundary never changes the kernel's stride.
pub const Layout = struct {
    max_context: u32,
    streams: u32,
    page_tokens: u32,
    slot_keys: u32,
    gdp: [c.gdp_count]GdpArena,
    dsa: [c.dsa_count]DsaArena,
    mtp_dsa: ?DsaArena,
    total_bytes: u64,

    pub fn init(max_context: u32, use_mtp: bool, streams: u32) !Layout {
        return paged(max_context, use_mtp, streams, 1);
    }

    pub fn paged(max_context: u32, use_mtp: bool, streams: u32, page_tokens: u32) !Layout {
        try c.capacity(max_context, streams);
        if (page_tokens == 0 or page_tokens > c.max_context or !std.math.isPowerOfTwo(page_tokens))
            return error.InvalidPageSize;
        const stride = std.mem.alignForward(u32, max_context, page_tokens);
        const n: u64 = streams;
        var cur: Cursor = .{};
        var l: Layout = .{
            .max_context = max_context,
            .streams = streams,
            .page_tokens = page_tokens,
            .slot_keys = stride,
            .gdp = undefined,
            .dsa = undefined,
            .mtp_dsa = null,
            .total_bytes = 0,
        };
        for (&l.gdp) |*g| g.* = .{
            .S = cur.take(n * recurrent_bytes),
            .conv = cur.take(n * conv_bytes),
            .log_g = cur.take(n * log_g),
            .log_k = cur.take(n * log_k),
            .log_u = cur.take(n * log_u),
            .log_x = cur.take(n * log_x),
        };
        for (0..c.dsa_count + @as(usize, @intFromBool(use_mtp))) |i| {
            const da: DsaArena = .{
                .kv = cur.take(n * stride * kv_bytes),
                .ix = cur.take(n * stride * ix_bytes),
            };
            if (i < c.dsa_count) l.dsa[i] = da else l.mtp_dsa = da;
        }
        l.total_bytes = cur.bytes;
        return l;
    }

    pub fn gdpState(l: *const Layout, i: usize, base: u64, tree_base: u64) !abi.GdpState {
        if (i >= l.gdp.len) return error.BadCacheRange;
        const g = l.gdp[i];
        if (tree_base > std.math.maxInt(u64) - tree_bytes) return error.BadCacheRange;
        return .{
            .S = try g.S.address(base),
            .conv = try g.conv.address(base),
            .log_g = try g.log_g.address(base),
            .log_k = try g.log_k.address(base),
            .log_u = try g.log_u.address(base),
            .log_x = try g.log_x.address(base),
            .tree_S = tree_base,
            .tree_conv = if (tree_base == 0) 0 else tree_base + 15 * recurrent_bytes,
        };
    }

    pub fn dsaLayer(l: *const Layout, i: usize) !DsaArena {
        if (i < l.dsa.len) return l.dsa[i];
        if (i == l.dsa.len) return l.mtp_dsa orelse error.BadCacheRange;
        return error.BadCacheRange;
    }

    pub fn dsaState(l: *const Layout, i: usize, base: u64) !abi.DsaState {
        const d = try l.dsaLayer(i);
        return .{ .kv = try d.kv.address(base), .ix = try d.ix.address(base), .slot_keys = l.slot_keys };
    }

    /// The live prefix of one slot, excluding page padding. MTP uses one fewer row than the target.
    pub fn rows(l: *const Layout, layer: usize, slot: u32, first: u32, count: u32) !DsaArena {
        if (slot >= l.streams or first > l.max_context or count > l.max_context - first)
            return error.BadCacheRange;
        const d = try l.dsaLayer(layer);
        const start = @as(u64, slot) * l.slot_keys + first;
        return .{
            .kv = .{ .off = d.kv.off + start * kv_bytes, .len = @as(u64, count) * kv_bytes },
            .ix = .{ .off = d.ix.off + start * ix_bytes, .len = @as(u64, count) * ix_bytes },
        };
    }

    pub fn page(l: *const Layout, layer: usize, slot: u32, index: u32) !DsaArena {
        if (index >= l.slot_keys / l.page_tokens) return error.BadCacheRange;
        const first = index * l.page_tokens;
        return l.rows(layer, slot, first, @min(l.page_tokens, l.max_context - first));
    }
};

/// Persistent device or UMA bytes only. Scratch is shared by a round and budgeted independently of stream count.
pub fn bytesForContext(max_context: u32, use_mtp: bool, streams: u32) !u64 {
    return (try Layout.init(max_context, use_mtp, streams)).total_bytes;
}

pub const StreamState = struct {
    pos: u32 = 0,
    kept: u32 = 0,
    mtp_pos: u32 = 0,
    keep_path: u64 = abi.chain_keep_path,

    pub fn checkReplay(s: StreamState, context: u32) !void {
        if (s.pos > context or s.kept > s.pos or s.kept > abi.log_rows) return error.InvalidPath;
        const base = s.pos - s.kept;
        var last: u32 = 0;
        for (0..s.kept) |i| {
            const row: u32 = @intCast((s.keep_path >> @intCast(i * 4)) & 15);
            if ((if (i == 0) row != 0 else row <= last) or row >= context - base) return error.InvalidPath;
            last = row;
        }
    }

    pub fn commit(s: *StreamState, n: u32, context: u32) !void {
        if (s.pos > context or n > context - s.pos) return error.ContextFull;
        s.pos += n;
        s.kept = 0;
        s.keep_path = abi.chain_keep_path;
    }

    /// After verification, replay only accepted ancestors. Reject invalid paths before changing any cursor.
    pub fn accept(s: *StreamState, path: []const u32, rows: u32, context: u32) !void {
        if (rows == 0 or rows > abi.log_rows or path.len > rows) return error.InvalidPath;
        if (s.pos > context or rows > context - s.pos) return error.ContextFull;
        var bits: u64 = 0;
        for (path, 0..) |r, i| {
            if (r >= rows or (if (i == 0) r != 0 else r <= path[i - 1])) return error.InvalidPath;
            bits |= @as(u64, r) << @intCast(i * 4);
        }
        s.kept = @intCast(path.len);
        s.pos += s.kept;
        s.keep_path = if (path.len == 0) abi.chain_keep_path else bits;
    }
};

/// Both owners expose a translated device address. A caller must finish all work before release or host reset.
pub const Storage = union(enum) {
    device: hip.DeviceBuffer,
    mapped: hip.HostBuffer,

    pub const Kind = std.meta.Tag(Storage);

    pub fn alloc(r: *const hip.Runtime, bytes: u64, kind: Kind) !Storage {
        const n = std.math.cast(usize, bytes) orelse return error.BadCacheRange;
        if (n == 0) return error.BadCacheRange;
        return switch (kind) {
            .device => .{ .device = try hip.DeviceBuffer.alloc(r, n) },
            .mapped => .{ .mapped = try hip.HostBuffer.allocMapped(r, n) },
        };
    }

    pub fn base(s: Storage) !u64 {
        return switch (s) {
            .device => |b| b.base(),
            .mapped => |b| b.device(),
        };
    }

    pub fn deinit(s: *Storage) void {
        switch (s.*) {
            .device => |*b| b.free(),
            .mapped => |*b| b.free(),
        }
        s.* = undefined;
    }
};

pub const State = struct {
    layout: Layout,
    storage: Storage,
    base: u64,
    streams: [c.max_streams]StreamState = @splat(.{}),

    pub fn init(r: *const hip.Runtime, layout: Layout, kind: Storage.Kind) !State {
        var storage = try Storage.alloc(r, layout.total_bytes, kind);
        errdefer storage.deinit();
        var result: State = .{ .layout = layout, .storage = storage, .base = try storage.base() };
        for (0..layout.streams) |i| try result.reset(@intCast(i));
        return result;
    }

    /// Only recurrent and convolution states need zeroing. The position and kept count mask every other plane.
    pub fn reset(s: *State, slot: u32) !void {
        if (slot >= s.layout.streams) return error.BadCacheRange;
        for (s.layout.gdp) |g| {
            for ([_]Span{ g.S, g.conv }) |plane| {
                const n = plane.len / s.layout.streams;
                const off = plane.off + @as(u64, slot) * n;
                switch (s.storage) {
                    .mapped => |b| @memset(b.bytes[off..][0..n], 0),
                    .device => |b| try hip.runtime.check(b.r.api.hipMemset(@ptrFromInt(try b.address(off)), 0, n)),
                }
            }
        }
        if (s.storage == .device) try hip.runtime.check(s.storage.device.r.api.hipStreamSynchronize(null));
        s.streams[slot] = .{};
    }

    pub fn deinit(s: *State) void {
        s.storage.deinit();
        s.* = undefined;
    }
};

test "context budgets include one fixed GDP state per slot and the optional ninth DSA layer" {
    const contexts = [_]u32{ 8192, 32768, 131072, 262144, 1048576 };
    const target = [_]u64{ 157958144, 409616384, 1416249344, 2758426624, 10811490304 };
    const draft = [_]u64{ 168443904, 451559424, 1584021504, 3093970944, 12153667584 };
    for (contexts, target, draft) |ctx, t, d| {
        try std.testing.expectEqual(t, try bytesForContext(ctx, false, 1));
        try std.testing.expectEqual(d, try bytesForContext(ctx, true, 1));
        try std.testing.expectEqual(d * 8, try bytesForContext(ctx, true, 8));
        try std.testing.expectEqual(@as(u64, ctx) * 1280, d - t);
    }
    try std.testing.expectEqual(74072064, gdp_bytes);
    try std.testing.expectError(error.InvalidNemochonkCapacity, bytesForContext(0, false, 1));
    try std.testing.expectError(error.InvalidNemochonkCapacity, bytesForContext(c.max_context + 1, true, 1));
    try std.testing.expectError(error.InvalidNemochonkCapacity, bytesForContext(1, true, 0));
    try std.testing.expectError(error.InvalidNemochonkCapacity, bytesForContext(1, false, 9));
}

test "state planes use 64-bit addresses with no overlap, including the last page of the last MTP slot" {
    const l = try Layout.paged(1048575, true, 8, 64);
    try std.testing.expectEqual(c.max_context, l.slot_keys);
    try std.testing.expectEqual(8 * 12153667584, l.total_bytes);
    var at: u64 = 0;
    for (l.gdp) |g| {
        for ([_]Span{ g.S, g.conv, g.log_g, g.log_k, g.log_u, g.log_x }, [_]u64{
            786432, 101376, 1536, 589824, 294912, 540672,
        }) |part, n| {
            try std.testing.expectEqual(at, part.off);
            try std.testing.expectEqual(n * 8, part.len);
            at += part.len;
        }
    }
    for (0..9) |i| {
        const d = try l.dsaLayer(i);
        try std.testing.expectEqual(at, d.kv.off);
        try std.testing.expectEqual(at + 8 * 1048576 * 1024, d.ix.off);
        at = d.ix.off + d.ix.len;
    }
    try std.testing.expectEqual(l.total_bytes, at);
    const last = try l.page(8, 7, 16383);
    try std.testing.expectEqual(63 * 256, last.ix.len);
    try std.testing.expectEqual(l.total_bytes - 256, last.ix.off + last.ix.len);
    try std.testing.expectError(error.BadCacheRange, l.page(8, 7, 16384));
    try std.testing.expectError(error.BadCacheRange, l.page(8, 8, 0));
    try std.testing.expectError(error.BadCacheRange, l.dsaLayer(9));
    const linear = try Layout.init(3, false, 2);
    try std.testing.expectError(error.BadCacheRange, linear.dsaLayer(8));
    try std.testing.expectEqual(2 * gdp_bytes + 8 * (6144 + 1536), linear.total_bytes);
    try std.testing.expectError(error.InvalidPageSize, Layout.paged(3, true, 1, 0));
    try std.testing.expectError(error.InvalidPageSize, Layout.paged(3, true, 1, 17));
    const b = try l.gdpState(31, 1 << 40, 1 << 44);
    try std.testing.expectEqual((1 << 40) + l.gdp[31].S.off, b.S);
    try std.testing.expectEqual((1 << 44) + 15 * 786432, b.tree_conv);
    try std.testing.expectError(error.BadCacheRange, l.gdpState(32, 0, 0));
    try std.testing.expectError(error.BadCacheRange, l.gdpState(0, std.math.maxInt(u64), 0));
}

test "replay paths advance only accepted rows and never wrap the context" {
    var s: StreamState = .{};
    try s.commit(7, 12);
    try s.accept(&.{ 0, 2, 4 }, 5, 12);
    try std.testing.expectEqual(3, s.kept);
    try std.testing.expectEqual(0x420, s.keep_path);
    try std.testing.expectEqual(10, s.pos);
    try std.testing.expectError(error.InvalidPath, s.accept(&.{ 1, 0 }, 2, 12));
    try std.testing.expectError(error.InvalidPath, s.accept(&.{ 0, 2 }, 2, 12));
    try std.testing.expectError(error.ContextFull, s.commit(3, 12));
    try std.testing.expectEqual(10, s.pos);
    try s.commit(2, 12);
    try std.testing.expectEqual(0, s.kept);
    try std.testing.expectEqual(abi.chain_keep_path, s.keep_path);
}
