//! Exact in-memory K3 prompt states include recurrent replay logs, convolution history, MLA keys and last logits.
const std = @import("std");
const mtl = @import("metal");
const kv_copy = mtl.kv_copy;
const Config = @import("config.zig").Config;
const State = @import("state.zig");
const A = std.mem.Allocator;

pub const Snap = struct {
    owner: *anyopaque,
    position: State.Stream,
    data: []u8,
    data_cap: usize = 0,
    tokens: []u32,
    logits: []u16,

    fn dataBacking(s: *const Snap) []u8 {
        return s.data.ptr[0..if (s.data_cap > 0) s.data_cap else s.data.len];
    }

    pub fn deinit(s: *Snap, a: A) void {
        s.deinitPooled(a, null);
    }

    pub fn deinitPooled(s: *Snap, a: A, pool: ?*kv_copy.BufferPool) void {
        const backing = s.dataBacking();
        if (pool) |p| p.give(a, backing) else a.free(backing);
        a.free(s.tokens);
        a.free(s.logits);
        a.destroy(s);
    }

    pub fn charge(s: *const Snap) u64 {
        return @sizeOf(Snap) + s.dataBacking().len + s.tokens.len * 4 + s.logits.len * 2;
    }
};

/// Payload data bytes copied for `at` tokens with up to `window` replay log rows.
pub fn dataBytes(c: *const Config, at: u32, window: u32) usize {
    const w: usize = @as(usize, c.kda_heads) * c.kda_dim;
    const kept: usize = @min(at, window);
    const recurrent = w * c.kda_dim * 4 + @as(usize, c.conv - 1) * 3 * w * 2 + kept * w * (3 * 4 + 3 * 2);
    const mla = @as(usize, at) * (c.kv_lora + c.rope) * 2;
    return recurrent * c.countKind(.kda) + mla * c.countKind(.mla);
}

pub fn bound(c: *const Config, at: u32, window: u32) u64 {
    const w = @as(u64, c.kda_heads) * c.kda_dim;
    const recurrent = w * c.kda_dim * 4 + @as(u64, c.conv - 1) * 3 * w * 2 + window * w * (3 * 4 + 3 * 2);
    const mla = @as(u64, at) * (c.kv_lora + c.rope) * 2;
    return @sizeOf(Snap) + @as(u64, at) * 4 + @as(u64, c.vocab) * 2 + recurrent * c.countKind(.kda) + mla * c.countKind(.mla);
}

fn runs(a: A, m: anytype, slot: u32, position: State.Stream) ![]kv_copy.Run {
    if (position.pos > m.state.limits.max_ctx or position.kept > m.state.limits.log_rows) return error.KimiSnapshotPosition;
    var out: std.ArrayList(kv_copy.Run) = .empty;
    errdefer out.deinit(a);
    const c = m.graph.c;
    const w: usize = @as(usize, c.kda_heads) * c.kda_dim;
    for (m.state.kda, m.state.mla) |maybe, mla| {
        if (maybe) |k| {
            const sizes = .{
                .{ "S", w * c.kda_dim * 4, w * c.kda_dim * 4 },
                .{ "conv", (c.conv - 1) * 3 * w * 2, (c.conv - 1) * 3 * w * 2 },
                .{ "log_a", m.state.limits.log_rows * w * 4, position.kept * w * 4 },
                .{ "log_k", m.state.limits.log_rows * w * 4, position.kept * w * 4 },
                .{ "log_u", m.state.limits.log_rows * w * 4, position.kept * w * 4 },
                .{ "log_x", m.state.limits.log_rows * 3 * w * 2, position.kept * 3 * w * 2 },
            };
            inline for (sizes) |entry| {
                const off = @as(usize, slot) * entry[1];
                const len = entry[2];
                try out.append(a, kv_copy.Run.fromSlice(@field(k, entry[0]).slice(u8, off + len)[off..]));
            }
        } else if (mla) |buffer| {
            const row = (c.kv_lora + c.rope) * 2;
            const off = @as(usize, slot) * m.state.limits.max_ctx * row;
            const len = @as(usize, position.pos) * row;
            try out.append(a, kv_copy.Run.fromSlice(buffer.slice(u8, off + len)[off..]));
        }
    }
    return out.toOwnedSlice(a);
}

/// Forward completion is synchronous; CPU copies read only shared buffers after their command has completed.
pub fn save(m: anytype, slot: u32, tokens: []const u32) !*Snap {
    return savePooled(m, null, slot, tokens);
}

/// Parallel save with optional `BufferPool` backing reuse across prompt-cache evictions.
pub fn savePooled(m: anytype, pool: ?*kv_copy.BufferPool, slot: u32, tokens: []const u32) !*Snap {
    const a = m.a;
    const position = m.state.streams[slot];
    if (!m.healthy.load(.acquire) or tokens.len != position.pos) return error.KimiSnapshotPosition;
    const list = try runs(a, m, slot, position);
    defer a.free(list);
    var size: usize = 0;
    for (list) |r| size += r.len;
    const s = try a.create(Snap);
    errdefer a.destroy(s);
    const raw = if (pool) |p| try p.takeReuse(a, size) else try a.alloc(u8, size);
    errdefer if (pool) |p| p.give(a, raw) else a.free(raw);
    const data = raw[0..size];
    const ids = try a.dupe(u32, tokens);
    errdefer a.free(ids);
    const logits = try a.dupe(u16, m.logits(slot));
    kv_copy.saveRuns(list, data);
    s.* = .{ .owner = m, .position = position, .data = data, .data_cap = raw.len, .tokens = ids, .logits = logits };
    return s;
}

pub fn restore(m: anytype, slot: u32, s: *const Snap, prompt: []const u32, at: u32) !void {
    if (!m.healthy.load(.acquire)) return error.KimiEngineFailed;
    // A prompt-cache restore must obey max_ctx before any cache buffer or last-logit copy.
    if (at > m.state.limits.max_ctx or s.position.pos > m.state.limits.max_ctx) return error.KimiSnapshotCapacity;
    try m.graph.c.checkEnd(0, s.position.pos);
    if (s.owner != @as(*anyopaque, @ptrCast(m)) or at != s.position.pos or at > prompt.len or
        !std.mem.eql(u32, prompt[0..at], s.tokens) or s.logits.len != m.graph.c.vocab) return error.KimiSnapshotPrefix;
    const list = try runs(m.a, m, slot, s.position);
    defer m.a.free(list);
    var size: usize = 0;
    for (list) |r| size += r.len;
    if (size != s.data.len) return error.KimiSnapshotShape;
    kv_copy.restoreRuns(list, &.{}, s.data);
    @memcpy(m.logits(slot), s.logits);
    m.state.streams[slot] = s.position;
}

test "Kimi prompt-cache restore checks max_ctx and the K3.1 ceiling before copying" {
    const Graph = struct { c: Config = .{} };
    const Model = struct {
        a: A = std.testing.allocator,
        healthy: std.atomic.Value(bool) = .init(true),
        graph: *Graph,
        state: State.State = undefined,
        pub fn logits(_: *@This(), _: u32) []u16 {
            unreachable;
        }
    };
    var graph: Graph = .{};
    var m: Model = .{ .graph = &graph };
    m.state.limits = .{ .slots = 1, .max_ctx = 32 };
    var saved: Snap = .{ .owner = &m, .position = .{ .pos = 33 }, .data = &.{}, .tokens = &.{}, .logits = &.{} };
    try std.testing.expectError(error.KimiSnapshotCapacity, restore(&m, 0, &saved, &.{}, 33));
    m.state.limits.max_ctx = 4096;
    graph.c.dsa = .{};
    saved.position.pos = 2048;
    try std.testing.expectError(error.K31ContextLimit, restore(&m, 0, &saved, &.{}, 2048));
}

test "Kimi snapshot bound includes recurrent logs even at the last prompt row" {
    const c: Config = .{};
    const base = bound(&c, 2047, 0);
    const logged = bound(&c, 2047, 16);
    const w: u64 = c.kdaWidth();
    try std.testing.expectEqual(@as(u64, c.countKind(.kda)) * 16 * w * 18, logged - base);
    try std.testing.expectEqual(@as(u64, c.countKind(.mla)) * (c.kv_lora + c.rope) * 2 + 4, bound(&c, 2047, 16) - bound(&c, 2046, 16));
}

test "Kimi snapshot: parallel savePooled, restore, and BufferPool recycle are bit-exact" {
    const a = std.testing.allocator;
    const HostBuf = struct {
        data: []u8,
        pub fn slice(b: @This(), comptime T: type, len: usize) []T {
            comptime std.debug.assert(T == u8);
            return b.data[0..len];
        }
    };
    const Kda = struct { S: HostBuf, conv: HostBuf, log_a: HostBuf, log_k: HostBuf, log_u: HostBuf, log_x: HostBuf };
    const FakeState = struct {
        limits: State.Limits,
        kda: []?Kda,
        mla: []?HostBuf,
        streams: []State.Stream,
    };
    const Graph = struct { c: Config };
    const Model = struct {
        a: A,
        healthy: std.atomic.Value(bool) = .init(true),
        graph: *Graph,
        state: FakeState,
        logit_buf: [2][]u16,
        pub fn logits(self: *@This(), slot: u32) []u16 {
            return self.logit_buf[slot];
        }
    };
    var cfg: Config = .{};
    cfg.kda_heads = 2;
    cfg.kda_dim = 4;
    cfg.conv = 4;
    cfg.kv_lora = 512;
    cfg.rope = 64;
    cfg.vocab = 8;
    const row = (cfg.kv_lora + cfg.rope) * 2;
    const max_ctx: usize = 8192;
    var mla_buf: HostBuf = .{ .data = try a.alloc(u8, 2 * max_ctx * row) };
    defer a.free(mla_buf.data);
    for (mla_buf.data, 0..) |*b, i| b.* = @truncate(i *% 19 ^ (i >> 8));
    var kda_arr = [_]?Kda{null};
    var mla_arr = [_]?HostBuf{mla_buf};
    var streams = [_]State.Stream{ .{ .pos = 8000, .kept = 0 }, .{ .pos = 0, .kept = 0 } };
    var l0 = [_]u16{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var l1 = [_]u16{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var graph: Graph = .{ .c = cfg };
    var model: Model = .{
        .a = a,
        .graph = &graph,
        .state = .{ .limits = .{ .slots = 2, .max_ctx = max_ctx, .log_rows = 4 }, .kda = &kda_arr, .mla = &mla_arr, .streams = &streams },
        .logit_buf = .{ &l0, &l1 },
    };
    const prompt = try a.alloc(u32, 8000);
    defer a.free(prompt);
    for (prompt, 0..) |*id, i| id.* = @intCast(i + 1);
    var pool: kv_copy.BufferPool = .{};
    defer pool.deinit(a);

    const snap = try savePooled(&model, &pool, 0, prompt);
    try std.testing.expect(snap.data.len >= kv_copy.parallel_threshold);
    const snap_ptr = snap.data.ptr;
    @memset(mla_buf.data[max_ctx * row ..][0 .. 8000 * row], 0xEE);
    try restore(&model, 1, snap, prompt, 8000);
    try std.testing.expectEqualSlices(u8, mla_buf.data[0 .. 8000 * row], mla_buf.data[max_ctx * row ..][0 .. 8000 * row]);
    try std.testing.expectEqualSlices(u16, &l0, &l1);
    snap.deinitPooled(a, &pool);
    try std.testing.expectEqual(@as(u64, 8000 * row), pool.spare());
    model.state.streams[1].pos = 7900;
    const want = 7900 * row;
    const fresh = @sizeOf(Snap) + 7900 * @sizeOf(u32) + l1.len * @sizeOf(u16);
    const budget = 8000 * row + fresh;
    try std.testing.expect(!pool.fitsSave(want, want, fresh, budget - 1));
    try std.testing.expect(pool.fitsSave(want, want, fresh, budget));
    const snap2 = try savePooled(&model, &pool, 1, prompt[0..7900]);
    try std.testing.expectEqual(snap_ptr, snap2.data.ptr);
    defer snap2.deinitPooled(a, &pool);
    try std.testing.expectEqual(budget, snap2.charge() + pool.spare());
}
