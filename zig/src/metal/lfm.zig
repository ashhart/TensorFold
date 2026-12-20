//! Shared Metal state, snapshot, and load-time qualification helpers for LFM2-MoE and LFM3.
const std = @import("std");
const device_mod = @import("device.zig");
const residency_mod = @import("residency.zig");
const types = @import("types.zig");

const Real = For(struct {
    pub const Device = device_mod.Device;
    pub const Buffer = device_mod.Buffer;
    pub const ResidencySet = residency_mod.ResidencySet;
    pub const ResourceOptions = types.ResourceOptions;
});

pub const Storage = Real.Storage;
pub const Attention = Real.Attention;
pub const Mixer = Real.Mixer;
pub const initCacheBlocks = Real.initCacheBlocks;
pub const restoreConv = Real.restoreConv;
pub const commitCache = Real.commitCache;
pub const takeCache = Real.takeCache;
pub const keepCache = Real.keepCache;
pub const window = Real.window;
pub const cacheBytes = Real.cacheBytes;
pub const Snapshot = Real.Snapshot;
pub const Qualify = Real.Qualify;

/// Parameterized over the Metal binding type so host residency recorders reuse the same LFM helpers.
pub fn For(comptime Metal: type) type {
    return struct {
        const Ns = @This();
        const Device = Metal.Device;
        const Buffer = Metal.Buffer;
        const ResidencySet = Metal.ResidencySet;
        const shared_opts = Metal.ResourceOptions.shared | Metal.ResourceOptions.untracked;

        pub const Storage = struct {
            residency: ?ResidencySet.Follow = null,
            gpa: std.mem.Allocator,
            device: Device,
            buffers: std.ArrayList(Buffer) = .empty,

            pub fn alloc(self: *Ns.Storage, bytes: usize) !Buffer {
                const b = try self.device.buffer(@max(bytes, 16), shared_opts);
                errdefer b.deinit();
                try self.buffers.append(self.gpa, b);
                if (self.residency) |f| f.join(f.ctx, b);
                return b;
            }

            pub fn setResident(self: *Ns.Storage, hook: ?ResidencySet.Follow) void {
                for (self.buffers.items) |b| {
                    if (self.residency) |f| f.leave(f.ctx, b);
                    if (hook) |f| f.join(f.ctx, b);
                }
                self.residency = hook;
            }

            pub fn deinit(self: *Ns.Storage) void {
                self.setResident(null);
                for (self.buffers.items) |b| b.deinit();
                self.buffers.deinit(self.gpa);
            }
        };

        pub const Attention = struct { keys: Buffer, values: Buffer };
        pub const Mixer = union(enum) { conv: Buffer, attention: Ns.Attention };

        /// Allocate logits, KV, and zeroed conv buffers for an LFM stream cache.
        pub fn initCacheBlocks(
            comptime isAttention: anytype,
            memory: *Ns.Storage,
            blocks: []Ns.Mixer,
            kinds: anytype,
            capacity: usize,
            vocab: usize,
            kv_heads: usize,
            head_dim: usize,
            conv_bytes: usize,
        ) !Buffer {
            const logits = try memory.alloc(vocab * 2);
            for (blocks, kinds) |*b, kind| {
                if (isAttention(kind)) {
                    const bytes = capacity * kv_heads * head_dim * 2;
                    b.* = .{ .attention = .{ .keys = try memory.alloc(bytes), .values = try memory.alloc(bytes) } };
                } else {
                    const conv = try memory.alloc(conv_bytes);
                    @memset(conv.contents()[0..conv_bytes], 0);
                    b.* = .{ .conv = conv };
                }
            }
            return logits;
        }

        /// Restore every conv layer's state from `snapshots` at `row`.
        pub fn restoreConv(blocks: []Ns.Mixer, snapshots: anytype, conv_bytes: usize, row: usize) void {
            for (blocks, snapshots) |*b, snapshot| if (b.* == .conv) {
                @memcpy(b.conv.contents()[0..conv_bytes], (snapshot.?.contents() + row * conv_bytes)[0..conv_bytes]);
            };
        }

        /// Commit `rows` written at `base` into `cache`, restoring the tail conv state.
        pub fn commitCache(cache: anytype, scratch: anytype, conv_bytes: usize, base: usize, rows: usize, record: bool) void {
            Ns.restoreConv(&cache.blocks, scratch.snapshots, conv_bytes, if (record) base + rows - 1 else 0);
            if (record) cache.last = .{ .start = cache.len, .base = base, .rows = rows } else cache.last = null;
            cache.len += rows;
        }

        /// A recorded call's scratch row as the stream's latest: that row's conv state and logits.
        pub fn takeCache(cache: anytype, scratch: anytype, vocab: usize, conv_bytes: usize, row: usize) void {
            Ns.restoreConv(&cache.blocks, scratch.snapshots, conv_bytes, row);
            @memcpy(cache.logits.contents()[0 .. vocab * 2], (scratch.logits.contents() + row * vocab * 2)[0 .. vocab * 2]);
        }

        /// Keep prefix `path` of the last recorded round, restoring its conv state and logits if shorter.
        pub fn keepCache(cache: anytype, scratch: anytype, vocab: usize, conv_bytes: usize, path: []const u32) !void {
            const last = cache.last orelse return error.NothingToKeep;
            if (path.len == 0 or path.len > last.rows) return error.NothingToKeep;
            for (path, 0..) |p, i| if (p != i) return error.UnsupportedLfmTree;
            cache.last = null;
            if (path.len == last.rows) return;
            Ns.takeCache(cache, scratch, vocab, conv_bytes, last.base + path.len - 1);
            cache.len = last.start + path.len;
        }

        /// Served window: --context or checkpoint clamped to `max_context`; null if --context is out of range.
        pub fn window(checkpoint: usize, max_context: usize, requested: ?i64) ?usize {
            const most = @min(checkpoint, max_context);
            const w = requested orelse return most;
            return if (w >= 1 and w <= most) @as(usize, @intCast(w)) else null;
        }

        /// Bytes a stream cache holds at `capacity` positions: logits, conv windows, and per-layer KV.
        pub fn cacheBytes(
            comptime isAttention: anytype,
            kinds: anytype,
            vocab: usize,
            kv_heads: usize,
            head_dim: usize,
            conv_bytes: usize,
            capacity: usize,
        ) u64 {
            var total: u64 = vocab * 2;
            for (kinds) |kind| total += if (isAttention(kind)) 2 * @as(u64, capacity) * kv_heads * head_dim * 2 else conv_bytes;
            return total;
        }

        /// Snapshot serialization/deserialization shared across LFM2-MoE and LFM3 Metal caches.
        pub fn Snapshot(comptime Spec: anytype) type {
            const c = Spec.c;
            const st = Spec.st;
            const Snap = Spec.Snap;
            const row_bytes = c.kv_heads * c.head_dim * 2;
            return struct {
                pub fn bytes(kinds: *const [c.layers]Spec.Kind, at: u32) u64 {
                    var n: u64 = 0;
                    for (kinds) |kind| n += if (Spec.isAttention(kind)) 2 * @as(u64, at) * row_bytes else st.conv_bytes;
                    return n;
                }

                pub fn save(gpa: std.mem.Allocator, kinds: *const [c.layers]Spec.Kind, cache: *const st.Cache, at: u32) !*Snap {
                    if (cache.len != at or at > cache.capacity) return error.LfmSnapshotPosition;
                    const snap = try gpa.create(Snap);
                    errdefer gpa.destroy(snap);
                    snap.* = .{ .at = at, .bytes = try gpa.alloc(u8, bytes(kinds, at)) };
                    var off: usize = 0;
                    for (cache.blocks) |b| switch (b) {
                        .conv => |conv| {
                            @memcpy(snap.bytes[off..][0..st.conv_bytes], conv.contents()[0..st.conv_bytes]);
                            off += st.conv_bytes;
                        },
                        .attention => |kv| for ([_]Buffer{ kv.keys, kv.values }) |buf| {
                            for (0..c.kv_heads) |h| {
                                const n = at * c.head_dim * 2;
                                @memcpy(snap.bytes[off..][0..n], (buf.contents() + h * cache.capacity * c.head_dim * 2)[0..n]);
                                off += n;
                            }
                        },
                    };
                    return snap;
                }

                pub fn restore(cache: *st.Cache, snap: *const Snap) !void {
                    if (cache.len != 0 or snap.at > cache.capacity) return error.LfmSnapshotPosition;
                    var expected: usize = 0;
                    for (cache.blocks) |b| expected += if (b == .conv) st.conv_bytes else 2 * snap.at * row_bytes;
                    if (snap.bytes.len != expected) return error.LfmSnapshotSize;
                    var off: usize = 0;
                    for (&cache.blocks) |*b| switch (b.*) {
                        .conv => |conv| {
                            @memcpy(conv.contents()[0..st.conv_bytes], snap.bytes[off..][0..st.conv_bytes]);
                            off += st.conv_bytes;
                        },
                        .attention => |kv| for ([_]Buffer{ kv.keys, kv.values }) |buf| {
                            for (0..c.kv_heads) |h| {
                                const n = snap.at * c.head_dim * 2;
                                @memcpy((buf.contents() + h * cache.capacity * c.head_dim * 2)[0..n], snap.bytes[off..][0..n]);
                                off += n;
                            }
                        },
                    };
                    cache.len = snap.at;
                    cache.last = null;
                }

                pub fn drop(gpa: std.mem.Allocator, snap: *Snap) void {
                    if (@hasField(Snap, "draft")) {
                        if (snap.draft) |d| gpa.free(d);
                    }
                    gpa.free(snap.bytes);
                    gpa.destroy(snap);
                }
            };
        }

        /// Load-time exactness qualification gate shared across LFM2-MoE and LFM3 Metal engines.
        pub fn Qualify(comptime Spec: anytype) type {
            const Model = Spec.Model;
            const st = Spec.st;
            const fwd = Spec.fwd;
            const c = Spec.c;
            return struct {
                pub fn equal(a: *const st.Cache, b: *const st.Cache) !void {
                    if (a.len != b.len) return error.LfmCacheLengthMismatch;
                    if (!std.mem.eql(u8, a.logits.contents()[0 .. c.vocab * 2], b.logits.contents()[0 .. c.vocab * 2])) return error.LfmCommittedLogitsMismatch;
                    for (a.blocks, b.blocks) |x, y| switch (x) {
                        .conv => |s| if (!std.mem.eql(u8, s.contents()[0..st.conv_bytes], y.conv.contents()[0..st.conv_bytes])) return error.LfmConvStateMismatch,
                        .attention => |kv| {
                            for ([_]Buffer{ kv.keys, kv.values }, [_]Buffer{ y.attention.keys, y.attention.values }) |ab, bb| {
                                for (0..c.kv_heads) |h| {
                                    const ao = h * a.capacity * c.head_dim * 2;
                                    const bo = h * b.capacity * c.head_dim * 2;
                                    const n = a.len * c.head_dim * 2;
                                    if (!std.mem.eql(u8, (ab.contents() + ao)[0..n], (bb.contents() + bo)[0..n])) return error.LfmAttentionCacheMismatch;
                                }
                            }
                        },
                    };
                }

                pub fn check(m: *Model, wide: *st.Scratch) !void {
                    const kinds = Spec.kindsOf(&m.config);
                    var solo = try st.Scratch.init(m.gpa, m.device, kinds, 1);
                    defer solo.deinit();
                    var caches: [4]st.Cache = undefined;
                    var initialized: usize = 0;
                    defer for (caches[0..initialized]) |*cache| cache.deinit();
                    for (&caches) |*cache| {
                        cache.* = try st.Cache.init(m.gpa, m.device, kinds, 64 + initialized);
                        initialized += 1;
                    }
                    const ids = [_]u32{ 825, 264, 15352, 4829, 9944, 13, 271, 279, 854, 22373, 825, 264, 15352, 4829, 9944, 13, 42, 264, 271, 279, 15352, 854, 13, 4829, 825, 22373, 9944, 264, 271, 42, 13, 279 };
                    for (&caches, 0..) |*cache, i| {
                        const rows: usize = if (i % 2 == 0) 1 else 3;
                        try fwd.run(m, wide, &.{.{ .cache = cache, .rows = rows }}, ids[0..rows], false, .last);
                    }
                    try fwd.run(m, wide, &.{ .{ .cache = &caches[0], .rows = 16 }, .{ .cache = &caches[1], .rows = 16 } }, &ids, true, .all);
                    for (0..2) |stream| {
                        for (0..16) |r| {
                            try fwd.run(m, &solo, &.{.{ .cache = &caches[stream + 2], .rows = 1 }}, ids[stream * 16 + r ..][0..1], false, .all);
                            const actual = (wide.logits.contents() + (stream * 16 + r) * c.vocab * 2)[0 .. c.vocab * 2];
                            if (!std.mem.eql(u8, actual, solo.logits.contents()[0 .. c.vocab * 2])) return error.LfmWindowLogitsMismatch;
                        }
                        try equal(&caches[stream], &caches[stream + 2]);
                    }
                    try caches[0].keep(wide, &.{ 0, 1, 2 });
                    try caches[1].keep(wide, &.{0});
                    for (0..2) |stream| {
                        var fresh = try st.Cache.init(m.gpa, m.device, kinds, 64);
                        defer fresh.deinit();
                        const prefix: usize = if (stream == 0) 1 else 3;
                        const kept: usize = if (stream == 0) 3 else 1;
                        for (0..prefix) |r| try fwd.run(m, &solo, &.{.{ .cache = &fresh, .rows = 1 }}, ids[r..][0..1], false, .last);
                        for (0..kept) |r| try fwd.run(m, &solo, &.{.{ .cache = &fresh, .rows = 1 }}, ids[stream * 16 + r ..][0..1], false, .all);
                        try equal(&caches[stream], &fresh);
                    }
                }
            };
        }
    };
}

test "metal lfm: window clamp and cacheBytes match bool and enum layer schedules" {
    try std.testing.expectEqual(@as(?usize, 131072), window(262144, 131072, null));
    try std.testing.expectEqual(@as(?usize, 70000), window(131074, 131072, 70000));
    try std.testing.expectEqual(@as(?usize, null), window(131074, 131072, 131073));
    try std.testing.expectEqual(@as(?usize, null), window(131072, 131072, 0));

    const isAttn = struct {
        fn f(a: bool) bool {
            return a;
        }
    }.f;
    const sched = [_]bool{ false, true, false, true };
    try std.testing.expectEqual(
        @as(u64, 100 * 2 + 2 * 512 + 2 * 2 * 16 * 4 * 64 * 2),
        cacheBytes(isAttn, &sched, 100, 4, 64, 512, 16),
    );
}
