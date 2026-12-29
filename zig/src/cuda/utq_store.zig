//! Device placement of verified trellis ranges. Auxiliary and passthrough weights belong to the family loader.
const std = @import("std");
const Driver = @import("driver.zig").Driver;
const Buffer = @import("memory.zig").DeviceBuffer;

pub fn Store(comptime utq: type) type {
    const uc = @import("utq.zig").Backend(utq);
    return struct {
        const Self = @This();
        const Range = struct { file: u64, device: usize, len: usize };
        const Entry = struct { weight: uc.DenseWeight, kind: utq.Kind };
        arena: std.heap.ArenaAllocator,
        weights: std.StringHashMapUnmanaged(Entry) = .empty,
        data: ?Buffer = null,

        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, d: *const Driver) !Self {
            var cp = try utq.plan.buildCheckpointPlan(a, io, dir, .{ .strict_utq = false });
            defer cp.deinit();
            return loadPlan(a, io, dir, d, &cp);
        }

        pub fn loadPlan(a: std.mem.Allocator, io: std.Io, dir: []const u8, d: *const Driver, cp: *const utq.plan.CheckpointPlan) !Self {
            try utq.luts.verifyCanonical();
            const bytes = try cp.deviceTrellisBytes();
            var store: Self = .{ .arena = .init(a) };
            errdefer store.deinit();
            const data = try Buffer.alloc(d, bytes);
            store.data = data;
            try data.upload(0, utq.luts.canonical_blob);
            const staging = try a.alloc(u8, @min(bytes, 8 << 20));
            defer a.free(staging);
            const root = try std.Io.Dir.cwd().realPathFileAlloc(io, dir, a);
            defer a.free(root);
            var cursor: usize = utq.luts.canonical_blob.len;
            for (cp.shards) |rel| {
                var ranges: std.ArrayList(Range) = .empty;
                defer ranges.deinit(a);
                try store.indexShard(a, cp, rel, data.ptr, &cursor, &ranges);
                if (ranges.items.len == 0) continue;
                const path = try utq.paths.resolveContainedRegularFile(a, io, root, dir, rel);
                defer a.free(path);
                const file = try std.Io.Dir.cwd().openFile(io, path, .{});
                defer file.close(io);
                for (ranges.items) |r| {
                    var pos: usize = 0;
                    while (pos < r.len) {
                        const part = staging[0..@min(staging.len, r.len - pos)];
                        if (try file.readPositionalAll(io, part, r.file + pos) != part.len) return error.TruncatedUtqShard;
                        try data.upload(r.device + pos, part);
                        pos += part.len;
                    }
                }
            }
            if (cursor != bytes) return error.UtqPlacementMismatch;
            return store;
        }

        fn reserve(a: std.mem.Allocator, ranges: *std.ArrayList(Range), cursor: *usize, off: u64, size: u64) !usize {
            const pos = cursor.*;
            const len = std.math.cast(usize, size) orelse return error.Overflow;
            cursor.* = try std.math.add(usize, pos, len);
            try ranges.append(a, .{ .file = off, .device = pos, .len = len });
            return pos;
        }

        fn indexShard(self: *Self, a: std.mem.Allocator, cp: *const utq.plan.CheckpointPlan, rel: []const u8, base: u64, cursor: *usize, ranges: *std.ArrayList(Range)) !void {
            var signs: std.StringHashMapUnmanaged(usize) = .empty;
            defer signs.deinit(a);
            const mem = self.arena.allocator();
            for (cp.trellis.values()) |t| {
                if (t.kind == .embedding) continue;
                if (!std.mem.eql(u8, rel, t.shard_rel)) continue;
                const rate = try t.expertPair(0);
                const bit = utq.plan.pairBit(rate.codebook, rate.bpw_x2) orelse return error.InvalidRateCodebook;
                var mask = @as(u32, 1) << bit;
                var offsets: u64 = 0;
                var pairs: u64 = 0;
                if (t.rate == .per_expert) {
                    const r = t.rate.per_expert;
                    mask = r.pair_mask;
                    offsets = base + cursor.*;
                    pairs = offsets + t.experts * @sizeOf(u64);
                    if (self.data) |data| {
                        const codes = try a.alloc(u8, t.experts);
                        defer a.free(codes);
                        for (codes, r.bpw_x2, r.codebook) |*dst, bpw, cb| dst.* = (@backingInt(cb) << 4) | bpw;
                        try data.upload(cursor.*, std.mem.sliceAsBytes(r.word_offsets));
                        try data.upload(@intCast(pairs - base), codes);
                    }
                    cursor.* = try std.math.add(usize, cursor.*, @intCast(try t.tableBytes()));
                }
                if (t.nPad() > std.math.maxInt(i32) or t.kPad() > std.math.maxInt(i32) or
                    t.experts > std.math.maxInt(u32) or t.kPad() % 128 != 0) return error.InvalidUtqShape;
                const su = try signs.getOrPut(a, t.signs_name);
                if (!su.found_existing) su.value_ptr.* = try reserve(a, ranges, cursor, t.signs_off, t.signs_bytes);
                const name = try mem.dupe(u8, utq.plan.canonicalPrefix(t.prefix));
                try self.weights.putNoClobber(mem, name, .{ .kind = t.kind, .weight = .{
                    .e_word_off = offsets,
                    .e_rate_cb = pairs,
                    .pair_mask = mask,
                    .words = base + try reserve(a, ranges, cursor, t.words_off, t.words_bytes),
                    .scales = base + try reserve(a, ranges, cursor, t.scales_off, t.scales_bytes),
                    .signs = base + su.value_ptr.*,
                    .lut_i8 = base + rate.codebook.offset(),
                    .n = @intCast(t.nPad()),
                    .k = @intCast(t.kPad()),
                    .eff_n = @intCast(t.orig_n),
                    .eff_k = @intCast(t.orig_k),
                    .num_experts = @intCast(t.experts),
                    .signs_shared = !t.signs_per_expert,
                    .bpw_x2 = rate.bpw_x2,
                    .codebook = rate.codebook,
                } });
            }
        }

        /// Exercise the same range planner and name lookup as upload, with synthetic device offsets.
        pub fn dryRun(a: std.mem.Allocator, cp: *const utq.plan.CheckpointPlan) !Self {
            var store: Self = .{ .arena = .init(a) };
            errdefer store.deinit();
            var cursor: usize = utq.luts.canonical_blob.len;
            var ranges: std.ArrayList(Range) = .empty;
            defer ranges.deinit(a);
            for (cp.shards) |rel| try store.indexShard(a, cp, rel, 0, &cursor, &ranges);
            if (cursor != try cp.deviceTrellisBytes())
                return error.UtqPlacementMismatch;
            return store;
        }

        fn get(self: *const Self, name: []const u8, kind: utq.Kind) ?uc.DenseWeight {
            const entry = self.weights.get(utq.plan.canonicalPrefix(name)) orelse return null;
            return if (entry.kind == kind) entry.weight else null;
        }

        pub fn getDense(self: *const Self, name: []const u8) ?uc.DenseWeight {
            return self.get(name, .dense);
        }

        pub fn getMoe(self: *const Self, name: []const u8) ?uc.MoeWeight {
            return self.get(name, .moe);
        }

        pub fn deinit(self: *Self) void {
            if (self.data) |*data| data.free();
            self.arena.deinit();
            self.* = undefined;
        }
    };
}
