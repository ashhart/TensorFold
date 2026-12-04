//! The lane backend's side of an external drafter: the tap plan, each lane's ring, and the features it reads.
//! Adapted from drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark (Apache-2.0).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const wt = @import("cuda_prompt_wt.zig");
const taps = @import("cuda_batch_taps.zig");
const be = lanes.backend;

/// Rows a verify or a round writes past what the drafter's window keeps (its absorbs come every round).
const slack: usize = 128;

/// The ring's rows for prompt passes of `chunk` rows: a whole pass, or the drafter's 2,048-row window, and the slack.
pub fn ringRows(chunk: usize) usize {
    return @max(chunk, 2048) + slack;
}

pub fn Taps(comptime Cuda: type) type {
    return struct {
        fn of(ptr: *anyopaque) *Cuda {
            return @ptrCast(@alignCast(ptr));
        }

        /// The drafter's layers, told before any stream opens; each pass then fills the rings.
        pub fn prepare(ptr: *anyopaque, layers: []const u32) anyerror!void {
            const self = of(ptr);
            if (self.lanes.count() != 0) return error.TapsAfterStreams;
            if (self.ranks != null or self.head == null) return error.FlashNextDrafterNeedsOneRankAndHead;
            if (@import("cuda_round_graph.zig").enabled()) return error.DecodeGraphWithDrafter;
            var plan: taps.Plan = .{ .ring_rows = ringRows(self.engine.chunk) };
            if (layers.len == 0 or layers.len > plan.layers.len) return error.BadTap;
            // a tap is read at the next layer's read-out: the last layer has none, and layer 1's holds the n-gram rows
            for (layers) |t| if (t + 1 >= wt.layers_n or t + 1 == wt.ple_layer) return error.BadTap;
            @memcpy(plan.layers[0..layers.len], layers);
            plan.n = layers.len;
            plan.mode = std.enums.fromInt(taps.Mode, try @import("sys").environment.read(usize, "TF_FLASHNEXT_TAP", @intFromEnum(taps.Mode.mixed))) orelse return error.BadTap;
            taps.plan = plan;
            std.log.info("flashnext: a drafter taps {d} layers ({s} of the streams), {d} ring rows a stream", .{ plan.n, @tagName(plan.mode), plan.ring_rows });
        }

        /// A new lane's ring, when a drafter taps.
        pub fn attach(self: *Cuda, l: anytype) !void {
            if (!taps.on()) return;
            var ring = try cuda.DeviceBuffer.alloc(self.engine.driver, taps.plan.ring_rows * taps.plan.rowBytes());
            errdefer ring.free();
            try taps.bind(l.seq.gen, ring.ptr);
            l.taps = ring;
        }

        pub fn detach(l: anytype) void {
            if (l.taps) |*ring| {
                taps.unbind(l.seq.gen);
                ring.free();
            }
            l.taps = null;
        }

        /// A wholly kept window stays open until the head's next draft settles it; with a drafter outside, here.
        pub fn settle(self: *Cuda, l: anytype) !void {
            if (!taps.on()) return;
            const d = &l.draft.?;
            if (d.open) try self.ops().rollback(&l.seq, d, d.rows);
        }

        fn rows(self: *Cuda, l: anytype, start: u64, count: u32) !be.Features {
            _ = self;
            const ring = l.taps orelse return error.NoTaps;
            return .{ .buffer = ring.ptr, .offset = start, .rows = count, .row_bytes = @intCast(taps.plan.rowBytes()), .space = .device, .dtype = .bf16 };
        }

        /// Rows [start, start + count) of the stream's ring: its `offset` is the first row's position.
        pub fn features(ptr: *anyopaque, s: *lanes.Stream, layers: []const u32, start: u64, count: u32) anyerror!be.Features {
            const self = of(ptr);
            if (layers.len != taps.plan.n) return error.TapsMismatch;
            const l = try self.lane(s);
            if (start + count > l.seq.fed) return error.RowsNotHeld;
            return rows(self, l, start, count);
        }

        /// The prompt pass, each chunk's rows handed to the drafter while the ring still holds them.
        pub fn prefill(ptr: *anyopaque, s: *lanes.Stream, layers: []const u32, sink: be.FeatureSink) anyerror!void {
            const self = of(ptr);
            if (layers.len != taps.plan.n) return error.TapsMismatch;
            const l = try self.open(s);
            while (!s.yields()) {
                const at = l.filled orelse return;
                const done = try self.step(s, l, 0);
                const to: usize = l.filled orelse s.prompt().len;
                if (to > at) try sink.take(sink.ptr, s, try rows(self, l, at, @intCast(to - at)), at);
                if (done) return;
            }
            s.keepInterruptedPrefill(@intCast(l.filled.?));
            return error.Yielded;
        }
    };
}

/// `--drafter DIR` over the loaded engine `p` (cuda_dflash.zig), as native/cuda_drafted.zig calls it.
pub fn openDrafter(comptime Cuda: type) fn (std.mem.Allocator, std.Io, *anyopaque, []const u8, u8) anyerror!@import("cuda_dflash.zig").Opened {
    return struct {
        fn open(gpa: std.mem.Allocator, io: std.Io, p: *anyopaque, dir: []const u8, bits: u8) anyerror!@import("cuda_dflash.zig").Opened {
            const own: *Cuda = @ptrCast(@alignCast(p));
            if (own.ranks != null or own.head == null) return error.FlashNextDrafterNeedsOneRankAndHead;
            const opened = try @import("cuda_dflash.zig").open(gpa, io, own.engine, own.stream, &own.glue, ringRows(own.engine.chunk), dir, bits);
            errdefer opened.close(opened.ctx);
            // the depth rule prices a window by its rows: one row and eight timed here, the rest on their line
            const one = try windowMs(own, io, 1);
            const eight = try windowMs(own, io, 8);
            @import("cuda_dflash.zig").setCosts(opened.ctx, one, @max(0, eight - one) / 7.0);
            return opened;
        }
    }.open;
}

/// The quickest of three passes of `rows` rows on a scratch sequence, in ms.
fn windowMs(own: anytype, io: std.Io, rows: usize) !f64 {
    var seq = try own.engine.newSeq(64);
    defer seq.deinit(own.gpa);
    var ids: [8]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(1000 + i);
    var best: f64 = std.math.inf(f64);
    for (0..3) |_| {
        try own.stream.synchronize();
        const t0 = std.Io.Clock.awake.now(io);
        try own.engine.forward(@TypeOf(own.tri()), own.tri(), &seq, ids[0..rows], .{});
        try own.stream.synchronize();
        best = @min(best, @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6);
    }
    return best;
}

test "a ring holds a whole prompt pass or the drafter's window, and the slack" {
    try std.testing.expectEqual(@as(usize, 2176), ringRows(64));
    try std.testing.expectEqual(@as(usize, 8320), ringRows(8192));
}
