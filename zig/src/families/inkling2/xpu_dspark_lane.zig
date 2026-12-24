//! The DSpark drafter as the lane core's external drafter on the Intel GPU: it reads the target backend's tap windows.
const std = @import("std");
const lanes = @import("lanes");
const dsp = @import("xpu_dspark.zig");
const dsr = @import("xpu_dspark_run.zig");
const slots = @import("xpu_dspark_state.zig").max_slots;

const dr = lanes.drafter;
const Stream = lanes.Stream;

/// Acceptance by depth until a stream has its own, the lane core's prior for a chain of drafts.
const prior = [_]f64{ 0.7, 0.5, 0.4, 0.3 };

/// `Bk` is the target backend (slotOfStream), `Engine` the drafter engine it holds (`engine`, set at open).
pub fn Lane(comptime Bk: type, comptime Engine: type) type {
    return struct {
        const Self = @This();
        const Held = struct { out: dsr.Drafts = .{}, depth: u32 = 0 };

        backend: *Bk,
        engine: *Engine,
        step_ms: f64 = 5.0,
        held_: [slots]Held = @splat(.{}),
        who_: [slots]?*Stream = @splat(null), // the stream a slot is open for, freed by its own release

        pub fn init(backend: *Bk, engine: *Engine) Self {
            return .{ .backend = backend, .engine = engine };
        }

        pub fn drafter(l: *Self) dr.Drafter {
            return .{ .kind = "DSpark", .ptr = l, .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = absorbFn,
                .hold = holdFn,
                .held = heldFn,
                .release = releaseFn,
                .chances = chancesFn,
            } };
        }

        fn cast(ptr: *anyopaque) *Self {
            return @ptrCast(@alignCast(ptr));
        }

        fn slot(l: *Self, s: *Stream) !u32 {
            const i = l.backend.slotOfStream(s) orelse return error.DraftStreamUnknown;
            if (l.who_[i] != s) return error.DraftStreamUnknown;
            return i;
        }

        fn tapsFn(ptr: *anyopaque) []const u32 {
            const l = cast(ptr);
            return l.engine.g.tap_ids[0..l.engine.g.tap_count];
        }

        fn factsFn(ptr: *anyopaque) dr.Facts {
            const l = cast(ptr);
            return .{
                .depth = dsp.gamma,
                .step_ms = l.step_ms,
                .prior = &prior,
                .fixed_block = true,
                .chances = true,
                .stream_bytes = @intCast(l.engine.g.slotBytes(l.engine.st.cap)),
            };
        }

        fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
            const l = cast(ptr);
            const i = l.backend.slotOfStream(s) orelse return error.DraftStreamUnknown;
            if (l.who_[i] != null) return error.DraftStreamOpen;
            l.who_[i] = s;
            l.held_[i] = .{};
        }

        fn releaseFn(ptr: *anyopaque, s: *Stream) void {
            const l = cast(ptr);
            for (&l.who_, &l.held_) |*w, *h| if (w.* == s) {
                w.* = null;
                h.* = .{};
            };
        }

        /// The kept rows of a verify, from the target's tap window: rows the drafter holds already are skipped.
        fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
            const l = cast(ptr);
            const e = l.engine;
            const row_bytes: u64 = dsp.taps * e.g.hidden * 2;
            for (items) |item| {
                const i = try l.slot(item.stream);
                const f = item.features;
                if (f.space != .device or f.dtype != .bf16 or f.row_bytes != row_bytes or f.rows == 0) return error.DraftFeaturesUnsupported;
                if (item.rows != null) return error.TreesNotBuilt;
                if (f.buffer != e.st.window(i, 0)) return error.DraftFeaturesUnsupported;
                const end = item.start + f.rows;
                const held: u64 = e.st.end[i];
                if (end <= held) continue;
                const skip: u64 = if (item.start < held) held - item.start else 0;
                const row0 = f.offset / row_bytes + skip;
                const taps: dsr.Ptr = @ptrFromInt(f.buffer + row0 * e.g.hidden * 2);
                try e.absorb(i, @intCast(item.start + skip), @intCast(f.rows - skip), taps, dsp.win_rows);
            }
        }

        /// One block pass a stream; a hold past the context (or one the rows do not reach) is refused or filled.
        fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
            const l = cast(ptr);
            for (items) |item| {
                const i = try l.slot(item.stream);
                if (item.lanes != null) return error.TreesNotBuilt;
                if (item.depth == 0 or item.position == 0) return error.DraftDepth;
                const anchor: u32 = @intCast(item.position - 1);
                if (l.engine.st.end[i] != anchor) return error.DraftContextGap;
                const h = &l.held_[i];
                try l.engine.draft(i, anchor, item.pending, item.depth, &h.out);
                h.depth = @min(item.depth, dsp.gamma);
                // past the context the block cannot run: the pending token stands in, a draft the verify will refuse
                for (h.out.n..h.depth) |k| {
                    h.out.tokens[k] = item.pending;
                    h.out.chances[k] = 0;
                }
            }
        }

        fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
            const l = cast(ptr);
            for (streams, out) |s, tokens| {
                const h = &l.held_[try l.slot(s)];
                if (tokens.len > h.depth) return error.DraftHeldFewer;
                @memcpy(tokens, h.out.tokens[0..tokens.len]);
            }
        }

        fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
            const l = cast(ptr);
            const h = &l.held_[try l.slot(s)];
            if (out.len > h.depth) return false;
            @memcpy(out, h.out.chances[0..out.len]);
            return true;
        }
    };
}

test {
    _ = @import("xpu_dspark_lane_test.zig");
}
