const std_root = @import("std");
const flashnext_geom = @import("cuda_shape.zig");

pub const tp_shared_mtp = "TF_FLASHNEXT_TP_SHARED_MTP";
/// The switch read once a process: 0 unread, 1 off, 2 on (tests store 1 or 2 here).
pub var tp_shared_mtp_state = std_root.atomic.Value(u8).init(0);

/// TF_FLASHNEXT_TP_SHARED_MTP=1: at CUDA TP=2 with multiple lanes, retain Flash Next's untimed shared MTP policy.
pub fn tpSharedMtp() bool {
    const seen = tp_shared_mtp_state.load(.monotonic);
    if (seen != 0) return seen == 2;
    const on = @import("sys").environment.read(bool, tp_shared_mtp, false) catch false;
    tp_shared_mtp_state.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Flash Next's lane prices on CUDA: timed forward windows, shared passes and a chained draft step, at load.
        const std = @import("std");
        const builtin = @import("builtin");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const cuda_config = @import("cuda_config.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const lane_cache = @import("cuda_lane_cost_cache.zig").NS(S);
        const config = lanes.config;
        const cache = lanes.cost_cache;

        /// Windows a lone stream prices: as many rows as the widest served window holds.
        pub const max_window = mtp.max_rows;
        /// Rows a shared pass prices: a drafted round's rows at most (mtp.round_rows).
        pub const max_shared = mtp.round_rows;
        /// Rows every timed window follows: a reply's next tokens behind a scratch prompt.
        pub const scratch_prefix = 32;
        /// Streams a round takes at most, as cuda_lanes.zig's round_streams.
        const round_streams = 32;
        /// Untimed warm passes before timing: the first captures or runs eager, the second confirms replay.
        const warm_passes = 2;
        /// Shared pass timed runs after two warm passes: replays, or eager when pocket reads are all.
        const shared_runs = 3;
        /// Widths the lone sweep times: a window's fixed cost, then the rows its slope turns on.
        const lone_anchors = [_]usize{ 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48 };
        /// Rows the shared sweep times past one window: anchors either side of a round's widest passes.
        const shared_anchors = [_]usize{ 40, 48, 56, 64 };

        /// A load's measured lane prices: windows by rows, shared passes by total rows, and one chained draft's step.
        pub const Costs = struct {
            window: [max_window]config.Cost = undefined,
            windows: usize = 0,
            shared: [max_shared]config.Cost = undefined,
            shareds: usize = 0,
            step_ms: f64 = 0,
        };

        /// TF_FLASHNEXT_LANE_PRICES=1 lets measured prices schedule the lanes; off (the default), nothing is measured.
        pub fn pricesOn() bool {
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_LANE_PRICES", false) catch false;
        }

        /// The loader's facts: the base facts, with the untimed MTP profile when the sweep was off (sharedMtp).
        pub fn facts(drafting: bool, priced_on: bool, measured: ?*const Costs, depth: usize, greedy: usize, batched: bool) lanes.Model {
            var m = baseFacts(drafting, priced_on, measured, depth, greedy, batched);
            sharedMtp(&m, priced_on, 1); // native host keeps it for one rank and >1 streams (Model.servedBy)
            return m;
        }

        /// Model facts; with `priced_on` and valid measured prices they price rounds, else node-chance rule.
        pub fn baseFacts(drafting: bool, priced_on: bool, measured: ?*const Costs, depth: usize, greedy: usize, batched: bool) lanes.Model {
            const priced: ?*const Costs = if (drafting and priced_on) (if (measured) |m| (if (valid(m)) m else null) else null) else null;
            return .{
                .exact_width = if (drafting) @intCast(mtp.window()) else 2,
                .first_copy_rows = if (drafting) mtp.max_chain + 1 else 0,
                .gpu_tokens = false,
                .mtp = drafting,
                .speculate = drafting,
                .speculate_early = false,
                .drafts = if (drafting) @intCast(@max(depth, greedy)) else 0,
                // priced rounds choose their depth from the tables; unpriced ones keep main's node-chance path
                .draft_probabilities = drafting and priced == null,
                .streams_exact = true,
                .hidden_rows = true,
                .batch_rows = if (drafting) mtp.round_rows else round_streams,
                .max_streams = round_streams,
                .draft_streams = drafting and batched,
                // timed windows price a lone stream; a shared round is priced by its own total rows
                .window_costs = if (priced) |m| m.window[0..m.windows] else &.{},
                .window_costs_lone = priced != null,
                .shared_costs = if (priced) |m| m.shared[0..m.shareds] else &.{},
                .shared_heads = priced != null, // facts() may opt in to untimed MTP below
                .mtp_step_ms = if (priced) |m| m.step_ms else 0,
                // one batched head pass drafts every stream's chain: a later draft costs one more row's step
                .draft_step_ms = if (priced != null and batched) priced.?.step_ms else 0,
            };
        }

        /// Keep Flash Next's served node-chance policy at 1 rank (or 2 ranks when TF_FLASHNEXT_TP_SHARED_MTP=1).
        pub fn sharedMtp(m: *lanes.Model, requested: bool, ranks: usize) void {
            const ranks_ok = ranks == 1 or (ranks == 2 and tpSharedMtp());
            if (!std.meta.eql(S, flashnext_geom.flashnext) or requested or !ranks_ok) return;
            if (!m.mtp or !m.draft_probabilities or m.shared_costs.len != 0) return;
            m.shared_heads = true;
            m.shared_price_policy = .flashnext_cuda_mtp;
        }

        /// Whether every used entry was timed: in row order, positive and finite, ascending, step > 0.
        pub fn valid(c: *const Costs) bool {
            if (c.windows < 1 or c.windows > max_window) return false;
            if (c.shareds < c.windows or c.shareds > max_shared) return false;
            if (!positive(c.step_ms)) return false;
            for (c.window[0..c.windows], 1..) |x, i| if (x.width != i or !positive(x.ms)) return false;
            for (c.window[1..c.windows], c.window[0 .. c.windows - 1]) |x, before| if (x.ms < before.ms) return false;
            for (c.shared[0..c.shareds], 1..) |x, i| if (x.width != i or !positive(x.ms)) return false;
            for (c.shared[1..c.shareds], c.shared[0 .. c.shareds - 1]) |x, before| if (x.ms < before.ms) return false;
            return true;
        }

        fn positive(ms: f64) bool {
            return ms > 0 and std.math.isFinite(ms);
        }

        /// The widths 1 .. width the lone sweep times: the fixed list's, then the widest window itself.
        pub fn loneAnchors(width: usize, out: []usize) usize {
            if (width == 0) return 0;
            var n: usize = 0;
            for (lone_anchors) |w| if (w <= width) {
                out[n] = w;
                n += 1;
            };
            if (out[n - 1] != width) {
                out[n] = width;
                n += 1;
            }
            return n;
        }

        /// The rows past one window the shared sweep times, its widest round's rows last.
        pub fn sharedAnchors(width: usize, rows: usize, out: []usize) usize {
            var n: usize = 0;
            for (shared_anchors) |r| if (r > width and r <= rows) {
                out[n] = r;
                n += 1;
            };
            if (n == 0 or out[n - 1] != rows) {
                out[n] = rows;
                n += 1;
            }
            return n;
        }

        /// Rows 1 .. anchors' last, interpolated between the timed anchors; a wider pass is never cheaper.
        pub fn fillGrid(ms: []f64, anchors: []const usize, values: []const f64) void {
            var a: usize = 0;
            for (ms, 0..) |*m, i| {
                const row = i + 1;
                while (a + 1 < anchors.len and anchors[a + 1] <= row) a += 1;
                if (anchors[a] == row) {
                    m.* = values[a];
                    continue;
                }
                const lo = anchors[a];
                const hi = anchors[a + 1];
                m.* = values[a] + (values[a + 1] - values[a]) * @as(f64, @floatFromInt(row - lo)) / @as(f64, @floatFromInt(hi - lo));
            }
            for (ms[1..], ms[0 .. ms.len - 1]) |*x, before| x.* = @max(x.*, before);
        }

        /// Rows past `first` (`first_ms`) up to last anchor, interpolated and never cheaper than prior row.
        pub fn fillTail(ms: []f64, first: usize, first_ms: f64, anchors: []const usize, values: []const f64) void {
            var prev_row = first;
            var prev = first_ms;
            for (anchors, values) |row, value| {
                var gap = prev_row + 1;
                while (gap < row) : (gap += 1) ms[gap - 1] = prev + (value - prev) * @as(f64, @floatFromInt(gap - prev_row)) / @as(f64, @floatFromInt(row - prev_row));
                ms[row - 1] = value;
                prev_row = row;
                prev = value;
            }
            for (ms[1..], ms[0 .. ms.len - 1]) |*x, before| x.* = @max(x.*, before);
        }

        /// Prompt rows the scratch prefill keeps: enough that its head pass fits in reserved batch scratch.
        pub fn scratchPrefix(avail: usize) usize {
            return @min(scratch_prefix, @max(2, avail / 2));
        }

        /// Head rows after a scratch prefill of `prefix` rows: rows 2 .. prefix, the first waiting to absorb.
        pub fn headAfterPrefill(prefix: usize) usize {
            return prefix - 1;
        }

        /// First of two post-prefill rows a chained draft absorbs: the last two hidden rows the head saw.
        pub fn chainedBase(prefix: usize) usize {
            std.debug.assert(prefix >= 2);
            return prefix - 2;
        }

        /// Widest pass the reserved scratch can time without growing, or null if it cannot hold a window.
        pub fn rowCap(avail: usize, chunk: usize, window: usize) ?usize {
            if (avail < window or chunk < window) return null;
            return @max(window, @min(mtp.round_rows, avail, chunk));
        }

        /// Times anchors through a caller stream: `reset` before every pass, inheriting no pos or capture.
        pub fn measure(s: anytype, out: *Costs) !void {
            defer s.finish();
            const width = s.width();
            const rows = s.rows();
            if (width < 1 or width > max_window) return error.UnsupportedLaneCosts;
            if (rows < width or rows > max_shared) return error.UnsupportedLaneCosts;
            if (s.sharedOn() and rows <= width) return error.UnsupportedLaneCosts;
            out.* = .{};
            var anchors: [lone_anchors.len + 1]usize = undefined;
            var lone: [lone_anchors.len + 1]f64 = undefined;
            var win_ms: [max_window]f64 = @splat(0);
            var sh_ms: [max_shared]f64 = @splat(0);
            const na = loneAnchors(width, &anchors);
            for (anchors[0..na]) |w| for (0..warm_passes) |_| {
                s.reset();
                _ = try s.lone(w); // untimed: the width's first launch and then its warm replay
            };
            for (anchors[0..na], 0..) |w, i| {
                var best = std.math.inf(f64);
                for (0..lanes.cost_rule.reps) |_| {
                    s.reset();
                    best = @min(best, try s.lone(w));
                }
                lone[i] = best;
            }
            fillGrid(win_ms[0..width], anchors[0..na], lone[0..na]);
            for (win_ms[0..width], 0..) |ms, i| out.window[i] = .{ .width = @intCast(i + 1), .ms = ms };
            out.windows = width;
            @memcpy(sh_ms[0..width], win_ms[0..width]);
            out.shareds = width;
            if (s.sharedOn()) {
                var sh_anchors: [shared_anchors.len + 1]usize = undefined;
                var sh: [shared_anchors.len + 1]f64 = undefined;
                const ns = sharedAnchors(width, rows, &sh_anchors);
                for (sh_anchors[0..ns]) |r| for (0..warm_passes) |_| {
                    s.reset();
                    _ = try s.shared(r); // untimed: its two windows' first launch and then their warm replay
                };
                for (sh_anchors[0..ns], 0..) |r, i| {
                    var best = std.math.inf(f64);
                    for (0..shared_runs) |_| {
                        s.reset();
                        best = @min(best, try s.shared(r));
                    }
                    sh[i] = best;
                }
                fillTail(sh_ms[0..rows], width, win_ms[width - 1], sh_anchors[0..ns], sh[0..ns]);
                out.shareds = rows;
            }
            for (sh_ms[0..out.shareds], 0..) |ms, i| out.shared[i] = .{ .width = @intCast(i + 1), .ms = ms };
            out.step_ms = try measureStep(s);
            if (!valid(out)) return error.InvalidLaneCosts;
        }

        /// Chained draft marginal ms: two warm pairs, then `reps` pairs of 1 and 8 drafts after 2-row absorb.
        pub fn measureStep(s: anytype) !f64 {
            for (0..warm_passes) |_| {
                s.reset();
                _ = try s.chained(1);
                s.reset();
                _ = try s.chained(8);
            }
            var one = std.math.inf(f64);
            var eight = std.math.inf(f64);
            for (0..lanes.cost_rule.reps) |_| {
                s.reset();
                one = @min(one, try s.chained(1));
                s.reset();
                eight = @min(eight, try s.chained(8));
            }
            const marginal = (eight - one) / 7;
            if (!(marginal > 0) or !std.math.isFinite(marginal)) return error.InvalidLaneCosts;
            return marginal;
        }

        fn nowNs(io: std.Io) i96 {
            return std.Io.Clock.awake.now(io).toNanoseconds();
        }

        fn syncMs(io: std.Io, stream: *cuda.Stream, start: i96) !f64 {
            try stream.synchronize();
            return @as(f64, @floatFromInt(@max(0, nowNs(io) - start))) / 1e6;
        }

        /// Drains `stream` (or its context) before clearing graphs; skips clearing when neither completes.
        pub fn drainGraphs(stream: cuda.Stream, graphs: anytype, gpa: std.mem.Allocator) cuda.keyed_graph.Drain {
            const d = cuda.keyed_graph.drain(stream);
            if (d.drained) graphs.clear(gpa);
            return d;
        }

        /// One scratch stream pair the load times on: a prefix prompt, forward windows, and one chained draft's step.
        pub fn Scratch(comptime Tri: type) type {
            return struct {
                gpa: std.mem.Allocator,
                e: *prompt.Engine,
                o: mtp.Ops(Tri),
                first: prompt.Seq,
                second: ?prompt.Seq = null,
                d0: mtp.Draft,
                lane1: ?cuda.DeviceBuffer = null,
                scores: u64,
                ids: [scratch_prefix + max_shared]u32,
                prefix: usize,
                post: usize,
                rows_cap: usize,
                chain: mtp.Chain = .{},
                drained: bool = false,
                finish_err: ?anyerror = null,

                const Self = @This();
                /// Rows the scratch holds: the prefix, one window, a chain, and slack for the sweeps' positions.
                pub const cap_rows = scratch_prefix + max_window + mtp.max_chain + 8;

                comptime {
                    std.debug.assert(scratch_prefix + @max(max_window, mtp.round_rows) <= cap_rows);
                    std.debug.assert(scratch_prefix + 8 + mtp.max_chain <= cap_rows);
                }

                pub fn init(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: *cuda.Stream, tri: Tri, e: *prompt.Engine, h: *mtp.Head, scores: u64, shared_on: bool, avail: usize, rows_cap: usize) !Self {
                    var ids: [scratch_prefix + max_shared]u32 = undefined;
                    for (&ids, 0..) |*t, i| t.* = @intCast(1000 + (i * 7919) % 200_000);
                    const o: mtp.Ops(Tri) = .{ .e = e, .tri = tri, .h = h };
                    const prefix = scratchPrefix(avail);
                    var first = try e.newSeq(cap_rows);
                    var d0 = mtp.Draft.init(gpa, driver, stream.*, cap_rows, h.ids.len, cap_rows, e.heads) catch |err| {
                        first.deinit(gpa);
                        return err;
                    };
                    // head pending-row log serves rollbacks this scratch never makes; zeroing saves VRAM
                    if (d0.log) |*b| {
                        b.free();
                        d0.log = null;
                    }
                    var second: ?prompt.Seq = null;
                    var lane1: ?cuda.DeviceBuffer = null;
                    errdefer if (drainGraphs(e.stream.*, &e.graphs, gpa).drained) {
                        if (lane1) |*b| b.free();
                        if (second) |*q| q.deinit(gpa);
                        d0.deinit();
                        first.deinit(gpa);
                    };
                    try o.prefill(&first, &d0, ids[0..prefix]);
                    std.debug.assert(d0.len == headAfterPrefill(prefix));
                    if (shared_on) {
                        second = try e.newSeq(cap_rows);
                        lane1 = try cuda.DeviceBuffer.alloc(driver, mtp.window() * prompt.vocabulary * 2);
                        try e.predict(Tri, tri, &second.?, ids[0..prefix]);
                    }
                    return .{ .gpa = gpa, .e = e, .o = o, .first = first, .second = second, .d0 = d0, .lane1 = lane1, .scores = scores, .ids = ids, .prefix = prefix, .post = d0.len, .rows_cap = rows_cap };
                }

                pub fn deinit(s: *Self, gpa: std.mem.Allocator) void {
                    if (!s.drained) return;
                    if (s.lane1) |*b| b.free();
                    if (s.second) |*q| q.deinit(gpa);
                    s.d0.deinit();
                    s.first.deinit(gpa);
                }

                pub fn width(_: *Self) usize {
                    return mtp.window();
                }

                pub fn rows(s: *Self) usize {
                    return s.rows_cap;
                }

                pub fn sharedOn(s: *Self) bool {
                    return s.second != null;
                }

                /// Back to the prefix's end: the sequence's position and the head's own post-prefill rows, no chain.
                pub fn reset(s: *Self) void {
                    s.first.fed = s.prefix;
                    if (s.second) |*q| q.fed = s.prefix;
                    s.d0.len = s.post;
                    s.d0.drafted = 0;
                    s.d0.pending = 0;
                }

                pub fn lone(s: *Self, n: usize) !f64 {
                    const start = nowNs(s.e.io);
                    try s.e.forward(Tri, s.o.tri, &s.first, s.ids[0..n], .{ .logits = .all, .logits_out = s.scores, .host_logits = false });
                    return syncMs(s.e.io, s.e.stream, start);
                }

                /// Two windows rows in one pass, as a drafted round verifies; eager when pocket reads.
                pub fn shared(s: *Self, n: usize) !f64 {
                    const a = mtp.window();
                    const b = n - a;
                    const wins = [2]prompt.Engine.Window{
                        .{ .seq = &s.first, .ids = s.ids[0..a], .logits = s.d0.logits.ptr },
                        .{ .seq = &s.second.?, .ids = s.ids[0..b], .logits = s.lane1.?.ptr },
                    };
                    const start = nowNs(s.e.io);
                    try s.e.windows(Tri, s.o.tri, &wins, s.scores);
                    return syncMs(s.e.io, s.e.stream, start);
                }

                /// One chain after a 2-row absorb from last two post-prefill rows: both written, no pad.
                pub fn chained(s: *Self, count: usize) !f64 {
                    std.debug.assert(s.d0.len == s.post);
                    const next = s.ids[s.prefix .. s.prefix + 2];
                    const input = s.d0.streams.ptr + chainedBase(s.prefix) * wt.wide * 2;
                    const start = nowNs(s.e.io);
                    try s.o.draft(&s.d0, next, input, s.prefix + 1, count, null, 0, &s.chain);
                    return syncMs(s.e.io, s.e.stream, start);
                }

                /// Drains the scratch's work, then drops every graph exec that named its buffers.
                pub fn finish(s: *Self) void {
                    const d = drainGraphs(s.e.stream.*, &s.e.graphs, s.gpa);
                    s.drained = d.drained;
                    s.finish_err = d.err;
                }
            };
        }

        /// Cache names build, chip, checkpoint, shape and timing modes so later boots read their own tables.
        const Record = extern struct { schema: u32 = 1, windows: u32, shareds: u32, _pad: u32 = 0, step: f64, window: [max_window]f64, shared: [max_shared]f64, digest: [32]u8 };

        comptime {
            std.debug.assert(@offsetOf(Record, "_pad") == @offsetOf(Record, "shareds") + @sizeOf(u32));
            std.debug.assert(@offsetOf(Record, "step") == 16); // no implicit padding between _pad and step
            std.debug.assert(@offsetOf(Record, "digest") + @sizeOf([32]u8) == @sizeOf(Record)); // nor a tail
            std.debug.assert(@sizeOf(Record) == 16 + @sizeOf(f64) + @sizeOf([max_window]f64) + @sizeOf([max_shared]f64) + 32);
        }

        fn digest(r: *const Record) [32]u8 {
            var out: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.asBytes(r)[0..@offsetOf(Record, "digest")], &out, .{});
            return out;
        }

        fn record(c: *const Costs) Record {
            var r: Record = .{ .windows = @intCast(c.windows), .shareds = @intCast(c.shareds), .step = c.step_ms, .window = @splat(0), .shared = @splat(0), .digest = undefined };
            for (c.window[0..c.windows], 0..) |x, i| r.window[i] = x.ms;
            for (c.shared[0..c.shareds], 0..) |x, i| r.shared[i] = x.ms;
            r.digest = digest(&r);
            return r;
        }

        fn decode(r: Record) ?Costs {
            if (r.schema != 1 or r._pad != 0 or r.windows < 1 or r.windows > max_window or r.shareds > max_shared) return null;
            if (!std.mem.eql(u8, &r.digest, &digest(&r))) return null;
            for (r.window[r.windows..]) |ms| if (@as(u64, @bitCast(ms)) != 0) return null;
            for (r.shared[r.shareds..]) |ms| if (@as(u64, @bitCast(ms)) != 0) return null;
            var c: Costs = .{ .windows = r.windows, .shareds = r.shareds, .step_ms = r.step };
            for (r.window[0..c.windows], 0..) |ms, i| c.window[i] = .{ .width = @intCast(i + 1), .ms = ms };
            for (r.shared[0..c.shareds], 0..) |ms, i| c.shared[i] = .{ .width = @intCast(i + 1), .ms = ms };
            return if (valid(&c)) c else null;
        }

        /// The owned glue's kernel bits when the triad has one (a captured set runs in its place).
        fn mixedBits(own: anytype) u32 {
            if (@typeInfo(@TypeOf(own)) == .optional) return if (own) |g| g.mixed else 0;
            return own.mixed;
        }

        /// The load's measured (or kept) prices; any failure leaves the caller's unpriced fallback intact.
        pub fn measureCuda(comptime Tri: type, gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, driver: *cuda.Driver, stream: *cuda.Stream, tri: Tri, e: *prompt.Engine, h: *mtp.Head, scores: u64, mode: cuda_config.Mode, one_stream: bool) !Costs {
            const avail = if (e.batch_s) |*b| b.cap else 0;
            const rows_cap = rowCap(avail, e.chunk, mtp.window()) orelse return error.UnsupportedLaneCosts;
            const shared_on = !one_stream and rows_cap > mtp.window();
            const captured = if (@hasField(@TypeOf(tri), "set")) tri.set != null else false;
            const mixed = if (@hasField(@TypeOf(tri), "own")) mixedBits(tri.own) else 0;
            const key: ?[32]u8 = if (builtin.is_test) null else lane_cache.keyFor(gpa, io, ctx, e, h, mode, rows_cap, avail, shared_on, captured, mixed);
            if (key) |k| if (cache.loadAt(Record, gpa, io, k, null)) |kept| if (decode(kept)) |c| {
                const hex = std.fmt.bytesToHex(k, .lower);
                std.log.info("flashnext: lane prices kept at {s}", .{hex[0..12]});
                return c;
            };
            var s = try Scratch(Tri).init(gpa, driver, stream, tri, e, h, scores, shared_on, avail, rows_cap);
            defer s.deinit(gpa);
            var out: Costs = .{};
            try measure(&s, &out);
            if (s.finish_err) |err| return err;
            if (key) |k| cache.saveAt(Record, gpa, io, k, record(&out), null);
            return out;
        }

        test "a kept table round-trips its zero-padded record; a tampered, padded or nonzero-pad one is refused" {
            var c: Costs = undefined;
            for (1..9) |w| {
                c.window[w - 1] = .{ .width = @intCast(w), .ms = 10 + 0.2 * @as(f64, @floatFromInt(w)) };
                c.shared[w - 1] = .{ .width = @intCast(w), .ms = 8 + 0.1 * @as(f64, @floatFromInt(w)) };
            }
            c.windows = 8;
            c.shareds = 8;
            c.step_ms = 0.35;
            const kept = record(&c);
            try std.testing.expectEqual(@as(u32, 0), kept._pad);
            try std.testing.expectEqualSlices(u8, &kept.digest, &record(&c).digest); // every byte hashed is a field
            const back = decode(kept) orelse return error.TestUnexpectedResult;
            try std.testing.expectEqual(c.windows, back.windows);
            try std.testing.expectEqual(c.shareds, back.shareds);
            try std.testing.expectEqual(c.step_ms, back.step_ms);
            try std.testing.expectEqual(c.window[7].ms, back.window[7].ms);
            var tampered = kept;
            tampered.step = 99;
            try std.testing.expect(decode(tampered) == null);
            var padded = kept;
            padded.shared[c.shareds] = 1;
            try std.testing.expect(decode(padded) == null);
            var nonzero = kept;
            nonzero._pad = 1;
            try std.testing.expect(decode(nonzero) == null);
        }

        test "bounded scratch: a tight reservation picks a prefix and rows that never grow it" {
            for ([_]usize{ 32, 33, 40, 48, 64, 128, 8192 }) |avail| {
                const prefix = scratchPrefix(avail);
                try std.testing.expect(prefix >= 2 and prefix <= scratch_prefix);
                try std.testing.expect(prefix <= avail);
                try std.testing.expect(@max(@as(usize, 32), 2 * headAfterPrefill(prefix)) <= avail); // the prefill's head fits
            }
            try std.testing.expectEqual(@as(usize, 16), scratchPrefix(32));
            try std.testing.expectEqual(@as(usize, 20), scratchPrefix(40));
            try std.testing.expectEqual(@as(usize, 32), scratchPrefix(64));
            try std.testing.expectEqual(@as(usize, 31), headAfterPrefill(32));
            try std.testing.expectEqual(@as(?usize, 32), rowCap(32, 40, 32));
            try std.testing.expectEqual(@as(?usize, 40), rowCap(40, 40, 32));
            try std.testing.expectEqual(@as(?usize, 40), rowCap(48, 40, 32)); // the chunk still bounds it
            try std.testing.expectEqual(@as(?usize, 64), rowCap(64, 64, 32));
            try std.testing.expectEqual(@as(?usize, 64), rowCap(8192, 8192, 48)); // two 48-row windows: a round's 64 rows
            try std.testing.expect(rowCap(16, 64, 32) == null); // less than a window: measure nothing rather than grow
            try std.testing.expect(rowCap(64, 16, 32) == null); // a chunk under a window cannot run one
            try std.testing.expectEqual(@as(usize, 0), loneAnchors(0, undefined));
        }

        test "a chained absorb reads only the last two post-prefill hidden rows" {
            for ([_]usize{ 2, 3, 8, 16, 31, 32, 48 }) |prefix| {
                const at = chainedBase(prefix);
                try std.testing.expectEqual(prefix - 2, at);
                try std.testing.expect(at + 2 <= prefix); // rows at and at+1 stay inside the 0 .. prefix-1 the prefill wrote
                try std.testing.expect(headAfterPrefill(prefix) == prefix - 1);
            }
        }

        test {
            _ = lane_cache;
            _ = @import("cuda_lane_costs_test.zig").NS(S);
        }
    };
}
