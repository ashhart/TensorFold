//! Inkling 2 on the Intel GPU as a lane backend: a state slot a stream, prompt chunks and verify windows.
const std = @import("std");
const lanes = @import("lanes");
const fwd = @import("xpu_forward.zig");
const glue = @import("xpu_glue.zig");
const attention = @import("xpu_attention.zig");
const state = @import("xpu_state.zig");
const dsr = @import("xpu_dspark_run.zig");
const dsp = @import("xpu_dspark.zig");
const logrow = @import("xpu_logrow.zig");
const maskm = @import("xpu_mask.zig");
const staging = @import("xpu_staging.zig");

const be = lanes.backend;
/// Tokens a handle can still name.
const token_ring = 1024;
/// The widest window whose bits are one-token steps' (the conv log's rows) and a shared forward's rows at most.
pub const window_rows = glue.log_window;
pub const round_rows = attention.decode_rows;

/// A picture's rows on the card: where, and the encoder's handle to free them.
pub const Picture = struct { ptr: ?*anyopaque, handle: usize };

/// The image tower behind the backend: a stream's picture as rows on the card.
pub const Encoder = struct {
    ctx: *anyopaque,
    encode: *const fn (ctx: *anyopaque, image: lanes.stream.Image) anyerror!Picture,
    free: *const fn (ctx: *anyopaque, picture: Picture) void,
};

/// The saved state a prompt cache holds: a state slot at `snap.at` tokens.
pub const Saved = struct { snap: state.Snap };

/// Dev as the forward takes it (with its `Pool`); `Loaded` the weights `xpu_weights` made.
pub fn Backend(comptime Dev: type, comptime Loaded: type) type {
    const F = fwd.Forward(Dev);
    const Pool = state.State(Dev.Pool);
    const Dsr = dsr.Drafter(Dev);
    return struct {
        const Self = @This();

        /// What a backend runs on: the forward's kernels, weights, scratch and experts, and the stream state.
        pub const Parts = struct {
            stream: Dev.Stream,
            k: *const F.Kernels,
            loaded: *const Loaded,
            x: *const fwd.Scratch,
            ex: fwd.Experts,
            pool: *Pool,
            state: *const fwd.State,
            context: u32,
            vocab: u32, // the logits row's stride
            unpadded: u32, // the tokens a row can draw
            streams: u32 = 0, // slots for live streams, the rest keep prompt states (0: all)
            encoder: ?Encoder = null, // the image tower, when --vision is on
            drafter: ?*Dsr = null, // the DSpark head with --drafter: the forward then taps every row it runs
        };

        /// A stream's place: its position, where its prompt fill stands, its window and the token the prompt drew.
        const Lane = struct {
            len: u32 = 0,
            fill: ?u32 = null,
            base: u32 = 0,
            first: u32 = 0,
            first_row: ?logrow.Row = null, // the prompt's last row, with `logprobs`
            first_raw: ?[]f32 = null, // the prompt's last capped logits row, kept under a grammar for first_masked
            rows: std.ArrayList(u32) = .empty,
            pics: std.ArrayList(?Picture) = .empty, // pictures by index, encoded as a chunk reaches them
        };

        gpa: std.mem.Allocator,
        p: Parts,
        lane: [state.max_slots]?Lane = @splat(null),
        streams: [state.max_slots]?*lanes.Stream = @splat(null),
        drawn: [token_ring]u32 = undefined,
        next: u64 = 0,
        top_stage: ?[]u32 = null, // the last call's best ids, staged here so a failed wait never strands the copy
        held: @import("xpu_held_pictures.zig").Held(Picture) = .{},

        pub fn init(gpa: std.mem.Allocator, parts: Parts) Self {
            return .{ .gpa = gpa, .p = parts };
        }

        pub fn deinit(b: *Self) void {
            if (b.top_stage) |t| staging.retire(b.gpa, b.p.stream, t);
            b.top_stage = null;
            for (&b.lane) |*l| if (l.*) |*x| {
                b.dropPictures(x);
                x.rows.deinit(b.gpa);
                if (x.first_raw) |r| b.gpa.free(r);
            };
            b.held.deinit(b.gpa, b.p.stream, b.p.encoder);
        }

        pub fn backend(b: *Self) be.Backend {
            return .{ .ptr = b, .chunk_invariant = true, .vtable = &vtable };
        }

        /// What the round loop reads at setup: windows of up to 16 rows, several streams in one forward.
        pub fn facts(b: *const Self) lanes.Model {
            return .{ .exact_width = window_rows, .gpu_tokens = false, .mtp = false, .speculate = false, .hidden_rows = true, .plain_share = true, .batch_rows = round_rows, .max_streams = @min(if (b.p.streams == 0) b.p.pool.nslots else b.p.streams, 16), .streams_exact = true };
        }

        /// Rows of one prompt chunk: the scratch's.
        pub fn promptRows(b: *const Self) u32 {
            return b.p.x.rows;
        }

        fn self(ptr: *anyopaque) *Self {
            return @ptrCast(@alignCast(ptr));
        }

        fn slotOf(b: *const Self, s: *const lanes.Stream) ?u32 {
            for (b.streams, 0..) |x, i| if (x == s) return @intCast(i);
            return null;
        }

        fn laneOf(b: *Self, s: *const lanes.Stream) !*Lane {
            const i = b.slotOf(s) orelse return error.UnknownStream;
            return if (b.lane[i]) |*l| l else error.UnknownStream;
        }

        /// Rows an entry writes, admitted before any state moves: real (unpadded) tokens within the context.
        fn admit(b: *const Self, p0: usize, tokens: []const u32) !void {
            if (p0 > b.p.context or tokens.len > b.p.context - p0) return error.PastContext;
            for (tokens) |t| if (t >= b.p.unpadded) return error.TokenOutsideVocabulary;
        }

        fn run(b: *Self, chains: []const fwd.Chain, head: fwd.Head) !void {
            const d = b.p.drafter orelse return F.run(b.p.k, b.p.stream, b.p.loaded.*, b.p.state, b.p.x, b.p.ex, chains, head);
            var tapped = head;
            var mask: u32 = 0;
            for (chains, 0..) |c, i| mask |= @as(u32, @intFromBool(c.tokens.len <= dsp.win_rows)) << @intCast(i);
            tapped.taps = .{ .base = d.st.window(0, 0), .plane = @as(usize, dsp.win_rows) * d.g.hidden * 2, .rows = dsp.win_rows, .visits = d.g.tap_ids[0..3].*, .chains = mask };
            try F.run(b.p.k, b.p.stream, b.p.loaded.*, b.p.state, b.p.x, b.p.ex, chains, tapped);
            for (chains, 0..) |c, i| d.st.tapped(c.slot, c.p0, if (mask >> @intCast(i) & 1 == 1) @intCast(c.tokens.len) else 0);
        }

        /// The drafter's rows [start, start + count) of a slot's tap window (or rows it holds already).
        fn features(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
            const b = self(ptr);
            const d = b.p.drafter orelse return error.NoFeatures;
            if (!std.mem.eql(u32, taps, d.g.tap_ids[0..d.g.tap_count])) return error.UnsupportedInkling2Taps;
            const slot = b.slotOf(s) orelse return error.UnknownStream;
            const at = d.st.win_at[slot];
            const held = start >= at and start + count <= at + d.st.win_n[slot];
            if (!held and d.st.end[slot] < start + count) return error.DraftFeaturesLost;
            const row: u64 = if (held) start - at else 0;
            const row_bytes: u32 = @intCast(dsp.taps * d.g.hidden * 2);
            return .{ .buffer = d.st.window(slot, 0), .offset = row * row_bytes, .rows = count, .row_bytes = row_bytes, .space = .device, .dtype = .bf16 };
        }

        /// The stream's state slot, once it has one.
        pub fn slotOfStream(b: *const Self, s: *const lanes.Stream) ?u32 {
            return b.slotOf(s);
        }

        /// The rows a stream's last forward ran, from its tap window into its drafter (a stream that drafts).
        fn absorbRows(b: *Self, s: *const lanes.Stream, slot: u32, p0: u32, n: u32) !void {
            const d = b.p.drafter orelse return;
            if (!s.drafts or n == 0) return;
            if (n <= dsp.win_rows) return d.absorb(slot, p0, n, @ptrFromInt(d.st.window(slot, 0)), dsp.win_rows);
            if (d.prompt_rows < n) return error.Inkling2Taps;
            try d.absorbWide(slot, p0, n);
        }

        /// A prompt chunk wider than a window, of a stream that drafts: the drafter keeps its taps.
        fn runWide(b: *Self, d: *Dsr, slot: u32, p0: u32, tokens: []const u32, head: fwd.Head) !void {
            var tapped = head;
            tapped.taps = d.wideTaps();
            try F.run(b.p.k, b.p.stream, b.p.loaded.*, b.p.state, b.p.x, b.p.ex, &.{.{ .slot = slot, .p0 = p0, .tokens = tokens }}, tapped);
            try d.keepWindow(slot, p0, @intCast(tokens.len));
        }

        pub fn tops(b: *Self, n: usize) ![]const u32 {
            if (b.top_stage == null) b.top_stage = try b.gpa.alloc(u32, round_rows);
            const stage = b.top_stage.?;
            try b.p.stream.synchronize();
            try Dev.copy(b.p.stream, stage.ptr, b.p.x.top_id, 4 * n);
            try b.p.stream.synchronize();
            return stage[0..n];
        }

        /// The row's draw: the device's best id when greedy, else the keyed draw over the row's capped logits.
        pub fn draw(b: *Self, s: *const lanes.Stream, row: u32, best: u32, position: u64, mask: []const u32) !u32 {
            if (mask.len == 0) {
                const sampling = s.sampling orelse return best;
                if (sampling.temperature <= 0) return best;
            }
            const logits = try b.gpa.alloc(f32, b.p.unpadded);
            defer staging.retire(b.gpa, b.p.stream, logits);
            try b.cappedRow(row, logits);
            return maskm.pick(b.gpa, logits, s.sampling, position, mask);
        }

        /// Row `row` of the last call's capped logits (ink2_softcap's f32 rows, the greedy pick's), drawable ids.
        fn cappedRow(b: *Self, row: u32, out: []f32) !void {
            try Dev.copy(b.p.stream, out.ptr, glue.at(b.p.x.capped, @as(usize, row) * b.p.unpadded * 4), 4 * out.len);
            try b.p.stream.synchronize();
        }

        fn handle(b: *Self, token: u32) u64 {
            const h = b.next;
            b.drawn[h % token_ring] = token;
            b.next += 1;
            return h;
        }

        fn resumeSaved(b: *Self, s: *lanes.Stream, slot: u32) u32 {
            const saved = s.reuse.saved orelse return 0;
            const k: *const Saved = @ptrCast(@alignCast(saved));
            if (k.snap.at != s.reuse.at or k.snap.at == 0 or k.snap.at >= s.prompt().len) {
                s.reuse_failed = true;
                return 0;
            }
            b.p.pool.restore(k.snap, slot) catch {
                b.p.pool.reset(slot) catch {};
                s.reuse_failed = true;
                return 0;
            };
            if (b.p.drafter) |d| d.copy(k.snap.slot, slot, k.snap.at) catch {
                b.p.pool.reset(slot) catch {};
                d.reset(slot);
                s.reuse_failed = true;
                return 0;
            };
            s.cached = k.snap.at;
            return k.snap.at;
        }

        fn opening(b: *Self, s: *lanes.Stream) !*Lane {
            const prompt = s.prompt();
            if (prompt.len == 0) return error.EmptyPrompt;
            if (prompt.len > b.p.context or s.max_new > b.p.context - prompt.len) return error.PastContext;
            try b.admit(0, prompt);
            if (b.slotOf(s) == null) {
                const slot = (try b.p.pool.acquire()) orelse return error.NoFreeSlot;
                b.lane[slot] = .{};
                b.streams[slot] = s;
            }
            const slot = b.slotOf(s).?;
            const l = &b.lane[slot].?;
            try b.p.pool.reset(slot);
            if (b.p.drafter) |d| d.reset(slot);
            const at = b.resumeSaved(s, slot);
            l.len = at;
            l.fill = at;
            s.fill_at.store(at, .monotonic);
            return l;
        }

        fn dropPictures(b: *Self, l: *Lane) void {
            b.held.drop(b.gpa, b.p.stream, b.p.encoder, l.pics.items);
            l.pics.deinit(b.gpa);
            l.pics = .empty;
        }

        /// The pictures' rows in prompt positions [start, end), as rows of that chunk (encoded on first reach).
        fn pictures(b: *Self, s: *const lanes.Stream, l: *Lane, start: usize, end: usize, out: *std.ArrayList(fwd.ImageRows)) !void {
            for (s.images, 0..) |im, i| {
                const from = @max(start, im.at);
                const to = @min(end, @as(usize, im.at) + im.tokens);
                if (from >= to) continue;
                const e = b.p.encoder orelse return error.InklingVisionDisabled;
                if (im.tokens != @as(u64, im.gh) * im.gw) return error.BadInklingImageGrid;
                while (l.pics.items.len < s.images.len) try l.pics.append(b.gpa, null);
                if (l.pics.items[i] == null) l.pics.items[i] = try e.encode(e.ctx, im);
                const base: usize = @intFromPtr(l.pics.items[i].?.ptr);
                try out.append(b.gpa, .{ .row = @intCast(from - start), .rows = @intCast(to - from), .ptr = @ptrFromInt(base + (from - im.at) * b.p.loaded.text.c.text.hidden * 2) });
            }
        }

        fn chunk(b: *Self, s: *lanes.Stream, l: *Lane, max_rows: u32) !bool {
            const prompt = s.prompt();
            const at = l.fill.?;
            if (s.isCancelled()) return error.Cancelled;
            const rows = b.promptRows();
            var end: usize = @min(prompt.len, (at / rows + 1) * rows);
            if (max_rows != 0) end = @min(end, @as(usize, at) + max_rows);
            for (s.reuse.marks) |mark| {
                if (mark > at and mark < end) end = mark;
            }
            const done = end == prompt.len;
            const n: u32 = @intCast(end - at);
            const slot = b.slotOf(s).?;
            var pics: std.ArrayList(fwd.ImageRows) = .empty;
            defer pics.deinit(b.gpa);
            try b.pictures(s, l, at, end, &pics);
            var head: fwd.Head = if (done) .{ .head0 = n - 1, .heads = 1 } else .{};
            head.images = pics.items;
            const wide = if (b.p.drafter) |d| s.drafts and n > dsp.win_rows and d.prompt_rows >= n else false;
            if (wide) try b.runWide(b.p.drafter.?, slot, at, prompt[at..end], head) else try b.run(&.{.{ .slot = slot, .p0 = at, .tokens = prompt[at..end] }}, head);
            try b.absorbRows(s, slot, at, n); // before a kept state is cut at the chunk's end
            if (done) {
                const best = try b.tops(1);
                l.first = try b.draw(s, 0, best[0], prompt.len, &.{});
                l.first_row = null;
                if (l.first_raw) |old| b.gpa.free(old);
                l.first_raw = null;
                if (s.logprobs != null or s.grammar != null) {
                    const raw = try b.gpa.alloc(f32, b.p.unpadded);
                    errdefer staging.retire(b.gpa, b.p.stream, raw);
                    try b.cappedRow(0, raw);
                    if (s.logprobs) |k| l.first_row = logrow.row(raw, l.first, k);
                    if (s.grammar != null) l.first_raw = raw else b.gpa.free(raw);
                }
            }
            l.len = @intCast(end);
            b.p.pool.pos[slot] = l.len;
            l.fill = if (done) null else l.len;
            s.fill_at.store(l.len, .monotonic);
            if (s.reuse.hook) |hook| if (std.mem.indexOfScalar(u32, s.reuse.marks, l.len) != null) hook.at(hook.ptr, s, l.len);
            return done;
        }

        fn prefill(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const b = self(ptr);
            const l = try b.opening(s);
            errdefer release(ptr, s);
            while (!try b.chunk(s, l, 0)) {}
        }

        fn prefillStep(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) anyerror!bool {
            const b = self(ptr);
            const going = if (b.slotOf(s)) |i| b.lane[i].?.fill != null else false;
            const l = if (going) try b.laneOf(s) else try b.opening(s);
            errdefer release(ptr, s);
            return b.chunk(s, l, max_rows);
        }

        fn first(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
            const b = self(ptr);
            const l = try b.laneOf(s);
            if (position != l.len or l.fill != null) return error.PositionMismatch;
            return b.handle(l.first);
        }

        fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
            const b = self(ptr);
            if (h >= b.next or b.next - h > token_ring) return error.NoSuchToken;
            return b.drawn[h % token_ring];
        }

        fn queue(ptr: *anyopaque, s: *lanes.Stream, value: be.Feed, position: u64) anyerror!u64 {
            const b = self(ptr);
            const l = try b.laneOf(s);
            const token = switch (value) {
                .value => |v| v,
                .handle => |h| try read(ptr, h),
            };
            if (position != l.len + 1) return error.PositionMismatch;
            try b.admit(l.len, &.{token});
            const slot = b.slotOf(s).?;
            const p0 = l.len;
            try b.run(&.{.{ .slot = slot, .p0 = p0, .tokens = &.{token} }}, .{ .heads = 1 });
            try b.absorbRows(s, slot, p0, 1); // the plain steps a stream takes keep its drafter's rows up
            l.len += 1;
            b.p.pool.pos[slot] = l.len;
            const best = try b.tops(1);
            return b.handle(try b.draw(s, 0, best[0], position, &.{}));
        }

        /// One forward over `streams` windows of `rows` tokens on empty slots, as a verify runs it (load timing).
        pub fn probe(b: *Self, rows: u32, streams: u32) !void {
            if (rows == 0 or rows > window_rows or streams == 0 or streams > 16 or rows * streams > round_rows) return error.WindowTooWide;
            var chains: [16]fwd.Chain = undefined;
            var slots: [16]u32 = undefined;
            var n: u32 = 0;
            defer for (slots[0..n]) |slot| b.p.pool.release(slot);
            const tokens: [window_rows]u32 = @splat(1);
            while (n < streams) {
                slots[n] = (try b.p.pool.acquire()) orelse return error.NoFreeSlot;
                chains[n] = .{ .slot = slots[n], .p0 = 0, .tokens = tokens[0..rows] };
                n += 1;
            }
            try b.run(chains[0..streams], .{ .heads = rows * streams, .record = true });
            _ = try b.tops(rows * streams);
        }

        /// Every window in one forward: each stream's rows on its own slot, its bits its solo window's.
        fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
            const b = self(ptr);
            if (windows.len == 0 or windows.len != out.len or windows.len > 16) return error.BadWindows;
            var chains: [16]fwd.Chain = undefined;
            var total: u32 = 0;
            for (windows, 0..) |w, i| {
                if (w.held != 0) return error.NoHeldDrafts;
                if (w.parents != null) return error.ChainsOnly;
                if (w.masks.len != 0 and w.masks.len % w.rows() != 0) return error.MasksMismatch;
                const l = try b.laneOf(w.stream);
                const n = w.rows();
                if (n == 0 or n > window_rows) return error.WindowTooWide;
                try b.admit(l.len, &.{w.pending}); // l.len and the pool move only after the forward
                try b.admit(l.len + 1, w.tokens);
                l.base = l.len;
                l.rows.clearRetainingCapacity();
                try l.rows.append(b.gpa, w.pending);
                try l.rows.appendSlice(b.gpa, w.tokens);
                for (w.positions, 0..) |position, r| if (position != l.base + r + 1) return error.PositionMismatch;
                chains[i] = .{ .slot = b.slotOf(w.stream).?, .p0 = l.base, .tokens = l.rows.items };
                total += @intCast(n);
            }
            if (total > round_rows) return error.RoundTooWide;
            try b.run(chains[0..windows.len], .{ .heads = total, .record = true });
            const best = try b.tops(total);
            var at: u32 = 0;
            for (windows, out) |w, *o| {
                const l = try b.laneOf(w.stream);
                const n: u32 = @intCast(l.rows.items.len);
                const words = if (w.masks.len != 0) w.masks.len / n else 0;
                for (0..n) |r| o.sampled[r] = try b.draw(w.stream, at + @as(u32, @intCast(r)), best[at + r], w.positions[r], w.masks[r * words ..][0..words]);
                @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..n]);
                if (o.rows.len != 0) {
                    const k = w.stream.logprobs orelse return error.LogprobRowsMismatch;
                    if (o.rows.len != n) return error.LogprobRowsMismatch;
                    const raw = try b.gpa.alloc(f32, b.p.unpadded);
                    defer staging.retire(b.gpa, b.p.stream, raw);
                    for (o.rows, 0..) |*r, i| {
                        try b.cappedRow(at + @as(u32, @intCast(i)), raw);
                        r.* = logrow.row(raw, o.sampled[i], k);
                    }
                }
                l.len = l.base + n;
                b.p.pool.pos[b.slotOf(w.stream).?] = l.len;
                at += n;
            }
        }

        /// `first` with the prompt's last row drawn among the mask's allowed tokens (structured output).
        fn firstMasked(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
            const b = self(ptr);
            const l = try b.laneOf(s);
            if (position != l.len or l.fill != null) return error.PositionMismatch;
            const raw = l.first_raw orelse return error.NoFirstRow;
            l.first = try maskm.pick(b.gpa, raw, s.sampling, position, mask);
            if (s.logprobs) |k| l.first_row = logrow.row(raw, l.first, k);
            return b.handle(l.first);
        }

        fn firstRow(ptr: *anyopaque, s: *lanes.Stream) anyerror!logrow.Row {
            const l = try self(ptr).laneOf(s);
            return l.first_row orelse error.NoFirstRow;
        }

        /// A decision's label logits and the logsumexp when `mass`: the prompt through a free slot, its last row.
        fn score(ptr: *anyopaque, ids: []const u32, wanted: []const u32, logits: []f64, mass: bool) anyerror!f64 {
            return self(ptr).scoreIds(ids, wanted, logits, mass);
        }

        /// Packed decision: each branch scored after the trunk, its labels' logits packed in `logits` by `counts`.
        fn decide(ptr: *anyopaque, trunk: []const u32, branches: []const []const u32, counts: []const usize, labels: []const u32, logits: []f64, problem: *[]const u8) anyerror!void {
            const b = self(ptr);
            logrow.checkDecision(trunk, branches, counts, labels, logits, b.p.context, b.p.unpadded) catch |err| {
                problem.* = logrow.problemOf(err);
                return error.Refused;
            };
            const ids = try b.gpa.alloc(u32, trunk.len + longest(branches));
            defer b.gpa.free(ids);
            @memcpy(ids[0..trunk.len], trunk);
            var at: usize = 0;
            for (branches, counts) |branch, n| {
                @memcpy(ids[trunk.len..][0..branch.len], branch);
                _ = try b.scoreIds(ids[0 .. trunk.len + branch.len], labels[at..][0..n], logits[at..][0..n], false);
                at += n;
            }
        }

        fn longest(branches: []const []const u32) usize {
            var most: usize = 0;
            for (branches) |x| most = @max(most, x.len);
            return most;
        }

        fn scoreIds(b: *Self, ids: []const u32, wanted: []const u32, logits: []f64, mass: bool) !f64 {
            if (ids.len == 0 or ids.len > b.p.context) return error.PromptOutsideContext;
            try b.admit(0, ids);
            if (wanted.len == 0 or wanted.len != logits.len) return error.UnexpectedTensor;
            for (wanted) |t| if (t >= b.p.unpadded) return error.LabelOutsideVocabulary;
            const slot = (try b.p.pool.acquire()) orelse return error.NoFreeSlot;
            defer b.p.pool.release(slot);
            try b.p.pool.reset(slot);
            const rows = b.promptRows();
            var at: usize = 0;
            while (at < ids.len) {
                const end = @min(ids.len, (at / rows + 1) * rows);
                const n: u32 = @intCast(end - at);
                try b.run(&.{.{ .slot = slot, .p0 = @intCast(at), .tokens = ids[at..end] }}, if (end == ids.len) .{ .head0 = n - 1, .heads = 1 } else .{});
                b.p.pool.pos[slot] = @intCast(end);
                at = end;
            }
            const raw = try b.gpa.alloc(f32, b.p.unpadded);
            defer staging.retire(b.gpa, b.p.stream, raw);
            try b.cappedRow(0, raw);
            return logrow.labels(raw, wanted, logits, mass);
        }

        fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
            const b = self(ptr);
            if (windows.len != paths.len) return error.BadWindows;
            const pool = b.p.pool;
            for (windows, paths) |w, path| {
                const l = try b.laneOf(w.stream);
                if (path.len == 0 or path.len > l.rows.items.len) return error.EmptyPath;
                for (path, 0..) |row, i| if (row != i) return error.ChainsOnly;
                const slot = b.slotOf(w.stream).?;
                if (path.len < l.rows.items.len) {
                    const bases: [4]fwd.Ptr = .{ @ptrFromInt(pool.convBase(0)), @ptrFromInt(pool.convBase(1)), @ptrFromInt(pool.convBase(2)), @ptrFromInt(pool.convBase(3)) };
                    try F.G.convKeep(&b.p.k.glue, b.p.stream, @ptrFromInt(pool.log()), bases, slot, pool.nslots, pool.shape.n, @intCast(path.len));
                }
                l.len = l.base + @as(u32, @intCast(path.len));
                pool.pos[slot] = l.len;
            }
        }

        fn draft(_: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
            for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
        }

        fn release(ptr: *anyopaque, s: *lanes.Stream) void {
            const b = self(ptr);
            const slot = b.slotOf(s) orelse return;
            if (b.lane[slot]) |*l| {
                b.dropPictures(l);
                l.rows.deinit(b.gpa);
                if (l.first_raw) |r| b.gpa.free(r);
            }
            b.lane[slot] = null;
            b.streams[slot] = null;
            if (b.p.drafter) |d| d.reset(slot);
            b.p.pool.release(slot);
        }

        const vtable: be.Backend.VTable = .{
            .prefill = prefill,
            .prefill_step = prefillStep,
            .first = first,
            .queue = queue,
            .read = read,
            .verify = verify,
            .keep = keep,
            .draft = draft,
            .features = features,
            .release = release,
            .first_row = firstRow,
            .first_masked = firstMasked,
            .score = score,
            .decide = decide,
            .reports_fill = true,
        };

        /// The stream's slot at `at` tokens, kept in a free slot for a later prompt.
        pub fn saveState(b: *Self, owner: ?*anyopaque, at: u32) !*Saved {
            const s: *const lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
            const l = try b.laneOf(s);
            if ((l.fill orelse l.len) != at) return error.NotAtMark;
            if (b.p.streams != 0 and b.keptStates() + b.p.streams + 1 >= b.p.pool.nslots) return error.Inkling2StateNoSlot;
            const saved = try b.gpa.create(Saved);
            errdefer b.gpa.destroy(saved);
            const slot = b.slotOf(s).?;
            saved.* = .{ .snap = try b.p.pool.save(slot, at) };
            errdefer b.p.pool.drop(saved.snap);
            if (b.p.drafter) |d| try d.copy(slot, saved.snap.slot, at);
            return saved;
        }

        /// A kept state onto the owner's slot at its position (the prompt cache's restore before a prompt runs).
        pub fn restoreState(b: *Self, owner: ?*anyopaque, saved: *const Saved) !void {
            const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
            const l = try b.laneOf(s);
            const slot = b.slotOf(s).?;
            try b.p.pool.restore(saved.snap, slot);
            if (b.p.drafter) |d| try d.copy(saved.snap.slot, slot, saved.snap.at);
            l.len = saved.snap.at;
            if (l.fill != null) {
                l.fill = saved.snap.at;
                s.fill_at.store(saved.snap.at, .monotonic);
            }
        }

        /// What a kept state takes on the card: a whole pool slot, whatever its position.
        pub fn snapBytes(b: *const Self, _: u32) u64 {
            return b.p.pool.shape.slotBytes() + if (b.p.drafter) |d| d.g.slotBytes(d.st.cap) else 0;
        }

        /// Kept states the pool holds now: the slots no stream owns and no one has free.
        pub fn keptStates(b: *const Self) u32 {
            var n: u32 = 0;
            for (b.p.pool.used[0..b.p.pool.nslots], 0..) |u, i| if (u and b.streams[i] == null) {
                n += 1;
            };
            return n;
        }

        pub fn dropState(b: *Self, saved: *Saved) void {
            if (b.p.drafter) |d| d.reset(saved.snap.slot);
            b.p.pool.drop(saved.snap);
            b.gpa.destroy(saved);
        }
    };
}
