//! Host-controlled draft rounds keep only consumed rows and leave the final emitted bonus token pending.
const std = @import("std");
const mtl = @import("metal");
const TargetSession = @import("../session.zig");
const Runner = @import("../decode_round.zig").Runner;
const gpuFailed = @import("../decode_round.zig").gpuFailed;
const Round = @import("../round_plan.zig").Round;
const Draft = @import("runtime_model.zig").Model;
pub const Proposer = struct { ptr: *anyopaque, call: *const fn (*anyopaque, u32, u32) anyerror!@import("dflash").selector.Tree };
pub const Result = struct { tokens: []u32, rounds: usize, verified: usize, matched: usize, min_rows: u32 = 0, extended: u32 = 0, extension_landed: u32 = 0, tree_landed: u32 = 0 };
/// What the context says follows `path` (the pending token first), at most `max` tokens; borrowed until the next call.
pub const Extender = struct {
    ptr: *anyopaque,
    call: *const fn (*anyopaque, []const u32, u32) anyerror![]const u32,
    /// True after `call` when the copy can carry the window alone; the draft sits the round out.
    skip: ?*const fn (*anyopaque) bool = null,
};

pub const Generation = GenerationOf(Draft);
/// Verify rounds over a drafter that provides taps, context state and proposals.
pub fn GenerationOf(comptime D: type) type {
    return struct {
        const Self = @This();
        allocator: std.mem.Allocator,
        runner: *Runner,
        draft: *D,
        kept: mtl.Buffer,
        taps: mtl.Buffer,
        phase_trace: ?*mtl.phase_trace.Trace = null,
        phase_stream: usize = 0,
        phase_turn: u64 = 0,
        proposer: ?Proposer = null,
        matcher: @import("dflash").round_gpu.Matcher,
        commit: @import("core").tree_commit_gpu.Ops,
        keep: ?mtl.CommandBuffer = null, // the last round's cache and state commit, running behind the drafter
        pending: ?u32 = null, // runRound's next token, as the last accept picked it; a target move clears it
        pub fn init(a: std.mem.Allocator, runner: *Runner, draft: *D) !Self {
            if (!draft.binds(runner.model)) return error.TargetBinding;
            try runner.taps.setFuser(runner.model.device, null); // a fused ring keeps its count: no fuser before use
            runner.capture_taps = true;
            try runner.taps.use(runner.model.device, draft.tapIds());
            const options = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
            const kept = try runner.model.device.buffer(128 * 4, options);
            errdefer kept.deinit();
            const taps = try runner.model.device.buffer(128 * @as(usize, draft.tapWidth()) * 2, options);
            errdefer taps.deinit();
            const matcher = try @import("dflash").round_gpu.Matcher.init(runner.model.device);
            errdefer matcher.deinit();
            const commit = try @import("core").tree_commit_gpu.Ops.init(runner.model.device);
            errdefer commit.deinit();
            // a v1 ring keeps fused rows: the taps pass runs the drafter's fc and hidden_norm; DSpine has no fuser
            if (comptime D == Draft) {
                if (draft.graph.config.variant == .v1) try runner.taps.setFuser(runner.model.device, try draft.fuser(runner.taps.capacity));
            } else if (comptime @hasDecl(D, "dflash")) {
                if (draft.dflash()) |m| if (m.graph.config.variant == .v1) try runner.taps.setFuser(runner.model.device, try m.fuser(runner.taps.capacity));
            }
            return .{ .allocator = a, .runner = runner, .draft = draft, .kept = kept, .taps = taps, .matcher = matcher, .commit = commit };
        }
        pub fn deinit(g: Self) void {
            if (g.keep) |cb| {
                cb.wait();
                cb.release();
            }
            g.commit.deinit();
            g.matcher.deinit();
            g.kept.deinit();
            g.taps.deinit();
        }
        fn absorb(g: *Self, path: []const u32) !void {
            try g.absorbRows(path);
            if (g.draft.committedEnd() != g.runner.offsets[0]) return error.BadDraftPosition;
        }
        /// A prompt pass's rows into the drafter, 128 a call (its frame's); the target's pass may be longer.
        fn absorbChunk(g: *Self, rows: usize) !void {
            var path: [128]u32 = undefined;
            var first: usize = 0;
            while (first < rows) : (first += path.len) {
                const n = @min(path.len, rows - first);
                for (path[0..n], 0..) |*index, i| index.* = @intCast(first + i);
                try g.absorbRows(path[0..n]);
            }
            if (g.draft.committedEnd() != g.runner.offsets[0]) return error.BadDraftPosition;
        }
        fn absorbRows(g: *Self, path: []const u32) !void {
            std.debug.assert(g.keep == null);
            @memcpy(g.kept.slice(u32, path.len), path);
            const cb = g.runner.model.queue.commandBuffer();
            const e = cb.compute(.serial);
            try g.runner.taps.accepted(g.runner.model.glue, e, path, .{ .buffer = g.kept }, .{ .buffer = g.taps });
            e.end();
            cb.commit();
            cb.wait();
            if (gpuFailed(cb, "a draft taps gather")) return error.DraftTapGpuFailure;
            try g.draft.absorb(.{ .buf = g.taps }, @intCast(path.len));
        }
        pub fn advance(g: *Self, token: u32) !void {
            g.pending = null;
            std.debug.assert(g.keep == null);
            try (TargetSession.Session{ .runner = g.runner }).step(token);
            try g.absorb(&.{0});
        }
        pub fn promptChunk(g: *Self, ids: []const u32, last: bool) !void {
            g.pending = null;
            std.debug.assert(g.keep == null);
            if (g.runner.failed or g.draft.failed() or g.draft.committedEnd() != g.runner.offsets[0] or ids.len == 0 or ids.len > g.runner.model.frame.capacity) return error.BadDraftContext;
            try (TargetSession.Session{ .runner = g.runner }).promptChunk(ids, last);
            try g.absorbChunk(ids.len);
        }
        /// `promptChunk` with decoded rows' arithmetic (an earlier reply's tokens).
        pub fn decodeChunk(g: *Self, ids: []const u32, last: bool) !void {
            g.pending = null;
            std.debug.assert(g.keep == null);
            if (g.runner.failed or g.draft.failed() or g.draft.committedEnd() != g.runner.offsets[0] or ids.len == 0 or ids.len > g.runner.model.frame.capacity) return error.BadDraftContext;
            try (TargetSession.Session{ .runner = g.runner }).decodeChunk(ids, last);
            try g.absorbChunk(ids.len);
        }
        pub fn prefill(g: *Self, ids: []const u32, chunk: usize) !void {
            g.pending = null;
            std.debug.assert(g.keep == null);
            if (g.runner.failed or !g.draft.idle() or g.draft.committedEnd() != 0 or g.runner.offsets[0] != 0 or chunk == 0 or chunk > g.runner.model.frame.capacity) return error.BadDraftContext;
            var first: usize = 0;
            while (first < ids.len) {
                const count = @min(ids.len - first, g.runner.promptRows(@intCast(chunk)));
                try g.promptChunk(ids[first..][0..count], first + count == ids.len);
                first += count;
            }
        }
        /// Ends a pending keep and forgets the picked token, before anything but runRound uses the slot.
        pub fn settle(g: *Self) !void {
            g.pending = null;
            return g.finishKeep();
        }
        /// A round's keep runs behind the drafter; it ends before the next verify and before a run returns.
        pub fn finishKeep(g: *Self) !void {
            const metric = mtl.pass_metrics.phase(.keep);
            defer metric.end();
            const cb = g.keep orelse return;
            g.keep = null;
            defer cb.release();
            cb.wait();
            if (gpuFailed(cb, "a draft round's keep")) {
                g.runner.failed = true;
                return error.DraftKeepGpuFailure;
            }
        }
        fn accept(g: *Self, round: *const Round, ids: []const u32, parents: []const i32, budget: u32, eos: []const u32) !@import("core").tree_round.Decoded {
            const metric = mtl.pass_metrics.phase(.sampling);
            defer metric.end();
            // the picks rewrite the matcher's result, which a pending keep still reads
            std.debug.assert(g.keep == null);
            errdefer g.runner.failed = true;
            try g.runner.taps.complete();
            const queue = g.runner.model.queue;
            // the picks, the accepted rows' taps and the head row: all the host waits for
            const pick = queue.commandBuffer();
            // the matcher and keep fence their own dependencies; taps and head read only the matcher's result
            const e = pick.compute(.concurrent);
            var ended = false;
            errdefer if (!ended) e.end();
            const shape = try g.encodeAccept(e, ids, parents, budget, eos);
            e.end();
            ended = true;
            pick.commit();
            var waited = false;
            errdefer if (!waited) pick.wait();
            // encoded while the picks run, committed once they end
            const keep = queue.commandBuffer();
            const k = keep.compute(.concurrent);
            var kept = false;
            errdefer if (!kept) k.end();
            const result = @import("core").tree_commit_gpu.Ref{ .buf = g.matcher.buffers[4] };
            try g.runner.keepDevice(round, k, g.commit, result);
            k.end();
            kept = true;
            pick.wait();
            waited = true;
            if (gpuFailed(pick, "a draft round's picks")) return error.DraftKeepGpuFailure;
            const accepted = try g.matcher.read(shape);
            // committed without a wait: the drafter must not read or write what the keep writes until finishKeep
            return g.publish(round, accepted, keep);
        }
        fn encodeAccept(g: *Self, e: mtl.ComputeEncoder, ids: []const u32, parents: []const i32, budget: u32, eos: []const u32) !@import("core").tree_round.Match {
            const logits = g.runner.model.frame.get(.logits);
            const width: u32 = @intCast(g.runner.model.config.vocab);
            const shape = try g.matcher.encode(e, .{ .buf = logits.buffer, .off = logits.offset }, ids, parents, width, budget, eos);
            const result = @import("core").tree_commit_gpu.Ref{ .buf = g.matcher.buffers[4] };
            const src = g.runner.taps.source();
            try g.commit.taps(e, result, .{ .buf = src.buffer }, .{ .buf = g.taps }, .{ .rows = shape.rows, .width = src.width, .capacity = g.runner.taps.capacity, .planes = src.planes });
            try g.commit.head(e, result, .{ .buf = logits.buffer, .off = logits.offset }, .{ .rows = shape.rows, .width = width, .stride = width });
            return shape;
        }
        const Tail = struct {
            g: *Self,
            round: *const Round,
            ids: []const u32,
            parents: []const i32,
            budget: u32,
            eos: []const u32,
            shape: ?@import("core").tree_round.Match = null,
            keep: ?mtl.CommandBuffer = null,
            fn deinit(t: *Tail) void {
                if (t.keep) |cb| cb.release();
            }
            fn encode(ptr: *anyopaque, e: mtl.ComputeEncoder) !void {
                const t: *Tail = @ptrCast(@alignCast(ptr));
                try t.g.runner.taps.complete();
                t.shape = try t.g.encodeAccept(e, t.ids, t.parents, t.budget, t.eos);
                const cb = t.g.runner.model.queue.commandBuffer();
                const k = cb.compute(.concurrent);
                var ended = false;
                errdefer if (!ended) k.end();
                try t.g.runner.prepareDeviceKeep(t.round, k, t.g.commit, .{ .buf = t.g.matcher.buffers[4] });
                k.end();
                ended = true;
                t.keep = cb.retain();
            }
        };
        fn acceptReady(g: *Self, round: *const Round, shape: @import("core").tree_round.Match, keep: mtl.CommandBuffer) !@import("core").tree_round.Decoded {
            errdefer g.runner.failed = true;
            try g.runner.checkDeviceKeep(round);
            const accepted = try g.matcher.read(shape);
            return g.publish(round, accepted, keep);
        }
        fn publish(g: *Self, round: *const Round, accepted: @import("core").tree_round.Decoded, keep: mtl.CommandBuffer) !@import("core").tree_round.Decoded {
            keep.commit();
            g.keep = keep.retain();
            try g.runner.completeDeviceKeep(round, accepted.path);
            try g.draft.absorb(.{ .buf = g.taps }, @intCast(accepted.path.len));
            if (g.draft.committedEnd() != g.runner.offsets[0]) return error.BadDraftPosition;
            return accepted;
        }
        pub fn run(g: *Self, count: usize, force_length: bool, nodes: usize) !Result {
            return g.runImpl(count, force_length, nodes, null, false);
        }
        pub fn runBatch(g: *Self, count: usize, nodes: usize, eos: []const u32, already_delivered: bool) !Result {
            if (count == 0 or count > 16 or eos.len > 16) return error.BadDraftOptions;
            return g.runImpl(count, false, nodes, eos, already_delivered);
        }
        /// `extend`: a copy from the context shares the tree's agreeing nodes and adds up to `extra` rows past them.
        pub fn runRound(g: *Self, remaining: u32, nodes: usize, eos: []const u32, already_delivered: bool, extend: ?Extender, extra: u32) !Result {
            return g.roundImpl(remaining, nodes, eos, already_delivered, extend, extra, false);
        }
        /// Encode the tree and dependent picks between the verify head's barrier and wait.
        pub fn runRoundTail(g: *Self, remaining: u32, nodes: usize, eos: []const u32, already_delivered: bool, extend: ?Extender, extra: u32) !Result {
            return g.roundImpl(remaining, nodes, eos, already_delivered, extend, extra, true);
        }
        fn roundImpl(g: *Self, remaining: u32, nodes: usize, eos: []const u32, already_delivered: bool, extend: ?Extender, extra: u32, fused: bool) !Result {
            if (g.runner.failed or g.runner.active != null or g.runner.offsets[0] == 0 or !g.draft.idle() or g.draft.committedEnd() != g.runner.offsets[0] or g.draft.committedEnd() == 0 or nodes == 0 or nodes > 15 or eos.len > 16) return error.BadDraftOptions;
            for (eos) |token| if (token >= g.runner.model.config.vocab) return error.BadDraftOptions;
            if (remaining == 0) return .{ .tokens = try g.allocator.alloc(u32, 0), .rounds = 0, .verified = 0, .matched = 0 };
            const pending = g.pending orelse try (TargetSession.Session{ .runner = g.runner }).greedy();
            if (!already_delivered) {
                const tokens = try g.allocator.alloc(u32, 1);
                tokens[0] = pending;
                return .{ .tokens = tokens, .rounds = 0, .verified = 0, .matched = 0 };
            }
            if (std.mem.indexOfScalar(u32, eos, pending) != null) return .{ .tokens = try g.allocator.alloc(u32, 0), .rounds = 0, .verified = 0, .matched = 0 };
            const available = g.runner.capacity - g.runner.offsets[0];
            if (available == 0) return error.ContextFull;
            const offered: u32 = @intCast(@min(nodes, available - 1));
            const selection = if (fused) Draft.loneSelection(offered) else @import("dflash").selector.Options{ .nodes = offered };
            // A copy that can carry the window answers first; `skip` tells a sure hit.
            var early: ?[]const u32 = null;
            var skip_draft = false;
            if (extend) |x| if (x.skip) |check| {
                const width: u32 = @min(@as(u32, @intCast(@import("core").tree_round.max_rows - 1)), available - 1);
                early = if (width > 0) try x.call(x.ptr, &.{pending}, width) else &.{};
                skip_draft = check(x.ptr) and early.?.len > 0;
            };
            var tree = if (skip_draft) @import("dflash").selector.Tree{ .gpa = g.allocator, .tokens = &.{}, .parents = &.{}, .scores = &.{} } else if (g.proposer) |proposer| try proposer.call(proposer.ptr, pending, offered) else if (@hasDecl(D, "proposeOptions")) try g.draft.proposeOptions(pending, selection) else try g.draft.propose(pending, offered);
            defer tree.deinit();
            const drafted = try tree.verifyParents(g.allocator);
            defer g.allocator.free(drafted);
            // A copy shares the matching prefix and hangs below its last shared node.
            const room = @min(extra, @as(u32, @intCast(@import("core").tree_round.max_rows - drafted.len)), available - 1 - @as(u32, @intCast(tree.tokens.len)));
            const copy: []const u32 = if (extend) |x| (if (early) |got| got else if (room > 0) try x.call(x.ptr, &.{pending}, room + @as(u32, @intCast(tree.tokens.len))) else &.{}) else &.{};
            var last: i32 = 0;
            var shared: usize = 0;
            follow: for (copy) |token| {
                for (drafted[1..], tree.tokens, 1..) |parent, drafted_token, row| if (parent == last and drafted_token == token) {
                    last = @intCast(row);
                    shared += 1;
                    continue :follow;
                };
                break;
            }
            const copied = copy[shared..@min(copy.len, shared + room)];
            const parents = try g.allocator.alloc(i32, drafted.len + copied.len);
            defer g.allocator.free(parents);
            @memcpy(parents[0..drafted.len], drafted);
            for (parents[drafted.len..], drafted.len..) |*p, row| p.* = if (row == drafted.len) last else @intCast(row - 1);
            const ids = try g.allocator.alloc(u32, parents.len);
            defer g.allocator.free(ids);
            ids[0] = pending;
            @memcpy(ids[1..drafted.len], tree.tokens);
            @memcpy(ids[drafted.len..], copied);
            var round = try Round.init(g.allocator, &.{.{ .slot = 0, .start = g.runner.offsets[0], .capacity = g.runner.capacity, .ids = ids, .parents = parents }}, @intCast(g.runner.model.config.conv_kernel), g.runner.slots, @intCast(g.runner.model.config.vocab));
            defer round.deinit();
            errdefer g.finishKeep() catch {};
            try g.finishKeep();
            var tail: Tail = .{ .g = g, .round = &round, .ids = ids, .parents = parents, .budget = remaining, .eos = eos };
            defer tail.deinit();
            if (fused) {
                if (g.runner.tail != null) return error.BadVerifyTail;
                g.runner.tail = .{ .ptr = &tail, .encode = Tail.encode };
            }
            defer if (fused) {
                g.runner.tail = null;
            };
            if (g.phase_trace) |t| {
                var meta: mtl.phase_trace.Meta = .{ .streams = 1, .rows = ids.len, .eligible = ids.len > 1, .growth = g.runner.owned.items.len };
                meta.keys[0] = g.phase_stream;
                meta.turns[0] = g.phase_turn;
                meta.grants[0] = @intCast(ids.len);
                t.begin(meta);
                t.kind = .target;
            }
            var trace_complete = false;
            defer if (g.phase_trace) |t| t.end(trace_complete);
            try g.runner.verifyHead(&round, .all);
            if (g.phase_trace) |t| t.kind = .other;
            const accepted = if (fused) try g.acceptReady(&round, tail.shape orelse return error.MissingRoundPicks, tail.keep orelse return error.MissingRoundKeep) else try g.accept(&round, ids, parents, remaining, eos);
            trace_complete = true;
            g.pending = accepted.pending;
            if (accepted.path.len == 0 or accepted.tokens.len == 0 or accepted.tokens.len > @min(@import("core").tree_round.max_rows, remaining)) return error.EmptyAcceptedDraft;
            var landed: u32 = 0;
            var tree_landed: u32 = 0;
            for (accepted.path) |row| {
                landed += @intFromBool(row >= drafted.len);
                tree_landed += @intFromBool(row >= 1 and row < drafted.len);
            }
            return .{ .tokens = try g.allocator.dupe(u32, accepted.tokens), .rounds = 1, .verified = ids.len, .matched = accepted.matched, .min_rows = @intCast(ids.len), .extended = @intCast(copied.len), .extension_landed = landed, .tree_landed = tree_landed };
        }
        fn runImpl(g: *Self, count: usize, force_length: bool, nodes: usize, eos_override: ?[]const u32, already_delivered: bool) !Result {
            g.pending = null;
            if (g.runner.failed or g.runner.active != null or g.runner.offsets[0] == 0 or !g.draft.idle() or g.draft.committedEnd() != g.runner.offsets[0] or g.draft.committedEnd() == 0 or nodes == 0 or nodes > 15 or count > 65536) return error.BadDraftOptions;
            const eos: []const u32 = if (force_length) &.{} else eos_override orelse g.runner.model.config.eos[0..g.runner.model.config.eos_count];
            for (eos) |token| if (token >= g.runner.model.config.vocab) return error.BadDraftOptions;
            var tokens: std.ArrayList(u32) = .empty;
            errdefer tokens.deinit(g.allocator);
            errdefer g.finishKeep() catch {};
            var rounds: usize = 0;
            var verified: usize = 0;
            var matched: usize = 0;
            var min_rows: u32 = 0;
            if (count == 0) return .{ .tokens = try tokens.toOwnedSlice(g.allocator), .rounds = 0, .verified = 0, .matched = 0 };
            const session = TargetSession.Session{ .runner = g.runner };
            var pending = try session.greedy();
            if (!already_delivered) try tokens.append(g.allocator, pending);
            while (tokens.items.len < count and std.mem.indexOfScalar(u32, eos, pending) == null) {
                const available = g.runner.capacity - g.runner.offsets[0];
                if (available == 0) return error.ContextFull;
                const offered: u32 = @intCast(@min(nodes, available - 1));
                var tree = if (g.proposer) |proposer| try proposer.call(proposer.ptr, pending, offered) else try g.draft.propose(pending, offered);
                defer tree.deinit();
                const parents = try tree.verifyParents(g.allocator);
                defer g.allocator.free(parents);
                const ids = try g.allocator.alloc(u32, tree.tokens.len + 1);
                defer g.allocator.free(ids);
                ids[0] = pending;
                @memcpy(ids[1..], tree.tokens);
                var round = try Round.init(g.allocator, &.{.{ .slot = 0, .start = g.runner.offsets[0], .capacity = g.runner.capacity, .ids = ids, .parents = parents }}, @intCast(g.runner.model.config.conv_kernel), g.runner.slots, @intCast(g.runner.model.config.vocab));
                defer round.deinit();
                try g.finishKeep();
                try g.runner.verifyHead(&round, .all);
                rounds += 1;
                verified += ids.len;
                min_rows = if (min_rows == 0) @intCast(ids.len) else @min(min_rows, @as(u32, @intCast(ids.len)));
                const accepted = try g.accept(&round, ids, parents, @intCast(count - tokens.items.len), eos);
                try tokens.appendSlice(g.allocator, accepted.tokens);
                matched += accepted.matched;
                if (accepted.path.len == 0) return error.EmptyAcceptedDraft;
                if (accepted.pending) |next| pending = next else break;
            }
            try g.finishKeep();
            return .{ .tokens = try tokens.toOwnedSlice(g.allocator), .rounds = rounds, .verified = verified, .matched = matched, .min_rows = min_rows };
        }
    };
}

test "true request budget keeps a verified non-prefix continuation across delivery boundaries" {
    const r = @import("core").tree_round;
    const ids = [_]u32{ 1, 9, 2, 9, 3, 9, 4 };
    const parents = [_]i32{ -1, 0, 0, 2, 2, 4, 4 };
    const picks = [_]r.Pick{ .{ .token = 2 }, .{ .token = 0 }, .{ .token = 3 }, .{ .token = 0 }, .{ .token = 4 }, .{ .token = 0 }, .{ .token = 5 } };
    var full = try r.oracle(.{ .rows = ids.len, .vocab = 10, .budget = 33 }, &ids, &parents, &picks, &.{});
    const accepted = try r.decode(&full, .{ .rows = ids.len, .vocab = 10, .budget = 33 });
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 4, 6 }, accepted.path);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3, 4, 5 }, accepted.tokens);
    try std.testing.expectEqual(@as(?u32, 5), accepted.pending);
    var clipped = try r.oracle(.{ .rows = ids.len, .vocab = 10, .budget = 3 }, &ids, &parents, &picks, &.{});
    const terminal = try r.decode(&clipped, .{ .rows = ids.len, .vocab = 10, .budget = 3 });
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 4 }, terminal.path);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3, 4 }, terminal.tokens);
    try std.testing.expect(terminal.pending == null);
}
