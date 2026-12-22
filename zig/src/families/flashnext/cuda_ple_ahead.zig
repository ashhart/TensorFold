const flashnext_geom = @import("cuda_shape.zig");
threadlocal var prepared_owner: ?*const anyopaque = null;

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Future token hashes issue bounded file hints synchronously or on a scoped thread joined before return.
        const std = @import("std");
        const ple = @import("cuda_ple.zig").NS(S);
        const Completion = @import("cuda_ple_completion.zig").Completion;

        /// A serving lane's synchronous forward borrows the lane's read-ahead window.
        pub const PreparedOwner = struct {
            previous: ?*const anyopaque = null,
            active: bool = false,

            pub fn deinit(owner: *PreparedOwner) void {
                if (owner.active) prepared_owner = owner.previous;
                owner.active = false;
            }
        };

        pub fn holdPreparedOwner(g: anytype) PreparedOwner {
            if (!@hasField(@TypeOf(g.*), "prepared_rows") or !g.prepared_rows) return .{};
            const previous = prepared_owner;
            prepared_owner = @ptrCast(g);
            return .{ .previous = previous, .active = true };
        }

        fn ownsPreparedWindow(g: anytype) bool {
            return prepared_owner != null and prepared_owner.? == @as(*const anyopaque, @ptrCast(g));
        }

        pub fn ownsPreparedOwner(g: anytype) bool {
            return ownsPreparedWindow(g);
        }

        /// Scoped read-ahead worker; owns prepared token/ID storage and borrows g until join() or takeRows().
        pub const Ahead = struct {
            completion: ?*Completion = null,
            work: ?*anyopaque = null,
            profile_io: ?std.Io = null,
            discard_work: ?*const fn (*anyopaque) void = null,
            take_work: ?*const fn (*anyopaque) ?ple.PreparedRows = null,
            snapshot_work: ?*const fn (*anyopaque, *Ahead) void = null,
            /// A matching cached suffix stays owned by its lane if the extension is canceled or cannot be built.
            preserve_existing: bool = false,
            prepared_window: bool = false,
            retained_tokens: usize = 0,
            planned_ids: usize = 0,
            attempted_ids: usize = 0,
            completed_ids: usize = 0,
            consumed_ids: usize = 0,
            retained_ids: usize = 0,
            recomputed_ids: usize = 0,
            discarded_ids: usize = 0,
            copied_id_bytes: usize = 0,
            copied_token_bytes: usize = 0,

            fn wait(a: *Ahead) void {
                if (a.completion) |completion| {
                    const started = if (a.profile_io) |io| std.Io.Clock.awake.now(io).toNanoseconds() else 0;
                    completion.join();
                    if (a.profile_io) |io| std.debug.print("ple_ahead_wait_ns={d}\n", .{std.Io.Clock.awake.now(io).toNanoseconds() - started});
                    a.completion = null;
                    completion.release();
                }
            }

            pub fn join(a: *Ahead) void {
                a.wait();
                if (a.work) |work| {
                    if (a.snapshot_work) |snapshot| snapshot(work, a);
                    a.discard_work.?(work);
                    a.work = null;
                    a.discard_work = null;
                    a.take_work = null;
                    a.snapshot_work = null;
                }
            }

            /// Joins read-ahead and transfers its exact row IDs to the next chunk's gather.
            pub fn takeRows(a: *Ahead) ?ple.PreparedRows {
                a.wait();
                if (a.work) |work| if (a.snapshot_work) |snapshot| snapshot(work, a);
                const result = if (a.work) |work| a.take_work.?(work) else null;
                a.work = null;
                a.discard_work = null;
                a.take_work = null;
                a.snapshot_work = null;
                return result;
            }
        };

        fn profileIo(g: anytype) ?std.Io {
            return if (@hasField(@TypeOf(g.*), "profile_io")) g.profile_io else null;
        }

        fn Worker(comptime G: type) type {
            return struct {
                const Self = @This();
                gpa: std.mem.Allocator,
                g: G,
                prepared: ple.PreparedRows,
                hash_from: usize,
                hash_history: [ple.max_n]i64,
                previous_id_bytes: usize = 0,
                previous_token_bytes: usize = 0,
                previous_storage_bytes: usize = 0,
                retained_tokens: usize = 0,
                attempted_ids: usize = 0,
                completed_ids: usize = 0,
                valid: bool = false,

                fn run(self: *Self) void {
                    const n = self.g.hash.n - 1;
                    const Hints = struct {
                        g: G,
                        io: ?std.Io,
                        hint_ns: *i96,
                        pub fn visit(v: @This(), _: usize, ids: []const i64) !void {
                            const start = if (v.io) |io| std.Io.Clock.awake.now(io).toNanoseconds() else 0;
                            defer if (v.io) |io| {
                                v.hint_ns.* += std.Io.Clock.awake.now(io).toNanoseconds() - start;
                            };
                            for (ids) |id| {
                                const loc = try v.g.hash.locate(id);
                                v.g.readers[loc.shard].hint(loc.local);
                            }
                        }
                    };
                    const io = profileIo(self.g);
                    const start = if (io) |clock| std.Io.Clock.awake.now(clock).toNanoseconds() else 0;
                    var hint_ns: i96 = 0;
                    const id_from = self.hash_from * self.prepared.hash.heads;
                    ple.hashRowsVisitCounted(self.prepared.hash, self.hash_history[0..n], self.prepared.tokens[self.hash_from..], self.prepared.ids[id_from..], self.prepared.history_after[0..n], &self.attempted_ids, &self.completed_ids, Hints{ .g = self.g, .io = io, .hint_ns = &hint_ns }) catch return;
                    self.valid = true;
                    if (io) |clock| {
                        const hash_ns = std.Io.Clock.awake.now(clock).toNanoseconds() - start - hint_ns;
                        std.debug.print("ple_hash_rows_prepared={d} ple_prepared_id_bytes={d} ple_owned_token_bytes={d} ple_prepared_storage_bytes={d} ple_worker_bytes={d} ple_worker_total_storage_bytes={d} ple_previous_id_bytes={d} ple_previous_token_bytes={d} ple_previous_storage_bytes={d} ple_worker_previous_id_copy_bytes=0 ple_worker_previous_token_copy_bytes=0 ple_retained_id_bytes={d} ple_retained_token_bytes={d} ple_prepare_hash_ns={d} ple_hint_ns={d}\n", .{
                            self.prepared.ids.len,
                            self.prepared.ids.len * @sizeOf(i64),
                            self.prepared.tokens.len * @sizeOf(u32),
                            self.prepared.storageBytes(),
                            @sizeOf(Self),
                            @sizeOf(Self) + self.prepared.storageBytes(),
                            self.previous_id_bytes,
                            self.previous_token_bytes,
                            self.previous_storage_bytes,
                            self.retained_tokens * self.prepared.hash.heads * @sizeOf(i64),
                            self.retained_tokens * @sizeOf(u32),
                            hash_ns,
                            hint_ns,
                        });
                    }
                }

                fn thread(self: *Self) void {
                    self.run();
                }

                fn discardOpaque(ctx: *anyopaque) void {
                    const self: *Self = @ptrCast(@alignCast(ctx));
                    self.prepared.deinit();
                    self.gpa.destroy(self);
                }

                fn takeOpaque(ctx: *anyopaque) ?ple.PreparedRows {
                    const self: *Self = @ptrCast(@alignCast(ctx));
                    if (!self.valid) {
                        self.prepared.deinit();
                        self.gpa.destroy(self);
                        return null;
                    }
                    const prepared = self.prepared;
                    self.gpa.destroy(self);
                    return prepared;
                }

                fn snapshotOpaque(ctx: *anyopaque, ahead: *Ahead) void {
                    const self: *Self = @ptrCast(@alignCast(ctx));
                    ahead.attempted_ids = self.attempted_ids;
                    ahead.completed_ids = self.completed_ids;
                    ahead.recomputed_ids = self.completed_ids;
                }
            };
        }

        /// Joins the exact active worker on `g`, clearing only that identity from the owner slot.
        pub fn wait(g: anytype) void {
            g.ahead_mutex.lockUncancelable(g.io);
            const completion = g.ahead;
            if (completion) |state| state.retain();
            g.ahead_mutex.unlock(g.io);
            const state = completion orelse return;
            state.join();
            g.ahead_mutex.lockUncancelable(g.io);
            if (g.ahead == state) {
                g.ahead = null;
                state.release(); // owner-slot reference
            }
            g.ahead_mutex.unlock(g.io);
            state.release(); // temporary wait reference
        }

        const Start = union(enum) { started: *Completion, busy, failed };

        /// Test-only latch keeps a worker in its hint callback so nested ownership assertions cannot race completion.
        const TestGate = struct {
            entered: std.atomic.Value(bool) = .init(false),
            released: std.atomic.Value(bool) = .init(false),

            pub fn block(gate: *TestGate) void {
                gate.entered.store(true, .release);
                while (!gate.released.load(.acquire)) std.Thread.yield() catch {};
            }
        };

        /// Installs a worker identity while holding the slot lock. Nested work never joins the outer owner.
        fn startCompletion(g: anytype, context: anytype, comptime spawn: anytype) Start {
            g.ahead_mutex.lockUncancelable(g.io);
            defer g.ahead_mutex.unlock(g.io);
            if (g.ahead) |previous| {
                if (!previous.isJoined()) return .busy;
                g.ahead = null;
                previous.release(); // prune a joined worker left by its Ahead handle
            }
            const state = Completion.create(g.gpa, g.io) catch return .failed;
            const thread = spawn(context) catch {
                state.release();
                return .failed;
            };
            state.setThread(thread);
            state.retain(); // Ahead handle; the initial reference belongs to g.ahead
            g.ahead = state;
            return .{ .started = state };
        }

        fn workerActive(g: anytype) bool {
            g.ahead_mutex.lockUncancelable(g.io);
            defer g.ahead_mutex.unlock(g.io);
            if (g.ahead) |state| {
                if (!state.isJoined()) return true;
                g.ahead = null;
                state.release();
            }
            return false;
        }

        fn eligible(g: anytype, tokens: []const u32, from: usize, to: usize) bool {
            return g.warm_ahead and (g.format == .nvfp4 or g.format == .fp8 or g.format == .nf4) and from < to and to <= tokens.len and from >= g.hash.n - 1;
        }

        const Plan = struct {
            history_before: [ple.max_n]i64,
            hash_history: [ple.max_n]i64,
            reused_tokens: usize,
            target_tokens: usize,
            discarded_ids: usize,
        };

        fn plan(g: anytype, tokens: []const u32, from: usize, to: usize, existing: ?*const ple.PreparedRows) Plan {
            const history_len = g.hash.n - 1;
            var before: [ple.max_n]i64 = undefined;
            for (tokens[from - history_len .. from], 0..) |token, i| before[i] = token;
            var hash_history = before;
            var reused: usize = 0;
            var old_ids: usize = 0;
            if (existing) |rows| {
                old_ids = rows.remainingIdCount();
                const available = @min(rows.remainingTokens().len, tokens.len - from);
                if (available > 0) {
                    // Keep the longest exact prefix even when a later candidate token diverges.
                    // `matchingPrefix` already rejects a changed hash identity or starting history.
                    reused = rows.matchingPrefix(g.hash, before[0..history_len], tokens[from .. from + available]);
                }
                if (reused > 0) {
                    var projected = rows.*;
                    projected.consume(reused) catch unreachable;
                    hash_history = projected.history_before;
                }
            }
            const target = @max(to - from, reused);
            return .{
                .history_before = before,
                .hash_history = hash_history,
                .reused_tokens = reused,
                .target_tokens = target,
                .discarded_ids = old_ids -| reused * g.hash.heads,
            };
        }

        fn makeWorker(g: anytype, tokens: []const u32, from: usize, p: Plan, existing: ?*const ple.PreparedRows) !?*Worker(@TypeOf(g)) {
            const G = @TypeOf(g);
            const W = Worker(G);
            if (p.reused_tokens == p.target_tokens) return null;
            const suffix_tokens = p.target_tokens - p.reused_tokens;
            const suffix_ids = try std.math.mul(usize, suffix_tokens, g.hash.heads);
            const token_capacity = if (p.reused_tokens == 0) try ple.PreparedRows.growth(0, suffix_tokens) else suffix_tokens;
            const id_capacity = try std.math.mul(usize, token_capacity, g.hash.heads);
            const ids = try g.gpa.alloc(i64, id_capacity);
            errdefer g.gpa.free(ids);
            const owned_tokens = try g.gpa.alloc(u32, token_capacity);
            errdefer g.gpa.free(owned_tokens);
            @memcpy(owned_tokens[0..suffix_tokens], tokens[from + p.reused_tokens ..][0..suffix_tokens]);
            var prepared: ple.PreparedRows = .{
                .gpa = g.gpa,
                .hash = g.hash,
                .tokens = owned_tokens[0..suffix_tokens],
                .ids = ids[0..suffix_ids],
                .token_storage = owned_tokens,
                .id_storage = ids,
            };
            @memcpy(prepared.history_before[0 .. g.hash.n - 1], p.hash_history[0 .. g.hash.n - 1]);
            const worker = try g.gpa.create(W);
            const previous_id_bytes = if (existing) |rows| rows.ids.len * @sizeOf(i64) else 0;
            const previous_token_bytes = if (existing) |rows| rows.tokens.len * @sizeOf(u32) else 0;
            const previous_storage_bytes = if (existing) |rows| rows.storageBytes() else 0;
            worker.* = .{
                .gpa = g.gpa,
                .g = g,
                .prepared = prepared,
                .hash_from = 0,
                .hash_history = p.hash_history,
                .previous_id_bytes = previous_id_bytes,
                .previous_token_bytes = previous_token_bytes,
                .previous_storage_bytes = previous_storage_bytes,
                .retained_tokens = p.reused_tokens,
            };
            return worker;
        }

        fn aheadFor(worker: anytype, completion: ?*Completion) Ahead {
            const W = @TypeOf(worker.*);
            return .{
                .completion = completion,
                .profile_io = profileIo(worker.g),
                .work = @ptrCast(worker),
                .discard_work = W.discardOpaque,
                .take_work = W.takeOpaque,
                .snapshot_work = W.snapshotOpaque,
            };
        }

        fn spawnWorker(worker: anytype) !std.Thread {
            const W = @TypeOf(worker.*);
            return std.Thread.spawn(.{}, W.thread, .{worker});
        }

        fn startPrepared(worker: anytype, comptime spawn: anytype) Ahead {
            const W = @TypeOf(worker.*);
            return switch (startCompletion(worker.g, worker, spawn)) {
                .started => |completion| aheadFor(worker, completion),
                .busy => blk: {
                    W.discardOpaque(@ptrCast(worker));
                    break :blk .{};
                },
                .failed => blk: {
                    W.run(worker);
                    break :blk aheadFor(worker, null);
                },
            };
        }

        pub fn warm(g: anytype, tokens: []const u32, from: usize, to: usize) void {
            if (!eligible(g, tokens, from, to)) return;
            const io = profileIo(g);
            const started = if (io) |clock| std.Io.Clock.awake.now(clock).toNanoseconds() else 0;
            var attempted_ids: usize = 0;
            var completed_ids: usize = 0;
            var hinted_ids: usize = 0;
            var hint_ns: i96 = 0;
            defer if (io) |clock| {
                const elapsed = std.Io.Clock.awake.now(clock).toNanoseconds() - started;
                std.debug.print("ple_hint_ids_planned={d} ple_hint_ids_attempted={d} ple_hint_ids_hashed={d} ple_hint_ids_issued={d} ple_hint_hash_ns={d} ple_hint_io_ns={d}\n", .{
                    (to - from) * g.hash.heads,
                    attempted_ids,
                    completed_ids,
                    hinted_ids,
                    elapsed - hint_ns,
                    hint_ns,
                });
            };
            var history: [ple.max_n]i64 = undefined;
            const hist = history[0 .. g.hash.n - 1];
            for (tokens[from - hist.len .. from], hist) |token, *h| h.* = token;
            var ids: [ple.max_heads]i64 = undefined;
            for (tokens[from..to]) |token| {
                attempted_ids += g.hash.heads;
                ple.lastIds(g.hash, hist, token, ids[0..g.hash.heads]) catch return;
                completed_ids += g.hash.heads;
                const hint_started = if (io) |clock| std.Io.Clock.awake.now(clock).toNanoseconds() else 0;
                for (ids[0..g.hash.heads]) |id| {
                    const at = g.hash.locate(id) catch return;
                    g.readers[at.shard].hint(at.local);
                }
                hinted_ids += g.hash.heads;
                if (io) |clock| hint_ns += std.Io.Clock.awake.now(clock).toNanoseconds() - hint_started;
                for (0..hist.len - 1) |i| hist[i] = hist[i + 1];
                hist[hist.len - 1] = token;
            }
        }

        fn warmAsyncPlain(g: anytype, tokens: []const u32, from: usize, to: usize) Ahead {
            if (!g.warm_async) {
                warm(g, tokens, from, to);
                return .{};
            }
            const Context = struct { g: @TypeOf(g), tokens: []const u32, from: usize, to: usize };
            const context: Context = .{ .g = g, .tokens = tokens, .from = from, .to = to };
            const Spawn = struct {
                fn run(c: Context) !std.Thread {
                    return std.Thread.spawn(.{}, warm, .{ c.g, c.tokens, c.from, c.to });
                }
            };
            return switch (startCompletion(g, context, Spawn.run)) {
                .started => |completion| .{ .completion = completion, .profile_io = profileIo(g) },
                .busy => .{},
                .failed => blk: {
                    warm(g, tokens, from, to);
                    break :blk .{};
                },
            };
        }

        fn warmAsyncPrepared(g: anytype, tokens: []const u32, from: usize, to: usize, existing: ?*const ple.PreparedRows) Ahead {
            if (ownsPreparedWindow(g)) {
                // A synchronous lane owner can have no active thread; nested Engine.forward still borrows its window.
                return .{};
            }
            if (workerActive(g)) {
                // Engine.forward may run under a serving-lane owner; it borrows that scheduling window.
                // Do not join the outer worker or hash/copy an overlapping nested window. The next gather
                // falls back to its normal exact hash path if no prepared window covers these rows.
                return .{};
            }
            const p = plan(g, tokens, from, to, existing);
            const retained = p.reused_tokens * g.hash.heads;
            const planned = (p.target_tokens - p.reused_tokens) * g.hash.heads;
            if (p.reused_tokens == p.target_tokens) return .{
                .profile_io = profileIo(g),
                .preserve_existing = retained > 0,
                .prepared_window = true,
                .retained_tokens = p.reused_tokens,
                .planned_ids = planned,
                .retained_ids = retained,
                .discarded_ids = p.discarded_ids,
            };
            const worker = makeWorker(g, tokens, from, p, existing) catch {
                // Allocation failure keeps the cached prefix and hints only the missing suffix. The next gather
                // computes exact IDs through the unchanged gather path because this fallback owns no row buffer.
                var fallback = warmAsyncPlain(g, tokens, from + p.reused_tokens, to);
                fallback.preserve_existing = retained > 0;
                fallback.retained_tokens = p.reused_tokens;
                fallback.planned_ids = planned;
                fallback.retained_ids = retained;
                fallback.discarded_ids = p.discarded_ids;
                return fallback;
            } orelse unreachable;
            const W = @TypeOf(worker.*);
            if (!g.warm_async) {
                W.run(worker);
                var ahead = aheadFor(worker, null);
                ahead.preserve_existing = retained > 0;
                ahead.prepared_window = ahead.work != null;
                ahead.planned_ids = planned;
                ahead.attempted_ids = worker.attempted_ids;
                ahead.completed_ids = worker.completed_ids;
                ahead.retained_ids = retained;
                ahead.retained_tokens = p.reused_tokens;
                ahead.recomputed_ids = worker.completed_ids;
                ahead.discarded_ids = p.discarded_ids;
                return ahead;
            }
            var ahead = startPrepared(worker, spawnWorker);
            ahead.preserve_existing = retained > 0;
            ahead.prepared_window = ahead.work != null;
            ahead.retained_tokens = p.reused_tokens;
            ahead.planned_ids = planned;
            ahead.retained_ids = retained;
            ahead.discarded_ids += p.discarded_ids;
            // `recomputed_ids` is completed work only; attempted and completed counts are captured after join.
            return ahead;
        }

        /// Keeps existing read-ahead behavior elsewhere; Qwen4 can independently retain exact prepared rows.
        pub fn warmAsync(g: anytype, tokens: []const u32, from: usize, to: usize) Ahead {
            return warmAsyncWithPrepared(g, tokens, from, to, null);
        }

        /// Extends an owned lane window after retaining the still-matching suffix of its prepared rows.
        pub fn warmAsyncWithPrepared(g: anytype, tokens: []const u32, from: usize, to: usize, existing: ?*const ple.PreparedRows) Ahead {
            comptime std.debug.assert(@typeInfo(@TypeOf(g)) == .pointer);
            if (!eligible(g, tokens, from, to)) return .{};
            if (comptime flashnext_geom.isQwen4Moe(S)) {
                if (g.prepared_rows) return warmAsyncPrepared(g, tokens, from, to, existing);
            }
            return warmAsyncPlain(g, tokens, from, to);
        }

        pub const TestSupport = struct {
            pub const Gate = TestGate;
            pub const planFor = plan;
            pub const worker = makeWorker;
            pub const start = startPrepared;
        };
        test {
            _ = @import("cuda_ple_ahead_test.zig").NS(S, @This());
        }
    };
}
