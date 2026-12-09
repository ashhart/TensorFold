const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! TF_KV_SHARE: a Flash Next prompt kept as its lane's pool pages; DeltaNet states, n-gram tail in held pages.
        const std = @import("std");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const kp = @import("core").kv_prompts;
        const kv = @import("core").kv_pool;
        const snap = @import("cuda_snap.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);

        /// A drafting stream's prompt namespace: the MTP head's rows ride its pages, DFlash2's rings its kept states.
        pub const drafting_namespace: u64 = 1;

        /// TF_KV_SHARE at load: on; off where it could keep (unset, no prompt cache); or cannot (no pages, ranks).
        pub const Decision = enum { cannot, off, on };

        /// TF_KV_SHARE's one load decision: states asked, on pages, one rank, a prompt cache, no states kept mid-pass.
        pub fn decide(states: usize, page_tokens: usize, tp: usize, cache_gib: ?f64, in_pass: ?bool) !Decision {
            if (states == 0) return if (tp != 1 or page_tokens == 0) .cannot else .off;
            if (tp != 1) return error.FlashNextShareOnRanks; // rank 0's pool alone would hold the prompts
            if (page_tokens == 0) return error.FlashNextShareNeedsPages;
            if (cache_gib) |g| if (g <= 0) return .off; // --prompt-cache-gib 0: no store, so no share
            if (in_pass == true) return error.FlashNextShareInPass; // its states keep in held pages at the pass's marks
            return .on;
        }

        /// A lane's part in the store: its query (the images owned), its pass's marks (owned), the states it kept.
        pub const Lane = struct {
            query: ?kp.Query = null,
            images: []kp.Image = &.{},
            marks: []const u32 = &.{},
            kept: u32 = 0,

            pub fn deinit(l: *Lane, gpa: std.mem.Allocator) void {
                gpa.free(l.images);
                gpa.free(l.marks);
                l.* = .{};
            }
        };

        /// A kept state's DeltaNet states and n-gram tail at `at` in held pages (`ids`); DFlash2's rings in `ring`.
        pub const Held = struct { at: u32, history: [2]i64, ids: []u32, ring: []u32 = &.{}, ring_from: u64 = 0 };

        /// What the store's save and restore are handed: the stream, and the state a resume puts in as its lane opens.
        pub const Owner = struct { s: *lanes.Stream, pending: ?*Held = null };

        /// The store's query for `s` and its `images`, or null: logprobs, lessons, unkeyed images, odd keys keep none.
        pub fn query(s: *const lanes.Stream, drafting: bool, images: []const kp.Image) ?kp.Query {
            if (!kp.cacheable(s)) return null;
            var q: kp.Query = .of(kp.cacheKey(s).?);
            q.images = images;
            q.salt = s.cache_salt;
            q.namespace = if (drafting) drafting_namespace else 0;
            q.message_starts = s.message_starts;
            return q;
        }

        /// A pass's start in the store: pages to adopt (held until a lane takes them), the state they resume, its part.
        pub const Begun = struct {
            lane: Lane = .{},
            adopt: std.ArrayList(u32) = .empty,
            /// A lane's open took `adopt`'s holds (pages).
            taken: bool = false,
            /// Where the store's plan resumes the pass (0: its start), and the state it restored there.
            from: u32 = 0,
            pending: ?*Held = null,

            /// What an open leaves behind: pages no lane took back to `pool`, a lane part no lane took freed.
            pub fn deinit(b: *Begun, gpa: std.mem.Allocator, pool: ?*kv.Pool) void {
                if (pool) |p| if (!b.taken) for (b.adopt.items) |id| p.release(id);
                b.adopt.deinit(gpa);
                b.lane.deinit(gpa);
                b.* = .{};
            }

            /// The pages a lane adopts.
            pub fn pages(b: *const Begun) []const u32 {
                return b.adopt.items;
            }

            /// A lane's open holds `pages()` from here (and releases them if it fails), so `deinit` leaves them.
            pub fn handed(b: *Begun) void {
                b.taken = true;
            }

            /// The lane's part, the lane's from here.
            pub fn take(b: *Begun) Lane {
                const l = b.lane;
                b.lane = .{};
                return l;
            }
        };

        pub fn Share(comptime Cuda: type) type {
            return struct {
                fn of(ptr: *anyopaque) *Cuda {
                    return @ptrCast(@alignCast(ptr));
                }

                /// The store the prompt passes resume and keep through (null: none, so a pass keeps nothing).
                pub fn attach(ptr: *anyopaque, prompts: ?kp.Prompts) void {
                    of(ptr).kv.prompts = prompts;
                }

                /// Before a stream's lane opens: its query, the deepest kept state's pages to adopt, the rest pending.
                pub fn begin(self: *Cuda, s: *lanes.Stream, drafting: bool) !Begun {
                    const pr = self.kv.prompts orelse return .{};
                    const ims = try kp.images(self.gpa, s.images);
                    const q = query(s, drafting, ims) orelse {
                        self.gpa.free(ims);
                        return .{};
                    };
                    var b: Begun = .{ .lane = .{ .query = q, .images = ims } };
                    errdefer b.deinit(self.gpa, null); // a failed plan holds no page
                    var owner: Owner = .{ .s = s };
                    const p = try pr.plan(self.gpa, &self.kv.pool.?.pool, q, s.history_len, s.shared_prefixes, &owner, &b.adopt);
                    b.lane.marks = p.marks;
                    b.from = p.from;
                    s.cache_why = p.why;
                    b.pending = owner.pending;
                    return b;
                }

                /// The pending state into the lane over its adopted pages: the pass resumes at the plan's `from`.
                pub fn resumeAt(self: *Cuda, s: *lanes.Stream, l: anytype, b: *const Begun) !void {
                    // the store restores a state wherever its plan resumes; any other pairing is refused, never resumed
                    const kept = b.pending orelse {
                        if (b.from != 0) return error.KeptStateMismatch;
                        return;
                    };
                    if (kept.at != b.from) return error.KeptStateMismatch;
                    // a drafter's lane resumes with the rings kept beside the state, never with stale ones
                    if (l.dflash != null and kept.ring.len == 0) return error.KeptStateMismatch;
                    try snap.moveOwn(self.stream, &l.seq, self.kv.pool.?.heldAt(kept.ids), false);
                    if (l.dflash) |*dl| {
                        try snap.moveRings(self.stream, dl, self.kv.pool.?.heldAt(kept.ring), false);
                        dl.resetAt(kept.ring_from);
                        dl.end = kept.at;
                    }
                    try self.stream.synchronize();
                    l.seq.history = kept.history;
                    l.seq.fed = kept.at;
                    if (l.draft) |*d| { // the head's rows are the adopted pages' (a drafting stream's namespace)
                        d.reset();
                        d.len = kept.at;
                    }
                    l.filled = kept.at;
                    s.cached = kept.at;
                }

                /// The pass stands at `at`: at one of its marks the store keeps it; at its end one log line.
                pub fn reached(self: *Cuda, s: *lanes.Stream, l: anytype, at: usize, last: bool) !void {
                    const pr = self.kv.prompts orelse return;
                    if (last) return pr.report(s.prompt().len, s.cached, l.shared.kept);
                    const q = l.shared.query orelse return;
                    if (std.mem.indexOfScalar(u32, l.shared.marks, @intCast(at)) == null) return;
                    var owner: Owner = .{ .s = s };
                    // a failed keep may leave the table naming pages its lease lacks: the pass fails, never runs on
                    _ = try self.kv.pool.?.keep(pr, &l.seq, q, at, &owner);
                }

                /// The owner's state at `at`: its rows the store's pages, its own pieces copied into held pages.
                pub fn save(self: *Cuda, owner: *anyopaque, at: u32) !*Held {
                    const o: *Owner = @ptrCast(@alignCast(owner));
                    const l = try self.lane(o.s);
                    if (l.seq.fed != at) return error.NotAtMark;
                    if (l.draft) |*d| { // pending DeltaNet rows into the states first
                        if (l.dflash != null) try dflash2.Drafter.flushLate(self.engine, self.stream, &l.seq, d) else {
                            try self.ops().flushLate(&l.seq, d);
                            if (d.len != at or d.drafted != 0) return error.NotAtMark; // the head's rows end at `at`
                        }
                    }
                    if (l.dflash) |*dl| if (dl.end != at) return error.NotAtMark; // the rings' rows end at `at`
                    const x = self.kv.pool.?;
                    const held = try self.gpa.create(Held);
                    errdefer self.gpa.destroy(held);
                    var ids = try kp.holdBlob(self.gpa, &x.pool, x.blobPages(snap.ownBytes(l.seq.heads)));
                    errdefer kp.dropBlob(self.gpa, &x.pool, &ids);
                    try x.mapped(ids);
                    errdefer cuda.completion.drain(self.engine.driver, self.stream, "flashnext: a failed kept state did not drain");
                    try snap.moveOwn(self.stream, &l.seq, x.heldAt(ids), true);
                    var ring: []u32 = &.{};
                    errdefer kp.dropBlob(self.gpa, &x.pool, &ring);
                    if (l.dflash) |*dl| {
                        ring = try kp.holdBlob(self.gpa, &x.pool, x.blobPages(dflash2.ringBytes()));
                        try x.mapped(ring);
                        try snap.moveRings(self.stream, dl, x.heldAt(ring), true);
                    }
                    try self.stream.synchronize();
                    const ring_from = if (l.dflash) |*dl| dl.from else 0;
                    held.* = .{ .at = at, .history = l.seq.history, .ids = ids, .ring = ring, .ring_from = ring_from };
                    l.shared.kept += 1;
                    return held;
                }

                /// A kept state's held pages back to the pool once the copies out of them are done, then the state.
                pub fn drop(self: *Cuda, kept: *Held) void {
                    cuda.completion.drain(self.engine.driver, self.stream, "flashnext: a kept state's drop did not drain");
                    kp.dropBlob(self.gpa, &self.kv.pool.?.pool, &kept.ids);
                    kp.dropBlob(self.gpa, &self.kv.pool.?.pool, &kept.ring);
                    self.gpa.destroy(kept);
                }

                /// Bytes a kept state holds past the store's pages: its pieces' and rings' whole pages, as saved.
                pub fn bytes(self: *Cuda) u64 {
                    const x = self.kv.pool.?;
                    const ring = if (self.dflash != null) x.blobPages(dflash2.ringBytes()) else 0;
                    return (x.blobPages(snap.ownBytes(self.engine.heads)) + ring) * x.layout.pageBytes();
                }
            };
        }
    };
}
