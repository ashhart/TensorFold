//! Flash Next's lane backend on the native CUDA server: chunked prompts, MTP draft windows, and shared rounds.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const living = @import("living");
const be = lanes.backend;
const flashnext_geom = @import("cuda_shape.zig");
const ring = 1024;
const round_streams = 32; // Streams a round takes at most (a round with more live streams takes them in turns).
/// The Triton entry points the pass launches and the head's two more: a captured set replaces our glue with all.
pub const captured_entries = [_][]const u8{ "_embed", "_hc_writeback", "_qmm_hcdown", "_hc_reduce_act", "_qmm_upmix", "_ple_gate", "_ple_conv", "_attn_prep", "_attn_gate", "_pool", "_scores", "_chunks", "_merge", "_router", "_topk_rows" };
pub const captured_head_entries = [_][]const u8{ "_rmsnorm", "_add_streams" };
/// `Tri` launches our glue, or a captured set's. `open` loads the checkpoint and serves greedy or keyed draws.
pub fn Namespace(comptime S: flashnext_geom.Shape, comptime Tri: type) type {
    return struct {
        const prompt = @import("cuda_prompt.zig").NS(S);
        const weights = @import("cuda_prompt_wt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const mtp_ops = @import("cuda_mtp_ops.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);
        const lanes_draft = @import("cuda_lanes_draft.zig").NS(S);
        const snap = @import("cuda_snap.zig").NS(S);
        const ranks = @import("cuda_rank_engine.zig").NS(S);
        const Glue = @import("cuda_glue.zig").NS(S).Glue;
        const slide_mod = @import("cuda_slide.zig").NS(S);
        const bytes = @import("cuda_lanes_bytes.zig").NS(S);
        const kvl = @import("cuda_kv_lanes.zig").NS(S);
        const lane_costs = @import("cuda_lane_costs.zig").NS(S);
        const pens = @import("cuda_penalties.zig").NS(S);

        pub const model_type = "qwen4_exp";
        pub const formats: []const []const u8 = &.{ "mlx-q4g32", "modelopt-mixed", "tfq3", "exl3" };
        // the model's window: past 2,048 keys the block indexer picks each row's 512 best blocks of 4 (cuda_batch.zig)
        pub const default_context: i64 = @intCast(prompt.max_tokens);
        // a prompt runs on the batched pass in chunks of this many rows, one a prefill_step: no staggered segments
        pub const max_segments: u32 = 1;
        pub const prompt_rows: u32 = @intCast(prompt.batch.default_chunk);
        /// The prompt cache's copies of a stream's state (cuda_snap.zig), called with `Loaded.target`.
        pub const snap_bytes = snaps.bytes;
        pub const snap_repeat_min: u32 = 16;
        /// Any row's state is exact (cuda_lanes_snap.zig), so the proven message starts keep states by default.
        pub const snap_message_starts: u8 = 4;
        pub const snap_intermediate = snap.ladder;
        /// Arbitrary-row snapshots with lookahead 1 cut learned prefix forks at part - 1 so later requests resume.
        pub const snap_fork = true;
        pub const snap_save = snaps.save;
        pub const snap_restore = snaps.restore;
        pub const snap_drop = snaps.drop;
        pub const kept_view = @import("cuda_disk.zig").NS(S).View(@This()); // their disk image (native/cuda_kept.zig)
        /// TF_FLASHNEXT_KV_PAGES: the pool's lanes, the pages of a request's rows and a drafted window (kvl).
        pub const windowRows = kvl.windowRows;
        pub fn attach(p: *anyopaque, streams: u32, count: usize) !void {
            const own = of(p);
            try own.kv.attach(own.gpa, own.engine, own.context, streams, count, own.device, own.io);
        }
        /// TF_KV_SHARE: prompts kept as pool pages, past them DeltaNet states and n-gram tails (cuda_lanes_share.zig).
        pub const share_pool = ledgerPool;
        pub const share_attach = shares.attach;
        pub const share_salted = true; // its share query keys by the request's content key and salt
        pub fn fits(p: *anyopaque, rows: u32, max_tokens: u32) bool {
            return of(p).kv.fits(rows, max_tokens);
        }
        pub fn ledgerPool(p: *anyopaque) ?*@import("core").kv_pool.Pool { // what the host's ledger counts (#1943)
            return if (of(p).kv.pool) |x| &x.pool else null;
        }
        /// The pass ignores its cuts, so states keep at any token; the MTP head reads one token on (lookahead 1).
        pub const cache_rules = struct {
            pub const lookahead: u32 = 1;
            pub const planned = false;
            pub const min_gap: u32 = 256;
            pub const min_prompt: u32 = 512;
        };
        pub const warm_quiet: u64 = 150 * std.time.ns_per_ms; // warm turns: a reply's background pass waits for quiet
        pub const takes_drafter = flashnext_geom.isQwen4Moe(S);
        pub const Options = struct { vision: ?@import("cuda_images.zig").NS(S).Limits = null, context: usize, drafts: bool, drafter: ?[]const u8 = null, drafter_bits: u8 = 4, segments: usize = 1, slide: bool = false, tp: usize = 1, rank: usize = 0, master: ?[]const u8 = null, master_port: u16 = 29551, one_stream: bool = false, loop_adapter: ?[]const u8 = null, loop_passes: usize = 2, loop_cd_omega: ?f32 = null, loop_cd_ref_first: ?bool = null, prompt_cache_gib: ?f64 = null };
        /// Living Weights' learner (--slide): lessons put neurons in each layer's pocket beside its shared expert.
        pub const slide = slide_mod.Slide(Tri);
        /// The first file a lesson would rewrite through a link, or null: a teaching copy may hard-link the others.
        pub const linked = slide_mod.linked;
        /// What a learner over the loaded engine `p` learns into; `dir` must outlive it.
        pub fn learnModel(p: *anyopaque, dir: []const u8) slide.Model {
            const own: *Cuda = @ptrCast(@alignCast(p));
            return .{ .e = own.engine, .tri = own.tri(), .dir = dir, .lay = own.lay };
        }
        /// One stream's prompt-and-reply driver, as native/cuda.zig types it; this family has none.
        pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;
        pub const Loaded = struct {
            vision: ?*@import("cuda_images.zig").NS(S).Vision = null,
            backend: be.Backend,
            facts: lanes.Model,
            rows: u32,
            prompt_rows: u32,
            /// Device bytes a stream allocates: its caches (and the head's cache, window); TF_KV_SHARE: a lane's fixed.
            stream_bytes: usize,
            /// Every stream allocates its own sequence; none rides on the engine's.
            free_streams: u32 = 0,
            ctx: *anyopaque,
            deinit: *const fn (*anyopaque) void,
            lone: ?LoneRun = null,
            learns: ?*anyopaque = null,
            learn_bytes: usize = 0,
            /// What the prompt cache's copies are taken from: the backend itself (snap_* look up the owner stream).
            target: *anyopaque,
            /// Whether our own glue runs (no captured set given, or one without this family's entry points).
            own_glue: bool = true,
            follow: ?*const fn (*anyopaque) anyerror!void = null,
            /// TF_FLASHNEXT_KV_PAGES: the streams beside the first take pages of one pool (null: their own caches).
            layout: ?@import("core").kv_pool.Layout = null,
            carved_bytes: u64 = 0, // TF_CUDA_CARVEOUT: the first window's bytes the carveout's planes hold
            draft_kind: ?[]const u8 = null, // published drafter kind ("DFlash2" when loaded with --drafter)
            engine_paged: bool = false, // TF_KV_SHARE: the engine's own stream a pool lane, its window as pages
            kv_share: @import("cuda_lanes_share.zig").NS(S).Decision = .cannot, // on: the host keeps prompts here
        };
        /// Device bytes of the checkpoint: the n-gram tables stay mapped, the MTP head counts; 0 if unread.
        pub fn deviceWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) u64 {
            return bytes.deviceWeightBytes(gpa, io, dir);
        }
        pub fn placementWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, rank: usize, drafts: bool) !u64 {
            return bytes.placementWeightBytes(gpa, io, dir, world, rank, drafts);
        }
        pub fn drafterWeightBytes(_: std.mem.Allocator, _: std.Io, o: anytype) !u64 {
            return if (o.drafts and o.drafter != null) dflash2.fixedBytes() else 0;
        }
        pub const worlds = bytes.worlds; // refused by name before admission and open, which take no others
        pub fn visionBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, rank: u32, world: u32) !u64 {
            return bytes.visionBytes(a, io, dir, rank, world);
        }
        pub fn healthy(ptr: *anyopaque) bool {
            if (of(ptr).ranks) |r| return r.healthy();
            return true;
        }
        pub fn benchmark(ptr: *anyopaque) struct { ranks: ?u32, group: ?[]const u8 } {
            const r = of(ptr).ranks;
            return .{ .ranks = if (r != null) 2 else 1, .group = if (r) |s| s.benchmark_group else null };
        }
        pub fn rankRoom(ptr: *anyopaque, local: u64) !u64 {
            if (of(ptr).ranks) |r| return r.room(local);
            return local;
        }
        /// A request this engine refuses, in words; with no engine (cuda.zig's open), a load it refuses.
        pub fn explain(ctx: ?*anyopaque, err: anyerror) ?[]const u8 {
            const words = @import("cuda_lanes_explain.zig").NS(S);
            return if (ctx == null) words.open(err) else words.explain(err);
        }
        pub const explains_open = true;
        /// A stream's caches; with the head, its cache, a window's buffers and the drafts it holds for the next round.
        const Lane = struct {
            seq: prompt.Seq,
            draft: ?mtp.Draft = null,
            dflash: ?dflash2.Lane = null,
            chain: mtp.Chain = .{},
            /// The prompt's next row while its pass runs a chunk a call; null once the prompt is in.
            filled: ?usize = 0,
            /// Where its caches came from: the pool's lanes, or its own (the one a pool leaves beside it).
            from: kvl.From = .none,
            /// Its sequence's and draft's fixed-size buffers' blocks (Parts), given back when it drops.
            part_seq: ?cuda.DeviceBuffer = null,
            part_draft: ?cuda.DeviceBuffer = null,
            /// Kept states its current prompt chunk fills on the way, until the cache takes them
            prepared: [prompt.batch.max_marks]?*snap.Snap = .{ null, null },
            shared: @import("cuda_lanes_share.zig").NS(S).Lane = .{}, // TF_KV_SHARE: its marks, resume, states kept
        };
        const Parts = @import("cuda_lane_parts.zig").Parts;
        const seq_parts = @import("cuda_seq_parts.zig").NS(S);
        const Ops = mtp.Ops(Tri);
        const snaps = @import("cuda_lanes_snap.zig").NS(S).Snaps(Cuda);
        const shares = @import("cuda_lanes_share.zig").NS(S).Share(Cuda);
        pub const Cuda = struct {
            gpa: std.mem.Allocator,
            context: usize,
            engine: *prompt.Engine,
            device: ?cuda.abi.Device = null, // the load context's: the page pool's arena maps from pieces on it
            io: ?std.Io = null, // the load's: the arena's thread maps pieces ahead with it
            vision: ?*@import("cuda_images.zig").NS(S).Vision = null,
            ranks: ?*ranks.Session = null,
            head: ?*mtp.Head = null,
            dflash: ?*dflash2.Drafter = null,
            /// A load's timed lane prices (cuda_lane_costs.zig): windows, shared passes and a chained draft step.
            prices: ?lane_costs.Costs = null,
            depth: usize = mtp.default_depth,
            depth_greedy: usize = mtp.default_depth_greedy,
            confidence: f64 = mtp.default_confidence,
            /// A captured Triton set (TENSORFOLD_CUDA_KERNELS) for comparison, else null: our own glue.
            set: ?cuda.aot.Set = null,
            glue: Glue,
            stream: cuda.Stream,
            lanes: std.AutoHashMapUnmanaged(*lanes.Stream, Lane) = .empty,
            parts: Parts = .{},
            /// A round's scores, every row [round_streams, vocab] bf16.
            logits: cuda.DeviceBuffer,
            drawn: [ring]u32 = undefined,
            next: u64 = 0,
            /// --slide: the pocket's layout, from config.json at load.
            lay: living.Layout = undefined,
            kv: kvl.State = .{},
            pens: pens.Rows = .{}, // presence and frequency penalties' device staging (cuda_penalties.zig)

            pub fn tri(self: *Cuda) Tri {
                return .{ .set = if (self.set) |*x| x else null, .own = &self.glue, .s = self.stream };
            }

            pub fn ops(self: *Cuda) Ops {
                return .{ .e = self.engine, .tri = self.tri(), .h = self.head.?, .main = if (self.ranks != null) .{
                    .ptr = self,
                    .forward = mainForward,
                    .verify = mainVerify,
                    .rollback = mainRollback,
                } else null };
            }

            fn mainForward(ptr: *anyopaque, q: *prompt.Seq, ids: []const u32, hooks: prompt.batch.Hooks) anyerror!void {
                const self = of(ptr);
                return self.ranks.?.forward(Tri, self.tri(), q, ids, hooks);
            }

            fn mainVerify(ptr: *anyopaque, q: *prompt.Seq, d: *mtp.Draft, ids: []const u32) anyerror!void {
                const self = of(ptr);
                return self.ranks.?.verify(Tri, self.tri(), q, d, ids);
            }

            fn mainRollback(ptr: *anyopaque, q: *prompt.Seq, d: *mtp.Draft, keep: usize) anyerror!void {
                const self = of(ptr);
                return self.ranks.?.keep(Tri, self.tri(), q, d, keep);
            }

            pub fn backend(self: *Cuda) be.Backend {
                const scoring_table: be.Backend.VTable = .{
                    .prefill = prefillFn,
                    .prefill_step = prefillStepFn,
                    .cancel_prefill = cancelPrefillFn,
                    .first = firstFn,
                    .queue = queueFn,
                    .read = readFn,
                    .verify = verifyFn,
                    .keep = keepFn,
                    .draft = draftFn,
                    .release = releaseFn,
                    .tree = treeFn,
                    .probabilities = probabilitiesFn,
                    .score = @import("cuda_score.zig").NS(S).Hook(Cuda, Tri).call,
                    .first_masked = firstMaskedFn,
                };
                const ranked_table = comptime @import("cuda_score.zig").NS(S).withoutScore(scoring_table);
                return .{ .ptr = self, .warm_images = false, .proposal_head = if (self.head) |h| &h.service else null, .first_before_draft = mtp.firstEarly(), .penalties = pens.offered(self.ranks != null), .vtable = if (self.ranks == null) &scoring_table else &ranked_table };
            }

            /// With the head: chains of up to 16 rows cut by its confidence; with DFlash2: block-8 (7 parallel drafts).
            pub fn facts(self: *const Cuda) lanes.Model {
                if (self.dflash) |df| return df.facts(mtp.window(), mtp.round_rows, round_streams);
                return lane_costs.facts(self.head != null, lane_costs.pricesOn(), if (self.prices) |*p| p else null, self.depth, self.depth_greedy, lanes_draft.batchHeads());
            }

            fn take(self: *Cuda, token: u32) u64 {
                const h = self.next;
                self.drawn[h % ring] = token;
                self.next += 1;
                return h;
            }

            pub fn value(self: *const Cuda, feed: be.Feed) u32 {
                return switch (feed) {
                    .handle => |h| self.drawn[h % ring],
                    .value => |v| v,
                };
            }

            /// The token after seq.logits' row at `position`, after penalties and `mask` (`w`: a plain round's).
            fn tokenAt(self: *Cuda, seq: *prompt.Seq, s: *lanes.Stream, position: u64, mask: []const u32, w: ?be.Window) !u32 {
                const penalized = s.penalties.active();
                if (s.sampling == null and mask.len == 0 and !penalized) return prompt.argmax(seq.logits);
                const row = try self.gpa.alloc(u16, prompt.vocabulary);
                defer self.gpa.free(row);
                for (row, 0..) |*v, i| v.* = std.mem.readInt(u16, seq.logits[2 * i ..][0..2], .little);
                if (penalized) try pens.lowerHostRow(self.gpa, s, position, w, row);
                if (mask.len > 0) mtp.maskRow(row, mask);
                return mtp.drawRow(self.gpa, row, null, position, s.sampling);
            }

            pub const penalize = pens.round; // a verify group's penalized rows lowered before its draws

            pub fn lane(self: *Cuda, s: *lanes.Stream) !*Lane {
                return self.lanes.getPtr(s) orelse return error.UnknownStream;
            }

            /// The stream's caches, from the kept state the cache names on a restore; its prompt pass starts there.
            fn open(self: *Cuda, s: *lanes.Stream) !*Lane {
                const ids = s.prompt();
                if (ids.len == 0 or ids.len + s.max_new > self.context) return error.PromptTooLong;
                const drafting = (self.head != null or self.dflash != null) and s.drafts;
                var begun = try shares.begin(self, s, drafting); // TF_KV_SHARE: pages to adopt, their state, marks
                defer begun.deinit(self.gpa, if (self.kv.pool) |p| &p.pool else null);
                const gop = try self.lanes.getOrPut(self.gpa, s);
                if (gop.found_existing) dropLane(self, gop.value_ptr);
                // without the head's drafts, one row a stream a round: only a drafted window can rewind its states
                if (!drafting) {
                    s.drafts = false;
                    s.proposer = null;
                }
                // a window's rows past the reply's last token (its drafts) still need cache slots
                const cap = @min(ids.len + s.max_new + (if (drafting) mtp.bufferRows() else 0), prompt.max_tokens);
                const from = self.kv.choose();
                // a contiguous lane's fixed-size buffers from the parts kept from an earlier stream
                var part_seq: ?cuda.DeviceBuffer = null;
                if (self.parts.on and self.ranks == null and from != .pool) part_seq = Parts.take(&self.parts.seqs, self.engine.driver, seq_parts.seqPartsBytes(self.engine.heads)) catch null;
                if (from == .pool) begun.handed(); // the open below holds the adopted pages from here
                gop.value_ptr.* = .{ .seq = (if (self.ranks) |r| r.create(cap) else if (from == .pool) self.kv.pool.?.openWith(cap, begun.pages()) else if (part_seq) |b| seq_parts.newSeqIn(self.engine, cap, b) else self.engine.newSeq(cap)) catch |err| {
                    if (part_seq) |b| Parts.give(&self.parts.seqs, self.gpa, b);
                    self.lanes.removeByPtr(gop.key_ptr);
                    return err;
                }, .from = from, .part_seq = part_seq };
                self.kv.opened(from);
                const l = gop.value_ptr;
                l.shared = begun.take();
                l.seq.untaught = s.untaught;
                errdefer {
                    dropLane(self, l);
                    self.lanes.removeByPtr(gop.key_ptr);
                }
                if (drafting and self.dflash != null) try dflash2.openLane(self.gpa, self.engine, self.stream, cap, &l.draft, &l.dflash) else if (drafting and from != .pool and l.part_seq != null) {
                    l.part_draft = try Parts.take(&self.parts.drafts, self.engine.driver, mtp.Draft.partsBytes(self.head.?.ids.len, self.engine.chunk, self.engine.heads));
                    l.draft = try mtp.Draft.initParts(self.gpa, self.engine.driver, self.stream, cap, self.head.?.ids.len, self.engine.chunk, self.engine.heads, l.part_draft.?);
                } else if (drafting) l.draft = if (from == .pool) try self.kv.pool.?.draft(&l.seq, cap) else try mtp.Draft.init(self.gpa, self.engine.driver, self.stream, cap, self.head.?.ids.len, self.engine.chunk, self.engine.heads);
                if (l.draft) |*d| {
                    d.label = s.id;
                    if (self.engine.loop) |lp| try d.attachLoop(self.engine.driver, self.stream, lp);
                }
                s.cached = 0;
                // one rank restores first so a kept state's images skip the tower; ranks send every image's rows unfed
                if (self.ranks == null) try snaps.resumeKept(self, s, l, ids.len, &begun);
                if (s.images.len != 0) {
                    const v = self.vision orelse return error.VisionNotEnabled;
                    l.seq.media = try v.state(ids, s.images, if (self.ranks == null) l.filled.? else 0);
                    if (self.ranks) |r| try r.setMedia(&l.seq);
                }
                if (l.draft) |*d| d.media = if (l.seq.media) |*m| m.view() else null;
                if (self.ranks != null) try snaps.resumeKept(self, s, l, ids.len, &begun);
                return l;
            }
            /// One prompt chunk, rows picked as it starts (busy for a warm pass), cut at an unkept mark; true at last.
            fn step(self: *Cuda, s: *lanes.Stream, l: *Lane, _: u32) !bool {
                const ids = s.prompt();
                const at = l.filled orelse return true;
                if (s.isCancelled()) {
                    s.keepInterruptedPrefill(@intCast(at));
                    return error.Cancelled;
                }
                const rows = @import("cuda_chunk.zig").NS(S).passRows(&self.lanes, s, if (s.yield_check == null) self.engine.chunk else self.engine.busy_chunk, self.engine.busy_chunk);
                var marks: [prompt.batch.max_marks]prompt.batch.Mark = .{ .{}, .{} };
                defer snaps.dropPrepared(self, l);
                const cut = snaps.cut(self, s, l, ids, at, @min(ids.len, at + rows), &marks);
                const last = cut.stop == ids.len;
                // Borrows immutable ids and post-init ngram readers until defer ahead.join() runs before return.
                var ahead = self.engine.ngram.warmAsync(ids, cut.stop, @min(ids.len, cut.stop + rows));
                defer ahead.join();
                if (self.dflash) |df| try df.prefillLane(Tri, self.tri(), self.engine, self.stream, &l.seq, &l.dflash, ids, at, cut.stop, marks, last) else if (l.draft) |*d| {
                    try self.ops().prefillChunk(&l.seq, d, ids, at, cut.stop, marks);
                } else if (self.ranks) |r| {
                    try r.forward(Tri, self.tri(), &l.seq, ids[at..cut.stop], .{ .logits = if (last) .last else .none, .prompt = true });
                } else try self.engine.forward(Tri, self.tri(), &l.seq, ids[at..cut.stop], .{ .logits = if (last) .last else .none, .prompt = true, .marks = marks });
                l.filled = if (last) null else cut.stop;
                if (cut.kept > 0) try snaps.handOver(self, s, l, marks[0..cut.kept]);
                try snaps.reached(self, s, l, cut.stop, last);
                return last;
            }
        };
        pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, captured: ?[]const u8, o: Options) !Loaded {
            return @import("cuda_lanes_load.zig").NS(S).open(@This(), gpa, io, ctx, dir, captured, o);
        }

        /// The captured set at `dir` when it holds every entry point (the head's too when drafting), else null.
        pub fn comparison(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, ctx: *const cuda.Context, dir: []const u8, drafts: bool) !?cuda.aot.Set {
            return @import("cuda_lanes_load.zig").NS(S).comparison(gpa, io, driver, ctx, dir, drafts, &captured_entries, &captured_head_entries);
        }

        pub fn follow(ptr: *anyopaque) anyerror!void {
            const self = of(ptr);
            return self.ranks.?.follow(Tri, self.tri(), self.logits.ptr);
        }

        pub fn release(p: *anyopaque) void {
            const own: *Cuda = @ptrCast(@alignCast(p));
            cuda.completion.drain(own.engine.driver, own.stream, "flashnext: release did not drain");
            var it = own.lanes.valueIterator();
            while (it.next()) |l| dropLane(own, l);
            own.lanes.deinit(own.gpa);
            own.parts.deinit(own.gpa);
            own.engine.round_graph.clear();
            own.pens.deinit(own.gpa);
            own.logits.free();
            if (own.dflash) |df| df.deinit();
            if (own.head) |h| h.deinit();
            if (own.vision) |v| v.deinit();
            if (own.ranks) |r| r.deinit();
            if (own.kv.pool) |kp| kp.deinit();
            own.engine.deinit();
            if (own.set) |*x| x.deinit();
            own.glue.deinit();
            own.stream.deinit();
            own.gpa.destroy(own);
        }

        fn dropLane(self: *Cuda, l: *Lane) void {
            cuda.completion.drain(self.engine.driver, self.stream, "flashnext: a failed or closed lane did not drain");
            snaps.dropPrepared(self, l);
            if (l.dflash) |*dl| dl.deinit();
            l.shared.deinit(self.gpa);
            if (l.draft) |*d| d.deinit();
            if (self.ranks) |r| r.drop(&l.seq) else if (!self.kv.close(l.from, &l.seq)) l.seq.deinit(self.gpa);
            // the blocks after both: a state / spare swap may have left views of each in the other
            if (l.part_draft) |b| Parts.give(&self.parts.drafts, self.gpa, b);
            if (l.part_seq) |b| Parts.give(&self.parts.seqs, self.gpa, b);
            l.part_draft = null;
            l.part_seq = null;
        }

        fn of(ptr: *anyopaque) *Cuda {
            return @ptrCast(@alignCast(ptr));
        }

        fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self = of(ptr);
            const l = try self.open(s);
            while (!s.yields()) if (try self.step(s, l, 0)) return; // a warm pass steps aside between chunks
            s.keepInterruptedPrefill(@intCast(l.filled.?)); // the cache keeps what it filled
            return error.Yielded;
        }

        /// One chunk of the stream's prompt between the other streams' rounds; the first call opens its caches.
        fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, _: u32) anyerror!bool {
            const self = of(ptr);
            if (self.lanes.getPtr(s) == null and self.kv.waits(s.prompt().len + s.max_new, self.lanes.count())) return false;
            const l = if (self.lanes.getPtr(s)) |x| (if (x.filled != null) x else try self.open(s)) else try self.open(s);
            return self.step(s, l, 0);
        }

        fn cancelPrefillFn(ptr: *anyopaque, s: *lanes.Stream) !void {
            if (of(ptr).lanes.getPtr(s)) |l| if (l.filled) |at| s.keepInterruptedPrefill(@intCast(at));
        }

        fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.filled != null or position != l.seq.fed) return error.PositionMismatch;
            return self.take(try self.tokenAt(&l.seq, s, position, &.{}, null));
        }

        /// The first token drawn among `mask`'s allowed tokens (structured output), from the prompt's last row.
        fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.filled != null or position != l.seq.fed) return error.PositionMismatch;
            return self.take(try self.tokenAt(&l.seq, s, position, mask, null));
        }

        fn queueFn(_: *anyopaque, _: *lanes.Stream, _: be.Feed, _: u64) anyerror!u64 {
            return error.NotPipelined;
        }

        fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
            const self = of(ptr);
            if (handle >= self.next or self.next - handle > ring) return error.NoSuchToken;
            return self.drawn[handle % ring];
        }

        /// A drafting stream's window in one batched pass; streams without drafts share rounds, each row its own bits.
        fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
            const self = of(ptr);
            const seqs = try self.gpa.alloc(*prompt.Seq, windows.len);
            defer self.gpa.free(seqs);
            const ids = try self.gpa.alloc(u32, windows.len);
            defer self.gpa.free(ids);
            const at_window = try self.gpa.alloc(usize, windows.len);
            defer self.gpa.free(at_window);
            const row_ids = try self.gpa.alloc([mtp.max_rows]u32, windows.len);
            defer self.gpa.free(row_ids);
            const drafted = try self.gpa.alloc(usize, windows.len);
            defer self.gpa.free(drafted);
            var plain: usize = 0;
            var held: usize = 0;
            for (windows, out, 0..) |w, *o, wi| {
                if (w.held != 0 or w.parents != null) return error.HeldDraftsNotBuilt;
                const l = try self.lane(w.stream);
                const rows = w.rows();
                if (l.draft != null) {
                    if (rows > mtp.window()) return error.WindowTooWide;
                    for (w.positions, 0..) |p, r| if (p != l.seq.fed + 1 + r) return error.PositionMismatch;
                    row_ids[wi][0] = w.pending;
                    @memcpy(row_ids[wi][1..rows], w.tokens);
                    drafted[held] = wi;
                    held += 1;
                } else {
                    if (rows != 1) return error.CannotRewind;
                    if (w.positions[0] != l.seq.fed + 1) return error.PositionMismatch;
                    seqs[plain] = &l.seq;
                    ids[plain] = w.pending;
                    at_window[plain] = wi;
                    plain += 1;
                }
                if (w.tokens.len > 0) @memcpy(o.drafts[0..w.tokens.len], w.tokens);
            }
            const env_rows = try @import("sys").environment.read(usize, "TF_FLASHNEXT_WINDOW_ROWS", mtp.round_rows);
            const cap = @min(@min(env_rows, mtp.round_rows), self.engine.chunk);
            try @import("cuda_lanes_verify.zig").NS(S).windows(self, windows, out, drafted[0..held], row_ids, cap);
            var at: usize = 0;
            while (at < plain) : (at += round_streams) {
                const n = @min(round_streams, plain - at);
                if (self.ranks) |r| try r.round(Tri, self.tri(), seqs[at..][0..n], ids[at..][0..n], self.logits.ptr) else try self.engine.round(Tri, self.tri(), seqs[at..][0..n], ids[at..][0..n], self.logits.ptr);
            }
            for (seqs[0..plain], at_window[0..plain]) |q, wi| out[wi].sampled[0] = try self.tokenAt(q, windows[wi].stream, windows[wi].positions[0], windows[wi].masks, windows[wi]);
        }

        /// Each window keeps its first rows (a chain's prefix): the DeltaNet states replayed over them alone.
        fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
            const self = of(ptr);
            for (windows, paths) |w, path| {
                if (path.len == 0 or path.len > w.rows()) return error.CannotRewind;
                for (path, 0..) |r, i| if (r != i) return error.CannotRewind;
                const l = try self.lane(w.stream);
                if (l.draft) |*d| try (if (self.dflash) |df| df.keepLane(self.engine, self.stream, &l.seq, d, &l.dflash, path.len) else self.ops().rollback(&l.seq, d, path.len)) else if (path.len != w.rows()) return error.CannotRewind;
            }
        }

        /// The head (or external DFlash2 drafter) absorbs the kept rows and proposes the next window's drafts.
        fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
            const self = of(ptr);
            if (self.dflash) |df| return df.draftRequests(self, requests);
            if (self.head == null) return error.NoDraftHead;
            defer lanes_draft.depthLog(self, requests);
            const rule = lanes_draft.rule(self, requests.len);
            // a shared round's chains: their heads in one pass a step (the drafts each would get alone)
            var batched: [mtp_ops.max_lanes]bool = @splat(false);
            if (lanes_draft.batchHeads() and requests.len > 1 and requests.len <= mtp_ops.max_lanes) try lanes_draft.batched(self, requests, &batched);
            for (requests, 0..) |r, ri| {
                if (ri < batched.len and batched[ri]) continue;
                if (r.lanes != null) return error.TreesNotBuilt;
                const l = try self.lane(r.stream);
                const d = if (l.draft) |*x| x else return error.NoDraftHead;
                // the window's kept rows: rollback is idempotent, so a later keep finds it done
                if (r.rows) |path| try self.ops().rollback(&l.seq, d, path.len) else {
                    if (d.open) try self.ops().rollback(&l.seq, d, d.rows);
                }
                if (r.position != l.seq.fed + 1) return error.PositionMismatch;
                // the window's rows past the cache's room cannot run: fewer drafts there
                const count = @min(@min(r.depth, mtp.depthFor(r.stream.sampling, self.depth, rule.greedy)), l.seq.cap - l.seq.fed - 1);
                if (r.rows) |path| {
                    for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                    if (r.follow.len < path.len) return error.PositionMismatch;
                    try self.ops().draft(d, r.follow[0..path.len], d.streams.ptr, r.position, count, r.stream.sampling, lanes_draft.stopFor(self, rule, r.stream.sampling), &l.chain);
                } else {
                    const first = self.value(r.first orelse return error.NoFirstToken);
                    try self.ops().draft(d, &.{first}, d.prompt_last, r.position, count, r.stream.sampling, lanes_draft.stopFor(self, rule, r.stream.sampling), &l.chain);
                }
            }
        }

        /// The held chain as host tokens: the round loop verifies them as it would copied ones.
        fn treeFn(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.draft == null) return null;
            return .{ .count = @intCast(l.chain.n), .tokens = try gpa.dupe(u32, l.chain.slice()) };
        }

        /// Each held draft's chain chance under the head (windows.nodeChances): p1 * ... * pj at temperature 1.
        fn probabilitiesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.draft == null or out.len > l.chain.n) return false;
            var chance: f64 = 1;
            for (out, l.chain.probs[0..out.len]) |*o, p| {
                chance *= p;
                o.* = chance;
            }
            return true;
        }

        fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
            const self = of(ptr);
            if (self.lanes.fetchRemove(s)) |kv| {
                var l = kv.value;
                // its rounds drain first, or the process ends: a failed wait never frees what the GPU may still use
                @import("qwen_vision").completion.drain(self.engine.driver, self.stream);
                dropLane(self, &l);
            }
        }

        test {
            _ = @import("cuda_images_test.zig").NS(S).Cases(Cuda, Cuda.open, dropLane);
            _ = @import("cuda_lanes_restore_test.zig").NS(S).Cases(Cuda, Cuda.open, snaps.restore, dropLane);
            _ = @import("cuda_lanes_admission_test.zig").NS(S).Cases(Cuda, Cuda.open, dropLane);
            _ = @import("cuda_score.zig").NS(S).CapabilityCases(Cuda);
            _ = @import("cuda_lanes_vision_test.zig").NS(S).Cases(@This());
            _ = @import("cuda_lane_costs.zig").NS(S);
            _ = dflash2;
        }

        test "a bad TF_FLASHNEXT_CHUNK, _CHUNK_SOLO or TF_FLASHNEXT_LOAD_THREADS is refused at load before the loader takes a stream, a module or a buffer" {
            const env = @import("sys").env;
            // every driver entry point undefined: the refusal must come before the first call
            var driver: cuda.Driver = undefined;
            const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
            // a chunk the table refuses is named at startup, so it never reaches the reader's own BadChunk
            for ([_]struct { [*:0]const u8, [*:0]const u8, anyerror }{ .{ "TF_FLASHNEXT_CHUNK", "0", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK", "16385", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK", "4k", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK_SOLO", "1024", error.BadChunk }, .{ "TF_FLASHNEXT_LOAD_THREADS", "0", error.BadLoadThreads }, .{ "TF_FLASHNEXT_LOAD_THREADS", "33", error.BadLoadThreads }, .{ "TF_FLASHNEXT_LOAD_THREADS", "8x", error.BadLoadThreads } }) |bad| {
                _ = env.setenv(bad[0], bad[1], 1);
                defer _ = env.unsetenv(bad[0]);
                try std.testing.expectError(bad[2], open(std.testing.allocator, std.testing.io, &ctx, "no-such-checkpoint", null, .{ .context = 4096, .drafts = true }));
            }
        }
    };
}
