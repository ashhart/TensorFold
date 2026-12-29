const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Family startup kept separate from the request lifecycle.
        const std = @import("std");
        const cuda = @import("cuda");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);
        const ranks = @import("cuda_rank_engine.zig").NS(S);
        const config = @import("cuda_config.zig").NS(S);
        const Glue = @import("cuda_glue.zig").NS(S).Glue;
        const images = @import("cuda_images.zig").NS(S);
        const lane_bytes = @import("cuda_lanes_bytes.zig").NS(S);
        const snapNS = @import("cuda_lanes_snap.zig").NS(S);
        pub fn open(comptime F: type, gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, captured: ?[]const u8, o: F.Options) !F.Loaded {
            try @import("env_validate.zig").startup();
            const recompute_on_resume = if (comptime flashnext_geom.isQwen4Moe(S))
                try @import("sys").environment.read(bool, "TF_QWEN4_MTP_RECOMPUTE_ON_RESUME", false)
            else
                false;
            if (o.vision) |v| try @import("qwen_vision").media.checkLimits(v);
            // --vision on a checkpoint without a tower refuses by name (core's gate) before a stream or a weight loads
            if (o.vision != null) _ = try @import("engine_api").visionGate(true, try @import("qwen_vision").Settings.readWithVideo(gpa, io, dir, flashnext_geom.isQwen4Moe(S)) != null);
            var load_cache = @import("core").checkpoint.cache.Load.begin(io, o.tp > 1);
            defer load_cache.deinit();
            const Cuda = F.Cuda;
            const round_streams = 32;

            if (o.context > prompt.max_tokens) return error.ContextOverWindow;
            if (o.segments != 1) return error.UnsupportedOption;
            if (!@import("cuda_tp_plan.zig").NS(S).isSupportedWorld(o.tp)) return error.FlashNextRanksOverTwo;
            if (o.rank >= o.tp) return error.BadRank;
            const page_tokens = try @import("cuda_kv_lanes.zig").NS(S).paging();
            // TF_KV_SHARE, decided once: refused on ranks, without pages or with in-pass keeps; off without a cache
            const in_pass = @import("cuda_lanes_snap.zig").NS(S).keepInPassSet();
            const decision = try @import("cuda_lanes_share.zig").NS(S).decide(try @import("core").kv_prompts.sharing(), page_tokens, o.tp, o.prompt_cache_gib, in_pass);
            const share = decision == .on;
            const state_pages = try @import("cuda_kv_lanes.zig").NS(S).statePages();
            if (state_pages and page_tokens == 0) return error.FlashNextStatePagesNeedKvPages;
            if (state_pages and share) return error.FlashNextStatePagesWithShare; // a shared lane's states are its own
            const embedded_mtp = flashnext_geom.isQwen4Moe(S) and o.drafts and o.drafter == null and (o.tp == 1 or o.rank == 0);
            const requested_snapshot_policy = snapNS.policyFor(flashnext_geom.isQwen4Moe(S), recompute_on_resume, embedded_mtp);
            if (!snapNS.supportsSharedPages(requested_snapshot_policy, share)) return error.FlashNextSelectiveSnapshotsWithShare;
            // refused before stream, glue or capture loads: largest pass, wider at --parallel 1 on one rank
            const chunk = try @import("cuda_chunk.zig").NS(S).soloRows(try prompt.chunkRows(), o.one_stream and o.tp == 1);
            _ = try @import("cuda_modelopt_threads.zig").NS(S).configured(); // TF_FLASHNEXT_LOAD_THREADS, refused before any load
            const use_dflash = o.drafts and o.drafter != null;
            if (use_dflash and !flashnext_geom.isQwen4Moe(S)) return error.UnsupportedDFlash2Target;
            if (use_dflash and o.tp != 1) return error.FlashNextDrafterRanksUnsupported;
            if (use_dflash and o.slide) return error.FlashNextDrafterSlideUnsupported;
            if (use_dflash and captured != null) return error.FlashNextDrafterCapturedUnsupported;
            if (use_dflash and o.loop_adapter != null) return error.FlashNextDrafterLoopUnsupported;
            if (use_dflash and o.drafter_bits != 0 and o.drafter_bits != 4) return error.FlashNextDrafterBitsUnsupported;
            if (page_tokens > 0 and (o.tp != 1 or o.slide or captured != null)) return error.FlashNextPagesUnsupported;
            const checked = try config.read(gpa, io, dir);
            const mode = checked.mode;
            const served = mode == .modelopt or mode == .exl3 or mode == .tfq3;
            const on_volta = (try ctx.capability()) == 70;
            if (flashnext_geom.isQwen4Moe(S) and !flashnext_geom.qwen4MoeServes(served, mode == .modelopt, on_volta, o.tp, o.slide, captured != null)) {
                std.log.warn("flashnext: the qwen4_moe shape serves ModelOpt NVFP4, EXL3 or TFQ on one GPU (or ModelOpt NVFP4 at --tp 2/4 on sm_70) with our own glue", .{});
                return error.FlashNextQwen4MoeScope;
            }
            if (captured != null and !@import("cuda_widths.zig").NS(S).capturedServes(checked.widths)) {
                std.log.err("flashnext: config.json's num_experts_per_tok is {d}; a captured kernel set routes top-10 only", .{checked.widths.top_k});
                return error.FlashNextWidthsOnCapturedGlue;
            }
            if (o.tp != 1 and mode != .modelopt and mode != .tfq3 and mode != .exl3) return error.FlashNextRanksNeedModelopt;
            if (o.tp != 1 and captured != null) return error.FlashNextRanksOnCapturedGlue;
            // decode graph captures each layer collective; dense split adds its own until qualified later
            if (@import("cuda_round_graph.zig").NS(S).enabled() and try @import("cuda_dense_split.zig").NS(S).appliesDirOn(gpa, io, dir, o.tp, on_volta)) return error.DecodeGraphWithDenseSplit;
            if (o.slide and (mode != .affine or o.tp != 1)) return error.UnsupportedLearningFormat;
            if (o.slide and captured != null) return error.TrainingOnCapturedGlue;
            // pending DeltaNet rows run on one GPU only: TF_FLASHNEXT_KEEP_LATE=1 with tensor parallel is refused
            const Draft = @import("cuda_mtp_draft.zig").NS(S).Draft;
            // Each extra loop slot keeps a log unless TF_FLASHNEXT_LOOP_LATE=0 selects partial keep.
            const late_fits = @import("cuda_loop_graphs.zig").NS(S).lateFits(o.tp, o.loop_adapter != null, o.loop_passes, @import("cuda_loop_graphs.zig").NS(S).lateOn());
            if (Draft.lateWanted() == true and !late_fits) return error.FlashNextKeepLateUnsupported;
            Draft.late_on = (Draft.lateWanted() orelse true) and late_fits;
            // TF_CUDA_CARVEOUT=1: the card or the daemon opens before any load, so a refusal costs no weights
            const carve = @import("cuda_carve.zig").NS(S);
            const carveout = try carve.open(gpa, ctx, o.tp); // null when off; the engine owns it once its plan is set
            errdefer if (carveout) |c| carve.close(gpa, c);
            const driver: *cuda.Driver = @constCast(ctx.d);
            const own = try gpa.create(Cuda);
            errdefer gpa.destroy(own);
            own.* = .{ .gpa = gpa, .context = o.context, .snapshot_policy = .full, .engine = undefined, .glue = undefined, .stream = undefined, .logits = undefined, .device = ctx.device, .io = io };
            // fixed-size lane buffers reused across streams (cuda_lane_parts.zig; TF_FLASHNEXT_LANE_PARTS=0 off)
            own.parts.on = try @import("sys").environment.read(bool, "TF_FLASHNEXT_LANE_PARTS", true);
            own.stream = try cuda.Stream.init(driver, true);
            errdefer own.stream.deinit();
            own.glue = try Glue.load(driver);
            errdefer own.glue.deinit();
            // a captured set replaces our glue, for comparison, when it holds every entry point this engine launches
            if (captured) |kernels| own.set = try F.comparison(gpa, io, driver, ctx, kernels, o.drafts);
            errdefer if (own.set) |*x| x.deinit();
            if (o.tp > 1) {
                var id = try ranks.identityWorld(gpa, io, dir, o.context, chunk, o.tp, on_volta);
                id.mtp = @intFromBool(o.drafts);
                if (o.vision) |v| {
                    try @import("qwen_vision").media.checkLimits(v);
                    id.image_tokens = v.image_tokens;
                    id.max_images = v.max_images;
                }
                own.ranks = try ranks.Session.initWorld(gpa, io, o.master orelse "127.0.0.1", o.master_port, o.tp, o.rank, id, ranks.linkWait());
            }
            errdefer if (own.ranks) |r| {
                r.poison();
                r.deinit();
            };
            own.engine = try prompt.Engine.initRank(gpa, io, driver, &own.stream, dir, o.tp, o.rank, !o.slide);
            errdefer own.engine.deinit();
            own.engine.chunk = chunk;
            if (own.ranks) |r| {
                r.engine = own.engine;
                own.engine.collective = &r.collective;
                try r.afterLoad(io, ctx, own.stream);
            }
            const e = own.engine;
            if (e.chunk != e.busy_chunk) std.log.info("flashnext: prompt passes of {d} rows, {d} while another stream decodes", .{ e.chunk, e.busy_chunk });
            if (o.vision) |limits| {
                if (own.set != null) return error.VisionCapturedSetUnsupported;
                own.vision = try images.Vision.load(gpa, io, driver, own.stream, dir, limits, o.rank, own.glue.f.prep_media, own.glue.f.pool_media, own.glue.f.prep_media_paged, own.glue.f.pool_media_paged);
                own.engine.image_factory = own.vision;
            }
            errdefer if (own.vision) |v| v.deinit();
            // the pass's scratch for a full chunk, once for the engine (every prompt, window, round and head pass)
            _ = try own.engine.reserve(@max(@min(o.context, own.engine.chunk), if (o.slide) @as(usize, @import("cuda_train.zig").NS(S).pack_rows) else 0));
            // --loop-adapter: device overlay, refused beside unsupported modes; each stream owns its caches
            if (o.loop_adapter) |path| own.engine.loop = try @import("cuda_loop.zig").NS(S).attach(own.engine, path, o.loop_passes, .{ .drafts = o.drafts, .tp = o.tp, .slide = o.slide, .paging = page_tokens > 0, .decode_graph = @import("cuda_round_graph.zig").NS(S).enabled(), .pockets = own.engine.pockets.mask() != 0 }, o.loop_cd_omega, o.loop_cd_ref_first);
            if (own.engine.loop != null) own.parts.on = false;
            // external --drafter (DFlash2) or embedded MTP head unless --no-drafts
            if (use_dflash) {
                if (o.drafter_bits != 0) std.log.info("flashnext CUDA DFlash2: loading published BF16 weights (--drafter-bits {d}; quantized drafter weights not wired)", .{o.drafter_bits});
                own.dflash = try dflash2.Drafter.init(gpa, io, driver, own.engine, o.drafter.?);
            } else if (lane_bytes.ownsHead(o.drafts, o.tp, o.rank)) {
                own.head = try mtp.Head.init(gpa, io, driver, &own.stream, dir, e.widths);
                const drafts = try @import("sys").environment.read(usize, "TF_FLASHNEXT_DRAFTS", mtp.default_depth);
                own.depth = @max(1, @min(mtp.max_chain, drafts));
                const greedy = try @import("sys").environment.read(usize, "TF_FLASHNEXT_DRAFTS_GREEDY", mtp.default_depth_greedy);
                own.depth_greedy = @max(1, @min(mtp.max_chain, greedy));
                own.confidence = try @import("sys").environment.read(f64, "TF_FLASHNEXT_CONFIDENCE", mtp.default_confidence);
            }
            errdefer if (own.dflash) |df| df.deinit();
            errdefer if (own.head) |h| h.deinit();
            own.snapshot_policy = snapNS.policyFor(flashnext_geom.isQwen4Moe(S), recompute_on_resume, own.head != null);
            // TF_FLASHNEXT_WINDOW_CHECK=1: the boot self-check measures the copied rows against their one-token steps
            const check = try @import("sys").environment.read(bool, "TF_FLASHNEXT_WINDOW_CHECK", false);
            const runs = check and own.head != null and o.drafts and o.tp == 1;
            mtp.sizeWindow(runs); // every window buffer from here on, the check's first: the shipped rows unless it runs
            var proved: ?usize = null;
            if (runs) {
                const tri = own.tri();
                proved = @import("cuda_mtp_check.zig").NS(S).probeServed(@TypeOf(tri), gpa, driver, &own.stream, tri, own.engine, own.head.?) catch |err| blk: {
                    std.log.warn("flashnext: the window self-check did not run ({s}); copy windows stay at {d} rows", .{ @errorName(err), mtp.base_rows });
                    break :blk null;
                };
            }
            mtp.serveWindow(check, proved);
            if (mtp.window() > mtp.base_rows) std.log.info("flashnext: serving {d}-row copy windows after the self-check", .{mtp.window()});
            @import("cuda_prompt_wt.zig").NS(S).dropPageCache(gpa, io, dir, e.ngram.files.items);
            const window = @min(o.context + mtp.bufferRows(), prompt.max_tokens);
            // and an attention block's block scores at the window (64 MiB at 262,144 tokens)
            _ = try own.engine.reserveScores(window, @min(o.context, own.engine.chunk));
            // a shared round's or a shared verify's scores: up to a drafting round's rows (facts' batch_rows)
            own.logits = try cuda.DeviceBuffer.alloc(driver, @max(round_streams, mtp.round_rows) * prompt.vocabulary * 2);
            errdefer own.logits.free();
            // lane allocator prices, timed on scratch streams: windows, shared passes and chained draft step
            const lane_costs = @import("cuda_lane_costs.zig").NS(S);
            if (own.head != null and own.ranks == null and lane_costs.pricesOn()) {
                if (lane_costs.measureCuda(@TypeOf(own.tri()), gpa, io, ctx, driver, &own.stream, own.tri(), own.engine, own.head.?, own.logits.ptr, mode, o.one_stream)) |prices| {
                    own.prices = prices;
                    std.log.info("flashnext: lane prices: a window {d:.2} .. {d:.2} ms at 1 .. {d} rows, a shared pass {d:.2} ms at {d} rows, a chained draft {d:.2} ms", .{ prices.window[0].ms, prices.window[prices.windows - 1].ms, prices.windows, prices.shared[prices.shareds - 1].ms, prices.shareds, prices.step_ms });
                } else |err| std.log.warn("flashnext: lane prices not measured ({s}); rounds keep the unpriced max width", .{@errorName(err)});
            }
            own.lanes = .empty;
            own.next = 0;
            if (o.slide) own.lay = try @import("cuda_slide.zig").NS(S).layoutOf(gpa, io, dir);
            const own_seq_bytes = try prompt.seqBytesPaged(window, try @import("cuda_pages.zig").NS(S).pageTest(), own.engine.heads);
            var stream_bytes = own_seq_bytes + @import("cuda_loop.zig").NS(S).streamBytes(own.engine.loop, window, own.engine.heads);
            if (own.dflash != null) {
                stream_bytes += mtp.Draft.verifyOnlyBytes(own.engine.heads) + dflash2.laneBytes(own.engine.chunk);
            } else if (own.head) |h| {
                stream_bytes += lane_bytes.draftStreamBytes(o.drafts, o.tp, h.ids.len, window, own.engine.chunk, own.engine.heads);
                stream_bytes += @import("cuda_loop_draft.zig").NS(S).Extra.bytes(own.engine.loop, mtp.Draft.Layout.of(own.engine.heads), mtp.Draft.late());
            } else stream_bytes += lane_bytes.draftStreamBytes(o.drafts, o.tp, null, window, own.engine.chunk, own.engine.heads);
            if (o.vision) |v| stream_bytes += images.maxRows(v) * @import("cuda_prompt_wt.zig").NS(S).dims * 2 + 16 * o.context;
            if (page_tokens > 0) {
                // the lane's head runs at the engine's chunk: its cache on the stream's pages, its buffers in the run
                own.kv.head = if (own.head) |h| .{ .draft_n = h.ids.len, .rows = own.engine.chunk } else null;
                const head_bytes = if (own.head) |h| mtp.Draft.bytes(window, h.ids.len, own.engine.chunk, own.engine.heads) else 0;
                const kvl = @import("cuda_kv_lanes.zig").NS(S);
                const extra = stream_bytes - own_seq_bytes - head_bytes;
                const l = if (state_pages) try kvl.layoutPieces(o.context, page_tokens, own.kv.head, extra) else kvl.layout(o.context, page_tokens, own.kv.head, extra);
                // TF_KV_SHARE: each lane's states its own, none in the pool
                own.kv.layout = if (share) kvl.ownStates(l) else l;
                own.kv.share = share;
            }
            if (own.ranks) |r| try load_cache.finishAfter(.{ r, std.math.maxInt(u64) }, ranks.Session.room) else load_cache.finish();
            // weights are in: warm n-gram table into page cache so the first prompt finds rows in RAM
            own.engine.ngram.warm();
            if (own.dflash) |df| {
                if (o.context >= 256) try df.warm(@TypeOf(own.tri()), own.tri(), own.engine, own.stream);
            }
            // carveout planes: excluded from first window unless another cache holds them (slide, page tests)
            var carved_bytes: u64 = 0;
            if (carveout) |c| {
                const plan = carve.Plan.of(c, window, own.engine.heads);
                const others = o.slide or try @import("cuda_pages.zig").NS(S).pageTest() > 0 or (page_tokens > 0 and (share or @import("cuda_kv_lanes.zig").NS(S).pagedOnly()));
                if (!others) carved_bytes = carve.kept(plan.n, window, own.engine.heads);
                plan.log(window, carved_bytes);
                own.engine.carve = plan; // last: nothing after it fails, so the errdefer never closes the engine's
            }
            var facts = own.facts();
            if (own.dflash != null) {
                facts.draft_kv = .{ .bytes = dflash2.ringBytes(), .dtype = .bf16 };
            } else if (own.head != null) {
                facts.draft_kv = .{ .bytes = 2 * @import("cuda_seq_bytes.zig").NS(S).kvBytes(window, .full), .dtype = .bf16, .scope = .stream_limit };
            }
            return .{
                .layout = own.kv.layout,
                .engine_paged = share,
                .kv_share = decision,
                .vision = own.vision,
                .backend = own.backend(),
                .facts = facts,
                .rows = if (own.dflash != null) @intCast(@min(mtp.window(), own.engine.chunk)) else if (own.head != null) @intCast(mtp.window()) else 2,
                .prompt_rows = @intCast(own.engine.chunk),
                .stream_bytes = if (share) own.kv.layout.?.fixed_bytes else stream_bytes, // shared: its own lane's
                .carved_bytes = carved_bytes,
                .ctx = own,
                .deinit = F.release,
                .learns = if (o.slide) own else null,
                .learn_bytes = if (o.slide) @import("cuda_train.zig").NS(S).memory() else 0,
                .target = own,
                .own_glue = own.set == null,
                .follow = if (o.rank != 0) F.follow else null,
                .draft_kind = if (own.dflash != null) "DFlash2" else null,
            };
        }

        /// A captured set must provide every launch before it can replace the owned glue.
        pub fn comparison(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, ctx: *const cuda.Context, dir: []const u8, drafts: bool, entries: []const []const u8, head_entries: []const []const u8) !?cuda.aot.Set {
            var set = try cuda.aot.Set.load(gpa, io, driver, ctx.device, dir);
            const holds = for (entries) |name| {
                if (!set.has(name)) break false;
            } else for (head_entries) |name| {
                if (drafts and !set.has(name)) break false;
            } else true;
            if (holds) return set;
            set.deinit();
            std.log.info("flashnext: the captured set at {s} lacks Flash Next's kernels; its own glue runs", .{dir});
            return null;
        }

        pub fn EnvRefusalCases(comptime F: type) type {
            return struct {
                test "a bad TF_FLASHNEXT_CHUNK, _CHUNK_SOLO or TF_FLASHNEXT_LOAD_THREADS is refused at load before the loader takes a stream, a module or a buffer" {
                    const env = @import("sys").env;
                    // every driver entry point undefined: the refusal must come before the first call
                    var driver: cuda.Driver = undefined;
                    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
                    // a chunk the table refuses is named at startup, so it never reaches the reader's own BadChunk
                    for ([_]struct { [*:0]const u8, [*:0]const u8, anyerror }{ .{ "TF_FLASHNEXT_CHUNK", "0", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK", "16385", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK", "4k", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK_SOLO", "1024", error.BadChunk }, .{ "TF_FLASHNEXT_LOAD_THREADS", "0", error.BadLoadThreads }, .{ "TF_FLASHNEXT_LOAD_THREADS", "33", error.BadLoadThreads }, .{ "TF_FLASHNEXT_LOAD_THREADS", "8x", error.BadLoadThreads } }) |bad| {
                        _ = env.setenv(bad[0], bad[1], 1);
                        defer _ = env.unsetenv(bad[0]);
                        try std.testing.expectError(bad[2], F.open(std.testing.allocator, std.testing.io, &ctx, "no-such-checkpoint", null, .{ .context = 4096, .drafts = true }));
                    }
                }
            };
        }
    };
}
