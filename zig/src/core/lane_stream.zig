//! A request's stream on the lane host: its kept prefix looked up, its drafter made, the stream set up.
const std = @import("std");
const lanes = @import("lanes");
const host = @import("lane_host.zig");
const recalls = @import("lane_host_recall.zig");
const pc = @import("prompt_cache.zig");
const LaneHost = host.LaneHost;
const Job = LaneHost.Job;

fn soloStream(ctx: *const anyopaque) bool {
    const h: *const LaneHost = @ptrCast(@alignCast(ctx));
    return h.core.alone and h.admitted.items.len <= 1;
}

/// Release any transient MongrelKV hydration snapshot owned by `job` before folded-memory cleanup runs.
pub fn dropMongrelKvSnap(h: *LaneHost, job: *Job) void {
    const snap = job.mongrel_kv_snap orelse return;
    job.mongrel_kv_snap = null;
    if (job.memory_snap == snap) job.memory_snap = null;
    if (h.mem_ops.mongrel_kv) |mk_ctrl| mk_ctrl.dropSnap(mk_ctrl.ctx, snap);
}

/// Free a job's proposer and optional hint after stream teardown, including a retry's abandoned stream.
pub fn freeProposer(h: *LaneHost, job: *Job) void {
    dropMongrelKvSnap(h, job);
    if (job.patterns) |patterns| h.gpa.destroy(patterns);
    job.patterns = null;
    if (job.started) {
        @import("lane_hint.zig").close(h.gpa, job.stream.draft_hint);
        job.stream.draft_hint = null;
    }
    if (job.custom) |c| h.proposers.?.free(h.proposers.?.ctx, c) else job.proposer.deinit();
    job.custom = null;
}

/// An admitted job's stream (its kept prefix looked up, its drafter): false when it failed (the job is finished).
pub fn open(h: *LaneHost, job: *Job) bool {
    const r = job.request;
    // A family may skip image warm passes before any cache lookup or backend call.
    if (!h.core.backend.warm_images and h.info_.warm_turns and r.background and r.max_tokens == 0 and r.images.len > 0) return !h.cancel(job);
    if (r.scope != 0) { // #2349: the scope's own store or nothing, held before any lookup, keep or warm pass
        if (job.scoped) |x| { // readmitted after a requeue: it holds its reference already, but the scope may be gone
            if (x.dropped) return !h.dropHandover(job, "handover_not_loaded: this handover was dropped while the request waited");
        } else {
            const x = h.scoped.find(r.scope) orelse return !h.dropHandover(job, "handover_not_loaded: no state of this handover is loaded here");
            @import("handover_stores.zig").Stores.acquire(x); // once per job; finish releases it
            job.scoped = x;
        }
        if (job.scoped.?.gone()) return !h.dropHandover(job, "handover_not_loaded: this handover's state failed to restore or is gone; nothing prefills in its place");
    }
    var reuse: lanes.stream.Reuse = .{};
    var effective_prompt: []const u32 = r.prompt;
    var effective_max_new: u32 = r.max_tokens;
    var memory_active = false;
    var mk_active = false;
    // MongrelKV two-phase hydration (salted pure-attention MKKV supports Issue 4 reuse & partial-overlap slices).
    if (r.mongrel_kv) |staged| {
        const mk_ctrl = h.mem_ops.mongrel_kv orelse return !h.drop(job, "mongrel_kv: backend does not support MongrelKV state hydration");
        if (!mk_ctrl.arch.supports(staged.format)) return !h.drop(job, "mongrel_kv: unsupported architecture for loaded engine");

        const mk_span = std.math.add(usize, staged.pos_offset, staged.n_tokens) catch {
            return !h.drop(job, "mongrel_kv: hydrated prefix plus prompt exceeds context window");
        };
        const ctx_win: usize = if (h.info_.context_window > 0) h.info_.context_window else std.math.maxInt(usize);

        const allow_isolated_reuse = !r.mongrel_kv_disable_cache_write and
            r.salted and
            h.cache != null and
            staged.format == .mkkv and
            !staged.is_sparse_global_only and
            r.scope == 0 and
            r.images.len == 0 and
            !r.promptOnly() and
            r.prompt_logprobs == null and
            r.cacheKey().len > 0;

        var used_isolated_hit = false;
        var isolated_reuse: lanes.stream.Reuse = .{};
        var handle: @import("memory_api.zig").SnapHandle = undefined;
        var owns_mk_snap = false;

        if (allow_isolated_reuse) {
            const key_len = std.math.add(usize, mk_span, r.prompt.len) catch {
                return !h.drop(job, "mongrel_kv: hydrated prefix plus prompt exceeds context window");
            };
            if (r.cache_key.len >= mk_span) {
                // Full salted prefix+prompt cache key supplied (supports overlapping prefixes and partial slices).
                job.key = h.gpa.dupe(u32, r.cache_key) catch return !h.drop(job, "out of memory");
            } else {
                // Synthesize an isolated tenant+page salted key covering `[0, mk_span)` + `r.prompt`.
                const kbuf = h.gpa.alloc(u32, key_len) catch return !h.drop(job, "out of memory");
                var seed_bytes: [8 + 74 + 8]u8 = undefined;
                std.mem.writeInt(u64, seed_bytes[0..8], r.cache_salt, .little);
                @memcpy(seed_bytes[8..82], &staged.cache_salt);
                std.mem.writeInt(u32, seed_bytes[82..86], staged.pos_offset, .little);
                std.mem.writeInt(u32, seed_bytes[86..90], staged.captured_token_origin, .little);
                const base_hash = std.hash.Wyhash.hash(r.cacheKey()[0], &seed_bytes);
                for (0..mk_span) |ki| {
                    var idx_bytes: [8]u8 = undefined;
                    std.mem.writeInt(u64, &idx_bytes, @intCast(ki), .little);
                    const w = std.hash.Wyhash.hash(base_hash, &idx_bytes);
                    kbuf[ki] = 0x8000_0000 | @as(u32, @truncate(w & 0x7fff_ffff));
                }
                @memcpy(kbuf[mk_span..], r.prompt);
                job.key = kbuf;
            }

            isolated_reuse = kept(h, job);
            if (job.entry != null and isolated_reuse.saved != null and isolated_reuse.at > 0) {
                const allow_partial = staged.format == .mkkv and !staged.payload.mkkv.has_local_swa_layers;
                const plan = @import("mongrelkv").planMkkvOverlap(
                    staged.pos_offset,
                    staged.n_tokens,
                    staged.captured_token_origin,
                    isolated_reuse.at,
                    1,
                    allow_partial,
                    null,
                ) catch |err| {
                    if (job.entry) |e| {
                        h.cache.?.resumedWithReason(e, job.cacheKey(), err);
                        job.entry = null;
                    }
                    h.gpa.free(job.marks);
                    job.marks = &.{};
                    return !h.drop(job, "mongrel_kv: invalid overlap gap between cached prefix and MKKV pos_offset");
                };
                switch (plan.kind) {
                    .already_covered, .tail_prefill_only => {
                        if (isolated_reuse.at < key_len) {
                            handle = .{ .saved = isolated_reuse.saved.?, .at = isolated_reuse.at };
                            used_isolated_hit = true;
                        } else {
                            // Full-prompt hit needs >= 1 trailing token for decode logits; fall back to full stage.
                            if (job.entry) |e| {
                                h.cache.?.resumedWithReason(e, job.cacheKey(), error.KeptStateMismatch);
                                job.entry = null;
                            }
                            h.gpa.free(job.marks);
                            job.marks = &.{};
                            isolated_reuse = .{};
                        }
                    },
                    .partial_slice => {
                        if (mk_ctrl.stageAndBuildSlice) |slice_fn| {
                            handle = slice_fn(mk_ctrl.ctx, staged, isolated_reuse.saved.?, plan) catch |err| {
                                if (job.entry) |e| {
                                    h.cache.?.resumedWithReason(e, job.cacheKey(), err);
                                    job.entry = null;
                                }
                                h.gpa.free(job.marks);
                                job.marks = &.{};
                                return !h.drop(job, @errorName(err));
                            };
                            owns_mk_snap = true;
                            used_isolated_hit = true;
                        } else {
                            if (job.entry) |e| {
                                h.cache.?.resumedWithReason(e, job.cacheKey(), error.UnsupportedArchitecture);
                                job.entry = null;
                            }
                            h.gpa.free(job.marks);
                            job.marks = &.{};
                            isolated_reuse = .{};
                        }
                    },
                    .full_load => {
                        if (staged.pos_offset > 0) if (mk_ctrl.stageAndBuildSlice) |slice_fn| {
                            handle = slice_fn(mk_ctrl.ctx, staged, isolated_reuse.saved.?, plan) catch |err| {
                                if (job.entry) |e| {
                                    h.cache.?.resumedWithReason(e, job.cacheKey(), err);
                                    job.entry = null;
                                }
                                h.gpa.free(job.marks);
                                job.marks = &.{};
                                return !h.drop(job, @errorName(err));
                            };
                            owns_mk_snap = true;
                            used_isolated_hit = true;
                        };
                        if (!used_isolated_hit) {
                            if (job.entry) |e| {
                                h.cache.?.resumedWithReason(e, job.cacheKey(), error.KeptStateMismatch);
                                job.entry = null;
                            }
                            h.gpa.free(job.marks);
                            job.marks = &.{};
                            isolated_reuse = .{};
                        }
                    },
                }
            }
        }

        if (!used_isolated_hit) {
            handle = mk_ctrl.stageAndBuild(mk_ctrl.ctx, staged) catch |err| {
                if (job.entry) |e| {
                    h.cache.?.resumedWithReason(e, job.cacheKey(), err);
                    job.entry = null;
                }
                h.gpa.free(job.marks);
                job.marks = &.{};
                return !h.drop(job, @errorName(err));
            };
            owns_mk_snap = true;
        }

        const prefix_pad = if (used_isolated_hit and !owns_mk_snap) mk_span else @max(@as(usize, handle.at), mk_span);
        const total_len = std.math.add(usize, prefix_pad, r.prompt.len) catch {
            if (owns_mk_snap) mk_ctrl.dropSnap(mk_ctrl.ctx, handle.saved);
            return !h.drop(job, "mongrel_kv: hydrated prefix plus prompt exceeds context window");
        };
        const buf_len = total_len;
        if (total_len >= ctx_win) {
            if (owns_mk_snap) mk_ctrl.dropSnap(mk_ctrl.ctx, handle.saved);
            return !h.drop(job, "mongrel_kv: hydrated prefix plus prompt exceeds context window");
        }
        if (!@import("lane_host_ledger.zig").grow(h, job, total_len)) {
            if (owns_mk_snap) mk_ctrl.dropSnap(mk_ctrl.ctx, handle.saved);
            return !h.drop(job, @import("lane_host_ledger.zig").memory_unfit);
        }
        const buf = h.gpa.alloc(u32, buf_len) catch {
            if (owns_mk_snap) mk_ctrl.dropSnap(mk_ctrl.ctx, handle.saved);
            return !h.drop(job, "out of memory");
        };
        const pad_n = buf_len - r.prompt.len;
        @memset(buf[0..pad_n], 0);
        @memcpy(buf[pad_n..], r.prompt);
        job.memory_prompt = buf;
        if (owns_mk_snap) {
            job.mongrel_kv_snap = handle.saved;
            job.memory_snap = handle.saved;
        }
        effective_prompt = buf;
        if (ctx_win < std.math.maxInt(usize)) {
            const room: u32 = @intCast(ctx_win - total_len);
            effective_max_new = @min(effective_max_new, room);
        }
        if (allow_isolated_reuse) {
            reuse = .{
                .saved = handle.saved,
                .at = handle.at,
                .marks = isolated_reuse.marks,
                .hook = if (isolated_reuse.marks.len > 0) isolated_reuse.hook else null,
                .spliced = true,
                .generation = isolated_reuse.generation,
            };
        } else {
            // Sparse-SWA / unsalted / hybrid states skip shared prefix cache marks and refuse fallback.
            reuse = .{ .saved = handle.saved, .at = handle.at, .marks = &.{}, .hook = null, .spliced = true };
        }
        memory_active = true;
        mk_active = true;
    }
    // One version per request: memory ops run on this thread, so none lands between this read and the route.
    if (!mk_active) if (h.folded_memory) |fm| if (h.info_.folded_memory) if (fm.version) |v| {
        job.memory_version = v(fm.ctx);
    };
    // Latest user turn's memory gate for engine learning (Info.folded_memory, --slide); never scoped.
    if (!mk_active) if (h.folded_memory) |fm| if (h.info_.folded_memory and !job.memory_refused and r.scope == 0 and fm.hasUnits(fm.ctx) and !r.untaught and r.memory_query.len > 0 and r.images.len == 0 and !r.promptOnly() and r.prompt_logprobs == null) {
        if (fm.routeAndCompose(fm.ctx, r.memory_query)) |maybe_snap| {
            if (maybe_snap) |handle| {
                const strip: usize = if (r.memory_strip < r.prompt.len) r.memory_strip else 0;
                const tail = r.prompt[strip..];
                const total_len = @as(usize, handle.at) + tail.len;
                const ctx_win: usize = if (h.info_.context_window > 0) h.info_.context_window else std.math.maxInt(usize);
                if (total_len + 1 < ctx_win) {
                    // the prefix is priced as any prompt is: a job its promise cannot cover is refused by name
                    if (!@import("lane_host_ledger.zig").grow(h, job, total_len)) {
                        fm.dropSnap(fm.ctx, handle.saved);
                        return !h.drop(job, @import("lane_host_ledger.zig").memory_unfit);
                    }
                    if (h.gpa.alloc(u32, total_len)) |buf| {
                        @memset(buf[0..handle.at], 0);
                        @memcpy(buf[handle.at..], tail);
                        job.memory_prompt = buf;
                        job.memory_snap = handle.saved;
                        effective_prompt = buf;
                        if (ctx_win < std.math.maxInt(usize)) {
                            const room: u32 = @intCast(ctx_win - total_len);
                            effective_max_new = @min(effective_max_new, room);
                        }
                        reuse = .{ .saved = handle.saved, .at = handle.at, .marks = &.{}, .hook = null };
                        memory_active = true;
                    } else |_| {
                        fm.dropSnap(fm.ctx, handle.saved);
                    }
                } else {
                    fm.dropSnap(fm.ctx, handle.saved);
                }
            }
        } else |err| {
            std.log.warn("folded memory: route/compose failed ({s}); serving unmodified prompt", .{@errorName(err)});
        }
    };
    // the entry stays alive until the backend restores it: nothing keeps between here and this stream's own pass
    if (!memory_active) if (h.frame_key) |frame| if (job.promptStore() != null and r.images.len > 0 and r.cacheKey().len > 0) {
        const f = frame(r.images);
        job.frame = f;
        if (f != 0) {
            job.key = h.gpa.dupe(u32, r.cacheKey()) catch return !h.drop(job, "out of memory");
            job.key[0] = 0x8000_0000 | @as(u32, @truncate(std.hash.Wyhash.hash(f, std.mem.asBytes(&job.key[0])) & 0x7fff_ffff));
        }
    };
    const ext_splice = r.external_splice.splice_name.len > 0;
    const ext_capture = !ext_splice and r.external_splice.capture_name.len > 0 and r.external_splice.capture_cnt > 0;
    const ext_active = ext_splice or ext_capture;
    if (ext_active and r.handoff != null) return !h.drop(job, "PrecogHandoffConflict");
    if (!memory_active and !ext_active and job.promptStore() != null and !r.promptOnly() and r.prompt_logprobs == null and !r.untaught and (h.handoff.keep_remote or !@import("lane_remote.zig").wins(h, job))) reuse = kept(h, job);
    if (ext_active) {
        reuse = .{ .spliced = ext_splice };
    }
    if (!memory_active and !ext_active) @import("lane_remote.zig").use(h, job, &reuse);
    const handoff = !memory_active and !ext_active and @import("lane_export.zig").exporting(h, job, &reuse);
    var ext_cap_cut = false;
    if (ext_capture) {
        const cap_end: u64 = @as(u64, r.external_splice.capture_begin) + r.external_splice.capture_cnt;
        if (cap_end == 0 or cap_end >= effective_prompt.len) return !h.drop(job, "PrecogCaptureRange");
        job.cut = .{@intCast(cap_end)};
        ext_cap_cut = true;
    }
    if (h.proposers) |ps| {
        job.custom = ps.make(ps.ctx, h.gpa, r.prompt, r.eos) catch {
            dropMongrelKvSnap(h, job);
            return !h.drop(job, "the drafter could not start");
        };
    } else {
        job.proposer = lanes.SuffixLookup.init(h.gpa, .{ .min_match = h.min_match, .indexed_suffix = h.core.cfg.indexed_suffix and r.drafts and !h.core.cfg.edit_copy_draft, .vote_below = if (h.core.cfg.suffix_vote) h.core.cfg.enter_match else 0, .prior_reply = if (r.drafts) r.draft_token_ids else &.{}, .codec = r.copy_codec, .prompt_len = effective_prompt.len }) catch {
            dropMongrelKvSnap(h, job);
            return !h.drop(job, "the drafter could not start");
        };
        if (h.core.cfg.edit_copy_draft and r.drafts) {
            const cap: u16 = @intCast(@min(@max(h.core.cfg.max_copy, 1), 64));
            @import("lane_edit_copy.zig").attach(h.gpa, &job.proposer, cap, h.core.cfg.family_mtp or h.core.cfg.most_drafts > 0) catch {
                dropMongrelKvSnap(h, job);
                job.proposer.deinit();
                return !h.drop(job, "the edit-copy drafter could not start");
            };
        }
    }
    var proposer = job.custom orelse job.proposer.proposer();
    if (r.drafts) if (r.draft_patterns) |patterns| {
        job.patterns = h.gpa.create(lanes.proposer.Pair) catch {
            freeProposer(h, job);
            return !h.drop(job, "the pattern proposer could not start");
        };
        job.patterns.?.* = .init(proposer, patterns);
        proposer = job.patterns.?.proposer();
    };
    if (r.drafts and lanes.tail_pattern.attachable(h.core.cfg, proposer, r.sampling, r.structure != null or r.call != null)) {
        job.tail_patterns = .initSolo(proposer, .{ .ctx = h, .check = soloStream });
        job.tail_patterns.tail.widen(h.core.cfg.pattern_rows);
        proposer = job.tail_patterns.proposer();
    }
    const recall = if (memory_active) null else recalls.reader(h, job);
    // Ours until Stream.init succeeds: the stream only borrows it, and a stream that never starts never frees it.
    const reply_grammar = if (r.structure) |st| h.constraint(st) catch |e| {
        freeProposer(h, job);
        recalls.release(job);
        return !h.drop(job, if (e == error.OutOfMemory) "out of memory" else "the reply's grammar could not start (xgrammar)");
    } else null;
    const reply_hint = @import("lane_hint.zig").open(h.gpa, r) catch {
        freeProposer(h, job);
        recalls.release(job);
        if (reply_grammar) |g| g.deinit(h.gpa);
        return !h.drop(job, "out of memory");
    };
    job.stream = lanes.Stream.init(h.gpa, .{
        .id = "request",
        .prompt = effective_prompt,
        .embedding = r.embedding,
        .readout = r.readout,
        .max_new = if (handoff) @min(effective_max_new, 1) else effective_max_new,
        .eos = r.eos,
        .sampling = r.sampling,
        .penalties = r.penalties,
        .drafts = r.drafts,
        .proposer = proposer,
        .recall = recall,
        .stop_check = if (r.stop) |s| .{ .ptr = s.ctx, .check = s.check } else null,
        .cancel_check = .{ .ptr = job, .check = LaneHost.cancelled },
        .yield_check = if (r.background and r.max_tokens == 0) .{ .ptr = job, .check = LaneHost.yieldsTo } else null,
        .think_budget = r.think_budget,
        .think_close = r.think_close,
        .think_end = if (r.think_end) |t| t else -1,
        .think_prefix = r.think_prefix,
        .answer_max = r.answer_max,
        .logprobs = r.logprobs,
        .prompt_logprobs = r.prompt_logprobs,
        .loop_guard = r.loop_guard,
        .loop_stop = r.loop_stop,
        .chunks = if (memory_active) &.{} else if (handoff or ext_cap_cut) &job.cut else r.chunks,
        .message_starts = if (memory_active) &.{} else r.message_starts,
        .history_len = if (memory_active) 0 else r.history_len,
        .shared_prefixes = if (memory_active) &.{} else r.shared_prefixes,
        .reuse = reuse,
        .grammar = reply_grammar,
        .draft_hint = reply_hint,
        .decode_spans = if (memory_active) &.{} else h.spans(r),
        .decide = r.decide,
        .untaught = r.untaught,
        .images = r.images,
        .audios = r.audios,
        .key = if (memory_active) &.{} else r.cache_key,
        .cache_salt = r.cacheSalt(),
        .memory_active = memory_active,
        .external_splice = r.external_splice,
    }) catch {
        freeProposer(h, job);
        recalls.release(job);
        if (reply_grammar) |g| g.deinit(h.gpa);
        @import("lane_hint.zig").close(h.gpa, reply_hint);
        return !h.drop(job, "out of memory");
    };
    job.stream.scope = r.scope;
    const wiring = @import("agent_loop/runtime_wiring.zig");
    const engine_meta: lanes.stream.CheckpointMeta = .{
        .weight_revision_hash = wiring.modelRevisionHash(h.info_),
        .kv_layout_tag = wiring.engineKvLayoutTag(h.info_),
        .reasoning_boundary_tag = @intFromBool(h.info_.reasoning),
        .recurrent_only = false,
        .stamped = true,
    };
    var stream_meta = engine_meta;
    stream_meta.tenant_salt_hash = wiring.tenantSaltHash(r.cacheSalt());
    job.stream.checkpoint_meta = stream_meta;
    if (!h.core.preempt.active_meta.stamped) h.core.preempt.active_meta = engine_meta;
    if (h.core.preempt.resume_validator == null) h.core.preempt.resume_validator = wiring.PartialResumeAdapter.validator();
    job.started = true;
    @import("lane_host_mem_governor.zig").opened(h, job);
    @import("lane_host_load.zig").began(h, job); // the fill shows here
    job.began = std.Io.Clock.awake.now(h.io).toNanoseconds();
    return true;
}

/// The job's kept state looked up: its entry borrowed, its marks and promise planned from what it resumes.
fn kept(h: *LaneHost, job: *Job) lanes.stream.Reuse {
    const store = job.promptStore().?;
    if (store.confidential_keep and job.request.keep_s == 0) return .{}; // opt-in only: it asked no keep
    if (h.elastic) |pool| {
        if (job.request.scope == 0 and !job.request.salted and job.request.images.len == 0) pool.prepare(h, job.cacheKey().len);
    }
    job.kept0 = store.counts.kept; // before the lookup: a failed one reports no keep it did not make
    const lookup_log = @import("prompt_cache_lookup_log.zig");
    const l = (if (job.request.scope != 0) scopedLookup(h, job, store) else @import("lane_cache_queue.zig").lookup(h, job)) catch |e| {
        lookup_log.failed(store, e); // named and counted; the request runs cold and the next one looks up again
        return .{};
    };
    lookup_log.succeeded(store);
    var reuse_saved: ?pc.Saved = if (l.entry) |e| e.saved else null;
    if (l.entry) |e| if (store.ram_compress) |rc| {
        reuse_saved = rc.materialize(e.saved) catch |err| {
            store.resumedWithReason(e, job.cacheKey(), err);
            h.gpa.free(l.marks);
            return .{};
        };
        job.materialized_saved = reuse_saved;
    };
    job.entry = l.entry;
    job.why = l.why;
    job.marks = l.marks;
    return .{ .saved = reuse_saved, .at = if (l.entry) |e| e.at else 0, .marks = l.marks, .hook = .{ .ptr = job, .at = Job.kept, .interrupted = Job.interrupted }, .remote = if (l.entry) |e| e.remote else false, .spliced = if (l.entry) |e| e.spliced else false, .generation = job.request_gen };
}

/// #2349: a scoped job's lookup in its scope's own store, keyed as the shared lookup is; never the shared store.
fn scopedLookup(h: *LaneHost, job: *Job, store: *pc.Store) !pc.Lookup {
    const r = job.request;
    const previous_messages = store.message_starts;
    store.message_starts = r.message_starts;
    defer store.message_starts = previous_messages;
    const previous_reasoning_at = store.reasoning_open_at;
    store.reasoning_open_at = r.reasoning_open_at;
    defer store.reasoning_open_at = previous_reasoning_at;
    const previous_reasoning_tok = store.reasoning_open_token;
    store.reasoning_open_token = r.reasoning_open_token;
    defer store.reasoning_open_token = previous_reasoning_tok;
    return store.lookupUserFrame(h.gpa, job.cacheKey(), r.bornLen(), r.history_len, r.rewind_len, r.user_end, r.shared_prefixes, r.chunks, h.spans(r), r.images, job.frame);
}

/// A lent state gone at the job's first call: looked up again as at admission, with its fill and load hint.
pub fn lookAgain(h: *LaneHost, job: *Job) void {
    if (job.request.external_splice.active() or job.request.mongrel_kv != null) return;
    job.dropMaterialized();
    h.gpa.free(job.marks);
    job.marks = &.{};
    job.cache_promise = .{};
    job.stream.reuse = kept(h, job);
    job.stream.fill_at.store(job.stream.reuse.at, .monotonic);
    h.lock();
    defer h.unlock();
    job.load.hint = job.stream.reuse.at;
    job.load.sure = job.load.hint == 0;
}
