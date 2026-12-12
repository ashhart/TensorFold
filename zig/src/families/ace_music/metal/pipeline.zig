//! End-to-end ACE-Music-V1-Flash Metal pipeline: Looped Qwen3.5 LM + DSpark + Flow-DiT + EAR-VAE2 audio decoder.
const std = @import("std");
const tokenizer = @import("tokenizer");
const sys = @import("sys");
const Gpu = @import("gpu.zig").Gpu;
const lm_mod = @import("lm.zig");
const dspark_mod = @import("dspark.zig");
const dit_mod = @import("dit.zig");
const dec_mod = @import("decoder.zig");
const rel = @import("../release.zig");
const prompt = @import("../prompt.zig");
const samp = @import("../sampling.zig");
const flow = @import("../flow.zig");
const req_mod = @import("../request.zig");

pub const OpenOptions = struct {
    loop_depth: usize = 2,
    load_drafter: bool = true,
};

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    meta: rel.Release,
    lm_tok: tokenizer.Tokenizer,
    dit_tok: tokenizer.Tokenizer,
    vocab: prompt.Vocab,
    g: *Gpu,
    lm: *lm_mod.LoopLM,
    drafter: ?*dspark_mod.DSpark,
    dit: *dit_mod.DiT,
    decoder: *dec_mod.AudioDecoder,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, opts: OpenOptions) !*Engine {
        const self = try gpa.create(Engine);
        errdefer gpa.destroy(self);

        var meta = try rel.open(gpa, io, dir);
        errdefer meta.deinit();
        var lm_tok = try tokenizer.loadTokenizer(io, gpa, meta.lm_tokenizer);
        errdefer lm_tok.deinit();

        var dit_tok = try tokenizer.loadTokenizer(io, gpa, meta.dit_tokenizer);
        errdefer dit_tok.deinit();

        const vocab = try prompt.validateVocab(&lm_tok);
        const g = try Gpu.open(gpa);
        errdefer g.close();

        const depth = if (opts.loop_depth >= 1 and opts.loop_depth <= lm_mod.max_depth) opts.loop_depth else meta.loop.default_depth;
        const lm = try lm_mod.LoopLM.load(gpa, io, g, dir, &meta, vocab, depth);
        errdefer lm.deinit();

        const drafter: ?*dspark_mod.DSpark = if (opts.load_drafter and meta.drafter != null)
            try dspark_mod.DSpark.load(gpa, io, g, dir, &meta)
        else
            null;
        errdefer if (drafter) |d| d.deinit();

        const dit = try dit_mod.DiT.load(gpa, io, g, dir, &meta);
        errdefer dit.deinit();

        const decoder = try dec_mod.AudioDecoder.load(gpa, io, g, dir, &meta);
        errdefer decoder.deinit();

        self.* = .{
            .gpa = gpa,
            .io = io,
            .meta = meta,
            .lm_tok = lm_tok,
            .dit_tok = dit_tok,
            .vocab = vocab,
            .g = g,
            .lm = lm,
            .drafter = drafter,
            .dit = dit,
            .decoder = decoder,
        };
        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.decoder.deinit();
        self.dit.deinit();
        if (self.drafter) |d| d.deinit();
        self.lm.deinit();
        self.g.close();
        self.dit_tok.deinit();
        self.lm_tok.deinit();
        self.meta.deinit();
        self.gpa.destroy(self);
    }

    pub fn memoryBytes(self: *const Engine) usize {
        return self.g.held;
    }

    /// Generates a complete stereo 48 kHz song from `req`; supports cancellation via `cancel`.
    pub fn generate(
        self: *Engine,
        a: std.mem.Allocator,
        req: req_mod.Request,
        cancel: ?*const std.atomic.Value(bool),
    ) !req_mod.SongResult {
        var res: req_mod.SongResult = .{};
        errdefer res.deinit(a);

        try self.lm.setDepth(req.loop_depth, self.meta.drafter);
        const allow_draft = req.use_drafter and self.drafter != null;

        const t_lm0 = nowSeconds();
        const user_prompt = try prompt.prepareUserPrompt(a, req.caption, req.lyrics);
        defer a.free(user_prompt);
        const want_abc = req.use_abc or req.score != null;
        const chat_prompt = try prompt.buildChatPrompt(a, user_prompt, want_abc);
        defer a.free(chat_prompt);

        const max_dur = @min(req.max_duration, prompt.max_duration_s);
        var dur_str_buf: [32]u8 = undefined;
        const given_dur: ?[]const u8 = if (req.duration) |d| blk: {
            const clamped = @min(d, max_dur);
            const r = @round(clamped);
            break :blk if (@abs(clamped - r) < 1e-9)
                try std.fmt.bufPrint(&dur_str_buf, "{d}", .{@as(i64, @intFromFloat(r))})
            else
                try std.fmt.bufPrint(&dur_str_buf, "{d:.3}", .{clamped});
        } else null;
        const given: prompt.GivenPlan = .{
            .bpm = req.bpm,
            .duration = given_dur,
            .keyscale = req.keyscale,
            .timesignature = req.timesignature,
        };

        const plan_res = try self.runPlanStage(a, chat_prompt, given, max_dur, req.seed, req.sampling.plan, allow_draft, cancel);
        defer freePlanMeta(a, plan_res.meta);
        res.plan_text = plan_res.plan_text;
        const duration_s = plan_res.duration_s;
        if (plan_res.meta.bpm) |x| res.bpm = try a.dupe(u8, x);
        if (plan_res.meta.keyscale) |x| res.keyscale = try a.dupe(u8, x);

        const code_budget = try prompt.codeBudget(duration_s);
        var music_prefix: []u8 = undefined;
        defer a.free(music_prefix);

        if (req.score) |given_score| {
            res.abc_text = try a.dupe(u8, given_score);
            music_prefix = try std.fmt.allocPrint(a, "{s}{s}\n<abc>\n{s}\n</abc>\n\n", .{ chat_prompt, res.plan_text, given_score });
        } else if (req.use_abc) {
            const abc_prompt = try std.fmt.allocPrint(a, "{s}{s}\n<abc>\n", .{ chat_prompt, res.plan_text });
            defer a.free(abc_prompt);
            const abc_ids = try self.lm_tok.encode(a, abc_prompt);
            defer a.free(abc_ids);
            const gen_abc = try self.sampleStage(a, .abc, abc_ids, &.{}, 8192, req.seed, req.sampling.abc, allow_draft, cancel);
            defer a.free(gen_abc);
            const raw_abc = try self.lm_tok.decode(a, gen_abc, false);
            defer a.free(raw_abc);
            const abc_clean = if (std.mem.indexOf(u8, raw_abc, "</abc>")) |idx|
                raw_abc[0..idx]
            else
                raw_abc;
            res.abc_text = try a.dupe(u8, abc_clean);
            music_prefix = try std.fmt.allocPrint(a, "{s}{s}</abc>\n\n", .{ abc_prompt, abc_clean });
        } else {
            music_prefix = try std.fmt.allocPrint(a, "{s}{s}\n\n", .{ chat_prompt, res.plan_text });
        }

        const music_prefix_ids = try self.lm_tok.encode(a, music_prefix);
        defer a.free(music_prefix_ids);
        const music_raw = try self.sampleStage(a, .music, music_prefix_ids, &.{}, code_budget, req.seed +% 1, req.sampling.music, allow_draft, cancel);
        defer a.free(music_raw);

        var codes: std.ArrayList(u32) = .empty;
        defer codes.deinit(a);
        for (music_raw) |tok| {
            if (tok >= self.vocab.first_music and tok <= self.vocab.last_music) {
                try codes.append(a, tok - self.vocab.first_music);
            }
        }
        if (codes.items.len < 2) return error.NoMusicTokens;
        res.music_frames = codes.items.len;
        res.lm_seconds = nowSeconds() - t_lm0;

        const actual_dur = @as(f64, @floatFromInt(codes.items.len)) / @as(f64, prompt.music_rate_hz);
        res.duration_seconds = actual_dur;

        const dit_cond_text = try prompt.formatDitCondition(a, .{
            .caption = plan_res.meta.caption orelse req.caption,
            .lyrics = req.lyrics,
            .duration_seconds = actual_dur,
            .bpm = plan_res.meta.bpm,
            .timesignature = plan_res.meta.timesignature,
            .keyscale = plan_res.meta.keyscale,
            .vocal_language = plan_res.meta.language,
        });
        defer a.free(dit_cond_text.prompt);
        defer a.free(dit_cond_text.lyric);

        const prompt_ids = try self.dit_tok.encode(a, dit_cond_text.prompt);
        defer a.free(prompt_ids);
        const lyric_ids = try self.dit_tok.encode(a, dit_cond_text.lyric);
        defer a.free(lyric_ids);

        const t_dit0 = nowSeconds();
        const cond = try self.dit.encodeConditions(prompt_ids, lyric_ids);
        var dit_elapsed: f64 = nowSeconds() - t_dit0;
        var dec_elapsed: f64 = 0;

        if (!req.streaming or codes.items.len <= flow.window_frames) {
            const t_d0 = nowSeconds();
            const latent = try self.dit.generateWindow(a, codes.items, cond, &.{}, 0, req.seed, req.steps, req.sampler, !req.streaming, null);
            defer a.free(latent);
            dit_elapsed += nowSeconds() - t_d0;
            if (isCancelled(cancel)) return error.Cancelled;

            const t_c0 = nowSeconds();
            const pcm = try self.decoder.decode(a, latent, 0);
            dec_elapsed += nowSeconds() - t_c0;
            res.pcm = pcm;
            res.samples = pcm.len / 2;
        } else {
            var tl = flow.Timeline.init(a, 16);
            defer tl.deinit();
            var out_pcm: std.ArrayList(f32) = .empty;
            errdefer out_pcm.deinit(a);

            var win_idx: u64 = 0;
            while (tl.nextWindow(codes.items.len, true)) |w| : (win_idx += 1) {
                if (isCancelled(cancel)) return error.Cancelled;
                const ref = tl.referenceSlice(w);
                const t_d0 = nowSeconds();
                const win_lat = try self.dit.generateWindow(a, codes.items[w.start..w.end], cond, ref, w.redo, req.seed +% win_idx, req.steps, req.sampler, false, null);
                defer a.free(win_lat);
                dit_elapsed += nowSeconds() - t_d0;

                const win_len = w.end - w.start;
                const tail: usize = if (w.final) 0 else flow.codec_tail;
                const keep_samples = win_len * rel.samples_per_frame - tail;
                const pcm_start = tl.committed -| (w.start * rel.samples_per_frame);
                const t_c0 = nowSeconds();
                const raw_pcm = try self.decoder.decode(a, win_lat, pcm_start);
                defer a.free(raw_pcm);
                dec_elapsed += nowSeconds() - t_c0;

                const trim_samples = keep_samples -| pcm_start;
                try tl.accept(w, win_lat, raw_pcm[0 .. trim_samples * 2], pcm_start, &out_pcm);
            }
            try tl.finish(&out_pcm);
            res.pcm = try out_pcm.toOwnedSlice(a);
            res.samples = res.pcm.len / 2;
        }
        res.dit_seconds = dit_elapsed;
        res.decoder_seconds = dec_elapsed;
        return res;
    }

    const PlanStageResult = struct { plan_text: []u8, meta: prompt.PlanMeta, duration_s: f64 };

    fn runPlanStage(
        self: *Engine,
        a: std.mem.Allocator,
        chat_prompt: []const u8,
        given: prompt.GivenPlan,
        max_dur: f64,
        seed: u64,
        cfg: samp.StageSampling,
        allow_draft: bool,
        cancel: ?*const std.atomic.Value(bool),
    ) !PlanStageResult {
        const chat_ids = try self.lm_tok.encode(a, chat_prompt);
        defer a.free(chat_ids);

        var init_ids: std.ArrayList(u32) = .empty;
        defer init_ids.deinit(a);
        if (given.bpm) |b| {
            const seed_line = try std.fmt.allocPrint(a, "<think>\nbpm: {s}\n", .{b});
            defer a.free(seed_line);
            const enc = try self.lm_tok.encode(a, seed_line);
            defer a.free(enc);
            try init_ids.appendSlice(a, enc);
        }

        var attempt: u64 = 0;
        var force_rounds: usize = 0;
        while (attempt < 5) {
            if (isCancelled(cancel)) return error.Cancelled;
            const stage_seed = seed +% attempt *% prompt.cot_retry_seed_stride;
            const gen = try self.sampleStage(a, .plan, chat_ids, init_ids.items, 1024, stage_seed, cfg, allow_draft, cancel);
            defer a.free(gen);

            var combined: std.ArrayList(u32) = .empty;
            defer combined.deinit(a);
            try combined.appendSlice(a, init_ids.items);
            try combined.appendSlice(a, gen);

            const decoded = try self.lm_tok.decode(a, combined.items, false);
            defer a.free(decoded);
            const cot = prompt.extractCot(decoded);
            if (!cot.complete) {
                attempt += 1;
                force_rounds = 0;
                init_ids.clearRetainingCapacity();
                continue;
            }
            if (force_rounds < 5) {
                if (try prompt.givenPlanPrefix(a, cot.text, given)) |forced| {
                    defer a.free(forced);
                    const enc = try self.lm_tok.encode(a, forced);
                    defer a.free(enc);
                    init_ids.clearRetainingCapacity();
                    try init_ids.appendSlice(a, enc);
                    force_rounds += 1;
                    continue;
                }
            }
            const parsed = prompt.parsePlanMeta(a, cot.text) catch {
                attempt += 1;
                force_rounds = 0;
                init_ids.clearRetainingCapacity();
                continue;
            };
            var plan_text = try a.dupe(u8, cot.text);
            errdefer a.free(plan_text);
            var meta = parsed;
            var dur = meta.duration.?;
            if (given.duration == null and dur < prompt.min_auto_duration_s) dur = prompt.min_auto_duration_s;
            if (dur > max_dur) dur = max_dur;
            if (@abs(dur - meta.duration.?) > 1e-6) {
                const updated = try prompt.replacePlanDuration(a, plan_text, dur);
                a.free(plan_text);
                plan_text = updated;
                freePlanMeta(a, meta);
                meta = try prompt.parsePlanMeta(a, plan_text);
            }
            return .{ .plan_text = plan_text, .meta = meta, .duration_s = dur };
        }
        return error.PlanGenerationFailed;
    }

    /// Generates up to `limit` tokens for one stage, optionally using DSpark speculative decoding.
    pub fn sampleStage(
        self: *Engine,
        a: std.mem.Allocator,
        stage: samp.Stage,
        prefix_ids: []const u32,
        initial_ids: []const u32,
        limit: usize,
        seed: u64,
        cfg: samp.StageSampling,
        use_draft: bool,
        cancel: ?*const std.atomic.Value(bool),
    ) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        if (limit == 0) return out.toOwnedSlice(a);

        const is_music = (stage == .music);
        const drafting = use_draft and self.drafter != null;
        self.lm.reset();
        if (drafting) self.drafter.?.reset();

        var full_prefix: std.ArrayList(u32) = .empty;
        defer full_prefix.deinit(a);
        try full_prefix.appendSlice(a, prefix_ids);
        try full_prefix.appendSlice(a, initial_ids);

        const logits0 = if (drafting) blk: {
            const d = self.drafter.?;
            const Cb = struct {
                dr: *dspark_mod.DSpark,
                pub fn call(ctx: @This(), taps: u64, rows: usize) !void {
                    try ctx.dr.append(taps, rows);
                }
            };
            var offset: usize = 0;
            var last_len: usize = 0;
            while (offset < full_prefix.items.len) {
                const n = @min(lm_mod.prefill_chunk, full_prefix.items.len - offset);
                try self.lm.forwardChunk(full_prefix.items[offset .. offset + n], true);
                try (Cb{ .dr = d }).call(self.lm.taps_buf, n);
                offset += n;
                last_len = n;
            }
            break :blk try self.lm.computeLogits(last_len, 1, is_music);
        } else try self.lm.prefill(full_prefix.items, is_music, null);

        var rng = samp.Rng.init(seed);
        const first_tok = self.pickToken(logits0, stage, cfg, initial_ids, &rng);
        try out.append(a, first_tok);
        if (try self.reachedStop(a, stage, first_tok, out.items)) return out.toOwnedSlice(a);

        var anchor = first_tok;
        const draft_cap: usize = switch (stage) {
            .plan => 7,
            .abc => 7,
            .music => 4,
        };
        var proposal: dspark_mod.DraftProposal = undefined;
        const n_out = if (is_music) self.lm.music_vocab.ids_host.len else self.lm.vocab_size;

        while (out.items.len < limit) {
            if (isCancelled(cancel)) return error.Cancelled;
            const remaining = limit - out.items.len;
            if (drafting and remaining >= 2) {
                const dr = self.drafter.?;
                const k_draft = @min(@min(draft_cap, dr.block_size), remaining - 1);
                try dr.draft(self.lm, anchor, k_draft, stage, self.vocab, cfg, out.items, &rng, &proposal);

                var verify_ids: [lm_mod.max_verify_rows]u32 = undefined;
                verify_ids[0] = anchor;
                for (0..k_draft) |i| verify_ids[1 + i] = proposal.tokens[i];

                const base_pos = self.lm.pos;
                self.lm.snapshotRecurrent();
                try self.lm.forwardChunk(verify_ids[0 .. 1 + k_draft], true);
                const logits_all = try self.lm.computeLogits(1 + k_draft, 1 + k_draft, is_music);

                var acc: usize = 0;
                var stopped = false;
                var bonus_tok: u32 = 0;
                var rejected = false;

                for (0..k_draft) |i| {
                    const row_logits = logits_all[i * n_out ..][0..n_out];
                    self.prepareLogits(row_logits, stage, cfg, out.items);
                    const v = samp.verifyDraftToken(row_logits, proposal.candsAt(i), proposal.rows[i], cfg, &rng);
                    if (v.accepted) {
                        const tok = proposal.tokens[i];
                        try out.append(a, tok);
                        acc = i + 1;
                        if (out.items.len >= limit or try self.reachedStop(a, stage, tok, out.items)) {
                            stopped = true;
                            break;
                        }
                    } else {
                        bonus_tok = if (is_music) self.lm.music_vocab.ids_host[v.token] else v.token;
                        rejected = true;
                        break;
                    }
                }

                if (!stopped and !rejected) {
                    const last_logits = logits_all[k_draft * n_out ..][0..n_out];
                    bonus_tok = self.pickToken(last_logits, stage, cfg, out.items, &rng);
                    try dr.append(self.lm.taps_buf, 1 + k_draft);
                } else {
                    self.lm.restoreRecurrent(base_pos);
                    if (!stopped) {
                        try self.lm.forwardChunk(verify_ids[0 .. 1 + acc], true);
                        try dr.append(self.lm.taps_buf, 1 + acc);
                    }
                }
                if (stopped) break;
                try out.append(a, bonus_tok);
                if (try self.reachedStop(a, stage, bonus_tok, out.items)) break;
                anchor = bonus_tok;
            } else {
                try self.lm.forwardChunk(&.{anchor}, false);
                const logits = try self.lm.computeLogits(1, 1, is_music);
                const next_tok = self.pickToken(logits, stage, cfg, out.items, &rng);
                try out.append(a, next_tok);
                if (try self.reachedStop(a, stage, next_tok, out.items)) break;
                anchor = next_tok;
            }
        }
        return out.toOwnedSlice(a);
    }

    fn prepareLogits(self: *const Engine, logits: []f32, stage: samp.Stage, cfg: samp.StageSampling, hist: []const u32) void {
        if (stage == .music) {
            samp.applyWindowPenalty(logits[2..], hist, cfg.window, cfg.penalty, self.vocab.first_music);
        } else {
            samp.maskTextStage(logits, stage, self.vocab);
            samp.applyWindowPenalty(logits, hist, cfg.window, cfg.penalty, 0);
        }
    }

    fn pickToken(self: *const Engine, logits: []f32, stage: samp.Stage, cfg: samp.StageSampling, hist: []const u32, rng: *samp.Rng) u32 {
        self.prepareLogits(logits, stage, cfg, hist);
        const idx = samp.sample(logits, cfg, rng);
        return if (stage == .music) self.lm.music_vocab.ids_host[idx] else idx;
    }

    fn reachedStop(self: *const Engine, a: std.mem.Allocator, stage: samp.Stage, tok: u32, generated: []const u32) !bool {
        if (self.vocab.isStop(tok)) return true;
        if (stage == .plan and tok == self.vocab.think_close_id) return true;
        if (stage == .abc) {
            const tail_start = generated.len -| 8;
            const tail = try self.lm_tok.decode(a, generated[tail_start..], false);
            defer a.free(tail);
            if (std.mem.indexOf(u8, tail, "</abc>") != null) return true;
        }
        return false;
    }
};

fn freePlanMeta(a: std.mem.Allocator, m: prompt.PlanMeta) void {
    if (m.bpm) |x| a.free(x);
    if (m.caption) |x| a.free(x);
    if (m.keyscale) |x| a.free(x);
    if (m.language) |x| a.free(x);
    if (m.timesignature) |x| a.free(x);
}

fn isCancelled(cancel: ?*const std.atomic.Value(bool)) bool {
    return if (cancel) |c| c.load(.acquire) else false;
}

fn nowSeconds() f64 {
    var t: sys.c.timespec = undefined;
    _ = sys.c.clock_gettime(sys.c.CLOCK.MONOTONIC, &t);
    return @as(f64, @floatFromInt(t.sec)) + @as(f64, @floatFromInt(t.nsec)) * 1e-9;
}
