//! Deterministic host target and draft pass for the DeepSeek-V4.1 invariance harness.
const std = @import("std");
const lanes = @import("lanes");
const inv = lanes.invariance;
const iface = @import("draft/iface.zig");
const dspark = @import("draft/dspark.zig");
const rowtab = @import("rowtab.zig");
const bi = @import("batch_invariance.zig");
const StepRecord = bi.StepRecord;
const StreamTrace = bi.StreamTrace;
pub const vocab_size: usize = 32;
pub const max_history: usize = 128;
const top_k = bi.top_k;
pub const base_prompt = [_]u32{ 3, 7, 11, 15, 19, 23 };

pub fn promptFor(idx: usize) [base_prompt.len]u32 {
    var prompt = base_prompt;
    prompt[0] = @intCast((prompt[0] + idx * 5) % vocab_size);
    return prompt;
}

/// Controls how row-count-dependent accumulation behaves when `policy.batch_invariant` is false.
pub const DriftMode = enum {
    dispatch_sensitive,
    sub_ulp_only,
};

fn reassocTerm(use_tree: bool, small_a: f32, small_b: f32) f32 {
    const big: f32 = 16_777_216.0;
    if (use_tree) return (big + (-big)) + (small_a + small_b);
    return (big + small_a) + ((-big) + small_b);
}

pub fn evalRowLogits(history: []const u32, plan: bi.DispatchPlan, drift: DriftMode) [vocab_size]f32 {
    var seed: u64 = 0x9e37_79b9_7f4a_7c15;
    for (history, 0..) |tok, i| {
        seed ^= (@as(u64, tok) +% 1) *% (0xbf58_476d_1ce4_e5b9 +% @as(u64, @intCast(i)));
        seed = std.math.rotl(u64, seed, 17) *% 0x94d0_49bb_1331_11eb;
    }
    const primary: usize = @intCast(seed % vocab_size);
    const runner_up: usize = (primary + 1 + @as(usize, @intCast((seed >> 16) % (vocab_size - 1)))) % vocab_size;
    var logits: [vocab_size]f32 = undefined;
    for (0..vocab_size) |v| {
        const s = seed ^ (@as(u64, @intCast(v)) *% 0x517c_c1b7_2722_0a95);
        const raw: i32 = @as(i32, @intCast(s & 0x3ff)) - 512;
        var base: f32 = @as(f32, @floatFromInt(raw)) * 0.004;
        if (v == primary) {
            base = 4.0;
        } else if (v == runner_up) {
            base = if (drift == .dispatch_sensitive) 3.9999965 else 3.5;
        }
        const sa: f32 = if (v == runner_up) 0.5 else if (v == primary) -0.25 else 0.25;
        const sb: f32 = if (v == runner_up) 0.5 else if (v == primary) -0.25 else 0.125;
        // Audited reduction switches: attn (R<=2), MoE (R>=2), router tile (R>8), release split-K (R>16).
        const t_attn = reassocTerm(plan.attn_split == 1, sa, sb);
        const t_moe = reassocTerm(plan.moe_group_mode == .grouped_by_expert, sa, sb);
        const t_router = reassocTerm(plan.router_cfg[0] > 8 or plan.router_cfg[2] > 0, sa, sb);
        const t_dense = reassocTerm(!plan.release_grouped_dense, sa, sb);
        logits[v] = base + (t_attn + t_moe + t_router + t_dense) * 1.0e-6;
    }
    return logits;
}

pub fn selectToken(logits: *const [vocab_size]f32, sampling: ?lanes.Sampling, draw_pos: u64) StepRecord {
    var ids: [top_k]u32 = @splat(0);
    var vals: [top_k]f32 = @splat(-std.math.inf(f32));
    for (logits.*, 0..) |val, v| {
        for (0..top_k) |k| if (val > vals[k]) {
            var j = top_k - 1;
            while (j > k) : (j -= 1) {
                vals[j] = vals[j - 1];
                ids[j] = ids[j - 1];
            }
            vals[k] = val;
            ids[k] = @intCast(v);
            break;
        };
    }
    var picked: u32 = ids[0];
    if (sampling) |s| if (s.temperature > 0.0) {
        picked = ids[@intCast(lanes.sampling.keyBits(s.seed, draw_pos, 0) % top_k)];
    };
    return .{ .token = picked, .top1_logit = vals[0], .topk_ids = ids, .topk_logits = vals };
}

const SlotState = struct {
    history: [max_history]u32 = undefined,
    len: usize = 0,
    resumed: u64 = 0,
    pending_tokens: [rowtab.seg_max]u32 = undefined,
    pending_recs: [rowtab.seg_max]StepRecord = undefined,
    pending_n: usize = 0,
    taps_rows: u32 = 0,
};

pub const SimTarget = struct {
    policy: bi.Config,
    dispatch_opts: bi.DispatchInput,
    drift: DriftMode,
    row_cap: u32,
    drift_prompt: ?u32 = null,
    restore_at: u32,
    slots: [inv.max_streams]SlotState = @splat(.{}),
    ref_slot: ?u32 = null,
    ref_prompt: u32 = base_prompt[0],
    ref_stream: ?*const lanes.Stream = null,
    recording_error: ?anyerror = null,
    ref_trace: ?*StreamTrace = null,

    pub fn checkRecordingError(self: *const SimTarget) !void {
        if (self.recording_error) |err| return err;
    }

    fn rememberError(self: *SimTarget, err: anyerror) void {
        if (self.recording_error == null) self.recording_error = err;
    }

    fn fail(self: *SimTarget, err: anyerror) anyerror {
        self.rememberError(err);
        return err;
    }

    fn record(self: *SimTarget, slot: u32, rec: StepRecord, prefilled: bool) !void {
        if (self.ref_slot == null or self.ref_slot.? != slot) return;
        const tr = self.ref_trace orelse return;
        const stream = self.ref_stream orelse return error.MissingReferenceStream;
        const committed = if (prefilled) @as(usize, @intFromBool(stream.max_new > 0)) else stream.emitted().len;
        if (tr.count >= committed) return;
        tr.push(rec) catch |err| {
            self.rememberError(err);
            return err;
        };
    }

    fn dispatchFor(self: *const SimTarget, rows: u32, first_token: u32, opts: bi.DispatchInput) bi.DispatchPlan {
        const cfg = if (self.drift_prompt) |p| (if (p == first_token) self.policy else bi.Config.invariant()) else self.policy;
        return bi.resolveDispatch(rows, cfg, opts);
    }

    pub fn target(self: *SimTarget) iface.Target {
        return .{ .ptr = self, .vtable = &.{
            .prefill = prefill,
            .window = window,
            .keep = keep,
            .taps = taps,
            .release = release,
            .resumed = resumed,
        } };
    }

    fn from(ptr: *anyopaque) *SimTarget {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn flushPending(self: *SimTarget, slot: u32) !void {
        try self.checkRecordingError();
        var st = &self.slots[slot];
        if (st.pending_n == 0) return;
        for (0..st.pending_n) |r| {
            if (st.len >= max_history) return self.fail(error.HistoryOverflow);
            st.history[st.len] = st.pending_tokens[r];
            st.len += 1;
            try self.record(slot, st.pending_recs[r], false);
        }
        st.pending_n = 0;
    }

    fn prefill(ptr: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64) anyerror!u32 {
        const self = from(ptr);
        var st = &self.slots[slot];
        if (ids.len > max_history) return error.PromptTooLong;
        st.* = .{ .len = ids.len, .resumed = @min(self.restore_at, @as(u32, @intCast(ids.len))), .taps_rows = @intCast(ids.len) };
        @memcpy(st.history[0..ids.len], ids);
        if (ids.len > 0 and ids[0] == self.ref_prompt) self.ref_slot = slot;
        const plan = self.dispatchFor(1, ids[0], self.dispatch_opts);
        const logits = evalRowLogits(st.history[0..st.len], plan, self.drift);
        var rec = selectToken(&logits, sampling, draw);
        rec.row_bucket = 1;
        rec.cohort_active = 1;
        try self.record(slot, rec, true);
        return rec.token;
    }

    fn window(ptr: *anyopaque, segments: []const iface.Segment, choices: [][]u32) anyerror!void {
        const self = from(ptr);
        for (segments) |sg| try self.flushPending(sg.slot);
        var mix: [16]rowtab.Seg = undefined;
        for (segments, mix[0..segments.len]) |sg, *m| {
            m.* = .{ .slot = sg.slot, .start = sg.start, .rows = @intCast(sg.tokens.len) };
        }
        var ranges: [16][2]usize = undefined;
        const nf = try rowtab.pack(mix[0..segments.len], self.row_cap, &ranges);
        for (ranges[0..nf]) |rg| {
            const group = segments[rg[0]..rg[1]];
            const group_choices = choices[rg[0]..rg[1]];
            const n = rowtab.totalRows(mix[rg[0]..rg[1]]);
            const bucket = rowtab.bucketRows(n, self.row_cap) orelse return error.RowsCap;
            var opts = self.dispatch_opts;
            opts.cohort_streams = group.len;
            for (group, group_choices) |sg, ch| {
                var st = &self.slots[sg.slot];
                const dplan = self.dispatchFor(bucket, st.history[0], opts);
                if (sg.tokens.len > rowtab.seg_max) return error.SegmentRows;
                st.pending_n = sg.tokens.len;
                @memcpy(st.pending_tokens[0..sg.tokens.len], sg.tokens);
                var hist: [max_history]u32 = undefined;
                @memcpy(hist[0..st.len], st.history[0..st.len]);
                for (sg.tokens, 0..) |tok, r| {
                    const pos = st.len + r;
                    if (pos >= max_history) return self.fail(error.HistoryOverflow);
                    hist[pos] = tok;
                    const logits = evalRowLogits(hist[0 .. pos + 1], dplan, self.drift);
                    var rec = selectToken(&logits, sg.sampling, sg.draws[r]);
                    rec.row_bucket = bucket;
                    rec.cohort_active = @intCast(group.len);
                    st.pending_recs[r] = rec;
                    ch[r] = rec.token;
                }
                st.taps_rows = @intCast(sg.tokens.len);
            }
        }
    }

    fn keep(ptr: *anyopaque, slot: u32, path: []const u32) anyerror!void {
        const self = from(ptr);
        try self.checkRecordingError();
        var st = &self.slots[slot];
        for (path) |row_idx| {
            if (row_idx >= st.pending_n or st.len >= max_history) return self.fail(error.BadPath);
            st.history[st.len] = st.pending_tokens[row_idx];
            st.len += 1;
            try self.record(slot, st.pending_recs[row_idx], false);
        }
        st.pending_n = 0;
    }

    fn taps(ptr: *anyopaque, slot: u32) iface.Taps {
        return .{ .address = 0, .rows = from(ptr).slots[slot].taps_rows, .stride = 1 };
    }

    fn release(ptr: *anyopaque, slot: u32) void {
        const self = from(ptr);
        self.flushPending(slot) catch |err| self.rememberError(err);
        if (self.ref_slot != null and self.ref_slot.? == slot) self.ref_slot = null;
        self.slots[slot] = .{};
    }

    fn resumed(ptr: *anyopaque, slot: u32) u64 {
        return from(ptr).slots[slot].resumed;
    }
};

pub const SimPass = struct {
    target: *const SimTarget,
    block: u32 = 4,

    pub fn pass(self: *SimPass) iface.Pass {
        return .{ .ptr = self, .vtable = &.{ .ingest = ingest, .propose = propose, .reset = reset, .markov = markov } };
    }

    fn ingest(_: *anyopaque, _: u32, _: u64, _: iface.Taps, _: []const u32) anyerror!void {}
    fn reset(_: *anyopaque, _: u32) void {}
    fn markov(_: *anyopaque) ?dspark.Markov {
        return null;
    }

    fn propose(ptr: *anyopaque, asks: []const iface.Ask, out: []iface.Proposal) anyerror!void {
        const self: *SimPass = @ptrCast(@alignCast(ptr));
        const canon = bi.resolveDispatch(1, bi.Config.invariant(), self.target.dispatch_opts);
        for (asks, out) |ask, prop| {
            const st = &self.target.slots[ask.slot];
            var hist: [max_history]u32 = undefined;
            const base_len: usize = @min(st.len, @as(usize, @intCast(ask.start)));
            @memcpy(hist[0..base_len], st.history[0..base_len]);
            var len = base_len;
            var cur = ask.anchor;
            const samp: ?lanes.Sampling = if (ask.params.sampled) .{
                .seed = ask.params.seed,
                .temperature = ask.params.temperature,
                .top_p = ask.params.top_p,
            } else null;
            for (0..self.block) |j| {
                if (len < max_history) {
                    hist[len] = cur;
                    len += 1;
                }
                const logits = evalRowLogits(hist[0..len], canon, self.target.drift);
                const rec = selectToken(&logits, samp, ask.start + j + 1);
                prop.drafts[j] = rec.token;
                prop.conf[j] = 0.92;
                cur = rec.token;
            }
        }
    }
};

test "invariance target: terminal history error is retained and never replaces the first recording error" {
    var sim: SimTarget = .{ .policy = .{}, .dispatch_opts = .{}, .drift = .sub_ulp_only, .row_cap = 64, .restore_at = 0 };
    sim.slots[0].len = max_history;
    sim.slots[0].pending_n = 1;
    sim.target().release(0);
    try std.testing.expectError(error.HistoryOverflow, sim.checkRecordingError());
    sim.slots[1].len = max_history;
    sim.slots[1].pending_n = 1;
    sim.recording_error = error.TraceBufferTooSmall;
    sim.target().release(1);
    try std.testing.expectError(error.TraceBufferTooSmall, sim.checkRecordingError());
}

test "invariance target: SimTarget accepts 17..=32-row windows with serial-exact oracle and rejects 33 rows" {
    const t = std.testing;
    var toks: [rowtab.seg_max + 1]u32 = undefined;
    var draws: [rowtab.seg_max + 1]u64 = undefined;
    var out_buf: [rowtab.seg_max + 1]u32 = undefined;
    var keep_path: [rowtab.seg_max]u32 = undefined;
    for (0..toks.len) |i| {
        toks[i] = @intCast((10 + i) % vocab_size);
        draws[i] = @intCast(i + 1);
        if (i < rowtab.seg_max) keep_path[i] = @intCast(i);
    }
    for (17..rowtab.seg_max + 1) |n| {
        var sim: SimTarget = .{ .policy = bi.Config.invariant(), .dispatch_opts = .{}, .drift = .dispatch_sensitive, .row_cap = 64, .restore_at = 0 };
        var oracle: SimTarget = .{ .policy = bi.Config.invariant(), .dispatch_opts = .{}, .drift = .dispatch_sensitive, .row_cap = 64, .restore_at = 0 };
        const tgt = sim.target();
        const otgt = oracle.target();
        try t.expectEqual(try otgt.prefill(0, &base_prompt, null, 0), try tgt.prefill(0, &base_prompt, null, 0));

        var o_recs: [rowtab.seg_max]StepRecord = undefined;
        var o_toks: [rowtab.seg_max]u32 = undefined;
        for (0..n) |r| {
            var one_out = [_]u32{0};
            var one_ch = [_][]u32{one_out[0..]};
            const one: iface.Segment = .{ .slot = 0, .start = oracle.slots[0].len, .tokens = toks[r .. r + 1], .parents = null, .draws = draws[r .. r + 1], .sampling = null };
            try otgt.window(&.{one}, &one_ch);
            o_recs[r] = oracle.slots[0].pending_recs[0];
            o_toks[r] = one_out[0];
            try otgt.keep(0, &.{0});
        }
        const seg: iface.Segment = .{ .slot = 0, .start = sim.slots[0].len, .tokens = toks[0..n], .parents = null, .draws = draws[0..n], .sampling = null };
        var choices = [_][]u32{out_buf[0..n]};
        try tgt.window(&.{seg}, &choices);
        try t.expectEqual(@as(u32, @intCast(n)), tgt.taps(0).rows);
        try t.expectEqualSlices(u32, o_toks[0..n], out_buf[0..n]);
        for (0..n) |r| {
            try t.expectEqual(o_recs[r].token, sim.slots[0].pending_recs[r].token);
            try t.expectEqual(@as(u32, @bitCast(o_recs[r].top1_logit)), @as(u32, @bitCast(sim.slots[0].pending_recs[r].top1_logit)));
            try t.expectEqualSlices(u32, &o_recs[r].topk_ids, &sim.slots[0].pending_recs[r].topk_ids);
            for (o_recs[r].topk_logits, sim.slots[0].pending_recs[r].topk_logits) |ol, sl| {
                try t.expectEqual(@as(u32, @bitCast(ol)), @as(u32, @bitCast(sl)));
            }
        }
        try tgt.keep(0, keep_path[0..n]);
        try sim.checkRecordingError();
        try t.expectEqualSlices(u32, oracle.slots[0].history[0..oracle.slots[0].len], sim.slots[0].history[0..sim.slots[0].len]);
    }
    var over_sim: SimTarget = .{ .policy = bi.Config.invariant(), .dispatch_opts = .{}, .drift = .dispatch_sensitive, .row_cap = 64, .restore_at = 0 };
    const over_tgt = over_sim.target();
    _ = try over_tgt.prefill(0, &base_prompt, null, 0);
    const over: iface.Segment = .{ .slot = 0, .start = over_sim.slots[0].len, .tokens = &toks, .parents = null, .draws = &draws, .sampling = null };
    var over_choices = [_][]u32{out_buf[0..]};
    try t.expectError(error.SegmentRows, over_tgt.window(&.{over}, &over_choices));
}
