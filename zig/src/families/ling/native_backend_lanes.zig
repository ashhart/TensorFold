//! Lane-host backend vtable implementation (prefill, verify, keep, MTP draft, sampling) for Ling Metal.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const State = @import("native_state.zig").State;
const round = @import("native_round.zig");
const backend_mod = @import("native_backend.zig");

const Metal = backend_mod.Metal;
const Slot = backend_mod.Slot;
const window = backend_mod.window;
const max_gpu_rows = backend_mod.max_gpu_rows;

pub fn backend(m: *Metal) be.Backend {
    return .{
        .ptr = m,
        // a TFQ6 pack has no device qualification that every chunk cut gives the same tokens
        .chunk_invariant = !m.graph.hasTfq6(),
        .vtable = &.{
            .prefill = prefill,
            .prefill_step = step,
            .reports_fill = true,
            .prepare_features = prepareFeatures,
            .features = features,
            .first = first,
            .first_masked = firstMasked,
            .queue = queueOne,
            .read = read,
            .verify = verify,
            .keep = keep,
            .draft = draft,
            .held = held,
            .release = release,
        },
    };
}

fn self(ptr: *anyopaque) *Metal {
    return @ptrCast(@alignCast(ptr));
}

fn prepareFeatures(ptr: *anyopaque, taps: []const u32) !void {
    const m = self(ptr);
    if (m.tap_count != taps.len or !std.mem.eql(u32, m.tap_layers[0..m.tap_count], taps)) return error.LingFeatureTaps;
}

fn features(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
    const m = self(ptr);
    if (count == 0 or m.tap_count != taps.len or !std.mem.eql(u32, m.tap_layers[0..m.tap_count], taps)) return error.LingFeatureRows;
    const slot = try m.find(s);
    _ = try m.tapRow(slot, start);
    _ = try m.tapRow(slot, start + count - 1);
    return .{ .buffer = 0, .rows = count, .row_bytes = @intCast(m.tap_count * m.graph.c.hidden * 2), .space = .device, .dtype = .bf16 };
}

fn storeLast(m: *Metal, slot: u32, row: usize) void {
    const v = m.graph.c.vocab;
    @memcpy(m.logits(slot), m.scratch.logits.slice(u16, (row + 1) * v)[row * v ..]);
}

fn runMtpPrefillAbsorb(m: *Metal, slot: u32, start_pos: u32, tokens: []const u32) !void {
    if (tokens.len == 0) return;
    const n: u32 = @intCast(tokens.len);
    @memcpy(m.scratch.ids.slice(u32, n), tokens);
    var sl_arr: [max_gpu_rows]u32 = undefined;
    var pos_arr: [max_gpu_rows]u32 = undefined;
    for (0..tokens.len) |r| {
        sl_arr[r] = slot;
        pos_arr[r] = start_pos + @as(u32, @intCast(r));
    }
    var vis_arr: [8]round.SlotVision = undefined;
    try m.scratch.writeMlaRowsWithVision(&m.state, 0, sl_arr[0..tokens.len], pos_arr[0..tokens.len], m.slotVisions(&vis_arr));
    const vis_copy: ?round.VisionCopy = if (m.slots[slot].vision.rows) |rb|
        .{ .rows = rb, .spans = m.slots[slot].vision.spans, .chunk_pos = start_pos + 1 }
    else
        null;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    round.encodeMtpPrefillAbsorb(m.k, m.graph, &m.scratch, &m.state, cb, m.scratch.ref("ids"), .{ .buf = m.mtp_hbuf }, m.scratch.ref("mrows"), m.scratch.ref("angles"), n, vis_copy);
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        m.healthy.store(false, .release);
        return error.LingGpuFailed;
    }
}

fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
    while (!try step(ptr, s, 0)) {}
}

fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
    const m = self(ptr);
    const slot = m.find(s) catch blk: {
        if (s.isCancelled()) return error.Cancelled;
        if (s.yields()) return error.Yielded;
        break :blk try m.acquire(s);
    };
    const pos = m.state.streams[slot].pos;
    if (s.isCancelled()) {
        s.keepInterruptedPrefill(pos);
        return error.Cancelled;
    }
    if (s.yields()) {
        s.keepInterruptedPrefill(pos);
        return error.Yielded;
    }
    if (pos == s.prompt_len) return true;
    const cap_rows: u32 = if (s.yield_check != null) @min(m.batch_rows, 128) else m.batch_rows;
    var end = @min(s.prompt_len, pos + @min(cap_rows, if (max_rows == 0) cap_rows else max_rows));
    for (s.chunks) |cut| if (cut > pos) {
        end = @min(end, cut);
        break;
    };
    for (s.reuse.marks) |cut| if (cut > pos) {
        end = @min(end, cut);
        break;
    };
    const rows_n: u32 = @intCast(end - pos);
    const need_logits = (end == s.prompt_len);
    const mode: round.LogitsMode = if (m.hasMtp())
        (if (need_logits) .last_and_hidden else .hidden_only)
    else
        (if (need_logits) .last else .none);
    const reach_from: usize = if (m.tap_reach > 0) (@as(usize, s.prompt_len) -| 1) -| m.tap_reach else 0;
    var mark_from: usize = std.math.maxInt(usize);
    if (m.tap_snap_rows > 0) {
        for (s.reuse.marks) |cut| {
            if (cut >= end) {
                mark_from = @as(usize, cut) -| m.tap_snap_rows;
                break;
            }
        }
    }
    const want_from: usize = @min(reach_from, mark_from);
    const tap_from_row: usize = if (m.tap_count == 0 or end <= want_from) rows_n else if (pos < want_from) want_from - pos else 0;
    try m.runModeSampled(&.{.{ .slot = slot, .rows = rows_n, .commit = true }}, s.prompt()[pos..end], mode, &.{}, tap_from_row);
    lanes.prefill_widths.completed(m.a, s, rows_n);
    if (need_logits) storeLast(m, slot, 0);
    if (m.hasMtp()) {
        const H = m.graph.c.hidden;
        const xin = m.scratch.xin.slice(u16, @as(usize, rows_n) * H);
        const lh = m.lastHidden(slot);
        if (pos == 0) {
            if (rows_n > 1) {
                const n_abs = rows_n - 1;
                @memcpy(m.mtp_hbuf.slice(u16, @as(usize, n_abs) * H), xin[0 .. @as(usize, n_abs) * H]);
                try runMtpPrefillAbsorb(m, slot, 0, s.prompt()[1..end]);
            }
            @memcpy(lh, xin[@as(usize, rows_n - 1) * H ..][0..H]);
            m.state.streams[slot].mtp_pos = rows_n - 1;
        } else {
            const hbuf = m.mtp_hbuf.slice(u16, @as(usize, rows_n) * H);
            @memcpy(hbuf[0..H], lh);
            if (rows_n > 1) @memcpy(hbuf[H..], xin[0 .. @as(usize, rows_n - 1) * H]);
            @memcpy(lh, xin[@as(usize, rows_n - 1) * H ..][0..H]);
            try runMtpPrefillAbsorb(m, slot, pos - 1, s.prompt()[pos..end]);
            m.state.streams[slot].mtp_pos = @intCast(end - 1);
        }
    }
    m.state.advance(slot, rows_n, true, rows_n);
    s.fill_at.store(@intCast(end), .release);
    if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null)
        if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
    return end == s.prompt_len;
}

fn draw(m: *Metal, s: *lanes.Stream, logits_: []const u16, pos: u64, mask: []const u32) !u32 {
    for (logits_, m.values, 0..) |bits, *out, i| {
        out.* = @bitCast(@as(u32, bits) << 16);
        if (mask.len > 0 and !lanes.grammar.allows(mask, i)) out.* = -std.math.inf(f32);
    }
    if (s.sampling) |sample| if (sample.temperature > 0)
        return lanes.gpu_full.sample(m.a, m.values, sample, @intCast(pos), null);
    return greedy(m.values);
}

fn answer(m: *Metal, token: u32) !u64 {
    m.next = try std.math.add(u64, m.next, 1);
    m.answers[m.next % m.answers.len] = .{ .handle = m.next, .token = token };
    return m.next;
}

fn first(ptr: *anyopaque, s: *lanes.Stream, pos: u64) !u64 {
    return firstMasked(ptr, s, pos, &.{});
}

fn firstMasked(ptr: *anyopaque, s: *lanes.Stream, pos: u64, mask: []const u32) !u64 {
    const m = self(ptr);
    const slot = try m.find(s);
    if (pos != m.state.streams[slot].pos) return error.LingPosition;
    return answer(m, try draw(m, s, m.logits(slot), pos, mask));
}

fn writeSampleRow(m: *Metal, row: usize, sample: lanes.Sampling, pos: u64) void {
    const ru = lanes.gpu_rule.rule(sample);
    const seeds = m.scratch.sample_seeds.slice(u32, (row + 1) * 2);
    const positions = m.scratch.sample_pos.slice(u32, row + 1);
    const cfgs = m.scratch.sample_cfg.slice(f32, (row + 1) * 4);
    const caps = m.scratch.sample_kcap.slice(u32, row + 1);
    seeds[2 * row ..][0..2].* = ru.seedHalves();
    positions[row] = @intCast(pos);
    cfgs[4 * row ..][0..4].* = ru.cfg();
    caps[row] = ru.top_k;
}

fn queueOne(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, pos: u64) !u64 {
    const m = self(ptr);
    const slot = try m.find(s);
    if (pos != @as(u64, m.state.streams[slot].pos) + 1) return error.LingPosition;
    const token = switch (feed) {
        .value => |id| id,
        .handle => |h| try read(ptr, h),
    };
    const is_greedy = if (s.sampling) |sample| sample.temperature <= 0 else true;
    if (!is_greedy and m.k.sample_full != null) {
        writeSampleRow(m, 0, s.sampling.?, pos);
        try m.runModeSampled(&.{.{ .slot = slot, .rows = 1, .commit = true }}, &.{token}, .all, &.{.{ .first = 0, .count = 1 }}, 0);
        m.state.advance(slot, 1, true, 1);
        return answer(m, m.scratch.tokens.slice(u32, 1)[0]);
    }
    try m.run(&.{.{ .slot = slot, .rows = 1, .commit = true }}, &.{token});
    m.state.advance(slot, 1, true, 1);
    if (is_greedy) return answer(m, m.scratch.tokens.slice(u32, 1)[0]);
    storeLast(m, slot, 0);
    return answer(m, try draw(m, s, m.logits(slot), pos, &.{}));
}

fn read(ptr: *anyopaque, handle: u64) !u32 {
    const m = self(ptr);
    const value = m.answers[handle % m.answers.len];
    if (handle == 0 or value.handle != handle) return error.LingStaleDraw;
    return value.token;
}

fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
    const m = self(ptr);
    if (windows.len != out.len or windows.len > m.slots.len) return error.LingWindow;
    var segments: [8]round.Segment = undefined;
    var ids: [max_gpu_rows]u32 = undefined;
    var total: usize = 0;
    for (windows, out, 0..) |w, o, i| {
        const n = w.rows();
        if (n > window or total + n > m.batch_rows or w.parents != null or o.sampled.len != n or o.drafts.len != n - 1 or w.positions.len != n) return error.LingWindow;
        const slot = try m.find(w.stream);
        if (w.held > m.slots[slot].held_count) return error.LingWindow;
        for (segments[0..i]) |s| if (s.slot == slot) return error.LingWindow;
        for (w.positions, 0..) |p, row| if (p != @as(u64, m.state.streams[slot].pos) + row + 1) return error.LingPosition;
        segments[i] = .{ .slot = slot, .rows = @intCast(n), .commit = false };
        ids[total] = w.pending;
        if (w.held > 0) @memcpy(ids[total + 1 ..][0..w.held], m.slots[slot].held[0..w.held]);
        if (w.tokens.len > 0) @memcpy(ids[total + 1 + w.held ..][0..w.tokens.len], w.tokens);
        m.slots[slot].start = m.state.streams[slot].pos;
        m.slots[slot].first = total;
        m.slots[slot].verified = n;
        total += n;
    }
    var spans: [8]round.SampleSpan = undefined;
    var n_spans: usize = 0;
    if (m.k.sample_full != null) {
        for (windows, segments[0..windows.len]) |w, seg| {
            const is_sampled = if (w.stream.sampling) |sample| sample.temperature > 0 else false;
            if (is_sampled and w.masks.len == 0) {
                const first_r = m.slots[seg.slot].first;
                const n = w.rows();
                for (0..n) |r| writeSampleRow(m, first_r + r, w.stream.sampling.?, w.positions[r]);
                spans[n_spans] = .{ .first = @intCast(first_r), .count = @intCast(n) };
                n_spans += 1;
            }
        }
    }
    try m.runModeSampled(segments[0..windows.len], ids[0..total], .all, spans[0..n_spans], 0);
    if (m.hasMtp()) {
        const H = m.graph.c.hidden;
        const xin_all = m.scratch.xin.slice(u16, total * H);
        for (segments[0..windows.len]) |seg| {
            const first_r = m.slots[seg.slot].first;
            const vn = m.slots[seg.slot].verified;
            @memcpy(m.verifyHidden(seg.slot)[0 .. vn * H], xin_all[first_r * H ..][0 .. vn * H]);
        }
    }
    const vocab = m.graph.c.vocab;
    const all = m.scratch.logits.slice(u16, total * vocab);
    const gpu_toks = m.scratch.tokens.slice(u32, total);
    const words = (vocab + 31) / 32;
    for (windows, out, segments[0..windows.len]) |w, o, segment| {
        if (w.held > 0) @memcpy(o.drafts[0..w.held], m.slots[segment.slot].held[0..w.held]);
        if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
        const is_greedy = if (w.stream.sampling) |sample| sample.temperature <= 0 else true;
        const gpu_ok = (w.masks.len == 0) and (is_greedy or m.k.sample_full != null);
        for (o.sampled, 0..) |*sampled, r| {
            const row = m.slots[segment.slot].first + r;
            if (gpu_ok) {
                sampled.* = gpu_toks[row];
            } else {
                const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
                sampled.* = try draw(m, w.stream, all[row * vocab ..][0..vocab], w.positions[r], mask);
                if (r < o.drafts.len and sampled.* != o.drafts[r]) {
                    @memset(o.sampled[r + 1 ..], 0);
                    break;
                }
            }
        }
        windowPosition(&m.state, segment.slot, m.slots[segment.slot], @intCast(o.sampled.len));
    }
}

fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
    const m = self(ptr);
    if (windows.len != paths.len) return error.LingWindow;
    for (windows, paths) |w, path| {
        const slot = try m.find(w.stream);
        if (path.len == 0 or path.len > w.rows() or m.slots[slot].verified != w.rows()) return error.LingWindow;
        for (path, 0..) |p, i| if (p != i) return error.LingTreeUnsupported;
    }
    for (windows, paths) |w, path| {
        const slot = try m.find(w.stream);
        windowPosition(&m.state, slot, m.slots[slot], @intCast(path.len));
        m.slots[slot].verified = 0;
    }
}

fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
    const m = self(ptr);
    if (!m.hasMtp()) {
        for (requests) |r| if (r.depth != 0) return error.LingNoDraftHead;
        return;
    }
    if (requests.len == 0) return;
    if (!m.healthy.load(.acquire)) return error.LingEngineFailed;

    const H = m.graph.c.hidden;
    const hbuf = m.mtp_hbuf.slice(u16, @as(usize, m.batch_rows) * H);
    var absorb_ids: [max_gpu_rows]u32 = undefined;
    var absorb_slots: [max_gpu_rows]u32 = undefined;
    var absorb_pos: [max_gpu_rows]u32 = undefined;
    var out_rows: [8]u32 = undefined;
    var out_slots: [8]u32 = undefined;
    var out_depths: [8]u32 = undefined;
    var out_next_pos: [8]u32 = undefined;
    var total_absorb: usize = 0;
    var out_n: usize = 0;
    var max_depth: u32 = 0;

    for (requests) |req| {
        const slot = try m.find(req.stream);
        if (req.lanes != null or req.early) return error.LingTreeUnsupported;
        const req_depth: u32 = @min(req.depth, window - 1);
        if (req.rows == null) {
            const tok0: u32 = if (req.first) |fd| switch (fd) {
                .value => |v| v,
                .handle => |h| try read(ptr, h),
            } else if (req.follow.len > 0) req.follow[0] else return error.LingWindow;
            if (req.start == 0 or total_absorb + 1 > m.batch_rows) return error.LingPosition;
            const p0: u32 = @intCast(req.start - 1);
            absorb_ids[total_absorb] = tok0;
            absorb_slots[total_absorb] = slot;
            absorb_pos[total_absorb] = p0;
            @memcpy(hbuf[total_absorb * H ..][0..H], m.lastHidden(slot));
            const last_idx: u32 = @intCast(total_absorb);
            total_absorb += 1;
            m.state.streams[slot].mtp_pos = p0 + 1;
            if (req_depth > 0) {
                out_rows[out_n] = last_idx;
                out_slots[out_n] = slot;
                out_depths[out_n] = req_depth;
                out_next_pos[out_n] = p0 + 1;
                out_n += 1;
                if (req_depth > max_depth) max_depth = req_depth;
            } else m.slots[slot].held_count = 0;
        } else {
            const rows = req.rows.?;
            if (rows.len == 0 or rows.len != req.follow.len or total_absorb + rows.len > m.batch_rows) return error.LingWindow;
            const vh = m.verifyHidden(slot);
            for (rows, req.follow, 0..) |r, tok, i| {
                if (r >= window) return error.LingWindow;
                absorb_ids[total_absorb] = tok;
                absorb_slots[total_absorb] = slot;
                absorb_pos[total_absorb] = @intCast(req.start + i);
                @memcpy(hbuf[total_absorb * H ..][0..H], vh[@as(usize, r) * H ..][0..H]);
                total_absorb += 1;
            }
            const last_idx: u32 = @intCast(total_absorb - 1);
            const next_p: u32 = @intCast(req.start + rows.len);
            m.state.streams[slot].mtp_pos = next_p;
            if (req_depth > 0) {
                out_rows[out_n] = last_idx;
                out_slots[out_n] = slot;
                out_depths[out_n] = req_depth;
                out_next_pos[out_n] = next_p;
                out_n += 1;
                if (req_depth > max_depth) max_depth = req_depth;
            } else m.slots[slot].held_count = 0;
        }
    }
    if (total_absorb == 0) return;

    @memcpy(m.scratch.ids.slice(u32, total_absorb), absorb_ids[0..total_absorb]);
    var vis_arr: [8]round.SlotVision = undefined;
    const visions = m.slotVisions(&vis_arr);
    var row_cursor: u32 = 0;
    const absorb_off = row_cursor;
    try m.scratch.writeMlaRowsWithVision(&m.state, row_cursor, absorb_slots[0..total_absorb], absorb_pos[0..total_absorb], visions);
    row_cursor += @intCast(total_absorb);

    var step_offs: [window]u32 = undefined;
    var j_prep: u32 = 1;
    while (j_prep < max_depth) : (j_prep += 1) {
        var step_pos: [8]u32 = undefined;
        for (0..out_n) |oi| {
            step_pos[oi] = if (j_prep < out_depths[oi]) out_next_pos[oi] + (j_prep - 1) else @min(out_next_pos[oi], m.state.limits.max_ctx - 1);
        }
        step_offs[j_prep] = row_cursor;
        try m.scratch.writeMlaRowsWithVision(&m.state, row_cursor, out_slots[0..out_n], step_pos[0..out_n], visions);
        row_cursor += @intCast(out_n);
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.concurrent);
    const mrow_sz = @sizeOf(@import("native_kernels.zig").MlaRow);
    const ang_sz = @as(usize, m.graph.c.rope_dim) * 4;
    const ping_stride = @as(usize, m.slots.len) * H * 2;
    round.encodeMtpStep(m.k, m.graph, &m.scratch, &m.state, e, m.scratch.ref("ids"), .{ .buf = m.mtp_hbuf }, m.scratch.ref("mrows").at(@as(usize, absorb_off) * mrow_sz), m.scratch.ref("angles").at(@as(usize, absorb_off) * ang_sz), @intCast(total_absorb), @intCast(requests.len), out_rows[0..out_n], .{ .buf = m.mtp_hping, .off = 0 }, m.scratch.ref("tokens"));

    const all_out = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var j: u32 = 1;
    while (j < max_depth) : (j += 1) {
        const in_ping = ((j - 1) & 1) * ping_stride;
        const out_ping = (j & 1) * ping_stride;
        round.encodeMtpStep(m.k, m.graph, &m.scratch, &m.state, e, m.scratch.ref("tokens").at(@as(usize, j - 1) * out_n * 4), .{ .buf = m.mtp_hping, .off = in_ping }, m.scratch.ref("mrows").at(@as(usize, step_offs[j]) * mrow_sz), m.scratch.ref("angles").at(@as(usize, step_offs[j]) * ang_sz), @intCast(out_n), @intCast(out_n), all_out[0..out_n], .{ .buf = m.mtp_hping, .off = out_ping }, m.scratch.ref("tokens").at(@as(usize, j) * out_n * 4));
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        m.healthy.store(false, .release);
        return error.LingGpuFailed;
    }
    if (max_depth > 0) {
        const toks = m.scratch.tokens.slice(u32, @as(usize, max_depth) * out_n);
        for (0..out_n) |oi| {
            const sl = &m.slots[out_slots[oi]];
            const d = out_depths[oi];
            for (0..d) |step_i| sl.held[step_i] = toks[step_i * out_n + oi];
            sl.held_count = d;
        }
    }
}

fn held(ptr: *anyopaque, s: *lanes.Stream, out: []u32) !void {
    const m = self(ptr);
    if (out.len == 0) return;
    const slot = try m.find(s);
    if (out.len > m.slots[slot].held_count) return error.LingWindow;
    @memcpy(out, m.slots[slot].held[0..out.len]);
}

fn release(ptr: *anyopaque, s: *lanes.Stream) void {
    const m = self(ptr);
    const slot = m.find(s) catch return;
    if (m.vision_hook) |vh| vh.release(vh.ctx, slot);
    m.state.reset(slot);
    const saved_taps = m.slots[slot].taps;
    m.slots[slot] = .{ .taps = saved_taps, .taps_end = 0 };
}

fn greedy(values: []const f32) u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (values, 0..) |v, i| if (v > best) {
        best = v;
        id = @intCast(i);
    };
    return id;
}

fn windowPosition(state: *State, slot: u32, record: Slot, kept: u32) void {
    state.streams[slot].pos = record.start;
    state.advance(slot, @intCast(record.verified), false, kept);
}
