//! Prefill chunking, sampling draw, and speculative window helpers for NemoChonk Metal backend.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const State = @import("state.zig").State;
const round = @import("round.zig");
const forward = @import("forward.zig");
const layer = @import("layer.zig");
const kernels = @import("kernels.zig");
const backend = @import("backend.zig");
const vision = @import("vision.zig");

const Metal = backend.Metal;
const Slot = backend.Slot;
const gpu_rows = backend.gpu_rows;

pub fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
    while (!try step(ptr, s, 0)) {}
}

pub fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
    const m = Metal.fromPtr(ptr);
    const slot = m.find(s) catch try m.acquire(s);
    const pos = m.state.streams[slot].pos;
    if (s.isCancelled()) {
        s.keepInterruptedPrefill(pos);
        return error.Cancelled;
    }
    if (pos == s.prompt_len) return true;
    const chunk_cap = backend.prefillRows(&m.graph.c);
    var end = @min(s.prompt_len, pos + @min(chunk_cap, if (max_rows == 0) chunk_cap else max_rows));
    for (s.chunks) |cut| if (cut > pos) {
        end = @min(end, cut);
        break;
    };
    for (s.reuse.marks) |cut| if (cut > pos) {
        end = @min(end, cut);
        break;
    };
    const rows: u32 = @intCast(end - pos);
    const is_final = (end == s.prompt_len);
    const prompt = s.prompt();
    for (prompt[pos..end]) |id| if (id >= m.graph.c.vocab) return error.NemochonkTokenOutOfRange;

    if (s.images.len > 0 and !m.slots[slot].vis_encoded) {
        const vw = &(m.graph.model.vision orelse return error.NemochonkTextOnly);
        const vs = &(m.vis_scratch orelse return error.NemochonkTextOnly);
        const vemb = m.slots[slot].vis_emb orelse return error.NemochonkTextOnly;
        try m.finishPendingDraft();
        try vision.encodeSlotImages(
            m.a,
            m.queue,
            m.k,
            &m.graph.c,
            vw,
            vs,
            vemb,
            &m.slots[slot].vis_spans,
            m.vis_image_tokens,
            &m.healthy,
            s.images,
            s.prompt_len,
            pos,
        );
        m.slots[slot].vis_encoded = true;
    }

    // If resuming from a prompt-cache snapshot at `pos`, bridge MTP row `pos - 1` using saved h_last +.
    const need_bridge = m.use_mtp and pos > 0 and m.slots[slot].mtp_pos < pos;
    const H: usize = m.graph.c.hidden;
    if (need_bridge) {
        m.scratch.mtp_sync_ids.slice(u32, 1)[0] = prompt[pos];
        @memcpy(m.scratch.h_final.slice(u8, H * 2), m.hLastBytes(slot));
        m.scratch.mtp_mrows.slice(kernels.DsaRow, 1)[0] = .{ .slot = slot, .pos = pos - 1 };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        try m.finishPendingDraft();
        const bcb = m.queue.commandBufferUnretained();
        const benc = bcb.compute(.concurrent);
        forward.encodeMtpEx(&m.graph.model, m.k, &m.state, &m.scratch, benc, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, 1, pos - 1);
        benc.end();
        bcb.commit();
        bcb.wait();
        if (bcb.failure() != null) {
            m.healthy.store(false, .release);
            return error.NemochonkGpuFailed;
        }
        m.slots[slot].mtp_pos = pos;
    }

    try m.scratch.load(&m.state, &.{.{ .slot = slot, .rows = rows, .commit = true }}, prompt[pos..end]);

    // Fuse Target prefill chunk + MTP prompt absorption into ONE concurrent command buffer!
    const mtp_rows: u32 = if (!m.use_mtp) 0 else if (!is_final) rows else if (rows > 1) rows - 1 else 0;
    if (mtp_rows > 0) {
        @memcpy(m.scratch.mtp_sync_ids.slice(u32, mtp_rows), prompt[pos + 1 .. pos + 1 + mtp_rows]);
        const pmr = m.scratch.mtp_mrows.slice(kernels.DsaRow, mtp_rows);
        for (0..mtp_rows) |i| pmr[i] = .{ .slot = slot, .pos = pos + @as(u32, @intCast(i)) };
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    try m.finishPendingDraft();
    const cb = m.queue.commandBufferUnretained();
    const enc = cb.compute(.concurrent);
    forward.encodeTarget(&m.graph.model, m.k, &m.state, &m.scratch, enc, .{
        .logits_rows = if (is_final) 1 else 0,
        .vis_emb = m.slots[slot].vis_emb,
        .vis_spans = m.slots[slot].vis_spans.items,
        .chunk_start = pos,
    });
    if (mtp_rows > 0) {
        layer.sync(enc);
        forward.encodeMtpEx(
            &m.graph.model,
            m.k,
            &m.state,
            &m.scratch,
            enc,
            m.scratch.ref("mtp_sync_ids"),
            m.scratch.ref("h_final"),
            m.scratch.ref("mtp_mrows"),
            m.scratch.ref("mtp_h_out"),
            null,
            mtp_rows,
            pos + mtp_rows - 1,
        );
    }
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        m.healthy.store(false, .release);
        return error.NemochonkGpuFailed;
    }

    lanes.prefill_widths.completed(m.a, s, rows);
    if (is_final) m.storeLast(slot, 0);
    if (m.use_mtp) {
        m.slots[slot].mtp_pos = pos + mtp_rows;
        const src_h = m.scratch.h_final.slice(u8, @as(usize, rows) * H * 2)[@as(usize, rows - 1) * H * 2 ..][0 .. H * 2];
        @memcpy(m.hLastBytes(slot), src_h);
    }
    m.state.advance(slot, rows, true, rows);
    s.fill_at.store(@intCast(end), .release);
    if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null)
        if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
    return is_final;
}

pub fn cancelPrefill(ptr: *anyopaque, s: *lanes.Stream) !void {
    const m = Metal.fromPtr(ptr);
    const slot = try m.find(s);
    s.keepInterruptedPrefill(m.state.streams[slot].pos);
}

pub fn draw(m: *Metal, s: *lanes.Stream, logits_f32: []const f32, gpu_argmax: ?u32, pos: u64, mask: []const u32) !u32 {
    const is_greedy = (s.sampling == null or s.sampling.?.temperature <= 0);
    if (is_greedy and mask.len == 0) {
        if (gpu_argmax) |tok| return tok;
        return greedy(logits_f32);
    }
    @memcpy(m.values, logits_f32);
    if (mask.len > 0) {
        for (m.values, 0..) |*out, i| {
            if (!lanes.grammar.allows(mask, i)) out.* = -std.math.inf(f32);
        }
    }
    if (s.sampling) |sample| if (sample.temperature > 0)
        return lanes.gpu_full.sample(m.a, m.values, sample, @intCast(pos), null);
    return greedy(m.values);
}

pub fn greedy(values: []const f32) u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (values, 0..) |v, i| if (v > best) {
        best = v;
        id = @intCast(i);
    };
    return id;
}

pub fn windowPosition(state: *State, slot: u32, record: Slot, kept: u32) void {
    state.streams[slot].pos = record.start;
    state.advance(slot, @intCast(record.verified), false, kept);
}
