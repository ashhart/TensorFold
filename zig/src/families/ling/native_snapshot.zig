//! Exact in-memory Ling prompt states: KDA recurrent state/conv/logs, MLA latent cache, and last logits.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("config.zig").Config;
const State = @import("native_state.zig");
const A = std.mem.Allocator;

pub const DraftKvSnap = struct {
    buf: mtl.Buffer,
    data_len: usize,
    from: u64,
    end: u64,
    layers: u32,
    kvw: u32,
};

pub const Snap = struct {
    owner: *anyopaque,
    position: State.Stream,
    buf: mtl.Buffer,
    data_len: usize,
    tokens: []u32,
    logits: []u16,
    draft_kv: ?DraftKvSnap = null,

    pub fn deinit(s: *Snap, a: A) void {
        if (s.draft_kv) |dk| dk.buf.deinit();
        s.buf.deinit();
        a.free(s.tokens);
        a.free(s.logits);
        a.destroy(s);
    }

    pub fn charge(s: *const Snap) u64 {
        const extra: u64 = if (s.draft_kv) |dk| dk.data_len else 0;
        return @sizeOf(Snap) + s.data_len + s.tokens.len * 4 + s.logits.len * 2 + extra;
    }
};

const Part = struct { buffer: mtl.Buffer, offset: usize, len: usize };

pub fn bound(c: *const Config, at: u32, window: u32) u64 {
    const w = @as(u64, c.kda_heads) * c.kda_dim;
    const recurrent = w * c.kda_dim * 4 + @as(u64, c.conv - 1) * 3 * w * 2 + window * w * (3 * 4 + 3 * 2);
    const mla = @as(u64, at) * (c.kv_lora + c.rope_dim) * 2;
    const csa_extra: u64 = if (c.hasCsaIndexer()) blk: {
        const blks: u64 = @as(u64, at) / c.index_compress_ratio;
        const ring_rows: u64 = State.csa_ring_blocks * c.index_compress_ratio;
        break :blk (blks * c.index_head_dim * 2 + 2 * ring_rows * c.index_head_dim * 2 + State.csa_ring_blocks * c.rope_dim * 4) * c.countKind(.mla);
    } else 0;
    const mtp_extra: u64 = if (c.mtp > 0) mla + @as(u64, c.hidden) * 2 else 0;
    return @sizeOf(Snap) + @as(u64, at) * 4 + @as(u64, c.vocab) * 2 + recurrent * c.countKind(.kda) + mla * c.countKind(.mla) + csa_extra + mtp_extra;
}

fn parts(a: A, m: anytype, slot: u32, position: State.Stream) ![]Part {
    if (position.pos > m.state.limits.max_ctx or position.kept > m.state.limits.log_rows or position.mtp_pos > m.state.limits.max_ctx) return error.LingSnapshotPosition;
    var out: std.ArrayList(Part) = .empty;
    errdefer out.deinit(a);
    const c = m.graph.c;
    const w: usize = @as(usize, c.kda_heads) * c.kda_dim;
    for (m.state.kda, m.state.mla, m.state.csa) |maybe, mla, csa| {
        if (maybe) |k| {
            const sizes = .{
                .{ "S", w * c.kda_dim * 4, w * c.kda_dim * 4 },
                .{ "conv", (c.conv - 1) * 3 * w * 2, (c.conv - 1) * 3 * w * 2 },
                .{ "log_a", m.state.limits.log_rows * w * 4, position.kept * w * 4 },
                .{ "log_k", m.state.limits.log_rows * w * 4, position.kept * w * 4 },
                .{ "log_u", m.state.limits.log_rows * w * 4, position.kept * w * 4 },
                .{ "log_x", m.state.limits.log_rows * 3 * w * 2, position.kept * 3 * w * 2 },
            };
            inline for (sizes) |entry| try out.append(a, .{ .buffer = @field(k, entry[0]), .offset = slot * entry[1], .len = entry[2] });
        } else if (mla) |buffer| {
            const row = (c.kv_lora + c.rope_dim) * 2;
            try out.append(a, .{ .buffer = buffer, .offset = @as(usize, slot) * m.state.limits.max_ctx * row, .len = @as(usize, position.pos) * row });
            if (csa) |ca| {
                const blks: usize = position.pos / c.index_compress_ratio;
                const k_row = @as(usize, c.index_head_dim) * 2;
                const ring_bytes = State.csa_ring_blocks * c.index_compress_ratio * k_row;
                const cs_bytes = State.csa_ring_blocks * @as(usize, c.rope_dim) * 4;
                try out.append(a, .{ .buffer = ca.idx_k_cache, .offset = @as(usize, slot) * m.state.max_blocks * k_row, .len = blks * k_row });
                try out.append(a, .{ .buffer = ca.idx_raw_k, .offset = @as(usize, slot) * ring_bytes, .len = ring_bytes });
                try out.append(a, .{ .buffer = ca.idx_raw_g, .offset = @as(usize, slot) * ring_bytes, .len = ring_bytes });
                try out.append(a, .{ .buffer = ca.idx_raw_cs, .offset = @as(usize, slot) * cs_bytes, .len = cs_bytes });
            }
        }
    }
    if (m.state.mtp_mla) |buffer| {
        const row = (c.kv_lora + c.rope_dim) * 2;
        try out.append(a, .{ .buffer = buffer, .offset = @as(usize, slot) * m.state.limits.max_ctx * row, .len = @as(usize, position.mtp_pos) * row });
        const h_bytes = @as(usize, c.hidden) * 2;
        try out.append(a, .{ .buffer = m.last_hidden, .offset = @as(usize, slot) * h_bytes, .len = h_bytes });
    }
    return out.toOwnedSlice(a);
}

const CopySpan = struct {
    buf: mtl.Buffer,
    buf_off: usize,
    data_off: usize,
    len: usize,
};

fn blitCopy(queue: mtl.Queue, spans: []const CopySpan, buf: mtl.Buffer, comptime to_snap: bool) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const bl = cb.blit();
    for (spans) |sp| {
        if (sp.len == 0) continue;
        if (to_snap) bl.copy(sp.buf, sp.buf_off, buf, sp.data_off, sp.len) else bl.copy(buf, sp.data_off, sp.buf, sp.buf_off, sp.len);
    }
    bl.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("ling prompt state copy: {s}", .{msg});
        return error.LingGpuFailed;
    }
}

pub fn save(m: anytype, slot: u32, tokens: []const u32) !*Snap {
    const a = m.a;
    const position = m.state.streams[slot];
    if (!m.healthy.load(.acquire) or tokens.len != position.pos or m.slots[slot].vision.frame_end > position.pos) return error.LingSnapshotPosition;
    const list = try parts(a, m, slot, position);
    defer a.free(list);
    const spans = try a.alloc(CopySpan, list.len);
    defer a.free(spans);
    var size: usize = 0;
    for (list, spans) |p, *sp| {
        sp.* = .{ .buf = p.buffer, .buf_off = p.offset, .data_off = size, .len = p.len };
        size += p.len;
    }
    const s = try a.create(Snap);
    errdefer a.destroy(s);
    const buf = try m.device.buffer(@max(size, 16), mtl.ResourceOptions.private);
    errdefer buf.deinit();
    const ids = try a.dupe(u32, tokens);
    errdefer a.free(ids);
    const logits = try a.dupe(u16, m.logits(slot));
    errdefer a.free(logits);
    if (size > 0) try blitCopy(m.queue, spans, buf, true);
    const draft_kv: ?DraftKvSnap = if (m.draft_snap) |ds| try ds.save(ds.ptr, slot, position.pos) else null;
    s.* = .{ .owner = m, .position = position, .buf = buf, .data_len = size, .tokens = ids, .logits = logits, .draft_kv = draft_kv };
    return s;
}

pub fn restore(m: anytype, slot: u32, s: *const Snap, prompt: []const u32, at: u32) !void {
    if (!m.healthy.load(.acquire)) return error.LingEngineFailed;
    if (at > m.state.limits.max_ctx or s.position.pos > m.state.limits.max_ctx) return error.LingSnapshotCapacity;
    if (s.owner != @as(*anyopaque, @ptrCast(m)) or at != s.position.pos or at > prompt.len or
        !std.mem.eql(u32, prompt[0..at], s.tokens) or s.logits.len != m.graph.c.vocab) return error.LingSnapshotPrefix;
    const list = try parts(m.a, m, slot, s.position);
    defer m.a.free(list);
    const spans = try m.a.alloc(CopySpan, list.len);
    defer m.a.free(spans);
    var size: usize = 0;
    for (list, spans) |p, *sp| {
        sp.* = .{ .buf = p.buffer, .buf_off = p.offset, .data_off = size, .len = p.len };
        size += p.len;
    }
    if (size != s.data_len) return error.LingSnapshotShape;
    if (size > 0) try blitCopy(m.queue, spans, s.buf, false);
    @memcpy(m.logits(slot), s.logits);
    m.state.streams[slot] = s.position;
    m.slots[slot].taps_start = s.position.pos;
    m.slots[slot].taps_end = s.position.pos;
    if (s.draft_kv) |dk| if (m.draft_snap) |ds| if (m.slots[slot].stream) |st| {
        try ds.restore(ds.ptr, slot, st, dk);
    };
}
