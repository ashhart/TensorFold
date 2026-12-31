//! One admitted stream's caches and metadata beside a shared Flash Next runner and scratch plane.
const std = @import("std");
const mtl = @import("metal");
const fz = @import("replay.zig");
const Engine = @import("engine.zig").Engine;
const Buf = fz.Buf;
const shape_mod = @import("flashnext_memory").shape;

pub const Session = struct {
    follow: ?mtl.ResidencySet.Follow = null,
    m: fz.Model,
    owned: std.ArrayList(mtl.Buffer) = .empty,
    select: [fz.CATCH]?fz.Select = @splat(null),
    draft_select: [fz.MAXR]?fz.Select = @splat(null),
    draft_ids: Buf = undefined,
    shape: mtl.Buffer = undefined,
    blocks: Buf = undefined, // an image stream's indexer block positions [cap / 4 + 1, 3] (int32), the standard frame's (m.bpos)
    last: Buf = undefined,
    held: [fz.MAXR]u32 = @splat(0),
    held_n: usize = 0,
    first: u32 = 0,
    used: bool = false,
    tokens: [fz.MAXR]u32 = @splat(0),
    row0: usize = 0,
    round: @import("batch_meta.zig").Round = .{},

    pub fn init(gpa: std.mem.Allocator, e: *Engine, capacity: usize, original: bool) !Session {
        const sh = e.r.shape;
        const wide = sh.wide();
        const cs_row = sh.csRowBytes();
        const so_row = sh.soRowBytes();
        var s: Session = .{ .m = e.m.* };
        errdefer s.deinit(gpa);
        s.m.cap = if (original) e.r.window.capacity else capacity;
        s.m.horizon = null;
        // A paged server has one session size.
        if (e.r.horizon != null and s.m.cap != e.r.window.capacity) return error.HorizonUnsupported;
        s.m.pos = 0;
        s.m.state = 0;
        s.m.state_row = 0;
        if (!original) s.m.recs = null; // the GPU-side rounds run on the engine's own session
        s.m.marks = null;
        if (!original) {
            for (s.m.activeLayers()) |*l| if (l.linear) {
                l.cs[0] = try s.buffer(gpa, e, cs_row);
                l.so[0] = try s.buffer(gpa, e, so_row);
            } else {
                try s.attention(gpa, e, l);
            };
            if (s.m.has_mtp) try s.attention(gpa, e, &s.m.mtp);
            s.m.ple.cin = try s.buffer(gpa, e, (fz.PLE_TAIL + fz.MAXR) * wide * 2);
        }
        s.m.t.rows = try s.words(gpa, e, &.{1});
        s.m.t.mdims = try s.words(gpa, e, &.{ 1, 16, 0, 0, 0, 0, 0, 0 });
        s.m.t.pos8 = try s.buffer(gpa, e, fz.MAXR * 4);
        s.m.t.nk8 = try s.buffer(gpa, e, fz.MAXR * 4);
        s.m.t.kvmeta = try s.words(gpa, e, &.{ 0, @intCast(s.stride(e)), 1 });
        s.m.t.ple_ids = try s.buffer(gpa, e, fz.MAXR * 16 * 4);
        s.shape = (try s.words(gpa, e, &.{ 1, @intCast(sh.kv_heads), @intCast(s.stride(e)), @intCast(sh.head_dim) })).b;
        s.blocks = try s.buffer(gpa, e, blockCount(s.m.cap) * 3 * 4);
        s.last = try s.buffer(gpa, e, wide * 2);
        const catch_n = sh.attentionLayerCount(s.m.has_mtp);
        for (s.select[0..catch_n]) |*sel| {
            sel.* = try s.selector(gpa, e);
        }
        if (s.m.has_mtp) {
            s.draft_ids = try s.buffer(gpa, e, fz.MAXR * 4);
            for (&s.draft_select) |*sel| sel.* = try s.selectorMeta(gpa, e, s.select[catch_n - 1]);
            // Sessions draft serially, but every encoded step needs immutable host metadata.
            for (s.m.mtp.slots[0..fz.MAXR]) |*sl| sl.* = .{
                .rows = try s.words(gpa, e, &.{1}),
                .md = try s.words(gpa, e, &.{ 1, 16, 0, 0, 0, 0, 0, 0 }),
                .md4 = try s.words(gpa, e, &.{ 4, 16, 0, 0, 0, 0, 0, 0 }),
                .ids8 = try s.buffer(gpa, e, fz.MAXR * 4),
                .pos8 = try s.buffer(gpa, e, fz.MAXR * 4),
                .nk8 = try s.buffer(gpa, e, fz.MAXR * 4),
                .kvmeta = try s.buffer(gpa, e, 3 * 4),
                .n_add = try s.buffer(gpa, e, 4),
            };
        }
        if (e.r.horizon) |home| s.m.horizon = try .init(gpa, e, &s, home);
        return s;
    }

    /// Tokens a head's keys and values span in memory: the context, or its window with `--horizon-kv`.
    fn stride(s: *const Session, e: *const Engine) usize {
        return if (e.r.horizon != null) e.r.window.physical() else s.m.cap;
    }

    fn blockCount(cap: usize) usize {
        return cap / 4 + 1;
    }

    /// An image stream's indexer block positions (the standard frame) into `blocks`: the rounds pool by them.
    pub fn imageBlocks(s: *Session, v: *const fz.vis_prompt.VisPrompt) void {
        v.blockPositions(s.blocks.b.slice(i32, blockCount(s.m.cap) * 3), 0, blockCount(s.m.cap));
        s.m.bpos = s.blocks;
        s.m.delta = v.delta;
    }

    pub fn buffer(s: *Session, gpa: std.mem.Allocator, e: *Engine, size: usize) !Buf {
        const b = try e.r.allocate(@max(size, 64));
        errdefer b.deinit();
        try s.owned.append(gpa, b);
        if (s.follow) |f| f.join(f.ctx, b);
        @memset(b.contents()[0..@max(size, 64)], 0);
        return .{ .b = b };
    }

    fn words(s: *Session, gpa: std.mem.Allocator, e: *Engine, values: []const i32) !Buf {
        const b = try s.buffer(gpa, e, values.len * 4);
        @memcpy(b.b.slice(i32, values.len), values);
        return b;
    }

    fn attention(s: *Session, gpa: std.mem.Allocator, e: *Engine, l: anytype) !void {
        const sh = e.r.shape;
        l.keys = try s.buffer(gpa, e, sh.kv_heads * s.stride(e) * sh.head_dim * 2);
        l.vals = try s.buffer(gpa, e, sh.kv_heads * s.stride(e) * sh.head_dim * 2);
        l.raw = try s.buffer(gpa, e, s.m.cap * sh.index_kv_heads * sh.index_dim * 2);
        l.pooled = try s.buffer(gpa, e, (s.m.cap + 3) / 4 * sh.index_kv_heads * sh.index_dim * 2);
        l.pooled_n = 0;
    }

    fn selector(s: *Session, gpa: std.mem.Allocator, e: *Engine) !?fz.Select {
        var sel = e.r.sel orelse return null;
        sel.starts = try s.buffer(gpa, e, fz.CATCH * 256);
        sel.sc = try s.buffer(gpa, e, fz.MAXR * ((s.m.cap + 3) / 4) * 4);
        sel.keys = try s.buffer(gpa, e, fz.MAXR * fz.KW * 4);
        return s.selectorMeta(gpa, e, sel);
    }

    // Large score/key scratch is shared by sequential GPU steps; CPU-written inputs are not.
    fn selectorMeta(s: *Session, gpa: std.mem.Allocator, e: *Engine, source: ?fz.Select) !?fz.Select {
        var sel = source orelse return null;
        sel.start = try s.buffer(gpa, e, 16);
        sel.complete = try s.buffer(gpa, e, fz.MAXR * 4);
        sel.ends = try s.buffer(gpa, e, fz.MAXR * 4);
        sel.counts = try s.buffer(gpa, e, fz.MAXR * 4);
        sel.sparse = try s.buffer(gpa, e, fz.MAXR * 4);
        sel.pooled_shape = (try s.buffer(gpa, e, 16)).b;
        sel.q_shape = (try s.buffer(gpa, e, 16)).b;
        sel.sc_shape = (try s.buffer(gpa, e, 16)).b;
        sel.ids_shape = (try s.buffer(gpa, e, 16)).b;
        return sel;
    }

    /// Absorb a kept window and generate its drafts with one GPU submission and one readback.
    pub fn draftChain(s: *Session, follow: []const u32, hidden: Buf, depth: usize) !void {
        if (follow.len == 0 or follow.len > fz.MAXR or depth == 0 or depth >= fz.MAXR) return error.DraftOutOfStep;
        const m = &s.m;
        const h = &m.mtp;
        const r = m.r;
        const old_select = r.sel;
        defer r.sel = old_select;
        h.pos -= h.drafted;
        h.drafted = 0;
        h.pooled_n = @min(h.pooled_n, h.pos / 4);
        @memcpy(h.slots[0].ids8.b.slice(u32, follow.len), follow);
        const cb = r.queue.commandBuffer();
        r.begin(cb, if (r.serial) .serial else .concurrent);
        errdefer if (r.fsr != null or (r.tp != null and r.tp.?.sync.event != null)) r.abort();
        var ended = false;
        errdefer if (!ended) r.abort();
        for (0..depth) |i| {
            r.sel = s.draft_select[i];
            const rows = if (i == 0) follow.len else 1;
            const input = if (i == 0) h.slots[0].ids8 else s.draft_ids.at((i - 1) * 4);
            const streams = if (i == 0) hidden else h.h[1];
            try m.mtpEncode(i, rows, input, streams, s.draft_ids.at(i * 4));
            h.pos += rows;
        }
        ended = true; // finish ends the encoder even if submission fails.
        try m.finish(cb);
        h.drafted = depth - 1;
        @memcpy(s.held[0..depth], s.draft_ids.b.slice(u32, depth));
    }

    /// Copies this session's cache, recurrent state, n-gram tail and head to a free larger session on the GPU.
    pub fn moveTo(s: *Session, dst: *Session, e: *Engine) !void {
        const m = &s.m;
        const d = &dst.m;
        if (m.state != 0 or m.state_row != 0 or s.round.pending) return error.StateNotSettled;
        if (m.horizon != null or d.horizon != null) return error.HorizonUnsupported;
        const rows = @min(m.cap, m.pos + 2 * fz.MAXR + 2); // the cache's rows and the head's chained ones past them
        if (rows > d.cap) return error.ContextFull;
        const sh = e.r.shape;
        const cs_row = sh.csRowBytes();
        const so_row = sh.soRowBytes();
        const wide = sh.wide();
        const cb = e.r.queue.commandBuffer();
        const blit = cb.blit();
        for (m.layers[0..sh.layers], d.layers[0..sh.layers]) |*a, *b| if (a.linear) {
            blit.copy(a.cs[0].b, a.cs[0].off, b.cs[0].b, b.cs[0].off, cs_row);
            blit.copy(a.so[0].b, a.so[0].off, b.so[0].b, b.so[0].off, so_row);
        } else {
            moveRows(blit, sh, a, b, m.cap, d.cap, rows);
        };
        if (m.has_mtp) moveRows(blit, sh, &m.mtp, &d.mtp, m.cap, d.cap, rows);
        blit.copy(m.ple.cin.b, m.ple.cin.off, d.ple.cin.b, d.ple.cin.off, (fz.PLE_TAIL + fz.MAXR) * wide * 2);
        blit.copy(s.last.b, s.last.off, dst.last.b, dst.last.off, wide * 2);
        blit.end();
        if (e.r.tp != null and e.r.tp.?.sync.event != null) {
            try e.r.tp.?.sync.submit(cb);
        } else {
            cb.commit();
            cb.wait();
        }
        if (cb.failure()) |message| {
            std.log.err("session move failed: {s}", .{message});
            return error.GpuFailed;
        }
        d.pos = m.pos;
        d.state = 0;
        d.state_row = 0;
        d.ple.hist = m.ple.hist;
        if (m.has_mtp) {
            d.mtp.pos = m.mtp.pos;
            d.mtp.drafted = m.mtp.drafted;
        }
        d.delta = m.delta;
        d.bpos = null;
        if (m.bpos != null) { // the block positions it has, then the blocks past them at their slot plus delta
            const out = dst.blocks.b.slice(i32, blockCount(d.cap) * 3);
            fz.vis_prompt.moveBlocks(out, s.blocks.b.slice(i32, blockCount(m.cap) * 3), m.delta);
            d.bpos = dst.blocks;
        }
        dst.held = s.held;
        dst.held_n = s.held_n;
        dst.first = s.first;
        dst.round = s.round;
        dst.tokens = s.tokens;
        dst.row0 = s.row0;
        dst.used = true;
    }

    /// A sparse-attention layer's first `rows` keys, values and indexer keys and its pooled blocks, head by head.
    fn moveRows(blit: mtl.BlitEncoder, sh: shape_mod.Shape, a: anytype, b: anytype, from: usize, to: usize, rows: usize) void {
        const row = sh.head_dim * 2;
        const raw_row = sh.index_kv_heads * sh.index_dim * 2;
        for (0..sh.kv_heads) |hd| {
            blit.copy(a.keys.b, a.keys.off + hd * from * row, b.keys.b, b.keys.off + hd * to * row, rows * row);
            blit.copy(a.vals.b, a.vals.off + hd * from * row, b.vals.b, b.vals.off + hd * to * row, rows * row);
        }
        blit.copy(a.raw.b, a.raw.off, b.raw.b, b.raw.off, rows * raw_row);
        if (a.pooled_n > 0) blit.copy(a.pooled.b, a.pooled.off, b.pooled.b, b.pooled.off, a.pooled_n * raw_row);
        b.pooled_n = a.pooled_n;
    }

    /// The head's absorb of a kept window and `depth` chained drafts, encoded unsubmitted (heldDrafts reads them).
    pub fn encodeDrafts(s: *Session, follow: []const u32, hidden: Buf, depth: usize) !void {
        if (follow.len == 0 or follow.len > fz.MAXR or depth >= fz.MAXR) return error.DraftOutOfStep;
        const m = &s.m;
        const h = &m.mtp;
        const r = m.r;
        const old_select = r.sel;
        defer r.sel = old_select;
        h.pos -= h.drafted;
        h.drafted = 0;
        h.pooled_n = @min(h.pooled_n, h.pos / 4);
        @memcpy(h.slots[0].ids8.b.slice(u32, follow.len), follow);
        for (0..@max(depth, 1)) |i| {
            r.sel = s.draft_select[i];
            const rows = if (i == 0) follow.len else 1;
            const input = if (i == 0) h.slots[0].ids8 else s.draft_ids.at((i - 1) * 4);
            const streams = if (i == 0) hidden else h.h[1];
            try m.mtpEncode(i, rows, input, streams, s.draft_ids.at(i * 4));
            h.pos += rows;
        }
    }

    /// Reads completed encoded drafts and trims chained rows at the next absorb.
    pub fn heldDrafts(s: *Session, depth: usize) void {
        s.m.mtp.drafted = depth -| 1;
        @memcpy(s.held[0..depth], s.draft_ids.b.slice(u32, depth));
        s.held_n = depth;
    }

    pub fn setResident(s: *Session, hook: ?mtl.ResidencySet.Follow) void {
        for (s.owned.items) |b| {
            if (s.follow) |f| f.leave(f.ctx, b);
            if (hook) |f| f.join(f.ctx, b);
        }
        s.follow = hook;
    }

    pub fn deinit(s: *Session, gpa: std.mem.Allocator) void {
        s.setResident(null);
        if (s.m.horizon) |h| h.deinit(gpa);
        for (s.owned.items) |b| b.deinit();
        s.owned.deinit(gpa);
    }

    pub fn normalize(s: *Session) void {
        const m = &s.m;
        if (m.state == 0 and m.state_row == 0) return;
        const cs_row = m.r.shape.csRowBytes();
        const so_row = m.r.shape.soRowBytes();
        for (m.activeLayers()) |*l| if (l.linear) {
            copy(l.cs[m.state].at(m.state_row * cs_row), l.cs[0], cs_row);
            copy(l.so[m.state].at(m.state_row * so_row), l.so[0], so_row);
        };
        m.state = 0;
        m.state_row = 0;
    }

    pub fn keep(s: *Session, n: usize) !void {
        try s.round.keep(n);
        s.m.keepRows(s.tokens[0..s.round.rows], n);
    }

    pub fn normalizeGpu(s: *Session, blit: mtl.BlitEncoder) void {
        const m = &s.m;
        if (m.state == 0 and m.state_row == 0) return;
        const cs_row = m.r.shape.csRowBytes();
        const so_row = m.r.shape.soRowBytes();
        for (m.activeLayers()) |*l| if (l.linear) {
            const cs = l.cs[m.state].at(m.state_row * cs_row);
            const so = l.so[m.state].at(m.state_row * so_row);
            blit.copy(cs.b, cs.off, l.cs[0].b, l.cs[0].off, cs_row);
            blit.copy(so.b, so.off, l.so[0].b, l.so[0].off, so_row);
        };
    }

    pub fn copy(src: Buf, dst: Buf, n: usize) void {
        std.mem.copyForwards(u8, dst.b.contents()[dst.off..][0..n], src.b.contents()[src.off..][0..n]);
    }

    pub fn bytesFor(s: shape_mod.Shape, has_mtp: bool, capacity: usize) u64 {
        const attn: u64 = s.attentionLayerCount(has_mtp);
        const lin: u64 = s.linearLayers();
        const kv_row: u64 = s.kvLayerBytesPerToken();
        const pool_block: u64 = s.pooledBytesPerBlock();
        const cap: u64 = capacity;
        return lin * (s.csRowBytes() + s.soRowBytes()) +
            attn * (cap * kv_row + (cap + 3) / 4 * pool_block) +
            overheadFor(s, has_mtp, capacity);
    }

    /// Metadata and selectors are owned even when the original engine supplies this slot's caches.
    pub fn overheadFor(s: shape_mod.Shape, has_mtp: bool, capacity: usize) u64 {
        const catch_n: u64 = s.attentionLayerCount(has_mtp);
        const cap: u64 = capacity;
        const blocks: u64 = cap / 4 + 1; // blockCount in u64
        return catch_n * (fz.MAXR * ((cap + 3) / 4) * 4 + fz.MAXR * fz.KW * 4 + 4096) +
            fz.MAXR * 17 * 64 + 64 + @max(blocks * 3 * 4, 64) + (2 << 20);
    }

    pub fn bytes(capacity: usize) u64 {
        return bytesFor(shape_mod.flashnext_125b, true, capacity);
    }

    pub fn overhead(capacity: usize) u64 {
        return overheadFor(shape_mod.flashnext_125b, true, capacity);
    }
};
