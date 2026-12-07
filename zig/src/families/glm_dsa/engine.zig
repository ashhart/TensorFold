//! GLM-5.3 on a pair: a stream a slot; prompt chunks, verify windows and MTP drafts, run on both Macs in step.
const std = @import("std");
const mtl = @import("metal");
const frags = @import("../../core/frags.zig");
const pr = @import("../../core/pair.zig");
const cfg = @import("config.zig");
const kn = @import("kernels.zig");
const gpu = @import("gpu.zig");
const md = @import("model.zig");
const snap = @import("snap.zig");
const pw = @import("prompt.zig");
const df2 = @import("dflash2.zig");
const Ref = kn.Ref;

const R = gpu.max_rows;
/// Drafts a round at most (the MTP head's chain).
pub const max_depth = 8;
const passes = 2 + max_depth;

/// A verify window: its slot and input tokens (the pending token, then the drafts).
pub const Win = struct { slot: u32, tokens: []const u32 };
/// A draft request: the kept rows (`prompt`: the prompt's last row) and the tokens after them, then a chain.
pub const Draft = struct { slot: u32, prompt: bool, follow: []const u32, depth: u32 };

pub const Slot = struct {
    used: bool = false,
    /// Cache rows written (the stream's tokens so far).
    len: u32 = 0,
    prompt: std.ArrayList(u32) = .empty,
    /// The last window's first row here, its rows not yet settled (kept unless a keep says), the last settle's rows.
    win_row: u32 = 0,
    open: u32 = 0,
    kept: u32 = 0,
    held: [max_depth]u32 = @splat(0),
    held_conf: [max_depth]f32 = @splat(1.0),
    held_n: u32 = 0,
};

/// One GPU pass's host-written tables: token ids, rows, picks, draft confidences and gather indices.
const Pass = struct { ids: mtl.Buffer, rows: mtl.Buffer, picks: mtl.Buffer, conf: mtl.Buffer, idx: mtl.Buffer };

pub const Engine = struct {
    resident: ?mtl.resident.Resident = null,
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    queue: mtl.Queue,
    pair: ?*pr.Pair,
    m: md.Model,
    s: gpu.Scratch,
    slots: []Slot,
    pass: [passes]Pass,
    /// Normed hidden rows for the MTP head: the last window's [0, R), a chunk's [R, 2R), each slot's last row from 2R.
    xs: mtl.Buffer,
    words: std.ArrayList(u32) = .empty,
    /// A prompt window's buffers.
    q: gpu.Prompt,
    /// Kept prompt states by id (the same ids on both Macs).
    snaps: std.AutoHashMapUnmanaged(u32, *snap.Snap) = .empty,
    context: u32,
    load_seconds: f64 = 0,
    /// The GPU's time on the last command buffer (ms), for speed work.
    gpu_ms: f64 = 0,
    /// Optional DFlash2 speculative block-diffusion drafter and its last GPU round time (ms).
    drafter: ?*df2.Drafter = null,
    draft_gpu_ms: f64 = 0,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, settings: ?[]const u8, layers: ?u32, mtp: bool, context: u32, streams: u32, limit: u64) !*Engine {
        const fast_prefill = try @import("sys").environment.read(bool, "TF_GLM_DSA_FAST_PREFILL", false);
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.* = .{ .gpa = undefined, .io = undefined, .device = undefined, .queue = undefined, .pair = undefined, .m = undefined, .s = undefined, .slots = undefined, .pass = undefined, .xs = undefined, .q = undefined, .context = undefined }; // its defaults: create applies none
        const t0 = std.Io.Timestamp.now(io, .awake);
        e.gpa = gpa;
        e.io = io;
        e.device = try mtl.Device.init();
        e.queue = try e.device.queue();
        try frags.check(e.device, e.queue, gpa); // the fragment layout nax.h gives the EXLR8 prompt kernels
        e.pair = if (settings) |sp| try pr.Pair.init(gpa, io, e.device, sp, gpu.prompt_rows * 6144 * 4) else null;
        const cfg_path = try std.fmt.allocPrint(gpa, "{s}/config.json", .{dir});
        defer gpa.free(cfg_path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(1 << 20));
        defer gpa.free(text);
        var c = try cfg.parse(gpa, text);
        c.fast_prefill = fast_prefill;
        if (e.pair) |p| try cfg.split(&c, p.rank, 2) else try cfg.split(&c, 0, 1);
        e.context = context;
        const cap = @min(limit, e.device.maxWorkingSet());
        e.m = try md.Model.load(gpa, io, e.device, dir, c, layers orelse c.layers, mtp, context, streams, e.pair, cap);
        try e.m.initDraftHead(e.queue);
        e.s = try gpu.Scratch.init(e.device, &e.m.c, context);
        e.q = try gpu.Prompt.init(e.device, &e.m.c, context);
        e.slots = try gpa.alloc(Slot, streams);
        for (e.slots) |*s| s.* = .{};
        for (&e.pass) |*p| {
            p.* = .{ .ids = try buf(e.device, R * 4), .rows = try buf(e.device, R * @sizeOf(kn.Row)), .picks = try buf(e.device, R * 4), .conf = try buf(e.device, R * 4), .idx = try buf(e.device, R * 4) };
            for (p.conf.slice(f32, R)) |*v| v.* = 1.0;
        }
        e.xs = try buf(e.device, (2 * R + @as(usize, streams)) * e.m.c.hidden * 4);
        e.words = .empty;
        e.snaps = .empty;
        e.resident = null;
        e.drafter = null;
        e.draft_gpu_ms = 0;
        if (e.pair) |p| try p.ready();
        e.load_seconds = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
        return e;
    }

    fn buf(device: mtl.Device, n: usize) !mtl.Buffer {
        return device.buffer(n, mtl.ResourceOptions.shared);
    }

    /// Attaches a standalone DFlash2 speculative block-diffusion drafter (`bf16=false` uses fast Q4_g32).
    pub fn attachDrafter(e: *Engine, dir: []const u8, bf16: bool) !void {
        if (e.pair != null) return error.UnsupportedDFlash2Pair;
        if (e.drafter) |old| {
            e.m.bytes -= old.bytes; // the replaced drafter's bytes leave the model's count with its buffers
            old.deinit();
        }
        e.drafter = null;
        try e.m.initDraftHeadFor(e.queue, !bf16);
        const d = try df2.Drafter.load(e.gpa, e.io, e.device, e.queue, dir, &e.m.c, @intCast(e.slots.len), bf16);
        e.drafter = d;
        e.m.bytes += d.bytes;
    }

    pub fn deinit(e: *Engine) void {
        snap.deinit(e);
        @import("residency.zig").drop(e);
        if (e.drafter) |d| d.deinit();
        if (e.pair) |p| p.deinit();
        for (e.slots) |*s| s.prompt.deinit(e.gpa);
        e.m.deinit();
        e.s.deinit();
        e.q.deinit();
        for (e.pass) |p| inline for (.{ p.ids, p.rows, p.picks, p.conf, p.idx }) |b| b.deinit();
        e.xs.deinit();
        e.words.deinit(e.gpa);
        e.queue.deinit();
        e.device.deinit();
        e.gpa.destroy(e);
    }

    pub fn rank(e: *const Engine) u32 {
        return if (e.pair) |p| p.rank else 0;
    }
    pub fn hasMtp(e: *const Engine) bool {
        return e.m.mtp != null;
    }

    fn u32s(b: mtl.Buffer, n: usize) []u32 {
        return b.slice(u32, n);
    }

    /// A scratch whose rows table is pass `i`'s.
    fn scratch(e: *const Engine, i: usize) gpu.Scratch {
        var s = e.s;
        s.rows = e.pass[i].rows;
        return s;
    }

    fn setRow(e: *Engine, i: usize, r: usize, slot: u32, pos: u32) void {
        e.pass[i].rows.slice(kn.Row, R)[r] = .{ .slot = slot, .pos = pos, .list = @intCast(r * e.m.c.i_topk) };
    }

    fn finish(e: *Engine, cb: mtl.CommandBuffer) !void {
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("glm_dsa: GPU command failed: {s}", .{msg});
            return error.GpuFailure;
        }
        if (e.pair) |p| if (p.gaveUp() != 0 or p.failed.load(.acquire)) return error.PairLinkFailed;
        e.gpu_ms = (cb.gpuEnd() - cb.gpuStart()) * 1000;
    }

    /// A fresh stream in slot `i` with its prompt.
    pub fn begin(e: *Engine, i: u32, prompt: []const u32) !void {
        if (i >= e.slots.len or prompt.len == 0 or prompt.len + max_depth + R + 1 > e.context) return error.ContextFull;
        const s = &e.slots[i];
        s.used = true;
        s.len = 0;
        s.open = 0;
        s.held_n = 0;
        s.prompt.clearRetainingCapacity();
        try s.prompt.appendSlice(e.gpa, prompt);
        if (e.drafter) |d| d.resetSlot(i);
    }

    /// Prompt rows [at, at + n) of slot i (a prompt window) into its caches and the head's; the first token at the end.
    pub fn chunk(e: *Engine, i: u32, at: u32, n: u32, every: bool) !?u32 {
        if (i >= e.slots.len) return error.ChunkOutOfStep;
        const s = &e.slots[i];
        if (!s.used or s.open > 0 or at != s.len or n == 0 or n > gpu.prompt_rows or at + n > s.prompt.items.len) return error.ChunkOutOfStep;
        const hid = e.m.c.hidden;
        const last = at + n == s.prompt.items.len;
        const toks = s.prompt.items;
        const q = &e.q;
        @memcpy(u32s(q.ids, n), toks[at..][0..n]);
        for (q.rows.slice(kn.Row, n), 0..) |*row, r| row.* = .{ .slot = i, .pos = at + @as(u32, @intCast(r)), .list = @intCast(r * e.m.c.i_topk) };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = e.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        const s0 = e.scratch(0);
        e.m.tap = if (e.drafter) |d| d.tapSink(i) else null;
        defer e.m.tap = null;
        try pw.backbone(&e.m, &s0, q, enc, n, at);
        var k: u32 = if (every) 0 else n - 1;
        while (k < n and (last or every)) : (k += R) {
            const rows = @min(R, n - k);
            try e.m.pick(enc, .{ .buf = q.x, .off = @as(usize, k) * hid * 4 }, rows, .{ .buf = q.picks, .off = @as(usize, k) * 4 });
        }
        if (e.hasMtp()) {
            // the head's rows: the one before this chunk (the slot's xs row), then all but the last
            const carry: u32 = @intFromBool(at > 0);
            const mr = carry + n - 1;
            for (0..mr) |r| {
                const pos: u32 = at - carry + @as(u32, @intCast(r));
                u32s(q.ids_mtp, gpu.prompt_rows)[r] = toks[pos + 1];
                q.rows_mtp.slice(kn.Row, gpu.prompt_rows)[r] = .{ .slot = i, .pos = pos, .list = @intCast(r * e.m.c.i_topk) };
            }
            u32s(e.pass[1].idx, 1)[0] = 2 * R + i;
            if (carry == 1) kn.gather(&e.m.K.k, enc, .{ .buf = e.xs }, .{ .buf = e.pass[1].idx }, hid, hid, hid, .{ .buf = e.m.head.prev }, 1);
            if (n > 1) kn.gather(&e.m.K.k, enc, .{ .buf = q.x }, .{ .buf = q.idx }, hid, hid, hid, .{ .buf = e.m.head.prev, .off = @as(usize, carry) * hid * 4 }, n - 1);
            enc.barrier();
            u32s(e.pass[3].idx, 1)[0] = n - 1;
            kn.gather(&e.m.K.k, enc, .{ .buf = q.x }, .{ .buf = e.pass[3].idx }, hid, hid, hid, .{ .buf = e.xs, .off = (2 * R + @as(usize, i)) * hid * 4 }, 1);
            enc.barrier();
            if (mr > 0) try pw.draft(&e.m, &s0, q, enc, mr, at - carry);
        }
        enc.end();
        try e.finish(cb);
        s.len = at + n;
        return if (last) u32s(q.picks, n)[n - 1] else null;
    }

    /// One forward over every window's rows: each row's next token into `out` (rows in window order).
    pub fn window(e: *Engine, wins: []const Win, out: []u32) !void {
        var rows: u32 = 0;
        var top: u32 = 0;
        for (wins) |w| {
            if (w.slot >= e.slots.len) return error.WindowOutOfStep;
            const s = &e.slots[w.slot];
            if (s.open > 0) settle(s, s.open);
            if (!s.used or w.tokens.len == 0 or s.len + w.tokens.len + max_depth + 1 > e.context) return error.WindowOutOfStep;
            if (rows + w.tokens.len > R) return error.WindowOutOfStep;
            s.win_row = rows;
            s.open = @intCast(w.tokens.len);
            s.kept = 0;
            s.held_n = 0;
            for (w.tokens, 0..) |t, j| {
                u32s(e.pass[0].ids, R)[rows] = t;
                e.setRow(0, rows, w.slot, s.len + @as(u32, @intCast(j)));
                top = @max(top, s.len + @as(u32, @intCast(j)));
                rows += 1;
            }
        }
        if (out.len < rows) return error.WindowOutOfStep;
        const hid = e.m.c.hidden;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = e.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        const s0 = e.scratch(0);
        e.m.tap = if (e.drafter) |d| d.tapSink(wins[0].slot) else null;
        defer e.m.tap = null;
        try e.m.backbone(&s0, enc, rows, top, .{ .buf = e.pass[0].ids });
        try e.m.pick(enc, .{ .buf = s0.x }, rows, .{ .buf = e.pass[0].picks });
        for (u32s(e.pass[2].idx, rows), 0..) |*x, r| x.* = @intCast(r);
        kn.gather(&e.m.K.k, enc, .{ .buf = s0.x }, .{ .buf = e.pass[2].idx }, hid, hid, hid, .{ .buf = e.xs }, rows);
        enc.end();
        try e.finish(cb);
        @memcpy(out[0..rows], u32s(e.pass[0].picks, rows));
    }

    fn settle(s: *Slot, kept: u32) void {
        s.len += kept;
        s.kept = kept;
        s.open = 0;
    }

    /// The cache length the lane core counts: a window no keep settled yet counts whole.
    pub fn cacheLen(e: *const Engine, i: u32) u32 {
        return e.slots[i].len + e.slots[i].open;
    }

    /// The first `kept` rows of slot i's last window stay in its caches (a draft may have settled them already).
    pub fn keep(e: *Engine, i: u32, kept: u32) !void {
        if (i >= e.slots.len) return error.KeepOutOfStep;
        const s = &e.slots[i];
        if (!s.used or kept == 0) return error.KeepOutOfStep;
        if (s.open > 0) {
            if (kept > s.open) return error.KeepOutOfStep;
            settle(s, kept);
        } else if (kept != s.kept) return error.KeepOutOfStep;
    }

    /// Each request's rows into the MTP or DFlash2 head's caches, then its drafts (held, read with `held`).
    pub fn draft(e: *Engine, reqs: []const Draft) !void {
        if (e.drafter != null) return e.draftDflash2(reqs);
        if (!e.hasMtp()) return error.NoMtpHead;
        if (reqs.len == 0 or reqs.len > R) return error.DraftOutOfStep;
        var rows: u32 = 0;
        var depth: u32 = 0;
        var ends: [R]u32 = undefined;
        var top: u32 = 0;
        for (reqs, 0..) |q, k| {
            if (q.slot >= e.slots.len) return error.DraftOutOfStep;
            const s = &e.slots[q.slot];
            const n: u32 = @intCast(q.follow.len);
            if (!s.used or q.depth > max_depth or n == 0 or rows + n > R) return error.DraftOutOfStep;
            if (q.prompt and (n != 1 or s.open > 0 or s.len != s.prompt.items.len)) return error.DraftOutOfStep;
            if (!q.prompt and s.open > 0) {
                if (n > s.open) return error.DraftOutOfStep;
                settle(s, n);
            } else if (!q.prompt and n != s.kept) return error.DraftOutOfStep;
            for (q.follow, 0..) |t, j| {
                const pos = s.len - n + @as(u32, @intCast(j));
                u32s(e.pass[1].idx, R)[rows] = if (q.prompt) 2 * R + q.slot else s.win_row + @as(u32, @intCast(j));
                u32s(e.pass[1].ids, R)[rows] = t;
                e.setRow(1, rows, q.slot, pos);
                top = @max(top, pos);
                rows += 1;
            }
            ends[k] = rows - 1;
            depth = @max(depth, q.depth);
            if (s.len + max_depth + 1 > e.context) return error.ContextFull;
        }
        const hid = e.m.c.hidden;
        const nq: u32 = @intCast(reqs.len);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = e.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        kn.gather(&e.m.K.k, enc, .{ .buf = e.xs }, .{ .buf = e.pass[1].idx }, hid, hid, hid, .{ .buf = e.m.head.prev }, rows);
        enc.barrier();
        const s1 = e.scratch(1);
        try e.m.draft(&s1, enc, rows, top, .{ .buf = e.pass[1].ids }, .{ .buf = e.m.head.prev });
        if (depth > 0) {
            if (nq == 1) {
                const last_r: usize = rows - 1;
                try e.m.pickDraftConf(enc, .{ .buf = s1.x, .off = last_r * hid * 4 }, 1, .{ .buf = e.pass[1].picks, .off = last_r * 4 }, .{ .buf = e.pass[1].conf, .off = last_r * 4 });
            } else {
                try e.m.pickDraftConf(enc, .{ .buf = s1.x }, rows, .{ .buf = e.pass[1].picks }, .{ .buf = e.pass[1].conf });
            }
        }
        var d: u32 = 2;
        while (d <= depth) : (d += 1) {
            const p = &e.pass[d];
            const prev = &e.pass[d - 1];
            for (reqs, 0..) |q, k| {
                u32s(p.idx, R)[k] = if (d == 2) ends[k] else @intCast(k);
                e.setRow(d, k, q.slot, e.slots[q.slot].len - 1 + d - 1);
            }
            kn.gather(&e.m.K.k, enc, .{ .buf = prev.picks }, .{ .buf = p.idx }, 1, 1, 1, .{ .buf = p.ids }, nq);
            kn.gather(&e.m.K.k, enc, .{ .buf = s1.h }, .{ .buf = p.idx }, hid, hid, hid, .{ .buf = e.m.head.prev }, nq);
            enc.barrier();
            const sd = e.scratch(d);
            try e.m.draft(&sd, enc, nq, top + d - 1, .{ .buf = p.ids }, .{ .buf = e.m.head.prev });
            try e.m.pickDraftConf(enc, .{ .buf = sd.x }, nq, .{ .buf = p.picks }, .{ .buf = p.conf });
        }
        enc.end();
        try e.finish(cb);
        e.draft_gpu_ms = e.gpu_ms;
        for (reqs, 0..) |q, k| {
            const s = &e.slots[q.slot];
            s.held_n = q.depth;
            for (0..q.depth) |j| {
                s.held[j] = if (j == 0) u32s(e.pass[1].picks, R)[ends[k]] else u32s(e.pass[j + 1].picks, R)[k];
                s.held_conf[j] = if (j == 0) e.pass[1].conf.slice(f32, R)[ends[k]] else e.pass[j + 1].conf.slice(f32, R)[k];
            }
        }
    }

    fn draftDflash2(e: *Engine, reqs: []const Draft) !void {
        const d = e.drafter orelse return error.NoMtpHead;
        if (reqs.len == 0 or reqs.len > R) return error.DraftOutOfStep;
        const v = &e.m.vocab;
        if (!v.embed_bf16) return error.UnsupportedDFlash2Embed;
        const embed_ref = v.k.at(v.embed_fp8);
        const head_bf16: ?Ref = if (v.head_bf16) v.k.at(v.head_w) else null;
        var total_ms: f64 = 0;
        for (reqs) |q| {
            if (q.slot >= e.slots.len) return error.DraftOutOfStep;
            const s = &e.slots[q.slot];
            const n: u32 = @intCast(q.follow.len);
            if (!s.used or q.depth > max_depth or n == 0) return error.DraftOutOfStep;
            if (q.prompt and (n != 1 or s.open > 0 or s.len != s.prompt.items.len)) return error.DraftOutOfStep;
            if (!q.prompt and s.open > 0) {
                if (n > s.open) return error.DraftOutOfStep;
                settle(s, n);
            } else if (!q.prompt and n != s.kept) return error.DraftOutOfStep;
            if (s.len + max_depth + 1 > e.context) return error.ContextFull;
            const take_d = @min(q.depth, d.c.block - 1);
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = e.queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            if (q.prompt) {
                d.encodeAbsorbPrompt(enc, q.slot, s.len);
            } else {
                d.encodeAbsorbWin(enc, q.slot, s.win_row, s.len - n, n);
            }
            if (take_d > 0) {
                try d.encodeDraftBlock(enc, q.slot, embed_ref, v.draft_q4, v.draft_sc, head_bf16, q.follow[n - 1]);
            }
            enc.end();
            try e.finish(cb);
            total_ms += e.gpu_ms;
            s.held_n = take_d;
            if (take_d > 0) {
                const seq = d.seq.slice(u32, 16);
                const conf = d.conf.slice(f32, 16);
                for (0..take_d) |j| {
                    if (seq[1 + j] >= e.m.c.vocab) return error.DraftNonfinite;
                    s.held[j] = seq[1 + j];
                    s.held_conf[j] = conf[j];
                }
            }
        }
        e.draft_gpu_ms = total_ms;
    }

    /// The last chunk's picks (with `every`).
    pub fn picks(e: *const Engine, n: usize) []const u32 {
        return u32s(e.q.picks, n);
    }

    pub fn held(e: *const Engine, i: u32) []const u32 {
        const s = &e.slots[i];
        return s.held[0..s.held_n];
    }

    pub fn heldConf(e: *const Engine, i: u32) []const f32 {
        const s = &e.slots[i];
        return s.held_conf[0..s.held_n];
    }

    pub fn release(e: *Engine, i: u32) void {
        if (i < e.slots.len) e.slots[i].used = false;
    }
};
