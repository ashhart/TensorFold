//! Nanbeige4.3-3B on Gen12LP (no DPAS): the INT4 release packed on the device, two passes, KV slot pass * 22 + layer.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const c = core.nanbeige43;
const inventory = @import("inventory.zig");

const rt = xpu.rt;
const tiles = xpu.attn_tiles;
const pq = core.quant.pack_quantized;
const Buf = rt.Buffer;

const H: u32 = c.hidden;
const FF: u32 = c.intermediate;
const V: u32 = c.vocab;
const NQ: u32 = c.heads;
const NKV: u32 = c.kv_heads;
const HD: u32 = c.head_dim;
const QKV: u32 = c.q_width + 2 * c.kv_width;
const L: u32 = c.physical_layers;
/// KV slots a stream: one a layer visit.
pub const visits: u32 = L * c.passes;
const chunk: u32 = 128; // keys a split-K work-group scans
const argmax_parts: u32 = 64;
const slot_bytes: usize = NKV * HD * 2;
const scale: f32 = 1.0 / @sqrt(@as(f32, HD));

/// Rows of a verified window at most (all streams' rows of a shared forward), and streams a shared forward takes.
pub const window_rows: u32 = 16;
pub const max_streams: u32 = 8;
/// The context this backend is qualified at (refused above it by name, before the device opens).
pub const context_limit: u32 = 2048;

/// The author's eager CPU rotary frequencies at the pinned revision, as the CUDA recipe reads them.
const inv_freq = c.inv_freq;

pub const Kind = enum(u2) { w4, w8 };
/// A packed projection: codes, scales and (int4) zero points on the device; [n outputs, k inputs].
pub const Proj = struct { kind: Kind, w: Buf, s: Buf, z: Buf, n: u32, k: u32 };
pub const Layer = struct { ln1: Buf, ln2: Buf, p: [inventory.projections.len]Proj };

/// A test-only fault, so the gates that should catch it can be seen to: pass 2 on pass 1's KV, or no boundary norm.
pub const Plant = enum { none, shared_kv, skipped_norm };

const Kernels = struct {
    mv: [2]rt.Kernel,
    gemm: [2]rt.Kernel,
    mv_head: rt.Kernel,
    gemm_head: rt.Kernel,
    add: rt.Kernel,
    rms: rt.Kernel,
    rope: rt.Kernel,
    part: rt.Kernel,
    merge: rt.Kernel,
    swiglu: rt.Kernel,
    am_part: rt.Kernel,
    am_fin: rt.Kernel,
};

/// One stream: K and V of every visit, `stride` positions a slot, and its position.
pub const Seq = struct {
    k: Buf,
    v: Buf,
    stride: u32,
    pos: u32 = 0,
    /// The last verified window still to keep: its first position and rows (0: none).
    win_start: u32 = 0,
    win_rows: u32 = 0,
    /// The engine's slot for this stream (0 is the engine's own).
    slot: u32 = 0,
};

/// A stream's rows in one forward, at the stream's own position.
pub const Seg = struct { q: *Seq, ids: []const u32 };
/// What a forward leaves: nothing, the last row's logits and argmax, or every row's.
pub const Out = enum { none, last, rows };
/// A kept prompt state: the first `at` positions of every visit's K and V, in one buffer.
pub const Snap = struct { at: u32, buf: Buf };

/// Called with a window's rows of the residual after each visit (0 .. 43) and of the final norm (-1), bf16 [n][H].
pub const Hook = struct { ctx: *anyopaque, f: *const fn (ctx: *anyopaque, visit: i32, rows: []const u16) void };

const Scratch = struct { x: Buf, xn: Buf, d: Buf, qkv: Buf, q: Buf, gate: Buf, att: Buf, a: Buf, b: Buf, act: Buf, po: Buf, pm: Buf, pl: Buf, logits: Buf, am_scratch: Buf, am_out: Buf };

fn addr(b: Buf) u64 {
    return @intFromPtr(b.ptr.?);
}

/// `b` from byte `off` on.
fn from(b: Buf, off: usize) Buf {
    return .{ .rt = b.rt, .ptr = @ptrFromInt(@intFromPtr(b.ptr.?) + off), .len = b.len - off };
}

fn run(k: *rt.Kernel, groups: [3]u32, a: anytype) !void {
    inline for (a, 0..) |v, i| {
        const T = @TypeOf(v);
        if (T == Buf) {
            try k.setBuffer(i, v);
        } else if (T == f32) {
            try k.setF32(i, v);
        } else try k.setU32(i, @as(u32, v));
    }
    try k.launch(groups);
}

/// The checkpoint's projections as this backend reads them: the release's int4 g32 asymmetric and int8 g128 symmetric.
pub fn kindOf(p: inventory.Projection) error{NanbeigeXpuFormat}!Kind {
    const h = switch (p) {
        .stored => return error.NanbeigeXpuFormat,
        .packed_int => |h| h,
    };
    if (h.scheme.eql(pq.int4_g32_asym)) return .w4;
    if (h.scheme.eql(pq.int8_g128_sym)) return .w8;
    return error.NanbeigeXpuFormat;
}

/// Device bytes of a stream's KV at `slots` positions a visit.
pub fn seqBytes(slots: u32) u64 {
    return 2 * @as(u64, visits) * slots * slot_bytes;
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    r: *rt.Runtime,
    layers: [L]Layer = undefined,
    embed: Buf = undefined,
    norm_f: Buf = undefined,
    head: Buf = undefined,
    inv: Buf = undefined,
    k: Kernels = undefined,
    s: Scratch = undefined,
    host_rows: []u16 = &.{},
    cap: u32,
    max_rows: u32,
    logit_rows: u32,
    maxc: u32,
    pos: u32 = 0,
    /// Device bytes of the weights and scratch this model allocated.
    device_bytes: u64 = 0,
    seq: *Seq = undefined,
    own: *Seq = undefined,
    plant: Plant = .none,

    fn put(m: *Model, bytes: []const u8) !Buf {
        const b = try m.r.alloc(@max(bytes.len, 4));
        m.device_bytes += b.len;
        var off: usize = 0;
        while (off < bytes.len) : (off += 64 << 20) {
            const n = @min(bytes.len - off, 64 << 20);
            try m.r.upload(from(b, off), bytes[off..][0..n]);
            try m.r.sync();
        }
        return b;
    }

    fn empty(m: *Model, bytes: usize) !Buf {
        const b = try m.r.alloc(@max(bytes, 4));
        m.device_bytes += b.len;
        return b;
    }

    /// The INT4 release in `dir`, checked before any device byte; `cap` positions, `max_rows` and `logit_rows` rows.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, r: *rt.Runtime, dir: []const u8, cap: u32, max_rows: u32, logit_rows: u32) !Model {
        if (max_rows == 0 or max_rows > 256 or cap < max_rows or logit_rows < window_rows or logit_rows > max_rows) return error.Invalid;
        if (cap > context_limit) return error.NanbeigeContext;
        var storage = try c.readStorage(gpa, io, dir);
        defer storage.deinit();
        if (storage != .pack_quantized) return error.NanbeigeXpuFormat;
        var ck = try core.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();
        const src = try inventory.Source.inspect(&ck, &storage);
        var kinds: [L][inventory.projections.len]Kind = undefined;
        for (&kinds, src.layers) |*ks, ps| for (ks, ps) |*kd, p| {
            kd.* = try kindOf(p);
        };
        if (!xpu.kernels.available) return error.BuiltWithoutKernels;
        var m: Model = .{ .gpa = gpa, .r = r, .cap = cap, .max_rows = max_rows, .logit_rows = logit_rows, .maxc = (cap + chunk - 1) / chunk };
        var nm = try r.module(xpu.kernels.nanbeige43);
        var gm = try r.module(xpu.kernels.lfm3_gq6);
        var am = try r.module(xpu.kernels.attn);
        var glue = try r.module(xpu.kernels.glue);
        m.k = .{
            .mv = .{ try nm.kernel("nb_mv_w4", .{ 64, 1, 1 }), try nm.kernel("nb_mv_w8", .{ 64, 1, 1 }) },
            .gemm = .{ try nm.kernel("nb_gemm_w4", .{ 16, 16, 1 }), try nm.kernel("nb_gemm_w8", .{ 16, 16, 1 }) },
            .mv_head = try nm.kernel("nb_mv_head", .{ 64, 1, 1 }),
            .gemm_head = try nm.kernel("nb_gemm_head", .{ 16, 16, 1 }),
            .add = try glue.kernel("add_bf16", .{ 256, 1, 1 }),
            .rms = try gm.kernel("lfm3_rmsnorm", .{ 256, 1, 1 }),
            .rope = try nm.kernel("nb_rope_store", .{ 64, 1, 1 }),
            .part = try gm.kernel("lfm3_attn_partial", .{ 16 * NQ / NKV, 1, 1 }),
            .merge = try gm.kernel("lfm3_attn_merge_gate", .{ 16, 1, 1 }),
            .swiglu = try gm.kernel("lfm3_swiglu", .{ 64, 1, 1 }),
            .am_part = try am.kernel("argmax_partial", .{ 256, 1, 1 }),
            .am_fin = try am.kernel("argmax_final", .{ 256, 1, 1 }),
        };
        m.embed = try m.put(src.embed.bytes);
        m.norm_f = try m.put(src.norm.bytes);
        m.head = try m.put(src.head.bytes);
        for (&m.layers, src.norms, src.layers, kinds) |*ly, norms, ps, ks| {
            ly.ln1 = try m.put(norms[0].bytes);
            ly.ln2 = try m.put(norms[1].bytes);
            for (&ly.p, ps, ks) |*out, p, kd| {
                const h = p.packed_int;
                const w = try m.put(h.codes);
                const sc = try m.put(h.scales);
                out.* = .{ .kind = kd, .w = w, .s = sc, .z = if (kd == .w4) try m.put(h.zeros) else sc, .n = @intCast(h.n), .k = @intCast(h.k) };
            }
            ck.release(); // the uploaded pages out of the page cache, a layer at a time
        }
        m.inv = try m.put(std.mem.sliceAsBytes(&inv_freq));
        const w: usize = max_rows;
        const sr = tiles.scratchRows(w, NQ, m.maxc, HD);
        m.s = .{
            .x = try m.empty(w * H * 2),
            .xn = try m.empty(w * H * 2),
            .d = try m.empty(w * H * 2),
            .qkv = try m.empty(w * QKV * 2),
            .q = try m.empty(w * NQ * HD * 2),
            .gate = try m.empty(w * NQ * 2),
            .att = try m.empty(w * NQ * HD * 2),
            .a = try m.empty(w * FF * 2),
            .b = try m.empty(w * FF * 2),
            .act = try m.empty(w * FF * 2),
            .po = try m.empty(sr * NQ * m.maxc * HD * 4),
            .pm = try m.empty(sr * NQ * m.maxc * 4),
            .pl = try m.empty(sr * NQ * m.maxc * 4),
            .logits = try m.empty(@as(usize, logit_rows) * V * 4),
            .am_scratch = try m.empty(@as(usize, logit_rows) * argmax_parts * 8),
            .am_out = try m.empty(@as(usize, logit_rows) * 4),
        };
        m.host_rows = try gpa.alloc(u16, w * H);
        // no output gate: bf16 +inf, whose sigmoid is exactly 1, so the gated merge's rounding is the plain one's
        @memset(m.host_rows[0 .. w * NQ], 0x7f80);
        try r.upload(m.s.gate, std.mem.sliceAsBytes(m.host_rows[0 .. w * NQ]));
        try r.sync();
        m.own = try m.newSeq();
        m.seq = m.own;
        return m;
    }

    pub fn newSeq(m: *Model) !*Seq {
        return m.newSeqSlots(m.cap);
    }

    /// A stream that never passes position `slots`: KV for that many positions a visit.
    pub fn newSeqSlots(m: *Model, slots: u32) !*Seq {
        const q = try m.gpa.create(Seq);
        errdefer m.gpa.destroy(q);
        const half = seqBytes(slots) / 2;
        var k = try m.r.alloc(half);
        errdefer k.free();
        q.* = .{ .k = k, .v = try m.r.alloc(half), .stride = slots };
        return q;
    }

    pub fn freeSeq(m: *Model, q: *Seq) void {
        if (q == m.seq) { // `own` bound again with its own position, not the freed stream's
            m.seq = m.own;
            m.pos = m.own.pos;
        }
        q.k.free();
        q.v.free();
        m.gpa.destroy(q);
    }

    /// Makes `q` the stream the next forwards read and write.
    pub fn bind(m: *Model, q: *Seq) void {
        m.seq.pos = m.pos;
        m.seq = q;
        m.pos = q.pos;
    }

    /// The bound stream back to position 0 (its slots are only read once written).
    pub fn reset(m: *Model) void {
        m.pos = 0;
        m.seq.win_rows = 0;
    }

    /// Visit `v`'s slot of the stream's K (or V), at position 0.
    fn slot(q: *const Seq, kv: Buf, v: u32) Buf {
        return from(kv, @as(usize, v) * q.stride * slot_bytes);
    }

    pub fn snapBytes(_: *const Model, at: u32) u64 {
        return seqBytes(at);
    }

    fn snapCopy(m: *Model, sn: *const Snap, save: bool) !void {
        const bytes = @as(usize, sn.at) * slot_bytes;
        if (bytes == 0) return;
        for (0..visits) |v| for ([_]Buf{ m.seq.k, m.seq.v }, 0..) |kv, i| {
            const kept = from(sn.buf, (2 * v + i) * bytes);
            const live = slot(m.seq, kv, @intCast(v));
            if (save) try m.r.copy(kept, live, bytes) else try m.r.copy(live, kept, bytes);
        };
        try m.r.sync();
    }

    /// The bound stream's state at its position, kept.
    pub fn snapSave(m: *Model) !*Snap {
        const sn = try m.gpa.create(Snap);
        errdefer m.gpa.destroy(sn);
        var buf = try m.r.alloc(@intCast(@max(m.snapBytes(m.pos), 4)));
        errdefer {
            m.r.sync() catch {}; // no queued copy may outlive the buffer
            buf.free();
        }
        sn.* = .{ .at = m.pos, .buf = buf };
        try m.snapCopy(sn, true);
        return sn;
    }

    /// The bound stream continues from a kept state.
    pub fn snapRestore(m: *Model, sn: *const Snap) !void {
        if (sn.at > m.seq.stride) return error.ContextFull;
        m.seq.pos = sn.at;
        m.seq.win_rows = 0;
        m.pos = sn.at;
        try m.snapCopy(sn, false);
    }

    pub fn snapDrop(m: *Model, sn: *Snap) void {
        sn.buf.free();
        m.gpa.destroy(sn);
    }

    /// y[r * ldy + y_off + o] = x[r] . W[o] for `rows` rows: the one-row kernel or the window's, the same bits.
    fn proj(m: *Model, p: Proj, x: Buf, y: Buf, rows: u32, ldy: u32, y_off: u32) !void {
        const i = @backingInt(p.kind);
        if (rows == 1) return run(&m.k.mv[i], .{ (p.n + 15) / 16, 1, 1 }, .{ p.w, p.s, p.z, x, y, p.k, p.n, rows, ldy, y_off });
        try run(&m.k.gemm[i], .{ (p.n + 63) / 64, (rows + 63) / 64, 1 }, .{ p.w, p.s, p.z, x, y, p.k, p.n, rows, ldy, y_off });
    }

    /// x = bf16(x + d) (when `add`), then y = RMSNorm(x, w) for n rows; y may be x.
    fn norm(m: *Model, add: bool, w: Buf, y: Buf, n: u32) !void {
        if (add) try run(&m.k.add, .{ (n * H + 255) / 256, 1, 1 }, .{ m.s.x, m.s.d, n * H });
        try run(&m.k.rms, .{ n, 1, 1 }, .{ m.s.x, w, y, H, c.eps });
    }

    fn hook(m: *Model, h: ?Hook, at: i32, b: Buf, n: u32) !void {
        const k = h orelse return;
        const rows = m.host_rows[0 .. n * H];
        try m.r.sync();
        try m.r.download(std.mem.sliceAsBytes(rows), b);
        try m.r.sync();
        k.f(k.ctx, at, rows);
    }

    /// One visit of every segment's rows: attention on each stream's own slot, then the MLP.
    fn visit(m: *Model, v: u32, segs: []const Seg, n: u32) !void {
        const s = &m.s;
        const ly = &m.layers[v % L];
        const at = if (m.plant == .shared_kv) v % L else v;
        try m.proj(ly.p[0], s.xn, s.qkv, n, QKV, 0);
        try m.proj(ly.p[1], s.xn, s.qkv, n, QKV, NQ * HD);
        try m.proj(ly.p[2], s.xn, s.qkv, n, QKV, (NQ + NKV) * HD);
        var r0: u32 = 0;
        for (segs) |g| {
            const k: u32 = @intCast(g.ids.len);
            const kc = slot(g.q, g.q.k, at);
            const vc = slot(g.q, g.q.v, at);
            const q = from(s.q, r0 * NQ * HD * 2);
            try run(&m.k.rope, .{ NQ + NKV + NKV * HD / 64, k, 1 }, .{ from(s.qkv, r0 * QKV * 2), QKV, q, kc, vc, m.inv, NQ, NKV, g.q.pos });
            const pair: tiles.Pair = .{ .r = m.r, .part = &m.k.part, .merge = &m.k.merge, .kc = addr(kc), .vc = addr(vc), .po = addr(s.po), .pm = addr(s.pm), .pl = addr(s.pl), .nq = NQ, .nkv = NKV, .head_dim = HD, .chunk = chunk, .ring = g.q.stride, .window = 0, .maxc = m.maxc, .scale = scale };
            try pair.attention(.{ .q = addr(q), .gate = addr(from(s.gate, r0 * NQ * 2)), .out = addr(from(s.att, r0 * NQ * HD * 2)), .rows = k, .pos0 = g.q.pos });
            r0 += k;
        }
        try m.proj(ly.p[3], s.att, s.d, n, H, 0);
        try m.norm(true, ly.ln2, s.xn, n);
        try m.proj(ly.p[4], s.xn, s.a, n, FF, 0);
        try m.proj(ly.p[5], s.xn, s.b, n, FF, 0);
        try run(&m.k.swiglu, .{ (n * FF + 63) / 64, 1, 1 }, .{ s.a, s.b, s.act, n * FF });
        try m.proj(ly.p[6], s.act, s.d, n, H, 0);
    }

    /// The tokens as one window of the bound stream; `logits`: the last row's logits and argmax.
    pub fn forward(m: *Model, ids: []const u32, logits: bool, h: ?Hook) !void {
        try m.forwardSegs(&.{.{ .q = m.seq, .ids = ids }}, if (logits) .last else .none, false, h);
    }

    /// One forward over every segment's rows, each at its stream's position; `hist` marks a window to keep.
    pub fn forwardSegs(m: *Model, segs: []const Seg, out: Out, hist: bool, h: ?Hook) !void {
        var n: u32 = 0;
        m.seq.pos = m.pos;
        for (segs) |g| {
            if (g.ids.len == 0 or (hist and g.ids.len > window_rows)) return error.Invalid;
            if (g.q.pos + g.ids.len > g.q.stride) return error.ContextFull;
            for (g.ids) |id| if (id >= V) return error.InvalidNanbeigeToken;
            n += @intCast(g.ids.len);
        }
        if (n > m.max_rows or (out == .rows and n > m.logit_rows)) return error.Invalid;
        const s = &m.s;
        var row: usize = 0;
        for (segs) |g| for (g.ids) |id| { // a copy a row: the ids are queued as offsets, no host memory is read later
            try m.r.copy(from(s.x, row * H * 2), from(m.embed, @as(usize, id) * H * 2), H * 2);
            row += 1;
        };
        for (0..visits) |vi| {
            const v: u32 = @intCast(vi);
            const ln1 = m.layers[v % L].ln1;
            if (v == 0) {
                try m.norm(false, ln1, s.xn, n);
            } else if (v == L and m.plant != .skipped_norm) { // the pass boundary: x = norm(x + d), pass 2's input
                try m.norm(true, m.norm_f, s.x, n);
                try m.norm(false, ln1, s.xn, n);
            } else try m.norm(true, ln1, s.xn, n);
            try m.visit(v, segs, n);
            try m.hook(h, @intCast(v), s.x, n);
        }
        try m.norm(true, m.norm_f, s.xn, n);
        try m.hook(h, -1, s.xn, n);
        for (segs) |g| {
            if (hist) {
                g.q.win_start = g.q.pos;
                g.q.win_rows = @intCast(g.ids.len);
            }
            g.q.pos += @intCast(g.ids.len);
        }
        m.pos = m.seq.pos;
        const per = (V + argmax_parts - 1) / argmax_parts;
        switch (out) {
            .none => {},
            .last => {
                try run(&m.k.mv_head, .{ V / 16, 1, 1 }, .{ m.head, m.head, m.head, from(s.xn, (n - 1) * H * 2), s.logits, H, V, @as(u32, 1), V, @as(u32, 0) });
                try run(&m.k.am_part, .{ argmax_parts, 1, 1 }, .{ s.logits, s.am_scratch, V, per });
                try run(&m.k.am_fin, .{ 1, 1, 1 }, .{ s.am_scratch, s.am_out, argmax_parts });
            },
            .rows => {
                const k = if (n == 1) &m.k.mv_head else &m.k.gemm_head;
                const groups: [3]u32 = if (n == 1) .{ V / 16, 1, 1 } else .{ V / 64, (n + 63) / 64, 1 };
                try run(k, groups, .{ m.head, m.head, m.head, s.xn, s.logits, H, V, n, V, @as(u32, 0) });
                try run(&m.k.am_part, .{ argmax_parts, n, 1 }, .{ s.logits, s.am_scratch, V, per });
                try run(&m.k.am_fin, .{ n, 1, 1 }, .{ s.am_scratch, s.am_out, argmax_parts });
            },
        }
    }

    /// Keeps the first c rows of the bound stream's last verified window (later slots are rewritten before read).
    pub fn keepRows(m: *Model, c_: u32) !void {
        const q = m.seq;
        if (q.win_rows == 0) return;
        if (c_ > q.win_rows) return error.Invalid;
        m.pos = q.win_start + c_;
        q.win_rows = 0;
    }

    fn fetch(m: *Model, out: []u8, b: Buf) !void {
        try m.r.sync();
        try m.r.download(out, b);
        try m.r.sync();
    }

    /// The greedy tokens of the last forward's rows (Out.rows), in row order.
    pub fn rowTokens(m: *Model, out: []i32) !void {
        try m.fetch(std.mem.sliceAsBytes(out), m.s.am_out);
    }

    /// The logits of the last forward's rows (Out.rows), [rows][vocab].
    pub fn rowLogits(m: *Model, out: []f32) !void {
        try m.fetch(std.mem.sliceAsBytes(out), m.s.logits);
    }

    /// The greedy token of the last forward with logits.
    pub fn argmax(m: *Model) !u32 {
        var out: [1]i32 = undefined;
        try m.fetch(std.mem.sliceAsBytes(&out), m.s.am_out);
        return @intCast(out[0]);
    }

    pub fn fetchLogits(m: *Model, out: []f32) !void {
        try m.fetch(std.mem.sliceAsBytes(out[0..V]), m.s.logits);
    }

    /// A prompt in windows of max_rows from the bound stream's position; the last window leaves its logits.
    pub fn prefill(m: *Model, ids: []const u32, h: ?Hook) !void {
        var i: usize = 0;
        while (i < ids.len) {
            const n = @min(ids.len - i, m.max_rows);
            try m.forward(ids[i .. i + n], i + n == ids.len, h);
            i += n;
        }
    }
};

test "nanbeige xpu: other formats and contexts are refused by name before the runtime is touched" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    // `r` is never valid here: a load that reached the device would fault, not return these errors
    var r: rt.Runtime = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("config_fixture.json") });
    try std.testing.expectError(error.NanbeigeXpuFormat, Model.load(a, io, &r, dir, 2048, 128, 64));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("config_int4_fixture.json") });
    try std.testing.expectError(error.NanbeigeContext, Model.load(a, io, &r, dir, 4096, 128, 64));
    try std.testing.expectError(error.Invalid, Model.load(a, io, &r, dir, 2048, 128, 8));
    // the INT4 config admitted, the checkpoint read next: no shard here
    try std.testing.expectError(error.NoSafetensors, Model.load(a, io, &r, dir, 2048, 128, 64));
}

test "nanbeige xpu: the release's two schemes are read packed, any other projection storage is refused" {
    const host = pq.Host{ .scheme = pq.int4_g32_asym, .n = 8, .k = 32, .codes = &.{}, .scales = &.{} };
    try std.testing.expectEqual(Kind.w4, try kindOf(.{ .packed_int = host }));
    var w8 = host;
    w8.scheme = pq.int8_g128_sym;
    try std.testing.expectEqual(Kind.w8, try kindOf(.{ .packed_int = w8 }));
    var other = host;
    other.scheme = .{ .bits = 4, .group = 128, .symmetric = true };
    try std.testing.expectError(error.NanbeigeXpuFormat, kindOf(.{ .packed_int = other }));
    const t: core.safetensors.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = @splat(0), .bytes = &.{} };
    try std.testing.expectError(error.NanbeigeXpuFormat, kindOf(.{ .stored = t }));
}
