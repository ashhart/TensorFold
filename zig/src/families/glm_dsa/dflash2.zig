//! GLM-5.3 DFlash2 speculative block-diffusion drafter execution (absorb + 6-layer block + top-16 selector walk).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const cfg = @import("config.zig");
const gpu = @import("gpu.zig");
const kn = @import("kernels.zig");
const dw = @import("dflash2_weights.zig");
const Ref = kn.Ref;

pub const Config = dw.Config;
pub const max_layers = dw.max_layers;
pub const max_taps = dw.max_taps;
pub const max_block = dw.max_block;
const absorb_chunk: u32 = 256;

/// Target-side tap sink hooked into `Model.backbone` and `prompt.backbone`.
pub const TapSink = struct {
    ntaps: u32,
    taps: [max_taps]u32,
    hidden: u32,
    window: u32,
    tap_win: mtl.Buffer,
    tap_ring: mtl.Buffer,
    p_win: mtl.Pipeline,
    p_ring: mtl.Pipeline,

    pub fn index(t: *const TapSink, layer: usize) ?u32 {
        const li: u32 = @intCast(layer);
        for (0..t.ntaps) |i| if (t.taps[i] == li) return @intCast(i);
        return null;
    }

    pub fn captureWin(t: *const TapSink, e: mtl.ComputeEncoder, h: Ref, rows: u32, layer: usize) bool {
        const idx = t.index(layer) orelse return false;
        e.setPipeline(t.p_win);
        e.setBuffer(h.buf, h.off, 0);
        e.setValue([4]u32{ rows, t.hidden, t.ntaps, idx }, 1);
        e.setBuffer(t.tap_win, 0, 2);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
        return true;
    }

    pub fn captureRing(t: *const TapSink, e: mtl.ComputeEncoder, h: Ref, rows: u32, pos0: u32, layer: usize) bool {
        const idx = t.index(layer) orelse return false;
        const n = @min(rows, t.window);
        if (n == 0) return false;
        const skip = rows - n;
        const TapRingArgs = extern struct { rows: u32, hidden: u32, ntaps: u32, tap_idx: u32, pos0: u32, window: u32, pad0: u32 = 0, pad1: u32 = 0 };
        e.setPipeline(t.p_ring);
        e.setBuffer(h.buf, h.off + @as(usize, skip) * t.hidden * 4, 0);
        e.setValue(TapRingArgs{ .rows = n, .hidden = t.hidden, .ntaps = t.ntaps, .tap_idx = idx, .pos0 = pos0 + skip, .window = t.window }, 1);
        e.setBuffer(t.tap_ring, 0, 2);
        e.dispatchGroups(.{ .width = n }, .{ .width = 256 });
        return true;
    }
};

/// Each pipeline's field, its kernel, and whether it comes from the shared top-k library.
const pipe_kernels = .{
    .{ "tap_win", "df2_tap_win", false },                   .{ "tap_ring", "df2_tap_ring", false },
    .{ "embed", "df2_embed_bf16", false },                  .{ "quant_q4", "df2_quant_q4", false },
    .{ "q4_gemm", "df2_q4_gemm", false },                   .{ "bf16_gemm", "df2_bf16_gemm", false },
    .{ "rmsnorm", "df2_rmsnorm", false },                   .{ "conv2", "df2_conv2", false },
    .{ "conv2_resid_norm", "df2_conv2_resid_norm", false }, .{ "silu_mul", "df2_silu_mul", false },
    .{ "kv_append", "df2_kv_append", false },               .{ "qkv_prep", "df2_qkv_prep", false },
    .{ "attend", "df2_attend", false },                     .{ "attend_merge", "df2_attend_merge", false },
    .{ "topk", "glm_draft_topk", true },                    .{ "walk", "df2_walk", false },
};

const Pipes = struct {
    tap_win: mtl.Pipeline,
    tap_ring: mtl.Pipeline,
    embed: mtl.Pipeline,
    quant_q4: mtl.Pipeline,
    q4_gemm: mtl.Pipeline,
    bf16_gemm: mtl.Pipeline,
    rmsnorm: mtl.Pipeline,
    conv2: mtl.Pipeline,
    conv2_resid_norm: mtl.Pipeline,
    silu_mul: mtl.Pipeline,
    kv_append: mtl.Pipeline,
    qkv_prep: mtl.Pipeline,
    attend: mtl.Pipeline,
    attend_merge: mtl.Pipeline,
    topk: mtl.Pipeline,
    walk: mtl.Pipeline,

    fn load(device: mtl.Device) !Pipes {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const opts = mtl.CompileOptions.mlx();
        const lib = try mtl.Library.fromSource(device, sources.glm_dsa_dflash2, opts);
        defer lib.deinit();
        const tlib = try mtl.Library.fromSource(device, sources.glm_draft_topk, opts);
        defer tlib.deinit();
        var p: Pipes = undefined;
        var made: usize = 0;
        // a pipeline that fails to build releases the ones made before it
        errdefer inline for (pipe_kernels, 0..) |k, i| if (i < made) @field(p, k[0]).deinit();
        inline for (pipe_kernels) |k| {
            @field(p, k[0]) = try mtl.Pipeline.init(device, if (k[2]) tlib else lib, k[1], false);
            made += 1;
        }
        return p;
    }

    fn deinit(p: *Pipes) void {
        inline for (pipe_kernels) |k| @field(p, k[0]).deinit();
    }
};

/// Per-stream rolling DFlash2 KV caches and tap ring.
pub const SlotState = struct {
    rk: mtl.Buffer,
    rv: mtl.Buffer,
    tap_ring: mtl.Buffer,
    from: u32 = 0,
    end: u32 = 0,

    /// A stream's two key/value rings and tap ring: all three, or none kept.
    fn init(device: mtl.Device, kv_bytes: usize, tap_bytes: usize) !SlotState {
        const rk = try device.buffer(kv_bytes, mtl.ResourceOptions.private);
        errdefer rk.deinit();
        const rv = try device.buffer(kv_bytes, mtl.ResourceOptions.private);
        errdefer rv.deinit();
        return .{ .rk = rk, .rv = rv, .tap_ring = try device.buffer(tap_bytes, mtl.ResourceOptions.private) };
    }

    fn deinit(s: *SlotState) void {
        s.rk.deinit();
        s.rv.deinit();
        s.tap_ring.deinit();
    }
};

const NormArgs = extern struct { rows: u32, width: u32, pad0: u32 = 0, pad1: u32 = 0, eps: f32 };
const ConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, branch: u32, pad0: u32 = 0 };
const ConvNormArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, branch: u32, pad0: u32 = 0, eps: f32 };
const KvArgs = extern struct { rows: u32, layers: u32, kv_heads: u32, pos0: u32, ring: u32, stride_kv: u32, pad0: u32 = 0, pad1: u32 = 0, eps: f32, theta: f32 };
const PrepArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, pos0: u32, ring: u32, qkv_stride: u32, pad0: u32 = 0, pad1: u32 = 0, eps: f32, theta: f32 };
const AttnArgs = extern struct { rows: u32, pos0: u32, heads: u32, kv_heads: u32, blocks: u32, first: u32, hi: u32, window: u32, ring: u32, floor_pos: u32, scale: f32 };
const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };
const WalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, edge_w: f32 };

fn bindRefs(e: mtl.ComputeEncoder, start: usize, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, start + i);
}

fn ref(b: mtl.Buffer) Ref {
    return .{ .buf = b };
}

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    c: Config,
    bf16: bool,
    edge_w: f32 = 1.0,
    p: Pipes,
    w: dw.Weights,
    slots: []SlotState,
    tap_win: mtl.Buffer,
    ids: mtl.Buffer,
    resid: mtl.Buffer,
    x: mtl.Buffer,
    xc: mtl.Buffer,
    dyn: mtl.Buffer,
    qkv: mtl.Buffer,
    q: mtl.Buffer,
    attn: mtl.Buffer,
    y: mtl.Buffer,
    gu: mtl.Buffer,
    act: mtl.Buffer,
    logits: mtl.Buffer,
    hid: mtl.Buffer,
    topk_rows: mtl.Buffer,
    seq: mtl.Buffer,
    conf: mtl.Buffer,
    pm: mtl.Buffer,
    pl: mtl.Buffer,
    po: mtl.Buffer,
    fcx: mtl.Buffer,
    hctx: mtl.Buffer,
    kv: mtl.Buffer,
    bytes: u64 = 0,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, dir: []const u8, tc: *const cfg.Config, streams: u32, bf16: bool) !*Drafter {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(1 << 20));
        defer gpa.free(text);
        const c = try Config.parse(gpa, text);
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.gpa = gpa;
        d.device = device;
        d.c = c;
        d.bf16 = bf16;
        d.edge_w = 1.0;
        d.p = try Pipes.load(device);
        errdefer d.p.deinit();
        d.w = try dw.Weights.load(gpa, io, device, queue, d.p.quant_q4, dir, &c, tc, bf16);
        errdefer d.w.deinit();
        const qw = c.heads * c.head_dim;
        const kvw = c.kv_heads * c.head_dim;
        const dyn_w = 4 * (c.hidden / c.group);
        d.slots = try gpa.alloc(SlotState, streams);
        errdefer gpa.free(d.slots);
        const kv_bytes = @as(usize, c.layers) * c.ring() * kvw * 2;
        const tr_bytes = @as(usize, c.window) * c.ntaps * c.hidden * 2;
        var slots_made: usize = 0;
        errdefer for (d.slots[0..slots_made]) |*sl| sl.deinit();
        for (d.slots) |*sl| {
            sl.* = try SlotState.init(device, kv_bytes, tr_bytes);
            slots_made += 1;
        }
        const B: usize = c.block;
        const nblk: usize = c.ring() / 128 + 1;
        const priv = mtl.ResourceOptions.private;
        const sh = mtl.ResourceOptions.shared;
        const allocs = .{
            .{ &d.tap_win, @as(usize, gpu.max_rows) * c.ntaps * c.hidden * 2, priv }, .{ &d.ids, B * 4, sh },
            .{ &d.resid, B * c.hidden * 2, priv },                                    .{ &d.x, B * c.hidden * 2, priv },
            .{ &d.xc, B * c.hidden * 2, priv },                                       .{ &d.dyn, B * dyn_w * 2, priv },
            .{ &d.qkv, B * (qw + 2 * kvw) * 2, priv },                                .{ &d.q, B * qw * 2, priv },
            .{ &d.attn, B * qw * 2, priv },                                           .{ &d.y, B * c.hidden * 2, priv },
            .{ &d.gu, B * 2 * c.ffn * 2, priv },                                      .{ &d.act, B * c.ffn * 2, priv },
            .{ &d.logits, (B - 1) * c.vocab * 2, priv },                              .{ &d.hid, (B - 1) * c.rank * 2, priv },
            .{ &d.topk_rows, (B - 1) * 136, priv },                                   .{ &d.seq, 16 * 4, sh },
            .{ &d.conf, 16 * 4, sh },                                                 .{ &d.pm, @as(usize, c.heads) * B * nblk * 4, priv },
            .{ &d.pl, @as(usize, c.heads) * B * nblk * 4, priv },                     .{ &d.po, @as(usize, c.heads) * B * nblk * 128 * 4, priv },
            .{ &d.fcx, @as(usize, absorb_chunk) * c.hidden * 2, priv },               .{ &d.hctx, @as(usize, absorb_chunk) * c.hidden * 2, priv },
            .{ &d.kv, @as(usize, absorb_chunk) * c.layers * 2 * kvw * 2, priv },
        };
        var total: u64 = d.w.bytes;
        for (d.slots) |sl| total += sl.rk.length() + sl.rv.length() + sl.tap_ring.length();
        var allocs_made: usize = 0;
        // a scratch buffer that fails frees the scratch made before it, then the slots, weights and pipelines above
        errdefer inline for (allocs, 0..) |a, i| if (i < allocs_made) a[0].*.deinit();
        inline for (allocs) |a| {
            a[0].* = try device.buffer(a[1], a[2]);
            allocs_made += 1;
            total += a[0].*.length();
        }
        d.bytes = total;
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        d.w.deinit();
        for (d.slots) |*sl| sl.deinit();
        d.gpa.free(d.slots);
        inline for (.{ d.tap_win, d.ids, d.resid, d.x, d.xc, d.dyn, d.qkv, d.q, d.attn, d.y, d.gu, d.act, d.logits, d.hid, d.topk_rows, d.seq, d.conf, d.pm, d.pl, d.po, d.fcx, d.hctx, d.kv }) |b| b.deinit();
        d.p.deinit();
        d.gpa.destroy(d);
    }

    pub fn resetSlot(d: *Drafter, slot: u32) void {
        if (slot < d.slots.len) {
            d.slots[slot].from = 0;
            d.slots[slot].end = 0;
        }
    }

    pub fn tapSink(d: *const Drafter, slot: u32) TapSink {
        return .{ .ntaps = d.c.ntaps, .taps = d.c.taps, .hidden = d.c.hidden, .window = d.c.window, .tap_win = d.tap_win, .tap_ring = d.slots[slot].tap_ring, .p_win = d.p.tap_win, .p_ring = d.p.tap_ring };
    }

    fn project(d: *const Drafter, e: mtl.ComputeEncoder, l: *const dw.Linear, x: Ref, y: Ref, rows: u32) void {
        if (l.q4) |q4| {
            e.setPipeline(d.p.q4_gemm);
            bindRefs(e, 0, &.{ x, ref(q4), ref(l.sc.?) });
            e.setValue([4]u32{ rows, l.k, l.n, l.k / 32 }, 3);
            e.setBuffer(y.buf, y.off, 4);
            e.dispatchGroups(.{ .width = (l.n + 31) / 32, .height = (rows + 7) / 8 }, .{ .width = 128 });
        } else {
            e.setPipeline(d.p.bf16_gemm);
            bindRefs(e, 0, &.{ x, ref(l.bf16.?) });
            e.setValue([4]u32{ rows, l.k, l.n, 0 }, 2);
            e.setBuffer(y.buf, y.off, 3);
            e.dispatchGroups(.{ .width = (l.n + 7) / 8, .height = (rows + 7) / 8 }, .{ .width = 256 });
        }
    }

    fn encodeConvPre(d: *const Drafter, e: mtl.ComputeEncoder, proj: *const dw.Linear, base: mtl.Buffer, rows: u32) void {
        const c = &d.c;
        d.project(e, proj, ref(d.x), ref(d.dyn), rows);
        e.barrier();
        e.setPipeline(d.p.conv2);
        bindRefs(e, 0, &.{ ref(d.x), ref(d.dyn), ref(base) });
        e.setValue(ConvArgs{ .rows = rows, .width = c.hidden, .block = rows, .groups = c.hidden / c.group, .branch = 0 }, 3);
        e.setBuffer(d.xc, 0, 4);
        e.dispatchGroups(.{ .width = (c.hidden + 255) / 256, .height = rows }, .{ .width = 256 });
        e.barrier();
    }

    fn encodeConvPostNorm(d: *const Drafter, e: mtl.ComputeEncoder, base: mtl.Buffer, nw: mtl.Buffer, rows: u32) void {
        const c = &d.c;
        e.setPipeline(d.p.conv2_resid_norm);
        bindRefs(e, 0, &.{ ref(d.y), ref(d.dyn), ref(base), ref(d.resid), ref(nw) });
        e.setValue(ConvNormArgs{ .rows = rows, .width = c.hidden, .block = rows, .groups = c.hidden / c.group, .branch = 1, .eps = c.eps }, 5);
        e.setBuffer(d.x, 0, 6);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
        e.barrier();
    }

    /// Absorbs contiguous tap rows `[pos0 .. pos0 + rows)` from `src` into `slot`'s rolling KV ring.
    pub fn encodeAbsorbRows(d: *const Drafter, e: mtl.ComputeEncoder, slot: u32, src: Ref, pos0: u32, rows: u32) void {
        const c = &d.c;
        const sl = &d.slots[slot];
        const tap_row_bytes: usize = @as(usize, c.ntaps) * c.hidden * 2;
        const kvw = c.kv_heads * c.head_dim;
        var done: u32 = 0;
        while (done < rows) {
            const n = @min(absorb_chunk, rows - done);
            d.project(e, &d.w.fc, .{ .buf = src.buf, .off = src.off + @as(usize, done) * tap_row_bytes }, ref(d.fcx), n);
            e.barrier();
            e.setPipeline(d.p.rmsnorm);
            bindRefs(e, 0, &.{ ref(d.fcx), ref(d.w.hidden_norm) });
            e.setValue(NormArgs{ .rows = n, .width = c.hidden, .eps = c.eps }, 2);
            e.setBuffer(d.hctx, 0, 3);
            e.dispatchGroups(.{ .width = n }, .{ .width = 256 });
            e.barrier();
            d.project(e, &d.w.ctx_kv, ref(d.hctx), ref(d.kv), n);
            e.barrier();
            e.setPipeline(d.p.kv_append);
            bindRefs(e, 0, &.{ ref(d.kv), ref(d.w.k_norms) });
            e.setValue(KvArgs{ .rows = n, .layers = c.layers, .kv_heads = c.kv_heads, .pos0 = pos0 + done, .ring = c.ring(), .stride_kv = c.layers * 2 * kvw, .eps = c.eps, .theta = c.theta }, 2);
            bindRefs(e, 3, &.{ ref(sl.rk), ref(sl.rv) });
            e.dispatchGroups(.{ .width = c.kv_heads, .height = n, .depth = c.layers }, .{ .width = 32 });
            e.barrier();
            done += n;
        }
    }

    /// Absorbs the prompt's trailing window `[max(0, prompt_len - window) .. prompt_len)` from `slot.tap_ring`.
    pub fn encodeAbsorbPrompt(d: *Drafter, e: mtl.ComputeEncoder, slot: u32, prompt_len: u32) void {
        const c = &d.c;
        const sl = &d.slots[slot];
        const from: u32 = prompt_len -| c.window;
        const total: u32 = prompt_len - from;
        const tap_row_bytes: usize = @as(usize, c.ntaps) * c.hidden * 2;
        const start_slot: u32 = from % c.window;
        const first: u32 = @min(total, c.window - start_slot);
        if (first > 0) d.encodeAbsorbRows(e, slot, .{ .buf = sl.tap_ring, .off = @as(usize, start_slot) * tap_row_bytes }, from, first);
        if (total > first) d.encodeAbsorbRows(e, slot, .{ .buf = sl.tap_ring, .off = 0 }, from + first, total - first);
        sl.from = from;
        sl.end = prompt_len;
    }

    /// Absorbs `kept` decode tap rows from `d.tap_win[win_row .. win_row + kept)` at `[pos0 .. pos0 + kept)`.
    pub fn encodeAbsorbWin(d: *Drafter, e: mtl.ComputeEncoder, slot: u32, win_row: u32, pos0: u32, kept: u32) void {
        const tap_row_bytes: usize = @as(usize, d.c.ntaps) * d.c.hidden * 2;
        d.encodeAbsorbRows(e, slot, .{ .buf = d.tap_win, .off = @as(usize, win_row) * tap_row_bytes }, pos0, kept);
        d.slots[slot].end = pos0 + kept;
    }

    /// Encodes one 8-row DFlash2 block after `anchor` at `end`, writing `seq[1..8]` and `conf[0..7]`.
    pub fn encodeDraftBlock(d: *const Drafter, e: mtl.ComputeEncoder, slot: u32, embed: Ref, head_q4: ?mtl.Buffer, head_sc: ?mtl.Buffer, head_bf16: ?Ref, anchor: u32) !void {
        const c = &d.c;
        const sl = &d.slots[slot];
        const B = c.block;
        const end = sl.end;
        const ids = d.ids.slice(u32, B);
        ids[0] = anchor;
        for (1..B) |j| ids[j] = c.mask;
        d.seq.slice(u32, 16)[0] = anchor;
        const qw = c.heads * c.head_dim;
        const kvw = c.kv_heads * c.head_dim;
        const layer_kv_bytes = @as(usize, c.ring()) * kvw * 2;
        const lo = @max((end + 1) -| c.window, sl.from);
        const hi = end + B;
        const first = lo / 128;
        const blocks = (hi - 1) / 128 - first + 1;
        const G = c.heads / c.kv_heads;
        e.setPipeline(d.p.embed);
        bindRefs(e, 0, &.{ ref(d.ids), embed });
        e.setValue([4]u32{ B, c.hidden, 0, 0 }, 2);
        e.setBuffer(d.resid, 0, 3);
        e.dispatchGroups(.{ .width = B }, .{ .width = 256 });
        e.barrier();
        e.setPipeline(d.p.rmsnorm);
        bindRefs(e, 0, &.{ ref(d.resid), ref(d.w.layers[0].in_norm) });
        e.setValue(NormArgs{ .rows = B, .width = c.hidden, .eps = c.eps }, 2);
        e.setBuffer(d.x, 0, 3);
        e.dispatchGroups(.{ .width = B }, .{ .width = 256 });
        e.barrier();
        for (0..c.layers) |i| {
            const L = &d.w.layers[i];
            const rk: Ref = .{ .buf = sl.rk, .off = i * layer_kv_bytes };
            const rv: Ref = .{ .buf = sl.rv, .off = i * layer_kv_bytes };
            d.encodeConvPre(e, &L.attn_proj, L.attn_base, B);
            d.project(e, &L.qkv, ref(d.xc), ref(d.qkv), B);
            e.barrier();
            e.setPipeline(d.p.qkv_prep);
            bindRefs(e, 0, &.{ ref(d.qkv), ref(L.q_norm), ref(L.k_norm) });
            e.setValue(PrepArgs{ .rows = B, .heads = c.heads, .kv_heads = c.kv_heads, .pos0 = end, .ring = c.ring(), .qkv_stride = qw + 2 * kvw, .eps = c.eps, .theta = c.theta }, 3);
            bindRefs(e, 4, &.{ ref(d.q), rk, rv });
            e.dispatchGroups(.{ .width = c.heads + c.kv_heads, .height = B }, .{ .width = 32 });
            e.barrier();
            const aa = AttnArgs{ .rows = B, .pos0 = end, .heads = c.heads, .kv_heads = c.kv_heads, .blocks = blocks, .first = first, .hi = hi, .window = c.window, .ring = c.ring(), .floor_pos = sl.from, .scale = 1.0 / @sqrt(128.0) };
            e.setPipeline(d.p.attend);
            bindRefs(e, 0, &.{ ref(d.q), rk, rv });
            e.setValue(aa, 3);
            bindRefs(e, 4, &.{ ref(d.pm), ref(d.pl), ref(d.po) });
            e.dispatchGroups(.{ .width = c.kv_heads, .height = B, .depth = blocks }, .{ .width = 32 * G });
            e.barrier();
            e.setPipeline(d.p.attend_merge);
            bindRefs(e, 0, &.{ ref(d.pm), ref(d.pl), ref(d.po) });
            e.setValue(aa, 3);
            e.setBuffer(d.attn, 0, 4);
            e.dispatchGroups(.{ .width = c.heads, .height = B }, .{ .width = 32 });
            e.barrier();
            d.project(e, &L.o, ref(d.attn), ref(d.y), B);
            e.barrier();
            d.encodeConvPostNorm(e, L.attn_base, L.post_norm, B);
            d.encodeConvPre(e, &L.mlp_proj, L.mlp_base, B);
            d.project(e, &L.gu, ref(d.xc), ref(d.gu), B);
            e.barrier();
            e.setPipeline(d.p.silu_mul);
            e.setBuffer(d.gu, 0, 0);
            e.setValue([4]u32{ B, c.ffn, 0, 0 }, 1);
            e.setBuffer(d.act, 0, 2);
            e.dispatchGroups(.{ .width = (c.ffn + 255) / 256, .height = B }, .{ .width = 256 });
            e.barrier();
            d.project(e, &L.down, ref(d.act), ref(d.y), B);
            e.barrier();
            d.encodeConvPostNorm(e, L.mlp_base, if (i + 1 < c.layers) d.w.layers[i + 1].in_norm else d.w.norm, B);
        }
        const n_draft = B - 1;
        const x_draft: Ref = .{ .buf = d.x, .off = @as(usize, c.hidden) * 2 };
        if (!d.bf16 and head_q4 != null and head_sc != null) {
            e.setPipeline(d.p.q4_gemm);
            bindRefs(e, 0, &.{ x_draft, ref(head_q4.?), ref(head_sc.?) });
            e.setValue([4]u32{ n_draft, c.hidden, c.vocab, c.hidden / 32 }, 3);
            e.setBuffer(d.logits, 0, 4);
            e.dispatchGroups(.{ .width = (c.vocab + 31) / 32, .height = 1 }, .{ .width = 128 });
        } else if (head_bf16) |hb| {
            e.setPipeline(d.p.bf16_gemm);
            bindRefs(e, 0, &.{ x_draft, hb });
            e.setValue([4]u32{ n_draft, c.hidden, c.vocab, 0 }, 2);
            e.setBuffer(d.logits, 0, 3);
            e.dispatchGroups(.{ .width = (c.vocab + 7) / 8, .height = 1 }, .{ .width = 256 });
        } else return error.UnsupportedDFlash2Head;
        d.project(e, &d.w.hproj, x_draft, ref(d.hid), n_draft);
        e.barrier();
        e.setPipeline(d.p.topk);
        bindRefs(e, 0, &.{ ref(d.logits), ref(d.topk_rows) });
        e.setValue(TopkArgs{ .rows = n_draft, .vocab = c.vocab, .k = c.top_k, .stride = c.vocab }, 2);
        e.dispatchGroups(.{ .width = n_draft }, .{ .width = 512 });
        e.barrier();
        e.setPipeline(d.p.walk);
        bindRefs(e, 0, &.{ ref(d.topk_rows), ref(d.hid), ref(d.w.pred), ref(d.w.succ) });
        e.setValue(WalkArgs{ .slots = n_draft, .rank = c.rank, .top = c.top_k, .vocab = c.vocab, .edge_w = d.edge_w }, 4);
        bindRefs(e, 5, &.{ ref(d.seq), ref(d.conf) });
        e.dispatchGroups(.{ .width = 1 }, .{ .width = c.rank });
        e.barrier();
    }
};
