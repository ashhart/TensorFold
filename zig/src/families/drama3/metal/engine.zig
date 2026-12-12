//! Drama 3 generation on Metal: prompt frame rows in chunks, then one frame a step, committed as it is encoded.
const std = @import("std");
const model = @import("../model.zig");
const cfg = @import("../config.zig");
const common = @import("../common.zig");
const gpu = @import("gpu.zig");
const wts = @import("weights.zig");
const k = @import("kernels.zig");
const fwd = @import("forward.zig");

const H = cfg.hidden;
const W = cfg.frame_width;

const shared = @import("../engine.zig");

pub const Options = common.Options;
pub const Sampling = common.Sampling;
pub const Probe = common.Probe;
pub const nowNs = common.nowNs;

var peak_seen: u64 = 0;

/// The device's peak allocation in bytes so far (Metal's currentAllocatedSize at each wait).
pub fn peakBytes() u64 {
    return peak_seen;
}

pub const Engine = struct {
    gpa: std.mem.Allocator,
    owns_model: bool,
    state_start: usize,
    state_end: usize,
    io: std.Io,
    o: Options,
    c: cfg.Config,
    g: *gpu.Gpu,
    w: *wts.Weights,
    kv_bb: [cfg.layers][2]u64, // full-attention layers: K, V [max_ctx, 2, 256] bf16
    kv_tw: [cfg.tower_layers][2]u64,
    conv: [cfg.layers]u64, // GDN layers: [8192, 3] bf16
    gstate: [cfg.layers]u64, // GDN layers: [32, 128, 128] fp32
    state_bufs: [2]u64,
    state_bytes: [2]usize,
    pos: u64, // i32: the newest row's position
    pos_bb: u64, // i32: the next backbone row's position
    bb_input: u64, // i32 [11]
    t_xn: u64,
    t_tmp: u64,
    t_proj: u64,
    t_y: u64,
    t_q: u64,
    step: u64, // u64: the sampler's step
    count: u64, // i32: frames made
    window: u64, // i32 [16]
    cur_input: u64, // i32 [11]
    frame: u64, // i32 [11]
    frames_out: u64, // i32 [max_frames, 11]
    pframes: u64, // i32 [max_ctx, 11]
    x: u64,
    xn: u64,
    tmp: u64,
    proj: u64,
    conv_out: u64,
    o32: u64,
    y: u64,
    q: u64,
    sp: u64,
    sact: u64,
    shout: u64,
    picks: u64,
    rw: u64,
    gu: u64,
    down: u64,
    xq: u64,
    xsc: u64,
    gq: u64,
    gsc: u64,
    counts: u64, // i32 [256]: the prompt plan
    members: u64, // i32 [256, max_rows * 8]
    hfin: u64,
    th: [2]u64,
    mix: u64,
    mixed: u64,
    act: u64,
    hlast: u64,
    cand_logits: u64,
    code_logits: u64,
    rows_done: usize = 0,
    prompt_rows: usize = 0,

    pub fn create(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, o: Options) !*Engine {
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.* = undefined;
        e.gpa = gpa;
        e.owns_model = true;
        e.io = io;
        e.o = o;
        e.rows_done = 0;
        e.prompt_rows = 0;
        e.c = try cfg.Config.load(gpa, io, model_dir);
        e.g = try gpu.Gpu.open(gpa, @import("drama3_metallib").bytes);
        errdefer e.g.close();
        e.w = try wts.load(e.g, io, model_dir, e.c);
        errdefer {
            e.g.releaseFrom(1);
            e.w.deinit(io);
            gpa.destroy(e.w);
        }
        e.state_start = e.g.bufs.items.len;
        errdefer e.g.releaseFrom(e.state_start);
        try e.allocState(false);
        e.state_end = e.g.bufs.items.len;
        if (o.warmup) try shared.warmup(e.binding(), shared.metal_policy);
        return e;
    }

    pub fn destroy(e: *Engine) void {
        e.g.flush() catch {};
        if (e.owns_model) {
            e.g.close();
            e.w.deinit(e.io);
            e.gpa.destroy(e.w);
        }
        e.gpa.destroy(e);
    }

    pub fn fork(base: *Engine) !*Engine {
        return base.forkState(false);
    }

    /// CFG's independent backbone state, without codec tower caches, output frames or tower scratch.
    pub fn forkBackbone(base: *Engine) !*Engine {
        return base.forkState(true);
    }

    fn forkState(base: *Engine, backbone_only: bool) !*Engine {
        const e = try base.gpa.create(Engine);
        errdefer base.gpa.destroy(e);
        e.* = base.*;
        e.owns_model = false;
        if (backbone_only) e.o.max_rows = 1;
        e.state_start = e.g.bufs.items.len;
        errdefer e.g.releaseFrom(e.state_start);
        try e.allocState(backbone_only);
        e.state_end = e.g.bufs.items.len;
        return e;
    }

    pub fn poison(e: *Engine) !void {
        try e.flush();
        for (e.g.bufs.items[e.state_start..e.state_end]) |buffer| @memset(buffer.contents()[0..buffer.length()], 0xa5);
    }

    fn alloc(e: *Engine, bytes: usize) !u64 {
        return e.g.alloc(bytes);
    }

    fn allocState(e: *Engine, backbone_only: bool) !void {
        const R = e.o.max_rows;
        const ctxn = e.o.max_ctx;
        const kvb = ctxn * cfg.kv_heads * cfg.head_dim * 2;
        for (0..cfg.layers) |li| e.kv_bb[li] = if (e.c.full_attention[li]) .{ try e.alloc(kvb), try e.alloc(kvb) } else .{ 0, 0 };
        for (0..cfg.tower_layers) |ti| e.kv_tw[ti] = if (backbone_only) .{ 0, 0 } else .{ try e.alloc(kvb), try e.alloc(kvb) };
        var n_gdn: usize = 0;
        for (e.c.full_attention) |f| n_gdn += @intFromBool(!f);
        const conv_b = cfg.conv_channels * 3 * 2;
        const gs_b = cfg.lin_v_heads * cfg.lin_dim * cfg.lin_dim * 4;
        e.state_bytes = .{ n_gdn * conv_b, n_gdn * gs_b };
        e.state_bufs = .{ try e.alloc(e.state_bytes[0]), try e.alloc(e.state_bytes[1]) };
        var gi: usize = 0;
        for (0..cfg.layers) |li| {
            if (e.c.full_attention[li]) {
                e.conv[li] = 0;
                e.gstate[li] = 0;
            } else {
                e.conv[li] = e.state_bufs[0] + gi * conv_b;
                e.gstate[li] = e.state_bufs[1] + gi * gs_b;
                gi += 1;
            }
        }
        inline for (.{ "pos", "pos_bb", "step", "count" }) |f| @field(e, f) = try e.alloc(8);
        e.bb_input = try e.alloc(W * 4);
        inline for (.{ "t_xn", "t_tmp", "mixed" }) |f| @field(e, f) = if (backbone_only) 0 else try e.alloc(R * H * 2);
        inline for (.{ "x", "xn", "tmp", "shout", "hfin" }) |f| @field(e, f) = try e.alloc(R * H * 2);
        e.t_proj = if (backbone_only) 0 else try e.alloc(R * 2 * cfg.tower_ffn * 2);
        inline for (.{ "t_y", "t_q" }) |f| @field(e, f) = if (backbone_only) 0 else try e.alloc(R * 4096 * 2);
        inline for (.{ "y", "q" }) |f| @field(e, f) = try e.alloc(R * 4096 * 2);
        e.window = try e.alloc(16 * 4);
        e.cur_input = try e.alloc(W * 4);
        e.frame = if (backbone_only) 0 else try e.alloc(W * 4);
        e.frames_out = if (backbone_only) 0 else try e.alloc(e.o.max_frames * W * 4);
        e.pframes = try e.alloc((ctxn + 1) * W * 4);
        e.proj = try e.alloc(R * cfg.gdn_proj * 2);
        e.conv_out = try e.alloc(R * cfg.conv_channels * 2);
        e.o32 = try e.alloc(R * 4096 * 4);
        e.sp = try e.alloc(R * cfg.moe_proj * 2);
        e.sact = try e.alloc(R * cfg.shared_width * 2);
        e.picks = try e.alloc(R * 8 * 4);
        e.rw = try e.alloc(R * 8 * 4);
        e.gu = try e.alloc(R * 8 * cfg.expert_width * 2);
        e.down = try e.alloc(R * 8 * H * 4);
        e.xq = try e.alloc(R * H * 2);
        e.xsc = try e.alloc(R * (H / 128) * 4);
        e.gq = try e.alloc(R * 8 * cfg.expert_width * 2);
        e.gsc = try e.alloc(R * 8 * (cfg.expert_width / 128) * 4);
        e.counts = try e.alloc(cfg.experts * 4);
        e.members = try e.alloc(cfg.experts * R * 8 * 4);
        e.th = if (backbone_only) .{ 0, 0 } else .{ try e.alloc(R * H * 2), try e.alloc(R * H * 2) };
        e.mix = if (backbone_only) 0 else try e.alloc(R * 2 * H * 2);
        e.act = if (backbone_only) 0 else try e.alloc(R * cfg.tower_ffn * 2);
        e.hlast = try e.alloc(H * 2);
        e.cand_logits = try e.alloc(e.w.n_cand * 4);
        e.code_logits = if (backbone_only) 0 else try e.alloc(cfg.codebook_size * 4);
    }

    pub fn flush(e: *Engine) !void {
        try e.g.flush();
        peak_seen = @max(peak_seen, e.g.peak);
    }

    pub fn put(e: *Engine, dst: u64, bytes: []const u8) !void {
        try e.g.put(dst, bytes);
    }

    pub fn download(e: *Engine, src: u64, out: []u8) !void {
        try e.g.get(src, out);
        peak_seen = @max(peak_seen, e.g.peak);
    }

    /// Device bytes for a tool (freed with the engine).
    pub fn scratch(e: *Engine, bytes: usize) !u64 {
        return e.alloc(bytes);
    }

    pub fn setPos(e: *Engine, p: usize) !void {
        const v: i32 = @intCast(p);
        try e.put(e.pos, std.mem.asBytes(&v));
    }

    /// Zero the recurrent states and frame counters; cache rows are written before they are read.
    pub fn reset(e: *Engine) !void {
        try e.flush();
        for (0..2) |i| @memset(e.g.host(e.state_bufs[i], e.state_bytes[i]), 0);
        @memset(e.g.host(e.count, 8), 0);
        @memset(e.g.host(e.step, 8), 0);
        e.rows_done = 0;
        e.prompt_rows = 0;
    }

    /// Run the prompt rows (int32 [n][11]) through the backbone and the tower, leaving the frame step ready.
    pub fn prefill(e: *Engine, rows: []const [W]i32, probe: ?Probe) !void {
        return shared.prefill(e.binding(), shared.metal_policy, rows, probe);
    }

    pub fn startPrompt(e: *Engine, rows: []const [W]i32) !void {
        return shared.startPrompt(e.binding(), rows);
    }

    /// The backbone over prompt rows c0..c0+t of n, keeping the last row's final norm; no codec tower work.
    pub fn backboneChunk(e: *Engine, n: usize, c0: usize, t: usize, probe: ?Probe) !void {
        return shared.backboneChunk(e.binding(), n, c0, t, probe);
    }

    pub fn promptChunk(e: *Engine, n: usize, c0: usize, t: usize, probe: ?Probe) !void {
        return shared.promptChunk(e.binding(), n, c0, t, probe);
    }

    pub fn finishPrompt(e: *Engine, rows: []const [W]i32) !void {
        return shared.finishPrompt(e.binding(), shared.metal_policy, rows);
    }

    /// Recurrent state only. The caller must invalidate it before its lane's live prefix KV changes.
    pub const Snapshot = @import("../reference_cache.zig").Snapshot;

    /// Captures into one reusable, GPU-owned buffer pair (including partial allocation on failure).
    pub fn snapshot(e: *Engine, saved: *Snapshot) !void {
        try saved.capture(e.g, e.state_bufs, e.state_bytes);
    }

    pub fn restore(e: *Engine, saved: *const Snapshot) !void {
        try saved.restore(e.g, e.state_bufs, e.state_bytes);
    }

    /// Starts a prompt whose first `start` rows are already in the engine's state; writes the rest, no reset.
    pub fn beginPromptFrom(e: *Engine, rows: []const [W]i32, start: usize) !void {
        try model.validate(rows, e.c.ids, e.o.max_ctx, 1);
        const n = rows.len;
        if (n < 2 or start == 0 or start >= n) return error.PromptTooShort;
        if (n + 2 > e.o.max_ctx) return error.PromptTooLong;
        try e.put(e.pframes, std.mem.sliceAsBytes(rows));
        // The suffix prefill/finishPrompt rebuilds all other decode state, including hlast and RAS.
        @memset(e.g.host(e.count, 8), 0);
        @memset(e.g.host(e.step, 8), 0);
        e.rows_done = start;
        e.prompt_rows = start;
    }

    /// Parity: the tower prefill alone over rows 0..n-2 from host final-norm rows hfin, on prefill()'s prompt rows.
    pub fn towerOnly(e: *Engine, n: usize, hfin: []const u8, probe: ?Probe) !void {
        return shared.towerOnly(e.binding(), n, hfin, probe);
    }

    /// Teacher forcing for parity: each pick goes to `picks`, then `frame`'s value (device int32 [11]) replaces it.
    pub const Force = shared.Force;

    pub fn frameForced(e: *Engine, force: Force, probe: ?Probe) !void {
        return shared.frameForced(e.binding(), force, probe);
    }

    /// One frame, committed to the GPU as soon as it is encoded (the next one encodes while it runs).
    pub fn frameStep(e: *Engine, smp: Sampling, graphs: bool, probe: ?Probe) !void {
        _ = graphs;
        try fwd.enqueueFrame(e, smp, probe, null);
        try e.g.commit();
    }

    pub const Result = shared.Result;

    /// Generate up to max_frames frames after the prompt rows, stopping at the end-of-speech frame.
    pub fn generate(e: *Engine, io: std.Io, rows: []const [W]i32, smp: Sampling, max_frames: usize, graphs: bool, sync_every: usize) !Result {
        return shared.generate(e.binding(), shared.metal_policy, io, rows, smp, max_frames, graphs, sync_every);
    }

    fn binding(e: *Engine) Binding {
        return .{ .e = e };
    }

    const Binding = struct {
        e: *Engine,

        pub fn options(b: Binding) Options {
            return b.e.o;
        }
        pub fn ids(b: Binding) cfg.Ids {
            return b.e.c.ids;
        }
        pub fn allocator(b: Binding) std.mem.Allocator {
            return b.e.gpa;
        }
        pub fn bufX(b: Binding) u64 {
            return b.e.x;
        }
        pub fn bufHfin(b: Binding) u64 {
            return b.e.hfin;
        }
        pub fn bufTower(b: Binding, slot: usize) u64 {
            return b.e.th[slot];
        }
        pub fn reset(b: Binding) !void {
            return b.e.reset();
        }
        pub fn setPos(b: Binding, p: usize) !void {
            return b.e.setPos(p);
        }
        pub fn uploadPromptFrames(b: Binding, rows: []const [W]i32) !void {
            return b.e.put(b.e.pframes, std.mem.sliceAsBytes(rows));
        }
        pub fn uploadHfin(b: Binding, hfin: []const u8) !void {
            return b.e.put(b.e.hfin, hfin);
        }
        pub fn uploadCurInput(b: Binding, row: *const [W]i32) !void {
            return b.e.put(b.e.cur_input, std.mem.asBytes(row));
        }
        pub fn uploadWindow(b: Binding, win: *const [16]i32) !void {
            return b.e.put(b.e.window, std.mem.asBytes(win));
        }
        pub fn uploadStep(b: Binding, step_val: u64) !void {
            var v = step_val;
            return b.e.put(b.e.step, std.mem.asBytes(&v));
        }
        pub fn setPromptCounts(b: Binding, n: usize) void {
            b.e.prompt_rows = n;
            b.e.rows_done = n;
        }
        pub fn embedBackbone(b: Binding, c0: usize, t: usize) !void {
            const e = b.e;
            k.embedBackbone(e.g, e.pframes + c0 * W * 4, e.w.embed, e.w.cb_emb, e.x, t, H, e.c.ids.sem_begin, e.c.ids.sem_end, cfg.codebook_size);
        }
        pub fn backboneLayer(b: Binding, li: usize, t: usize, c0: usize) !void {
            _ = c0;
            const e = b.e;
            fwd.backboneLayer(e, fwd.laneBB(e, e.pos), li, t);
        }
        pub fn finalNorm(b: Binding, t: usize) !void {
            const e = b.e;
            k.rmsnorm(e.g, e.x, H, e.w.final_norm, e.hfin, H, t, H, cfg.eps, true);
        }
        pub fn copyLastHidden(b: Binding, last_row: usize) !void {
            const e = b.e;
            e.g.copy(e.hfin + last_row * H * 2, e.hlast, H * 2);
        }
        pub fn towerLayer(b: Binding, ti: usize, tt: usize, c0: usize, hin: u64, hout: u64) !void {
            const e = b.e;
            fwd.towerLayer(e, fwd.laneTW(e), ti, tt, hin, hout, e.pframes + (c0 + 1) * W * 4, W, e.pframes + c0 * W * 4);
        }
        pub fn enqueueFrame(b: Binding, smp: Sampling, probe: ?Probe, force: ?Force) !void {
            return fwd.enqueueFrame(b.e, smp, probe, force);
        }
        pub fn frameStep(b: Binding, smp: Sampling, graphs: bool, probe: ?Probe) !void {
            return b.e.frameStep(smp, graphs, probe);
        }
        pub fn sync(b: Binding) !void {
            return b.e.flush();
        }
        pub fn downloadFrames(b: Binding, start_frame: usize, out: [][W]i32) !void {
            return b.e.download(b.e.frames_out + start_frame * W * 4, std.mem.sliceAsBytes(out));
        }
    };
};
