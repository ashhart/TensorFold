//! DSpark's pass with candidates on the GPU, in CUDA graphs (TF_DSV41_DRAFT_GRAPHS=1); self-checked against the host.

const std = @import("std");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const tp = @import("tp");
const calls = @import("block_calls.zig");
const run = @import("run.zig");
const graphs = @import("graphs.zig");
const rows_mod = @import("dspark_rows.zig");
const dspark = @import("draft/dspark.zig");
const ph = @import("phases.zig");
const emit = @import("dspark_emit.zig");

pub const Mode = enum { host, device, graphs };

/// Registry blank defaults include whitespace-only text; DSpark's old exact-string readers rejected it.
fn invalidLegacyBlank(raw: ?[]const u8) bool {
    return raw != null and raw.?.len != 0 and std.mem.trim(u8, raw.?, " \t\r\n").len == 0;
}

/// TF_DSV41_DRAFT_GRAPHS: 1 = device candidates + graphed passes, `device` = eager device candidates, 0 = host step.
pub fn modeFromEnv() !Mode {
    if (invalidLegacyBlank(@import("sys").environment.rawText("TF_DSV41_DRAFT_GRAPHS"))) return error.BadDraftGraphs;
    const v = @import("sys").environment.read(u8, "TF_DSV41_DRAFT_GRAPHS", 0) catch return error.BadDraftGraphs;
    return switch (v) {
        0 => .host,
        1 => .graphs,
        2 => .device,
        else => unreachable,
    };
}

pub const check_passes = 8;

pub const Dev = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    comm: tp.collective.Collective,
    stream: cuda.Stream,
    /// what TF_DSV41_DRAFT_GRAPHS asked; `active` is what runs (host after a failed check)
    want: Mode,
    active: Mode,
    k: usize,
    world: usize,
    hidden: usize,
    vocab_lo: u32,
    /// rows of every pass of a round together (the regions' size)
    rows_max: usize,
    conf: bool,
    send: cuda.DeviceBuffer,
    gathered: cuda.DeviceBuffer,
    /// 2-stage parallel ds_cands partition keys scratch: [rows_max, mk_parts, k] u64
    cands_scr: cuda.DeviceBuffer,
    /// Full-vocab Pos-0 anchor Markov scores scratch: [16, 65536] f32 (~4 MiB when anchor==2, else null)
    anchor_scores: ?cuda.DeviceBuffer = null,
    /// Wide tail candidate buffers for positions 1..n-1: [rows_max, 2 * mk_tail] f32 (+ * W gathered)
    tail_send: ?cuda.DeviceBuffer = null,
    tail_gathered: ?cuda.DeviceBuffer = null,
    mk_parts: usize = 8,
    mk_anchor: u8 = 2,
    mk_tail: usize = 512,
    /// TF_DSV41_MARKOV_FULL: 0=off, 1=FULL3 (width<=3), 2=FULL3+FULL5 (width<=5, default 2)
    mk_full: u8 = 2,
    /// Graphed two-rank full-vocab keyed Markov-Gumbel scratch (symmetric on both TP ranks, ~10 KiB)
    full_fns: ?dk.sampling.Functions = null,
    full_params: ?cuda.DeviceBuffer = null,
    full_params_host: ?cuda.HostBuffer = null,
    full_part: ?cuda.DeviceBuffer = null,
    full_local: ?cuda.DeviceBuffer = null,
    full_gath: ?cuda.DeviceBuffer = null,
    full_out: ?cuda.DeviceBuffer = null,
    full_host: ?cuda.HostBuffer = null,
    full_nuc_on: bool = false,
    full_nuc_gamma: f64 = 0.0,
    full_nuc_part: ?cuda.DeviceBuffer = null,
    full_nuc_local: ?cuda.DeviceBuffer = null,
    full_nuc_gath: ?cuda.DeviceBuffer = null,
    full_compact_on: bool = false,
    mk_fp8_on: bool = false,
    mk_w2_fp8: ?cuda.DeviceBuffer = null,
    mk_w2_scales: ?cuda.DeviceBuffer = null,
    full_tree_off: bool = true,
    full_logged: bool = false,
    full_nuc_logged: bool = false,
    full_compact_logged: bool = false,
    /// pinned: gathered fp32 [rows_max][W][2 k] region-major, then the head hidden bf16 [rows_max][D]
    host: cuda.HostBuffer,
    done: cuda.Event,
    agreement: graphs.Agreement,
    engine: graphs.gc.CudaEngine,
    cache: graphs.gc.Cache(u32),
    /// pinned statics staging: `regions` regions of `region_bytes` (a pass of the round each)
    stage: cuda.HostBuffer,
    region_bytes: usize,
    regions: usize,
    checked: u32 = 0,
    mismatches: u64 = 0,
    stats: struct { passes: u64 = 0, graphed: u64 = 0, full_passes: u64 = 0, full_compact_passes: u64 = 0, replay_miss: u64 = 0 } = .{},
    /// TF_DSV41_DRAFT_CHAIN=1: the chain on the device (Chain); null: the host's
    chain: ?*Chain = null,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, comm: tp.collective.Collective, stream: cuda.Stream, want: Mode, k: usize, hidden: usize, rows_max: usize, conf: bool, region_bytes: usize, regions: usize, vocab_lo: u32) !*Dev {
        const x = try gpa.create(Dev);
        errdefer gpa.destroy(x);
        const W: usize = comm.world();
        const pk = rows_max * 2 * k * 4;
        const max = try @import("sys").environment.read(u32, "TF_DSV41_DRAFT_GRAPHS_MAX", 64);
        const rescue_master = blk: {
            const raw = std.c.getenv("TF_DSV41_MARKOV_RESCUE") orelse break :blk true;
            const s = std.mem.span(raw);
            if (s.len == 0) break :blk true;
            break :blk !(std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "off"));
        };
        const mk_parts: usize = blk: {
            if (!rescue_master) break :blk 8;
            const p = @import("sys").environment.read(u32, "TF_DSV41_MARKOV_PARTS", 8) catch 8;
            break :blk if (p == 16 or p == 32) @as(usize, p) else 8;
        };
        const mk_anchor: u8 = blk: {
            if (!rescue_master) break :blk 0;
            const a = @import("sys").environment.read(u32, "TF_DSV41_MARKOV_ANCHOR", 2) catch 2;
            break :blk if (a <= 2) @intCast(a) else 2;
        };
        const mk_tail: usize = blk: {
            if (!rescue_master or dk.sampling.Functions.emcEnabled()) break :blk 0;
            const tk = @import("sys").environment.read(u32, "TF_DSV41_MARKOV_TAIL", 512) catch 512;
            if (tk == 0) break :blk 0;
            const capped = @min(@as(usize, tk), @min(mk_parts * k, 1024 / W));
            break :blk capped;
        };
        const mk_full_req: u8 = blk: {
            if (!rescue_master or dk.sampling.Functions.emcEnabled() or W != 2) break :blk 0;
            const mf = @import("sys").environment.read(u32, "TF_DSV41_MARKOV_FULL", 2) catch 2;
            break :blk if (mf <= 2) @intCast(mf) else 2;
        };
        const full_tree_off: bool = (@import("sys").environment.read(u32, "TF_DSV41_TREE", 0) catch 0) <= 1;
        var send = try cuda.DeviceBuffer.alloc(d, pk);
        errdefer send.free();
        var gathered = try cuda.DeviceBuffer.alloc(d, pk * W);
        errdefer gathered.free();
        var cands_scr = try cuda.DeviceBuffer.alloc(d, rows_max * mk_parts * k * 8);
        errdefer cands_scr.free();
        var anchor_scores: ?cuda.DeviceBuffer = if (mk_anchor == 2 or mk_full_req > 0) try cuda.DeviceBuffer.alloc(d, 4 * 65536 * 4) else null;
        errdefer if (anchor_scores) |*b| b.free();
        var tail_send: ?cuda.DeviceBuffer = if (mk_tail > 0) try cuda.DeviceBuffer.alloc(d, rows_max * 2 * mk_tail * 4) else null;
        errdefer if (tail_send) |*b| b.free();
        var tail_gathered: ?cuda.DeviceBuffer = if (mk_tail > 0) try cuda.DeviceBuffer.alloc(d, rows_max * 2 * mk_tail * 4 * W) else null;
        errdefer if (tail_gathered) |*b| b.free();
        var host = try cuda.HostBuffer.alloc(d, pk * W + 2 * rows_max * hidden);
        errdefer host.free();
        var done = try cuda.Event.init(d, false);
        errdefer done.deinit();
        var agreement = try graphs.Agreement.init(d, comm, stream);
        errdefer agreement.deinit();
        var stage = try cuda.HostBuffer.alloc(d, region_bytes * regions);
        errdefer stage.free();
        x.* = .{
            .gpa = gpa,
            .d = d,
            .comm = comm,
            .stream = stream,
            .want = want,
            .active = .device,
            .k = k,
            .world = W,
            .hidden = hidden,
            .vocab_lo = vocab_lo,
            .rows_max = rows_max,
            .conf = conf,
            .send = send,
            .gathered = gathered,
            .cands_scr = cands_scr,
            .anchor_scores = anchor_scores,
            .tail_send = tail_send,
            .tail_gathered = tail_gathered,
            .mk_parts = mk_parts,
            .mk_anchor = mk_anchor,
            .mk_tail = mk_tail,
            .mk_full = mk_full_req,
            .full_tree_off = full_tree_off,
            .host = host,
            .done = done,
            .agreement = agreement,
            .engine = .{ .d = d },
            .cache = undefined,
            .stage = stage,
            .region_bytes = region_bytes,
            .regions = regions,
        };
        const hold = (@import("sys").environment.read(u8, "TF_DSV41_GRAPH_FLOOR", 0) catch 0) == 1;
        x.cache = graphs.gc.Cache(u32).init(gpa, x.engine.engine(), .{ .on = true, .max = max, .min_keep = 2, .hold = hold });
        x.cache.agree = x.agreement.agree();
        x.cache.room = graphs.room;
        x.cache.meter = graphs.meter;
        x.cache.name = "draft passes";
        std.log.scoped(.dsv41).info("draft graphs: {t} (candidates on the device, first {d} passes checked; markov anchor={d} parts={d} tail_k={d} full_req={d})", .{ want, check_passes, mk_anchor, mk_parts, mk_tail, x.mk_full });
        return x;
    }

    /// Symmetric across-rank initialization of FULL3/FULL5 full-vocab Markov-Gumbel chain scratch & kernels.
    pub fn initFull(x: *Dev, has_mk_full_kernel: bool, has_compact_kernel: bool, compact_prog_ok: bool) !void {
        var fns_loaded: ?dk.sampling.Functions = null;
        errdefer if (fns_loaded) |*f| f.unload();
        var local_ok = (x.mk_full > 0 and x.world == 2 and x.full_tree_off and has_mk_full_kernel and dk.sampling.available and !dk.sampling.Functions.emcEnabled());
        if (local_ok) {
            if (dk.sampling.Functions.load(x.d)) |fns_val| {
                var fns = fns_val;
                if (fns.full_chain != null) {
                    fns_loaded = fns;
                } else {
                    fns.unload();
                    local_ok = false;
                }
            } else |_| {
                local_ok = false;
            }
        }
        const ag = x.agreement.agree();
        const all_ok = try ag.all(ag.ctx, local_ok);
        if (!all_ok) {
            if (fns_loaded) |*f| f.unload();
            x.mk_full = 0;
            if (x.comm.rank() == 0) std.log.scoped(.dsv41).info("draft full: disabled (local_ok={}, has_kernel={}, tree_off={})", .{ local_ok, has_mk_full_kernel, x.full_tree_off });
            return;
        }
        // Also agree on FULL5 capability (mode >= 2) symmetrically so both ranks share identical max width.
        const all_wide = try ag.all(ag.ctx, x.mk_full >= 2);
        x.mk_full = if (all_wide) 2 else 1;
        x.full_fns = fns_loaded;
        fns_loaded = null;
        if (x.anchor_scores == null) x.anchor_scores = try cuda.DeviceBuffer.alloc(x.d, 4 * 65536 * 4);
        x.full_params = try cuda.DeviceBuffer.alloc(x.d, 256);
        x.full_params_host = try cuda.HostBuffer.alloc(x.d, 256);
        x.full_part = try cuda.DeviceBuffer.alloc(x.d, 4 * 128 * 32);
        x.full_local = try cuda.DeviceBuffer.alloc(x.d, 256);
        x.full_gath = try cuda.DeviceBuffer.alloc(x.d, x.world * 256);
        x.full_out = try cuda.DeviceBuffer.alloc(x.d, 256);
        x.full_host = try cuda.HostBuffer.alloc(x.d, 256);
        const nuc_want = @import("sys").environment.read(bool, "TF_DSV41_DS_DRAFT_NUC", true) catch true;
        const nuc_ok = try ag.all(ag.ctx, nuc_want and x.full_fns.?.full_nuc != null);
        if (nuc_ok) {
            const rb = dk.sampling.Functions.ds_nuc_record_bytes;
            x.full_nuc_part = try cuda.DeviceBuffer.alloc(x.d, 4 * dk.sampling.Functions.ds_nuc_max_chunks * rb);
            x.full_nuc_local = try cuda.DeviceBuffer.alloc(x.d, 4 * rb);
            x.full_nuc_gath = try cuda.DeviceBuffer.alloc(x.d, x.world * 4 * rb);
            x.full_nuc_on = true;
            const g_raw = @import("sys").environment.read(f64, "TF_DSV41_DS_NUC_GAMMA", 0.0) catch 0.0;
            x.full_nuc_gamma = if (std.math.isFinite(g_raw) and g_raw > 0.0) g_raw else 0.0;
        }
        const compact_want = @import("sys").environment.read(bool, "TF_DSV41_DS_COMPACT", true) catch true;
        x.full_compact_on = try ag.all(ag.ctx, compact_want and has_compact_kernel and compact_prog_ok);
        if (x.comm.rank() == 0) {
            std.log.scoped(.dsv41).info("draft full: enabled symmetrically across {d} ranks (TF_DSV41_MARKOV_FULL={d}, draft_nuc={}, nuc_gamma={d:.3}, compact_w3j2={})", .{ x.world, x.mk_full, x.full_nuc_on, x.full_nuc_gamma, x.full_compact_on });
        }
    }

    /// Symmetric across-rank initialization of rank-local FP8 E4M3+UE8M0 Markov W2 table (0070).
    pub fn initMarkovFp8(x: *Dev, r: *run.Runner, vocab_shard: usize, vocab: usize, mk_rank: usize) !void {
        const want = @import("sys").environment.read(bool, "TF_DSV41_MARKOV_FP8", false) catch false;
        const kf = r.kernels.others(r.stream).f;
        const mw2 = r.weights.get("dspark.markov.w2");
        var q_buf: ?cuda.DeviceBuffer = null;
        errdefer if (q_buf) |*b| b.free();
        var s_buf: ?cuda.DeviceBuffer = null;
        errdefer if (s_buf) |*b| b.free();
        var local_ok = (want and x.mk_full > 0 and vocab_shard > 0 and mk_rank == 256 and
            kf.ds_markov_pack_fp8 != null and kf.ds_markov_scores_full_fp8 != null and mw2 != null);
        const q_bytes = vocab_shard * mk_rank;
        const s_bytes = ((vocab_shard + 31) / 32) * (mk_rank / 32);
        if (local_ok) {
            q_buf = cuda.DeviceBuffer.alloc(x.d, q_bytes) catch null;
            if (q_buf != null) {
                s_buf = cuda.DeviceBuffer.alloc(x.d, s_bytes) catch null;
            }
            if (q_buf == null or s_buf == null) {
                if (s_buf) |*b| b.free();
                if (q_buf) |*b| b.free();
                s_buf = null;
                q_buf = null;
                local_ok = false;
            }
        }
        const ag = x.agreement.agree();
        const all_ok = try ag.all(ag.ctx, local_ok);
        if (!all_ok) {
            if (s_buf) |*b| b.free();
            if (q_buf) |*b| b.free();
            return;
        }
        const ops = r.kernels.others(r.stream);
        try ops.dsMarkovPackFp8(mw2.?.ptr, x.vocab_lo, vocab_shard, @intCast(vocab), @intCast(mk_rank), q_buf.?.ptr, s_buf.?.ptr);
        try r.stream.synchronize();
        x.mk_w2_fp8 = q_buf;
        x.mk_w2_scales = s_buf;
        q_buf = null;
        s_buf = null;
        x.mk_fp8_on = true;
        if (x.comm.rank() == 0) {
            std.log.scoped(.dsv41).info("draft full: FP8 Markov W2 enabled (vocab_shard={d}, q={d} B, scales={d} B)", .{ vocab_shard, q_bytes, s_bytes });
        }
    }

    pub fn deinit(x: *Dev) void {
        if (x.chain) |ch| ch.deinit();
        const cs = x.cache.stats;
        std.log.scoped(.dsv41).info("draft graphs: {t}, {d} passes ({d} FULL, {d} compact, {d} replay_miss), {d} graphed; {d} captured, {d} replayed, {d} eager; {d} checked, {d} mismatched", .{ x.active, x.stats.passes, x.stats.full_passes, x.stats.full_compact_passes, x.stats.replay_miss, x.stats.graphed, cs.captured, cs.replayed, cs.eager, x.checked, x.mismatches });
        x.cache.deinit();
        x.send.free();
        x.gathered.free();
        x.cands_scr.free();
        if (x.anchor_scores) |*b| b.free();
        if (x.mk_w2_scales) |*b| b.free();
        if (x.mk_w2_fp8) |*b| b.free();
        if (x.tail_send) |*b| b.free();
        if (x.tail_gathered) |*b| b.free();
        if (x.full_nuc_gath) |*b| b.free();
        if (x.full_nuc_local) |*b| b.free();
        if (x.full_nuc_part) |*b| b.free();
        if (x.full_host) |*b| b.free();
        if (x.full_out) |*b| b.free();
        if (x.full_gath) |*b| b.free();
        if (x.full_local) |*b| b.free();
        if (x.full_part) |*b| b.free();
        if (x.full_params_host) |*b| b.free();
        if (x.full_params) |*b| b.free();
        if (x.full_fns) |*f| f.unload();
        x.host.free();
        x.done.deinit();
        x.agreement.deinit();
        x.stage.free();
        x.gpa.destroy(x);
    }

    /// The device path is on (candidates on the GPU); false: the host step.
    pub fn on(x: *const Dev) bool {
        return x.active != .host;
    }

    /// A pass's statics region bytes (int64 [n64], int32 [n32]), padded so each region starts int64-aligned.
    pub fn regionBytes(n64: usize, n32: usize) usize {
        return std.mem.alignForward(usize, 8 * n64 + 4 * n32, @alignOf(i64));
    }

    /// Region `g`'s statics staging (int64 [n64], int32 [n32]), no sync: uploadAsync clones it before returning.
    pub fn statics(x: *Dev, g: usize, n64: usize, n32: usize) !struct { []i64, []i32 } {
        if (g >= x.regions or 8 * n64 + 4 * n32 > x.region_bytes) return error.Statics;
        const b = x.stage.bytes[g * x.region_bytes ..][0..x.region_bytes];
        return .{ @alignCast(std.mem.bytesAsSlice(i64, b[0 .. 8 * n64])), @alignCast(std.mem.bytesAsSlice(i32, b[8 * n64 ..][0 .. 4 * n32])) };
    }

    pub fn tailGatheredPtr(x: *const Dev) u64 {
        return if (x.active == .graphs and x.tail_gathered != null) x.tail_gathered.?.ptr else 0;
    }

    /// Eligibility for graphed two-rank full-vocab keyed Markov-Gumbel chain (FULL3 / FULL5).
    pub fn fullReady(x: *const Dev, width: usize, slots: usize) bool {
        if (x.active != .graphs or x.mk_full == 0 or !x.full_tree_off) return false;
        if (x.world != 2 or slots == 0 or slots > 4 or width == 0) return false;
        const max_w: usize = if (x.mk_full >= 2) 5 else 3;
        if (width > max_w or slots * width > 16) return false;
        if (x.anchor_scores == null or x.full_fns == null or x.full_out == null or x.full_params == null) return false;
        if (dk.sampling.Functions.emcEnabled()) return false;
        return true;
    }

    pub fn fullNucReady(x: *const Dev) bool {
        return x.full_nuc_on and x.full_nuc_part != null and x.full_nuc_local != null and x.full_nuc_gath != null;
    }

    pub fn fullCompactReady(x: *const Dev) bool {
        return x.full_compact_on;
    }

    /// Stage per-slot FullSlotParam onto persistent device buffer BEFORE graph replay.
    pub fn stageFullParams(x: *Dev, params: []const dk.sampling.Functions.FullSlotParam) !void {
        const P = dk.sampling.Functions.FullSlotParam;
        const bytes = params.len * @sizeOf(P);
        const dst: []P = @alignCast(std.mem.bytesAsSlice(P, x.full_params_host.?.bytes[0..bytes]));
        @memcpy(dst, params);
        try cuda.DeviceBuffer.uploadAsync(x.full_params.?, 0, std.mem.sliceAsBytes(dst), x.stream.handle);
    }

    /// Pinned results of FULL3/FULL5 (valid after d.wait()): [tok[16], conf[16], margin[16]].
    pub fn fullResults(x: *const Dev) struct { draft: []const i32, conf: []const f32, margin: []const f32 } {
        const b = x.full_host.?.bytes;
        return .{
            .draft = @alignCast(std.mem.bytesAsSlice(i32, b[0..64])),
            .conf = @alignCast(std.mem.bytesAsSlice(f32, b[64..128])),
            .margin = @alignCast(std.mem.bytesAsSlice(f32, b[128..192])),
        };
    }

    /// Graphed two-rank full-vocab keyed Markov-Gumbel chain inside ds_out (0048/0049/0052b/0055).
    /// alg=1: unrestricted GumbelTop2 (zero overhead for p>=1.0); alg=2: analytic K=64 short-prefix draft nucleus (p<1.0).
    /// S, width (logical W), logit_width (physical P == W or J), and emit_j (J) are kept strictly separate.
    pub fn launchFull(x: *Dev, r: *run.Runner, logits_t: calls.Tensor, hid_t: calls.Tensor, S: usize, width: usize, logit_width: usize, emit_j_in: usize, alg: u8, pos_off: usize, cfg_vocab: usize, cfg_mk_rank: usize) !void {
        const emit_j: usize = if (emit_j_in > 0 and emit_j_in <= width) emit_j_in else width;
        const rows: usize = @intCast(logits_t.shape[0]);
        if (S == 0 or S > 4 or width == 0 or width > 5 or emit_j == 0 or emit_j > width) return error.Shape;
        if ((logit_width != width and logit_width != emit_j) or S * width > 16) return error.Shape;
        if (rows != S * logit_width or @as(usize, @intCast(hid_t.shape[0])) != rows) return error.Shape;
        const use_nuc = (alg == 2 and x.fullNucReady());
        const is_compact = (logit_width < width);
        if (is_compact and !x.full_compact_logged and x.comm.rank() == 0) {
            x.full_compact_logged = true;
            std.log.scoped(.dsv41).info("draft full: first COMPACT W={d} J={d} P={d} alg={d} pass (S={d}, pos_off={d})", .{ width, emit_j, logit_width, alg, S, pos_off });
        } else if (!use_nuc and !x.full_logged and x.comm.rank() == 0) {
            x.full_logged = true;
            std.log.scoped(.dsv41).info("draft full: first FULL W={d} J={d} P={d} alg=1 graphed two-rank full-vocab Markov-Gumbel pass (S={d}, pos_off={d})", .{ width, emit_j, logit_width, S, pos_off });
        } else if (use_nuc and !x.full_nuc_logged and x.comm.rank() == 0) {
            x.full_nuc_logged = true;
            std.log.scoped(.dsv41).info("draft full: first FULL W={d} J={d} P={d} alg=2 analytic K=64 draft-nucleus pass (S={d}, pos_off={d})", .{ width, emit_j, logit_width, S, pos_off });
        }
        const V: usize = @intCast(logits_t.shape[1]);
        const anc = x.anchor_scores orelse return error.NoMarkovFull;
        if (S * V * 4 > anc.len) return error.Shape;
        const fns = &(x.full_fns orelse return error.NoFullChain);
        const ops = r.kernels.others(r.stream);
        const s64 = r.addressOf("w.ds.i64") orelse return error.Unbound;
        const mw1 = (r.weights.get("dspark.markov.w1") orelse return error.NoWeight).ptr;
        const mw2 = (r.weights.get("dspark.markov.w2") orelse return error.NoWeight).ptr;
        const lg_ptr = try r.tensorAddr(logits_t);
        const hid_ptr = try r.tensorAddr(hid_t);
        const out_base = x.full_out.?.ptr;
        const tok_ptr = out_base;
        const conf_ptr = out_base + 64;
        const margin_ptr = out_base + 128;
        const prop = dspark.proposalCalibration();
        // Best GB10 SM-saturation chunk size from standalone microbenchmark: 1024 at S=2, 2048 at S=1/3/4.
        const chunk_sz: usize = if (S == 2) 1024 else 2048;
        for (0..emit_j) |step_i| {
            const a_step = if (step_i == 0) prop.alpha else prop.alpha_tail;
            const b_step = if (step_i == 0) prop.beta else prop.beta_tail;
            if (x.mk_fp8_on and x.mk_w2_fp8 != null and x.mk_w2_scales != null) {
                try ops.dsMarkovScoresFullFp8(lg_ptr, V, V, x.vocab_lo, S, width, logit_width, step_i, @intCast(cfg_vocab), s64, tok_ptr, mw1, x.mk_w2_fp8.?.ptr, x.mk_w2_scales.?.ptr, @intCast(cfg_mk_rank), a_step, b_step, anc.ptr);
            } else {
                try ops.dsMarkovScoresFull(lg_ptr, V, V, x.vocab_lo, S, width, logit_width, step_i, @intCast(cfg_vocab), s64, tok_ptr, mw1, mw2, @intCast(cfg_mk_rank), a_step, b_step, anc.ptr);
            }
            if (use_nuc) {
                try fns.dsNuc64Local(r.stream, anc.ptr, V, 2048, x.vocab_lo, S, width, step_i, s64 + 8 * @as(u64, pos_off), x.full_params.?.ptr, x.full_nuc_part.?.ptr, x.full_nuc_local.?.ptr);
                // Each DsNucRecord = 560 B = 70 f64 words (560-2240 B/rank total <= 4096 B fast RoCE mailbox).
                try x.comm.allGather(x.full_nuc_local.?.ptr, x.full_nuc_gath.?.ptr, dk.sampling.Functions.ds_nuc_record_f64 * S, .f64, r.stream.handle);
                try fns.dsNuc64Merge(r.stream, x.full_nuc_gath.?.ptr, x.world, S, width, step_i, s64 + 8 * @as(u64, pos_off), x.full_params.?.ptr, x.full_nuc_gamma, tok_ptr, margin_ptr);
            } else {
                try fns.dsGumbelTop2Local(r.stream, anc.ptr, V, chunk_sz, x.vocab_lo, S, width, step_i, s64 + 8 * @as(u64, pos_off), x.full_params.?.ptr, x.full_part.?.ptr, x.full_local.?.ptr);
                // Each GumbelTop2 = 32 B = 4 f64 words (32-128 B/rank total -> fast RoCE mailbox).
                try x.comm.allGather(x.full_local.?.ptr, x.full_gath.?.ptr, 4 * S, .f64, r.stream.handle);
                try fns.dsGumbelTop2Merge(r.stream, x.full_gath.?.ptr, x.world, S, width, step_i, x.full_params.?.ptr, tok_ptr, margin_ptr);
            }
        }
        if (x.conf) {
            const cw = (r.weights.get("dspark.conf") orelse return error.NoWeight).ptr;
            try fns.dsConfFinalize(r.stream, hid_ptr, cw, mw1, s64, tok_ptr, x.hidden, cfg_mk_rank, S, width, logit_width, emit_j, cfg_vocab, conf_ptr);
        }
        if (x.comm.rank() == 0) {
            try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(x.full_host.?.bytes.ptr, out_base, 192, r.stream.handle), "cuMemcpyDtoHAsync");
        }
    }

    /// ds_out on the device for `rows` rows at offset `at` (no sync or alloc; graphable): candidates, gather, copies.
    pub fn launch(x: *Dev, r: *run.Runner, logits_t: calls.Tensor, hid_t: calls.Tensor, rows: usize, at: usize) !void {
        return x.launchWidth(r, logits_t, hid_t, rows, at, rows, 0, 0);
    }

    pub fn launchWidth(x: *Dev, r: *run.Runner, logits_t: calls.Tensor, hid_t: calls.Tensor, rows: usize, at: usize, width: usize, cfg_vocab: usize, cfg_mk_rank: usize) !void {
        if (at + rows > x.rows_max) return error.Rows;
        const k = x.k;
        const V: usize = @intCast(logits_t.shape[1]);
        const pk = rows * 2 * k * 4;
        const ops = r.kernels.others(r.stream);
        const send = x.send.ptr + at * 2 * k * 4;
        const dst = x.gathered.ptr + at * 2 * k * 4 * x.world;
        const scr = x.cands_scr.ptr + at * x.mk_parts * k * 8;
        const do_rescue = (x.active == .graphs and (x.mk_anchor > 0 or x.mk_tail > 0));
        const row_ids = if (do_rescue) r.addressOf("w.ds.i64") else null;
        const mw1 = if (row_ids != null) r.weights.get("dspark.markov.w1") else null;
        const mw2 = if (row_ids != null) r.weights.get("dspark.markov.w2") else null;
        const vocab_use: usize = if (cfg_vocab > 0) cfg_vocab else (V * x.world);
        const mk_rank: usize = if (cfg_mk_rank > 0) cfg_mk_rank else (if (mw1 != null and mw2 != null and vocab_use > 0 and mw1.?.len == mw2.?.len) mw1.?.len / (2 * vocab_use) else 0);
        const use_tail = (do_rescue and x.mk_tail > 0 and x.tail_send != null and x.tail_gathered != null);
        const t_send: u64 = if (use_tail) (x.tail_send.?.ptr + at * 2 * x.mk_tail * 4) else 0;
        const t_dst: u64 = if (use_tail) (x.tail_gathered.?.ptr + at * 2 * x.mk_tail * 4 * x.world) else 0;
        if (do_rescue and row_ids != null and mw1 != null and mw2 != null and mk_rank > 0 and mk_rank <= 512 and mk_rank * 2 * vocab_use == mw1.?.len) {
            const prop = dspark.proposalCalibration();
            const n_slots: usize = if (width > 0) (rows / width) else 0;
            const anc_ptr: u64 = if (x.mk_anchor == 2 and x.anchor_scores != null and n_slots * V * 4 <= x.anchor_scores.?.len) x.anchor_scores.?.ptr else 0;
            const eff_anc: u8 = if (x.mk_anchor == 2 and anc_ptr == 0) 1 else x.mk_anchor;
            try ops.dsCandidatesFastMarkov(try r.tensorAddr(logits_t), V, rows, V, k, x.vocab_lo, x.mk_parts, scr, send, row_ids.?, width, @intCast(vocab_use), mw1.?.ptr, mw2.?.ptr, @intCast(mk_rank), prop.alpha, prop.beta, eff_anc, anc_ptr, if (use_tail) x.mk_tail else 0, t_send);
        } else {
            try ops.dsCandidatesFast(try r.tensorAddr(logits_t), V, rows, V, k, x.vocab_lo, scr, send);
        }
        try x.comm.allGather(send, dst, rows * 2 * k, .f32, r.stream.handle);
        if (use_tail) {
            try x.comm.allGather(t_send, t_dst, rows * 2 * x.mk_tail, .f32, r.stream.handle);
        }
        if (x.chain) |ch| try ch.layout(r, x.gathered.ptr, x.world, rows, k, at, try r.tensorAddr(hid_t));
        // Skip baking 220+ KiB diagnostic DtoH copies into steady-state cached pass graphs when device chain is active.
        // Check passes (active == .device) keep the copy; Chain check rounds & fallback download explicitly outside the graph.
        if (x.active != .graphs or x.chain == null or x.chain.?.off) {
            try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(x.host.bytes.ptr + at * 2 * k * 4 * x.world, dst, pk * x.world, r.stream.handle), "cuMemcpyDtoHAsync");
            if (x.conf) {
                const ho = x.rows_max * 2 * k * 4 * x.world + at * 2 * x.hidden;
                try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(x.host.bytes.ptr + ho, try r.tensorAddr(hid_t), 2 * rows * x.hidden, r.stream.handle), "cuMemcpyDtoHAsync");
            }
        }
    }

    /// On-demand host download of gathered candidates and head hidden (outside pass graphs, for check/tree/fallback).
    pub fn downloadHost(x: *Dev, total_rows: usize) !void {
        const k = x.k;
        const pk = total_rows * 2 * k * 4 * x.world;
        try x.d.check(x.d.api.cuMemcpyDtoHAsync_v2(x.host.bytes.ptr, x.gathered.ptr, pk, x.stream.handle), "cuMemcpyDtoHAsync");
        if (x.conf) if (x.chain) |ch| {
            const ho = x.rows_max * 2 * k * 4 * x.world;
            try x.d.check(x.d.api.cuMemcpyDtoHAsync_v2(x.host.bytes.ptr + ho, ch.bufs[2].ptr, 2 * total_rows * x.hidden, x.stream.handle), "cuMemcpyDtoHAsync");
        };
    }

    /// After the round's launches: one event the host waits on.
    pub fn mark(x: *Dev) !void {
        try x.done.record(x.stream);
    }

    pub fn wait(x: *Dev) !void {
        try x.done.synchronize();
    }

    /// Region `at`'s gathered candidates into rows of [W k] (`cand` / `cval`) and the head hidden as fp32 (`hid`).
    pub fn unpack(x: *Dev, rows: usize, at: usize, vocab: usize, cand: []i32, cval: []f32, hid: ?[]f32) !void {
        const k = x.k;
        const all: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, x.host.bytes[at * 2 * k * 4 * x.world ..][0 .. rows * 2 * k * 4 * x.world]));
        rows_mod.ungather(all, x.world, rows, k, cand, cval);
        if (hid) |h| {
            const ho = x.rows_max * 2 * k * 4 * x.world + at * 2 * x.hidden;
            const h16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, x.host.bytes[ho..][0 .. 2 * rows * x.hidden]));
            for (h16, h[0 .. rows * x.hidden]) |b, *o| o.* = dspark.bf16(b);
        }
        for (cand[0 .. rows * x.world * k], 0..) |id, i| if (id < -1 or id >= @as(i64, @intCast(vocab))) {
            std.log.err("dspark: gathered candidate {d} at {d} is not a token id", .{ id, i });
            return error.BadCandidates;
        };
    }

    /// A check pass: this rank's logits rows on the host's rule against its part of region `at`; differences counted.
    pub fn check(x: *Dev, logits: u64, V: usize, rows: usize, at: usize) !void {
        if (x.checked >= check_passes) return;
        x.checked += 1;
        const k = x.k;
        const host = try x.gpa.alloc(f32, rows * V);
        defer x.gpa.free(host);
        try cuda.DeviceBuffer.download(.{ .d = x.d, .ptr = logits, .len = 4 * host.len }, 0, std.mem.sliceAsBytes(host));
        const ids = try x.gpa.alloc(i32, k);
        defer x.gpa.free(ids);
        const vals = try x.gpa.alloc(f32, k);
        defer x.gpa.free(vals);
        const rank = x.comm.rank();
        const all: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, x.host.bytes[at * 2 * k * 4 * x.world ..][0 .. rows * 2 * k * 4 * x.world]));
        for (0..rows) |i| {
            try dspark.candidates(x.gpa, host[i * V ..][0..V], x.vocab_lo, ids, vals);
            const got = all[(rank * rows + i) * 2 * k ..][0 .. 2 * k];
            for (0..k) |j| {
                const gid: i32 = @bitCast(got[k + j]);
                if (gid != ids[j] or @as(u32, @bitCast(got[j])) != @as(u32, @bitCast(vals[j]))) {
                    if (x.mismatches < 4) std.log.err("draft graphs: device candidates differ from the host's (row {d} slot {d}: {d} {e} vs {d} {e})", .{ i, j, gid, got[j], ids[j], vals[j] });
                    x.mismatches += 1;
                    break;
                }
            }
        }
    }

    /// After a pass (every rank): at the last check pass the ranks agree; all equal -> the device mode, else host step.
    pub fn settle(x: *Dev) !void {
        x.stats.passes += 1;
        if (x.active != .device or x.stats.passes != check_passes) return;
        const ag = x.agreement.agree();
        const ok = try ag.all(ag.ctx, x.mismatches == 0);
        if (ok) {
            x.active = x.want;
            std.log.scoped(.dsv41).info("draft graphs: {d} passes' device candidates equal the host's on every rank: {t}", .{ check_passes, x.active });
        } else {
            x.active = .host;
            std.log.err("draft graphs: device candidates differ on some rank ({d} rows here); the host step from here on", .{x.mismatches});
        }
    }

    /// The pass's launches as the key's graph (once checks passed and graphs are asked), else eagerly.
    pub fn issue(x: *Dev, key: u32, fp: u64, body: graphs.gc.Body) !void {
        if (x.active != .graphs) return body.run(body.ctx, x.stream);
        const out = try x.cache.run(key, x.stream, fp, body);
        if (out != .eager) x.stats.graphed += 1;
    }

    /// A speculative pass's launch: the key's graph when already captured, else eagerly; never a capture.
    pub fn issueReplay(x: *Dev, key: u32, fp: u64, body: graphs.gc.Body) !void {
        if (x.active == .graphs and !x.cache.failed and x.cache.has(key) and x.cache.fingerprint == fp) {
            _ = try x.cache.run(key, x.stream, fp, body);
            x.stats.graphed += 1;
            return;
        }
        if (x.active == .graphs) {
            x.stats.replay_miss += 1;
            if (x.comm.rank() == 0 and x.stats.replay_miss <= 5) {
                std.log.scoped(.dsv41).info("draft graphs: replay miss #{d} key=0x{x} has={} fp_ok={} failed={}", .{
                    x.stats.replay_miss, key, x.cache.has(key), x.cache.fingerprint == fp, x.cache.failed,
                });
            }
        }
        return body.run(body.ctx, x.stream);
    }

    /// The device buffers a graphed pass bakes in besides the runner's roles.
    pub fn words(x: *const Dev, out: []u64) usize {
        const w = [_]u64{
            x.send.ptr,
            x.gathered.ptr,
            x.cands_scr.ptr,
            if (x.anchor_scores) |b| b.ptr else 0,
            if (x.tail_send) |b| b.ptr else 0,
            if (x.tail_gathered) |b| b.ptr else 0,
            if (x.full_params) |b| b.ptr else 0,
            if (x.full_part) |b| b.ptr else 0,
            if (x.full_local) |b| b.ptr else 0,
            if (x.full_gath) |b| b.ptr else 0,
            if (x.full_out) |b| b.ptr else 0,
            if (x.full_host) |b| @intFromPtr(b.bytes.ptr) else 0,
            if (x.full_nuc_part) |b| b.ptr else 0,
            if (x.full_nuc_local) |b| b.ptr else 0,
            if (x.full_nuc_gath) |b| b.ptr else 0,
            @intFromPtr(x.host.bytes.ptr),
            @intFromPtr(x.stage.bytes.ptr),
        };
        @memcpy(out[0..w.len], &w);
        var m: usize = w.len;
        if (x.chain) |ch| for (ch.bufs) |b| {
            out[m] = b.ptr;
            m += 1;
        };
        return m;
    }
};

/// TF_DSV41_DRAFT_CHAIN: 1 = the chain on the device (with TF_DSV41_DRAFT_GRAPHS' device path), unset / 0 = the host's.
pub fn chainFromEnv() !bool {
    if (invalidLegacyBlank(@import("sys").environment.rawText("TF_DSV41_DRAFT_CHAIN"))) return error.BadDraftChain;
    return @import("sys").environment.read(bool, "TF_DSV41_DRAFT_CHAIN", false) catch return error.BadDraftChain;
}

/// One strided copy of ds_out's reorder: `height` rows of `width` bytes; `ids`: into cand, else cval.
pub const Copy2D = struct { src: usize, src_pitch: usize, dst: usize, dst_pitch: usize, width: usize, height: usize, ids: bool };

/// The gathered region at round row `at` ([W][rows][2 k]) laid out as cand / cval [rows, W k]: 2 W copies.
pub fn reorder(world: usize, rows: usize, k: usize, at: usize, out: []Copy2D) []Copy2D {
    const c = world * k;
    const region = at * 2 * k * 4 * world;
    for (0..world) |w| for (0..2) |half| {
        const src = region + w * rows * 2 * k * 4 + half * k * 4;
        out[2 * w + half] = .{ .src = src, .src_pitch = 2 * k * 4, .dst = (at * c + w * k) * 4, .dst_pitch = c * 4, .width = k * 4, .height = rows, .ids = half == 1 };
    };
    return out[0 .. 2 * world];
}

/// The chain on the device (TF_DSV41_DRAFT_CHAIN=1): `_chain`'s tensors, pinned staging, a program per slot count.
pub const Chain = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    /// rows a slot (the block), the most slots a round, candidates a row (W k), the confidence head loaded
    n: usize,
    slots: usize,
    c: usize,
    hidden: usize,
    conf: bool,
    /// cand, cval, hid, anchor, ipar, fpar, draft, conf, scr (dspark_emit.chain_roles' order)
    bufs: [9]cuda.DeviceBuffer,
    /// pinned: ipar i64 [slots][4], anchor i32 [slots], fpar f32 [slots][3]; draft i32 [slots][n], conf f32 [slots][n]
    host: cuda.HostBuffer,
    arena: std.heap.ArenaAllocator,
    programs: [16]?[]const calls.Call = @splat(null),
    /// the slots of the round whose chain is in flight (0: none; the host chain runs)
    launched: usize = 0,
    /// a launch failed (no AOT variant, ...): the host's chain from then on
    off: bool = false,
    stats: struct { rounds: u64 = 0, slots: u64 = 0, failed: u64 = 0 } = .{},
    /// the check rounds' drafts (host chain over the same candidates) and how many differ from the device's
    checked: u64 = 0,
    differ: u64 = 0,
    /// Native CUDA chain kernel (TF_DSV41_DRAFT_CHAIN_CUDA, default 1): reads gathered directly (no 2D copies).
    cuda_fns: ?dk.sampling.Functions = null,
    slots_dev: ?cuda.DeviceBuffer = null,
    slots_host: ?cuda.HostBuffer = null,
    margin_dev: ?cuda.DeviceBuffer = null,
    emc_dev: ?cuda.DeviceBuffer = null,
    emc_host: ?cuda.HostBuffer = null,
    has_margin: bool = false,
    has_emc: bool = false,

    /// Rounds whose drafts are also chained on the host and compared (the device path's own check passes come first).
    pub const check_rounds = 8;

    /// After the check rounds: past a quarter of drafts differing, the host's chain from here on (rank 0 alone).
    pub fn verdict(x: *Chain) void {
        std.log.scoped(.dsv41).info("draft chain on the device: {d} check drafts, {d} differ from the host chain (fp32 order)", .{ x.checked, x.differ });
        if (4 * x.differ > x.checked) {
            x.off = true;
            std.log.err("draft chain on the device: {d} of {d} check drafts differ from the host's: the host's chain from here on", .{ x.differ, x.checked });
        }
    }

    const roles = [_][]const u8{ emit.chain_roles.cand, emit.chain_roles.cval, emit.chain_roles.hid, emit.chain_roles.anchor, emit.chain_roles.ipar, emit.chain_roles.fpar, emit.chain_roles.draft, emit.chain_roles.conf, emit.chain_roles.scr };

    pub fn init(gpa: std.mem.Allocator, r: *run.Runner, n: usize, slots: usize, c: usize, hidden: usize, conf: bool) !*Chain {
        if (c > emit.chain_kp or slots > 16) return error.Shape;
        const x = try gpa.create(Chain);
        errdefer gpa.destroy(x);
        const rows = n * slots;
        const sizes = [9]usize{ rows * c * 4, rows * c * 4, rows * hidden * 2, slots * 4, slots * 32, slots * 12, slots * n * 4, slots * n * 4, slots * 2 * emit.chain_kp * 8 };
        var bufs: [9]cuda.DeviceBuffer = undefined;
        var made: usize = 0;
        errdefer for (bufs[0..made]) |*b| b.free();
        for (&bufs, sizes) |*b, sz| {
            b.* = try cuda.DeviceBuffer.alloc(r.d, @max(sz, 256));
            made += 1;
            try b.fill8(0, null);
        }
        var host = try cuda.HostBuffer.alloc(r.d, hostBytes(n, slots));
        errdefer host.free();
        x.* = .{ .gpa = gpa, .d = r.d, .n = n, .slots = slots, .c = c, .hidden = hidden, .conf = conf, .bufs = bufs, .host = host, .arena = std.heap.ArenaAllocator.init(gpa) };
        for (roles, bufs) |role, b| try r.external(role, b.ptr);
        const want_cuda = @import("sys").environment.read(bool, "TF_DSV41_DRAFT_CHAIN_CUDA", true) catch true;
        if (want_cuda and dk.sampling.available and c <= 128 and n <= 16) {
            if (dk.sampling.Functions.load(r.d)) |fns_val| {
                var fns = fns_val;
                if (fns.draft_chain_fn != null) {
                    const sb = slots * @sizeOf(dk.sampling.Functions.DraftChainSlot);
                    var sd = cuda.DeviceBuffer.alloc(r.d, @max(sb, 256)) catch null;
                    var sh = if (sd != null) (cuda.HostBuffer.alloc(r.d, @max(sb, 256)) catch null) else null;
                    // Single contiguous device output buffer [draft, conf, margin] matching x.host results layout for 1 DtoH copy.
                    const md = if (sh != null) (cuda.DeviceBuffer.alloc(r.d, @max(3 * 4 * slots * n, 256)) catch null) else null;
                    if (sd != null and sh != null and md != null) {
                        x.cuda_fns = fns;
                        x.slots_dev = sd;
                        x.slots_host = sh;
                        x.margin_dev = md;
                        const eb = slots * n * @sizeOf(dk.sampling.Functions.EmcProposal);
                        var ed = cuda.DeviceBuffer.alloc(r.d, @max(eb, 256)) catch null;
                        var eh = if (ed != null) (cuda.HostBuffer.alloc(r.d, @max(eb, 256)) catch null) else null;
                        if (ed != null and eh != null) {
                            x.emc_dev = ed;
                            x.emc_host = eh;
                        } else {
                            if (eh) |*b| b.free();
                            if (ed) |*b| b.free();
                        }
                        std.log.scoped(.dsv41).info("draft chain: native CUDA kernel enabled (direct gathered read, 0 layout 2D copies, Gumbel margins, EMC={})", .{dk.sampling.Functions.emcEnabled() and x.emc_dev != null});
                    } else {
                        if (sh) |*b| b.free();
                        if (sd) |*b| b.free();
                        fns.unload();
                    }
                } else {
                    fns.unload();
                }
            } else |_| {}
        }
        return x;
    }

    fn hostBytes(n: usize, slots: usize) usize {
        return slots * (32 + 4 + 12) + 3 * slots * n * 4;
    }

    pub fn useCuda(x: *const Chain) bool {
        return x.cuda_fns != null;
    }

    pub fn deinit(x: *Chain) void {
        if (x.stats.rounds + x.stats.failed > 0) std.log.scoped(.dsv41).info("draft chain on the device: {d} rounds, {d} slots, {d} failed launches", .{ x.stats.rounds, x.stats.slots, x.stats.failed });
        if (x.cuda_fns) |*f| f.unload();
        if (x.slots_dev) |*b| b.free();
        if (x.slots_host) |*b| b.free();
        if (x.margin_dev) |*b| b.free();
        if (x.emc_dev) |*b| b.free();
        if (x.emc_host) |*b| b.free();
        for (&x.bufs) |*b| b.free();
        x.host.free();
        x.arena.deinit();
        x.gpa.destroy(x);
    }

    /// ds_out's part (graphable): the region at round row `at` as cand / cval rows, the head hidden kept at those rows.
    pub fn layout(x: *Chain, r: *run.Runner, gathered: u64, world: usize, rows: usize, k: usize, at: usize, hid: u64) !void {
        if (!x.useCuda()) {
            var cs: [32]Copy2D = undefined;
            for (reorder(world, rows, k, at, &cs)) |cp| {
                const p: cuda.abi.Memcpy2D = .{
                    .src = gathered + cp.src,
                    .src_pitch = cp.src_pitch,
                    .dst = (if (cp.ids) x.bufs[0].ptr else x.bufs[1].ptr) + cp.dst,
                    .dst_pitch = cp.dst_pitch,
                    .width = cp.width,
                    .height = cp.height,
                };
                try r.d.check(r.d.api.cuMemcpy2DAsync_v2(&p, r.stream.handle), "cuMemcpy2DAsync");
            }
        }
        if (x.conf) try r.d.check(r.d.api.cuMemcpyDtoDAsync_v2(x.bufs[2].ptr + at * x.hidden * 2, hid, rows * x.hidden * 2, r.stream.handle), "cuMemcpyDtoDAsync");
    }

    /// The first slot count whose `_chain` launch the AOT set cannot serve (null: every one), probed at boot.
    pub fn probe(x: *Chain, r: *const run.Runner, cfg: anytype, w: anytype, o: anytype) !?usize {
        for (1..x.slots + 1) |S| if (try r.missingTriton(try x.program(cfg, w, o, S)) != null) return S;
        return null;
    }

    fn program(x: *Chain, cfg: anytype, w: anytype, o: anytype, S: usize) ![]const calls.Call {
        if (x.programs[S - 1]) |p| return p;
        const p = try emit.emitChain(x.arena.allocator(), cfg, w, o, @intCast(x.n), @intCast(S), @intCast(x.c), x.conf);
        x.programs[S - 1] = p;
        return p;
    }

    /// The round's chain after its passes on the runner's stream; false: not launched (off, or failed: host chain).
    pub fn launch(x: *Chain, r: *run.Runner, cfg: anytype, w: anytype, o: anytype, gathered: u64, tail_gathered: u64, k_tail: usize, world: usize, k: usize, width: usize, group: usize, anchors: []const u32, params: []const dspark.Params) !bool {
        const S = anchors.len;
        x.launched = 0;
        if (x.off or S == 0) return false;
        if (S > x.slots) return error.Slots;
        const wn: usize = if (width > 0 and width <= x.n) width else x.n;
        if (x.useCuda() and cfg.dspark_markov_rank <= 512) {
            x.has_margin = true;
            x.issueNative(r, cfg, gathered, tail_gathered, k_tail, world, k, wn, group, anchors, params) catch |e| {
                x.off = true;
                x.has_margin = false;
                x.stats.failed += 1;
                std.log.err("draft chain on the device (CUDA): the launch failed ({t}); the host's chain from here on", .{e});
                return false;
            };
        } else {
            if (wn != x.n) return false;
            x.has_margin = false;
            const a = stageArgs(x.host.bytes, x.slots, anchors, params);
            x.issue(r, cfg, w, o, S, a) catch |e| {
                x.off = true;
                x.stats.failed += 1;
                std.log.err("draft chain on the device: the launch failed ({t}); the host's chain from here on", .{e});
                return false;
            };
        }
        x.launched = S;
        x.stats.rounds += 1;
        x.stats.slots += S;
        return true;
    }

    fn issueNative(x: *Chain, r: *run.Runner, cfg: anytype, gathered: u64, tail_gathered: u64, k_tail: usize, world: usize, k: usize, wn: usize, group: usize, anchors: []const u32, params: []const dspark.Params) !void {
        const S = anchors.len;
        const s = r.stream.handle;
        const SlotT = dk.sampling.Functions.DraftChainSlot;
        const hs: []SlotT = @alignCast(std.mem.bytesAsSlice(SlotT, x.slots_host.?.bytes[0 .. S * @sizeOf(SlotT)]));
        const prop = dspark.proposalCalibration();
        for (anchors, params, 0..) |an, p, j| {
            const eff_top_p = if (p.sampled and p.top_p > 0.0 and p.top_p <= 1.0 and prop.top_p > 0.0) prop.top_p else p.top_p;
            hs[j] = .{
                .seed = p.seed,
                .pos0 = p.pos0,
                .anchor = @intCast(an),
                .top_k = @intCast(p.top_k),
                .sampled = @intFromBool(p.sampled),
                .temp = p.temperature,
                .top_p = eff_top_p,
                .min_p = p.min_p,
            };
        }
        try cuda.DeviceBuffer.uploadAsync(x.slots_dev.?, 0, std.mem.sliceAsBytes(hs), s);
        const w1 = (r.weights.get("dspark.markov.w1") orelse return error.NoWeight).ptr;
        const w2 = (r.weights.get("dspark.markov.w2") orelse return error.NoWeight).ptr;
        const cw: u64 = if (x.conf) (r.weights.get("dspark.conf") orelse return error.NoWeight).ptr else 0;
        const m_stride: usize = x.slots * x.n;
        const out_base = x.margin_dev.?.ptr;
        const out_draft = out_base;
        const out_conf = out_base + 4 * m_stride;
        const out_margin = out_base + 8 * m_stride;
        const use_emc = dk.sampling.Functions.emcEnabled() and x.emc_dev != null and x.emc_host != null;
        const out_emc: u64 = if (use_emc) x.emc_dev.?.ptr else 0;
        x.has_emc = use_emc;
        // Activate wide-search tail chain strictly after check_rounds so the host check compares exact k=64 candidates.
        const use_tail = (!use_emc and x.stats.rounds >= check_rounds and tail_gathered != 0 and k_tail > 0 and world * k_tail <= 1024 and x.cuda_fns.?.draft_chain_search_fn != null);
        if (use_tail) {
            try x.cuda_fns.?.draftChainSearch(r.stream, gathered, tail_gathered, world, k, k_tail, wn, group, S, w1, w2, x.bufs[2].ptr, cw, x.hidden, cfg.dspark_markov_rank, x.conf, x.slots_dev.?.ptr, out_draft, out_conf, out_margin, prop.alpha, prop.beta);
        } else {
            try x.cuda_fns.?.draftChain(r.stream, gathered, world, k, wn, group, S, w1, w2, x.bufs[2].ptr, cw, x.hidden, cfg.dspark_markov_rank, x.conf, x.slots_dev.?.ptr, out_draft, out_conf, out_margin, prop.alpha, prop.beta, out_emc);
        }
        const res = x.results();
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(res.draft.ptr), out_base, 12 * m_stride, s), "cuMemcpyDtoHAsync");
        if (use_emc) {
            try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(x.emc_host.?.bytes.ptr, out_emc, S * wn * @sizeOf(dk.sampling.Functions.EmcProposal), s), "cuMemcpyDtoHAsync");
        }
    }

    fn issue(x: *Chain, r: *run.Runner, cfg: anytype, w: anytype, o: anytype, S: usize, a: Args) !void {
        const s = r.stream.handle;
        try cuda.DeviceBuffer.uploadAsync(x.bufs[4], 0, a.ipar, s);
        try cuda.DeviceBuffer.uploadAsync(x.bufs[3], 0, a.anchor, s);
        try cuda.DeviceBuffer.uploadAsync(x.bufs[5], 0, a.fpar, s);
        try r.window(try x.program(cfg, w, o, S));
        const res = x.results();
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(res.draft.ptr), x.bufs[6].ptr, 4 * S * x.n, s), "cuMemcpyDtoHAsync");
        if (x.conf) try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(res.conf.ptr), x.bufs[7].ptr, 4 * S * x.n, s), "cuMemcpyDtoHAsync");
    }

    pub const Args = struct { ipar: []const u8, anchor: []const u8, fpar: []const u8 };

    /// Stages the chain inputs a slot each: ipar (seed, POS0, top_k, sampled), anchor, fpar (T, top_p, min_p) as fp32.
    pub fn stageArgs(host: []u8, slots: usize, anchors: []const u32, params: []const dspark.Params) Args {
        const S = anchors.len;
        const ipar: []i64 = @alignCast(std.mem.bytesAsSlice(i64, host[0 .. slots * 32]));
        const anchor: []i32 = @alignCast(std.mem.bytesAsSlice(i32, host[slots * 32 ..][0 .. slots * 4]));
        const fpar: []f32 = @alignCast(std.mem.bytesAsSlice(f32, host[slots * 36 ..][0 .. slots * 12]));
        for (anchors, params, 0..) |an, p, j| {
            ipar[4 * j ..][0..4].* = .{ @bitCast(p.seed), @intCast(p.pos0), p.top_k, @intFromBool(p.sampled) };
            anchor[j] = @intCast(an);
            fpar[3 * j ..][0..3].* = .{ @floatCast(p.temperature), @floatCast(p.top_p), @floatCast(p.min_p) };
        }
        return .{ .ipar = std.mem.sliceAsBytes(ipar[0 .. 4 * S]), .anchor = std.mem.sliceAsBytes(anchor[0..S]), .fpar = std.mem.sliceAsBytes(fpar[0 .. 3 * S]) };
    }

    /// The pinned results (valid after the round's event): draft int32 [slots][n], conf fp32 [slots][n], margin fp32 [slots][n].
    pub fn results(x: *const Chain) struct { draft: []i32, conf: []f32, margin: []f32 } {
        const base = x.slots * 48;
        const m = x.slots * x.n;
        return .{
            .draft = @alignCast(std.mem.bytesAsSlice(i32, x.host.bytes[base..][0 .. 4 * m])),
            .conf = @alignCast(std.mem.bytesAsSlice(f32, x.host.bytes[base + 4 * m ..][0 .. 4 * m])),
            .margin = @alignCast(std.mem.bytesAsSlice(f32, x.host.bytes[base + 8 * m ..][0 .. 4 * m])),
        };
    }

    pub fn emcResults(x: *const Chain) ?[]dk.sampling.Functions.EmcProposal {
        if (!x.has_emc) return null;
        const eh = x.emc_host orelse return null;
        const m = x.slots * x.n;
        return @alignCast(std.mem.bytesAsSlice(dk.sampling.Functions.EmcProposal, eh.bytes[0 .. m * @sizeOf(dk.sampling.Functions.EmcProposal)]));
    }
};

/// The fingerprint of a pass: the runner's owned buffers, its scratch, the pass's own and `extra`.
pub fn fingerprint(r: *const run.Runner, x: *const Dev, extra: []const u64) u64 {
    var words: [128]u64 = undefined;
    var m: usize = 0;
    for (r.owned.items) |b| {
        if (m + 2 > 80) break;
        words[m] = b.ptr;
        words[m + 1] = b.len;
        m += 2;
    }
    if (r.scratch) |s| {
        words[m] = s.ptr;
        m += 1;
    }
    m += x.words(words[m..]);
    for (extra) |e| if (m < words.len) {
        words[m] = e;
        m += 1;
    };
    return graphs.gc.fingerprintOf(words[0..m]);
}

test "draft graphs: the knob" {
    try std.testing.expectEqual(Mode.host, try modeFromEnv());
}
