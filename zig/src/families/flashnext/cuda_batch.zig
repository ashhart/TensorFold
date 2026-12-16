//! The batched pass: a chunk of rows through each layer at once, each row's bits those of a one-row pass.

const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const gdn_fused = @import("cuda_gdn_fused.zig");
const marks = @import("cuda_batch_marks.zig");
const wt = @import("cuda_prompt_wt.zig");
const load = @import("cuda_prompt_load.zig");
const parts = @import("cuda_batch_state.zig");
const late = @import("cuda_batch_late.zig");
const hc = @import("cuda_batch_hc.zig");
const gdn_lanes = @import("cuda_batch_gdn_lanes.zig");
const batch_lanes = @import("cuda_batch_lanes.zig");
const tiles = @import("cuda_tiles.zig");
const tk = @import("cuda_tile_kernels.zig");
const moe_native = @import("cuda_moe_native.zig");
const zs = @import("cuda_zero_slice.zig");
const ops = @import("cuda_batch_ops.zig");
const split_lane = @import("cuda_split_lane.zig");
const thor_pass = @import("cuda_thor_pass.zig");

const layers_n = wt.layers_n;
const linear_n = wt.linear_n;
const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const low = wt.low;
const eps = wt.eps;
const vocab = wt.vocab;
const experts_n = wt.experts_n;
const moe_w = wt.moe_w;
const tile = wt.tile;
const head_dim = wt.head_dim;
const index_heads = wt.index_heads;
const index_dim = wt.index_dim;
const half = wt.half;
const proj_n = wt.proj_n;
const nch = wt.nch;
const ple_layer = wt.ple_layer;
const ple_tail_n = wt.ple_tail_n;
const hc_sk = wt.hc_sk;
const out_sk = wt.out_sk;
const Q4 = wt.Q4;
const HcW = wt.HcW;
const Layer = load.Layer;
const Heads = @import("cuda_heads.zig").Heads;

/// Normed-stream partial sums a row: D / 256 blocks of each stream.
pub const pss_n = (dims / 256) * streams;
/// Attention rows a _chunks launch takes (its scratch: rows x nch x heads x dim fp32).
pub const att_rows = parts.att_rows;
/// Rows a pass holds at most unless asked for more.
pub const default_chunk = parts.default_chunk;
pub const max_chunk = parts.max_chunk;
const ratio = wt.index_ratio;
const top = wt.index_top;
const idw = wt.index_idw;
const cubin_qmm: [:0]const u8 = "_ZN6tf_qmm10qmm_kernelILi32ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii";
/// Pairs an expert item takes: the core rows kernel's tile.
const rows_tile: usize = cuda.experts.RowsExperts.tile;
const plan_small: usize = cuda.grouped.small;

pub fn cint(v: usize) c_int {
    return @intCast(v);
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// V15-C2a: 20-CTA fused router GEMM + Top-K softmax (`tf_thor_route_topk_20cta`, gated by `TF_THOR_V15_ROUTE_20CTA=1`).
pub const route_20cta_env = "TF_THOR_V15_ROUTE_20CTA";
pub const route_20cta_shared: u32 = 107_520;

pub fn route20CtaEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

fn route20CtaEnabled() bool {
    const v = if (std.c.getenv(route_20cta_env)) |p| std.mem.span(p) else null;
    return route20CtaEnabledFor(v);
}

/// Balanced grid width for `tf_thor_route_topk_20cta`: guarantees `1 <= rows/CTA <= 16` and fills full SM waves
/// (`sms = 20` -> 20 CTAs across `M = 20..320`, 40 CTAs across `M = 321..640`).
pub fn route20CtaGridX(rows: usize, sms: usize) usize {
    const s = @max(sms, 1);
    if (rows <= s) return @max(rows, 1);
    const min_tiles = cdiv(rows, 16);
    const waves = cdiv(min_tiles, s);
    return @min(rows, waves * s);
}

/// V16.1 / V16.2: Standalone batched multi-lane prompt intake (`TF_THOR_V161_PREFILL_MANY=1` or `TF_THOR_V162_PREFILL_MANY=1`, default OFF).
/// Enables grouped 64-lane NVFP4 attention (`n > att_rows` or `l.rows > 64`) inside `prefill_last` passes.
pub const v161_prefill_many_env = "TF_THOR_V161_PREFILL_MANY";
pub const v162_prefill_many_env = "TF_THOR_V162_PREFILL_MANY";

pub fn v161PrefillManyEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

pub fn v162PrefillManyEnabledFor(v: ?[]const u8) bool {
    return v161PrefillManyEnabledFor(v);
}

pub fn prefillManyGroupedAttnEnabledFor(v161_v: ?[]const u8, v162_v: ?[]const u8) bool {
    return v161PrefillManyEnabledFor(v161_v) or v162PrefillManyEnabledFor(v162_v);
}

fn prefillManyGroupedAttnEnabled() bool {
    const v161 = if (std.c.getenv(v161_prefill_many_env)) |p| std.mem.span(p) else null;
    const v162 = if (std.c.getenv(v162_prefill_many_env)) |p| std.mem.span(p) else null;
    return prefillManyGroupedAttnEnabledFor(v161, v162);
}

pub const Attn64Group = struct {
    lane0: u16 = 0,
    lane_n: u16 = 0,
    row0: u32 = 0,
    rows: u32 = 0,
};

pub const Attn64GroupPlan = struct {
    groups: [parts.dev_max_lanes]Attn64Group = @splat(.{}),
    count: usize = 0,
    total_rows: usize = 0,
};

/// Partition contiguous lanes into the minimum number of groups whose summed rows each fit `max_rows` (`att_rows = 512`).
/// Returns null if `lane_rows.len < 2`, `> 64`, or any single lane has `rows == 0` or `rows > max_rows`.
pub fn planAttn64Groups(lane_rows: []const usize, max_rows: usize) ?Attn64GroupPlan {
    if (lane_rows.len < 2 or lane_rows.len > parts.dev_max_lanes or max_rows == 0) return null;
    var out: Attn64GroupPlan = .{};
    var g_lane0: usize = 0;
    var g_lane_n: usize = 0;
    var g_row0: usize = 0;
    var g_rows: usize = 0;
    var row_cur: usize = 0;
    for (lane_rows, 0..) |r, i| {
        if (r == 0 or r > max_rows) return null;
        if (g_lane_n > 0 and g_rows + r > max_rows) {
            out.groups[out.count] = .{
                .lane0 = @intCast(g_lane0),
                .lane_n = @intCast(g_lane_n),
                .row0 = @intCast(g_row0),
                .rows = @intCast(g_rows),
            };
            out.count += 1;
            g_lane0 = i;
            g_lane_n = 0;
            g_row0 = row_cur;
            g_rows = 0;
        }
        g_lane_n += 1;
        g_rows += r;
        row_cur += r;
    }
    if (g_lane_n > 0) {
        out.groups[out.count] = .{
            .lane0 = @intCast(g_lane0),
            .lane_n = @intCast(g_lane_n),
            .row0 = @intCast(g_row0),
            .rows = @intCast(g_rows),
        };
        out.count += 1;
    }
    out.total_rows = row_cur;
    return out;
}

/// Tail byte offset inside `s.lanes_dev` for grouped `attn64` `RLANE[0..n_rows]` (`i32` per row),
/// strictly disjoint from `[0..dev_roll_off)`, `DevTapJob[0..64]`, and `PleLanesMetaLayout(n_rows, n_lanes)`.
pub fn attn64GroupedRlaneOff(n_rows: usize, n_lanes: usize) ?usize {
    if (n_rows == 0 or n_lanes < 2 or n_lanes > parts.dev_max_lanes) return null;
    const wg = @import("cuda_window_graph.zig");
    const min_off = if (wg.PleLanesMetaLayout.compute(n_rows, n_lanes)) |lay| lay.end_off else return null;
    const rlane_bytes = std.mem.alignForward(usize, n_rows * @sizeOf(i32), 16);
    if (rlane_bytes > parts.lanes_dev_bytes) return null;
    const off = parts.lanes_dev_bytes - rlane_bytes;
    if (off < min_off) return null;
    return off;
}

const StreamIsCapturing = *const fn (cuda.abi.Stream, *c_int) callconv(.c) cuda.abi.Result;

fn streamIsCapturing(s: cuda.Stream) bool {
    var lib = s.d.lib;
    const f = lib.lookup(StreamIsCapturing, "cuStreamIsCapturing") orelse return false;
    var status: c_int = 0;
    return f(s.handle, &status) == 0 and status != 0;
}

/// V16.6-B2: Multimodal M-RoPE LUT + vectorized NVFP4 KV / direct HK-major KV / FP8 Q prep
/// (`tf_thor_rope_lut_media` + `tf_thor_kv4_prep_lut[_paged]`, default OFF = exact V16.5 behavior).
pub const v166_media_kv4_lut_env = "TF_THOR_V166_MEDIA_KV4_LUT";
pub const v166_rope_lut_media_symbol = "tf_thor_rope_lut_media";

pub fn v166FlagEnabledFor(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

fn mediaKv4LutEnabled() bool {
    const raw = if (std.c.getenv(v166_media_kv4_lut_env)) |v| std.mem.span(v) else null;
    return v166FlagEnabledFor(raw);
}

/// Pure host mirror of interleaved 3-axis M-RoPE `[11, 11, 10]` position lookup (`thor_kv4::media_pos` / `tf_thor_rope_lut_media`).
pub fn mediaMRopePos(pos: i32, freq_idx: usize, rope3: ?[]const i32, n: usize, delta: i32) i32 {
    const r3 = rope3 orelse return pos;
    if (pos >= 0 and @as(usize, @intCast(pos)) < n) {
        const axis = freq_idx % 3;
        return r3[axis * n + @as(usize, @intCast(pos))];
    }
    return pos + delta;
}

/// Pure host-testable dispatch predicate for `prepKv4Lut` media M-RoPE fast path.
pub fn shouldUseMediaKv4Lut(
    flag_on: bool,
    kv_nvfp4: bool,
    has_media: bool,
    lanes_len: usize,
    full_heads: bool,
    can_use_lut: bool,
    has_paged_fn_if_needed: bool,
) bool {
    return flag_on and kv_nvfp4 and has_media and lanes_len == 0 and full_heads and can_use_lut and has_paged_fn_if_needed;
}

/// V16.6-B4: Multimodal-only W4A4 MoE row threshold (`TF_THOR_V166_MEDIA_W4A4_MIN_M`, e.g. `256`; default OFF).
/// Lowers the W4A16 -> W4A4 MoE threshold from 1024 down to `min_m` strictly when `self.seq.media != null`
/// and `self.lanes.len == 0`, eliminating the ~55 ms W4A16 cliff on 1f-4f video/image prompts while leaving
/// all text-only decode & prefill (`media == null`) 100% untouched.
pub const v166_media_w4a4_min_m_env = "TF_THOR_V166_MEDIA_W4A4_MIN_M";
pub const v166_media_w4a4_default_m: usize = 256;

pub fn mediaW4a4MinMFor(raw: ?[]const u8) ?usize {
    const s = raw orelse return null;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) return null;
    if (std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on")) return v166_media_w4a4_default_m;
    const parsed = std.fmt.parseInt(usize, t, 10) catch return null;
    if (parsed < 64 or parsed >= cuda.thor_experts.Thor.w4a4_min_rows) return null;
    return parsed;
}

fn mediaW4a4MinM() ?usize {
    const raw = if (std.c.getenv(v166_media_w4a4_min_m_env)) |v| std.mem.span(v) else null;
    return mediaW4a4MinMFor(raw);
}

pub fn shouldUseMediaW4A4(has_media: bool, lanes_len: usize, world: usize, min_m_opt: ?usize, n: usize) bool {
    if (!has_media or lanes_len != 0 or world != 1) return false;
    const min_m = min_m_opt orelse return false;
    return n >= min_m and n < cuda.thor_experts.Thor.w4a4_min_rows;
}

/// V17-B1 opt-in bit-exact Layer-39 dead-tail skip (`TF_THOR_V17_SKIP_L39_TAIL=1`, default OFF).
/// Populates byte-identical KV/indexer/pooled cache for all `n` rows on Layer 39, then runs post-KV attention,
/// O-proj, HC-Attn/HC-MoE, and MoE+Shared ONLY on the trailing live rows required by logits / active drafter
/// (`0` on unread non-final chunks, `1` on `.last` without HC4 drafter, `2048` on `.last`/`.none` under Q4-DSpark-16).
/// Auto-disabled whenever `logits == .all` (`flashnext-score-35b` / `prompt_logprobs`), multi-lane, multi-rank,
/// training (`keep`/`moe_add`), non-prompt, `n < 16`, or `need * 2 > n`.
/// V17-B3b opt-in L2-strip-tiled + uint4-vectorized Layer-1 PLE (`TF_THOR_V17_PLE_FUSE=1`, default OFF, bit-exact).
pub const v17_ple_fuse_env = "TF_THOR_V17_PLE_FUSE";
const v17_ple_strip_rows: usize = 1024;

pub fn v17PleFuseEnabledFor(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

fn v17PleFuseEnabled() bool {
    return v17PleFuseEnabledFor(if (std.c.getenv(v17_ple_fuse_env)) |v| std.mem.span(v) else null);
}

const V17PleCache = struct {
    mod_handle: u64 = 0,
    gate_fn: ?cuda.Function = null,
    conv_fn: ?cuda.Function = null,
};
var v17_ple_cache: V17PleCache = .{};

fn resolveV17Ple(hc_mod: cuda.Module) ?struct { gate: cuda.Function, conv: cuda.Function } {
    const h: u64 = if (hc_mod.handle) |ptr| @intFromPtr(ptr) else 0;
    if (h == 0) return null;
    if (v17_ple_cache.mod_handle == h) {
        if (v17_ple_cache.gate_fn) |gf| if (v17_ple_cache.conv_fn) |cf| return .{ .gate = gf, .conv = cf };
        return null;
    }
    const gf = hc_mod.function("tf_thor_ple_gate_vec_v17") catch null;
    const cf = hc_mod.function("tf_thor_ple_conv_vec_v17") catch null;
    v17_ple_cache = .{ .mod_handle = h, .gate_fn = gf, .conv_fn = cf };
    if (gf) |g_ok| if (cf) |c_ok| return .{ .gate = g_ok, .conv = c_ok };
    return null;
}

pub const v17_skip_l39_tail_env = "TF_THOR_V17_SKIP_L39_TAIL";

pub fn v17SkipL39TailEnabledFor(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

fn v17SkipL39TailEnabled() bool {
    return v17SkipL39TailEnabledFor(if (std.c.getenv(v17_skip_l39_tail_env)) |v| std.mem.span(v) else null);
}

pub fn v17L39LiveTailRows(
    enabled: bool,
    is_last_layer: bool,
    is_linear: bool,
    single_rank: bool,
    lanes_len: usize,
    prefill_last: bool,
    prompt: bool,
    has_keep: bool,
    has_moe_add: bool,
    logits: Logits,
    has_streams: bool,
    taps_on: bool,
    wants_hc4: bool,
    pos0: usize,
    n: usize,
    mtp_prefill_max: usize,
) ?usize {
    if (!enabled or !is_last_layer or is_linear or !single_rank or lanes_len != 0 or prefill_last) return null;
    if (!prompt or has_keep or has_moe_add or logits == .all or n <= 4096) return null;
    const head_mod = @import("cuda_batch_head.zig");
    const streams_need: usize = if (has_streams)
        head_mod.streamsTailRows(logits, true, false, 0, taps_on, wants_hc4, pos0, n, mtp_prefill_max)
    else
        0;
    const logits_need: usize = if (logits == .last) 1 else 0;
    const need = @max(streams_need, logits_need);
    if (need == 0) return 0;
    if (need * 2 > n) return null;
    return need;
}

/// V17 Combiner Hook #1 strip-height selector for L2-hot `in_proj -> GDN` (`TF_THOR_V17_GDN_STRIP_P=1`):
/// emits 128-row-aligned `strip_rows` strips while merging any short final tail (`rem - strip_rows < min_tail`)
/// so every strip stays `>= min_tail` (`>= tl.min_rows` & `>= strip_min_rows`) and hits the exact same quantized basis.
pub fn v17GdnStripStep(rem: usize, strip_rows: usize, min_tail: usize) usize {
    if (rem <= strip_rows or rem - strip_rows < min_tail) return rem;
    return strip_rows;
}

const MediaRopeLutCache = struct {
    mod_handle: u64 = 0,
    func: ?cuda.Function = null,
};
var media_rope_lut_cache: MediaRopeLutCache = .{};

fn resolveMediaRopeLut(mod: cuda.Module) ?cuda.Function {
    const h: u64 = if (mod.handle) |p| @intFromPtr(p) else 0;
    if (h == 0) return null;
    if (media_rope_lut_cache.mod_handle == h) return media_rope_lut_cache.func;
    const f = mod.function(v166_rope_lut_media_symbol) catch {
        media_rope_lut_cache = .{ .mod_handle = h, .func = null };
        return null;
    };
    media_rope_lut_cache = .{ .mod_handle = h, .func = f };
    return f;
}

fn ensureMediaRopeBufs(st: anytype, rows: usize) bool {
    if (st.rope_oom) return false;
    if (st.rope_cos != null and st.rope_sin != null and st.alloc_rope_rows >= rows) return true;
    if (st.rope_cos) |*b| b.free();
    if (st.rope_sin) |*b| b.free();
    st.rope_cos = null;
    st.rope_sin = null;
    st.rope_valid = false;
    const alloc_r = @max(rows, @as(usize, 1024));
    const bytes = alloc_r * wt.half * 4;
    var rc = cuda.DeviceBuffer.alloc(st.d, bytes) catch {
        st.rope_oom = true;
        return false;
    };
    const rs = cuda.DeviceBuffer.alloc(st.d, bytes) catch {
        rc.free();
        st.rope_oom = true;
        return false;
    };
    st.rope_cos = rc;
    st.rope_sin = rs;
    st.alloc_rope_rows = alloc_r;
    return true;
}

const Route20CtaCache = struct {
    mod_handle: u64 = 0,
    func: ?cuda.Function = null,
};
var route_20cta_cache: Route20CtaCache = .{};

fn resolveRoute20Cta(mod: cuda.Module, s: cuda.Stream) ?cuda.Function {
    const h: u64 = if (mod.handle) |p| @intFromPtr(p) else 0;
    if (h == 0) return null;
    if (route_20cta_cache.mod_handle == h) return route_20cta_cache.func;
    // Dynamic shared memory configuration must happen outside CUDA Graph capture.
    if (streamIsCapturing(s)) return null;
    const f = mod.function("tf_thor_route_topk_20cta") catch {
        route_20cta_cache = .{ .mod_handle = h, .func = null };
        return null;
    };
    f.allowDynamicShared(route_20cta_shared) catch {
        route_20cta_cache = .{ .mod_handle = h, .func = null };
        return null;
    };
    route_20cta_cache = .{ .mod_handle = h, .func = f };
    return f;
}

fn thorTakesF32Out(k: *const Kernels, stream: cuda.Stream, m: usize, w: Q4) bool {
    const native = w.native orelse return false;
    const t = k.native_lane.thor orelse return false;
    return t.takesOut(stream, m, native, w.k, .f32);
}
pub const Logits = parts.Logits;
pub const HcKeep = parts.HcKeep;
pub const LayerKeep = parts.LayerKeep;
pub const Keep = parts.Keep;
pub const Span = parts.Span;
pub const MoeAdd = parts.MoeAdd;
pub const pocket_stride = parts.pocket_stride;
pub const Hooks = parts.Hooks;
pub const Mark = parts.Mark;
pub const max_marks = parts.max_marks;
pub const late_rows = parts.late_rows;
pub const late_store = parts.late_store;
pub const late_row_bytes = parts.late_row_bytes;
pub const Kernels = parts.Kernels;
const Gdn = @import("cuda_batch_kernels.zig").Gdn;
pub const Scratch = parts.Scratch;
pub const SeqState = parts.SeqState;
pub const scoreStride = parts.scoreStride;
pub const scoreBytes = parts.scoreBytes;
pub const Lane = parts.Lane;
pub const Model = parts.Model;
const Gather = parts.Gather;

pub fn Pass(comptime Tri: type) type {
    return struct {
        const Self = @This();

        gpa: std.mem.Allocator,
        io: std.Io,
        stream: cuda.Stream,
        tri: Tri,
        k: *const Kernels,
        s: *Scratch,
        m: Model,
        seq: SeqState,
        hooks: Hooks,
        /// A decode round: row r is lanes[r]'s token at its own position and state; empty, the rows continue `seq`.
        lanes: []const Lane = &.{},
        /// V15-C1: batched multi-lane prompt intake mode — projects only each lane's last row (`B` logits, not `total_n`).
        prefill_last: bool = false,
        rows: usize = 0,
        pos0: usize = 0,
        /// The MoE write-back the next layer (or the head) applies first, and the layer it came from.
        pending: ?usize = null,
        /// K slices the last out projection wrote to part (1 when the prompt tile folded them).
        out_slices: usize = out_sk,
        prepared: bool = false,
        /// The pending write-back's branch sits in fp32 in moe_f32 (something added to it, or it is kept).
        pending_f32: bool = false,
        pending_moe_bf16: bool = false,
        moe_fold_hc_layer: ?usize = null,
        moe_fold_hc_wb_done: bool = false,
        moe_fold_hc_next_readout_done: bool = false,
        /// This layer's out projection leaves part's other slices alone; its writeback adds the zero slice once.
        zero_slices: bool = false,
        staged: bool = false,
        lanes_attn: bool = false,
        lanes_attn_grouped: bool = false,
        attn_groups: Attn64GroupPlan = .{},
        attn_rlane_off: usize = 0,
        shared_direct: bool = false,
        y16: bool = false,
        /// V16.6-B2: true while `thor_attn.kv_state.rope_cos/sin` holds this chunk's M-RoPE LUT (always cleared on chunk exit).
        media_rope_ready: bool = false,
        /// V17-B1: when Layer-39 dead-tail skip compacts `[n - need .. n) -> [0 .. need)`, records original chunk `n`.
        l39_orig_rows: usize = 0,
        split: enum { full, pre_ple, post_ple } = .full,
        /// qmm.cu's arithmetic over m rows into out (bf16) or part (fp32 K slices); returns the slices (1 when folded).
        pub fn lane(self: *Self, x: u64, xs: u64, w: Q4, out: u64, part: u64, m: usize, sk: usize) !usize {
            // V15-C2b: when thor_lane owns an RHT4 out_proj at M >= 128, route directly to cuBLASLt NVFP4/MXFP8
            // instead of letting zs.lane fall into qmmf_rht4.matmulF32Slices (which bypasses thor_lane at m <= 512).
            if (part == self.s.part and sk > 1 and self.zero_slices and w.exl3 == null and thorTakesF32Out(self.k, self.stream, m, w)) {
                if (zs.spends(true, sk, m, w.n, self.s.cap)) self.s.part_zero = false;
                try self.k.nativeMatmul(self.stream, x, w.k, m, w.native.?, part, self.s.native_part, .f32);
                return 1;
            }
            if (try zs.lane(self.k, self.stream, self.s, self.zero_slices, x, w, part, m, sk)) |one| return one;
            return tiles.matmul(self.k, self.stream, x, xs, w, out, part, self.s.native_part, tiles.Exl3Scratch.from(self.s), m, sk);
        }
        pub fn sumSlices(self: *Self, part: u64, out: u64, bf16: bool, n: usize, sk: usize) !void {
            return ops.sumSlices(self.k, self.stream, part, out, bf16, n, sk);
        }
        pub fn shiftWindow(self: *Self, win: u64, rows_ptr: u64, stride: usize, n: usize, taps: usize, c: usize) !void {
            return ops.shiftWindow(self.k, self.stream, win, rows_ptr, stride, n, taps, c);
        }
        /// rows x width 16-bit columns from src (src_pitch values a row) to dst (dst_pitch); dst 0: none.
        pub fn copyCols(self: *Self, src: u64, src_pitch: usize, dst: u64, dst_pitch: usize, width: usize, rows: usize) !void {
            return ops.copyCols(self.k, self.stream, src, src_pitch, dst, dst_pitch, width, rows);
        }
        /// The adds to layer `l`'s MoE output: a training pass's, else the model's pockets; null: none there.
        pub fn addAt(self: *const Self, l: usize) ?MoeAdd {
            const m = self.hooks.moe_add orelse self.m.pocket orelse return null;
            return if (m.at(l)) m else null;
        }

        pub fn copy(self: *Self, dst: u64, src: u64, n: usize) !void {
            if (dst == 0 or n == 0) return;
            const d = self.stream.d;
            try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, n, self.stream.handle), "cuMemcpyDtoDAsync");
        }

        fn ownGlue(self: *const Self, comptime entry: []const u8) ?*const @import("cuda_glue.zig").Glue {
            if (comptime !(@hasField(Tri, "own") and @hasField(Tri, "set"))) return null;
            if (self.tri.set == null) return self.tri.own;
            const g = self.tri.own orelse return null;
            return if (g.mixed & @import("cuda_glue.zig").entryBit(entry) != 0) g else null;
        }

        /// A queued copy from pinned host bytes (the scratch's staging), which must stay unchanged until it lands.
        pub fn upload(self: *Self, dst: u64, bytes: []const u8) !void {
            try self.s.upload(dst, bytes);
        }

        // ---- the blocks ----------------------------------------------------------------------------------------

        /// The pending MoE output (or none: mode 0, the streams' sums alone) written back into rows [r0, r0 + n).
        pub fn writeback(self: *Self, r0: usize, n: usize) !void {
            const s = self.s;
            const dummy = s.dummy;
            const h = s.h + r0 * wide * 2;
            const pss = s.pss + r0 * pss_n * 4;
            const inj = s.inj + r0 * streams * 2;
            const rs = self.rows * dims;
            if (self.pending == null) {
                try self.tri.hcWriteback(h, h, pss, dummy, "*bf16", dummy, dummy, "*bf16", dummy, "*bf16", rs, n, dims, streams, 0, 1, 1, 1);
                return;
            }
            self.pending = null;
            if (self.pending_f32) {
                const moe_stride: usize = if (self.pending_moe_bf16) dims * 2 else dims * 4;
                if (try thor_pass.writebackMoeSum(self, r0, n, h, pss, inj, s.moe_f32 + r0 * moe_stride, s.wts + r0 * s.slots * 4)) return;
                // the fp32 branch rounded once, as MODE 2 rounds its sum (a slice of one)
                self.pending_f32 = false;
                self.pending_moe_bf16 = false;
                try self.tri.hcWriteback(h, h, pss, s.moe_f32 + r0 * dims * 4, "*fp32", inj, dummy, "*bf16", dummy, "*bf16", rs, n, dims, streams, 4, 1, 1, 1);
                return;
            }
            const y = s.y + r0 * s.slots * dims * 4;
            const wts = s.wts + r0 * s.slots * 4;
            if (try thor_pass.writebackMoe(self, r0, n, h, pss, inj, y, wts)) return;
            try thor_pass.settleY16(self, r0, n);
            try thor_pass.settleShared(self, r0, n);
            try self.tri.hcWriteback(h, h, pss, dummy, "*bf16", inj, y, "*fp32", wts, "*fp32", rs, n, dims, streams, 2, s.slots - 1, s.slots, 1);
        }
        pub fn readout(self: *Self, hc_w: HcW, r0: usize, n: usize) !void {
            return self.readoutKeep(hc_w, r0, n, .{});
        }
        pub fn readoutKeep(self: *Self, hc_w: HcW, r0: usize, n: usize, keep: HcKeep) !void {
            const s = self.s;
            const h = s.h + r0 * wide * 2;
            const pss = s.pss + r0 * pss_n * 4;
            const inj = s.inj + r0 * streams * 2;
            const norm = s.norm + r0 * wide * 2;
            const act = s.act + r0 * low * 2;
            const xs_act = s.xs_act + r0 * (low / 32) * 4;
            if (hc_w.down.native != null) {
                if (try thor_pass.readoutHc(self, hc_w, r0, n, keep)) return;
                if (std.meta.eql(keep, HcKeep{}) and hc.promptFused(self, hc_w, n)) return tiles.readoutFused(self.tri, self.k, self.stream, self.s, hc_w, r0, n);
                try self.tri.hcNormalize(h, pss, hc_w.scale.ptr, norm, eps, n, dims, streams);
                return hc.readoutNative(self, hc_w, r0, n);
            }
            if (n >= self.k.forms.readout_rows and self.tri.readoutTilesOwned() and std.meta.eql(keep, HcKeep{})) return tiles.readout(self.tri, self.k, self.stream, self.s, hc_w, r0, n);
            try self.copy(keep.h, h, n * wide * 2);
            if (hc_sk * n * hc_w.n_down * 4 > s.hc_part_bytes) return error.UnexpectedTensor;
            try self.tri.hcDown(h, pss, hc_w.scale.ptr, norm, hc_w.down.w.ptr, hc_w.down.s.ptr, hc_w.down.b.ptr, s.dn, s.hc_part, eps, n, hc_w.n_down, wide, dims, dims / 256, streams, hc_sk);
            if (keep.v != 0) try self.sumSlices(s.hc_part, keep.v, false, n * hc_w.n_down, hc_sk);
            const inj_ptr = if (hc_w.has_inj == 1) inj else act;
            try self.tri.hcReduceAct(s.hc_part, act, xs_act, inj_ptr, hc_sk, n, streams, low, hc_w.n_down, hc_w.has_inj);
            const mixed = s.mixed + r0 * dims * 2;
            const xsm = s.xsm + r0 * (dims / 32) * 4;
            if (keep.up != 0) {
                try self.tri.hcUpmixUp(act, xs_act, hc_w.up.w.ptr, hc_w.up.s.ptr, hc_w.up.b.ptr, norm, mixed, xsm, keep.up, n, wide, low, dims, streams);
            } else try self.tri.hcUpmix(act, xs_act, hc_w.up.w.ptr, hc_w.up.s.ptr, hc_w.up.b.ptr, norm, mixed, xsm, n, wide, low, dims, streams);
            try self.copy(keep.normed, norm, n * wide * 2);
            if (hc_w.has_inj == 1) try self.copy(keep.inject, inj, n * streams * 2);
        }

        pub fn pleBlock(self: *Self, lw: *const Layer, ids: []const u32) !void {
            const s = self.s;
            const n = self.rows;
            // the rows' n-gram embeddings (host gathers from the mapped table) are already uploaded by `stage`
            _ = ids;
            _ = try self.lane(s.ple_emb, s.ple_xs, lw.key, s.ple_keys, s.dummy, n, 1);
            const vsk = try self.lane(s.ple_emb, s.ple_xs, lw.val, s.dummy, s.ple_part, n, 4);
            try self.sumSlices(s.ple_part, s.ple_vals, true, n * dims, vsk);
            if (self.lanes.len == 0 and self.hooks.tail == null and self.hooks.prompt and dims % 128 == 0 and streams == 4) {
                var cuts_arr: [2]usize = .{ 0, 0 };
                var ci: usize = 0;
                for (self.hooks.marks) |mk| {
                    if (mk.base != 0 and mk.at > self.pos0 and mk.at <= self.pos0 + n) {
                        if (ci < 2) {
                            cuts_arr[ci] = mk.at - self.pos0;
                            ci += 1;
                        }
                    }
                }
                if (self.ownGlue("_ple_gate")) |g| {
                    if (self.ownGlue("_ple_conv") != null and g.hasPleVec()) {
                        if (v17PleFuseEnabled() and dims == 2048 and streams == 4) {
                            if (resolveV17Ple(g.hc)) |vp| {
                                var r0: usize = 0;
                                while (r0 < n) {
                                    const m = @min(v17_ple_strip_rows, n - r0);
                                    var ga: cuda.Args = .{};
                                    for ([_]u64{ s.ple_keys, s.ple_vals, s.h, lw.nk.ptr, lw.nq.ptr, s.ple_gated, s.ple_pss }) |v| ga.add(v);
                                    ga.add(eps);
                                    ga.add(cint(r0));
                                    try cuda.launch.launch(vp.gate, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 128 } }, self.stream, &ga);
                                    var ca: cuda.Args = .{};
                                    for ([_]u64{ s.ple_vals, s.ple_gated, s.ple_pss, lw.nc.ptr, self.seq.tail.ptr, lw.ple_cw.ptr, s.h, s.h, s.ple_nrow }) |v| ca.add(v);
                                    for ([_]c_int{ cint(r0), cint(m), cint(n), cint(dims), cint(cuts_arr[0]), cint(cuts_arr[1]) }) |v| ca.add(v);
                                    try cuda.launch.launch(vp.conv, .{ .grid = .{ .x = @intCast(cdiv(m, 64)), .y = @intCast(dims / 256) }, .block = .{ .x = 256 } }, self.stream, &ca);
                                    r0 += m;
                                }
                                try marks.tails(self);
                                try self.shiftWindow(self.seq.tail.ptr, s.ple_nrow, wide, n, ple_tail_n, wide);
                                return;
                            }
                        }
                        try g.pleGateVec(self.stream, s.ple_keys, s.ple_vals, s.h, lw.nk.ptr, lw.nq.ptr, s.ple_gated, s.ple_pss, eps, n, dims, streams);
                        try g.pleConvVec(self.stream, s.ple_vals, s.ple_gated, s.ple_pss, lw.nc.ptr, self.seq.tail.ptr, lw.ple_cw.ptr, s.h, s.h, s.ple_nrow, n, dims, cuts_arr[0], cuts_arr[1]);
                        try marks.tails(self);
                        try self.shiftWindow(self.seq.tail.ptr, s.ple_nrow, wide, n, ple_tail_n, wide);
                        return;
                    }
                }
            }
            try self.tri.pleGate(s.ple_keys, s.ple_vals, s.h, lw.nk.ptr, lw.nq.ptr, s.ple_gated, s.ple_pss, eps, n, dims, streams);
            if (self.lanes.len == 0) {
                try self.tri.pleConv(s.ple_gated, s.ple_pss, lw.nc.ptr, self.seq.tail.ptr, lw.ple_cw.ptr, s.h, s.h, s.ple_nrow, eps, n, dims, streams, 4, 3);
                try marks.tails(self);
                try self.shiftWindow(self.seq.tail.ptr, s.ple_nrow, wide, n, ple_tail_n, wide);
                return;
            }
            if (self.lanes.len >= 2 and self.lanes.len <= parts.dev_max_lanes and self.m.layers.len > 1 and self.tri.hasPleLanes()) {
                var widest: usize = 0;
                for (self.lanes) |l| widest = @max(widest, l.rows);
                const jobs = s.lanes_dev + parts.dev_ple_off;
                try self.tri.pleConvLanes(s.ple_gated, s.ple_pss, lw.nc.ptr, lw.ple_cw.ptr, s.h, s.ple_nrow, jobs, eps, widest, self.lanes.len, dims, streams, 4, 3);
                try self.tri.pleShiftLanes(s.ple_nrow, jobs, self.lanes.len, ple_tail_n, wide);
                return;
            }
            // shared rounds: each lane's rows convolved over its own stream's tail, the launch its lone pass makes
            var row0: usize = 0;
            for (self.lanes) |l| {
                const g = row0 * wide * 2;
                try self.tri.pleConv(s.ple_gated + g, s.ple_pss + row0 * streams * 4, lw.nc.ptr, l.seq.tail.ptr, lw.ple_cw.ptr, s.h + g, s.h + g, s.ple_nrow + g, eps, l.rows, dims, streams, 4, 3);
                try self.shiftWindow(l.seq.tail.ptr, s.ple_nrow + g, wide, l.rows, ple_tail_n, wide);
                row0 += l.rows;
            }
        }

        /// V17 Combiner Hook #1: `S=512` L2-hot `in_proj -> GDN` macro-strip pipeline (`TF_THOR_V17_GDN_STRIP_P=1`,
        /// default OFF -> 100% V16.6 invariant).
        /// Keeps `P_strip` (`512 * 12352 * 2 B = 12.06 MiB`) + `W_in_proj` (`13.58 MiB`) = `25.64 MiB < 32 MiB L2`
        /// resident inside L2, eliminating ~23.2 GB/pass of LPDDR5X traffic on `s.proj` (`+0.000000` dNLL bit-exact).
        fn tryV17GdnStripP(self: *Self, lw: *const Layer, li: usize, keep: LayerKeep) !bool {
            const tg = self.k.thor_gdn orelse return false;
            const raw_strip = tg.v17StripPRows();
            if (raw_strip == 0) return false;
            const s = self.s;
            const n = self.rows;
            const h = lw.heads;
            if (!self.hooks.prompt or !h.eql(.full) or self.lanes.len != 0 or self.m.collective != null) return false;
            if (keep.proj != 0 or keep.hist != 0 or keep.log != 0) return false;
            if (n < 64 or !self.k.forms.gdn_fused or !tg.supportsMx8()) return false;
            if (lw.dense_cut != null or lw.proj.exl3 != null or lw.out.exl3 != null) return false;
            const proj_w = lw.proj.native orelse return false;
            const out_w = lw.out.native orelse return false;
            if (out_w.k != gdn.value_dim) return false;
            const tl = self.k.native_lane.thor orelse return false;

            const min_tail = @max(tl.min_rows, cuda.thor_lane.strip_min_rows);
            const strip_rows = if (raw_strip >= tl.min_rows) raw_strip else ((tl.min_rows + 127) & ~@as(usize, 127));
            if (n < strip_rows + min_tail) return false;
            if (!tl.takesStrip(self.stream, min_tail, proj_w, dims, .bf16)) return false;
            if (!tl.takesStrip(self.stream, strip_rows, proj_w, dims, .bf16)) return false;
            const full_kind = tl.weightActKind(n, proj_w) orelse return false;
            if (tl.weightActKind(min_tail, proj_w) != full_kind or tl.weightActKind(strip_rows, proj_w) != full_kind) return false;

            var has_end_mark = false;
            for (self.hooks.marks) |m| {
                if (m.base == 0 or m.at <= self.pos0 or m.at > self.pos0 + n) continue;
                if (m.at < self.pos0 + n) return false;
                has_end_mark = true;
            }

            // Acquire MXFP8 output buffer for `out_proj` on Bank 1 (disjoint from `s.mixed` on Bank 0),
            // and register it in `PrequantPool` immediately so any fallback quant inside `in_proj` cannot alias it.
            const sl = cuda.thor_lane.tryAcquireWeightMxfp8(self.stream, n, out_w) orelse return false;
            cuda.thor_lane.publishPrequantGlobal(self.stream, s.gout, gdn.value_dim, n, gdn.value_dim, sl.x_q, sl.x_sf, .mx8, 1);
            errdefer cuda.thor_lane.clearPrequantGlobal();

            const pw = h.projWidth();
            const cd = h.convDim();
            const st_dst = if (keep.state_out != 0) keep.state_out else self.seq.state[li].ptr;
            const sfmt = self.seq.gdn_state_fmt;
            const state_elems = h.nv * gdn.dk * gdn.dv;
            const rec_s: ?@import("cuda_gdn_recover.zig").RecoverSsm = if (sfmt != .f32)
                (self.k.gdn_recover orelse return error.UnexpectedTensor)
            else
                null;
            if (rec_s) |rs| {
                try rs.convertCompactToF32(self.stream, sfmt, self.seq.state[li].ptr, s.gdn_state_f32, state_elems);
            }

            const empty_cuts: [parts.max_marks]gdn_fused.Cut = .{ .{}, .{} };
            var row_off: usize = 0;
            while (row_off < n) {
                const cur = v17GdnStripStep(n - row_off, strip_rows, min_tail);
                // 1. Run `in_proj` for `[row_off .. row_off + cur)` into L2-hot `s.proj` (`P_strip`, 12.06 MiB @ S=512).
                try tl.runStrip(self.stream, s.mixed + row_off * dims * 2, dims, cur, proj_w, s.proj, .bf16);
                // 2. Run fused GDN on `P_strip` (`in.conv` holds exact 3-row causal tail from prior strip / prefix).
                //    Worker C's `DISCARD_P` strictly preserves `[cur - 3 .. cur)` Q/K/V rows in `P_strip`.
                const st_in: u64 = if (sfmt != .f32)
                    s.gdn_state_f32
                else if (row_off == 0)
                    self.seq.state[li].ptr
                else
                    st_dst;
                const st_out: u64 = if (sfmt != .f32) s.gdn_state_f32 else st_dst;
                const strip_in: gdn_fused.In = .{
                    .proj = s.proj,
                    .conv = self.seq.conv[li].ptr,
                    .cw = lw.cw.ptr,
                    .a_log = lw.a_log.ptr,
                    .dt = lw.dt.ptr,
                    .state = st_in,
                    .state_out = st_out,
                    .norm = lw.norm.ptr,
                    .heads = h,
                    .cuts = empty_cuts,
                };
                try tg.launchMx8Strip(self.stream, strip_in, cur, row_off, n, sl.x_q, sl.x_sf);
                // 3. Save trailing 3 rows of `P_strip` into `self.seq.conv[li]` BEFORE next strip overwrites `s.proj`.
                try self.shiftWindow(self.seq.conv[li].ptr, s.proj, pw, cur, gdn.taps - 1, cd);
                row_off += cur;
            }

            if (rec_s) |rs| {
                try rs.convertF32ToCompact(self.stream, sfmt, s.gdn_state_f32, st_dst, state_elems);
            }
            if (has_end_mark) {
                const snap_at = @import("cuda_snap.zig").layout;
                const seq_sizes = @import("cuda_seq_bytes.zig");
                const st_bytes = seq_sizes.stateBytesFmt(.full, sfmt);
                for (self.hooks.marks) |m| {
                    if (m.base == 0 or m.at != self.pos0 + n) continue;
                    try self.copy(m.base + snap_at.conv(li), self.seq.conv[li].ptr, snap_at.conv_size);
                    try self.copy(m.base + snap_at.stateFmt(li, sfmt), st_dst, st_bytes);
                }
            }
            self.out_slices = try split_lane.out(self, s.gout, s.gxs, lw);
            return true;
        }

        /// V19 Combiner Hook #1: Direct 2D (G=2 S=640 c=10 ov=1) L2-resident GDN pipeline (`TF_THOR_V19_GDN_2D_G4=1`,
        /// default OFF -> 100% Step-0 invariant). Skips standalone `in_proj`, standalone GDN scan, AND `conv_tail_from_proj`
        /// copy (`compat_tail_to_proj = false`, writing final 3-row conv tail straight to `self.seq.conv[li]`).
        fn tryV19Gdn2dG4(self: *Self, lw: *const Layer, li: usize, keep: LayerKeep) !bool {
            const tg = self.k.thor_gdn orelse return false;
            if (!tg.v19Gdn2dG4Enabled()) return false;
            const s = self.s;
            const n = self.rows;
            const h = lw.heads;
            if (!self.hooks.prompt or !h.eql(.full) or self.lanes.len != 0 or self.m.collective != null) return false;
            if (keep.proj != 0 or keep.hist != 0 or keep.log != 0) return false;
            if (n < 256 or !self.k.forms.gdn_fused or !tg.supportsMx8()) return false;
            if (lw.dense_cut != null or lw.proj.exl3 != null or lw.out.exl3 != null) return false;
            const proj_w = lw.proj.native orelse return false;
            const out_w = lw.out.native orelse return false;
            if (out_w.k != gdn.value_dim) return false;
            const tl = self.k.native_lane.thor orelse return false;

            var has_end_mark = false;
            for (self.hooks.marks) |m| {
                if (m.base == 0 or m.at <= self.pos0 or m.at > self.pos0 + n) continue;
                if (m.at < self.pos0 + n) return false;
                has_end_mark = true;
            }

            const sl = cuda.thor_lane.tryAcquireWeightMxfp8(self.stream, n, out_w) orelse return false;
            const st_dst = if (keep.state_out != 0) keep.state_out else self.seq.state[li].ptr;
            const sfmt = self.seq.gdn_state_fmt;
            const state_elems = h.nv * gdn.dk * gdn.dv;
            const rec_s: ?@import("cuda_gdn_recover.zig").RecoverSsm = if (sfmt != .f32)
                (self.k.gdn_recover orelse return error.UnexpectedTensor)
            else
                null;
            if (rec_s) |rs| {
                try rs.convertCompactToF32(self.stream, sfmt, self.seq.state[li].ptr, s.gdn_state_f32, state_elems);
            }

            const empty_cuts: [parts.max_marks]gdn_fused.Cut = .{ .{}, .{} };
            const gdn_in: gdn_fused.In = .{
                .proj = s.proj,
                .conv = self.seq.conv[li].ptr,
                .cw = lw.cw.ptr,
                .a_log = lw.a_log.ptr,
                .dt = lw.dt.ptr,
                .state = if (sfmt != .f32) s.gdn_state_f32 else self.seq.state[li].ptr,
                .state_out = if (sfmt != .f32) s.gdn_state_f32 else st_dst,
                .norm = lw.norm.ptr,
                .heads = h,
                .cuts = empty_cuts,
            };
            // Note: runGdn2dG4 consumes upstream PrequantPool (`s.mixed`) while avoiding `[sl.x_q, sl.x_q + out_lay.total)`.
            // Publish `s.gout` AFTER runGdn2dG4 succeeds so upstream `s.mixed` prequant is never clobbered!
            const ran = try tg.runGdn2dG4(tl, self.stream, s.mixed, dims, proj_w, gdn_in, n, sl.x_q, sl.x_sf, false);
            if (!ran) return false;

            cuda.thor_lane.publishPrequantGlobal(self.stream, s.gout, gdn.value_dim, n, gdn.value_dim, sl.x_q, sl.x_sf, .mx8, 1);
            errdefer cuda.thor_lane.clearPrequantGlobal();

            if (rec_s) |rs| {
                try rs.convertF32ToCompact(self.stream, sfmt, s.gdn_state_f32, st_dst, state_elems);
            }
            if (has_end_mark) {
                const snap_at = @import("cuda_snap.zig").layout;
                const seq_sizes = @import("cuda_seq_bytes.zig");
                const st_bytes = seq_sizes.stateBytesFmt(.full, sfmt);
                for (self.hooks.marks) |m| {
                    if (m.base == 0 or m.at != self.pos0 + n) continue;
                    try self.copy(m.base + snap_at.conv(li), self.seq.conv[li].ptr, snap_at.conv_size);
                    try self.copy(m.base + snap_at.stateFmt(li, sfmt), st_dst, st_bytes);
                }
            }
            self.out_slices = try split_lane.out(self, s.gout, s.gxs, lw);
            return true;
        }

        pub fn gdnBlock(self: *Self, lw: *const Layer, layer: usize, li: usize, keep: LayerKeep) !void {
            if (try self.tryV19Gdn2dG4(lw, li, keep)) return;
            if (try self.tryV17GdnStripP(lw, li, keep)) return;
            const s = self.s;
            const n = self.rows;
            const h = lw.heads;
            const g = try self.k.gdnSet(h); // before any launch: the full kernels, or the _h8 twins for a rank's half
            const pw = h.projWidth();
            const cd = h.convDim();
            _ = try self.lane(s.mixed, s.xsm, lw.proj, s.proj, s.dummy, n, 1);
            // a lone pass keeps its projection and conv window (RecoverSSM fuses keep + shift into one launch)
            const rec = self.lanes.len == 0 and keep.log != 0 and keep.state_out == 0 and self.k.gdn_recover != null and h.eql(.full);
            if (self.lanes.len == 0 and !rec) {
                try self.copy(keep.proj, s.proj, n * pw * 2);
                try self.copy(keep.hist, self.seq.conv[li].ptr, (gdn.taps - 1) * cd * 2);
            }
            // every row's conv, norms and gates, the recurrence, then the gated norm: the one-block chain's bits
            const fused = self.lanes.len == 0 and (n >= 64 or marks.inPass(self)) and self.k.forms.gdn_fused;
            const cuts = try marks.cuts(self, li, fused);
            if (fused and keep.log != 0) return error.UnexpectedTensor;
            if (fused) {
                // the three in one kernel a value head: the same per-row op sequences, no fp32 rows through memory
                const st_dst = if (keep.state_out != 0) keep.state_out else self.seq.state[li].ptr;
                const sfmt = self.seq.gdn_state_fmt;
                if (sfmt != .f32) {
                    const rec_s = self.k.gdn_recover orelse return error.UnexpectedTensor;
                    const state_elems = h.nv * gdn.dk * gdn.dv;
                    try rec_s.convertCompactToF32(self.stream, sfmt, self.seq.state[li].ptr, s.gdn_state_f32, state_elems);
                    const in: gdn_fused.In = .{ .proj = s.proj, .conv = self.seq.conv[li].ptr, .cw = lw.cw.ptr, .a_log = lw.a_log.ptr, .dt = lw.dt.ptr, .state = s.gdn_state_f32, .state_out = s.gdn_state_f32, .norm = lw.norm.ptr, .heads = h, .cuts = cuts };
                    if (self.k.thor_gdn != null and h.eql(.full)) {
                        try thor_pass.gdnLaunch(self, self.k.thor_gdn.?, g.fused, lw, in, n, s.gout, s.gxs, s.gq, .{ .rec = rec_s, .fmt = sfmt });
                    } else {
                        try gdn_fused.launchCompactCuts(g.fused, self.stream, in, n, s.gout, s.gxs, rec_s, sfmt);
                    }
                    try rec_s.convertF32ToCompact(self.stream, sfmt, s.gdn_state_f32, st_dst, state_elems);
                } else {
                    const st = self.seq.state[li].ptr;
                    const in: gdn_fused.In = .{ .proj = s.proj, .conv = self.seq.conv[li].ptr, .cw = lw.cw.ptr, .a_log = lw.a_log.ptr, .dt = lw.dt.ptr, .state = st, .state_out = st_dst, .norm = lw.norm.ptr, .heads = h, .cuts = cuts };
                    if (self.k.thor_gdn != null and h.eql(.full)) try thor_pass.gdnLaunch(self, self.k.thor_gdn.?, g.fused, lw, in, n, s.gout, s.gxs, s.gq, null) else try gdn_fused.launch(g.fused, self.stream, in, n, s.gout, s.gxs);
                }
            } else if (self.lanes.len == 0 and keep.log != 0) {
                try late.runSolo(self, lw, li, keep);
            } else if (self.lanes.len == 0) {
                try self.gdnFront(g, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, s.gk, s.gv, s.ggb);
                const sfmt = self.seq.gdn_state_fmt;
                if (sfmt != .f32) {
                    const rec_s = self.k.gdn_recover orelse return error.UnexpectedTensor;
                    if (keep.state_out == 0 and h.eql(.full)) {
                        var rt: @import("cuda_gdn_recover.zig").RecoverLanes = .{ .n = 1 };
                        rt.l[0] = .{ .state = self.seq.state[li].ptr, .log = 0, .ctl = 0, .row0 = 0, .rows = @intCast(n) };
                        try rec_s.lanesChainFmt(self.stream, s.gq, s.gk, s.gv, s.ggb, s.ys, rt, sfmt);
                    } else {
                        const state_elems = h.nv * gdn.dk * gdn.dv;
                        try rec_s.convertCompactToF32(self.stream, sfmt, self.seq.state[li].ptr, s.gdn_state_f32, state_elems);
                        try self.gdnChain(g, h, s.gq, s.gk, s.gv, s.ggb, s.gdn_state_f32, 0, n, s.ys);
                        try rec_s.convertF32ToCompact(self.stream, sfmt, s.gdn_state_f32, if (keep.state_out != 0) keep.state_out else self.seq.state[li].ptr, state_elems);
                    }
                } else {
                    try self.gdnChain(g, h, s.gq, s.gk, s.gv, s.ggb, self.seq.state[li].ptr, keep.state_out, n, s.ys);
                }
            } else if (try self.tryV16GdnLanes(lw, li)) {
                // V16-C2: fused lanes_front_keep_shift + barrier-free warp-shuffle RecoverSSM v16
            } else if (!try gdn_lanes.once(self, lw, layer, li)) {
                try late.sharedFallback(self, g, lw, layer, li);
            }
            if (!fused) {
                if (self.k.gdn_recover) |rec_n| {
                    if (rec_n.v16_opt and rec_n.gdn_norm_v16 != null and h.eql(.full)) {
                        try rec_n.gdnNormV16(self.stream, s.ys, s.proj, lw.norm.ptr, eps, s.gout, s.gxs, n);
                    } else {
                        try gdn_fused.norm(g.norm, self.stream, s.ys, s.proj, lw.norm.ptr, s.gout, s.gxs, n, h);
                    }
                } else {
                    try gdn_fused.norm(g.norm, self.stream, s.ys, s.proj, lw.norm.ptr, s.gout, s.gxs, n, h);
                }
            }
            if (self.lanes.len == 0 and !rec) try self.shiftWindow(self.seq.conv[li].ptr, s.proj, pw, n, gdn.taps - 1, cd);
            self.out_slices = try split_lane.out(self, s.gout, s.gxs, lw);
        }

        /// V16-C2: Fused `gdn_lanes_front_keep_shift_dev_v32_v16` + barrier-free `lanesChainDevFmt` (`*_v16`).
        /// Strictly opt-in (`rec.v16_opt == true` via `TF_THOR_V16_RECOVER_OPT=1`); 100% bit-exact.
        fn tryV16GdnLanes(self: *Self, lw: *const Layer, li: usize) !bool {
            if (self.lanes.len < 2 or self.lanes.len > parts.dev_max_lanes or self.m.collective != null or !lw.heads.eql(.full)) return false;
            const s = self.s;
            if (!s.lanes_dev_gdn_ok or s.lanes_dev == 0) return false;
            const rec = self.k.gdn_recover orelse return false;
            if (!rec.v16_opt or rec.lanes_front_keep_shift_dev_v16 == null) return false;
            const sfmt = self.lanes[0].seq.gdn_state_fmt;
            for (self.lanes[1..]) |l| if (l.seq.gdn_state_fmt != sfmt) return error.UnexpectedTensor;
            if (sfmt == .f32 and rec.lanes_chain_dev == null) return false;
            if (!rec.supportsFmt(sfmt)) return false;
            const dev_base = s.lanes_dev;
            try rec.lanesFrontKeepShiftDevV16(
                self.stream,
                lw.cw.ptr,
                lw.a_log.ptr,
                lw.dt.ptr,
                s.gq,
                s.gk,
                s.gv,
                s.ggb,
                self.lanes.len,
                dev_base + parts.dev_front_off + li * parts.dev_front_stride,
                dev_base + parts.dev_keep_off + li * parts.dev_keep_stride,
            );
            try rec.lanesChainDevFmt(
                self.stream,
                s.gq,
                s.gk,
                s.gv,
                s.ggb,
                s.ys,
                self.lanes.len,
                dev_base + parts.dev_recover_off + li * parts.dev_recover_stride,
                sfmt,
            );
            return true;
        }

        /// fn_gdn_front over `rows` projection rows after the conv window `conv`.
        pub fn gdnFront(self: *Self, g: *const Gdn, lw: *const Layer, proj: u64, conv: u64, rows: usize, gq: u64, gk: u64, gv: u64, ggb: u64) !void {
            var f: cuda.Args = .{};
            f.add(proj);
            f.add(conv);
            f.add(lw.cw.ptr);
            f.add(lw.a_log.ptr);
            f.add(lw.dt.ptr);
            f.add(gq);
            f.add(gk);
            f.add(gv);
            f.add(ggb);
            try cuda.launch.launch(g.front, .{ .grid = .{ .x = @intCast(rows), .y = lw.heads.nk + lw.heads.nv }, .block = .{ .x = 256 } }, self.stream, &f);
        }

        /// fn_gdn_rows over `rows` rows from `state`, in place or (state_out) to fn_gdn_rows_to's; readouts into ys.
        pub fn gdnChain(self: *Self, g: *const Gdn, h: Heads, gq: u64, gk: u64, gv: u64, ggb: u64, state: u64, state_out: u64, rows: usize, ys: u64) !void {
            var a: cuda.Args = .{};
            a.add(gq);
            a.add(gk);
            a.add(gv);
            a.add(ggb);
            a.add(state);
            const form = gdn.chainForm(rows, state_out, self.k.forms.gdn_chain_tpr);
            if (form == .chain_tpr) {
                // two threads a state row (fn_gdn_chain_tpr), fn_gdn_rows' bits; in place without a rollback copy
                a.add(if (state_out != 0) state_out else state);
                a.add(cint(rows));
                a.add(ys);
                return cuda.launch.launch(g.chain_tpr, .{ .grid = .{ .x = h.nv }, .block = .{ .x = 256 }, .shared = parts.chain_tpr_smem }, self.stream, &a);
            }
            if (state_out != 0) a.add(state_out);
            a.add(cint(rows));
            a.add(ys);
            try cuda.launch.launch(if (form == .chain_to) g.chain_to else g.chain, .{ .grid = .{ .x = h.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, self.stream, &a);
        }

        pub fn attnBlock(self: *Self, lw: *const Layer, ai: usize) !void {
            return self.attnBlockKeep(lw, ai, .{});
        }

        /// Projection, rope and only the KV/indexer cache writes for a prompt whose proposal outputs are unread.
        pub fn attnBlockCache(self: *Self, lw: *const Layer, ai: usize) !void {
            return @import("cuda_batch_cache.zig").block(self, lw, ai);
        }

        /// V19 Combiner Hook #2 (`wGDN x wDSA`): `W_qkv` split (`W_gate` [n, 4096] + `S=1,280` L2-hot `PA_qkv_strip` [cur, 5760])
        /// paired with `prepKv4LutStrip(..., discard_p=true)` and `runKv4OptContigGate(..., gate_stride=4096)`!
        /// Active ONLY when BOTH `TF_THOR_V19_QKV_SPLIT=1` AND `TF_THOR_V19_KV4_STRIP_L2=1` (both default OFF).
        /// Reuses `s.proj` with ZERO extra VRAM (`y_gate` at offset 0, `y_pa_strip` after `align256(n * 4096 * 2)`).
        fn tryV19AttnQkvSplit(
            self: *Self,
            lw: *const Layer,
            ai: usize,
            keep: LayerKeep,
            gated_out: u64,
            start_g0: usize,
        ) !bool {
            const tl = self.k.native_lane.thor orelse return false;
            if (!tl.v19_qkv_split_on) return false;
            const ta = self.k.thor_attn orelse return false;
            if (!ta.useV19Kv4StripL2() or ta.kv_state == null) return false;
            const s = self.s;
            const n = self.rows;
            const h = lw.heads;
            if (!self.hooks.prompt or !self.seq.kv_nvfp4 or self.seq.media != null or self.lanes.len != 0 or !h.eql(.full)) return false;
            if (self.m.collective != null or n < 256) return false;
            if (keep.pq != 0 or keep.pk != 0 or keep.pv != 0) return false;
            if (lw.dense_cut != null or lw.proj.exl3 != null) return false;
            const proj_w = lw.proj.native orelse return false;
            if (proj_w.n != 9856 or proj_w.k != dims) return false;
            if (h.q != 16 or h.kv != 2 or wt.index_heads != 4 or wt.index_dim != 128 or wt.half != 32) return false;

            const thor_attn_mod = @import("cuda_thor_attn.zig");
            const thor_sel_mod = @import("cuda_thor_select.zig");
            const pg = self.seq.pg;
            const tail_span = n - start_g0;
            const need_attn = (tail_span > 0);
            const fused = need_attn and tail_span > att_rows and self.tri.fusedAttentionOwned();
            const use_compact = fused and ta.useCompactSelect() and self.k.thor_select != null and tail_span >= thor_sel_mod.min_rows;
            const group: usize = if (!fused) att_rows else if (use_compact) ta.fusedRows() else parts.fused_rows;
            const tail_rem = if (need_attn) (tail_span % group) else 0;
            const all_tc = fused and (tail_rem == 0 or tail_rem >= thor_attn_mod.tc_min_rows) and
                group <= thor_attn_mod.tc_max_rows and (self.pos0 + n) <= thor_attn_mod.tc_key_reach and
                thor_attn_mod.keyLimit(self.pos0 + n, self.seq.cap) <= ta.bf16_kv_max_keys;

            // When attention runs (`need_attn`), guarantee fused contig-gate TC path handles 100% of groups so legacy
            // interleaved `attnGate` (stride 9856) is never needed! When `need_attn == false` (L39 dead-tail need=0),
            // we skip `W_gate` completely and only populate KV/IKC/pooled caches!
            if (need_attn) {
                const fwd_kv4_fn = if (pg.pt != 0) ta.tc_fwd_kv4_paged else ta.tc_fwd_kv4;
                const can_fuse_gate = gated_out != 0 and (lw.out.native != null or lw.out.exl3 != null) and
                    self.ownGlue("_attn_gate") != null and ta.useFusedGate();
                if (!all_tc or !can_fuse_gate or ta.tc_union == null or fwd_kv4_fn == null or ta.tc_scratch == null) return false;
            }

            const raw_strip = ta.v19_kv4_strip_rows;
            const strip_rows: usize = @max(@as(usize, 256), (raw_strip / 128) * 128);
            const min_tail: usize = @max(tl.min_rows, cuda.thor_lane.strip_min_rows);
            const plan_qkv = @import("cuda_thor_gdn.zig").v19Gdn2dStripPlan(n, strip_rows, min_tail);
            if (plan_qkv.n_strips == 0 or plan_qkv.max_rows < 64) return false;

            const gate_bytes = if (need_attn) std.mem.alignForward(usize, n * 4096 * 2, 256) else 0;
            const strip_bytes = plan_qkv.max_rows * thor_attn_mod.v19_compact_qkv_pw * 2;
            if (gate_bytes + strip_bytes > s.cap * parts.proj_row * 2) return false;

            const split = tl.getQkvSplit(proj_w) orelse (try tl.prepareQkvSplit(self.stream, proj_w)) orelse return false;
            const inp = (try tl.acquireSplitInput(self.stream, s.mixed, dims, n, dims, split.kind, 0, 0)) orelse return false;

            const y_gate: u64 = s.proj;
            const y_pa_strip: u64 = s.proj + gate_bytes;
            const kc = self.seq.kc[ai].ptr;
            const vc = self.seq.vc[ai].ptr;
            const ikc = self.seq.ikc[ai].ptr;
            const pooled = self.seq.pooled[ai].ptr;
            const at: RowsAt = .{ .pos = s.pos, .q = s.q, .iq = s.iq, .ao = s.ao };

            // 1. Run contiguous `W_gate` [n, 4096] once (skipped when L39 need=0!).
            if (need_attn) {
                try tl.runQkvGate(self.stream, split, inp, y_gate);
            }

            // 2. Pin `W_qkv_idx` (6.33 MiB) in L2 and stream `S=1,280` L2-hot `PA_qkv_strip` -> `prepKv4LutStrip(discard_p=true)`.
            const pinned = tl.pinSubWeightL2(self.stream, split.qkv_idx, 1.0);
            defer if (pinned) tl.unpinL2(self.stream);
            var r0: usize = 0;
            while (r0 < n) {
                const cur = @import("cuda_thor_gdn.zig").v19Gdn2dStripStep(n - r0, strip_rows, min_tail);
                try tl.runQkvIdxStrip(self.stream, split, inp, r0, cur, y_pa_strip);
                const ok = try ta.prepKv4LutStrip(
                    self.stream,
                    y_pa_strip,
                    at.pos,
                    self.pos0,
                    r0,
                    cur,
                    n,
                    thor_attn_mod.v19_compact_qkv_pw,
                    lw.q_scale.ptr,
                    lw.k_scale.ptr,
                    lw.i_scale.ptr,
                    s.inv,
                    at.q,
                    kc,
                    vc,
                    at.iq,
                    ikc,
                    eps,
                    h,
                    self.seq.cap,
                    pg,
                    fused,
                    fused,
                    all_tc,
                    true,
                );
                if (!ok) return error.UnexpectedTensor;
                r0 += cur;
            }
            try self.tri.qsaPool(ikc, pooled, at.pos, lw.ik_scale.ptr, s.inv, eps, n, pg);

            if (need_attn) {
                const gate_done = try self.attnRowsGateFromMode(lw, ai, y_gate, n, at, gated_out, start_g0, true, true);
                if (!gate_done) return error.UnexpectedTensor;
            }
            return true;
        }

        /// attnBlock, keeping its q|gate, k and v projections and o_proj's input.
        pub fn attnBlockKeep(self: *Self, lw: *const Layer, ai: usize, keep: LayerKeep) !void {
            const s = self.s;
            const n = self.rows;
            const pa = s.proj;
            const h = lw.heads;
            const pn = h.projN();
            const gated_pre = if (keep.gated != 0) keep.gated else s.gated;
            if (try self.tryV19AttnQkvSplit(lw, ai, keep, gated_pre, 0)) {
                self.out_slices = try split_lane.out(self, gated_pre, s.gxs_attn, lw);
                return;
            }
            _ = try self.lane(s.mixed, s.xsm, lw.proj, pa, s.dummy, n, 1);
            const qw2 = h.q * 2 * head_dim;
            const kw = h.kv * head_dim;
            try self.copyCols(pa, pn, keep.pq, qw2, qw2, n);
            try self.copyCols(pa + qw2 * 2, pn, keep.pk, kw, kw, n);
            try self.copyCols(pa + (qw2 + kw) * 2, pn, keep.pv, kw, kw, n);
            const gated = if (keep.gated != 0) keep.gated else s.gated;
            var gate_done = false;
            if (self.lanes_attn) {
                try batch_lanes.attn(self, lw, ai, pa);
            } else if (self.lanes_attn_grouped) {
                try self.attn64Grouped(lw, ai, pa);
            } else if (self.lanes.len > 0) {
                // shared rounds: each lane's rope, cache writes, selection and attention on its own stream's caches
                const own_seq = self.seq;
                const own_pos0 = self.pos0;
                defer {
                    self.seq = own_seq;
                    self.pos0 = own_pos0;
                }
                var row0: usize = 0;
                for (self.lanes, 0..) |l, i| {
                    self.seq = l.seq;
                    self.pos0 = l.pos;
                    try self.attnRows(lw, ai, pa + row0 * pn * 2, l.rows, .{ .pos = s.pos + i * 16, .q = s.q + row0 * h.q * head_dim * 2, .iq = s.iq + row0 * index_heads * index_dim * 2, .ao = s.ao + row0 * h.q * head_dim * 2 });
                    row0 += l.rows;
                }
            } else {
                const can_fuse_gate = self.seq.kv_nvfp4 and h.eql(.full) and
                    (lw.out.native != null or lw.out.exl3 != null) and
                    self.ownGlue("_attn_gate") != null and
                    self.k.thor_attn != null and self.k.thor_attn.?.useFusedGate();
                gate_done = try self.attnRowsGate(lw, ai, pa, n, .{ .pos = s.pos, .q = s.q, .iq = s.iq, .ao = s.ao }, if (can_fuse_gate) gated else 0);
            }
            if (!gate_done) try self.tri.attnGate(s.ao, pa, gated, s.gxs_attn, n, pn, h.q, head_dim);
            self.out_slices = try split_lane.out(self, gated, s.gxs_attn, lw);
        }

        /// Where attnRows reads its rows' positions (16 bytes apart) and writes queries, indexer queries and outputs.
        pub const RowsAt = @import("cuda_batch_cache.zig").RowsAt;

        /// `n` rows of rope, KV/indexer cache writes and pooling, without proposal scores or attention outputs.
        pub fn attnRowsCache(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt) !void {
            return @import("cuda_batch_cache.zig").rows(self, lw, ai, pa, n, at);
        }
        /// V17-B1: Bit-exact Layer-39 dead-tail attention — populates byte-identical KV/indexer/pooled cache
        /// for all `n` rows, then runs QSA/attn/gate/o_proj ONLY on the trailing `need` live rows (`0`, `1`, or `2048`).
        fn attnBlockTail(self: *Self, lw: *const Layer, ai: usize, need: usize) !void {
            const s = self.s;
            const n = self.rows;
            const pa = s.proj;
            const h = lw.heads;
            const pn = h.projN();
            const qr = h.q * head_dim * 2;
            const tail_r0_v19: usize = if (need == 0) n else ((n - need) / att_rows) * att_rows;
            if (try self.tryV19AttnQkvSplit(lw, ai, .{}, if (need == 0) 0 else s.gated, tail_r0_v19)) {
                if (need == 0) return;
                const src_r0 = n - need;
                try self.copy(s.gated, s.gated + src_r0 * qr, need * qr);
                try self.copy(s.gxs_attn, s.gxs_attn + src_r0 * (h.q * head_dim / 32) * 4, need * (h.q * head_dim / 32) * 4);
                try self.copy(s.h, s.h + src_r0 * wide * 2, need * wide * 2);
                try self.copy(s.inj, s.inj + src_r0 * streams * 2, need * streams * 2);
                self.l39_orig_rows = n;
                self.rows = need;
                self.zero_slices = zs.usable(self.s.part_zero, 0, false, lw.out.native != null or lw.out.exl3 != null) and
                    (!zs.usesRht4Slices(lw.out.native, need, s.cap) or thorTakesF32Out(self.k, self.stream, need, lw.out));
                self.out_slices = try split_lane.out(self, s.gated, s.gxs_attn, lw);
                return;
            }
            _ = try self.lane(s.mixed, s.xsm, lw.proj, pa, s.dummy, n, 1);
            if (need == 0) {
                _ = try self.attnRowsGateFrom(lw, ai, pa, n, .{ .pos = s.pos, .q = s.q, .iq = s.iq, .ao = s.ao }, 0, n);
                return;
            }
            const tail_r0 = ((n - need) / att_rows) * att_rows;
            const can_fuse_gate = self.seq.kv_nvfp4 and h.eql(.full) and
                (lw.out.native != null or lw.out.exl3 != null) and
                self.ownGlue("_attn_gate") != null and
                self.k.thor_attn != null and self.k.thor_attn.?.useFusedGate();
            const gate_done = try self.attnRowsGateFrom(lw, ai, pa, n, .{ .pos = s.pos, .q = s.q, .iq = s.iq, .ao = s.ao }, if (can_fuse_gate) s.gated else 0, tail_r0);
            if (!gate_done) {
                try self.tri.attnGate(
                    s.ao + tail_r0 * qr,
                    pa + tail_r0 * pn * 2,
                    s.gated + tail_r0 * qr,
                    s.gxs_attn + tail_r0 * (h.q * head_dim / 32) * 4,
                    n - tail_r0,
                    pn,
                    h.q,
                    head_dim,
                );
            }
            // Compact exact trailing `need` rows `[n - need .. n) -> [0 .. need)` (guaranteed non-overlapping: `need * 2 <= n`).
            const src_r0 = n - need;
            try self.copy(s.gated, s.gated + src_r0 * qr, need * qr);
            try self.copy(s.gxs_attn, s.gxs_attn + src_r0 * (h.q * head_dim / 32) * 4, need * (h.q * head_dim / 32) * 4);
            try self.copy(s.h, s.h + src_r0 * wide * 2, need * wide * 2);
            try self.copy(s.inj, s.inj + src_r0 * streams * 2, need * streams * 2);
            self.l39_orig_rows = n;
            self.rows = need;
            self.zero_slices = zs.usable(self.s.part_zero, 0, false, lw.out.native != null or lw.out.exl3 != null) and
                (!zs.usesRht4Slices(lw.out.native, need, s.cap) or thorTakesF32Out(self.k, self.stream, need, lw.out));
            self.out_slices = try split_lane.out(self, s.gated, s.gxs_attn, lw);
        }

        /// `n` rows of attention and all of its proposal outputs; the default full path.
        pub fn attnRows(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt) !void {
            _ = try self.attnRowsGate(lw, ai, pa, n, at, 0);
        }

        fn attnRowsGate(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt, gated_out: u64) !bool {
            return self.attnRowsGateFrom(lw, ai, pa, n, at, gated_out, 0);
        }

        fn attnRowsGateFrom(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt, gated_out: u64, start_g0: usize) !bool {
            return self.attnRowsGateFromMode(lw, ai, pa, n, at, gated_out, start_g0, false, false);
        }

        fn attnRowsGateFromMode(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt, gated_out: u64, start_g0: usize, prep_already_done: bool, contig_gate: bool) !bool {
            const s = self.s;
            const h = lw.heads;
            const qr = h.q * head_dim * 2; // a row's queries, and its attention output
            const pn = h.projN();
            const kc = self.seq.kc[ai].ptr;
            const vc = self.seq.vc[ai].ptr;
            const ikc = self.seq.ikc[ai].ptr;
            const pooled = self.seq.pooled[ai].ptr;
            const pg = self.seq.pg;
            const nb = scoreStride(self.seq.cap);
            const thor_attn_mod = @import("cuda_thor_attn.zig");
            const thor_sel_mod = @import("cuda_thor_select.zig");

            // prompt rows: selections for up to fused_rows rows, then one fused launch (chunks merged in the program)
            const tail_span = n - start_g0;
            const fused = tail_span > att_rows and self.tri.fusedAttentionOwned();
            const use_compact = fused and self.seq.kv_nvfp4 and h.eql(.full) and
                self.k.thor_attn != null and self.k.thor_attn.?.useCompactSelect() and
                self.k.thor_select != null and tail_span >= thor_sel_mod.min_rows;
            const group: usize = if (!fused) att_rows else if (use_compact) self.k.thor_attn.?.fusedRows() else parts.fused_rows;

            // Chunk-shared RoPE LUT + direct HK-major KV / FP8 Q emission for NVFP4 text prompt passes.
            var prep_done = prep_already_done;
            if (!prep_done and self.seq.kv_nvfp4 and self.seq.media == null and self.lanes.len == 0 and h.eql(.full)) {
                if (self.k.thor_attn) |ta| {
                    if (ta.canUseRopeLut(n)) {
                        const tail_rem = tail_span % group;
                        const all_tc = fused and (tail_rem == 0 or tail_rem >= thor_attn_mod.tc_min_rows) and
                            thor_attn_mod.keyLimit(self.pos0 + n, self.seq.cap) <= ta.bf16_kv_max_keys;
                        if (try ta.prepKv4Lut(
                            self.stream,
                            pa,
                            at.pos,
                            self.pos0,
                            lw.q_scale.ptr,
                            lw.k_scale.ptr,
                            lw.i_scale.ptr,
                            s.inv,
                            at.q,
                            kc,
                            vc,
                            at.iq,
                            ikc,
                            eps,
                            n,
                            h,
                            self.seq.cap,
                            pg,
                            fused,
                            fused,
                            all_tc,
                        )) {
                            try self.tri.qsaPool(ikc, pooled, at.pos, lw.ik_scale.ptr, s.inv, eps, n, pg);
                            prep_done = true;
                        }
                    }
                }
            } else if (!prep_done and self.seq.media != null) {
                const m = self.seq.media.?;
                // V16.6-B2: chunk-shared 3-axis M-RoPE LUT + vectorized NVFP4 KV / direct HK-major KV / FP8 Q emission.
                // Text-only (`media == null`) never enters this branch and stays 100% untouched.
                if (self.k.thor_attn) |ta| {
                    if (shouldUseMediaKv4Lut(
                        mediaKv4LutEnabled(),
                        self.seq.kv_nvfp4,
                        true,
                        self.lanes.len,
                        h.eql(.full),
                        ta.canUseRopeLut(n),
                        pg.pt == 0 or ta.prep_lut_paged_fn != null,
                    )) {
                        if (ta.lane_mod) |lmod| if (resolveMediaRopeLut(lmod)) |f_mlut| if (ta.kv_state) |st| {
                            if (ensureMediaRopeBufs(st, n)) {
                                const cos_ptr = st.rope_cos.?.ptr;
                                const sin_ptr = st.rope_sin.?.ptr;
                                const persist_chunk = self.m.layers.len > 1;
                                const need_lut = !self.media_rope_ready or !st.rope_valid or st.rope_pos0 != self.pos0 or st.rope_rows < n or st.rope_inv != s.inv;
                                if (need_lut) {
                                    // Clear valid first so any launch failure never leaves stale LUT state.
                                    st.rope_valid = false;
                                    const total = n * wt.half;
                                    var ra: cuda.Args = .{};
                                    for ([_]u64{ at.pos, s.inv, cos_ptr, sin_ptr }) |p| ra.add(p);
                                    ra.add(cint(n));
                                    ra.add(cint(wt.half));
                                    ra.add(m.image.rope);
                                    ra.add(cint(m.image.n));
                                    ra.add(m.image.delta);
                                    try cuda.launch.launch(f_mlut, .{
                                        .grid = .{ .x = @intCast((total + 255) / 256), .y = 1, .z = 1 },
                                        .block = .{ .x = 256 },
                                    }, self.stream, &ra);
                                    st.rope_valid = true;
                                    st.rope_pos0 = self.pos0;
                                    st.rope_rows = n;
                                    st.rope_inv = s.inv;
                                    if (persist_chunk) self.media_rope_ready = true;
                                }
                                // Standalone single-layer calls (e.g. MTP head outside `chunk()`) always invalidate immediately.
                                defer if (!persist_chunk) {
                                    st.rope_valid = false;
                                };
                                errdefer {
                                    st.rope_valid = false;
                                    self.media_rope_ready = false;
                                }
                                const tail_rem = tail_span % group;
                                const all_tc = fused and (tail_rem == 0 or tail_rem >= thor_attn_mod.tc_min_rows) and
                                    thor_attn_mod.keyLimit(self.pos0 + n, self.seq.cap) <= ta.bf16_kv_max_keys;
                                if (try ta.prepKv4Lut(
                                    self.stream,
                                    pa,
                                    at.pos,
                                    self.pos0,
                                    lw.q_scale.ptr,
                                    lw.k_scale.ptr,
                                    lw.i_scale.ptr,
                                    s.inv,
                                    at.q,
                                    kc,
                                    vc,
                                    at.iq,
                                    ikc,
                                    eps,
                                    n,
                                    h,
                                    self.seq.cap,
                                    pg,
                                    fused,
                                    fused,
                                    all_tc,
                                )) {
                                    try m.pooled(self.stream, ikc, pooled, at.pos, lw.ik_scale.ptr, s.inv, eps, n, pg);
                                    prep_done = true;
                                } else {
                                    st.rope_valid = false;
                                    self.media_rope_ready = false;
                                }
                            }
                        };
                    }
                }
            }
            if (!prep_done) try self.attnRowsCache(lw, ai, pa, n, at);

            const want_gate = gated_out != 0 and fused;
            var g0: usize = start_g0;
            while (g0 < n) : (g0 += group) {
                const gm = @min(group, n - g0);
                const g_compact = use_compact and gm >= thor_attn_mod.tc_min_rows;
                const cbufs = if (g_compact) self.k.thor_attn.?.compactIdsBufs().? else null;
                const base_ids = if (cbufs) |cb| cb.ids else s.qids;
                const base_nk = if (cbufs) |cb| cb.nk else s.qnk;
                const base_spr = if (cbufs) |cb| cb.spr else s.qspr;
                const sel_stride: usize = if (cbufs) |cb| cb.idw else idw;
                const sel_idw_arg: c_int = if (cbufs) |cb| -@as(c_int, @intCast(cb.idw)) else cint(idw);

                var r0 = g0;
                while (r0 < g0 + gm) : (r0 += att_rows) {
                    const m = @min(att_rows, g0 + gm - r0);
                    const ends = self.pos0 + r0 + m;
                    if (ends > self.seq.cap) return error.UnexpectedTensor;
                    const pos = at.pos + (r0 / att_rows) * 16;
                    const iq = at.iq + r0 * index_heads * index_dim * 2;
                    const sel = r0 - g0; // this block's rows in the selection buffers
                    var scores_bf16 = false;
                    if (ends / ratio > top) {
                        const blocks = @min(nb, cdiv(ends, ratio));
                        const sc_res = try thor_pass.scores(self, iq, pooled, pos, self.seq.scores, nb, m, blocks, n, h, pg);
                        if (sc_res == .unhandled) {
                            try self.tri.qsaScores(iq, pooled, pos, self.seq.scores, nb, m, blocks, pg);
                        } else {
                            scores_bf16 = (sc_res == .bf16);
                        }
                    }
                    var a: cuda.Args = .{};
                    a.add(self.seq.scores);
                    a.add(pos);
                    a.add(base_ids + sel * sel_stride * 4);
                    a.add(base_nk + sel * 4);
                    a.add(base_spr + sel * 4);
                    a.add(cint(nb));
                    a.add(sel_idw_arg);
                    a.add(cint(top));
                    a.add(cint(ratio));
                    try thor_pass.select(self, &a, n, m, @min(nb, ends / ratio), scores_bf16);
                    if (!fused) {
                        const chunks = cdiv(@min(ends, wt.dense_keys), 512);
                        try thor_pass.attnChunks(self, at.q + r0 * qr, kc, vc, pos, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr, m, h, chunks, true, pg);
                        try self.tri.attnMerge(s.po, s.pm, s.pl, pos, at.ao + r0 * qr, s.qnk, s.qspr, m, h, true);
                    }
                }
                if (fused) {
                    const q0 = at.q + g0 * qr;
                    const p0 = at.pos + (g0 / att_rows) * 16;
                    const o0 = at.ao + g0 * qr;
                    if (self.seq.kv_nvfp4 and h.eql(.full) and self.k.thor_attn != null) {
                        const ta = self.k.thor_attn.?;
                        if (self.k.attn_prof) |pf| try pf.begin(self.stream);
                        const keys = self.pos0 + g0 + gm;
                        const layer_lim = self.pos0 + n;
                        const g_gate_p: u64 = if (want_gate) (if (contig_gate) (pa + g0 * 4096 * 2) else (pa + g0 * pn * 2)) else 0;
                        const g_gated: u64 = if (want_gate) gated_out + g0 * qr else 0;
                        const epiq_out_w: ?cuda.qmmf.Weight = if (start_g0 == 0 and want_gate and gated_out == s.gated and self.m.collective == null and lw.dense_cut == null and lw.out.exl3 == null) lw.out.native else null;
                        const res = if (contig_gate)
                            try ta.runKv4OptContigGate(self.stream, q0, kc, vc, p0, o0, g_gated, base_ids, base_nk, base_spr, gm, h.kv, keys, self.seq.cap, pg, sel_idw_arg, g_gate_p, 4096, g0, layer_lim, epiq_out_w)
                        else
                            try ta.runKv4Opt(self.stream, q0, kc, vc, p0, o0, g_gated, base_ids, base_nk, base_spr, gm, h.kv, keys, self.seq.cap, pg, sel_idw_arg, g_gate_p, pn, g0, layer_lim, epiq_out_w);
                        var path: []const u8 = "thor_kv4";
                        if (res == .not_handled) {
                            try self.k.kv_nvfp4.?.attnFused(self.stream, q0, kc, vc, p0, o0, base_ids, base_nk, base_spr, gm, h, pg);
                            path = "kv4_fused";
                        }
                        if (self.k.attn_prof) |pf| try pf.end(self.stream, ai, self.pos0 + g0, gm, path);
                        if (want_gate and res != .done_fused_gate) {
                            try self.tri.attnGate(o0, pa + g0 * pn * 2, g_gated, s.gxs_attn + g0 * (h.q * head_dim / 32) * 4, gm, pn, h.q, head_dim);
                        }
                    } else {
                        try thor_pass.attnFused(self, ai, q0, kc, vc, p0, o0, g0, gm, h, pg);
                        if (want_gate) {
                            try self.tri.attnGate(o0, pa + g0 * pn * 2, gated_out + g0 * qr, s.gxs_attn + g0 * (h.q * head_dim / 32) * 4, gm, pn, h.q, head_dim);
                        }
                    }
                }
            }
            return want_gate;
        }
        pub fn moeBlock(self: *Self, lw: *const Layer) !void {
            return self.moeBlockKeep(lw, .{});
        }
        pub fn moeBlockKeep(self: *Self, lw: *const Layer, keep: LayerKeep) !void {
            const s = self.s;
            const n = self.rows;
            const pairs = n * s.slots;
            self.shared_direct = false;
            self.y16 = false;
            try self.copy(keep.moe_x, s.mixed, n * dims * 2);
            var prequantized_moe = false;
            var planned_moe = false;
            const e = experts_n + 1;
            const plan: cuda.grouped.Plan = .{ .members = s.members, .items = s.items, .counts = s.counts, .rank = s.rank, .hist = s.hist };
            const media_w4 = s.moe_act != 0 and if (lw.native_experts) |*ne| blk: {
                const th = if (self.k.thor) |*t| t else break :blk false;
                break :blk self.takesMediaW4A4(th, ne, n);
            } else false;
            const want_route_quant = s.moe_act != 0 and if (lw.native_experts) |*ne| blk: {
                if (ne.exl3 != null or ne.tfq5 != null or ne.tfq3 != null or ne.experts.format != .nvfp4) break :blk false;
                const th = if (self.k.thor) |*t| t else break :blk false;
                break :blk th.hasW4A4V12() and (th.takesW4A4(ne.experts.view(), n, s.slots) or media_w4);
            } else false;
            const want_route_plan = want_route_quant and if (lw.native_experts) |*ne| blk: {
                if (ne.world != 1) break :blk false;
                if (comptime @hasDecl(cuda, "thor_qtip")) {
                    if (ne.qtip != null and n <= cuda.thor_qtip.maxNFromEnv()) break :blk false;
                }
                break :blk true;
            } else false;
            if (self.ownGlue("_router")) |g| {
                if (self.ownGlue("_topk_rows") != null) {
                    if (want_route_plan and g.route.hasRouteQuantPlanV13()) {
                        const sc = cuda.thor_experts.Thor.w4ScratchLayout(s.moe_act, n, pairs, dims, lw.native_experts.?.experts.width);
                        const rqp = try g.routerTopkQuantPlanMany(self.stream, s.mixed, lw.router.ptr, s.router_l, s.picks, s.wts, sc.x_q, sc.x_sf, sc.x_invgs, plan, self.k.thor.?.w4_tile, dims, n, s.slots);
                        prequantized_moe = rqp.prequantized;
                        planned_moe = rqp.planned;
                    } else if (want_route_quant and g.route.hasRouteQuantV12()) {
                        const sc = cuda.thor_experts.Thor.w4ScratchLayout(s.moe_act, n, pairs, dims, lw.native_experts.?.experts.width);
                        prequantized_moe = try g.routerTopkQuantMany(self.stream, s.mixed, lw.router.ptr, s.router_l, s.picks, s.wts, sc.x_q, sc.x_sf, sc.x_invgs, dims, n, s.slots);
                    } else if (route20CtaEnabled() and n >= 16 and n <= 1024 and dims % 16 == 0 and experts_n <= 256 and s.slots >= 2 and s.slots - 1 <= 32) {
                        if (resolveRoute20Cta(g.route.mod, self.stream)) |f20| {
                            var a20: cuda.Args = .{};
                            a20.add(s.mixed);
                            a20.add(cint(dims));
                            a20.add(lw.router.ptr);
                            a20.add(s.picks);
                            a20.add(s.wts);
                            a20.add(cint(n));
                            a20.add(cint(dims));
                            a20.add(cint(experts_n));
                            a20.add(cint(s.slots - 1));
                            a20.add(cint(s.slots));
                            a20.add(@as(c_int, 1));
                            try cuda.launch.launch(f20, .{
                                .grid = .{ .x = @intCast(route20CtaGridX(n, g.route.sms)) },
                                .block = .{ .x = 256 },
                                .shared = route_20cta_shared,
                            }, self.stream, &a20);
                        } else {
                            try g.routerTopkMany(self.stream, s.mixed, lw.router.ptr, s.router_l, s.picks, s.wts, dims, n, s.slots);
                        }
                    } else {
                        try g.routerTopkMany(self.stream, s.mixed, lw.router.ptr, s.router_l, s.picks, s.wts, dims, n, s.slots);
                    }
                } else {
                    try self.tri.routerMany(s.mixed, lw.router.ptr, s.router_l, dims, n);
                    try self.tri.topkMany(s.router_l, s.picks, s.wts, n, s.slots);
                }
            } else {
                try self.tri.routerMany(s.mixed, lw.router.ptr, s.router_l, dims, n);
                try self.tri.topkMany(s.router_l, s.picks, s.wts, n, s.slots);
            }
            try self.copy(keep.moe_ids, s.picks, pairs * 4);
            try self.copy(keep.moe_wts, s.wts, pairs * 4);
            if (lw.native_experts) |*native| {
                if (media_w4) return self.runMediaW4A4(native, n, pairs, plan, prequantized_moe, planned_moe);
                return moe_native.run(self, native, n, pairs, plan, prequantized_moe, planned_moe);
            }
            if (n >= 64) {
                // prompt rows on 64-pair factored tiles, expert_rows' bits
                try self.k.router.route(self.stream, s.picks, pairs, e, tk.fexp_tile, plan);
                const items64 = cdiv(pairs, tk.fexp_tile) + e;
                try tiles.experts(self.stream, self.k.tiles.fexp_up, 2, s.mixed, dims, s.slots, lw.experts_up.ptr, dims / 32, moe_w / 32, plan, s.moe_act, moe_w, items64);
                try tiles.experts(self.stream, self.k.tiles.fexp_down, 4, s.moe_act, moe_w, 0, lw.experts_down.ptr, moe_w / 32, dims / 32, plan, s.y, dims, items64);
                return;
            }
            try self.k.router.route(self.stream, s.picks, pairs, e, rows_tile, plan);
            const items = cdiv(pairs, rows_tile) + e;
            try self.k.moe.run(self.stream, true, s.mixed, dims, s.slots, lw.experts_up.ptr, dims / 32, moe_w / 32, plan, s.moe_act, moe_w, items);
            try self.k.moe.run(self.stream, false, s.moe_act, moe_w, 0, lw.experts_down.ptr, moe_w / 32, dims / 32, plan, s.y, dims, items);
        }

        /// V16.6-B4: Check whether a solo multimodal pass (`media != null`) in `[min_m, 1024)` qualifies for
        /// native Thor tcgen05 W4A4 MoE (exact same shape & scratch guards as `Thor.takesW4A4`, lowered cutoff).
        fn takesMediaW4A4(self: *const Self, th: *const cuda.thor_experts.Thor, ne: anytype, n: usize) bool {
            if (!shouldUseMediaW4A4(self.seq.media != null, self.lanes.len, ne.world, mediaW4a4MinM(), n)) return false;
            if (ne.exl3 != null or ne.tfq5 != null or ne.tfq3 != null or ne.experts.format != .nvfp4) return false;
            if (comptime @hasDecl(cuda, "thor_qtip")) {
                if (ne.qtip != null and n <= cuda.thor_qtip.maxNFromEnv()) return false;
            }
            const view = ne.experts.view();
            if (th.w4a4 == null or th.rows_map == null or !cuda.thor_experts.Thor.takes(view, .up)) return false;
            if (view.dims > 2048 or view.width > 512 or view.dims % 256 != 0 or view.width % 256 != 0) return false;
            return cuda.thor_experts.Thor.w4ScratchBytes(n, n * self.s.slots, view.dims, view.width) <= n * self.s.slots * view.width * 2;
        }

        /// V16.6-B4: Execute native Thor W4A4 MoE for solo multimodal passes in `[min_m, 1024)` (world == 1, NVFP4),
        /// mirroring `cuda_moe_native.run`'s W4A4 path without touching `cuda_moe_native.zig` or text-only runs.
        fn runMediaW4A4(
            self: *Self,
            native: *const @import("cuda_mixed_experts.zig").Owned,
            n: usize,
            pairs: usize,
            plan: cuda.grouped.Plan,
            prequantized: bool,
            planned: bool,
        ) !void {
            const s = self.s;
            const shared = @import("cuda_batch_side.zig");
            const exchange = @import("cuda_moe_exchange.zig");
            const owned = &native.experts;
            const e = owned.count + 1;
            const skip: i32 = @intCast(owned.count);
            const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
            if (zs.clearsY(native.world, native.rank)) {
                try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
            }
            const side = try shared.fork(self, native, n);
            const view = owned.view();
            const th = &self.k.thor.?;
            const pt = th.w4_tile;
            if (!planned) try self.k.router.route(self.stream, s.picks, pairs, e, pt, plan);
            const items = cuda.grouped.maxItems(pairs, e, pt);
            const use_v13 = th.hasW4A4V13();
            const use_v12 = th.hasW4A4V12();
            const fused_sum = th.hasW4A4Sum() and thor_pass.wantsMoeFusedSum(self, native.world, n, pt, view);
            if (fused_sum) {
                const moe_bf16 = use_v12 and thor_pass.wantsMoeFusedSumBf16For(self, n);
                const skip_memset = use_v12 and thor_pass.skipsMoeFusedSumMemset(self, n);
                if (!skip_memset) {
                    const clear_bytes = n * dims * (if (moe_bf16) @as(usize, 2) else 4);
                    try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.moe_f32, 0, clear_bytes, self.stream.handle), "cuMemsetD8Async");
                }
                if (use_v12) {
                    try th.runW4A4SumV12Mode(self.stream, s.mixed, view, plan, s.moe_act, s.wts, s.moe_f32, n, s.slots, items, skip, prequantized, moe_bf16);
                } else {
                    try th.runW4A4Sum(self.stream, s.mixed, view, plan, s.moe_act, s.wts, s.moe_f32, n, s.slots, items, skip);
                }
                self.pending_f32 = true;
                self.pending_moe_bf16 = moe_bf16;
                self.y16 = false;
            } else {
                const y16 = thor_pass.wantsY16(self, native.world, n, pt, view);
                if (use_v13 and y16) {
                    try th.runW4A4Y16V13(self.stream, s.mixed, view, plan, s.moe_act, s.y, n, s.slots, items, skip, prequantized);
                } else if (use_v12 and y16 and th.hasW4A4Y16V12()) {
                    try th.runW4A4Y16V12(self.stream, s.mixed, view, plan, s.moe_act, s.y, n, s.slots, items, skip, prequantized);
                } else {
                    try th.runW4A4(self.stream, s.mixed, view, plan, s.moe_act, s.y, n, s.slots, items, skip, y16);
                }
                if (y16) self.y16 = true;
            }
            if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
        }

        /// Stage grouped 64-lane NVFP4 attention metadata (`LP` + group-local `META` in `lanes_tab`,
        /// group-local `RLANE[0..n]` in the disjoint tail of `lanes_dev`) for `prefill_last` passes where
        /// `n > att_rows` or any lane has `l.rows > 64` (up to `att_rows = 512`).
        fn tryStageAttn64Grouped(self: *Self, n: usize) !void {
            const thor_attn64 = @import("cuda_thor_attn_lanes.zig");
            const K = switch (@typeInfo(@TypeOf(self.k))) {
                .pointer => |p| p.child,
                else => @TypeOf(self.k),
            };
            if (comptime !@hasField(K, "thor_attn_lanes")) return;
            if (self.k.thor_attn_lanes == null) return;
            if (self.lanes.len < 2 or self.lanes.len > thor_attn64.max_lanes or n == 0) return;
            if (self.s.lanes_dev == 0 or self.s.lanes_tab == 0) return;
            if (wt.index_heads != 4 or !self.m.layers[0].heads.eql(.full)) return;

            var lrows: [parts.dev_max_lanes]usize = undefined;
            for (self.lanes, 0..) |l, i| {
                if (l.seq.media != null or !l.seq.kv_nvfp4 or l.rows == 0 or l.rows > att_rows) return;
                if (l.seq.kc.len > wt.layers_n / 4 or l.seq.scores != self.lanes[0].seq.scores or l.pos + l.rows > l.seq.cap) return;
                lrows[i] = l.rows;
            }
            const plan = planAttn64Groups(lrows[0..self.lanes.len], att_rows) orelse return;
            if (plan.total_rows != n) return;
            const rlane_off = attn64GroupedRlaneOff(n, self.lanes.len) orelse return;

            const tab = self.s.hostLanes()[0..thor_attn64.rlane_off];
            @memset(tab, 0);
            const ptrs: []u64 = @alignCast(std.mem.bytesAsSlice(u64, tab[0..thor_attn64.ptrs_bytes]));
            const metas: []thor_attn64.LaneMeta = @alignCast(std.mem.bytesAsSlice(
                thor_attn64.LaneMeta,
                tab[thor_attn64.meta_off .. thor_attn64.meta_off + thor_attn64.meta_bytes],
            ));

            const dev = self.s.hostLanesDev();
            const rlane_slice = dev[rlane_off .. rlane_off + n * @sizeOf(i32)];
            const rlane: []i32 = @alignCast(std.mem.bytesAsSlice(i32, rlane_slice));

            for (plan.groups[0..plan.count]) |g| {
                var local_row0: usize = 0;
                for (0..g.lane_n) |li| {
                    const i = @as(usize, g.lane0) + li;
                    const l = self.lanes[i];
                    for (0..l.seq.kc.len) |ai| {
                        ptrs[(ai * thor_attn64.max_lanes + i) * 4 ..][0..4].* = .{
                            l.seq.kc[ai].ptr,
                            l.seq.vc[ai].ptr,
                            l.seq.ikc[ai].ptr,
                            l.seq.pooled[ai].ptr,
                        };
                    }
                    metas[i] = .{
                        .pg_pt = l.seq.pg.pt,
                        .pg_ps = l.seq.pg.ps,
                        .pg_ptok = l.seq.pg.ptok,
                        .shift = @as(c_int, @intCast(l.pos)) - @as(c_int, @intCast(local_row0)),
                        .pos = @intCast(l.pos),
                        .rows = @intCast(l.rows),
                        .row0 = @intCast(local_row0),
                    };
                    const global_row0 = @as(usize, g.row0) + local_row0;
                    for (0..l.rows) |r| rlane[global_row0 + r] = @intCast(li);
                    local_row0 += l.rows;
                }
            }
            try self.upload(self.s.lanes_tab, tab);
            try self.upload(self.s.lanes_dev + rlane_off, rlane_slice);
            self.attn_groups = plan;
            self.attn_rlane_off = rlane_off;
            self.lanes_attn_grouped = true;
        }

        /// Runs grouped 64-lane NVFP4 prep/QSA/chunks/merge across contiguous lane groups (each `<= att_rows = 512`),
        /// replacing up to 64 serial `attnRows` passes per attention layer with `G <= ceil(n / 512)` batched launches.
        fn attn64Grouped(self: *Self, lw: *const Layer, ai: usize, pa: u64) !void {
            const thor_attn64 = @import("cuda_thor_attn_lanes.zig");
            const k64 = self.k.thor_attn_lanes orelse return error.NativeGlueRequired;
            const s = self.s;
            const h = lw.heads;
            const pn = h.projN();
            const q_row_bytes = h.q * head_dim * 2;
            const iq_row_bytes = index_heads * index_dim * 2;
            const scores = self.lanes[0].seq.scores;

            for (self.attn_groups.groups[0..self.attn_groups.count]) |g| {
                const g_lane0: usize = g.lane0;
                const g_lane_n: usize = g.lane_n;
                const g_row0: usize = g.row0;
                const g_rows: usize = g.rows;
                const lp = s.lanes_tab + ai * thor_attn64.max_lanes * 4 * 8 + g_lane0 * 4 * 8;
                const meta = s.lanes_tab + thor_attn64.meta_off + g_lane0 * @sizeOf(thor_attn64.LaneMeta);
                const rlane = s.lanes_dev + self.attn_rlane_off + g_row0 * @sizeOf(i32);
                const g_pa = pa + g_row0 * pn * 2;
                const g_q = s.q + g_row0 * q_row_bytes;
                const g_iq = s.iq + g_row0 * iq_row_bytes;
                const g_ao = s.ao + g_row0 * q_row_bytes;

                var max_rows: usize = 0;
                var max_blocks: usize = 0;
                var chunks: usize = 0;
                var cap: usize = 0;
                for (self.lanes[g_lane0 .. g_lane0 + g_lane_n]) |l| {
                    const ends = l.pos + l.rows;
                    max_rows = @max(max_rows, l.rows);
                    if (ends / ratio > top) max_blocks = @max(max_blocks, @min(scoreStride(l.seq.cap), cdiv(ends, ratio)));
                    chunks = @max(chunks, cdiv(@min(ends, wt.dense_keys), 512));
                    cap = @max(cap, l.seq.cap);
                }
                const nb = scoreStride(cap);

                // 1. NVFP4 prep (Q/IQ/IKC BF16 + K/V 144B NVFP4, mixed contiguous & paged)
                {
                    var a: cuda.Args = .{};
                    for ([_]u64{ g_pa, lp, meta, rlane, lw.q_scale.ptr, lw.k_scale.ptr, lw.i_scale.ptr, s.inv, g_q, g_iq }) |p| a.add(p);
                    a.add(eps);
                    for ([_]usize{ g_rows, pn, h.q, h.kv, index_heads, index_dim, half }) |v| a.add(cint(v));
                    try cuda.launch.launch(k64.prep, .{ .grid = .{ .x = @intCast(cdiv(g_rows, 4)), .y = @intCast(h.q + h.kv + index_heads + 1), .z = 1 }, .block = .{ .x = 128 } }, self.stream, &a);
                }
                // 2. QSA pool
                {
                    var a: cuda.Args = .{};
                    for ([_]u64{ lp, meta, lw.ik_scale.ptr, s.inv }) |p| a.add(p);
                    a.add(eps);
                    for ([_]usize{ index_dim, half, ratio }) |v| a.add(cint(v));
                    try cuda.launch.launch(k64.pool, .{ .grid = .{ .x = @intCast(max_rows / ratio + 2), .y = @intCast(g_lane_n), .z = 1 }, .block = .{ .x = 128 } }, self.stream, &a);
                }
                // 3. QSA scores
                if (max_blocks > 0) {
                    const grid_x = cdiv(max_blocks, 64) * 2;
                    var a: cuda.Args = .{};
                    for ([_]u64{ g_iq, lp, meta, scores }) |p| a.add(p);
                    for ([_]usize{ nb, ratio, top }) |v| a.add(cint(v));
                    try cuda.launch.launch(k64.scores, .{ .grid = .{ .x = @intCast(grid_x), .y = 1, .z = @intCast(g_lane_n) }, .block = .{ .x = 128 } }, self.stream, &a);
                }
                // 4. QSA radix select
                {
                    var a: cuda.Args = .{};
                    for ([_]u64{ scores, meta, rlane, s.qids, s.qnk, s.qspr }) |p| a.add(p);
                    for ([_]usize{ nb, idw, top, ratio }) |v| a.add(cint(v));
                    try cuda.launch.launch(k64.select, .{ .grid = .{ .x = @intCast(g_rows), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, self.stream, &a);
                }
                // 5. NVFP4 split-KV attention chunks
                {
                    var a: cuda.Args = .{};
                    for ([_]u64{ g_q, lp, meta, rlane, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr }) |p| a.add(p);
                    for ([_]usize{ h.q, h.kv, h.q / h.kv, 512, nch }) |v| a.add(cint(v));
                    a.add(@as(f32, 0.0625));
                    a.add(cint(idw));
                    a.add(@as(c_int, 1));
                    const use_g8 = (h.q / h.kv <= 8) and (k64.chunks_g8 != null);
                    const chunks_fn = if (use_g8) k64.chunks_g8.? else k64.chunks;
                    const grid: cuda.launch.Dim3 = if (use_g8)
                        .{ .x = @intCast(chunks), .y = @intCast(h.kv), .z = @intCast(g_rows) }
                    else
                        .{ .x = @intCast(g_rows), .y = @intCast(h.kv), .z = @intCast(chunks) };
                    try cuda.launch.launch(chunks_fn, .{ .grid = grid, .block = .{ .x = 128 } }, self.stream, &a);
                }
                // 6. Attention merge
                {
                    var a: cuda.Args = .{};
                    for ([_]u64{ s.po, s.pm, s.pl, meta, rlane, g_ao, s.qnk, s.qspr }) |p| a.add(p);
                    for ([_]usize{ h.q, h.kv, h.q / h.kv, 512, nch, 1 }) |v| a.add(cint(v));
                    try cuda.launch.launch(k64.merge, .{ .grid = .{ .x = @intCast(g_rows), .y = @intCast(h.q), .z = 1 }, .block = .{ .x = 64 } }, self.stream, &a);
                }
            }
        }

        // ---- the pass ------------------------------------------------------------------------------------------

        /// Token ids and positions onto the device from the scratch's pinned copies, which stay put until they land.
        pub fn stage(self: *Self, ids: []const u32) !void {
            const s = self.s;
            const n = ids.len;
            if (!self.prepared) try s.ready();
            const id32 = s.hostIds(n);
            for (id32, ids) |*o, v| o.* = @intCast(v);
            try self.upload(s.ids, std.mem.sliceAsBytes(id32));
            const blocks = if (self.lanes.len > 0) self.lanes.len else cdiv(n, att_rows);
            // one int a block (a round: a row), 16 bytes apart: _chunks and _merge take POS0 16-byte aligned
            const pos = s.hostPos(blocks * 4);
            @memset(pos, 0);
            for (0..blocks) |b| pos[4 * b] = @intCast(if (self.lanes.len > 0) self.lanes[b].pos else self.pos0 + b * att_rows);
            try self.upload(s.pos, std.mem.sliceAsBytes(pos));
            self.lanes_attn = batch_lanes.useAttn(self, n);
            self.lanes_attn_grouped = false;
            self.attn_groups = .{};
            self.attn_rlane_off = 0;
            if (self.lanes_attn) {
                try batch_lanes.stageAttn(self);
            } else if (self.prefill_last and prefillManyGroupedAttnEnabled()) {
                try self.tryStageAttn64Grouped(n);
            }
            s.lanes_dev_gdn_ok = false;
            s.lanes_dev_streams_ok = false;
            if (self.lanes.len >= 2 and self.lanes.len <= parts.dev_max_lanes and self.m.layers.len > 1) {
                const dev = s.hostLanesDev();
                const ple_jobs: []parts.PleLaneJob = @alignCast(std.mem.bytesAsSlice(parts.PleLaneJob, dev[parts.dev_ple_off .. parts.dev_ple_off + parts.dev_max_lanes * @sizeOf(parts.PleLaneJob)]));
                var row0: usize = 0;
                for (self.lanes, 0..) |l, i| {
                    ple_jobs[i] = .{ .tail = l.seq.tail.ptr, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
                    row0 += l.rows;
                }
                var up_end: usize = parts.dev_streams_off;
                if (self.k.gdn_recover) |rec| {
                    if (rec.batch_copy_u4_dev != null) {
                        const gdn_rec = @import("cuda_gdn_recover.zig");
                        const sc_dst: *gdn_rec.CopyU4Batch = @ptrCast(@alignCast(dev[parts.dev_streams_off..].ptr));
                        sc_dst.* = .{ .n = @intCast(self.lanes.len) };
                        var r0: usize = 0;
                        var ok = true;
                        for (self.lanes, 0..) |l, i| {
                            const bytes = l.rows * wide * 2;
                            const src = s.h + r0 * wide * 2;
                            if (l.streams != 0 and bytes > 0) {
                                if (((l.streams | src | bytes) & 15) != 0) {
                                    ok = false;
                                    break;
                                }
                                sc_dst.item[i] = .{ .dst = l.streams, .src = src, .n_u4 = @intCast(bytes / 16) };
                            } else {
                                sc_dst.item[i] = .{};
                            }
                            r0 += l.rows;
                        }
                        if (ok) {
                            s.lanes_dev_streams_ok = true;
                            up_end = parts.dev_front_off;
                        }
                    }
                    if (gdn_lanes.stageDevTables(self, dev)) {
                        s.lanes_dev_gdn_ok = true;
                        up_end = parts.dev_roll_off;
                    }
                }
                try self.upload(s.lanes_dev, dev[0..up_end]);
            }
            if (!self.prepared) try s.uploaded();
        }

        /// One chunk of rows at positions pos0.. through every layer and the head.
        /// V17-B4 Tier-2: decompress in-place Block-32 INT8 `s.h` back to BF16 using idle `s.proj` staging.
        fn decompressI8HIfActive(self: *Self, n: usize) !void {
            if (self.k.thor_hc) |th| {
                if (th.i8HRows() > 0) {
                    const s = self.s;
                    try th.decompressHFromI8(self.stream, s.h, s.proj, n);
                    try self.copy(s.h, s.proj, n * wide * 2);
                    th.setI8HRows(0);
                }
            }
        }

        pub fn chunk(self: *Self, ids: []const u32, pos0: usize, logits_host: ?[]u8) !void {
            const s = self.s;
            const n = ids.len;
            const t0 = std.Io.Clock.awake.now(self.io).toNanoseconds();
            defer if (Kernels.profile()) {
                self.complete() catch {};
                std.debug.print("batch: {d} rows at {d} in {d:.1} ms\n", .{ n, pos0, @as(f64, @floatFromInt(std.Io.Clock.awake.now(self.io).toNanoseconds() - t0)) / 1e6 });
            };
            if (n == 0 or n > s.cap) return error.UnexpectedTensor;
            if (self.lanes.len > 0) {
                // shared rounds read every row's scores; V15-C1 prefill_last reads only each lane's final row
                const ok_logits = if (self.prefill_last)
                    (self.hooks.logits == .last and self.hooks.logits_out != 0)
                else
                    (self.hooks.logits == .all);
                if (!ok_logits or self.hooks.keep != null or self.hooks.streams != 0 or self.hooks.moe_add != null) return error.UnexpectedTensor;
                try batch_lanes.checkLanes(self.lanes, n);
            } else if (pos0 + n > self.seq.cap) return error.UnexpectedTensor;
            self.rows = n;
            self.pos0 = pos0;
            self.pending = null;
            self.pending_f32 = false;
            self.pending_moe_bf16 = false;
            self.moe_fold_hc_layer = null;
            self.moe_fold_hc_wb_done = false;
            self.moe_fold_hc_next_readout_done = false;
            self.shared_direct = false;
            self.y16 = false;
            self.l39_orig_rows = 0;
            if (self.k.thor_hc) |th| th.setI8HRows(0);
            defer {
                if (self.k.thor_hc) |th| th.setI8HRows(0);
                if (self.l39_orig_rows != 0) {
                    self.rows = self.l39_orig_rows;
                    self.l39_orig_rows = 0;
                }
            }
            self.media_rope_ready = false;
            defer if (self.media_rope_ready) {
                if (self.k.thor_attn) |ta| if (ta.kv_state) |st| {
                    st.rope_valid = false;
                };
                self.media_rope_ready = false;
            };
            if (!self.prepared and !self.staged) try s.ready();
            const emb = s.hostEmb(n);
            const xs = s.hostXs(n);
            const gpu_ple = !self.prepared and !self.staged and self.lanes.len == 0 and self.m.ngram.hasGpuPle4();
            var gather: Gather = .{ .ngram = self.m.ngram, .history = self.seq.history[0..], .ids = ids, .emb = emb, .xs = xs, .io = self.io, .lanes = self.lanes };
            var thread: ?std.Thread = if (self.prepared or self.staged or gpu_ple) null else try std.Thread.spawn(.{}, Gather.main, .{&gather});
            defer if (thread) |th| th.join();
            if (!self.staged) try self.stage(ids);
            if (self.split != .post_ple) {
                if (self.m.table_dense) {
                    try self.tri.embedDense(s.ids, self.m.table_w, s.h, dims, streams, n);
                } else {
                    try self.tri.embed(s.ids, self.m.table_w, self.m.table_s, self.m.table_b, s.h, dims, streams, n);
                }
                try @import("cuda_media.zig").inject(self.seq.media, self.lanes, self.stream, s.h, self.pos0, n);
            }
            const taps_mod = @import("cuda_batch_taps.zig");
            const use_i8_h = self.lanes.len == 0 and self.m.collective == null and
                self.hooks.prompt and self.hooks.keep == null and self.hooks.moe_add == null and
                !self.prefill_last and self.split == .full and n >= 256 and
                s.slots == wt.slots and (!taps_mod.on() or taps_mod.plan.mode == .mixed) and
                self.k.thor_hc != null and self.k.thor_hc.?.canV17I8H();
            const l0: usize = if (self.split == .post_ple) ple_layer else 0;
            for (self.m.layers[l0..], l0..) |*lw, layer| {
                const keep: LayerKeep = if (self.hooks.keep) |kp| kp.layers[layer] else .{};
                if (layer == ple_layer) {
                    if (self.split == .pre_ple) {
                        if (self.pending != null) try self.writeback(0, n);
                        return;
                    }
                    if (gpu_ple) {
                        try self.m.ngram.gatherGpuTokens(
                            self.stream,
                            s.ids,
                            0,
                            @intCast(self.seq.history[0]),
                            @intCast(self.seq.history[1]),
                            s.ple_emb,
                            s.ple_xs,
                            n,
                        );
                        @import("cuda_ple.zig").Ngram.advanceHistory(self.seq.history[0..], ids);
                    } else {
                        if (thread) |th| th.join();
                        thread = null;
                        if (gather.failed) |err| return err;
                        if (Kernels.profile()) std.debug.print("batch: {d} rows' n-gram rows gathered on the host in {d:.1} ms\n", .{ n, @as(f64, @floatFromInt(gather.ns)) / 1e6 });
                        if (!self.staged) {
                            try self.upload(s.ple_emb, std.mem.sliceAsBytes(emb));
                            try self.upload(s.ple_xs, std.mem.sliceAsBytes(xs));
                            if (!self.prepared) try s.uploaded();
                        }
                    }
                    if (self.pending != null) try self.writeback(0, n);
                    try self.pleBlock(lw, ids);
                    if (use_i8_h) {
                        const thor_hc_mod = @import("cuda_thor_hc.zig");
                        const th = self.k.thor_hc.?;
                        try th.compressHToI8(self.stream, s.h, s.proj, n);
                        try self.copy(s.h, s.proj, thor_hc_mod.i8TotalBytes(n));
                        th.setI8HRows(n);
                    }
                }
                if (self.k.thor_hc) |th| {
                    if (th.i8HRows() > 0) {
                        const thor_hc_mod = @import("cuda_thor_hc.zig");
                        const is_last_layer = (layer + 1 == self.m.layers.len);
                        const pend_ok = self.pending == null or
                            ((self.pending_f32 or self.y16) and self.shared_direct and th.peekSharedBf16());
                        const w_ok = lw.attn_hc.down.native != null and lw.attn_hc.up.native != null and
                            th.canPingPong(lw.attn_hc.down.native.?);
                        const attn_i8_ok = !is_last_layer and pend_ok and w_ok and
                            !hc.fuses(self, lw.attn_hc, n, keep.attn_hc) and
                            thor_hc_mod.ThorHc.takes(n, s.cap * wide * 2);
                        if (!attn_i8_ok) {
                            if (!is_last_layer) std.log.info("v17_i8_h: early decompress L{d} attn (pend_ok={} w_ok={} y16={} f32={} sh_dir={} sh_bf16={})", .{ layer, pend_ok, w_ok, self.y16, self.pending_f32, self.shared_direct, th.peekSharedBf16() });
                            try self.decompressI8HIfActive(n);
                        }
                    }
                }
                if (self.moe_fold_hc_next_readout_done) {
                    self.moe_fold_hc_next_readout_done = false;
                    // V18 AxB MoeFold->HC already completed this layer's attn_hc writeback + readout (+ prequant) band-by-band!
                } else if (hc.fuses(self, lw.attn_hc, n, keep.attn_hc)) {
                    try hc.writebackNorm(self, lw.attn_hc, 0, n);
                    try hc.readoutNative(self, lw.attn_hc, 0, n);
                } else if (try thor_pass.wbAndReadoutMoe(self, lw.attn_hc, lw.proj, n, keep.attn_hc)) {
                    // L2-hot stripped wb_moe -> attn_hc.down -> attn_hc.upmix[_quant]
                } else {
                    try self.writeback(0, n);
                    try self.readoutKeep(lw.attn_hc, 0, n, keep.attn_hc);
                }
                try @import("cuda_batch_taps.zig").capture(self, layer, n);
                self.zero_slices = zs.usable(self.s.part_zero, keep.mix_branch, self.m.collective != null, lw.out.native != null or lw.out.exl3 != null) and (!zs.usesRht4Slices(lw.out.native, n, s.cap) or thorTakesF32Out(self.k, self.stream, n, lw.out));
                const l39_tail = v17L39LiveTailRows(
                    v17SkipL39TailEnabled(),
                    layer + 1 == self.m.layers.len,
                    lw.linear,
                    self.m.collective == null,
                    self.lanes.len,
                    self.prefill_last,
                    self.hooks.prompt,
                    self.hooks.keep != null,
                    self.hooks.moe_add != null,
                    self.hooks.logits,
                    self.hooks.streams != 0,
                    @import("cuda_batch_taps.zig").on(),
                    @import("cuda_lanes_taps.zig").wants_hc4,
                    self.pos0,
                    n,
                    @import("cuda_batch_head.zig").mtpPrefillMax(),
                );
                if (lw.linear) {
                    try self.gdnBlock(lw, layer, wt.linearIndex(layer), keep);
                } else if (l39_tail) |tail_need| {
                    try self.attnBlockTail(lw, wt.attnIndex(layer), tail_need);
                    if (tail_need == 0) {
                        self.zero_slices = false;
                        break;
                    }
                } else {
                    try self.attnBlockKeep(lw, wt.attnIndex(layer), keep);
                }
                const row_n = self.rows;
                if (keep.mix_branch != 0) try self.sumSlices(s.part, keep.mix_branch, true, row_n * dims, self.out_slices);
                const zero = self.zero_slices;
                const sl = zs.slices(zero, s.cap, row_n, self.out_slices);
                self.zero_slices = false;
                if (layer + 1 == self.m.layers.len and self.unreadTail()) break;
                if (self.k.thor_hc) |th| {
                    if (th.i8HRows() > 0) {
                        const thor_hc_mod = @import("cuda_thor_hc.zig");
                        const w_ok = lw.mlp_hc.down.native != null and lw.mlp_hc.up.native != null and
                            th.canPingPong(lw.mlp_hc.down.native.?);
                        const mlp_i8_ok = row_n == n and (sl.count == 1 or zero) and th.peekPartBf16() and w_ok and
                            !hc.fuses(self, lw.mlp_hc, row_n, keep.mlp_hc) and
                            thor_hc_mod.ThorHc.takes(row_n, s.cap * wide * 2);
                        if (!mlp_i8_ok) {
                            std.log.info("v17_i8_h: early decompress L{d} mlp (count={d} zero={} part_bf16={} w_ok={})", .{ layer, sl.count, zero, th.peekPartBf16(), w_ok });
                            try self.decompressI8HIfActive(n);
                        }
                    }
                }
                if (hc.fuses(self, lw.mlp_hc, row_n, keep.mlp_hc)) {
                    try hc.writebackNormSlices(self, lw.mlp_hc, sl.stride, row_n, sl.count, zero);
                    try hc.readoutNative(self, lw.mlp_hc, 0, row_n);
                } else if (try thor_pass.wbAndReadoutSlices(self, lw, sl.stride, row_n, sl.count, zero, keep.mlp_hc)) {
                    // L2-hot stripped wb_slices -> mlp_hc.down -> mlp_hc.upmix[_dual]
                } else {
                    if (!try thor_pass.writebackSlices(self, sl.stride, row_n, sl.count, zero)) try self.tri.hcWriteback(s.h, s.h, s.pss, s.part, "*fp32", s.inj, s.dummy, "*bf16", s.dummy, "*bf16", sl.stride, row_n, dims, streams, 4, 1, 1, sl.count);
                    try self.readoutKeep(lw.mlp_hc, 0, row_n, keep.mlp_hc);
                }
                const try_moe_fold_hc = (@import("cuda_thor_hc.zig").v18MoeFoldHcWanted() or @import("cuda_thor_hc.zig").v19MoeFoldColsWanted()) and
                    self.hooks.prompt and self.m.collective == null and
                    self.hooks.keep == null and self.hooks.moe_add == null;
                self.moe_fold_hc_layer = if (try_moe_fold_hc) layer else null;
                self.moe_fold_hc_wb_done = false;
                self.moe_fold_hc_next_readout_done = false;
                try self.moeBlockKeep(lw, keep);
                self.moe_fold_hc_layer = null;
                try self.moeAdds(layer, keep);
                if (!self.moe_fold_hc_wb_done) {
                    self.pending = layer;
                }
                self.moe_fold_hc_wb_done = false;
            }
            if (self.prefill_last) {
                try self.headPrefillMany();
            } else {
                try self.head(logits_host);
            }
        }

        /// V15-C1: Batched multi-lane prefill head — writes back all `n` rows, copies each lane's post-L39 HC4
        /// streams (`l.streams`) before compacting only the `B` last rows to `[0..B)`, and projects `B` logits.
        fn headPrefillMany(self: *Self) !void {
            const s = self.s;
            const n = self.rows;
            const b = self.lanes.len;
            const out = if (self.hooks.logits_out != 0) self.hooks.logits_out else return error.UnexpectedTensor;
            try self.writeback(0, n);
            const gdn_rec = @import("cuda_gdn_recover.zig");
            var copied_streams = false;
            if (b >= 2 and b <= gdn_rec.max_lanes and s.lanes_dev_streams_ok) {
                if (self.k.gdn_recover) |rec| {
                    if (rec.batch_copy_u4_dev != null) {
                        var widest: usize = 0;
                        for (self.lanes) |l| widest = @max(widest, l.rows);
                        try rec.batchCopyU4Dev(self.stream, s.lanes_dev + parts.dev_streams_off, widest * (wide * 2 / 16), b);
                        copied_streams = true;
                    }
                }
            }
            if (!copied_streams) {
                var r0: usize = 0;
                for (self.lanes) |l| {
                    if (l.streams != 0) try self.copy(l.streams, s.h + r0 * wide * 2, l.rows * wide * 2);
                    r0 += l.rows;
                }
            }
            // Ascending compaction: since every lane has l.rows >= 1, last_r >= i ALWAYS holds -> strictly non-overlapping.
            var row0: usize = 0;
            for (self.lanes, 0..) |l, i| {
                const last_r = row0 + l.rows - 1;
                if (last_r != i) {
                    try self.copy(s.h + i * wide * 2, s.h + last_r * wide * 2, wide * 2);
                    try self.copy(s.pss + i * pss_n * 4, s.pss + last_r * pss_n * 4, pss_n * 4);
                }
                row0 += l.rows;
            }
            try self.readout(self.m.mixer, 0, b);
            try self.projectHead(out, b);
        }

        /// A non-final prompt chunk on one rank that nothing taps: its last layer's MLP stream and experts go unread.
        fn unreadTail(self: *const Self) bool {
            if (self.prefill_last) return false;
            const h = self.hooks;
            return self.m.collective == null and h.logits == .none and h.streams == 0 and h.keep == null and h.moe_add == null;
        }

        pub fn complete(self: *Self) !void {
            if (self.m.collective) |c| return c.finish(self.stream);
            try self.stream.synchronize();
        }

        /// Column tiles keep their own reduction order; each gathered row restores global vocabulary order.
        pub fn projectHead(self: *Self, out: u64, n: usize) !void {
            return @import("cuda_batch_head.zig").projectHead(self, out, n);
        }

        /// After a layer's experts, when something adds to or keeps its output: the slots' fp32 sum, adds, kept branch.
        pub fn moeAdds(self: *Self, layer: usize, keep: LayerKeep) !void {
            return @import("cuda_batch_moe.zig").moeAdds(self, layer, keep);
        }

        pub fn head(self: *Self, logits_host: ?[]u8) !void {
            return @import("cuda_batch_head.zig").head(self, logits_host);
        }
    };
}

test {
    _ = @import("cuda_paging_batch_test.zig");
    _ = @import("cuda_batch_head.zig");
}

test "V15-C2a 20-CTA router env gating and balanced grid partition across M = 16..1024" {
    const t = std.testing;
    try t.expect(!route20CtaEnabledFor(null));
    try t.expect(!route20CtaEnabledFor("0"));
    try t.expect(route20CtaEnabledFor("1"));
    try t.expect(route20CtaEnabledFor("true"));

    // Thor 20-SM saturation: 1 full 20-CTA wave across M=20..320 (C64 d=0/1/2/3/4!), 40 CTAs (2 CTAs/SM) across 321..640.
    try t.expectEqual(@as(usize, 16), route20CtaGridX(16, 20));
    try t.expectEqual(@as(usize, 20), route20CtaGridX(20, 20));
    try t.expectEqual(@as(usize, 20), route20CtaGridX(64, 20));
    try t.expectEqual(@as(usize, 20), route20CtaGridX(128, 20));
    try t.expectEqual(@as(usize, 20), route20CtaGridX(192, 20));
    try t.expectEqual(@as(usize, 20), route20CtaGridX(256, 20));
    try t.expectEqual(@as(usize, 20), route20CtaGridX(320, 20));
    try t.expectEqual(@as(usize, 40), route20CtaGridX(321, 20));
    try t.expectEqual(@as(usize, 40), route20CtaGridX(512, 20));
    try t.expectEqual(@as(usize, 40), route20CtaGridX(640, 20));
    try t.expectEqual(@as(usize, 80), route20CtaGridX(1024, 20));

    // Verify balanced CTA row assignment covers [0, M) exactly with 1 <= xr <= 16 for every M in 16..1024.
    var m: usize = 16;
    while (m <= 1024) : (m += 1) {
        const nb = route20CtaGridX(m, 20);
        try t.expect(nb >= 1 and nb <= m);
        var covered: usize = 0;
        for (0..nb) |b| {
            const r0 = (b * m) / nb;
            const r1 = ((b + 1) * m) / nb;
            const xr = r1 - r0;
            try t.expectEqual(covered, r0);
            try t.expect(xr >= 1 and xr <= 16);
            covered = r1;
        }
        try t.expectEqual(m, covered);
    }
}

test "V16.1 grouped attn64 planner and disjoint lanes_dev RLANE layout across C64 heterogeneous rows" {
    const t = std.testing;
    try t.expect(!v161PrefillManyEnabledFor(null));
    try t.expect(!v161PrefillManyEnabledFor("0"));
    try t.expect(!v161PrefillManyEnabledFor("false"));
    try t.expect(v161PrefillManyEnabledFor("1"));
    try t.expect(v161PrefillManyEnabledFor("true"));
    try t.expect(v161PrefillManyEnabledFor("ON"));

    // C64 heterogeneous burst (64 lanes x 25..35 rows = 1,920 rows): fits in 4 groups <= 512 (4 vs 64 serial!).
    var c64_rows: [64]usize = undefined;
    var sum64: usize = 0;
    for (&c64_rows, 0..) |*r, i| {
        r.* = 25 + (i % 11);
        sum64 += r.*;
    }
    const plan64 = planAttn64Groups(&c64_rows, att_rows).?;
    try t.expectEqual(sum64, plan64.total_rows);
    try t.expect(plan64.count >= 2 and plan64.count <= 5);
    var covered_lanes: usize = 0;
    var covered_rows: usize = 0;
    for (plan64.groups[0..plan64.count]) |g| {
        try t.expectEqual(covered_lanes, @as(usize, g.lane0));
        try t.expectEqual(covered_rows, @as(usize, g.row0));
        try t.expect(g.lane_n >= 1);
        try t.expect(g.rows >= 1 and g.rows <= att_rows);
        var check_rows: usize = 0;
        for (c64_rows[g.lane0 .. g.lane0 + g.lane_n]) |r| check_rows += r;
        try t.expectEqual(@as(usize, g.rows), check_rows);
        covered_lanes += g.lane_n;
        covered_rows += g.rows;
    }
    try t.expectEqual(@as(usize, 64), covered_lanes);
    try t.expectEqual(sum64, covered_rows);

    // Multi-lane > 64 rows per lane (2 lanes x 200 rows = 400 <= 512): 1 single batched group!
    const wide_rows = [_]usize{ 200, 200 };
    const plan_wide = planAttn64Groups(&wide_rows, att_rows).?;
    try t.expectEqual(@as(usize, 1), plan_wide.count);
    try t.expectEqual(@as(u32, 400), plan_wide.groups[0].rows);

    // Invalid cases return null cleanly.
    const solo = [_]usize{32};
    try t.expect(planAttn64Groups(&solo, att_rows) == null);
    const has_zero = [_]usize{ 16, 0 };
    try t.expect(planAttn64Groups(&has_zero, att_rows) == null);
    const too_tall = [_]usize{ 16, att_rows + 1 };
    try t.expect(planAttn64Groups(&too_tall, att_rows) == null);

    // Verify strictly disjoint lanes_dev layout: [0..dev_roll_off) | DevTapJob[64] | PleLanesMeta | RLANE[n] <= lanes_dev_bytes.
    const wg = @import("cuda_window_graph.zig");
    const tap_end = parts.dev_roll_off + parts.dev_max_lanes * @sizeOf(@import("cuda_batch_taps.zig").DevTapJob);
    try t.expectEqual(tap_end, wg.ple_lanes_meta_off);
    for ([_]usize{ 64, 512, sum64, 4096, 8064 }) |n_rows| {
        const ple_lay = wg.PleLanesMetaLayout.compute(n_rows, 64).?;
        const rlane_off = attn64GroupedRlaneOff(n_rows, 64).?;
        try t.expectEqual(@as(usize, 0), rlane_off % 16);
        try t.expect(rlane_off >= ple_lay.end_off);
        try t.expect(rlane_off + n_rows * @sizeOf(i32) <= parts.lanes_dev_bytes);
    }
    // Past lanes_dev headroom (~8,064 rows at B=64) returns null cleanly -> safe serial fallback, 0 overflow.
    try t.expect(attn64GroupedRlaneOff(10000, 64) == null);
}

test "V16.2 grouped attn64 planning and lanes_dev layout for C32 (32x45=1440) and C64 (64x45=2880)" {
    const t = std.testing;
    try t.expect(!v162PrefillManyEnabledFor(null));
    try t.expect(!v162PrefillManyEnabledFor("0"));
    try t.expect(v162PrefillManyEnabledFor("1"));
    try t.expect(v162PrefillManyEnabledFor("true"));
    try t.expect(!prefillManyGroupedAttnEnabledFor(null, null));
    try t.expect(prefillManyGroupedAttnEnabledFor("1", null));
    try t.expect(prefillManyGroupedAttnEnabledFor(null, "1"));

    const wg = @import("cuda_window_graph.zig");

    // 1. C32 (32 x 45 = 1,440 rows): packs into exactly 3 batched groups (11*45=495, 11*45=495, 10*45=450 <= 512).
    const c32_rows: [32]usize = @splat(45);
    const p32 = planAttn64Groups(&c32_rows, att_rows).?;
    try t.expectEqual(@as(usize, 1440), p32.total_rows);
    try t.expectEqual(@as(usize, 3), p32.count);
    try t.expectEqual(@as(u32, 495), p32.groups[0].rows);
    try t.expectEqual(@as(u32, 495), p32.groups[1].rows);
    try t.expectEqual(@as(u32, 450), p32.groups[2].rows);
    const ple32 = wg.PleLanesMetaLayout.compute(1440, 32).?;
    const rlane32 = attn64GroupedRlaneOff(1440, 32).?;
    try t.expectEqual(@as(usize, 0), rlane32 % 16);
    try t.expect(rlane32 >= ple32.end_off);
    try t.expect(rlane32 + 1440 * @sizeOf(i32) <= parts.lanes_dev_bytes);

    // 2. C64 (64 x 45 = 2,880 rows): packs into exactly 6 batched groups (5x495 + 1x405 <= 512, vs 64 serial!).
    const c64_rows: [64]usize = @splat(45);
    const p64 = planAttn64Groups(&c64_rows, att_rows).?;
    try t.expectEqual(@as(usize, 2880), p64.total_rows);
    try t.expectEqual(@as(usize, 6), p64.count);
    var sum_l: usize = 0;
    var sum_r: usize = 0;
    for (p64.groups[0..p64.count]) |g| {
        try t.expectEqual(sum_l, @as(usize, g.lane0));
        try t.expectEqual(sum_r, @as(usize, g.row0));
        try t.expect(g.rows >= 1 and g.rows <= att_rows);
        sum_l += g.lane_n;
        sum_r += g.rows;
    }
    try t.expectEqual(@as(usize, 64), sum_l);
    try t.expectEqual(@as(usize, 2880), sum_r);
    const ple64 = wg.PleLanesMetaLayout.compute(2880, 64).?;
    const rlane64 = attn64GroupedRlaneOff(2880, 64).?;
    try t.expectEqual(@as(usize, 0), rlane64 % 16);
    try t.expect(rlane64 >= ple64.end_off);
    try t.expect(rlane64 + 2880 * @sizeOf(i32) <= parts.lanes_dev_bytes);
}

test "V16.6-B2 media KV4 M-RoPE LUT env gating, [11, 11, 10] axis mapping, and text invariance" {
    const t = std.testing;
    try t.expect(!v166FlagEnabledFor(null));
    try t.expect(!v166FlagEnabledFor("0"));
    try t.expect(!v166FlagEnabledFor("false"));
    try t.expect(v166FlagEnabledFor("1"));
    try t.expect(v166FlagEnabledFor("true"));
    try t.expect(v166FlagEnabledFor("ON"));

    // Dispatch gate: strictly media!=null, solo (lanes==0), nvfp4, full heads, flag ON.
    try t.expect(!shouldUseMediaKv4Lut(false, true, true, 0, true, true, true)); // default OFF = V16.5 parity
    try t.expect(!shouldUseMediaKv4Lut(true, true, false, 0, true, true, true)); // text-only never uses media branch
    try t.expect(!shouldUseMediaKv4Lut(true, false, true, 0, true, true, true)); // requires kv_nvfp4
    try t.expect(!shouldUseMediaKv4Lut(true, true, true, 2, true, true, true)); // requires lanes==0
    try t.expect(!shouldUseMediaKv4Lut(true, true, true, 0, false, true, true)); // requires full heads
    try t.expect(!shouldUseMediaKv4Lut(true, true, true, 0, true, false, true)); // requires canUseRopeLut
    try t.expect(!shouldUseMediaKv4Lut(true, true, true, 0, true, true, false)); // requires paged fn when paged
    try t.expect(shouldUseMediaKv4Lut(true, true, true, 0, true, true, true));

    // Verify exact interleaved 3-axis M-RoPE [11, 11, 10] layout across HALF=32 frequencies (parity with media_pos).
    var counts = [_]usize{ 0, 0, 0 };
    const n: usize = 4;
    // 3 axes x 4 tokens: axis 0 = [100..103], axis 1 = [200..203], axis 2 = [300..303]
    const rope3 = [_]i32{
        100, 101, 102, 103,
        200, 201, 202, 203,
        300, 301, 302, 303,
    };
    for (0..32) |i| {
        const ax = i % 3;
        counts[ax] += 1;
        // Inside visual/prompt prefix (pos < n): reads rope3[axis * n + pos]
        const expected: i32 = @intCast((ax + 1) * 100 + 2);
        try t.expectEqual(expected, mediaMRopePos(2, i, &rope3, n, 17));
        // Past prompt prefix (pos >= n): falls back to pos + delta
        try t.expectEqual(@as(i32, 5 + 17), mediaMRopePos(5, i, &rope3, n, 17));
        // Null rope3: exact 1D identity pos
        try t.expectEqual(@as(i32, 9), mediaMRopePos(9, i, null, n, 17));
    }
    try t.expectEqual([3]usize{ 11, 11, 10 }, counts);
}

test "V16.6-B4 media-only W4A4 MoE threshold env gating, scratch fit at n=256..1023, and text invariance" {
    const t = std.testing;
    // Default OFF & invalid/disabled values
    try t.expectEqual(@as(?usize, null), mediaW4a4MinMFor(null));
    try t.expectEqual(@as(?usize, null), mediaW4a4MinMFor("0"));
    try t.expectEqual(@as(?usize, null), mediaW4a4MinMFor("false"));
    try t.expectEqual(@as(?usize, null), mediaW4a4MinMFor("off"));
    try t.expectEqual(@as(?usize, null), mediaW4a4MinMFor("32")); // below 64 floor
    try t.expectEqual(@as(?usize, null), mediaW4a4MinMFor("1024")); // >= default w4a4_min_rows
    try t.expectEqual(@as(?usize, null), mediaW4a4MinMFor("abc"));

    // Valid activations
    try t.expectEqual(@as(?usize, 256), mediaW4a4MinMFor("256"));
    try t.expectEqual(@as(?usize, 256), mediaW4a4MinMFor("1"));
    try t.expectEqual(@as(?usize, 256), mediaW4a4MinMFor("true"));
    try t.expectEqual(@as(?usize, 128), mediaW4a4MinMFor("128"));
    try t.expectEqual(@as(?usize, 512), mediaW4a4MinMFor("512"));

    // Multimodal 1f-4f window [256, 1024): active ONLY when has_media=true, lanes=0, world=1, flag set.
    try t.expect(shouldUseMediaW4A4(true, 0, 1, 256, 256));
    try t.expect(shouldUseMediaW4A4(true, 0, 1, 256, 258)); // jpg_1f_640
    try t.expect(shouldUseMediaW4A4(true, 0, 1, 256, 984)); // 4f_640
    try t.expect(!shouldUseMediaW4A4(true, 0, 1, 256, 255)); // below threshold
    try t.expect(!shouldUseMediaW4A4(true, 0, 1, 256, 1024)); // >= 1024 uses standard moe_native W4A4
    try t.expect(!shouldUseMediaW4A4(true, 0, 1, null, 258)); // default OFF = V16.5 parity
    try t.expect(!shouldUseMediaW4A4(false, 0, 1, 256, 258)); // NEVER touch text-only (media == null)!
    try t.expect(!shouldUseMediaW4A4(true, 2, 1, 256, 258)); // never touch shared multi-lane decode
    try t.expect(!shouldUseMediaW4A4(true, 0, 2, 256, 258)); // single-rank only

    // Verify W4A4 scratch buffer fits cleanly inside s.moe_act across 1f..4f (n = 256, 258, 512, 984)
    for ([_]usize{ 64, 256, 258, 512, 984, 1023 }) |rows_n| {
        const pairs = rows_n * wt.slots;
        const need = cuda.thor_experts.Thor.w4ScratchBytes(rows_n, pairs, wt.dims, wt.moe_w);
        const avail = pairs * wt.moe_w * 2;
        try t.expect(need <= avail);
    }
}


test "V17-B1 Layer-39 dead-tail skip: default OFF, auto-disabled on .all/score, exact 0/1/2048 tail sizing" {
    const t = std.testing;
    try t.expect(!v17SkipL39TailEnabledFor(null));
    try t.expect(!v17SkipL39TailEnabledFor("0"));
    try t.expect(!v17SkipL39TailEnabledFor("off"));
    try t.expect(v17SkipL39TailEnabledFor("1"));
    try t.expect(v17SkipL39TailEnabledFor("true"));
    try t.expect(v17SkipL39TailEnabledFor("ON"));

    // Disabled by default
    try t.expectEqual(@as(?usize, null), v17L39LiveTailRows(false, true, false, true, 0, false, true, false, false, .last, false, false, false, 0, 32768, 4096));
    // Auto-disabled on flashnext-score-35b / prompt_logprobs (.all), non-last layer, linear, keep, multi-lane, small M
    try t.expectEqual(@as(?usize, null), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .all, false, false, false, 0, 32768, 4096));
    try t.expectEqual(@as(?usize, null), v17L39LiveTailRows(true, false, false, true, 0, false, true, false, false, .last, false, false, false, 0, 32768, 4096));
    try t.expectEqual(@as(?usize, null), v17L39LiveTailRows(true, true, true, true, 0, false, true, false, false, .last, false, false, false, 0, 32768, 4096));
    try t.expectEqual(@as(?usize, null), v17L39LiveTailRows(true, true, false, true, 0, false, true, true, false, .last, false, false, false, 0, 32768, 4096));
    try t.expectEqual(@as(?usize, null), v17L39LiveTailRows(true, true, false, true, 2, false, true, false, false, .last, false, false, false, 0, 32768, 4096));
    try t.expectEqual(@as(?usize, null), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .last, false, false, false, 0, 15, 4096));
    // Gate n > 4096 keeps long4k (M=3156) Plain == Spec on identical cuBLASLt path!
    try t.expectEqual(@as(?usize, null), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .last, false, false, false, 0, 3156, 4096));
    try t.expectEqual(@as(?usize, null), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .last, false, false, false, 0, 4096, 4096));

    // Non-final chunk (.none), no HC4 drafter => 0 post-KV rows (100% skip)
    try t.expectEqual(@as(?usize, 0), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .none, false, false, false, 0, 32768, 4096));
    try t.expectEqual(@as(?usize, 0), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .none, true, true, false, 0, 32768, 4096));

    // Final chunk (.last), no drafter or DFlash2 => 1 live row
    try t.expectEqual(@as(?usize, 1), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .last, false, false, false, 0, 32768, 4096));
    try t.expectEqual(@as(?usize, 1), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .last, true, true, false, 0, 32768, 4096));

    // Q4-DSpark-16 (taps_on + wants_hc4): long prompts keep exact 2048 trailing HC4 rows; short prompts <= 4097 stay full
    try t.expectEqual(@as(?usize, 2048), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .last, true, true, true, 0, 32564, 4096));
    try t.expectEqual(@as(?usize, 2048), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .none, true, true, true, 0, 32768, 4096));
    try t.expectEqual(@as(?usize, null), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .last, true, true, true, 0, 4096, 4096));
    // Overlap guard: n = 3000 with need = 2048 (pos0 = 8192) => 2048 * 2 > 3000 => null (safe full path)
    try t.expectEqual(@as(?usize, null), v17L39LiveTailRows(true, true, false, true, 0, false, true, false, false, .last, true, true, true, 8192, 3000, 4096));
}


test "V17 Combiner Hook #1: GDN S=512 strip step alignment, tail merge, and exact row coverage" {
    const t = std.testing;
    const cases = [_]usize{ 768, 1024, 1200, 3072, 4096, 32564, 32768 };
    for (cases) |total| {
        var off: usize = 0;
        var strips: usize = 0;
        while (off < total) {
            const cur = v17GdnStripStep(total - off, 512, 256);
            try t.expectEqual(@as(usize, 0), off & 127);
            try t.expect(cur >= 256);
            if (off + cur < total) try t.expectEqual(@as(usize, 0), cur & 127);
            try t.expect(cur <= 512 + 255);
            off += cur;
            strips += 1;
        }
        try t.expectEqual(total, off);
        try t.expect(strips >= 2);
    }
}
