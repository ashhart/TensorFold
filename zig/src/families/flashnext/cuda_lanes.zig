//! Flash Next's lane backend on the native CUDA server: chunked prompts, MTP draft windows, and shared rounds.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const weights = @import("cuda_prompt_wt.zig");
const mtp = @import("cuda_mtp.zig");
const mtp_ops = @import("cuda_mtp_ops.zig");
const lanes_draft = @import("cuda_lanes_draft.zig");
const snap = @import("cuda_snap.zig");
const ranks = @import("cuda_rank_engine.zig");
const Glue = @import("cuda_glue.zig").Glue;
const living = @import("living");
const slide_mod = @import("cuda_slide.zig");
const train = @import("cuda_train.zig");
const bytes = @import("cuda_lanes_bytes.zig");
const kvl = @import("cuda_kv_lanes.zig");
const be = lanes.backend;
const ring = 1024;
const round_streams = 64; // Streams a round takes at most (a round with more live streams takes them in turns).

/// V15-C1 / V16.1 / V16.2 / V16.3: Batched multi-lane prompt intake (`prefill_many`, gated by V15/V16.1/V16.2/V16.3 env flags, default OFF).
pub const prefill_many_env = "TF_THOR_V15_PREFILL_MANY";
pub const v161_prefill_many_env = "TF_THOR_V161_PREFILL_MANY";
pub const v162_prefill_many_env = "TF_THOR_V162_PREFILL_MANY";
pub const v163_prefill_many_env = "TF_THOR_V163_PREFILL_MANY";
pub const prefill_many_rows: u32 = @intCast(prompt.batch.att_rows);
/// V15.1: Zero-gap C64 lane lifecycle (`TF_THOR_V151_C64_ZERO_GAP=1`, default OFF, 100% bit-exact).
pub const v151_c64_zero_gap_env = kvl.v151_c64_zero_gap_env;
pub const v151C64ZeroGapFor = kvl.v151C64ZeroGapFor;
/// V16.4-L3a: Zero-gap drain teardown via bounded `Draft` + contiguous-lane recycling & `deinitNoDrain`
/// (`TF_THOR_V164_DRAFT_POOL=1`, default OFF = 100% V16.3 invariant).
pub const v164_draft_pool_env = "TF_THOR_V164_DRAFT_POOL";
/// V18: GPU argmax for greedy unmasked no-logprob lanes in `prefillManyFn` (`TF_THOR_V18_PREFILL_GPU_ARGMAX=1`, default OFF).
/// Replaces `n x 496 KB` synchronous logits D2H + `n x 248,320` single-core CPU BF16 argmax (~10.5 ms C32 / ~18.5 ms C64)
/// with 1 GPU `head.best` launch + `n x 16 B` D2H (`512 B` C32), bit-exact with `prompt.argmax` & clean fallback on NaN.
pub const v18_prefill_gpu_argmax_env = "TF_THOR_V18_PREFILL_GPU_ARGMAX";

pub fn v18PrefillGpuArgmaxEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    const t = std.mem.trim(u8, s, " \t\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn v18PrefillGpuArgmaxEnabled() bool {
    const v = if (std.c.getenv(v18_prefill_gpu_argmax_env)) |p| std.mem.span(p) else null;
    return v18PrefillGpuArgmaxEnabledFor(v);
}

pub fn canUsePrefillGpuArgmaxLane(has_sampling: bool, has_logprobs: bool, has_grammar: bool) bool {
    return !has_sampling and !has_logprobs and !has_grammar;
}
/// Never hoard giant 262K/1M solo sequence buffers in the contiguous lane pool (bounds peak VRAM <= C64 peak).
pub const max_pooled_contig_cap: usize = 16384;

pub fn v164DraftPoolEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn v164DraftPoolEnabled() bool {
    const v = if (std.c.getenv(v164_draft_pool_env)) |p| std.mem.span(p) else null;
    return v164DraftPoolEnabledFor(v);
}

pub fn prefillManyEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn v161PrefillManyEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

pub fn v162PrefillManyEnabledFor(v: ?[]const u8) bool {
    return v161PrefillManyEnabledFor(v);
}

pub fn v163PrefillManyEnabledFor(v: ?[]const u8) bool {
    return v161PrefillManyEnabledFor(v);
}

pub fn prefillManyActiveFor(v15_v: ?[]const u8, v161_v: ?[]const u8) bool {
    return v161PrefillManyEnabledFor(v161_v) or prefillManyEnabledFor(v15_v);
}

pub fn prefillManyActiveAllFor(v15_v: ?[]const u8, v161_v: ?[]const u8, v162_v: ?[]const u8) bool {
    return v162PrefillManyEnabledFor(v162_v) or prefillManyActiveFor(v15_v, v161_v);
}

pub fn prefillManyActiveV163For(v15_v: ?[]const u8, v161_v: ?[]const u8, v162_v: ?[]const u8, v163_v: ?[]const u8) bool {
    return v163PrefillManyEnabledFor(v163_v) or prefillManyActiveAllFor(v15_v, v161_v, v162_v);
}

/// V16.2 (`TF_THOR_V162_PREFILL_MANY=1`): serves post-L39 HC4 rows directly from `head.prefill_streams`
/// via `featuresManyFn`, lifting V16.1's `rows_i <= d.rows_cap` (32) rejection under `--drafter` (`wants_hc4`).
pub fn requireInlineHc4For(taps_on: bool, wants_hc4: bool, v162_many: bool) bool {
    return taps_on and wants_hc4 and !v162_many;
}

/// Contiguous post-L39 HC4 slice carved from `head.prefill_streams` during `prefillManyFn` when `rows_i > d.rows_cap`.
/// Strictly cleared on the next `prefillManyFn`, `step`, `verifyFn`, or `dropLane` so stale pointers are unreachable.
pub const SharedHc4 = struct {
    ptr: u64 = 0,
    start: u64 = 0,
    rows: u32 = 0,
};

/// Resolve `[start, start + count)` from `sh` into `be.Features.Normalized`, or null if absent/out of bounds.
pub fn resolveSharedHc4(sh: SharedHc4, start: u64, count: u32, row_bytes: u32) ?be.Features.Normalized {
    if (sh.ptr == 0 or sh.rows == 0 or count == 0 or row_bytes == 0) return null;
    if (start < sh.start) return null;
    const rel = start - sh.start;
    if (rel + count > sh.rows) return null;
    return .{
        .buffer = sh.ptr,
        .byte_offset = rel * @as(u64, row_bytes),
        .start = start,
        .rows = count,
        .row_bytes = row_bytes,
    };
}

fn v161PrefillManyEnabled() bool {
    const v = if (std.c.getenv(v161_prefill_many_env)) |p| std.mem.span(p) else null;
    return v161PrefillManyEnabledFor(v);
}

fn v162PrefillManyEnabled() bool {
    const v = if (std.c.getenv(v162_prefill_many_env)) |p| std.mem.span(p) else null;
    return v162PrefillManyEnabledFor(v);
}

fn v163PrefillManyEnabled() bool {
    const v = if (std.c.getenv(v163_prefill_many_env)) |p| std.mem.span(p) else null;
    return v163PrefillManyEnabledFor(v);
}

fn v162OrV163PrefillManyEnabled() bool {
    return v162PrefillManyEnabled() or v163PrefillManyEnabled();
}

fn prefillManyEnabled() bool {
    const v15 = if (std.c.getenv(prefill_many_env)) |p| std.mem.span(p) else null;
    const v161 = if (std.c.getenv(v161_prefill_many_env)) |p| std.mem.span(p) else null;
    const v162 = if (std.c.getenv(v162_prefill_many_env)) |p| std.mem.span(p) else null;
    const v163 = if (std.c.getenv(v163_prefill_many_env)) |p| std.mem.span(p) else null;
    return prefillManyActiveV163For(v15, v161, v162, v163);
}

pub const PrefillManyPrecheckSpec = struct {
    prompt_len: usize,
    max_new: usize,
    has_images: bool = false,
    has_marks: bool = false,
    has_saved: bool = false,
    reuse_at: usize = 0,
};

/// Pure pre-open gate for `prefillManyFn` (host-testable without GPU):
/// - Default / V15 / V16.1 / V16.2 (`v163_many == false`): rejects any `has_marks` (exact V16.2 invariant).
/// - V16.3 (`v163_many == true`): admits short batched prompts (`ss.len >= 2`) even when `has_marks` is set,
///   checking `has_images == false`, estimated suffix `<= max_per_lane`, and total packed rows `<= max_total_rows`
///   BEFORE opening any lane.
pub fn prefillManyPrecheck(
    specs: []const PrefillManyPrecheckSpec,
    context: usize,
    max_per_lane: usize,
    max_total_rows: usize,
    v163_many: bool,
) bool {
    if (specs.len < 2 or specs.len > round_streams) return false;
    var est_total: usize = 0;
    for (specs) |sp| {
        if (sp.has_images) return false;
        if (!v163_many and sp.has_marks) return false;
        if (sp.prompt_len == 0 or sp.prompt_len + sp.max_new > context) return false;
        if (v163_many) {
            const est_at: usize = if (sp.has_saved and sp.reuse_at > 0 and sp.reuse_at < sp.prompt_len) sp.reuse_at else 0;
            const est_rows: usize = sp.prompt_len - est_at;
            if (est_rows == 0 or est_rows > max_per_lane) return false;
            est_total += est_rows;
            if (est_total > max_total_rows) return false;
        }
    }
    return true;
}

pub const PrefillManySpec = struct {
    prompt_len: usize,
    filled: ?usize,
    seq_fed: usize,
    seq_cap: usize,
    draft: bool = false,
    draft_len: usize = 0,
    draft_cap: usize = 0,
    draft_rows_cap: usize = 0,
    draft_drafted: usize = 0,
    draft_pending: usize = 0,
};

pub const PrefillManyLane = struct {
    at: usize = 0,
    rows: usize = 0,
    row0: usize = 0,
    use_shared_streams: bool = false,
    shared_row0: usize = 0,
};

pub const PrefillManyPlan = struct {
    count: usize = 0,
    total_rows: usize = 0,
    max_cap: usize = 0,
    shared_stream_rows: usize = 0,
    items: [round_streams]PrefillManyLane = @splat(.{}),
};

/// Pure admission & packing planner for `prefill_many` (host-testable without GPU).
/// Returns null if any lane violates per-lane `max_per_lane`, total `max_total_rows`, capacity, or drafter invariants.
pub fn planPrefillMany(
    specs: []const PrefillManySpec,
    max_per_lane: usize,
    max_total_rows: usize,
    logits_cap_rows: usize,
    require_inline_hc4: bool,
) ?PrefillManyPlan {
    if (specs.len < 2 or specs.len > round_streams or specs.len > logits_cap_rows) return null;
    var out: PrefillManyPlan = .{ .count = specs.len };
    for (specs, 0..) |sp, i| {
        const at = sp.filled orelse return null;
        if (sp.prompt_len == 0 or at >= sp.prompt_len) return null;
        const rows_i = sp.prompt_len - at;
        if (rows_i == 0 or rows_i > max_per_lane) return null;
        if (sp.seq_fed != at or sp.seq_fed + rows_i > sp.seq_cap) return null;
        var use_shared = false;
        var shared_r0: usize = 0;
        if (sp.draft) {
            if (sp.draft_len != at or sp.draft_drafted != 0 or sp.draft_pending != 0 or sp.prompt_len > sp.draft_cap) return null;
            if (rows_i > sp.draft_rows_cap) {
                if (require_inline_hc4) return null;
                use_shared = true;
                shared_r0 = out.shared_stream_rows;
                out.shared_stream_rows += rows_i;
            }
        }
        if (out.total_rows + rows_i > max_total_rows) return null;
        out.items[i] = .{
            .at = at,
            .rows = rows_i,
            .row0 = out.total_rows,
            .use_shared_streams = use_shared,
            .shared_row0 = shared_r0,
        };
        out.total_rows += rows_i;
        out.max_cap = @max(out.max_cap, sp.seq_cap);
    }
    return out;
}
/// The Triton entry points the pass launches and the head's two more: a captured set replaces our glue with all.
pub const captured_entries = [_][]const u8{ "_embed", "_hc_writeback", "_qmm_hcdown", "_hc_reduce_act", "_qmm_upmix", "_ple_gate", "_ple_conv", "_attn_prep", "_attn_gate", "_pool", "_scores", "_chunks", "_merge", "_router", "_topk_rows" };
pub const captured_head_entries = [_][]const u8{ "_rmsnorm", "_add_streams" };
/// `Tri` launches our glue, or a captured set's. `open` loads the checkpoint and serves greedy or keyed draws.
pub fn Namespace(comptime Tri: type) type {
    return struct {
        pub const model_type = "qwen4_exp";
        pub const formats: []const []const u8 = &.{ "mlx-q4g32", "modelopt-mixed", "tfq3", "exl3" };
        // default 262K window when --context is omitted; --context up to prompt.max_tokens (1,048,576 on 35B) unlocks 1M
        pub const default_context: i64 = @intCast(@min(prompt.max_tokens, @as(usize, 262144)));
        // a prompt runs on the batched pass in chunks of this many rows, one a prefill_step: no staggered segments
        pub const max_segments: u32 = 1;
        pub const prompt_rows: u32 = @intCast(prompt.batch.default_chunk);
        /// The prompt cache's copies of a stream's state (cuda_snap.zig), called with `Loaded.target`.
        pub const snap_bytes = snaps.bytes;
        pub const snap_repeat_min: u32 = 16;
        pub const snap_intermediate = snap.ladder;
        /// Unplanned arbitrary-row snapshots with MTP lookahead=1: cut learned forks at part - 1 so later requests resume.
        pub const snap_fork = true;
        pub const snap_save = snaps.save;
        pub const snap_restore = snaps.restore;
        pub const snap_drop = snaps.drop;
        pub const kept_view = @import("cuda_disk.zig").View(@This()); // their disk image (native/cuda_kept.zig)
        /// TF_FLASHNEXT_KV_PAGES: the pool's lanes, the pages of a request's rows and a drafted window (kvl).
        pub const windowRows = kvl.windowRows;
        pub fn attach(p: *anyopaque, streams: u32, count: usize) !void {
            const own = of(p);
            own.kv.pool = try kvl.Pool.initOn(own.gpa, own.engine, own.kv.layout.?, own.context, own.kv.head, streams, count, own.device, own.io);
            own.kv.paged_only = kvl.pagedOnly() and streams > 0;
        }
        pub fn fits(p: *anyopaque, rows: u32, max_tokens: u32) bool {
            return of(p).kv.fits(rows, max_tokens);
        }
        pub fn ledgerPool(p: *anyopaque) ?*@import("core").kv_pool.Pool { // what the host's ledger counts (#1943)
            return if (of(p).kv.pool) |x| &x.pool else null;
        }
        /// The pass ignores its cuts, so states keep at any token; the MTP head reads one token on (lookahead 1).
        pub const cache_rules = struct {
            pub const lookahead: u32 = 1;
            pub const planned = false;
            pub const min_gap: u32 = 256;
            pub const min_prompt: u32 = 512;
        };
        pub const warm_quiet: u64 = 150 * std.time.ns_per_ms; // warm turns: a reply's background pass waits for quiet
        pub const Options = struct { vision: ?@import("cuda_images.zig").Limits = null, context: usize, drafts: bool, segments: usize = 1, slide: bool = false, tp: usize = 1, rank: usize = 0, master: ?[]const u8 = null, master_port: u16 = 29551, one_stream: bool = false };
        /// Living Weights' learner (--slide): lessons put neurons in each layer's pocket beside its shared expert.
        pub const slide = slide_mod.Slide(Tri);
        /// The first file a lesson would rewrite through a link, or null: a teaching copy may hard-link the others.
        pub const linked = slide_mod.linked;
        /// What a learner over the loaded engine `p` learns into; `dir` must outlive it.
        pub fn learnModel(p: *anyopaque, dir: []const u8) slide.Model {
            const own: *Cuda = @ptrCast(@alignCast(p));
            return .{ .e = own.engine, .tri = own.tri(), .dir = dir, .lay = own.lay };
        }
        /// One stream's prompt-and-reply driver, as native/cuda.zig types it; this family has none.
        pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;
        pub const Loaded = struct {
            vision: ?*@import("cuda_images.zig").Vision = null,
            backend: be.Backend,
            facts: lanes.Model,
            rows: u32,
            prompt_rows: u32,
            /// Device bytes each admitted stream allocates: its caches (and with the head, its cache and window).
            stream_bytes: usize,
            /// Every stream allocates its own sequence; none rides on the engine's.
            free_streams: u32 = 0,
            ctx: *anyopaque,
            deinit: *const fn (*anyopaque) void,
            lone: ?LoneRun = null,
            learns: ?*anyopaque = null,
            learn_bytes: usize = 0,
            /// What the prompt cache's copies are taken from: the backend itself (snap_* look up the owner stream).
            target: *anyopaque,
            /// Whether our own glue runs (no captured set given, or one without this family's entry points).
            own_glue: bool = true,
            follow: ?*const fn (*anyopaque) anyerror!void = null,
            /// TF_FLASHNEXT_KV_PAGES: the streams beside the first take pages of one pool (null: their own caches).
            layout: ?@import("core").kv_pool.Layout = null,
        };
        /// Device bytes of the checkpoint: the n-gram tables stay mapped, the MTP head counts; 0 if unread.
        pub fn deviceWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) u64 {
            return bytes.deviceWeightBytes(gpa, io, dir);
        }
        pub fn placementWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, rank: usize, drafts: bool) !u64 {
            return bytes.placementWeightBytes(gpa, io, dir, world, rank, drafts);
        }
        pub const worlds = bytes.worlds; // refused by name before admission and open, which take no others
        pub fn visionBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, rank: u32, world: u32) !u64 {
            return bytes.visionBytes(a, io, dir, rank, world);
        }

        pub fn healthy(ptr: *anyopaque) bool {
            if (of(ptr).ranks) |r| return r.healthy();
            return true;
        }

        pub fn benchmark(ptr: *anyopaque) struct { ranks: ?u32, group: ?[]const u8 } {
            const r = of(ptr).ranks;
            return .{ .ranks = if (r != null) 2 else 1, .group = if (r) |s| s.benchmark_group else null };
        }

        pub fn rankRoom(ptr: *anyopaque, local: u64) !u64 {
            if (of(ptr).ranks) |r| return r.room(local);
            return local;
        }

        /// A request this engine refuses, in words; with no engine (cuda.zig's open), a load it refuses.
        pub fn explain(ctx: ?*anyopaque, err: anyerror) ?[]const u8 {
            const words = @import("cuda_lanes_explain.zig");
            return if (ctx == null) words.open(err) else words.explain(err);
        }
        pub const explains_open = true;

        /// A stream's caches; with the head, its cache, a window's buffers and the drafts it holds for the next round.
        const Lane = struct {
            seq: prompt.Seq,
            /// Backing capacity of `seq` (preserved across smaller-cap reuses when `TF_THOR_V164_DRAFT_POOL=1`).
            alloc_cap: usize = 0,
            draft: ?mtp.Draft = null,
            chain: mtp.Chain = .{},
            /// The prompt's next row while its pass runs a chunk a call; null once the prompt is in.
            filled: ?usize = 0,
            /// Where its caches came from: the pool's lanes, or its own (the one a pool leaves beside it).
            from: kvl.From = .none,
            /// Its sequence's and draft's fixed-size buffers' blocks (Parts), given back when it drops.
            part_seq: ?cuda.DeviceBuffer = null,
            part_draft: ?cuda.DeviceBuffer = null,
            prepared: [prompt.batch.max_marks]?*snap.Snap = .{ null, null }, // kept states filled on the way
            taps: ?cuda.DeviceBuffer = null, // an external drafter's tap ring (cuda_lanes_taps.zig)
            shared_hc4: SharedHc4 = .{}, // V16.2: transient slice into head.prefill_streams for batched drafter absorb
            prefill_best: ?u32 = null, // V18: GPU-computed exact greedy first token from prefillManyFn
        };
        /// V16.4-L3a: Recycled contiguous `(seq, draft)` pair + backing `Parts` blocks (bounded <= `round_streams`).
        /// Keeping `seq`, `draft`, `part_seq`, and `part_draft` paired is strictly safe even if `Draft.settle`
        /// swapped `seq.state[i]` with `draft.spare[i]` under `RecoverSSM=0`.
        const PooledContig = struct {
            seq: prompt.Seq,
            alloc_cap: usize,
            part_seq: ?cuda.DeviceBuffer = null,
            draft: ?mtp.Draft = null,
            part_draft: ?cuda.DeviceBuffer = null,
        };
        const Parts = @import("cuda_lane_parts.zig").Parts;
        const seq_parts = @import("cuda_seq_parts.zig");
        const Ops = mtp.Ops(Tri);
        const snaps = @import("cuda_lanes_snap.zig").Snaps(Cuda);
        const lane_taps = @import("cuda_lanes_taps.zig").Taps(Cuda);
        pub const takes_drafter = true;
        pub const openDrafter = @import("cuda_lanes_taps.zig").openDrafter(Cuda);

        pub const Cuda = struct {
            gpa: std.mem.Allocator,
            context: usize,
            engine: *prompt.Engine,
            device: ?cuda.abi.Device = null, // the load context's: the page pool's arena maps from pieces on it
            io: ?std.Io = null, // the load's: the arena's thread maps pieces ahead with it
            vision: ?*@import("cuda_images.zig").Vision = null,
            ranks: ?*ranks.Session = null,
            head: ?*mtp.Head = null,
            depth: usize = mtp.default_depth,
            depth_greedy: usize = mtp.default_depth_greedy,
            confidence: f64 = mtp.default_confidence,
            /// A captured Triton set (TENSORFOLD_CUDA_KERNELS) for comparison, else null: our own glue.
            set: ?cuda.aot.Set = null,
            glue: Glue,
            stream: cuda.Stream,
            lanes: std.AutoHashMapUnmanaged(*lanes.Stream, Lane) = .empty,
            parts: Parts = .{},
            /// V15.1: pooled drafter tap rings (freed on `release()` after stream drain; avoids 338 MiB alloc/free storms).
            taps_pool: std.ArrayList(cuda.DeviceBuffer) = .empty,
            /// V16.4-L3a: bounded FIFO-reused contiguous `(seq, draft)` pool (`TF_THOR_V164_DRAFT_POOL=1`, cap <= `round_streams`).
            /// Only accessed when `v164DraftPoolEnabled()` is true or during `release()`.
            contig_pool: std.ArrayList(PooledContig) = .empty,
            /// A round's scores, every row [round_streams, vocab] bf16.
            logits: cuda.DeviceBuffer,
            drawn: [ring]u32 = undefined,
            next: u64 = 0,
            /// --slide: the pocket's layout, from config.json at load.
            lay: living.Layout = undefined,
            kv: kvl.State = .{},
            one_stream: bool = false,
            prefill_many_ok: u64 = 0,
            prefill_many_fallback: u64 = 0,

            pub fn tri(self: *Cuda) Tri {
                return .{ .set = if (self.set) |*x| x else null, .own = &self.glue, .s = self.stream };
            }

            pub fn ops(self: *Cuda) Ops {
                return .{ .e = self.engine, .tri = self.tri(), .h = self.head.?, .main = if (self.ranks != null) .{
                    .ptr = self,
                    .forward = mainForward,
                    .verify = mainVerify,
                    .rollback = mainRollback,
                } else null };
            }

            fn mainForward(ptr: *anyopaque, q: *prompt.Seq, ids: []const u32, hooks: prompt.batch.Hooks) anyerror!void {
                const self = of(ptr);
                return self.ranks.?.forward(Tri, self.tri(), q, ids, hooks);
            }

            fn mainVerify(ptr: *anyopaque, q: *prompt.Seq, d: *mtp.Draft, ids: []const u32) anyerror!void {
                const self = of(ptr);
                return self.ranks.?.verify(Tri, self.tri(), q, d, ids);
            }

            fn mainRollback(ptr: *anyopaque, q: *prompt.Seq, d: *mtp.Draft, keep: usize) anyerror!void {
                const self = of(ptr);
                return self.ranks.?.keep(Tri, self.tri(), q, d, keep);
            }

            pub fn backend(self: *Cuda) be.Backend {
                const scoring_table: be.Backend.VTable = .{
                    .prefill = prefillFn,
                    .prefill_step = prefillStepFn,
                    .cancel_prefill = cancelPrefillFn,
                    .first = firstFn,
                    .queue = queueFn,
                    .read = readFn,
                    .verify = verifyFn,
                    .keep = keepFn,
                    .draft = draftFn,
                    .release = releaseFn,
                    .tree = treeFn,
                    .probabilities = probabilitiesFn,
                    .score = @import("cuda_score.zig").Hook(Cuda, Tri).call,
                    .first_masked = firstMaskedFn,
                    .prepare_features = lane_taps.prepare,
                    .features = lane_taps.features,
                    .prefill_features = lane_taps.prefill,
                };
                const scoring_many_table = comptime blk: {
                    var t = scoring_table;
                    t.prefill_many = prefillManyFn;
                    t.many_rows = prefill_many_rows;
                    t.features = featuresManyFn;
                    break :blk t;
                };
                const ranked_table = comptime @import("cuda_score.zig").withoutScore(scoring_table);
                const vt = if (self.ranks != null) &ranked_table else if (prefillManyEnabled()) &scoring_many_table else &scoring_table;
                return .{ .ptr = self, .warm_images = false, .proposal_head = if (self.head) |h| &h.service else null, .first_before_draft = mtp.firstEarly(), .vtable = vt };
            }

            /// With the head: chains of up to 16 rows cut by its confidence, copies of up to the served window.
            pub fn facts(self: *const Cuda) lanes.Model {
                const drafting = self.head != null;
                return .{
                    .exact_width = if (drafting) @intCast(mtp.window()) else 2,
                    .first_copy_rows = if (drafting) mtp.max_chain + 1 else 0,
                    .gpu_tokens = false,
                    .mtp = drafting,
                    .speculate = drafting,
                    .speculate_early = false,
                    .drafts = if (drafting) @intCast(@max(self.depth, self.depth_greedy)) else 0,
                    .draft_probabilities = drafting,
                    .streams_exact = true,
                    .hidden_rows = true,
                    .batch_rows = if (drafting) mtp.round_rows else round_streams,
                    .max_streams = round_streams,
                    // a shared round's streams draft in one head pass a step (lanes_draft.batched)
                    .draft_streams = drafting and lanes_draft.batchHeads(),
                };
            }

            fn take(self: *Cuda, token: u32) u64 {
                const h = self.next;
                self.drawn[h % ring] = token;
                self.next += 1;
                return h;
            }

            pub fn value(self: *const Cuda, feed: be.Feed) u32 {
                return switch (feed) {
                    .handle => |h| self.drawn[h % ring],
                    .value => |v| v,
                };
            }

            /// The token after seq.logits' row at `position`, within `mask` if any: the draw serial decoding makes.
            pub fn tokenAt(self: *Cuda, seq: *prompt.Seq, s: *lanes.Stream, position: u64, mask: []const u32) !u32 {
                if (s.sampling == null and mask.len == 0) return prompt.argmax(seq.logits);
                const row = try self.gpa.alloc(u16, prompt.vocabulary);
                defer self.gpa.free(row);
                for (row, 0..) |*v, i| v.* = std.mem.readInt(u16, seq.logits[2 * i ..][0..2], .little);
                if (mask.len > 0) mtp.maskRow(row, mask);
                return mtp.drawRow(self.gpa, row, null, position, s.sampling);
            }

            pub fn lane(self: *Cuda, s: *lanes.Stream) !*Lane {
                return self.lanes.getPtr(s) orelse return error.UnknownStream;
            }

            /// The stream's caches, from the kept state the cache names on a restore; its prompt pass starts there.
            pub fn open(self: *Cuda, s: *lanes.Stream) !*Lane {
                const ids = s.prompt();
                if (ids.len == 0 or ids.len + s.max_new > self.context) return error.PromptTooLong;
                const gop = try self.lanes.getOrPut(self.gpa, s);
                if (gop.found_existing) dropLane(self, gop.value_ptr);
                lanes.proposer.slot_sam.setActiveStreams(self.lanes.count());
                lanes.proposer.syncStreamLimits(s.proposer, ids.len, s.max_new);
                const drafting = self.head != null and s.drafts;
                // without the head's drafts, one row a stream a round: only a drafted window can rewind its states
                if (!drafting) {
                    s.drafts = false;
                    s.proposer = null;
                }
                // a window's rows past the reply's last token (its drafts) still need cache slots
                const cap = @min(ids.len + s.max_new + (if (drafting) mtp.bufferRows() else 0), prompt.max_tokens);
                const from = self.kv.choose();
                const pool_on = v164DraftPoolEnabled();
                if (pool_on and self.ranks == null and from != .pool) {
                    if (takePooledContig(self, cap, drafting)) |pooled_init| {
                        var entry = pooled_init;
                        {
                            errdefer {
                                cuda.completion.drain(self.engine.driver, self.stream, "flashnext: pooled lane reset rollback did not drain");
                                freePooledContig(self.gpa, &entry);
                                self.lanes.removeByPtr(gop.key_ptr);
                            }
                            try resetSeqForReuse(self, &entry, cap, s.untaught);
                            if (entry.draft) |*d| {
                                try d.resetForReuse(self.stream, cap);
                                d.label = s.id;
                            }
                        }
                        gop.value_ptr.* = .{
                            .seq = entry.seq,
                            .alloc_cap = entry.alloc_cap,
                            .draft = entry.draft,
                            .from = from,
                            .part_seq = entry.part_seq,
                            .part_draft = entry.part_draft,
                        };
                        self.kv.opened(from);
                        const l = gop.value_ptr;
                        errdefer {
                            dropLane(self, l);
                            self.lanes.removeByPtr(gop.key_ptr);
                        }
                        try attachTap(self, l);
                        s.cached = 0;
                        try snaps.resumeKept(self, s, l, ids.len);
                        if (s.images.len != 0) {
                            const v = self.vision orelse return error.VisionNotEnabled;
                            l.seq.media = try v.state(ids, s.images, l.filled.?);
                        }
                        if (l.draft) |*d| d.media = if (l.seq.media) |*m| m.view() else null;
                        return l;
                    }
                }
                // a contiguous lane's fixed-size buffers from the parts kept from an earlier stream
                var part_seq: ?cuda.DeviceBuffer = null;
                if (self.parts.on and self.ranks == null and from != .pool) part_seq = Parts.take(&self.parts.seqs, self.engine.driver, seq_parts.seqPartsBytesFmt(self.engine.heads, self.engine.gdn_state_fmt)) catch null;
                const zero_gap = kvl.v151C64ZeroGap();
                const will_restore = zero_gap and self.ranks == null and from == .pool and if (s.reuse.saved) |raw| blk: {
                    const kept: *const snap.Snap = @ptrCast(@alignCast(raw));
                    break :blk kept.at == s.reuse.at and kept.at > 0 and kept.at < ids.len and
                        kept.at <= cap and kept.heads.eql(self.engine.heads) and
                        kept.kv_nvfp4 == self.engine.kv_nvfp4 and kept.gdn_state_fmt == self.engine.gdn_state_fmt and
                        (!drafting or kept.head);
                } else false;
                const seq_new = blk: {
                    const first_try = if (self.ranks) |r| r.create(cap) else if (from == .pool) self.kv.pool.?.openMode(cap, will_restore) else if (part_seq) |b| seq_parts.newSeqIn(self.engine, cap, b) else self.engine.newSeq(cap);
                    break :blk first_try catch |err| {
                        // OOM safety: flush pooled contiguous buffers once and retry so pooling never triggers spurious OOM.
                        if (pool_on and self.ranks == null and (self.contig_pool.items.len > 0 or self.taps_pool.items.len > 0)) {
                            flushPoolsForOom(self);
                            if (self.parts.on and from != .pool and part_seq == null) {
                                part_seq = Parts.take(&self.parts.seqs, self.engine.driver, seq_parts.seqPartsBytesFmt(self.engine.heads, self.engine.gdn_state_fmt)) catch null;
                            }
                            const retry = if (from == .pool) self.kv.pool.?.openMode(cap, will_restore) else if (part_seq) |b| seq_parts.newSeqIn(self.engine, cap, b) else self.engine.newSeq(cap);
                            break :blk retry catch |err2| {
                                if (part_seq) |b| Parts.give(&self.parts.seqs, self.gpa, b);
                                self.lanes.removeByPtr(gop.key_ptr);
                                return err2;
                            };
                        }
                        if (part_seq) |b| Parts.give(&self.parts.seqs, self.gpa, b);
                        self.lanes.removeByPtr(gop.key_ptr);
                        return err;
                    };
                };
                gop.value_ptr.* = .{ .seq = seq_new, .alloc_cap = cap, .from = from, .part_seq = part_seq };
                self.kv.opened(from);
                const l = gop.value_ptr;
                l.seq.untaught = s.untaught;
                try attachTap(self, l);
                errdefer {
                    dropLane(self, l);
                    self.lanes.removeByPtr(gop.key_ptr);
                }
                if (drafting and from != .pool and l.part_seq != null) {
                    l.part_draft = Parts.take(&self.parts.drafts, self.engine.driver, mtp.Draft.partsBytes(self.head.?.ids.len, mtp.bufferRows(), self.engine.heads)) catch |err| blk: {
                        if (pool_on and (self.contig_pool.items.len > 0 or self.taps_pool.items.len > 0)) {
                            flushPoolsForOom(self);
                            break :blk try Parts.take(&self.parts.drafts, self.engine.driver, mtp.Draft.partsBytes(self.head.?.ids.len, mtp.bufferRows(), self.engine.heads));
                        }
                        return err;
                    };
                    l.draft = mtp.Draft.initPartsMode(self.gpa, self.engine.driver, self.stream, cap, self.head.?.ids.len, mtp.bufferRows(), self.engine.heads, l.part_draft.?, self.engine.kv_nvfp4) catch |err| blk: {
                        if (pool_on and (self.contig_pool.items.len > 0 or self.taps_pool.items.len > 0)) {
                            flushPoolsForOom(self);
                            break :blk try mtp.Draft.initPartsMode(self.gpa, self.engine.driver, self.stream, cap, self.head.?.ids.len, mtp.bufferRows(), self.engine.heads, l.part_draft.?, self.engine.kv_nvfp4);
                        }
                        return err;
                    };
                } else if (drafting) {
                    l.draft = if (from == .pool)
                        try self.kv.pool.?.draft(&l.seq, cap)
                    else
                        mtp.Draft.initMode(self.gpa, self.engine.driver, self.stream, cap, self.head.?.ids.len, mtp.bufferRows(), self.engine.heads, self.engine.kv_nvfp4) catch |err| blk: {
                            if (pool_on and (self.contig_pool.items.len > 0 or self.taps_pool.items.len > 0)) {
                                flushPoolsForOom(self);
                                break :blk try mtp.Draft.initMode(self.gpa, self.engine.driver, self.stream, cap, self.head.?.ids.len, mtp.bufferRows(), self.engine.heads, self.engine.kv_nvfp4);
                            }
                            return err;
                        };
                }
                if (l.draft) |*d| d.label = s.id;
                s.cached = 0;
                // one rank restores first so a kept state's images skip the tower; ranks send every image's rows unfed
                if (self.ranks == null) {
                    try snaps.resumeKept(self, s, l, ids.len);
                    if (will_restore and (l.filled orelse 0) == 0) try self.kv.pool.?.zeroRun(&l.seq);
                }
                if (s.images.len != 0) {
                    const v = self.vision orelse return error.VisionNotEnabled;
                    l.seq.media = try v.state(ids, s.images, if (self.ranks == null) l.filled.? else 0);
                    if (self.ranks) |r| try r.setMedia(&l.seq);
                }
                if (l.draft) |*d| d.media = if (l.seq.media) |*m| m.view() else null;
                if (self.ranks != null) try snaps.resumeKept(self, s, l, ids.len);
                return l;
            }
            fn clearSharedHc4All(self: *Cuda) void {
                var it = self.lanes.valueIterator();
                while (it.next()) |l| l.shared_hc4 = .{};
            }

            /// One prompt chunk, rows picked as it starts (busy for a warm pass), cut at an unkept mark; true at last.
            pub fn step(self: *Cuda, s: *lanes.Stream, l: *Lane, _: u32) !bool {
                self.clearSharedHc4All();
                const ids = s.prompt();
                const at = l.filled orelse return true;
                if (s.isCancelled()) {
                    s.keepInterruptedPrefill(@intCast(at));
                    return error.Cancelled;
                }
                const raw_rows = @import("cuda_chunk.zig").passRows(&self.lanes, s, if (s.yield_check == null) self.engine.chunk else self.engine.busy_chunk, self.engine.busy_chunk);
                const rows = if (@import("cuda_batch_taps.zig").on()) @min(raw_rows, @import("cuda_lanes_taps.zig").maxPrefillRows()) else raw_rows;
                var marks: [prompt.batch.max_marks]prompt.batch.Mark = .{ .{}, .{} };
                defer snaps.dropPrepared(self, l);
                const cut = snaps.cut(self, s, l, ids, at, @min(ids.len, at + rows), &marks);
                const last = cut.stop == ids.len;
                var ahead = self.engine.ngram.warmAsync(ids, cut.stop, @min(ids.len, cut.stop + rows));
                defer ahead.join();
                if (l.draft) |*d| {
                    try self.ops().prefillChunk(&l.seq, d, ids, at, cut.stop, marks);
                } else if (self.ranks) |r| {
                    try r.forward(Tri, self.tri(), &l.seq, ids[at..cut.stop], .{ .logits = if (last) .last else .none, .prompt = true });
                } else try self.engine.forward(Tri, self.tri(), &l.seq, ids[at..cut.stop], .{ .logits = if (last) .last else .none, .prompt = true, .marks = marks });
                l.filled = if (last) null else cut.stop;
                if (cut.kept > 0) try snaps.handOver(self, s, l, marks[0..cut.kept]);
                if (!last and std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(cut.stop)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(cut.stop));
                return last;
            }
        };
        pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, captured: ?[]const u8, o: Options) !Loaded {
            // Single-threaded engine boot: let standalone TF_THOR_V163_PREFILL_MANY=1 imply V16.2 downstream
            // paths (grouped attn64, 512-row RecoverSsm GDN, batched DSpark16 absorb) without overriding explicit =0.
            if (!@import("builtin").is_test and v163PrefillManyEnabled() and std.c.getenv(v162_prefill_many_env) == null) {
                _ = @import("sys").env.setenv(v162_prefill_many_env, "1", 0);
            }
            return @import("cuda_lanes_load.zig").open(@This(), gpa, io, ctx, dir, captured, o);
        }

        /// The captured set at `dir` when it holds every entry point (the head's too when drafting), else null.
        pub fn comparison(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, ctx: *const cuda.Context, dir: []const u8, drafts: bool) !?cuda.aot.Set {
            return @import("cuda_lanes_load.zig").comparison(gpa, io, driver, ctx, dir, drafts, &captured_entries, &captured_head_entries);
        }

        pub fn follow(ptr: *anyopaque) anyerror!void {
            const self = of(ptr);
            return self.ranks.?.follow(Tri, self.tri(), self.logits.ptr);
        }

        pub fn release(p: *anyopaque) void {
            const own: *Cuda = @ptrCast(@alignCast(p));
            cuda.completion.drain(own.engine.driver, own.stream, "flashnext: release did not drain");
            lanes.proposer.slot_sam.setActiveStreams(0);
            var it = own.lanes.valueIterator();
            while (it.next()) |l| dropLane(own, l);
            own.lanes.deinit(own.gpa);
            flushContigPool(own, false);
            own.contig_pool.deinit(own.gpa);
            for (own.taps_pool.items) |*b| b.free();
            own.taps_pool.deinit(own.gpa);
            own.parts.deinit(own.gpa);
            own.engine.round_graph.clear();
            own.logits.free();
            if (own.head) |h| h.deinit();
            if (own.vision) |v| v.deinit();
            if (own.ranks) |r| r.deinit();
            if (own.kv.pool) |kp| kp.deinit();
            own.engine.deinit();
            if (own.set) |*x| x.deinit();
            own.glue.deinit();
            own.stream.deinit();
            own.gpa.destroy(own);
        }

        fn freePooledContig(gpa: std.mem.Allocator, entry: *PooledContig) void {
            // Free `draft` and `seq` views before backing `part_draft` / `part_seq` blocks (matches `dropLane` invariant).
            if (entry.draft) |*d| d.deinitNoDrain();
            entry.seq.stream = null;
            entry.seq.deinit(gpa);
            if (entry.part_draft) |*b| b.free();
            if (entry.part_seq) |*b| b.free();
            entry.draft = null;
            entry.part_draft = null;
            entry.part_seq = null;
        }

        fn flushContigPool(self: *Cuda, drain_first: bool) void {
            if (self.contig_pool.items.len == 0) return;
            if (drain_first) cuda.completion.drain(self.engine.driver, self.stream, "flashnext: contig pool flush did not drain");
            for (self.contig_pool.items) |*entry| freePooledContig(self.gpa, entry);
            self.contig_pool.clearRetainingCapacity();
        }

        fn flushPoolsForOom(self: *Cuda) void {
            cuda.completion.drain(self.engine.driver, self.stream, "flashnext: OOM pool flush did not drain");
            flushContigPool(self, false);
            for (self.taps_pool.items) |*b| b.free();
            self.taps_pool.clearRetainingCapacity();
        }

        fn attachTap(self: *Cuda, l: *Lane) !void {
            const taps = @import("cuda_batch_taps.zig");
            if (!taps.on()) return;
            if (v164DraftPoolEnabled() and !kvl.v151C64ZeroGap()) {
                const need = taps.plan.ring_rows * taps.plan.rowBytes();
                while (self.taps_pool.pop()) |b| {
                    if (b.len == need) {
                        var tap_ring = b;
                        errdefer tap_ring.free();
                        try taps.bind(l.seq.gen, tap_ring.ptr);
                        l.taps = tap_ring;
                        return;
                    }
                    var drop_b = b;
                    drop_b.free();
                }
            }
            return lane_taps.attach(self, l);
        }

        fn takePooledContig(self: *Cuda, cap: usize, drafting: bool) ?PooledContig {
            var best: ?usize = null;
            var best_cap: usize = std.math.maxInt(usize);
            for (self.contig_pool.items, 0..) |*entry, i| {
                if (entry.alloc_cap < cap or entry.alloc_cap >= best_cap) continue;
                if (entry.seq.kv_nvfp4 != self.engine.kv_nvfp4) continue;
                if (entry.seq.gdn_state_fmt != self.engine.gdn_state_fmt) continue;
                if (!entry.seq.heads.eql(self.engine.heads)) continue;
                if (drafting) {
                    const d = if (entry.draft) |*x| x else continue;
                    if (!d.canReuse(cap, self.head.?.ids.len, mtp.bufferRows(), self.engine.heads, self.engine.kv_nvfp4)) continue;
                } else if (entry.draft != null) continue;
                best = i;
                best_cap = entry.alloc_cap;
            }
            const idx = best orelse return null;
            return self.contig_pool.swapRemove(idx);
        }

        fn resetSeqForReuse(self: *Cuda, entry: *PooledContig, cap: usize, untaught: bool) !void {
            const sizes = @import("cuda_seq_bytes.zig");
            const kv_bytes = sizes.kvBytesMode(cap, entry.seq.heads, entry.seq.kv_nvfp4);
            const idx_bytes = sizes.indexBytes(cap);
            const pool_bytes = sizes.pooledBytes(cap);
            self.engine.round_graph.clear();
            // When `part_seq` owns conv+state+tail AND no `Draft.settle` swap ever moved `state` into `part_draft`,
            // one async memset zeros all 73 fixed state buffers on `self.stream` (FIFO-ordered, 0 host syncs).
            if (entry.part_seq != null and (entry.draft == null or entry.draft.?.recover_ssm)) {
                try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(entry.part_seq.?.ptr, 0, entry.part_seq.?.len, self.stream.handle), "cuMemsetD8Async");
            } else {
                for (entry.seq.conv) |b| try b.fill8(0, self.stream.handle);
                for (entry.seq.state) |b| try b.fill8(0, self.stream.handle);
                if (entry.seq.tail.len > 0) try entry.seq.tail.fill8(0, self.stream.handle);
            }
            if (kv_bytes > 0) {
                for (entry.seq.kc) |b| try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(b.ptr, 0, kv_bytes, self.stream.handle), "cuMemsetD8Async");
                for (entry.seq.vc) |b| try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(b.ptr, 0, kv_bytes, self.stream.handle), "cuMemsetD8Async");
            }
            if (idx_bytes > 0) {
                for (entry.seq.ikc) |b| try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(b.ptr, 0, idx_bytes, self.stream.handle), "cuMemsetD8Async");
            }
            if (pool_bytes > 0) {
                for (entry.seq.pooled) |b| try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(b.ptr, 0, pool_bytes, self.stream.handle), "cuMemsetD8Async");
            }
            entry.seq.gen = @import("cuda_window_graph.zig").nextGen();
            entry.seq.stream = self.stream;
            entry.seq.media = null;
            entry.seq.cap = cap;
            entry.seq.fed = 0;
            entry.seq.history = .{ self.engine.eos, self.engine.eos };
            entry.seq.untaught = untaught;
        }

        fn canFastPoolDrop(self: *const Cuda, l: *const Lane) bool {
            if ((!kvl.v151C64ZeroGap() and !v164DraftPoolEnabled()) or l.from != .pool or self.ranks != null or l.seq.media != null or l.part_draft != null or l.part_seq != null) return false;
            for (l.prepared) |p| if (p != null) return false;
            return true;
        }

        fn canFastContigRecycle(self: *const Cuda, l: *const Lane) bool {
            if (!v164DraftPoolEnabled() or l.from == .pool or self.ranks != null or l.seq.media != null or l.seq.paged != null) return false;
            const backing_cap = if (l.alloc_cap > 0) l.alloc_cap else l.seq.cap;
            if (backing_cap == 0 or backing_cap > max_pooled_contig_cap) return false;
            if (self.contig_pool.items.len >= round_streams) return false;
            for (l.prepared) |p| if (p != null) return false;
            return true;
        }

        fn dropLane(self: *Cuda, l: *Lane) void {
            l.shared_hc4 = .{};
            l.prefill_best = null;
            const pool_on = v164DraftPoolEnabled();
            const zero_gap = kvl.v151C64ZeroGap();
            if (canFastContigRecycle(self, l)) {
                const entry: PooledContig = .{
                    .seq = l.seq,
                    .alloc_cap = if (l.alloc_cap > 0) l.alloc_cap else l.seq.cap,
                    .part_seq = l.part_seq,
                    .draft = l.draft,
                    .part_draft = l.part_draft,
                };
                if (self.contig_pool.append(self.gpa, entry)) |_| {
                    if (self.taps_pool.items.len < round_streams) lane_taps.detachPooled(self, l) else lane_taps.detach(l);
                    if (l.from == .own) _ = self.kv.closeNoDrain(.own, &l.seq);
                    l.draft = null;
                    l.part_draft = null;
                    l.part_seq = null;
                    return;
                } else |_| {}
            }
            const fast_drop = canFastPoolDrop(self, l);
            if (!fast_drop) cuda.completion.drain(self.engine.driver, self.stream, "flashnext: a failed or closed lane did not drain");
            snaps.dropPrepared(self, l);
            if ((zero_gap or pool_on) and self.taps_pool.items.len < round_streams) lane_taps.detachPooled(self, l) else lane_taps.detach(l);
            if (l.draft) |*d| {
                if (fast_drop) d.deinitNoDrain() else d.deinit();
            }
            if (self.ranks) |r| r.drop(&l.seq) else if (fast_drop) {
                _ = self.kv.closeNoDrain(l.from, &l.seq);
            } else if (!self.kv.close(l.from, &l.seq)) l.seq.deinit(self.gpa);
            // the blocks after both: a state / spare swap may have left views of each in the other
            if (l.part_draft) |b| Parts.give(&self.parts.drafts, self.gpa, b);
            if (l.part_seq) |b| Parts.give(&self.parts.seqs, self.gpa, b);
            l.part_draft = null;
            l.part_seq = null;
        }

        fn of(ptr: *anyopaque) *Cuda {
            return @ptrCast(@alignCast(ptr));
        }

        /// V16.2 / V16.3: resolves post-L39 HC4 streams from `l.shared_hc4` (`head.prefill_streams`) when `prefillManyFn`
        /// handled a suffix exceeding `d.rows_cap`, preserving exact `lane_taps.features` when OFF or cleared.
        fn featuresManyFn(ptr: *anyopaque, s: *lanes.Stream, layers: []const u32, start: u64, count: u32) anyerror!be.Features {
            var f = try lane_taps.features(ptr, s, layers, start, count);
            if (v162OrV163PrefillManyEnabled() and @import("cuda_lanes_taps.zig").wants_hc4) {
                const self = of(ptr);
                const l = try self.lane(s);
                if (resolveSharedHc4(l.shared_hc4, start, count, @intCast(weights.wide * 2))) |norm| {
                    f.normalized = norm;
                }
            }
            return f;
        }

        fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self = of(ptr);
            const l = try self.open(s);
            while (!s.yields()) if (try self.step(s, l, 0)) return; // a warm pass steps aside between chunks
            s.keepInterruptedPrefill(@intCast(l.filled.?)); // the cache keeps what it filled
            return error.Yielded;
        }

        fn notePrefillManyFallback(self: *Cuda, v163_many: bool, reason: []const u8, count: usize) bool {
            if (v163_many) {
                self.prefill_many_fallback += 1;
                if (!@import("builtin").is_test) {
                    std.log.info("v163 prefillMany fallback #{d}: {s} ({d} lanes)", .{ self.prefill_many_fallback, reason, count });
                }
            }
            return false;
        }

        /// V15-C1 / V16.1 / V16.2 / V16.3: Batched multi-lane prompt intake (`prefill_many`).
        /// Prefills `ss` in ONE multi-lane forward pass (restoring every stream's `s.reuse.saved` prefix via `self.open`,
        /// plus batched MTP head prefill when drafting), rolling back every opened lane cleanly and returning `false`
        /// on any ineligible/unsupported case. Under V16.3 (`TF_THOR_V163_PREFILL_MANY=1`), short batched prompts with
        /// `s.reuse.marks.len != 0` skip intermediate snapshot storms while solo `ss.len == 1` keeps full snapshotting.
        fn prefillManyFn(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
            const self = of(ptr);
            const v163_many = v163PrefillManyEnabled();
            const v162_many = v162PrefillManyEnabled() or v163_many;
            if (self.ranks != null or ss.len < 2 or ss.len > round_streams) return notePrefillManyFallback(self, v163_many, "ranks_or_count", ss.len);
            const n = ss.len;
            const logits_cap_rows = self.logits.len / (weights.vocab * 2);
            if (n > logits_cap_rows) return notePrefillManyFallback(self, v163_many, "logits_cap", n);

            const taps_mod = @import("cuda_batch_taps.zig");
            const taps_on = taps_mod.on();
            const lanes_taps_mod = @import("cuda_lanes_taps.zig");
            const max_per_lane = @min(prompt.batch.att_rows, if (taps_on) lanes_taps_mod.maxPrefillRows() else prompt.batch.att_rows);

            // Pre-open gate: reject ineligible streams before opening any lane (zero state mutation on fallback).
            const existing = self.lanes.count();
            var pre_specs: [round_streams]PrefillManyPrecheckSpec = undefined;
            var marks_skipped: usize = 0;
            for (ss, 0..) |s, i| {
                if (s.isCancelled() or s.yields()) return notePrefillManyFallback(self, v163_many, "cancelled_or_yield", n);
                const ids = s.prompt();
                if (self.lanes.contains(s)) return notePrefillManyFallback(self, v163_many, "already_open", n);
                for (ss[0..i]) |prev| if (prev == s) return notePrefillManyFallback(self, v163_many, "duplicate", n);
                if (!v163_many and self.kv.waits(ids.len + s.max_new, existing + i)) return false;
                if (s.reuse.marks.len != 0) marks_skipped += 1;
                pre_specs[i] = .{
                    .prompt_len = ids.len,
                    .max_new = s.max_new,
                    .has_images = s.images.len != 0,
                    .has_marks = s.reuse.marks.len != 0,
                    .has_saved = s.reuse.saved != null,
                    .reuse_at = s.reuse.at,
                };
            }
            if (!prefillManyPrecheck(pre_specs[0..n], self.context, max_per_lane, self.engine.chunk, v163_many)) {
                return notePrefillManyFallback(self, v163_many, "precheck", n);
            }

            // Open all lanes atomically (each `self.open(s)` restores `s.reuse.saved` prefix state into `l.seq` & `l.draft`
            // via `snaps.resumeKept`, setting `l.filled = kept.at` and `s.cached = kept.at`); any error rolls back cleanly.
            var opened: usize = 0;
            errdefer for (ss[0..opened]) |rs| releaseFn(ptr, rs);
            for (ss) |s| {
                _ = try self.open(s);
                opened += 1;
            }

            // Look up *Lane pointers AFTER all HashMap insertions complete so rehashing cannot invalidate them.
            var lane_ptrs: [round_streams]*Lane = undefined;
            var specs: [round_streams]PrefillManySpec = undefined;
            for (ss, 0..) |s, i| {
                const l = self.lanes.getPtr(s) orelse {
                    for (ss[0..opened]) |rs| releaseFn(ptr, rs);
                    return notePrefillManyFallback(self, v163_many, "lane_missing", n);
                };
                lane_ptrs[i] = l;
                const dr = if (l.draft) |*d| d else null;
                specs[i] = .{
                    .prompt_len = s.prompt().len,
                    .filled = l.filled,
                    .seq_fed = l.seq.fed,
                    .seq_cap = l.seq.cap,
                    .draft = dr != null,
                    .draft_len = if (dr) |d| d.len else 0,
                    .draft_cap = if (dr) |d| d.cap else 0,
                    .draft_rows_cap = if (dr) |d| d.rows_cap else 0,
                    .draft_drafted = if (dr) |d| d.drafted else 0,
                    .draft_pending = if (dr) |d| d.pending else 0,
                };
            }

            const plan = planPrefillMany(
                specs[0..n],
                max_per_lane,
                self.engine.chunk,
                logits_cap_rows,
                requireInlineHc4For(taps_on, lanes_taps_mod.wants_hc4, v162_many),
            ) orelse {
                for (ss[0..opened]) |rs| releaseFn(ptr, rs);
                return notePrefillManyFallback(self, v163_many, "plan", n);
            };

            const e = self.engine;
            if (plan.shared_stream_rows > 0 or v163_many) self.clearSharedHc4All();
            const ps_base: u64 = if (plan.shared_stream_rows > 0)
                try @import("cuda_mtp_load.zig").ensurePrefillStreams(self.head.?, e.driver, @max(e.chunk, plan.shared_stream_rows))
            else
                0;

            const ids_packed = try self.gpa.alloc(u32, plan.total_rows);
            defer self.gpa.free(ids_packed);
            const untaught = try self.gpa.alloc(bool, plan.total_rows);
            defer self.gpa.free(untaught);
            const scales = try self.gpa.alloc(f32, plan.total_rows);
            defer self.gpa.free(scales);

            e.round_graph.clear();
            const s_buf = try e.reserve(plan.total_rows);
            const scores = try e.reserveScores(plan.max_cap, s_buf.cap);

            var lane_buf: [round_streams]prompt.batch.Lane = undefined;
            var lane_streams: [round_streams]u64 = @splat(0);
            for (0..n) |i| {
                const l = lane_ptrs[i];
                const it = plan.items[i];
                const ids = ss[i].prompt();
                if (l.draft) |*d| {
                    d.media = null;
                    lane_streams[i] = if (it.use_shared_streams)
                        ps_base + it.shared_row0 * weights.wide * 2
                    else
                        d.streams.ptr;
                }
                lane_buf[i] = .{
                    .seq = l.seq.view(scores),
                    .pos = it.at,
                    .rows = it.rows,
                    .streams = lane_streams[i],
                };
                @memcpy(ids_packed[it.row0..][0..it.rows], ids[it.at..ids.len]);
                @memset(untaught[it.row0..][0..it.rows], l.seq.untaught);
            }

            const pocket = @import("cuda_pocket.zig");
            const reads = pocket.reads(untaught, scales);
            defer e.taught_rows = 0;
            if (reads == .some and e.pockets.mask() != 0) e.taught_rows = try e.pockets.rowScales(e.driver, e.stream, scales);
            defer taps_mod.clearDevStaged();

            var p: prompt.batch.Pass(Tri) = .{
                .gpa = e.gpa,
                .io = e.io,
                .stream = e.stream.*,
                .tri = self.tri(),
                .k = &e.batch_k,
                .s = s_buf,
                .m = if (reads == .none) e.shipped() else e.model(),
                .seq = lane_buf[0].seq,
                .lanes = lane_buf[0..n],
                .prefill_last = true,
                .hooks = .{ .logits = .last, .logits_out = self.logits.ptr, .prompt = true },
            };
            if (v161PrefillManyEnabled() or v162_many) {
                // V16.1 / V16.2: stage GPU-resident multi-lane PLE4, device-table taps, and grouped attn64 metadata in one fence.
                try @import("cuda_window_graph.zig").stageWindow(&p, ids_packed, 0);
            }
            try p.chunk(ids_packed, 0, null);

            // Populate MTP head caches for drafting lanes (batched forwardHeadMany for nx <= piece_rows, exact parity with prefillChunk).
            var m_ds: [round_streams]*mtp.Draft = undefined;
            var m_nexts: [round_streams][]const u32 = undefined;
            var m_rows: [round_streams]u64 = undefined;
            var nm: usize = 0;
            for (0..n) |i| {
                const l = lane_ptrs[i];
                const it = plan.items[i];
                const ids = ss[i].prompt();
                if (l.draft) |*d| {
                    const head_to = ids.len - 1;
                    const nx_len = head_to -| it.at;
                    if (nx_len > 0) {
                        if (taps_on) {
                            d.len = head_to;
                        } else if (nx_len <= mtp.piece_rows) {
                            m_ds[nm] = d;
                            m_nexts[nm] = ids[it.at + 1 .. head_to + 1];
                            m_rows[nm] = lane_streams[i];
                            nm += 1;
                        } else {
                            try self.ops().forwardHead(d, ids[it.at + 1 .. head_to + 1], lane_streams[i], false);
                        }
                    }
                }
            }
            if (nm > 0) try self.ops().forwardHeadMany(m_ds[0..nm], m_nexts[0..nm], m_rows[0..nm], false);

            for (0..n) |i| {
                const l = lane_ptrs[i];
                const it = plan.items[i];
                l.shared_hc4 = .{};
                if (l.draft) |*d| {
                    if (it.use_shared_streams) {
                        const src = lane_streams[i] + (it.rows - 1) * weights.wide * 2;
                        try e.driver.check(e.driver.api.cuMemcpyDtoDAsync_v2(d.streams.ptr, src, weights.wide * 2, e.stream.handle), "cuMemcpyDtoDAsync");
                        d.prompt_last = d.streams.ptr;
                        if (v162_many and taps_on and lanes_taps_mod.wants_hc4) {
                            l.shared_hc4 = .{ .ptr = lane_streams[i], .start = it.at, .rows = @intCast(it.rows) };
                        }
                    } else {
                        d.fed0 = it.at;
                        d.rows = it.rows;
                        d.prompt_last = d.streams.ptr + (it.rows - 1) * weights.wide * 2;
                    }
                }
            }

            const draw_batch = @import("cuda_draw_batch.zig");
            var use_gpu_best = false;
            var lane_gpu_best: [round_streams]bool = @splat(false);
            if (v18PrefillGpuArgmaxEnabled()) {
                if (self.head) |hd| if (hd.draw_batch.on and n <= draw_batch.rows_max) {
                    var any_eligible = false;
                    for (0..n) |i| {
                        if (canUsePrefillGpuArgmaxLane(ss[i].sampling != null, ss[i].logprobs != null or ss[i].prompt_logprobs != null, ss[i].grammar != null)) {
                            lane_gpu_best[i] = true;
                            any_eligible = true;
                        }
                    }
                    if (any_eligible) {
                        try hd.best(self.stream, self.logits.ptr, weights.vocab, weights.vocab, n, hd.draw_batch.device.ptr);
                        use_gpu_best = true;
                    }
                };
            }
            try e.complete();
            if (use_gpu_best) {
                const b = self.head.?.draw_batch;
                try cuda.memory.download(e.driver, b.device.ptr, b.host[0 .. n * 16]);
            }
            const full_scores = @import("core").proposal_rows.Scores{ .vocab = weights.vocab, .logical = weights.vocab, .stride = weights.vocab };
            var resumed_lanes: usize = 0;
            for (0..n) |i| {
                const l = lane_ptrs[i];
                l.prefill_best = null;
                var picked_gpu = false;
                if (use_gpu_best and lane_gpu_best[i]) {
                    if (full_scores.pickBest(self.head.?.draw_batch.best(i))) |tok| {
                        l.prefill_best = tok;
                        picked_gpu = true;
                    } else |_| {}
                }
                if (!picked_gpu) {
                    try cuda.memory.download(e.driver, self.logits.ptr + i * weights.vocab * 2, std.mem.sliceAsBytes(l.seq.logits)[0 .. weights.vocab * 2]);
                }
                if (plan.items[i].at > 0) resumed_lanes += 1;
                l.seq.fed = ss[i].prompt().len;
                l.filled = null;
                // Under V16.3, short batched prompts skip intermediate snapshot storms (job.marks still owns the slice).
                if (v163_many) ss[i].reuse.marks = &.{};
            }
            if (v163_many) {
                self.prefill_many_ok += 1;
                if (!@import("builtin").is_test) {
                    std.log.info("v163 prefillMany executed #{d}: {d} lanes, {d} rows ({d} shared_hc4, {d} resumed, {d} marks_skipped)", .{
                        self.prefill_many_ok,
                        n,
                        plan.total_rows,
                        plan.shared_stream_rows,
                        resumed_lanes,
                        marks_skipped,
                    });
                }
            }
            return true;
        }

        /// One chunk of the stream's prompt between the other streams' rounds; the first call opens its caches.
        fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, _: u32) anyerror!bool {
            const self = of(ptr);
            if (self.lanes.getPtr(s) == null and self.kv.waits(s.prompt().len + s.max_new, self.lanes.count())) return false;
            const l = if (self.lanes.getPtr(s)) |x| (if (x.filled != null) x else try self.open(s)) else try self.open(s);
            return self.step(s, l, 0);
        }

        fn cancelPrefillFn(ptr: *anyopaque, s: *lanes.Stream) !void {
            if (of(ptr).lanes.getPtr(s)) |l| if (l.filled) |at| s.keepInterruptedPrefill(@intCast(at));
        }

        fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.filled != null or position != l.seq.fed) return error.PositionMismatch;
            if (l.prefill_best) |tok| {
                l.prefill_best = null;
                if (s.sampling == null and s.logprobs == null and s.grammar == null) return self.take(tok);
            }
            return self.take(try self.tokenAt(&l.seq, s, position, &.{}));
        }

        /// The first token drawn among `mask`'s allowed tokens (structured output), from the prompt's last row.
        fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.filled != null or position != l.seq.fed) return error.PositionMismatch;
            return self.take(try self.tokenAt(&l.seq, s, position, mask));
        }

        fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
            _ = ptr;
            _ = s;
            _ = feed;
            _ = position;
            return error.NotPipelined;
        }

        fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
            const self = of(ptr);
            if (handle >= self.next or self.next - handle > ring) return error.NoSuchToken;
            return self.drawn[handle % ring];
        }

        /// A drafting stream's window in one batched pass; streams without drafts share rounds, each row its own bits.
        fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
            const self = of(ptr);
            var seqs_stk: [round_streams]*prompt.Seq = undefined;
            var ids_stk: [round_streams]u32 = undefined;
            var at_win_stk: [round_streams]usize = undefined;
            var row_ids_stk: [round_streams][mtp.max_rows]u32 = undefined;
            var drafted_stk: [round_streams]usize = undefined;
            const seqs = if (windows.len <= round_streams) seqs_stk[0..windows.len] else try self.gpa.alloc(*prompt.Seq, windows.len);
            defer if (windows.len > round_streams) self.gpa.free(seqs);
            const ids = if (windows.len <= round_streams) ids_stk[0..windows.len] else try self.gpa.alloc(u32, windows.len);
            defer if (windows.len > round_streams) self.gpa.free(ids);
            const at_window = if (windows.len <= round_streams) at_win_stk[0..windows.len] else try self.gpa.alloc(usize, windows.len);
            defer if (windows.len > round_streams) self.gpa.free(at_window);
            const row_ids = if (windows.len <= round_streams) row_ids_stk[0..windows.len] else try self.gpa.alloc([mtp.max_rows]u32, windows.len);
            defer if (windows.len > round_streams) self.gpa.free(row_ids);
            const drafted = if (windows.len <= round_streams) drafted_stk[0..windows.len] else try self.gpa.alloc(usize, windows.len);
            defer if (windows.len > round_streams) self.gpa.free(drafted);
            var plain: usize = 0;
            var held: usize = 0;
            for (windows, out, 0..) |w, *o, wi| {
                if (w.held != 0 or w.parents != null) return error.HeldDraftsNotBuilt;
                const l = try self.lane(w.stream);
                l.shared_hc4 = .{};
                const rows = w.rows();
                if (l.draft != null) {
                    try lane_taps.settle(self, l);
                    if (rows > mtp.window()) return error.WindowTooWide;
                    for (w.positions, 0..) |p, r| if (p != l.seq.fed + 1 + r) return error.PositionMismatch;
                    row_ids[wi][0] = w.pending;
                    @memcpy(row_ids[wi][1..rows], w.tokens);
                    drafted[held] = wi;
                    held += 1;
                } else {
                    if (rows != 1) return error.CannotRewind;
                    if (w.positions[0] != l.seq.fed + 1) return error.PositionMismatch;
                    seqs[plain] = &l.seq;
                    ids[plain] = w.pending;
                    at_window[plain] = wi;
                    plain += 1;
                }
                if (w.tokens.len > 0) @memcpy(o.drafts[0..w.tokens.len], w.tokens);
            }
            const env_rows = try @import("sys").environment.read(usize, "TF_FLASHNEXT_WINDOW_ROWS", mtp.round_rows);
            const cap = @min(@min(env_rows, mtp.round_rows), self.engine.chunk);
            try @import("cuda_lanes_verify.zig").windows(self, windows, out, drafted[0..held], row_ids, cap);
            if (plain > 0) try @import("cuda_plain_round.zig").run(self, Tri, windows, out, seqs[0..plain], ids[0..plain], at_window[0..plain]);
        }

        /// Each window keeps its first rows (a chain's prefix): the DeltaNet states replayed over them alone.
        fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
            const self = of(ptr);
            var seqs: [round_streams]*prompt.Seq = undefined;
            var ds: [round_streams]*mtp.Draft = undefined;
            var keeps: [round_streams]usize = undefined;
            var nr: usize = 0;
            for (windows, paths) |w, path| {
                if (path.len == 0 or path.len > w.rows()) return error.CannotRewind;
                for (path, 0..) |r, i| if (r != i) return error.CannotRewind;
                const l = try self.lane(w.stream);
                if (l.draft) |*d| {
                    if (self.ranks == null and d.log != null and d.open and path.len < d.rows and nr < round_streams) {
                        seqs[nr] = &l.seq;
                        ds[nr] = d;
                        keeps[nr] = path.len;
                        nr += 1;
                    } else try self.ops().rollback(&l.seq, d, path.len);
                } else if (path.len != w.rows()) return error.CannotRewind;
            }
            if (nr > 0) try self.ops().rollbackLateMany(seqs[0..nr], ds[0..nr], keeps[0..nr]);
        }

        /// The head absorbs the kept rows and chains the next window's drafts (Python decode.draft).
        fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
            const self = of(ptr);
            if (self.head == null) return error.NoDraftHead;
            defer lanes_draft.depthLog(self, requests);
            const rule = lanes_draft.rule(self, requests.len);
            // a shared round's chains: their heads in one pass a step (the drafts each would get alone)
            var batched: [mtp_ops.max_lanes]bool = @splat(false);
            if (lanes_draft.batchHeads() and requests.len > 1 and requests.len <= mtp_ops.max_lanes) try lanes_draft.batched(self, requests, &batched);
            for (requests, 0..) |r, ri| {
                if (ri < batched.len and batched[ri]) continue;
                if (r.lanes != null) return error.TreesNotBuilt;
                const l = try self.lane(r.stream);
                const d = if (l.draft) |*x| x else return error.NoDraftHead;
                // the window's kept rows: rollback is idempotent, so a later keep finds it done
                if (r.rows) |path| try self.ops().rollback(&l.seq, d, path.len) else {
                    if (d.open) try self.ops().rollback(&l.seq, d, d.rows);
                }
                if (r.position != l.seq.fed + 1) return error.PositionMismatch;
                // the window's rows past the cache's room cannot run: fewer drafts there
                const count = @min(@min(r.depth, lanes_draft.depthCap(self, requests.len, r.stream.sampling)), l.seq.cap - l.seq.fed - 1);
                if (r.rows) |path| {
                    for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                    if (r.follow.len < path.len) return error.PositionMismatch;
                    try self.ops().draft(d, r.follow[0..path.len], d.streams.ptr, r.position, count, r.stream.sampling, lanes_draft.stopFor(self, rule, r.stream.sampling), &l.chain);
                } else {
                    const first = self.value(r.first orelse return error.NoFirstToken);
                    try self.ops().draft(d, &.{first}, d.prompt_last, r.position, count, r.stream.sampling, lanes_draft.stopFor(self, rule, r.stream.sampling), &l.chain);
                }
            }
        }

        /// The held chain as host tokens: the round loop verifies them as it would copied ones.
        fn treeFn(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.draft == null) return null;
            return .{ .count = @intCast(l.chain.n), .tokens = try gpa.dupe(u32, l.chain.slice()) };
        }

        /// Each held draft's chain chance under the head (windows.nodeChances): p1 * ... * pj at temperature 1.
        fn probabilitiesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.draft == null or out.len > l.chain.n) return false;
            var chance: f64 = 1;
            for (out, l.chain.probs[0..out.len]) |*o, p| {
                chance *= p;
                o.* = chance;
            }
            return true;
        }

        fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
            const self = of(ptr);
            if (self.lanes.fetchRemove(s)) |kv| {
                lanes.proposer.slot_sam.setActiveStreams(self.lanes.count());
                var l = kv.value;
                // its rounds drain first, or the process ends: a failed wait never frees what the GPU may still use.
                // Under V15.1 (`TF_THOR_V151_C64_ZERO_GAP=1`) or V16.4 (`TF_THOR_V164_DRAFT_POOL=1`), clean single-rank
                // lanes stay FIFO-ordered on `self.stream` and recycle buffers without freeing or draining.
                if (!canFastPoolDrop(self, &l) and !canFastContigRecycle(self, &l)) @import("qwen_vision").completion.drain(self.engine.driver, self.stream);
                dropLane(self, &l);
            }
        }

        test {
            _ = @import("cuda_images_test.zig").Cases(Cuda, Cuda.open, dropLane);
            _ = @import("cuda_lanes_restore_test.zig").Cases(Cuda, Cuda.open, snaps.restore, dropLane);
            _ = @import("cuda_lanes_admission_test.zig").Cases(Cuda, Cuda.open, dropLane);
            _ = @import("cuda_score.zig").CapabilityCases(Cuda);
            _ = @import("cuda_lanes_vision_test.zig").Cases(@This());
            _ = @import("cuda_plain_round.zig");
        }

        test "V15-C1 prefill_many vtable gating preserves default OFF and static lifetime when ON" {
            const env = @import("sys").env;
            var self: Cuda = undefined;
            self.head = null;
            self.ranks = null;
            _ = env.unsetenv(prefill_many_env);
            _ = env.unsetenv(v161_prefill_many_env);
            _ = env.unsetenv(v162_prefill_many_env);
            _ = env.unsetenv(v163_prefill_many_env);
            const off_b = self.backend();
            try std.testing.expect(off_b.vtable.prefill_many == null);
            try std.testing.expectEqual(@as(u32, 0), off_b.vtable.many_rows);
            try std.testing.expect(off_b.vtable.features == lane_taps.features);

            _ = env.setenv(prefill_many_env, "1", 1);
            defer _ = env.unsetenv(prefill_many_env);
            const on_b = self.backend();
            try std.testing.expect(on_b.vtable.prefill_many != null);
            try std.testing.expectEqual(prefill_many_rows, on_b.vtable.many_rows);
            // TP=2 ranks always keep prefill_many disabled.
            self.ranks = @ptrFromInt(0x1000);
            const rank_b = self.backend();
            try std.testing.expect(rank_b.vtable.prefill_many == null);
            try std.testing.expectEqual(@as(u32, 0), rank_b.vtable.many_rows);

            // Standalone TF_THOR_V161_PREFILL_MANY=1 activates prefill_many without requiring V15 flag.
            self.ranks = null;
            _ = env.unsetenv(prefill_many_env);
            _ = env.setenv(v161_prefill_many_env, "1", 1);
            defer _ = env.unsetenv(v161_prefill_many_env);
            const v161_b = self.backend();
            try std.testing.expect(v161_b.vtable.prefill_many != null);
            try std.testing.expectEqual(prefill_many_rows, v161_b.vtable.many_rows);
            self.ranks = @ptrFromInt(0x1000);
            const v161_rank_b = self.backend();
            try std.testing.expect(v161_rank_b.vtable.prefill_many == null);
            try std.testing.expectEqual(@as(u32, 0), v161_rank_b.vtable.many_rows);

            // Standalone TF_THOR_V162_PREFILL_MANY=1 activates prefill_many + featuresManyFn while keeping TP=2 OFF.
            self.ranks = null;
            _ = env.unsetenv(v161_prefill_many_env);
            _ = env.setenv(v162_prefill_many_env, "1", 1);
            defer _ = env.unsetenv(v162_prefill_many_env);
            const v162_b = self.backend();
            try std.testing.expect(v162_b.vtable.prefill_many != null);
            try std.testing.expectEqual(prefill_many_rows, v162_b.vtable.many_rows);
            try std.testing.expect(v162_b.vtable.features == featuresManyFn);
            self.ranks = @ptrFromInt(0x1000);
            const v162_rank_b = self.backend();
            try std.testing.expect(v162_rank_b.vtable.prefill_many == null);
            try std.testing.expectEqual(@as(u32, 0), v162_rank_b.vtable.many_rows);

            // Standalone TF_THOR_V163_PREFILL_MANY=1 activates prefill_many + featuresManyFn while keeping TP=2 OFF.
            self.ranks = null;
            _ = env.unsetenv(v162_prefill_many_env);
            _ = env.setenv(v163_prefill_many_env, "1", 1);
            defer _ = env.unsetenv(v163_prefill_many_env);
            const v163_b = self.backend();
            try std.testing.expect(v163_b.vtable.prefill_many != null);
            try std.testing.expectEqual(prefill_many_rows, v163_b.vtable.many_rows);
            try std.testing.expect(v163_b.vtable.features == featuresManyFn);
            self.ranks = @ptrFromInt(0x1000);
            const v163_rank_b = self.backend();
            try std.testing.expect(v163_rank_b.vtable.prefill_many == null);
            try std.testing.expectEqual(@as(u32, 0), v163_rank_b.vtable.many_rows);
        }

        test "V16.4-L3a TF_THOR_V164_DRAFT_POOL zero-gap drain recycle, best-fit reuse, cap/size bounds, and clean deinit" {
            const t = std.testing;
            const env = @import("sys").env;
            try t.expect(!v164DraftPoolEnabledFor(null));
            try t.expect(!v164DraftPoolEnabledFor(""));
            try t.expect(!v164DraftPoolEnabledFor("0"));
            try t.expect(!v164DraftPoolEnabledFor("false"));
            try t.expect(v164DraftPoolEnabledFor("1"));
            try t.expect(v164DraftPoolEnabledFor(" true "));
            try t.expect(v164DraftPoolEnabledFor("ON"));

            const Mock = struct {
                var next_ptr: u64 = 0x200000;
                var allocs: usize = 0;
                var frees: usize = 0;
                var host_allocs: usize = 0;
                var host_frees: usize = 0;
                var memsets: usize = 0;
                var syncs: usize = 0;

                fn reset() void {
                    next_ptr = 0x200000;
                    allocs = 0;
                    frees = 0;
                    host_allocs = 0;
                    host_frees = 0;
                    memsets = 0;
                    syncs = 0;
                }
                fn alloc(p: *u64, n: usize) callconv(.c) cuda.abi.Result {
                    allocs += 1;
                    p.* = next_ptr;
                    next_ptr += std.mem.alignForward(usize, @max(n, 256), 256);
                    return 0;
                }
                fn free(_: u64) callconv(.c) cuda.abi.Result {
                    frees += 1;
                    return 0;
                }
                fn hostAlloc(pp: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
                    host_allocs += 1;
                    pp.* = @ptrFromInt(0x900000 + host_allocs * 256);
                    return 0;
                }
                fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
                    host_frees += 1;
                    return 0;
                }
                fn memsetD8Async(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                    memsets += 1;
                    return 0;
                }
                fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                    syncs += 1;
                    return 0;
                }
            };

            const old_pool = if (std.c.getenv(v164_draft_pool_env)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
            defer {
                if (old_pool) |v| {
                    _ = env.setenv(v164_draft_pool_env, v, 1);
                    t.allocator.free(v);
                } else _ = env.unsetenv(v164_draft_pool_env);
            }
            const old_zg = if (std.c.getenv(v151_c64_zero_gap_env)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
            defer {
                if (old_zg) |v| {
                    _ = env.setenv(v151_c64_zero_gap_env, v, 1);
                    t.allocator.free(v);
                } else _ = env.unsetenv(v151_c64_zero_gap_env);
            }
            _ = env.unsetenv(v151_c64_zero_gap_env);
            const prev_late = mtp.Draft.late_on;
            const prev_rec = mtp.Draft.recover_ssm_on;
            defer {
                mtp.Draft.late_on = prev_late;
                mtp.Draft.recover_ssm_on = prev_rec;
            }
            mtp.Draft.late_on = true;
            mtp.Draft.recover_ssm_on = true;

            Mock.reset();
            var driver: cuda.Driver = undefined;
            driver.api.cuMemAlloc_v2 = Mock.alloc;
            driver.api.cuMemFree_v2 = Mock.free;
            driver.api.cuMemHostAlloc = Mock.hostAlloc;
            driver.api.cuMemFreeHost = Mock.hostFree;
            driver.api.cuMemsetD8Async = Mock.memsetD8Async;
            driver.api.cuStreamSynchronize = Mock.streamSync;
            const stream: cuda.Stream = .{ .d = &driver, .handle = @ptrFromInt(0xCAFE) };

            var eng: prompt.Engine = undefined;
            eng.gpa = t.allocator;
            eng.driver = &driver;
            eng.stream = @constCast(&stream);
            eng.heads = .full;
            eng.kv_nvfp4 = true;
            eng.gdn_state_fmt = .f32;
            eng.eos = 2;
            eng.round_graph = .{};

            var head_ids = [_]u32{ 1, 2, 3, 4 };
            var head: mtp.Head = undefined;
            head.ids = &head_ids;

            var self: Cuda = undefined;
            self.gpa = t.allocator;
            self.context = 65536;
            self.engine = &eng;
            self.vision = null;
            self.ranks = null;
            self.head = &head;
            self.stream = stream;
            self.lanes = .empty;
            self.parts = .{};
            self.taps_pool = .empty;
            self.contig_pool = .empty;
            self.kv = .{};
            defer {
                var it = self.lanes.valueIterator();
                while (it.next()) |l| dropLane(&self, l);
                self.lanes.deinit(t.allocator);
                flushContigPool(&self, false);
                self.contig_pool.deinit(t.allocator);
                for (self.taps_pool.items) |*b| b.free();
                self.taps_pool.deinit(t.allocator);
                self.parts.deinit(t.allocator);
            }

            // 1. Default OFF invariance: closing a contiguous lane drains + frees everything, pool stays empty.
            _ = env.unsetenv(v164_draft_pool_env);
            var s0 = try lanes.Stream.init(t.allocator, .{ .id = "off-0", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 64 });
            defer s0.deinit(t.allocator);
            _ = try self.open(&s0);
            const allocs_off = Mock.allocs;
            try t.expectEqual(@as(usize, 0), Mock.syncs);
            releaseFn(&self, &s0);
            try t.expect(Mock.syncs > 0);
            try t.expectEqual(allocs_off, Mock.frees);
            try t.expectEqual(@as(usize, 0), self.contig_pool.items.len);

            // 2. Active TF_THOR_V164_DRAFT_POOL=1: closing a lane recycles with 0 syncs and 0 cuMemFree_v2!
            Mock.reset();
            try t.expectEqual(@as(c_int, 0), env.setenv(v164_draft_pool_env, "1", 1));
            var s1 = try lanes.Stream.init(t.allocator, .{ .id = "on-1", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 256 });
            defer s1.deinit(t.allocator);
            const l1 = try self.open(&s1);
            const gen1 = l1.seq.gen;
            const dgen1 = l1.draft.?.gen;
            const kc1 = l1.seq.kc[0].ptr;
            const dkc1 = l1.draft.?.kc.ptr;
            l1.seq.fed = 99;
            l1.draft.?.len = 99;
            l1.draft.?.open = true;
            const allocs_1 = Mock.allocs;

            releaseFn(&self, &s1);
            try t.expectEqual(@as(usize, 0), Mock.syncs);
            try t.expectEqual(@as(usize, 0), Mock.frees);
            try t.expectEqual(@as(usize, 0), Mock.host_frees);
            try t.expectEqual(@as(usize, 1), self.contig_pool.items.len);

            // Re-opening a smaller/equal request reuses exact buffers with 0 new allocs, 0 syncs, fresh gens, clean state!
            var s2 = try lanes.Stream.init(t.allocator, .{ .id = "on-2", .prompt = &.{ 5, 6, 7 }, .max_new = 64 });
            defer s2.deinit(t.allocator);
            const l2 = try self.open(&s2);
            try t.expectEqual(allocs_1, Mock.allocs);
            try t.expectEqual(@as(usize, 0), Mock.syncs);
            try t.expectEqual(@as(usize, 0), self.contig_pool.items.len);
            try t.expectEqual(kc1, l2.seq.kc[0].ptr);
            try t.expectEqual(dkc1, l2.draft.?.kc.ptr);
            try t.expect(l2.seq.gen != gen1);
            try t.expect(l2.draft.?.gen != dgen1);
            try t.expectEqual(@as(usize, 0), l2.seq.fed);
            try t.expectEqual(@as(usize, 0), l2.draft.?.len);
            try t.expect(!l2.draft.?.open);
            try t.expectEqualStrings("on-2", l2.draft.?.label);
            // Backing alloc_cap is preserved across smaller reuse so re-closing can serve original cap again.
            try t.expect(l2.alloc_cap > l2.seq.cap);

            // Oversized (> max_pooled_contig_cap) lane is never hoarded in the pool.
            var l_big: Lane = undefined;
            l_big.from = .none;
            l_big.seq.media = null;
            l_big.seq.paged = null;
            l_big.seq.cap = max_pooled_contig_cap + 1;
            l_big.alloc_cap = max_pooled_contig_cap + 1;
            l_big.prepared = .{ null, null };
            try t.expect(!canFastContigRecycle(&self, &l_big));

            // Closing l2 recycles again (0 syncs), and flushContigPool frees 100% of device + host allocations (0 leaks).
            releaseFn(&self, &s2);
            try t.expectEqual(@as(usize, 0), Mock.syncs);
            try t.expectEqual(@as(usize, 1), self.contig_pool.items.len);
            flushContigPool(&self, true);
            try t.expectEqual(@as(usize, 1), Mock.syncs);
            try t.expectEqual(allocs_1, Mock.frees);
            try t.expectEqual(Mock.host_allocs, Mock.host_frees);
            try t.expectEqual(@as(usize, 0), self.contig_pool.items.len);
        }

        test "V16.3 prefillManyPrecheck & planPrefillMany admit short prompts with reuse.marks and mixed resumed offsets" {
            const t = std.testing;
            try t.expect(!v163PrefillManyEnabledFor(null));
            try t.expect(!v163PrefillManyEnabledFor("0"));
            try t.expect(v163PrefillManyEnabledFor("1"));
            try t.expect(v163PrefillManyEnabledFor("true"));
            try t.expect(v163PrefillManyEnabledFor("ON"));
            try t.expect(!prefillManyActiveV163For(null, null, null, null));
            try t.expect(prefillManyActiveV163For(null, null, null, "1"));

            // Reproduce exact V16.2 C32/C64 bounce: 31/63 resumed streams with reuse.marks.len >= 1!
            var c31: [31]PrefillManyPrecheckSpec = undefined;
            for (&c31) |*sp| {
                sp.* = .{ .prompt_len = 60, .max_new = 128, .has_images = false, .has_marks = true, .has_saved = true, .reuse_at = 15 };
            }
            // V16.2 (v163_many=false) rejects marks (100% legacy invariant).
            try t.expect(!prefillManyPrecheck(&c31, 4096, 512, 16384, false));
            // V16.3 (v163_many=true) admits all 31 streams (31 x 45 = 1,395 <= 16,384)!
            try t.expect(prefillManyPrecheck(&c31, 4096, 512, 16384, true));

            // Full C63 burst with marks + mixed fresh/resumed streams also passes precheck and packs cleanly.
            var c63: [63]PrefillManyPrecheckSpec = undefined;
            var c63_plan_specs: [63]PrefillManySpec = undefined;
            for (&c63, &c63_plan_specs, 0..) |*pre, *sp, i| {
                const fresh = (i % 7 == 0);
                const at: usize = if (fresh) 0 else 15;
                pre.* = .{ .prompt_len = 60, .max_new = 128, .has_marks = true, .has_saved = !fresh, .reuse_at = at };
                sp.* = .{ .prompt_len = 60, .filled = at, .seq_fed = at, .seq_cap = 512, .draft = true, .draft_len = at, .draft_cap = 512, .draft_rows_cap = 32 };
            }
            try t.expect(!prefillManyPrecheck(&c63, 4096, 512, 16384, false));
            try t.expect(prefillManyPrecheck(&c63, 4096, 512, 16384, true));
            const p63 = planPrefillMany(&c63_plan_specs, 512, 16384, 64, requireInlineHc4For(true, true, true)).?;
            try t.expectEqual(@as(usize, 63), p63.count);
            try t.expectEqual(@as(usize, 0), p63.items[0].at);
            try t.expectEqual(@as(usize, 60), p63.items[0].rows);
            try t.expectEqual(@as(usize, 15), p63.items[1].at);
            try t.expectEqual(@as(usize, 45), p63.items[1].rows);
            try t.expectEqual(p63.total_rows, p63.shared_stream_rows);

            // Solo ss.len == 1 is NEVER batched (solo Warm KV keeps 100% full prompt-cache snapshotting!).
            try t.expect(!prefillManyPrecheck(c31[0..1], 4096, 512, 16384, true));

            // Images, huge suffixes (>512), and total rows > chunk are rejected before opening any lane.
            var bad_img = c31[0..2].*;
            bad_img[1].has_images = true;
            try t.expect(!prefillManyPrecheck(&bad_img, 4096, 512, 16384, true));

            var bad_suffix = c31[0..2].*;
            bad_suffix[1] = .{ .prompt_len = 600, .max_new = 64, .has_marks = true, .has_saved = true, .reuse_at = 15 };
            try t.expect(!prefillManyPrecheck(&bad_suffix, 4096, 512, 16384, true));

            try t.expect(!prefillManyPrecheck(&c31, 4096, 512, 1000, true)); // 31*45=1395 > 1000
        }

        test "a bad TF_FLASHNEXT_CHUNK, _CHUNK_SOLO or TF_FLASHNEXT_LOAD_THREADS is refused at load before the loader takes a stream, a module or a buffer" {
            const env = @import("sys").env;
            // every driver entry point undefined: the refusal must come before the first call
            var driver: cuda.Driver = undefined;
            const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
            // a chunk the table refuses is named at startup, so it never reaches the reader's own BadChunk
            for ([_]struct { [*:0]const u8, [*:0]const u8, anyerror }{ .{ "TF_FLASHNEXT_CHUNK", "0", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK", "16385", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK", "4k", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK_SOLO", "1024", error.BadChunk }, .{ "TF_FLASHNEXT_LOAD_THREADS", "0", error.BadLoadThreads }, .{ "TF_FLASHNEXT_LOAD_THREADS", "33", error.BadLoadThreads }, .{ "TF_FLASHNEXT_LOAD_THREADS", "8x", error.BadLoadThreads } }) |bad| {
                _ = env.setenv(bad[0], bad[1], 1);
                defer _ = env.unsetenv(bad[0]);
                try std.testing.expectError(bad[2], open(std.testing.allocator, std.testing.io, &ctx, "no-such-checkpoint", null, .{ .context = 4096, .drafts = true }));
            }
        }
    };
}

test "V15-C1 planPrefillMany packs heterogeneous uncached suffixes, cached prefix offsets, and rejects unsafe cases" {
    const t = std.testing;
    try t.expect(!prefillManyEnabledFor(null));
    try t.expect(!prefillManyEnabledFor("0"));
    try t.expect(prefillManyEnabledFor("1"));
    try t.expect(prefillManyEnabledFor("true"));

    // Heterogeneous C64-style burst: cached prefixes + varying uncached tails (1, 14, 30, 64 rows), mix of inline and shared streams.
    const specs = [_]PrefillManySpec{
        .{ .prompt_len = 128, .filled = 127, .seq_fed = 127, .seq_cap = 512, .draft = true, .draft_len = 127, .draft_cap = 512, .draft_rows_cap = 17 },
        .{ .prompt_len = 140, .filled = 126, .seq_fed = 126, .seq_cap = 512, .draft = true, .draft_len = 126, .draft_cap = 512, .draft_rows_cap = 17 },
        .{ .prompt_len = 30, .filled = 0, .seq_fed = 0, .seq_cap = 256, .draft = true, .draft_len = 0, .draft_cap = 256, .draft_rows_cap = 17 },
        .{ .prompt_len = 64, .filled = 0, .seq_fed = 0, .seq_cap = 1024, .draft = false },
    };
    const plan = planPrefillMany(&specs, 512, 16384, 64, false).?;
    try t.expectEqual(@as(usize, 4), plan.count);
    try t.expectEqual(@as(usize, 1 + 14 + 30 + 64), plan.total_rows);
    try t.expectEqual(@as(usize, 1024), plan.max_cap);
    try t.expectEqual(@as(usize, 30), plan.shared_stream_rows);
    // Lane 0: 1 uncached row at pos 127, inline d.streams
    try t.expectEqual(@as(usize, 127), plan.items[0].at);
    try t.expectEqual(@as(usize, 1), plan.items[0].rows);
    try t.expectEqual(@as(usize, 0), plan.items[0].row0);
    try t.expect(!plan.items[0].use_shared_streams);
    // Lane 1: 14 uncached rows at pos 126, inline d.streams
    try t.expectEqual(@as(usize, 126), plan.items[1].at);
    try t.expectEqual(@as(usize, 14), plan.items[1].rows);
    try t.expectEqual(@as(usize, 1), plan.items[1].row0);
    try t.expect(!plan.items[1].use_shared_streams);
    // Lane 2: 30 uncached rows (> 17 rows_cap) carved from shared prefill_streams at offset 0
    try t.expectEqual(@as(usize, 0), plan.items[2].at);
    try t.expectEqual(@as(usize, 30), plan.items[2].rows);
    try t.expectEqual(@as(usize, 15), plan.items[2].row0);
    try t.expect(plan.items[2].use_shared_streams);
    try t.expectEqual(@as(usize, 0), plan.items[2].shared_row0);
    // Lane 3: 64 plain rows
    try t.expectEqual(@as(usize, 45), plan.items[3].row0);
    try t.expectEqual(@as(usize, 64), plan.items[3].rows);
    try t.expect(!plan.items[3].use_shared_streams);

    // Inline HC4 requirement (external drafter wants_hc4) cleanly rejects lane 2 (30 > 17) so serial path handles it.
    try t.expect(planPrefillMany(&specs, 512, 16384, 64, true) == null);

    // Total chunk budget exceeded -> null (clean fallback).
    try t.expect(planPrefillMany(&specs, 512, 100, 64, false) == null);

    // Per-lane att_rows exceeded -> null.
    try t.expect(planPrefillMany(&specs, 32, 16384, 64, false) == null);

    // Single stream -> null (batched path requires >= 2 streams).
    try t.expect(planPrefillMany(specs[0..1], 512, 16384, 64, false) == null);

    // Full C64 burst (64 streams x 30 uncached tokens = 1,920 rows) packs in one pass with contiguous shared_stream_rows.
    var c64: [64]PrefillManySpec = undefined;
    for (&c64, 0..) |*sp, i| {
        const tail: usize = 25 + (i % 11); // 25..35 heterogeneous uncached rows
        sp.* = .{ .prompt_len = 100 + tail, .filled = 100, .seq_fed = 100, .seq_cap = 512, .draft = true, .draft_len = 100, .draft_cap = 512, .draft_rows_cap = 17 };
    }
    const c64_plan = planPrefillMany(&c64, 512, 16384, 64, false).?;
    try t.expectEqual(@as(usize, 64), c64_plan.count);
    try t.expectEqual(c64_plan.total_rows, c64_plan.shared_stream_rows);
    try t.expect(c64_plan.total_rows >= 64 * 25 and c64_plan.total_rows <= 64 * 35);
    try t.expectEqual(c64_plan.total_rows - c64_plan.items[63].rows, c64_plan.items[63].row0);
    try t.expectEqual(c64_plan.items[63].row0, c64_plan.items[63].shared_row0);
}

test "V16.2 PREFILL_MANY eliminates 4.05s wants_hc4 rejection on C32 (32x45=1440) and C64 (64x45=2880)" {
    const t = std.testing;
    // Strict OFF invariance & env parser
    try t.expect(!v162PrefillManyEnabledFor(null));
    try t.expect(!v162PrefillManyEnabledFor("0"));
    try t.expect(!v162PrefillManyEnabledFor("false"));
    try t.expect(v162PrefillManyEnabledFor("1"));
    try t.expect(v162PrefillManyEnabledFor("true"));
    try t.expect(v162PrefillManyEnabledFor("ON"));
    try t.expect(!prefillManyActiveAllFor(null, null, null));
    try t.expect(prefillManyActiveAllFor(null, null, "1"));

    // V16.1 requires inline HC4 (rows_i <= d.rows_cap == 32); V16.2 lifts it via shared_hc4.
    try t.expect(requireInlineHc4For(true, true, false));
    try t.expect(!requireInlineHc4For(true, true, true));
    try t.expect(!requireInlineHc4For(true, false, false));
    try t.expect(!requireInlineHc4For(false, true, false));

    const row_bytes: u32 = @intCast(weights.wide * 2);
    const ps_base: u64 = 0x1000_0000;

    // 1. C32 burst: 32 streams x 45 uncached tokens (prompt=60, cached=15, d.rows_cap=32) = 1,440 rows.
    var c32: [32]PrefillManySpec = undefined;
    for (&c32) |*sp| {
        sp.* = .{ .prompt_len = 60, .filled = 15, .seq_fed = 15, .seq_cap = 1024, .draft = true, .draft_len = 15, .draft_cap = 1024, .draft_rows_cap = 32 };
    }
    // Reproduce V16.1 rejection (returns null -> 32 serial prefills).
    try t.expect(planPrefillMany(&c32, 512, 16384, 64, requireInlineHc4For(true, true, false)) == null);
    // V16.2 admits all 32 streams in ONE batched 1,440-row pass with contiguous shared_hc4 slices!
    const p32 = planPrefillMany(&c32, 512, 16384, 64, requireInlineHc4For(true, true, true)).?;
    try t.expectEqual(@as(usize, 32), p32.count);
    try t.expectEqual(@as(usize, 1440), p32.total_rows);
    try t.expectEqual(@as(usize, 1440), p32.shared_stream_rows);
    for (p32.items[0..32], 0..) |it, i| {
        try t.expect(it.use_shared_streams);
        try t.expectEqual(@as(usize, 15), it.at);
        try t.expectEqual(@as(usize, 45), it.rows);
        try t.expectEqual(i * 45, it.row0);
        try t.expectEqual(i * 45, it.shared_row0);
        const sh: SharedHc4 = .{ .ptr = ps_base + it.shared_row0 * @as(u64, row_bytes), .start = it.at, .rows = @intCast(it.rows) };
        const norm = resolveSharedHc4(sh, 15, 45, row_bytes).?;
        try t.expectEqual(ps_base + i * 45 * @as(u64, row_bytes), norm.buffer);
        try t.expectEqual(@as(u64, 0), norm.byte_offset);
        try t.expectEqual(@as(u32, 45), norm.rows);
        try t.expectEqual(row_bytes, norm.row_bytes);
    }

    // 2. C64 burst (exact C1_L3 shape: 64 streams, prompt=56..62, cached=15 -> 41..47 uncached rows, avg=45 -> 2,880 rows).
    var c64: [64]PrefillManySpec = undefined;
    var expected_total: usize = 0;
    for (&c64, 0..) |*sp, i| {
        const tail: usize = if (i == 63) 45 else (42 + (i % 7)); // heterogeneous 42..48 (> 32 d.rows_cap)
        expected_total += tail;
        sp.* = .{ .prompt_len = 15 + tail, .filled = 15, .seq_fed = 15, .seq_cap = 1024, .draft = true, .draft_len = 15, .draft_cap = 1024, .draft_rows_cap = 32 };
    }
    // Reproduce exact C1_L3 4.05 s wall under V16.1.
    try t.expect(planPrefillMany(&c64, 512, 16384, 64, requireInlineHc4For(true, true, false)) == null);
    // V16.2 packs all 64 streams in ONE forward pass with exact shared_hc4 slices!
    const p64 = planPrefillMany(&c64, 512, 16384, 64, requireInlineHc4For(true, true, true)).?;
    try t.expectEqual(@as(usize, 64), p64.count);
    try t.expectEqual(expected_total, p64.total_rows);
    try t.expectEqual(expected_total, p64.shared_stream_rows);
    var cur: usize = 0;
    for (p64.items[0..64]) |it| {
        try t.expect(it.use_shared_streams);
        try t.expectEqual(cur, it.row0);
        try t.expectEqual(cur, it.shared_row0);
        cur += it.rows;
    }
    try t.expectEqual(expected_total, cur);

    // Exact uniform C64 64x45 = 2,880 rows check.
    var c64_u: [64]PrefillManySpec = undefined;
    for (&c64_u) |*sp| {
        sp.* = .{ .prompt_len = 60, .filled = 15, .seq_fed = 15, .seq_cap = 1024, .draft = true, .draft_len = 15, .draft_cap = 1024, .draft_rows_cap = 32 };
    }
    const p64_u = planPrefillMany(&c64_u, 512, 16384, 64, requireInlineHc4For(true, true, true)).?;
    try t.expectEqual(@as(usize, 2880), p64_u.total_rows);
    try t.expectEqual(@as(usize, 2880), p64_u.shared_stream_rows);

    // Sub-range, single-row, out-of-bounds, and cleared SharedHc4 safety checks.
    const sh_last: SharedHc4 = .{ .ptr = ps_base + 2835 * @as(u64, row_bytes), .start = 15, .rows = 45 };
    const sub = resolveSharedHc4(sh_last, 20, 10, row_bytes).?;
    try t.expectEqual(sh_last.ptr, sub.buffer);
    try t.expectEqual(@as(u64, 5) * row_bytes, sub.byte_offset);
    try t.expectEqual(@as(u64, 20), sub.start);
    try t.expectEqual(@as(u32, 10), sub.rows);
    const single_mid = resolveSharedHc4(sh_last, 15, 1, row_bytes).?;
    try t.expectEqual(@as(u64, 0), single_mid.byte_offset);
    try t.expect(resolveSharedHc4(sh_last, 14, 1, row_bytes) == null);
    try t.expect(resolveSharedHc4(sh_last, 15, 46, row_bytes) == null);
    try t.expect(resolveSharedHc4(sh_last, 60, 1, row_bytes) == null);
    try t.expect(resolveSharedHc4(.{}, 15, 45, row_bytes) == null);
}

test "V18 prefillMany GPU argmax: default OFF and greedy-only eligibility guard" {
    const t = std.testing;
    try t.expect(!v18PrefillGpuArgmaxEnabledFor(null));
    try t.expect(!v18PrefillGpuArgmaxEnabledFor("0"));
    try t.expect(v18PrefillGpuArgmaxEnabledFor("1"));
    try t.expect(v18PrefillGpuArgmaxEnabledFor("on"));

    try t.expect(canUsePrefillGpuArgmaxLane(false, false, false));
    try t.expect(!canUsePrefillGpuArgmaxLane(true, false, false));
    try t.expect(!canUsePrefillGpuArgmaxLane(false, true, false));
    try t.expect(!canUsePrefillGpuArgmaxLane(false, false, true));
    try t.expect(!canUsePrefillGpuArgmaxLane(true, true, true));
}

test {
    _ = @import("cuda_lanes_snap.zig");
}
