//! A TP rank's settings fingerprint, all-gathered before weights load: a mismatch stops every rank.

const std = @import("std");
const cuda = @import("cuda");
const heat = @import("heat");
const l2pf = @import("cuda_l2pf.zig");
pub const hashFile = @import("cuda_rank_hash.zig").hashFile;
pub const hashBytes = @import("cuda_rank_hash.zig").hashBytes;

/// The forward's knobs a rank reads from its environment (the Python family's names and defaults).
pub const Settings = struct {
    shared_expert: bool = true, // TF_GLM_SHARED_EXPERT: decode forks shared work with private scratch unless 0
    gather_post: bool = true, // TF_GLM_GATHER_POST: TP2 decode folds and posts in the RoCE tail unless 0
    prefill_trace: ?[]const u8 = null,
    kv8: bool = false, // --kv-cache fp8, supplied by the native options rather than an environment override
    pages: bool = false, // TF_KV_PAGES as `open` resolves it (with the world and --kv-cache): every sequence on pages
    prompt_fixed_k: bool = false, // TF_GLM_PROMPT_K: one (default) or shape (experimental fixed K slices)
    tiled: bool = true, // TF_GLM_MM: 1 (the bf16 linears on glm_mm, tiled at load) or 0
    split: bool = true, // TF_GLM_PREFILL_REDUCE: split (each rank glues its own rows), ring or gather
    ring: bool = false, // TF_GLM_PREFILL_REDUCE=ring: split, its exchanges passed along the ring (cuda_relay)
    bi: bool = false, // TF_GLM_PREFILL_REDUCE=bi: split, the partials relayed along both ring directions (the fold is ring's)
    kda_wide: bool = true, // TF_GLM_KDA_DECODE_WIDE: 1 (decode windows on KDA's three-kernel chain) or 0
    kda_pad: bool = false, // TF_GLM_KDA_PAD: 1 (an uneven fused KDA input, padded at load, tiled for glm_mm) or 0
    pieces: u32 = 3, // TF_GLM_OVERLAP_PIECES: a prompt chunk's exchanges in this many row pieces (1: whole); unset, 8 under solo on the wire.
    solo: bool = false, // TF_GLM_CHUNK_SOLO: 4096 (prompt buffers for two chunks a pass, while no stream decodes) or 2048
    index_nan: bool = false, // TF_GLM_INDEX_NAN: preserve NaN index scores only when explicitly enabled
    keep_seqs: bool = false, // TF_GLM_KEEP_SEQS: 1 (a released slot keeps its sequence for its next request)
    kept_slot: bool = true, // TF_GLM_KEPT_SLOT: 1 (keep a finished slot's latent rows) or 0 (copy every keep)
    pair: bool = true, // TF_GLM_PROMPT_PAIR: 1 (while no stream decodes, a prompt step takes two chunks, each one's exchanges under the other's sites) or 0
    pair_experts: bool = false, // TF_GLM_PAIR_EXPERTS=1: paired chunks share 128-pair NVFP4 routed-expert items (0: two 64-pair passes)
    prefill_overlap: bool = false, // TF_GLM_PREFILL_OVERLAP=1: overlap final-layer tap exchange with next-chunk prep
    index_split: u32 = 2048, // TF_GLM_INDEX_SPLIT: from this position on, rank 0 splits a prompt chunk's indexer rows (0: never)
    kvt: bool = false, // TF_GLM_KV4=tfq4.5: they are stored in 4.5 bits a value (cuda_kvt_ranks.zig)
    kv_ranks: bool = false, // TF_GLM_KV_RANKS=1: one sequence's latent rows over the ranks (cuda_kv_ranks.zig)
    kv_ranks_poison: bool = false, // the checks': NaN bytes under every gather of them (no variable sets it)
    dsa_columns: bool = false, // TF_GLM_DSA_COLUMNS=1: DSA output shards, Flash over two tiled ranks or full GLM over three
    heat: ?heat.Bands = null, // TF_HEAT_HIGH and TF_HEAT_LOW (upstream's names): a prompt chunk waits on every rank's hottest zone
    layers: u32 = 0, // TF_GLM_LAYERS: the first this many layers only, a thin model for one-GPU checks (0: all)
    dense_bits: u8 = 16, // TF_GLM_DENSE_BITS: the dense linears packed at load to 4, 6 or 8 bits (16: bf16)
    head_bits: u8 = 16, // TF_GLM_HEAD_BITS: the head, likewise
    roce_multi: bool = false, // TF_GLM_ROCE_MULTI: 1 (three ranks or more: small all-gathers on fabric/tp's multirank RoCE beside NCCL) or 0
    roce_wide: bool = false, // TF_ROCE=1: at three ranks or more the RoCE gather and the drafter MLP split (two ranks: always)
    kv_host: u8 = 0, // TF_GLM_KV_HOST=1: KV pages in host memory (1); with TF_GLM_KV_HOST_SHARED=1, one copy a host (2)
    kv_host_gib: f64 = 0, // TF_GLM_KV_HOST_GIB: the host pages' GiB (0: one full window)
    kv_split: bool = false, // TF_GLM_KV_SPLIT: each stream's pages from one owner rank's class (`open` checks it)
    l2pf: l2pf.Options = .{}, // TF_GLM_L2PF and its knobs: a decode window's next weights read into L2 beside it
    kv_live_half: bool = false, // TF_GLM_KV_LIVE_HALF=1: a keep carries the live KDA half alone (cuda_snapshot_layout.zig)
    graphs: bool = false, // TF_GLM_GRAPHS: 1 (verify windows as CUDA graphs, cuda_window_graph) or 0
    draft_split: bool = false, // TF_GLM_DRAFT_SPLIT=1: three ranks or more split the drafter MLP without TF_ROCE=1
    index_share: bool = true, // TF_GLM_INDEX_SHARE (default 1 unless graphs): shared prefix scored once per run
    dflash2_one_sync: bool = false, // TF_GLM_DFLASH2_ONE_SYNC=1: one sync before DFlash2's two readbacks
    mtp_chain: bool = false, // TF_GLM_MTP_CHAIN: greedy TP=2 MTP steps keep their intermediate IDs on device

    /// Whether three ranks or more split the DFlash2 drafter's MLP (dflash.mlpSplit's `wide`); two ranks always do.
    pub fn draftWide(s: Settings) bool {
        return s.roce_wide or s.draft_split;
    }

    /// The settings `get` gives, blank text as unset; `problem` names a value that is not one of the choices.
    pub fn read(comptime get: *const fn ([:0]const u8) ?[]const u8, problem: *[]const u8) !Settings {
        return readSet(&struct {
            fn set(name: [:0]const u8) ?[]const u8 {
                const v = get(name) orelse return null;
                return if (std.mem.trim(u8, v, " \t\r\n").len == 0) null else v; // environment.parse's blank
            }
        }.set, problem);
    }

    /// `read` from a lookup with no blank text, so every name below and in l2pf's reader is unset when blank.
    fn readSet(get: *const fn ([:0]const u8) ?[]const u8, problem: *[]const u8) !Settings {
        var s: Settings = .{};
        s.mtp_chain = (@import("sys").environment.parse("TF_GLM_MTP_CHAIN", get("TF_GLM_MTP_CHAIN")) catch {
            problem.* = "TF_GLM_MTP_CHAIN: 0 or 1";
            return error.BadSetting;
        } orelse 0) != 0;
        s.shared_expert = try @import("cuda_decode_settings.zig").sharedExpert(get, problem);
        s.gather_post = try @import("cuda_decode_settings.zig").gatherPost(get, problem);
        if (get("TF_GLM_DFLASH2_ONE_SYNC")) |v| {
            if (std.mem.eql(u8, v, "1")) s.dflash2_one_sync = true else if (std.mem.eql(u8, v, "0")) s.dflash2_one_sync = false else {
                problem.* = "TF_GLM_DFLASH2_ONE_SYNC: 0 or 1";
                return error.BadSetting;
            }
        }
        s.prefill_trace = @import("cuda_prefill_plan.zig").path(get("TF_GLM_PREFILL_TRACE")) catch {
            problem.* = "TF_GLM_PREFILL_TRACE: a path without control characters";
            return error.BadSetting;
        };
        if (get("TF_GLM_PROMPT_K")) |v| {
            if (std.mem.eql(u8, v, "shape")) s.prompt_fixed_k = true else if (!std.mem.eql(u8, v, "one")) {
                problem.* = "TF_GLM_PROMPT_K: one or shape";
                return error.BadSetting;
            }
        }
        // TF_GLM_PROMPT_TAIL: rank 0's prompt cache reads it (cuda_snaps' cacheRules); a typo is refused on every rank
        if (get("TF_GLM_PROMPT_TAIL")) |v| {
            if (!std.mem.eql(u8, v, "0") and !std.mem.eql(u8, v, "1")) {
                problem.* = "TF_GLM_PROMPT_TAIL: 0 or 1";
                return error.BadSetting;
            }
        }
        if (get("TF_GLM_MM")) |v| {
            if (std.mem.eql(u8, v, "0")) s.tiled = false else if (!std.mem.eql(u8, v, "1")) {
                problem.* = "TF_GLM_MM: 0 or 1";
                return error.BadSetting;
            }
        }
        if (get("TF_GLM_KDA_PAD")) |v| {
            if (std.mem.eql(u8, v, "1")) s.kda_pad = true else if (!std.mem.eql(u8, v, "0")) {
                problem.* = "TF_GLM_KDA_PAD: 0 or 1";
                return error.BadSetting;
            }
        }
        if (get("TF_GLM_PREFILL_REDUCE")) |v| {
            if (std.mem.eql(u8, v, "split")) s.split = true else if (std.mem.eql(u8, v, "ring")) {
                s.split = true;
                s.ring = true;
            } else if (std.mem.eql(u8, v, "bi")) {
                s.split = true;
                s.ring = true;
                s.bi = true;
            } else if (std.mem.eql(u8, v, "gather")) s.split = false else {
                problem.* = "TF_GLM_PREFILL_REDUCE: split, ring, bi or gather";
                return error.BadSetting;
            }
        }
        if (get("TF_GLM_KDA_DECODE_WIDE")) |v| {
            if (std.mem.eql(u8, v, "1")) s.kda_wide = true else if (std.mem.eql(u8, v, "0")) s.kda_wide = false else {
                problem.* = "TF_GLM_KDA_DECODE_WIDE: 0 or 1";
                return error.BadSetting;
            }
        }
        if (get("TF_GLM_ROCE_MULTI")) |v| {
            if (std.mem.eql(u8, v, "1")) s.roce_multi = true else if (std.mem.eql(u8, v, "0")) s.roce_multi = false else {
                problem.* = "TF_GLM_ROCE_MULTI: 0 or 1";
                return error.BadSetting;
            }
        }
        if (get("TF_ROCE")) |v| s.roce_wide = std.mem.eql(u8, v, "1");
        if (get("TF_GLM_CHUNK_SOLO")) |v| {
            if (std.mem.eql(u8, v, "4096")) s.solo = true else if (std.mem.eql(u8, v, "2048")) s.solo = false else {
                problem.* = "TF_GLM_CHUNK_SOLO: 2048 or 4096";
                return error.BadSetting;
            }
        }
        s.l2pf = try l2pf.Options.read(get, problem);
        if (get("TF_GLM_PROMPT_PAIR")) |v| {
            if (std.mem.eql(u8, v, "1")) s.pair = true else if (std.mem.eql(u8, v, "0")) s.pair = false else {
                problem.* = "TF_GLM_PROMPT_PAIR: 0 or 1";
                return error.BadSetting;
            }
        }
        s.index_nan = @import("cuda_index_nan.zig").parse(get("TF_GLM_INDEX_NAN")) catch {
            problem.* = "TF_GLM_INDEX_NAN: 0 or 1";
            return error.BadSetting;
        };
        if (get("TF_GLM_KEEP_SEQS")) |v| try readFlag(v, &s.keep_seqs, "TF_GLM_KEEP_SEQS: 0 or 1", problem);
        s.kept_slot = try keptSlot(get, problem);
        if (get("TF_GLM_PAIR_EXPERTS")) |v| try readFlag(v, &s.pair_experts, "TF_GLM_PAIR_EXPERTS: 0 or 1", problem);
        if (get("TF_GLM_PREFILL_OVERLAP")) |v| try readFlag(v, &s.prefill_overlap, "TF_GLM_PREFILL_OVERLAP: 0 or 1", problem);
        if (get("TF_GLM_DSA_COLUMNS")) |v| try readFlag(v, &s.dsa_columns, "TF_GLM_DSA_COLUMNS: 0 or 1", problem);
        if (get("TF_GLM_KV_RANKS")) |v| try readFlag(v, &s.kv_ranks, "TF_GLM_KV_RANKS: 0 or 1", problem);
        if (get("TF_GLM_KV4")) |v| if (std.mem.eql(u8, v, "tfq4.5")) {
            s.kvt = true;
        } else try readFlag(if (std.mem.eql(u8, v, "0")) v else "", &s.kvt, "TF_GLM_KV4: 0 or tfq4.5", problem);
        if (get("TF_GLM_OVERLAP_PIECES")) |v| {
            s.pieces = std.fmt.parseInt(u32, v, 10) catch 0;
            if (s.pieces < 1 or s.pieces > 8) {
                problem.* = "TF_GLM_OVERLAP_PIECES: 1 to 8";
                return error.BadSetting;
            }
        }
        if (get("TF_GLM_INDEX_SPLIT")) |v| {
            s.index_split = std.fmt.parseInt(u32, v, 10) catch {
                problem.* = "TF_GLM_INDEX_SPLIT: the position a prompt chunk's indexer rows split from, or 0 for never";
                return error.BadSetting;
            };
        }
        if (get("TF_GLM_LAYERS")) |v| {
            s.layers = std.fmt.parseInt(u32, v, 10) catch 0;
            if (s.layers == 0) {
                problem.* = "TF_GLM_LAYERS: the first how many layers, 1 or more";
                return error.BadSetting;
            }
        }
        inline for (.{ .{ "TF_GLM_DENSE_BITS", "dense_bits" }, .{ "TF_GLM_HEAD_BITS", "head_bits" } }) |e| if (get(e[0])) |v| {
            const b = std.fmt.parseInt(u8, v, 10) catch {
                problem.* = e[0] ++ ": 4, 6, 8 or 16";
                return error.BadSetting;
            };
            @field(s, e[1]) = switch (b) {
                4, 6, 8, 16 => b,
                0 => 16, // the old family's spelling of bf16
                else => {
                    problem.* = e[0] ++ ": 4, 6, 8 or 16";
                    return error.BadSetting;
                },
            };
        };
        s.heat = heat.bandsFrom(get("TF_HEAT_HIGH"), get("TF_HEAT_LOW")) catch {
            problem.* = "TF_HEAT_HIGH and TF_HEAT_LOW: both or neither, in degrees, with low at or under high";
            return error.BadSetting;
        };
        if (s.prompt_fixed_k and !s.tiled) {
            problem.* = "TF_GLM_PROMPT_K=shape requires TF_GLM_MM=1";
            return error.BadSetting;
        }
        s.graphs = @import("sys").environment.value(bool, "TF_GLM_GRAPHS", get("TF_GLM_GRAPHS"), false) catch {
            problem.* = "TF_GLM_GRAPHS: 0 or 1";
            return error.BadSetting;
        };
        const share = @import("sys").environment.value(?bool, "TF_GLM_INDEX_SHARE", get("TF_GLM_INDEX_SHARE"), null) catch {
            problem.* = "TF_GLM_INDEX_SHARE: 0 or 1";
            return error.BadSetting;
        };
        if (share == true and s.graphs) { // graphs hold no page list, so explicit 1 beside graphs is refused
            problem.* = "TF_GLM_INDEX_SHARE=1 beside TF_GLM_GRAPHS=1: a graph would replay another window's shared runs";
            return error.BadSetting;
        }
        s.index_share = share orelse !s.graphs;
        if (get("TF_GLM_KV_HOST")) |v| {
            if (std.mem.eql(u8, v, "1")) s.kv_host = 1 else if (!std.mem.eql(u8, v, "0")) {
                problem.* = "TF_GLM_KV_HOST: 0 or 1";
                return error.BadSetting;
            }
        }
        if (get("TF_GLM_KV_HOST_SHARED")) |v| {
            if (std.mem.eql(u8, v, "1") and s.kv_host == 1) s.kv_host = 2 else if (!std.mem.eql(u8, v, "0")) {
                problem.* = if (std.mem.eql(u8, v, "1")) "TF_GLM_KV_HOST_SHARED=1 requires TF_GLM_KV_HOST=1" else "TF_GLM_KV_HOST_SHARED: 0 or 1";
                return error.BadSetting;
            }
        }
        if (get("TF_GLM_KV_HOST_GIB")) |v| {
            s.kv_host_gib = std.fmt.parseFloat(f64, v) catch 0;
            if (!(s.kv_host_gib > 0) or s.kv_host == 0) {
                problem.* = "TF_GLM_KV_HOST_GIB: the host pages' GiB, more than 0, with TF_GLM_KV_HOST=1";
                return error.BadSetting;
            }
        }
        if (get("TF_GLM_DRAFT_SPLIT")) |v| {
            if (std.mem.eql(u8, v, "1")) s.draft_split = true else if (!std.mem.eql(u8, v, "0")) {
                problem.* = "TF_GLM_DRAFT_SPLIT: 0 or 1";
                return error.BadSetting;
            }
        }
        if (get("TF_GLM_KV_LIVE_HALF")) |v| {
            if (std.mem.eql(u8, v, "1")) s.kv_live_half = true else if (!std.mem.eql(u8, v, "0")) {
                problem.* = "TF_GLM_KV_LIVE_HALF: 0 or 1";
                return error.BadSetting;
            }
        }
        if (get("TF_GLM_KV_SPLIT")) |v| {
            if (std.mem.eql(u8, v, "1") or std.mem.eql(u8, v, "on")) s.kv_split = true else if (!std.mem.eql(u8, v, "0") and !std.mem.eql(u8, v, "off")) {
                problem.* = "TF_GLM_KV_SPLIT: 0, off, 1 or on";
                return error.BadSetting;
            }
        }
        // refused here, before the weights load: the wire's bootstrap meets at rank 0, its kernel comes from the image
        if (s.roce_multi and (get("TF_TP_MASTER") == null or get("TF_TP_KERNEL_IMAGE") == null)) {
            problem.* = "TF_GLM_ROCE_MULTI=1 requires TF_TP_MASTER and TF_TP_KERNEL_IMAGE";
            return error.BadSetting;
        }
        if (s.kda_pad and !s.tiled) {
            problem.* = "TF_GLM_KDA_PAD=1 requires TF_GLM_MM=1 (glm_mm is what reads the padded rows)";
            return error.BadSetting;
        }
        return s;
    }
};

/// TF_GLM_KEPT_SLOT=1 retains a finished sequence's latent rows; 0 restores copy-on-finish.
pub fn keptSlot(get: *const fn ([:0]const u8) ?[]const u8, problem: *[]const u8) !bool {
    const v = get("TF_GLM_KEPT_SLOT") orelse return true;
    if (std.mem.eql(u8, v, "1")) return true;
    if (std.mem.eql(u8, v, "0")) return false;
    problem.* = "TF_GLM_KEPT_SLOT: 0 or 1";
    return error.BadSetting;
}
/// The most ranks a world holds: rank 0's greedy pick gathers every rank's top-1 into one host array of this size.
pub const max_world = 16;

/// A setting by name (null when unset): a registered switch through the profile registry, the rest as before.
pub fn environment(name: [:0]const u8) ?[]const u8 {
    return @import("profile").lookup(name);
}

/// Whether the group brings up its own RoCE path: not where TF_GLM_ROCE_MULTI=1 lends fabric/tp's wire (3+ ranks).
pub fn ownRoce(s: Settings, world: usize) bool {
    return !(s.roce_multi and world >= 3);
}

/// TF_GLM_CHUNK_SOLO with TF_GLM_ROCE_MULTI at three ranks or more (the wire opens; TP=2 stays on NCCL): 8 pieces.
pub fn wirePieces(s: *Settings, world: usize, comptime get: *const fn ([:0]const u8) ?[]const u8) void {
    const set = if (get("TF_GLM_OVERLAP_PIECES")) |v| std.mem.trim(u8, v, " \t\r\n").len > 0 else false; // blank: unset, as `read`
    if (!set and s.solo and s.roce_multi and world >= 3) s.pieces = 8;
}

/// The tools' form (tf-cuda-test): the world from TF_GLM_WORLD, their input as it always was, not their own arguments.
pub fn toolPieces(s: *Settings, comptime get: *const fn ([:0]const u8) ?[]const u8) void {
    const v = get("TF_GLM_WORLD") orelse return;
    wirePieces(s, std.fmt.parseInt(usize, v, 10) catch return, get);
}

/// What every rank must agree on, as bytes the communicator carries.
pub const Fingerprint = extern struct {
    layout: u32 = 35, // this struct's version (34, plus kvt)
    world: u32,
    rank: u32,
    kv8: u32 = 0,
    pages: u32 = 0, // TF_KV_PAGES: the engine's own sequence is made on pages at init, so every rank pages alike
    kv_split: u16 = 0, // TF_GLM_KV_SPLIT: rank 0 books owner classes and every rank checks the ids it sends
    kv_ranks: u8 = 0, // TF_GLM_KV_RANKS: every rank keeps its own third of the latent rows, or each keeps all
    kvt: u8 = 0, // TF_GLM_KV4: the ranks send each other rows and index keys as stored
    prompt_fixed_k: u32,
    tiled: u32,
    dsa_columns: u32 = 0, // TF_GLM_DSA_COLUMNS: both ranks load and gather the same backbone output shards
    split: u32, // TF_GLM_PREFILL_REDUCE: 0 gather, 1 split, 2 ring, 4 bi
    kda_wide: u32,
    kda_pad: u32 = 0, // TF_GLM_KDA_PAD: every rank's KDA input rows carry one width
    kv_live_half: u32 = 0, // TF_GLM_KV_LIVE_HALF: every rank keeps the live KDA half alone (1) or the head whole (0)
    pieces: u32,
    pair: u32, // TF_GLM_PROMPT_PAIR: rank 0's paired steps need the second chunk's buffers on every rank
    pair_experts: u32 = 0, // TF_GLM_PAIR_EXPERTS: every rank sizes the joint plan and twin scratch alike
    prefill_overlap: u32 = 0, // TF_GLM_PREFILL_OVERLAP: every rank posts the final tap exchange on the same stream
    layers: u32, // TF_GLM_LAYERS (0: all)
    mtp: u32, // 1: the MTP head loads and runs (drafts on); 2: and DFlash2 (--drafter), whose rounds gather
    mtp_chain: u32 = 0, // TF_GLM_MTP_CHAIN: every rank takes the same intermediate-ID path
    vision: u32 = 0, // --vision's image tokens (0: off): rank 0 sends image rows every rank must hold
    video_tokens: u32 = 0,
    max_images: u32 = 0,
    max_videos: u32 = 0,
    max_frames: u32 = 0,
    roce_multi: u32 = 0, // TF_GLM_ROCE_MULTI: every rank opens the borrowed wire or none does (a lone rank would wait on it)
    roce_wide: u32 = 0, // TF_ROCE=1: three ranks or more split the drafter MLP and gather by RoCE, or none does
    draft_split: u32 = 0, // TF_GLM_DRAFT_SPLIT=1: three ranks or more split the drafter MLP, or none does
    index_share: u32 = 1, // TF_GLM_INDEX_SHARE: every rank puts a shared window's streams in one order, or none does
    dflash2_one_sync: u32 = 0, // TF_GLM_DFLASH2_ONE_SYNC: every rank runs the same DFlash2 readback sync
    kv_host: u32 = 0, // TF_GLM_KV_HOST(_SHARED): every rank sizes the pool alike and maps the shared file, or none does
    solo: u32 = 0, // TF_GLM_CHUNK_SOLO: rank 0's solo passes need the wider prompt buffers on every rank
    index_nan: u32 = 0, // every rank must use the same nonfinite score arithmetic
    keep_seqs: u32 = 0, // TF_GLM_KEEP_SEQS: every rank keeps a released slot's sequence alike
    kept_slot: u32 = 1, // TF_GLM_KEPT_SLOT: every rank must retain and evict the same slot states
    l2pf: [4]u32 = @splat(0), // TF_GLM_L2PF's words: every rank prefetches alike, so none waits on a slower one's windows
    shared_expert: u32 = 1,
    gather_post: u32 = 1,
    bits: u32 = 16 << 8 | 16, // TF_GLM_DENSE_BITS << 8 | TF_GLM_HEAD_BITS: every rank's matmuls read the same codes
    capacity: u64, // tokens a sequence holds
    heat_high: f64, // the heat bands in degrees (0 and 0: off): every rank must wait alike
    heat_low: f64,
    kv_host_gib: f64 = 0, // TF_GLM_KV_HOST_GIB: each rank's row marks span the host pages rank 0 counts
    config: [32]u8, // sha256 of config.json
    program: [32]u8, // sha256 of this executable
    checkpoint: [64]u8, // hex digest of the checkpoint's metadata and every shard byte, through the digest cache

    prefill_trace: [32]u8 = @splat(0),

    pub const Field = @import("cuda_rank_fields.zig").Field;

    pub fn of(
        world: usize,
        rank: usize,
        s: Settings,
        capacity: usize,
        mtp: bool,
        config: [32]u8,
        program: [32]u8,
        checkpoint_digest: [32]u8,
    ) Fingerprint {
        const f: Fingerprint = .{
            .kv8 = @intFromBool(s.kv8),
            .pages = @intFromBool(s.pages),
            .kv_split = @intFromBool(s.kv_split),
            .world = @intCast(world),
            .rank = @intCast(rank),
            .prompt_fixed_k = @intFromBool(s.prompt_fixed_k),
            .tiled = @intFromBool(s.tiled),
            .dsa_columns = @intFromBool(s.dsa_columns),
            .kv_ranks = @intFromBool(s.kv_ranks),
            .kvt = @intFromBool(s.kvt),
            .split = if (!s.split) 0 else if (s.bi) 4 else if (s.ring) 2 else 1,
            .kda_wide = @intFromBool(s.kda_wide),
            .kda_pad = @intFromBool(s.kda_pad),
            .kv_live_half = @intFromBool(s.kv_live_half),
            .pieces = s.pieces,
            .pair = @intFromBool(s.pair),
            .pair_experts = @intFromBool(s.pair_experts),
            .prefill_overlap = @intFromBool(s.prefill_overlap),
            .layers = s.layers,
            .mtp = @intFromBool(mtp),
            .mtp_chain = @intFromBool(s.mtp_chain),
            .roce_multi = @intFromBool(s.roce_multi),
            .roce_wide = @intFromBool(s.roce_wide and world >= 3), // two ranks ask by default, so a lone TF_ROCE=1 there is no difference
            .draft_split = @intFromBool(s.draft_split and world >= 3), // two ranks split whatever it says
            .index_share = @intFromBool(s.index_share),
            .dflash2_one_sync = @intFromBool(s.dflash2_one_sync),
            .kv_host = s.kv_host,
            .kv_host_gib = s.kv_host_gib,
            .solo = @intFromBool(s.solo),
            .index_nan = @intFromBool(s.index_nan),
            .keep_seqs = @intFromBool(s.keep_seqs),
            .kept_slot = @intFromBool(s.kept_slot),
            .l2pf = s.l2pf.words(),
            .shared_expert = @intFromBool(s.shared_expert),
            .gather_post = @intFromBool(s.gather_post),
            .bits = @as(u32, s.dense_bits) << 8 | s.head_bits,
            .capacity = capacity,
            .heat_high = if (s.heat) |b| b.high_c else 0,
            .heat_low = if (s.heat) |b| b.low_c else 0,
            .prefill_trace = traceDigest(s.prefill_trace),
            .config = config,
            .program = program,
            .checkpoint = std.fmt.bytesToHex(checkpoint_digest, .lower),
        };
        return f;
    }
};

pub const Mismatch = struct { field: Fingerprint.Field, rank: usize };

/// The first field where rank `r`'s fingerprint differs from rank 0's (or holds the wrong rank), null when all agree.
pub fn mismatch(all: []const Fingerprint) ?Mismatch {
    for (all, 0..) |f, r| {
        if (f.layout != all[0].layout) return .{ .field = .layout, .rank = r };
        if (f.rank != r) return .{ .field = .rank, .rank = r };
        const fields = .{ "kv8", "pages", "kv_split", "prompt_fixed_k", "world", "tiled", "dsa_columns", "kv_ranks", "kvt", "split", "kda_wide", "kda_pad", "kv_live_half", "pieces", "pair", "pair_experts", "prefill_overlap", "layers", "mtp", "mtp_chain", "vision", "video_tokens", "max_images", "max_videos", "max_frames", "roce_multi", "roce_wide", "draft_split", "index_share", "dflash2_one_sync", "kv_host", "solo", "index_nan", "keep_seqs", "kept_slot", "l2pf", "shared_expert", "gather_post", "bits", "capacity", "heat_high", "heat_low", "kv_host_gib", "config", "program", "checkpoint", "prefill_trace" };
        inline for (fields) |name| {
            if (!std.mem.eql(u8, std.mem.asBytes(&@field(f, name)), std.mem.asBytes(&@field(all[0], name))))
                return .{ .field = @field(Fingerprint.Field, name), .rank = r };
        }
    }
    return null;
}

/// Every rank's `mine` in rank order, over one ncclAllGather.
pub fn gather(
    comptime T: type,
    d: *const cuda.Driver,
    lib: *const cuda.nccl.Library,
    comm: cuda.nccl.Comm,
    stream: cuda.Stream,
    rank: usize,
    mine: T,
    out: []T,
) !void {
    const size = @sizeOf(T);
    var dev = try cuda.DeviceBuffer.alloc(d, size * out.len);
    defer dev.free();
    try dev.uploadAsync(rank * size, std.mem.asBytes(&mine), stream.handle);
    const gathered = lib.api.ncclAllGather(dev.ptr + rank * size, dev.ptr, size, .u8, comm, stream.handle);
    try lib.check(gathered, "ncclAllGather");
    try stream.synchronize();
    try dev.download(0, std.mem.sliceAsBytes(out));
}

/// All-gathers `mine` over `comm`; any disagreement is error.RankMismatch on every rank, printing what differs.
pub fn agree(
    d: *const cuda.Driver,
    lib: *const cuda.nccl.Library,
    comm: cuda.nccl.Comm,
    stream: cuda.Stream,
    mine: Fingerprint,
    out: []Fingerprint,
) !void {
    try gather(Fingerprint, d, lib, comm, stream, mine.rank, mine, out);
    if (mismatch(out)) |m| {
        std.debug.print("REFUSE rank settings: rank {d}'s {s} differs from rank 0's ({s})\n", .{ m.rank, @tagName(m.field), explain(m.field) });
        return error.RankMismatch;
    }
}

/// Before loading: direct split reaches every rank, so each pair is probed; the ring only passes rows to neighbours.
pub fn probeStart(d: *const cuda.Driver, lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, stream: cuda.Stream, s: Settings, rank: usize, world: usize) !void {
    if (s.bi and world != 4) {
        std.debug.print("REFUSE TF_GLM_PREFILL_REDUCE=bi: rank {d} is one of {d} ranks; the two-direction relay is written for a switchless ring of four (use ring)\n", .{ rank, world });
        return error.BiNeedsFourRanks;
    }
    if (s.split and !s.ring) try probeSplit(d, lib, comm, stream, rank, world);
}

/// Before loading, split's peers: one value each way with each, in rank order (no pair waits on a later one).
fn probeSplit(d: *const cuda.Driver, lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, stream: cuda.Stream, rank: usize, world: usize) !void {
    var dev = try cuda.DeviceBuffer.alloc(d, 8);
    defer dev.free();
    for (0..world) |peer| if (peer != rank) {
        try lib.check(lib.api.ncclGroupStart(), "ncclGroupStart");
        try lib.check(lib.api.ncclSend(dev.ptr, 1, .f32, @intCast(peer), comm, stream.handle), "ncclSend");
        try lib.check(lib.api.ncclRecv(dev.ptr + 4, 1, .f32, @intCast(peer), comm, stream.handle), "ncclRecv");
        lib.check(lib.api.ncclGroupEnd(), "ncclGroupEnd") catch return unreachablePeer(rank, peer);
        stream.synchronize() catch return unreachablePeer(rank, peer);
    };
}

/// The latest pair split refused, which a test build keeps for its test instead of printing the refusal.
pub var refused_pair: ?[2]usize = null;

fn unreachablePeer(rank: usize, peer: usize) error{SplitUnreachable} {
    if (@import("builtin").is_test) {
        refused_pair = .{ rank, peer };
        return error.SplitUnreachable;
    }
    std.debug.print("REFUSE TF_GLM_PREFILL_REDUCE=split: rank {d} cannot exchange with rank {d}; split sends every rank's rows to every other, and a fabric where some ranks reach only their neighbours (a ring of four without a switch) needs TF_GLM_PREFILL_REDUCE=ring or gather\n", .{ rank, peer });
    return error.SplitUnreachable;
}

const explain = @import("cuda_ranks_explain.zig").explain;

pub fn mediaFingerprint(f: *Fingerprint, limits: @import("cuda_images.zig").Limits) void {
    f.vision = limits.image_tokens;
    f.video_tokens = limits.video_tokens;
    f.max_images = limits.max_images;
    f.max_videos = limits.max_videos;
    f.max_frames = limits.max_frames;
}

/// The checkpoint digest a rank sends: its metadata and every shard byte, read again only for a file that changed.
pub fn artifact(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) ![32]u8 {
    return @import("core").checkpoint_identity.fullIdentity(gpa, io, dir);
}
fn readFlag(v: []const u8, out: *bool, msg: []const u8, problem: *[]const u8) !void {
    if (std.mem.eql(u8, v, "1")) out.* = true else if (std.mem.eql(u8, v, "0")) out.* = false else {
        problem.* = msg;
        return error.BadSetting;
    }
}
test {
    _ = @import("cuda_rank_settings_test.zig");
    _ = @import("cuda_ranks_split_test.zig"); // TF_GLM_KV_SPLIT's reading and agreement
}

fn traceDigest(path: ?[]const u8) [32]u8 {
    var digest: [32]u8 = @splat(0);
    if (path) |p| std.crypto.hash.sha2.Sha256.hash(p, &digest, .{});
    return digest;
}
test "GLM prefill ledger: ranks agree on off and exact path bytes" {
    const t = std.testing;
    var all = [_]Fingerprint{
        Fingerprint.of(2, 0, .{}, 32768, true, @splat(0), @splat(0), @splat(0)),
        Fingerprint.of(2, 1, .{}, 32768, true, @splat(0), @splat(0), @splat(0)),
    };
    try t.expect(mismatch(&all) == null);
    all[1].prefill_trace = traceDigest("cold");
    try t.expectEqual(Fingerprint.Field.prefill_trace, mismatch(&all).?.field);
    all[0].prefill_trace = traceDigest("cold");
    try t.expect(mismatch(&all) == null);
    all[1].prefill_trace = traceDigest("other");
    try t.expectEqual(Fingerprint.Field.prefill_trace, mismatch(&all).?.field);
}
