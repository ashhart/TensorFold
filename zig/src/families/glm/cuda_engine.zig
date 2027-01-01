//! One TP rank's GLM-5.3-Flash CUDA engine (the Python family's decode.Engine); all ranks draw the same tokens.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const config = @import("config.zig");
const shard = @import("cuda_shard.zig");
const weights = @import("cuda_weights.zig");
const fw = @import("cuda_forward.zig");
const ranks = @import("cuda_ranks.zig");
const sampler = @import("cuda_sampler.zig");
const repetition = @import("cuda_repetition.zig");
const repetition_device = @import("cuda_repetition_device.zig");
const prompt_lp = @import("cuda_prompt_logprobs.zig");
const heat = @import("heat");
const modelopt = @import("core").modelopt;
const images_mod = @import("cuda_images.zig");
const tile = @import("cuda_tile.zig");
const mm_mod = @import("cuda_mm.zig");
const dflash = @import("dflash.zig");
const prof_mod = @import("cuda_prof.zig");
const pages_mod = @import("cuda_pages.zig");
const l2pf_mod = @import("cuda_l2pf.zig");
const prompt_pair = @import("cuda_prompt_pair.zig");
const tp = @import("tp");
const held_shares = @import("cuda_engine_shares.zig");
const mesh_mod = @import("mesh");
const window_graph = @import("cuda_window_graph.zig");
pub const Options = @import("cuda_engine_types.zig").Options;
/// The most drafts a chain holds (decode.DepthPolicy's top depth).
pub const max_drafts = @import("cuda_mtp_loop.zig").max_depth;
/// A greedy pick as it crosses ranks: (value, id) and padding, so the RoCE gather (16-byte packs) can carry it.
const pair_bytes = 16;
const pick_rows = @import("cuda_engine_pick.zig").pick_rows;
/// A prompt pass's chunk rows (decode.prefill's).
pub const prompt_rows = fw.prefill_rows;
pub const solo_rows = fw.solo_rows;
pub const max_together = @import("cuda_state.zig").prompt_heads;
pub const Prompt = struct { slot: u32, ids: []const u32 };
/// A shared verify's max rows and streams: under hc_pre's 64-row block change; 16 streams take 2 rows each.
pub const shared_rows = 32;
pub const max_shared = 16;
const types = @import("cuda_engine_types.zig");
const snapshots = @import("cuda_snapshots.zig");
const prompt_solo = @import("cuda_prompt_solo.zig");
pub const prompt_cuts = @import("cuda_prompt_cuts.zig"); // cuda_lanes' resume check too
pub const Part = types.Part;
pub const DraftPart = @import("cuda_mtp_shared.zig").DraftPart;
pub const Kept = types.Kept;
const Seq = types.Seq;
const Snap = types.Snap;
pub const Resume = types.Resume;
pub const Cancel = types.Cancel;
pub const Marks = types.Marks;

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    c: config.Config,
    share: shard.Share,
    spans: []shard.Span, // every rank's vocabulary span
    lib: *const cuda.nccl.Library,
    comm: cuda.nccl.Comm,
    group: ?*const cuda.tp_group.Group = null, // the main stream's all-gathers (RoCE on two ranks); null: lib and comm
    mesh: mesh_mod.Mesh, // this rank's place: one tensor group of `world` ranks
    backend: *tp.group.Backend, // the boundary's communicator over lib and comm, then the group once it is up
    collective: tp.Collective, // backend's, made once so a const engine hands it out
    images: ?*images_mod.Images = null, // --vision: a prompt pass's image rows (rank 0 encodes, the others receive)
    packs: mm_mod.Packed = .{}, // the linears packed at load and their bits (TF_GLM_DENSE_BITS, _HEAD_BITS)
    drafter: ?*dflash.Drafter = null, // --drafter: DFlash2 (every rank runs its passes; rank 0 selects the drafts)
    mtp_pick: ?cuda.Function = null, // TF_GLM_MTP_CHAIN: the next greedy MTP ID prepared on the device
    profs: [fw.window_rows]?*prof_mod.Prof = @splat(null), // TF_GLM_PROF=1: verify sections' GPU time, by rows
    prefill_trace: ?*@import("cuda_prefill_trace.zig").Trace = null,
    profiling_prompt: ?*prof_mod.Prof = null,
    prompt_profs: [4]?*prof_mod.Prof = @splat(null), // and prompt chunks': to 64, 256, 1024, 2048 rows
    checkpoint_digest: [32]u8,
    page_kernel_digest: [32]u8 = @splat(0),
    settings: ranks.Settings,
    m: fw.Modules,
    stream: cuda.Stream,
    pieces: fw.Pieces,
    w: weights.Weights,
    bp: fw.Buffers, // prompt chunks
    pair: ?prompt_pair.Pair = null, // TF_GLM_PROMPT_PAIR: a paired prompt step's second chunk
    bd: fw.Buffers, // verify windows
    bm: ?fw.Buffers = null, // the MTP head's rows (only when the native MTP head is loaded)
    bs: ?fw.Buffers = null, // shared verify windows (with the MTP head, as the lane core shares only then)
    pairs: cuda.DeviceBuffer, // every rank's (value, id) of a greedy draw
    waiter: cuda.host_wait.Waiter = .{}, // TF_CUDA_HOST_WFE: the greedy picks' parked waits
    smp: sampler.Sampler,
    processor_rows: repetition_device.Device = .{},
    drawing_draft: bool = false,
    seqs: std.ArrayList(?*Seq) = .empty, // every stream's sequence by slot (the lane backend's), slot 0 made at init
    cur: *Seq = undefined, // the bound slot's: every step below runs on it
    slot: u32 = 0,
    capacity: usize,
    mtp: bool,
    has_drafter: bool = false, // external drafter (--drafter): skips MTP layer weights and MTP KV cache
    graphs: ?window_graph.Graphs = null, // TF_GLM_GRAPHS=1: verify windows as CUDA graphs (cuda_window_graph)
    heat_gate: heat.Gate, // upstream's bands (off unless set), read before each prompt chunk on the gathered maximum
    shared_buf: cuda.DeviceBuffer, // one f64 every rank all-reduces to its maximum
    snaps: std.AutoHashMapUnmanaged(u64, Snap) = .empty, // kept prompt states by id (the same ids on every rank)
    snap_pages: ?snapshots.pages.Pool = null,
    snap_setup: ?snapshots.Setup = null,
    snap_store: ?*@import("engine_api").prompt_cache.Store = null,
    resident_snaps: bool = true, // TF_GLM_KEPT_SLOT: latent prefixes stay in finished slots until reuse
    next_snap: u64 = 1, // rank 0: the next id
    announce: u64 = 0, // rank 0: a state kept at this chunk's mark, for the other ranks to copy at its gate
    dropped: std.ArrayList(u32) = .empty, // rank 0: ids dropped since the other ranks last heard (cuda_follow)
    prompt_logprobs: ?prompt_lp.Want = null, // a prompt pass's rows asked for (every rank runs the head on them)
    prompt_bufs: ?prompt_lp.Buffers = null, // their head passes' buffers, made at the first pass that asks
    prompt_tried: bool = false, // that pass came: without buffers after it, the passes take the window's
    prompt_out: prompt_lp.Output, // a head pass's logprob words, then its picks, host-mapped (rank 0 reads them)
    structured: bool = false, // a structured output step: every rank's draws gather whole rows, rank 0 masks them
    pages: ?*pages_mod.Pages = null, // the other streams' KV pages and sequences (cuda_pages), once the server attached them
    index_split: bool = false, // the next prompt step's indexer rows split across the ranks: rank 0's choice, the chunk's flag 2
    cap_rows: u32 = 0, // full GLM-5.3: a capped prompt step's rows (cuda_prompt_cuts.cappedRows), this step's alone
    index_splits: u64 = 0, // prompt steps whose indexer rows split (glm-split-check counts them)
    share_pages: bool = false, // TF_KV_SHARE: a kept state leaves its prefix's pages to the shared store that holds them
    keep_seqs: bool = false, // TF_GLM_KEEP_SEQS: a released slot keeps its sequence for its next request
    shared_side: ?@import("cuda_shared_side.zig").Side = null,
    snap_drafter: bool = false, // kept states carry DFlash2's ring: TP=1 or rank 0's TF_GLM_REQUEST_STARTS
    pass_len: usize = 0, // the prompt pass's ids (prefillChunk): DFlash2 taps only its last WIN rows
    l2pf: ?l2pf_mod.L2pf = null, // TF_GLM_L2PF: the prefetch's side stream, kernels and table, made after the weights tile
    local: []held_shares.Local = &.{}, // full GLM-5.3 at TP=1: the other shares this process runs (cuda_engine_shares)
    rank_buf: [held_shares.max_held]fw.Rank = undefined, // those shares as the forward's ranks

    /// True when the target model's native MTP head layer and its KV cache are loaded.
    pub fn mtpHead(e: *const Engine) bool {
        return e.mtp and !e.has_drafter;
    }

    /// Opens rank `rank` of `world` over `comm`; the ranks agree on settings (cuda_ranks) before the weights load.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ctx: *const cuda.Context, checkpoint: []const u8, lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, rank: usize, world: usize, o: Options) !*Engine {
        if (world > ranks.max_world) return error.TooManyRanks; // before anything is allocated
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const cfg_path = try std.fs.path.join(a, &.{ checkpoint, "config.json" });
        const text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(64 << 20));
        const is_tfq3 = @import("cuda_tfq3.zig").isTfq3(gpa, io, checkpoint);
        var why: modelopt.Why = .{};
        @import("cuda_admit.zig").admitIn(gpa, io, checkpoint, text, is_tfq3, &why) catch |err| {
            std.log.err("{s}: {s}", .{ cfg_path, why.text() });
            return err;
        };
        var c = try @import("config_dsa.zig").of(gpa, text);
        try @import("cuda_kv_ranks.zig").admit(&c, o.settings);
        const is_tfq6 = !is_tfq3 and @import("cuda_tfq6.zig").has(gpa, io, checkpoint, &c);
        c.oproj = try @import("cuda_oproj.zig").wanted(io, checkpoint, &c, is_tfq6);
        if (c.oproj) std.log.info("glm: every layer's o_proj from its TFQ v6 shard, 6 bits", .{});
        if (is_tfq3 or is_tfq6) c.enableTfqAlign();
        var stream = try cuda.Stream.init(d, false);
        errdefer stream.deinit();
        const config_hash = try ranks.hashFile(a, io, cfg_path);
        const program_hash = try ranks.hashFile(a, io, "/proc/self/exe");
        const checkpoint_digest = try @import("cuda_checkpoint_identity.zig").of(a, io, checkpoint, world, is_tfq3 or is_tfq6);
        var fp = ranks.Fingerprint.of(
            world,
            rank,
            o.settings,
            o.capacity,
            o.mtp,
            config_hash,
            program_hash,
            checkpoint_digest,
        );
        if (o.vision) |lim| ranks.mediaFingerprint(&fp, lim);
        fp.mtp += @intFromBool(o.drafter);
        try ranks.agree(d, lib, comm, stream, fp, try a.alloc(ranks.Fingerprint, world));
        try ranks.probeStart(d, lib, comm, stream, o.settings, rank, world);
        const place = mesh_mod.Mesh.init(.{ .tensor = std.math.cast(u32, world) orelse 0 }, std.math.cast(u32, rank) orelse std.math.maxInt(u32)) catch return error.BadRank;
        const tg = place.group(.tensor);
        const held = try held_shares.held(&c, tg.rank, tg.world);
        var share = try shard.withDsaColumns(&c, held.first, held.total, tg.world, o.settings.dsa_columns, o.settings.tiled, is_tfq3);
        const backend = try gpa.create(tp.group.Backend);
        errdefer gpa.destroy(backend);
        backend.* = .{ .d = d, .lib = lib, .comm = comm, .rank = tg.rank, .world = tg.world, .owner = o.owner };
        const kb = @import("cuda_kda_block.zig");
        kb.tile_pad = o.settings.kda_pad; // its common width for glm_mm, else this rank's own rows to 16 bytes
        kb.pad_to = if (kb.tile_pad) kb.padWidth(c.kda_heads, world) else kb.alignedWidth(share.kda.len());
        const spans = try gpa.alloc(shard.Span, held.total); // every share's vocabulary rows
        errdefer gpa.free(spans);
        for (spans, 0..) |*sp, q| sp.* = (try shard.Share.of(&c, q, held.total)).vocab;
        const block32 = if (@import("cuda_admit.zig").modelOpt(gpa, text, is_tfq3)) try @import("cuda_experts.zig").wantsBlock32(gpa, text) else null;
        var m = try fw.Modules.load(d, ctx, block32, c.rope != 0, is_tfq3, if (is_tfq6) .{ .width = share.moeMost(&c), .dims = c.hidden, .topk = c.topk, .fp16 = @import("cuda_tfq6.zig").halves(&c) } else null);
        errdefer m.deinit();
        if (c.oproj) try @import("cuda_oproj.zig").reserve(&m.tfq6.?, share.mla.len() * c.v_dim, c.hidden);
        if (is_tfq6) try @import("cuda_tfq6_mats.zig").reserve(&m.tfq6.?, io, checkpoint, &c, share);
        if (c.kv_ranks) m.kv_ranks = try @import("cuda_kv_ranks.zig").Kernels.load(d, o.settings.kv_ranks_poison);
        if (c.exl3_mul1) m.mul1 = try @import("cuda_mul1.zig").Runtime.init(d);
        const pair = prompt_pair.wanted(o.settings.pair, o.settings.solo, world);
        const joint_experts = pair and o.settings.pair_experts;
        var pieces = try fw.Pieces.init(d, o.settings.pieces, pair, o.settings.prefill_overlap and o.drafter and world == 2 and !c.dsa);
        errdefer pieces.deinit();
        if (o.settings.layers > c.layers) return error.BadLayers;
        const layers = try a.alloc(u32, if (o.settings.layers > 0) o.settings.layers else c.layers);
        for (layers, 0..) |*l, i| l.* = @intCast(i);
        try @import("cuda_loop.zig").refused(&c, layers.len, &o);
        try @import("cuda_admit.zig").experts(gpa, text, &c, layers.len, is_tfq6);
        const mtp_load = @import("cuda_mtp_load.zig").mode(&c, is_tfq3, o.mtp, o.drafter);
        if (o.mtp and c.mtp > 0 and mtp_load == .none and rank == 0) std.log.info("glm: a mul1 (FITQ) checkpoint's MTP layer is not loaded; no MTP drafts", .{});
        e.* = .{ .gpa = gpa, .io = io, .heat_gate = .{ .bands = o.settings.heat, .root = @import("cuda_engine_prof.zig").heatRoot() }, .shared_buf = undefined, .d = d, .c = c, .share = share, .spans = spans, .lib = lib, .comm = comm, .group = null, .mesh = place, .backend = backend, .collective = backend.collective(), .checkpoint_digest = checkpoint_digest, .settings = o.settings, .m = m, .stream = stream, .pieces = pieces, .w = undefined, .capacity = o.capacity, .bp = undefined, .bd = undefined, .pairs = undefined, .smp = undefined, .prompt_out = undefined, .mtp = mtp_load != .none, .has_drafter = o.drafter, .graphs = if (o.settings.graphs) .{} else null, .snap_drafter = @import("cuda_drafter_snap.zig").enabled(rank, world, @import("cuda_env.zig").requestStarts()) };
        // The engine copy owns mutable mul1 scratch before weights.load can reserve or grow it.
        m.mul1 = null;
        errdefer if (e.m.mul1) |*r| r.deinit();
        e.keep_seqs = o.settings.keep_seqs; // release keeps a slot's sequence with TF_GLM_KEEP_SEQS=1
        if (o.settings.mtp_chain and e.mtpHead() and world == 2 and !c.dsa)
            e.mtp_pick = try m.mods[6].function("tf_glm_mtp_pick");
        if (e.mtp_pick != null and rank == 0) std.log.info("glm: TF_GLM_MTP_CHAIN=1, greedy MTP IDs stay on device between drafts", .{});
        const has_packs = o.settings.dense_bits != 16 or o.settings.head_bits != 16;
        if (has_packs and !o.settings.tiled) return error.PackedNeedsGlmMm;
        if (held.count > 1) try held_shares.refused(&o, o.drafter, o.vision != null or has_packs);
        const tiler: tile.Tiler = .{ .gpa = gpa, .mk = &e.m.mm, .s = stream, .d = d, .enabled = o.settings.tiled, .dense = o.settings.dense_bits, .head = o.settings.head_bits, .packs = &e.packs };
        e.w = try @import("cuda_load_owner.zig").finish(try weights.load(gpa, io, d, stream, e.m.tools(), checkpoint, c, share, layers, mtp_load), tiler, tile.Tiler.apply);
        errdefer e.w.deinit();
        errdefer {
            gpa.free(e.packs.ptrs);
            gpa.free(e.packs.bits);
        }
        e.m.mm.prompt_fixed_k = o.settings.prompt_fixed_k;
        e.m.tiled = o.settings.tiled;
        if (o.settings.tiled) e.m.packs = &e.packs;
        if (held.count == 1 and o.settings.l2pf.want(try ctx.capability(), world)) e.l2pf = try l2pf_mod.L2pf.init(gpa, d, &e.w, o.settings.l2pf);
        errdefer if (e.l2pf) |*p| p.deinit();
        if (e.settings.pages and pages_mod.pageBytes(e) == 0) {
            e.settings.pages = false;
            e.settings.kv_split = false;
        }
        errdefer e.seqs.deinit(gpa); // the slot list grows before its first sequence is made
        if (e.settings.pages) try pages_mod.ownSequence(e) else try e.bind(0); // pages place the unwindowed pool
        errdefer e.free(0);
        e.bp = if (joint_experts) try fw.Buffers.initPairExperts(d, &e.w, prompt_solo.bufferRows(o.settings.solo), o.capacity, e.m.mla_ovn) else try fw.Buffers.init(d, &e.w, prompt_solo.bufferRows(o.settings.solo), true, o.capacity, e.m.mla_ovn);
        errdefer e.bp.deinit();
        if (o.settings.solo and rank == 0) std.log.info("glm: prompt passes of {d} rows, {d} while another stream decodes", .{ fw.solo_rows, fw.prefill_rows });
        if (world > 1 and rank == 0) std.log.info("glm: a prompt chunk's exchanges in {d} row pieces", .{o.settings.pieces});
        if (pair) e.pair = try prompt_pair.Pair.init(d, &e.w, &e.bp, &e.pieces, o.capacity, joint_experts, e.m.mla_ovn);
        errdefer if (e.pair) |*p| p.deinit();
        e.bd = try fw.Buffers.init(d, &e.w, fw.window_rows, false, o.capacity, e.m.mla_ovn);
        errdefer e.bd.deinit();
        if (e.bd.kv_ranks) |*x| e.bp.kv_ranks.?.lend(x);
        if (e.mtpHead()) e.bm = try fw.Buffers.init(d, &e.w, fw.window_rows, false, o.capacity, e.m.mla_ovn);
        errdefer if (e.bm) |*b| b.deinit();
        if (e.mtp) e.bs = try fw.Buffers.initShared(d, &e.w, shared_rows, o.capacity, e.m.mla_ovn);
        errdefer if (e.bs) |*b| b.deinit();
        e.pairs = try cuda.DeviceBuffer.alloc(d, pair_bytes * held.total * pick_rows);
        errdefer e.pairs.free();
        try d.check(d.api.cuMemsetD8_v2(e.pairs.ptr, 0, pair_bytes * held.total * pick_rows), "cuMemsetD8"); // each pair's padding stays zero
        try held_shares.load(e, held, .{ .tiler = tiler, .checkpoint = checkpoint, .layers = layers, .mtp = mtp_load });
        errdefer held_shares.deinit(e);
        try held_shares.fill(e);
        e.smp = try sampler.Sampler.init(d, c.vocab, fw.window_rows);
        errdefer e.smp.deinit();
        errdefer e.freeProfs();
        try @import("cuda_engine_prof.zig").setup(e, layers.len);
        if (o.settings.shared_expert) e.shared_side = try @import("cuda_shared_side.zig").Side.init(d, &e.m);
        errdefer if (e.shared_side) |*side| side.deinit();
        e.prompt_out = try prompt_lp.Output.init(d);
        errdefer e.prompt_out.free();
        e.shared_buf = try cuda.DeviceBuffer.alloc(d, 8);
        errdefer e.shared_buf.free();
        if (o.settings.bi and rank == 0) std.log.info("glm: a split piece's partials relayed along both ring directions (TF_GLM_PREFILL_REDUCE=bi; the fold is ring's)", .{});
        e.resident_snaps = o.settings.kept_slot;
        errdefer @import("cuda_load_owner.zig").drain(stream, d);
        try e.stream.synchronize();
        try @import("cuda_engine_prof.zig").ledger(e);
        return e;
    }

    pub fn deinit(e: *Engine) void {
        cuda.completion.drain(e.d, e.stream, "GLM engine did not drain before its graphs and buffers were freed");
        if (e.shared_side) |*side| side.deinit();
        held_shares.deinit(e);
        e.processor_rows.deinit();
        e.gpa.free(e.packs.ptrs);
        e.gpa.free(e.packs.bits);
        if (e.drafter) |dr| dr.deinit();
        e.closeSnaps();
        e.dropped.deinit(e.gpa);
        e.shared_buf.free();
        e.freeProfs();
        if (e.graphs) |*g| g.clear(e.gpa);
        if (e.prompt_bufs) |*b| b.free();
        e.prompt_out.free();
        e.smp.deinit();
        e.pairs.free();
        e.waiter.deinit();
        if (e.bs) |*b| b.deinit();
        if (e.bm) |*b| b.deinit();
        e.bd.deinit();
        if (e.pair) |*p| p.deinit();
        e.bp.deinit();
        if (e.pages) |p| p.deinit();
        for (0..e.seqs.items.len) |i| e.freeSeq(i);
        e.seqs.deinit(e.gpa);
        if (e.l2pf) |*p| p.deinit();
        e.w.deinit();
        e.pieces.deinit();
        e.m.deinit();
        // The ledger closes while its stream lives, so events still in flight can complete before the receipt.
        @import("cuda_prefill_trace.zig").close(e.prefill_trace);
        e.stream.deinit();
        e.gpa.free(e.spans);
        e.gpa.destroy(e.backend);
        const gpa = e.gpa;
        gpa.destroy(e);
    }

    const freeProfs = @import("cuda_engine_prof.zig").freeProfs;

    /// The serving group, its RoCE wires open: the main stream's and the boundary's gathers take its route now.
    pub fn installGroup(e: *Engine, g: *cuda.tp_group.Group, from: []const u8) void {
        e.group = g;
        e.backend.group = g;
        std.log.info("[tensorfold] glm: rank {d} of {d} ({s}) sums through the {t} collective (RoCE gathers {s})", .{ g.rank, g.world, from, e.collective.kind(), if (g.fast != null or g.multi != null) "on" else "off" });
    }

    pub fn exchange(e: *const Engine) fw.Exchange {
        if (e.local.len > 0) return .local; // the held shares meet in this process
        return .{ .nccl = .{ .lib = e.lib, .comm = e.comm, .collective = e.collective, .gather_post = if (e.group) |g| (if (e.settings.gather_post) g.fast else null) else null } };
    }

    pub fn view(e: *Engine, b: *fw.Buffers, out: *[1]fw.Rank) fw.Forward {
        out.* = .{.{ .w = &e.w, .st = &e.cur.st, .b = b }};
        const im: ?fw.ImageRows = if (e.images) |v| .{ .v = v, .slot = e.slot } else null;
        return .{ .d = e.d, .m = &e.m, .stream = e.stream, .ranks = if (e.local.len > 0) held_shares.ranks(e, b) else out, .exchange = e.exchange(), .pieces = prompt_pair.piecesOf(e, b), .split = e.settings.split, .ring = e.settings.ring, .bi = e.settings.bi, .kda_wide = e.settings.kda_wide, .images = im, .taps = if (e.drafter) |dr| dr.taps(b == &e.bp) else null, .shared_side = if (e.shared_side) |*side| side else null, .l2pf = if (e.l2pf) |*p| p else null, .pair_experts = e.pair != null and e.settings.pair_experts };
    }

    /// Binds slot `slot`'s sequence for the steps that follow, making it (a zeroed state) on first use.
    pub fn bind(e: *Engine, slot: u32) !void {
        if (slot >= e.seqs.items.len) try e.seqs.appendNTimes(e.gpa, null, slot + 1 - e.seqs.items.len);
        const made = e.seqs.items[slot] == null;
        const previous = if (e.images != null) e.cur else null;
        const previous_slot = if (e.images != null) e.slot else 0;
        errdefer {
            if (made) e.free(slot);
            if (previous) |q| {
                e.cur = q;
                e.slot = previous_slot;
            }
        }
        if (made) {
            const q = try e.gpa.create(Seq);
            errdefer e.gpa.destroy(q);
            q.* = try held_shares.seq(e);
            e.seqs.items[slot] = q;
        }
        e.cur = e.seqs.items[slot].?;
        e.slot = slot;
        if (e.images) |v| try v.activate(slot);
    }

    /// Frees slot `slot`'s sequence unless the slot keeps it (a paged one gives its pages back) and binds slot 0.
    pub fn release(e: *Engine, slot: u32) void {
        e.processor_rows.table.len = 0;
        if (e.seqs.items[slot]) |q| @import("cuda_snapshot_refs.zig").release(e, q);
        if (e.images) |v| v.release(slot);
        const paged = if (e.pages) |p| p.paged(slot) else false;
        if (paged) e.pages.?.close(slot) else if (!keepsSequence(e, slot)) e.free(slot);
        e.cur = e.seqs.items[0].?;
        e.slot = 0;
    }
    /// Whether a released slot keeps its sequence: slot 0 always, every slot with TF_GLM_KEEP_SEQS.
    pub fn keepsSequence(e: *const Engine, slot: u32) bool {
        return slot == 0 or e.keep_seqs or snapshots.residentAt(e, slot);
    }

    fn closeSnaps(e: *Engine) void {
        var it = e.snaps.valueIterator();
        while (it.next()) |s| e.freeSnap(s);
        e.snaps.deinit(e.gpa);
        e.snaps = .empty;
        if (e.snap_pages) |*p| {
            p.deinit();
            e.snap_pages = null;
        }
        e.snap_store = null;
    }

    fn free(e: *Engine, slot: usize) void {
        if (e.seqs.items[slot] == null) return;
        snapshots.copyOut(e, @intCast(slot), null);
        cuda.completion.drain(e.d, e.stream, "GLM sequence release did not drain");
        e.freeSeq(slot);
    }

    fn freeSeq(e: *Engine, slot: usize) void {
        const q = e.seqs.items[slot] orelse return;
        q.st.deinit();
        held_shares.freeStates(e.gpa, q.more);
        q.cuts.deinit(e.gpa);
        e.gpa.destroy(q);
        e.seqs.items[slot] = null;
    }

    /// Bytes one more stream's sequence takes on this rank: its state arena, and at TP=1 the held shares' too.
    pub fn seqBytes(e: *const Engine) u64 {
        return held_shares.seqBytes(e.seqs.items[0].?);
    }

    /// The committed length: the pending token sits at this position, a window's row r draws position pos + 1 + r.
    pub fn pos(e: *const Engine) usize {
        return e.cur.st.pos;
    }

    /// A follower's begin: rank 0's next request; no image rows from an earlier one splice into it.
    pub fn beginFollowing(e: *Engine, sampling: ?sampler.Sampling) !void {
        if (e.images) |v| v.clear();
        return e.begin(sampling);
    }

    /// A fresh sequence with `sampling` (null or temperature 0: greedy); resident latent rows stay until overwritten.
    pub fn begin(e: *Engine, sampling: ?sampler.Sampling) !void {
        e.cur.sampling = sampler.check(sampling);
        e.cur.in_head = 0;
        e.cur.cuts.clearRetainingCapacity(); // a request without starts cuts on the grid alone
        try held_shares.reset(e);
        if (e.drafter) |dr| try dr.restart(e.slot, 0);
    }

    /// The engine's prompt-pass family, in its own file: decode.prefill, its start and one chunk.
    pub const prefill = @import("cuda_engine_prefill.zig").prefill;
    pub const prefillStart = @import("cuda_engine_prefill.zig").prefillStart;
    pub const prefillChunk = @import("cuda_engine_prefill.zig").prefillChunk;

    pub const gate = @import("cuda_engine_gate.zig").gate;
    pub const shared = @import("cuda_engine_gate.zig").shared;

    pub const stateBytes = snapshots.bytes;
    pub const prepareSnapshots = snapshots.prepare;
    pub const keepState = snapshots.keep;
    pub const keepAs = snapshots.keepAs;
    pub const restoreState = snapshots.restore;
    pub const holds = snapshots.holds;
    pub const dropState = snapshots.drop;
    const freeSnap = snapshots.free;

    /// A verify window: `ids` (pending token, then drafts) at the committed position; `out[r]` drawn at pos + 1 + r.
    pub fn verify(e: *Engine, ids: []const u32, out: []u32, bits: u64) !void {
        if (ids.len == 0 or ids.len > fw.window_rows) return error.WindowTooWide;
        var one: [1]fw.Rank = undefined;
        var f = e.view(&e.bd, &one);
        const at = e.cur.st.pos;
        if (at == 0) snapshots.copyOut(e, e.slot, null);
        f.prof = e.profs[ids.len - 1];
        if (f.prof) |p| try p.begin(e.stream, verifyLabel(ids.len));
        try window_graph.window(e, &f, @ptrCast(ids));
        if (e.drafter) |dr| try dr.noteVerify(e.slot, 0, ids.len, at, true);
        e.cur.rows_at = e.bd.fnormed;
        try e.draw(e.bd.logits, ids.len, at + 1, bits, out);
        @import("cuda_prefill_trace.zig").poll(e.prefill_trace);
        if (f.prof) |p| p.end();
    }

    const verifyLabel = @import("cuda_engine_prof.zig").verifyLabel;

    pub const verifyShared = @import("cuda_engine_verify.zig").verifyShared;

    /// DFlash2's round (every rank, the same `reqs`): each stream's kept rows into its context, then the block pass.
    pub fn draftBlock(e: *Engine, reqs: []dflash.Req) !void {
        const dr = e.drafter orelse return error.NoDrafter;
        for (reqs) |*q| q.pos = @intCast((e.seqs.items[q.slot] orelse return error.UnknownSlot).st.pos);
        try dr.draft(e, reqs);
    }

    pub const holdPrompt = @import("cuda_prompt_hold.zig").save;
    pub const prefillMany = @import("cuda_prompts.zig").prefillMany;

    /// forward.commit of the last window's first `n` rows (the KDA replay when fewer than it ran).
    pub fn keep(e: *Engine, n: usize) !void {
        var one: [1]fw.Rank = undefined;
        const f = e.view(&e.bd, &one);
        try f.commit(n);
    }

    /// decode.draft: the MTP head absorbs the kept rows (committed first) with `follow`, then chains `depth` drafts.
    pub fn draft(e: *Engine, from_prompt: bool, follow: []const u32, depth: usize, out: []u32, chances: ?[]f64) !void {
        e.drawing_draft = true;
        defer e.drawing_draft = false;
        if (!e.mtpHead()) return error.NoDraftHead;
        if (depth > max_drafts) return error.TooDeep;
        const bm = if (e.bm) |*b| b else return error.NoDraftHead;
        var one: [1]fw.Rank = undefined;
        const f = e.view(bm, &one);
        const D = e.c.hidden;
        const hidden = if (from_prompt) @import("cuda_prompt_hold.zig").input(e) else e.cur.rows_at;
        try held_shares.setMtpLen(e, e.cur.st.mtp_len - e.cur.in_head);
        e.cur.in_head = 0;
        const next: []const i32 = @ptrCast(follow);
        var s0: usize = 0;
        while (s0 < next.len) : (s0 += fw.window_rows) {
            const part = next[s0..@min(next.len, s0 + fw.window_rows)];
            try f.mtpMode(part, &.{hidden + s0 * D * 2}, depth > 0);
            try held_shares.setMtpLen(e, e.cur.st.mtp_len + part.len);
        }
        var picks = @import("cuda_mtp_loop.zig").native(e, &f);
        try @import("cuda_mtp_loop.zig").run(&picks, depth, out, chances);
    }

    /// Batched shared-round MTP: one segmented absorb, then one head pass and one draw per chained level.
    pub const draftShared = @import("cuda_mtp_shared.zig").draftShared;

    /// `rows` logits rows of this rank's vocabulary -> the tokens at positions first, first + 1, ...
    pub fn draw(e: *Engine, logits: u64, rows: usize, first: u64, bits: u64, out: []u32) !void {
        const processed = try e.processor(rows, first);
        if (e.structured or processed != null) return e.drawWhole(logits, rows, first, bits, out);
        if (e.local.len > 0) return held_shares.draw(e, logits, rows, first, out);
        if (e.cur.sampling) |s| {
            try e.smp.draw(e.stream, e.exchange(), e.spans, &.{.{ .rank = e.share.rank, .logits = logits }}, rows, first, sampler.rule(s), out);
            return e.checkGathers(); // the draw read rows the forward's gathers made
        }
        try @import("cuda_engine_pick.zig").greedyRows(e, logits, rows, out);
    }

    pub fn processor(e: *const Engine, rows: usize, first: u64) !?sampler.Processor {
        if (e.drawing_draft) return null;
        return e.processor_rows.find(e.slot, first, rows);
    }

    pub fn prepareProcessors(e: *Engine, table: repetition.Table, words: usize) !void {
        for (table.rows[0..table.len]) |r| {
            if (r.slot >= e.seqs.items.len or e.seqs.items[r.slot] == null) return error.BadProcessorTable;
        }
        if (table.len != 0) try e.smp.prepareProcessor(table.len);
        try e.processor_rows.prepare(e.d, e.stream, table, words);
    }

    pub const promptHead = @import("cuda_structured.zig").promptHead;
    pub const drawWhole = @import("cuda_structured.zig").drawWhole;
    pub const redrawFirst = @import("cuda_structured.zig").redrawFirst;
    /// decode.sample_rows' greedy pick: per-rank top-1 (tf_glm_top1), all-gathered, largest value then lowest id.
    const greedy = @import("cuda_engine_pick.zig").greedy;
    pub const greedyChance = @import("cuda_engine_pick.zig").greedyChance;

    /// A failed RoCE gather (its rows hold nothing) or TF_GLM_KV_HOST gather past its slots, after a synchronize.
    pub fn checkGathers(e: *const Engine) !void {
        if (e.group) |g| try g.check();
        try @import("cuda_kv_host.zig").checkActive(); // a TF_GLM_KV_HOST gather past its slots
    }

    pub fn copy(e: *const Engine, dst: u64, src: u64, bytes: usize) !void {
        try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, e.stream.handle), "cuMemcpyDtoDAsync");
    }
};

test {
    _ = @import("cuda_checkpoint_identity.zig");
}

test "resident slots: teardown after snaps deinit frees slots without touching freed snaps" {
    const t = std.testing;
    const Hooks = struct {
        var syncs: usize = 0;
        fn syncStream(_: cuda.abi.Stream) callconv(.c) c_int {
            syncs += 1;
            return 0;
        }
    };
    Hooks.syncs = 0;
    var d: cuda.Driver = undefined;
    d.api.cuStreamSynchronize = Hooks.syncStream;
    var e: Engine = undefined;
    e.gpa = t.allocator;
    e.d = &d;
    e.stream = .{ .d = &d, .handle = null };
    e.snaps = .empty;
    e.snap_pages = null;
    e.snap_store = null;
    e.seqs = .empty;
    defer e.seqs.deinit(t.allocator);
    try e.snaps.ensureTotalCapacity(t.allocator, 4);
    for (0..2) |_| {
        var st: fw.State = undefined;
        st.arena.buf = .{ .d = &d, .ptr = 0, .len = 0 };
        st.gpa = t.allocator;
        st.cur = &.{};
        st.caches = &.{};
        st.rings = &.{};
        st.loop = null;
        const q = try t.allocator.create(Seq);
        q.* = .{ .st = st };
        try e.seqs.append(t.allocator, q);
    }
    e.closeSnaps();
    try t.expectEqual(@as(usize, 0), e.snaps.count());
    try t.expectEqual(@as(?snapshots.pages.Pool, null), e.snap_pages);
    try t.expectEqual(@as(?*@import("engine_api").prompt_cache.Store, null), e.snap_store);
    e.freeSeq(0);
    try t.expect(e.seqs.items[0] == null);
    try t.expectEqual(@as(usize, 0), Hooks.syncs);
    e.free(1);
    try t.expect(e.seqs.items[1] == null);
    try t.expectEqual(@as(usize, 1), Hooks.syncs);
}
