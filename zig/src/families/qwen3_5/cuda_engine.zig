//! Qwen3.5's hybrids on CUDA: qlinear projections, qwen35.cu glue, one captured forward over every stream's window.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Round = @import("cuda_round.zig");
const geometry = @import("cuda_geometry.zig");
const weights = @import("cuda_weights.zig");
const caches = @import("cuda_cache.zig");
const routed = @import("cuda_routed.zig");
const scratch_memory = @import("cuda_scratch.zig");
const hooks = @import("cuda_learn_hooks.zig");
const pocket = @import("cuda_pocket.zig");
const profile = @import("cuda_startup_profile.zig");
const modelopt = @import("cuda_modelopt.zig");
const x3w = @import("cuda_exl3_weights.zig");
const tfq3w = @import("cuda_tfq3_weights.zig");
const tfq5w = @import("cuda_tfq5_weights.zig");
const hosted = @import("cuda_host_embed.zig");
const MtpPromptModule = @import("cuda_mtp_prompt.zig");
pub const PromptTapMode = MtpPromptModule.Mode;
pub const recurrent = @import("cuda_recurrent.zig");
pub const stage_fwd = @import("cuda_stage_forward.zig");
pub const Geometry = geometry.Geometry;
pub const Cache = caches.Cache;
const Seg = caches.Seg;
const DeviceBuffer = cuda.DeviceBuffer;
const head_dim = geometry.head_dim;
const S = @import("cuda_solo.zig"); // TF_QWEN35_CHUNK_SOLO: the prompt pass's rows
pub const max_rows = Round.max_rows; // rows of one forward at most
pub const grid_rows = Round.grid_rows; // the cold pass's chunk: cuts, kept states and resumes sit on it
pub const max_segs = Round.max_segs; // streams' windows in one forward at most
pub const most_verify = Round.most_verify; // rows of a verify forward at most
pub const argmaxSlices = scratch_memory.argmaxSlices;
pub const most_window = Round.most_window; // maximum rows a stream's log holds
pub const aligned = scratch_memory.aligned; // device allocations are 256-byte aligned
/// qwen35.cuh's Geo.
pub const Geo = extern struct { hid: c_int, nk: c_int, nv: c_int, qh: c_int, kvh: c_int, nl: c_int };
const layers = @import("cuda_layers.zig");
pub const Proj = layers.Proj;
pub const Delta = layers.Delta;
pub const Attention = layers.Attention;
pub const Layer = layers.Layer;
pub const Mlp = layers.Mlp;
const Fns = layers.Fns;
pub const Keeps = layers.Keeps;
const Kv8 = layers.Kv8;
/// A window: for a tree `parents` names each row's parent (-1: first row); `undo` keeps a one-row rollback copy.
pub const Part = struct { cache: *Cache, rows: usize, parents: ?[]const i32 = null, images: ?*const Images = null, undo: bool = true };
/// An image prompt's rows for its prompt chunks: the staged tables' rows.
pub const Images = Round.Images;
/// What a forward keeps: a prompt chunk its last row's logits or (`rows`) every final-norm row; a window its draws.
pub const Keep = union(enum) {
    last,
    draws: []const Draw,
    logits,
    hidden,
    rows,
    none, // a prompt chunk nothing reads: its last layer stops at the state writes
    /// Whether the forward is a verify window (recorded, one-row bits); `last`, `rows` and `none` are prompt chunks.
    pub fn verifies(k: Keep) bool {
        return k != .last and k != .rows and k != .none;
    }
};
/// A kept row's draw on the device: sample.cu's keyed rule at `position`, or greedy without one.
pub const Draw = struct { rule: ?cuda.sample.Rule, position: u64 };
pub const Engine = struct {
    rec_scratch: recurrent.Pool,
    startup: profile.Times = .{},
    gpa: std.mem.Allocator,
    dir: []const u8,
    pockets: pocket.Pockets,
    learning: ?*const hooks.Keep = null,
    rollback_capable: bool = true,
    mlp: ?hooks.MlpAdd = null,
    taught: u64 = 0,
    d: *const cuda.Driver,
    g: Geometry,
    geo: Geo,
    stream: cuda.Stream,
    mods: [19]cuda.Module,
    /// The verify's GPU tree round, made only under TF_QWEN35_GPU_ACCEPT=1; null accepts on the host.
    round: ?@import("cuda_tree_round.zig").Round = null,
    n_mods: usize = 19,
    volta: bool = false,
    kv8: bool, // attention caches as e4m3 rows with a scale each
    attention_all_rows: bool = false, // exact opt-in all-length BF16 rows for multi-row decode windows
    rope_table: u64 = 0, // YaRN's attention factor and 32 frequencies on the device (cuda_rope.zig); 0: plain rope
    rope_buf: ?cuda.DeviceBuffer = null, // the table's buffer (cuda_rope_table.zig)
    fp8: Kv8,
    prompt_attn: @import("cuda_prompt.zig").Fns, // a prompt chunk's attention tiles and delta-rule chain
    int8: @import("cuda_prompt_int8.zig").State = .{}, // prompt projections with int8 activations, when on
    draws: cuda.sample.Draws,
    affine: cuda.qlinear.Affine4Kernels,
    wide: cuda.qlinear.AffineNKernels, // the tiles of every width but 4, and their packs
    experts: cuda.experts.Affine4Experts,
    experts3: cuda.experts3.Affine3Experts,
    mo: ?modelopt.Kernels = null, // a ModelOpt checkpoint's lane, prompt GEMM, packers and bf16 rows
    plan: cuda.grouped.Router,
    moe: cuda.moe.Fns,
    fns: Fns,
    keeps: Keeps,
    arena: DeviceBuffer, // persistent model weights; forward scratch is separate
    arena_at: usize = 0,
    scratch_buf: ?DeviceBuffer = null, // separate forward scratch allocation
    scratch_capacity: usize = 0,
    scratch_rows: usize = grid_rows, // prompt forward ceiling
    verify_rows: usize, // verify forward ceiling
    window_rows: usize,
    // weights
    embed_w: u64,
    embed_s: u64,
    embed_plan: ?@import("cuda_bytehinge.zig").Plan = null, // host directory until the embedding has loaded
    embed_b: u64,
    embed_bits: u8, // 4, 8, or 16 (bf16 rows: EXL3/ModelOpt/TFQ3)
    host_embed: ?cuda.HostBuffer = null, // BF16 rows in mapped host memory when selected or explicitly requested
    kit: ?*x3w.Kit = null, // EXL3 checkpoint kernels (g.exl3)
    exlr8: ?*@import("cuda_exlr8.zig").Kit = null,
    tfq3: ?*tfq3w.Kit = null, // TFQ3 checkpoint kernels and shards (g.tfq3)
    tfq5: ?*tfq5w.Kit = null, // TFQ5 checkpoint kernels and shards (g.tfq5)
    head: Proj,
    final_norm: u64,
    mhc: @import("cuda_mhc.zig").Runtime,
    layers: []Layer,
    steps: []@import("loop_schedule.zig").Step,
    // scratch, scratch_capacity rows each
    h: u64,
    x: u64,
    r: u64,
    xs: u64,
    qkv: u64,
    z: u64,
    a: u64,
    b: u64,
    q: u64,
    k: u64,
    v: u64,
    g_: u64,
    beta: u64,
    y: u64,
    mix: u64,
    qraw: u64,
    kraw: u64,
    vraw: u64,
    qn: u64,
    kn: u64,
    gate: u64,
    up: u64,
    act: u64,
    pm: u64,
    pl: u64,
    po: u64,
    logits: u64,
    mt2: @import("cuda_mt2.zig").Mt2,
    routed: routed.Scratch = .{}, // qwen3_5_moe's routed rows
    amax: u64, // the argmax slices' bests: most_verify rows of argmaxSlices(vocab) (f32, i32)
    picks: u64, // drawRows' slice scratch: most_verify rows of cuda.sample.Draws.row_scratch
    // per-forward tables (ids, segments, rows' segment, parent and ancestors, the draws' rules) staged in pinned memory
    tables: DeviceBuffer,
    staged: cuda.HostBuffer,
    host_logits: cuda.HostBuffer,
    tokens: [most_verify]u32 = undefined, // kept rows' device draws
    penalties: @import("cuda_penalties.zig").Rows = .{}, // presence/frequency penalties
    graphs: std.AutoHashMapUnmanaged(u64, cuda.graph.Exec) = .empty, // captured forwards by Shape.key
    lever7: @import("cuda_lever7.zig").Options = .{},
    active_staged: ?cuda.copy_source.Buffer = null,
    land_graphs: @import("cuda_land.zig").Graphs = .empty,
    taps: [8]u32 = undefined, // drafter's tapped layers (setTaps)
    n_taps: usize = 0,
    mtp_prompt: MtpPromptModule.State = .{},
    features: u64 = 0, // image prompt feature rows (0: none)
    hop: ?stage_fwd.Hop = null, // pipeline stage ring and host boundary
    boundary: ?cuda.HostBuffer = null,
    held: ?*stage_fwd.Held = null, // rank 0 with rounds in flight: head reads later
    pub const ids_at = Round.ids_at;
    pub const segs_at = Round.segs_at;
    pub const rowseg_at = Round.rowseg_at;
    pub const rowpar_at = Round.rowpar_at;
    pub const rowanc_at = Round.rowanc_at;
    const rules_at = Round.rules_at;
    const meta_at = Round.meta_at;
    const tokens_at = Round.tokens_at;
    pub const params_at = Round.params_at;
    pub const src_at = Round.src_at;
    pub const mpos_at = Round.mpos_at;
    const tables_len = Round.bytes;
    pub fn init(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kv8: bool, fit: ?hosted.Fit, prompt_rows_limit: usize, loops: ?u32) !*Engine {
        return initStage(gpa, io, ctx, dir, kv8, fit, prompt_rows_limit, null, loops);
    }
    /// `init` with --variant: the manifest an EXLR8 folder serves (null: the release default).
    pub fn initVariant(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kv8: bool, fit: ?hosted.Fit, prompt_rows_limit: usize, loops: ?u32, variant: ?[]const u8) !*Engine {
        return initFull(gpa, io, ctx, dir, kv8, fit, prompt_rows_limit, null, loops, variant);
    }
    /// One engine, or with `span` a pipeline stage holding only its layers' weights and state (RFC #2005).
    pub fn initStage(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kv8: bool, fit: ?hosted.Fit, prompt_rows_limit: usize, span: ?stage_fwd.Span, loops: ?u32) !*Engine {
        return initFull(gpa, io, ctx, dir, kv8, fit, prompt_rows_limit, span, loops, null);
    }
    fn initFull(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kv8: bool, fit: ?hosted.Fit, prompt_rows_limit: usize, span: ?stage_fwd.Span, loops: ?u32, variant: ?[]const u8) !*Engine {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const started = profile.now(io);
        var g = try stage_fwd.geometry(try Geometry.read(gpa, io, dir), span);
        if (loops) |n| g = try g.withLoops(n);
        var ex_why: @import("qwen_exlr8").plan.Problem = .{};
        const ex = @import("cuda_exlr8.zig").Reader.open(gpa, io, dir, variant, &ex_why) catch |err| {
            std.log.err("{s}", .{ex_why.text()});
            return err;
        };
        var ex_owned = false;
        defer if (!ex_owned) if (ex) |r| r.deinit(io);
        if (ex == null and variant != null) {
            std.log.err("--variant picks a Kindling AI EXLR8 manifest, and this checkpoint has none: serve without it", .{});
            return error.QwenExlr8Variant;
        }
        if (ex) |r| {
            const release = r.plan.dims;
            if (span != null or loops != null or g.moe() or g.hidden != release.hidden or g.intermediate != release.intermediate or g.layers != release.layers) return error.QwenExlr8Geometry;
            if (fit) |f| if (f.explicit or f.prompt_int8) {
                std.log.err("EXLR8 {s}: --embedding-residency and --prompt-precision int8 have no EXLR8 plan", .{r.plan.profile});
                return error.QwenExlr8EmbeddingOrInt8Option;
            };
            g.exlr8 = true;
            g.exlr8_variant = variant;
        }
        const d = ctx.d;
        const e = try @import("cuda_prompt_int8.zig").Allocation(Engine).create(gpa);
        errdefer gpa.destroy(e);
        errdefer e.int8.deinit();
        e.gpa = gpa;
        e.dir = try gpa.dupe(u8, dir);
        errdefer gpa.free(e.dir);
        e.pockets = try pocket.Pockets.init(gpa, d, g.hidden, g.layers);
        errdefer e.pockets.deinit();
        e.learning = null;
        e.rollback_capable = true;
        e.mlp = null;
        e.taught = 0;
        e.kit = null;
        e.exlr8 = null;
        errdefer if (e.exlr8) |k| k.deinit(gpa);
        e.tfq3 = null;
        e.tfq5 = null;
        e.d = d;
        e.g = g;
        e.mhc = .{};
        e.geo = .{ .hid = @intCast(g.hidden), .nk = @intCast(g.k_heads), .nv = @intCast(g.v_heads), .qh = @intCast(g.q_heads), .kvh = @intCast(g.kv_heads), .nl = @intCast(g.deltas()) };
        e.verify_rows = most_verify;
        e.kv8 = kv8;
        e.attention_all_rows = try @import("cuda_attention.zig").allRows();
        e.round = null; // the engine starts undefined; only the opt-in below makes a round
        e.rope_table = 0; // plain rope until cuda_rope.zig uploads a YaRN table (the engine starts undefined)
        e.rope_buf = null;
        e.window_rows = most_window;
        e.arena_at = 0;
        e.scratch_buf = null;
        e.scratch_capacity = 0;
        // Reserve the configured ceiling before running the 32-row warm-up forwards.
        e.scratch_rows = S.scratchRows(try S.rows(span != null), prompt_rows_limit); // refused before device memory
        errdefer if (e.scratch_buf) |*b| b.free();
        e.graphs = .empty;
        e.land_graphs = .empty;
        e.active_staged = null;
        e.lever7 = try @import("cuda_lever7.zig").Options.load();
        try @import("cuda_rope_table.zig").set(e, g.rope); // a YaRN config's table, before any weight or forward
        errdefer @import("cuda_rope_table.zig").free(e);
        e.penalties = .{};
        e.rec_scratch = recurrent.Pool.init(gpa, @intFromPtr(e));
        e.n_taps = 0;
        e.mtp_prompt = .{};
        e.features = 0;
        e.hop = null;
        e.boundary = null;
        e.held = null;
        e.stream = try cuda.Stream.init(d, true);
        errdefer e.stream.deinit();
        if (span != null) e.boundary = try cuda.HostBuffer.alloc(d, stage_fwd.bytes(g.hidden, grid_rows));
        errdefer if (e.boundary) |*b| b.free();
        var ck = if (ex != null) core.Checkpoint{ .gpa = gpa, .io = io } else try core.Checkpoint.openModel(gpa, io, dir);
        defer core.checkpoint.cache.close(&ck);
        e.arena = if (ex) |r| blk: {
            e.host_embed = null;
            e.embed_plan = null;
            break :blk try DeviceBuffer.alloc(d, try r.arenaBound());
        } else try hosted.arena(e, io, ctx, &ck, fit);
        errdefer hosted.release(e);
        try e.arena.fill8(0, null); // touched once now: the driver commits memory on first touch, slowly
        const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
        const major = try ctx.attribute(.compute_capability_major);
        const minor = try ctx.attribute(.compute_capability_minor);
        e.volta = false;
        e.n_mods = 0;
        if (major == 7 and minor == 0) {
            try @import("cuda_sm70_init.zig").load(e, d);
        } else {
            const kk = cuda.kernels;
            const images = [_][]const u8{ kk.qmm_group, kk.qmm_prefill, kk.lane_gemv, kk.affine4_pack, kk.qwen35, kk.sample, kk.qwen35_keep, kk.affine8, kk.affine_prefill, kk.qwen35_kv8, kk.experts, kk.experts_prefill, kk.experts_pack, kk.moe, kk.experts3, kk.experts3_prefill, kk.prefill_attention, kk.gdn_prefill, kk.w4a8_prefill };
            errdefer for (e.mods[0..e.n_mods]) |*m| m.unload();
            for (images, 0..) |img, i| {
                e.mods[i] = try cuda.Module.load(d, img);
                e.n_mods += 1;
            }
            const mt2 = @import("cuda_mt2.zig");
            e.mt2 = try mt2.Mt2.resolve(e.mods[9], @intCast(10 * major + minor), sms, mt2.qualifies(g));
            const gb10 = major == 12 and minor == 1;
            e.affine = try cuda.qlinear.Affine4Kernels.resolve(d, e.mods[0], e.mods[1], e.mods[2], e.mods[3], sms, gb10);
            errdefer e.affine.deinit();
            e.affine.half_prompt = !gb10; // the 27B's prompt tile (Tile<64, 128, 128, 2, 2, 2>), quicker on an RTX 5090
            if (try @import("sys").environment.read(bool, "TF_CUDA_QWEN_PROMPT_STAGES2", false))
                try e.affine.enablePromptStages2(e.mods[1]);
            // sm_120 too: a 32-row window of the 27B verifies in 17.8 ms on one weight pass, 22.3 ms on two 16-row ones
            if (major == 12 and minor == 0) e.affine.wide_verify = true;
            e.wide = try cuda.qlinear.AffineNKernels.resolve(d, e.mods[7], e.mods[8], e.mods[3], sms, gb10);
            errdefer e.wide.deinit();
            e.draws = try cuda.sample.Draws.resolve(e.mods[5]);
            e.experts = try cuda.experts.Affine4Experts.resolve(e.mods[10], e.mods[11], e.mods[12], sms);
            e.experts3 = try cuda.experts3.Affine3Experts.resolve(e.mods[14], e.mods[15], sms);
            e.plan = try cuda.grouped.Router.resolve(e.mods[10]);
            e.moe = try cuda.moe.Fns.resolve(e.mods[13]);
            inline for (@typeInfo(Fns).@"struct".field_names) |name| @field(e.fns, name) = try e.mods[4].function("tf_q35_" ++ name);
            // bf16 tiles' two buffers
            for ([_]cuda.Function{ e.fns.attn_partial, e.fns.attn_rows, e.fns.attn_rows_join, e.fns.attn_partial_whole, e.fns.attn_rows_whole }) |f| try f.allowDynamicShared(@import("cuda_forward.zig").attn_tiles);
            inline for (@typeInfo(Keeps).@"struct".field_names) |name| @field(e.keeps, name) = try e.mods[6].function("tf_q35k_" ++ name);
            e.prompt_attn = try @import("cuda_prompt.zig").resolve(e.mods[16], e.mods[17], sms);
            try e.int8.resolve(e.mods[18], sms);
            e.fp8 = .{ .rope = try e.mods[9].function("tf_q35_rope8"), .attn_partial = try e.mods[9].function("tf_q35_attn_partial8"), .attn_rows = try e.mods[9].function("tf_q35_attn_rows8"), .attn_rows_join = try e.mods[9].function("tf_q35_attn_rows8_join"), .attn_partial8_whole = try e.mods[9].function("tf_q35_attn_partial8_whole"), .attn_rows8_whole = try e.mods[9].function("tf_q35_attn_rows8_whole"), .compact = try e.mods[9].function("tf_q35k_compact8") };
        }
        errdefer for (e.mods[0..e.n_mods]) |*m| m.unload();
        errdefer e.affine.deinit();
        errdefer if (!e.volta) e.wide.deinit();
        if (try @import("cuda_gpu_accept.zig").enabled()) e.round = try @import("cuda_tree_round.zig").Round.init(d);
        errdefer if (e.round) |*r| r.deinit(); // a later failure frees the round's buffers and its module
        if (g.loop) |c| if (c.mhc) |m| {
            e.mhc = try @import("cuda_mhc.zig").Runtime.load(d, m);
        };
        errdefer e.mhc.deinit();
        try @import("cuda_pdl.zig").bind(ctx);
        e.mo = if (g.kinds.modelopt) try modelopt.Kernels.load(d, @intCast(10 * major + minor), sms, g.moe()) else null;
        errdefer if (e.mo) |*m| m.unload();
        const schedule = g.schedule();
        e.steps = try gpa.dupe(@import("loop_schedule.zig").Step, schedule.slice());
        errdefer gpa.free(e.steps);
        e.layers = try gpa.alloc(Layer, g.layers);
        errdefer gpa.free(e.layers);
        if (ex) |r| {
            e.exlr8 = try @import("cuda_exlr8.zig").Kit.init(gpa, io, d, r);
            ex_owned = true;
            try @import("cuda_exlr8_weights.zig").load(e, r);
        } else if (g.exl3 or g.tfq3 or g.tfq5) {
            try tfq5w.loadQuantized(e, gpa, io, d, dir, g, &ck, @intCast(10 * major + minor), S.passRows(e));
        } else {
            // each projection as stored, packed from here; freed before the server counts what streams can use
            var stage = try DeviceBuffer.alloc(d, weights.stageBytes(g));
            defer stage.free();
            try weights.load(e, &ck, &stage);
        }
        if (e.mo) |*m| try m.reserveParts(e);
        try @import("cuda_engine_tail.zig").finish(e, io, started);
        return e;
    }
    pub fn finishWarm(e: *Engine, io: std.Io, started: i96) !void {
        const warm_start = profile.now(io);
        e.startup = .{ .load = warm_start - started };
        errdefer recurrent.shutdown(e);
        e.startup.add(try profile.withCache(e.gpa, io, e, Cache));
    }
    /// Reserve prompt INT8 workspace before serving; prompt forwards are not graph-captured.
    pub fn warmPromptInt8(e: *Engine) !void {
        try e.int8.ensureRows(e, e.scratch_rows);
    }
    /// Every path a request takes, run once now: WDDM stalls a process's first forwards for seconds (a 20 s launch).
    pub fn warmCache(e: *Engine, warm_cache: *Cache) !void {
        // Commit the configured prompt and verify ceiling before admission; warmup then reuses it.
        try e.ensureScratch(@max(e.scratch_rows, e.verify_rows));
        if (e.int8.on) try e.int8.ensureRows(e, e.scratch_rows);
        const ids: [32]u32 = @splat(0);
        const greedy: Draw = .{ .rule = null, .position = 33 };
        try e.forward(&.{.{ .cache = warm_cache, .rows = ids.len }}, &ids, .last); // a prompt chunk: the prompt GEMMs
        try e.forward(&.{.{ .cache = warm_cache, .rows = 1 }}, ids[0..1], .{ .draws = &.{greedy} });
        try e.forward(&.{.{ .cache = warm_cache, .rows = 1 }}, ids[0..1], .{ .draws = &.{.{ .rule = .{ .seed = 1, .inv_t = 1.0 / 0.7, .top_p = 0.95, .near = 20.0, .min_log = -std.math.inf(f32), .top_k = 20 }, .position = 34 }} });
        // a tree window and a branch of it kept: the keep kernels, and the forward's branch path
        try e.forward(&.{.{ .cache = warm_cache, .rows = 3, .parents = &.{ -1, 0, 0 } }}, ids[0..3], .{ .draws = &.{ greedy, greedy, greedy } });
        try warm_cache.keep(e, &.{ 0, 2 });
        try e.stream.synchronize();
        recurrent.completed(e);
    }
    pub fn deinit(e: *Engine) void {
        recurrent.shutdown(e);
        @import("cuda_rope_table.zig").free(e);
        if (e.exlr8) |k| k.deinit(e.gpa);
        if (e.kit) |k| k.deinit(e.gpa);
        if (e.g.tfq3) if (e.tfq3) |t| t.deinit(e.gpa);
        if (e.g.tfq5) if (e.tfq5) |t| t.deinit(e.gpa);
        e.pockets.deinit();
        var it = e.graphs.valueIterator();
        while (it.next()) |x| x.deinit();
        e.graphs.deinit(e.gpa);
        if (e.active_staged) |*b| b.free();
        @import("cuda_land.zig").deinit(e);
        if (e.scratch_buf) |*b| b.free();
        e.scratch_buf = null;
        e.scratch_capacity = 0;
        e.penalties.deinit(e.gpa);
        e.host_logits.free();
        e.staged.free();
        e.tables.free();
        hosted.release(e);
        if (e.boundary) |*b| b.free();
        e.gpa.free(e.layers);
        e.gpa.free(e.steps);
        e.gpa.free(e.dir);
        e.affine.deinit();
        if (!e.volta) e.wide.deinit();
        e.int8.deinit();
        if (e.mo) |*m| m.unload();
        e.mhc.deinit();
        if (e.round) |*r| r.deinit();
        for (e.mods[0..e.n_mods]) |*m| m.unload();
        e.stream.deinit();
        e.gpa.destroy(e);
    }
    /// A stream's device bytes at a `cap`-token window: recurrences, convolution tails, keys and values, taps, log.
    pub fn streamBytes(e: *const Engine, cap: usize) usize {
        return e.streamBytesWithTaps(cap, e.n_taps);
    }
    /// The same allocation plan for a tap count known before `setTaps` mutates the engine.
    pub fn streamBytesWithTaps(e: *const Engine, cap: usize, taps: usize) usize {
        return e.g.stateBytes() + caches.scratchBytes(e) + e.g.kvBytes(cap, e.kv8) + e.tapRows() * taps * e.g.hidden * 2 + caches.pendBytes(e.g);
    }
    /// A stream's tap ring: tapRows() rows of the tapped layers' residuals.
    pub fn tapBytes(e: *const Engine) usize {
        return e.tapRows() * e.n_taps * e.g.hidden * 2;
    }
    pub const tapRows = S.tapRows;
    /// The layers a drafter taps, told before the streams' caches exist; each forward then fills their rings.
    pub fn setTaps(e: *Engine, taps: []const u32) !void {
        if (e.g.whole != 0 and taps.len > 0) return error.StageTaps; // v1 stages serve no drafter
        if (taps.len > e.taps.len) return error.TooManyTaps;
        for (taps) |t| {
            if (t >= e.g.layers) return error.BadTap;
            if (e.g.loop != null) try @import("loop_schedule.zig").validateTap(e.steps, t);
        }
        @memcpy(e.taps[0..taps.len], taps);
        e.n_taps = taps.len;
    }
    /// The engine's launch wrappers, in their own file beside the projections.
    pub const alloc = @import("cuda_engine_launch.zig").alloc;
    pub const scratch = @import("cuda_engine_launch.zig").scratch;
    pub const ensureScratch = @import("cuda_engine_launch.zig").ensureScratch;
    pub const run = @import("cuda_engine_launch.zig").run;
    pub const runPdl = @import("cuda_engine_launch.zig").runPdl;
    pub const promptAttention = @import("cuda_engine_launch.zig").promptAttention;
    /// The projections: the row tiles, the prompt GEMM and the grouped form, in their own file.
    pub const proj = @import("cuda_projection.zig").proj;
    pub const projSums = @import("cuda_projection.zig").projSums;
    pub const projAgain = @import("cuda_projection.zig").projAgain;
    pub const projMany = @import("cuda_projection.zig").projMany;
    pub const projManyPrompt = @import("cuda_projection.zig").projManyPrompt;
    pub const projManySums = @import("cuda_projection.zig").projManySums;
    pub const projectMany = @import("cuda_projection.zig").projectMany;
    pub const project = @import("cuda_projection.zig").project;

    pub const embed = @import("cuda_engine_launch.zig").embed;
    const argmax = @import("cuda_engine_launch.zig").argmax;
    pub const norm = @import("cuda_engine_launch.zig").norm;
    /// Refuse the whole frame before settling any prior window or launching work.
    pub fn admit(e: *const Engine, parts: []const Part, ids: []const u32, keep: Keep) !void {
        const g = e.g;
        if (!geometry.supported(g, ids.len, !keep.verifies(), most_verify)) return error.UnsupportedQwenGeometry;
        var total: usize = 0;
        if (parts.len == 0 or parts.len > max_segs) return error.InvalidQwenSegments;
        for (parts, 0..) |p, index| {
            for (parts[0..index]) |prior| if (prior.cache == p.cache) return error.InvalidQwenSegments;
            if (p.rows == 0 or p.cache.len > p.cache.cap or p.rows > p.cache.cap - p.cache.len) return error.QwenContextFull;
            if (p.rows > max_rows - total) return error.InvalidQwenSegments;
            total += p.rows;
        }
        if (parts.len == 0 or parts.len > max_segs or total != ids.len or total > max_rows) return error.InvalidQwenSegments;
        if (e.learning != null and total != 1) return error.BadLearningRows;
        if (keep == .hidden and e.learning == null) return error.BadLearningRows;
        const record = keep.verifies();
        if (record and total > e.verify_rows) return error.InvalidQwenSegments;
        if (!record and parts.len != 1) return error.InvalidQwenSegments;
        if (keep == .draws and keep.draws.len != total) return error.InvalidQwenSegments;
        for (ids) |id| if (id >= g.vocab) return error.InvalidQwenToken;
        for (parts) |p| if (p.parents != null and !record) return error.InvalidQwenParents;
        for (parts) |p| if (p.images != null and record) return error.InvalidQwenImages;
    }
    /// A window's staged segment: one-row windows that skip their rollback copy read no `before`.
    pub fn stagedSeg(c: *Cache, e: *const Engine, len: usize, row0: usize, rows: usize, undo: bool) Seg {
        var sg = c.fold(c.seg(e, len, row0, rows));
        if (rows == 1 and !undo) sg.before = 0;
        return sg;
    }
    /// One forward over `parts`' windows, with every input admitted before an unkept verify is settled.
    pub fn forward(e: *Engine, parts: []const Part, ids: []const u32, keep: Keep) !void {
        const total = ids.len;
        try e.admit(parts, ids, keep);
        try scratch_memory.requireCapacity(e.scratch_capacity, total);
        if (!keep.verifies() and e.int8.on and total > e.int8.capacity) return error.PromptInt8CapacityExceeded;
        e.mtp_prompt.epoch +%= 1;
        const g = e.g;
        const record = keep.verifies();
        // the tables
        const st = e.staged.bytes;
        @memcpy(std.mem.bytesAsSlice(u32, st[ids_at..][0 .. total * 4]), ids);
        @memset(st[ids_at + total * 4 .. ids_at + max_rows * 4], 0); // a bucket's padding rows read token 0
        const segs = std.mem.bytesAsSlice(Seg, st[segs_at..][0 .. parts.len * @sizeOf(Seg)]);
        const slot_peak = try Round.build(st, parts, record);
        for (parts) |p| {
            try p.cache.settle(e);
            // pending kept rows ride in a recorded slot scan; any other pass reads the state as written
            if (!(record and keep != .hidden)) try p.cache.flush(e);
            try recurrent.prepare(e, p.cache, p.rows, record, recurrent.effectiveUndo(e, p));
        }
        var row0: usize = 0;
        for (parts, 0..) |p, i| {
            segs[i] = stagedSeg(p.cache, e, p.cache.len, row0, p.rows, recurrent.effectiveUndo(e, p));
            row0 += p.rows;
        }
        if (keep == .draws) {
            const rules = std.mem.bytesAsSlice(cuda.sample.Rule, st[rules_at..][0 .. total * @sizeOf(cuda.sample.Rule)]);
            const meta = std.mem.bytesAsSlice(c_int, st[meta_at..][0 .. total * 4]);
            for (keep.draws, rules, meta) |p, *r, *m| {
                if (p.rule) |x| r.* = x;
                m.* = @intCast(p.position -% 1); // sample.cu keys row r at meta + r + 1
            }
        }
        // words 0 and 1 are reserved (each row's attention chunks follow its own keys: qwen35.cu's chunk_keys)
        const params = std.mem.bytesAsSlice(c_int, st[params_at..][0..32]);
        params[0..2].* = .{ 0, 0 };
        params[2] = @intCast(total);
        params[3] = @intCast(parts.len);
        params[4] = @intFromBool(record);
        defer e.taught = 0;
        try @import("cuda_forward_extra.zig").stageScales(e, parts, total);
        // an image prompt's chunk (one part, its rows at prompt positions len..): feature rows and t, h, w positions
        const images: ?*const Images = if (record) null else parts[0].images;
        if (images) |im| {
            const p0 = parts[0].cache.len;
            if (p0 + total > im.src.len or im.pos.len != 3 * im.src.len) return error.InvalidQwenImages;
            @memcpy(std.mem.bytesAsSlice(i32, st[src_at..][0 .. total * 4]), im.src[p0..][0..total]);
            Round.stageImageTables(st, im, p0, total);
        }
        try @import("cuda_tables_upload.zig").upload(e, st, total, parts.len, record, if (keep == .draws) total else 0, images != null);
        const taps_active = e.n_taps > 0 and (record or e.mtp_prompt.mode != .none);
        var shape = Shape.init(total, parts.len, record, taps_active, @intCast(Round.variant(slot_peak)));
        if (!record and taps_active) shape.tap_from = e.mtp_prompt.tapFrom(parts[0].cache.len, total);
        if (record) for (parts) |p| {
            try recurrent.mark(p.cache, false);
            if (p.rows == 1 and recurrent.effectiveUndo(e, p)) try recurrent.mark(p.cache, true);
        };
        shape.hidden = keep == .hidden;
        shape.rows = keep == .rows;
        shape.unread = keep == .none;
        shape.paged = @import("cuda_attention.zig").hasPages(segs);
        shape.join = shape.paged and caches.anyShares(parts);
        @import("cuda_shapes.zig").useTiles(&shape, e.mt2, e.kv8, !record, total, parts.len, parts[0].cache.len);
        if (e.learning != null or e.pockets.any()) {
            shape.total = @intCast(total);
            shape.nseg = @intCast(parts.len); // the exact path: uncaptured at the live counts
        }
        e.features = if (images) |im| im.features else 0;
        defer e.features = 0;
        if (g.whole == 0) try e.launchShape(shape) else try stage_fwd.run(e, shape, total);
        for (parts) |p| p.cache.advanced(p.rows, record, recurrent.effectiveUndo(e, p));
        if (!g.heads) return recurrent.completed(e); // a stage without the head: no logits to keep
        if (e.held) |h| return h.hold(st, shape, total); // rank 0 with rounds in flight: its head runs at `land`
        try e.land(parts, keep, total);
    }
    /// A forward's kept rows after its launches: the draws, logits or rows `keep` asks for, read back.
    pub fn land(e: *Engine, parts: []const Part, keep: Keep, total: usize) !void {
        const g = e.g;
        const heads: usize = if (keep.verifies()) total else 1;
        if (keep == .draws or keep == .logits) try e.penalties.apply(e.d, &e.draws, e.stream, e.logits, g.vocab) else e.penalties.clear();
        switch (keep) {
            .hidden => try e.stream.synchronize(), // mapped layer inputs are ready before the learner reads them
            .draws => |pk| {
                const toks = e.tables.ptr + tokens_at;
                try @import("cuda_land.zig").run(e, pk, total);
                try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(e.host_logits.bytes.ptr, toks, total * 4, e.stream.handle), "cuMemcpyDtoHAsync");
                try e.stream.synchronize();
                @memcpy(e.tokens[0..total], e.host_logits.slice(u32)[0..total]);
            },
            .rows => {}, // the rows stay in `x` for the readout that runs next on the stream
            .none => {}, // nothing to copy back
            .logits, .last => {
                const out = e.host_logits.bytes[0 .. heads * g.vocab * 2];
                try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(out.ptr, e.logits, out.len, e.stream.handle), "cuMemcpyDtoHAsync");
                try e.stream.synchronize();
                if (keep == .last) @memcpy(parts[0].cache.logits, e.rowLogits(0));
            },
        }
        // a readout piece waits for nothing: the queue's work is done only once a later forward has waited
        if (keep != .rows) recurrent.completed(e);
    }
    pub const Shape = @import("cuda_shapes.zig").Shape;
    /// One shape's launches: uncaptured for a prompt chunk or the exact path, else its captured graph replayed.
    pub const launchShape = @import("cuda_shapes.zig").launch;
    /// The same scan selected by body, exposed for host launch-contract fixtures.
    pub const deltaScan = @import("cuda_forward.zig").deltaScan;
    /// The launches of a forward of `shape`, from the embedding to the kept rows' logits (captured once a shape).
    pub const body = @import("cuda_forward.zig").body;
    pub const routedRows = routed.rows;
    /// Row `i`'s logits from the newest forward that kept logits.
    pub fn rowLogits(e: *const Engine, i: usize) []const u16 {
        return e.host_logits.slice(u16)[i * e.g.vocab ..][0..e.g.vocab];
    }
};
test {
    _ = @import("cuda_engine_test.zig");
}
