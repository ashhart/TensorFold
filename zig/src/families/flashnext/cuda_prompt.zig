//! The loaded engine and one stream's caches: prompts and windows on the batched pass, decode rounds over streams.
const std = @import("std");
const cuda = @import("cuda");
const embed = @import("cuda_embed.zig");
const ple = @import("cuda_ple.zig");
const weights = @import("cuda_prompt_wt.zig");
const load = @import("cuda_prompt_load.zig");
pub const batch = @import("cuda_batch.zig");
const fb = @import("cuda_fn_back.zig");
const pocket = @import("cuda_pocket.zig");
const chunks = @import("cuda_chunk.zig");
const layers_n = weights.layers_n;
const linear_n = weights.linear_n;
const attn_n = weights.attn_n;
const dims = weights.dims;
const streams = weights.streams;
const wide = weights.wide;
const vocab = weights.vocab;
const experts_n = weights.experts_n;
const moe_w = weights.moe_w;
const proj_n = weights.proj_n;
const out_k = weights.out_k;
const ple_layer = weights.ple_layer;
const inj_stride = weights.inj_stride;
const wts_stride = weights.wts_stride;
const ple_tail_n = weights.ple_tail_n;
const Store = weights.Store;
const Face = weights.Face;
const Q4 = weights.Q4;
const HcW = weights.HcW;
const promote = weights.promote;
const asF32 = weights.asF32;
const uploadQ4 = weights.uploadQ4;
const join3 = weights.join3;
const loadHc = weights.loadHc;
const stitch = weights.stitch;
const Layer = load.Layer;
const loadLayer = load.loadLayer;
pub fn argmax(raw: []const u8) u32 {
    var best = promote(std.mem.readInt(u16, raw[0..2], .little));
    var at: usize = 0;
    var i: usize = 1;
    while (i < vocab) : (i += 1) {
        const v = promote(std.mem.readInt(u16, raw[2 * i ..][0..2], .little));
        if (v > best) {
            best = v;
            at = i;
        }
    }
    return @intCast(at);
}
/// `n` zeroed buffers, the fill on the compute stream: a legacy-stream memset returns before it lands.
pub fn zeros(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, n: usize, len: usize) ![]cuda.DeviceBuffer {
    const Zeroed = struct {
        driver: *cuda.Driver,
        stream: cuda.Stream,
        len: usize,
        pub fn drain(z: @This()) void {
            cuda.completion.drain(z.driver, z.stream, "Flash Next sequence fills did not drain before rollback");
        }
        fn make(z: @This()) !cuda.DeviceBuffer {
            return cuda.DeviceBuffer.alloc(z.driver, z.len);
        }
        fn fill(z: @This(), b: *cuda.DeviceBuffer) !void {
            try b.fill8(0, z.stream.handle);
        }
    };
    return made(cuda.DeviceBuffer, gpa, n, Zeroed{ .driver = driver, .stream = stream, .len = len });
}
/// `n` buffers from `src.make`, each through `src.fill`; on a failure every buffer made so far is freed, the last too.
fn made(comptime B: type, gpa: std.mem.Allocator, n: usize, src: anytype) ![]B {
    const out = try gpa.alloc(B, n);
    var held: usize = 0;
    errdefer {
        if (@hasDecl(@TypeOf(src), "drain")) src.drain();
        for (out[0..held]) |*b| b.free();
        gpa.free(out);
    }
    while (held < n) {
        out[held] = try src.make();
        held += 1; // counted before its fill, so a failed fill frees it with the rest
        try src.fill(&out[held - 1]);
    }
    return out;
}
pub const vocabulary: usize = vocab;
/// Prompt plus reply tokens a sequence can hold: the model's window.
pub const max_tokens: usize = weights.window;
/// A stream's device bytes at a rank's heads (cuda_seq_bytes.zig).
const sizes = @import("cuda_seq_bytes.zig");
pub const seqBytes = sizes.seqBytes;
pub const seqBytesPaged = sizes.seqBytesPaged;
pub const pooledBytes = sizes.pooledBytes;
const Heads = @import("cuda_heads.zig").Heads;
const round_graph = @import("cuda_round_graph.zig");
const pages = @import("cuda_pages.zig");
/// One loaded checkpoint: the embedding table, every layer, the mixer and head, and the batched pass's scratch.
pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    driver: *cuda.Driver,
    stream: *cuda.Stream,
    store: Store,
    model_dir: []u8,
    table: embed.Table,
    mixer: HcW,
    head_q: Q4,
    head2: ?*@import("cuda_head2.zig").Head2 = null,
    eos: i64,
    layers: [layers_n]Layer,
    n_layers: usize,
    batch_k: batch.Kernels,
    /// The n-gram table, open for the engine's life (the batched pass gathers its rows from it).
    ngram: ple.Ngram,
    /// The pass's scratch, grown to the widest chunk run.
    batch_s: ?batch.Scratch = null,
    /// A trainer's pass rows (0: none): the scratch's hc_part holds hc_sk slices of each for its kept read-outs.
    keep_rows: usize = 0,
    /// Block scores for the sparse rows of an attention block, grown to the longest sequence's need.
    scores: ?cuda.DeviceBuffer = null,
    /// Rows a batched chunk takes at most: TF_FLASHNEXT_CHUNK_SOLO if set, else TF_FLASHNEXT_CHUNK (cuda_chunk.zig).
    chunk: usize,
    /// Rows a lane's prompt pass takes while another stream decodes: TF_FLASHNEXT_CHUNK.
    busy_chunk: usize = batch.default_chunk,
    /// The heads every model layer holds on this rank, whether K/V caches use native sm_110a NVFP4, and GDN state storage format.
    heads: Heads = .full, kv_nvfp4: bool = false, gdn_state_fmt: sizes.GdnStateFmt = .f32,
    round_graph: round_graph.Cache = .{},
    graphs: @import("cuda_window_graph.zig").Graphs = .{}, // drafted windows, draft-head pieces, rollbacks on one GPU
    image_factory: ?*@import("cuda_images.zig").Vision = null,
    collective: ?*@import("cuda_collective.zig").Collective = null,
    /// Each layer's Living Weights pocket, from a taught folder's shards or the learner: every pass adds it.
    pockets: pocket.Pockets = .{},
    /// During a round of taught and untaught streams: its rows' pocket scales (0 on an untaught row); 0: none.
    taught_rows: u64 = 0,
    /// The routing and shared widths config.json selects (cuda_widths.zig); the scratch is sized and laid out by them.
    widths: @import("cuda_widths.zig").Widths = @import("cuda_widths.zig").default,
    /// True when any loaded projection, head, or MoE layer uses EXL3 weights (activates EXL3 kernels & scratch).
    has_exl3: bool = false,
    pub fn init(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, stream: *cuda.Stream, model_dir: []const u8) !*Engine {
        return initRank(gpa, io, driver, stream, model_dir, 1, 0);
    }
    pub fn initRank(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, stream: *cuda.Stream, model_dir: []const u8, world: usize, rank: usize) !*Engine {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        if ((world != 1 and world != 2) or rank >= world) return error.BadRank;
        const busy = try chunkRows();
        const chunk = try chunks.soloRowsDefault(busy, if (world == 1) @import("cuda_thor_lane.zig").defaultChunk(@intCast(try driver.capability(0))) else null);
        const fuse_split_n = @import("fused_split.zig").columns(try @import("fused_split.zig").onFor(@intCast(try driver.capability(0))));
        if (fuse_split_n != 0) std.log.info("flashnext: TF_FLASHNEXT_FUSED_SPLIT=1: split-K lane calls of {d} columns or more run on the fused form", .{fuse_split_n});
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.* = .{ .gpa = undefined, .io = undefined, .driver = undefined, .stream = undefined, .store = undefined, .model_dir = undefined, .table = undefined, .mixer = undefined, .head_q = undefined, .eos = undefined, .layers = undefined, .n_layers = undefined, .batch_k = undefined, .ngram = undefined, .chunk = undefined }; // its defaults: create applies none
        e.gpa = gpa;
        e.io = io;
        e.driver = driver;
        e.stream = stream;
        e.n_layers = 0;
        e.has_exl3 = false;
        e.collective = null;
        e.image_factory = null;
        e.round_graph = .{};
        e.graphs = .{};
        errdefer for (e.layers[0..e.n_layers]) |*l| l.free(gpa);
        e.model_dir = try gpa.dupe(u8, model_dir);
        errdefer gpa.free(e.model_dir);
        e.store = try Store.open(gpa, io, e.model_dir);
        errdefer e.store.deinit();
        e.widths = try @import("cuda_config.zig").widthsIn(gpa, io, e.model_dir);
        try e.store.detectNorms();
        const weight = try e.store.tensor(embed.weight_name);
        if (weight.dtype == .bf16) {
            e.table = try embed.Table.uploadDense(driver, weight);
        } else if (weight.dtype == .u32 and weight.rank == 2 and weight.dim(1) == dims / 4) {
            e.table = try @import("cuda_tfq3.zig").uploadEmbedMlx8(gpa, driver, &e.store);
        } else {
            const scales = try e.store.tensor(embed.scales_name);
            const biases = try e.store.tensor(embed.biases_name);
            e.table = try embed.Table.upload(driver, weight, scales, biases);
        }
        errdefer e.table.deinit();
        e.eos = try ple.eosOf(gpa, io, e.model_dir);
        e.mixer = try loadHc(gpa, driver, &e.store, "language_model.model.hyper_connection_mixer", false);
        errdefer e.mixer.free();
        if (e.store.has("language_model.lm_head.trellis")) {
            if (try @import("cuda_head.zig").enabled()) return error.BadHeadSharding;
            e.head_q = try @import("cuda_projection_load.zig").loadExl3Single(gpa, driver, &e.store, "language_model.lm_head", vocab, dims);
            errdefer e.head_q.free();
            e.head2 = null;
            e.has_exl3 = true;
            if (comptime @hasDecl(cuda, "thor_exl3_prefill")) {
                if (world == 1 and @import("cuda_head2.zig").head1bEnabled() and e.head_q.exl3.?.segs[0].weight.codebook == .mul1) {
                    const bf16_host: ?[]u8 = blk: {
                        var pf = (try cuda.thor_exl3_prefill.Prefill.load(driver)) orelse break :blk null;
                        defer pf.unload();
                        const head_bytes = try std.math.mul(usize, try std.math.mul(usize, vocab, dims), 2);
                        var tmp_stream = try cuda.Stream.init(driver, true);
                        defer tmp_stream.deinit();
                        var bf16_dev = try cuda.DeviceBuffer.alloc(driver, head_bytes);
                        defer bf16_dev.free();
                        errdefer cuda.completion.drain(driver, tmp_stream, "EXL3 lm_head dequant did not drain before rollback");
                        try pf.dequantToBf16(tmp_stream, e.head_q.exl3.?.segs[0].weight, bf16_dev.ptr);
                        try tmp_stream.synchronize();
                        const host = try gpa.alloc(u8, head_bytes);
                        errdefer gpa.free(host);
                        try bf16_dev.download(0, host);
                        break :blk host;
                    };
                    if (bf16_host) |host| {
                        defer gpa.free(host);
                        e.head2 = try @import("cuda_head2.zig").Head2.maybeLoadFromBf16(gpa, driver, host, world);
                        errdefer if (e.head2) |h2| {
                            h2.free(gpa);
                            e.head2 = null;
                        };
                        if (e.head2 != null) {
                            // Keep e.head_q.exl3 intact for head_k == 0 full-vocab EXL3; attach packed BF16 for Head1b Stage-2 Top-128 exact refinement.
                            const dense_head = try @import("cuda_projection.zig").dense(gpa, driver, .{
                                .dtype = .bf16,
                                .rank = 2,
                                .shape = .{ vocab, dims, 1, 1, 1 },
                                .bytes = host,
                            });
                            e.head_q.w = dense_head.w;
                            e.head_q.native = dense_head.native;
                        }
                    }
                }
            }
        } else {
            const head_tensor = try e.store.tensor("language_model.lm_head.weight");
            if (head_tensor.dtype == .bf16) {
                if (!head_tensor.is(.bf16, &.{ vocab, dims })) return error.UnexpectedTensor;
                e.head_q = try @import("cuda_projection.zig").dense(gpa, driver, if (try @import("cuda_head.zig").enabled()) try @import("cuda_head.zig").shard(head_tensor, world, rank) else head_tensor);
            } else if (head_tensor.dtype == .u32 and head_tensor.rank == 2 and head_tensor.dim(1) == dims / 4) {
                if (try @import("cuda_head.zig").enabled()) return error.BadHeadSharding;
                e.head_q = try @import("cuda_tfq3.zig").loadMlx8Dense(gpa, driver, &e.store, "language_model.lm_head", vocab, dims);
            } else {
                if (try @import("cuda_head.zig").enabled()) return error.BadHeadSharding;
                var buf: [80]u8 = undefined;
                const head_w = try join3(gpa, &e.store, &buf, "language_model.lm_head", "");
                defer gpa.free(head_w.w);
                defer gpa.free(head_w.s);
                defer gpa.free(head_w.b);
                if (head_w.w.len != vocab * (dims / 8) * 4) return error.UnexpectedTensor;
                e.head_q = try uploadQ4(gpa, driver, head_w.w, head_w.s, head_w.b, vocab, dims / 8);
            }
            errdefer e.head_q.free();
            e.head2 = try @import("cuda_head2.zig").Head2.maybeLoad(gpa, driver, head_tensor, world);
        }
        errdefer e.head_q.free();
        errdefer if (e.head2) |h2| h2.free(gpa);
        var pack_mod = try cuda.Module.load(driver, cuda.kernels.experts_pack);
        defer pack_mod.unload();
        const pack_fn = try pack_mod.function(weights.pack_symbol);
        e.pockets = .{};
        errdefer e.pockets.deinit();
        const rows = try gpa.alloc(f32, 3 * fb.max_pocket * dims);
        defer gpa.free(rows);
        defer @import("cuda_projection_load.zig").releaseExl3DequantCache();
        var learned: usize = 0;
        for (0..layers_n) |i| {
            const cap = fb.max_pocket * dims;
            var pk: load.Pocket = .{ .gate = rows[0..cap], .up = rows[cap..][0..cap], .down = rows[2 * cap ..][0..cap] };
            e.layers[i] = try load.loadLayerRank(gpa, driver, stream, &e.store, pack_fn, i, world, rank, &pk);
            e.n_layers += 1;
            if (e.layers[i].proj.exl3 != null or e.layers[i].out.exl3 != null) e.has_exl3 = true;
            if (e.layers[i].native_experts) |ne| {
                if (ne.exl3 != null) e.has_exl3 = true;
                if (ne.shared_width != e.widths.shared) {
                    std.log.err("flashnext: layer {d}'s shared expert has {d} rows; config.json's shared_expert_intermediate_size is {d}", .{ i, ne.shared_width, e.widths.shared });
                    return error.UnexpectedTensor;
                }
            }
            std.log.info("flashnext: rank {d}/{d} loaded layer {d}/{d}", .{ rank + 1, world, i + 1, layers_n });
            if (pk.n == 0) continue;
            const used = pocket.usedOf(pk.up, pk.n);
            try e.pockets.set(driver, stream, i, pk.gate[0 .. pk.n * dims], pk.up[0 .. pk.n * dims], pk.down[0 .. pk.n * dims], used);
            learned += used;
        }
        e.heads = e.layers[0].heads;
        for (e.layers[0..e.n_layers]) |*l| if (!l.heads.eql(e.heads)) return error.UnexpectedTensor;
        if (learned > 0) std.log.info("flashnext: the folder's Living Weights pockets hold {d} learned neurons beside the shared experts", .{learned});
        e.store.loaded(); // every layer is on the device: no pinned staging, borrowed plane or open shard while serving
        @import("cuda_projection_load.zig").releaseExl3DequantCache();
        e.ngram = try ple.Ngram.init(gpa, io, e.model_dir);
        errdefer e.ngram.deinit();
        _ = try e.ngram.attachGpu(driver);
        e.batch_k = try batch.Kernels.load(driver);
        errdefer e.batch_k.deinit();
        try @import("cuda_thor_lane.zig").attach(gpa, io, &e.batch_k.native_lane, driver, stream.*, e.layers[0..e.n_layers], &e.mixer);
        if (!e.has_exl3) if (e.batch_k.thor) |*th| if (th.hasW4A4V12()) {
            const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
            var packed_n: usize = 0;
            var packed_bytes: usize = 0;
            var freed_bytes: usize = 0;
            const consume_legacy = th.hasNativeDecode();
            for (e.layers[0..e.n_layers]) |*l| {
                if (l.native_experts) |*ne| {
                    if (ne.exl3 == null and ne.tfq5 == null and ne.tfq3 == null and ne.experts.format == .nvfp4) {
                        const view = ne.experts.view();
                        const legacy_sz = ne.experts.up.len + ne.experts.down.len;
                        const ok = if (consume_legacy)
                            try th.prepackNativeConsume(stream.*, &ne.experts.up, &ne.experts.down, view)
                        else
                            try th.prepackNative(stream.*, view);
                        if (ok) {
                            packed_n += 1;
                            packed_bytes += cuda.thor_experts.Thor.nativeLayerBytes(view).total;
                            if (consume_legacy and ne.experts.up.ptr == 0 and ne.experts.down.ptr == 0) {
                                freed_bytes += legacy_sz;
                            }
                        }
                    }
                }
            }
            if (packed_n > 0) {
                try stream.synchronize();
                const ms = @divTrunc(std.Io.Clock.awake.now(io).toNanoseconds() - t0, 1_000_000);
                std.log.info("thor experts (v13): pre-packed {d} NVFP4 MoE layers ({d} MiB, freed {d} MiB duplicate legacy BLK=576) at load in {d} ms ({s}=0 / {s}=0 disables)", .{
                    packed_n,
                    packed_bytes >> 20,
                    freed_bytes >> 20,
                    ms,
                    cuda.thor_experts.Thor.v12_moe_env,
                    cuda.thor_experts.Thor.v13_native_decode_env,
                });
            }
        };
        if (@import("cuda_tfq3.zig").isTfq3(gpa, io, e.model_dir)) try e.batch_k.loadTfq3(driver);
        if (e.has_exl3) try e.batch_k.loadExl3(driver);
        e.batch_k.native_lane.fuse_split_n = fuse_split_n;
        e.batch_s = null;
        e.keep_rows = 0; // gpa.create skips the declared default: reserve sizes hc_part from it
        e.scores = null;
        e.chunk = chunk;
        e.busy_chunk = busy; e.kv_nvfp4 = e.batch_k.kv_nvfp4 != null and world == 1;
        const want_sfmt = @import("cuda_batch_gdn_lanes.zig").stateFormat();
        const rec_ok = if (e.batch_k.gdn_recover) |rec| rec.supportsFmt(want_sfmt) else false;
        const late_ok = @import("cuda_mtp_draft.zig").Draft.lateWanted() orelse true;
        e.gdn_state_fmt = if (world == 1 and e.heads.eql(.full) and rec_ok and late_ok) want_sfmt else .f32;
        if (e.gdn_state_fmt != .f32) {
            std.log.info("thor gdn (v13): compact {s} recurrent state S active ({d} MiB/stream, -{d} MiB @ C64; {s}=0 disables)", .{
                @tagName(e.gdn_state_fmt),
                (linear_n * sizes.stateBytesFmt(e.heads, e.gdn_state_fmt)) >> 20,
                (64 * linear_n * (sizes.stateBytes(e.heads) - sizes.stateBytesFmt(e.heads, e.gdn_state_fmt))) >> 20,
                @import("cuda_batch_gdn_lanes.zig").gdn_s_fp16_env,
            });
        }
        return e;
    }

    pub fn deinit(e: *Engine) void {
        e.round_graph.clear();
        e.graphs.clear(e.gpa);
        e.pockets.deinit();
        if (e.batch_s) |*bs| bs.free(e.gpa);
        if (e.scores) |*b| b.free();
        e.batch_k.deinit();
        e.ngram.deinit();
        for (e.layers[0..e.n_layers]) |*l| l.free(e.gpa);
        if (e.head2) |h2| h2.free(e.gpa);
        e.head_q.free();
        e.mixer.free();
        e.table.deinit();
        e.store.deinit();
        e.gpa.free(e.model_dir);
        e.gpa.destroy(e);
    }
    /// Layer `layer`'s pocket for every pass: gate rows, up rows and outputs fp32 [n, dims], the first `used` live.
    pub fn setPocket(e: *Engine, layer: usize, gate: []const f32, up: []const f32, down: []const f32, used: usize) !void {
        try e.pockets.set(e.driver, e.stream, layer, gate, up, down, used);
    }

    /// Layer `layer`'s pocket into gate, up and down ([n, dims] each); the neurons in use (0: none).
    pub fn pocketRead(e: *Engine, layer: usize, gate: []f32, up: []f32, down: []f32) !usize {
        return e.pockets.read(e.stream, layer, gate, up, down);
    }

    /// Layer `layer`'s pocket as the kernels take it, or null with no neuron in use.
    pub fn pocketOf(e: *const Engine, layer: usize) ?fb.Ops.Pocket {
        return e.pockets.of(layer, if (e.batch_s) |bs| bs.pocket_act else 0);
    }

    /// The pocket's kernels on the engine's stream (loaded with the first pocket).
    pub fn pocketOps(e: *const Engine) ?fb.Ops {
        return if (e.pockets.k) |*k| .{ .k = k, .s = e.stream.* } else null;
    }

    /// Every pass's adds to the MoE outputs: each taught layer's pocket behind its shared gate.
    fn servePocket(ctx: *anyopaque, layer: usize, x: u64, ids: u64, wts: u64, out: u64, rows: usize) anyerror!void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        var pk = e.pocketOf(layer) orelse return;
        pk.scale = e.taught_rows;
        try e.pocketOps().?.pocketRows(pk, .{ .x = x, .ids = ids, .wts = wts }, out, true, rows, dims, e.widths.top_k);
    }

    /// The resident weights a pass reads, with the taught layers' pockets.
    pub fn model(e: *Engine) batch.Model {
        const m = e.pockets.mask();
        return .{ .table_w = e.table.w.ptr, .table_s = e.table.s.ptr, .table_b = e.table.b.ptr, .table_dense = e.table.dense, .collective = e.collective, .layers = e.layers[0..e.n_layers], .mixer = e.mixer, .head = e.head_q, .head2 = e.head2, .ngram = &e.ngram, .pocket = if (m != 0) .{ .ctx = e, .add = servePocket, .layers = m } else null };
    }

    /// The weights a pass of streams that read the model as shipped reads (untaught): the pockets left out.
    pub fn shipped(e: *Engine) batch.Model {
        var m = e.model();
        m.pocket = null;
        return m;
    }

    /// A fresh cache. `cap` is how many tokens it can hold, prompt plus generated.
    pub fn newSeq(e: *Engine, cap: usize) !Seq {
        if (cap == 0 or cap > max_tokens) return error.UnexpectedTensor;
        const test_pages = try pages.pageTest();
        return e.newSeqOn(cap, if (test_pages > 0) try pages.testPagesMode(e.gpa, e.driver, e.stream.*, cap, test_pages, e.kv_nvfp4) else null);
    }

    /// A fresh cache whose attention caches are `given` pages (owned by the cache from here), else contiguous.
    pub fn newSeqOn(e: *Engine, cap: usize, given: ?pages.Paged) !Seq {
        var paged = given;
        errdefer if (paged) |*p| p.deinit(e.gpa);
        e.round_graph.clear();
        if (cap == 0 or cap > max_tokens) return error.UnexpectedTensor;
        const nv4 = if (paged) |p| p.kv_nvfp4 else e.kv_nvfp4;
        const sfmt = e.gdn_state_fmt;
        _ = try sizes.seqBytesPagedModeFmt(cap, if (paged) |p| p.tokens else 0, e.heads, nv4, sfmt);
        var seq: Seq = .{
            .gen = @import("cuda_window_graph.zig").nextGen(), .stream = e.stream.*, .heads = e.heads, .paged = paged, .kv_nvfp4 = nv4, .gdn_state_fmt = sfmt,
            .conv = &.{}, .state = &.{}, .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{},
            .tail = .{ .d = e.driver, .ptr = 0, .len = 0 }, .history = .{ e.eos, e.eos }, .fed = 0, .logits = &.{}, .cap = cap,
        };
        paged = null; // seq owns the pages from here
        // One rollback owns every published array, and drains before releasing any destination.
        errdefer seq.deinit(e.gpa);
        seq.logits = try e.gpa.alloc(u8, vocab * 2);
        seq.conv = try zeros(e.gpa, e.driver, e.stream.*, linear_n, sizes.convBytes(e.heads));
        seq.state = try zeros(e.gpa, e.driver, e.stream.*, linear_n, sizes.stateBytesFmt(e.heads, sfmt));
        seq.kc = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .key) else try zeros(e.gpa, e.driver, e.stream.*, attn_n, sizes.kvBytesMode(cap, e.heads, nv4));
        seq.vc = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .value) else try zeros(e.gpa, e.driver, e.stream.*, attn_n, sizes.kvBytesMode(cap, e.heads, nv4));
        seq.ikc = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .index) else try zeros(e.gpa, e.driver, e.stream.*, attn_n, sizes.indexBytes(cap));
        seq.pooled = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .pooled) else try zeros(e.gpa, e.driver, e.stream.*, attn_n, pooledBytes(cap));
        seq.tail = try cuda.DeviceBuffer.alloc(e.driver, ple_tail_n * wide * 2);
        try seq.tail.fill8(0, e.stream.handle);
        return seq;
    }

    /// A pool lane's cache made fresh for its next stream: zero states and tail, nothing fed, `cap` rows.
    pub fn clearSeq(e: *Engine, s: *Seq, cap: usize) !void {
        e.round_graph.clear();
        for (s.conv) |b| try b.fill8(0, e.stream.handle);
        for (s.state) |b| try b.fill8(0, e.stream.handle);
        try s.tail.fill8(0, e.stream.handle);
        s.history = .{ e.eos, e.eos };
        s.fed = 0;
        s.cap = cap;
        s.untaught = false;
    }

    /// Run `ids` on from `seq.fed` and leave the next token's scores in `seq.logits`.
    pub fn predict(e: *Engine, comptime Tri: type, tri: Tri, seq: *Seq, ids: []const u32) !void {
        return e.forward(Tri, tri, seq, ids, .{});
    }

    pub fn complete(e: *Engine) !void {
        if (e.collective) |c| return c.finish(e.stream.*);
        try e.stream.synchronize();
    }

    /// Block scores for a `cap`-token sequence's chunks of up to `rows` rows, reallocated only to grow.
    pub fn reserveScores(e: *Engine, cap: usize, rows: usize) !u64 {
        const need = batch.scoreBytes(cap, rows);
        if (e.scores) |*b| {
            if (b.len >= need) return b.ptr;
            try e.complete();
            e.round_graph.clear();
            e.graphs.clear(e.gpa);
            b.free();
            e.scores = null;
        }
        e.scores = try cuda.DeviceBuffer.alloc(e.driver, need);
        return e.scores.?.ptr;
    }

    /// The pass's rows as admitted: the scratch's own capacity, so a caller can price its requests without growing it.
    pub fn admittedRows(e: *Engine) usize {
        return if (e.batch_s) |*bs| bs.cap else 0;
    }

    /// Scratch for chunks of `rows` rows, reallocated only to grow.
    pub fn reserve(e: *Engine, rows: usize) !*batch.Scratch {
        var cap = rows;
        if (e.batch_s) |*bs| {
            if (@import("cuda_scratch_sizes.zig").fits(bs.cap, bs.hc_part_bytes, rows, e.keep_rows)) return bs;
            cap = @max(rows, bs.cap); // a trainer's kept rows grow hc_part, never the rows
            try e.complete();
            e.round_graph.clear();
            e.graphs.clear(e.gpa);
            bs.free(e.gpa);
            e.batch_s = null;
        }
        // head_local: the draft head's lanes on one GPU, a pass's rows split; native_part only where the lane reduces
        const parts = @import("cuda_batch_state.zig");
        const z: parts.Sizes = .{ .head_rows = if (e.collective != null) @max(cap, parts.head_rows_one) else parts.head_rows_one, .lane_reduce = !e.batch_k.native_lane.clusters, .slots = e.widths.slots(), .shared = e.widths.shared, .keep_rows = e.keep_rows, .exl3 = e.has_exl3 };
        e.batch_s = try batch.Scratch.alloc(e.gpa, e.driver, e.stream.*, cap, z);
        return &e.batch_s.?;
    }

    /// The batched pass over `ids` from `seq.fed` in chunks of at most `chunk` rows; a window's hooks take one chunk.
    pub fn forward(e: *Engine, comptime Tri: type, tri: Tri, seq: *Seq, ids: []const u32, hooks: batch.Hooks) !void {
        if (ids.len == 0 or seq.fed + ids.len > seq.cap) return error.UnexpectedTensor;
        if ((hooks.keep != null or hooks.logits == .all) and ids.len > e.chunk) return error.UnexpectedTensor;
        const s = try e.reserve(@min(ids.len, e.chunk));
        const scores = try e.reserveScores(seq.cap, s.cap);
        var p: batch.Pass(Tri) = .{
            .gpa = e.gpa,
            .io = e.io,
            .stream = e.stream.*,
            .tri = tri,
            .k = &e.batch_k,
            .s = s,
            .m = if (seq.untaught) e.shipped() else e.model(),
            .seq = seq.view(scores),
            .hooks = hooks,
        };
        if (try @import("cuda_prompt_windows.zig").forwardGraph(e, Tri, &p, seq, ids, hooks)) return;
        if (hooks.tail) |t| try t.first(e.stream.*);
        var at: usize = 0;
        while (at < ids.len) {
            const n = @min(s.cap, ids.len - at);
            const last = at + n == ids.len;
            e.ngram.warmAhead(ids, at + n, @min(ids.len, at + n + s.cap));
            p.hooks.logits = if (last) hooks.logits else .none;
            p.hooks.streams = if (hooks.streams != 0) hooks.streams + at * wide * 2 else 0;
            try p.chunk(ids[at..][0..n], seq.fed + at, if (last and hooks.logits != .none and hooks.host_logits) seq.logits else null);
            at += n;
        }
        if (hooks.tail) |t| try t.last(e.stream.*, s.ple_nrow);
        if (hooks.logits == .none) try e.complete();
        seq.fed += ids.len;
    }
    /// A stream's window in a shared pass and the pass over several (cuda_prompt_windows.zig).
    pub const Window = @import("cuda_prompt_windows.zig").Window;
    pub const windows = @import("cuda_prompt_windows.zig").windows;
    pub const windowsBest = @import("cuda_prompt_windows.zig").windowsBest;

    /// One decode round: each of `seqs` takes its token of `ids` in one batched pass; scores as if alone.
    pub fn round(e: *Engine, comptime Tri: type, tri: Tri, seqs: []const *Seq, ids: []const u32, out: u64) !void {
        if (seqs.len == 0 or seqs.len != ids.len) return error.UnexpectedTensor;
        var cap: usize = 0;
        for (seqs) |q| {
            if (q.fed + 1 > q.cap) return error.UnexpectedTensor;
            cap = @max(cap, q.cap);
        }
        const rows = try e.gpa.alloc(batch.Lane, seqs.len);
        defer e.gpa.free(rows);
        const s = try e.reserve(seqs.len);
        // each row's attention runs alone on the block scores
        const scores = try e.reserveScores(cap, 1);
        for (rows, seqs) |*l, q| l.* = .{ .seq = q.view(scores), .pos = q.fed };
        // an untaught stream's row reads no pocket: a round of them alone leaves it out, a mixed one scales it by 0
        const untaught = try e.gpa.alloc(bool, seqs.len);
        defer e.gpa.free(untaught);
        const scales = try e.gpa.alloc(f32, seqs.len);
        defer e.gpa.free(scales);
        for (untaught, seqs) |*u, q| u.* = q.untaught;
        const reads = pocket.reads(untaught, scales);
        defer e.taught_rows = 0;
        if (reads == .some and e.pockets.mask() != 0) e.taught_rows = try e.pockets.rowScales(e.driver, e.stream, scales);
        var p: batch.Pass(Tri) = .{
            .gpa = e.gpa,
            .io = e.io,
            .stream = e.stream.*,
            .tri = tri,
            .k = &e.batch_k,
            .s = s,
            .m = if (reads == .none) e.shipped() else e.model(),
            .seq = rows[0].seq,
            .lanes = rows,
            .hooks = .{ .logits = .all, .logits_out = out },
        };
        const has_media = for (seqs) |q| {
            if (q.media != null) break true;
        } else false;
        if (e.collective != null and round_graph.enabled() and !has_media and e.layers[0].dense_cut == null) {
            const key = try round_graph.Key.init(seqs, s.ids, scores, out);
            e.collective.?.round_graph = &e.round_graph;
            try e.round_graph.run(key, &p, ids);
        } else try p.chunk(ids, 0, null);
        try e.complete();
        const d = e.stream.d;
        for (seqs, 0..) |q, r| {
            try cuda.memory.download(d, out + r * vocab * 2, std.mem.sliceAsBytes(q.logits)[0 .. vocab * 2]);
            q.fed += 1;
        }
    }
};

/// One stream's caches. `fed` tokens have already gone through the model.
pub const Seq = struct {
    /// The owning compute stream; synthetic non-device fixtures may leave it absent.
    stream: ?cuda.Stream = null,
    media: ?@import("cuda_media.zig").State = null,
    rank_id: u64 = 0,
    gen: u64 = 0, // its graphs' keys (cuda_window_graph.nextGen): unique among the engine's sequences
    /// The heads its DeltaNet states and KV caches hold (its engine's), which a snapshot's save and restore read.
    heads: Heads = .full,
    conv: []cuda.DeviceBuffer,
    state: []cuda.DeviceBuffer,
    kc: []cuda.DeviceBuffer,
    vc: []cuda.DeviceBuffer,
    ikc: []cuda.DeviceBuffer,
    pooled: []cuda.DeviceBuffer,
    /// kc, vc, ikc and pooled as borrowed views of page 0 of these pages (null: each its own contiguous buffer).
    paged: ?pages.Paged = null,
    tail: cuda.DeviceBuffer,
    history: [2]i64,
    fed: usize,
    logits: []u8,
    cap: usize,
    /// The model as shipped: no learned neuron acts on its rows (a lesson writer's and its judge's reads).
    untaught: bool = false, kv_nvfp4: bool = false, gdn_state_fmt: sizes.GdnStateFmt = .f32,

    /// The caches a batched pass reads and leaves; `scores` the engine's block scores (Engine.reserveScores).
    pub fn view(s: *Seq, scores: u64) batch.SeqState {
        return .{ .gen = s.gen, .media = if (s.media) |*m| m.view() else null, .conv = s.conv, .state = s.state, .kc = s.kc, .vc = s.vc, .ikc = s.ikc, .pooled = s.pooled, .tail = s.tail, .history = &s.history, .cap = s.cap, .scores = scores, .pg = s.pg(), .kv_nvfp4 = s.kv_nvfp4, .gdn_state_fmt = s.gdn_state_fmt };
    }

    /// The attention kernels' page argument (zero: contiguous caches).
    pub fn pg(s: *const Seq) @import("cuda_glue.zig").Pg {
        return if (s.paged) |*p| p.pg() else .{};
    }

    pub fn deinit(s: *Seq, gpa: std.mem.Allocator) void {
        if (s.stream) |stream| cuda.completion.drain(stream.d, stream, "Flash Next sequence work did not drain before release");
        if (s.media) |*m| m.deinit();
        freeBufs(s.conv);
        freeBufs(s.state);
        freeBufs(s.kc);
        freeBufs(s.vc);
        freeBufs(s.ikc);
        freeBufs(s.pooled);
        gpa.free(s.conv);
        gpa.free(s.state);
        gpa.free(s.kc);
        gpa.free(s.vc);
        gpa.free(s.ikc);
        gpa.free(s.pooled);
        if (s.paged) |*p| p.deinit(gpa);
        if (s.tail.ptr != 0) s.tail.free();
        gpa.free(s.logits);
    }
};

fn freeBufs(bs: []cuda.DeviceBuffer) void {
    for (bs) |*b| b.free();
}

test {
    _ = @import("cuda_prompt_index_test.zig");
}

test "a failed fill frees the buffer it was filling and every one before it" {
    const Fake = struct {
        live: *usize,
        pub fn free(b: *@This()) void {
            b.live.* -= 1;
        }
    };
    const Src = struct {
        live: *usize,
        fills: *usize,
        fail_at: usize,
        fn make(s: @This()) !Fake {
            s.live.* += 1;
            return .{ .live = s.live };
        }
        fn fill(s: @This(), _: *Fake) !void {
            s.fills.* += 1;
            if (s.fills.* == s.fail_at) return error.FillFailed;
        }
    };
    for ([_]usize{ 1, 2, 4 }) |fail_at| {
        var live: usize = 0;
        var fills: usize = 0;
        try std.testing.expectError(error.FillFailed, made(Fake, std.testing.allocator, 4, Src{ .live = &live, .fills = &fills, .fail_at = fail_at }));
        try std.testing.expectEqual(@as(usize, 0), live);
    }
    var live: usize = 0;
    var fills: usize = 0;
    const all = try made(Fake, std.testing.allocator, 3, Src{ .live = &live, .fills = &fills, .fail_at = 0 });
    defer std.testing.allocator.free(all);
    try std.testing.expectEqual(@as(usize, 3), live);
}

pub const parseChunk = chunks.parseChunk;
pub const chunkRows = chunks.chunkRows;

test {
    _ = @import("cuda_sequence_completion_test.zig");
    _ = chunks;
    _ = sizes;
}
