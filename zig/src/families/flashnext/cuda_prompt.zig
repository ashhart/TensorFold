const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The loaded engine and one stream's caches: prompts, windows, decode rounds.
        const std = @import("std");
        const cuda = @import("cuda");
        const embed = @import("cuda_embed.zig");
        const ple = @import("cuda_ple.zig").NS(S);
        const weights = @import("cuda_prompt_wt.zig").NS(S);
        const load = @import("cuda_prompt_load.zig").NS(S);
        pub const batch = @import("cuda_batch.zig").NS(S);
        const fb = @import("cuda_fn_back.zig");
        const pocket = @import("cuda_pocket.zig").NS(S);
        const chunks = @import("cuda_chunk.zig").NS(S);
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
        pub const zeros = @import("cuda_prompt_alloc.zig").zeros;
        pub const buffers = @import("cuda_prompt_alloc.zig").buffers;
        pub const vocabulary: usize = vocab;
        /// Prompt plus reply tokens a sequence can hold: the model's window.
        pub const max_tokens: usize = weights.window;
        /// A stream's device bytes at a rank's heads (cuda_seq_bytes.zig).
        const sizes = @import("cuda_seq_bytes.zig").NS(S);
        const loop_state = @import("cuda_loop_state.zig");
        pub const seqBytes = sizes.seqBytes;
        pub const seqBytesPaged = sizes.seqBytesPaged;
        pub const pooledBytes = sizes.pooledBytes;
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const round_graph = @import("cuda_round_graph.zig").NS(S);
        const round_prof = @import("cuda_round_prof.zig").NS(S);
        const pages = @import("cuda_pages.zig").NS(S);
        const carveout = @import("cuda_carve.zig").NS(S);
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
            head_screen: ?*@import("cuda_head_screen.zig").NS(S).Screen = null, // TF_FLASHNEXT_HEAD_SCREEN of BF16 head
            /// The GPTQ int4 head when the checkpoint has one (then `head_q` is empty).
            head_int4: ?@import("cuda_int4_experts.zig").NS(S).Head = null,
            eos: i64,
            layers: [layers_n]Layer,
            n_layers: usize,
            batch_k: batch.Kernels,
            /// The n-gram table, open for the engine's life (the batched pass gathers its rows from it).
            ngram: ple.Ngram,
            /// The pass's scratch, grown to the widest chunk run.
            batch_s: ?batch.Scratch = null,
            /// The next prompt pass's n-gram rows, gathered on a host thread during the pass before it.
            ahead: @import("cuda_ple_next.zig").NS(S).Next = .{},
            /// A trainer's pass rows (0: none): hc_part holds hc_sk slices of each.
            keep_rows: usize = 0,
            /// Block scores for the sparse rows of an attention block, grown to the longest sequence's need.
            scores: ?cuda.DeviceBuffer = null,
            /// Rows a batched chunk takes at most: CHUNK_SOLO if set, else CHUNK.
            chunk: usize,
            /// Rows a lane's prompt pass takes while another stream decodes: TF_FLASHNEXT_CHUNK.
            busy_chunk: usize = batch.default_chunk,
            /// The heads every model layer holds on this rank, which caches take.
            heads: Heads = .full,
            round_graph: round_graph.Cache = .{},
            graphs: @import("cuda_window_graph.zig").NS(S).Graphs = .{}, // drafted windows, draft-head pieces, rollbacks on one GPU
            image_factory: ?*@import("cuda_images.zig").NS(S).Vision = null,
            collective: ?*@import("cuda_collective.zig").NS(S).Collective = null,
            /// Each layer's Living Weights pocket, from a taught folder's shards or the learner: every pass adds it.
            pockets: pocket.Pockets = .{},
            /// During a round of taught and untaught streams: its rows' pocket scales (0 on an untaught row); 0: none.
            taught_rows: u64 = 0,
            /// The routing and shared widths config.json selects; scratch sized by them.
            widths: @import("cuda_widths.zig").NS(S).Widths = @import("cuda_widths.zig").NS(S).default,
            /// TF_CUDA_CARVEOUT: carveout and planes a contiguous cache keeps (cuda_carve.zig); null: none.
            carve: ?carveout.Plan = null,
            /// Pass part profiler: present only under TF_FLASHNEXT_ROUND_PROFILE; graph paths stand down.
            prof: ?round_prof.Prof = null,
            /// --loop-adapter overlay, with extra sequence slots; null keeps the stock model.
            loop: ?*loop_state.Loop = null,
            pub fn init(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, stream: *cuda.Stream, model_dir: []const u8) !*Engine {
                return initRank(gpa, io, driver, stream, model_dir, 1, 0, true);
            }
            pub fn initRank(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, stream: *cuda.Stream, model_dir: []const u8, world: usize, rank: usize, allow_scale_index: bool) !*Engine {
                if (!cuda.kernels.available) return error.BuiltWithoutKernels;
                if (!@import("cuda_tp_plan.zig").NS(S).isSupportedWorld(world) or rank >= world) return error.BadRank;
                // refused before anything loads: a bad TF_FLASHNEXT_CHUNK leaves no module or buffer behind
                const busy = try chunkRows();
                const chunk = try chunks.soloRows(busy, false);
                const fuse_split_n = @import("fused_split.zig").columns(try @import("fused_split.zig").cudaOn());
                if (fuse_split_n == 0) std.log.info("flashnext: TF_FLASHNEXT_FUSED_SPLIT=0: split-K lane calls use unfused form", .{});
                const e = try gpa.create(Engine);
                errdefer gpa.destroy(e);
                e.* = .{ .gpa = undefined, .io = undefined, .driver = undefined, .stream = undefined, .store = undefined, .model_dir = undefined, .table = undefined, .mixer = undefined, .head_q = undefined, .eos = undefined, .layers = undefined, .n_layers = undefined, .batch_k = undefined, .ngram = undefined, .chunk = undefined }; // its defaults: create applies none
                e.gpa = gpa;
                e.io = io;
                e.driver = driver;
                e.stream = stream;
                e.n_layers = 0;
                e.collective = null;
                e.image_factory = null;
                e.carve = null;
                e.round_graph = .{};
                e.graphs = .{};
                e.loop = null;
                e.head_screen = null;
                e.ahead = .{}; // created memory is undefined: no gather in flight
                errdefer for (e.layers[0..e.n_layers]) |*l| l.free(gpa);
                e.model_dir = try gpa.dupe(u8, model_dir);
                errdefer gpa.free(e.model_dir);
                e.store = try Store.open(gpa, io, e.model_dir);
                errdefer e.store.deinit();
                e.widths = try @import("cuda_config.zig").NS(S).widthsIn(gpa, io, e.model_dir);
                try e.store.detectNorms();
                const weight = try e.store.tensor(embed.weight_name);
                if (weight.dtype == .bf16) {
                    e.table = try embed.Table.uploadDense(driver, weight);
                } else if (weight.dtype == .u32 and weight.rank == 2 and weight.dim(1) == dims / 4) {
                    e.table = try @import("cuda_tfq3.zig").NS(S).uploadEmbedMlx8(gpa, driver, &e.store);
                } else {
                    const scales = try e.store.tensor(embed.scales_name);
                    const biases = try e.store.tensor(embed.biases_name);
                    e.table = try embed.Table.upload(driver, weight, scales, biases);
                }
                errdefer e.table.deinit();
                if (e.table.rows != vocab or e.table.dims != dims) return error.UnexpectedTensor; // embed rows: vocab of dims
                e.eos = try ple.eosOf(gpa, io, e.model_dir);
                e.mixer = try loadHc(gpa, driver, &e.store, "language_model.model.hyper_connection_mixer", false);
                errdefer e.mixer.free();
                const int4_head = @import("cuda_int4_experts.zig").NS(S);
                e.head_int4 = null;
                const head_route = try int4_head.headRoute(e.store.has("language_model.lm_head.qweight"), try @import("cuda_head.zig").enabled(), world);
                errdefer if (e.head_int4) |*h| h.free();
                var want_screen = false;
                const head_tensor = if (head_route == .gptq) undefined else try e.store.tensor("language_model.lm_head.weight");
                if (head_route == .gptq) {
                    e.head_int4 = try int4_head.loadHead(gpa, driver, &e.store, "language_model.lm_head", vocab, dims);
                    e.head_q = Q4.empty(driver);
                } else if (head_tensor.dtype == .bf16) {
                    if (!head_tensor.is(.bf16, &.{ vocab, dims })) return error.UnexpectedTensor;
                    want_screen = !try @import("cuda_head.zig").enabled() and try @import("cuda_head_screen.zig").NS(S).enabled();
                    e.head_q = try @import("cuda_projection.zig").dense(gpa, driver, if (try @import("cuda_head.zig").enabled()) try @import("cuda_head.zig").shard(head_tensor, world, rank) else head_tensor);
                } else if (head_tensor.dtype == .f8_e4m3 or head_tensor.dtype == .u8) {
                    e.head_q = try @import("cuda_projection_load.zig").NS(S).loadHead(gpa, driver, &e.store, vocab, dims, world, rank);
                } else if (head_tensor.dtype == .u32 and head_tensor.rank == 2 and head_tensor.dim(1) == dims / 4) {
                    if (try @import("cuda_head.zig").enabled()) return error.BadHeadSharding;
                    e.head_q = try @import("cuda_tfq3.zig").NS(S).loadMlx8Dense(gpa, driver, &e.store, "language_model.lm_head", vocab, dims);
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
                if (want_screen) e.head_screen = try @import("cuda_head_screen.zig").NS(S).Screen.init(gpa, driver, head_tensor.bytes);
                errdefer if (e.head_screen) |sc| sc.deinit(gpa);
                var pack_mod = try cuda.Module.load(driver, cuda.kernels.experts_pack);
                defer pack_mod.unload();
                const pack_fn = try pack_mod.function(weights.pack_symbol);
                var rows_mod: ?cuda.Module = if ((try driver.currentCapability()) >= 80 and cuda.kernels.experts_rows.len > 0) try cuda.Module.load(driver, cuda.kernels.experts_rows) else null;
                defer if (rows_mod) |*m| m.unload();
                const pack_idx_fn = if (rows_mod) |m| try @import("cuda_scale_index.zig").resolve(m, allow_scale_index) else null;
                e.pockets = .{};
                errdefer e.pockets.deinit();
                const rows = try gpa.alloc(f32, 3 * fb.max_pocket * dims);
                defer gpa.free(rows);
                var learned: usize = 0;
                for (0..layers_n) |i| {
                    const cap = fb.max_pocket * dims;
                    var pk: load.Pocket = .{ .gate = rows[0..cap], .up = rows[cap..][0..cap], .down = rows[2 * cap ..][0..cap] };
                    e.layers[i] = try load.loadLayerRank(gpa, driver, stream, &e.store, pack_fn, pack_idx_fn, i, world, rank, &pk);
                    e.n_layers += 1;
                    if (e.layers[i].native_experts) |ne| if (ne.shared_width != e.widths.shared) {
                        std.log.err("flashnext: layer {d}'s shared expert has {d} rows; config.json's shared_expert_intermediate_size is {d}", .{ i, ne.shared_width, e.widths.shared });
                        return error.UnexpectedTensor;
                    };
                    std.log.info("flashnext: rank {d}/{d} loaded layer {d}/{d}", .{ rank + 1, world, i + 1, layers_n });
                    if (pk.n == 0) continue;
                    const used = pocket.usedOf(pk.up, pk.n);
                    try e.pockets.set(driver, stream, i, pk.gate[0 .. pk.n * dims], pk.up[0 .. pk.n * dims], pk.down[0 .. pk.n * dims], used);
                    learned += used;
                }
                e.heads = e.layers[0].heads;
                for (e.layers[0..e.n_layers]) |*l| if (!l.heads.eql(e.heads)) return error.UnexpectedTensor;
                @import("cuda_blockfp8_load.zig").logBoot();
                if (learned > 0) std.log.info("flashnext: the folder's Living Weights pockets hold {d} learned neurons beside the shared experts", .{learned});
                e.store.loaded(); // every layer is on the device: no pinned staging, borrowed plane or open shard while serving
                e.ngram = try ple.Ngram.init(gpa, io, e.model_dir);
                errdefer e.ngram.deinit();
                e.batch_k = try batch.Kernels.load(driver);
                errdefer e.batch_k.deinit();
                if (@import("cuda_tfq3.zig").NS(S).isTfq3(gpa, io, e.model_dir)) try e.batch_k.loadTfq3(driver);
                if (@import("cuda_exl3.zig").NS(S).isExl3(gpa, io, e.model_dir)) try e.batch_k.loadExl3(driver);
                var int4_served = e.head_int4 != null;
                for (e.layers[0..e.n_layers]) |*l| if (l.native_experts) |ne| if (ne.int4 != null) {
                    int4_served = true;
                };
                if (int4_served) try e.batch_k.loadInt4(driver, world);
                e.batch_k.native_lane.fuse_split_n = fuse_split_n;
                e.batch_s = null;
                e.keep_rows = 0; // gpa.create skips the declared default: reserve sizes hc_part from it
                e.taught_rows = 0; // nor this one: servePocket hands it to the pocket's kernels as their row scales
                e.scores = null;
                e.chunk = chunk;
                e.busy_chunk = busy;
                e.prof = null;
                if (batch.Kernels.roundProfile()) e.prof = try round_prof.Prof.init(driver, stream.*);
                return e;
            }
            pub fn deinit(e: *Engine) void {
                e.ahead.deinit(e.gpa); // its thread reads the n-gram table
                if (e.prof) |*p| p.deinit();
                e.round_graph.clear();
                e.graphs.clear(e.gpa);
                e.pockets.deinit();
                if (e.loop) |l| l.deinit();
                if (e.batch_s) |*bs| bs.free(e.gpa);
                if (e.scores) |*b| b.free();
                e.batch_k.deinit();
                e.ngram.deinit();
                for (e.layers[0..e.n_layers]) |*l| l.free(e.gpa);
                e.head_q.free();
                if (e.head_screen) |sc| sc.deinit(e.gpa);
                if (e.head_int4) |*h| h.free();
                e.mixer.free();
                e.table.deinit();
                e.store.deinit();
                if (e.carve) |p| carveout.close(e.gpa, p.carve);
                e.gpa.free(e.model_dir);
                e.gpa.destroy(e);
            }
            /// Layer `layer`'s pocket for every pass: gate, up and output rows.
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
                pk.scale = e.pockets.scaleOf(e.taught_rows);
                try e.pocketOps().?.pocketRows(pk, .{ .x = x, .ids = ids, .wts = wts }, out, true, rows, dims, e.widths.top_k);
            }

            /// The resident weights a pass reads, with the taught layers' pockets.
            pub fn model(e: *Engine) batch.Model {
                const m = e.pockets.mask();
                return .{ .table_w = e.table.w.ptr, .table_s = e.table.s.ptr, .table_b = e.table.b.ptr, .table_dense = e.table.dense, .collective = e.collective, .layers = e.layers[0..e.n_layers], .mixer = e.mixer, .head = e.head_q, .screen = e.head_screen, .head_int4 = if (e.head_int4) |*h| h.mat() else null, .ngram = &e.ngram, .pocket = if (m != 0) .{ .ctx = e, .add = servePocket, .layers = m } else null, .loop = e.loop };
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
                return e.newSeqOn(cap, if (test_pages > 0) try pages.testPages(e.gpa, e.driver, e.stream.*, cap, test_pages) else null);
            }
            /// A fresh cache whose attention caches are `given` pages (owned by the cache from here), else contiguous.
            pub fn newSeqOn(e: *Engine, cap: usize, given: ?pages.Paged) !Seq {
                var paged = given;
                errdefer if (paged) |*p| p.deinit(e.gpa);
                e.round_graph.clear();
                if (cap == 0 or cap > max_tokens) return error.UnexpectedTensor;
                _ = try seqBytesPaged(cap, if (paged) |p| p.tokens else 0, e.heads);
                var seq: Seq = .{
                    .gen = @import("cuda_window_graph.zig").NS(S).nextGen(),
                    .stream = e.stream.*,
                    .heads = e.heads,
                    .paged = paged,
                    .conv = &.{},
                    .state = &.{},
                    .kc = &.{},
                    .vc = &.{},
                    .ikc = &.{},
                    .pooled = &.{},
                    .qsa_int8 = paged == null and e.batch_k.qsa_int8 != null,
                    .tail = .{ .d = e.driver, .ptr = 0, .len = 0 },
                    .history = .{ e.eos, e.eos },
                    .fed = 0,
                    .logits = &.{},
                    .cap = cap,
                };
                paged = null; // seq owns the pages from here
                // One rollback owns every published array, and drains before releasing any destination.
                errdefer seq.deinit(e.gpa);
                seq.logits = try e.gpa.alloc(u8, vocab * 2);
                seq.conv = try zeros(e.gpa, e.driver, e.stream.*, linear_n + loop_state.slotsOf(e.loop)[0], sizes.convBytes(e.heads), &.{});
                seq.state = try zeros(e.gpa, e.driver, e.stream.*, linear_n + loop_state.slotsOf(e.loop)[0], sizes.stateBytes(e.heads), &.{});
                // TF_CUDA_CARVEOUT: a contiguous cache's first planes in the carveout while no other cache holds it
                if (seq.paged == null) if (e.carve) |c| try c.take(&seq.carved, cap);
                seq.kc = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .key) else try buffers(e.gpa, e.driver, attn_n + loop_state.slotsOf(e.loop)[1], sizes.kvBytes(cap, e.heads), seq.carved.of(.key));
                seq.vc = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .value) else try buffers(e.gpa, e.driver, attn_n + loop_state.slotsOf(e.loop)[1], sizes.kvBytes(cap, e.heads), seq.carved.of(.value));
                seq.ikc = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .index) else try buffers(e.gpa, e.driver, attn_n + loop_state.slotsOf(e.loop)[1], sizes.indexBytes(cap), seq.carved.of(.index));
                seq.pooled = if (seq.paged) |*p| try p.views(e.gpa, e.driver, .pooled) else try buffers(e.gpa, e.driver, attn_n + loop_state.slotsOf(e.loop)[1], sizes.pooledBytesFor(cap, seq.qsa_int8), seq.carved.of(.pooled));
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
                try @import("cuda_qsa_int8.zig").NS(S).reserve(e, batch.scoreStride(cap));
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

            /// The pass's rows as admitted: the scratch's own capacity.
            pub fn admittedRows(e: *Engine) usize {
                return if (e.batch_s) |*bs| bs.cap else 0;
            }

            /// Scratch for chunks of `rows` rows, reallocated only to grow.
            pub fn reserve(e: *Engine, rows: usize) !*batch.Scratch {
                var cap = rows;
                if (e.batch_s) |*bs| {
                    if (@import("cuda_scratch_sizes.zig").NS(S).fits(bs.cap, bs.hc_part_bytes, rows, e.keep_rows)) return bs;
                    cap = @max(rows, bs.cap); // a trainer's kept rows grow hc_part, never the rows
                    try e.complete();
                    e.round_graph.clear();
                    e.graphs.clear(e.gpa);
                    bs.free(e.gpa);
                    e.batch_s = null;
                }
                // head_local: the draft head's lanes on one GPU, a pass's rows split
                const parts = @import("cuda_batch_state.zig").NS(S);
                const z: parts.Sizes = .{ .head_rows = if (e.collective != null) @max(cap, parts.head_rows_one) else parts.head_rows_one, .lane_reduce = !e.batch_k.native_lane.clusters, .slots = e.widths.slots(), .shared = e.widths.shared, .tail = @import("cuda_blockfp8_load.zig").tailRows(e.layers[0..e.n_layers]), .keep_rows = e.keep_rows, .exl3 = e.batch_k.exl3 != null, .exl3_prompt = parts.allExl3Prompt(e.batch_k.exl3 != null, e.layers[0..e.n_layers]), .tp = if (e.collective) |c| c.world else 1 };
                e.batch_s = try batch.Scratch.alloc(e.gpa, e.driver, e.stream.*, cap, z);
                return &e.batch_s.?;
            }
            /// The batched pass over `ids` from `seq.fed` in chunks.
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
                    .ahead = &e.ahead,
                    .prof = if (e.prof) |*p| p else null,
                };
                if (e.prof == null and try @import("cuda_prompt_windows.zig").NS(S).forwardGraph(e, Tri, &p, seq, ids, hooks)) return;
                if (hooks.tail) |t| try t.first(e.stream.*);
                var at: usize = 0;
                while (at < ids.len) {
                    const n = @min(s.cap, ids.len - at);
                    const last = at + n == ids.len;
                    // Borrows immutable ids and post-init ngram readers until defer ahead.join() runs each iteration.
                    var ahead = e.ngram.warmAsync(ids, at + n, @min(ids.len, at + n + s.cap));
                    defer ahead.join();
                    p.hooks.logits = if (last) hooks.logits else .none;
                    p.hooks.streams = if (hooks.streams != 0 and hooks.stream_rows.bases.len == 0) hooks.streams + at * wide * 2 else hooks.streams;
                    p.hooks.stream_rows.from = hooks.stream_rows.from + @as(u32, @intCast(at));
                    p.hooks.next = if (last) hooks.next else ids[at + n ..][0..@min(s.cap, ids.len - at - n)];
                    p.hooks.taps.dst = if (hooks.taps.dst != 0) hooks.taps.dst + at * @as(usize, hooks.taps.count) * dims * 2 else 0;
                    try p.chunk(ids[at..][0..n], seq.fed + at, if (last and hooks.logits != .none and hooks.host_logits) seq.logits else null);
                    at += n;
                }
                if (hooks.tail) |t| try t.last(e.stream.*, s.ple_nrow);
                if (hooks.logits == .none) try e.complete();
                seq.fed += ids.len;
            }
            /// A stream's window in a shared pass and the pass over several (cuda_prompt_windows.zig).
            pub const Window = @import("cuda_prompt_windows.zig").NS(S).Window;
            pub const windows = @import("cuda_prompt_windows.zig").NS(S).windows;
            pub const windowsBest = @import("cuda_prompt_windows.zig").NS(S).windowsBest;
            pub const windowsWithTaps = @import("cuda_prompt_windows.zig").NS(S).windowsWithTaps;
            pub const windowsWithTapsBest = @import("cuda_prompt_windows.zig").NS(S).windowsWithTapsBest;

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
                // an untaught stream's row reads no pocket: a round of them leaves it out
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
                    .prof = if (e.prof) |*p| p else null,
                };
                const has_media = for (seqs) |q| {
                    if (q.media != null) break true;
                } else false;
                if (e.prof == null and e.collective != null and round_graph.enabled() and !has_media and e.layers[0].dense_cut == null) {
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
            media: ?@import("cuda_media.zig").NS(S).State = null,
            rank_id: u64 = 0,
            gen: u64 = 0, // its graphs' keys (cuda_window_graph.nextGen): unique among the engine's sequences
            /// The heads its DeltaNet states and KV caches hold.
            heads: Heads = .full,
            conv: []cuda.DeviceBuffer,
            state: []cuda.DeviceBuffer,
            kc: []cuda.DeviceBuffer,
            vc: []cuda.DeviceBuffer,
            ikc: []cuda.DeviceBuffer,
            pooled: []cuda.DeviceBuffer,
            /// kc, vc, ikc and pooled as borrowed views of page 0.
            paged: ?pages.Paged = null,
            /// The first of kc, vc, ikc and pooled when they are the carveout's planes, given back at deinit.
            carved: carveout.Carved = .{},
            tail: cuda.DeviceBuffer,
            history: [2]i64,
            fed: usize,
            logits: []u8,
            cap: usize,
            /// The model as shipped: no learned neuron acts on its rows (a lesson writer's and its judge's reads).
            untaught: bool = false,
            qsa_int8: bool = false,

            /// The caches a batched pass reads and leaves; `scores` the engine's block scores (Engine.reserveScores).
            pub fn view(s: *Seq, scores: u64) batch.SeqState {
                return .{ .gen = s.gen, .media = if (s.media) |*m| m.view() else null, .conv = s.conv, .state = s.state, .kc = s.kc, .vc = s.vc, .ikc = s.ikc, .pooled = s.pooled, .tail = s.tail, .history = &s.history, .cap = s.cap, .scores = scores, .pg = s.pg(), .qsa_int8 = s.qsa_int8 };
            }

            /// The attention kernels' page argument (zero: contiguous caches).
            pub fn pg(s: *const Seq) @import("cuda_glue.zig").NS(S).Pg {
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
                s.carved.give(); // freeBufs leaves borrowed planes alone; the drain above has run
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

        pub const parseChunk = chunks.parseChunk;
        pub const chunkRows = chunks.chunkRows;

        test {
            _ = @import("cuda_prompt_index_test.zig").NS(S);
            _ = @import("cuda_head_screen.zig").NS(S);
            _ = @import("cuda_sequence_completion_test.zig").NS(S);
            _ = @import("cuda_prompt_alloc.zig");
            _ = @import("cuda_prompt_test.zig").NS(S);
            _ = chunks;
            _ = sizes;
        }
    };
}
