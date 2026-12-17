//! External DFlash2 block-diffusion drafter for Ling-3.1/3.2 on Apple Silicon Metal 4.
//! Reuses TensorFold's fused Q8 layer projections, Metal 4 NAX Q6 fused lm_head+topk,
//! bidirectional GQA block attention, grouped dynamic conv, and CandidateSelector walk.
const std = @import("std");
const mtl = @import("metal");
const st = @import("safetensors");
const lanes = @import("lanes");
const sources = @import("ling_sources");
const dc = @import("native_dflash2_config.zig");
const backend = @import("native_backend.zig");
const Metal = backend.Metal;
const snapshot = @import("native_snapshot.zig");
const round = @import("native_round.zig");

const dr = lanes.drafter;
const A = std.mem.Allocator;

const absorb_rows: usize = 256;
const max_batch: usize = 8;
const default_snap_rows: u32 = 1024;
const coupled_top_p_slack: f64 = 0.03;
const default_gumbel_alpha: f64 = 0.50;
const q8_head_chunks: u32 = 240;
// Must satisfy chunks * topk <= 4096 for qwen4_df_topk_p2 (256 threads * 16 local slots).
const nax_head_chunks: u32 = 256;
const max_head_chunks: u32 = 256;

const df_names = [_][:0]const u8{
    "qwen4_df_tap",  "qwen4_df_norm", "qwen4_df_conv_norm", "qwen4_df_norm16",  "qwen4_df_prep",
    "qwen4_df_conv", "qwen4_df_attn", "qwen4_df_attn_2h2r", "qwen4_df_topk_p2", "qwen4_df_walk",
};
const DfKernel = enum { tap, norm, conv_norm, norm16, prep, conv, attn, attn_2h2r, topk_p2, walk };

const q_names = [_][:0]const u8{
    "qwen4_df_quant_q8",     "qwen4_df_q8_gemv_r1",   "qwen4_df_q8_gemv_r4",   "qwen4_df_q8_gemv_r8",
    "qwen4_df_q8_ksplit_r1", "qwen4_df_q8_ksplit_r4", "qwen4_df_q8_ksplit_r8", "qwen4_df_q8_gu_silu_r8",
    "qwen4_df_q8_head_topk",
};
const QKernel = enum { quant_q8, q8_r1, q8_r4, q8_r8, q8_ks_r1, q8_ks_r4, q8_ks_r8, q8_gu_silu_r8, q8_head_topk };

const scratch_fields = [_][]const u8{
    "tap_in", "fcx",  "hctx", "kv",  "resid", "x",  "xc", "dyn", "qkv",
    "q",      "attn", "y",    "act", "hid",   "tv", "ti", "uv",  "ui",
    "seq",    "xh",
};

const QuantArgs = extern struct { n: u32, k: u32 };
const QArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32, col_off: u32, pad0: u32 };
const HeadTopkArgs = extern struct { rows: u32, n: u32, k: u32, chunks: u32, top: u32, pad0: u32 };
const NormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
const ConvNormArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, taps: u32, eps: f32 };
const PrepArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, pos0: u32, stride: u32, q_off: u32, k_off: u32, v_off: u32, ring: u32, eps: f32 };
const ConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32, taps: u32 };
const AttnArgs = extern struct { rows: u32, pos0: u32, heads: u32, kv_heads: u32, hi: u32, window: u32, ring: u32, floor: u32, causal: u32, scale: f32 };
const TopkP2Args = extern struct { rows: u32, n: u32, k: u32 };
const WalkArgs = extern struct { slots: u32, rank: u32, top: u32, stride: u32, vocab: u32 };

const default_prior = [_]f64{ 0.81, 0.67, 0.55, 0.50, 0.43, 0.37, 0.30, 0.24, 0.18, 0.14, 0.10, 0.08, 0.06, 0.04, 0.03 };

const QMat = struct { wq: mtl.Buffer, sc: mtl.Buffer, whi: ?mtl.Buffer = null, is_q4: bool = false };
const Conv = struct { base: mtl.Buffer, proj: QMat };
const LayerW = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    q_norm: mtl.Buffer,
    k_norm: mtl.Buffer,
    q: QMat,
    k: QMat,
    v: QMat,
    o: QMat,
    gate: QMat,
    up: QMat,
    down: QMat,
    attn_conv: Conv,
    mlp_conv: Conv,
};

const NaxPipes = struct {
    bf16_to_f16: mtl.Pipeline,
    quant: mtl.Pipeline,
    head_topk: mtl.Pipeline,

    fn load(device: mtl.Device) ?NaxPipes {
        if (!device.tensorUnits()) return null;
        const lib = mtl.Library.fromSourceNoLog(device, sources.dflash2_q6_nax, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise }) catch return null;
        defer lib.deinit();
        const bf16_to_f16 = mtl.Pipeline.initOptional(device, lib, "qwen4_df_bf16_to_f16", false) catch return null;
        errdefer bf16_to_f16.deinit();
        const quant = mtl.Pipeline.initOptional(device, lib, "qwen4_df_quant_q6_nax", false) catch return null;
        errdefer quant.deinit();
        const head_topk = mtl.Pipeline.initOptional(device, lib, "qwen4_df_q6_nax_head_topk", false) catch return null;
        if (bf16_to_f16.maxThreads() < 256 or quant.maxThreads() < 32 or head_topk.maxThreads() < 128) {
            head_topk.deinit();
            return null;
        }
        return .{ .bf16_to_f16 = bf16_to_f16, .quant = quant, .head_topk = head_topk };
    }

    fn deinit(p: *NaxPipes) void {
        p.head_topk.deinit();
        p.quant.deinit();
        p.bf16_to_f16.deinit();
    }
};

const ShardReader = struct {
    arena: std.heap.ArenaAllocator,
    map: mtl.MappedFile,
    data_off: usize,
    entries: std.StringHashMapUnmanaged(st.Entry) = .empty,

    fn open(gpa: A, dir: []const u8) !ShardReader {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const path = try std.fs.path.joinZ(a, &.{ dir, "model.safetensors" });
        const map = try mtl.MappedFile.open(path);
        errdefer map.deinit();
        if (map.size < 8) return error.BadSafetensors;
        const hlen = try st.headerSize(std.mem.readInt(u64, map.bytes[0..8], .little), map.size);
        const data_off = 8 + hlen;
        const parsed = try st.parseHeader(a, map.bytes[8..data_off], map.size - data_off);
        var entries: std.StringHashMapUnmanaged(st.Entry) = .empty;
        try entries.ensureTotalCapacity(a, @intCast(parsed.count()));
        for (parsed.keys(), parsed.values()) |k, v| entries.putAssumeCapacity(k, v);
        return .{ .arena = arena, .map = map, .data_off = data_off, .entries = entries };
    }

    fn deinit(r: *ShardReader) void {
        r.map.deinit();
        r.arena.deinit();
    }

    fn getBf16(r: *const ShardReader, name: []const u8, dims: []const usize) ![]const u8 {
        const e = r.entries.get(name) orelse {
            std.log.err("ling-dflash2: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        if (e.dtype != .bf16 or e.rank != dims.len) {
            std.log.err("ling-dflash2: bad dtype/rank for {s} (rank={d}, want={d})", .{ name, e.rank, dims.len });
            return error.BadTensorShape;
        }
        var elems: usize = 1;
        for (e.shape[0..e.rank], dims) |got, want| {
            if (got != want) {
                std.log.err("ling-dflash2: bad shape for {s} (got {d}, want {d})", .{ name, got, want });
                return error.BadTensorShape;
            }
            elems *= want;
        }
        const bytes = r.map.bytes[r.data_off + e.begin .. r.data_off + e.end];
        if (bytes.len != elems * 2) return error.BadTensorShape;
        return bytes;
    }
};

const Lane = struct {
    k: [dc.max_layers]mtl.Buffer = undefined,
    v: [dc.max_layers]mtl.Buffer = undefined,
    from: u64 = 0,
    end: u64 = 0,
    held: [dc.max_block]u32 = @splat(0),
    probs: [dc.max_block]f32 = @splat(0),
    held_len: u32 = 0,
    sampled: bool = false,
    owner: ?*lanes.Stream = null,
    restored_for: ?*lanes.Stream = null,
};

const BufRef = struct {
    buf: mtl.Buffer,
    off: usize = 0,
};

fn configuredSnapRows(window: u32) u32 {
    if (std.c.getenv("TF_LING_DFLASH_SNAP_ROWS")) |raw| {
        if (std.fmt.parseInt(u32, std.mem.span(raw), 10)) |v| return @min(v, window) else |_| {}
    }
    return @min(default_snap_rows, window);
}

fn configuredGumbelAlpha() f64 {
    if (std.c.getenv("TF_LING_DFLASH_GUMBEL_ALPHA")) |raw| {
        if (std.fmt.parseFloat(f64, std.mem.span(raw))) |v| {
            if (std.math.isFinite(v)) return std.math.clamp(v, 0.0, 2.0);
        } else |_| {}
    }
    return default_gumbel_alpha;
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub const Drafter = struct {
    a: A,
    m: *Metal,
    c: dc.Config,
    batch_cap: usize = 1,
    snap_rows: u32 = default_snap_rows,
    gumbel_alpha: f64 = default_gumbel_alpha,
    confidence_floor: ?f64 = null,
    mask_embed_f32: []f32 = &.{},

    df_pipes: [df_names.len]mtl.Pipeline = undefined,
    df_pipes_made: usize = 0,
    q_pipes: [q_names.len]mtl.Pipeline = undefined,
    q_pipes_made: usize = 0,
    nax: ?NaxPipes = null,

    fc: QMat = undefined,
    head: QMat = undefined,
    hidden_norm: mtl.Buffer = undefined,
    norm: mtl.Buffer = undefined,
    hproj: mtl.Buffer = undefined,
    pred: mtl.Buffer = undefined,
    succ: mtl.Buffer = undefined,
    inv_freq: mtl.Buffer = undefined,
    layers: [dc.max_layers]LayerW = undefined,
    allocs: std.ArrayList(mtl.Buffer) = .empty,

    s: [scratch_fields.len]mtl.Buffer = undefined,
    s_made: usize = 0,
    lanes: []Lane = &.{},
    lanes_made: usize = 0,
    resident: ?mtl.ResidencySet = null,

    step_ms: f64 = 0.4,
    window_costs: [dc.max_block]lanes.config.Cost = undefined,
    window_costs_len: usize = 0,

    pub fn load(a: A, io: std.Io, m: *Metal, dir: []const u8, confidence_floor: ?f64, problem: *[]const u8) !*Drafter {
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(cfg_path);
        const cfg_text = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 20)) catch {
            problem.* = "Ling DFlash2: could not read drafter config.json";
            return error.BadDraftConfig;
        };
        defer a.free(cfg_text);
        const c = dc.parse(a, cfg_text, &m.graph.c) catch |err| {
            problem.* = switch (err) {
                error.DraftForAnotherTarget => "Ling DFlash2: drafter targets a different model geometry",
                else => "Ling DFlash2: unsupported drafter config.json",
            };
            return err;
        };

        var reader = ShardReader.open(a, dir) catch |err| {
            problem.* = "Ling DFlash2: failed to open drafter model.safetensors";
            return err;
        };
        defer reader.deinit();

        const batch_cap: usize = @max(@as(usize, 1), @min(m.slots.len, max_batch));
        const snap_rows: u32 = configuredSnapRows(c.window);
        const gumbel_alpha: f64 = configuredGumbelAlpha();
        const d = try a.create(Drafter);
        d.* = .{
            .a = a,
            .m = m,
            .c = c,
            .batch_cap = batch_cap,
            .snap_rows = snap_rows,
            .gumbel_alpha = gumbel_alpha,
            .confidence_floor = confidence_floor,
        };
        errdefer d.deinit();

        const h: usize = c.hidden;
        d.mask_embed_f32 = try a.alloc(f32, h);
        const emb_slice = m.graph.embed.slice(u16, @as(usize, c.vocab) * h);
        const mask_row = emb_slice[@as(usize, c.mask) * h ..][0..h];
        for (mask_row, d.mask_embed_f32) |bf, *dst| dst.* = @bitCast(@as(u32, bf) << 16);

        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        // Compile DFlash2 kernels.
        {
            const opts: mtl.CompileOptions = .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise };
            const lib_df = try mtl.Library.fromSource(m.device, sources.dflash2, opts);
            defer lib_df.deinit();
            for (df_names, 0..) |name, i| {
                d.df_pipes[i] = try mtl.Pipeline.init(m.device, lib_df, name, false);
                d.df_pipes_made += 1;
            }
            const lib_q8 = try mtl.Library.fromSource(m.device, sources.dflash2_q8, opts);
            defer lib_q8.deinit();
            for (q_names, 0..) |name, i| {
                d.q_pipes[i] = try mtl.Pipeline.init(m.device, lib_q8, name, false);
                d.q_pipes_made += 1;
            }
            d.nax = NaxPipes.load(m.device);
        }

        // Precompute RoPE inverse frequencies.
        var freqs: [dc.head_dim / 2]f32 = undefined;
        for (&freqs, 0..) |*f, i| {
            const exp_val = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(dc.head_dim));
            f.* = @floatCast(1.0 / std.math.pow(f64, c.theta, exp_val));
        }
        d.inv_freq = try d.uploadBytes(std.mem.sliceAsBytes(&freqs), &d.allocs);

        const qw: usize = c.qWidth();
        const kvw: usize = c.kvWidth();
        const ffn: usize = c.intermediate;
        const dyn: usize = c.dynWidth();

        d.hidden_norm = try d.uploadTensor(&reader, &d.allocs, "hidden_norm.weight", &.{h});
        d.norm = try d.uploadTensor(&reader, &d.allocs, "norm.weight", &.{h});
        d.hproj = try d.uploadTensor(&reader, &d.allocs, "candidate_selector.hidden_projection.weight", &.{ c.rank, h });
        d.pred = try d.uploadTensor(&reader, &d.allocs, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank });
        d.succ = try d.uploadTensor(&reader, &d.allocs, "candidate_selector.successor_codebook", &.{ c.vocab, c.rank });

        // Stage BF16 matrices, quantize to Q8 (and Q6 NAX for draft lm_head) on GPU, then free staging.
        var staging: std.ArrayList(mtl.Buffer) = .empty;
        defer {
            for (staging.items) |b| b.deinit();
            staging.deinit(a);
        }
        const fc_bf16 = try d.uploadTensor(&reader, &staging, "fc.weight", &.{ h, c.tapWidth() });
        const LayerStage = struct { q: mtl.Buffer, k: mtl.Buffer, v: mtl.Buffer, o: mtl.Buffer, gate: mtl.Buffer, up: mtl.Buffer, down: mtl.Buffer, ac_p: mtl.Buffer, mc_p: mtl.Buffer };
        var l_stage: [dc.max_layers]LayerStage = undefined;
        var nb: [96]u8 = undefined;
        for (0..c.layers) |i| {
            d.layers[i] = .{
                .in_norm = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "input_layernorm.weight", &.{h}),
                .post_norm = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "post_attention_layernorm.weight", &.{h}),
                .q_norm = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "self_attn.q_norm.weight", &.{c.head_dim}),
                .k_norm = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "self_attn.k_norm.weight", &.{c.head_dim}),
                .q = undefined,
                .k = undefined,
                .v = undefined,
                .o = undefined,
                .gate = undefined,
                .up = undefined,
                .down = undefined,
                .attn_conv = .{
                    .base = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "attention_conv.base_kernel", &.{ 2, c.conv, h }),
                    .proj = undefined,
                },
                .mlp_conv = .{
                    .base = try d.uploadLayerTensor(&reader, &d.allocs, &nb, i, "mlp_conv.base_kernel", &.{ 2, c.conv, h }),
                    .proj = undefined,
                },
            };
            l_stage[i] = .{
                .q = try d.uploadLayerTensor(&reader, &staging, &nb, i, "self_attn.q_proj.weight", &.{ qw, h }),
                .k = try d.uploadLayerTensor(&reader, &staging, &nb, i, "self_attn.k_proj.weight", &.{ kvw, h }),
                .v = try d.uploadLayerTensor(&reader, &staging, &nb, i, "self_attn.v_proj.weight", &.{ kvw, h }),
                .o = try d.uploadLayerTensor(&reader, &staging, &nb, i, "self_attn.o_proj.weight", &.{ h, qw }),
                .gate = try d.uploadLayerTensor(&reader, &staging, &nb, i, "mlp.gate_proj.weight", &.{ ffn, h }),
                .up = try d.uploadLayerTensor(&reader, &staging, &nb, i, "mlp.up_proj.weight", &.{ ffn, h }),
                .down = try d.uploadLayerTensor(&reader, &staging, &nb, i, "mlp.down_proj.weight", &.{ h, ffn }),
                .ac_p = try d.uploadLayerTensor(&reader, &staging, &nb, i, "attention_conv.kernel_projection.weight", &.{ dyn, h }),
                .mc_p = try d.uploadLayerTensor(&reader, &staging, &nb, i, "mlp_conv.kernel_projection.weight", &.{ dyn, h }),
            };
        }

        {
            const cb = m.queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            const qp8 = d.qPipe(.quant_q8);
            const qp6 = if (d.nax) |n| n.quant else null;
            const use_q4 = std.c.getenv("TF_LING_DFLASH_Q8") == null;
            const use_q4_fc = use_q4 and std.c.getenv("TF_LING_DFLASH_Q8_FC") == null;
            const use_q4_attn = use_q4 and std.c.getenv("TF_LING_DFLASH_Q8_ATTN") == null;
            d.fc = if (use_q4_fc)
                try d.quantizeQ4g64(enc, fc_bf16, c.hidden, c.tapWidth())
            else
                try d.quantizeQ8(enc, qp8, fc_bf16, c.hidden, c.tapWidth());
            d.head = try d.quantizeHead(enc, qp6, qp8, m.graph.lm_head.bf16, c.vocab, c.hidden);
            for (0..c.layers) |i| {
                const s = l_stage[i];
                if (use_q4_attn) {
                    d.layers[i].q = try d.quantizeQ4g64(enc, s.q, c.qWidth(), c.hidden);
                    d.layers[i].k = try d.quantizeQ4g64(enc, s.k, c.kvWidth(), c.hidden);
                    d.layers[i].v = try d.quantizeQ4g64(enc, s.v, c.kvWidth(), c.hidden);
                    d.layers[i].o = try d.quantizeQ4g64(enc, s.o, c.hidden, c.qWidth());
                } else {
                    d.layers[i].q = try d.quantizeQ8(enc, qp8, s.q, c.qWidth(), c.hidden);
                    d.layers[i].k = try d.quantizeQ8(enc, qp8, s.k, c.kvWidth(), c.hidden);
                    d.layers[i].v = try d.quantizeQ8(enc, qp8, s.v, c.kvWidth(), c.hidden);
                    d.layers[i].o = try d.quantizeQ8(enc, qp8, s.o, c.hidden, c.qWidth());
                }
                if (use_q4) {
                    d.layers[i].gate = try d.quantizeQ4g64(enc, s.gate, c.intermediate, c.hidden);
                    d.layers[i].up = try d.quantizeQ4g64(enc, s.up, c.intermediate, c.hidden);
                    d.layers[i].down = try d.quantizeQ4g64(enc, s.down, c.hidden, c.intermediate);
                } else {
                    d.layers[i].gate = try d.quantizeQ8(enc, qp8, s.gate, c.intermediate, c.hidden);
                    d.layers[i].up = try d.quantizeQ8(enc, qp8, s.up, c.intermediate, c.hidden);
                    d.layers[i].down = try d.quantizeQ8(enc, qp8, s.down, c.hidden, c.intermediate);
                }
                d.layers[i].attn_conv.proj = try d.quantizeQ8(enc, qp8, s.ac_p, c.dynWidth(), c.hidden);
                d.layers[i].mlp_conv.proj = try d.quantizeQ8(enc, qp8, s.mc_p, c.dynWidth(), c.hidden);
            }
            enc.barrier();
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.LingGpuFailed;
        }

        // Scratch & per-slot ring KV caches.
        const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        for (scratchSizes(&c, batch_cap), 0..) |sz, i| {
            d.s[i] = try m.device.buffer(@max(sz, 16), buf_opts);
            d.s_made += 1;
        }
        d.lanes = try a.alloc(Lane, m.slots.len);
        const kv_bytes: usize = @as(usize, c.ring()) * c.kvWidth() * 2;
        for (d.lanes) |*l| {
            l.* = .{};
            var made: usize = 0;
            errdefer for (0..made) |i| {
                l.k[i].deinit();
                l.v[i].deinit();
            };
            for (0..c.layers) |i| {
                l.k[i] = try m.device.buffer(kv_bytes, buf_opts);
                l.v[i] = m.device.buffer(kv_bytes, buf_opts) catch |err| {
                    l.k[i].deinit();
                    return err;
                };
                made += 1;
            }
            d.lanes_made += 1;
        }

        // Wire all DFlash2 buffers into a dedicated residency set on m.queue.
        {
            const total_bufs = d.allocs.items.len + d.s_made + d.lanes_made * c.layers * 2;
            const res = try m.device.residencySet(total_bufs);
            errdefer res.deinit();
            for (d.allocs.items) |b| res.add(b);
            for (d.s[0..d.s_made]) |b| res.add(b);
            for (d.lanes[0..d.lanes_made]) |l| {
                for (0..c.layers) |i| {
                    res.add(l.k[i]);
                    res.add(l.v[i]);
                }
            }
            res.commit();
            res.requestResidency();
            m.queue.addResidencySet(res);
            d.resident = res;
            m.addKeepaliveSet(res);
        }

        // Enable target hidden-state tap capture at c.tapIds() with exact reach and snapshot tail.
        try m.enableTapsWithReach(c.tapIds(), d.dfPipe(.tap), c.window + c.block, snap_rows);
        if (snap_rows > 0) {
            m.draft_snap = .{
                .ptr = d,
                .bound = snapBoundFn,
                .save = snapSaveFn,
                .restore = snapRestoreFn,
            };
        }

        try d.warm();
        std.log.info("ling-dflash2: loaded {d}L block={d} window={d} snap_rows={d} batch_cap={d} gumbel_alpha={d:.2} q4_fc={} q4_attn={} q4_mlp={} taps={any} nax_head={} block_ms={d:.2} step_ms={d:.3}", .{
            d.c.layers, d.c.block, d.c.window, d.snap_rows, d.batch_cap, d.gumbel_alpha, d.fc.is_q4, d.layers[0].q.is_q4, d.layers[0].gate.is_q4, d.c.tapIds(), d.usesNax(), d.step_ms * @as(f64, @floatFromInt(d.c.depth())), d.step_ms,
        });
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        if (d.m.draft_snap) |ds| if (ds.ptr == @as(*anyopaque, d)) {
            d.m.draft_snap = null;
        };
        if (d.resident) |res| {
            d.m.queue.removeResidencySet(res);
            res.deinit();
            d.resident = null;
        }
        for (d.lanes[0..d.lanes_made]) |*l| {
            for (0..d.c.layers) |i| {
                l.k[i].deinit();
                l.v[i].deinit();
            }
        }
        if (d.lanes.len > 0) d.a.free(d.lanes);
        for (d.s[0..d.s_made]) |b| b.deinit();
        for (d.allocs.items) |b| b.deinit();
        d.allocs.deinit(d.a);
        if (d.nax) |*n| n.deinit();
        for (d.q_pipes[0..d.q_pipes_made]) |p| p.deinit();
        for (d.df_pipes[0..d.df_pipes_made]) |p| p.deinit();
        if (d.mask_embed_f32.len > 0) d.a.free(d.mask_embed_f32);
        d.a.destroy(d);
    }

    fn uploadBytes(d: *Drafter, bytes: []const u8, list: *std.ArrayList(mtl.Buffer)) !mtl.Buffer {
        const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const b = try d.m.device.buffer(@max(bytes.len, 16), buf_opts);
        errdefer b.deinit();
        @memcpy(b.slice(u8, bytes.len), bytes);
        try list.append(d.a, b);
        return b;
    }

    fn uploadTensor(d: *Drafter, r: *const ShardReader, list: *std.ArrayList(mtl.Buffer), name: []const u8, dims: []const usize) !mtl.Buffer {
        const bytes = try r.getBf16(name, dims);
        return d.uploadBytes(bytes, list);
    }

    fn uploadLayerTensor(d: *Drafter, r: *const ShardReader, list: *std.ArrayList(mtl.Buffer), tmp: []u8, idx: usize, tail: []const u8, dims: []const usize) !mtl.Buffer {
        const name = try std.fmt.bufPrint(tmp, "layers.{d}.{s}", .{ idx, tail });
        return d.uploadTensor(r, list, name, dims);
    }

    fn quantizeQ4g64(d: *Drafter, enc: mtl.ComputeEncoder, src: mtl.Buffer, n: u32, k: u32) !QMat {
        const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const wq = try d.m.device.buffer((@as(usize, n) * k) / 2, buf_opts);
        errdefer wq.deinit();
        try d.allocs.append(d.a, wq);
        const sc = try d.m.device.buffer(@as(usize, n) * (@as(usize, k) / 64) * 4, buf_opts);
        errdefer sc.deinit();
        try d.allocs.append(d.a, sc);
        d.m.k.quantQ4g64(enc, .{ .buf = src }, .{ .buf = wq }, .{ .buf = sc }, n, k);
        return .{ .wq = wq, .sc = sc, .is_q4 = true };
    }

    fn quantizeQ8(d: *Drafter, enc: mtl.ComputeEncoder, qp: mtl.Pipeline, src: mtl.Buffer, n: u32, k: u32) !QMat {
        const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const wq = try d.m.device.buffer(@as(usize, n) * k, buf_opts);
        errdefer wq.deinit();
        try d.allocs.append(d.a, wq);
        const sc = try d.m.device.buffer(@as(usize, n) * (@as(usize, k) / 64) * 4, buf_opts);
        errdefer sc.deinit();
        try d.allocs.append(d.a, sc);
        const args: QuantArgs = .{ .n = n, .k = k };
        enc.setPipeline(qp);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(wq, 0, 1);
        enc.setBuffer(sc, 0, 2);
        enc.setBytes(std.mem.asBytes(&args), 3);
        enc.dispatchGroups(mtl.Size.of(k / 64, n, 1), mtl.Size.of(32, 1, 1));
        return .{ .wq = wq, .sc = sc };
    }

    fn quantizeHead(d: *Drafter, enc: mtl.ComputeEncoder, qp6: ?mtl.Pipeline, qp8: mtl.Pipeline, src: mtl.Buffer, n: u32, k: u32) !QMat {
        if (qp6) |p6| {
            const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
            const nt: usize = (@as(usize, n) + 31) / 32;
            const kg: usize = @as(usize, k) / 64;
            const wlo = try d.m.device.buffer(nt * kg * 64 * 16, buf_opts);
            errdefer wlo.deinit();
            try d.allocs.append(d.a, wlo);
            const whi = try d.m.device.buffer(nt * kg * 32 * 16, buf_opts);
            errdefer whi.deinit();
            try d.allocs.append(d.a, whi);
            const sc = try d.m.device.buffer(nt * kg * 8 * 8, buf_opts);
            errdefer sc.deinit();
            try d.allocs.append(d.a, sc);
            const args: QuantArgs = .{ .n = n, .k = k };
            enc.setPipeline(p6);
            enc.setBuffer(src, 0, 0);
            enc.setBuffer(wlo, 0, 1);
            enc.setBuffer(whi, 0, 2);
            enc.setBuffer(sc, 0, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(mtl.Size.of(kg, nt, 1), mtl.Size.of(32, 1, 1));
            return .{ .wq = wlo, .sc = sc, .whi = whi };
        }
        return d.quantizeQ8(enc, qp8, src, n, k);
    }

    fn scratchSizes(c: *const dc.Config, mb: usize) [scratch_fields.len]usize {
        const h: usize = c.hidden;
        const r: usize = mb * c.block;
        const slots: usize = mb * (c.block - 1);
        const qw: usize = c.qWidth();
        const kvw: usize = c.kvWidth();
        return .{
            absorb_rows * c.tapWidth() * 2,                   absorb_rows * h * 2,  absorb_rows * h * 2,
            @as(usize, c.layers) * absorb_rows * 2 * kvw * 2, r * h * 4,            r * h * 2,
            r * h * 2,                                        r * c.dynWidth() * 2, r * (qw + 2 * kvw) * 2,
            r * qw * 2,                                       r * qw * 2,           r * h * 2,
            r * c.intermediate * 2,                           slots * c.rank * 2,   slots * max_head_chunks * c.topk * 4,
            slots * max_head_chunks * c.topk * 4,             slots * c.topk * 4,   slots * c.topk * 4,
            mb * dc.max_block * 8,                            slots * h * 2,
        };
    }

    fn laneBytes(c: *const dc.Config) usize {
        return @as(usize, c.layers) * @as(usize, c.ring()) * c.kvWidth() * 2 * 2;
    }

    fn buf(d: *const Drafter, comptime name: []const u8) mtl.Buffer {
        inline for (scratch_fields, 0..) |f, i| if (comptime std.mem.eql(u8, f, name)) return d.s[i];
        @compileError("no ling dflash2 scratch buffer " ++ name);
    }
    fn dfPipe(d: *const Drafter, k: DfKernel) mtl.Pipeline {
        return d.df_pipes[@intFromEnum(k)];
    }
    fn qPipe(d: *const Drafter, k: QKernel) mtl.Pipeline {
        return d.q_pipes[@intFromEnum(k)];
    }
    fn usesNax(d: *const Drafter) bool {
        return d.nax != null and d.head.whi != null;
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{ .kind = "DFlash2", .ptr = d, .vtable = &vtable };
    }

    const vtable: dr.Drafter.VTable = .{
        .taps = tapsFn,
        .facts = factsFn,
        .open = openFn,
        .absorb = absorbFn,
        .hold = holdFn,
        .draft_round = draftRoundFn,
        .held = heldFn,
        .chances = chancesFn,
        .release = releaseFn,
    };

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }
    fn tapsFn(ptr: *anyopaque) []const u32 {
        return cast(ptr).c.tapIds();
    }
    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        return .{
            .depth = d.c.depth(),
            .step_ms = d.step_ms,
            .prior = default_prior[0..d.c.depth()],
            .fixed_block = true,
            .batched = d.batch_cap > 1,
            .plain_guard = false,
            .chances = true,
            .confidence_floor = d.confidence_floor,
            .slack = d.c.depth(),
            .copy_first = true,
            .prompt_reach = d.c.window + d.c.block - 1,
            .prefill_warm_last_row = true,
            .window_costs = d.window_costs[0..d.window_costs_len],
            .stream_bytes = laneBytes(&d.c),
        };
    }

    fn laneOf(d: *Drafter, s: *lanes.Stream) !struct { lane: *Lane, slot: u32 } {
        const slot = try d.m.find(s);
        return .{ .lane = &d.lanes[slot], .slot = slot };
    }

    fn openFn(ptr: *anyopaque, s: *lanes.Stream) !void {
        const x = try cast(ptr).laneOf(s);
        if (x.lane.restored_for == s and x.lane.owner == s) {
            x.lane.restored_for = null;
            x.lane.held_len = 0;
            x.lane.sampled = false;
            return;
        }
        x.lane.from = 0;
        x.lane.end = 0;
        x.lane.held_len = 0;
        x.lane.sampled = false;
        x.lane.owner = s;
        x.lane.restored_for = null;
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const d = cast(ptr);
        for (d.lanes[0..d.lanes_made]) |*l| {
            if (l.owner == s) l.owner = null;
            if (l.restored_for == s) l.restored_for = null;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *lanes.Stream, out: []const []u32) !void {
        const d = cast(ptr);
        for (streams, out) |s, o| {
            const x = try d.laneOf(s);
            if (o.len > x.lane.held_len) return error.LingFewerDrafts;
            @memcpy(o, x.lane.held[0..o.len]);
        }
    }

    fn chancesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) !bool {
        const d = cast(ptr);
        const x = try d.laneOf(s);
        if (x.lane.held_len == 0 or out.len > x.lane.held_len or (x.lane.sampled and !(x.lane.probs[0] > 0.0))) return false;
        var reach: f64 = 1.0;
        for (out, x.lane.probs[0..out.len]) |*o, p| {
            reach *= @as(f64, p);
            o.* = reach;
        }
        return true;
    }

    fn dispatch(enc: mtl.ComputeEncoder, p: mtl.Pipeline, bufs: []const ?mtl.Buffer, args_idx: usize, args: anytype, grid: [3]usize, tg: [3]usize, barrier: bool) void {
        enc.setPipeline(p);
        for (bufs, 0..) |mb, i| if (mb) |b| enc.setBuffer(b, 0, i);
        enc.setBytes(std.mem.asBytes(&args), args_idx);
        enc.dispatchGroups(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(tg[0], tg[1], tg[2]));
        if (barrier) enc.barrier();
    }

    fn dispatchOff(enc: mtl.ComputeEncoder, p: mtl.Pipeline, bufs: []const ?BufRef, args_idx: usize, args: anytype, grid: [3]usize, tg: [3]usize, barrier: bool) void {
        enc.setPipeline(p);
        for (bufs, 0..) |mb, i| if (mb) |b| enc.setBuffer(b.buf, b.off, i);
        enc.setBytes(std.mem.asBytes(&args), args_idx);
        enc.dispatchGroups(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(tg[0], tg[1], tg[2]));
        if (barrier) enc.barrier();
    }

    fn projectQ8(
        d: *const Drafter,
        enc: mtl.ComputeEncoder,
        mat: QMat,
        n: u32,
        k: u32,
        x: mtl.Buffer,
        x_off: usize,
        y: mtl.Buffer,
        y_off: usize,
        rows: usize,
        ldy: usize,
        col_off: usize,
        barrier: bool,
    ) void {
        if (mat.is_q4) {
            d.m.k.q4g64Proj(enc, .{ .buf = x, .off = x_off }, .{ .buf = mat.wq }, .{ .buf = mat.sc }, .{ .buf = y, .off = y_off }, .{
                .rows = @intCast(rows),
                .n = n,
                .k = k,
                .ldx = k,
                .ldy = @intCast(ldy),
                .col_off = @intCast(col_off),
            });
            if (barrier) enc.barrier();
            return;
        }
        const args: QArgs = .{ .rows = @intCast(rows), .n = n, .k = k, .ldy = @intCast(ldy), .col_off = @intCast(col_off), .pad0 = 0 };
        const use_ks = n <= 512;
        const p = if (use_ks)
            (if (rows == 1) d.qPipe(.q8_ks_r1) else if (rows <= 4) d.qPipe(.q8_ks_r4) else d.qPipe(.q8_ks_r8))
        else
            (if (rows == 1) d.qPipe(.q8_r1) else if (rows <= 4) d.qPipe(.q8_r4) else d.qPipe(.q8_r8));
        enc.setPipeline(p);
        enc.setBuffer(x, x_off, 0);
        enc.setBuffer(mat.wq, 0, 1);
        enc.setBuffer(mat.sc, 0, 2);
        enc.setBuffer(y, y_off, 3);
        enc.setBytes(std.mem.asBytes(&args), 4);
        if (use_ks) {
            enc.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(128, 1, 1));
        } else if (rows == 1) {
            enc.dispatchGroups(mtl.Size.of((@as(usize, n) + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
        } else {
            enc.dispatchGroups(mtl.Size.of((@as(usize, n) + 1) / 2, 1, 1), mtl.Size.of(64, 1, 1));
        }
        if (barrier) enc.barrier();
    }

    fn guSiluQ8(d: *const Drafter, enc: mtl.ComputeEncoder, gate: QMat, up_mat: QMat, n: u32, k: u32, x: mtl.Buffer, act: mtl.Buffer, rows: usize, barrier: bool) void {
        if (gate.is_q4 and up_mat.is_q4) {
            d.m.k.q4g64GuSwiglu(enc, .{ .buf = x }, .{ .buf = gate.wq }, .{ .buf = gate.sc }, .{ .buf = up_mat.wq }, .{ .buf = up_mat.sc }, .{ .buf = act }, .{
                .rows = @intCast(rows),
                .n = n,
                .k = k,
                .ldx = k,
                .ldy = n,
                .col_off = 0,
                .limit = 0.0,
            });
            if (barrier) enc.barrier();
            return;
        }
        const args: QArgs = .{ .rows = @intCast(rows), .n = n, .k = k, .ldy = n, .col_off = 0, .pad0 = 0 };
        enc.setPipeline(d.qPipe(.q8_gu_silu_r8));
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(gate.wq, 0, 1);
        enc.setBuffer(gate.sc, 0, 2);
        enc.setBuffer(up_mat.wq, 0, 3);
        enc.setBuffer(up_mat.sc, 0, 4);
        enc.setBuffer(act, 0, 5);
        enc.setBytes(std.mem.asBytes(&args), 6);
        enc.dispatchGroups(mtl.Size.of((@as(usize, n) + 1) / 2, 1, 1), mtl.Size.of(64, 1, 1));
        if (barrier) enc.barrier();
    }

    fn bf16ToF16(d: *const Drafter, enc: mtl.ComputeEncoder, src: mtl.Buffer, src_off: usize, dst: mtl.Buffer, dst_off: usize, count_elems: usize, barrier: bool) void {
        const count4: u32 = @intCast(count_elems >> 2);
        enc.setPipeline(d.nax.?.bf16_to_f16);
        enc.setBuffer(src, src_off, 0);
        enc.setBuffer(dst, dst_off, 1);
        enc.setBytes(std.mem.asBytes(&count4), 2);
        enc.dispatchGroups(mtl.Size.of((@as(usize, count4) + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
        if (barrier) enc.barrier();
    }

    fn headTopkQ(d: *const Drafter, enc: mtl.ComputeEncoder, n: u32, k: u32, x: mtl.Buffer, x_off: usize, xh: mtl.Buffer, xh_off: usize, vout: mtl.Buffer, vout_off: usize, iout: mtl.Buffer, iout_off: usize, rows: u32, chunks: u32, top: u32, barrier: bool) void {
        const args: HeadTopkArgs = .{ .rows = rows, .n = n, .k = k, .chunks = chunks, .top = top, .pad0 = 0 };
        if (d.head.whi) |whi| if (d.nax) |nax| {
            enc.setPipeline(nax.head_topk);
            enc.setBuffer(xh, xh_off, 0);
            enc.setBuffer(d.head.wq, 0, 1);
            enc.setBuffer(whi, 0, 2);
            enc.setBuffer(d.head.sc, 0, 3);
            enc.setBuffer(vout, vout_off, 4);
            enc.setBuffer(iout, iout_off, 5);
            enc.setBytes(std.mem.asBytes(&args), 6);
            enc.dispatchGroups(mtl.Size.of(chunks, 1, 1), mtl.Size.of(128, 1, 1));
            if (barrier) enc.barrier();
            return;
        };
        enc.setPipeline(d.qPipe(.q8_head_topk));
        enc.setBuffer(x, x_off, 0);
        enc.setBuffer(d.head.wq, 0, 1);
        enc.setBuffer(d.head.sc, 0, 2);
        enc.setBuffer(vout, vout_off, 3);
        enc.setBuffer(iout, iout_off, 4);
        enc.setBytes(std.mem.asBytes(&args), 5);
        enc.dispatchGroups(mtl.Size.of(chunks, 1, 1), mtl.Size.of(256, 1, 1));
        if (barrier) enc.barrier();
    }

    fn encodeAbsorbChunk(d: *Drafter, enc: mtl.ComputeEncoder, lane: *const Lane, src: mtl.Buffer, src_off: usize, p0: u64, rows: usize) void {
        const c = &d.c;
        const kvw = c.kvWidth();
        const layer_kv_bytes: usize = absorb_rows * 2 * @as(usize, kvw) * 2;
        d.projectQ8(enc, d.fc, c.hidden, c.tapWidth(), src, src_off, d.buf("fcx"), 0, rows, c.hidden, 0, true);
        const na: NormArgs = .{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = 0 };
        dispatch(enc, d.dfPipe(.norm16), &.{ d.buf("fcx"), d.hidden_norm, null, d.buf("hctx") }, 2, na, .{ rows, 1, 1 }, .{ 256, 1, 1 }, true);
        for (0..c.layers) |i| {
            const Lyr = &d.layers[i];
            const kv_off = i * layer_kv_bytes;
            d.projectQ8(enc, Lyr.k, kvw, c.hidden, d.buf("hctx"), 0, d.buf("kv"), kv_off, rows, 2 * kvw, 0, false);
            d.projectQ8(enc, Lyr.v, kvw, c.hidden, d.buf("hctx"), 0, d.buf("kv"), kv_off, rows, 2 * kvw, kvw, false);
        }
        enc.barrier();
        for (0..c.layers) |i| {
            const Lyr = &d.layers[i];
            const pa: PrepArgs = .{ .rows = @intCast(rows), .heads = 0, .kv_heads = c.kv_heads, .pos0 = @intCast(p0), .stride = 2 * kvw, .q_off = 0, .k_off = 0, .v_off = kvw, .ring = c.ring(), .eps = c.eps };
            enc.setPipeline(d.dfPipe(.prep));
            enc.setBuffer(d.buf("kv"), i * layer_kv_bytes, 0);
            enc.setBuffer(Lyr.q_norm, 0, 1);
            enc.setBuffer(Lyr.k_norm, 0, 2);
            enc.setBuffer(d.inv_freq, 0, 3);
            enc.setBytes(std.mem.asBytes(&pa), 4);
            enc.setBuffer(d.buf("q"), 0, 5);
            enc.setBuffer(lane.k[i], 0, 6);
            enc.setBuffer(lane.v[i], 0, 7);
            enc.dispatchGroups(mtl.Size.of(c.kv_heads, rows, 1), mtl.Size.of(32, 1, 1));
        }
        enc.barrier();
    }

    fn encodeAbsorbItem(d: *Drafter, cb: mtl.CommandBuffer, enc_ptr: *?mtl.ComputeEncoder, it: dr.Absorb) !void {
        if (!it.stream.drafts) return;
        if (it.rows != null) return error.LingTreeUnsupported;
        const c = &d.c;
        const x = try d.laneOf(it.stream);
        const n: usize = it.features.rows;
        if (n == 0) return;
        if (it.start > x.lane.end or x.lane.end == 0) x.lane.from = it.start;
        const end = it.start + n;
        const span: u64 = @as(u64, c.window) + c.block;
        const keep_from = if (it.prompt) @max(it.start, it.stream.prompt_len -| span) else it.start;
        if (keep_from > it.start) x.lane.from = @max(x.lane.from, keep_from);
        if (keep_from >= end) return;
        // Idempotent: if snapSave already absorbed a trailing suffix inside [keep_from, end), fill the
        // missing prefix once and skip the already-absorbed tail.
        if (it.prompt and x.lane.end > x.lane.from and keep_from < x.lane.from and x.lane.from <= end and x.lane.end <= end) {
            try d.encodeAbsorbRange(cb, enc_ptr, x.slot, x.lane, keep_from, x.lane.from);
            x.lane.from = keep_from;
        }
        var at: u64 = keep_from;
        if (it.prompt and x.lane.end > x.lane.from and x.lane.from <= keep_from and x.lane.end > keep_from and x.lane.end <= end) {
            at = x.lane.end;
        }
        if (at < end) try d.encodeAbsorbRange(cb, enc_ptr, x.slot, x.lane, at, end);
        x.lane.end = end;
        x.lane.held_len = 0;
        x.lane.sampled = false;
    }

    fn encodeAbsorbRange(d: *Drafter, cb: mtl.CommandBuffer, enc_ptr: *?mtl.ComputeEncoder, slot: u32, lane: *const Lane, start_pos: u64, end_pos: u64) !void {
        const c = &d.c;
        const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
        const ring: usize = d.m.tap_ring_rows;
        const taps_buf = d.m.slots[slot].taps orelse return error.LingFeatureRows;
        var at: u64 = start_pos;
        while (at < end_pos) {
            const r0 = try d.m.tapRow(slot, at);
            // Split across the ring wrap so we never mix an untracked blit encoder with compute on Metal 3.
            const take: usize = @intCast(@min(@min(absorb_rows, end_pos - at), ring - r0));
            _ = try d.m.tapRow(slot, at + take - 1);
            if (enc_ptr.* == null) enc_ptr.* = cb.compute(.concurrent);
            d.encodeAbsorbChunk(enc_ptr.*.?, lane, taps_buf, r0 * row_bytes, at, take);
            at += take;
        }
    }

    fn snapBoundFn(ptr: *anyopaque, at: u32) u64 {
        const d = cast(ptr);
        const keep: u64 = @min(at, d.snap_rows);
        return @as(u64, d.c.layers) * 2 * keep * d.c.kvWidth() * 2;
    }

    fn snapSaveFn(ptr: *anyopaque, slot: u32, at: u32) !?snapshot.DraftKvSnap {
        const d = cast(ptr);
        if (at == 0 or d.snap_rows == 0 or slot >= d.lanes_made) return null;
        const c = &d.c;
        const lane = &d.lanes[slot];
        const cur_stream = d.m.slots[slot].stream orelse return null;
        if (!cur_stream.drafts) return null;
        // step() triggers snapSave before Drafted.prefillStep calls openFn on a fresh stream.
        if (lane.owner != cur_stream) {
            lane.from = 0;
            lane.end = 0;
            lane.held_len = 0;
            lane.sampled = false;
            lane.owner = cur_stream;
            lane.restored_for = cur_stream;
        }
        const at_u64: u64 = at;
        const want_from: u64 = at_u64 -| d.snap_rows;
        var abs_from: u64 = want_from;
        if (lane.end > lane.from and lane.end <= at_u64 and lane.end > want_from) {
            abs_from = lane.end;
        }
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        if (abs_from < at_u64) {
            const sl = &d.m.slots[slot];
            if (sl.taps_end < at_u64 or sl.taps_start >= at_u64) return null;
            const avail_from = @max(abs_from, sl.taps_start);
            if (avail_from > lane.end or lane.end == lane.from) lane.from = avail_from;
            const cb = d.m.queue.commandBuffer();
            var enc: ?mtl.ComputeEncoder = null;
            errdefer if (enc) |e| e.end();
            try d.encodeAbsorbRange(cb, &enc, slot, lane, avail_from, at_u64);
            if (enc) |e| {
                e.end();
                enc = null;
            }
            try d.commitAndWait(cb);
            lane.end = at_u64;
        }
        const save_from = @max(want_from, lane.from);
        if (lane.end != at_u64 or lane.end <= save_from) return null;
        const keep: usize = @intCast(lane.end - save_from);
        const kvw: usize = c.kvWidth();
        const row_bytes: usize = kvw * 2;
        const ring: usize = c.ring();
        const data_len: usize = @as(usize, c.layers) * 2 * keep * row_bytes;
        const out_buf = try d.m.device.buffer(@max(data_len, 16), mtl.ResourceOptions.private);
        errdefer out_buf.deinit();
        const r0: usize = @intCast(save_from % ring);
        const first: usize = @min(keep, ring - r0);
        const cb = d.m.queue.commandBuffer();
        const bl = cb.blit();
        var dst_off: usize = 0;
        for (0..c.layers) |i| {
            for ([_]mtl.Buffer{ lane.k[i], lane.v[i] }) |src| {
                bl.copy(src, r0 * row_bytes, out_buf, dst_off, first * row_bytes);
                if (keep > first) bl.copy(src, 0, out_buf, dst_off + first * row_bytes, (keep - first) * row_bytes);
                dst_off += keep * row_bytes;
            }
        }
        bl.end();
        try d.commitAndWait(cb);
        return .{ .buf = out_buf, .data_len = data_len, .from = save_from, .end = at_u64, .layers = c.layers, .kvw = c.kvWidth() };
    }

    fn snapRestoreFn(ptr: *anyopaque, slot: u32, stream: *lanes.Stream, dk: snapshot.DraftKvSnap) !void {
        const d = cast(ptr);
        const c = &d.c;
        if (slot >= d.lanes_made or dk.layers != c.layers or dk.kvw != c.kvWidth() or dk.end < dk.from) {
            return error.LingSnapshotShape;
        }
        const lane = &d.lanes[slot];
        const keep: usize = @intCast(dk.end - dk.from);
        const row_bytes: usize = @as(usize, dk.kvw) * 2;
        if (keep == 0 or @as(usize, c.layers) * 2 * keep * row_bytes != dk.data_len) return error.LingSnapshotShape;
        const ring: usize = c.ring();
        if (keep > ring) return error.LingSnapshotShape;
        const r0: usize = @intCast(dk.from % ring);
        const first: usize = @min(keep, ring - r0);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.m.queue.commandBuffer();
        const bl = cb.blit();
        var src_off: usize = 0;
        for (0..c.layers) |i| {
            for ([_]mtl.Buffer{ lane.k[i], lane.v[i] }) |dst| {
                bl.copy(dk.buf, src_off, dst, r0 * row_bytes, first * row_bytes);
                if (keep > first) bl.copy(dk.buf, src_off + first * row_bytes, dst, 0, (keep - first) * row_bytes);
                src_off += keep * row_bytes;
            }
        }
        bl.end();
        try d.commitAndWait(cb);
        lane.from = dk.from;
        lane.end = dk.end;
        lane.held_len = 0;
        lane.sampled = false;
        lane.owner = stream;
        lane.restored_for = stream;
    }

    const BatchJob = struct {
        lane: *Lane,
        pending: u32,
        position: u64,
        anchor: u64,
        depth: u32,
        sampling: ?lanes.Sampling,
        sampled: bool,
    };

    fn isSampled(d: *const Drafter, sampling: ?lanes.Sampling) bool {
        if (!(d.gumbel_alpha > 0.0)) return false;
        return if (sampling) |sm| (std.math.isFinite(sm.temperature) and sm.temperature > 0.0) else false;
    }

    fn prepareBlockInputs(d: *Drafter, bi: usize, pending: u32) !void {
        const c = &d.c;
        if (pending >= c.vocab) return error.LingTokenOutOfRange;
        const h: usize = c.hidden;
        const n: usize = c.block;
        const emb = d.m.graph.embed.slice(u16, @as(usize, c.vocab) * h);
        const row0 = emb[@as(usize, pending) * h ..][0..h];
        const resid_all = d.buf("resid").slice(f32, (bi + 1) * n * h);
        const resid = resid_all[bi * n * h ..];
        for (row0, resid[0..h]) |bf, *dst| dst.* = bf16ToF32(bf);
        for (1..n) |r| @memcpy(resid[r * h ..][0..h], d.mask_embed_f32);
        const seq = d.buf("seq").slice(u32, (bi + 1) * dc.max_block * 2);
        seq[bi * dc.max_block * 2] = pending;
    }

    fn encodeConvNorm(d: *const Drafter, enc: mtl.ComputeEncoder, cv: Conv, norm_w: mtl.Buffer, total_rows: u32) void {
        const c = &d.c;
        const a: ConvNormArgs = .{ .rows = total_rows, .width = c.hidden, .block = c.block, .groups = c.hidden / c.group, .taps = c.conv, .eps = c.eps };
        dispatch(enc, d.dfPipe(.conv_norm), &.{ d.buf("y"), d.buf("dyn"), cv.base, d.buf("resid"), norm_w, null, d.buf("x") }, 5, a, .{ total_rows, 1, 1 }, .{ 256, 1, 1 }, true);
    }

    fn encodeBlockBatch(d: *Drafter, enc: mtl.ComputeEncoder, jobs: []const BatchJob) void {
        const c = &d.c;
        const mb: usize = jobs.len;
        const n: usize = c.block;
        const tot_rows: usize = mb * n;
        const tot_rows_u32: u32 = @intCast(tot_rows);
        const h: u32 = c.hidden;
        const qw: u32 = c.qWidth();
        const kvw: u32 = c.kvWidth();
        const stride: u32 = qw + 2 * kvw;
        const use_2h2r = (c.block & 1) == 0 and (c.heads & 1) == 0 and c.heads >= 2 * c.kv_heads;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dc.head_dim)));

        // Layer 0 input norm (add=0); subsequent sublayers fuse post-conv + residual add + norm.
        dispatch(enc, d.dfPipe(.norm), &.{ d.buf("resid"), d.buf("y"), d.layers[0].in_norm, null, d.buf("x") }, 3, NormArgs{ .rows = tot_rows_u32, .width = h, .eps = c.eps, .add = 0 }, .{ tot_rows, 1, 1 }, .{ 256, 1, 1 }, true);
        const ca: ConvArgs = .{ .rows = tot_rows_u32, .width = h, .block = c.block, .groups = h / c.group, .side = 0, .taps = c.conv };
        for (0..c.layers) |i| {
            const Lyr = &d.layers[i];
            d.projectQ8(enc, Lyr.attn_conv.proj, c.dynWidth(), h, d.buf("x"), 0, d.buf("dyn"), 0, tot_rows, c.dynWidth(), 0, true);
            dispatch(enc, d.dfPipe(.conv), &.{ d.buf("x"), d.buf("dyn"), Lyr.attn_conv.base, null, d.buf("xc") }, 3, ca, .{ (h + 255) / 256, tot_rows, 1 }, .{ 256, 1, 1 }, true);
            d.projectQ8(enc, Lyr.q, qw, h, d.buf("xc"), 0, d.buf("qkv"), 0, tot_rows, stride, 0, false);
            d.projectQ8(enc, Lyr.k, kvw, h, d.buf("xc"), 0, d.buf("qkv"), 0, tot_rows, stride, qw, false);
            d.projectQ8(enc, Lyr.v, kvw, h, d.buf("xc"), 0, d.buf("qkv"), 0, tot_rows, stride, qw + kvw, true);

            for (jobs, 0..) |job, bi| {
                const pa: PrepArgs = .{ .rows = c.block, .heads = c.heads, .kv_heads = c.kv_heads, .pos0 = @intCast(job.anchor), .stride = stride, .q_off = 0, .k_off = qw, .v_off = qw + kvw, .ring = c.ring(), .eps = c.eps };
                dispatchOff(enc, d.dfPipe(.prep), &.{
                    .{ .buf = d.buf("qkv"), .off = bi * n * stride * 2 },
                    .{ .buf = Lyr.q_norm },
                    .{ .buf = Lyr.k_norm },
                    .{ .buf = d.inv_freq },
                    null,
                    .{ .buf = d.buf("q"), .off = bi * n * qw * 2 },
                    .{ .buf = job.lane.k[i] },
                    .{ .buf = job.lane.v[i] },
                }, 4, pa, .{ c.heads + c.kv_heads, n, 1 }, .{ 32, 1, 1 }, false);
            }
            enc.barrier();

            for (jobs, 0..) |job, bi| {
                const aa: AttnArgs = .{
                    .rows = c.block,
                    .pos0 = @intCast(job.anchor),
                    .heads = c.heads,
                    .kv_heads = c.kv_heads,
                    .hi = @intCast(job.anchor + n),
                    .window = c.window,
                    .ring = c.ring(),
                    .floor = @intCast(job.lane.from),
                    .causal = 0,
                    .scale = scale,
                };
                if (use_2h2r) {
                    dispatchOff(enc, d.dfPipe(.attn_2h2r), &.{
                        .{ .buf = d.buf("q"), .off = bi * n * qw * 2 },
                        .{ .buf = job.lane.k[i] },
                        .{ .buf = job.lane.v[i] },
                        null,
                        .{ .buf = d.buf("attn"), .off = bi * n * qw * 2 },
                    }, 3, aa, .{ c.heads / 2, n / 2, 1 }, .{ 32, 8, 1 }, false);
                } else {
                    dispatchOff(enc, d.dfPipe(.attn), &.{
                        .{ .buf = d.buf("q"), .off = bi * n * qw * 2 },
                        .{ .buf = job.lane.k[i] },
                        .{ .buf = job.lane.v[i] },
                        null,
                        .{ .buf = d.buf("attn"), .off = bi * n * qw * 2 },
                    }, 3, aa, .{ c.heads, n, 1 }, .{ 32, 4, 1 }, false);
                }
            }
            enc.barrier();

            d.projectQ8(enc, Lyr.o, h, qw, d.buf("attn"), 0, d.buf("y"), 0, tot_rows, h, 0, true);
            d.encodeConvNorm(enc, Lyr.attn_conv, Lyr.post_norm, tot_rows_u32);
            d.projectQ8(enc, Lyr.mlp_conv.proj, c.dynWidth(), h, d.buf("x"), 0, d.buf("dyn"), 0, tot_rows, c.dynWidth(), 0, true);
            dispatch(enc, d.dfPipe(.conv), &.{ d.buf("x"), d.buf("dyn"), Lyr.mlp_conv.base, null, d.buf("xc") }, 3, ca, .{ (h + 255) / 256, tot_rows, 1 }, .{ 256, 1, 1 }, true);
            d.guSiluQ8(enc, Lyr.gate, Lyr.up, c.intermediate, h, d.buf("xc"), d.buf("act"), tot_rows, true);
            d.projectQ8(enc, Lyr.down, h, c.intermediate, d.buf("act"), 0, d.buf("y"), 0, tot_rows, h, 0, true);
            const next_norm = if (i + 1 < c.layers) d.layers[i + 1].in_norm else d.norm;
            d.encodeConvNorm(enc, Lyr.mlp_conv, next_norm, tot_rows_u32);
        }

        // Rows 1..block-1 per stream: fused Q6 NAX (or Q8) draft lm_head + per-TG top-k || selector hidden_projection.
        const slots: u32 = c.depth();
        const slots_u: usize = slots;
        const chunks: u32 = if (d.usesNax()) nax_head_chunks else q8_head_chunks;
        const tv_stride: usize = slots_u * max_head_chunks * c.topk * 4;
        const uv_stride: usize = slots_u * c.topk * 4;
        const hid_stride: usize = slots_u * c.rank * 2;
        if (d.usesNax()) {
            for (0..mb) |bi| {
                d.bf16ToF16(enc, d.buf("x"), (bi * n + 1) * h * 2, d.buf("xh"), bi * slots_u * h * 2, slots_u * h, false);
            }
            enc.barrier();
        }
        for (0..mb) |bi| {
            const x_off: usize = (bi * n + 1) * h * 2;
            d.headTopkQ(enc, c.vocab, h, d.buf("x"), x_off, d.buf("xh"), bi * slots_u * h * 2, d.buf("tv"), bi * tv_stride, d.buf("ti"), bi * tv_stride, slots, chunks, c.topk, false);
            d.m.k.bf16RowProj(
                enc,
                .{ .buf = d.buf("x"), .off = x_off },
                .{ .buf = d.hproj },
                .{ .buf = d.buf("hid"), .off = bi * hid_stride },
                false,
                .{ .rows = slots, .n = c.rank, .k = h, .ldx = h, .ldy = c.rank, .col_off = 0 },
            );
        }
        enc.barrier();

        const p2: TopkP2Args = .{ .rows = slots, .n = chunks * c.topk, .k = c.topk };
        for (0..mb) |bi| {
            dispatchOff(enc, d.dfPipe(.topk_p2), &.{
                .{ .buf = d.buf("tv"), .off = bi * tv_stride },
                .{ .buf = d.buf("ti"), .off = bi * tv_stride },
                null,
                .{ .buf = d.buf("uv"), .off = bi * uv_stride },
                .{ .buf = d.buf("ui"), .off = bi * uv_stride },
            }, 2, p2, .{ slots, 1, 1 }, .{ 256, 1, 1 }, false);
        }
        enc.barrier();

        var any_greedy = false;
        const wa: WalkArgs = .{ .slots = slots, .rank = c.rank, .top = c.topk, .stride = c.topk, .vocab = c.vocab };
        for (jobs, 0..) |job, bi| {
            if (job.sampled) continue;
            any_greedy = true;
            dispatchOff(enc, d.dfPipe(.walk), &.{
                .{ .buf = d.buf("uv"), .off = bi * uv_stride },
                .{ .buf = d.buf("ui"), .off = bi * uv_stride },
                .{ .buf = d.buf("hid"), .off = bi * hid_stride },
                .{ .buf = d.pred },
                .{ .buf = d.succ },
                null,
                .{ .buf = d.buf("seq"), .off = bi * dc.max_block * 8 },
            }, 5, wa, .{ 1, 1, 1 }, .{ c.rank, 1, 1 }, false);
        }
        if (any_greedy) enc.barrier();
    }

    fn readHeldGreedy(d: *const Drafter, bi: usize, lane: *Lane, depth: u32) !void {
        const seq = d.buf("seq").slice(u32, (bi + 1) * dc.max_block * 2)[bi * dc.max_block * 2 ..];
        for (seq[1..][0..depth], seq[dc.max_block..][0..depth], lane.held[0..depth], lane.probs[0..depth]) |tok, pb, *dst, *pdst| {
            if (tok >= d.c.vocab) return error.LingDraftNonfinite;
            dst.* = tok;
            pdst.* = @bitCast(pb);
        }
        lane.sampled = false;
        lane.held_len = depth;
    }

    /// Zero-allocation keyed-Gumbel coupled selector walk matching lanes.gpu_full on the top-K lattice,
    /// damped by gumbel_alpha (default 0.50) with coupled posterior confidence for lanes depth pruning.
    fn readHeldSampled(d: *const Drafter, bi: usize, job: BatchJob) !void {
        const c = &d.c;
        const slots_u: usize = c.depth();
        const topk: usize = c.topk;
        const rank: usize = c.rank;
        const uv = d.buf("uv").slice(f32, (bi + 1) * slots_u * topk)[bi * slots_u * topk ..];
        const ui = d.buf("ui").slice(u32, (bi + 1) * slots_u * topk)[bi * slots_u * topk ..];
        const hid = d.buf("hid").slice(u16, (bi + 1) * slots_u * rank)[bi * slots_u * rank ..];
        const pred = d.pred.slice(u16, @as(usize, c.vocab) * rank);
        const succ = d.succ.slice(u16, @as(usize, c.vocab) * rank);

        const rule = lanes.gpu_rule.rule(job.sampling.?);
        const inv_t: f64 = @as(f64, rule.inv_t);
        const t_scale: f64 = 1.0 / @max(inv_t, 1e-6);
        const eff_top_p: f64 = if (rule.top_p > 0.0 and rule.top_p < 1.0)
            @min(1.0, @as(f64, rule.top_p) + coupled_top_p_slack)
        else
            @as(f64, rule.top_p);
        const min_log: f64 = @as(f64, rule.min_log);
        const alpha: f64 = d.gumbel_alpha;

        const Entry = struct { sc: f64, z: f64, tok: u32 };
        var ah: [256]f32 = undefined;
        var entries: [16]Entry = undefined;
        var prev: u32 = job.pending;
        for (0..job.depth) |e| {
            const prow = pred[@as(usize, prev) * rank ..][0..rank];
            const hrow = hid[e * rank ..][0..rank];
            for (0..rank) |r| ah[r] = bf16ToF32(prow[r]) * bf16ToF32(hrow[r]);
            var n: usize = 0;
            for (0..topk) |ci| {
                const cand = ui[e * topk + ci];
                if (cand >= c.vocab) continue;
                var dup = false;
                for (entries[0..n]) |ex| {
                    if (ex.tok == cand) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                const srow = succ[@as(usize, cand) * rank ..][0..rank];
                var dot: f32 = 0.0;
                for (0..rank) |r| dot = @mulAdd(f32, ah[r], bf16ToF32(srow[r]), dot);
                const sc: f64 = @as(f64, uv[e * topk + ci] + dot);
                const z: f64 = sc * inv_t;
                if (!std.math.isFinite(z)) continue;
                var ins: usize = n;
                while (ins > 0 and (z > entries[ins - 1].z or (z == entries[ins - 1].z and cand < entries[ins - 1].tok))) : (ins -= 1) {
                    entries[ins] = entries[ins - 1];
                }
                entries[ins] = .{ .sc = sc, .z = z, .tok = cand };
                n += 1;
            }
            if (n == 0) return error.LingDraftNonfinite;

            // Raw top-1 probability over the full top-K set (used as floor/cap when keep == 1).
            var raw_sum: f64 = 0.0;
            for (entries[0..n]) |en| raw_sum += @exp(en.sc - entries[0].sc);
            const raw_q0: f64 = if (raw_sum > 0.0 and std.math.isFinite(raw_sum)) 1.0 / raw_sum else 0.0;

            var keep: usize = n;
            if (rule.top_k > 0 and rule.top_k < keep) keep = rule.top_k;
            if (eff_top_p > 0.0 and eff_top_p < 1.0) {
                var w: [16]f64 = undefined;
                var total: f64 = 0.0;
                for (entries[0..keep], 0..) |en, j| {
                    w[j] = @exp(en.z - entries[0].z);
                    total += w[j];
                }
                if (total > 0.0 and std.math.isFinite(total)) {
                    var cum: f64 = 0.0;
                    var below: usize = 0;
                    for (0..keep) |j| {
                        cum += w[j] / total;
                        if (cum < eff_top_p) below += 1;
                    }
                    keep = @min(keep, below + 1);
                }
            }
            if (std.math.isFinite(min_log)) {
                const fl = entries[0].z + min_log;
                var m: usize = 0;
                for (entries[0..keep]) |en| {
                    if (en.z >= fl) m += 1 else break;
                }
                keep = @max(@as(usize, 1), m);
            }

            if (keep == 1) {
                const pick = entries[0].tok;
                job.lane.held[e] = pick;
                job.lane.probs[e] = @floatCast(@min(raw_q0, 0.995));
                prev = pick;
                continue;
            }

            const pos_u32: u32 = @intCast(job.position + e);
            var gscores: [16]f64 = undefined;
            var best_s: f64 = -std.math.inf(f64);
            var best_j: usize = 0;
            for (entries[0..keep], 0..) |en, j| {
                const u: f64 = @as(f64, lanes.gpu_full.raceUniform(rule.seed, pos_u32, en.tok));
                const g: f64 = -@log(-@log(u));
                const gs: f64 = en.sc + alpha * t_scale * g;
                gscores[j] = gs;
                if (j == 0 or gs > best_s) {
                    best_s = gs;
                    best_j = j;
                }
            }
            var mass: f64 = 0.0;
            for (gscores[0..keep]) |gs| {
                if (std.math.isFinite(gs) and std.math.isFinite(best_s)) mass += @exp(gs - best_s);
            }
            const conf: f64 = if (mass > 0.0 and std.math.isFinite(mass)) @min(1.0 / mass, 0.995) else 0.0;
            const pick = entries[best_j].tok;
            job.lane.held[e] = pick;
            job.lane.probs[e] = @floatCast(conf);
            prev = pick;
        }
        job.lane.sampled = true;
        job.lane.held_len = job.depth;
    }

    fn commitAndWait(d: *Drafter, cb: mtl.CommandBuffer) !void {
        cb.commit();
        cb.wait();
        if (cb.failure() != null) {
            d.m.healthy.store(false, .release);
            return error.LingGpuFailed;
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) !void {
        const d = cast(ptr);
        if (items.len == 0) return;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.m.queue.commandBuffer();
        var enc: ?mtl.ComputeEncoder = null;
        for (items) |it| try d.encodeAbsorbItem(cb, &enc, it);
        if (enc) |e| e.end();
        try d.commitAndWait(cb);
    }

    fn buildJobs(d: *Drafter, items: []const dr.Hold, out: *[max_batch]BatchJob, check_end: bool) ![]BatchJob {
        if (items.len > d.batch_cap) return error.LingDraftDepth;
        for (items, 0..) |it, bi| {
            const x = try d.laneOf(it.stream);
            if (it.depth == 0 or it.depth > d.c.depth() or it.position == 0) return error.LingDraftDepth;
            const anchor = it.position - 1;
            if (check_end and x.lane.end != anchor) return error.LingDraftRowGap;
            try d.prepareBlockInputs(bi, it.pending);
            out[bi] = .{
                .lane = x.lane,
                .pending = it.pending,
                .position = it.position,
                .anchor = anchor,
                .depth = it.depth,
                .sampling = it.sampling,
                .sampled = d.isSampled(it.sampling),
            };
        }
        return out[0..items.len];
    }

    fn finishJobs(d: *const Drafter, jobs: []const BatchJob) !void {
        for (jobs, 0..) |job, bi| {
            if (job.sampled) {
                try d.readHeldSampled(bi, job);
            } else {
                try d.readHeldGreedy(bi, job.lane, job.depth);
            }
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) !void {
        const d = cast(ptr);
        if (items.len == 0) return;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var off: usize = 0;
        while (off < items.len) {
            const take = @min(d.batch_cap, items.len - off);
            var job_buf: [max_batch]BatchJob = undefined;
            const jobs = try d.buildJobs(items[off..][0..take], &job_buf, true);
            const cb = d.m.queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            d.encodeBlockBatch(enc, jobs);
            enc.end();
            try d.commitAndWait(cb);
            try d.finishJobs(jobs);
            off += take;
        }
    }

    /// Fuses all absorbs and batched holds (up to batch_cap) into one Metal command buffer to save GPU syncs.
    fn draftRoundFn(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) !void {
        const d = cast(ptr);
        if (holds.len == 0) {
            if (absorbs.len > 0) try absorbFn(ptr, absorbs);
            return;
        }
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const first_take = @min(d.batch_cap, holds.len);
        var job_buf: [max_batch]BatchJob = undefined;
        const jobs = try d.buildJobs(holds[0..first_take], &job_buf, false);
        const cb = d.m.queue.commandBuffer();
        var enc: ?mtl.ComputeEncoder = null;
        errdefer if (enc) |e| e.end();
        for (absorbs) |ab| try d.encodeAbsorbItem(cb, &enc, ab);
        for (jobs) |job| {
            if (job.lane.end != job.anchor) return error.LingDraftRowGap;
        }
        if (enc == null) enc = cb.compute(.concurrent);
        d.encodeBlockBatch(enc.?, jobs);
        enc.?.end();
        enc = null;
        try d.commitAndWait(cb);
        try d.finishJobs(jobs);
        if (first_take < holds.len) try holdFn(ptr, holds[first_take..]);
    }

    fn warm(d: *Drafter) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var lane = &d.lanes[0];
        lane.from = 0;
        lane.end = 0;
        var ms: f64 = std.math.inf(f64);
        for (0..12) |run| {
            const t0 = msNow();
            try d.prepareBlockInputs(0, 0);
            const warm_job: [1]BatchJob = .{.{ .lane = lane, .pending = 0, .position = 1, .anchor = 0, .depth = d.c.depth(), .sampling = null, .sampled = false }};
            const cb = d.m.queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            d.encodeBlockBatch(enc, &warm_job);
            enc.end();
            try d.commitAndWait(cb);
            const dt = msNow() - t0;
            if (run >= 6 and dt < ms) ms = dt;
        }
        lane.from = 0;
        lane.end = 0;
        lane.held_len = 0;
        lane.sampled = false;
        lane.owner = null;
        lane.restored_for = null;
        d.step_ms = ms / @as(f64, @floatFromInt(d.c.depth()));

        // Generate a short on-policy coherent sequence so target(1..block) measures realistic MoE expert sharing
        // rather than worst-case random disjoint tokens.
        var toks: [dc.max_block]u32 = undefined;
        const limit: usize = d.c.block;
        defer {
            d.m.state.reset(0);
            d.m.slots[0].taps_start = 0;
            d.m.slots[0].taps_end = 0;
        }
        d.m.state.reset(0);
        var cur_tok: u32 = @min(@as(u32, 785), d.c.vocab - 1);
        for (0..8 + limit) |step_i| {
            try d.m.runMode(&.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{cur_tok}, .all);
            d.m.state.advance(0, 1, true, 1);
            cur_tok = d.m.scratch.tokens.slice(u32, 1)[0];
            if (step_i >= 8) toks[step_i - 8] = cur_tok;
        }
        for ([_]usize{ limit, 1, 4, limit }) |wrows| {
            d.m.state.reset(0);
            try d.m.runMode(&.{.{ .slot = 0, .rows = @intCast(wrows), .commit = false }}, toks[0..wrows], .all);
        }
        for (1..limit + 1) |rows| {
            var best: f64 = std.math.inf(f64);
            for (0..5) |_| {
                d.m.state.reset(0);
                const t0 = msNow();
                try d.m.runMode(&.{.{ .slot = 0, .rows = @intCast(rows), .commit = false }}, toks[0..rows], .all);
                const dt = msNow() - t0;
                if (dt < best) best = dt;
            }
            d.window_costs[rows - 1] = .{ .width = @intCast(rows), .ms = best };
        }
        d.window_costs_len = limit;
        std.log.info("ling-dflash2: calibrated block={d:.2}ms target(1={d:.2}ms, 4={d:.2}ms, {d}={d:.2}ms)", .{
            ms, d.window_costs[0].ms, d.window_costs[@min(3, limit - 1)].ms, limit, d.window_costs[limit - 1].ms,
        });
        if (std.c.getenv("TF_LING_PROFILE") != null) {
            try round.profileBreakdown(d.m.queue, d.m.k, d.m.graph, &d.m.scratch, &d.m.state, toks[0..limit]);
        }
    }
};

fn msNow() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) / 1e6;
}
