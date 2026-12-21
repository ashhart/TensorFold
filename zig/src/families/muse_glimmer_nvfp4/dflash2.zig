//! Native W4A16_NVFP4 DFlash-2 drafter for Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant).
//! High-performance CUDA implementation on TensorFold's shared `dflash` + `cuda_dense` drafter pipeline:
//! - W4A16_NVFP4 linears (fc, q/k/v/o, gate/up/down) packed via cuda.modelopt.Packer into qmmf.Weight (.fp4)
//! - Fused matmulMany for q|k|v (block), k|v (absorb), and gate|up (MLP)
//! - GPU NEOX RoPE (precomputed inv_freq on device, zero CPU trig/alloc)
//! - Direct ring-buffer Tensor Core block attention (zero gather copy, batched S=1..4 streams)
//! - Fused softcap + topk16 directly on FP32 lm_head logits (zero BF16 intermediate write/read)
//! - Batched shared-round drafting (C=2/C=4) + GB10 window/shared cost tables
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const dense = @import("cuda_dense");
const df = @import("dflash");
const mg_weights = @import("weights.zig");

const op = df.operators;
const dw = df.weights;
const dcfg = df.config;
const ck = core.dflash_checkpoint;
const Weight = cuda.qmmf.Weight;
const Buffer = cuda.DeviceBuffer;

const absorb_rows = df.drafter.chunk;
const scratch_bytes: usize = 160 << 20;
// Fixed-block DFlash-2 pass (~9.3 ms total with 2-stage 1-bit lm_head shortlist + NVFP4 conv_proj -> 0.58 ms/draft).
const step_ms: f64 = 0.58;

// GB10 measured target forward costs by total rows: true flat step-function matching hardware FP4->FP16 decode
// with fused head_nonfinite: rows 1..16 = 71.3 ms, 17..32 = 73.8 ms, 33..64 = 80.1 ms.
const gb10_window_costs = makeCosts(64);
const gb10_shared_costs = makeCosts(64);

fn makeCosts(comptime n: usize) [n]lanes.config.Cost {
    var out: [n]lanes.config.Cost = undefined;
    for (&out, 0..) |*c, i| {
        const w = i + 1;
        const ms: f64 = if (w <= 16)
            71.3
        else if (w <= 32)
            73.8
        else
            80.1;
        c.* = .{ .width = @intCast(w), .ms = ms };
    }
    return out;
}

const ConvArg = extern struct { rows: u32, width: u32, group: u32, block: u32, branch: u32, residual: u32 };

const W4A16DecodePart = extern struct {
    w: u64,
    bs: u64,
    out: u64,
    scale: f32,
    n: i32,
    npad: i32,
    first_ct: i32,
    col_tiles: i32,
};

const W4A16DecodeParts = extern struct {
    p: [4]W4A16DecodePart,
    count: i32,
    total_ct: i32,
};

const SelectStreamParam = extern struct {
    first_pos: u64,
    seed: u64,
    anchor: u32,
    nodes: u32,
    children: u32,
    top_k: u32,
    is_sampled: u32,
    use_tree: u32,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    tau: f32,
    edge_w: f32,
    noise_w: f32,
    top_p_slack: f32,
    edge_w0: f32 = 1.0,
    tau_slope: f32 = 0.0,
    soft_p: f32 = 0.0,
    depth_decay: f32 = 1.0,
    noise_slope: f32 = 0.0,
    chance_scale: f32 = 1.0,
};

const SelectTreeOutDev = extern struct {
    count: u32,
    tokens: [64]u32,
    parents: [64]i32,
    chances: [64]f32,
};

// Small per-call staging layout inside `o.small` (256 KiB, 256-byte aligned regions):
const at_ids = 0; // [128] i32 = 512 B
const at_pos = 180224; // [256] i32 = 1024 B (in high tail of 256 KiB small buffer)
const at_table = 1024; // [8 * 2] u64 = 128 B
const at_lens = 1280; // [8] i32 = 32 B
const at_begins = 1408; // [8] i32 = 32 B
const at_inv = 1536; // [64] f32 = 256 B
const at_vals = 2048; // [4096] f32 = 16384 B (up to 64 rows x top-64)
const at_top = 20480; // [4096] u32 = 16384 B (up to 64 rows x top-64)
const at_sel_params = 36864; // [8] SelectStreamParam = 512 B
const at_sel_outs = 37888; // [8] SelectTreeOutDev = 6176 B
const at_split_vals = 49152; // [64 * 4 * 64] f32 = 65536 B
const at_split_ids = 114688; // [64 * 4 * 64] u32 = 65536 B
const small_bytes = 262144;
const topk_splits: u32 = 4;
const topk_read: u32 = 64; // full top_k=64 nucleus coverage for T=1.0, top_k=64, top_p=0.95!

const max_layers = 8;

const Rows = struct { ptr: u64, rows: usize, width: usize, stride: usize, is_f16: bool = false };
const Bound = union(enum) { lane: Weight, fc: Weight, q: usize, k: usize, v: usize, gate: usize, up: usize, vector: u64, base: u64 };
const LayerWeights = struct { q: Weight, k: Weight, v: Weight, gate: Weight, up: Weight };
const CachedView = struct { layer: usize = max_layers, input: u64 = 0, rows: usize = 0, view: Rows = .{ .ptr = 0, .rows = 0, .width = 0, .stride = 0 } };

fn key(t: dw.Tensor) usize {
    return @intFromPtr(t.bytes.ptr);
}

fn tagNvfp4(raw: mg_weights.RawNvfp4) dw.Tensor {
    return .{
        .dtype = .bf16,
        .rank = 2,
        .shape = .{ raw.n, raw.k, 1, 1, 1 },
        .bytes = raw.codes,
    };
}

fn readBf16(c: *core.Checkpoint, name: []const u8, dims: []const usize) !dw.Tensor {
    const t = try c.get(name);
    if (t.dtype != .bf16) return error.DraftNativeDType;
    const dt: dw.Tensor = .{ .dtype = t.dtype, .rank = t.rank, .shape = t.shape, .bytes = t.bytes };
    try ck.shape(dt, dims);
    return dt;
}

fn readDraftConfig(a: std.mem.Allocator, io: std.Io, dir: []const u8, hidden: usize, vocab: usize, layers: usize) !dcfg.Config {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return error.DFlash2Config;
    defer a.free(raw);
    const c = try dcfg.parseWith(a, raw, .{ .layers = std.math.cast(u32, layers) orelse return error.DraftForAnotherTarget });
    try c.bind(hidden, vocab, layers);
    if (c.variant != .dflash2) return error.NotStockDFlash2;
    try c.check();
    return c;
}

pub const TargetInfo = struct {
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const dense.kernels.Kernels,
    prefill_v2: ?cuda.nvfp4_prefill.Set,
    embed: mg_weights.Nvfp4Embed,
    head: Weight,
    embed_fn: cuda.Function,
    embed_bf16_fn: cuda.Function,
    rmsnorm_fn: cuda.Function,
    silu_fn: cuda.Function,
    df2_conv_fn: cuda.Function,
    rope_fn: cuda.Function,
    ring_attn_fn: cuda.Function,
    softcap_topk16_fn: cuda.Function,
    topk_split_fn: cuda.Function,
    topk_merge_fn: cuda.Function,
    gather_succ_fn: cuda.Function,
    select_tree_fn: cuda.Function,
    build_head1bit_mean_fn: cuda.Function,
    build_head1bit_pack_fn: cuda.Function,
    quant_h_nvfp4_fn: cuda.Function,
    head_screen_fn: [3]cuda.Function,
    shortlist_hist_fn: cuda.Function,
    shortlist_mark_fn: cuda.Function,
    shortlist_compact_fn: cuda.Function,
    head_exact_shortlist_fn: [3]cuda.Function,
    topk_shortlist_fn: cuda.Function,
    w4a16_decode_many: [3]cuda.Function,
    w4a16_decode_many_mma4: [3]cuda.Function,
    w4a16_decode_many_bn64: [2]cuda.Function,
    w4a16_decode_many_f16: [3]cuda.Function,
    w4a16_decode_many_f16_mma4: [3]cuda.Function,
    w4a16_decode_many64_bn32_f16: cuda.Function,
    w4a16_decode_f32: [3]cuda.Function,
    w4a16_qkvg_prefill_fn: cuda.Function,
    w4a16_qkvg_prefill_f16_fn: cuda.Function,
    quant4_dyn_bf16_fn: cuda.Function,
    nvfp4_gemm_many_bf16_dyn_fn: cuda.Function,
    nvfp4_gemm_many_bf16_dyn_tma_fn: cuda.Function,
    qmmf_to_mma4_fn: cuda.Function,
    prefill_tma: bool,
    bf16_to_nvfp4_raw_fn: cuda.Function,
    bf16_to_fp8_raw_fn: cuda.Function,
    bf16_to_f16_fn: cuda.Function,
    sms: usize,
    fast_decode: bool,
    decode_f16: bool,
    sm12x_fp4: bool,
    head_shortlist_k1: u32,
    conv_quant: u32,
    gpu_select: bool,
    logits_f32: u64,
    out_mult: f32,
    softcap: f32,
    embed_norm: bool,
    hidden: usize,
    vocab: usize,
};

fn envFloat(comptime T: type, name: [:0]const u8, default: T) T {
    const raw = std.c.getenv(name) orelse return default;
    return std.fmt.parseFloat(T, std.mem.span(raw)) catch default;
}

fn envInt(comptime T: type, name: [:0]const u8, default: T) T {
    const raw = std.c.getenv(name) orelse return default;
    return std.fmt.parseInt(T, std.mem.span(raw), 10) catch default;
}

fn envBool(name: [:0]const u8, default: bool) bool {
    const raw = std.c.getenv(name) orelse return default;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    return default;
}

pub const Ops = struct {
    const Self = @This();
    const Cache = struct { keys: []Buffer = &.{}, values: []Buffer = &.{}, begin: u64 = 0, end: u64 = 0, open: bool = false, pending: bool = false, staged: ?[2]u64 = null };

    a: std.mem.Allocator,
    t: TargetInfo,
    c: dcfg.Config,
    buffers: std.ArrayList(Buffer) = .empty,
    bound: std.AutoHashMapUnmanaged(usize, Bound) = .empty,
    layer_w: [max_layers]LayerWeights = undefined,
    cached_k: CachedView = .{},
    cached_v: CachedView = .{},
    cached_up: CachedView = .{},
    mod: ?cuda.Module = null,
    conv_fn: cuda.Function = undefined,
    scratch: Buffer = undefined,
    used: usize = 0,
    part: Buffer = undefined,
    small: Buffer = undefined,
    tree_taps: Buffer = undefined, // [16, tapWidth] bf16 dedicated buffer for non-prefix tree path gather (survives begin())
    pred_cb_dev: u64 = 0, // [vocab, rank] bf16 on device for GPU tree selection
    succ_cb_dev: u64 = 0, // [vocab, rank] bf16 on device for GPU tree selection
    head_w1: u64 = 0, // 1-bit centered sign lm_head in native mma_fp4 B layout (~160 MiB)
    head_sb64: u64 = 0, // blk64 FP8 E4M3 scales for 1-bit lm_head (~20 MiB)
    head_bitset: u64 = 0, // [(vocab+31)/32] u32 bitset (auto-cleared each round)
    head_ids: u64 = 0, // [head_max_u] u32 shortlisted token IDs
    head_aux: u64 = 0, // d_count(0), d_rmax(256), d_hist(512)
    head_deferred: ?Rows = null,
    final_norm_key: usize = 0,
    taps: Rows = .{ .ptr = 0, .rows = 0, .width = 0, .stride = 0 },
    views: std.ArrayList(Rows) = .empty,
    caches: []Cache,
    cap: usize,
    last_pos: [256]i32 = undefined,
    last_pos_len: usize = 0,
    batch_txs: [8]u64 = @splat(0),
    batch_tx_count: usize = 0,

    pub fn init(a: std.mem.Allocator, t: TargetInfo, c: dcfg.Config, ckp: *core.Checkpoint, g: *dw.Graph, streams: usize) !*Self {
        if (c.layers > max_layers or c.head_dim != 128) return error.DFlash2Config;
        const o = try a.create(Self);
        errdefer a.destroy(o);
        o.* = .{
            .a = a,
            .t = t,
            .c = c,
            .caches = try a.alloc(Cache, streams),
            .cap = @as(usize, c.span()) - 1 + absorb_rows,
        };
        @memset(o.caches, .{});
        errdefer o.unwind();

        o.mod = try cuda.Module.load(t.d, cuda.kernels.qwen4_dflash2);
        o.conv_fn = try o.mod.?.function("tf_q4d2_conv");

        o.scratch = try o.own(scratch_bytes);
        o.small = try o.own(small_bytes);
        o.tree_taps = try o.own(16 * c.tapWidth() * 2);

        // Precompute NEOX RoPE inverse frequencies once on device (head_dim=128 -> 64 f32s).
        var inv: [64]f32 = undefined;
        for (&inv, 0..) |*v, i| {
            v.* = @floatCast(1.0 / std.math.pow(f64, c.theta, @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(c.head_dim))));
        }
        try o.small.upload(at_inv, std.mem.sliceAsBytes(&inv));

        try o.loadWeights(ckp, g);
        try o.initHeadShortlist();
        // Pre-allocate the first 4 DFlash-2 KV ring caches at startup to eliminate cold cuMemAlloc_v2 stalls on C=2/C=4.
        for (0..@min(@as(usize, 4), streams)) |idx| {
            _ = try o.reset(idx);
            o.caches[idx].open = false;
        }
        return o;
    }

    const head_max_u: usize = 28672;

    fn initHeadShortlist(o: *Self) !void {
        if (o.t.head_shortlist_k1 == 0 or !o.t.sm12x_fp4 or !o.t.fast_decode) return;
        if (o.t.head.mode != .fp4 or o.t.head.npad % 64 != 0 or o.t.hidden % 128 != 0) return;
        const kg = o.t.hidden / 64;
        const nt64 = o.t.head.npad / 64;
        const w1_b = try o.own(nt64 * kg * 256 * 2);
        const sb_b = try o.own(nt64 * kg * 64);
        const n_words = (o.t.vocab + 31) / 32;
        const bs_b = try o.own(n_words * 4);
        const zeros = try o.a.alloc(u32, n_words);
        defer o.a.free(zeros);
        @memset(zeros, 0);
        try bs_b.upload(0, std.mem.sliceAsBytes(zeros));
        const ids_b = try o.own(head_max_u * 4);
        const aux_b = try o.own(131072);

        const col_mean_ptr = o.scratch.ptr;
        {
            var a: cuda.Args = .{};
            a.add(o.t.head.codes);
            a.add(o.t.head.scales);
            a.add(o.t.head.scale);
            a.add(@as(c_int, @intCast(o.t.vocab)));
            a.add(@as(c_int, @intCast(o.t.hidden)));
            a.add(col_mean_ptr);
            try o.launch(o.t.build_head1bit_mean_fn, @intCast(kg), 1, 256, 0, &a);
        }
        {
            var a: cuda.Args = .{};
            a.add(o.t.head.codes);
            a.add(o.t.head.scales);
            a.add(o.t.head.scale);
            a.add(col_mean_ptr);
            a.add(@as(c_int, @intCast(o.t.vocab)));
            a.add(@as(c_int, @intCast(o.t.hidden)));
            a.add(w1_b.ptr);
            a.add(sb_b.ptr);
            try o.launch(o.t.build_head1bit_pack_fn, @intCast(nt64), 1, 256, 0, &a);
        }
        try o.t.s.synchronize();
        o.head_w1 = w1_b.ptr;
        o.head_sb64 = sb_b.ptr;
        o.head_bitset = bs_b.ptr;
        o.head_ids = ids_b.ptr;
        o.head_aux = aux_b.ptr;
    }

    pub fn deinit(o: *Self) void {
        o.unwind();
        o.a.destroy(o);
    }

    fn unwind(o: *Self) void {
        cuda.completion.drain(o.t.d, o.t.s, "muse_glimmer DFlash2 drafter did not drain before free");
        for (o.caches) |*x| o.dropCache(x);
        o.a.free(o.caches);
        for (o.buffers.items) |*b| b.free();
        o.buffers.deinit(o.a);
        o.bound.deinit(o.a);
        o.views.deinit(o.a);
        if (o.mod) |*m| m.unload();
    }

    fn own(o: *Self, n: usize) !Buffer {
        const b = try Buffer.alloc(o.t.d, @max(n, 256));
        errdefer {
            var x = b;
            x.free();
        }
        try o.buffers.append(o.a, b);
        return b;
    }

    fn uploadNvfp4(
        o: *Self,
        packer: *const cuda.modelopt.Packer,
        stage_c: Buffer,
        stage_s: Buffer,
        ckp: *core.Checkpoint,
        module: []const u8,
        want_n: usize,
        want_k: usize,
    ) !struct { tag: dw.Tensor, w: Weight } {
        const raw = try mg_weights.readNvfp4(ckp, module);
        if (raw.n != want_n or raw.k != want_k) return error.ProjectionShape;
        const np = cuda.nvfp4.padded(raw.n);
        const words_bytes = np / 64 * (raw.k / 64) * 512 * 4;
        const scales_bytes = np * (raw.k / 16);
        const dst_w = try o.own(words_bytes);
        const dst_s = try o.own(scales_bytes);
        try stage_c.upload(0, raw.codes);
        try stage_s.upload(0, raw.scales);
        try packer.fp4Lane(o.t.s, stage_c.ptr, stage_s.ptr, dst_w.ptr, dst_s.ptr, raw.n, raw.k);
        try o.t.s.synchronize();
        return .{ .tag = tagNvfp4(raw), .w = cuda.nvfp4.weight(dst_w.ptr, dst_s.ptr, raw.global, raw.n, raw.k) };
    }

    fn bindNvfp4(
        o: *Self,
        packer: *const cuda.modelopt.Packer,
        stage_c: Buffer,
        stage_s: Buffer,
        ckp: *core.Checkpoint,
        module: []const u8,
        want_n: usize,
        want_k: usize,
    ) !dw.Tensor {
        const r = try o.uploadNvfp4(packer, stage_c, stage_s, ckp, module, want_n, want_k);
        try o.bound.put(o.a, key(r.tag), .{ .lane = r.w });
        return r.tag;
    }

    fn bindBf16Linear(o: *Self, packer: *const cuda.modelopt.Packer, stage_b: Buffer, t: dw.Tensor) !void {
        const n = t.shape[0];
        const k = t.shape[1];
        const dst = try o.own(cuda.modelopt.padded(n) * k * 2);
        try stage_b.upload(0, t.bytes);
        try packer.bf16Lane(o.t.s, stage_b.ptr, dst.ptr, n, k);
        try o.t.s.synchronize();
        try o.bound.put(o.a, key(t), .{ .lane = cuda.modelopt.bf16Weight(dst.ptr, n, k) });
    }

    fn bindConvLinear(o: *Self, packer: *const cuda.modelopt.Packer, stage_b: Buffer, stage_c: Buffer, stage_s: Buffer, t: dw.Tensor) !void {
        const n = t.shape[0];
        const k = t.shape[1];
        if ((o.t.conv_quant == 4 or o.t.conv_quant == 8) and n % 128 == 0 and k % 64 == 0) {
            var amax: f32 = 0.0;
            const total = n * k;
            for (0..total) |idx| {
                const bits = std.mem.readInt(u16, t.bytes[idx * 2 ..][0..2], .little);
                const f: f32 = @bitCast(@as(u32, bits) << 16);
                const a = @abs(f);
                if (a > amax) amax = a;
            }
            try stage_b.upload(0, t.bytes);
            if (o.t.conv_quant == 4) {
                const global: f32 = if (amax > 0.0) amax / (6.0 * 448.0) else 1.0;
                const inv_global: f32 = 1.0 / global;
                var args: cuda.Args = .{};
                args.add(stage_b.ptr);
                args.add(stage_c.ptr);
                args.add(stage_s.ptr);
                args.add(inv_global);
                args.add(@as(c_int, @intCast(n)));
                args.add(@as(c_int, @intCast(k)));
                try o.launch(o.t.bf16_to_nvfp4_raw_fn, @intCast(n), 1, 256, 0, &args);
                const np = cuda.nvfp4.padded(n);
                const dst_w = try o.own(np / 64 * (k / 64) * 512 * 4);
                const dst_s = try o.own(np * (k / 16));
                try packer.fp4Lane(o.t.s, stage_c.ptr, stage_s.ptr, dst_w.ptr, dst_s.ptr, n, k);
                try o.t.s.synchronize();
                try o.bound.put(o.a, key(t), .{ .lane = cuda.nvfp4.weight(dst_w.ptr, dst_s.ptr, global, n, k) });
                return;
            } else {
                const scale: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
                const inv_scale: f32 = 1.0 / scale;
                var args: cuda.Args = .{};
                args.add(stage_b.ptr);
                args.add(stage_c.ptr);
                args.add(inv_scale);
                args.add(@as(c_int, @intCast(n)));
                args.add(@as(c_int, @intCast(k)));
                try o.launch(o.t.bf16_to_fp8_raw_fn, @intCast(n), 1, 256, 0, &args);
                const dst = try o.own(cuda.modelopt.padded(n) * k);
                try packer.fp8Lane(o.t.s, stage_c.ptr, dst.ptr, n, k);
                try o.t.s.synchronize();
                try o.bound.put(o.a, key(t), .{ .lane = cuda.modelopt.fp8Weight(dst.ptr, scale, n, k) });
                return;
            }
        }
        return o.bindBf16Linear(packer, stage_b, t);
    }

    fn bindVector(o: *Self, t: dw.Tensor) !void {
        const wide = try o.a.alloc(f32, t.shape[0]);
        defer o.a.free(wide);
        for (wide, 0..) |*dst, i| dst.* = @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little)) << 16);
        const b = try o.own(wide.len * 4);
        try b.upload(0, std.mem.sliceAsBytes(wide));
        try o.bound.put(o.a, key(t), .{ .vector = b.ptr });
    }

    fn bindRaw(o: *Self, t: dw.Tensor) !void {
        const b = try o.own(t.bytes.len);
        try b.upload(0, t.bytes);
        try o.bound.put(o.a, key(t), .{ .base = b.ptr });
    }

    fn loadWeights(o: *Self, ckp: *core.Checkpoint, g: *dw.Graph) !void {
        const c = o.c;
        var packer = try cuda.modelopt.Packer.load(o.t.d);
        defer packer.unload();

        const max_c = @max(@as(usize, c.hidden) * (c.tapWidth() / 2), @as(usize, c.intermediate) * (c.hidden / 2));
        const max_s = @max(@as(usize, c.hidden) * (c.tapWidth() / 16), @as(usize, c.intermediate) * (c.hidden / 16));
        const max_b = @max(@as(usize, c.dynamicWidth()) * c.hidden * 2, @as(usize, c.rank) * c.hidden * 2);
        var stage_c = try Buffer.alloc(o.t.d, max_c);
        defer stage_c.free();
        var stage_s = try Buffer.alloc(o.t.d, max_s);
        defer stage_s.free();
        var stage_b = try Buffer.alloc(o.t.d, max_b);
        defer stage_b.free();

        const layers = try o.a.alloc(dw.Layer, c.layers);
        errdefer o.a.free(layers);

        var nb: [160]u8 = undefined;
        for (layers, 0..) |*ly, i| {
            const in_n = try readBf16(ckp, try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{i}), &.{c.hidden});
            const po_n = try readBf16(ckp, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{i}), &.{c.hidden});
            const q_n = try readBf16(ckp, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{i}), &.{c.head_dim});
            const k_n = try readBf16(ckp, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{i}), &.{c.head_dim});
            const ac_p = try readBf16(ckp, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{i}), &.{ c.dynamicWidth(), c.hidden });
            const ac_b = try readBf16(ckp, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{i}), &.{ 2, 2, c.hidden });
            const mc_p = try readBf16(ckp, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{i}), &.{ c.dynamicWidth(), c.hidden });
            const mc_b = try readBf16(ckp, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{i}), &.{ 2, 2, c.hidden });

            try o.bindVector(in_n);
            try o.bindVector(po_n);
            try o.bindVector(q_n);
            try o.bindVector(k_n);
            try o.bindConvLinear(&packer, stage_b, stage_c, stage_s, ac_p);
            try o.bindRaw(ac_b);
            try o.bindConvLinear(&packer, stage_b, stage_c, stage_s, mc_p);
            try o.bindRaw(mc_b);

            const q_u = try o.uploadNvfp4(&packer, stage_c, stage_s, ckp, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj", .{i}), c.qWidth(), c.hidden);
            const q_sk = cuda.qmmf.slices(q_u.w);
            const k_u = try o.uploadNvfp4(&packer, stage_c, stage_s, ckp, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj", .{i}), c.kvWidth(), c.hidden);
            const v_u = try o.uploadNvfp4(&packer, stage_c, stage_s, ckp, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj", .{i}), c.kvWidth(), c.hidden);
            const g_u = try o.uploadNvfp4(&packer, stage_c, stage_s, ckp, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj", .{i}), c.intermediate, c.hidden);
            const u_u = try o.uploadNvfp4(&packer, stage_c, stage_s, ckp, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj", .{i}), c.intermediate, c.hidden);

            // Pin k and v slices to q_sk so q|k|v and k|v run in one fused matmulMany launch.
            o.layer_w[i] = .{
                .q = q_u.w,
                .k = cuda.qmmf.pinned(k_u.w, q_sk) catch k_u.w,
                .v = cuda.qmmf.pinned(v_u.w, q_sk) catch v_u.w,
                .gate = g_u.w,
                .up = u_u.w,
            };
            try o.bound.put(o.a, key(q_u.tag), .{ .q = i });
            try o.bound.put(o.a, key(k_u.tag), .{ .k = i });
            try o.bound.put(o.a, key(v_u.tag), .{ .v = i });
            try o.bound.put(o.a, key(g_u.tag), .{ .gate = i });
            try o.bound.put(o.a, key(u_u.tag), .{ .up = i });

            ly.* = .{
                .input_norm = in_n,
                .post_norm = po_n,
                .attention = .{
                    .q = q_u.tag,
                    .k = k_u.tag,
                    .v = v_u.tag,
                    .o = try o.bindNvfp4(&packer, stage_c, stage_s, ckp, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj", .{i}), c.hidden, c.qWidth()),
                    .q_norm = q_n,
                    .k_norm = k_n,
                },
                .mlp = .{
                    .gate = g_u.tag,
                    .up = u_u.tag,
                    .down = try o.bindNvfp4(&packer, stage_c, stage_s, ckp, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj", .{i}), c.hidden, c.intermediate),
                },
                .attention_conv = .{ .projection = ac_p, .base = ac_b },
                .mlp_conv = .{ .projection = mc_p, .base = mc_b },
            };
        }

        const fc_u = try o.uploadNvfp4(&packer, stage_c, stage_s, ckp, "fc", c.hidden, c.tapWidth());
        if (o.t.sm12x_fp4 and o.t.fast_decode and fc_u.w.npad % 128 == 0 and fc_u.w.k % 256 == 0) {
            const n_warps: i64 = @intCast((@as(usize, fc_u.w.npad) / 64) * (@as(usize, fc_u.w.k) / 64) * 8);
            const blocks: u32 = @intCast(@divTrunc(n_warps + 7, 8));
            var ma: cuda.Args = .{};
            ma.add(fc_u.w.codes);
            ma.add(n_warps);
            try o.launch(o.t.qmmf_to_mma4_fn, blocks, 1, 256, 0, &ma);
            try o.t.s.synchronize();
            try o.bound.put(o.a, key(fc_u.tag), .{ .fc = fc_u.w });
        } else {
            try o.bound.put(o.a, key(fc_u.tag), .{ .lane = fc_u.w });
        }
        const fc_tag = fc_u.tag;
        const hidden_norm = try readBf16(ckp, "hidden_norm.weight", &.{c.hidden});
        const final_norm = try readBf16(ckp, "norm.weight", &.{c.hidden});
        const hidden_proj = try readBf16(ckp, "candidate_selector.hidden_projection.weight", &.{ c.rank, c.hidden });
        const pred_cb = try readBf16(ckp, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank });
        const succ_cb = try readBf16(ckp, "candidate_selector.successor_codebook", &.{ c.vocab, c.rank });
        try o.bindVector(hidden_norm);
        try o.bindVector(final_norm);
        o.final_norm_key = key(final_norm);
        try o.bindBf16Linear(&packer, stage_b, hidden_proj);
        if (o.t.gpu_select and c.rank == 256) {
            const pb = try o.own(pred_cb.bytes.len);
            try pb.upload(0, pred_cb.bytes);
            const sb = try o.own(succ_cb.bytes.len);
            try sb.upload(0, succ_cb.bytes);
            o.pred_cb_dev = pb.ptr;
            o.succ_cb_dev = sb.ptr;
        }

        g.* = .{
            .gpa = o.a,
            .config = c,
            .layers = layers,
            .fusion = fc_tag,
            .hidden_norm = hidden_norm,
            .norm = final_norm,
            .hidden_projection = hidden_proj,
            .predecessor = pred_cb,
            .successor = succ_cb,
            .embed = .{ .dense = dw.absent },
        };

        var most: usize = 0;
        var it = o.bound.valueIterator();
        while (it.next()) |b| if (b.* == .lane) for (1..absorb_rows + 1) |m| {
            most = @max(most, o.t.k.lane.partBytes(m, b.lane));
        };
        for (0..c.layers) |i| {
            const lw = o.layer_w[i];
            for ([_]Weight{ lw.q, lw.k, lw.v, lw.gate, lw.up }) |w| for (1..absorb_rows + 1) |m| {
                most = @max(most, o.t.k.lane.partBytes(m, w));
            };
        }
        for (1..df.drafter.max_batch * c.block + 1) |m| most = @max(most, o.t.k.lane.partBytes(m, o.t.head));
        o.part = try o.own(@max(most, 256));
    }

    pub fn slotBytes(c: dcfg.Config) usize {
        return 2 * @as(usize, c.layers) * (@as(usize, c.span()) - 1 + absorb_rows) * c.kvWidth() * 2;
    }

    fn dropCache(o: *Self, x: *Cache) void {
        for (x.keys) |*b| b.free();
        for (x.values) |*b| b.free();
        if (x.keys.len > 0) o.a.free(x.keys);
        if (x.values.len > 0) o.a.free(x.values);
        x.* = .{};
    }

    pub fn reset(o: *Self, index: usize) !u64 {
        if (index >= o.caches.len) return error.DFlash2Streams;
        const x = &o.caches[index];
        if (x.keys.len == 0) {
            errdefer o.dropCache(x);
            x.keys = try o.a.alloc(Buffer, o.c.layers);
            @memset(x.keys, .{ .d = o.t.d, .ptr = 0, .len = 0 });
            x.values = try o.a.alloc(Buffer, o.c.layers);
            @memset(x.values, .{ .d = o.t.d, .ptr = 0, .len = 0 });
            const bytes = slotBytes(o.c) / (2 * @as(usize, o.c.layers));
            for (x.keys, x.values) |*k, *v| {
                k.* = try Buffer.alloc(o.t.d, bytes);
                v.* = try Buffer.alloc(o.t.d, bytes);
            }
        }
        x.* = .{ .keys = x.keys, .values = x.values, .open = true };
        return index + 1;
    }

    fn cacheOf(o: *Self, handle: u64) !*Cache {
        if (handle == 0 or handle > o.caches.len or !o.caches[handle - 1].open) return error.BadDraftContext;
        return &o.caches[handle - 1];
    }

    pub fn tapView(o: *Self, ptr: u64, rows: u32) !op.View {
        if (rows == 0 or rows > absorb_rows) return error.DFlash2AbsorbRows;
        o.taps = .{ .ptr = ptr, .rows = rows, .width = o.c.tapWidth(), .stride = o.c.tapWidth() };
        return .{ .handle = 1, .rows = rows, .width = o.c.tapWidth(), .stride = o.c.tapWidth(), .dtype = .bf16 };
    }

    fn get(o: *Self, v: op.View) !Rows {
        const r = if (v.handle == 1) o.taps else if (v.handle >= 2 and v.handle - 2 < o.views.items.len) o.views.items[v.handle - 2] else return error.DraftOperatorShape;
        if (r.rows != v.rows or r.width != v.width) return error.DraftOperatorShape;
        return r;
    }

    fn denseRow(o: *Self, v: op.View) !Rows {
        const r = try o.get(v);
        if (r.stride != r.width) return error.DraftOperatorShape;
        return r;
    }

    fn view(o: *Self, r: Rows) !op.View {
        try o.views.append(o.a, r);
        return .{ .handle = o.views.items.len + 1, .rows = @intCast(r.rows), .width = @intCast(r.width), .stride = @intCast(r.stride), .dtype = .bf16 };
    }

    fn take(o: *Self, rows: usize, width: usize) !Rows {
        const bytes = std.mem.alignForward(usize, rows * width * 2, 256);
        if (o.used + bytes > scratch_bytes) return error.DFlash2Scratch;
        defer o.used += bytes;
        return .{ .ptr = o.scratch.ptr + o.used, .rows = rows, .width = width, .stride = width };
    }

    fn put(o: *Self, at: usize, bytes: []const u8) !void {
        try dense.model.put(o.t.d, o.t.s, o.small.ptr + at, bytes);
    }

    fn launch(o: *Self, f: cuda.Function, x: u32, y: u32, threads: u32, shared: u32, args: *cuda.Args) !void {
        try cuda.launch.launch(f, .{ .grid = .{ .x = x, .y = y }, .block = .{ .x = threads }, .shared = shared }, o.t.s, args);
    }

    fn canProduceF16(o: *const Self, rows: usize) bool {
        return o.t.fast_decode and o.t.decode_f16 and o.t.sm12x_fp4 and o.t.conv_quant == 4 and rows > 0 and rows <= 64;
    }

    fn w4a16DecodeMany(o: *Self, x: Rows, list: []const cuda.qmmf.Many, mma4_b: bool) !bool {
        if (!o.t.fast_decode or x.rows == 0 or x.rows > 128 or list.len == 0 or list.len > 4) return false;
        var total_n: usize = 0;
        for (list) |it| {
            if (it.w.mode != .fp4 or it.w.k != x.width or it.w.npad % 128 != 0) return false;
            total_n += it.w.n;
        }
        const bi: usize = if (x.rows <= 16) 0 else if (x.rows <= 32) 1 else 2;
        const bm: usize = if (bi == 0) 16 else if (bi == 1) 32 else 64;
        const use_f16: bool = o.t.decode_f16 and o.t.sm12x_fp4 and x.stride == x.width and (x.rows * x.width) % 8 == 0;
        var use_bn32: bool = !mma4_b and use_f16 and bi == 2 and total_n <= 2048;
        if (use_bn32) {
            for (list) |it| {
                if (it.w.n % 32 != 0 or it.w.npad % 64 != 0) {
                    use_bn32 = false;
                    break;
                }
            }
        }
        const use_bn64: bool = use_f16 or (bi <= 1) or (total_n <= 6656);
        const bn: usize = if (use_bn32) 32 else if (use_bn64) 64 else 128;
        const smem: u32 = if (use_bn32) 28416 else if (bi == 0) 17408 else if (bi == 1) (if (use_bn64) 25600 else 34816) else (if (use_bn64) 31488 else 38400);
        var x_ptr = x.ptr;
        const saved_used = o.used;
        defer o.used = saved_used;
        if (use_f16 and !x.is_f16) {
            const total = x.rows * x.width;
            const xf16 = try o.take(x.rows, x.width);
            var ca: cuda.Args = .{};
            ca.add(x.ptr);
            ca.add(xf16.ptr);
            ca.add(@as(i64, @intCast(total)));
            try o.launch(o.t.bf16_to_f16_fn, @intCast(@min(@as(usize, 65535), ((total >> 3) + 255) / 256)), 1, 256, 0, &ca);
            x_ptr = xf16.ptr;
        }
        var parts: W4A16DecodeParts = std.mem.zeroes(W4A16DecodeParts);
        var total_ct: i32 = 0;
        for (list, 0..) |it, idx| {
            const ct: i32 = @intCast((it.w.n + bn - 1) / bn);
            parts.p[idx] = .{
                .w = it.w.codes,
                .bs = it.w.scales,
                .out = it.out,
                .scale = it.w.scale,
                .n = @intCast(it.w.n),
                .npad = @intCast(it.w.npad),
                .first_ct = total_ct,
                .col_tiles = ct,
            };
            total_ct += ct;
        }
        parts.count = @intCast(list.len);
        parts.total_ct = total_ct;
        const rows_t = (x.rows + bm - 1) / bm;
        const band = @max(1, @min(rows_t, 4));
        var a: cuda.Args = .{};
        a.add(x_ptr);
        a.add(parts);
        a.add(@as(c_int, @intCast(x.rows)));
        a.add(@as(c_int, @intCast(x.width)));
        a.add(@as(c_int, @intCast(x.stride)));
        a.add(@as(c_int, @intCast(band)));
        const fn_k = if (use_bn32)
            o.t.w4a16_decode_many64_bn32_f16
        else if (use_f16)
            (if (mma4_b) o.t.w4a16_decode_many_f16_mma4[bi] else o.t.w4a16_decode_many_f16[bi])
        else if (mma4_b)
            o.t.w4a16_decode_many_mma4[bi]
        else if (bi > 0 and use_bn64)
            o.t.w4a16_decode_many_bn64[bi - 1]
        else
            o.t.w4a16_decode_many[bi];
        try cuda.launch.launch(fn_k, .{
            .grid = .{ .x = @intCast(rows_t * @as(usize, @intCast(total_ct))), .y = 1, .z = 1 },
            .block = .{ .x = 128 },
            .shared = smem,
            .pdl = o.t.k.lane.pdl,
        }, o.t.s, &a);
        return true;
    }

    fn w4a16PrefillMany(o: *Self, x: Rows, list: []const cuda.qmmf.Many) !bool {
        if (x.rows < 128 or list.len == 0 or list.len > 4) return false;
        var total_n: usize = 0;
        var use_f16: bool = o.t.sm12x_fp4 and x.stride == x.width and (x.rows * x.width) % 8 == 0;
        for (list) |it| {
            if (it.w.mode != .fp4 or it.w.k != x.width or it.w.npad % 64 != 0) return false;
            if (it.w.npad % 128 != 0) use_f16 = false;
            total_n += it.w.n;
        }
        // Keep bn=64 for small k|v (total_n <= 4096) so 256-row absorb saturates all 48 SMs (64 CTAs vs 32 CTAs).
        if (total_n <= 4096 and x.rows <= 256) use_f16 = false;
        const bn: usize = if (use_f16) 128 else 64;
        var x_ptr = x.ptr;
        const saved_used = o.used;
        defer o.used = saved_used;
        if (use_f16 and !x.is_f16) {
            const total = x.rows * x.width;
            const xf16 = try o.take(x.rows, x.width);
            var ca: cuda.Args = .{};
            ca.add(x.ptr);
            ca.add(xf16.ptr);
            ca.add(@as(i64, @intCast(total)));
            try o.launch(o.t.bf16_to_f16_fn, @intCast(@min(@as(usize, 65535), ((total >> 3) + 255) / 256)), 1, 256, 0, &ca);
            x_ptr = xf16.ptr;
        }
        var parts: W4A16DecodeParts = std.mem.zeroes(W4A16DecodeParts);
        var total_ct: i32 = 0;
        for (list, 0..) |it, idx| {
            const ct: i32 = @intCast((it.w.n + bn - 1) / bn);
            parts.p[idx] = .{
                .w = it.w.codes,
                .bs = it.w.scales,
                .out = it.out,
                .scale = it.w.scale,
                .n = @intCast(it.w.n),
                .npad = @intCast(it.w.npad),
                .first_ct = total_ct,
                .col_tiles = ct,
            };
            total_ct += ct;
        }
        parts.count = @intCast(list.len);
        parts.total_ct = total_ct;
        const tiles_m = (x.rows + 127) / 128;
        const total_tiles = tiles_m * @as(usize, @intCast(total_ct));
        const grid_x = @min(@max(o.t.sms, 1) * 2, total_tiles);
        const band: usize = @max(1, @min(tiles_m, 4));
        var a: cuda.Args = .{};
        a.add(x_ptr);
        a.add(parts);
        a.add(@as(c_int, @intCast(x.rows)));
        a.add(@as(c_int, @intCast(x.width)));
        a.add(@as(c_int, @intCast(x.stride)));
        a.add(@as(c_int, @intCast(band)));
        try cuda.launch.launch(if (use_f16) o.t.w4a16_qkvg_prefill_f16_fn else o.t.w4a16_qkvg_prefill_fn, .{
            .grid = .{ .x = @intCast(grid_x), .y = 1, .z = 1 },
            .block = .{ .x = 128 },
            .shared = if (use_f16) (2 * 20992 + 32) else (2 * (128 * 64 * 2 + 64 * 32 + 64 * 4) + 32),
        }, o.t.s, &a);
        return true;
    }

    fn matmul(o: *Self, w: Weight, x: Rows, out: u64) !void {
        if (x.width != w.k) return error.DraftOperatorShape;
        if (try o.w4a16PrefillMany(x, &.{.{ .w = w, .out = out }})) return;
        if (x.rows >= 128 and w.mode == .fp4) {
            if (try cuda.nvfp4_prefill.matmul(o.t.prefill_v2, o.t.s, x.ptr, x.stride, x.rows, w, out, .bf16)) return;
        }
        if (try o.w4a16DecodeMany(x, &.{.{ .w = w, .out = out }}, false)) return;
        if (o.t.k.lane.partBytes(x.rows, w) > o.part.len) return error.LanePartTooSmall;
        try o.t.k.lane.matmul(o.t.s, x.ptr, x.stride, x.rows, w, out, o.part.ptr);
    }

    fn matmulFcMma4(o: *Self, w: Weight, x: Rows, out: u64) !void {
        if (x.width != w.k) return error.DraftOperatorShape;
        if (x.rows >= 64 and o.t.sm12x_fp4 and x.stride == x.width and w.k % 256 == 0 and w.npad % 128 == 0) {
            const saved_used = o.used;
            defer o.used = saved_used;
            const ac_buf = try o.take(x.rows, w.k / 4); // rows * (k / 2) bytes
            const as_buf = try o.take(x.rows, w.k / 32); // rows * (k / 16) bytes
            const act_buf = try o.take(1, x.rows * 2); // rows * 4 bytes
            {
                var qa: cuda.Args = .{};
                qa.add(x.ptr);
                qa.add(ac_buf.ptr);
                qa.add(as_buf.ptr);
                qa.add(act_buf.ptr);
                qa.add(@as(c_int, @intCast(w.k)));
                try o.launch(o.t.quant4_dyn_bf16_fn, @intCast(x.rows), 1, 256, 0, &qa);
            }
            const ct: i32 = @intCast((w.n + 127) / 128);
            var parts: W4A16DecodeParts = std.mem.zeroes(W4A16DecodeParts);
            parts.p[0] = .{
                .w = w.codes,
                .bs = w.scales,
                .out = out,
                .scale = w.scale,
                .n = @intCast(w.n),
                .npad = @intCast(w.npad),
                .first_ct = 0,
                .col_tiles = ct,
            };
            parts.count = 1;
            parts.total_ct = ct;
            const tiles_m = (x.rows + 127) / 128;
            const total_tiles = tiles_m * @as(usize, @intCast(ct));
            const band: usize = @max(1, @min(tiles_m, 8));
            if (o.t.prefill_tma) {
                const tmap_a = try o.t.d.encodeTensorMap2D(ac_buf.ptr, w.k / 2, x.rows, 64, 128, 2);
                const tmap_sa = try o.t.d.encodeTensorMap2D(as_buf.ptr, w.k / 16, x.rows, 16, 128, 0);
                var a: cuda.Args = .{};
                a.add(tmap_a);
                a.add(tmap_sa);
                a.add(act_buf.ptr);
                a.add(parts);
                a.add(@as(c_int, @intCast(x.rows)));
                a.add(@as(c_int, @intCast(w.k)));
                a.add(@as(c_int, @intCast(band)));
                try o.launch(o.t.nvfp4_gemm_many_bf16_dyn_tma_fn, @intCast(total_tiles), 1, 256, 0, &a);
            } else {
                var a: cuda.Args = .{};
                a.add(ac_buf.ptr);
                a.add(as_buf.ptr);
                a.add(act_buf.ptr);
                a.add(parts);
                a.add(@as(c_int, @intCast(x.rows)));
                a.add(@as(c_int, @intCast(w.k)));
                a.add(@as(c_int, @intCast(band)));
                try o.launch(o.t.nvfp4_gemm_many_bf16_dyn_fn, @intCast(total_tiles), 1, 256, 0, &a);
            }
            return;
        }
        if (try o.w4a16DecodeMany(x, &.{.{ .w = w, .out = out }}, true)) return;
        return error.DraftOperatorShape;
    }

    pub fn ops(o: *Self) op.Ops {
        return .{ .ptr = o, .vtable = if (o.pred_cb_dev != 0 and o.succ_cb_dev != 0) &vtable_gpu_select else &vtable };
    }

    fn of(p: *anyopaque) *Self {
        return @ptrCast(@alignCast(p));
    }

    const vtable: op.Ops.VTable = .{
        .begin = begin,
        .release = release,
        .project = project,
        .norm = norm,
        .embed = embed,
        .conv = conv,
        .rope = rope,
        .attention = attention_,
        .swiglu = swiglu,
        .mask_rows = maskRows,
        .head = head,
        .lattice = lattice,
        .lattices = lattices,
        .context_begin = contextBegin,
        .context_append = contextAppend,
        .context_commit = contextCommit,
        .context_stage = contextStage,
        .context_abort = contextAbort,
        .stream_append = streamAppend,
    };

    const vtable_gpu_select: op.Ops.VTable = .{
        .begin = begin,
        .release = release,
        .project = project,
        .norm = norm,
        .embed = embed,
        .conv = conv,
        .rope = rope,
        .attention = attention_,
        .swiglu = swiglu,
        .mask_rows = maskRows,
        .head = head,
        .lattice = lattice,
        .lattices = lattices,
        .context_begin = contextBegin,
        .context_append = contextAppend,
        .context_commit = contextCommit,
        .context_stage = contextStage,
        .context_abort = contextAbort,
        .stream_append = streamAppend,
        .select_trees = selectTrees,
    };

    fn begin(p: *anyopaque) !u64 {
        const o = of(p);
        o.views.clearRetainingCapacity();
        o.used = 0;
        o.cached_k = .{};
        o.cached_v = .{};
        o.cached_up = .{};
        o.batch_tx_count = 0;
        o.head_deferred = null;
        return 1;
    }

    fn release(_: *anyopaque, _: u64) void {}

    fn project(p: *anyopaque, _: u64, x: op.View, w: ck.Tensor, mode: op.Mode) !op.View {
        const o = of(p);
        if (mode != .bf16_reference) return error.DraftPreparationUnqualified;
        const in = try o.get(x);
        const bound = o.bound.get(key(w)) orelse return error.DFlash2UnboundWeight;
        switch (bound) {
            .lane => |m| {
                const y = try o.take(in.rows, m.n);
                try o.matmul(m, in, y.ptr);
                return o.view(y);
            },
            .fc => |m| {
                const y = try o.take(in.rows, m.n);
                try o.matmulFcMma4(m, in, y.ptr);
                return o.view(y);
            },
            // Block pass Q: fuse Q|K|V into one matmulMany launch!
            .q => |i| {
                const lw = o.layer_w[i];
                const yq = try o.take(in.rows, lw.q.n);
                const yk = try o.take(in.rows, lw.k.n);
                const yv = try o.take(in.rows, lw.v.n);
                const parts = [_]cuda.qmmf.Many{
                    .{ .w = lw.q, .out = yq.ptr },
                    .{ .w = lw.k, .out = yk.ptr },
                    .{ .w = lw.v, .out = yv.ptr },
                };
                if (!try o.w4a16DecodeMany(in, &parts, false)) {
                    try o.t.k.lane.matmulMany(o.t.s, in.ptr, in.stride, in.rows, &parts, o.part.ptr);
                }
                o.cached_k = .{ .layer = i, .input = in.ptr, .rows = in.rows, .view = yk };
                o.cached_v = .{ .layer = i, .input = in.ptr, .rows = in.rows, .view = yv };
                return o.view(yq);
            },
            // Absorb pass K (or cached K from Q|K|V): fuse K|V into one matmulMany launch!
            .k => |i| {
                if (o.cached_k.layer == i and o.cached_k.input == in.ptr and o.cached_k.rows == in.rows) {
                    return o.view(o.cached_k.view);
                }
                const lw = o.layer_w[i];
                const yk = try o.take(in.rows, lw.k.n);
                const yv = try o.take(in.rows, lw.v.n);
                const parts = [_]cuda.qmmf.Many{
                    .{ .w = lw.k, .out = yk.ptr },
                    .{ .w = lw.v, .out = yv.ptr },
                };
                if (!try o.w4a16PrefillMany(in, &parts) and !try o.w4a16DecodeMany(in, &parts, false)) {
                    try o.t.k.lane.matmulMany(o.t.s, in.ptr, in.stride, in.rows, &parts, o.part.ptr);
                }
                o.cached_v = .{ .layer = i, .input = in.ptr, .rows = in.rows, .view = yv };
                return o.view(yk);
            },
            .v => |i| {
                if (o.cached_v.layer == i and o.cached_v.input == in.ptr and o.cached_v.rows == in.rows) {
                    return o.view(o.cached_v.view);
                }
                const lw = o.layer_w[i];
                const yv = try o.take(in.rows, lw.v.n);
                try o.matmul(lw.v, in, yv.ptr);
                return o.view(yv);
            },
            // MLP gate: fuse gate|up into one matmulMany launch!
            .gate => |i| {
                const lw = o.layer_w[i];
                const yg = try o.take(in.rows, lw.gate.n);
                const yu = try o.take(in.rows, lw.up.n);
                const parts = [_]cuda.qmmf.Many{
                    .{ .w = lw.gate, .out = yg.ptr },
                    .{ .w = lw.up, .out = yu.ptr },
                };
                if (!try o.w4a16DecodeMany(in, &parts, false)) {
                    try o.t.k.lane.matmulMany(o.t.s, in.ptr, in.stride, in.rows, &parts, o.part.ptr);
                }
                o.cached_up = .{ .layer = i, .input = in.ptr, .rows = in.rows, .view = yu };
                return o.view(yg);
            },
            .up => |i| {
                if (o.cached_up.layer == i and o.cached_up.input == in.ptr and o.cached_up.rows == in.rows) {
                    return o.view(o.cached_up.view);
                }
                const lw = o.layer_w[i];
                const yu = try o.take(in.rows, lw.up.n);
                try o.matmul(lw.up, in, yu.ptr);
                return o.view(yu);
            },
            else => return error.DraftOperatorShape,
        }
    }

    fn norm(p: *anyopaque, _: u64, x: op.View, n: op.Norm) !op.View {
        const o = of(p);
        const w = switch (o.bound.get(key(n.weight)) orelse return error.DFlash2UnboundWeight) {
            .vector => |v| v,
            else => return error.DraftOperatorShape,
        };
        const in = try o.denseRow(x);
        if (in.width != @as(usize, n.heads) * n.head_dim) return error.DraftOperatorShape;
        var y = try o.take(in.rows, in.width);
        if (n.heads == 1 and in.width % 8 == 0 and !in.is_f16) {
            const out_f16 = key(n.weight) != o.final_norm_key and o.canProduceF16(in.rows);
            var a: cuda.Args = .{};
            a.add(in.ptr);
            a.add(w);
            a.add(y.ptr);
            a.add(@as(c_int, @intCast(in.width)));
            a.add(n.eps);
            a.add(@as(c_int, @intFromBool(out_f16)));
            try o.launch(o.t.rmsnorm_fn, @intCast(in.rows), 1, 256, 0, &a);
            y.is_f16 = out_f16;
            return o.view(y);
        }
        try o.t.k.norms.rms(o.t.s, in.ptr, .bf16, w, y.ptr, .bf16, in.rows * n.heads, n.head_dim, n.eps);
        return o.view(y);
    }

    /// Raw (un-normed) target W4A16_NVFP4 or BF16 embed_tokens lookup for DFlash-2.
    fn embed(p: *anyopaque, _: u64, _: ck.Linear, ids: []const u32) !op.View {
        const o = of(p);
        if (ids.len == 0 or ids.len > 128) return error.DraftOperatorShape;
        var words: [128]i32 = undefined;
        for (words[0..ids.len], ids) |*w, id| {
            if (id >= o.t.vocab) return error.DraftCandidateId;
            w.* = @intCast(id);
        }
        try o.put(at_ids, std.mem.sliceAsBytes(words[0..ids.len]));
        const y = try o.take(ids.len, o.t.hidden);
        var args: cuda.Args = .{};
        args.add(o.small.ptr + at_ids);
        if (o.t.embed.bf16 != 0) {
            args.add(o.t.embed.bf16);
            args.add(y.ptr);
            args.add(@as(c_int, @intCast(o.t.hidden)));
            args.add(@as(c_int, @intFromBool(o.t.embed_norm)));
            args.add(@as(f32, 1e-5));
            args.add(@as(u64, 0));
            try o.launch(o.t.embed_bf16_fn, @intCast(ids.len), 1, 256, 0, &args);
        } else {
            args.add(o.t.embed.codes);
            args.add(o.t.embed.scales);
            args.add(o.t.embed.global);
            args.add(y.ptr);
            args.add(@as(c_int, @intCast(o.t.hidden)));
            args.add(@as(c_int, @intFromBool(o.t.embed_norm)));
            args.add(@as(f32, 1e-5));
            args.add(@as(u64, 0));
            try o.launch(o.t.embed_fn, @intCast(ids.len), 1, 256, 0, &args);
        }
        return o.view(y);
    }

    fn conv(p: *anyopaque, _: u64, x: op.View, s: op.Conv) !op.View {
        const o = of(p);
        const base = switch (o.bound.get(key(s.base)) orelse return error.DFlash2UnboundWeight) {
            .base => |b| b,
            else => return error.DraftOperatorShape,
        };
        const in = try o.denseRow(x);
        const dyn = try o.denseRow(s.dynamic);
        const res: ?Rows = if (s.residual) |r| try o.denseRow(r) else null;
        if (s.group == 0 or in.width % s.group != 0 or s.block == 0 or s.branch > 1 or dyn.width != 4 * (in.width / s.group) or dyn.rows != in.rows) return error.DraftOperatorShape;
        var y = try o.take(in.rows, in.width);
        if (in.width % 8 == 0 and s.group % 8 == 0) {
            const out_f16 = (s.branch == 0 and res == null) and o.canProduceF16(in.rows);
            var args: cuda.Args = .{};
            args.add(in.ptr);
            args.add(dyn.ptr);
            args.add(base);
            args.add(if (res) |r| r.ptr else @as(u64, 0));
            args.add(y.ptr);
            args.add(@as(c_int, @intCast(in.rows)));
            args.add(@as(c_int, @intCast(in.width)));
            args.add(@as(c_int, @intCast(s.group)));
            args.add(@as(c_int, @intCast(s.block)));
            args.add(@as(c_int, @intCast(s.branch)));
            args.add(@as(c_int, @intFromBool(res != null)));
            args.add(@as(c_int, @intFromBool(in.is_f16)));
            args.add(@as(c_int, @intFromBool(out_f16)));
            try o.launch(o.t.df2_conv_fn, @intCast(((in.width >> 3) + 255) / 256), @intCast(in.rows), 256, 0, &args);
            y.is_f16 = out_f16;
            return o.view(y);
        }
        var args: cuda.Args = .{};
        for ([_]u64{ in.ptr, dyn.ptr, base, if (res) |r| r.ptr else 0 }) |v| args.add(v);
        args.add(ConvArg{ .rows = @intCast(in.rows), .width = @intCast(in.width), .group = s.group, .block = s.block, .branch = s.branch, .residual = @intFromBool(res != null) });
        args.add(y.ptr);
        try o.launch(o.conv_fn, @intCast((in.width + 255) / 256), @intCast(in.rows), 256, 0, &args);
        return o.view(y);
    }

    /// GPU NEOX RoPE using precomputed inv_freq on device (zero CPU trig/alloc).
    fn rope(p: *anyopaque, _: u64, x: op.View, r: op.Rotary) !op.View {
        const o = of(p);
        const in = try o.denseRow(x);
        if (r.positions.len != in.rows or in.rows == 0 or in.rows > 256 or in.width != @as(usize, r.heads) * r.dim or r.dim != 128) return error.DraftOperatorShape;
        var pos: [256]i32 = undefined;
        for (pos[0..in.rows], r.positions) |*q, at| q.* = std.math.cast(i32, at) orelse return error.DraftOperatorShape;
        const same_pos = in.rows == o.last_pos_len and std.mem.eql(i32, pos[0..in.rows], o.last_pos[0..o.last_pos_len]);
        if (!same_pos) {
            try o.put(at_pos, std.mem.sliceAsBytes(pos[0..in.rows]));
            @memcpy(o.last_pos[0..in.rows], pos[0..in.rows]);
            o.last_pos_len = in.rows;
        }
        const y = try o.take(in.rows, in.width);
        var args: cuda.Args = .{};
        args.add(in.ptr);
        args.add(o.small.ptr + at_pos);
        args.add(o.small.ptr + at_inv);
        args.add(y.ptr);
        args.add(@as(c_int, @intCast(in.rows)));
        args.add(@as(c_int, @intCast(r.heads)));
        try o.launch(o.t.rope_fn, @intCast(in.rows), r.heads, 64, 0, &args);
        return o.view(y);
    }

    /// Direct ring-buffer Tensor Core block attention (single-stream or batched S=2..4 in one launch, zero gather copy!).
    fn attention_(p: *anyopaque, _: u64, s: op.Attention) !op.View {
        const o = of(p);
        const c = o.c;
        if (s.layer >= c.layers or s.mask != .all_slots or c.head_dim != 128) return error.BadDraftContext;
        const q = try o.denseRow(s.query);
        const k = try o.denseRow(s.keys);
        const v = try o.denseRow(s.values);
        const rows = q.rows;
        if (rows == 0 or k.rows != rows or v.rows != rows) return error.DraftOperatorShape;

        const single = [1]op.Context{s.context};
        const ctxs = if (s.streams.len > 0) s.streams else &single;
        const n_streams = ctxs.len;
        if (n_streams == 0 or n_streams > 8) return error.BadDraftContext;
        const block_len: usize = if (s.streams.len > 0) s.block else rows;
        if (block_len == 0 or block_len > 16 or rows != n_streams * block_len) return error.DraftOperatorShape;

        const window: u64 = c.layerWindow(s.layer);
        var table: [16]u64 = undefined;
        var lens: [8]i32 = undefined;
        var begins: [8]i32 = undefined;
        var max_kept: usize = 0;

        for (ctxs, 0..) |ctx, j| {
            const x = try o.cacheOf(ctx.cache);
            const first = @max(ctx.begin, ctx.end -| (window - 1));
            if (x.end != ctx.end or first < x.begin) return error.BadDraftContext;
            const kept: usize = @intCast(ctx.end - first);
            max_kept = @max(max_kept, kept);
            table[2 * j] = x.keys[s.layer].ptr;
            table[2 * j + 1] = x.values[s.layer].ptr;
            lens[j] = @intCast(kept);
            begins[j] = @intCast(first % o.cap);
        }

        try o.put(at_table, std.mem.sliceAsBytes(table[0 .. 2 * n_streams]));
        try o.put(at_lens, std.mem.sliceAsBytes(lens[0..n_streams]));
        try o.put(at_begins, std.mem.sliceAsBytes(begins[0..n_streams]));

        var y = try o.take(rows, c.qWidth());
        const out_f16 = o.canProduceF16(rows);
        const reach: usize = if (c.full[s.layer]) max_kept + block_len else @intCast(window - 1);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        const smem: u32 = 2 * 32 * 16 * 16;

        var args: cuda.Args = .{};
        args.add(q.ptr);
        args.add(k.ptr);
        args.add(v.ptr);
        args.add(o.small.ptr + at_table);
        args.add(o.small.ptr + at_lens);
        args.add(o.small.ptr + at_begins);
        args.add(y.ptr);
        args.add(scale);
        args.add(@as(c_int, @intCast(reach)));
        args.add(@as(c_int, @intCast(o.cap)));
        args.add(@as(c_int, @intCast(c.heads)));
        args.add(@as(c_int, @intCast(c.kv_heads)));
        args.add(@as(c_int, @intCast(block_len)));
        args.add(@as(c_int, @intFromBool(c.causal)));
        args.add(@as(c_int, @intFromBool(out_f16)));
        try o.launch(o.t.ring_attn_fn, @intCast(n_streams), c.kv_heads, @intCast(32 * (c.heads / c.kv_heads)), smem, &args);
        y.is_f16 = out_f16;
        return o.view(y);
    }

    fn swiglu(p: *anyopaque, _: u64, gate: op.View, up: op.View) !op.View {
        const o = of(p);
        const g = try o.denseRow(gate);
        const u = try o.denseRow(up);
        if (g.rows != u.rows or g.width != u.width) return error.DraftOperatorShape;
        var y = try o.take(g.rows, g.width);
        const out_f16 = o.canProduceF16(g.rows);
        const n: i64 = @intCast(g.rows * g.width);
        var args: cuda.Args = .{};
        args.add(g.ptr);
        args.add(u.ptr);
        args.add(y.ptr);
        args.add(n);
        args.add(@as(c_int, @intFromBool(out_f16)));
        try o.launch(o.t.silu_fn, @intCast(@min(@as(usize, 65535), ((g.rows * g.width >> 3) + 255) / 256)), 1, 256, 0, &args);
        y.is_f16 = out_f16;
        return o.view(y);
    }

    fn maskRows(p: *anyopaque, _: u64, x: op.View, first: u32, count: u32) !op.View {
        const o = of(p);
        const r = try o.get(x);
        if (first + count > r.rows) return error.DraftOperatorShape;
        return o.view(.{ .ptr = r.ptr + @as(usize, first) * r.stride * 2, .rows = count, .width = r.width, .stride = r.stride, .is_f16 = r.is_f16 });
    }

    /// Target lm_head into FP32 logits_f32 (or deferred 2-stage 1-bit mma_fp4 shortlist fused in runTopK!).
    fn head(p: *anyopaque, _: u64, x: op.View) !op.Head {
        const o = of(p);
        const in = try o.denseRow(x);
        if (in.rows > dense.model.round_rows) return error.DraftOperatorShape;
        if (o.head_w1 != 0 and in.rows > 0 and in.rows <= 64) {
            o.head_deferred = in;
            return .{ .logits = try o.view(.{ .ptr = o.t.logits_f32, .rows = in.rows, .width = o.t.vocab, .stride = o.t.vocab }) };
        }
        if (o.t.fast_decode and in.rows > 0 and in.rows <= 64 and o.t.head.mode == .fp4 and o.t.head.npad % 128 == 0) {
            const bi: usize = if (in.rows <= 16) 0 else if (in.rows <= 32) 1 else 2;
            const bm: usize = if (bi == 0) 16 else if (bi == 1) 32 else 64;
            const bn: usize = if (bi == 0) 64 else 128;
            const smem: u32 = if (bi == 0) 17408 else if (bi == 1) 34816 else 38400;
            const rows_t = (in.rows + bm - 1) / bm;
            const cols_t = (o.t.head.n + bn - 1) / bn;
            var a: cuda.Args = .{};
            a.add(in.ptr);
            a.add(o.t.head.codes);
            a.add(o.t.head.scales);
            a.add(o.t.head.scale);
            a.add(o.t.logits_f32);
            a.add(@as(c_int, @intCast(in.rows)));
            a.add(@as(c_int, @intCast(o.t.head.n)));
            a.add(@as(c_int, @intCast(o.t.head.npad)));
            a.add(@as(c_int, @intCast(o.t.head.k)));
            a.add(@as(c_int, @intCast(in.stride)));
            a.add(@as(c_int, 1));
            try cuda.launch.launch(o.t.w4a16_decode_f32[bi], .{
                .grid = .{ .x = @intCast(rows_t * cols_t), .y = 1, .z = 1 },
                .block = .{ .x = 128 },
                .shared = smem,
                .pdl = o.t.k.lane.pdl,
            }, o.t.s, &a);
            return .{ .logits = try o.view(.{ .ptr = o.t.logits_f32, .rows = in.rows, .width = o.t.vocab, .stride = o.t.vocab }) };
        }
        if (o.t.k.lane.partBytes(in.rows, o.t.head) > o.part.len) return error.LanePartTooSmall;
        try o.t.k.lane.matmulF32(o.t.s, in.ptr, in.stride, in.rows, o.t.head, o.t.logits_f32, o.part.ptr);
        return .{ .logits = try o.view(.{ .ptr = o.t.logits_f32, .rows = in.rows, .width = o.t.vocab, .stride = o.t.vocab }) };
    }

    fn runTopK(o: *Self, logits_ptr: u64, out_rows: usize, vocab: usize, kw: u32, block_stride: usize) !void {
        if (o.head_deferred) |hin| {
            o.head_deferred = null;
            if (o.head_w1 != 0 and out_rows > 0 and out_rows <= 64) {
                const saved_topk_used = o.used;
                defer o.used = saved_topk_used;
                const k = o.t.hidden;
                const ac_buf = try o.take(out_rows, k / 4); // out_rows * (k/2) bytes
                const as_buf = try o.take(out_rows, k / 32); // out_rows * (k/16) bytes
                const act_buf = try o.take(1, out_rows * 2); // out_rows * 4 bytes
                const short_buf = try o.take(out_rows, head_max_u * 2); // out_rows * head_max_u * 4 bytes
                const d_count = o.head_aux;
                const d_rmax = o.head_aux + 256;
                const d_hist = o.head_aux + 512;
                const bi: usize = if (out_rows <= 16) 0 else if (out_rows <= 32) 1 else 2;
                {
                    var a: cuda.Args = .{};
                    a.add(hin.ptr);
                    a.add(@as(c_int, @intCast(out_rows)));
                    a.add(@as(c_int, @intCast(k)));
                    a.add(@as(c_int, @intCast(block_stride)));
                    a.add(ac_buf.ptr);
                    a.add(as_buf.ptr);
                    a.add(act_buf.ptr);
                    a.add(d_rmax);
                    a.add(d_hist);
                    try o.launch(o.t.quant_h_nvfp4_fn, @intCast(out_rows), 1, 256, 0, &a);
                }
                {
                    const grid_x = (o.t.head.npad / 64 + 3) / 4;
                    var a: cuda.Args = .{};
                    a.add(ac_buf.ptr);
                    a.add(as_buf.ptr);
                    a.add(act_buf.ptr);
                    a.add(o.head_w1);
                    a.add(o.head_sb64);
                    a.add(o.t.head.scale);
                    a.add(logits_ptr);
                    a.add(d_rmax);
                    a.add(@as(c_int, @intCast(out_rows)));
                    a.add(@as(c_int, @intCast(vocab)));
                    a.add(@as(c_int, @intCast(o.t.head.npad)));
                    a.add(@as(c_int, @intCast(k)));
                    try o.launch(o.t.head_screen_fn[bi], @intCast(grid_x), 1, 128, 0, &a);
                }
                {
                    var a: cuda.Args = .{};
                    a.add(logits_ptr);
                    a.add(d_rmax);
                    a.add(d_hist);
                    a.add(@as(c_int, @intCast(out_rows)));
                    a.add(@as(c_int, @intCast(vocab)));
                    try o.launch(o.t.shortlist_hist_fn, @intCast(out_rows), 4, 256, 0, &a);
                }
                {
                    const k1_eff: u32 = if (out_rows <= 16) o.t.head_shortlist_k1 else if (out_rows <= 32) @min(o.t.head_shortlist_k1, 640) else @min(o.t.head_shortlist_k1, 512);
                    var a: cuda.Args = .{};
                    a.add(logits_ptr);
                    a.add(d_rmax);
                    a.add(d_hist);
                    a.add(o.head_bitset);
                    a.add(@as(c_int, @intCast(out_rows)));
                    a.add(@as(c_int, @intCast(vocab)));
                    a.add(@as(c_int, @intCast(k1_eff)));
                    try o.launch(o.t.shortlist_mark_fn, @intCast(out_rows), 4, 256, 0, &a);
                }
                {
                    var a: cuda.Args = .{};
                    a.add(o.head_bitset);
                    a.add(o.head_ids);
                    a.add(d_count);
                    a.add(@as(c_int, @intCast((vocab + 31) / 32)));
                    a.add(@as(c_int, @intCast(head_max_u)));
                    try o.launch(o.t.shortlist_compact_fn, 1, 1, 256, 0, &a);
                }
                {
                    var a: cuda.Args = .{};
                    a.add(hin.ptr);
                    a.add(o.t.head.codes);
                    a.add(o.t.head.scales);
                    a.add(o.t.head.scale);
                    a.add(o.head_ids);
                    a.add(d_count);
                    a.add(short_buf.ptr);
                    a.add(@as(c_int, @intCast(out_rows)));
                    a.add(@as(c_int, @intCast(k)));
                    a.add(@as(c_int, @intCast(block_stride)));
                    a.add(@as(c_int, @intCast(head_max_u)));
                    try o.launch(o.t.head_exact_shortlist_fn[bi], @intCast(head_max_u / 64), 1, 128, 0, &a);
                }
                {
                    var a: cuda.Args = .{};
                    a.add(short_buf.ptr);
                    a.add(o.head_ids);
                    a.add(d_count);
                    a.add(@as(c_int, @intCast(out_rows)));
                    a.add(@as(c_int, @intCast(kw)));
                    a.add(@as(c_int, @intCast(head_max_u)));
                    a.add(o.t.out_mult);
                    a.add(o.t.softcap);
                    a.add(o.small.ptr + at_vals);
                    a.add(o.small.ptr + at_top);
                    try o.launch(o.t.topk_shortlist_fn, @intCast(out_rows), 1, 256, 0, &a);
                }
                return;
            }
        }
        var a1: cuda.Args = .{};
        a1.add(logits_ptr);
        a1.add(@as(c_int, @intCast(out_rows)));
        a1.add(@as(c_int, @intCast(vocab)));
        a1.add(@as(c_int, @intCast(kw)));
        a1.add(@as(c_int, @intCast(block_stride)));
        a1.add(o.small.ptr + at_split_vals);
        a1.add(o.small.ptr + at_split_ids);
        try o.launch(o.t.topk_split_fn, @intCast(out_rows), topk_splits, 256, 0, &a1);

        var a2: cuda.Args = .{};
        a2.add(o.small.ptr + at_split_vals);
        a2.add(o.small.ptr + at_split_ids);
        a2.add(@as(c_int, @intCast(out_rows)));
        a2.add(@as(c_int, @intCast(kw)));
        a2.add(@as(c_int, @intCast(topk_splits)));
        a2.add(o.t.out_mult);
        a2.add(o.t.softcap);
        a2.add(o.small.ptr + at_vals);
        a2.add(o.small.ptr + at_top);
        try o.launch(o.t.topk_merge_fn, @intCast(out_rows), 1, 256, 0, &a2);
    }

    /// Fused GPU top-k + coupled Gumbel-max tree selection for 1..max_batch streams (zero CPU codebook reads!).
    fn selectTrees(p: *anyopaque, _: u64, h: op.Head, projected: op.View, c: dcfg.Config, block: u32, reqs: []const op.SelectReq, outs: []op.SelectOut) !void {
        const o = of(p);
        const logits = try o.denseRow(h.logits);
        const hidden = try o.denseRow(projected);
        const n_streams = reqs.len;
        const kw = @max(c.topk, topk_read);
        if (n_streams == 0 or n_streams > 8 or n_streams != outs.len or block < 2 or hidden.width != 256 or kw > 64) return error.DraftOperatorShape;
        const depth: usize = block - 1;
        const total_out_rows = n_streams * depth;
        const block_stride: usize = if (n_streams > 1) block else 0;
        const proj_stride: usize = if (n_streams > 1) block else depth;
        const proj_offset: usize = if (n_streams > 1) 1 else 0;
        if (total_out_rows > 64 or total_out_rows * kw > 4096) return error.DraftOperatorShape;

        try o.runTopK(logits.ptr, total_out_rows, logits.width, kw, block_stride);

        var dev_params: [8]SelectStreamParam = undefined;
        for (reqs, 0..) |r, s| {
            dev_params[s] = .{
                .first_pos = r.first_position,
                .seed = r.seed,
                .anchor = r.anchor,
                .nodes = r.nodes,
                .children = r.children,
                .top_k = r.top_k,
                .is_sampled = @intFromBool(r.is_sampled),
                .use_tree = @intFromBool(r.use_tree),
                .temperature = r.temperature,
                .top_p = r.top_p,
                .min_p = r.min_p,
                .tau = r.tau,
                .edge_w = r.edge,
                .noise_w = r.noise_weight,
                .top_p_slack = r.top_p_slack,
                .edge_w0 = r.edge0,
                .tau_slope = r.tau_slope,
                .soft_p = if (r.nodes > 15) r.soft_p else 0.0,
                .depth_decay = r.depth_decay,
                .noise_slope = r.noise_slope,
                .chance_scale = r.chance_scale,
            };
        }
        try o.put(at_sel_params, std.mem.sliceAsBytes(dev_params[0..n_streams]));

        const succ_buf = try o.take(total_out_rows * kw, 256);
        const pred_buf = try o.take(total_out_rows * kw, 256);
        const pred_anc_buf = try o.take(n_streams, 256);
        {
            var ga: cuda.Args = .{};
            ga.add(o.small.ptr + at_top);
            ga.add(o.succ_cb_dev);
            ga.add(o.pred_cb_dev);
            ga.add(o.small.ptr + at_sel_params);
            ga.add(succ_buf.ptr);
            ga.add(pred_buf.ptr);
            ga.add(pred_anc_buf.ptr);
            ga.add(@as(c_int, @intCast(depth)));
            ga.add(@as(c_int, @intCast(kw)));
            ga.add(@as(c_int, @intCast(logits.width)));
            try o.launch(o.t.gather_succ_fn, @intCast(depth * 4), @intCast(n_streams), 256, 0, &ga);
        }

        var a: cuda.Args = .{};
        a.add(o.small.ptr + at_vals);
        a.add(o.small.ptr + at_top);
        a.add(hidden.ptr);
        a.add(pred_buf.ptr);
        a.add(pred_anc_buf.ptr);
        a.add(succ_buf.ptr);
        a.add(o.small.ptr + at_sel_params);
        a.add(o.small.ptr + at_sel_outs);
        a.add(@as(c_int, @intCast(depth)));
        a.add(@as(c_int, @intCast(kw)));
        a.add(@as(c_int, @intCast(logits.width)));
        a.add(@as(c_int, @intCast(proj_stride)));
        a.add(@as(c_int, @intCast(proj_offset)));
        try o.launch(o.t.select_tree_fn, @intCast(n_streams), 1, 256, 0, &a);

        var dev_outs: [8]SelectTreeOutDev = undefined;
        try o.t.s.synchronize();
        try o.small.download(at_sel_outs, std.mem.sliceAsBytes(dev_outs[0..n_streams]));
        for (o.caches) |*x| x.staged = null;

        for (0..n_streams) |s| {
            if (dev_outs[s].count == 0xffffffff) return error.DraftLatticeFinite;
            outs[s] = .{
                .count = dev_outs[s].count,
                .tokens = dev_outs[s].tokens,
                .parents = dev_outs[s].parents,
                .chances = dev_outs[s].chances,
            };
        }
    }

    fn lattice(p: *anyopaque, _: u64, h: op.Head, projected: op.View, c: dcfg.Config) !op.Lattice {
        const o = of(p);
        const logits = try o.denseRow(h.logits);
        const hidden = try o.denseRow(projected);
        const rows = logits.rows;
        const kw = @max(c.topk, topk_read);
        if (h.token_ids != null or hidden.width != c.rank or hidden.rows != rows or kw > 64 or rows * kw > 4096) return error.DraftOperatorShape;
        try o.runTopK(logits.ptr, rows, logits.width, kw, 0);

        var out: op.Lattice = .{
            .gpa = o.a,
            .depth = @intCast(rows),
            .topk = kw,
            .rank = c.rank,
            .candidates = try o.a.alloc(u32, rows * kw),
            .unary = undefined,
            .projected = undefined,
        };
        errdefer o.a.free(out.candidates);
        out.unary = try o.a.alloc(f32, out.candidates.len);
        errdefer o.a.free(out.unary);
        out.projected = try o.a.alloc(f32, rows * c.rank);
        errdefer o.a.free(out.projected);
        const raw = try o.a.alloc(u16, out.projected.len);
        defer o.a.free(raw);
        try o.t.s.synchronize();
        try o.small.download(at_vals, std.mem.sliceAsBytes(out.unary));
        try o.small.download(at_top, std.mem.sliceAsBytes(out.candidates));
        const rows_buf: Buffer = .{ .d = o.t.d, .ptr = hidden.ptr, .len = raw.len * 2, .borrowed = true };
        try rows_buf.download(0, std.mem.sliceAsBytes(raw));
        for (o.caches) |*x| x.staged = null;
        for (out.projected, raw) |*f, r| f.* = @bitCast(@as(u32, r) << 16);
        for (out.candidates, out.unary) |id, v| if (id >= logits.width or !std.math.isFinite(v)) return error.DraftLatticeFinite;
        return out;
    }

    /// Batched multi-stream lattice readback (skips each stream's anchor row in one fused topk kernel + one sync!).
    fn lattices(p: *anyopaque, _: u64, h: op.Head, projected: op.View, c: dcfg.Config, block: u32, out: []op.Lattice) !void {
        const o = of(p);
        const logits = try o.denseRow(h.logits);
        const hidden = try o.denseRow(projected);
        const n_streams = out.len;
        const kw = @max(c.topk, topk_read);
        if (n_streams == 0 or block < 2 or logits.rows != n_streams * block or hidden.rows != n_streams * block or hidden.width != c.rank or kw > 64) return error.DraftOperatorShape;
        const depth: usize = block - 1;
        const total_out_rows = n_streams * depth;
        if (total_out_rows * kw > 4096) return error.DraftOperatorShape;

        try o.runTopK(logits.ptr, total_out_rows, logits.width, kw, block);

        const all_vals = try o.a.alloc(f32, total_out_rows * kw);
        defer o.a.free(all_vals);
        const all_ids = try o.a.alloc(u32, total_out_rows * kw);
        defer o.a.free(all_ids);
        const raw = try o.a.alloc(u16, n_streams * block * c.rank);
        defer o.a.free(raw);

        try o.t.s.synchronize();
        try o.small.download(at_vals, std.mem.sliceAsBytes(all_vals));
        try o.small.download(at_top, std.mem.sliceAsBytes(all_ids));
        const rows_buf: Buffer = .{ .d = o.t.d, .ptr = hidden.ptr, .len = raw.len * 2, .borrowed = true };
        try rows_buf.download(0, std.mem.sliceAsBytes(raw));
        for (o.caches) |*x| x.staged = null;

        var built: usize = 0;
        errdefer for (out[0..built]) |*l| l.deinit();
        const per_stream_k = depth * kw;
        for (0..n_streams) |s| {
            const cands = try o.a.alloc(u32, per_stream_k);
            errdefer o.a.free(cands);
            const unary = try o.a.alloc(f32, per_stream_k);
            errdefer o.a.free(unary);
            const proj = try o.a.alloc(f32, depth * c.rank);
            errdefer o.a.free(proj);

            @memcpy(cands, all_ids[s * per_stream_k ..][0..per_stream_k]);
            @memcpy(unary, all_vals[s * per_stream_k ..][0..per_stream_k]);
            const raw_slice = raw[(s * block + 1) * c.rank ..][0 .. depth * c.rank];
            for (proj, raw_slice) |*f, r| f.* = @bitCast(@as(u32, r) << 16);
            for (cands, unary) |id, v| if (id >= logits.width or !std.math.isFinite(v)) return error.DraftLatticeFinite;

            out[s] = .{
                .gpa = o.a,
                .depth = @intCast(depth),
                .topk = kw,
                .rank = c.rank,
                .candidates = cands,
                .unary = unary,
                .projected = proj,
            };
            built += 1;
        }
    }

    fn streamAppend(p: *anyopaque, frame: u64, stream_idx: u32, layer: u32, keys: op.View, values: op.View, positions: []const u64) !void {
        const o = of(p);
        if (stream_idx >= o.batch_tx_count) return error.BadDraftContext;
        return contextAppend(p, o.batch_txs[stream_idx], frame, layer, keys, values, positions);
    }

    fn contextBegin(p: *anyopaque, context: op.Context) !u64 {
        const o = of(p);
        const x = try o.cacheOf(context.cache);
        if (x.pending or x.staged != null) return error.BadDraftContext;
        if (x.begin == x.end and context.begin == context.end) {
            x.begin = context.end;
            x.end = context.end;
        }
        if (x.end != context.end or x.begin > context.begin) return error.BadDraftContext;
        x.pending = true;
        if (o.batch_tx_count < o.batch_txs.len) {
            o.batch_txs[o.batch_tx_count] = context.cache;
            o.batch_tx_count += 1;
        }
        return context.cache;
    }

    fn contextAppend(p: *anyopaque, t: u64, _: u64, layer: u32, keys: op.View, values: op.View, positions: []const u64) !void {
        const o = of(p);
        const x = try o.cacheOf(t);
        if (!x.pending or layer >= o.c.layers or positions.len == 0 or positions.len > absorb_rows) return error.BadCommittedTaps;
        for (positions, 0..) |pos, i| if (pos != positions[0] + i) return error.BadCommittedTaps;
        const row = @as(usize, o.c.kvWidth()) * 2;
        const at: usize = @intCast(positions[0] % o.cap);
        const first = @min(positions.len, o.cap - at);
        for ([_]op.View{ keys, values }, [_][]Buffer{ x.keys, x.values }) |v, ring| {
            const src = try o.denseRow(v);
            if (src.rows != positions.len or src.width != o.c.kvWidth()) return error.DraftOperatorShape;
            try o.copy(ring[layer].ptr + at * row, src.ptr, first * row);
            if (first < positions.len) try o.copy(ring[layer].ptr, src.ptr + first * row, (positions.len - first) * row);
        }
    }

    fn copy(o: *Self, to: u64, from: u64, n: usize) !void {
        try o.t.d.check(o.t.d.api.cuMemcpyDtoDAsync_v2(to, from, n, o.t.s.handle), "cuMemcpyDtoDAsync");
    }

    fn ready(o: *Self, t: u64, next: op.Context) !*Cache {
        const x = try o.cacheOf(t);
        if (!x.pending or next.cache != t or next.end < x.end or next.end - next.begin >= o.cap) return error.BadDraftContext;
        return x;
    }

    fn contextCommit(p: *anyopaque, t: u64, _: u64, next: op.Context) !void {
        const x = try of(p).ready(t, next);
        x.begin = next.begin;
        x.end = next.end;
        x.pending = false;
    }

    fn contextStage(p: *anyopaque, t: u64, _: u64, next: op.Context) !void {
        const x = try of(p).ready(t, next);
        x.staged = .{ x.begin, x.end };
        x.begin = next.begin;
        x.end = next.end;
        x.pending = false;
    }

    fn contextAbort(p: *anyopaque, t: u64) void {
        const x = of(p).cacheOf(t) catch return;
        x.pending = false;
        if (x.staged) |old| {
            x.begin = old[0];
            x.end = old[1];
        }
        x.staged = null;
    }
};

pub fn Drafter(comptime R: type) type {
    const Dense = dense.backend.Dense(R);
    const Inner = df.drafter.Drafter(lanes);
    return struct {
        const Self = @This();
        gpa: std.mem.Allocator,
        b: *Dense,
        ckp: core.Checkpoint,
        graph: dw.Graph,
        ops: *Ops,
        inner: Inner,

        pub fn init(gpa: std.mem.Allocator, io: std.Io, b: *Dense, dir: []const u8) !*Self {
            const g = b.m.g;
            const c = try readDraftConfig(gpa, io, dir, g.hidden, g.vocab, g.layers);
            var ckp = try core.Checkpoint.openModel(gpa, io, dir);
            errdefer ckp.close();

            const x = try gpa.create(Self);
            errdefer gpa.destroy(x);
            x.* = .{ .gpa = gpa, .b = b, .ckp = ckp, .graph = undefined, .ops = undefined, .inner = undefined };
            const e = b.e;
            const target_info: TargetInfo = .{
                .d = b.d,
                .s = e.s,
                .k = e.k,
                .prefill_v2 = e.own.prefill_v2,
                .embed = e.w.embed,
                .head = e.w.head,
                .embed_fn = e.own.embed_fn,
                .embed_bf16_fn = e.own.embed_bf16_fn,
                .rmsnorm_fn = e.own.rmsnorm_fn,
                .silu_fn = e.own.silu_fn,
                .df2_conv_fn = e.own.df2_conv_fn,
                .rope_fn = e.own.df2_rope_fn,
                .ring_attn_fn = e.own.df2_ring_attn_fn,
                .softcap_topk16_fn = e.own.df2_softcap_topk16_fn,
                .topk_split_fn = e.own.df2_topk_split_fn,
                .topk_merge_fn = e.own.df2_topk_merge_fn,
                .gather_succ_fn = e.own.df2_gather_succ_fn,
                .select_tree_fn = e.own.df2_select_tree_fn,
                .build_head1bit_mean_fn = e.own.df2_build_head1bit_mean_fn,
                .build_head1bit_pack_fn = e.own.df2_build_head1bit_pack_fn,
                .quant_h_nvfp4_fn = e.own.df2_quant_h_nvfp4_fn,
                .head_screen_fn = e.own.df2_head_screen_fn,
                .shortlist_hist_fn = e.own.df2_shortlist_hist_fn,
                .shortlist_mark_fn = e.own.df2_shortlist_mark_fn,
                .shortlist_compact_fn = e.own.df2_shortlist_compact_fn,
                .head_exact_shortlist_fn = e.own.df2_head_exact_shortlist_fn,
                .topk_shortlist_fn = e.own.df2_topk_shortlist_fn,
                .w4a16_decode_many = e.own.w4a16_decode_many,
                .w4a16_decode_many_mma4 = e.own.w4a16_decode_many_mma4,
                .w4a16_decode_many_bn64 = e.own.w4a16_decode_many_bn64,
                .w4a16_decode_many_f16 = e.own.w4a16_decode_many_f16,
                .w4a16_decode_many_f16_mma4 = e.own.w4a16_decode_many_f16_mma4,
                .w4a16_decode_many64_bn32_f16 = e.own.w4a16_decode_many64_bn32_f16,
                .w4a16_decode_f32 = e.own.w4a16_decode_f32,
                .w4a16_qkvg_prefill_fn = e.own.w4a16_qkvg_prefill_fn,
                .w4a16_qkvg_prefill_f16_fn = e.own.w4a16_qkvg_prefill_f16_fn,
                .quant4_dyn_bf16_fn = e.own.quant4_dyn_bf16_fn,
                .nvfp4_gemm_many_bf16_dyn_fn = e.own.nvfp4_gemm_many_bf16_dyn_fn,
                .nvfp4_gemm_many_bf16_dyn_tma_fn = e.own.nvfp4_gemm_many_bf16_dyn_tma_fn,
                .qmmf_to_mma4_fn = e.own.qmmf_to_mma4_fn,
                .prefill_tma = e.own.prefill_tma,
                .bf16_to_nvfp4_raw_fn = e.own.bf16_to_nvfp4_raw_fn,
                .bf16_to_fp8_raw_fn = e.own.bf16_to_fp8_raw_fn,
                .bf16_to_f16_fn = e.own.bf16_to_f16_fn,
                .sms = e.own.sms,
                .fast_decode = e.own.fast_decode,
                .decode_f16 = e.own.decode_f16,
                .sm12x_fp4 = e.own.sm12x_fp4,
                .head_shortlist_k1 = envInt(u32, "TF_MG_DF2_HEAD_SHORTLIST", 1024),
                .conv_quant = envInt(u32, "TF_MG_DF2_CONV_QUANT", 4),
                .gpu_select = envBool("TF_MG_DF2_GPU_SELECT", true),
                .logits_f32 = e.own.logits_f32.ptr,
                .out_mult = envFloat(f32, "TF_MG_DF2_OUT_MULT", 1.0),
                .softcap = envFloat(f32, "TF_MG_DF2_SOFTCAP", 0.0),
                .embed_norm = envBool("TF_MG_DF2_EMBED_NORM", false),
                .hidden = g.hidden,
                .vocab = g.vocab,
            };
            x.ops = try Ops.init(gpa, target_info, c, &x.ckp, &x.graph, dense.backend.round_rows);
            errdefer {
                x.ops.deinit();
                x.graph.deinit();
            }
            var inner = try Inner.init(
                gpa,
                x.ops.ops(),
                &x.graph,
                .{ .ptr = x, .taps = taps, .cache = cache, .taps_stacked = tapsStacked, .taps_rows = tapsRows, .taps_stacked_rows = tapsStackedRows },
                c.depth(),
                step_ms,
                dense.backend.round_rows,
            );
            inner.stream_bytes = Ops.slotBytes(c);
            inner.lone_only = false;
            inner.batched = true;
            inner.window_costs = &gb10_window_costs;
            inner.shared_costs = &gb10_shared_costs;
            inner.tree_nodes = envInt(u32, "TF_MG_DF2_NODES", 63);
            inner.shared_cap = envInt(u32, "TF_MG_DF2_SHARED_CAP", 31);
            inner.c4_cap = envInt(u32, "TF_MG_DF2_C4_CAP", 15);
            inner.shared_blk_c2 = envInt(u32, "TF_MG_DF2_C2_BLK", 16);
            inner.shared_blk_c4 = envInt(u32, "TF_MG_DF2_C4_BLK", 16);
            inner.block_sampled = envInt(u32, "TF_MG_DF2_BLOCK_SAMPLED", 16);
            inner.tree_children = envInt(u32, "TF_MG_DF2_CHILDREN", 6);
            inner.tree_tau = envFloat(f64, "TF_MG_DF2_TAU", 1.6);
            inner.tree_edge = envFloat(f64, "TF_MG_DF2_EDGE", 1.0);
            inner.tree_edge0 = envFloat(f64, "TF_MG_DF2_EDGE0", inner.tree_edge);
            inner.tree_tau_slope = envFloat(f64, "TF_MG_DF2_TAU_SLOPE", 0.0);
            inner.tree_soft_p = envFloat(f64, "TF_MG_DF2_SOFT_P", 1.0);
            inner.tree_depth_decay = envFloat(f64, "TF_MG_DF2_DEPTH_DECAY", 1.0);
            inner.tree_noise = envFloat(f64, "TF_MG_DF2_NOISE", 1.0);
            inner.tree_noise_slope = envFloat(f64, "TF_MG_DF2_NOISE_SLOPE", 0.0);
            inner.tree_chance_scale = envFloat(f64, "TF_MG_DF2_CHANCE_SCALE", 1.0);
            inner.top_p_slack = envFloat(f64, "TF_MG_DF2_SLACK", 0.01);
            x.inner = inner;
            std.log.info("muse_glimmer: loaded W4A16_NVFP4 DFlash-2 drafter (layers={d}, block={d}, taps={any}, topk={d}, gpu_sel={}, head1bit_k1={d}, conv_q={d}, out_mult={d:.2}, softcap={d:.1}, tree={d}/{d}/{d}, ch={d}, tau={d:.2}, batched=true)", .{ c.layers, c.block, c.tapIds(), topk_read, target_info.gpu_select, if (x.ops.head_w1 != 0) target_info.head_shortlist_k1 else 0, target_info.conv_quant, target_info.out_mult, target_info.softcap, inner.tree_nodes, inner.shared_cap, inner.c4_cap, inner.tree_children, inner.tree_tau });
            return x;
        }

        pub fn deinit(x: *Self) void {
            x.inner.deinit();
            x.ops.deinit();
            x.graph.deinit();
            x.ckp.close();
            x.gpa.destroy(x);
        }

        pub fn drafter(x: *Self) lanes.drafter.Drafter {
            return x.inner.drafter();
        }

        fn of(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }

        fn taps(p: *anyopaque, s: *lanes.Stream, start: u64, count: u32) anyerror!op.View {
            const x = of(p);
            const f = try x.b.backend().features(s, x.graph.config.tapIds(), start, count);
            if (f.space != .device or f.dtype != .bf16 or f.rows != count or f.row_bytes != x.graph.config.tapWidth() * 2) return error.DFlash2TapWidth;
            return x.ops.tapView(f.buffer + f.offset, count);
        }

        fn tapsRows(p: *anyopaque, s: *lanes.Stream, start: u64, rows: []const u32) anyerror!op.View {
            const x = of(p);
            if (rows.len == 0 or rows.len > 16) return error.DFlash2TreeRows;
            const span_n: u32 = rows[rows.len - 1] + 1;
            const row_bytes = x.graph.config.tapWidth() * 2;
            const f = try x.b.backend().features(s, x.graph.config.tapIds(), start, span_n);
            if (f.space != .device or f.dtype != .bf16 or f.rows != span_n or f.row_bytes != row_bytes) return error.DFlash2TapWidth;
            for (rows, 0..) |r, j| {
                if (r >= span_n) return error.DFlash2TreeRows;
                try x.ops.copy(x.ops.tree_taps.ptr + j * row_bytes, f.buffer + f.offset + @as(usize, r) * row_bytes, row_bytes);
            }
            return x.ops.tapView(x.ops.tree_taps.ptr, @intCast(rows.len));
        }

        fn tapsStacked(p: *anyopaque, streams: []const *lanes.Stream, starts: []const u64, counts: []const u32) anyerror!op.View {
            var nulls: [df.drafter.max_batch]?[]const u32 = @splat(null);
            return tapsStackedRows(p, streams, starts, counts, nulls[0..streams.len]);
        }

        fn tapsStackedRows(p: *anyopaque, streams: []const *lanes.Stream, starts: []const u64, counts: []const u32, rows_list: []const ?[]const u32) anyerror!op.View {
            const x = of(p);
            const tap_w = x.graph.config.tapWidth();
            const row_bytes = tap_w * 2;
            var total: usize = 0;
            for (counts) |cnt| total += cnt;
            if (total == 0 or total > absorb_rows) return error.DFlash2AbsorbRows;
            const dst = try x.ops.take(total, tap_w);
            var off: usize = 0;
            for (streams, starts, counts, rows_list) |s, start, cnt, opt_rows| {
                if (opt_rows) |rs| {
                    if (rs.len != cnt) return error.DFlash2TreeRows;
                    const span_n: u32 = rs[rs.len - 1] + 1;
                    const f = try x.b.backend().features(s, x.graph.config.tapIds(), start, span_n);
                    if (f.space != .device or f.dtype != .bf16 or f.rows != span_n or f.row_bytes != row_bytes) return error.DFlash2TapWidth;
                    for (rs, 0..) |r, j| {
                        if (r >= span_n) return error.DFlash2TreeRows;
                        try x.ops.copy(dst.ptr + (off + j) * row_bytes, f.buffer + f.offset + @as(usize, r) * row_bytes, row_bytes);
                    }
                    off += cnt;
                } else {
                    const f = try x.b.backend().features(s, x.graph.config.tapIds(), start, cnt);
                    if (f.space != .device or f.dtype != .bf16 or f.rows != cnt or f.row_bytes != row_bytes) return error.DFlash2TapWidth;
                    try x.ops.copy(dst.ptr + off * row_bytes, f.buffer + f.offset, @as(usize, cnt) * row_bytes);
                    off += cnt;
                }
            }
            return x.ops.view(dst);
        }

        fn cache(p: *anyopaque, s: *lanes.Stream) anyerror!u64 {
            const x = of(p);
            for (x.inner.entries, 0..) |e, i| if (e.stream == s) return x.ops.reset(i);
            for (x.inner.entries, 0..) |e, i| if (e.stream == null) return x.ops.reset(i);
            return error.DFlash2TooManyStreams;
        }

        pub fn explain(err: anyerror) ?[]const u8 {
            return dense.dflash2.words(err);
        }
    };
}
