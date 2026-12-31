//! Live Metal GPU 0-ULP exactness suite for lossless Ling-3.3 (Metal 3 and Metal 4 NAX).
const std = @import("std");
const mtl = @import("metal");
const ling = @import("ling");

const H: u32 = 512;
const V: u32 = 1024;
const HEADS: u32 = 4;
const KDA_D: u32 = 128;
const CONV: u32 = 4;
const Q_LORA: u32 = 512;
const KV_LORA: u32 = 512;
const NOPE: u32 = 128;
const V_DIM: u32 = 128;
const ROPE: u32 = 64;
const IDX_HEADS: u32 = 4;
const IDX_DIM: u32 = 128;
const IDX_RATIO: u32 = 4;
const DENSE_I: u32 = 256;
const MOE_I: u32 = 128;
const EXPERTS: u32 = 16;
const TOPK: u32 = 4;

const synth_config_json =
    \\{
    \\  "architectures": ["BailingMoeV3ForCausalLM"],
    \\  "model_type": "bailing_hybrid",
    \\  "hidden_size": 512,
    \\  "num_hidden_layers": 2,
    \\  "vocab_size": 1024,
    \\  "rms_norm_eps": 1e-6,
    \\  "max_position_embeddings": 8192,
    \\  "layer_group_size": [1, 0],
    \\  "first_k_dense_replace": 1,
    \\  "intermediate_size": 256,
    \\  "moe_intermediate_size": 128,
    \\  "moe_shared_expert_intermediate_size": 128,
    \\  "num_shared_experts": 1,
    \\  "num_attention_heads": 4,
    \\  "num_key_value_heads": 4,
    \\  "head_dim": 128,
    \\  "short_conv_kernel_size": 4,
    \\  "no_kda_lora": true,
    \\  "kda_safe_gate": true,
    \\  "kda_lower_bound": -5.0,
    \\  "q_lora_rank": 512,
    \\  "kv_lora_rank": 512,
    \\  "qk_nope_head_dim": 128,
    \\  "qk_rope_head_dim": 64,
    \\  "v_head_dim": 128,
    \\  "rope_theta": 20000000,
    \\  "rope_interleave": true,
    \\  "gated_attention_proj_granularity_type": "head_wise",
    \\  "index_compress_ratio": 4,
    \\  "index_topk": 8,
    \\  "index_n_heads": 4,
    \\  "index_head_dim": 128,
    \\  "index_k_norm_type": "LayerNorm",
    \\  "index_k_norm_eps": 1e-6,
    \\  "index_weighted_pooling": true,
    \\  "indexer_rope_interleave": true,
    \\  "num_experts": 16,
    \\  "num_experts_per_tok": 4,
    \\  "n_group": 4,
    \\  "topk_group": 2,
    \\  "score_function": "sigmoid",
    \\  "routed_scaling_factor": 2.5,
    \\  "norm_topk_prob": true,
    \\  "moe_router_enable_expert_bias": true,
    \\  "expert_swiglu_limit_list": [0, 10],
    \\  "share_expert_swiglu_limit_list": [0, 10],
    \\  "num_nextn_predict_layers": 0,
    \\  "tie_word_embeddings": false,
    \\  "eos_token_id": 1023,
    \\  "hidden_act": "silu",
    \\  "quantization_config": {
    \\    "quant_method": "fp8",
    \\    "fmt": "e4m3",
    \\    "activation_scheme": "dynamic",
    \\    "weight_block_size": [128, 128],
    \\    "modules_to_not_convert": [
    \\      "lm_head", "model.word_embeddings", "b_proj", "mlp.gate",
    \\      "model.layers.1.attention.g_proj", "model.layers.1.attention.indexer"
    \\    ]
    \\  }
    \\}
;

const TensorRec = struct {
    name: []const u8,
    dtype: []const u8,
    shape: [3]usize,
    rank: usize,
    bytes: []u8,
};

const Builder = struct {
    arena: std.heap.ArenaAllocator,
    prng: std.Random.DefaultPrng,
    recs: std.ArrayList(TensorRec) = .empty,

    fn init(gpa: std.mem.Allocator) Builder {
        return .{ .arena = std.heap.ArenaAllocator.init(gpa), .prng = std.Random.DefaultPrng.init(0x5446_3333_C5A1) };
    }

    fn deinit(b: *Builder) void {
        b.arena.deinit();
    }

    fn bf16FromF32(x: f32) u16 {
        const u: u32 = @bitCast(x);
        const r = u + 0x7FFF + ((u >> 16) & 1);
        return @truncate(r >> 16);
    }

    fn addBf16(b: *Builder, name: []const u8, shape: []const usize, scale: f32, bias: f32) !void {
        const a = b.arena.allocator();
        var n: usize = 1;
        for (shape) |d| n *= d;
        const buf = try a.alloc(u8, n * 2);
        const out = std.mem.bytesAsSlice(u16, buf);
        const rnd = b.prng.random();
        for (out) |*dst| {
            const v = bias + (rnd.float(f32) * 2.0 - 1.0) * scale;
            dst.* = bf16FromF32(v);
        }
        var sh: [3]usize = .{ 0, 0, 0 };
        for (shape, 0..) |d, i| sh[i] = d;
        try b.recs.append(a, .{ .name = try a.dupe(u8, name), .dtype = "BF16", .shape = sh, .rank = shape.len, .bytes = buf });
    }

    fn addF32(b: *Builder, name: []const u8, shape: []const usize, scale: f32, bias: f32) !void {
        const a = b.arena.allocator();
        var n: usize = 1;
        for (shape) |d| n *= d;
        const buf = try a.alloc(u8, n * 4);
        const out = std.mem.bytesAsSlice(f32, buf);
        const rnd = b.prng.random();
        for (out) |*dst| dst.* = bias + (rnd.float(f32) * 2.0 - 1.0) * scale;
        var sh: [3]usize = .{ 0, 0, 0 };
        for (shape, 0..) |d, i| sh[i] = d;
        try b.recs.append(a, .{ .name = try a.dupe(u8, name), .dtype = "F32", .shape = sh, .rank = shape.len, .bytes = buf });
    }

    fn addFp8Linear(b: *Builder, module: []const u8, rows: usize, cols: usize, scale_mag: f32) !void {
        const a = b.arena.allocator();
        const wname = try std.fmt.allocPrint(a, "{s}.weight", .{module});
        const sname = try std.fmt.allocPrint(a, "{s}.weight_scale_inv", .{module});
        const wbuf = try a.alloc(u8, rows * cols);
        const rnd = b.prng.random();
        for (wbuf) |*dst| {
            const sign: u8 = if (rnd.boolean()) 0x80 else 0x00;
            const code: u8 = 0x20 + rnd.uintLessThan(u8, 0x20); // finite E4M3FN magnitude
            dst.* = sign | code;
        }
        try b.recs.append(a, .{ .name = wname, .dtype = "F8_E4M3", .shape = .{ rows, cols, 0 }, .rank = 2, .bytes = wbuf });

        const sr = (rows + 127) / 128;
        const sc = (cols + 127) / 128;
        const sbuf = try a.alloc(u8, sr * sc * 4);
        const sout = std.mem.bytesAsSlice(f32, sbuf);
        for (sout) |*dst| dst.* = scale_mag * (0.6 + 0.8 * rnd.float(f32));
        try b.recs.append(a, .{ .name = sname, .dtype = "F32", .shape = .{ sr, sc, 0 }, .rank = 2, .bytes = sbuf });
    }

    fn writeDir(b: *Builder, io: std.Io, dir: []const u8) !void {
        const a = b.arena.allocator();
        try std.Io.Dir.cwd().createDirPath(io, dir);
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        {
            var f = try std.Io.Dir.cwd().createFile(io, cfg_path, .{});
            defer f.close(io);
            try f.writeStreamingAll(io, synth_config_json);
        }
        var hdr: std.ArrayList(u8) = .empty;
        try hdr.append(a, '{');
        var off: usize = 0;
        for (b.recs.items, 0..) |rec, idx| {
            if (idx > 0) try hdr.append(a, ',');
            const end = off + rec.bytes.len;
            var tmp: [512]u8 = undefined;
            const s = switch (rec.rank) {
                1 => try std.fmt.bufPrint(&tmp, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ rec.name, rec.dtype, rec.shape[0], off, end }),
                2 => try std.fmt.bufPrint(&tmp, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ rec.name, rec.dtype, rec.shape[0], rec.shape[1], off, end }),
                3 => try std.fmt.bufPrint(&tmp, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ rec.name, rec.dtype, rec.shape[0], rec.shape[1], rec.shape[2], off, end }),
                else => unreachable,
            };
            try hdr.appendSlice(a, s);
            off = end;
        }
        try hdr.append(a, '}');
        while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');

        const st_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
        var sf = try std.Io.Dir.cwd().createFile(io, st_path, .{});
        defer sf.close(io);
        var len_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_le, hdr.items.len, .little);
        try sf.writeStreamingAll(io, &len_le);
        try sf.writeStreamingAll(io, hdr.items);
        for (b.recs.items) |rec| try sf.writeStreamingAll(io, rec.bytes);
    }
};

fn buildSynthCheckpoint(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    var b = Builder.init(gpa);
    defer b.deinit();
    const W = HEADS * KDA_D;
    try b.addBf16("model.word_embeddings.weight", &.{ V, H }, 0.12, 0.0);
    try b.addBf16("model.norm.weight", &.{H}, 0.05, 1.0);
    try b.addBf16("lm_head.weight", &.{ V, H }, 0.06, 0.0);

    // Layer 0: KDA + Dense
    try b.addBf16("model.layers.0.input_layernorm.weight", &.{H}, 0.05, 1.0);
    try b.addBf16("model.layers.0.post_attention_layernorm.weight", &.{H}, 0.05, 1.0);
    for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "f_proj", "g_proj" }) |p| {
        var nb: [128]u8 = undefined;
        try b.addFp8Linear(try std.fmt.bufPrint(&nb, "model.layers.0.attention.{s}", .{p}), W, H, 0.03);
    }
    try b.addBf16("model.layers.0.attention.b_proj.weight", &.{ HEADS, H }, 0.06, 0.0);
    try b.addFp8Linear("model.layers.0.attention.o_proj", H, W, 0.03);
    for ([_][]const u8{ "q_conv1d", "k_conv1d", "v_conv1d" }) |p| {
        var nb: [128]u8 = undefined;
        try b.addF32(try std.fmt.bufPrint(&nb, "model.layers.0.attention.{s}.weight", .{p}), &.{ W, CONV }, 0.1, 0.25);
    }
    try b.addF32("model.layers.0.attention.A_log", &.{HEADS}, 0.3, -1.5);
    try b.addF32("model.layers.0.attention.dt_bias", &.{W}, 0.2, -1.0);
    try b.addF32("model.layers.0.attention.o_norm.weight", &.{KDA_D}, 0.05, 1.0);
    try b.addFp8Linear("model.layers.0.mlp.gate_proj", DENSE_I, H, 0.03);
    try b.addFp8Linear("model.layers.0.mlp.up_proj", DENSE_I, H, 0.03);
    try b.addFp8Linear("model.layers.0.mlp.down_proj", H, DENSE_I, 0.03);

    // Layer 1: MLA + CSA + FP8 MoE
    try b.addBf16("model.layers.1.input_layernorm.weight", &.{H}, 0.05, 1.0);
    try b.addBf16("model.layers.1.post_attention_layernorm.weight", &.{H}, 0.05, 1.0);
    try b.addFp8Linear("model.layers.1.attention.q_a_proj", Q_LORA, H, 0.03);
    try b.addBf16("model.layers.1.attention.q_a_layernorm.weight", &.{Q_LORA}, 0.05, 1.0);
    try b.addFp8Linear("model.layers.1.attention.q_b_proj", HEADS * (NOPE + ROPE), Q_LORA, 0.03);
    try b.addBf16("model.layers.1.attention.kv_a_proj_with_mqa.weight", &.{ KV_LORA + ROPE, H }, 0.05, 0.0);
    try b.addBf16("model.layers.1.attention.kv_a_layernorm.weight", &.{KV_LORA}, 0.05, 1.0);
    try b.addBf16("model.layers.1.attention.w_kc", &.{ HEADS, NOPE, KV_LORA }, 0.04, 0.0);
    try b.addBf16("model.layers.1.attention.w_vc", &.{ HEADS, KV_LORA, V_DIM }, 0.04, 0.0);
    try b.addBf16("model.layers.1.attention.g_proj.weight", &.{ HEADS, H }, 0.05, 0.0);
    try b.addFp8Linear("model.layers.1.attention.dense", H, HEADS * V_DIM, 0.03);
    try b.addBf16("model.layers.1.attention.indexer.wq_b.weight", &.{ IDX_HEADS * IDX_DIM, Q_LORA }, 0.05, 0.0);
    try b.addBf16("model.layers.1.attention.indexer.wk.weight", &.{ IDX_DIM, H }, 0.05, 0.0);
    try b.addBf16("model.layers.1.attention.indexer.weights_proj.weight", &.{ IDX_HEADS, H }, 0.05, 0.0);
    try b.addF32("model.layers.1.attention.indexer.k_norm.weight", &.{IDX_DIM}, 0.05, 1.0);
    try b.addF32("model.layers.1.attention.indexer.k_norm.bias", &.{IDX_DIM}, 0.02, 0.0);
    try b.addBf16("model.layers.1.attention.indexer.wk_gate.weight", &.{ IDX_DIM, H }, 0.05, 0.0);
    try b.addF32("model.layers.1.attention.indexer.wk_gate_ape", &.{ IDX_RATIO, IDX_DIM }, 0.05, 0.0);
    try b.addBf16("model.layers.1.mlp.gate.weight", &.{ EXPERTS, H }, 0.08, 0.0);
    try b.addF32("model.layers.1.mlp.gate.expert_bias", &.{EXPERTS}, 0.04, 0.0);
    try b.addFp8Linear("model.layers.1.mlp.shared_experts.gate_proj", MOE_I, H, 0.03);
    try b.addFp8Linear("model.layers.1.mlp.shared_experts.up_proj", MOE_I, H, 0.03);
    try b.addFp8Linear("model.layers.1.mlp.shared_experts.down_proj", H, MOE_I, 0.03);
    for (0..EXPERTS) |e| {
        var nb: [128]u8 = undefined;
        try b.addFp8Linear(try std.fmt.bufPrint(&nb, "model.layers.1.mlp.experts.{d}.gate_proj", .{e}), MOE_I, H, 0.04);
        try b.addFp8Linear(try std.fmt.bufPrint(&nb, "model.layers.1.mlp.experts.{d}.up_proj", .{e}), MOE_I, H, 0.04);
        try b.addFp8Linear(try std.fmt.bufPrint(&nb, "model.layers.1.mlp.experts.{d}.down_proj", .{e}), H, MOE_I, 0.04);
    }
    try b.writeDir(io, dir);
}

fn checkEp2Parity(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, k: *const ling.kernels.Kernels, graph: *const ling.graph.Graph, dir: []const u8) !void {
    var graph_lo = try ling.graph.Graph.loadWithRange(a, io, device, queue, k, dir, 0, EXPERTS / 2);
    defer graph_lo.deinit();
    var worker_hi = try ling.graph.Graph.loadWorkerExperts(a, io, device, dir, EXPERTS / 2, EXPERTS);
    defer worker_hi.deinit();

    const full_fp8 = graph.layers[1].mlp.moe.routed.fp8;
    const lo_fp8 = graph_lo.layers[1].mlp.moe.routed.fp8;
    const hi_fp8 = worker_hi.layers[1].?;
    const max_r: usize = 24;
    const P = max_r * TOPK;
    const opt = mtl.ResourceOptions.shared;

    const x_buf = try device.buffer(max_r * H * 2, opt);
    defer x_buf.deinit();
    const sh_buf = try device.buffer(max_r * H * 2, opt);
    defer sh_buf.deinit();
    const tids_buf = try device.buffer(P * 4, opt);
    defer tids_buf.deinit();
    const tw_buf = try device.buffer(P * 4, opt);
    defer tw_buf.deinit();
    const act_buf = try device.buffer(P * MOE_I * 2, opt);
    defer act_buf.deinit();
    const out_single = try device.buffer(max_r * H * 2, opt);
    defer out_single.deinit();
    const out_lo = try device.buffer(max_r * H * 4, opt);
    defer out_lo.deinit();
    const out_hi = try device.buffer(max_r * H * 4, opt);
    defer out_hi.deinit();
    const out_ep2 = try device.buffer(max_r * H * 2, opt);
    defer out_ep2.deinit();
    const sc_buf = try device.buffer(128 * 1024, opt);
    defer sc_buf.deinit();

    var prng = std.Random.DefaultPrng.init(0xE920_0001);
    const rnd = prng.random();
    for (x_buf.slice(u16, max_r * H)) |*v| v.* = Builder.bf16FromF32((rnd.float(f32) * 2.0 - 1.0) * 0.5);
    for (sh_buf.slice(u16, max_r * H)) |*v| v.* = Builder.bf16FromF32((rnd.float(f32) * 2.0 - 1.0) * 0.3);
    const tids = tids_buf.slice(u32, P);
    const tw = tw_buf.slice(f32, P);
    for (0..max_r) |r| {
        // Pick 2 experts in [0, 8) and 2 experts in [8, 16) so both EP ranks contribute to every row.
        tids[r * TOPK + 0] = @intCast((r * 3 + 1) % 8);
        tids[r * TOPK + 1] = @intCast((r * 5 + 2) % 8);
        tids[r * TOPK + 2] = @intCast(8 + (r * 3 + 3) % 8);
        tids[r * TOPK + 3] = @intCast(8 + (r * 5 + 4) % 8);
        if (tids[r * TOPK + 0] == tids[r * TOPK + 1]) tids[r * TOPK + 1] = (tids[r * TOPK + 0] + 1) % 8;
        if (tids[r * TOPK + 2] == tids[r * TOPK + 3]) tids[r * TOPK + 3] = 8 + ((tids[r * TOPK + 2] - 8 + 1) % 8);
        for (0..TOPK) |j| tw[r * TOPK + j] = 0.25 + 0.5 * rnd.float(f32);
    }

    var res_list: std.ArrayList(mtl.Buffer) = .empty;
    defer res_list.deinit(a);
    try graph.buffers(&res_list, a);
    try graph_lo.buffers(&res_list, a);
    try worker_hi.buffers(&res_list, a);
    try res_list.appendSlice(a, &.{ x_buf, sh_buf, tids_buf, tw_buf, act_buf, out_single, out_lo, out_hi, out_ep2, sc_buf });
    const res = try device.residencySet(res_list.items.len);
    defer {
        queue.removeResidencySet(res);
        res.deinit();
    }
    for (res_list.items) |buf| res.add(buf);
    res.commit();
    res.requestResidency();
    queue.addResidencySet(res);

    const fsc = ling.kernels.Kernels.Fp8Scratch{
        .tiles = .{ .buf = sc_buf, .off = 0 },
        .members = .{ .buf = sc_buf, .off = 4096 },
        .tile_count = .{ .buf = sc_buf, .off = 8192 },
        .slot_out = .{ .buf = sc_buf, .off = 12288 },
    };
    for ([_]u32{ 1, 5, 24 }) |rows| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        const base_args = ling.kernels.Fp8MoeArgs{
            .rows = rows,
            .hidden = H,
            .inter = MOE_I,
            .num_experts = EXPERTS,
            .expert_lo = 0,
            .expert_hi = EXPERTS,
            .top_k = TOPK,
            .has_shared = 1,
            .limit = 10.0,
            .ep_mid = EXPERTS / 2,
        };
        k.fp8Moe(e, .{ .buf = x_buf }, full_fp8.slab, .{ .buf = full_fp8.desc }, .{ .buf = tids_buf }, .{ .buf = tw_buf }, .{ .buf = act_buf }, .{ .buf = sh_buf }, .{ .buf = out_single }, fsc, base_args, false);
        e.barrier();
        var lo_args = base_args;
        lo_args.expert_hi = EXPERTS / 2;
        lo_args.has_shared = 0;
        k.fp8Moe(e, .{ .buf = x_buf }, lo_fp8.slab, .{ .buf = lo_fp8.desc }, .{ .buf = tids_buf }, .{ .buf = tw_buf }, .{ .buf = act_buf }, .{ .buf = sh_buf }, .{ .buf = out_lo }, fsc, lo_args, true);
        e.barrier();
        var hi_args = base_args;
        hi_args.expert_lo = EXPERTS / 2;
        hi_args.expert_hi = EXPERTS;
        hi_args.has_shared = 0;
        k.fp8Moe(e, .{ .buf = x_buf }, hi_fp8.slab, .{ .buf = hi_fp8.desc }, .{ .buf = tids_buf }, .{ .buf = tw_buf }, .{ .buf = act_buf }, .{ .buf = sh_buf }, .{ .buf = out_hi }, fsc, hi_args, true);
        e.barrier();
        k.fp8EpMerge(e, .{ .buf = out_lo }, .{ .buf = out_hi }, .{ .buf = sh_buf }, .{ .buf = out_ep2 }, rows * H, true);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailed;
        const n = @as(usize, rows) * H;
        try std.testing.expectEqualSlices(u16, out_single.slice(u16, n), out_ep2.slice(u16, n));
    }
}

fn runExactnessMode(a: std.mem.Allocator, io: std.Io, dir: []const u8, metal4: bool) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    if (metal4 and !device.tensorUnits()) return;
    const queue = try device.queue();
    defer queue.deinit();
    var k = try ling.kernels.Kernels.init(a, device, metal4);
    defer k.deinit();
    if (metal4) {
        try std.testing.expect(k.bf16_nax != null);
        try std.testing.expect(k.mla_qlat_nax != null);
        try std.testing.expect(k.fp8_moe_gu_nax != null);
    } else {
        try std.testing.expect(k.bf16_nax == null);
        try std.testing.expect(k.mla_qlat_nax == null);
        try std.testing.expect(k.fp8_moe_gu_nax == null);
    }
    var graph = try ling.graph.Graph.load(a, io, device, queue, &k, dir);
    defer graph.deinit();

    // 1. EP=2 vs single-node FP8 MoE (0-ULP bit-exact at rows=1, 5, 24).
    try checkEp2Parity(a, io, device, queue, &k, &graph, dir);

    const m = try ling.backend.Metal.initOpts(a, &graph, device, queue, &k, 3, 128, 64, true, 1.0, 0);
    defer m.deinit();

    // 2. Chunk-seam & snapshot-resumed vs fresh whole prefill (24 tokens crosses CSA sparse threshold & rows>16).
    const prompt = [_]u32{ 11, 27, 43, 59, 71, 89, 103, 131, 149, 167, 181, 199, 211, 233, 251, 277, 293, 311, 337, 353, 379, 401, 419, 439 };
    const ref_logits = try a.alloc(u16, V);
    defer a.free(ref_logits);
    try m.runMode(&.{.{ .slot = 0, .rows = 24, .commit = true }}, &prompt, .all);
    @memcpy(ref_logits, m.scratch.logits.slice(u16, 24 * V)[23 * V ..][0..V]);
    @memcpy(m.logits(0), ref_logits);
    m.state.advance(0, 24, true, 24);

    // Split chunks: 5 + 7 + 12.
    var off: usize = 0;
    for ([_]u32{ 5, 7, 12 }) |ch| {
        try m.runMode(&.{.{ .slot = 1, .rows = ch, .commit = true }}, prompt[off..][0..ch], .all);
        m.state.advance(1, ch, true, ch);
        off += ch;
    }
    try std.testing.expectEqualSlices(u16, ref_logits, m.scratch.logits.slice(u16, 12 * V)[11 * V ..][0..V]);

    // Snapshot save at 12 -> restore -> resume 12.
    try m.runMode(&.{.{ .slot = 2, .rows = 12, .commit = true }}, prompt[0..12], .all);
    @memcpy(m.logits(2), m.scratch.logits.slice(u16, 12 * V)[11 * V ..][0..V]);
    m.state.advance(2, 12, true, 12);
    const snap12 = try ling.snapshot.save(m, 2, prompt[0..12]);
    defer snap12.deinit(a);
    m.state.reset(2);
    try ling.snapshot.restore(m, 2, snap12, &prompt, 12);
    try m.runMode(&.{.{ .slot = 2, .rows = 12, .commit = true }}, prompt[12..24], .all);
    m.state.advance(2, 12, true, 12);
    try std.testing.expectEqualSlices(u16, ref_logits, m.scratch.logits.slice(u16, 12 * V)[11 * V ..][0..V]);

    // 3. Drafted multi-row verify vs plain 1-token-at-a-time decode (0-ULP bit-exact across all 4 rows).
    const snap24 = try ling.snapshot.save(m, 0, &prompt);
    defer snap24.deinit(a);
    const verify_toks = [_]u32{ 501, 523, 547, 571 };
    const plain_logits = try a.alloc(u16, 4 * V);
    defer a.free(plain_logits);
    for (verify_toks, 0..) |tok, r| {
        try m.runMode(&.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{tok}, .all);
        @memcpy(plain_logits[r * V ..][0..V], m.scratch.logits.slice(u16, V));
        m.state.advance(0, 1, true, 1);
    }
    m.state.reset(1);
    try ling.snapshot.restore(m, 1, snap24, &prompt, 24);
    try m.runMode(&.{.{ .slot = 1, .rows = 4, .commit = true }}, &verify_toks, .all);
    try std.testing.expectEqualSlices(u16, plain_logits, m.scratch.logits.slice(u16, 4 * V));

    // 4. Concurrent 2-stream batch vs solo stream execution (0-ULP bit-exact).
    const pa = prompt[0..16];
    const pb = prompt[4..24];
    const sa = [_]u32{ 601, 613, 617, 619 };
    const sb = [_]u32{ 701, 709, 719, 727 };
    const solo_a = try a.alloc(u16, 4 * V);
    defer a.free(solo_a);
    const solo_b = try a.alloc(u16, 4 * V);
    defer a.free(solo_b);

    m.state.reset(0);
    try m.runMode(&.{.{ .slot = 0, .rows = 16, .commit = true }}, pa, .none);
    m.state.advance(0, 16, true, 16);
    try m.runMode(&.{.{ .slot = 0, .rows = 4, .commit = true }}, &sa, .all);
    @memcpy(solo_a, m.scratch.logits.slice(u16, 4 * V));

    m.state.reset(0);
    try m.runMode(&.{.{ .slot = 0, .rows = 20, .commit = true }}, pb, .none);
    m.state.advance(0, 20, true, 20);
    try m.runMode(&.{.{ .slot = 0, .rows = 4, .commit = true }}, &sb, .all);
    @memcpy(solo_b, m.scratch.logits.slice(u16, 4 * V));

    m.state.reset(0);
    m.state.reset(1);
    var ab_pf: [36]u32 = undefined;
    @memcpy(ab_pf[0..16], pa);
    @memcpy(ab_pf[16..36], pb);
    try m.runMode(&.{ .{ .slot = 0, .rows = 16, .commit = true }, .{ .slot = 1, .rows = 20, .commit = true } }, &ab_pf, .none);
    m.state.advance(0, 16, true, 16);
    m.state.advance(1, 20, true, 20);
    var ab_st: [8]u32 = undefined;
    @memcpy(ab_st[0..4], &sa);
    @memcpy(ab_st[4..8], &sb);
    try m.runMode(&.{ .{ .slot = 0, .rows = 4, .commit = true }, .{ .slot = 1, .rows = 4, .commit = true } }, &ab_st, .all);
    const conc = m.scratch.logits.slice(u16, 8 * V);
    try std.testing.expectEqualSlices(u16, solo_a, conc[0 .. 4 * V]);
    try std.testing.expectEqualSlices(u16, solo_b, conc[4 * V .. 8 * V]);
}

test "Ling-3.3 Metal 3 and Metal 4 NAX 0-ULP exactness (drafted, chunk-seam, resumed, concurrent, EP=2)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/ling-exactness-synth";
    std.Io.Dir.cwd().deleteTree(io, dir) catch {};
    try buildSynthCheckpoint(a, io, dir);
    defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};

    try runExactnessMode(a, io, dir, false);
    try runExactnessMode(a, io, dir, true);
}

test {
    _ = @import("llada3_shortlist_test.zig");
}
