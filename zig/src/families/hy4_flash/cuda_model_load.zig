//! Hy4-flash layer and scratch loading: EXL3-or-BF16 projections, padded kv_a scratch, Engram tables.

const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const config = @import("config.zig");
const ihc = @import("ihc.zig");
const m = @import("mla_weights.zig");
const attn = @import("mla_attention.zig");
const exl3 = @import("moe_exl3_cuda.zig");
const expert_weights = @import("exl3_weights.zig");
const engram = @import("engram.zig");
const engram_cuda = @import("engram_cuda.zig");
const engram_trellis = @import("engram_trellis.zig");
const direct = @import("bf16_rows.zig");
const lin = @import("cuda_exl3_linear.zig");

pub const H = 3072;
pub const S = ihc.streams;
pub const L = 1536;
pub const D = 13824;
pub const E = 512;
pub const K = 16;
pub const Q = 1024;
pub const sparse_stride = 2048;
pub const sliding_stride = 512;

pub const Hc = struct { project: u64, bias: u64, scale: u64 };

pub const Attention = struct {
    sliding: bool,
    heads: u32,
    hc: Hc,
    input_norm: u64,
    q_a: lin.Linear,
    q_norm: u64,
    q_b: lin.Linear,
    kv_a: lin.Linear,
    kv_norm: u64,
    key: u64,
    value: u64,
    gate: lin.Linear,
    output: lin.Linear,
    output_norm: u64,
    sinks: u64,
    cache: cuda.DeviceBuffer,
};

pub const Dense = struct { gate: lin.Linear, up: lin.Linear, down: lin.Linear };

pub const Sparse = struct {
    latent_in: lin.Linear,
    latent_out: lin.Linear,
    shared_gate: lin.Linear,
    shared_up: lin.Linear,
    shared_down: lin.Linear,
    router: u64,
    router_bias: u64,
    routed: exl3.Routed,
};

pub const Feed = struct {
    hc: Hc,
    input_norm: u64,
    output_norm: u64,
    mlp: union(enum) { dense: Dense, sparse: Sparse },
};

/// An Engram table plus the vocabulary map its rows were hashed with (a copy: the checkpoint closes after open).
pub const Engram = struct { w: engram_cuda.Weights, table: direct.Table, lookup: []u8 };

pub const Layer = struct {
    engram: ?Engram,
    attention: Attention,
    feed: Feed,

    /// Release what a layer owns itself: its KV cache buffer and, when present, its Engram vocabulary and table.
    pub fn deinit(self: *Layer) void {
        self.attention.cache.free();
        if (self.engram) |*eng| {
            std.heap.page_allocator.free(eng.lookup);
            eng.table.close();
        }
        self.* = undefined;
    }
};

/// Unload the `loaded` layers an interrupted `open` had already built.
pub fn deinitLayers(layers: []Layer, loaded: usize) void {
    for (layers[0..loaded]) |*layer| layer.deinit();
}

/// Per-pass device scratch sized for `max_rows`; `kv_pad` holds kv_a's 640 stored columns, `lm_pad` the head's.
pub const Scratch = struct {
    streams: [3]cuda.DeviceBuffer, // [rows, 4, H], rotated through the layer halves
    collapsed: u64,
    post: u64,
    hidden: u64,
    norm_tmp: u64,
    q_raw: u64,
    q_tmp: u64,
    q_resid: u64,
    q: u64,
    kv: u64,
    kv_pad: u64,
    gate: u64,
    absorb: u64,
    latent_out: u64,
    values: u64,
    branch: u64,
    branch_norm: u64,
    attn_scratch: u64,
    attn_scratch_bytes: usize,
    positions: cuda.DeviceBuffer,
    table: u64,
    slots: cuda.DeviceBuffer,
    counts: cuda.DeviceBuffer,
    write_slots: cuda.DeviceBuffer,
    media: u64,
    latent: u64,
    logits: u64,
    picks: u64,
    probabilities: u64,
    mix: u64,
    route_out: u64,
    ff_gate: u64,
    ff_up: u64,
    ff_inner: u64,
    shared: u64,
    e_raw: cuda.DeviceBuffer,
    e_normalized: u64,
    e_keys: u64,
    e_value: u64,
    head_hidden: u64,
    head_norm: u64,
    lm_logits: u64,
    lm_pad: u64,

    /// Release the buffers `allocScratch` allocated directly; the uploader owns everything else.
    pub fn deinit(self: *Scratch) void {
        for (&self.streams) |*stream| stream.free();
        self.positions.free();
        self.slots.free();
        self.counts.free();
        self.write_slots.free();
        self.e_raw.free();
        self.* = undefined;
    }
};

/// What loading one layer needs from the model being assembled.
pub const Context = struct {
    a: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    s: cuda.Stream,
    text: config.Text,
    own: *cuda.exl3_upload.Uploader,
    dense: *cuda.exl3.Dense,
    max_rows: usize,
    capacity: usize,
    dir: []const u8,
};

/// A checkpoint tensor this loader reads as stored, or a name and geometry that do not match.
pub fn expectBytes(ck: *core.Checkpoint, name: []const u8, dtype: anytype, shape: []const usize) ![]const u8 {
    const t = try ck.get(name);
    if (!t.is(dtype, shape)) {
        std.debug.print("unexpected tensor {s}: {any} {any}\n", .{ name, t.dtype, t.shape[0..t.rank] });
        return error.BadHy4CheckpointTensor;
    }
    return t.bytes;
}

/// Upload one named tensor as stored.
pub fn upload(cx: *Context, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: anytype, shape: []const usize) !u64 {
    var buf: [192]u8 = undefined;
    return cx.own.dev(try expectBytes(ck, try std.fmt.bufPrint(&buf, fmt, args), dtype, shape));
}

/// A projection as Full-EXL3 or BF16, with the dense kernel's scratch already grown for it.
fn projection(cx: *Context, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, k: usize, n: usize) !lin.Linear {
    const w = try lin.load(cx.own, ck, fmt, args, k, n);
    try w.reserve(cx.s, cx.dense);
    return w;
}

/// Zeroed device memory through the freeing uploader (the arena would keep every buffer).
fn zeros(cx: *Context, bytes: usize) !u64 {
    const z = try std.heap.page_allocator.alloc(u8, bytes);
    defer std.heap.page_allocator.free(z);
    @memset(z, 0);
    return cx.own.dev(z);
}

/// One layer's attention, feed-forward and optional Engram weights.
pub fn loadLayer(cx: *Context, ck: *core.Checkpoint, i: usize) !Layer {
    const t = cx.text;
    const sliding = t.layer_types[i] == .sliding_attention;
    const heads: u32 = if (sliding) t.swa_num_attention_heads else t.num_attention_heads;
    const hh: usize = heads;
    // The MLA head range is 1..64: refuse before sizing the packed kv_b rows or decoding any F64 array.
    if (hh == 0 or hh > m.max_heads) return error.BadHy4MlaWeight;
    const p = "model.layers.{d}.";
    const tmp = std.heap.page_allocator;
    const kv_rows = hh * (m.nope + m.value_width);
    var kv_b_prefix_buf: [128]u8 = undefined;
    const kv_b_prefix = try std.fmt.bufPrint(&kv_b_prefix_buf, p ++ "self_attn.kv_b_proj", .{i});
    // ADR-0001: a Full-EXL3 kv_b is dequantized once and split, and only when every value is BF16-exact.
    var split: m.Weights = undefined;
    if (expert_weights.hasLinear(ck, kv_b_prefix)) {
        const proj = try expert_weights.readLinear(ck, kv_b_prefix, m.latent, kv_rows);
        const dq = try expert_weights.dequantizeBf16RowMajor(tmp, proj, kv_rows);
        defer tmp.free(dq);
        split = try m.splitBf16(tmp, std.mem.sliceAsBytes(dq), heads);
    } else {
        var kv_b_name: [160]u8 = undefined;
        const raw = try expectBytes(ck, try std.fmt.bufPrint(&kv_b_name, "{s}.weight", .{kv_b_prefix}), .bf16, &.{ kv_rows, m.latent });
        split = try m.splitBf16(tmp, raw, heads);
    }
    defer tmp.free(split.key);
    defer tmp.free(split.value);
    var cache = try cuda.DeviceBuffer.alloc(cx.d, cx.capacity * m.absorbed_stride * 2);
    errdefer cache.free();
    try cache.fill8(0, null);
    const att: Attention = .{
        .sliding = sliding,
        .heads = heads,
        .hc = .{
            .project = try upload(cx, ck, p ++ "hc_attn_layer.hc_pre.hc_fn", .{i}, .f32, &.{ 2 * S, S * H }),
            .bias = try upload(cx, ck, p ++ "hc_attn_layer.hc_pre.hc_base", .{i}, .f32, &.{2 * S}),
            .scale = try upload(cx, ck, p ++ "hc_attn_layer.hc_pre.hc_scale", .{i}, .f32, &.{2}),
        },
        .input_norm = try upload(cx, ck, p ++ "input_layernorm.weight", .{i}, .bf16, &.{H}),
        .q_a = try projection(cx, ck, p ++ "self_attn.q_a_proj", .{i}, H, Q),
        .q_norm = try upload(cx, ck, p ++ "self_attn.q_a_layernorm.weight", .{i}, .bf16, &.{Q}),
        .q_b = try projection(cx, ck, p ++ "self_attn.q_b_proj", .{i}, Q, hh * m.query_stride),
        .kv_a = try projection(cx, ck, p ++ "self_attn.kv_a_proj_with_mqa", .{i}, H, m.absorbed_stride),
        .kv_norm = try upload(cx, ck, p ++ "self_attn.kv_a_layernorm.weight", .{i}, .bf16, &.{m.latent}),
        .key = try cx.own.dev(std.mem.sliceAsBytes(split.key)),
        .value = try cx.own.dev(std.mem.sliceAsBytes(split.value)),
        .gate = try projection(cx, ck, p ++ "self_attn.linear_gate", .{i}, H, hh * m.value_width),
        .output = try projection(cx, ck, p ++ "self_attn.o_proj", .{i}, hh * m.value_width, H),
        .output_norm = try upload(cx, ck, p ++ "self_attn.post_proj_norm.weight", .{i}, .bf16, &.{H}),
        .sinks = try upload(cx, ck, p ++ "self_attn.learnable_sink_param", .{i}, .f32, &.{hh}),
        .cache = cache,
    };
    const dense = t.mlp_layer_types[i] == .dense;
    const feed: Feed = .{
        .hc = .{
            .project = try upload(cx, ck, p ++ "hc_mlp_layer.hc_pre.hc_fn", .{i}, .f32, &.{ 2 * S, S * H }),
            .bias = try upload(cx, ck, p ++ "hc_mlp_layer.hc_pre.hc_base", .{i}, .f32, &.{2 * S}),
            .scale = try upload(cx, ck, p ++ "hc_mlp_layer.hc_pre.hc_scale", .{i}, .f32, &.{2}),
        },
        .input_norm = try upload(cx, ck, p ++ "post_attention_layernorm.weight", .{i}, .bf16, &.{H}),
        .output_norm = if (dense)
            try upload(cx, ck, p ++ "mlp.post_fc2_norm.weight", .{i}, .bf16, &.{H})
        else
            try upload(cx, ck, p ++ "mlp.combine_output_norm.weight", .{i}, .bf16, &.{H}),
        .mlp = if (dense) .{ .dense = .{
            .gate = try projection(cx, ck, p ++ "mlp.gate_proj", .{i}, H, D),
            .up = try projection(cx, ck, p ++ "mlp.up_proj", .{i}, H, D),
            .down = try projection(cx, ck, p ++ "mlp.down_proj", .{i}, D, H),
        } } else .{
            .sparse = blk: {
                const experts = try std.heap.page_allocator.alloc(expert_weights.Expert, E);
                defer std.heap.page_allocator.free(experts);
                for (experts, 0..) |*e, j| e.* = try expert_weights.readExpert(ck, i, j, L, L);
                var router_name_buf: [128]u8 = undefined;
                const router_name = try std.fmt.bufPrint(&router_name_buf, p ++ "mlp.gate.weight", .{i});
                break :blk .{
                    .latent_in = try projection(cx, ck, p ++ "mlp.routed_expert_down_proj", .{i}, H, L),
                    .latent_out = try projection(cx, ck, p ++ "mlp.routed_expert_up_proj", .{i}, L, H),
                    .shared_gate = try projection(cx, ck, p ++ "mlp.shared_experts.gate_proj", .{i}, H, L),
                    .shared_up = try projection(cx, ck, p ++ "mlp.shared_experts.up_proj", .{i}, H, L),
                    .shared_down = try projection(cx, ck, p ++ "mlp.shared_experts.down_proj", .{i}, L, H),
                    // F16 in a Full-EXL3 pack (only where every value is BF16-exact), BF16 in a hybrid one.
                    .router = try lin.loadRouter(cx.own, tmp, ck, router_name, E, H),
                    .router_bias = try upload(cx, ck, p ++ "mlp.gate.e_score_correction_bias", .{i}, .f32, &.{E}),
                    .routed = try exl3.Routed.init(cx.own, experts, L, L, cx.max_rows, K, t.swiglu_limit),
                };
            },
        },
    };
    var eng: ?Engram = null;
    if (std.mem.indexOfScalar(u32, t.engram_layer_ids, @intCast(i + 1)) != null) {
        const e = "model.layers.{d}.engram_layer.";
        const ein: usize = engram_cuda.input;
        var key: [S]u64 = undefined;
        for (&key, 0..) |*dst, j| dst.* = try upload(cx, ck, e ++ "key_projs.{d}.weight", .{ i, j }, .bf16, &.{ H, ein });
        const cat = struct {
            fn run(c: *Context, ck2: *core.Checkpoint, layer: usize, comptime fmt: []const u8, count: usize, size: usize) !u64 {
                const out = try c.a.alloc(u8, count * size * 2);
                defer c.a.free(out);
                for (0..count) |j| {
                    var nb: [128]u8 = undefined;
                    const name = try std.fmt.bufPrint(&nb, fmt, .{ layer, j });
                    @memcpy(out[j * size * 2 ..][0 .. size * 2], try expectBytes(ck2, name, .bf16, &.{size}));
                }
                return c.own.dev(out);
            }
        }.run;
        const w: engram_cuda.Weights = .{
            .lookup_gamma = try cat(cx, ck, i, e ++ "lookup_per_head_norms.{d}.weight", engram_cuda.columns, engram_cuda.head_width),
            .value = try upload(cx, ck, e ++ "value_proj.weight", .{i}, .bf16, &.{ H, ein }),
            .value_bias = try upload(cx, ck, e ++ "value_proj.bias", .{i}, .bf16, &.{H}),
            .value_gain = try upload(cx, ck, e ++ "unified_pre_gamma", .{i}, .bf16, &.{H}),
            .key = key,
            .key_bias = try cat(cx, ck, i, e ++ "key_projs.{d}.bias", S, H),
            .key_gain = try cat(cx, ck, i, e ++ "norm_key.{d}.weight", S, H),
            .query_gain = try cat(cx, ck, i, e ++ "norm_query.{d}.weight", S, H),
            .delta_gain = try cat(cx, ck, i, e ++ "unified_per_hc_scales.{d}", S, H),
        };
        var nb: [160]u8 = undefined;
        const lookup = (try ck.get(try std.fmt.bufPrint(&nb, e ++ "lookup_table", .{i}))).bytes;
        // The token map outlives the checkpoint (`open` closes it), so the table keeps its own copy of the vocabulary.
        const lookup_owned = try std.heap.page_allocator.dupe(u8, lookup);
        errdefer std.heap.page_allocator.free(lookup_owned);
        const map = try engram.TokenMap.open(lookup_owned, t);
        const hash = try engram.Layer.open(t, @intCast(i + 1));
        var tb: [160]u8 = undefined;
        const table_prefix = try std.fmt.bufPrint(&tb, e ++ "multi_head_embedding.embedding", .{i});
        var wb: [192]u8 = undefined;
        const table_name = try std.fmt.bufPrint(&wb, "{s}.weight", .{table_prefix});
        // The config's per-layer row count, so a wrong or repacked table fails here and not mid-forward.
        const rows_expected = try t.engramRows(@intCast(i + 1));
        const table: direct.Table = if (ck.has(table_name)) blk: {
            const shard = try shardOf(cx.a, cx.io, cx.dir, table_name);
            var bf16_table = try direct.openDirect(cx.a, shard, table_name, map, hash, rows_expected);
            errdefer bf16_table.close();
            _ = try ck.stored(table_name);
            break :blk bf16_table;
        } else {
            // ADR-0002/0003: the sidecar names its layer's file beside the checkpoint and refuses any other target.
            const sidecar = try engram_trellis.sidecarPath(cx.a, cx.dir, i);
            defer cx.a.free(sidecar);
            // One gate for the loader and its host regression: open/validate, close, then the typed refusal.
            return refuseTrellisSidecar(cx.a, sidecar, table_prefix, @intCast(i + 1), map, hash, rows_expected);
        };
        eng = .{ .w = w, .table = table, .lookup = lookup_owned };
    }
    return .{ .engram = eng, .attention = att, .feed = feed };
}

/// The CUDA Engram gate's refusals: the reader's typed set plus this loader's own rejection.
pub const TrellisRefusal = engram_trellis.Error || error{UnqualifiedHy4EngramTrellis};

/// Open and validate the sidecar's metadata, close it, then refuse: its CUDA Engram parity receipt is pending.
pub fn refuseTrellisSidecar(a: std.mem.Allocator, path: [:0]const u8, prefix: []const u8, layer_number: u32, map: engram.TokenMap, hash: engram.Layer, expected_rows: usize) TrellisRefusal {
    var meta = engram_trellis.openMetadata(a, path, prefix, layer_number, map, hash, expected_rows) catch |err| return err;
    meta.close();
    return error.UnqualifiedHy4EngramTrellis;
}

/// The safetensors file holding `name` (the Engram tables sit alone in their shards).
fn shardOf(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![:0]const u8 {
    const index = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" }), a, .limited(1 << 26));
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, index, .{});
    const map = try core.safetensors.index.weightMap(parsed);
    const file = map.get(name) orelse return error.MissingHy4EngramTable;
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, file.string }, 0);
}

/// Free the `count` stream buffers a partial `allocScratch` had already allocated.
fn freeStreams(streams: []cuda.DeviceBuffer, count: usize) void {
    for (streams[0..count]) |*stream| stream.free();
}

/// Every per-pass buffer at `max_rows`, including the two padded-output scratches.
pub fn allocScratch(cx: *Context) !Scratch {
    const r = cx.max_rows;
    const shape = try attn.Shape.init(@intCast(r), 64, sparse_stride);
    var sc: Scratch = undefined;
    var stream_count: usize = 0;
    errdefer freeStreams(&sc.streams, stream_count);
    for (&sc.streams) |*stream| {
        stream.* = try cuda.DeviceBuffer.alloc(cx.d, r * S * H * 2);
        stream_count += 1;
    }
    sc.collapsed = try zeros(cx, r * H * 2);
    sc.post = try zeros(cx, r * S * 4);
    sc.hidden = try zeros(cx, r * H * 2);
    sc.norm_tmp = try zeros(cx, r * D * 2);
    sc.q_raw = try zeros(cx, r * Q * 2);
    sc.q_tmp = try zeros(cx, r * Q * 2);
    sc.q_resid = try zeros(cx, r * Q * 2);
    sc.q = try zeros(cx, r * 64 * m.query_stride * 2);
    sc.kv = try zeros(cx, r * m.absorbed_stride * 2);
    sc.kv_pad = try zeros(cx, r * std.mem.alignForward(usize, m.absorbed_stride, 128) * 2);
    sc.gate = try zeros(cx, r * 64 * m.value_width * 2);
    sc.absorb = try zeros(cx, r * 64 * m.absorbed_stride * 2);
    sc.latent_out = try zeros(cx, r * 64 * m.latent * 2);
    sc.values = try zeros(cx, r * 64 * m.value_width * 2);
    sc.branch = try zeros(cx, r * H * 2);
    sc.branch_norm = try zeros(cx, r * H * 2);
    sc.attn_scratch_bytes = shape.scratchBytes();
    sc.attn_scratch = try zeros(cx, sc.attn_scratch_bytes);
    sc.positions = try cuda.DeviceBuffer.alloc(cx.d, r * 12);
    errdefer sc.positions.free();
    sc.table = try zeros(cx, r * 64 * 2);
    sc.slots = try cuda.DeviceBuffer.alloc(cx.d, r * sparse_stride * 4);
    errdefer sc.slots.free();
    sc.counts = try cuda.DeviceBuffer.alloc(cx.d, r * 4);
    errdefer sc.counts.free();
    sc.write_slots = try cuda.DeviceBuffer.alloc(cx.d, r * 4);
    errdefer sc.write_slots.free();
    sc.media = try zeros(cx, r * 4);
    sc.latent = try zeros(cx, r * L * 2);
    sc.logits = try zeros(cx, r * E * 4);
    sc.picks = try zeros(cx, r * K * 4);
    sc.probabilities = try zeros(cx, r * K * 4);
    sc.mix = try zeros(cx, r * L * 2);
    sc.route_out = try zeros(cx, r * H * 2);
    sc.ff_gate = try zeros(cx, r * D * 2);
    sc.ff_up = try zeros(cx, r * D * 2);
    sc.ff_inner = try zeros(cx, r * D * 2);
    sc.shared = try zeros(cx, r * H * 2);
    sc.e_raw = try cuda.DeviceBuffer.alloc(cx.d, r * engram_cuda.input * 2);
    errdefer sc.e_raw.free();
    sc.e_normalized = try zeros(cx, r * engram_cuda.input * 2);
    sc.e_keys = try zeros(cx, S * r * H * 2);
    sc.e_value = try zeros(cx, r * H * 2);
    sc.head_hidden = try zeros(cx, r * H * 2);
    sc.head_norm = try zeros(cx, r * H * 2);
    sc.lm_logits = try zeros(cx, @as(usize, cx.text.vocab_size) * 4);
    sc.lm_pad = try zeros(cx, std.mem.alignForward(usize, @as(usize, cx.text.vocab_size), 128) * 4);
    return sc;
}

test "shardOf refuses malformed index JSON and shard path traversal" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    const bad = [_][]const u8{
        "{\"weight_map\":{\"t\":\"../victim.safetensors\"}}",
        "{\"weight_map\":{\"t\":\"/etc/passwd\"}}",
        "[]",
        "{}",
        "{\"weight_map\":[]}",
        "{\"weight_map\":{\"t\":7}}",
    };
    for (bad) |idx| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx });
        try std.testing.expectError(error.BadIndex, shardOf(arena.allocator(), io, dir, "t"));
    }
}
