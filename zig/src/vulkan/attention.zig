// Qwen3.5-2B uses half-split RoPE: head_dim 256, rotary_dim 64, theta 1e7; 8 query heads, 2 KV heads; scale 1/16.

// fast_rope: -DUSE_BF16 -DORACLE_QWEN35 (no mid bf16 rounding); sdpa: -DBF16_IO -DSDPA_DIM=256 -DSDPA_ROWS; gate: none

// zig/src/families/qwen3_5/forward.zig attention(); zig/kernels/metal/qwen3_5/{layout,attn_partial,attn_merge}.metal.
const std = @import("std");
const c = @import("vk");
const dispatch = @import("dispatch.zig");
const memory = @import("memory.zig");
const ops_mod = @import("ops.zig");
const params = @import("stage1_params");
const tensor = @import("tensor.zig");
const commands = @import("commands.zig");
const Device = @import("device.zig").Device;
const subgroup = @import("subgroup.zig");
const Commands = commands.Commands;
const Buffer = memory.Buffer;
// dispatch.Error adds ContextTooLong; long prefixes refuse, geometry never falls through, and there is no CPU fallback.
pub const Error = dispatch.Error || error{ContextTooLong};
const View = tensor.View;
const Ops = ops_mod.Ops;

pub const query_heads: u64 = 8;
pub const kv_heads: u64 = 2;
pub const head_dim: u64 = 256;
// Metal rotates i and i+32 for i < 32 (rotary_dim 64) and passes through d >= 64.
pub const rotary_pairs: u64 = 32;
pub const theta: f32 = 1e7;
/// head_dim^-1/2 as the oracle passes it: e.setValue(1.0 / 16.0, 3).
pub const scale: f32 = 1.0 / 16.0;
// Totals past shared_stream_keys use the -DSTREAM_GLOBAL images and an f32 score stream; longer prefixes refuse.
pub const max_visible_keys: u64 = 8192;
/// kStreamKeys: s_qrow (256) + s_stream (7168) + s_tree (256) + reduced (1) f32 words.
pub const shared_stream_keys: u64 = 7168;
const sdpa_shared_bytes: u64 = 30724;
/// Longest prefill chunk the tiled path takes (forward.zig max_prefill_rows) and the scratch its scores need.
const tile_max_rows: u32 = 64;
/// Past this many keys a 1-row decode takes the tiled path: 8 workgroups idle the GPU on long prefixes.
const decode_tile_keys: u64 = 512;

// The compiled shader images Attention runs; every field is a real SPIR-V image of the named variant.
pub const Shaders = struct {
    rope_bf16: []align(4) const u8,
    sdpa_rows_bf16: []align(4) const u8,
    sdpa_rows_bf16_long: []align(4) const u8,
    sdpa_indexed_bf16: []align(4) const u8,
    gate_bf16: []align(4) const u8,
    rope_f32: []align(4) const u8,
    rope_f32_kcache: []align(4) const u8,
    sdpa_rows_f32q: []align(4) const u8,
    sdpa_rows_f32q_long: []align(4) const u8,
    gate_f32: []align(4) const u8,
    sdpa_scores_tile_bf16: []align(4) const u8,
    sdpa_scores_tile_f32q: []align(4) const u8,
    sdpa_softmax_rows: []align(4) const u8,
    sdpa_pv_tile_bf16: []align(4) const u8,
    sdpa_pv_tile_f32: []align(4) const u8,
};

/// attention_gate.comp's own one-word push block.
const GateParams = extern struct { words: u32 = 0 };
const gate_push_bytes: u32 = @sizeOf(GateParams);

const gate_row_elems: u64 = query_heads * head_dim; // 2048
const gate_row_words: u64 = gate_row_elems / 2;

comptime {
    if (gate_push_bytes != 4) @compileError("attention_gate push block must stay one word");
}

pub const Attention = struct {
    dev: *const Device,
    /// Mutable: cacheKV rebinds the shared Ops copy_u16 pipeline (bind needs *Pipeline).
    ops: *Ops,
    rope_bf16: dispatch.Pipeline,
    sdpa_bf16: dispatch.Pipeline,
    sdpa_bf16_long: dispatch.Pipeline,
    sdpa_indexed: dispatch.Pipeline,
    gate_bf16: dispatch.Pipeline,
    rope_f32: dispatch.Pipeline,
    rope_f32_kcache: dispatch.Pipeline,
    sdpa_f32q: dispatch.Pipeline,
    sdpa_f32q_long: dispatch.Pipeline,
    gate_f32: dispatch.Pipeline,
    // Prefill chunks of 2..tile_max_rows rows: tiled scores, softmax and PV over a global score scratch.
    scores_bf16: dispatch.Pipeline,
    scores_f32q: dispatch.Pipeline,
    softmax_rows: dispatch.Pipeline,
    pv_bf16: dispatch.Pipeline,
    pv_f32: dispatch.Pipeline,
    score_scratch: Buffer,
    denom_scratch: Buffer,
    // The i32 base position is read by each rope dispatch; setBasePosition writes it between operations.
    offsets: Buffer,

    // Builds three pipelines; checks bf16 features, shared memory, and Pipeline.init’s 1024-thread workgroup limit.
    pub fn init(dev: *const Device, shaders: Shaders, ops: *Ops) Error!Attention {
        if (!dev.features.storage16 or !dev.features.int16) return error.MissingFeature;
        if (dev.properties.limits.maxComputeSharedMemorySize < sdpa_shared_bytes) return error.MissingFeature;
        const subgroup_ops = dev.v11.subgroupSupportedOperations;
        const subgroup_want = c.VK_SUBGROUP_FEATURE_BASIC_BIT | c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        if (dev.v11.subgroupSupportedStages & c.VK_SHADER_STAGE_COMPUTE_BIT == 0) return error.MissingFeature;
        if (subgroup_ops & subgroup_want != subgroup_want) return error.MissingFeature;
        if (!subgroup.lanes32(dev.features, dev.v11, dev.v13, .{ 256, 1, 1 })) return error.MissingFeature;
        var a: Attention = .{
            .dev = dev,
            .ops = ops,
            .rope_bf16 = undefined,
            .sdpa_bf16 = undefined,
            .sdpa_bf16_long = undefined,
            .sdpa_indexed = undefined,
            .gate_bf16 = undefined,
            .rope_f32 = undefined,
            .rope_f32_kcache = undefined,
            .sdpa_f32q = undefined,
            .sdpa_f32q_long = undefined,
            .gate_f32 = undefined,
            .scores_bf16 = undefined,
            .scores_f32q = undefined,
            .softmax_rows = undefined,
            .pv_bf16 = undefined,
            .pv_f32 = undefined,
            .score_scratch = undefined,
            .denom_scratch = undefined,
            .offsets = try Buffer.init(dev, .device, 4),
        };
        errdefer a.offsets.deinit();
        // fast_rope reads input, output and the offsets slot; output is binding 1.
        a.rope_bf16 = try dispatch.Pipeline.init(dev, shaders.rope_bf16, .{ .bindings = 3, .push_bytes = params.push_bytes, .writes = 1 << 1 });
        errdefer a.rope_bf16.deinit();
        a.sdpa_bf16 = try dispatch.Pipeline.init(dev, shaders.sdpa_rows_bf16, .{ .bindings = 4, .push_bytes = params.push_bytes, .writes = 1 << 3 });
        errdefer a.sdpa_bf16.deinit();
        a.sdpa_bf16_long = try dispatch.Pipeline.init(dev, shaders.sdpa_rows_bf16_long, .{ .bindings = 5, .push_bytes = params.push_bytes, .writes = (1 << 3) | (1 << 4) });
        errdefer a.sdpa_bf16_long.deinit();
        a.sdpa_indexed = try dispatch.Pipeline.init(dev, shaders.sdpa_indexed_bf16, .{ .bindings = 5, .push_bytes = params.push_bytes, .writes = 1 << 3 });
        errdefer a.sdpa_indexed.deinit();
        a.gate_bf16 = try dispatch.Pipeline.init(dev, shaders.gate_bf16, .{ .bindings = 3, .push_bytes = gate_push_bytes, .writes = 1 << 2 });
        errdefer a.gate_bf16.deinit();
        a.rope_f32 = try dispatch.Pipeline.init(dev, shaders.rope_f32, .{ .bindings = 3, .push_bytes = params.push_bytes, .writes = 1 << 1 });
        errdefer a.rope_f32.deinit();
        a.rope_f32_kcache = try dispatch.Pipeline.init(dev, shaders.rope_f32_kcache, .{ .bindings = 3, .push_bytes = params.push_bytes, .writes = 1 << 1 });
        errdefer a.rope_f32_kcache.deinit();
        a.sdpa_f32q = try dispatch.Pipeline.init(dev, shaders.sdpa_rows_f32q, .{ .bindings = 4, .push_bytes = params.push_bytes, .writes = 1 << 3 });
        errdefer a.sdpa_f32q.deinit();
        a.sdpa_f32q_long = try dispatch.Pipeline.init(dev, shaders.sdpa_rows_f32q_long, .{ .bindings = 5, .push_bytes = params.push_bytes, .writes = (1 << 3) | (1 << 4) });
        errdefer a.sdpa_f32q_long.deinit();
        a.gate_f32 = try dispatch.Pipeline.init(dev, shaders.gate_f32, .{ .bindings = 3, .push_bytes = gate_push_bytes, .writes = 1 << 2 });
        errdefer a.gate_f32.deinit();
        a.scores_bf16 = try dispatch.Pipeline.init(dev, shaders.sdpa_scores_tile_bf16, .{ .bindings = 3, .push_bytes = params.push_bytes, .writes = 1 << 2 });
        errdefer a.scores_bf16.deinit();
        a.scores_f32q = try dispatch.Pipeline.init(dev, shaders.sdpa_scores_tile_f32q, .{ .bindings = 3, .push_bytes = params.push_bytes, .writes = 1 << 2 });
        errdefer a.scores_f32q.deinit();
        a.softmax_rows = try dispatch.Pipeline.init(dev, shaders.sdpa_softmax_rows, .{ .bindings = 2, .push_bytes = params.push_bytes, .writes = (1 << 0) | (1 << 1) });
        errdefer a.softmax_rows.deinit();
        a.pv_bf16 = try dispatch.Pipeline.init(dev, shaders.sdpa_pv_tile_bf16, .{ .bindings = 4, .push_bytes = params.push_bytes, .writes = 1 << 2 });
        errdefer a.pv_bf16.deinit();
        a.pv_f32 = try dispatch.Pipeline.init(dev, shaders.sdpa_pv_tile_f32, .{ .bindings = 4, .push_bytes = params.push_bytes, .writes = 1 << 2 });
        errdefer a.pv_f32.deinit();
        a.score_scratch = try Buffer.init(dev, .device, score_scratch_words * 4);
        errdefer a.score_scratch.deinit();
        a.denom_scratch = try Buffer.init(dev, .device, query_heads * tile_max_rows * 4);
        return a;
    }

    // Deinit after successful completion only; Timeout/InFlight may leave GPU-owned resources, so use commands.orExit.
    pub fn deinit(a: *Attention) void {
        a.rope_bf16.deinit();
        a.sdpa_bf16.deinit();
        a.sdpa_bf16_long.deinit();
        a.sdpa_indexed.deinit();
        a.gate_bf16.deinit();
        a.rope_f32.deinit();
        a.rope_f32_kcache.deinit();
        a.sdpa_f32q.deinit();
        a.sdpa_f32q_long.deinit();
        a.gate_f32.deinit();
        a.scores_bf16.deinit();
        a.scores_f32q.deinit();
        a.softmax_rows.deinit();
        a.pv_bf16.deinit();
        a.pv_f32.deinit();
        a.score_scratch.deinit();
        a.denom_scratch.deinit();
        a.offsets.deinit();
    }

    // Writes the segment base (cache length) inline in the open batch so rope reads it without flushing the queue.
    pub fn setBasePosition(a: *Attention, cmds: *Commands, staging: Buffer, position: i64, timeout_ns: u64) Error!void {
        _ = staging;
        _ = timeout_ns;
        if (position < 0 or position > std.math.maxInt(i32)) return error.Invalid;
        const bits: u32 = @bitCast(@as(i32, @intCast(position)));
        try commands.fillInBatch(cmds, a.offsets, 0, 4, bits);
    }

    // Rotates normalized q (rows,8,256); bf16 stays word-packed, the wide f32 path addresses elements.
    pub fn ropeQueries(a: *Attention, cmds: *Commands, out: View, q: View, rows: u64, timeout_ns: u64) Error!void {
        const plan = try ropePlan(out.elements, q.elements, rows, query_heads);
        if (out.overlaps(q)) return error.Aliased;
        const f32io = out.kind == .f32;
        if (q.kind != (if (f32io) tensor.Kind.f32 else tensor.Kind.bf16) or out.kind != q.kind) return error.Invalid;
        const pipe = if (f32io) &a.rope_f32 else &a.rope_bf16;
        try pipe.bind(&.{ q.bind(), out.bind(), a.offsetBinding() });
        try a.ropeRun(pipe, cmds, plan, queryStrides(), 0, if (f32io) plan.elements else plan.words, timeout_ns);
    }

    // K rotates into cache (rounded to bf16 on landing); V rides the f32->bf16 rounding copy in wide layers.
    pub fn cacheKV(a: *Attention, cmds: *Commands, cache_keys: View, cache_values: View, knorm: View, v: View, rows: u64, base: u64, capacity: u64, timeout_ns: u64) Error!void {
        if (cache_keys.kind != .bf16 or cache_values.kind != .bf16) return error.Invalid;
        if (knorm.kind != .bf16 and knorm.kind != .f32) return error.Invalid;
        if (v.kind != knorm.kind) return error.Invalid;
        const cache_elems = kv_heads *| capacity *| head_dim;
        if (cache_keys.elements != cache_elems or cache_values.elements != cache_elems) return error.Invalid;
        const end = std.math.add(u64, base, rows) catch return error.TooLarge;
        if (end > capacity) return error.OutOfRange;
        if (cache_keys.overlaps(knorm) or cache_values.overlaps(v)) return error.Aliased;
        const plan = try ropePlan(knorm.elements, knorm.elements, rows, kv_heads);
        const wide = knorm.kind == .f32;
        // K: passthrough tail copies d >= 64; rotation covers d < 64; f32 in rounds to bf16 on the cache store.
        const rope = if (wide) &a.rope_f32_kcache else &a.rope_bf16;
        try rope.bind(&.{ knorm.bind(), cache_keys.bind(), a.offsetBinding() });
        try a.ropeRun(rope, cmds, plan, .{
            .in_head = head_dim,
            .in_time = kv_heads * head_dim,
            .out_head = capacity * head_dim, // cache head stride
            .out_time = head_dim, // cache time stride
        }, base * head_dim, if (wide) plan.elements else plan.words, timeout_ns);
        // V: copy_general, dims 3; bf16 is a bit-exact uint16 transport, f32 rounds to bf16 on landing.
        const copy = try vCopyPlan(rows, capacity, v.elements);
        const vpipe = if (wide) &a.ops.copy_f32_bf16 else &a.ops.copy_u16;
        try vpipe.bind(&.{ v.bind(), a.ops.dummyBinding(), cache_values.bind(), a.ops.dummyBinding() });
        var p: params.Params = .{
            .count = copy.elements,
            .dims = 3,
            .shape = .{ @intCast(head_dim), @intCast(kv_heads), try ops_mod.cast32(rows), 0 },
            .in_strides = .{ 1, @intCast(head_dim), @intCast(kv_heads * head_dim), 0 },
            .out_strides = .{ 1, try ops_mod.cast32(capacity * head_dim), @intCast(head_dim), 0 },
        };
        p.output_offset = try ops_mod.cast32(base * head_dim);
        try vpipe.run(cmds, std.mem.asBytes(&p), try groups(copy.elements, vpipe.local[0], a.dev.properties.limits.maxComputeWorkGroupCount[0]), timeout_ns);
    }

    // SDPA scales q once, streams f32 scores; Metal scales per-score in 128-key chunks. No bit-exact/performance claim.
    pub fn attend(a: *Attention, cmds: *Commands, y: View, queries: View, cache_keys: View, cache_values: View, stream: ?View, prefix: u64, rows: u64, capacity: u64, timeout_ns: u64) Error!void {
        return a.attendOn(.auto, cmds, y, queries, cache_keys, cache_values, stream, prefix, rows, capacity, timeout_ns);
    }

    /// Which dispatch attendOn runs: auto routes, the others force a path so a gate can compare.
    pub const Path = enum { auto, single, tiled };

    pub fn attendOn(a: *Attention, path: Path, cmds: *Commands, y: View, queries: View, cache_keys: View, cache_values: View, stream: ?View, prefix: u64, rows: u64, capacity: u64, timeout_ns: u64) Error!void {
        const plan = try attendPlan(prefix, rows, capacity, queries.elements, y.elements, cache_keys.elements, cache_values.elements, if (stream) |s| s.elements else 0);
        try attendKinds(y, queries, cache_keys, cache_values);
        if (y.overlaps(queries) or y.overlaps(cache_keys) or y.overlaps(cache_values)) return error.Aliased;
        const routed = plan.rows <= tile_max_rows and (plan.rows > 1 or plan.total_keys >= decode_tile_keys);
        if (switch (path) {
            .auto => routed,
            .single => false,
            .tiled => plan.rows <= tile_max_rows,
        }) return a.attendTiled(cmds, y, queries, cache_keys, cache_values, plan, capacity, timeout_ns);
        // The caller's stream switches to STREAM_GLOBAL: same arithmetic, with scores a gate can read.
        const long = plan.total_keys > shared_stream_keys or stream != null;
        var bindings: [5]dispatch.Binding = .{ queries.bind(), cache_keys.bind(), cache_values.bind(), y.bind(), undefined };
        const pipe = if (long) blk: {
            const s = stream orelse return error.Invalid;
            if (s.kind != .f32) return error.Invalid;
            if (s.elements < plan.rows *| query_heads *| plan.total_keys) return error.Invalid;
            if (s.overlaps(y) or s.overlaps(queries) or s.overlaps(cache_keys) or s.overlaps(cache_values)) return error.Aliased;
            bindings[4] = s.bind();
            break :blk if (queries.kind == .f32) &a.sdpa_f32q_long else &a.sdpa_bf16_long;
        } else if (queries.kind == .f32) &a.sdpa_f32q else &a.sdpa_bf16;
        try pipe.bind(if (long) bindings[0..5] else bindings[0..4]);
        var p: params.Params = .{
            .matrix_m = @intCast(query_heads), // repeats = 8/2 = 4
            .matrix_n = @intCast(kv_heads),
            .matrix_k = plan.total_keys,
            .flags = 0,
            .alpha = scale,
            .dims = plan.rows, // q_len
            .shape = .{ @intCast(head_dim), try ops_mod.cast32(capacity * head_dim), @intCast(head_dim), 1 },
            .in_strides = .{ 1, try ops_mod.cast32(capacity * head_dim), @intCast(head_dim), 1 },
            .out_strides = .{ @intCast(query_heads * head_dim), 0, 0, 0 },
        };
        const groups_x = std.math.cast(u32, plan.rows) orelse return error.TooLarge;
        try pipe.run(cmds, std.mem.asBytes(&p), .{ @intCast(query_heads), groups_x, 1 }, timeout_ns);
    }

    // Tiled scores, softmax and P*V over row chunks; keeps the decode kernel's accumulation order bit-for-bit.
    fn attendTiled(a: *Attention, cmds: *Commands, y: View, queries: View, cache_keys: View, cache_values: View, plan: AttendPlan, capacity: u64, timeout_ns: u64) Error!void {
        var p: params.Params = .{
            .matrix_m = @intCast(query_heads),
            .matrix_n = @intCast(kv_heads),
            .matrix_k = plan.total_keys,
            .flags = 0,
            .alpha = scale,
            .dims = plan.rows,
            .shape = .{ @intCast(head_dim), try ops_mod.cast32(capacity * head_dim), @intCast(head_dim), 1 },
            .in_strides = .{ 1, try ops_mod.cast32(capacity * head_dim), @intCast(head_dim), 1 },
            .out_strides = .{ @intCast(query_heads * head_dim), @intCast(max_visible_keys), 0, 0 }, // [1] = score row stride
        };
        const scores = try View.init(&a.score_scratch, .f32, 0, score_scratch_words);
        const denoms = try View.init(&a.denom_scratch, .f32, 0, query_heads * tile_max_rows);
        const f32q = queries.kind == .f32;
        const sp = if (f32q) &a.scores_f32q else &a.scores_bf16;
        const pv = if (f32q) &a.pv_f32 else &a.pv_bf16;
        const row_blocks: u32 = (plan.rows + 3) / 4;
        const key_tiles: u32 = (plan.total_keys + 15) / 16;
        try sp.bind(&.{ queries.bind(), cache_keys.bind(), scores.bind() });
        try sp.run(cmds, std.mem.asBytes(&p), .{ key_tiles, row_blocks, @intCast(kv_heads) }, timeout_ns);
        try a.softmax_rows.bind(&.{ scores.bind(), denoms.bind() });
        try a.softmax_rows.run(cmds, std.mem.asBytes(&p), .{ @intCast(query_heads), plan.rows, 1 }, timeout_ns);
        try pv.bind(&.{ scores.bind(), cache_values.bind(), y.bind(), denoms.bind() });
        try pv.run(cmds, std.mem.asBytes(&p), .{ @intCast(head_dim / 16), row_blocks, @intCast(kv_heads) }, timeout_ns);
    }

    /// Public mirror of tile_max_rows: the tiled probs' head stride is tile_rows * max_visible_keys.
    pub const tile_rows: u64 = tile_max_rows;
    /// The tiled score scratch's size in f32 words, for the gate's full-scratch fetch.
    pub const score_scratch_words: u64 = query_heads * tile_max_rows * max_visible_keys;
    // selected position instead of visiting every cache row — the actual-cpp
    // FC_flash_attn_ext_vec_row_list mechanism. index < 0 skips the slot; rows clamp
    // to capacity-1. No gather pass materializes the picked rows; K/V traffic is the
    // selected list only. matrix_k carries the list length, dims the row clamp bound.
    pub fn attendIndexed(a: *Attention, cmds: *Commands, y: View, queries: View, cache_keys: View, cache_values: View, indices: *const Buffer, sel: u64, capacity: u64, timeout_ns: u64) Error!void {
        _ = try indexedAttendPlan(sel, capacity, queries.elements, y.elements, cache_keys.elements, cache_values.elements, indices.len);
        if (y.kind != .bf16 or queries.kind != .bf16) return error.Invalid;
        if (cache_keys.kind != .bf16 or cache_values.kind != .bf16) return error.Invalid;
        if (y.overlaps(queries) or y.overlaps(cache_keys) or y.overlaps(cache_values)) return error.Aliased;
        try a.sdpa_indexed.bind(&.{ queries.bind(), cache_keys.bind(), cache_values.bind(), y.bind(), .{ .buffer = indices, .len = sel * 4 } });
        var p: params.Params = .{
            .matrix_m = @intCast(query_heads),
            .matrix_n = @intCast(kv_heads),
            .matrix_k = @intCast(sel),
            .flags = 0,
            .alpha = scale,
            .dims = @intCast(capacity), // row clamp bound
            .shape = .{ @intCast(head_dim), try ops_mod.cast32(capacity * head_dim), @intCast(head_dim), 0 },
            .in_strides = .{ 0, try ops_mod.cast32(capacity * head_dim), @intCast(head_dim), 0 },
            .out_strides = .{ @intCast(head_dim), 0, 0, 0 },
        };
        try a.sdpa_indexed.run(cmds, std.mem.asBytes(&p), .{ @intCast(query_heads), 1, 1 }, timeout_ns);
    }

    // Gate is bf16(ctx*bf16(sigmoid(gate))) narrow or f32(ctx*sigmoid(gate)) wide; qraw's second halves hold the gate.
    pub fn gateOutput(a: *Attention, cmds: *Commands, out: View, ctx: View, qraw: View, rows: u64, timeout_ns: u64) Error!void {
        const plan = try gatePlan(out.elements, ctx.elements, qraw.elements, rows);
        try gateKinds(out, ctx, qraw);
        const wide = out.kind == .f32;
        if (out.overlaps(ctx) or out.overlaps(qraw)) return error.Aliased;
        const pipe = if (wide) &a.gate_f32 else &a.gate_bf16;
        try pipe.bind(&.{ ctx.bind(), qraw.bind(), out.bind() });
        const words = if (wide) plan.elements else plan.words;
        const p: GateParams = .{ .words = words };
        try pipe.run(cmds, std.mem.asBytes(&p), try groups(words, pipe.local[0], a.dev.properties.limits.maxComputeWorkGroupCount[0]), timeout_ns);
    }

    fn offsetBinding(a: *const Attention) dispatch.Binding {
        return .{ .buffer = &a.offsets, .len = 4 };
    }

    // out_base offsets cache; trig uses vulkan_trig.h wrappers, not metal::cos/sin; exp/pow/cos may differ in ulps.
    fn ropeRun(a: *Attention, pipe: *dispatch.Pipeline, cmds: *Commands, plan: RopePlan, strides: RopeStrides, out_base: u64, items: u32, timeout_ns: u64) Error!void {
        // Passthrough inv_freq is exp(-i*beta), with beta=ln(1e7)/32, yielding 1e7^(-i/32) up to exp/pow ulps.
        var p: params.Params = .{
            .count = items,
            .flags = rope_flags,
            .alpha = 1.0, // position = 1 * (t + base)
            .beta = @log(theta) / @as(f32, rotary_pairs),
            .dims = @intCast(rotary_pairs), // half_dims
            .shape = .{ plan.heads, plan.rows, @intCast(head_dim), 0 }, // heads, time, rotated-axis extent
            .in_strides = .{ @intCast(strides.in_head), try ops_mod.cast32(strides.in_time), 1, 0 },
            .out_strides = .{ try ops_mod.cast32(strides.out_head), try ops_mod.cast32(strides.out_time), 1, 0 },
        };
        p.output_offset = try ops_mod.cast32(out_base);
        try pipe.run(cmds, std.mem.asBytes(&p), try groups(items, pipe.local[0], a.dev.properties.limits.maxComputeWorkGroupCount[0]), timeout_ns);
    }
};

/// ropeRun's push flags: bit0 forward, bit3 passthrough tail (fast_rope.comp).
const rope_flags: u32 = 1 | 8;

const RopeStrides = struct { in_head: u64, in_time: u64, out_head: u64, out_time: u64 };

/// (rows, heads, 256) bf16, contiguous on both sides.
fn queryStrides() RopeStrides {
    return .{
        .in_head = head_dim,
        .in_time = query_heads * head_dim,
        .out_head = head_dim,
        .out_time = query_heads * head_dim,
    };
}

fn groups(count: u64, local: u32, max_x: u32) Error![3]u32 {
    const n = std.math.cast(u32, (count + local - 1) / local) orelse return error.TooLarge;
    return .{ @min(n, max_x), 1, 1 };
}

// Rope geometry: bf16 addresses packed words (two halves), f32 addresses elements; pure and host-tested.
pub const RopePlan = struct { rows: u32, heads: u32, words: u32, elements: u32 };

pub fn ropePlan(out_elements: u64, in_elements: u64, rows: u64, heads: u64) Error!RopePlan {
    if (rows == 0 or rows > std.math.maxInt(u32)) return error.Invalid;
    const row_elems = heads *| head_dim;
    const total = rows *| row_elems;
    if (in_elements != total or out_elements != total) return error.Invalid;
    if (heads != query_heads and heads != kv_heads) return error.Invalid;
    return .{
        .rows = @intCast(rows),
        .heads = @intCast(heads),
        .words = try ops_mod.cast32(total / 2), // one word per bf16 pair
        .elements = try ops_mod.cast32(total),
    };
}

/// V scatter geometry (rows of 2*256 elements into a capacity cache).
pub const VCopyPlan = struct { elements: u32 };

pub fn vCopyPlan(rows: u64, capacity: u64, v_elements: u64) Error!VCopyPlan {
    if (rows == 0 or capacity == 0 or rows > capacity) return error.Invalid;
    const row_elems = kv_heads * head_dim;
    const total = rows *| row_elems;
    if (v_elements != total) return error.Invalid;
    if (capacity *| row_elems > std.math.maxInt(u32)) return error.TooLarge; // output offsets stay u32
    return .{ .elements = try ops_mod.cast32(total) };
}

// Causal SDPA row r sees prefix+r+1 keys, including its own; later keys are unread. Pure and host-tested.
pub const AttendPlan = struct { rows: u32, total_keys: u32 };

pub fn attendPlan(prefix: u64, rows: u64, capacity: u64, q_elements: u64, y_elements: u64, k_elements: u64, v_elements: u64, stream_elements: u64) Error!AttendPlan {
    if (rows == 0 or rows > std.math.maxInt(u32)) return error.Invalid;
    const total = std.math.add(u64, prefix, rows) catch return error.TooLarge;
    if (capacity == 0 or total > capacity) return error.OutOfRange;
    if (total > max_visible_keys) return error.ContextTooLong;
    const row_elems = query_heads * head_dim;
    if (q_elements != rows *| row_elems or y_elements != rows *| row_elems) return error.Invalid;
    const cache_elems = kv_heads *| capacity *| head_dim;
    if (k_elements != cache_elems or v_elements != cache_elems) return error.Invalid;
    if (capacity *| head_dim > std.math.maxInt(u32)) return error.TooLarge;
    if (total > shared_stream_keys and stream_elements < rows *| query_heads *| total) return error.Invalid;
    return .{ .rows = @intCast(rows), .total_keys = try ops_mod.cast32(total) };
}

/// Row-list decode geometry: the picked-key list caps at 2048 entries (the QSA
/// pick bound upstream), each i32; the cache and one-query activations are checked
/// against the same shapes attendNative requires. Pure and host-tested.
pub const max_indexed_keys: u64 = 2048;
pub const IndexedAttendPlan = struct { sel: u32 };

pub fn indexedAttendPlan(sel: u64, capacity: u64, q_elements: u64, y_elements: u64, k_elements: u64, v_elements: u64, index_bytes: u64) Error!IndexedAttendPlan {
    if (sel == 0 or sel > max_indexed_keys) return error.Invalid;
    if (index_bytes < sel *| 4) return error.Invalid;
    const row_elems = query_heads * head_dim;
    if (q_elements != row_elems or y_elements != row_elems) return error.Invalid;
    if (capacity == 0) return error.OutOfRange;
    const cache_elems = kv_heads *| capacity *| head_dim;
    if (k_elements != cache_elems or v_elements != cache_elems) return error.Invalid;
    if (capacity *| head_dim > std.math.maxInt(u32)) return error.TooLarge;
    return .{ .sel = @intCast(sel) };
}

/// Gate geometry; words covers the bf16 pair count, elements the f32 count; pure and host-tested.
pub const GatePlan = struct { rows: u32, words: u32, elements: u32 };

pub fn gatePlan(out_elements: u64, ctx_elements: u64, qraw_elements: u64, rows: u64) Error!GatePlan {
    if (rows == 0 or rows > std.math.maxInt(u32)) return error.Invalid;
    if (ctx_elements != rows *| gate_row_elems or out_elements != rows *| gate_row_elems) return error.Invalid;
    if (qraw_elements != rows *| (2 * gate_row_elems)) return error.Invalid;
    return .{
        .rows = @intCast(rows),
        .words = try ops_mod.cast32(rows * gate_row_words),
        .elements = try ops_mod.cast32(rows * gate_row_elems),
    };
}

// attend's kinds: y and queries share bf16 (narrow) or f32 (wide); the K/V cache views are always bf16 rows.
fn attendKinds(y: View, queries: View, cache_keys: View, cache_values: View) Error!void {
    if (y.kind != queries.kind or (queries.kind != .bf16 and queries.kind != .f32)) return error.Invalid;
    if (cache_keys.kind != .bf16 or cache_values.kind != .bf16) return error.Invalid;
}

// gateOutput's kinds: out, ctx and qraw share one kind and only bf16 or f32 selects a kernel.
fn gateKinds(out: View, ctx: View, qraw: View) Error!void {
    if (out.kind != .bf16 and out.kind != .f32) return error.Invalid;
    if (ctx.kind != out.kind or qraw.kind != out.kind) return error.Invalid;
}

const testing = std.testing;

test "ropePlan derives the word count and refuses torn or foreign shapes" {
    const plan = try ropePlan(4 * 8 * 256, 4 * 8 * 256, 4, query_heads);
    try testing.expectEqual(@as(u32, 4 * 8 * 128), plan.words);
    try testing.expectEqual(@as(u32, 4 * 8 * 256), plan.elements);
    const kv = try ropePlan(3 * 2 * 256, 3 * 2 * 256, 3, kv_heads);
    try testing.expectEqual(@as(u32, 3 * 2 * 128), kv.words);
    try testing.expectEqual(@as(u32, 3 * 2 * 256), kv.elements);
    try testing.expectError(error.Invalid, ropePlan(4 * 8 * 256 + 1, 4 * 8 * 256, 4, query_heads));
    try testing.expectError(error.Invalid, ropePlan(4 * 8 * 256, 4 * 8 * 256, 4, 4)); // not the model's head count
    try testing.expectError(error.Invalid, ropePlan(0, 0, 0, query_heads));
    try testing.expectError(error.TooLarge, ropePlan(1 << 35, 1 << 35, 1 << 24, query_heads)); // words past u32
}

test "attendPlan keeps the causal prefix and refuses long or torn contexts" {
    // rows > 1: each row's visible count is prefix + row + 1.
    const plan = try attendPlan(100, 3, 128, 3 * 8 * 256, 3 * 8 * 256, 2 * 128 * 256, 2 * 128 * 256, 0);
    try testing.expectEqual(@as(u32, 103), plan.total_keys);
    try testing.expectEqual(@as(u32, 3), plan.rows);
    try testing.expectError(error.OutOfRange, attendPlan(126, 3, 128, 3 * 2048, 3 * 2048, 2 * 128 * 256, 2 * 128 * 256, 0));
    try testing.expectError(error.ContextTooLong, attendPlan(max_visible_keys, 1, max_visible_keys + 1, 2048, 2048, 2 * (max_visible_keys + 1) * 256, 2 * (max_visible_keys + 1) * 256, 0));
    try testing.expectError(error.Invalid, attendPlan(0, 3, 128, 2 * 2048, 3 * 2048, 2 * 128 * 256, 2 * 128 * 256, 0));
    try testing.expectError(error.Invalid, attendPlan(0, 3, 128, 3 * 2048, 3 * 2048, 2 * 127 * 256, 2 * 128 * 256, 0));
    try testing.expectError(error.TooLarge, attendPlan(0, 1, 1 << 25, 2048, 2048, 2 * (1 << 25) * 256, 2 * (1 << 25) * 256, 0));
    // Past the shared stream the f32 stream view must cover 8 * rows * total keys.
    try testing.expectEqual(@as(u32, 7169), (try attendPlan(7168, 1, 8192, 2048, 2048, 2 * 8192 * 256, 2 * 8192 * 256, 8 * 7169)).total_keys);
    try testing.expectError(error.Invalid, attendPlan(7168, 1, 8192, 2048, 2048, 2 * 8192 * 256, 2 * 8192 * 256, 8 * 7169 - 1));
    try testing.expectEqual(@as(u32, 8192), (try attendPlan(8191, 1, 8192, 2048, 2048, 2 * 8192 * 256, 2 * 8192 * 256, 8 * 8192)).total_keys);
    try testing.expectError(error.ContextTooLong, attendPlan(max_visible_keys, 2, max_visible_keys + 2, 2 * 2048, 2 * 2048, 2 * (max_visible_keys + 2) * 256, 2 * (max_visible_keys + 2) * 256, 8 * 2 * (max_visible_keys + 2)));
}

test "vCopyPlan refuses rows past capacity and caches past u32 offsets" {
    const plan = try vCopyPlan(4, 16, 4 * 2 * 256);
    try testing.expectEqual(@as(u32, 4 * 2 * 256), plan.elements);
    try testing.expectError(error.Invalid, vCopyPlan(17, 16, 17 * 2 * 256));
    try testing.expectError(error.Invalid, vCopyPlan(4, 16, 5 * 2 * 256));
    try testing.expectError(error.TooLarge, vCopyPlan(1, 1 << 24, 2 * 256));
}

test "gatePlan derives the word count and refuses torn rows" {
    const plan = try gatePlan(4 * 2048, 4 * 2048, 4 * 4096, 4);
    try testing.expectEqual(@as(u32, 4 * 1024), plan.words);
    try testing.expectEqual(@as(u32, 4 * 2048), plan.elements);
    try testing.expectError(error.Invalid, gatePlan(4 * 2048, 4 * 2048 + 1, 4 * 4096, 4));
    try testing.expectError(error.Invalid, gatePlan(4 * 2048, 4 * 2048, 4 * 4095, 4));
    try testing.expectError(error.Invalid, gatePlan(0, 0, 0, 0));
}

test "attendKinds accepts bf16 or f32 q/y and refuses every non-bf16 cache view" {
    const dev: *const Device = @ptrFromInt(0x5000);
    const words: usize = 4096;
    const buf = Buffer{ .dev = dev, .handle = @ptrFromInt(0x10), .memory = @ptrFromInt(0x20), .len = words * 4, .kind = .device, .mapped = null, .coherent = false };
    const bf = try View.init(&buf, .bf16, 0, words / 2);
    const f3 = try View.init(&buf, .f32, 0, words / 4);
    try attendKinds(bf, bf, bf, bf);
    try attendKinds(f3, f3, bf, bf);
    try testing.expectError(error.Invalid, attendKinds(bf, bf, f3, bf)); // an f32 K view is not a cache row
    try testing.expectError(error.Invalid, attendKinds(f3, f3, bf, f3)); // and neither is an f32 V view
    const u16v = try View.init(&buf, .u16, 0, words / 2);
    try testing.expectError(error.Invalid, attendKinds(bf, bf, u16v, bf)); // u16 matches bf16's extent
    try testing.expectError(error.Invalid, attendKinds(bf, bf, u16v, u16v)); // matching u16 K/V is still not a cache row
    try testing.expectError(error.Invalid, attendKinds(bf, f3, bf, bf)); // mixed q/y kinds still refuse
}

test "gateKinds accepts only the narrow and wide kinds on all three views" {
    const dev: *const Device = @ptrFromInt(0x5000);
    const words: usize = 4096;
    const buf = Buffer{ .dev = dev, .handle = @ptrFromInt(0x10), .memory = @ptrFromInt(0x20), .len = words * 4, .kind = .device, .mapped = null, .coherent = false };
    const bf = try View.init(&buf, .bf16, 0, words / 2);
    const f3 = try View.init(&buf, .f32, 0, words / 4);
    const u16v = try View.init(&buf, .u16, 0, words / 2);
    try gateKinds(bf, bf, bf);
    try gateKinds(f3, f3, f3);
    try testing.expectError(error.Invalid, gateKinds(u16v, u16v, u16v)); // matching integer views selected gate_bf16 before
    try testing.expectError(error.Invalid, gateKinds(f3, bf, f3)); // a bf16 ctx on the f32 path
    try testing.expectError(error.Invalid, gateKinds(bf, bf, f3)); // and an f32 qraw on the bf16 path
}

test "indexedAttendPlan bounds the pick list and checks the one-query shapes" {
    const plan = try indexedAttendPlan(37, 128, 2048, 2048, 2 * 128 * 256, 2 * 128 * 256, 37 * 4);
    try testing.expectEqual(@as(u32, 37), plan.sel);
    try testing.expectError(error.Invalid, indexedAttendPlan(0, 128, 2048, 2048, 2 * 128 * 256, 2 * 128 * 256, 0));
    try testing.expectError(error.Invalid, indexedAttendPlan(max_indexed_keys + 1, 128, 2048, 2048, 2 * 128 * 256, 2 * 128 * 256, (max_indexed_keys + 1) * 4));
    try testing.expectError(error.Invalid, indexedAttendPlan(37, 128, 2048, 2048, 2 * 128 * 256, 2 * 128 * 256, 37 * 4 - 4));
    try testing.expectError(error.Invalid, indexedAttendPlan(37, 128, 2047, 2048, 2 * 128 * 256, 2 * 128 * 256, 37 * 4));
    try testing.expectError(error.Invalid, indexedAttendPlan(37, 128, 2048, 2048, 2 * 127 * 256, 2 * 128 * 256, 37 * 4));
    try testing.expectError(error.OutOfRange, indexedAttendPlan(37, 0, 2048, 2048, 0, 0, 37 * 4));
    try testing.expectError(error.TooLarge, indexedAttendPlan(1, 1 << 25, 2048, 2048, 2 * (1 << 25) * 256, 2 * (1 << 25) * 256, 4));
}

test "indexed decode source reads a row index per picked key and skips padded slots" {
    const src = @import("vulkan_comp_sources").sdpa_decode_indexed;
    // The port contract: index list at binding 4, base offset from lhs_size,
    // negative entries skipped, rows clamped to dims-1 before the K/V read.
    try testing.expect(std.mem.indexOf(u8, src, "index_data.values[params.lhs_size + key]") != null);
    try testing.expect(std.mem.indexOf(u8, src, "if (row >= 0)") != null);
    try testing.expect(std.mem.indexOf(u8, src, "min(uint(row), params.dims - 1u)") != null);
    try testing.expect(std.mem.indexOf(u8, src, "binding = 4") != null);
}

test "rope push flags match the masks the embedded rope shader actually tests" {
    const src = @import("vulkan_comp_sources").fast_rope;
    try testing.expectEqual(@as(u32, 1 | 8), rope_flags);
    try testing.expect(std.mem.indexOf(u8, src, "(params.flags & 1u)") != null);
    try testing.expect(std.mem.indexOf(u8, src, "(params.flags & 8u)") != null);
}
