//! Native geometry and a conservative whole-path budget are proved before a device allocation or kernel load.
const std = @import("std");
const cfg = @import("config.zig");
const moe_geometry = @import("moe_geometry.zig");
const qsa = @import("cuda_attention.zig");
pub const Backend = enum { metal, cuda, vulkan };
/// True once the CUDA UTQ serving backend is wired; prevents admitting UTQ without an active backend.
pub const cuda_utq_enabled = true;
/// True once the Metal UTQ serving backend is wired; prevents admitting UTQ without an active backend.
pub const metal_utq_enabled = true;
/// The most serving lanes (--parallel) one engine opens.
pub const max_streams = 128;
pub const metal4_moe_refusal = moe_geometry.metal4_moe_refusal;
pub const requiresMetal4Exl3 = moe_geometry.requiresMetal4Exl3;
pub const checkMetal4Exl3 = moe_geometry.checkMetal4Exl3;
/// Refuse routed MoE outside 256/8 when a Metal backend has neither Metal 4 kernels nor tensor units.
pub fn checkBackendExl3(comptime backend: Backend, b: anytype, c: *const cfg.Config, p: *cfg.Problem) error{UnsupportedQwen4}!void {
    const B = @TypeOf(b.*);
    if (comptime backend == .metal and @hasField(B, "metal4_kernels")) {
        const has_tu = if (comptime @hasField(B, "device") and @hasDecl(@FieldType(B, "device"), "tensorUnits")) b.device.tensorUnits() else false;
        try checkMetal4Exl3(c, b.metal4_kernels or has_tu, p);
    }
}
pub const FrameRotationPolicy = @import("frame_rotation.zig").Policy;

pub fn check(c: *const cfg.Config, backend: Backend, p: *cfg.Problem) !qsa.Geometry {
    if (c.quant.mode == .exl3 and backend != .cuda and backend != .metal) return p.reject("EXL3 backend");
    if (c.quant.mode == .utq and !((cuda_utq_enabled and backend == .cuda) or (metal_utq_enabled and backend == .metal))) return p.reject("UTQ backend");
    if (c.streams < 2 or c.streams > 8) return p.reject("hc_count");
    if (c.hidden == 0 or c.hidden % 256 != 0 or c.hidden > std.math.maxInt(i32) / (128 * c.streams)) return p.reject("hidden_size");
    if (c.key_dim != 128) return p.reject("linear_key_head_dim");
    if (c.value_dim != 128) return p.reject("linear_value_head_dim");
    if (c.conv != 4) return p.reject("linear_conv_kernel_dim");
    if (c.experts != 0) {
        try @import("moe_quant.zig").geometry(c);
        if (requiresMetal4Exl3(c) and (backend != .metal or c.quant.mode != .exl3)) return p.reject(metal4_moe_refusal);
    }
    const g = try qsa.Geometry.of(c, p);
    if (backend != .cuda and g.top > 512) return p.reject("indexer_budget");
    if (backend == .vulkan) {
        if (c.layers != 40 or c.hidden != 2048 or c.streams != 4 or c.lowrank != 256 or c.vocab != 248320 or c.experts != 256 or c.top_k != 8 or c.intermediate != 512)
            return p.reject("Vulkan Qwen4 Ultra layer geometry");
        if (g.heads != 16 or g.kv != 2 or g.index_heads != 4 or g.rotary != 64 or g.ratio != 4 or g.top != 512 or c.key_heads != 16 or c.value_heads != 32)
            return p.reject("Vulkan Qwen4 Ultra attention geometry");
        if (c.ple_count != 1 or !c.ple[1] or c.ple_dim != 2048 or c.ple_conv != 4 or c.ngram != 3 or c.ngram_parts != 128 or c.quant.mode != .bf16)
            return p.reject("Vulkan Qwen4 Ultra lexical and BF16 storage geometry");
    }
    if (g.top > std.math.maxInt(i32) / (2 * 1024)) return p.reject("indexer_budget");
    if (c.ple_count > 0) {
        const tail = std.math.mul(usize, c.ple_conv - 1, c.ngram) catch return p.reject("ple_conv_kernel_size");
        if (tail > std.math.maxInt(i32) / c.wide()) return p.reject("ple_conv_kernel_size");
    }
    return g;
}
/// The lane host steps 16 rows a stream; the engine and the draft charge size rings from it.
pub const serving_window: usize = 16;
/// Memory still promised to the target must not be re-admitted to an auxiliary drafter.
pub fn mtpBudget(room_now: u64, prompt_cache: u64, pending_target_reservation: u64) u64 {
    return room_now -| prompt_cache -| pending_target_reservation;
}
pub const Options = struct {
    variant: ?[]const u8 = null,
    capacity: usize,
    window: usize = serving_window,
    prefill_window: usize = 0,
    decision_only: bool = false,
    streams: usize = 1,
    budget: u64,
    config_digest: ?[32]u8 = null,
    embedding_residency: @import("input_embedding.zig").Residency = .auto,
    embedding: @import("input_embedding.zig").Bytes = .{},
    pinned_budget: u64 = std.math.maxInt(u64),
    shared_pool: bool = false,
    mapped: ?@import("mapped_admission.zig").Request = null,
    loops: ?u32 = null,
    hc_cascade: ?[]const u8 = null,
    hc_cascade_phase_gated: ?bool = null,
    ane_columns: u32 = 0,
    unmapped: bool = false,
    expert_cache_bytes: u64 = 0,
    frame_rotation: FrameRotationPolicy = .environment,
    frame_rotation_metrics: bool = false,
};
pub fn prefillWindow(o: Options) usize {
    return if (o.prefill_window > 0) @min(o.prefill_window, o.capacity) else o.window;
}
/// TF_QWEN4_WIDE_PROMPT: 1 lets TFP6 packs on Metal read prompts 128 tokens a pass, keeping only GDN's last state.
pub fn widePrompt() !bool {
    return @import("sys").environment.read(bool, "TF_QWEN4_WIDE_PROMPT", false);
}
pub fn verifyRows(o: Options) !usize {
    return @min(@as(usize, 128), try std.math.mul(usize, o.window, o.streams));
}
pub fn maxBatchRows(o: Options) !usize {
    return @max(prefillWindow(o), try verifyRows(o));
}
pub const Plan = struct {
    /// fp16 program weights plus input/output planes for the opted-in ANE share.
    ane: u64 = 0,
    rows: usize,
    scratch: usize,
    state: usize,
    last_logits: usize,
    auxiliary: usize,
    weights: u64,
    device: u64,
    embedding: @import("input_embedding.zig").Bytes = .{},
    pub fn make(c: *const cfg.Config, backend: Backend, weights: u64, o: Options, p: *cfg.Problem) !Plan {
        return makeInternal(c, backend, weights, null, 0, null, o, p);
    }
    pub fn makeWithLayout(c: *const cfg.Config, backend: Backend, weights: u64, layout: @import("state_layout.zig").Layout, extra_scratch: usize, o: Options, p: *cfg.Problem) !Plan {
        return makeInternal(c, backend, weights, layout, extra_scratch, null, o, p);
    }
    pub fn makeWithRotation(c: *const cfg.Config, backend: Backend, weights: u64, layout: @import("state_layout.zig").Layout, rollback_window: usize, extra_scratch: usize, o: Options, p: *cfg.Problem) !Plan {
        if (rollback_window > o.window) return p.reject("--window");
        return makeInternal(c, backend, weights, layout, extra_scratch, rollback_window, o, p);
    }
    fn makeInternal(c: *const cfg.Config, backend: Backend, weights: u64, layout_opt: ?@import("state_layout.zig").Layout, extra_scratch: usize, rollback_window: ?usize, o: Options, p: *cfg.Problem) !Plan {
        const g = try check(c, backend, p);
        if (o.capacity == 0 or o.capacity > c.context or o.capacity > std.math.maxInt(i32)) return p.reject("--context");
        if (o.window == 0 or o.window > 16) return p.reject("--window");
        if (backend == .cuda and o.prefill_window != 0 and c.quant.mode == .fp8_block) try @import("cuda_prefill.zig").check(c, p);
        if (o.prefill_window > 8192) return p.reject("--window");
        if (o.streams == 0 or o.streams > max_streams) return p.reject("--parallel");
        const rows = try maxBatchRows(o);
        const call_rows = @min(@max(o.window, prefillWindow(o)), o.capacity);
        // Wide passes keep last-only state and at most one logit row; all-row heads use the verify window.
        const logit_rows = try verifyRows(o);
        const scratch = try std.math.add(usize, extra_scratch, try scratchBytes(c, g, backend, .{ .rows = rows, .call_rows = call_rows, .logit_rows = logit_rows, .streams = o.streams, .capacity = o.capacity }));
        const layout = layout_opt orelse try @import("state_layout.zig").Layout.of(c, o.capacity);
        const state = if (rollback_window) |width|
            try layout.rotatedDeviceBytes(c, o.window, width)
        else
            try layout.deviceBytes(o.window);
        const logits = try std.math.mul(usize, c.vocab, 2);
        const slots = try std.math.mul(u64, o.streams, try std.math.add(usize, state, logits));
        const indexed = for (c.kinds[0..c.layers]) |kind| {
            if (kind == .indexed_attention) break true;
        } else false;
        const auxiliary: usize = if (indexed) try std.math.mul(usize, 3 + c.rotary / 2, 4) else 0;
        const ane: u64 = if (backend == .metal and o.ane_columns != 0) try @import("ane_share.zig").totalBytes(c, o.ane_columns, @import("ane_policy.zig").build_runtime_overhead) else 0;
        const total = try std.math.add(u64, auxiliary, try std.math.add(u64, ane, try std.math.add(u64, weights, try std.math.add(u64, scratch, slots))));
        const admitted = try std.math.add(u64, total, if (o.shared_pool) o.embedding.pinned else 0);
        if (admitted > o.budget or o.embedding.pinned > o.pinned_budget) {
            @import("input_embedding.zig").refusal(p, o.embedding, admitted, o.budget, o.pinned_budget);
            return error.Qwen4PathDoesNotFit;
        }
        return .{ .ane = ane, .rows = rows, .scratch = scratch, .state = state, .last_logits = logits, .auxiliary = auxiliary, .weights = weights, .device = total, .embedding = o.embedding };
    }
};

/// Device bytes one stream's state and last logits take at `context` tokens; 0 past the model's own context.
pub fn streamBytes(c: *const cfg.Config, window: usize, context: usize) !u64 {
    return streamBytesMode(c, window, context, false);
}

pub fn streamBytesMode(c: *const cfg.Config, window: usize, context: usize, split: bool) !u64 {
    if (context == 0 or context > c.context) return 0;
    const layout = try @import("state_layout.zig").Layout.ofModeWindow(c, context, split, if (split) window else 0);
    const state = if (split) try layout.rotatedDeviceBytes(c, window, window) else try layout.deviceBytes(window);
    return std.math.add(u64, state, try std.math.mul(usize, c.vocab, 2));
}

/// The budget an opened plan leaves for streams: all of it but weights, scratch and the other shared buffers.
pub fn streamRoom(plan: Plan, o: Options) u64 {
    const own = std.math.mul(u64, o.streams, plan.state + plan.last_logits) catch return 0;
    const shared = std.math.add(u64, plan.device -| own, if (o.shared_pool) o.embedding.pinned else 0) catch return 0;
    return o.budget -| shared;
}

/// Rows of one forward's temporaries, the rows of each attention call, rows given logits, and the streams it serves.
pub const ScratchShape = struct { rows: usize, call_rows: usize, logit_rows: usize, streams: usize, capacity: usize };

/// Scratch for one layer's temporaries over `s.rows` rows (finishLayer reuses them only after its residual write).
pub fn scratchBytes(c: *const cfg.Config, g: qsa.Geometry, backend: Backend, s: ScratchShape) !usize {
    if (backend == .cuda) {
        var bytes = try @import("cuda_scratch_budget.zig").bytes(c, g, s);
        // A borrowed MTP window retains its input preparation prefix below the layer mark.
        if (c.mtp_layers > 0) {
            var draft = s;
            draft.rows = @min(s.rows, serving_window);
            draft.call_rows = @min(s.call_rows, draft.rows);
            draft.logit_rows = 1;
            draft.streams = 1;
            bytes = @max(bytes, try conservativeScratchBytes(c, g, backend, draft));
        }
        return bytes;
    }
    return conservativeScratchBytes(c, g, backend, s);
}

pub fn conservativeScratchBytes(c: *const cfg.Config, g: qsa.Geometry, backend: Backend, s: ScratchShape) !usize {
    var columns = try std.math.mul(usize, c.wide(), 64);
    for ([_]usize{ c.intermediate, c.lowrank, c.ple_dim, c.valueWidth(), c.convWidth(), g.projectionWidth() }) |n| columns = try std.math.add(usize, columns, try std.math.mul(usize, n, 8));
    var scratch = try std.math.mul(usize, try std.math.mul(usize, s.rows, columns), 2);
    scratch = try std.math.add(usize, scratch, try std.math.mul(usize, try std.math.mul(usize, s.logit_rows, c.vocab), 2));
    if (c.experts > 0) {
        const slots = try std.math.mul(usize, s.rows, c.top_k);
        const expert_width = try std.math.add(usize, c.hidden, c.intermediate);
        // Each slot has an i32 ID, BF16 weight, BF16 SwiGLU intermediate and BF16 expert output.
        const slot_bytes = try std.math.add(usize, 6, try std.math.mul(usize, expert_width, 2));
        // Dense FFN storage covers the shared expert. Add router logits, shared gate and mixed output y.
        const route_columns = try std.math.add(usize, c.experts + 1, c.hidden);
        const route_bytes = try std.math.mul(usize, s.rows, try std.math.mul(usize, route_columns, 2));
        scratch = try std.math.add(usize, scratch, try std.math.mul(usize, slots, slot_bytes));
        scratch = try std.math.add(usize, scratch, try std.math.add(usize, route_bytes, 7 * 15));
    }
    if (c.ple_count > 0) {
        const tail = try std.math.mul(usize, c.ple_conv - 1, c.ngram);
        const count = try std.math.mul(usize, try std.math.mul(usize, @min(s.streams, s.rows), tail), c.wide());
        scratch = try std.math.add(usize, scratch, try std.math.mul(usize, count, 2));
    }
    // Reserve the largest live-context workspace; an early short prompt must not undercharge later decode.
    const call: qsa.Call = .{ .rows = s.call_rows, .start = s.capacity -| s.call_rows, .capacity = s.capacity, .eps = c.eps };
    if (backend != .cuda) {
        const z = try @import("metal_attention.zig").sizes(g, call);
        for ([_]usize{ 6, 7, 10, 13, 14, 15, 16, 17 }) |i| scratch = try std.math.add(usize, scratch, try std.math.add(usize, z.bytes[i], 15));
    } else {
        const z = try qsa.sizes(g, call);
        if (s.call_rows > serving_window and (g.heads > 65535 or g.heads + g.kv + g.index_heads + 1 > 65535 or
            z.chunks > 65535 or (z.sparse and z.score_stride > 65535 * 64))) return error.Qwen4AttentionShape;
        for ([_]usize{ 1, 7, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 }) |i| scratch = try std.math.add(usize, scratch, try std.math.add(usize, z.bytes[i], 15));
    }
    return scratch;
}

test "Qwen4 native admission: named geometry refusals and the complete device path precede allocation" {
    const t = std.testing;
    const a = t.allocator;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    try t.expectError(error.UnsupportedQwen4, check(&c, .cuda, &p));
    try t.expectEqualStrings("hidden_size", p.name());
    c.hidden = 256;
    c.key_dim = 128;
    c.value_dim = 128;
    c.head_dim = 256;
    c.index_dim = 128;
    c.rotary = 64;
    _ = try check(&c, .cuda, &p);
    _ = try check(&c, .metal, &p);
    const options: Options = .{ .capacity = 32, .streams = 3, .budget = std.math.maxInt(u64) };
    const plan = try Plan.make(&c, .metal, 12345, options, &p);
    try t.expectEqual(@as(usize, 48), plan.rows);
    try t.expect(plan.device > plan.weights + plan.scratch + plan.state);
    var short = options;
    short.budget = plan.device - 1;
    try t.expectError(error.Qwen4PathDoesNotFit, Plan.make(&c, .metal, 12345, short, &p));
    short.budget = plan.device;
    try t.expectEqual(plan, try Plan.make(&c, .metal, 12345, short, &p));
    for ([_]Backend{ .metal, .cuda }) |backend| {
        const dense = try Plan.make(&c, backend, 0, options, &p);
        c.experts = 256;
        c.top_k = 8;
        const routed = try Plan.make(&c, backend, 0, options, &p);
        const Mock = struct {
            pub const Buffer = void;
        };
        var mock: Mock = .{};
        if (backend == .metal) {
            const charged = routed.scratch - dense.scratch;
            var arena: @import("arena.zig").Arena(Mock) = .{ .backend = &mock, .buffer = {}, .capacity = charged };
            _ = try arena.take(routed.rows, c.experts, .bf16); // logits
            _ = try arena.take(routed.rows, 1, .bf16); // shared gate
            _ = try arena.take(routed.rows, c.hidden, .bf16); // mixed output y
            _ = try arena.take(routed.rows, c.top_k, .i32); // picks
            _ = try arena.take(routed.rows, c.top_k, .bf16); // weights
            _ = try arena.take(routed.rows, c.top_k * c.hidden, .bf16); // expert output
            _ = try arena.take(routed.rows, c.top_k * c.intermediate, .bf16); // expert activations
            try t.expect(charged - arena.used <= 7 * 15);
        }
        try t.expectEqual(dense.auxiliary, routed.auxiliary);
        c.top_k = 9;
        try t.expectError(error.Qwen4RouterGeometry, Plan.make(&c, backend, 0, options, &p));
        c.experts = 0;
        c.top_k = 0;
    }
    short.window = 17;
    try t.expectError(error.UnsupportedQwen4, Plan.make(&c, .metal, 0, short, &p));
    try t.expectEqualStrings("--window", p.name());
    c.lowrank = 1 << 20;
    const large = try Plan.make(&c, .metal, 0, options, &p);
    try t.expect(large.scratch > large.rows * c.lowrank * 8);
}

test "Qwen4 input residency: pinned budget and exact device/host breakdown are checked before allocation" {
    const t = std.testing;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    var o: Options = .{ .capacity = 32, .budget = std.math.maxInt(u64), .pinned_budget = 1023, .embedding = .{ .stored = 1024, .host_ram = 1024, .pinned = 1024 } };
    try t.expectError(error.Qwen4PathDoesNotFit, Plan.make(&c, .cuda, 100, o, &p));
    try t.expect(std.mem.indexOf(u8, p.fit_hint[0..p.fit_hint_len], "pinned 1024/1023B/") != null);
    try t.expect(std.mem.indexOf(u8, p.fit_hint[0..p.fit_hint_len], "host-RAM payload 1024B/") != null);
    o.pinned_budget = 1024;
    const plan = try Plan.make(&c, .cuda, 100, o, &p);
    try t.expectEqual(o.embedding, plan.embedding);
    o.budget = plan.device - 1;
    try t.expectError(error.Qwen4PathDoesNotFit, Plan.make(&c, .cuda, 100, o, &p));
    o.shared_pool = true;
    o.budget = plan.device + 1023;
    try t.expectError(error.Qwen4PathDoesNotFit, Plan.make(&c, .cuda, 100, o, &p));
    o.budget += 1;
    _ = try Plan.make(&c, .cuda, 100, o, &p);
    try t.expectEqual(@import("input_embedding.zig").Residency.auto, (Options{ .capacity = 32, .budget = 1 }).embedding_residency);
}

test {
    _ = @import("cuda_prefill_test.zig");
    _ = @import("cuda_prefill_hc_test.zig");
}

test "Qwen4 stream capacity: a budget of exactly the plan holds its own streams; past the model's context, none" {
    const t = std.testing;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    c.hidden = 256;
    c.key_dim = 128;
    c.value_dim = 128;
    c.head_dim = 256;
    c.index_dim = 128;
    c.rotary = 64;
    var options: Options = .{ .capacity = 32, .streams = 3, .budget = std.math.maxInt(u64) };
    const plan = try Plan.make(&c, .cuda, 12345, options, &p);
    const one = try streamBytes(&c, options.window, options.capacity);
    try t.expectEqual(@as(u64, plan.state + plan.last_logits), one);
    const split_layout = try @import("state_layout.zig").Layout.ofModeWindow(&c, options.capacity, true, options.window);
    const split_plan = try Plan.makeWithRotation(&c, .cuda, 12345, split_layout, options.window, 0, options, &p);
    try t.expectEqual(@as(u64, split_plan.state + split_plan.last_logits), try streamBytesMode(&c, options.window, options.capacity, true));
    options.budget = plan.device;
    try t.expectEqual(@as(u64, 3), streamRoom(plan, options) / one);
    options.budget = plan.device - 1;
    try t.expectEqual(@as(u64, 2), streamRoom(plan, options) / one);
    try t.expect(try streamBytes(&c, options.window, c.context) >= one);
    try t.expectEqual(@as(u64, 0), try streamBytes(&c, options.window, c.context + 1));
    try t.expectEqual(@as(u64, 0), try streamBytes(&c, options.window, 0));
    try t.expectEqual(@as(u64, 0), streamRoom(plan, .{ .capacity = 32, .streams = 3, .budget = 0 }));
}

test "Qwen4 Metal 4 kernels: 512-expert top-10 MoE requires Metal 4 EXL3 before load" {
    const t = std.testing;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    c.experts = 512;
    c.top_k = 10;
    c.intermediate = 640;
    c.quant.mode = .bf16;
    for ([_]Backend{ .metal, .cuda, .vulkan }) |backend| {
        try t.expectError(error.UnsupportedQwen4, check(&c, backend, &p));
        try t.expectEqualStrings(metal4_moe_refusal, p.name());
    }
    try t.expectError(error.UnsupportedQwen4, checkMetal4Exl3(&c, true, &p));
    try t.expectEqualStrings(metal4_moe_refusal, p.name());
    c.quant.mode = .exl3;
    try t.expectError(error.UnsupportedQwen4, check(&c, .cuda, &p));
    try t.expectEqualStrings(metal4_moe_refusal, p.name());
    _ = try check(&c, .metal, &p);
    try t.expectError(error.UnsupportedQwen4, checkMetal4Exl3(&c, false, &p));
    try t.expectEqualStrings(metal4_moe_refusal, p.name());
    try t.expect(std.mem.indexOf(u8, p.name(), "256/8") != null);
    try t.expect(std.mem.indexOf(u8, p.name(), "512") == null);
    try checkMetal4Exl3(&c, true, &p);
    c.experts = 128;
    c.top_k = 4;
    try t.expectError(error.UnsupportedQwen4, checkMetal4Exl3(&c, false, &p));
    try t.expectEqualStrings(metal4_moe_refusal, p.name());
    c.experts = 512;
    c.top_k = 8;
    try t.expectError(error.Qwen4RouterGeometry, check(&c, .metal, &p));
    c.experts = 256;
    c.intermediate = 512;
    try checkMetal4Exl3(&c, false, &p);
    c.quant.mode = .bf16;
    try checkMetal4Exl3(&c, false, &p);
    for ([_]Backend{ .metal, .cuda }) |backend| _ = try check(&c, backend, &p);
}

test "Qwen4 native admission: outstanding target state reservations are removed from the MTP budget" {
    const t = std.testing;
    const room_now: u64 = 1000;
    const prompt_cache: u64 = 500;
    const pending_state: u64 = 45;
    const mtp_need: u64 = 480;
    try t.expect(mtp_need <= room_now - prompt_cache);
    try t.expect(mtp_need > mtpBudget(room_now, prompt_cache, pending_state));
    try t.expectEqual(@as(u64, 455), mtpBudget(room_now, prompt_cache, pending_state));
    try t.expectEqual(@as(u64, 0), mtpBudget(room_now, prompt_cache, 600));
    try t.expectEqual(@as(u64, 0), mtpBudget(room_now, 1200, pending_state));
}
