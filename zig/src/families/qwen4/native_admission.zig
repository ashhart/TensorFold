//! Native geometry and a conservative whole-path budget are proved before a device allocation or kernel load.
const std = @import("std");
const cfg = @import("config.zig");
const moe_geometry = @import("moe_geometry.zig");
const qsa = @import("cuda_attention.zig");
const utq_manifest = @import("utq_manifest_serve.zig");
const paged_admission = @import("native_paged_admission.zig");
pub const Backend = utq_manifest.Backend;
/// True once the CUDA UTQ serving backend is wired; prevents admitting UTQ without an active backend.
pub const cuda_utq_enabled = utq_manifest.cuda_utq_enabled;
/// True once the Metal UTQ serving backend is wired; prevents admitting UTQ without an active backend.
pub const metal_utq_enabled = utq_manifest.metal_utq_enabled;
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
pub fn check(c: *const cfg.Config, backend: Backend, p: *cfg.Problem) !qsa.Geometry {
    return utq_manifest.checkNativeGeometry(c, backend, p);
}
/// The lane host steps 16 rows a stream; the engine and the draft charge size rings from it.
pub const serving_window: usize = 16;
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
    /// TF_QWEN4_KV_PAGES' numeric page size; zero preserves the resident layout.
    page_tokens: usize = 0,
    prefix_cache_bytes: u64 = 0,
    prefix_snaps: ?usize = null,
    /// Automatic cache room yields to the requested aggregate active-stream page target.
    prefix_cache_auto: bool = false,
};

pub const paged_execution_refusal = paged_admission.paged_execution_refusal;
pub const pagedExecutionRefusal = paged_admission.pagedExecutionRefusal;
pub const requestPagesAfterPrefix = paged_admission.requestPagesAfterPrefix;
pub const requestPagesForFit = paged_admission.requestPagesForFit;
pub const requestExceedsCapacity = paged_admission.requestExceedsCapacity;
pub const effectiveSingleRequestTokens = paged_admission.effectiveSingleRequestTokens;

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
    paged: bool = false,
    page_tokens: u32 = 0,
    page_count: usize = 0,
    /// Aggregate active-stream page target; cache pages are counted separately.
    aggregate_pages: usize = 0,
    page_bytes: usize = 0,
    page_budget: u64 = 0,
    /// Per-lane logits and page-table slice, resident from load; recurrent state is in `Lease.state` pages.
    page_fixed_bytes: u64 = 0,
    state_run_pages: usize = 0,
    state_useful_bytes_per_lane: u64 = 0,
    prefix_pages: usize = 0,
    prefix_snaps: usize = 0,
    prefix_snapshot_bytes: u64 = 0,
    /// Load-time metadata lower bound; excludes allocators, lease IDs, radix data and upload staging.
    host_metadata_lower_bound_bytes: u64 = 0,

    pub fn make(c: *const cfg.Config, backend: Backend, weights: u64, o: Options, p: *cfg.Problem) !Plan {
        return makeInternal(c, backend, weights, null, 0, o, p);
    }
    pub fn makePaged(_: std.mem.Allocator, c: *const cfg.Config, backend: Backend, weights: u64, o: Options, p: *cfg.Problem) !Plan {
        return makeInternal(c, backend, weights, null, 0, o, p);
    }
    pub fn makeWithLayout(c: *const cfg.Config, backend: Backend, weights: u64, layout: @import("state_layout.zig").Layout, extra_scratch: usize, o: Options, p: *cfg.Problem) !Plan {
        return makeInternal(c, backend, weights, layout, extra_scratch, o, p);
    }
    fn makeInternal(c: *const cfg.Config, backend: Backend, weights: u64, layout_opt: ?@import("state_layout.zig").Layout, extra_scratch: usize, o: Options, p: *cfg.Problem) !Plan {
        const g = try check(c, backend, p);
        const paged = o.page_tokens != 0;
        if (paged and o.decision_only) return p.reject("TF_QWEN4_KV_PAGES cannot be combined with decision readouts");
        if (paged and backend != .cuda) return p.reject("paged KV backend");
        if (paged) if (pagedExecutionRefusal(true, o.loops != null, o.hc_cascade != null)) |why| return p.reject(why);
        if (paged and g.index_heads != 4) return p.reject("TF_QWEN4_KV_PAGES requires indexer_n_heads=4; runtime-head paged QSA awaits qualification");
        if (paged and (c.head_dim != 256 or c.index_dim != 128)) return p.reject("TF_QWEN4_KV_PAGES requires head_dim=256 and indexer_dim=128");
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
        const state: usize = if (paged) 0 else try layout.deviceBytes(o.window);
        const logits = try std.math.mul(usize, c.vocab, 2);
        const slots = try std.math.mul(u64, o.streams, try std.math.add(usize, state, logits));
        const indexed = for (c.kinds[0..c.layers]) |kind| {
            if (kind == .indexed_attention) break true;
        } else false;
        const auxiliary: usize = if (indexed) try std.math.mul(usize, 3 + c.rotary / 2, 4) else 0;
        const ane: u64 = if (backend == .metal and o.ane_columns != 0) try @import("ane_share.zig").totalBytes(c, o.ane_columns, @import("ane_policy.zig").build_runtime_overhead) else 0;
        var page_tokens: u32 = 0;
        var page_count: usize = 0;
        var aggregate_pages: usize = 0;
        var page_bytes: usize = 0;
        var page_budget: u64 = 0;
        var page_fixed_bytes: u64 = 0;
        var prefix_pages: usize = 0;
        var prefix_snaps: usize = 0;
        var prefix_snapshot_bytes: u64 = 0;
        var state_run_pages: usize = 0;
        var state_useful_bytes_per_lane: u64 = 0;
        var host_metadata_lower_bound_bytes: u64 = 0;
        if (paged) {
            const pg = try @import("kv_pages.zig").Page.of(c, o.page_tokens, 0, p);
            page_tokens = pg.page_tokens;
            page_bytes = pg.pageBytes();
            const frames = try std.math.mul(usize, o.window + 2, layout.state_bytes);
            state_useful_bytes_per_lane = std.math.cast(u64, frames) orelse return error.Qwen4PagedCapacity;
            const pool_layout = pg.poolLayout(0, 0, @intCast(frames));
            state_run_pages = pool_layout.runPages();
            const capacity_u64 = std.math.cast(u64, o.capacity) orelse return error.Qwen4PagedCapacity;
            const token_pages_per_lane = pool_layout.pages(capacity_u64);
            const per_lane = try std.math.add(usize, token_pages_per_lane, pool_layout.runPages());
            const stream_pages = try std.math.mul(usize, per_lane, o.streams);
            prefix_snapshot_bytes = try std.math.add(u64, @intCast(layout.state_bytes), @intCast(logits));
            var requested_prefix_pages: usize = 0;
            var requested_prefix_snaps: usize = 0;
            var pages_per_snapshot: u64 = 0;
            if (o.prefix_cache_bytes > 0 and prefix_snapshot_bytes > 0 and o.capacity > page_tokens) {
                const cache_pages = o.prefix_cache_bytes / pg.page_bytes;
                pages_per_snapshot = try std.math.divCeil(u64, prefix_snapshot_bytes, pg.page_bytes);
                const pages_per_checkpoint = try std.math.add(u64, pages_per_snapshot, 1);
                const max_snaps = cache_pages / pages_per_checkpoint;
                const requested: u64 = if (o.prefix_snaps) |n|
                    std.math.cast(u64, n) orelse return error.Qwen4PagedCapacity
                else
                    @min(@as(u64, 64), max_snaps);
                requested_prefix_snaps = std.math.cast(usize, @min(requested, max_snaps)) orelse return error.Qwen4PagedCapacity;
                if (requested_prefix_snaps > 0) requested_prefix_pages = std.math.cast(usize, cache_pages) orelse return error.Qwen4PagedCapacity;
            }
            const table_words_all = try std.math.mul(usize, token_pages_per_lane, o.streams);
            const table = try std.math.mul(u64, std.math.cast(u64, table_words_all) orelse return error.Qwen4PagedCapacity, @sizeOf(u32));
            const table_per_lane = try std.math.mul(u64, std.math.cast(u64, token_pages_per_lane) orelse return error.Qwen4PagedCapacity, @sizeOf(u32));
            page_fixed_bytes = try std.math.add(u64, @intCast(logits), table_per_lane);
            const fixed = try std.math.add(u64, weights, try std.math.add(u64, @intCast(scratch), try std.math.add(u64, @intCast(auxiliary), try std.math.add(u64, slots, table))));
            if (fixed > o.budget) return error.Qwen4PathDoesNotFit;
            const available_pages = std.math.cast(usize, (o.budget - fixed) / pg.page_bytes) orelse return error.Qwen4PagedCapacity;
            const minimum_pages = try std.math.mul(usize, try std.math.add(usize, pool_layout.runPages(), 1), o.streams);
            if (available_pages < minimum_pages) return error.Qwen4PathDoesNotFit;
            if (o.prefix_cache_auto) {
                aggregate_pages = @min(stream_pages, available_pages);
                prefix_pages = @min(requested_prefix_pages, available_pages - aggregate_pages);
            } else {
                prefix_pages = requested_prefix_pages;
                if (prefix_pages > available_pages - minimum_pages) return error.Qwen4PathDoesNotFit;
                aggregate_pages = @min(stream_pages, available_pages - prefix_pages);
            }
            if (aggregate_pages < minimum_pages) return error.Qwen4PathDoesNotFit;
            if (pages_per_snapshot > 0 and prefix_pages > 0) {
                const pages_per_checkpoint = try std.math.add(u64, pages_per_snapshot, 1);
                prefix_snaps = @min(requested_prefix_snaps, std.math.cast(usize, @as(u64, @intCast(prefix_pages)) / pages_per_checkpoint) orelse return error.Qwen4PagedCapacity);
                if (prefix_snaps == 0) prefix_pages = 0;
            }
            page_count = try std.math.add(usize, aggregate_pages, prefix_pages);
            if (page_count > std.math.maxInt(u32)) return error.Qwen4PagedCapacity;
            const arena = try std.math.mul(u64, std.math.cast(u64, page_count) orelse return error.Qwen4PagedCapacity, pg.page_bytes);
            page_budget = try std.math.add(u64, arena, table);

            const token_words = try std.math.mul(usize, o.capacity, o.streams);
            const token_bytes = try std.math.mul(usize, token_words, @sizeOf(u32));
            const pool_words = try std.math.mul(usize, page_count, 3); // refs, leased counts, and free page ids
            const pool_bytes = try std.math.mul(usize, pool_words, @sizeOf(u32));
            // Each lane owns one request KV lease and one standing-state lease.
            const lease_bytes = try std.math.mul(usize, try std.math.mul(usize, o.streams, 2), @sizeOf(@import("core").kv_pool.Lease));
            const table_context_bytes = try std.math.mul(usize, o.streams, @sizeOf(*anyopaque) + @sizeOf(usize));
            const run_bytes = try std.math.mul(usize, o.streams, @sizeOf(?@import("kv_runs.zig").Run));
            const embedded_headers = try std.math.add(usize, @sizeOf(@import("core").kv_pool.Pool), @sizeOf(@import("kv_runs.zig").Runs));
            const host_bytes = try std.math.add(usize, try std.math.add(usize, token_bytes, pool_bytes), try std.math.add(usize, try std.math.add(usize, try std.math.add(usize, lease_bytes, table_context_bytes), run_bytes), embedded_headers));
            host_metadata_lower_bound_bytes = std.math.cast(u64, host_bytes) orelse return error.Qwen4PagedCapacity;
        }
        const total = try std.math.add(u64, page_budget, try std.math.add(u64, auxiliary, try std.math.add(u64, ane, try std.math.add(u64, weights, try std.math.add(u64, scratch, slots)))));
        const admitted = try std.math.add(u64, total, if (o.shared_pool) o.embedding.pinned else 0);
        if (admitted > o.budget or o.embedding.pinned > o.pinned_budget) {
            @import("input_embedding.zig").refusal(p, o.embedding, admitted, o.budget, o.pinned_budget);
            return error.Qwen4PathDoesNotFit;
        }
        return .{
            .ane = ane,
            .rows = rows,
            .scratch = scratch,
            .state = state,
            .last_logits = logits,
            .auxiliary = auxiliary,
            .weights = weights,
            .device = total,
            .embedding = o.embedding,
            .paged = paged,
            .page_tokens = page_tokens,
            .page_count = page_count,
            .aggregate_pages = aggregate_pages,
            .page_bytes = page_bytes,
            .page_budget = page_budget,
            .page_fixed_bytes = page_fixed_bytes,
            .state_run_pages = state_run_pages,
            .state_useful_bytes_per_lane = state_useful_bytes_per_lane,
            .prefix_pages = prefix_pages,
            .prefix_snaps = prefix_snaps,
            .prefix_snapshot_bytes = prefix_snapshot_bytes,
            .host_metadata_lower_bound_bytes = host_metadata_lower_bound_bytes,
        };
    }
};

/// Device bytes one stream's state and last logits take at `context` tokens; 0 past the model's own context.
pub fn streamBytes(c: *const cfg.Config, window: usize, context: usize) !u64 {
    if (context == 0 or context > c.context) return 0;
    const state = try (try @import("state_layout.zig").Layout.of(c, context)).deviceBytes(window);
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

test "Qwen4 paged admission uses the configured page size, run-backed frames and an elastic prefix target" {
    const t = std.testing;
    const a = t.allocator;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/paged-dense.json"), &p);
    defer c.deinit();

    var o: Options = .{ .capacity = 512, .streams = 2, .budget = std.math.maxInt(u64), .page_tokens = 256 };
    try t.expectError(error.UnsupportedQwen4, Plan.make(&c, .metal, 0, o, &p));
    try t.expectEqualStrings("paged KV backend", p.name());

    o.decision_only = true;
    try t.expectError(error.UnsupportedQwen4, Plan.makePaged(a, &c, .cuda, 12345, o, &p));
    try t.expectEqualStrings("TF_QWEN4_KV_PAGES cannot be combined with decision readouts", p.name());
    o.decision_only = false;
    const base = try Plan.makePaged(a, &c, .cuda, 12345, o, &p);
    try t.expect(base.paged and base.page_tokens > 0 and base.page_bytes > 0);
    const qsa_layout = try @import("kv_pages.zig").Page.layout(&c, base.page_tokens);
    try t.expectEqual(@as(u32, 256), base.page_tokens);
    try t.expectEqual(qsa_layout.page_bytes, @as(u64, @intCast(base.page_bytes)));
    const page_size: u64 = @intCast(base.page_bytes);
    const state_layout = try @import("state_layout.zig").Layout.of(&c, o.capacity);
    const frame_bytes = (o.window + 2) * state_layout.state_bytes;
    const pool_layout = qsa_layout.poolLayout(0, 0, frame_bytes);
    const token_pages = try std.math.mul(usize, pool_layout.pages(o.capacity), o.streams);
    const state_pool_pages = try std.math.mul(usize, pool_layout.runPages(), o.streams);
    try t.expectEqual(token_pages + state_pool_pages, base.aggregate_pages);
    try t.expectEqual(pool_layout.runPages(), base.state_run_pages);
    try t.expectEqual(@as(u64, @intCast(frame_bytes)), base.state_useful_bytes_per_lane);
    const state_capacity_bytes = @as(u64, @intCast(base.state_run_pages)) * page_size;
    try t.expect(base.state_useful_bytes_per_lane <= state_capacity_bytes);
    const snapshot_pages = try std.math.divCeil(u64, base.prefix_snapshot_bytes, page_size);
    const pages_per_checkpoint = try std.math.add(u64, snapshot_pages, 1);
    const cache_pages = try std.math.mul(u64, pages_per_checkpoint, 3);
    o.prefix_cache_bytes = try std.math.mul(u64, cache_pages, page_size);
    o.prefix_snaps = 3;
    const plan = try Plan.makePaged(a, &c, .cuda, 12345, o, &p);
    try t.expectEqual(base.page_tokens, plan.page_tokens);
    try t.expectEqual(@as(usize, @intCast(cache_pages)), plan.prefix_pages);
    try t.expectEqual(@as(usize, 3), plan.prefix_snaps);
    try t.expectEqual(base.aggregate_pages, plan.aggregate_pages);
    try t.expectEqual(plan.aggregate_pages + plan.prefix_pages, plan.page_count);
    const expected_host_metadata =
        o.capacity * o.streams * @sizeOf(u32) +
        plan.page_count * 3 * @sizeOf(u32) +
        o.streams * 2 * @sizeOf(@import("core").kv_pool.Lease) +
        o.streams * (@sizeOf(*anyopaque) + @sizeOf(usize)) +
        o.streams * @sizeOf(?@import("kv_runs.zig").Run) +
        @sizeOf(@import("core").kv_pool.Pool) + @sizeOf(@import("kv_runs.zig").Runs);
    try t.expectEqual(@as(u64, @intCast(expected_host_metadata)), plan.host_metadata_lower_bound_bytes);
    const table_bytes = try std.math.mul(u64, @intCast(token_pages), @sizeOf(u32));
    try t.expectEqual(
        @as(u64, @intCast(plan.page_count)) * plan.page_bytes + table_bytes,
        plan.page_budget,
    );
    try t.expect(plan.device >= plan.page_budget);

    o.prefix_cache_auto = true;
    o.budget = plan.device;
    const automatic = try Plan.makePaged(a, &c, .cuda, 12345, o, &p);
    try t.expectEqual(plan.aggregate_pages, automatic.aggregate_pages);
    try t.expectEqual(plan.prefix_pages, automatic.prefix_pages);
    try t.expectEqual(plan.prefix_snaps, automatic.prefix_snaps);

    o.prefix_cache_bytes = 0;
    o.prefix_snaps = null;
    o.prefix_cache_auto = false;
    const uncached = try Plan.makePaged(a, &c, .cuda, 12345, o, &p);
    try t.expectEqual(@as(usize, 0), uncached.prefix_pages);
    try t.expectEqual(@as(usize, 0), uncached.prefix_snaps);
    try t.expectEqual(uncached.aggregate_pages, uncached.page_count);

    o.page_tokens = 128;
    const smaller = try Plan.makePaged(a, &c, .cuda, 12345, o, &p);
    try t.expectEqual(@as(u32, 128), smaller.page_tokens);

    var one_head = try cfg.parse(a, @embedFile("fixtures/native-dense.json"), &p);
    defer one_head.deinit();
    o.capacity = 32;
    try t.expectError(error.UnsupportedQwen4, Plan.makePaged(a, &one_head, .cuda, 12345, o, &p));
    try t.expectEqualStrings("TF_QWEN4_KV_PAGES requires indexer_n_heads=4; runtime-head paged QSA awaits qualification", p.name());

    o.page_tokens = 256;
    o.loops = 2;
    try t.expectError(error.UnsupportedQwen4, Plan.makePaged(a, &c, .cuda, 12345, o, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "loop4hc or HC cascade") != null);
    o.loops = null;
    o.hc_cascade = "enabled";
    try t.expectError(error.UnsupportedQwen4, Plan.makePaged(a, &c, .cuda, 12345, o, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "loop4hc or HC cascade") != null);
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
