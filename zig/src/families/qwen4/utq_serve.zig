//! Shared Qwen4 `utq.v1` serving contract: checkpoint detection, header marking, NF4 PLE lookup, and scratch layout.

const std = @import("std");
const core = @import("core");
const utq = core.utq;
const st = core.safetensors;
const quant = core.quant;
const cfg = @import("config.zig");
const utq_plan = @import("utq_plan.zig");

/// Checked scratch buffer byte layout for one Qwen4 UTQ serving session.
pub const ScratchLayout = struct {
    x_rot_bytes: usize,
    part_bytes: usize,
    gate_up_bytes: usize,
    inter_bytes: usize,
    slot_out_bytes: usize,
    total_bytes: usize,
};

/// Cached mmap handles for sharded `nf4_ple_gs64` n-gram embedding tables.
pub const CachedUtqPle = struct {
    code_shards: [][]const u8,
    scale_shards: [][]const u8,
    rows_per_shard: usize,
    cols: usize,
};

pub fn hasManifest(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const p = std.fs.path.join(a, &.{ dir, "utq_config.json" }) catch return false;
    defer a.free(p);
    std.Io.Dir.cwd().access(io, p, .{}) catch return false;
    return true;
}

/// Returns true iff `dir` is a Qwen4 / Qwen4 MoE checkpoint declaring UTQ (`quant_method == "utq"`).
pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8, model_type: []const u8) bool {
    const is_q4 = std.mem.eql(u8, model_type, "qwen4_moe") or
        std.mem.eql(u8, model_type, "qwen4_moe_text") or
        std.mem.eql(u8, model_type, "qwen4_exp") or
        std.mem.eql(u8, model_type, "qwen4") or
        std.mem.eql(u8, model_type, "qwen4_text");
    if (!is_q4) return false;
    const cfg_path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(cfg_path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(64 << 20)) catch return false;
    defer a.free(bytes);
    var p: cfg.Problem = .{};
    var c = cfg.parse(a, bytes, &p) catch return false;
    defer c.deinit();
    return c.quant.mode == .utq;
}

fn rejectErr(p: *cfg.Problem, prefix: []const u8, err: anyerror) error{UnsupportedQwen4} {
    var buf: [256]u8 = undefined;
    const msg = std.fmt.bufPrint(&buf, "{s}: {s}", .{ prefix, @errorName(err) }) catch prefix;
    return p.reject(msg);
}

/// Verifies `utq_config.json`, rejects competing markers, enforces complete packaging, and validates Qwen4 roles.
pub fn verifyOpen(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, p: *cfg.Problem) !void {
    if (c.experts == 0 or c.tie_embeddings) return p.reject("UTQ requires untied Qwen4 MoE weights");
    utq_plan.rejectCompetingMarkers(a, io, dir) catch return p.reject("UTQ refuses mixed quantization markers");
    var info = utq.manifest_info.inspectManifest(a, io, dir) catch |err| return rejectErr(p, "UTQ manifest refused", err);
    defer info.deinit();
    if (info.packaging_mode != .complete) return p.reject("UTQ requires packaging_mode=complete");
    if (info.unsupported_features.len > 0) return p.reject(info.unsupported_features[0]);
    for (info.required_features) |feat| {
        if (std.mem.eql(u8, feat, "embedding")) return p.reject("UTQ compressed embed_tokens is not supported yet");
    }
    var cp = utq.plan.buildCheckpointPlan(a, io, dir, .{ .strict_utq = false }) catch |err| return rejectErr(p, "UTQ checkpoint plan failed", err);
    defer cp.deinit();
    const shape: utq_plan.ModelShape = .{
        .layers = c.layers,
        .hidden = c.hidden,
        .intermediate = c.intermediate,
        .experts = c.experts,
        .top_k = c.top_k,
        .vocab = c.vocab,
        .ple_count = c.ple_count,
        .streams = c.streams,
        .context = c.context,
    };
    var adm = utq_plan.admitQwen4(a, io, dir, &cp, shape, 1, false) catch |err| return rejectErr(p, "UTQ Qwen4 admission failed", err);
    defer adm.deinit(a);
    if (adm.embed_source != .bf16_passthrough) return p.reject("UTQ serving currently requires BF16 passthrough embed_tokens");
}

pub fn isPacked(map: st.Header, name: []const u8) bool {
    var buf: [320]u8 = undefined;
    return map.contains(std.fmt.bufPrint(&buf, "{s}.trellis", .{name}) catch return false) or
        map.contains(std.fmt.bufPrint(&buf, "{s}.trellis_flat", .{name}) catch return false);
}

pub fn isInt8Gs64(map: st.Header, name: []const u8) bool {
    var buf: [320]u8 = undefined;
    const w = map.get(std.fmt.bufPrint(&buf, "{s}.weight", .{name}) catch return false) orelse return false;
    if (w.dtype != .i8) return false;
    const s = map.get(std.fmt.bufPrint(&buf, "{s}.weight_scale", .{name}) catch return false) orelse return false;
    return s.dtype == .f16;
}

pub fn isUtqNf4Ple(map: st.Header, prefix: []const u8, layer: usize) bool {
    var buf: [320]u8 = undefined;
    const w = map.get(std.fmt.bufPrint(&buf, "{s}layers.{d}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{ prefix, layer }) catch return false) orelse return false;
    if (w.dtype != .u8) return false;
    const s = map.get(std.fmt.bufPrint(&buf, "{s}layers.{d}.ple.ple_embedding.ngram_embedding.shard_0.weight_scale", .{ prefix, layer }) catch return false) orelse return false;
    return s.dtype == .f16;
}

fn sameShape(e: st.Entry, dtype: st.DType, dims: []const usize) bool {
    if (e.dtype != dtype or e.rank != dims.len) return false;
    for (dims, 0..) |d, i| if (e.shape[i] != d) return false;
    var bytes: usize = dtype.size();
    for (dims) |d| bytes = std.math.mul(usize, bytes, d) catch return false;
    return e.end >= e.begin and e.end - e.begin == bytes;
}

/// Validates a `utq.v1` trellis header (`trellis`, `scales`, optional `signs`) against expected `(e, n, k)`.
pub fn validatePackedHeader(map: st.Header, name: []const u8, e: usize, n: usize, k: usize, p: *cfg.Problem) !void {
    var buf: [320]u8 = undefined;
    if (n == 0 or k == 0 or n % 32 != 0 or k % 128 != 0) return p.reject(name);
    const uniform = map.get(try std.fmt.bufPrint(&buf, "{s}.trellis", .{name}));
    const flat = map.get(try std.fmt.bufPrint(&buf, "{s}.trellis_flat", .{name}));
    if (flat) |t| {
        const tiles = try std.math.mul(usize, n / 32, k / 8);
        const unit = try std.math.mul(usize, tiles, 4);
        if (e == 0 or uniform != null or !sameShape(t, .u32, &.{t.shape[0]}) or
            t.shape[0] % unit != 0 or t.shape[0] / unit < try std.math.mul(usize, e, 3) or
            t.shape[0] / unit > try std.math.mul(usize, e, 12))
            return p.reject(name);
    } else {
        const t = uniform orelse return p.reject(name);
        const d: usize = @intFromBool(e != 0);
        const nw = t.shape[d + 2];
        const dims = [_]usize{ e, n / 32, k / 8, nw };
        if (nw < 12 or nw > 48 or nw % 4 != 0 or !sameShape(t, .u32, dims[1 - d ..])) return p.reject(name);
    }
    for ([_][]const u8{ "expert_bpw_x2", "expert_codebook_id" }) |suffix| {
        const key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, suffix });
        if (map.get(key)) |table| {
            if (flat == null or !sameShape(table, .u8, &.{e})) return p.reject(key);
        } else if (flat != null) return p.reject(key);
    }
    if (map.get(try std.fmt.bufPrint(&buf, "{s}.signs", .{name}))) |signs| {
        if (!sameShape(signs, .u32, &.{k / 32}) and (e == 0 or !sameShape(signs, .u32, &.{ e, k / 32 })))
            return p.reject(name);
    }
    const skey = try std.fmt.bufPrint(&buf, "{s}.scales", .{name});
    const sc = map.get(skey) orelse return p.reject(skey);
    if (e == 0) {
        if (!sameShape(sc, .f32, &.{n})) return p.reject(skey);
    } else {
        if (!sameShape(sc, .f32, &.{ e, n })) return p.reject(skey);
    }
}

/// Validates an `int8_gs64` auxiliary projection header (`I8 [n, k]` + `F16 [n, k/64]`).
pub fn validateInt8Header(map: st.Header, name: []const u8, n: usize, k: usize, p: *cfg.Problem) !void {
    if (k % 64 != 0) return p.reject(name);
    var buf: [320]u8 = undefined;
    const wkey = try std.fmt.bufPrint(&buf, "{s}.weight", .{name});
    const w = map.get(wkey) orelse return p.reject(wkey);
    if (!sameShape(w, .i8, &.{ n, k })) return p.reject(wkey);
    const skey = try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{name});
    const s = map.get(skey) orelse return p.reject(skey);
    if (!sameShape(s, .f16, &.{ n, k / 64 })) return p.reject(skey);
}

/// Marks a packed UTQ trellis tensor (`trellis`, `scales`, optional `signs`) as admitted in `HeaderSink`.
pub fn markPacked(s: anytype, name: []const u8, e: usize, n: usize, k: usize) !void {
    try validatePackedHeader(s.map, name, e, n, k, s.p);
    var buf: [320]u8 = undefined;
    const flat = try std.fmt.bufPrint(&buf, "{s}.trellis_flat", .{name});
    if (s.map.contains(flat)) {
        try s.mark(flat);
        try s.mark(try std.fmt.bufPrint(&buf, "{s}.expert_bpw_x2", .{name}));
        try s.mark(try std.fmt.bufPrint(&buf, "{s}.expert_codebook_id", .{name}));
    } else try s.mark(try std.fmt.bufPrint(&buf, "{s}.trellis", .{name}));
    try s.mark(try std.fmt.bufPrint(&buf, "{s}.scales", .{name}));
    const signs = try std.fmt.bufPrint(&buf, "{s}.signs", .{name});
    if (s.map.contains(signs)) try s.mark(signs);
}

/// Marks an `int8_gs64` auxiliary matrix (`weight`, `weight_scale`) as admitted in `HeaderSink`.
pub fn markInt8(s: anytype, name: []const u8, n: usize, k: usize) !void {
    try validateInt8Header(s.map, name, n, k, s.p);
    var buf: [320]u8 = undefined;
    try s.mark(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}));
    try s.mark(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{name}));
}

/// Admits all routed MoE trellis tensors (`gate_proj`, `up_proj`, `down_proj`) across every Qwen4 layer.
pub fn markExperts(s: anytype, c: *const cfg.Config, prefix: []const u8) !void {
    var buf: [256]u8 = undefined;
    for (0..c.layers) |layer| {
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |part, i| {
            const name = try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{s}", .{ prefix, layer, part });
            try markPacked(s, name, c.experts, if (i == 2) c.hidden else c.intermediate, if (i == 2) c.intermediate else c.hidden);
        }
    }
}

/// The stored codes and scales of row `id`, both inside the mapped shards.
pub fn rowParts(cached: CachedUtqPle, id: usize) ![2][]const u8 {
    const shard = id / cached.rows_per_shard;
    if (shard >= cached.code_shards.len) return error.Qwen4LookupShape;
    const row = id % cached.rows_per_shard;
    const codes = cached.cols / 2;
    const scales = cached.cols / 64 * 2;
    return .{ cached.code_shards[shard][row * codes ..][0..codes], cached.scale_shards[shard][row * scales ..][0..scales] };
}

/// Decodes one row from mmap'd sharded `nf4_ple_gs64` tables directly into BF16 using `core.utq.auxiliary`.
pub fn lookupUtqNf4Row(cached: CachedUtqPle, id: usize, out: []u16) !void {
    if (cached.cols != out.len or (out.len & 63) != 0) return error.Qwen4MoeTableShardShape;
    const codes, const scales = try rowParts(cached, id);
    var f32_grp: [64]f32 = undefined;
    for (0..out.len / 64) |g| {
        try utq.auxiliary.decodeGroup(.nf4_ple_gs64, codes[g * 32 ..][0..32], scales[g * 2 ..][0..2], &f32_grp);
        for (0..64) |j| out[g * 64 + j] = quant.convert.bf16(f32_grp[j]);
    }
}

/// Rows below this decode on the caller: a decode step's few rows cost less than starting a thread.
const parallel_ids = 512;

/// Decodes `ids` into consecutive rows of `out`. Prefill splits them over threads so cold page reads overlap.
pub fn lookupUtqNf4Batch(cached: CachedUtqPle, ids: []const usize, out: []u16) !void {
    if (out.len != try std.math.mul(usize, ids.len, cached.cols)) return error.Qwen4LookupShape;
    const Part = struct {
        cached: CachedUtqPle,
        ids: []const usize,
        out: []u16,
        failed: ?anyerror = null,
        fn run(q: *@This()) void {
            for (q.ids, 0..) |id, i| lookupUtqNf4Row(q.cached, id, q.out[i * q.cached.cols ..][0..q.cached.cols]) catch |err| {
                q.failed = err;
                return;
            };
        }
    };
    var parts: [24]Part = undefined;
    var threads: [24]?std.Thread = @splat(null);
    const want: usize = if (ids.len < parallel_ids) 1 else @min(parts.len, std.Thread.getCpuCount() catch 8);
    const each = try std.math.divCeil(usize, @max(ids.len, 1), want);
    var used: usize = 0;
    var at: usize = 0;
    while (at < ids.len) : (used += 1) {
        const n = @min(each, ids.len - at);
        parts[used] = .{ .cached = cached, .ids = ids[at..][0..n], .out = out[at * cached.cols ..][0 .. n * cached.cols] };
        at += n;
    }
    for (1..@max(used, 1)) |i| threads[i] = std.Thread.spawn(.{}, Part.run, .{&parts[i]}) catch null;
    for (parts[0..used], threads[0..used]) |*q, t| if (t == null) q.run();
    for (threads[0..used]) |t| if (t) |live| live.join();
    for (parts[0..used]) |q| if (q.failed) |err| return err;
}

/// Checked-overflow scratch sizing for Qwen4 UTQ dense, MoE, and full-vocab head execution.
pub fn servingLayout(max_rows: usize, top_k: usize, hidden: usize, intermediate: usize, vocab: usize) !ScratchLayout {
    if (max_rows == 0 or top_k == 0 or hidden == 0 or intermediate == 0 or vocab == 0) {
        return error.InvalidUtqScratchShape;
    }
    const max_split_k: usize = 8;
    const k_pad = try std.math.mul(usize, try std.math.divCeil(usize, @max(hidden, intermediate), 128), 128);
    const n_max = @max(hidden, intermediate);
    const pairs = try std.math.mul(usize, max_rows, top_k);

    const split_pairs = try std.math.mul(usize, @min(max_rows, 16), top_k);

    const x_rot_bytes = try std.math.mul(usize, try std.math.mul(usize, pairs, k_pad), 2);
    const part_bytes = try std.math.mul(usize, try std.math.mul(usize, try std.math.mul(usize, split_pairs, max_split_k), n_max), @sizeOf(f32));
    const gate_pairs = @max(pairs, try std.math.mul(usize, try std.math.mul(usize, @min(max_rows, 16), 4), top_k));
    const gate_up_bytes = try std.math.mul(usize, try std.math.mul(usize, gate_pairs, intermediate), @sizeOf(f32));
    const inter_bytes = gate_up_bytes;
    const moe_slot = try std.math.mul(usize, try std.math.mul(usize, pairs, hidden), @sizeOf(f32));
    const head_slot = try std.math.mul(usize, @min(max_rows, 4), try std.math.mul(usize, vocab, @sizeOf(f32)));
    const slot_out_bytes = @max(moe_slot, head_slot);

    var total = try std.math.add(usize, x_rot_bytes, part_bytes);
    total = try std.math.add(usize, total, try std.math.mul(usize, gate_up_bytes, 2));
    total = try std.math.add(usize, total, inter_bytes);
    total = try std.math.add(usize, total, slot_out_bytes);
    return .{
        .x_rot_bytes = x_rot_bytes,
        .part_bytes = part_bytes,
        .gate_up_bytes = gate_up_bytes,
        .inter_bytes = inter_bytes,
        .slot_out_bytes = slot_out_bytes,
        .total_bytes = total,
    };
}

/// Returns checked scratch bytes for `max_rows` (0 when `max_rows == 0` for static weight inventories).
pub fn scratchBytes(c: *const cfg.Config, max_rows: usize) !usize {
    if (max_rows == 0) return 0;
    return (try servingLayout(max_rows, @max(c.top_k, 1), c.hidden, c.intermediate, c.vocab)).total_bytes;
}

/// Keep the host reader and device loader on the same verified expert and embedding layout.
pub fn openPlan(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config) !utq.plan.CheckpointPlan {
    var cp = try utq.plan.buildCheckpointPlan(a, io, dir, .{ .strict_utq = false });
    errdefer cp.deinit();
    var admission = try utq_plan.admitQwen4(a, io, dir, &cp, .{
        .hidden = c.hidden,
        .layers = c.layers,
        .vocab = c.vocab,
        .experts = c.experts,
        .top_k = c.top_k,
        .intermediate = c.intermediate,
    }, 1, false);
    defer admission.deinit(a);
    return cp;
}

/// Returns checked Metal UTQ scratch bytes matching `metal_utq_weights.load` (`scratch + normed + few`).
pub fn metalScratchBytes(c: *const cfg.Config, cp: *const utq.plan.CheckpointPlan, max_rows: usize) !usize {
    if (max_rows == 0) return 0;
    var k_max: usize = 0;
    for (cp.trellis.values()) |e| {
        if (e.kind == .embedding or e.experts > 1) continue;
        k_max = @max(k_max, try std.math.mul(usize, e.n_cb, utq.format.tile_cols));
    }
    const pad128 = struct {
        fn of(v: usize) !usize {
            return (try std.math.add(usize, v, 127)) & ~@as(usize, 127);
        }
    }.of;
    const next256 = struct {
        fn of(at: usize, bytes: usize) !usize {
            return (try std.math.add(usize, try std.math.add(usize, at, bytes), 255)) & ~@as(usize, 255);
        }
    }.of;
    const dense_rot = try std.math.mul(usize, try std.math.mul(usize, max_rows, k_max), 2);
    const pairs = try std.math.mul(usize, max_rows, @max(c.top_k, 1));
    var moe_at: usize = 0;
    moe_at = try next256(moe_at, try std.math.mul(usize, try std.math.mul(usize, max_rows, try pad128(c.hidden)), 2));
    moe_at = try next256(moe_at, try std.math.mul(usize, try std.math.mul(usize, pairs, try pad128(c.intermediate)), 2));
    moe_at = try next256(moe_at, try std.math.mul(usize, pairs, 4));
    moe_at = try next256(moe_at, try std.math.mul(usize, try std.math.add(usize, pairs / 16, c.experts), 16));
    const moe_total = try next256(moe_at, 24);
    const scratch = @max(dense_rot, moe_total);
    const normed = try std.math.mul(usize, try std.math.mul(usize, 8, try std.math.mul(usize, c.hidden, c.streams)), 2);
    const few = try std.math.mul(usize, try std.math.mul(usize, 16, @max(c.top_k, 1)), try std.math.mul(usize, try std.math.add(usize, c.intermediate, c.hidden), 2));
    return std.math.add(usize, try std.math.add(usize, scratch, normed), few);
}

/// Computes checked CUDA GPU-resident trellis weight + scratch bytes for `Engine.open` admission budgeting.
pub fn gpuBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, max_rows: usize, p: *cfg.Problem) !usize {
    try verifyOpen(a, io, dir, c, p);
    var cp = openPlan(a, io, dir, c) catch |err| return rejectErr(p, "UTQ checkpoint plan failed", err);
    defer cp.deinit();
    const scratch = try scratchBytes(c, max_rows);
    return std.math.add(usize, try cp.deviceTrellisBytes(), scratch);
}

/// Computes checked Metal GPU-resident trellis weight + descriptor + scratch bytes for `Engine.open`.
pub fn metalGpuBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, max_rows: usize, p: *cfg.Problem) !usize {
    try verifyOpen(a, io, dir, c, p);
    var cp = openPlan(a, io, dir, c) catch |err| return rejectErr(p, "UTQ checkpoint plan failed", err);
    defer cp.deinit();
    const scratch = try metalScratchBytes(c, &cp, max_rows);
    return std.math.add(usize, try cp.metalTrellisBytes(c.layers, c.experts), scratch);
}

/// Rejects unsupported backends and mixed FITQ markers before returning backend-specific UTQ GPU bytes.
pub fn openBytes(comptime G: type, a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, max_rows: usize, fitq_marked: bool, p: *cfg.Problem) !usize {
    if (comptime (G.kind != .cuda and G.kind != .metal) or !@hasDecl(G, "UtqWeights") or G.UtqWeights == void) return p.reject("UTQ backend unavailable");
    if (fitq_marked) return p.reject("UTQ mixed FITQ checkpoint");
    if (comptime G.kind == .metal) return metalGpuBytes(a, io, dir, c, max_rows, p);
    return gpuBytes(a, io, dir, c, max_rows, p);
}

/// Dispatches CUDA or Metal UTQ weight loading on `Gpu`.
pub fn loadGpu(g: anytype, ckpt: anytype, model: anytype, a: std.mem.Allocator, io: std.Io, dir: []const u8, b: anytype, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !void {
    const G = @TypeOf(g.*);
    if (comptime (G.kind != .cuda and G.kind != .metal) or !@hasDecl(G, "UtqWeights") or G.UtqWeights == void) return p.reject("UTQ backend unavailable");
    g.utq = if (comptime G.kind == .cuda)
        try G.UtqWeights.load(a, io, dir, b.driver, c, rows, p)
    else
        try G.UtqWeights.load(a, io, dir, b.device, c, rows, p);
    if (comptime G.kind == .metal) {
        if (g.attention) |*k| if (k.stage_pipe == null and try @import("metal_attention_stage.zig").chosenUtq()) try k.loadStage(a, k.geometry);
    }
    if (@hasDecl(G.UtqWeights, "bindRouting")) try g.utq.?.bindRouting(g);
    @import("load_cache.zig").release(ckpt, model);
}

test "utq_serve: openBytes refuses unsupported backends and missing UtqWeights fail-closed" {
    const VulkanStub = struct {
        pub const kind = @import("native_admission.zig").Backend.vulkan;
    };
    const MetalStub = struct {
        pub const kind = @import("native_admission.zig").Backend.metal;
        pub const UtqWeights = void;
    };
    const CudaStub = struct {
        pub const kind = @import("native_admission.zig").Backend.cuda;
        pub const UtqWeights = void;
    };
    var p: cfg.Problem = .{};
    var c = try cfg.parse(std.testing.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    try std.testing.expectError(error.UnsupportedQwen4, openBytes(VulkanStub, std.testing.allocator, std.testing.io, ".", &c, 1, false, &p));
    try std.testing.expectEqualStrings("UTQ backend unavailable", p.name());
    try std.testing.expectError(error.UnsupportedQwen4, openBytes(MetalStub, std.testing.allocator, std.testing.io, ".", &c, 1, false, &p));
    try std.testing.expectEqualStrings("UTQ backend unavailable", p.name());
    try std.testing.expectError(error.UnsupportedQwen4, openBytes(CudaStub, std.testing.allocator, std.testing.io, ".", &c, 1, false, &p));
    try std.testing.expectEqualStrings("UTQ backend unavailable", p.name());
}

test "utq_serve: verifyOpen refuses non-BF16 embed_tokens storage fail-closed" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Minimal shard with int8_gs64 embed_tokens (must be refused by verifyOpen).
    const hdr = "{\"embed_tokens.weight\":{\"dtype\":\"I8\",\"shape\":[32,128],\"data_offsets\":[0,4096]}," ++
        "\"embed_tokens.weight_scale\":{\"dtype\":\"F16\",\"shape\":[32,2],\"data_offsets\":[4096,4224]}," ++
        "\"lm_head.weight\":{\"dtype\":\"BF16\",\"shape\":[32,128],\"data_offsets\":[4224,12416]}}";
    var buf = try gpa.alloc(u8, 8 + hdr.len + 12416);
    defer gpa.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..][0..hdr.len], hdr);
    @memset(buf[8 + hdr.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = buf });
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(buf, &digest, .{});
    const sha = std.fmt.bytesToHex(digest, .lower);
    const manifest = try std.fmt.allocPrint(gpa, "{{\"format\":\"utq.v1\",\"packaging_mode\":\"complete\",\"required_features\":[\"int8_gs64\"]," ++
        "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true," ++
        "\"signs_dtype\":\"packed_1bit_u32\",\"scales_dtype\":\"fp32\",\"lut_dtype\":\"int8\",\"lut_unit_scale\":0.0078125," ++
        "\"model_fingerprint\":\"fp\",\"shards\":[{{\"file\":\"model.safetensors\",\"sha256\":\"{s}\",\"bytes\":{d}}}]}}", .{ sha, buf.len });
    defer gpa.free(manifest);
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = manifest });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    var c: cfg.Config = undefined;
    c.layers = 1;
    c.hidden = 128;
    c.intermediate = 128;
    c.experts = 2;
    c.top_k = 1;
    c.vocab = 32;
    c.ple_count = 0;
    c.streams = 1;
    c.context = 256;
    c.tie_embeddings = false;
    var p: cfg.Problem = .{};
    try std.testing.expectError(error.UnsupportedQwen4, verifyOpen(gpa, io, dir, &c, &p));
}

test "utq_serve: validatePackedHeader enforces k/8 tiles and native_admission refuses without backend" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ok_hdr = "{\"w.trellis\":{\"dtype\":\"U32\",\"shape\":[2,16,16],\"data_offsets\":[0,2048]}," ++
        "\"w.scales\":{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[2048,2304]}}";
    const ok_map = try st.parseHeader(a, ok_hdr, 2304);
    var p: cfg.Problem = .{};
    try validatePackedHeader(ok_map, "w", 0, 64, 128, &p);
    // Wrong k/8 dimension (15 instead of 16) must be refused.
    const bad_hdr = "{\"w.trellis\":{\"dtype\":\"U32\",\"shape\":[2,15,16],\"data_offsets\":[0,1920]}," ++
        "\"w.scales\":{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[1920,2176]}}";
    const bad_map = try st.parseHeader(a, bad_hdr, 2176);
    try std.testing.expectError(error.UnsupportedQwen4, validatePackedHeader(bad_map, "w", 0, 64, 128, &p));

    // Admission refuses UTQ up front on every backend until a serving backend lands.
    const adm = @import("native_admission.zig");
    var c = try cfg.parse(std.testing.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    _ = try adm.check(&c, .metal, &p);
    _ = try adm.check(&c, .cuda, &p);
    c.quant.mode = .utq;
    if (!adm.metal_utq_enabled) {
        try std.testing.expectError(error.UnsupportedQwen4, adm.check(&c, .metal, &p));
        try std.testing.expectEqualStrings("UTQ backend", p.name());
    } else {
        _ = try adm.check(&c, .metal, &p);
    }
    try std.testing.expectError(error.UnsupportedQwen4, adm.check(&c, .vulkan, &p));
    try std.testing.expectEqualStrings("UTQ backend", p.name());
    if (!adm.cuda_utq_enabled) {
        try std.testing.expectError(error.UnsupportedQwen4, adm.check(&c, .cuda, &p));
        try std.testing.expectEqualStrings("UTQ backend", p.name());
    } else {
        _ = try adm.check(&c, .cuda, &p);
    }
}
