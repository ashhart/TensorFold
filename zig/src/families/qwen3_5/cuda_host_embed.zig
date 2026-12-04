//! EXL3/ModelOpt BF16 and opt-in MLX affine embeddings on host; TFQ3 keeps its existing automatic mapping path.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const api = @import("engine_api");
const batched = @import("cuda_mtp_batch.zig");
const mtp_memory = @import("cuda_mtp_memory.zig");
const EmbedLayout = @import("cuda_embed_layout.zig").EmbedLayout;

pub const Residency = api.EmbeddingResidency;

/// Inputs for the load estimate: available device room, one context, selected drafter and residency policy.
pub const Fit = struct {
    room: ?u64,
    context: usize,
    drafter: ?[]const u8,
    mtp_drafts: ?u32 = null,
    residency: Residency = .auto,
    explicit: bool = false,
    prompt_int8: bool = false,
    vision_owner: bool = false,
    rank: u32 = 0,
};

/// The explicit affine host path's exact persistent device, host, and loading-stage bytes.
pub const WeightPlacement = struct {
    device_resident: u64,
    host_resident: u64,
    host_startup_peak: ?u64 = null,
    host_serving: u64 = 0,
    host_future_commitment: u64 = 0,
    device_staging: u64,
    device_startup_peak: ?u64 = null,
};

pub fn fromRoom(room: anytype, context: usize, drafts: bool, drafter_dir: ?[]const u8, mtp_drafts: ?u32, residency: Residency, explicit: bool, prompt_int8: bool, vision_owner: bool, rank: u32) Fit {
    const available = if (room) |r| r.read(r.ctx) else null;
    return .{ .room = available, .context = context, .drafter = if (drafts) drafter_dir else null, .mtp_drafts = if (drafts) mtp_drafts else null, .residency = residency, .explicit = explicit, .prompt_int8 = prompt_int8, .vision_owner = vision_owner, .rank = rank };
}

/// Generic CUDA driver/kernel allowance. Deterministic model and workspace allocations are accounted separately.
pub const generic_overhead: u64 = 96 << 20;

/// Decide host residency. Auto uses a one-stream estimate; host also covers multi-stream configurations.
pub fn shouldMap(unified: bool, residency: Residency, room: ?u64, required: u64) bool {
    if (unified) return false;
    return switch (residency) {
        .device => false,
        .host => true,
        .auto => if (room) |available| required > available else false,
    };
}

pub fn supported(g: @import("cuda_geometry.zig").Geometry) bool {
    return g.embeds and (g.exl3 or
        (g.kinds.modelopt and @import("cuda_modelopt.zig").hasNvfp4(g)) or affineSupported(g));
}

fn affineSupported(g: @import("cuda_geometry.zig").Geometry) bool {
    return g.embeds and g.whole == 0 and !g.exl3 and !g.tfq3 and !g.tfq5 and !g.bf16 and !g.kinds.modelopt and !g.kinds.ct and
        (g.bits.embed == 4 or g.bits.embed == 8);
}

pub fn affineHostSelected(g: @import("cuda_geometry.zig").Geometry, residency: Residency, unified: bool) !bool {
    if (!affineSupported(g) or residency != .host) return false;
    if (unified) return error.EmbeddingHostOffloadUnavailableOnUnifiedMemory;
    return true;
}

pub fn affinePlacement(g: @import("cuda_geometry.zig").Geometry, residency: Residency, unified: bool) !?WeightPlacement {
    if (!(try affineHostSelected(g, residency, unified))) return null;
    const weights = @import("cuda_weights.zig");
    return .{
        .device_resident = @intCast(weights.totalWithoutEmbedding(g)),
        .host_resident = @intCast(weights.embedBytes(g)),
        .host_startup_peak = @intCast(weights.embedBytes(g)),
        .host_serving = @intCast(weights.embedBytes(g)),
        .device_staging = @intCast(weights.stageBytes(g)),
        .device_startup_peak = @intCast(weights.totalWithoutEmbedding(g) + weights.stageBytes(g)),
    };
}

pub const AffinePointers = struct { words: u64, scales: u64, biases: u64 };

pub fn affinePointers(base: u64, layout: EmbedLayout) AffinePointers {
    return .{
        .words = base,
        .scales = base + @as(u64, @intCast(layout.scale_at)),
        .biases = base + @as(u64, @intCast(layout.bias_at)),
    };
}

pub fn copyAffine(destination: []u8, words: []const u8, scales: []const u8, biases: []const u8, layout: EmbedLayout) !void {
    if (destination.len != layout.bytes or words.len != layout.word_bytes or
        scales.len != layout.param_bytes or biases.len != layout.param_bytes)
        return error.EmbeddingShape;
    @memcpy(destination[0..layout.word_bytes], words);
    @memcpy(destination[layout.scale_at..][0..layout.param_bytes], scales);
    @memcpy(destination[layout.bias_at..][0..layout.param_bytes], biases);
}

pub fn loadAffine(
    host: cuda.HostBuffer,
    device: u64,
    ck: *core.Checkpoint,
    g: @import("cuda_geometry.zig").Geometry,
    m: []const u8,
) !AffinePointers {
    const weights = @import("cuda_weights.zig");
    const layout = weights.embedLayout(g);
    var buf: [160]u8 = undefined;
    const word_t = try ck.expect(
        try std.fmt.bufPrint(&buf, "{s}embed_tokens.weight", .{m}),
        .u32,
        &.{ g.vocab, g.hidden * g.bits.embed / 32 },
    );
    const scale_t = try ck.expect(
        try std.fmt.bufPrint(&buf, "{s}embed_tokens.scales", .{m}),
        .bf16,
        &.{ g.vocab, g.hidden / 64 },
    );
    const bias_t = try ck.expect(
        try std.fmt.bufPrint(&buf, "{s}embed_tokens.biases", .{m}),
        .bf16,
        &.{ g.vocab, g.hidden / 64 },
    );
    try copyAffine(host.bytes, word_t.bytes, scale_t.bytes, bias_t.bytes, layout);
    return affinePointers(try mappedAddress(device), layout);
}

/// Only allocations made before the server's existing stream/KV/cache planner runs.
pub fn affineLoadPeakBytes(device: u64, stage: u64, main_pending: u64, post_warm_pending: u64, part: u64, temporary_cache: u64, recurrent_resident: u64, tables: u64, vision_weights: u64, vision_scratch: u64) u64 {
    const weight_load = device +| stage +| generic_overhead;
    const warmup = device +| main_pending +| part +| temporary_cache +| recurrent_resident +| tables +| generic_overhead;
    const initialized = device +| main_pending +| post_warm_pending +| part +| recurrent_resident +| tables +| vision_weights +| vision_scratch +| generic_overhead;
    return @max(weight_load, warmup, initialized);
}

/// Existing automatic-residency estimate; explicit affine host placement uses the load-only plan above.
pub fn requiredBytes(device: u64, stage: u64, pending: u64, part: u64, stream: u64, beside: u64, mtp_peak: u64, mtp_resident: u64) u64 {
    const load = device +| stage +| generic_overhead;
    const serve = device +| pending +| part +| generic_overhead +| stream +| beside;
    const mtp_startup = device +| pending +| part +| generic_overhead +| mtp_peak;
    const mtp_serve = device +| pending +| part +| generic_overhead +| mtp_resident +| stream;
    return @max(load, serve, mtp_startup, mtp_serve);
}

fn refusesUnsupportedOverride(supported_format: bool, fit: ?Fit) bool {
    if (supported_format) return false;
    return if (fit) |f| f.explicit else false;
}

fn autoRoomUnknown(fit: Fit) bool {
    return fit.residency == .auto and fit.room == null;
}

/// The engine's arena of weights and scratch rows, with any host memory for the embedding rows made first.
pub fn arena(e: anytype, io: std.Io, ctx: *const cuda.Context, ck: anytype, fit: ?Fit) !cuda.DeviceBuffer {
    e.host_embed = null;
    e.host_embed_device = null;
    errdefer {
        if (e.host_embed) |*h| h.free();
        e.host_embed = null;
        e.host_embed_device = null;
    }
    const bytehinge = @import("cuda_bytehinge.zig");
    const enabled = try @import("sys").environment.read(bool, "TF_QWEN_BYTEHINGE_EMBED", false);
    e.embed_plan = try bytehinge.Plan.init(e.gpa, e.g, ck, if (fit) |f| f.residency == .host else false, enabled);
    errdefer bytehinge.Plan.release(e.gpa, &e.embed_plan);
    const saved = if (e.embed_plan) |p| bytehinge.raw_bytes - p.bytes() else 0;
    const bytes = try measure(e, io, ctx, ck, fit, saved);
    return cuda.DeviceBuffer.alloc(e.d, bytes);
}

/// The arena and the host memory `arena` made.
pub fn release(e: anytype) void {
    @import("cuda_bytehinge.zig").Plan.release(e.gpa, &e.embed_plan);
    e.arena.free();
    if (e.host_embed) |*h| h.free();
    e.host_embed = null;
    e.host_embed_device = null;
}

/// The weights' bytes on the card (EXL3: a dry run of its loader, as trellis widths come from the tensors).
fn measure(e: anytype, io: std.Io, ctx: *const cuda.Context, ck: anytype, fit: ?Fit, saved: usize) !usize {
    const weights = @import("cuda_weights.zig");
    const modelopt = @import("cuda_modelopt.zig");
    const format_supported = supported(e.g);
    if (refusesUnsupportedOverride(format_supported, fit)) return error.EmbeddingResidencyUnsupported;
    if (!format_supported) {
        if (e.g.tfq5) return measureTfq5(e, io, ctx, ck, fit);
        if (e.g.tfq3) return measureTfq3(e, io, ctx, ck, fit);
        return if (e.g.exl3) try @import("cuda_exl3_weights.zig").measure(e, ck) else weights.total(e.g);
    }

    const bytes = if (e.g.exl3) try @import("cuda_exl3_weights.zig").measure(e, ck) else weights.total(e.g) - saved;
    const f = fit orelse return bytes;
    if (f.residency == .device) return bytes;
    // Affine rows stay resident by default until their host-path speed is measured.
    if (affineSupported(e.g)) {
        const unified = if (f.residency == .host) (try ctx.attribute(.integrated)) != 0 else false;
        if (!(try affineHostSelected(e.g, f.residency, unified))) return bytes;
        const format = if (e.g.bits.embed == 4) "MLX affine 4-bit" else "MLX affine 8-bit";
        const without_embed = weights.totalWithoutEmbedding(e.g);
        const stage = weights.stageBytes(e.g);
        const pending = try startupScratch(e, f);
        const clusters = (try ctx.attribute(.compute_capability_major)) >= 9;
        const part = modelopt.reservePartsBytes(e.g, clusters);
        const vision: @import("cuda_bf16_bytes.zig").VisionPlan = if (f.vision_owner)
            try @import("cuda_bf16_bytes.zig").affineVisionPlan(e.gpa, io, e.dir, 0)
        else
            .{};
        const cache = @import("cuda_cache.zig");
        const warm_cache = try cache.startupPlan(e.g, e.kv8, try cache.pageTest(), cache.keepLate());
        const required = affineLoadPeakBytes(
            @intCast(without_embed),
            @intCast(stage),
            @intCast(pending.main),
            @intCast(pending.post_warm),
            @intCast(part),
            @intCast(warm_cache.temporary_cache),
            @intCast(warm_cache.recurrent_resident),
            @intCast(@import("cuda_round.zig").bytes),
            vision.weights,
            vision.scratch,
        );
        const room = f.room orelse return error.EmbeddingDeviceMemoryUnavailable;
        if (required > room) return error.EmbeddingDeviceMemoryInsufficient;
        _ = try allocateHost(e, f, weights.embedBytes(e.g), format);
        return without_embed;
    }
    if (autoRoomUnknown(f)) return bytes;
    const unified = (try ctx.attribute(.integrated)) != 0;
    if (f.residency == .host and unified) return error.EmbeddingHostOffloadUnavailableOnUnifiedMemory;
    if (unified) return bytes;

    const without_embed = if (e.g.exl3)
        bytes - @import("cuda_engine.zig").aligned(e.g.vocab * e.g.hidden * 2)
    else
        weights.totalWithoutEmbedding(e.g);
    if (f.residency == .host) {
        _ = try allocateHost(e, f, e.g.vocab * e.g.hidden * 2, if (e.g.exl3) "EXL3" else "ModelOpt NVFP4");
        return without_embed;
    }

    const stream = e.streamBytes(f.context);
    const beside = if (f.drafter) |dir| try drafter(e, io, dir) else 0;
    // Both paths include the target scratch that startup commits before stream admission.
    const pending_bytes = try startupPending(e, f);

    if (e.g.exl3) {
        // Keep EXL3 auto selection compatible with its existing one-stream admission policy.
        const required = bytes +| pending_bytes +| generic_overhead +| stream +| beside;
        if (!shouldMap(unified, f.residency, f.room, required)) return bytes;
        if (!(try allocateHost(e, f, e.g.vocab * e.g.hidden * 2, "EXL3"))) return bytes;
        return without_embed;
    }

    const stage = weights.stageBytes(e.g);
    const clusters = (try ctx.attribute(.compute_capability_major)) >= 9;
    const part = modelopt.reservePartsBytes(e.g, clusters);
    const mtp = try mtpRequirements(e, io, f);
    // MTP reads one target tap ring per served stream; it is selected after the engine is loaded.
    const target_stream = e.streamBytesWithTaps(f.context, mtp.target_taps);
    const required = requiredBytes(
        @intCast(bytes),
        @intCast(stage),
        @intCast(pending_bytes),
        @intCast(part),
        @intCast(target_stream),
        beside,
        @intCast(mtp.peak),
        @intCast(mtp.resident),
    );
    if (!shouldMap(unified, f.residency, f.room, required)) return bytes;
    if (!(try allocateHost(e, f, e.g.vocab * e.g.hidden * 2, "ModelOpt NVFP4"))) return bytes;
    return without_embed;
}

/// Preserve TFQ3's existing automatic host mapping while ModelOpt/EXL3 use explicit residency planning.
fn measureTfq3(e: anytype, io: std.Io, ctx: *const cuda.Context, ck: anytype, fit: ?Fit) !usize {
    const tfq3w = @import("cuda_tfq3_weights.zig");
    const bytes = try tfq3w.measure(e, ck);
    const f = fit orelse return bytes;
    if (f.residency != .auto or autoRoomUnknown(f)) return bytes;
    const unified = (try ctx.attribute(.integrated)) != 0;
    if (unified or !tfq3w.hasBf16Embed(ck, e.g)) return bytes;
    const stream = e.streamBytes(f.context);
    const beside = if (f.drafter) |dir| try drafter(e, io, dir) else 0;
    const pending = try startupPending(e, f);
    const extra_shards = tfq3w.shardBytes(e.gpa, io, e.dir);
    const required = @as(u64, @intCast(bytes)) +| extra_shards +| @as(u64, @intCast(pending)) +| generic_overhead +| @as(u64, @intCast(stream)) +| beside;
    if (!shouldMap(unified, .auto, f.room, required)) return bytes;
    if (!(try allocateHost(e, f, e.g.vocab * e.g.hidden * 2, "TFQ3"))) return bytes;
    return tfq3w.measure(e, ck);
}

fn measureTfq5(e: anytype, io: std.Io, ctx: *const cuda.Context, ck: anytype, fit: ?Fit) !usize {
    const tfq5w = @import("cuda_tfq5_weights.zig");
    const bytes = try tfq5w.measure(e, ck);
    const f = fit orelse return bytes;
    if (f.residency != .auto or autoRoomUnknown(f)) return bytes;
    const unified = (try ctx.attribute(.integrated)) != 0;
    if (unified or !tfq5w.hasBf16Embed(ck, e.g)) return bytes;
    const stream = e.streamBytes(f.context);
    const beside = if (f.drafter) |dir| try drafter(e, io, dir) else 0;
    const pending = try startupPending(e, f);
    const extra_shards = tfq5w.shardBytes(e.gpa, io, e.dir);
    const required = @as(u64, @intCast(bytes)) +| extra_shards +| @as(u64, @intCast(pending)) +| generic_overhead +| @as(u64, @intCast(stream)) +| beside;
    if (!shouldMap(unified, .auto, f.room, required)) return bytes;
    if (!(try allocateHost(e, f, e.g.vocab * e.g.hidden * 2, "TFQ5"))) return bytes;
    return tfq5w.measure(e, ck);
}

const MtpRequirements = struct { peak: usize = 0, resident: usize = 0, target_taps: usize = 0 };

/// Mirror the MTP loader's own memory check, including its actual geometry-sized scratch and session area.
fn mtpRequirements(e: anytype, io: std.Io, fit: Fit) !MtpRequirements {
    const dir = fit.drafter orelse return .{};
    if (fit.mtp_drafts) |depth| if (depth == 0) return .{};
    const mtp_weights = @import("cuda_mtp_weights.zig");
    if (!mtp_weights.hasHead(e.gpa, io, dir)) return .{};
    const sizes = try mtp_memory.sizes(e.g, fit.context, batched.most, @sizeOf(batched.RingRow));
    const page_test = try @import("cuda_cache.zig").pageTest();
    const calibration = try @import("cuda_native_plan.zig").cacheBytesWithTaps(e, e.window_rows, page_test, 1);
    const plan = try mtp_memory.startupPlan(e.gpa, io, e.g, dir, sizes.scratch_bytes, sizes.area_bytes, calibration);
    return .{ .peak = plan.peak, .resident = plan.resident, .target_taps = 1 };
}

fn allocateHost(e: anytype, fit: Fit, bytes: usize, format: []const u8) !bool {
    const Alloc = struct {
        fn mapped(d: *const cuda.Driver, n: usize) cuda.Error!cuda.HostBuffer {
            return cuda.HostBuffer.allocMapped(d, n);
        }
    };
    return allocateHostUsing(e, fit, bytes, format, Alloc.mapped, reportHostAllocationFailure, reportHostMappingFailure);
}

fn reportHostAllocationFailure(format: []const u8, bytes: usize, reason: []const u8) void {
    std.log.warn("qwen3_5: {s} embedding offload needs {d:.2} GiB of pinned host RAM; allocation failed ({s})", .{ format, @as(f64, @floatFromInt(bytes)) / (1 << 30), reason });
}

fn reportHostMappingFailure(format: []const u8, bytes: usize, reason: []const u8) void {
    std.log.warn(
        "qwen3_5: {s} embedding offload allocated {d:.2} GiB of pinned host RAM but could not validate its mapped device address ({s})",
        .{ format, @as(f64, @floatFromInt(bytes)) / (1 << 30), reason },
    );
}

fn hostMappingFailure(
    fit: Fit,
    bytes: usize,
    format: []const u8,
    reason: []const u8,
    report: anytype,
) !bool {
    report(format, bytes, reason);
    if (fit.residency == .auto) {
        std.log.warn("qwen3_5: automatic {s} embedding offload is falling back to device memory", .{format});
        return false;
    }
    return error.EmbeddingHostMappingFailed;
}

pub fn allocateHostUsing(
    e: anytype,
    fit: Fit,
    bytes: usize,
    format: []const u8,
    allocator: anytype,
    reportAllocation: anytype,
    reportMapping: anytype,
) !bool {
    e.host_embed_device = null;
    var host = allocator(e.d, bytes) catch |err| {
        reportAllocation(format, bytes, @errorName(err));
        if (fit.residency == .auto) {
            std.log.warn("qwen3_5: automatic {s} embedding offload is falling back to device memory", .{format});
            return false;
        }
        return error.EmbeddingHostAllocationFailed;
    };
    const device = host.device() catch |err| {
        const reason = @errorName(err);
        host.free();
        return hostMappingFailure(fit, bytes, format, reason, reportMapping);
    };
    if (device == 0) {
        host.free();
        return hostMappingFailure(fit, bytes, format, "driver returned a null device address", reportMapping);
    }
    e.host_embed = host;
    e.host_embed_device = device;
    if (fit.residency == .host) {
        std.log.info("qwen3_5: {s} embedding rows explicitly placed in mapped host memory ({d:.2} MiB pinned)", .{ format, @as(f64, @floatFromInt(bytes)) / (1 << 20) });
    } else {
        std.log.info("qwen3_5: {s} embedding rows placed in mapped host memory ({d:.2} MiB pinned) to improve available device capacity for a {d}-token request", .{ format, @as(f64, @floatFromInt(bytes)) / (1 << 20), fit.context });
    }
    return true;
}

const StartupScratch = struct { main: usize, post_warm: usize };

fn startupScratch(e: anytype, fit: Fit) !StartupScratch {
    const scratch = @import("cuda_scratch.zig");
    const prompt_rows = e.scratch_rows; // the context's rows, TF_QWEN35_CHUNK_SOLO's at most (cuda_solo.scratchRows)
    const main_rows = @max(prompt_rows, e.verify_rows);
    var measured = e.*;
    const main_pending = try scratch.scratch(&measured, main_rows, .measure);
    const post_warm = if (fit.prompt_int8) blk: {
        const k = @max(e.g.intermediate, e.g.valueWidth(), e.g.attnWidth(), e.g.hidden);
        break :blk cuda.w4a8.Kernels.scratch(prompt_rows, k);
    } else 0;
    return .{ .main = main_pending, .post_warm = post_warm };
}

fn startupPending(e: anytype, fit: Fit) !usize {
    const pending = try startupScratch(e, fit);
    return pending.main + pending.post_warm;
}

/// A DFlash2 drafter's device bytes: its weights (bf16 linears made 4-bit, 5/16) and one stream's ring, taps and frame.
fn drafter(e: anytype, io: std.Io, dir: []const u8) !u64 {
    const draft = @import("cuda_draft.zig");
    const c = draft.Config.read(e.gpa, io, dir, e.g) catch return 0; // not a DFlash2 drafter: its open says why
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var total: u64 = 0;
    var it = d.iterate();
    while (try it.next(io)) |f| {
        if (std.mem.endsWith(u8, f.name, ".safetensors")) total += (try d.statFile(io, f.name, .{})).size;
    }
    return total / 16 * 5 + try draft.Draft.streamBytesFor(c, e.g.hidden, e.tapRows());
}

/// The rows copied to the pinned host memory the device reads in place.
pub fn rows(host: cuda.HostBuffer, bytes: []const u8) !u64 {
    try copyRows(host.bytes, bytes);
    return mappedAddress(try host.device());
}

/// The rows copied to pinned memory, using the device address validated with its owner.
pub fn rowsAt(host: cuda.HostBuffer, device: u64, bytes: []const u8) !u64 {
    try copyRows(host.bytes, bytes);
    return mappedAddress(device);
}

fn mappedAddress(device: u64) !u64 {
    if (device == 0) return error.EmbeddingHostMappingFailed;
    return device;
}

/// Copy the checkpoint's BF16 payload without interpreting or converting its bits.
pub fn copyRows(destination: []u8, bytes: []const u8) !void {
    if (bytes.len != destination.len) return error.EmbeddingShape;
    @memcpy(destination, bytes);
}

test "the rows stay on the card unless a discrete card's room is short of the device bytes and one stream" {
    try std.testing.expect(!shouldMap(false, .auto, 20, 20)); // exact-fit boundary
    try std.testing.expect(shouldMap(false, .auto, 19, 20));
    try std.testing.expect(!shouldMap(true, .auto, 0, 20)); // unified memory: host memory is the same memory
    try std.testing.expect(!shouldMap(false, .auto, null, 20)); // no room reading means no automatic decision
    try std.testing.expect(!shouldMap(false, .device, 0, 20));
    try std.testing.expect(shouldMap(false, .host, null, 0));
}

test "unsupported formats reject only explicit residency choices; unknown auto room skips planning" {
    var fit: Fit = .{ .room = null, .context = 1, .drafter = null };
    try std.testing.expect(!refusesUnsupportedOverride(false, null));
    try std.testing.expect(!refusesUnsupportedOverride(false, fit)); // implicit auto remains compatible
    for (std.enums.values(Residency)) |residency| {
        fit.residency = residency;
        fit.explicit = true;
        try std.testing.expect(refusesUnsupportedOverride(false, fit));
    }
    try std.testing.expect(!refusesUnsupportedOverride(true, fit));
    fit = .{ .room = null, .context = 1, .drafter = null };
    try std.testing.expect(autoRoomUnknown(fit));
    fit.room = 0;
    try std.testing.expect(!autoRoomUnknown(fit));
    fit.residency = .host;
    fit.room = null;
    try std.testing.expect(!autoRoomUnknown(fit));
}

test "mapped embedding support includes EXL3, affine 4/8-bit and NVFP4 ModelOpt/Compressed Tensors" {
    const Geometry = @import("cuda_geometry.zig").Geometry;
    var g: Geometry = .{ .hidden = 64, .intermediate = 128, .layers = 1, .vocab = 256, .k_heads = 1, .v_heads = 1, .q_heads = 1, .kv_heads = 1, .eps = 1e-6, .tied = false, .context = 128, .linear = @splat(false) };
    try std.testing.expect(supported(g)); // MLX affine 4-bit
    g.bits.embed = 8;
    try std.testing.expect(supported(g)); // MLX affine 8-bit
    g.bits.embed = 3;
    try std.testing.expect(!supported(g));
    g.bits.embed = 4;
    g.kinds = .{ .modelopt = true, .head = .bf16 };
    try std.testing.expect(!supported(g)); // plain BF16
    g.kinds.head = .fp8;
    g.kinds.proj[0][@backingInt(@import("cuda_geometry.zig").Slot.down)] = .fp8;
    try std.testing.expect(!supported(g)); // FP8-only
    g.kinds.ct = true;
    g.kinds.proj[0][@backingInt(@import("cuda_geometry.zig").Slot.down)] = .nvfp4;
    try std.testing.expect(supported(g)); // compressed-tensors exports, including Unsloth NVFP4
    g.kinds.modelopt = false;
    try std.testing.expect(!supported(g));
    g.exl3 = true;
    try std.testing.expect(supported(g));
    g.embeds = false;
    try std.testing.expect(!supported(g));
}

test "mapped embedding support keeps affine auto and device resident and selects explicit host only" {
    const Geometry = @import("cuda_geometry.zig").Geometry;
    var g: Geometry = .{ .hidden = 64, .intermediate = 128, .layers = 1, .vocab = 256, .k_heads = 1, .v_heads = 1, .q_heads = 1, .kv_heads = 1, .eps = 1e-6, .tied = false, .context = 128, .linear = @splat(false) };
    for ([_]u8{ 4, 8 }) |bits| {
        g.bits.embed = bits;
        try std.testing.expect(supported(g));
        try std.testing.expect(!try affineHostSelected(g, .auto, false));
        try std.testing.expect(!try affineHostSelected(g, .device, false));
        try std.testing.expect(try affineHostSelected(g, .host, false));
        try std.testing.expectError(error.EmbeddingHostOffloadUnavailableOnUnifiedMemory, affineHostSelected(g, .host, true));
    }
    for ([_]u8{ 2, 3, 5, 6, 7 }) |bits| {
        g.bits.embed = bits;
        try std.testing.expect(!supported(g));
        try std.testing.expect(!try affineHostSelected(g, .host, false));
        for (std.enums.values(Residency)) |residency| {
            const fit: Fit = .{ .room = null, .context = 1, .drafter = null, .residency = residency, .explicit = true };
            try std.testing.expect(refusesUnsupportedOverride(supported(g), fit));
        }
    }
    g.bits.embed = 4;
    g.whole = 1;
    try std.testing.expect(!supported(g)); // pipeline stages are not loaded by this host path
    try std.testing.expect(!try affineHostSelected(g, .host, false));
}

test "mapped embedding support returns exact resident, pinned, and loader-stage placement" {
    const Geometry = @import("cuda_geometry.zig").Geometry;
    const weights = @import("cuda_weights.zig");
    var g: Geometry = .{ .hidden = 64, .intermediate = 128, .layers = 1, .vocab = 256, .k_heads = 1, .v_heads = 1, .q_heads = 1, .kv_heads = 1, .eps = 1e-6, .tied = true, .context = 128, .linear = @splat(false) };
    for ([_]u8{ 4, 8 }) |bits| {
        g.bits.embed = bits;
        const p = (try affinePlacement(g, .host, false)).?;
        try std.testing.expectEqual(@as(u64, @intCast(weights.totalWithoutEmbedding(g))), p.device_resident);
        try std.testing.expectEqual(@as(u64, @intCast(weights.embedBytes(g))), p.host_resident);
        try std.testing.expectEqual(p.host_resident, p.host_startup_peak.?);
        try std.testing.expectEqual(p.host_resident, p.host_serving);
        try std.testing.expectEqual(@as(u64, @intCast(weights.stageBytes(g))), p.device_staging);
        try std.testing.expectEqual(@as(u64, @intCast(weights.total(g))), p.device_resident + p.host_resident);
        try std.testing.expect((try affinePlacement(g, .auto, false)) == null);
        try std.testing.expect((try affinePlacement(g, .device, false)) == null);
        try std.testing.expectError(error.EmbeddingHostOffloadUnavailableOnUnifiedMemory, affinePlacement(g, .host, true));
    }
    g.kinds.modelopt = true;
    try std.testing.expect((try affinePlacement(g, .host, false)) == null);
    g.kinds = .{};
    g.embeds = false;
    try std.testing.expect((try affinePlacement(g, .host, false)) == null);
}

test "mapped BF16 row preparation preserves the exact checkpoint bits" {
    const input: [10]u16 = .{ 0, 1, 0x8000, 0x7f80, 0xff80, 0x7fc1, 0x3f80, 0x0001, 0x7f7f, 0x3555 };
    const source = std.mem.sliceAsBytes(&input);
    var destination: [@sizeOf(@TypeOf(input))]u8 = undefined;
    try copyRows(&destination, source);
    try std.testing.expectEqualSlices(u8, source, &destination);
    try std.testing.expectError(error.EmbeddingShape, copyRows(destination[0 .. destination.len - 1], source));
}

test {
    _ = @import("cuda_host_embed_test.zig");
}
