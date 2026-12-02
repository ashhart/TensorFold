//! LightOnOCR HIP weight placement and independent pinned-host admission arithmetic.
const std = @import("std");
const core = @import("core");
const api = @import("engine_api");
const cfg = @import("../../config.zig");
const text = @import("text.zig");
const backend = @import("backend.zig");
const vision = @import("vision.zig");

/// Pure device plan: BF16 offsets double into an FP32 arena without changing checkpoint values.
pub const Plan = struct {
    weight_bytes: usize,
    fixed_bytes: usize,
    stream_bytes: usize,
    capacity: usize,
    embedding_device_bytes: usize = 0,
    embedding_host_bytes: usize = 0,

    pub fn init(c: cfg.Config, raw_bytes: usize, window: usize, limits: ?vision.Limits) !Plan {
        if (window == 0 or window > c.context) return error.PastContext;
        if (limits) |v| try v.check(window);
        const capacity = try std.math.add(usize, window, backend.max_window);
        var fixed = try std.math.add(usize, try text.scratchBytes(c, capacity), backend.fixedBytes(c));
        if (limits != null) fixed = try std.math.add(usize, fixed, try @import("tower.zig").scratchBytes(c));
        const embedding_raw_bytes = try std.math.mul(usize, try std.math.mul(usize, c.vocab, c.hidden), 2);
        const embedding_raw_span = try aligned256(embedding_raw_bytes);
        return .{
            .weight_bytes = try std.math.mul(usize, raw_bytes, 2),
            .fixed_bytes = fixed,
            .stream_bytes = try std.math.add(usize, try text.streamBytes(c, capacity), backend.slotBytes(c, limits)),
            .capacity = capacity,
            .embedding_device_bytes = try std.math.mul(usize, embedding_raw_span, 2),
            .embedding_host_bytes = try std.math.mul(usize, embedding_raw_bytes, 2),
        };
    }

    pub fn withHostEmbedding(p: Plan) !Plan {
        if (p.embedding_device_bytes == 0 or p.embedding_host_bytes == 0 or p.weight_bytes < p.embedding_device_bytes)
            return error.BadEmbeddingSize;
        var host = p;
        host.weight_bytes -= p.embedding_device_bytes;
        return host;
    }

    pub fn total(p: Plan, streams: usize) !usize {
        return std.math.add(usize, try std.math.add(usize, p.weight_bytes, p.fixed_bytes), try std.math.mul(usize, streams, p.stream_bytes));
    }

    pub fn fit(p: Plan, room: usize, asked: usize, fixed: bool) !usize {
        if (fixed and asked > backend.round_rows) return error.ParallelPastRows;
        const base = try std.math.add(usize, p.weight_bytes, p.fixed_bytes);
        if (room <= base or p.stream_bytes == 0) return error.NoStreamFits;
        const count = @min(@min(@max(asked, 1), backend.round_rows), (room - base) / p.stream_bytes);
        if (count == 0) return error.NoStreamFits;
        if (fixed and count < asked) return error.ParallelPastMemory;
        return count;
    }
};

/// Host phases overlap only their own scratch: loading and serving peaks are compared independently.
pub const HostPlan = struct {
    embedding: usize,
    upload_staging: usize,
    serving_metadata: usize,
    sampling: usize,
    prompt_cache: usize,

    pub fn loadingPeak(p: HostPlan) !usize {
        return std.math.add(usize, p.embedding, p.upload_staging);
    }

    pub fn servingPeak(p: HostPlan) !usize {
        return addMany(&.{ p.embedding, p.serving_metadata, p.sampling, p.prompt_cache });
    }

    pub fn peak(p: HostPlan) !usize {
        return @max(try p.loadingPeak(), try p.servingPeak());
    }
};

pub const MemInfo = core.host_memory.MemInfo;
/// Point-in-time byte estimate from MemAvailable and process-tracked HIP HostBuffers; it reserves no pages.
pub const HostAdmission = struct {
    host_info_available: bool = false,
    host_available: u64 = 0,
    host_reserve: u64 = 0,
    held_pages: u64 = 0,
    additional_room: u64 = 0,
    required_peak: u64 = 0,
    allowed: bool = false,
};

/// Apply the shared host-RAM reserve; held pages are diagnostic because MemAvailable already reflects them.
pub fn admitHost(info: ?MemInfo, held: u64, plan: HostPlan) HostAdmission {
    const required_peak: u64 = std.math.cast(u64, plan.peak() catch std.math.maxInt(usize)) orelse std.math.maxInt(u64);
    const memory = info orelse return .{ .held_pages = held, .required_peak = required_peak };
    const host_reserve = core.host_memory.reserveBytes(memory.total);
    const additional_room = core.host_memory.additionalRoom(.{ .total = memory.total, .available = memory.available });
    return .{
        .host_info_available = true,
        .host_available = memory.available,
        .host_reserve = host_reserve,
        .held_pages = held,
        .additional_room = additional_room,
        .required_peak = required_peak,
        .allowed = required_peak <= additional_room,
    };
}

/// The loader's candidate placement; each HIP allocation can still fail after admission.
pub const Placement = struct {
    residency: api.EmbeddingResidency,
    plan: Plan,
    device_plan: Plan,
    streams: usize = 0,
    host_admission: HostAdmission = .{},
    host_failure: ?[]const u8 = null,
    mapped_embedding: usize = 0,
    mapped_address: ?u64 = null,
    host: bool = false,

    pub fn fit(p: *Placement, room: usize, asked: usize, fixed: bool) !void {
        if (p.host) p.mapped_embedding = p.plan.embedding_host_bytes;
        p.streams = try p.plan.fit(room, asked, fixed);
    }

    pub fn device(plan: Plan, residency: api.EmbeddingResidency) Placement {
        return .{ .residency = residency, .plan = plan, .device_plan = plan };
    }
};

/// Auto tries mapped rows when the requested fixed device stream count cannot fit.
pub fn choose(plan: Plan, room: usize, asked: usize, fixed: bool, residency: api.EmbeddingResidency, supports_host: bool) !Placement {
    if (residency == .host) {
        if (!supports_host) return error.EmbeddingHostOffloadUnavailableOnUnifiedMemory;
        return .{ .residency = .host, .plan = try plan.withHostEmbedding(), .device_plan = plan, .host = true };
    }
    if (residency == .auto and supports_host and !(try fitsRequest(plan, room, asked, fixed)))
        return .{ .residency = .auto, .plan = try plan.withHostEmbedding(), .device_plan = plan, .host = true };
    return .{ .residency = residency, .plan = plan, .device_plan = plan };
}

fn fitsRequest(plan: Plan, room: usize, asked: usize, fixed: bool) !bool {
    _ = plan.fit(room, asked, fixed) catch |err| switch (err) {
        error.NoStreamFits, error.ParallelPastMemory => return false,
        else => return err,
    };
    return true;
}

fn addMany(values: []const usize) !usize {
    var total: usize = 0;
    for (values) |value| total = try std.math.add(usize, total, value);
    return total;
}

fn aligned256(bytes: usize) !usize {
    return (try std.math.add(usize, bytes, 255)) & ~@as(usize, 255);
}

test "LightOnOCR host plan takes the larger of load and serving phases" {
    const plan: HostPlan = .{ .embedding = 600, .upload_staging = 100, .serving_metadata = 20, .sampling = 30, .prompt_cache = 40 };
    try std.testing.expectEqual(@as(usize, 700), try plan.loadingPeak());
    try std.testing.expectEqual(@as(usize, 690), try plan.servingPeak());
    try std.testing.expectEqual(@as(usize, 700), try plan.peak());
    const serves_larger = HostPlan{ .embedding = 600, .upload_staging = 10, .serving_metadata = 20, .sampling = 30, .prompt_cache = 40 };
    try std.testing.expectEqual(@as(usize, 690), try serves_larger.peak());
}

test "LightOnOCR admission shares the host reserve and reports existing pinned pages" {
    const gib: u64 = 1 << 30;
    const info: MemInfo = .{ .total = 32 * gib, .available = 8 * gib };
    const plan: HostPlan = .{ .embedding = 2 * gib, .upload_staging = 4 << 20, .serving_metadata = 1024, .sampling = 698112, .prompt_cache = 1 << 30 };
    const room = admitHost(info, 1 << 30, plan);
    try std.testing.expect(room.allowed);
    try std.testing.expectEqual(@as(u64, 8 * gib), room.host_available);
    try std.testing.expectEqual(@as(u64, 1 * gib), room.host_reserve);
    try std.testing.expectEqual(@as(u64, 1 * gib), room.held_pages);
    try std.testing.expectEqual(@as(u64, 7 * gib), room.additional_room);
    try std.testing.expectEqual(@as(u64, 3 * gib + 1024 + 698112), room.required_peak);
    const headroom = admitHost(.{ .total = 32 * gib, .available = 2 * gib }, 0, plan);
    try std.testing.expect(!headroom.allowed);
    try std.testing.expectEqual(@as(u64, 2 * gib), headroom.host_available);
    try std.testing.expectEqual(@as(u64, 1 * gib), headroom.additional_room);
    const held = admitHost(info, 7 * gib, plan);
    try std.testing.expect(held.allowed);
    try std.testing.expectEqual(@as(u64, 7 * gib), held.held_pages);
    try std.testing.expectEqual(@as(u64, 7 * gib), held.additional_room);
    const unknown = admitHost(null, 2 * gib, plan);
    try std.testing.expect(!unknown.allowed);
    try std.testing.expectEqual(@as(u64, 2 * gib), unknown.held_pages);
    try std.testing.expectEqual(@as(u64, 0), unknown.host_available);
    try std.testing.expectEqual(@as(u64, 0), unknown.host_reserve);
}

test "LightOnOCR host and device choices keep auto capacity fallback explicit" {
    const p: Plan = .{ .weight_bytes = 100, .fixed_bytes = 20, .stream_bytes = 40, .capacity = 100, .embedding_device_bytes = 80, .embedding_host_bytes = 40 };
    try std.testing.expectEqual(api.EmbeddingResidency.device, (try choose(p, 160, 1, false, .device, true)).residency);
    const offloaded = try choose(p, 159, 1, false, .auto, true);
    try std.testing.expectEqual(api.EmbeddingResidency.auto, offloaded.residency);
    try std.testing.expect(offloaded.host);
    const resident = try choose(p, 1000, 1, false, .auto, true);
    try std.testing.expectEqual(api.EmbeddingResidency.auto, resident.residency);
    try std.testing.expect(!resident.host);
    try std.testing.expectError(error.EmbeddingHostOffloadUnavailableOnUnifiedMemory, choose(p, 1000, 1, false, .host, false));
}

test "LightOnOCR placement fit covers device, host, auto and fixed-stream boundaries" {
    const p: Plan = .{ .weight_bytes = 100, .fixed_bytes = 20, .stream_bytes = 40, .capacity = 100, .embedding_device_bytes = 80, .embedding_host_bytes = 40 };

    var device = try choose(p, 160, 1, false, .device, true);
    try device.fit(160, 1, false);
    try std.testing.expect(!device.host);
    try std.testing.expectEqual(@as(usize, 1), device.streams);
    try std.testing.expectEqual(@as(usize, 0), device.mapped_embedding);
    var underfit_device = try choose(p, 159, 1, false, .device, true);
    try std.testing.expectError(error.NoStreamFits, underfit_device.fit(159, 1, false));

    var host = try choose(p, 80, 1, false, .host, true);
    try host.fit(80, 1, false);
    try std.testing.expect(host.host);
    try std.testing.expectEqual(@as(usize, 20), host.plan.weight_bytes);
    try std.testing.expectEqual(@as(usize, 40), host.mapped_embedding);
    try std.testing.expectEqual(@as(usize, 1), host.streams);
    var underfit_host = try choose(p, 79, 1, false, .host, true);
    try std.testing.expectError(error.NoStreamFits, underfit_host.fit(79, 1, false));
    var fixed_host = try choose(p, 120, 2, true, .host, true);
    try fixed_host.fit(120, 2, true);
    try std.testing.expectEqual(@as(usize, 2), fixed_host.streams);
    var underfit_fixed_host = try choose(p, 119, 2, true, .host, true);
    try std.testing.expectError(error.ParallelPastMemory, underfit_fixed_host.fit(119, 2, true));

    var auto_device = try choose(p, 160, 1, false, .auto, true);
    try auto_device.fit(160, 1, false);
    try std.testing.expect(!auto_device.host);
    var auto_host = try choose(p, 159, 1, false, .auto, true);
    try auto_host.fit(159, 1, false);
    try std.testing.expect(auto_host.host);
    var auto_fixed = try choose(p, 160, 2, true, .auto, true);
    try std.testing.expect(auto_fixed.host);
    try auto_fixed.fit(160, 2, true);
    try std.testing.expectEqual(@as(usize, 2), auto_fixed.streams);
    var fixed_device = try choose(p, 200, 2, true, .auto, true);
    try std.testing.expect(!fixed_device.host);
    try fixed_device.fit(200, 2, true);
    var adaptive_device = try choose(p, 160, 2, false, .auto, true);
    try std.testing.expect(!adaptive_device.host);
    try adaptive_device.fit(160, 2, false);
    try std.testing.expectEqual(@as(usize, 1), adaptive_device.streams);
    var unsupported_auto = try choose(p, 160, 2, true, .auto, false);
    try std.testing.expect(!unsupported_auto.host);
    try std.testing.expectError(error.ParallelPastMemory, unsupported_auto.fit(160, 2, true));
    try std.testing.expectError(error.ParallelPastRows, choose(p, 10000, backend.round_rows + 1, true, .auto, true));
}

test "LightOnOCR auto host placement retains both candidates when device residency cannot fit" {
    const p: Plan = .{ .weight_bytes = 100, .fixed_bytes = 20, .stream_bytes = 40, .capacity = 100, .embedding_device_bytes = 80, .embedding_host_bytes = 40 };
    var placement = try choose(p, 159, 1, false, .auto, true);
    try std.testing.expect(placement.host);
    try placement.fit(159, 1, false);
    try std.testing.expectEqual(p, placement.device_plan);
    try std.testing.expectEqual(@as(usize, 20), placement.plan.weight_bytes);
    try std.testing.expectError(error.NoStreamFits, placement.device_plan.fit(159, 1, false));

    const host_plan: HostPlan = .{ .embedding = 40, .upload_staging = 4, .serving_metadata = 8, .sampling = 12, .prompt_cache = 16 };
    const admission = admitHost(.{ .total = 16 << 30, .available = 8 << 30 }, 1 << 30, host_plan);
    try std.testing.expect(admission.allowed);
    placement.host_admission = admission;
    try std.testing.expectEqual(admission, placement.host_admission);
    try std.testing.expect(placement.host);
}

test "LightOnOCR auto selection propagates unexpected placement arithmetic errors" {
    const overflow: Plan = .{
        .weight_bytes = std.math.maxInt(usize),
        .fixed_bytes = 1,
        .stream_bytes = 1,
        .capacity = 1,
        .embedding_device_bytes = 1,
        .embedding_host_bytes = 1,
    };
    try std.testing.expectError(error.Overflow, choose(overflow, std.math.maxInt(usize), 1, false, .auto, true));
}

test "LightOnOCR host plan matches the production tied FP32 embedding and compacted weight arena" {
    const c = try cfg.Config.parse(std.testing.allocator, cfg.sample);
    const embedding_raw = try std.math.mul(usize, try std.math.mul(usize, c.vocab, c.hidden), 2);
    const padding = (try std.math.add(usize, embedding_raw, 255)) & ~@as(usize, 255);
    const raw_total = try std.math.add(usize, embedding_raw, 4096);
    const plan = try Plan.init(c, raw_total, 8192, null);
    const host = try plan.withHostEmbedding();
    const expected_fp32_embedding = try std.math.mul(usize, embedding_raw, 2);
    const expected_compacted_device_bytes = try std.math.mul(usize, raw_total - padding, 2);
    try std.testing.expectEqual(expected_fp32_embedding, plan.embedding_host_bytes);
    try std.testing.expectEqual(try std.math.mul(usize, padding, 2), plan.embedding_device_bytes);
    try std.testing.expectEqual(expected_compacted_device_bytes, host.weight_bytes);
}
