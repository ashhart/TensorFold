//! The low-memory plan identity: every input, choice and peak hashed in a fixed order.
const std = @import("std");
const lmp = @import("low_memory_plan.zig");
const Plan = lmp.Plan;
const Model = lmp.Model;
const Curve = lmp.Curve;
const Peaks = lmp.Peaks;
const Weights = lmp.Weights;
const TierLimit = lmp.TierLimit;

pub fn identity(p: Plan) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tensorfold-low-memory-plan-v1");
    hashInt(&h, @backingInt(p.envelope));
    hashLimit(&h, p.measured.device);
    hashLimit(&h, p.measured.host);
    hashLimit(&h, p.measured.ssd);
    hashModel(&h, p.model);
    hashText(&h, p.placement.name);
    h.update(&p.placement.checkpoint);
    hashWeights(&h, p.placement.target);
    hashWeights(&h, p.placement.drafter);
    hashInt(&h, p.placement.device_expert_cache);
    hashInt(&h, p.placement.host_expert_cache);
    hashInt(&h, p.placement.ssd_expert_cache);
    hashInt(&h, @intFromBool(p.placement.device_available));
    hashInt(&h, @intFromBool(p.placement.host_available));
    hashInt(&h, @intFromBool(p.placement.ssd_available));
    hashInt(&h, p.request.context);
    hashInt(&h, p.request.streams);
    hashInt(&h, @intFromBool(p.request.exact_context));
    hashInt(&h, @intFromBool(p.request.fixed_streams));
    hashInt(&h, p.request.context_step);
    hashInt(&h, @intFromBool(p.request.drafter));
    hashInt(&h, @intFromBool(p.request.allow_without_drafter));
    hashInt(&h, p.request.prompt_cache);
    hashInt(&h, p.request.prompt_cache_floor orelse std.math.maxInt(u64));
    hashInt(&h, p.request.min_context);
    hashInt(&h, p.context);
    hashInt(&h, p.streams);
    hashInt(&h, @intFromBool(p.drafter));
    hashPeaks(&h, p.peaks);
    return h.finalResult();
}

fn hashModel(h: *std.crypto.hash.sha2.Sha256, model: Model) void {
    h.update(&model.checkpoint);
    hashInt(h, model.weight_bytes);
    hashInt(h, model.max_context);
    hashInt(h, model.max_streams);
    hashCurve(h, model.kv);
    hashCurve(h, model.recurrent);
    hashCurve(h, model.scratch);
    hashInt(h, @intFromBool(model.extra != null));
    if (model.extra) |cost| h.update(&cost.id);
    hashInt(h, @intFromBool(model.drafter != null));
    if (model.drafter) |draft| {
        h.update(&draft.checkpoint);
        hashInt(h, draft.weight_bytes);
        hashCurve(h, draft.peak);
    }
}

fn hashCurve(h: *std.crypto.hash.sha2.Sha256, curve: Curve) void {
    hashInt(h, curve.fixed_bytes);
    hashInt(h, curve.stream_bytes);
    hashInt(h, curve.shared_token_bytes);
    hashInt(h, curve.stream_token_bytes);
}

fn hashPeaks(h: *std.crypto.hash.sha2.Sha256, peaks: Peaks) void {
    hashInt(h, peaks.device_weights);
    hashInt(h, peaks.device_expert_cache);
    hashInt(h, peaks.kv_device);
    hashInt(h, peaks.recurrent_device);
    hashInt(h, peaks.draft_device);
    hashInt(h, peaks.scratch_device);
    hashInt(h, peaks.prompt_cache_device);
    hashInt(h, peaks.device_total);
    hashInt(h, peaks.host_total);
    hashInt(h, peaks.ssd_total);
}

fn hashWeights(h: *std.crypto.hash.sha2.Sha256, weights: Weights) void {
    hashInt(h, weights.device);
    hashInt(h, weights.host);
    hashInt(h, weights.ssd);
}

fn hashLimit(h: *std.crypto.hash.sha2.Sha256, limit: TierLimit) void {
    hashInt(h, limit.limit_bytes);
    hashInt(h, limit.reserve_bytes);
}

fn hashText(h: *std.crypto.hash.sha2.Sha256, text: []const u8) void {
    hashInt(h, text.len);
    h.update(text);
}

fn hashInt(h: *std.crypto.hash.sha2.Sha256, value: anytype) void {
    var bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &bytes, @as(u64, value), .little);
    h.update(&bytes);
}
