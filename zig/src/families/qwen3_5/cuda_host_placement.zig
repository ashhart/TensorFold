//! Qwen3.5's explicit affine embedding placement for the server's pre-open CUDA admission.
const std = @import("std");
const api = @import("engine_api");
const host = @import("cuda_host_embed.zig");
const bf16 = @import("cuda_bf16_bytes.zig");
const Geometry = @import("cuda_geometry.zig").Geometry;

/// Return null for every existing residency path; only explicit discrete-GPU host placement changes admission.
pub fn weightPlacement(a: std.mem.Allocator, io: std.Io, o: api.Open, unified: bool) !?host.WeightPlacement {
    const residency = o.embedding_residency orelse return null;
    if (residency != .host) return null;
    const g = try plannedGeometry(try Geometry.read(a, io, o.dir), o.loops);
    var p = try host.affinePlacement(g, residency, unified) orelse return null;
    const text_resident = p.device_resident;
    const tower: bf16.VisionPlan = if (o.vision != null) try bf16.affineVisionPlan(a, io, o.dir, o.rank) else .{};
    p.device_resident = text_resident +| tower.weights;
    const cache = @import("cuda_cache.zig");
    const warm_cache = try cache.startupPlan(g, o.kv8, try cache.pageTest(), cache.keepLate());
    p.device_startup_peak = host.affineLoadPeakBytes(
        text_resident,
        p.device_staging,
        0,
        0,
        0,
        @intCast(warm_cache.temporary_cache),
        @intCast(warm_cache.recurrent_resident),
        @intCast(@import("cuda_round.zig").bytes),
        tower.weights,
        tower.scratch,
    );
    const other_pins = try startupPinnedBytes(a, io, o, g);
    p.host_resident +|= other_pins;
    p.host_startup_peak = p.host_resident;
    p.host_serving = p.host_resident;
    return p;
}

/// Reserve host buffers for the on-demand learner, independently of embedding residency.
pub fn futureHostCommitment(a: std.mem.Allocator, io: std.Io, o: api.Open) !u64 {
    if (!o.slide) return 0;
    const g = try plannedGeometry(try Geometry.read(a, io, o.dir), o.loops);
    return futureHostCommitmentFor(g);
}

/// Pinned bytes for the learner only on the dense, supported training geometry.
pub fn futureHostCommitmentFor(g: Geometry) u64 {
    const training = @import("cuda_learn_shape.zig").from(g) catch return 0;
    return @intCast(@import("cuda_train.zig").pinnedBytes(training));
}

/// Apply the same loop override used by engine initialization before deriving startup cache bytes.
pub fn plannedGeometry(g: Geometry, loops: ?u32) !Geometry {
    return if (loops) |n| try g.withLoops(n) else g;
}

/// The embedding planner's current room, speculative mode, and requested residency.
pub fn fitOf(o: anytype) host.Fit {
    return host.fromRoom(o.room, o.context, o.drafts, o.drafter, o.mtp_drafts, o.embedding_residency, o.embedding_residency_explicit, o.prompt_int8, o.vision != null and o.rank == 0, @intCast(o.rank));
}

/// Fixed engine and drafter pins; the server later admits KV and cache against refreshed MemAvailable.
pub fn startupPinnedBytes(a: std.mem.Allocator, io: std.Io, o: api.Open, g: Geometry) !u64 {
    const engine = @import("cuda_engine.zig");
    var total: u64 = @intCast(@import("cuda_round.zig").bytes);
    total = total +| (@as(u64, @intCast(engine.most_verify)) * @as(u64, @intCast(g.vocab)) * 2);
    if (!o.drafts) return total;
    const dir = o.drafter orelse return total;
    const is_dflash = @import("cuda_draft_config.zig").declared(a, io, dir);
    const has_mtp = @import("cuda_mtp_weights.zig").hasHead(a, io, dir);
    if (needsDFlashPinnedStage(o.drafts, is_dflash, has_mtp, o.drafter_bits, o.mtp_drafts)) {
        const draft = @import("cuda_draft_config.zig");
        const c = draft.Config.read(a, io, dir, g) catch |err| {
            if (err == error.OutOfMemory) return err;
            return total; // malformed drafter configurations fail in the normal drafter opener before allocation
        };
        const staged = try @import("cuda_draft_frame.zig").stagedBytes(@max(c.rank, 2 * c.topk * c.topk));
        total = total +| @as(u64, @intCast(staged));
    } else if (needsMtpPinnedStage(o.drafts, is_dflash, has_mtp, o.drafter_bits, o.mtp_drafts)) {
        total = total +| @as(u64, @intCast(@import("cuda_mtp.zig").Mtp.staged_len));
    }
    return total;
}

fn needsDFlashPinnedStage(drafts: bool, is_dflash: bool, has_mtp: bool, bits: u8, depth: ?u32) bool {
    return drafts and is_dflash and !has_mtp and bits == 4 and (depth == null or depth.? == 0);
}

fn needsMtpPinnedStage(drafts: bool, is_dflash: bool, has_mtp: bool, bits: u8, depth: ?u32) bool {
    return drafts and !is_dflash and has_mtp and bits == 4 and (depth == null or depth.? > 0);
}

test "fixed drafter pins match the DFlash and MTP loaders' depth refusals" {
    try std.testing.expect(needsDFlashPinnedStage(true, true, false, 4, null));
    try std.testing.expect(needsDFlashPinnedStage(true, true, false, 4, 0));
    try std.testing.expect(!needsDFlashPinnedStage(true, true, false, 4, 1));
    try std.testing.expect(!needsDFlashPinnedStage(true, true, false, 3, null));
    try std.testing.expect(needsMtpPinnedStage(true, false, true, 4, null));
    try std.testing.expect(needsMtpPinnedStage(true, false, true, 4, 1));
    try std.testing.expect(!needsMtpPinnedStage(true, false, true, 4, 0));
    try std.testing.expect(!needsMtpPinnedStage(false, false, true, 4, null));
}

test {
    _ = @import("cuda_host_placement_test.zig");
}
