//! NemoChonk's HIP host module. Tests use metadata and mock HIP functions, never a device.
const std = @import("std");

pub const config = @import("config.zig");
pub const abi = @import("abi.zig");
pub const state = @import("state.zig");
pub const plan = @import("plan.zig");
pub const scratch = @import("scratch.zig");
pub const shards = @import("shards.zig");
pub const inventory = @import("inventory.zig");
pub const weights = @import("weights.zig");
pub const disk = @import("disk.zig");
pub const testing = if (@import("builtin").is_test) @import("mock.zig") else void;

/// Account for weights, then the live cache and one shared workspace. The loader releases its stage before serving.
pub const Footprint = struct {
    cache: state.Layout,
    work: scratch.Layout,
    loading: u64,
    serving: u64,

    pub fn init(
        p: *const weights.Plan,
        options: config.Options,
        page_tokens: u32,
        prompt_limit: u32,
        mode: weights.Mode,
    ) !Footprint {
        try options.check(&p.cfg);
        if (p.use_mtp != options.use_mtp) return error.MtpPlanMismatch;
        const cache = try state.Layout.paged(options.context, options.use_mtp, options.streams, page_tokens);
        const prompt = try plan.promptChunk(options.context, prompt_limit);
        const decode = @min(abi.log_rows, options.context * options.streams);
        const work = try scratch.Layout.init(cache.slot_keys, @max(prompt, decode), options.use_mtp);
        const w = p.transfers.budget(mode);
        return .{
            .cache = cache,
            .work = work,
            .loading = w.peak(),
            .serving = w.device + w.registered + cache.total_bytes + work.total_bytes,
        };
    }

    /// The caller reserves space for host metadata, other processes, driver allocations and optional snapshots first.
    pub fn check(f: *const Footprint, available_bytes: u64) !void {
        if (@max(f.loading, f.serving) > available_bytes) return error.InsufficientUma;
    }
};

test "UMA budget counts stage only during loading and accounts for page stride and the MTP stream limit" {
    const cfg = try config.testConfig();
    var p: weights.Plan = .{
        .cfg = cfg,
        .shards = undefined,
        .use_mtp = true,
        .transfers = .{
            .jobs = &.{},
            .sizes = &.{},
            .payload = 59781435838,
            .table_bytes = 475136,
            .mapped_bytes = 63290582542,
            .staged_bytes = 59781510400,
        },
    };
    const opts: config.Options = .{ .context = 8191, .streams = 2, .use_mtp = true };
    const f = try Footprint.init(&p, opts, 64, 0, .staged);
    try std.testing.expectEqual(8192, f.cache.slot_keys);
    try std.testing.expectEqual(2048, f.work.rows);
    try std.testing.expectEqual(59781985536 + (64 << 20), f.loading);
    try std.testing.expectEqual(59781985536 + 2 * 168443904 + 900168704, f.serving);
    try f.check(f.serving);
    try std.testing.expectError(error.InsufficientUma, f.check(f.serving - 1));
    const max: config.Options = .{ .context = config.max_context, .streams = 8, .use_mtp = true };
    const many = try Footprint.init(&p, max, 1, 512, .registered);
    try std.testing.expectEqual(512, many.work.rows);
    try std.testing.expectEqual(63290582542 + 475136, many.loading);
    try std.testing.expect(many.serving > 128 << 30);
    try std.testing.expectError(error.InsufficientUma, many.check(128 << 30));
    p.use_mtp = false;
    try std.testing.expectError(error.MtpPlanMismatch, Footprint.init(&p, opts, 64, 0, .registered));
}

test {
    std.testing.refAllDecls(@This());
}
