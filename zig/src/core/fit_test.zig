const std = @import("std");
const plan = @import("low_memory_plan.zig");
const fit_request = @import("fit_request.zig");
const fit_domains = @import("fit_domains.zig");
const fit_receipt = @import("fit_receipt.zig");
const contract = @import("fit_contract.zig");

const GiB = fit_domains.GiB;
const MiB: u64 = 1 << 20;
const checkpoint: [32]u8 = @splat(7);

/// The synthetic oracle model: 8 GiB weights, 1 GiB scratch, each stream 256 MiB plus 65536 bytes a context token.
fn mockModel(weights: u64) plan.Model {
    return .{
        .checkpoint = checkpoint,
        .weight_bytes = weights,
        .max_context = 65536,
        .max_streams = 64,
        .kv = .{ .stream_bytes = 256 * MiB, .stream_token_bytes = 65536 },
        .scratch = .{ .fixed_bytes = GiB },
    };
}

const limits: fit_request.Limits = .{ .trained_context = 65536, .default_context = 65536, .max_streams = 64, .cache_target = GiB, .cache_floor = GiB };

fn family(model: plan.Model, placements: []const plan.Placement) contract.Family {
    return .{ .name = "Mock", .limits = limits, .costs = .{ .model = model, .placements = placements } };
}

fn resident(weights: u64) [1]plan.Placement {
    return .{.{ .name = "resident", .checkpoint = checkpoint, .target = .{ .device = weights } }};
}

const identity: fit_receipt.Identity = .{ .checkpoint = checkpoint, .format = "safetensors", .family = "", .backend = "cuda", .architecture = "mock" };

/// The fixed 1 GiB cache of the oracle; other settings as `flags` name them.
fn request(flags: fit_request.Flags) !fit_request.FitRequest {
    var with_cache = flags;
    with_cache.prompt_cache_gib = with_cache.prompt_cache_gib orelse 1;
    return fit_request.fromFlags(with_cache);
}

fn decide(weights: u64, domains: []const fit_domains.Domain, flags: fit_request.Flags) !fit_receipt.Receipt {
    const placements = resident(weights);
    return contract.decide(.{ .identity = identity, .request = try request(flags), .family = family(mockModel(weights), &placements), .domains = domains });
}

const Cell = struct { gib: u64, shared: bool, total: u64, reserve: u64, room: u64, context: u32, streams: u32, peak: u64, headroom: u64 };

/// mock-budget-oracle.tsv, every row and column as delivered.
const oracle = [_]Cell{
    .{ .gib = 16, .shared = false, .total = 17179869184, .reserve = 1073741824, .room = 16106127360, .context = 65536, .streams = 1, .peak = 15300820992, .headroom = 805306368 },
    .{ .gib = 16, .shared = true, .total = 17179869184, .reserve = 4294967296, .room = 12884901888, .context = 28672, .streams = 1, .peak = 12884901888, .headroom = 0 },
    .{ .gib = 24, .shared = false, .total = 25769803776, .reserve = 1073741824, .room = 24696061952, .context = 65536, .streams = 3, .peak = 24427626496, .headroom = 268435456 },
    .{ .gib = 24, .shared = true, .total = 25769803776, .reserve = 4294967296, .room = 21474836480, .context = 65536, .streams = 2, .peak = 19864223744, .headroom = 1610612736 },
    .{ .gib = 32, .shared = false, .total = 34359738368, .reserve = 1073741824, .room = 33285996544, .context = 65536, .streams = 4, .peak = 28991029248, .headroom = 4294967296 },
    .{ .gib = 32, .shared = true, .total = 34359738368, .reserve = 4294967296, .room = 30064771072, .context = 65536, .streams = 4, .peak = 28991029248, .headroom = 1073741824 },
    .{ .gib = 64, .shared = false, .total = 68719476736, .reserve = 2147483648, .room = 66571993088, .context = 65536, .streams = 12, .peak = 65498251264, .headroom = 1073741824 },
    .{ .gib = 64, .shared = true, .total = 68719476736, .reserve = 6871947673, .room = 61847529063, .context = 65536, .streams = 11, .peak = 60934848512, .headroom = 912680551 },
    .{ .gib = 128, .shared = false, .total = 137438953472, .reserve = 4294967296, .room = 133143986176, .context = 65536, .streams = 26, .peak = 129385889792, .headroom = 3758096384 },
    .{ .gib = 128, .shared = true, .total = 137438953472, .reserve = 13743895347, .room = 123695058125, .context = 65536, .streams = 24, .peak = 120259084288, .headroom = 3435973837 },
    .{ .gib = 192, .shared = false, .total = 206158430208, .reserve = 6442450944, .room = 199715979264, .context = 65536, .streams = 41, .peak = 197836931072, .headroom = 1879048192 },
    .{ .gib = 192, .shared = true, .total = 206158430208, .reserve = 20615843020, .room = 185542587188, .context = 65536, .streams = 38, .peak = 184146722816, .headroom = 1395864372 },
    .{ .gib = 512, .shared = false, .total = 549755813888, .reserve = 17179869184, .room = 532575944704, .context = 65536, .streams = 64, .peak = 302795194368, .headroom = 229780750336 },
    .{ .gib = 512, .shared = true, .total = 549755813888, .reserve = 54975581388, .room = 494780232500, .context = 65536, .streams = 64, .peak = 302795194368, .headroom = 191985038132 },
};

fn pool(shared: bool, total: u64) fit_domains.Domain {
    return if (shared) fit_domains.declared(.unified, .host_shared, total) else fit_domains.declared(.discrete, .card, total);
}

test "auto fit: A08 all 14 literal oracle cells through the fit contract, exact to the byte" {
    try std.testing.expectEqual(@as(usize, 14), oracle.len);
    for (oracle) |cell| {
        try std.testing.expectEqual(cell.gib * GiB, cell.total);
        const domains = [_]fit_domains.Domain{pool(cell.shared, cell.total)};
        const r = try decide(8 * GiB, &domains, .{});
        try std.testing.expectEqual(fit_receipt.Reason.fits, r.reason);
        try std.testing.expectEqual(@as(u8, 0), r.exit());
        try std.testing.expectEqual(cell.reserve, r.reserve());
        try std.testing.expectEqual(cell.room, r.usable);
        try std.testing.expectEqual(cell.context, r.context);
        try std.testing.expectEqual(cell.streams, r.streams);
        try std.testing.expectEqual(cell.peak, r.peaks.?.device_total);
        try std.testing.expectEqual(cell.headroom, r.remaining().?);
        try std.testing.expectEqual(8 * GiB, r.peaks.?.weights);
        try std.testing.expectEqual(GiB, r.peaks.?.scratch);
        try std.testing.expectEqual(GiB, r.peaks.?.cache);
    }
}

test "auto fit: A04 omitted context rescues 12288/1 on 16 GiB; 12544 is 16 MiB over; fixed 65536 refuses" {
    const domains = [_]fit_domains.Domain{pool(false, 16 * GiB)};
    const rescued = try decide(12 * GiB, &domains, .{});
    try std.testing.expectEqual(fit_receipt.Reason.fits, rescued.reason);
    try std.testing.expectEqual(@as(u32, 12288), rescued.context);
    try std.testing.expectEqual(@as(u32, 1), rescued.streams);
    try std.testing.expectEqual(15 * GiB, rescued.peaks.?.device_total);
    try std.testing.expectEqual(@as(u64, 0), rescued.remaining().?);
    try std.testing.expectEqual(@as(u64, 3489660928), rescued.default_shortfall);
    try std.testing.expect(rescued.fallback.context and rescued.fallback.concurrency and !rescued.fallback.cache);
    var prose: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer prose.deinit();
    try rescued.writeProse(&prose.writer);
    try std.testing.expectEqualStrings("Using this checkpoint unchanged, BF16 KV, context 12288 and 1 stream. The automatic 65536 window needs 3.25 GiB more. Reserve remains 1 GiB.\n", prose.written());

    const over = try decide(12 * GiB, &domains, .{ .context = 12544 });
    try std.testing.expectEqual(fit_receipt.Reason.fixed_constraint, over.reason);
    try std.testing.expectEqual(@as(u8, 1), over.exit());
    try std.testing.expectEqual(@as(u64, 16777216), over.shortfall);
    try std.testing.expectEqual(fit_receipt.Recommendation{ .context = 12288, .streams = 1, .changes_explicit = true }, over.recommendation.?);

    const fixed = try decide(12 * GiB, &domains, .{ .context = 65536 });
    try std.testing.expectEqual(fit_receipt.Reason.fixed_constraint, fixed.reason);
    try std.testing.expectEqual(@as(u32, 65536), fixed.context);
    try std.testing.expectEqual(@as(u64, 3489660928), fixed.shortfall);
    try std.testing.expectEqual(@as(u32, 12288), fixed.recommendation.?.context);
    prose.clearRetainingCapacity();
    try fixed.writeProse(&prose.writer);
    try std.testing.expectEqualStrings("No load attempted: fixed context 65536 needs 3.25 GiB more; retry with --context 12288.\n", prose.written());
    // the recommendation replans as an exact tuple: context 12288 named, one stream named
    const retried = try decide(12 * GiB, &domains, .{ .context = 12288, .parallel = "1", .parallel_named = true });
    try std.testing.expectEqual(fit_receipt.Reason.fits, retried.reason);
    try std.testing.expect(!retried.fallback.context and !retried.fallback.concurrency);
}

test "auto fit: A04 fixed parallel 2 stays 2 and the automatic context is re-solved around it" {
    const domains = [_]fit_domains.Domain{pool(false, 16 * GiB)};
    const two = try decide(12 * GiB, &domains, .{ .parallel = "2", .parallel_named = true });
    try std.testing.expectEqual(fit_receipt.Reason.fits, two.reason);
    try std.testing.expectEqual(@as(u32, 2), two.streams);
    try std.testing.expectEqual(@as(u32, 4096), two.context);
    try std.testing.expectEqual(15 * GiB, two.peaks.?.device_total);
    const both = try decide(12 * GiB, &domains, .{ .context = 65536, .parallel = "2", .parallel_named = true });
    try std.testing.expectEqual(fit_receipt.Reason.fixed_constraint, both.reason);
    try std.testing.expectEqual(@as(u32, 2), both.streams);
    try std.testing.expectEqual(15 * GiB / 2, both.shortfall);
    try std.testing.expectEqual(fit_receipt.Recommendation{ .context = 4096, .streams = 2, .changes_explicit = true }, both.recommendation.?);
    var prose: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer prose.deinit();
    try both.writeProse(&prose.writer);
    try std.testing.expectEqualStrings("No load attempted: fixed context 65536 with 2 fixed streams needs 7.5 GiB more; retry with --context 4096.\n", prose.written());
}

test "auto fit: equality fits, one byte less takes the next candidate, and a fixed oversize cache refuses" {
    var exact = pool(false, 16 * GiB);
    const at = [_]fit_domains.Domain{exact};
    try std.testing.expectEqual(@as(u32, 12288), (try decide(12 * GiB, &at, .{})).context);
    exact.available = exact.available.? - 1;
    const less = [_]fit_domains.Domain{exact};
    const next = try decide(12 * GiB, &less, .{});
    try std.testing.expectEqual(@as(u32, 12032), next.context);
    try std.testing.expectEqual(@as(u64, 16 * MiB - 1), next.remaining().?);
    const cache = try decide(12 * GiB, &at, .{ .prompt_cache_gib = 2.5 });
    try std.testing.expectEqual(fit_receipt.Reason.fixed_constraint, cache.reason);
    try std.testing.expect(cache.recommendation == null);
}

test "auto fit: a family load limit caps the room exactly and a larger one leaves the measured room" {
    const wide = [_]fit_domains.Domain{pool(false, 64 * GiB)};
    const room = try pool(false, 16 * GiB).usable();
    const placements = resident(12 * GiB);
    var fam = family(mockModel(12 * GiB), &placements);
    for ([_]u64{ room, room - 1, 80 * GiB }, [_]u32{ 12288, 12032, 65536 }) |most, context| {
        fam.load_limit = most;
        const r = contract.decide(.{ .identity = identity, .request = try request(.{}), .family = fam, .domains = &wide });
        try std.testing.expectEqual(fit_receipt.Reason.fits, r.reason);
        try std.testing.expectEqual(context, r.context);
        try std.testing.expectEqual(@min(most, try wide[0].usable()), r.usable);
    }
}

test "auto fit: an automatic cache shrinks to its floor before the omitted context does" {
    const domains = [_]fit_domains.Domain{pool(false, 16 * GiB)};
    var lim = limits;
    lim.cache_target = 2 * GiB;
    lim.cache_floor = 256 * MiB;
    const placements = resident(12 * GiB);
    const fam: contract.Family = .{ .name = "Mock", .limits = lim, .costs = .{ .model = mockModel(12 * GiB), .placements = &placements } };
    const r = contract.decide(.{ .identity = identity, .request = .{}, .family = fam, .domains = &domains });
    try std.testing.expectEqual(fit_receipt.Reason.fits, r.reason);
    try std.testing.expectEqual(@as(u32, 24576), r.context);
    try std.testing.expectEqual(256 * MiB, r.peaks.?.cache);
    try std.testing.expect(r.fallback.cache and r.fallback.context);
}

test "auto fit: weights alone, minimum service state and u64 overflow each refuse by name" {
    const domains = [_]fit_domains.Domain{pool(false, 16 * GiB)};
    const heavy = try decide(16 * GiB, &domains, .{});
    try std.testing.expectEqual(fit_receipt.Reason.weights, heavy.reason);
    try std.testing.expectEqual(GiB, heavy.shortfall);
    var lim = limits;
    lim.cache_target = 0;
    lim.cache_floor = 0;
    const placements = resident(14 * GiB);
    const floor = contract.decide(.{ .identity = identity, .request = .{}, .family = .{ .name = "Mock", .limits = lim, .costs = .{ .model = mockModel(14 * GiB), .placements = &placements } }, .domains = &domains });
    try std.testing.expectEqual(fit_receipt.Reason.minimum_service_state, floor.reason);
    try std.testing.expectEqual(@as(u32, 256), floor.context);
    try std.testing.expectEqual(@as(u32, 1), floor.streams);
    try std.testing.expectEqual(@as(u64, 256 * MiB + 16 * MiB), floor.shortfall);
    var huge = mockModel(8 * GiB);
    huge.kv.stream_token_bytes = std.math.maxInt(u64) / 2;
    const small = resident(8 * GiB);
    const overflow = contract.decide(.{ .identity = identity, .request = try request(.{}), .family = family(huge, &small), .domains = &domains });
    try std.testing.expectEqual(fit_receipt.Reason.invalid_checkpoint, overflow.reason);
    try std.testing.expectEqualStrings("MemoryAccountingOverflow", overflow.detail);
    try std.testing.expectEqual(@as(u8, 2), overflow.exit());
}

const Bumpy = struct {
    /// Fits only at 40960 and at 1024 or below: a bisection over 256..65536 tests 32896 first and never sees 40960.
    fn device(_: *const anyopaque, context: u32, _: u32) error{MemoryAccountingOverflow}!u64 {
        return if (context == 40960 or context <= 1024) 0 else 1 << 40;
    }
};

test "auto fit: a nonmonotone family cost picks the greatest fitting context by bounded enumeration" {
    const domains = [_]fit_domains.Domain{pool(false, 128 * GiB)};
    var model = mockModel(8 * GiB);
    model.extra = .{ .id = @splat(3), .ctx = undefined, .device = Bumpy.device };
    const placements = resident(8 * GiB);
    const r = contract.decide(.{ .identity = identity, .request = try request(.{}), .family = family(model, &placements), .domains = &domains });
    try std.testing.expectEqual(fit_receipt.Reason.fits, r.reason);
    try std.testing.expectEqual(@as(u32, 40960), r.context);
    try std.testing.expect(r.streams > 1);
}

test "auto fit: canonical JSON is byte-identical for one snapshot and keeps the time out of the policy identity" {
    const domains = [_]fit_domains.Domain{pool(false, 16 * GiB)};
    var first = try decide(12 * GiB, &domains, .{});
    first.measured_at_ns = 11;
    const again = first;
    var later = first;
    later.measured_at_ns = 12;
    const a = std.testing.allocator;
    var one: std.Io.Writer.Allocating = .init(a);
    defer one.deinit();
    var two: std.Io.Writer.Allocating = .init(a);
    defer two.deinit();
    try first.writeJson(a, &one.writer);
    try again.writeJson(a, &two.writer);
    try std.testing.expectEqualStrings(one.written(), two.written());
    try std.testing.expectEqual(try first.policyIdentity(a), try later.policyIdentity(a));
    two.clearRetainingCapacity();
    try later.writeJson(a, &two.writer);
    try std.testing.expect(!std.mem.eql(u8, one.written(), two.written()));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, one.written(), .{});
    defer parsed.deinit();
    const policy = parsed.value.object.get("policy").?.object;
    try std.testing.expectEqual(@as(i64, 16106127360), policy.get("usable").?.integer);
    try std.testing.expectEqual(@as(i64, 3489660928), policy.get("default_shortfall").?.integer);
    try std.testing.expect(!policy.get("physical_device_fit_established").?.bool);
    try std.testing.expect(policy.get("checkpoint_unchanged").?.bool);
    try std.testing.expectEqualStrings("fixed", policy.get("request").?.object.get("cache").?.string);
    try std.testing.expectEqualStrings("omitted", policy.get("request").?.object.get("context").?.string);
}

test {
    _ = @import("fit_domains_test.zig");
}
