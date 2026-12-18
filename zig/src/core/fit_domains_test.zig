const std = @import("std");
const plan = @import("low_memory_plan.zig");
const fit_request = @import("fit_request.zig");
const fit_domains = @import("fit_domains.zig");
const fit_receipt = @import("fit_receipt.zig");
const contract = @import("fit_contract.zig");
const deployment = @import("deployment_fit.zig");
const bridge = @import("low_memory_plan_bridge.zig");

const GiB = fit_domains.GiB;
const MiB: u64 = 1 << 20;
const checkpoint: [32]u8 = @splat(7);
const identity: fit_receipt.Identity = .{ .checkpoint = checkpoint, .format = "safetensors", .family = "", .backend = "cuda", .architecture = "mock" };
const limits: fit_request.Limits = .{ .trained_context = 65536, .default_context = 65536, .max_streams = 64, .cache_target = GiB, .cache_floor = GiB };

fn model() plan.Model {
    return .{ .checkpoint = checkpoint, .weight_bytes = 8 * GiB, .max_context = 65536, .max_streams = 64, .kv = .{ .stream_bytes = 256 * MiB, .stream_token_bytes = 65536 }, .scratch = .{ .fixed_bytes = GiB } };
}

const resident = [_]plan.Placement{.{ .name = "resident", .checkpoint = checkpoint, .target = .{ .device = 8 * GiB } }};

fn decide(domains: []const fit_domains.Domain, request: fit_request.FitRequest, lim: fit_request.Limits, placements: []const plan.Placement) fit_receipt.Receipt {
    return contract.decide(.{ .identity = identity, .request = request, .family = .{ .name = "Mock", .limits = lim, .costs = .{ .model = model(), .placements = placements } }, .domains = domains });
}

test "auto fit: A09 a 24/16 GiB rank pair plans at the 16 GiB rank, not their sum" {
    var small = fit_domains.declared(.discrete, .card, 16 * GiB);
    small.rank = 1;
    small.physical = 1;
    const ranks = [_]fit_domains.Domain{ fit_domains.declared(.discrete, .card, 24 * GiB), small };
    const r = decide(&ranks, .{}, limits, &resident);
    try std.testing.expectEqual(fit_receipt.Reason.fits, r.reason);
    try std.testing.expectEqual(@as(?u32, 1), r.limiting);
    try std.testing.expectEqual(@as(u64, 16106127360), r.usable);
    try std.testing.expectEqual(@as(u32, 65536), r.context);
    try std.testing.expectEqual(@as(u32, 1), r.streams);
}

test "auto fit: A09 unknown free bytes stay unknown and host RAM never adds to a discrete card" {
    const unknown = [_]fit_domains.Domain{.{ .kind = .discrete, .total = 16 * GiB, .available = null, .reserve = GiB, .policy = .card }};
    const r = decide(&unknown, .{}, limits, &resident);
    try std.testing.expectEqual(fit_receipt.Reason.measurement_unavailable, r.reason);
    try std.testing.expectEqual(@as(u8, 2), r.exit());
    try std.testing.expect(r.peaks == null);
    var host = fit_domains.declared(.pageable_host, .host_shared, 64 * GiB);
    host.physical = 1;
    const split = [_]fit_domains.Domain{ fit_domains.declared(.discrete, .card, 16 * GiB), host };
    const card = decide(&split, .{}, limits, &resident);
    try std.testing.expectEqual(@as(u64, 16106127360), card.usable);
    try std.testing.expectEqual(@as(u32, 1), card.streams);
}

test "auto fit: A09 two distinct 8 GiB allocations overfill a unified 16 GiB pool; two aliases of one charge once" {
    var host_view = fit_domains.declared(.pageable_host, .host_shared, 16 * GiB);
    host_view.physical = 0;
    const pool = [_]fit_domains.Domain{ fit_domains.declared(.unified, .host_shared, 16 * GiB), host_view };
    const distinct = [_]fit_domains.Charge{ .{ .domain = 0, .backing = 1, .bytes = 8 * GiB }, .{ .domain = 1, .backing = 2, .bytes = 8 * GiB } };
    const over = (try fit_domains.check(&pool, &distinct)).?;
    try std.testing.expectEqual(@as(u64, 16 * GiB), over.charged);
    try std.testing.expectEqual(@as(u64, 12 * GiB), over.usable);
    const aliases = [_]fit_domains.Charge{ .{ .domain = 0, .backing = 1, .bytes = 8 * GiB }, .{ .domain = 1, .backing = 1, .bytes = 8 * GiB } };
    try std.testing.expect(try fit_domains.check(&pool, &aliases) == null);
    try std.testing.expectError(error.BadCharge, fit_domains.check(&pool, &.{.{ .domain = 2, .backing = 1, .bytes = 1 }}));
    // the unified pool's host view adds no room: a placement with host weights finds no host tier
    const split = [_]plan.Placement{.{ .name = "split", .checkpoint = checkpoint, .target = .{ .device = 7 * GiB, .host = GiB } }};
    const r = decide(&pool, .{}, limits, &split);
    try std.testing.expectEqual(fit_receipt.Reason.minimum_service_state, r.reason);
    try std.testing.expectEqualStrings("host_tier_capacity", r.detail);
}

test "auto fit: A07 an unsupported architecture or unpriced family is named before any capacity" {
    const roomy = [_]fit_domains.Domain{fit_domains.declared(.discrete, .card, 192 * GiB)};
    const cdna3 = contract.decide(.{ .identity = identity, .request = .{}, .blocked = .{ .reason = .unsupported_architecture, .detail = "gfx942" }, .family = .{ .name = "Mock", .limits = limits, .costs = .{ .model = model(), .placements = &resident } }, .domains = &roomy });
    try std.testing.expectEqual(fit_receipt.Reason.unsupported_architecture, cdna3.reason);
    try std.testing.expectEqual(@as(u8, 2), cdna3.exit());
    try std.testing.expect(cdna3.peaks == null);
    const unpriced = contract.decide(.{ .identity = identity, .request = .{}, .family = .{ .name = "Mock", .limits = limits, .costs = null, .missing = "kv_cache" }, .domains = &roomy });
    try std.testing.expectEqual(fit_receipt.Reason.unpriced_component, unpriced.reason);
    try std.testing.expectEqualStrings("kv_cache", unpriced.detail);
    const blind: contract.Blocked = .{ .reason = .measurement_unavailable, .detail = "no context" };
    const priced = contract.decide(.{ .identity = identity, .request = .{}, .unmeasured = blind, .family = .{ .name = "Mock", .limits = limits, .costs = .{ .model = model(), .placements = &resident } }, .domains = &roomy });
    try std.testing.expectEqual(fit_receipt.Reason.measurement_unavailable, priced.reason);
    try std.testing.expectEqualStrings("Mock", priced.identity.family);
    const both = contract.decide(.{ .identity = identity, .request = .{}, .unmeasured = blind, .family = .{ .name = "Mock", .limits = limits, .costs = null, .missing = "kv_cache" } });
    try std.testing.expectEqual(fit_receipt.Reason.unpriced_component, both.reason);
}

test "auto fit: A10 every omitted, auto and fixed flag reaches the planner and fixed values come back unchanged" {
    const roomy = [_]fit_domains.Domain{fit_domains.declared(.discrete, .card, 128 * GiB)};
    const parallel_cases = [_]struct { []const u8, bool, fit_request.Provenance }{
        .{ "auto", false, .omitted },  .{ "auto", true, .auto }, .{ "0", true, .auto },
        .{ "unlimited", true, .auto }, .{ "3", true, .fixed },
    };
    var cases: usize = 0;
    for ([_]?i64{ null, 32768, 0 }) |context| for (parallel_cases) |lanes| {
        for ([_]?f64{ null, 1 }) |cache| for ([_]?[]const u8{ null, "bf16", "fp8" }) |kv| {
            const flags: fit_request.Flags = .{ .context = context, .parallel = lanes[0], .parallel_named = lanes[1], .prompt_cache_gib = cache, .kv_cache = kv };
            const req = try fit_request.fromFlags(flags);
            try std.testing.expectEqual(lanes[2], req.lanes.provenance);
            const r = decide(&roomy, req, limits, &resident);
            cases += 1;
            const named = fit_request.describe(r.request);
            try std.testing.expectEqual(if (context == null) fit_request.Provenance.omitted else fit_request.Provenance.fixed, named.context);
            try std.testing.expectEqual(lanes[2], named.lanes);
            try std.testing.expectEqual(if (cache == null) fit_request.Provenance.omitted else fit_request.Provenance.fixed, named.cache);
            if (kv != null and kv.?[1] == 'p') {
                try std.testing.expectEqual(fit_receipt.Reason.usage, r.reason);
                try std.testing.expectEqualStrings("UnsupportedKv", r.detail);
                continue;
            }
            try std.testing.expectEqual(fit_receipt.Reason.fits, r.reason);
            try std.testing.expectEqual(fit_request.Kv.bf16, r.request.precision.kv);
            try std.testing.expectEqual(@as(u32, if ((context orelse -1) == 32768) 32768 else 65536), r.context);
            if (lanes[2] == .fixed) try std.testing.expectEqual(@as(u32, 3), r.streams) else try std.testing.expect(r.streams > 3);
        };
    };
    try std.testing.expectEqual(@as(usize, 90), cases);
    var fp8 = limits;
    fp8.fp8_kv = true;
    try std.testing.expectEqual(fit_request.Kv.fp8, decide(&roomy, try fit_request.fromFlags(.{ .kv_cache = "fp8" }), fp8, &resident).request.precision.kv);
}

test "auto fit: A10 malformed flags, a past-window context and Qwen27's zero context keep their named refusals" {
    try std.testing.expectError(error.BadContext, fit_request.fromFlags(.{ .context = -1 }));
    for ([_][]const u8{ "", "abc", "-1", "many" }) |text|
        try std.testing.expectError(error.BadParallel, fit_request.fromFlags(.{ .parallel = text, .parallel_named = true }));
    try std.testing.expectError(error.BadCache, fit_request.fromFlags(.{ .prompt_cache_gib = std.math.nan(f64) }));
    try std.testing.expectError(error.BadCache, fit_request.fromFlags(.{ .prompt_cache_gib = -1 }));
    try std.testing.expectError(error.BadPrecision, fit_request.fromFlags(.{ .kv_cache = "int4" }));
    try std.testing.expectEqual(fit_request.Context.trained, (try fit_request.fromFlags(.{ .context = 0 })).context);
    const roomy = [_]fit_domains.Domain{fit_domains.declared(.discrete, .card, 128 * GiB)};
    var qwen27 = limits;
    qwen27.zero_context_refused = true;
    const zero = decide(&roomy, .{ .context = .trained }, qwen27, &resident);
    try std.testing.expectEqual(fit_receipt.Reason.usage, zero.reason);
    try std.testing.expectEqualStrings("ZeroContextRefused", zero.detail);
    const past = decide(&roomy, .{ .context = .{ .fixed = 65537 } }, limits, &resident);
    try std.testing.expectEqualStrings("PastTrainedContext", past.detail);
    const many = decide(&roomy, .{ .lanes = .{ .provenance = .fixed, .value = 65 } }, limits, &resident);
    try std.testing.expectEqualStrings("TooManyLanes", many.detail);
}

const df_model: deployment.Model = .{ .checkpoint = checkpoint, .max_context = 4096, .max_streams = 8, .stream_fixed = 10, .stream_token = 2 };

test "auto fit: the deployment_fit bridge answers deployment_fit's own cases through low_memory_plan.choose" {
    var placements = [_]deployment.Placement{
        .{ .name = "resident", .checkpoint = checkpoint, .resident = 6000, .scratch = 500 },
        .{ .name = "ssd", .checkpoint = checkpoint, .resident = 3500, .scratch = 500, .expert_pool = 300, .source_disk = 4000 },
    };
    const hosts = [_]deployment.Host{
        .{ .memory_limit = 8000, .memory_reserve = 500, .disk_free = 5000, .disk_floor = 500 },
        .{ .memory_limit = 5000, .memory_reserve = 100 },
        .{ .memory_limit = 9000, .memory_reserve = 100, .disk_free = 100, .disk_floor = 500 },
        .{ .memory_limit = 4100, .memory_reserve = 100, .disk_free = 4600, .disk_floor = 500 },
    };
    const requests = [_]deployment.Request{
        .{ .context = 512, .streams = 2, .exact_context = true, .fixed_streams = true },
        .{ .context = 1024, .streams = 4 },
        .{ .context = 768, .streams = 4, .exact_context = true },
        .{ .context = 4096, .streams = 8, .prompt_cache = 200 },
        .{ .context = 1024, .streams = 2, .fixed_streams = true },
    };
    var compared: usize = 0;
    for (0..2) |unavailable| {
        placements[1].available = unavailable == 0;
        for (hosts) |host| for (requests) |request| {
            const want = deployment.fit(host, df_model, &placements, request);
            const got = bridge.fit(host, df_model, &placements, request);
            compared += 1;
            if (want) |w| {
                const g = try got;
                try std.testing.expectEqualStrings(w.placement.name, g.placement.name);
                try std.testing.expectEqual(w.context, g.context);
                try std.testing.expectEqual(w.streams, g.streams);
                try std.testing.expectEqual(w.memory_used, g.memory_used);
                try std.testing.expectEqual(w.memory_headroom, g.memory_headroom);
                try std.testing.expectEqual(w.full_service, g.full_service);
            } else |e| try std.testing.expectError(e, got);
        };
    }
    try std.testing.expectEqual(@as(usize, 40), compared);
}
