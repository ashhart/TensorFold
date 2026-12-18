//! The fit contract: one request, a family's limits and priced costs and the measured domains give one receipt.
const std = @import("std");
const plan = @import("low_memory_plan.zig");
const fit_request = @import("fit_request.zig");
const fit_domains = @import("fit_domains.zig");
const fit_receipt = @import("fit_receipt.zig");
const Receipt = fit_receipt.Receipt;

/// A family's priced costs for one checkpoint, placements in its approved order; a name in `unpriced` blocks a claim.
pub const Costs = struct {
    model: plan.Model,
    placements: []const plan.Placement,
    unpriced: []const []const u8 = &.{},
};

pub const Family = struct {
    name: []const u8,
    limits: fit_request.Limits,
    costs: ?Costs, // null: no priced adapter yet, and `missing` names what is unpriced
    missing: []const u8 = "",
    load_limit: ?u64 = null, // the family's own load ceiling less its margin: the device room is capped there
};

/// A family without priced costs: `missing` names the allocation only a load knows today.
pub fn unpriced(name: []const u8, trained: ?u32, missing: []const u8) Family {
    const context = trained orelse 1;
    return .{ .name = name, .limits = .{ .trained_context = context, .default_context = context, .max_streams = 1 }, .costs = null, .missing = missing };
}

/// The unpriced family `table` (model type, name, missing allocation) lists for `model_type`, else null.
pub fn named(table: []const [3][]const u8, model_type: []const u8, trained: ?u32) ?Family {
    for (table) |row| if (std.mem.eql(u8, row[0], model_type)) return unpriced(row[1], trained, row[2]);
    return null;
}

/// A refusal found before pricing: a bad checkpoint, an unsupported format or device architecture.
pub const Blocked = struct { reason: fit_receipt.Reason, detail: []const u8 };

/// What a backend adapter measured without loading, or the typed reason it could not; `fit` and `serve` take the same.
pub const Measured = struct {
    backend: []const u8,
    architecture: []const u8 = "",
    domains: []const fit_domains.Domain = &.{},
    blocked: ?Blocked = null,
    measured_at_ns: u64 = 0,
};

pub const Inputs = struct {
    identity: fit_receipt.Identity,
    request: fit_request.FitRequest,
    blocked: ?Blocked = null,
    unmeasured: ?Blocked = null, // an adapter that cannot count free bytes: named after family, pricing and usage
    family: ?Family,
    domains: []const fit_domains.Domain = &.{},
    measured_at_ns: u64 = 0,
    warnings: []const []const u8 = &.{},
};

/// The receipt; typed reasons come before capacity, so an unsupported device never reads as out of memory.
pub fn decide(in: Inputs) Receipt {
    var r: Receipt = .{ .reason = .fits, .identity = in.identity, .request = in.request, .domains = in.domains, .measured_at_ns = in.measured_at_ns, .warnings = in.warnings };
    if (in.blocked) |b| return stop(r, b.reason, b.detail);
    const family = in.family orelse return stop(r, .unsupported_architecture, "no family adapter serves this checkpoint");
    r.identity.family = family.name;
    const costs = family.costs orelse return stop(r, .unpriced_component, family.missing);
    if (costs.unpriced.len != 0) return stop(r, .unpriced_component, costs.unpriced[0]);
    const request = fit_request.resolve(in.request, family.limits) catch |e| return stop(r, .usage, @errorName(e));
    r.default_context = request.context;
    if (in.unmeasured) |u| return stop(r, u.reason, u.detail);
    const at = fit_domains.limiting(in.domains) catch |e| return stop(r, .measurement_unavailable, @errorName(e));
    r.limiting = @intCast(at);
    var limits = measuredLimits(in.domains, at) catch |e| return stop(r, .measurement_unavailable, @errorName(e));
    if (family.load_limit) |most| limits.device = capped(limits.device, most);
    r.usable = limits.device.usable() catch unreachable;
    var model = costs.model;
    model.max_context = family.limits.trained_context;
    model.max_streams = family.limits.max_streams;
    const placements = if (in.request.residency.provenance == .fixed) costs.placements[0..@min(1, costs.placements.len)] else costs.placements;
    const s: Search = .{ .limits = limits, .model = model, .placements = placements };
    const d = s.run(request) catch |e| return stop(r, .invalid_checkpoint, @errorName(e));
    switch (d) {
        .admitted => |p| {
            r.context = p.context;
            r.streams = p.streams;
            r.peaks = fit_receipt.Components.of(p.peaks);
            r.fallback = p.fallback;
            r.placement = p.placement.name;
            if (p.fallback.context) r.default_shortfall = s.shortfall(request, request.context);
            return r;
        },
        .refused => |f| {
            r.context = f.context;
            r.streams = f.streams;
            r.peaks = fit_receipt.Components.of(f.peaks);
            r.placement = f.placement.name;
            r.shortfall = tierShortfall(f);
            r.detail = @tagName(f.reason);
            if (weightsAlone(placements, r.usable)) |lack| {
                r.reason = .weights;
                r.shortfall = lack;
                return r;
            }
            if (!request.exact_context and !request.fixed_streams and request.prompt_cache_floor != null) {
                r.reason = .minimum_service_state;
                return r;
            }
            r.reason = .fixed_constraint;
            r.recommendation = s.recommend(request);
            return r;
        },
    }
}

fn stop(r: Receipt, reason: fit_receipt.Reason, detail: []const u8) Receipt {
    var out = r;
    out.reason = reason;
    out.detail = detail;
    return out;
}

const Search = struct {
    limits: plan.MeasuredLimits,
    model: plan.Model,
    placements: []const plan.Placement,

    fn run(s: Search, request: plan.Request) !plan.Decision {
        if (s.placements.len == 0) return error.BadPlacementCount;
        return plan.choose(.measured, s.limits, s.model, s.placements, request);
    }

    /// What `context` alone lacks at one stream and the smallest allowed cache; 0 when it fits.
    fn shortfall(s: Search, request: plan.Request, context: u32) u64 {
        var one = request;
        one.context = context;
        one.exact_context = true;
        one.streams = 1;
        one.fixed_streams = true;
        const d = s.run(one) catch return 0;
        return if (d == .refused) tierShortfall(d.refused) else 0;
    }

    /// The same checkpoint at a smaller named context (then streams), kept only when that exact tuple replans to fit.
    fn recommend(s: Search, request: plan.Request) ?fit_receipt.Recommendation {
        var relaxed = request;
        relaxed.exact_context = false;
        for (0..2) |pass| {
            if (pass == 1) relaxed.fixed_streams = false;
            const d = s.run(relaxed) catch return null;
            if (d != .admitted) continue;
            var exact = request;
            exact.context = d.admitted.context;
            exact.exact_context = true;
            exact.streams = d.admitted.streams;
            exact.fixed_streams = true;
            exact.min_context = @min(exact.min_context, exact.context);
            const check = s.run(exact) catch return null;
            if (check != .admitted) return null;
            return .{ .context = d.admitted.context, .streams = d.admitted.streams, .changes_explicit = true };
        }
        return null;
    }
};

fn tierShortfall(f: plan.Refusal) u64 {
    const m = f.measured;
    return switch (f.reason) {
        .device_capacity => f.peaks.device_total -| (m.device.usable() catch 0),
        .host_tier_capacity => f.peaks.host_total -| (m.host.usable() catch 0),
        .ssd_tier_capacity => f.peaks.ssd_total -| (m.ssd.usable() catch 0),
        else => 0,
    };
}

/// When every placement's device weights alone pass the room, what the smallest of them lacks.
fn weightsAlone(placements: []const plan.Placement, usable: u64) ?u64 {
    var least: ?u64 = null;
    for (placements) |p| least = @min(least orelse p.target.device, p.target.device);
    const w = least orelse return null;
    return if (w > usable) w - usable else null;
}

/// The device tier with its usable room at most `most`; the reserve stays as measured.
fn capped(t: plan.TierLimit, most: u64) plan.TierLimit {
    const room = t.usable() catch return t;
    return if (room > most) .{ .limit_bytes = most + t.reserve_bytes, .reserve_bytes = t.reserve_bytes } else t;
}

/// The limiting device domain, plus the first host and SSD domains on other pools: a unified host view adds no room.
fn measuredLimits(domains: []const fit_domains.Domain, at: usize) !plan.MeasuredLimits {
    var limits: plan.MeasuredLimits = .{ .device = try domains[at].tier() };
    for (domains) |d| if (d.physical != domains[at].physical) switch (d.kind) {
        .pinned_host, .pageable_host => if (limits.host.limit_bytes == 0) {
            limits.host = try d.tier();
        },
        .ssd => if (limits.ssd.limit_bytes == 0) {
            limits.ssd = try d.tier();
        },
        else => {},
    };
    return limits;
}

test {
    _ = @import("fit_test.zig");
}
