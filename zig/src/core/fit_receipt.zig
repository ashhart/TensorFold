//! The fit's immutable receipt: canonical JSON with exact bytes, a plain-English line with rounded GiB, an exit code.
const std = @import("std");
const plan = @import("low_memory_plan.zig");
const fit_request = @import("fit_request.zig");
const fit_domains = @import("fit_domains.zig");

pub const schema_version = 1;
pub const cost_model = "tensorfold-fit-v1";

/// Why the plan ends as it does; `exitCode` maps each to 0 (fits), 1 (priced, cannot fit) or 2 (cannot be priced).
pub const Reason = enum {
    fits,
    weights,
    fixed_constraint,
    minimum_service_state,
    usage,
    invalid_checkpoint,
    unsupported_format,
    unsupported_architecture,
    unpriced_component,
    measurement_unavailable,
};

pub fn exitCode(r: Reason) u8 {
    return switch (r) {
        .fits => 0,
        .weights, .fixed_constraint, .minimum_service_state => 1,
        else => 2,
    };
}

pub const Components = struct {
    weights: u64,
    expert_cache: u64,
    kv: u64,
    recurrent: u64,
    drafter: u64,
    scratch: u64,
    cache: u64,
    device_total: u64,
    host_total: u64,

    pub fn of(p: plan.Peaks) Components {
        return .{
            .weights = p.device_weights,
            .expert_cache = p.device_expert_cache,
            .kv = p.kv_device,
            .recurrent = p.recurrent_device,
            .drafter = p.draft_device,
            .scratch = p.scratch_device,
            .cache = p.prompt_cache_device,
            .device_total = p.device_total,
            .host_total = p.host_total,
        };
    }
};

/// A replanned, fitting tuple for the same checkpoint; `changes_explicit` when it moves a value the user named.
pub const Recommendation = struct { context: u32, streams: u32, changes_explicit: bool };

pub const Identity = struct {
    checkpoint: [32]u8,
    format: []const u8,
    family: []const u8,
    backend: []const u8,
    architecture: []const u8,
    ranks: u32 = 1,
};

pub const Receipt = struct {
    reason: Reason,
    detail: []const u8 = "",
    identity: Identity,
    request: fit_request.FitRequest,
    domains: []const fit_domains.Domain = &.{},
    limiting: ?u32 = null,
    default_context: u32 = 0,
    context: u32 = 0,
    streams: u32 = 0,
    peaks: ?Components = null,
    usable: u64 = 0,
    shortfall: u64 = 0,
    default_shortfall: u64 = 0, // what the automatic window lacked when the plan chose a smaller one
    fallback: plan.Fallback = .{ .placement = false, .context = false, .concurrency = false, .drafter = false },
    placement: []const u8 = "",
    recommendation: ?Recommendation = null,
    warnings: []const []const u8 = &.{},
    measured_at_ns: u64 = 0, // the snapshot's time: in the snapshot identity, never in the policy identity

    pub fn exit(r: Receipt) u8 {
        return exitCode(r.reason);
    }

    pub fn reserve(r: Receipt) u64 {
        return if (r.limiting) |i| r.domains[i].reserve else 0;
    }

    pub fn remaining(r: Receipt) ?u64 {
        const p = r.peaks orelse return null;
        return if (r.reason == .fits) r.usable - p.device_total else null;
    }

    /// The stable policy and candidate fields, in a fixed order; identical inputs give identical bytes.
    pub fn writePolicy(r: Receipt, w: *std.Io.Writer) !void {
        try std.json.Stringify.value(.{
            .reason = @tagName(r.reason),
            .exit_code = r.exit(),
            .detail = r.detail,
            .checkpoint = std.fmt.bytesToHex(r.identity.checkpoint, .lower),
            .format = r.identity.format,
            .family = r.identity.family,
            .backend = r.identity.backend,
            .architecture = r.identity.architecture,
            .ranks = r.identity.ranks,
            .request = fit_request.describe(r.request),
            .domains = r.domains,
            .limiting_domain = r.limiting,
            .default_context = r.default_context,
            .context = r.context,
            .streams = r.streams,
            .kv = @tagName(r.request.precision.kv),
            .checkpoint_unchanged = true,
            .placement = r.placement,
            .peaks = r.peaks,
            .usable = r.usable,
            .reserve = r.reserve(),
            .remaining = r.remaining(),
            .shortfall = r.shortfall,
            .default_shortfall = r.default_shortfall,
            .fallback = r.fallback,
            .recommendation = r.recommendation,
            .warnings = r.warnings,
            .physical_device_fit_established = false,
        }, .{}, w);
    }

    pub fn policyIdentity(r: Receipt, a: std.mem.Allocator) ![32]u8 {
        var policy: std.Io.Writer.Allocating = .init(a);
        defer policy.deinit();
        try r.writePolicy(&policy.writer);
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(cost_model);
        h.update(policy.written());
        return h.finalResult();
    }

    /// Canonical JSON: the policy, its identity, then the snapshot (time and snapshot identity) kept apart.
    pub fn writeJson(r: Receipt, a: std.mem.Allocator, w: *std.Io.Writer) !void {
        var policy: std.Io.Writer.Allocating = .init(a);
        defer policy.deinit();
        try r.writePolicy(&policy.writer);
        const id = try r.policyIdentity(a);
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(&id);
        var stamp: [8]u8 = undefined;
        std.mem.writeInt(u64, &stamp, r.measured_at_ns, .little);
        h.update(&stamp);
        try w.print("{{\"schema\":{d},\"cost_model\":\"{s}\",\"policy\":{s},\"policy_identity\":\"{s}\",", .{ schema_version, cost_model, policy.written(), std.fmt.bytesToHex(id, .lower) });
        try w.print("\"snapshot\":{{\"measured_at_ns\":{d},\"identity\":\"{s}\"}}}}\n", .{ r.measured_at_ns, std.fmt.bytesToHex(h.finalResult(), .lower) });
    }

    /// One plain-English paragraph; byte counts round to hundredths of a GiB here only.
    pub fn writeProse(r: Receipt, w: *std.Io.Writer) !void {
        const kv = if (r.request.precision.kv == .bf16) "BF16" else "FP8";
        switch (r.reason) {
            .fits => {
                try w.print("Using this checkpoint unchanged, {s} KV, context {d} and {d} stream{s}.", .{ kv, r.context, r.streams, plural(r.streams) });
                if (r.fallback.context and r.default_shortfall > 0)
                    try w.print(" The automatic {d} window needs {f} GiB more.", .{ r.default_context, Gib{ .bytes = r.default_shortfall } });
                try w.print(" Reserve remains {f} GiB.", .{Gib{ .bytes = r.reserve() }});
            },
            .weights => try w.print("No load attempted: the weights alone need {f} GiB more than the {f} GiB this device may use.", .{ Gib{ .bytes = r.shortfall }, Gib{ .bytes = r.usable } }),
            .minimum_service_state => try w.print("No load attempted: even context {d} with {d} stream{s} needs {f} GiB more.", .{ r.context, r.streams, plural(r.streams), Gib{ .bytes = r.shortfall } }),
            .fixed_constraint => {
                try w.print("No load attempted: ", .{});
                try fixedNames(r, w);
                try w.print(" needs {f} GiB more", .{Gib{ .bytes = r.shortfall }});
                if (r.recommendation) |rec| {
                    try w.print("; retry with --context {d}", .{rec.context});
                    if (r.request.lanes.provenance == .fixed and rec.streams != r.request.lanes.value) try w.print(" --parallel {d}", .{rec.streams});
                } else try w.print("; no smaller setting of this checkpoint fits", .{});
                try w.writeByte('.');
            },
            else => try w.print("Not planned ({s}): {s}.", .{ @tagName(r.reason), r.detail }),
        }
        try w.writeByte('\n');
    }
};

fn fixedNames(r: Receipt, w: *std.Io.Writer) !void {
    var any = false;
    if (r.request.context != .omitted) {
        try w.print("fixed context {d}", .{r.context});
        any = true;
    }
    if (r.request.lanes.provenance == .fixed) {
        try w.print("{s}{d} fixed stream{s}", .{ if (any) " with " else "", r.streams, plural(r.streams) });
        any = true;
    }
    if (!any and r.request.cache.provenance == .fixed) try w.print("a fixed {f} GiB cache", .{Gib{ .bytes = r.request.cache.bytes }});
}

fn plural(n: u32) []const u8 {
    return if (n == 1) "" else "s";
}

/// Bytes as GiB rounded to hundredths, without trailing zeros: 3.25, 0.5, 1.
pub const Gib = struct {
    bytes: u64,

    pub fn format(g: Gib, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const hundredths: u128 = (@as(u128, g.bytes) * 100 + fit_domains.GiB / 2) / fit_domains.GiB;
        const whole = hundredths / 100;
        const frac = hundredths % 100;
        if (frac == 0) return w.print("{d}", .{whole});
        if (frac % 10 == 0) return w.print("{d}.{d}", .{ whole, frac / 10 });
        return w.print("{d}.{d:0>2}", .{ whole, frac });
    }
};
