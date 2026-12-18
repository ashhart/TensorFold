//! Apply one fitting receipt to startup arguments atomically; unsupported placement never becomes a guessed flag.
const std = @import("std");
const core = @import("core");
const fit = @import("fit.zig");

pub const Error = error{ Refused, StaleRequest, InvalidPlan, UnsupportedPlacement, InexactCache };

/// Every allocation precedes publication; an error leaves all arguments unchanged, including explicit overrides.
pub fn apply(a: std.mem.Allocator, args: anytype, r: core.fit_receipt.Receipt) (Error || std.mem.Allocator.Error)!void {
    if (!args.auto_fit) return;
    if (r.reason != .fits) return error.Refused;
    const request = core.fit_request.fromFlags(fit.serveFlags(args.*)) catch return error.StaleRequest;
    if (!std.meta.eql(request, r.request)) return error.StaleRequest;
    const peaks = r.peaks orelse return error.InvalidPlan;
    if (r.context == 0 or r.streams == 0 or peaks.device_total > r.usable) return error.InvalidPlan;
    if (!std.mem.eql(u8, r.placement, "resident")) return error.UnsupportedPlacement;
    if (request.residency.provenance == .fixed) return error.UnsupportedPlacement;
    switch (request.context) {
        .fixed => |n| if (n != r.context) return error.InvalidPlan,
        .trained => if (r.context != r.default_context) return error.InvalidPlan,
        .omitted => {},
    }
    if (request.lanes.provenance == .fixed and request.lanes.value != r.streams) return error.InvalidPlan;
    if (request.cache.provenance == .fixed and request.cache.bytes != peaks.cache) return error.InvalidPlan;
    // A cache flag is f64 GiB; refuse a byte count that cannot survive that representation exactly.
    if (peaks.cache > (1 << 53)) return error.InexactCache;
    const gib = @as(f64, @floatFromInt(peaks.cache)) / 0x1p30;
    if (@as(u64, @intFromFloat(gib * 0x1p30)) != peaks.cache) return error.InexactCache;
    const parallel = if (request.lanes.provenance == .fixed) args.parallel else try std.fmt.allocPrint(a, "{d}", .{r.streams});
    var next = args.*;
    if (request.context == .omitted) next.context = r.context;
    next.parallel = parallel;
    next.parallel_named = true; // admission must not reinterpret a measured stream count as `auto`.
    if (request.cache.provenance != .fixed) next.prompt_cache_gib = gib;
    // The request preserves checkpoint quantization and explicit KV precision; no automatic lossy conversion.
    args.* = next;
}

/// Allocation failures have one stable, bounded startup diagnostic, without a second allocation to explain them.
pub fn failure(e: anyerror) []const u8 {
    return switch (e) {
        error.OutOfMemory => "--auto-fit: out of host memory while preparing startup; no model load attempted",
        error.UnsupportedPlacement => "--auto-fit: this executor has no priced mapping for the requested weight placement",
        error.InexactCache => "--auto-fit: planned cache bytes cannot be represented exactly by --prompt-cache-gib",
        error.StaleRequest => "--auto-fit: startup settings changed after planning; no model load attempted",
        error.InvalidPlan => "--auto-fit: incomplete or inconsistent startup plan; no model load attempted",
        else => "--auto-fit: planning failed; no model load attempted",
    };
}

test {
    _ = @import("fit_runtime_test.zig");
}
