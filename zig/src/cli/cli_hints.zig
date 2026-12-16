//! Bridge wiring `refusal_hints.zig` actionable diagnostics into CLI refusal and error paths.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const core = @import("core");
const refusal_hints = @import("refusal_hints.zig");
const sys = @import("sys");

/// Maps the current compilation target OS to a `refusal_hints.OsKind`.
pub fn currentOs() refusal_hints.OsKind {
    return switch (builtin.os.tag) {
        .macos => .macos,
        .linux => .linux,
        .windows => .windows,
        else => .other,
    };
}

/// Builds a `refusal_hints.Context` from probed host hardware and user model arguments.
pub fn contextFromMachine(mc: *const sys.machine.Machine, model_id: []const u8, requested_context: u32) refusal_hints.Context {
    const backend: refusal_hints.Backend = switch (mc.backend) {
        .metal => .metal,
        .cuda => .cuda,
        .none => .cpu,
    };
    const locator: refusal_hints.LocatorKind = if (model_id.len == 0)
        .unknown
    else if (refusal_hints.isHubRepoId(model_id))
        .hub_repo
    else
        .local_path;
    const budget_bytes = if (mc.gpu_limit > 0) mc.gpu_limit else mc.memory;
    return .{
        .backend = backend,
        .os = currentOs(),
        .model_id = model_id,
        .model_locator = locator,
        .memory_gib = budget_bytes / sys.machine.gib,
        .requested_context = requested_context,
    };
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Classifies raw engine, fit, and `run_cmd` refusal messages into a `refusal_hints.Category`.
pub fn classifyCliRefusal(msg: []const u8) ?refusal_hints.Category {
    if (refusal_hints.classifyMessage(msg)) |cat| return cat;
    if (containsIgnoreCase(msg, "gpu limit")) return .out_of_memory;
    if (containsIgnoreCase(msg, "no registered family serves")) return .unsupported_architecture;
    return null;
}

/// Appends a formatted actionable hint to `err_w` when `msg` maps to a known refusal category.
pub fn writeForMessage(a: Allocator, err_w: *std.Io.Writer, msg: []const u8, ctx: refusal_hints.Context) !bool {
    const cat = classifyCliRefusal(msg) orelse return false;
    var hint = try refusal_hints.build(a, cat, ctx);
    defer hint.deinit();
    try refusal_hints.formatHuman(hint, err_w);
    return true;
}

/// Appends a formatted actionable hint to `err_w` when `err` maps to a known refusal category.
pub fn writeForError(a: Allocator, err_w: *std.Io.Writer, err: anyerror, ctx: refusal_hints.Context) !bool {
    var hint = (try refusal_hints.buildFromError(a, err, ctx)) orelse return false;
    defer hint.deinit();
    try refusal_hints.formatHuman(hint, err_w);
    return true;
}

/// Appends a formatted actionable hint to `err_w` for a non-fitting `fit_receipt.Receipt`.
pub fn writeForFitReceipt(
    a: Allocator,
    err_w: *std.Io.Writer,
    r: core.fit_receipt.Receipt,
    ctx: refusal_hints.Context,
) !bool {
    var local_ctx = ctx;
    if (local_ctx.model_type.len == 0 and r.identity.architecture.len > 0) {
        local_ctx.model_type = r.identity.architecture;
    }
    const category: ?refusal_hints.Category = switch (r.reason) {
        .fits, .unpriced_component, .usage => null,
        .weights => .out_of_memory,
        .fixed_constraint, .minimum_service_state => if (local_ctx.requested_context > refusal_hints.min_context) .context_too_large else .out_of_memory,
        .unsupported_architecture => .unsupported_architecture,
        .unsupported_format, .invalid_checkpoint, .measurement_unavailable => classifyCliRefusal(r.detail),
    };
    const cat = category orelse return false;
    var hint = try refusal_hints.build(a, cat, local_ctx);
    defer hint.deinit();
    try refusal_hints.formatHuman(hint, err_w);
    return true;
}
