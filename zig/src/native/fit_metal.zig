//! The Metal fit adapter: the working-set ceiling less what the device holds, with the serving margin as reserve.
const std = @import("std");
const core = @import("tensorfold"); // the engine root: native Metal's `core` is a family shim
const fit_domains = core.fit_domains;
const fit_contract = core.fit_contract;
/// The margin Qwen4's live admission keeps under the working set (platform/memory_policy.zig).
pub const margin = @import("sys").memory_policy.margin;

/// The device's room as one unified domain: maxWorkingSet - allocated - margin, saturating at zero.
pub fn domain(working_set: u64, allocated: u64) fit_domains.Domain {
    var d = fit_domains.metal(working_set, allocated);
    d.reserve = margin;
    return d;
}

/// The device's working set and allocation, read as `plan` reads them: no buffer is made and nothing loads.
pub fn measure(a: std.mem.Allocator, io: std.Io) !fit_contract.Measured {
    const M = @import("metal");
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = M.Device.init() catch return .{ .backend = "metal", .blocked = .{ .reason = .measurement_unavailable, .detail = "no Metal device" } };
    defer device.deinit();
    const domains = try a.dupe(fit_domains.Domain, &.{domain(device.maxWorkingSet(), device.allocated())});
    const now = std.Io.Clock.real.now(io).toNanoseconds();
    return .{ .backend = "metal", .architecture = "apple", .domains = domains, .measured_at_ns = std.math.cast(u64, now) orelse 0 };
}

/// Metal families that only a load prices today, each naming the allocation no unloaded function counts.
pub const unpriced = [_][3][]const u8{
    .{ "gemma4", "Gemma 4 Metal", "Gemma 4 on Metal: Scratch.init sizes its buffers inside Metal.init and no function prices them unloaded" },
    .{ "gemma4_unified", "Gemma 4 Metal", "Gemma 4 on Metal: Scratch.init sizes its buffers inside Metal.init and no function prices them unloaded" },
    .{ "qwen3_5", "Qwen3.5-2B Metal", "Qwen3.5-2B on Metal: admission takes the device's held bytes after Metal.init and the loaded model's share cache" },
    .{ "glm5_next", "GLM Metal", "GLM on Metal: its streams fit beside the loaded weights', arena's, vision's and drafter's bytes, known only after load" },
};

/// Qwen4, Llama and Qwen3.8-27B priced by their own admission; the families in `unpriced` refused by name.
pub fn family(a: std.mem.Allocator, io: std.Io, dir: []const u8, meta: core.fit_checkpoint.Metadata) !?fit_contract.Family {
    if (try @import("fit_qwen4.zig").family(a, io, dir, meta)) |f| return f;
    if (try @import("fit_llama.zig").family(a, io, dir, meta)) |f| return f;
    if (try @import("fit_qwen27.zig").family(a, io, dir, meta)) |f| return f;
    return fit_contract.named(&unpriced, meta.model_type, meta.trained_context);
}

test {
    _ = @import("fit_qwen4.zig");
}

const GiB = fit_domains.GiB;

test "auto fit: A05 the Metal adapter's room is the working set less held bytes and the 2 GiB margin, never the CUDA reserve" {
    try std.testing.expectEqual(2 * GiB, margin);
    for ([_][2]u64{ .{ 96 * GiB, 0 }, .{ 96 * GiB, 30 * GiB }, .{ 24 * GiB, 23 * GiB }, .{ 5 * GiB, 9 * GiB }, .{ 400 * GiB, 0 } }) |c| {
        const d = domain(c[0], c[1]);
        try std.testing.expectEqual(c[0] -| c[1] -| 2 * GiB, try d.usable());
        try std.testing.expectEqual(fit_domains.Kind.unified, d.kind);
        try std.testing.expectEqual(fit_domains.Policy.metal_working_set, d.policy);
    }
}

test "auto fit: Metal names the allocation it cannot price for Gemma 4, Qwen3.5-2B and GLM before any measurement" {
    const domains = [_]fit_domains.Domain{domain(128 * GiB, 0)};
    for (unpriced) |row| {
        const f = fit_contract.named(&unpriced, row[0], 8192).?;
        const r = fit_contract.decide(.{ .identity = .{ .checkpoint = @splat(1), .format = "safetensors", .family = "", .backend = "metal", .architecture = "apple" }, .request = .{}, .family = f, .domains = &domains });
        try std.testing.expectEqual(core.fit_receipt.Reason.unpriced_component, r.reason);
        try std.testing.expectEqualStrings(row[2], r.detail);
        try std.testing.expect(r.peaks == null);
    }
    try std.testing.expect(fit_contract.named(&unpriced, "llama", 8192) == null);
}
