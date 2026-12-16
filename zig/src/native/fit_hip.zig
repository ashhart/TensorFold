//! The HIP fit adapter: the capability table gates the architecture; the admission pool prices it.
const std = @import("std");
const core = @import("core");
const hip = @import("hip");
const fit_domains = core.fit_domains;
const fit_contract = core.fit_contract;

/// Fit keeps its RDNA policy separate from the low-level table, which also describes CDNA3 foundation kernels.
pub fn architecture(name: []const u8) ?fit_contract.Blocked {
    if (hip.Caps.of(name)) |caps| if (caps.generation != .cdna3) return null;
    return .{ .reason = .unsupported_architecture, .detail = "this HIP GPU has no complete RDNA fit adapter; CDNA3 foundation capabilities do not qualify a fit" };
}

/// One rank's admission plan as a domain: a card or carve-out keeps the card reserve, host-shared memory its own.
pub fn domain(p: hip.admission.Plan, rank: u32) fit_domains.Domain {
    return .{
        .kind = switch (p.source) {
            .card => .discrete,
            .carve_out => .carve_out,
            .host => .unified,
        },
        .rank = rank,
        .physical = rank,
        .total = p.pool.total,
        .available = p.pool.free,
        .cap = p.pool.limit,
        .reserve = p.pool.reserve,
        .policy = if (p.pool.unified) .host_shared else .card,
    };
}

/// A HIP device's free bytes and gfx name need the runtime, which `fit` does not start; the plan stays unmeasured.
pub fn measure(_: std.mem.Allocator, _: std.Io) !fit_contract.Measured {
    return .{ .backend = "rocm", .blocked = .{ .reason = .measurement_unavailable, .detail = "HIP counts device memory when an engine starts its runtime; fit starts none" } };
}

/// HIP families that only a load prices today, or that no HIP engine serves, each refused by name.
pub const unpriced = [_][3][]const u8{
    .{ "qwen3_5", "Qwen3.5 HIP", "Qwen3.5 on HIP: planBytes reads a live engine's state, pages and snapshots" },
    .{ "qwen3_5_moe", "Qwen3.5 HIP", "Qwen3.5 on HIP: planBytes reads a live engine's state, pages and snapshots" },
    .{ "gemma4", "Gemma 4", "Gemma 4 on HIP: no HIP engine serves this model type" },
    .{ "gemma4_unified", "Gemma 4", "Gemma 4 on HIP: no HIP engine serves this model type" },
    .{ "glm5_next", "GLM", "GLM on HIP: no HIP engine serves this model type" },
    .{ "llama", "Llama", "Llama on HIP: no HIP engine serves this model type; Llama is priced on Metal" },
    .{ "mistral", "Llama", "Llama on HIP: no HIP engine serves this model type; Llama is priced on Metal" },
};

/// No HIP family is priced yet: the families in `unpriced` are refused by name, others by the registry.
pub fn family(_: std.mem.Allocator, _: std.Io, _: []const u8, meta: core.fit_checkpoint.Metadata) !?fit_contract.Family {
    return fit_contract.named(&unpriced, meta.model_type, meta.trained_context);
}

const GiB = fit_domains.GiB;
const MiB: u64 = 1 << 20;
const checkpoint: [32]u8 = @splat(7);

fn decide(name: []const u8, domains: []const fit_domains.Domain, request: core.fit_request.FitRequest, default_context: u32) fit_receipt.Receipt {
    const model: core.low_memory_plan.Model = .{ .checkpoint = checkpoint, .weight_bytes = 12 * GiB, .max_context = 65536, .max_streams = 64, .kv = .{ .stream_bytes = 256 * MiB, .stream_token_bytes = 65536 }, .scratch = .{ .fixed_bytes = GiB } };
    const placements = [_]core.low_memory_plan.Placement{.{ .name = "resident", .checkpoint = checkpoint, .target = .{ .device = 12 * GiB } }};
    const limits: core.fit_request.Limits = .{ .trained_context = 65536, .default_context = default_context, .max_streams = 64, .cache_target = GiB, .cache_floor = GiB };
    return fit_contract.decide(.{ .identity = .{ .checkpoint = checkpoint, .format = "safetensors", .family = "", .backend = "rocm", .architecture = name }, .request = request, .blocked = architecture(name), .family = .{ .name = "Mock", .limits = limits, .costs = .{ .model = model, .placements = &placements } }, .domains = domains });
}
const fit_receipt = core.fit_receipt;

test "auto fit: A07 gfx942 with 192 GiB is unsupported_architecture, never admitted or short of memory; gfx1151 is planned" {
    const hbm = [_]fit_domains.Domain{domain(try hip.admission.plan(false, .{ .total = 192 * GiB, .available = 192 * GiB }, null, null, .{}), 0)};
    const cdna3 = decide("gfx942", &hbm, .{}, 32768);
    try std.testing.expectEqual(fit_receipt.Reason.unsupported_architecture, cdna3.reason);
    try std.testing.expectEqual(@as(u8, 2), cdna3.exit());
    try std.testing.expect(cdna3.peaks == null);
    try std.testing.expect(architecture("gfx942:sramecc+:xnack-") != null and architecture("gfx90a") != null);
    const strix = decide("gfx1151", &hbm, .{}, 32768);
    try std.testing.expectEqual(fit_receipt.Reason.fits, strix.reason);
    try std.testing.expectEqual(@as(u32, 32768), strix.context);
}

test "auto fit: A05 HIP and CUDA give one pool the same room; native 32768 fits only 4096, fixed 32768 refuses" {
    const card: hip.admission.MemInfo = .{ .total = 16 * GiB, .available = 15 * GiB + GiB / 2 };
    const p = try hip.admission.plan(false, card, null, null, .{});
    const cuda_room = card.available -| @max(GiB, card.total / 32);
    try std.testing.expectEqual(cuda_room, try domain(p, 0).usable());
    const domains = [_]fit_domains.Domain{domain(p, 0)};
    const fitted = decide("gfx1151", &domains, .{}, 32768);
    try std.testing.expectEqual(@as(u32, 4096), fitted.context);
    try std.testing.expectEqual(@as(u32, 1), fitted.streams);
    const fixed = decide("gfx1151", &domains, .{ .context = .{ .fixed = 32768 } }, 32768);
    try std.testing.expectEqual(fit_receipt.Reason.fixed_constraint, fixed.reason);
    try std.testing.expectEqual(@as(u64, 28672 * 65536), fixed.shortfall);
    try std.testing.expectEqual(@as(u32, 4096), fixed.recommendation.?.context);
}

test "auto fit: A05 an integrated GPU plans on its carve-out when firmware VRAM matches, else on shared host memory" {
    const meminfo = "MemTotal:       134217728 kB\nMemAvailable:   125829120 kB\n";
    const card: hip.admission.MemInfo = .{ .total = 96 * GiB, .available = 90 * GiB };
    const carve = domain(try hip.admission.plan(true, card, meminfo, 96 * GiB, .{}), 0);
    try std.testing.expectEqual(fit_domains.Kind.carve_out, carve.kind);
    try std.testing.expectEqual(3 * GiB, carve.reserve);
    try std.testing.expectEqual(87 * GiB, try carve.usable());
    const host = domain(try hip.admission.plan(true, card, meminfo, null, .{}), 0);
    try std.testing.expectEqual(fit_domains.Kind.unified, host.kind);
    try std.testing.expectEqual(fit_domains.defaultReserve(.host_shared, 128 * GiB), host.reserve);
    try std.testing.expectEqual(120 * GiB - fit_domains.defaultReserve(.host_shared, 128 * GiB), try host.usable());
    try std.testing.expectEqual(fit_contract.Measured, @TypeOf(try measure(std.testing.allocator, std.testing.io)));
}

test "auto fit: HIP names what it cannot price on gfx1151, before its unmeasured probe and never as memory" {
    const domains = [_]fit_domains.Domain{domain(try hip.admission.plan(false, .{ .total = 96 * GiB, .available = 90 * GiB }, null, null, .{}), 0)};
    const unmeasured = (try measure(std.testing.allocator, std.testing.io)).blocked;
    for (unpriced) |row| {
        const f = fit_contract.named(&unpriced, row[0], 8192).?;
        for ([_][]const fit_domains.Domain{ &domains, &.{} }) |d| {
            const r = fit_contract.decide(.{ .identity = .{ .checkpoint = checkpoint, .format = "safetensors", .family = "", .backend = "rocm", .architecture = "gfx1151" }, .request = .{}, .blocked = architecture("gfx1151"), .unmeasured = if (d.len == 0) unmeasured else null, .family = f, .domains = d });
            try std.testing.expectEqual(fit_receipt.Reason.unpriced_component, r.reason);
            try std.testing.expectEqualStrings(row[2], r.detail);
        }
    }
}
