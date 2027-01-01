//! Dense BF16 Qwen4 Metal pricing delegates every candidate to the loader's complete native admission plan.
const std = @import("std");
const core = @import("tensorfold");
const F = @import("qwen4").family;
const plan = F.metal_plan;

const Quote = struct {
    config: F.Config,
    inventory: plan.Inventory,
    mapped_payload: u64,

    fn extra(ctx: *const anyopaque, context: u32, streams: u32) error{MemoryAccountingOverflow}!u64 {
        const q: *const Quote = @ptrCast(@alignCast(ctx));
        var problem: F.Problem = .{};
        const f = plan.fit(&q.config, q.inventory, .{
            .context = context,
            .lanes = streams,
            .lanes_fixed = true,
            .prompt_cache_gib = 0,
        }, std.math.maxInt(u64), &problem) catch return error.MemoryAccountingOverflow;
        const total = std.math.add(u64, f.plan.device, f.draw) catch return error.MemoryAccountingOverflow;
        // Conservatively retain every stored tensor payload beside the Metal allocations, including lexical mappings.
        return std.math.add(u64, total - q.inventory.weights, q.mapped_payload) catch return error.MemoryAccountingOverflow;
    }
};

fn unpriced(meta: core.fit_checkpoint.Metadata, detail: []const u8) core.fit_contract.Family {
    const context = meta.trained_context orelse 1;
    return .{ .name = "Qwen4", .limits = .{ .trained_context = context, .default_context = context, .max_streams = 8 }, .costs = null, .missing = detail };
}

/// Other formats/families keep a named unpriced refusal; this adapter neither converts nor repacks a checkpoint.
pub fn family(a: std.mem.Allocator, io: std.Io, dir: []const u8, meta: core.fit_checkpoint.Metadata) !?core.fit_contract.Family {
    if (!std.mem.eql(u8, meta.model_type, "qwen4") and !std.mem.eql(u8, meta.model_type, "qwen4_text")) return null;
    const env = @import("sys").environment;
    const metal4 = env.read(bool, "TF_METAL4", false) catch
        return unpriced(meta, try env.describe(a, "TF_METAL4", env.rawText("TF_METAL4").?));
    const q8 = env.read(bool, "TF_QWEN4_Q8_BACKBONE", false) catch
        return unpriced(meta, try env.describe(a, "TF_QWEN4_Q8_BACKBONE", env.rawText("TF_QWEN4_Q8_BACKBONE").?));
    const hc_i8 = env.read(bool, "TF_QWEN4_HC_INT8", false) catch
        return unpriced(meta, try env.describe(a, "TF_QWEN4_HC_INT8", env.rawText("TF_QWEN4_HC_INT8").?));
    _ = env.read(bool, "TF_QWEN4_HC_CACHE", true) catch
        return unpriced(meta, try env.describe(a, "TF_QWEN4_HC_CACHE", env.rawText("TF_QWEN4_HC_CACHE").?));
    const i8_dense = env.read(bool, "TF_QWEN4_INT8_DENSE", false) catch
        return unpriced(meta, try env.describe(a, "TF_QWEN4_INT8_DENSE", env.rawText("TF_QWEN4_INT8_DENSE").?));
    const i8_moe = env.read(bool, "TF_QWEN4_INT8_MOE", false) catch
        return unpriced(meta, try env.describe(a, "TF_QWEN4_INT8_MOE", env.rawText("TF_QWEN4_INT8_MOE").?));
    if (q8) return unpriced(meta, "TF_QWEN4_Q8_BACKBONE=1 is refused: runtime BF16-to-Q8 backbone requantization is retired under TensorFold's zero-lossy policy");
    if (metal4 or hc_i8 or i8_dense or i8_moe) return unpriced(meta, "TF_METAL4 and Qwen4 opt-in INT8 modes need their own complete fit costs");
    const text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "config.json" }), a, .limited(64 << 20));
    defer a.free(text);
    const q = try a.create(Quote);
    var config_ready = false;
    var retained = false;
    defer if (!retained) {
        if (config_ready) q.config.deinit();
        a.destroy(q);
    };
    var problem: F.Problem = .{};
    q.config = F.config.parse(a, text, &problem) catch |err| {
        if (err == error.OutOfMemory) return err;
        return unpriced(meta, try std.fmt.allocPrint(a, "Qwen4 config refused {s}: {s}", .{ problem.name(), @errorName(err) }));
    };
    config_ready = true;
    if (q.config.experts != 0 or q.config.quant.mode != .bf16 or q.config.mtp_layers != 0) {
        return unpriced(meta, "this Qwen4 fit adapter prices dense BF16 without a positive MTP head");
    }
    // The bounded adapter prices the ordinary 16-row native path; wider Metal4 scratch needs its own adapter.
    q.mapped_payload = meta.weight_bytes;
    q.inventory = plan.inventory(a, io, dir, &q.config, &problem) catch |err| {
        if (err == error.OutOfMemory) return err;
        return unpriced(meta, try std.fmt.allocPrint(a, "Qwen4 inventory refused {s}: {s}", .{ problem.name(), @errorName(err) }));
    };
    const context = std.math.cast(u32, q.config.context) orelse return error.InvalidFitContext;
    _ = try Quote.extra(q, context, 1);
    const placements = try a.dupe(core.low_memory_plan.Placement, &.{.{
        .name = "resident",
        .checkpoint = meta.identity,
        .target = .{ .device = q.inventory.weights },
    }});
    var cost_id: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("qwen4-metal-whole-path-v1", &cost_id, .{});
    retained = true;
    return .{
        .name = "Qwen4 dense BF16 Metal",
        .limits = .{
            .trained_context = context,
            .default_context = context,
            .max_streams = 8,
            .min_context = @min(context, 256),
            .cache_target = 1 << 30,
            .cache_floor = 0,
        },
        .costs = .{ .model = .{
            .checkpoint = meta.identity,
            .weight_bytes = q.inventory.weights,
            .max_context = context,
            .max_streams = 8,
            .kv = .{},
            .extra = .{
                .id = cost_id,
                .ctx = q,
                .device = Quote.extra,
            },
        }, .placements = placements },
    };
}

test "auto fit: Qwen4 prices actual loader geometry, rows, state, scratch and draw at each candidate" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fixture = try F.device_fixture.Fixture.open(a, std.testing.io);
    defer fixture.close();
    var problem: core.fit_checkpoint.Problem = undefined;
    const meta = (try core.fit_checkpoint.read(a, std.testing.io, fixture.path, &problem)).?;
    const f = (try family(a, std.testing.io, fixture.path, meta)).?;
    const costs = f.costs.?;
    const q: *const Quote = @ptrCast(@alignCast(costs.model.extra.?.ctx));
    for ([_]u32{ 16, 32, 64 }) |context| for ([_]u32{ 1, 2, 8 }) |streams| {
        var p: F.Problem = .{};
        const native = try plan.fit(&q.config, q.inventory, .{
            .context = context,
            .lanes = streams,
            .lanes_fixed = true,
            .prompt_cache_gib = 0,
        }, std.math.maxInt(u64), &p);
        const exact = native.plan.device + native.draw + q.mapped_payload;
        try std.testing.expectEqual(exact, q.inventory.weights + try Quote.extra(q, context, streams));
        var domains = [_]core.fit_domains.Domain{.{
            .kind = .unified,
            .total = exact,
            .available = exact,
            .reserve = 0,
            .policy = .given,
            .measured = false,
        }};
        const inputs: core.fit_contract.Inputs = .{
            .identity = .{ .checkpoint = meta.identity, .format = meta.format, .family = "", .backend = "metal", .architecture = "fixture" },
            .request = .{ .context = .{ .fixed = context }, .lanes = .{ .provenance = .fixed, .value = streams }, .cache = .{ .provenance = .fixed } },
            .family = f,
            .domains = &domains,
        };
        const r = core.fit_contract.decide(inputs);
        try std.testing.expectEqual(core.fit_receipt.Reason.fits, r.reason);
        try std.testing.expectEqual(exact, r.peaks.?.device_total);
        domains[0].available = exact - 1;
        try std.testing.expectEqual(core.fit_receipt.Reason.fixed_constraint, core.fit_contract.decide(inputs).reason);
    };
}
