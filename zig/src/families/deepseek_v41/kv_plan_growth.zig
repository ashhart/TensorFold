//! Host-only preview of the boot plan, with the same external weight views as actual binding.
const std = @import("std");
const pf = @import("forward_prefill.zig");
const bp = @import("boot_plan.zig");
const budget = @import("kv").budget;
const auto = @import("kv_pool_auto.zig");

pub const env_name = "TF_DSV41_KV_PLAN_PREVIEW";

/// TF_DSV41_KV_PLAN_PREVIEW=1 prices automatic KV from the preview; 0 or unset keeps the measured constants.
pub fn enabled() !bool {
    return @import("sys").environment.read(bool, env_name, false);
}

/// The preview's growth when opted in; null keeps kv_pool_auto's measured constants (the default).
pub fn optIn(m: anytype, o: anytype, ex_on: bool, fi_on: bool, lazy_on: bool, split: bool) !?f64 {
    if (!try enabled()) return null;
    return estimate(m, o, ex_on, fi_on, lazy_on, split);
}

/// Single-slot auto pools use a maximum-size topology; several slots retain the established growth estimate.
pub fn estimate(m: anytype, o: anytype, ex_on: bool, fi_on: bool, lazy_on: bool, split: bool) !?f64 {
    if (m.slots != 1 or m.f.stage_rank != null or m.f.front_stage) return null;
    var arena = std.heap.ArenaAllocator.init(m.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var runner = m.runner;
    runner.gpa = a;
    runner.addrs = .empty;
    var f = m.f;
    f.gpa = a;
    f.arena = std.heap.ArenaAllocator.init(a);
    f.programs = .empty;
    f.runner = &runner;
    var state = pf.state(&m.f).*;
    state.k4ws = .{};
    f.prefill_state = &state;
    const world = f.opts.world;
    const pages: i64 = auto.max_auto_tokens / 256;
    f.opts.pool = .{
        .comp_pages = if (split and world > 1) @divTrunc(pages, world) + 2 else pages + 1,
        .ik_pages = pages + 1,
        .pts = @divTrunc(f.opts.limit + 255, 256),
        .split = split and world > 1,
        .early = split and world > 1 and try @import("kv").split.earlyOn(),
        .union_cap = @intCast((try auto.parsePoolEnv(@intCast(f.opts.limit), world)).auto.union_cap),
    };
    var buckets: [64]u32 = undefined;
    var built = try bp.make(&f, bp.windows(&buckets, o.prefill_rows, m.cfg.dspark_block), 1, o);
    if (lazy_on) _ = built.bp.sizes.fetchOrderedRemove(@import("longpf.zig").lazy_role);
    if (ex_on) _ = try @import("ex_stacks.zig").bind(&runner, &m.weights, &built.bp);
    if (fi_on) {
        const ws = &state.k4ws.plan;
        _ = try @import("forms_inplace.zig").bind(a, &runner, &m.weights, if (ws.*) |*w| &.{ &built.bp, w } else &.{&built.bp});
    }
    // Host Markov tables remain resident; the token map is loaded later from its own asset.
    const markov: u64 = if (o.drafts) 4 * @as(u64, m.cfg.vocab) * m.cfg.dspark_markov_rank else 0;
    const conf: u64 = if (o.drafts) (if (m.weights.get("dspark.conf")) |t| t.len else 0) else 0;
    var largest: u64 = @import("forms_parallel.zig").batch_bytes;
    for (built.bp.sizes.keys()) |role| if (@import("forms_inplace.zig").sourceOf(role)) |name| {
        const tr = try std.fmt.allocPrint(a, "{s}.trellis", .{name});
        if (m.weights.get(tr)) |t| largest = @max(largest, t.len);
    };
    const transient = 3 * largest;
    const bytes = transient + bp.pending(&built.bp, &runner) + markov + conf;
    // Retain a runtime allowance for driver mapping, tables, sessions and post-plan construction owners.
    return @as(f64, @floatFromInt(bytes)) / budget.GiB + 1.0;
}
