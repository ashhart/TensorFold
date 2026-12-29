//! Automatic lossless paged KV pool sizing, TP rank agreement, and CLI context/slot defaults for DeepSeek-V4.1 CUDA.
const std = @import("std");
const quiet = @import("builtin").is_test;
const cuda = @import("cuda");
const kv = @import("kv");
const tp = @import("tp");
const Config = @import("config.zig").Config;
const kvs = @import("cuda_kv.zig");
const slots_mod = @import("slots.zig");

const log = std.log.scoped(.dsv41);
const budget = kv.budget;
const agree_timeout_ns: u64 = 120 * std.time.ns_per_s;

/// Cap auto-sized pools to 4M tokens (16,384 pages); skip auto-pooling below 4,096 tokens.
pub const min_auto_tokens: u64 = 4096;
pub const max_auto_tokens: u64 = 4 << 20;

/// Conservative pre-plan boot-growth estimate (GiB) between weights upload and afterBoot on unified memory.
pub const default_growth_gib: f64 = 5.4;
pub const inplace_growth_gib: f64 = 3.2;
pub const tight_margin_gib: f64 = 0.30;

pub const AutoSpec = struct {
    split: bool,
    union_cap: u64,
};

pub const PoolChoice = union(enum) {
    off,
    explicit: kvs.Options,
    auto: AutoSpec,
};

/// Resolves TF_DSV41_POOL_TOKENS: 0 -> off, > 0 -> explicit override, unset -> auto-sized lossless paged pool.
pub fn parsePoolEnv(capacity: u64, world: u32) !PoolChoice {
    const raw = try @import("sys").environment.read(?u64, "TF_DSV41_POOL_TOKENS", null);
    if (raw) |tokens| {
        if (tokens == 0) return .off;
        const split = try kvs.splitFromEnv(world);
        const mib = try @import("sys").environment.read(u64, "TF_DSV41_KV_SPLIT_UNION_MIB", 128);
        const unit: u64 = 256 * @as(u64, if (split) world else 1);
        const rounded = try kvs.roundPoolTokens(tokens, unit);
        return .{ .explicit = .{ .tokens = rounded, .split = split, .capacity = capacity, .union_cap = mib << 20 } };
    }
    const split = try kvs.splitFromEnv(world);
    const mib = try @import("sys").environment.read(u64, "TF_DSV41_KV_SPLIT_UNION_MIB", 128);
    return .{ .auto = .{ .split = split, .union_cap = mib << 20 } };
}

pub const AutoInput = struct {
    avail_bytes: u64,
    carved_bytes: u64 = 0,
    reserve_gib: f64 = 0,
    dip_gib: f64 = budget.zig_dip_gib,
    hard_gib: f64 = 4.0,
    target_gib: f64 = 5.0,
    growth_est_gib: f64 = default_growth_gib,
    resident_bytes: u64 = 0,
    workspace_bytes: u64 = 0,
    bytes_a_token: f64,
    page: u32 = 256,
    split: bool = false,
    world: u32 = 1,
};

/// Whole-page lossless pool capacity that clears targetFloorGiB (or hardFloorGiB + margin when tight); 0 if none fits.
pub fn autoTokens(in: AutoInput) u64 {
    if (in.bytes_a_token <= 0 or in.page == 0 or in.world == 0) return 0;
    const avail_gib = @as(f64, @floatFromInt(in.avail_bytes)) / budget.GiB;
    const carved_gib = @as(f64, @floatFromInt(in.carved_bytes)) / budget.GiB;
    const extra_gib = @as(f64, @floatFromInt(in.resident_bytes + in.workspace_bytes)) / budget.GiB;
    const fixed_gib = in.reserve_gib + in.dip_gib + in.growth_est_gib + extra_gib;
    const floor_target = @max(in.target_gib, in.hard_gib);
    var room_gib = avail_gib + carved_gib - fixed_gib - floor_target;
    if (room_gib <= 0) {
        room_gib = avail_gib + carved_gib - fixed_gib - (in.hard_gib + tight_margin_gib);
    }
    if (room_gib <= 0) return 0;
    const raw: u64 = @intFromFloat(@floor(room_gib * budget.GiB / in.bytes_a_token));
    const unit: u64 = @as(u64, in.page) * (if (in.split and in.world > 1) in.world else 1);
    const capped = @min(raw, max_auto_tokens);
    const aligned = (capped / unit) * unit;
    return if (aligned < min_auto_tokens) 0 else aligned;
}

/// Whole-page lossless pool capacity on discrete GPUs from free VRAM, preserving headroom for buffer plans and graphs.
pub fn autoDiscreteTokens(
    free_bytes: u64,
    growth_est_gib: f64,
    resident_bytes: u64,
    workspace_bytes: u64,
    bytes_a_token: f64,
    page: u32,
    split: bool,
    world: u32,
) u64 {
    if (bytes_a_token <= 0 or page == 0 or world == 0) return 0;
    const free_gib = @as(f64, @floatFromInt(free_bytes)) / budget.GiB;
    const headroom_gib = @max(4.0, free_gib * 0.20) + growth_est_gib;
    const extra_gib = @as(f64, @floatFromInt(resident_bytes + workspace_bytes)) / budget.GiB;
    const room_gib = free_gib - headroom_gib - extra_gib;
    if (room_gib <= 0) return 0;
    const raw: u64 = @intFromFloat(@floor(room_gib * budget.GiB / bytes_a_token));
    const unit: u64 = @as(u64, page) * (if (split and world > 1) world else 1);
    const capped = @min(raw, max_auto_tokens);
    const aligned = (capped / unit) * unit;
    return if (aligned < min_auto_tokens) 0 else aligned;
}

/// Clamps an implicit default context limit so advertised context never exceeds an auto-sized KV pool.
pub fn clampContextToPool(limit: i64, pool_tokens: u64, explicit_ctx: bool) i64 {
    if (explicit_ctx or limit <= 0 or pool_tokens < min_auto_tokens) return limit;
    const lim_u: u64 = @intCast(limit);
    return if (pool_tokens < lim_u) @intCast(pool_tokens) else limit;
}

/// Default context from rope.bin when neither TF_DSV41_CONTEXT nor --context is set: aligned down to 256, >= 4096.
pub fn defaultContext(rope_file_rows: ?u64, prefill_rows: i64, max_positions: i64) i64 {
    const fallback: i64 = 4096;
    const rows = rope_file_rows orelse return fallback;
    const pf: u64 = @intCast(@max(prefill_rows, 0));
    if (rows <= pf + 4096) return fallback;
    const usable: i64 = @intCast(@min(rows - pf, @as(u64, @intCast(@max(max_positions, fallback)))));
    const aligned = @divFloor(usable, 256) * 256;
    return @max(fallback, aligned);
}

fn sendWords(plan: *tp.planlink.PlanLink, peer: usize, words: []const i64, deadline: u64) !void {
    try tp.sock.sendBefore(plan.fds[peer], std.mem.sliceAsBytes(words), deadline);
}

fn recvWords(plan: *tp.planlink.PlanLink, peer: usize, words: []i64, deadline: u64) !void {
    try tp.sock.recvExact(plan.fds[peer], std.mem.sliceAsBytes(words), deadline);
}

/// Agrees the minimum unsigned 64-bit value across all TP ranks over the plan link.
pub fn agreeMin(plan: *tp.planlink.PlanLink, local: u64) !u64 {
    if (plan.world <= 1) return local;
    const deadline = tp.sock.nowNs() + agree_timeout_ns;
    if (plan.rank == 0) {
        var best = local;
        for (1..plan.world) |r| {
            var word: [1]i64 = undefined;
            try recvWords(plan, r, &word, deadline);
            best = @min(best, @as(u64, @bitCast(word[0])));
        }
        const out = [_]i64{@bitCast(best)};
        for (1..plan.world) |r| try sendWords(plan, r, &out, deadline);
        return best;
    }
    const mine = [_]i64{@bitCast(local)};
    try sendWords(plan, 0, &mine, deadline);
    var agreed: [1]i64 = undefined;
    try recvWords(plan, 0, &agreed, deadline);
    return @bitCast(agreed[0]);
}

/// Broadcasts rank 0's chosen signed 64-bit value to every follower over the plan link.
pub fn broadcast(plan: *tp.planlink.PlanLink, leader_val: i64) !i64 {
    if (plan.world <= 1) return leader_val;
    const deadline = tp.sock.nowNs() + agree_timeout_ns;
    if (plan.rank == 0) {
        const out = [_]i64{leader_val};
        for (1..plan.world) |r| try sendWords(plan, r, &out, deadline);
        return leader_val;
    }
    var val: [1]i64 = undefined;
    try recvWords(plan, 0, &val, deadline);
    return val[0];
}

/// Resolves the advertised serving window from an optional CLI context and the booted model limit (always >= 1).
pub fn resolvedWindow(cli_ctx: ?i64, limit: i64) u32 {
    const safe_lim = @max(limit, 1);
    const eff = if (cli_ctx) |c| (if (c > 0) @min(c, safe_lim) else safe_lim) else safe_lim;
    return @intCast(eff);
}

/// Resolves and agrees the slot context limit across TP ranks (TF_DSV41_CONTEXT > --context > rope.bin default).
pub fn agreeContext(
    plan: *tp.planlink.PlanLink,
    env_ctx: ?i64,
    cli_ctx: ?i64,
    rope_file_rows: ?u64,
    prefill_rows: i64,
    max_positions: i64,
    staged: bool,
) !i64 {
    if (env_ctx) |c| return c;
    if (staged) return 4096;
    const mine = if (plan.rank == 0) blk: {
        if (cli_ctx) |c| break :blk @max(@as(i64, 256), @min(c, max_positions));
        break :blk defaultContext(rope_file_rows, prefill_rows, max_positions);
    } else 4096;
    return broadcast(plan, mine);
}

/// Resolves and agrees live slots across TP ranks (TF_DSV41_SLOTS > explicit --parallel > default 1).
pub fn agreeSlots(plan: *tp.planlink.PlanLink, cli_lanes: u32, cli_fixed: bool, staged: bool) !u32 {
    if (@import("sys").environment.rawText("TF_DSV41_SLOTS") != null) return slots_mod.countFromEnv();
    if (staged) return 1;
    const mine: i64 = if (plan.rank == 0 and cli_fixed) @intCast(@max(@as(u32, 1), @min(cli_lanes, 16))) else 1;
    return @intCast(try broadcast(plan, mine));
}

pub const ResolveCtx = struct {
    plan: *tp.planlink.PlanLink,
    ctx: *const cuda.Context,
    cfg: *const Config,
    capacity: u64,
    slots: u32,
    world: u32,
    rank: u32,
    resident: u64,
    workspace: u64,
    carve: ?*cuda.Carveout,
    inplace: bool,
    plan_growth_gib: ?f64 = null,
    staged: bool,
};

/// Boot growth before the auto pool: the opt-in plan preview if given, else measured constants plus slot terms.
pub fn growthGib(plan_growth_gib: ?f64, inplace: bool, slots: u32) f64 {
    const extra_slots = @as(f64, @floatFromInt((slots -| 1) * budget.slot_bytes)) / budget.GiB +
        (if (slots > 1) @as(f64, 0.25) else 0.0);
    return plan_growth_gib orelse ((if (inplace) inplace_growth_gib else default_growth_gib) + extra_slots);
}

/// Resolves paged KV pool options: explicit override, explicit off (=0), or auto-sized lossless split pool.
pub fn resolve(r: ResolveCtx) !?kvs.Options {
    const choice = try parsePoolEnv(r.capacity, r.world);
    switch (choice) {
        .off => return null,
        .explicit => |o| return o,
        .auto => |a| {
            if (r.staged) return null;
            var layout = try kv.Layout.fromConfig(r.cfg, .{ .split = a.split and r.world > 1 });
            const per = budget.tokenBytes(layout.pool(), r.world);
            const growth = growthGib(r.plan_growth_gib, r.inplace, r.slots);
            const local = try localAutoTokens(r, a.split, per, growth);
            const agreed = try agreeMin(r.plan, local);
            if (agreed == 0) {
                if (!quiet) log.warn("kv: insufficient headroom to auto-size paged KV pool; running unpooled", .{});
                return null;
            }
            const gib = @as(f64, @floatFromInt(budget.poolBytes(layout.pool(), r.world, agreed))) / budget.GiB;
            if (!quiet) log.info(
                "kv: rank {d}: auto-sized paged pool to {d} tokens ({d:.2} GiB, {d:.0} B/tok{s})",
                .{ r.rank, agreed, gib, per, if (a.split and r.world > 1) ", split KV" else "" },
            );
            return .{
                .tokens = agreed,
                .split = a.split,
                .capacity = r.capacity,
                .union_cap = a.union_cap,
                .slots = r.slots,
                .resident = r.resident,
                .workspace = r.workspace,
                .carve = r.carve,
            };
        },
    }
}

/// Resolves context, slots, carveout, and paged KV pool in lockstep across TP ranks during Model.boot.
pub fn bootSetup(
    m: anytype,
    gpa: std.mem.Allocator,
    io: std.Io,
    assets: []const u8,
    rope_name: []const u8,
    env_ctx: ?i64,
    o: anytype,
    ex_on: bool,
    fi_on: bool,
    lazy_on: bool,
    world: u32,
    comm: tp.collective.Collective,
    tr: anytype,
) !void {
    const pf = @import("forward_prefill.zig");
    const kn = @import("serve_knobs.zig");
    const staged = @import("cuda_stage.zig").isStaged(o);
    const pfr: i64 = if (pf.state(&m.f).k4 and !pf.state(&m.f).k4_opportunistic) pf.state(&m.f).k4_rows else m.f.opts.prefill_rows;
    const rrows = @import("cuda_stage.zig").ropeFileRows(io, assets, rope_name);
    const max_pos: i64 = @intCast(m.cfg.rope.max_positions);
    const limit = try agreeContext(&m.session.plan, env_ctx, o.context, rrows, pfr, max_pos, staged);
    m.f.opts.limit = limit;
    m.f.opts.rope_rows = limit + pfr;
    const l2on = (try @import("l2pf.zig").settings(m.f.opts)).mode != .off;
    try @import("cuda_format.zig").checkKnobs(&m.cfg, m.f.opts, l2on, ex_on, fi_on);
    m.slots = try agreeSlots(&m.session.plan, o.lanes, o.lanes_fixed, staged);
    const pool_want = (try parsePoolEnv(@intCast(limit), world)) != .off and !staged;
    m.carve = try kvs.openCarveout(gpa, &m.driver, pool_want, @import("sys").environment.Process{});
    const scr = kn.streamScratch(&m.cfg, limit, m.f.opts.prefill_rows);
    const fg = @import("forward_glue.zig");
    const plain_scr = fg.plainShardScratchBytes(&m.f, fg.plain_shard_max_rows);
    const resident: u64 = (if (lazy_on) 0 else scr) + plain_scr;
    const required_ws = !pf.state(&m.f).k4_opportunistic;
    var ws: u64 = if (o.own_prefill and required_ws) try pf.workspaceBytes(&m.f, @intCast(m.f.opts.prefill_rows)) else 0;
    ws = @import("forward_prefill_cone.zig").bootWorkspace(&m.f, ws);
    const choice = try parsePoolEnv(@intCast(limit), world);
    const preview = choice == .auto and !staged;
    const growth = if (preview) try @import("kv_plan_growth.zig").optIn(m, o, ex_on, fi_on, lazy_on, choice.auto.split) else null;
    const pool = try resolve(.{
        .plan = &m.session.plan,
        .ctx = &m.ctx,
        .cfg = &m.cfg,
        .capacity = @intCast(limit),
        .slots = m.slots,
        .world = world,
        .rank = m.tcfg.rank,
        .resident = resident,
        .workspace = ws,
        .carve = m.carve,
        .inplace = ex_on and fi_on,
        .plan_growth_gib = growth,
        .staged = staged,
    });
    if (pool) |ko_| {
        var ko = ko_;
        const mine_lim = clampContextToPool(limit, ko.tokens, env_ctx != null or o.context != null);
        const eff_lim = try broadcast(&m.session.plan, mine_lim);
        m.f.opts.limit = eff_lim;
        m.f.opts.rope_rows = eff_lim + pfr;
        ko.capacity = @intCast(eff_lim);
        ko.slots = m.slots;
        ko.carve = m.carve;
        ko.resident = resident;
        ko.workspace = ws;
        tr.step("forward", cuda.usage(false));
        m.boot_check = try kvs.bootCheck(gpa, &m.ctx, &m.cfg, ko, m.tcfg.rank, world);
        m.f.kv = try kvs.Kv.init(gpa, &m.driver, &m.ctx, &m.cfg, ko, &m.runner, comm);
        m.f.opts.pool = try m.f.kv.?.options();
        tr.step("kv pool", cuda.usage(false));
    }
}

fn localAutoTokens(r: ResolveCtx, split: bool, per: f64, growth: f64) !u64 {
    const dev = try r.ctx.memInfo();
    const carved: u64 = if (r.carve) |c| c.bytes() else 0;
    if (budget.meminfo()) |mi| {
        const integrated = (r.ctx.attribute(.integrated) catch 0) != 0;
        if (budget.measuredApplies(budget.modeFromEnv(), integrated, dev.total, mi.total)) {
            const hard = try budget.hardFloorGiB();
            const target = try budget.targetFloorGiB(hard);
            const terms = try budget.zigFromEnv();
            const reserve = try budget.reserveFromEnv();
            return autoTokens(.{
                .avail_bytes = mi.available,
                .carved_bytes = carved,
                .reserve_gib = reserve,
                .dip_gib = terms.dip,
                .hard_gib = hard,
                .target_gib = target,
                .growth_est_gib = @max(growth, terms.growth),
                .resident_bytes = r.resident,
                .workspace_bytes = r.workspace,
                .bytes_a_token = per,
                .split = split,
                .world = r.world,
            });
        }
    } else |_| {}
    return autoDiscreteTokens(dev.free, growth, r.resident, r.workspace, per, 256, split, r.world);
}

const t = std.testing;
const env = @import("sys").env;

test "autoTokens: GB10 unified memory auto-sizes lossless split pool to multi-million tokens above floor" {
    const gb: u64 = 1 << 30;
    // Measured unified-memory profile: 14.94 GiB avail after weights, 1060 B/tok split TP=2, inplace growth 3.2 GiB
    const tok_in = autoTokens(.{
        .avail_bytes = @intFromFloat(14.94 * @as(f64, gb)),
        .growth_est_gib = inplace_growth_gib,
        .bytes_a_token = 1060.0,
        .split = true,
        .world = 2,
    });
    // Room = 14.94 - (3.0 dip + 3.2 growth + 5.0 target) = 3.74 GiB -> ~3.78M tokens
    try t.expect(tok_in >= 3_500_000 and tok_in <= max_auto_tokens);
    try t.expectEqual(@as(u64, 0), tok_in % 512);
    // Tight inplace profile (11.87 GiB avail) clears target floor cleanly without tripping afterBoot
    const tok_tight_in = autoTokens(.{
        .avail_bytes = @intFromFloat(11.87 * @as(f64, gb)),
        .growth_est_gib = inplace_growth_gib,
        .bytes_a_token = 1060.0,
        .split = true,
        .world = 2,
    });
    try t.expect(tok_tight_in > 600_000 and tok_tight_in < 750_000);
    try t.expectEqual(@as(u64, 0), tok_tight_in % 512);
    // Conservative (non-inplace) with 15.0 GiB avail: room vs 5.0 target = 15.0 - 3.0 - 5.4 - 5.0 = 1.6 GiB
    const tok_cons = autoTokens(.{
        .avail_bytes = @intFromFloat(15.0 * @as(f64, gb)),
        .growth_est_gib = default_growth_gib,
        .bytes_a_token = 1060.0,
        .split = true,
        .world = 2,
    });
    try t.expect(tok_cons > 1_550_000 and tok_cons < 1_700_000);
    try t.expectEqual(@as(u64, 0), tok_cons % 512);
    // Unsplit TP=1 (1790 B/tok) yields strictly fewer tokens than split TP=2 (1060 B/tok) from same memory
    const tok_rep = autoTokens(.{
        .avail_bytes = @intFromFloat(15.0 * @as(f64, gb)),
        .growth_est_gib = default_growth_gib,
        .bytes_a_token = 1790.0,
        .split = false,
        .world = 1,
    });
    try t.expect(tok_cons > tok_rep * 3 / 2);
    // Tight memory below target (5 GiB) still sizes safely above hard floor (4.0 + 0.30)
    const tok_tight = autoTokens(.{
        .avail_bytes = @intFromFloat(13.4 * @as(f64, gb)),
        .growth_est_gib = default_growth_gib,
        .bytes_a_token = 1060.0,
        .split = true,
        .world = 2,
    });
    try t.expect(tok_tight > 650_000 and tok_tight < 750_000);
    // Exhausted memory returns 0 cleanly
    try t.expectEqual(@as(u64, 0), autoTokens(.{
        .avail_bytes = 8 * gb,
        .growth_est_gib = default_growth_gib,
        .bytes_a_token = 1060.0,
        .split = true,
        .world = 2,
    }));
}

test "parsePoolEnv: unset auto-enables split on TP>1, 0 opts out, explicit N overrides" {
    defer {
        _ = env.unsetenv("TF_DSV41_POOL_TOKENS");
        _ = env.unsetenv("TF_DSV41_KV_SPLIT");
    }
    _ = env.unsetenv("TF_DSV41_POOL_TOKENS");
    _ = env.unsetenv("TF_DSV41_KV_SPLIT");
    const auto2 = try parsePoolEnv(40960, 2);
    try t.expect(auto2 == .auto and auto2.auto.split);
    const auto1 = try parsePoolEnv(40960, 1);
    try t.expect(auto1 == .auto and !auto1.auto.split);
    _ = env.setenv("TF_DSV41_KV_SPLIT", "0", 1);
    const auto2_nosplit = try parsePoolEnv(40960, 2);
    try t.expect(auto2_nosplit == .auto and !auto2_nosplit.auto.split);
    _ = env.unsetenv("TF_DSV41_KV_SPLIT");
    _ = env.setenv("TF_DSV41_POOL_TOKENS", "0", 1);
    try t.expect((try parsePoolEnv(40960, 2)) == .off);
    _ = env.setenv("TF_DSV41_POOL_TOKENS", "65536", 1);
    const exp = try parsePoolEnv(40960, 2);
    try t.expect(exp == .explicit and exp.explicit.tokens == 65536 and exp.explicit.split);
    _ = env.setenv("TF_DSV41_POOL_TOKENS", "18446744073709551615", 1);
    try t.expectError(error.InvalidEnvironment, parsePoolEnv(40960, 2));
    try t.expectError(error.InvalidEnvironment, kvs.optionsFromEnv(40960, 2));
    _ = env.setenv("TF_DSV41_POOL_TOKENS", "65536", 1);
    _ = env.setenv("TF_DSV41_KV_SPLIT", "1", 1);
    try t.expectError(error.SplitNeedsTp, parsePoolEnv(40960, 1));
}

test "defaultContext: scales from rope.bin rows minus prefill segment while respecting max_positions" {
    try t.expectEqual(@as(i64, 4096), defaultContext(null, 2048, 1_048_576));
    try t.expectEqual(@as(i64, 40960), defaultContext(43008, 2048, 1_048_576));
    try t.expectEqual(@as(i64, 38912), defaultContext(43008, 4096, 1_048_576));
    try t.expectEqual(@as(i64, 1_048_576), defaultContext(1_100_000, 4096, 1_048_576));
    try t.expectEqual(@as(i64, 28672), clampContextToPool(40960, 28672, false));
    try t.expectEqual(@as(i64, 40960), clampContextToPool(40960, 143872, false));
    try t.expectEqual(@as(i64, 40960), clampContextToPool(40960, 28672, true));
    try t.expectEqual(@as(u32, 256), resolvedWindow(0, 256));
    try t.expectEqual(@as(u32, 256), resolvedWindow(-5, 256));
    try t.expectEqual(@as(u32, 40960), resolvedWindow(null, 40960));
    try t.expectEqual(@as(u32, 8192), resolvedWindow(8192, 40960));
    try t.expectEqual(@as(u32, 40960), resolvedWindow(65536, 40960));
}

test "agreeMin and agreeContext synchronize rank 0 and rank 1 over loopback PlanLink" {
    var fds0: [2]std.posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds0));
    defer {
        _ = std.c.close(fds0[0]);
        _ = std.c.close(fds0[1]);
    }
    var p0: tp.planlink.PlanLink = .{ .rank = 0, .world = 2, .fds = @splat(-1) };
    var p1: tp.planlink.PlanLink = .{ .rank = 1, .world = 2, .fds = @splat(-1) };
    p0.fds[1] = fds0[0];
    p1.fds[0] = fds0[1];
    const Runner = struct {
        plan: *tp.planlink.PlanLink,
        local_tok: u64,
        got_tok: u64 = 0,
        got_ctx: i64 = 0,
        fn run(self: *@This()) void {
            self.got_tok = agreeMin(self.plan, self.local_tok) catch 0;
            self.got_ctx = agreeContext(self.plan, null, null, 43008, 2048, 1_048_576, false) catch 0;
        }
    };
    var r1: Runner = .{ .plan = &p1, .local_tok = 2_600_000 };
    const thr = try std.Thread.spawn(.{}, Runner.run, .{&r1});
    const got0_tok = try agreeMin(&p0, 3_400_000);
    const got0_ctx = try agreeContext(&p0, null, 32768, 43008, 2048, 1_048_576, false);
    thr.join();
    try t.expectEqual(@as(u64, 2_600_000), got0_tok);
    try t.expectEqual(@as(u64, 2_600_000), r1.got_tok);
    try t.expectEqual(@as(i64, 32768), got0_ctx);
    try t.expectEqual(@as(i64, 32768), r1.got_ctx);
}
