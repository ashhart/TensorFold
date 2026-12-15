//! Reviewed SSD pool boundaries and ownership, with actual shared formulas and a recording allocator.
const std = @import("std");
const t = std.testing;
const memory = @import("flashnext_memory");
const layout = @import("src/families/flashnext/fsr_layout.zig");
const Settings = @import("src/families/flashnext/window_config.zig").Settings;
const GiB = memory.GiB;
const Ctx = struct { limit: u64, existing: u64 = 0, extra: u64 = 0, needs_build: bool = false, paired: bool = false, rotary_growth: u64 = 0 };
const inventory: memory.weights_plan.Inventory = .{ .raw = 110 * GiB, .routed = 80 * GiB, .ple = 24 * GiB, .expert_parts = @splat(256 * 1024) };
const settings: Settings = .{ .capacity = 65568, .ssd_experts = 8 * GiB, .ple_on_ssd = true };

fn budget(s: Settings, ctx: Ctx) !memory.Budget {
    const p = try layout.of(inventory, s);
    var resident = inventory;
    resident.raw = p.raw;
    return memory.budgetLiveFor(0, s.capacity, resident, ctx.extra + ctx.existing + p.extra, ctx.existing, s.sibling(ctx.paired));
}

test "SSD regression: SSD budget runs in all and the Linux host shard" {
    const build = @embedFile("build/flashnext_batch_host.zig");
    const ci = @embedFile("build/host_ci.zig");
    try t.expect(std.mem.indexOf(u8, ci, "\"test-flashnext-ssd-budget-host\"") != null);
    try t.expect(std.mem.indexOf(u8, build, "all.dependOn(&bounded_run.step)") != null);
}

test "SSD regression: automatic cache includes unfaulted allocated pool pages" {
    const cache = @import("src/native/flashnext_cache_budget.zig");
    try t.expectEqual(@as(u64, 0), try cache.automatic(24 * GiB, 15 * GiB, 22 * GiB));
    try t.expectEqual(@as(u64, 2 * GiB), try cache.automatic(24 * GiB, 15 * GiB, 20 * GiB));
    try t.expectEqual(@as(u64, 3 * GiB), try cache.automatic(24 * GiB, 19 * GiB, 12 * GiB));
}

test "SSD regression: native automatic pool budget uses the allocated-page ceiling before its receipt" {
    const source = @embedFile("src/native/flashnext_cache_setup.zig");
    try t.expect(std.mem.indexOf(u8, source, "flashnext_cache_budget.zig") != null);
    try t.expect(std.mem.indexOf(u8, source, "budgetUnderMaximum") != null);
    try t.expect(std.mem.indexOf(u8, source, "gib == null") != null);
}

test "SSD regression: fitted placement reprices caller and existing charges before the final budget" {
    const source = @embedFile("src/families/flashnext/engine_load.zig");
    const placed = std.mem.indexOf(u8, source, "placement = try @import(\"fsr_layout.zig\").ofForShape(admitted.shape, admitted.has_mtp, source_inventory,") orelse return error.TestUnexpectedResult;
    const charged = std.mem.indexOfPos(u8, source, placed, "base_extra = try std.math.add") orelse return error.TestUnexpectedResult;
    const priced = std.mem.indexOfPos(u8, source, placed, "plain = try memory.budgetLiveFor") orelse return error.TestUnexpectedResult;
    try t.expect(charged < priced);
}

test "SSD regression: a refused tensor-unit pool retains rotary headroom when a smaller pool permits it" {
    var exact = settings;
    const p = (try layout.of(inventory, exact)).pool.?;
    exact.ssd_experts = 768 * p.stride;
    var ctx: Ctx = .{ .limit = 0, .rotary_growth = 33028 };
    ctx.limit = (try budget(exact, ctx)).steady;
    const fitted = try layout.fit(inventory, settings, ctx);
    try t.expectEqual(@as(?u64, 767 * p.stride), fitted.ssd_experts);
    try t.expect((try budget(fitted, ctx)).steady + ctx.rotary_growth <= ctx.limit);
    try t.expectEqualDeep(exact, try layout.fit(inventory, exact, ctx)); // an admitted request stays exact
}

const fsr = @import("src/core/fsr/arena.zig");
const Source = struct {
    pub fn fileSize(_: @This(), _: usize) !u64 {
        return 4096;
    }
    pub fn readAt(_: @This(), _: usize, out: []u8, _: u64) !usize {
        @memset(out, 0);
        return out.len;
    }
};
fn measured(slots: usize) !usize {
    var peak: @import("src/core/rows_peak_allocator.zig").Peak = .{ .child = t.allocator };
    const A = fsr.Arena(Source);
    const span: @import("src/core/fsr/reader.zig").Span = .{ .file = 0, .offset = 0, .length = 4 };
    const experts: [16]A.Expert = @splat(@splat(span));
    var raw: [9][32]u8 = undefined;
    var slabs: [9][]u8 = undefined;
    for (&slabs, &raw) |*slab, *bytes| slab.* = bytes[0 .. slots * 4];
    var map: [16]i32 = undefined;
    var arena = try A.initMapped(peak.allocator(), .{}, &experts, @splat(4), slabs, &map);
    const bytes = peak.live;
    arena.deinit();
    try t.expectEqual(@as(usize, 0), peak.live);
    return bytes;
}

test "SSD regression: slot metadata covers actual demand and forecast job allocations" {
    const plan = layout.plan;
    const small = try plan.pool(4 * 36, @splat(4), 16, 4);
    const large = try plan.pool(8 * 36, @splat(4), 16, 4);
    const small_live = try measured(4);
    const large_live = try measured(8);
    const small_forecast = if (@hasDecl(layout.plan, "forecastJobs")) try plan.forecastJobs(9, small.slots) else 0;
    const large_forecast = if (@hasDecl(layout.plan, "forecastJobs")) try plan.forecastJobs(9, large.slots) else 0;
    try t.expect(large.metadata + large_forecast - small.metadata - small_forecast >= large_live - small_live);
    const placement = try layout.of(inventory, settings);
    try t.expect(placement.forecast > 0 and placement.forecast <= placement.extra);
    try t.expectEqual(@as(u64, 1 << 20), placement.extra);
}

const Buffer = struct {
    r: *Recording,
    pub fn deinit(b: @This()) void {
        b.r.live -= 1;
        b.r.freed += 1;
    }
};
const Recording = struct {
    live: usize = 0,
    freed: usize = 0,
    calls: usize = 0,
    kept: usize = 0,
    fail_at: usize,
    pub fn allocate(r: *@This(), _: usize) !Buffer {
        r.calls += 1;
        r.live += 1;
        return .{ .r = r };
    }
    pub fn keep(r: *@This(), _: Buffer) !void {
        if (r.calls == r.fail_at) return error.OutOfMemory;
        r.kept += 1;
    }
    fn close(r: *@This()) void {
        r.live -= r.kept;
        r.freed += r.kept;
        r.kept = 0;
    }
};

test "SSD regression: every failed slab registration releases only its unowned buffer" {
    const own = @import("src/families/flashnext/fsr_buffer.zig");
    for ([_]usize{ 3, 9 }) |count| for (1..count + 1) |fail_at| {
        var r: Recording = .{ .fail_at = fail_at };
        for (0..count) |_| _ = own.allocate(&r, 4096) catch break;
        const unowned = r.live - r.kept;
        r.close();
        try t.expectEqual(@as(usize, 0), unowned);
        try t.expectEqual(@as(usize, 0), r.live);
        try t.expectEqual(r.calls, r.freed);
    };
}

test "SSD regression: expert and PLE slabs share the checked ownership handoff" {
    const source = @embedFile("src/families/flashnext/fsr_storage.zig");
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, source, "@import(\"fsr_buffer.zig\").allocate(r, n)"));
}

test {
    _ = @import("src/families/flashnext/fsr_ple_read.zig"); // PLE row batches on the host workers
}

test "SSD regression: a tight ceiling refits around the exact phase table that absent, 0 and 1 select" {
    const env = @import("sys").environment;
    const pb = @import("src/families/flashnext/phase_budget.zig");
    const growth = 33028; // the rotary cache's optional growth on tensor-unit devices
    var ctx: Ctx = .{ .limit = 0 };
    ctx.limit = (try budget(settings, ctx)).steady - 3 * GiB;
    var fits: [3]Settings = undefined;
    var charges: [3]pb.Startup = undefined;
    for ([_]?[]const u8{ null, "0", "1" }, &fits, &charges) |raw, *fitted, *charge| {
        const exact = try env.value(bool, "TF_DRAFT_ROPE_EXACT", raw, false);
        charge.* = try pb.startup(settings.startup_extra, 0, exact, settings.capacity, growth);
        var c = ctx;
        c.extra = charge.extra;
        c.rotary_growth = charge.rotary_growth;
        fitted.* = try layout.fit(inventory, settings, c);
        const again = try pb.startup(fitted.startup_extra, 0, exact, fitted.capacity, growth);
        try t.expectEqual(charge.*, again); // the refitted plan prices the same table
        const final = try budget(fitted.*, c);
        try t.expect(final.steady + again.rotary_growth <= ctx.limit);
        try t.expectEqual(ctx.limit, try memory.admitBudget(ctx.limit, final, false));
    }
    try t.expectEqualDeep(fits[0], fits[1]);
    try t.expectEqual(charges[0], charges[1]);
    try t.expectEqual(pb.Startup{ .extra = settings.startup_extra, .rotary_growth = growth }, charges[0]);
    const table: u64 = (35 + (settings.capacity + 512) * 64) * 4;
    try t.expectEqual(pb.Startup{ .extra = settings.startup_extra + table, .rotary_growth = 0 }, charges[2]);
    try t.expect(fits[2].ssd_experts.? < fits[0].ssd_experts.? and fits[0].ssd_experts.? < settings.ssd_experts.?);
    var late = ctx;
    late.extra = charges[2].extra; // the table charged only after a fit that never saw it
    try t.expectError(error.FlashNextMemoryShortfall, memory.admitBudget(ctx.limit, try budget(fits[0], late), false));
}

test "SSD regression: the loader's plan, SSD fitter and refitted plan share one checked phase charge" {
    _ = @import("src/families/flashnext/phase_budget.zig");
    const source = @embedFile("src/families/flashnext/engine_load.zig");
    const first = std.mem.indexOf(u8, source, "var charge = try pb.startup(selected.startup_extra,") orelse return error.TestUnexpectedResult;
    const planned = std.mem.indexOfPos(u8, source, first, "var requested = try std.math.add(u64, charge.extra, placement.extra);") orelse return error.TestUnexpectedResult;
    const fitter = std.mem.indexOfPos(u8, source, planned, ".extra = charge.extra,") orelse return error.TestUnexpectedResult;
    const growth = std.mem.indexOfPos(u8, source, fitter, ".rotary_growth = if (device.tensorUnits()) charge.rotary_growth else 0") orelse return error.TestUnexpectedResult;
    const placed = std.mem.indexOfPos(u8, source, growth, "placement = try @import(\"fsr_layout.zig\").ofForShape(") orelse return error.TestUnexpectedResult;
    const again = std.mem.indexOfPos(u8, source, placed, "charge = try pb.startup(selected.startup_extra,") orelse return error.TestUnexpectedResult;
    _ = std.mem.indexOfPos(u8, source, again, "requested = try std.math.add(u64, charge.extra, placement.extra);") orelse return error.TestUnexpectedResult;
    try t.expect(std.mem.indexOf(u8, source, "cache.fits(device.tensorUnits() and charge.rotary_growth != 0,") != null);
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, source, "pb.startup("));
    try t.expect(std.mem.indexOf(u8, source, "* 64 * 4") == null);
}
