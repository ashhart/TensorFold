const std = @import("std");
const t = std.testing;
const api = @import("pool.zig");
const Pool = api.Pool;
const Action = api.Action;
const sha: [32]u8 = @splat(0x51);

fn spec(id: u64) api.ModelSpec {
    return .{ .model_id = id, .weight_revision_sha = sha, .vram_bytes = 1, .ram_bytes = 1, .reload_cost_ms = 10 };
}

fn add(pool: *Pool, ids: []const u64) !void {
    for (ids) |id| try pool.registerModel(spec(id));
}

fn modelIndex(models: []const api.Model, id: u64) !usize {
    for (models, 0..) |model, i| if (model.model_id == id) return i;
    return error.MissingActionModel;
}

fn checkUsage(pool: *const Pool, models: []const api.Model) !api.Usage {
    var vram: u128 = 0;
    var ram: u128 = 0;
    for (models) |model| switch (model.state) {
        .awake_vram => vram += model.vram_bytes,
        .sleeping_ram => ram += model.ram_bytes,
        .cold_nvme => {},
    };
    try t.expect(vram <= pool.vram_budget_bytes);
    try t.expect(ram <= pool.ram_budget_bytes);
    return .{ .vram_bytes = @intCast(vram), .ram_bytes = @intCast(ram) };
}

// Replay every action independently, checking protection and both budgets at every prefix.
fn checkPlan(pool: *const Pool, plan: *const api.TransitionPlan, id: u64, tick: u64) !void {
    const models = try t.allocator.dupe(api.Model, pool.models.items);
    defer t.allocator.free(models);
    for (plan.actions) |action| {
        const model_id = switch (action) {
            inline else => |value| value,
        };
        const model = &models[try modelIndex(models, model_id)];
        switch (action) {
            .sleep => {
                try t.expectEqual(api.State.awake_vram, model.state);
                try t.expect(!model.pinned and model.active_requests == 0 and model_id != id);
                model.state = .sleeping_ram;
            },
            .evict_ram => {
                try t.expect(model.state != .cold_nvme);
                try t.expect(!model.pinned and model.active_requests == 0 and model_id != id);
                model.state = .cold_nvme;
            },
            .wake => {
                try t.expectEqual(id, model_id);
                try t.expectEqual(api.State.sleeping_ram, model.state);
                model.state = .awake_vram;
            },
            .load_cold => {
                try t.expectEqual(id, model_id);
                try t.expectEqual(api.State.cold_nvme, model.state);
                model.state = .awake_vram;
            },
        }
        _ = try checkUsage(pool, models);
    }
    models[try modelIndex(models, id)].last_used_tick = tick;
    try t.expectEqualDeep(models, plan._models);
    try t.expectEqualDeep(try checkUsage(pool, models), plan._usage);
}

fn step(pool: *Pool, id: u64, tick: u64, expected: []const Action) !void {
    const generation = pool.generation;
    var plan = try pool.ensureAwake(id, sha, tick);
    defer plan.deinit();
    try t.expectEqual(generation, pool.generation);
    try t.expectEqualDeep(expected, plan.actions);
    try checkPlan(pool, &plan, id, tick);
    try pool.commit(&plan);
    try t.expectEqualDeep(plan._models, pool.models.items);
    try t.expectEqualDeep(try checkUsage(pool, pool.models.items), pool.usage);
}

test "coder vision reasoner cycle uses only RAM wakes after warming" {
    var pool = Pool.init(t.allocator, 1, 3);
    defer pool.deinit();
    try add(&pool, &.{ 1, 2, 3 });
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 2, &.{ .{ .sleep = 1 }, .{ .load_cold = 2 } });
    try step(&pool, 3, 3, &.{ .{ .sleep = 2 }, .{ .load_cold = 3 } });
    var previous: u64 = 3;
    for (4..100) |tick| {
        const id: u64 = (tick - 1) % 3 + 1;
        try step(&pool, id, tick, &.{ .{ .sleep = previous }, .{ .wake = id } });
        previous = id;
    }
}

test "active refcounts prevent sleep until every request releases" {
    var pool = Pool.init(t.allocator, 1, 3);
    defer pool.deinit();
    try add(&pool, &.{ 1, 2 });
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try pool.acquireRequest(1);
    try pool.acquireRequest(1);
    try t.expectError(error.InsufficientVramWithActiveRequests, pool.ensureAwake(2, sha, 2));
    try pool.releaseRequest(1);
    try t.expectError(error.InsufficientVramWithActiveRequests, pool.ensureAwake(2, sha, 2));
    try pool.releaseRequest(1);
    try t.expectError(error.RequestUnderflow, pool.releaseRequest(1));
    try step(&pool, 2, 2, &.{ .{ .sleep = 1 }, .{ .load_cold = 2 } });
    try t.expectError(error.ModelNotAwake, pool.acquireRequest(1));
    try t.expectError(error.ModelNotAwake, pool.releaseRequest(1));
}

test "pinned awake model blocks reclamation and pinned target can wake" {
    var pool = Pool.init(t.allocator, 1, 2);
    defer pool.deinit();
    try add(&pool, &.{ 1, 2 });
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try pool.setPinned(1, true);
    try t.expectError(error.InsufficientVramWithActiveRequests, pool.ensureAwake(2, sha, 2));
    try pool.setPinned(1, false);
    try step(&pool, 2, 2, &.{ .{ .sleep = 1 }, .{ .load_cold = 2 } });
    try pool.setPinned(1, true);
    try step(&pool, 1, 3, &.{ .{ .sleep = 2 }, .{ .wake = 1 } });
}

test "every revision bit is checked for cold sleeping and awake models without mutation" {
    var pool = Pool.init(t.allocator, 1, 3);
    defer pool.deinit();
    try add(&pool, &.{ 1, 2, 3 });
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 2, &.{ .{ .sleep = 1 }, .{ .load_cold = 2 } });
    const before = try t.allocator.dupe(api.Model, pool.models.items);
    defer t.allocator.free(before);
    const generation = pool.generation;
    for (1..4) |id| for (0..256) |bit| {
        var wrong = sha;
        wrong[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        try t.expectError(error.RevisionMismatch, pool.ensureAwake(id, wrong, 3));
        try t.expectEqualDeep(before, pool.models.items);
        try t.expectEqual(generation, pool.generation);
        try t.expectEqual(@as(u64, 2), pool.last_tick);
    };
}

test "oldest sleeping model spills before the next sleep" {
    var pool = Pool.init(t.allocator, 1, 2);
    defer pool.deinit();
    try add(&pool, &.{ 1, 2, 3, 4 });
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 2, &.{ .{ .sleep = 1 }, .{ .load_cold = 2 } });
    try step(&pool, 3, 3, &.{ .{ .sleep = 2 }, .{ .load_cold = 3 } });
    try step(&pool, 4, 4, &.{ .{ .evict_ram = 1 }, .{ .sleep = 3 }, .{ .load_cold = 4 } });
    try t.expectEqual(api.State.cold_nvme, (try pool.getModel(1)).state);
    try step(&pool, 1, 5, &.{ .{ .evict_ram = 2 }, .{ .sleep = 4 }, .{ .load_cold = 1 } });
}

test "RAM eviction skips pinned sleeping models" {
    var pool = Pool.init(t.allocator, 1, 2);
    defer pool.deinit();
    try add(&pool, &.{ 1, 2, 3, 4 });
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 2, &.{ .{ .sleep = 1 }, .{ .load_cold = 2 } });
    try pool.setPinned(1, true);
    try step(&pool, 3, 3, &.{ .{ .sleep = 2 }, .{ .load_cold = 3 } });
    try step(&pool, 4, 4, &.{ .{ .evict_ram = 2 }, .{ .sleep = 3 }, .{ .load_cold = 4 } });
    try t.expectEqual(api.State.sleeping_ram, (try pool.getModel(1)).state);
}

test "sleeping target is preserved when RAM has no staging room" {
    var pool = Pool.init(t.allocator, 1, 1);
    defer pool.deinit();
    try add(&pool, &.{ 1, 2 });
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 2, &.{ .{ .sleep = 1 }, .{ .load_cold = 2 } });
    try step(&pool, 1, 3, &.{ .{ .evict_ram = 2 }, .{ .wake = 1 } });
}

test "zero RAM and oversized RAM models fall back directly to NVMe" {
    for ([_]u64{ 0, 1 }) |ram_budget| {
        var pool = Pool.init(t.allocator, 1, ram_budget);
        defer pool.deinit();
        var large = spec(1);
        large.ram_bytes = 2;
        try pool.registerModel(large);
        try pool.registerModel(spec(2));
        try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
        try step(&pool, 2, 2, &.{ .{ .evict_ram = 1 }, .{ .load_cold = 2 } });
    }
}

test "impossible staging preserves all existing sleeping copies" {
    var pool = Pool.init(t.allocator, 1, 2);
    defer pool.deinit();
    try add(&pool, &.{ 1, 2 });
    var large = spec(3);
    large.ram_bytes = 3;
    try pool.registerModel(large);
    try pool.registerModel(spec(4));
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 2, &.{ .{ .sleep = 1 }, .{ .load_cold = 2 } });
    try step(&pool, 3, 3, &.{ .{ .sleep = 2 }, .{ .load_cold = 3 } });
    try step(&pool, 4, 4, &.{ .{ .evict_ram = 3 }, .{ .load_cold = 4 } });
}

test "reload cost can outweigh age and fractional scores are not truncated" {
    var pool = Pool.init(t.allocator, 2, 3);
    defer pool.deinit();
    var expensive = spec(1);
    expensive.reload_cost_ms = 100;
    var cheap = spec(2);
    cheap.reload_cost_ms = 1;
    try pool.registerModel(expensive);
    try pool.registerModel(cheap);
    try pool.registerModel(spec(3));
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 9, &.{.{ .load_cold = 2 }});
    try step(&pool, 3, 11, &.{ .{ .sleep = 2 }, .{ .load_cold = 3 } });
    var fraction = Pool.init(t.allocator, 2, 3);
    defer fraction.deinit();
    var first = spec(20);
    first.reload_cost_ms = 4;
    var second = spec(10);
    second.reload_cost_ms = 3;
    try fraction.registerModel(first);
    try fraction.registerModel(second);
    try fraction.registerModel(spec(30));
    try step(&fraction, 20, 1, &.{.{ .load_cold = 20 }});
    try step(&fraction, 10, 2, &.{.{ .load_cold = 10 }});
    try step(&fraction, 30, 4, &.{ .{ .sleep = 20 }, .{ .load_cold = 30 } });
}

test "equal weighted scores use the lowest model id" {
    var pool = Pool.init(t.allocator, 2, 3);
    defer pool.deinit();
    var first = spec(20);
    first.reload_cost_ms = 4;
    var second = spec(10);
    second.reload_cost_ms = 2;
    try pool.registerModel(first);
    try pool.registerModel(second);
    try pool.registerModel(spec(30));
    try step(&pool, 20, 1, &.{.{ .load_cold = 20 }});
    try step(&pool, 10, 2, &.{.{ .load_cold = 10 }});
    try step(&pool, 30, 3, &.{ .{ .sleep = 10 }, .{ .load_cold = 30 } });
}

test "registration order cannot affect awake or sleeping tie breaks" {
    const orders = [_][4]u64{ .{ 1, 2, 3, 4 }, .{ 4, 3, 2, 1 }, .{ 2, 4, 1, 3 }, .{ 3, 1, 4, 2 } };
    for (orders) |order| {
        var pool = Pool.init(t.allocator, 2, 2);
        defer pool.deinit();
        try add(&pool, &order);
        try step(&pool, 2, 1, &.{.{ .load_cold = 2 }});
        try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
        var large = spec(5);
        large.vram_bytes = 2;
        try pool.registerModel(large);
        try step(&pool, 5, 2, &.{ .{ .sleep = 1 }, .{ .sleep = 2 }, .{ .load_cold = 5 } });
        try step(&pool, 3, 3, &.{ .{ .evict_ram = 1 }, .{ .sleep = 5 }, .{ .load_cold = 3 } });
    }
}

test "multiple RAM evictions precede a large sleep" {
    var pool = Pool.init(t.allocator, 3, 3);
    defer pool.deinit();
    try add(&pool, &.{ 1, 2, 3 });
    for ([_]u64{ 4, 5 }) |id| {
        var large = spec(id);
        large.vram_bytes = 3;
        large.ram_bytes = 3;
        try pool.registerModel(large);
    }
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 2, &.{.{ .load_cold = 2 }});
    try step(&pool, 3, 3, &.{.{ .load_cold = 3 }});
    try step(&pool, 4, 4, &.{ .{ .sleep = 1 }, .{ .sleep = 2 }, .{ .sleep = 3 }, .{ .load_cold = 4 } });
    try step(&pool, 5, 5, &.{ .{ .evict_ram = 1 }, .{ .evict_ram = 2 }, .{ .evict_ram = 3 }, .{ .sleep = 4 }, .{ .load_cold = 5 } });
}

test "insufficient freeable VRAM refuses without partially sleeping an idle model" {
    var pool = Pool.init(t.allocator, 2, 3);
    defer pool.deinit();
    try add(&pool, &.{ 1, 2 });
    var large = spec(3);
    large.vram_bytes = 2;
    try pool.registerModel(large);
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 2, &.{.{ .load_cold = 2 }});
    try pool.acquireRequest(2);
    const generation = pool.generation;
    try t.expectError(error.InsufficientVramWithActiveRequests, pool.ensureAwake(3, sha, 3));
    try t.expectEqual(api.State.awake_vram, (try pool.getModel(1)).state);
    try t.expectEqual(generation, pool.generation);
    try t.expectEqual(@as(u64, 2), pool.usage.vram_bytes);
}

test "planning can be abandoned and an awake hit only updates recency on commit" {
    var pool = Pool.init(t.allocator, 1, 1);
    defer pool.deinit();
    try add(&pool, &.{1});
    var abandoned = try pool.ensureAwake(1, sha, 10);
    abandoned.deinit();
    try t.expectEqual(api.State.cold_nvme, (try pool.getModel(1)).state);
    try t.expectEqual(@as(u64, 0), pool.last_tick);
    try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
    try pool.acquireRequest(1);
    try step(&pool, 1, 2, &.{});
    try t.expectEqual(@as(u32, 1), (try pool.getModel(1)).active_requests);
    try t.expectEqual(@as(u64, 2), (try pool.getModel(1)).last_used_tick);
}

test "request pin registration and competing commits invalidate existing plans" {
    for (0..5) |change| {
        var pool = Pool.init(t.allocator, 1, 2);
        defer pool.deinit();
        try add(&pool, &.{ 1, 2 });
        try step(&pool, 1, 1, &.{.{ .load_cold = 1 }});
        if (change == 1) try pool.acquireRequest(1);
        var plan = try pool.ensureAwake(if (change == 1) 1 else 2, sha, 2);
        defer plan.deinit();
        switch (change) {
            0 => try pool.acquireRequest(1),
            1 => try pool.releaseRequest(1),
            2 => try pool.setPinned(1, true),
            3 => try pool.registerModel(spec(3)),
            else => try step(&pool, 1, 2, &.{}),
        }
        try t.expectError(error.StalePlan, pool.commit(&plan));
        try t.expectEqual(api.State.awake_vram, (try pool.getModel(1)).state);
    }
}

test "plans reject another pool and duplicate commits" {
    var one = Pool.init(t.allocator, 1, 1);
    defer one.deinit();
    var two = Pool.init(t.allocator, 1, 1);
    defer two.deinit();
    try add(&one, &.{1});
    try add(&two, &.{1});
    var plan = try one.ensureAwake(1, sha, 0);
    defer plan.deinit();
    try t.expectError(error.StalePlan, two.commit(&plan));
    try one.commit(&plan);
    try t.expectError(error.StalePlan, one.commit(&plan));
}

test "unknown ids duplicate ids and zero geometry fail closed" {
    var pool = Pool.init(t.allocator, 0, 0);
    defer pool.deinit();
    try t.expectError(error.UnknownModelId, pool.getModel(1));
    try t.expectError(error.UnknownModelId, pool.ensureAwake(1, sha, 0));
    try t.expectError(error.UnknownModelId, pool.acquireRequest(1));
    try t.expectError(error.UnknownModelId, pool.releaseRequest(1));
    try t.expectError(error.UnknownModelId, pool.setPinned(1, true));
    for (0..4) |field| {
        var invalid = spec(1);
        switch (field) {
            0 => invalid.model_id = 0,
            1 => invalid.vram_bytes = 0,
            2 => invalid.ram_bytes = 0,
            else => invalid.reload_cost_ms = 0,
        }
        try t.expectError(error.InvalidModel, pool.registerModel(invalid));
    }
    try pool.registerModel(spec(1));
    try t.expectError(error.DuplicateModelId, pool.registerModel(spec(1)));
    try t.expectError(error.InsufficientVramWithActiveRequests, pool.ensureAwake(1, sha, 0));
    try t.expectEqual(@as(usize, 1), pool.models.items.len);
    try t.expectEqualDeep(api.Usage{}, pool.usage);
}

test "maximum byte counts and ticks cannot overflow accounting or weighted comparisons" {
    const max = std.math.maxInt(u64);
    var pool = Pool.init(t.allocator, max, max);
    defer pool.deinit();
    var large = spec(max);
    large.vram_bytes = max;
    large.ram_bytes = max;
    large.reload_cost_ms = std.math.maxInt(u32);
    try pool.registerModel(large);
    try pool.registerModel(spec(2));
    try step(&pool, max, 0, &.{.{ .load_cold = max }});
    try step(&pool, 2, max - 1, &.{ .{ .sleep = max }, .{ .load_cold = 2 } });
    try step(&pool, max, max, &.{ .{ .evict_ram = 2 }, .{ .wake = max } });
    try t.expectError(error.TickRegression, pool.ensureAwake(max, sha, max - 1));
    try step(&pool, max, max, &.{});
}

test "request and generation overflows leave metadata unchanged" {
    var pool = Pool.init(t.allocator, 1, 1);
    defer pool.deinit();
    try pool.registerModel(spec(1));
    try step(&pool, 1, 0, &.{.{ .load_cold = 1 }});
    pool.models.items[0].active_requests = std.math.maxInt(u32);
    try t.expectError(error.RequestOverflow, pool.acquireRequest(1));
    try t.expectEqual(std.math.maxInt(u32), (try pool.getModel(1)).active_requests);
    pool.generation = std.math.maxInt(u64);
    try t.expectError(error.GenerationOverflow, pool.releaseRequest(1));
    try t.expectError(error.GenerationOverflow, pool.setPinned(1, true));
    try t.expectError(error.GenerationOverflow, pool.registerModel(spec(2)));
    try t.expectError(error.GenerationOverflow, pool.ensureAwake(1, sha, 1));
    try t.expectEqual(@as(usize, 1), pool.models.items.len);
    try t.expect(!(try pool.getModel(1)).pinned);
}

fn allocationStep(pool: *Pool, id: u64, tick: u64) !void {
    const before = try t.allocator.dupe(api.Model, pool.models.items);
    defer t.allocator.free(before);
    const generation = pool.generation;
    const usage = pool.usage;
    const last_tick = pool.last_tick;
    var plan = pool.ensureAwake(id, sha, tick) catch |err| {
        try t.expectEqualDeep(before, pool.models.items);
        try t.expectEqualDeep(usage, pool.usage);
        try t.expectEqual(last_tick, pool.last_tick);
        try t.expectEqual(generation, pool.generation);
        return err;
    };
    defer plan.deinit();
    try checkPlan(pool, &plan, id, tick);
    try pool.commit(&plan);
}

fn allocationScenario(allocator: std.mem.Allocator) !void {
    var pool = Pool.init(allocator, 5, 5);
    defer pool.deinit();
    for (1..13) |id| {
        const generation = pool.generation;
        var entry = spec(id);
        if (id > 10) {
            entry.vram_bytes = 5;
            entry.ram_bytes = 5;
        }
        pool.registerModel(entry) catch |err| {
            try t.expectEqual(id - 1, pool.models.items.len);
            try t.expectEqual(generation, pool.generation);
            return err;
        };
    }
    for (1..11) |id| try allocationStep(&pool, id, id);
    try allocationStep(&pool, 11, 11);
    try allocationStep(&pool, 12, 12);
    try allocationStep(&pool, 11, 13);
    try allocationStep(&pool, 11, 14);
}

test "all allocation failures preserve pool state and release every plan allocation" {
    try t.checkAllAllocationFailures(t.allocator, allocationScenario, .{});
}

test "large weighted scores use cross products wider than u64" {
    var pool = Pool.init(t.allocator, 2, 2);
    defer pool.deinit();
    var expensive = spec(1);
    expensive.reload_cost_ms = std.math.maxInt(u32);
    var cheaper = spec(2);
    cheaper.reload_cost_ms = std.math.maxInt(u32) - 1;
    try pool.registerModel(expensive);
    try pool.registerModel(cheaper);
    try pool.registerModel(spec(3));
    try step(&pool, 1, 0, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 0, &.{.{ .load_cold = 2 }});
    try step(&pool, 3, std.math.maxInt(u64), &.{ .{ .sleep = 2 }, .{ .load_cold = 3 } });
}

test "protected VRAM can coexist with admissions that reclaim enough idle VRAM" {
    var pool = Pool.init(t.allocator, 3, 3);
    defer pool.deinit();
    var pinned = spec(1);
    pinned.pinned = true;
    try pool.registerModel(pinned);
    try add(&pool, &.{ 2, 3, 4 });
    try step(&pool, 1, 0, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 0, &.{.{ .load_cold = 2 }});
    try pool.acquireRequest(2);
    try step(&pool, 3, 0, &.{.{ .load_cold = 3 }});
    try step(&pool, 4, 1, &.{ .{ .sleep = 3 }, .{ .load_cold = 4 } });
    try t.expectEqual(api.State.awake_vram, (try pool.getModel(1)).state);
    try t.expectEqual(@as(u32, 1), (try pool.getModel(2)).active_requests);
}

test "fully pinned RAM forces direct cold eviction without dropping the pinned copy" {
    var pool = Pool.init(t.allocator, 1, 1);
    defer pool.deinit();
    try add(&pool, &.{ 1, 2, 3 });
    try t.expectError(error.ModelNotAwake, pool.acquireRequest(1));
    try t.expectError(error.ModelNotAwake, pool.releaseRequest(1));
    try step(&pool, 1, 0, &.{.{ .load_cold = 1 }});
    try step(&pool, 2, 1, &.{ .{ .sleep = 1 }, .{ .load_cold = 2 } });
    try pool.setPinned(1, true);
    try step(&pool, 3, 2, &.{ .{ .evict_ram = 2 }, .{ .load_cold = 3 } });
    try t.expectEqual(api.State.sleeping_ram, (try pool.getModel(1)).state);
}
