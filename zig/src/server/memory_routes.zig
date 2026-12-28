//! Authenticated, read-only sizing diagnostics; unknown counters and plans are omitted rather than guessed.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const process = @import("process_memory.zig");
const energy = @import("process_energy.zig");
const routes = @import("routes.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub fn get(srv: *Server, conn: *Conn, a: Allocator) !void {
    // --allow-switch: between models there is no engine to read, and the closed one must not be touched
    const model_switch = @import("model_switch.zig");
    _ = model_switch.lockRead(srv); // reports switching, not whether the optional lock was acquired
    const built = memoryBody(srv, a);
    model_switch.unlockRead(srv);
    const one = built catch return conn.sendJson(500, "{\"error\":{\"message\":\"out of memory\",\"type\":\"server_error\"}}");
    routes.sendValue(conn, a, one.code, one.value);
}

const One = struct { code: u16, value: json.Value };

/// The snapshot built under the switch's lock: its info, counters and the name it serves are one generation.
fn memoryBody(srv: *Server, a: Allocator) !One {
    const model_switch = @import("model_switch.zig");
    if (srv.switch_state) |sw| if (model_switch.switching(sw)) {
        const o = try json.newObject(a);
        try o.put(a, "schema_version", try json.intValue(a, 1));
        if (process.read()) |p| {
            const m = try json.newObject(a);
            try m.put(a, "source", .{ .string = "darwin_rusage_info_v4" });
            try m.put(a, "physical_footprint_bytes", try json.intValue(a, p.physical_footprint_bytes));
            try m.put(a, "lifetime_peak_physical_footprint_bytes", try json.intValue(a, p.lifetime_peak_physical_footprint_bytes));
            try o.put(a, "process", .{ .object = m });
        }
        try o.put(a, "switch", try model_switch.object(a, sw));
        const value = try withEnergy(a, .{ .object = o }, energy.read());
        return .{ .code = if (@import("model_switch_install.zig").healthy(sw)) 200 else 503, .value = value };
    };
    var device: ?api.Memory = null;
    var info: api.Info = srv.info;
    var status: api.Status = .{};
    if (srv.idle_manager) |m| {
        device = m.readMemory(srv, false); // the manager lock guards the read; parked: no engine holds device memory
        info = m.readInfo(srv);
        m.readStatus(srv, &status, &.{});
    } else {
        device = srv.engine.memory(false);
        srv.engine.status(&status, &.{});
    }
    const value = try snapshotWithCache(a, info, process.read(), device, status.prompt_cache);
    try @import("session_park_live.zig").put(srv, a, value);
    return .{ .code = 200, .value = try withEnergy(a, value, energy.read()) };
}

/// Adds kernel process energy counters when available; platforms without a sample omit the field.
fn withEnergy(a: Allocator, value: json.Value, sample: ?energy.Snapshot) !json.Value {
    const s = sample orelse return value;
    const m = try json.newObject(a);
    try m.put(a, "source", .{ .string = "darwin_rusage_info_v6" });
    try m.put(a, "energy_nj", try json.intValue(a, s.energy_nj));
    try m.put(a, "user_time_ns", try json.intValue(a, s.user_time_ns));
    try m.put(a, "system_time_ns", try json.intValue(a, s.system_time_ns));
    try value.object.put(a, "energy", .{ .object = m });
    return value;
}

fn snapshot(a: Allocator, info: api.Info, proc: ?process.Snapshot, device: ?api.Memory) !json.Value {
    return snapshotWithCache(a, info, proc, device, null);
}

fn snapshotWithCache(a: Allocator, info: api.Info, proc: ?process.Snapshot, device: ?api.Memory, cache: ?api.Status.PromptCache) !json.Value {
    const o = try json.newObject(a);
    try o.put(a, "schema_version", try json.intValue(a, 1));
    if (info.context_window > 0) try o.put(a, "context_window", try json.intValue(a, info.context_window));
    try o.put(a, "context_fitted", .{ .bool = info.context_fitted });
    try @import("draft_kv.zig").put(a, o, info.draft_kv);
    if (proc) |p| {
        const m = try json.newObject(a);
        try m.put(a, "source", .{ .string = "darwin_rusage_info_v4" });
        try m.put(a, "physical_footprint_bytes", try json.intValue(a, p.physical_footprint_bytes));
        try m.put(a, "lifetime_peak_physical_footprint_bytes", try json.intValue(a, p.lifetime_peak_physical_footprint_bytes));
        try o.put(a, "process", .{ .object = m });
    }
    if (device) |d| {
        const m = try json.newObject(a);
        try m.put(a, "active_bytes", try json.intValue(a, d.active));
        try m.put(a, "cache_bytes", try json.intValue(a, d.cache));
        try m.put(a, "peak_bytes", try json.intValue(a, d.peak));
        try m.put(a, "peak_scope", .{ .string = "since_start_or_health_reset" });
        // a configured bound, not a measurement
        if (d.limit) |limit| try m.put(a, "load_limit_bytes", try json.intValue(a, limit));
        if (info.cuda_pool_after_warmup) |s| {
            const p = try json.newObject(a);
            try p.put(a, "source", .{ .string = "cuda_driver_and_existing_host_budget" });
            try p.put(a, "phase", .{ .string = "after_warmup_with_initial_pool_resident" });
            inline for (@typeInfo(api.CudaPoolSizing).@"struct".field_names) |field|
                try p.put(a, field, try json.intValue(a, @field(s, field)));
            try m.put(a, "pool_after_warmup", .{ .object = p });
        }
        try o.put(a, "device", .{ .object = m });
    }
    if (info.prompt_cache_plan) |plan| {
        const m = try json.newObject(a);
        try m.put(a, "source", .{ .string = @tagName(plan.source) });
        try m.put(a, "budget_bytes", try json.intValue(a, plan.budget_bytes));
        try m.put(a, "explicit_budget", .{ .bool = plan.explicit_budget });
        if (plan.over_cap) |over| try m.put(a, "over_cap", .{ .bool = over });
        inline for (.{ "ram_bytes", "ready_footprint_bytes", "cap_bytes", "room_bytes", "margin_bytes" }) |field| {
            if (@field(plan, field)) |n| try m.put(a, field, try json.intValue(a, n));
        }
        try o.put(a, "prompt_cache_plan", .{ .object = m });
    }
    if (cache) |c| {
        try o.put(a, "prompt_cache_keeping_new_states", .{ .bool = !c.hold });
        try o.put(a, "prompt_cache_hold_reason", if (c.hold) .{ .string = "memory_pressure" } else .null);
    }
    return .{ .object = o };
}

test "energy report serializes all fields for a sample, omits null, and matches host OS" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const absent = try withEnergy(a, .{ .object = try json.newObject(a) }, null);
    try std.testing.expect(absent.get("energy") == null);
    const synthetic = try withEnergy(a, .{ .object = try json.newObject(a) }, .{
        .energy_nj = 859_854_656,
        .user_time_ns = 100_889_083,
        .system_time_ns = 36_417,
    });
    const se = synthetic.get("energy").?.object;
    try std.testing.expectEqual(@as(usize, 4), se.count());
    try std.testing.expectEqualStrings("darwin_rusage_info_v6", se.get("source").?.string);
    try std.testing.expectEqual(@as(i64, 859_854_656), se.get("energy_nj").?.int64().?);
    try std.testing.expectEqual(@as(i64, 100_889_083), se.get("user_time_ns").?.int64().?);
    try std.testing.expectEqual(@as(i64, 36_417), se.get("system_time_ns").?.int64().?);
    const live = try withEnergy(a, .{ .object = try json.newObject(a) }, energy.read());
    if (@import("builtin").os.tag == .macos) {
        if (energy.read() != null) {
            const e = live.get("energy").?.object;
            try std.testing.expectEqualStrings("darwin_rusage_info_v6", e.get("source").?.string);
            try std.testing.expect(e.get("energy_nj").?.int64().? >= 0);
            try std.testing.expect(e.get("user_time_ns").?.int64().? > 0);
            try std.testing.expect(e.get("system_time_ns").?.int64().? > 0);
        }
    } else try std.testing.expect(live.get("energy") == null);
}

test "unknown scopes are omitted and known zero budget remains visible" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const unknown = try snapshot(a, .{}, null, null);
    for ([_][]const u8{ "process", "device", "prompt_cache_plan", "context_window", "draft_kv" }) |field|
        try std.testing.expect(unknown.get(field) == null);
    const zero = try snapshot(a, .{ .prompt_cache_plan = .{ .source = .explicit, .budget_bytes = 0, .explicit_budget = true } }, null, null);
    const plan = zero.get("prompt_cache_plan").?;
    try std.testing.expectEqual(@as(i64, 0), plan.get("budget_bytes").?.int64().?);
    try std.testing.expect(plan.get("ram_bytes") == null);
    try std.testing.expect(plan.get("ready_footprint_bytes") == null);
    try std.testing.expect(plan.get("over_cap") == null);
}

test "process lifetime peak and resettable device peak retain independent scopes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const value = try snapshot(arena.allocator(), .{ .context_window = 8192, .context_fitted = true }, .{ .physical_footprint_bytes = 5, .lifetime_peak_physical_footprint_bytes = 12 }, .{ .active = 2, .cache = 1, .peak = 3 });
    try std.testing.expectEqual(@as(i64, 12), value.get("process").?.get("lifetime_peak_physical_footprint_bytes").?.int64().?);
    try std.testing.expectEqual(@as(i64, 3), value.get("device").?.get("peak_bytes").?.int64().?);
    try std.testing.expectEqualStrings("since_start_or_health_reset", value.get("device").?.get("peak_scope").?.string);
    // no limit configured: the key stays out
    try std.testing.expect(value.get("device").?.get("load_limit_bytes") == null);
}

test "a configured load limit is named as a bound, not folded into the device's measured peak" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const value = try snapshot(arena.allocator(), .{}, null, .{ .active = 2, .peak = 3, .limit = 40 });
    const device = value.get("device").?.object;
    try std.testing.expectEqual(@as(i64, 40), device.get("load_limit_bytes").?.int64().?);
    try std.testing.expectEqual(@as(i64, 3), device.get("peak_bytes").?.int64().?); // the peak stays measured
    try std.testing.expectEqual(@as(usize, 5), device.count());
}

test "physical cache plan preserves the applied sizing inputs without runtime or identity fields" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const value = try snapshot(arena.allocator(), .{ .prompt_cache_plan = .{
        .source = .physical_footprint,
        .budget_bytes = 8,
        .explicit_budget = true,
        .over_cap = true,
        .ram_bytes = 100,
        .ready_footprint_bytes = 60,
        .cap_bytes = 70,
        .room_bytes = 6,
        .margin_bytes = 4,
    } }, null, null);
    const plan = value.get("prompt_cache_plan").?;
    try std.testing.expectEqual(@as(i64, 6), plan.get("room_bytes").?.int64().?);
    try std.testing.expect(plan.get("over_cap").?.bool);
    try std.testing.expectEqual(@as(usize, 9), plan.object.count());
    try std.testing.expectEqual(@as(usize, 3), value.object.count());
}

test "CUDA pool after warmup: device report retains frozen sizing phases and omits the unset scope" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const off = try snapshot(a, .{}, null, .{});
    try std.testing.expect(off.get("device").?.get("pool_after_warmup") == null);
    const on = try snapshot(a, .{ .cuda_pool_after_warmup = .{
        .estimated_free_bytes = 1000,
        .measured_free_bytes = 200,
        .final_free_bytes = 72,
        .reserve_bytes = 64,
        .growth_room_bytes = 136,
        .estimated_pages = 2,
        .measured_pages = 4,
        .page_bytes = 64,
        .page_tokens = 128,
    } }, null, .{});
    const p = on.get("device").?.get("pool_after_warmup").?;
    try std.testing.expectEqualStrings("after_warmup_with_initial_pool_resident", p.get("phase").?.string);
    try std.testing.expectEqual(@as(i64, 1000), p.get("estimated_free_bytes").?.int64().?);
    try std.testing.expectEqual(@as(i64, 200), p.get("measured_free_bytes").?.int64().?);
    try std.testing.expectEqual(@as(i64, 4), p.get("measured_pages").?.int64().?);
    try std.testing.expectEqual(@as(i64, 136), p.get("growth_room_bytes").?.int64().?);
    try std.testing.expectEqual(@as(i64, 72), p.get("final_free_bytes").?.int64().?);
}

test "memory pressure: /memory says whether new prompt states are kept and why not" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const normal = try snapshotWithCache(a, .{}, null, null, .{});
    try std.testing.expect(normal.get("prompt_cache_keeping_new_states").?.bool);
    try std.testing.expect(normal.get("prompt_cache_hold_reason").? == .null);
    const held = try snapshotWithCache(a, .{}, null, null, .{ .hold = true });
    try std.testing.expect(!held.get("prompt_cache_keeping_new_states").?.bool);
    try std.testing.expectEqualStrings("memory_pressure", held.get("prompt_cache_hold_reason").?.string);
    const absent = try snapshot(a, .{}, null, null);
    try std.testing.expect(absent.get("prompt_cache_keeping_new_states") == null);
    try std.testing.expect(absent.get("prompt_cache_hold_reason") == null);
}

test "memory report gives the draft KV capacity and type independently of device totals" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const value = try snapshot(arena.allocator(), .{ .draft_kv = .{ .bytes = 4096, .dtype = .f16, .scope = .rank } }, null, null);
    const kv = value.get("draft_kv").?;
    try std.testing.expectEqual(@as(i64, 4096), kv.get("bytes").?.int64().?);
    try std.testing.expectEqualStrings("f16", kv.get("dtype").?.string);
    try std.testing.expectEqualStrings("rank", kv.get("scope").?.string);
}
