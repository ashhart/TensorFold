//! Exhaustive formal-spec checks for auth_scope.zig across all 32 Scopes masks, 5 methods, and 8 route classes.
const std = @import("std");
const json = @import("json");
const scope = @import("auth_scope.zig");
const t = std.testing;

fn maskToScopes(mask: u5) scope.Scopes {
    return @bitCast(@as(u8, mask));
}

fn modelMaySwitch(mask: u5) bool {
    const listed = (mask & 16) != 0;
    const admin = (mask & 4) != 0;
    const sw = (mask & 8) != 0;
    return listed and (admin or sw);
}

fn modelAllowsUpgrade(mask: u5) bool {
    return ((mask & 4) != 0) or ((mask & 1) != 0);
}

fn modelAllows(mask: u5, method: u8, route: u8) bool {
    const infer = (mask & 1) != 0;
    const read = (mask & 2) != 0;
    const admin = (mask & 4) != 0;
    if (route == 0) return method == 1 and modelMaySwitch(mask);
    if (admin) return true;
    if (route == 4) {
        if (method == 0) return infer or read;
        if (method == 2) return false;
        return method == 1 and infer;
    }
    if (method == 0) {
        if (route == 1) return infer or read;
        if (route == 6) return infer;
        return route == 2 and read;
    }
    if (method == 2) return route == 6 and infer;
    if (method == 1) return infer and (route == 3 or route == 5 or route == 6);
    if (method == 3) return infer and route == 5;
    return false;
}

fn routePathFor(method: u8, route: u8) []const u8 {
    return switch (route) {
        0 => "/v1/switch",
        1 => "/v1/models",
        2 => "/v1/metrics",
        3 => "/v1/chat/completions",
        4 => "/v1/images/jobs/job_1",
        5 => "/v1/rerank",
        6 => if (method == 1) "/v1/videos" else "/v1/videos/video_0123456789abcdef0123456789abcdef",
        7 => "/v1/internal/private",
        else => unreachable,
    };
}

test "security: auth scopes formal matrix matches AnTT model across all 32 masks x 5 methods x 8 routes" {
    const methods = [_][]const u8{ "GET", "POST", "DELETE", "PUT", "PATCH" };
    for (0..32) |raw| {
        const mask: u5 = @intCast(raw);
        const s = maskToScopes(mask);
        try t.expectEqual(s.inference, (mask & 1) != 0);
        try t.expectEqual(s.read, (mask & 2) != 0);
        try t.expectEqual(s.admin, (mask & 4) != 0);
        try t.expectEqual(s.switching, (mask & 8) != 0);
        try t.expectEqual(s.listed, (mask & 16) != 0);
        try t.expectEqual(modelMaySwitch(mask), scope.maySwitch(s));
        try t.expectEqual(modelAllowsUpgrade(mask), scope.allowsUpgrade(s));
        if (!s.listed) try t.expect(!scope.maySwitch(s));
        for (methods, 0..) |method, mi| {
            for (0..8) |ri| {
                const path = routePathFor(@intCast(mi), @intCast(ri));
                try t.expectEqual(modelAllows(mask, @intCast(mi), @intCast(ri)), scope.allows(s, method, path));
            }
        }
    }
    try t.expect(!scope.maySwitch(scope.full));
    try t.expect(!scope.allows(scope.full, "POST", "/v1/switch"));
    try t.expect(!scope.allows(maskToScopes(17), "GET", "/v1/videos"));
    try t.expect(!scope.allows(maskToScopes(17), "POST", "/v1/videos/video_0123456789abcdef0123456789abcdef"));
    try t.expect(!scope.allows(maskToScopes(17), "DELETE", "/v1/videos/video_0123456789abcdef0123456789abcdef/content"));
}

test "security: auth scopes formal response and witness denials hold across all 32 masks" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const non_obj = (try json.parse(a, "[1]")).ok;
    const stateless = (try json.parse(a, "{\"input\":\"x\",\"store\":false}")).ok;
    const missing_store = (try json.parse(a, "{\"input\":\"x\"}")).ok;
    const store_true = (try json.parse(a, "{\"input\":\"x\",\"store\":true}")).ok;
    const with_prev = (try json.parse(a, "{\"input\":\"x\",\"store\":false,\"previous_response_id\":\"r1\"}")).ok;
    const witness_yes = (try json.parse(a, "{\"prompt\":\"x\",\"execution_witness\":true}")).ok;
    const witness_no = (try json.parse(a, "{\"prompt\":\"x\",\"execution_witness\":false}")).ok;

    for (0..32) |raw| {
        const s = maskToScopes(@intCast(raw));
        for ([_]bool{ false, true }) |conf| {
            try t.expectEqual(@as(?scope.Denial, null), scope.responseDenial(s, conf, non_obj));
            try t.expectEqual(@as(?scope.Denial, null), scope.responseDenial(s, conf, stateless));
            const must_deny = conf or !s.admin;
            const want_store: ?scope.Denial = if (!must_deny) null else if (conf) .confidential_storage else .response_storage;
            const want_hist: ?scope.Denial = if (!must_deny) null else if (conf) .confidential_history else .response_history;
            try t.expectEqual(want_store, scope.responseDenial(s, conf, missing_store));
            try t.expectEqual(want_store, scope.responseDenial(s, conf, store_true));
            try t.expectEqual(want_hist, scope.responseDenial(s, conf, with_prev));
        }
        const want_witness: ?scope.Denial = if (s.admin or s.read) null else .execution_witness;
        try t.expectEqual(want_witness, scope.witnessDenial(s, witness_yes));
        try t.expectEqual(@as(?scope.Denial, null), scope.witnessDenial(s, witness_no));
        try t.expectEqual(@as(?scope.Denial, null), scope.witnessDenial(s, non_obj));
    }
}

test "security: auth scopes formal planted negative control detects unscoped switch regression" {
    const buggy_allows_full_switch = scope.full.admin or scope.full.switching;
    try t.expect(buggy_allows_full_switch);
    try t.expect(!scope.maySwitch(scope.full));
}
