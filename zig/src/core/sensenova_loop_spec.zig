//! Validated SenseNova `loop_settings` and optional `mhc` config schema shared across backends.
const std = @import("std");

pub const Error = error{
    BadLoopSettings,
    BadMhcConfig,
    MhcCrossesLoopBoundary,
};

pub const Loop = struct {
    start: usize,
    end: usize,
    count: usize,
};

pub const Mhc = struct {
    start: usize,
    end: usize,
    streams: usize,
    iterations: usize,
    fixed_identity: bool,
    pre_scale: f64,
};

pub const Spec = struct {
    loop: Loop,
    mhc: ?Mhc,
};

const mhc_keys = [_][]const u8{ "start", "end", "streams", "iterations", "fixed_identity", "pre_scale" };

fn finiteNum(v: std.json.Value) error{NotFinite}!f64 {
    const f: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |x| x,
        .number_string => |text| std.fmt.parseFloat(f64, text) catch return error.NotFinite,
        else => return error.NotFinite,
    };
    if (!std.math.isFinite(f)) return error.NotFinite;
    return f;
}

fn nonNegUsize(o: std.json.ObjectMap, key: []const u8) error{Bad}!usize {
    const v = o.get(key) orelse return error.Bad;
    if (v != .integer or v.integer < 0) return error.Bad;
    return std.math.cast(usize, v.integer) orelse error.Bad;
}

pub fn parseLoop(root: std.json.ObjectMap, n_layers: usize) Error!Loop {
    const lv = root.get("loop_settings") orelse return error.BadLoopSettings;
    if (lv != .object) return error.BadLoopSettings;
    const o = lv.object;
    if (o.get("use_gate")) |ug| if (ug != .bool or ug.bool) return error.BadLoopSettings;
    const start = nonNegUsize(o, "start") catch return error.BadLoopSettings;
    const end = nonNegUsize(o, "end") catch return error.BadLoopSettings;
    const count = nonNegUsize(o, "eval_count") catch return error.BadLoopSettings;
    if (end <= start or end > n_layers or count == 0) return error.BadLoopSettings;
    const csv = o.get("counts") orelse return error.BadLoopSettings;
    if (csv != .array or csv.array.items.len != 1) return error.BadLoopSettings;
    const c0 = csv.array.items[0];
    if (c0 != .integer or c0.integer < 0 or std.math.cast(usize, c0.integer) != count) return error.BadLoopSettings;
    return .{ .start = start, .end = end, .count = count };
}

pub fn parseMhc(root: std.json.ObjectMap, n_layers: usize, loop: Loop) Error!?Mhc {
    const mv = root.get("mhc") orelse return null;
    if (mv == .null) return null;
    if (mv != .object) return error.BadMhcConfig;
    const o = mv.object;
    var it = o.iterator();
    while (it.next()) |e| {
        var found = false;
        for (mhc_keys) |k| if (std.mem.eql(u8, e.key_ptr.*, k)) {
            found = true;
            break;
        };
        if (!found) return error.BadMhcConfig;
    }
    const ms = nonNegUsize(o, "start") catch return error.BadMhcConfig;
    const me = nonNegUsize(o, "end") catch return error.BadMhcConfig;
    const streams = nonNegUsize(o, "streams") catch return error.BadMhcConfig;
    const iterations = nonNegUsize(o, "iterations") catch return error.BadMhcConfig;
    const fiv = o.get("fixed_identity") orelse return error.BadMhcConfig;
    if (fiv != .bool) return error.BadMhcConfig;
    if (me <= ms or me > n_layers) return error.BadMhcConfig;
    if (streams != 2 and streams != 4) return error.BadMhcConfig;
    if (iterations == 0) return error.BadMhcConfig;
    const pre_scale = if (o.get("pre_scale")) |pv| finiteNum(pv) catch return error.BadMhcConfig else 1.0;
    if (pre_scale <= 0) return error.BadMhcConfig;
    const valid_phase = me <= loop.start or (ms >= loop.start and me <= loop.end) or ms >= loop.end;
    if (!valid_phase) return error.MhcCrossesLoopBoundary;
    return .{
        .start = ms,
        .end = me,
        .streams = streams,
        .iterations = iterations,
        .fixed_identity = fiv.bool,
        .pre_scale = pre_scale,
    };
}

pub fn parse(root: std.json.ObjectMap, n_layers: usize) Error!Spec {
    const loop = try parseLoop(root, n_layers);
    const mhc = try parseMhc(root, n_layers, loop);
    return .{ .loop = loop, .mhc = mhc };
}

test "sensenova_loop_spec: parses valid loop and mhc settings and rejects bad shapes" {
    const a = std.testing.allocator;
    const ok = try std.json.parseFromSlice(std.json.Value, a,
        \\{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2],"use_gate":false,"extra":1},
        \\"mhc":{"start":4,"end":28,"streams":2,"iterations":20,"fixed_identity":false,"pre_scale":1.5}}
    , .{});
    defer ok.deinit();
    const spec = try parse(ok.value.object, 32);
    try std.testing.expectEqual(@as(usize, 4), spec.loop.start);
    try std.testing.expectEqual(@as(usize, 28), spec.loop.end);
    try std.testing.expectEqual(@as(usize, 2), spec.loop.count);
    try std.testing.expectEqual(@as(usize, 2), spec.mhc.?.streams);
    try std.testing.expectEqual(@as(f64, 1.5), spec.mhc.?.pre_scale);

    const cross = try std.json.parseFromSlice(std.json.Value, a,
        \\{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2]},
        \\"mhc":{"start":3,"end":5,"streams":2,"iterations":20,"fixed_identity":false}}
    , .{});
    defer cross.deinit();
    try std.testing.expectError(error.MhcCrossesLoopBoundary, parse(cross.value.object, 32));

    const bad_mhc = try std.json.parseFromSlice(std.json.Value, a,
        \\{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2]},
        \\"mhc":{"start":4,"end":28,"streams":2,"iterations":20,"fixed_identity":false,"unknown":1}}
    , .{});
    defer bad_mhc.deinit();
    try std.testing.expectError(error.BadMhcConfig, parse(bad_mhc.value.object, 32));

    const bad_gate = try std.json.parseFromSlice(std.json.Value, a,
        \\{"loop_settings":{"start":4,"end":28,"eval_count":2,"counts":[2],"use_gate":true}}
    , .{});
    defer bad_gate.deinit();
    try std.testing.expectError(error.BadLoopSettings, parse(bad_gate.value.object, 32));
}
