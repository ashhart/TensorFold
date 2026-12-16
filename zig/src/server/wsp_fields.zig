//! The request's ``wsp`` field: an opt-in weight-space readout_only probe; absent, null or readout_only false is off.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const wsp = @import("lanes").wsp;
const Server = @import("server.zig").Server;
const Cx = errors.Cx;

const keys = [_][]const u8{ "readout_only", "layer", "probes" };

/// The ``wsp`` field as a readout, or null when off; reads nothing and allocates nothing when the field is absent.
pub fn field(cx: *Cx, body: json.Value) errors.Refused!?wsp.Readout {
    const v = body.field("wsp") orelse return null;
    if (v != .object) return cx.refuse("wsp must be an object or null");
    for (v.object.keys()) |k| if (!known(k)) return cx.refuse("wsp takes only readout_only, layer and probes");
    const only = v.get("readout_only") orelse return cx.refuse("wsp needs readout_only: true or false");
    if (only != .bool) return cx.refuse("wsp readout_only must be a boolean");
    if (!only.bool) {
        if (v.object.count() != 1) return cx.refuse("wsp with readout_only false must carry no layer or probes");
        return null;
    }
    const layer = (v.get("layer") orelse return cx.refuse("wsp readout_only needs a layer")).int64() orelse -1;
    if (layer < 0 or layer >= wsp.max_layers) return cx.fail(.request, "wsp layer must be an integer from 0 to {d}", .{wsp.max_layers - 1});
    const list = v.get("probes") orelse return cx.refuse("wsp readout_only needs probes");
    if (list != .array or list.array.len == 0 or list.array.len > wsp.max_probes)
        return cx.fail(.request, "wsp probes must be a list of 1 to {d} probes", .{wsp.max_probes});
    const probes = try cx.a.alloc(wsp.Probe, list.array.len);
    for (list.array, probes) |item, *p| p.* = try probe(cx, item);
    const r: wsp.Readout = .{ .layer = @intCast(layer), .probes = probes };
    r.validate() catch |err| return switch (err) {
        error.WspProbeWidth => cx.fail(.request, "wsp probes must share one width of 1 to {d} weights", .{wsp.max_width}),
        else => cx.refuse("wsp probes must be finite"),
    };
    return r;
}

/// Refuses an asked readout by name: no backend taps hidden rows for probes yet, so default requests alone serve.
pub fn refusal(srv: *const Server, cx: *Cx, body: json.Value) errors.Refused!void {
    if (try field(cx, body)) |_| return refuseFor(cx, srv.backendName());
}

fn refuseFor(cx: *Cx, backend: []const u8) errors.Refused {
    return cx.fail(.request, "wsp readout_only is not supported by backend '{s}': no engine taps hidden rows for probes yet", .{backend});
}

fn known(k: []const u8) bool {
    for (keys) |name| if (std.mem.eql(u8, k, name)) return true;
    return false;
}

fn probe(cx: *Cx, item: json.Value) errors.Refused!wsp.Probe {
    if (item != .object) return cx.refuse("each wsp probe must be an object with weights and an optional bias");
    for (item.object.keys()) |k| if (!std.mem.eql(u8, k, "weights") and !std.mem.eql(u8, k, "bias"))
        return cx.refuse("each wsp probe takes only weights and bias");
    const list = item.get("weights") orelse return cx.refuse("each wsp probe needs weights");
    if (list != .array or list.array.len == 0 or list.array.len > wsp.max_width)
        return cx.fail(.request, "wsp probes must share one width of 1 to {d} weights", .{wsp.max_width});
    const weights = try cx.a.alloc(f32, list.array.len);
    for (list.array, weights) |x, *w| w.* = try number(cx, x);
    const bias = if (item.field("bias")) |b| try number(cx, b) else 0;
    return .{ .weights = weights, .bias = bias };
}

/// A JSON number as f32 (nearest, ties to even); booleans, text and values past f32's range are refused.
fn number(cx: *Cx, v: json.Value) errors.Refused!f32 {
    const x: f64 = switch (v) {
        .int, .float => v.float64() orelse return cx.refuse("wsp probe values must be finite numbers"),
        else => return cx.refuse("wsp probe values must be finite numbers"),
    };
    const narrow: f32 = @floatCast(x);
    if (!std.math.isFinite(x) or !std.math.isFinite(narrow)) return cx.refuse("wsp probe values must be finite numbers");
    return narrow;
}

const t = std.testing;

fn parsed(a: std.mem.Allocator, text: []const u8) !json.Value {
    return (try json.parse(a, text)).ok;
}

test "wsp field: absent, null and readout_only false are off and allocate nothing" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var cx: Cx = .{ .a = failing.allocator() };
    for ([_][]const u8{ "{}", "{\"wsp\":null}", "{\"wsp\":{\"readout_only\":false}}", "{\"model\":\"m\",\"wsp\":null}" }) |b|
        try t.expectEqual(@as(?wsp.Readout, null), try field(&cx, try parsed(a, b)));
    try t.expectEqual(@as(usize, 0), failing.allocations);
}

test "wsp field: readout_only true parses one layer and its probes exactly" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const body = try parsed(cx.a, "{\"wsp\":{\"readout_only\":true,\"layer\":7,\"probes\":[{\"weights\":[1,-0.5,0.1]},{\"weights\":[0,2,3],\"bias\":-1.25}]}}");
    const r = (try field(&cx, body)).?;
    try t.expectEqual(@as(u32, 7), r.layer);
    try t.expectEqual(@as(usize, 2), r.probes.len);
    try t.expectEqualSlices(f32, &.{ 1, -0.5, @as(f32, @floatCast(@as(f64, 0.1))) }, r.probes[0].weights);
    try t.expectEqual(@as(f32, 0), r.probes[0].bias);
    try t.expectEqual(@as(f32, -1.25), r.probes[1].bias);
    try t.expectEqual(@as(f64, 2 * -2 + 3 * 1 - 1.25), try wsp.score(&.{ 5, -2, 1 }, r.probes[1]));
}

test "wsp field: malformed, unbounded and nonfinite asks are refused as requests" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const p = "\"probes\":[{\"weights\":[1,2]}]";
    const bad = [_][]const u8{
        "{\"wsp\":true}",                                                                             "{\"wsp\":[]}",
        "{\"wsp\":{}}",                                                                               "{\"wsp\":{\"readout_only\":1,\"layer\":0," ++ p ++ "}}",
        "{\"wsp\":{\"readout_only\":false,\"layer\":0}}",                                             "{\"wsp\":{\"readout_only\":true,\"steer\":1,\"layer\":0," ++ p ++ "}}",
        "{\"wsp\":{\"readout_only\":true," ++ p ++ "}}",                                              "{\"wsp\":{\"readout_only\":true,\"layer\":-1," ++ p ++ "}}",
        "{\"wsp\":{\"readout_only\":true,\"layer\":1024," ++ p ++ "}}",                               "{\"wsp\":{\"readout_only\":true,\"layer\":1.5," ++ p ++ "}}",
        "{\"wsp\":{\"readout_only\":true,\"layer\":0}}",                                              "{\"wsp\":{\"readout_only\":true,\"layer\":0,\"probes\":[]}}",
        "{\"wsp\":{\"readout_only\":true,\"layer\":0,\"probes\":[[1,2]]}}",                           "{\"wsp\":{\"readout_only\":true,\"layer\":0,\"probes\":[{\"weights\":[]}]}}",
        "{\"wsp\":{\"readout_only\":true,\"layer\":0,\"probes\":[{\"weights\":[1,true]}]}}",          "{\"wsp\":{\"readout_only\":true,\"layer\":0,\"probes\":[{\"weights\":[1,\"2\"]}]}}",
        "{\"wsp\":{\"readout_only\":true,\"layer\":0,\"probes\":[{\"weights\":[1,1e39]}]}}",          "{\"wsp\":{\"readout_only\":true,\"layer\":0,\"probes\":[{\"weights\":[1,2],\"bias\":1e39}]}}",
        "{\"wsp\":{\"readout_only\":true,\"layer\":0,\"probes\":[{\"weights\":[1,2],\"scale\":1}]}}", "{\"wsp\":{\"readout_only\":true,\"layer\":0,\"probes\":[{\"weights\":[1,2]},{\"weights\":[1]}]}}",
    };
    for (bad) |b| {
        cx.kind = .capacity;
        try t.expectError(error.Refused, field(&cx, try parsed(cx.a, b)));
        try t.expectEqual(errors.Kind.request, cx.kind);
        try t.expect(std.mem.startsWith(u8, cx.message, "wsp") or std.mem.startsWith(u8, cx.message, "each wsp"));
    }
    var nine = std.ArrayList(u8).empty;
    try nine.appendSlice(cx.a, "{\"wsp\":{\"readout_only\":true,\"layer\":0,\"probes\":[");
    for (0..wsp.max_probes + 1) |i| try nine.appendSlice(cx.a, if (i == 0) "{\"weights\":[1]}" else ",{\"weights\":[1]}");
    try nine.appendSlice(cx.a, "]}}");
    try t.expectError(error.Refused, field(&cx, try parsed(cx.a, nine.items)));
}

test "wsp field: an asked readout is refused by the backend's name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const refused: errors.Refused!void = refuseFor(&cx, "metal");
    try t.expectError(error.Refused, refused);
    try t.expectEqualStrings("wsp readout_only is not supported by backend 'metal': no engine taps hidden rows for probes yet", cx.message);
}
