//! Muse Glimmer's --myelin hook: refused unless a bridge is compiled, attached and detached through it when it is.
const std = @import("std");
const myelin_opts = @import("myelin_build_options");
const adapter = @import("muse_glimmer_myelin");
const api = @import("myelin_api");
const t = std.testing;

const metal_src = @embedFile("muse_glimmer_metal_src");

const Open = struct {
    dir: []const u8 = "/models/muse-glimmer",
    myelin: bool = false,
    myelin_cache_dir: ?[]const u8 = null,
    myelin_no_cache: bool = false,
};

const Lane = struct { myelin: ?api.MyelinHook = null };
const Host = struct { host: ?Lane = .{} };
const Bridge = adapter.BridgeFor(Host);

fn yieldNever(_: ?*anyopaque) bool {
    return false;
}

test "muse myelin: a serve without --myelin is never refused for it" {
    try t.expect(adapter.refusal(Open{}) == null);
    try t.expectEqual(myelin_opts.enabled and myelin_opts.has_muse_glimmer, adapter.compiled);
}

test "muse myelin: --myelin is refused before any open unless a Muse Glimmer bridge is compiled" {
    const why = adapter.refusal(Open{ .myelin = true });
    if (!myelin_opts.enabled) {
        try t.expectEqualStrings(adapter.not_compiled, why.?);
        try t.expect(std.mem.indexOf(u8, why.?, "-Dmyelin=true") != null);
    } else if (!myelin_opts.has_muse_glimmer) {
        try t.expectEqualStrings(adapter.no_bridge, why.?);
    } else try t.expect(why == null);
}

test "muse myelin: the bridge's config carries --myelin, its cache flags and the checkpoint directory" {
    const c = adapter.config(Open{ .myelin = true, .myelin_cache_dir = "/var/evolved", .myelin_no_cache = true });
    try t.expect(c.on);
    try t.expectEqualStrings("/var/evolved", c.cache_dir.?);
    try t.expect(c.no_cache);
    try t.expectEqualStrings("/models/muse-glimmer", c.model_dir);
    try t.expect(!adapter.config(Open{}).on);
}

test "muse myelin: attach installs the hook /v1/myelin/status reads, deinit takes it away" {
    if (comptime adapter.compiled) try attached() else try unattached();
}

fn unattached() !void {
    var h: Host = .{};
    try t.expectError(error.MyelinNotCompiled, Bridge.attach(t.allocator, t.io, &h, adapter.config(Open{ .myelin = true })));
    try t.expect(h.host.?.myelin == null);
}

fn attached() !void {
    var h: Host = .{};
    const br = try Bridge.attach(t.allocator, t.io, &h, adapter.config(Open{ .myelin = true, .myelin_cache_dir = "/c" }));
    try t.expectEqualStrings("/c", br.cfg.cache_dir.?);
    try t.expectEqualStrings("/models/muse-glimmer", br.cfg.model_dir);
    const hook = h.host.?.myelin orelse return error.TestExpectedHook;
    const body = try hook.api.statusJson(t.allocator);
    defer t.allocator.free(body);
    try t.expect(std.mem.indexOf(u8, body, "\"enabled\":true") != null);
    try t.expect(hook.has_work(hook.api.ctx));
    try t.expect(hook.step(hook.api.ctx, null, yieldNever));
    try t.expect(!hook.has_work(hook.api.ctx));
    br.deinit();
    try t.expect(h.host.?.myelin == null);
}

fn at(needle: []const u8) !usize {
    return std.mem.indexOf(u8, metal_src, needle) orelse error.TestNeedleMissing;
}

test "muse myelin: the Metal engine refuses first, attaches before the lane host starts, detaches before the GPU" {
    const head = "pub fn refusal(o: api.Open) ?[]const u8 {\n";
    try t.expect(std.mem.startsWith(u8, metal_src[try at(head) + head.len ..], "    if (myelin.refusal(o)) |why| return why;\n"));
    const attach = try at("if (o.myelin) h.myelin = try myelin.BridgeFor(Host).attach(gpa, io, h, myelin.config(o));");
    try t.expect(attach < try at("try h.host.?.start();"));
    const stop = try at("if (h.started) h.host.?.stop();");
    const detach = try at("if (h.myelin) |bridge| bridge.deinit();");
    try t.expect(stop < detach);
    try t.expect(detach < try at("if (h.metal) |m| m.deinit();"));
    try t.expect(detach < try at("if (h.gpu) |*gpu| gpu.deinit();"));
}
