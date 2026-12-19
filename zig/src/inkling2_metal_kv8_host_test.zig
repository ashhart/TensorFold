//! Inkling 2 Mini Metal 8-bit global KV contract on any host: layout, budget, codec, admission and serving isolation.
const std = @import("std");

test {
    _ = @import("families/inkling2/metal/kv8_global.zig");
}

/// `index` of `needle` in `hay`, which must hold it exactly once.
fn once(hay: []const u8, needle: []const u8) !usize {
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, hay, needle));
    return std.mem.indexOf(u8, hay, needle).?;
}

test "inkling2 metal kv8: serving still refuses --kv-cache fp8 on Metal before the Inkling 2 opens, and nothing serves the contract" {
    const metal = @embedFile("native/metal.zig");
    const check = try once(metal, "    if (try refusal(a, o, dense)) |why| {");
    const loop = try once(metal, ".inkling2_loop => return openOrDay0(a, gpa, io, o, problem, try @import(\"tensorfold\").inkling2_native.open(a, gpa, io, o, problem)),");
    const small = try once(metal, ".inkling2_small => return openOrDay0(a, gpa, io, o, problem, try @import(\"tensorfold\").inkling2_small_native.open(a, gpa, io, o, problem)),");
    const rule = try once(metal, "    if (o.kv8) return \"--kv-cache fp8 keeps fp8 caches on CUDA; the Metal engines keep bf16: serve without it\";");
    const body = try once(metal, "fn refusal(a: Allocator, o: api.Open, dense: bool) !?[]const u8 {");
    try std.testing.expect(check < loop and check < small and body < rule and rule - body < 400);
    const served = [_][]const u8{ @embedFile("families/inkling2/metal/state.zig"), @embedFile("families/inkling2/metal/backend.zig"), @embedFile("families/inkling2/metal/prefill.zig"), @embedFile("families/inkling2/metal/model.zig"), @embedFile("families/inkling2/metal/host_test.zig"), @embedFile("native/inkling2.zig"), metal };
    for (served) |src| try std.testing.expect(std.mem.indexOf(u8, src, "kv8_global") == null);
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("families/inkling2/metal/state.zig"), "kv_width * 2") != null);
}
