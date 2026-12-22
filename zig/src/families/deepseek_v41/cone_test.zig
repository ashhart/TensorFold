//! Host tests of the cone's gate (#3367): the plan holds a cone call's programs, stash included; refusals by name.

const std = @import("std");
const t = std.testing;
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const buffers = @import("buffers.zig");
const calls = @import("block_calls.zig");
const ced = @import("ced.zig");
const check = @import("calls_check.zig");
const cone = @import("cone.zig");
const fp = @import("forward_prefill.zig");
const pk = @import("serve_knobs.zig");
const Config = @import("config.zig").Config;

/// Every role the calls `cs` use is planned at least as large as they need.
fn covered(a: std.mem.Allocator, cs: []const calls.Call, p: *const buffers.Plan) !void {
    var need: buffers.Plan = .{ .a = a };
    try need.add(cs);
    for (need.sizes.keys(), need.sizes.values()) |role, bytes| {
        const have = p.sizes.get(role) orelse 0;
        if (have < bytes) std.debug.print("cone plan: {s}: need {d}, planned {d}\n", .{ role, bytes, have });
        try t.expect(have >= bytes);
    }
}

test "cone plan: every program of a cone call is planned, the stash ring included at the cone's rows" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    var layers: [25]u32 = undefined;
    for (&layers, 0..) |*l, i| l.* = @intCast(i);
    const o: block.Options = .{ .gm_v2 = .one, .limit = 299008, .rope_rows = 301056, .index_budget = 64 << 20, .taps = true, .stash_rows = try cone.ring(&cfg) };
    var f = @import("forward.zig").Forward.init(a, &cfg, &w, o, undefined, undefined);
    f.layers = &layers;
    var state: fp.State = .{ .mode = .cone };
    f.prefill_state = &state;
    var p: buffers.Plan = .{ .a = a };
    try fp.planPrograms(&f, &p, 2048, &layers);
    // the stash: the plan holds the cone's ring, role by role, not replay's 128 rows
    var bytes: u64 = 0;
    for (ced.roles) |role| bytes += p.sizes.get(role) orelse return error.TestUnexpectedResult;
    try t.expectEqual(cone.stashBytes(&cfg, o.stash_rows), bytes);
    const d = try ced.decoderStart(&cfg);
    // every row count of an encoder segment (2 starts) and a decoder pass (1..2,048, 3 starts): the plan holds them all
    var n: i64 = 1;
    while (n <= 2048) : (n += 1) {
        var tmp = std.heap.ArenaAllocator.init(t.allocator);
        defer tmp.deinit();
        const ta = tmp.allocator();
        for ([_]i64{ 0, 65536 }) |start| covered(ta, try bp.emitReplay(ta, &cfg, &w, o, layers[0 .. d + 1], n, start, .encoder), &p) catch |e| {
            std.debug.print("cone plan: encoder segment of {d} rows at {d}\n", .{ n, start });
            return e;
        };
        for ([_]i64{ 2672, 65536, 182720 }) |start| covered(ta, try bp.emitCone(ta, &cfg, &w, o, layers[d..], n, start, start - 2672), &p) catch |e| {
            std.debug.print("cone plan: decoder pass of {d} rows at {d}\n", .{ n, start });
            return e;
        };
    }
}

test "cone plan: a short pass at the last start it can run is covered too (the row table's representatives)" {
    // one pass per call segment at runtime (cone.pass), any length and start; the table's rows are the class reps
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    var layers: [25]u32 = undefined;
    for (&layers, 0..) |*l, i| l.* = @intCast(i);
    const o: block.Options = .{ .gm_v2 = .one, .limit = 299008, .rope_rows = 301056, .index_budget = 64 << 20, .taps = true, .stash_rows = try cone.ring(&cfg) };
    var f = @import("forward.zig").Forward.init(a, &cfg, &w, o, undefined, undefined);
    f.layers = &layers;
    var state: fp.State = .{ .mode = .cone };
    f.prefill_state = &state;
    var p: buffers.Plan = .{ .a = a };
    try fp.planPrograms(&f, &p, 2048, &layers);
    const d = try ced.decoderStart(&cfg);
    for ([_]u32{ 1, 15, 16, 17, 31, 32, 33, 126, 127, 128, 129, 2048 }) |n| {
        const top = try fp.lastStart(&f, layers[d..], n, .decoder);
        for ([_]i64{ 0, top }) |start| {
            var tmp = std.heap.ArenaAllocator.init(t.allocator);
            defer tmp.deinit();
            const ta = tmp.allocator();
            covered(ta, try bp.emitCone(ta, &cfg, &w, o, layers[d..], n, start, start), &p) catch |e| {
                std.debug.print("cone plan: decoder pass of {d} rows at {d}\n", .{ n, start });
                return e;
            };
        }
    }
}

test "cone: the boot path prices the stash and refuses through the served functions" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    const ring: i64 = @intCast(try cone.ring(&cfg));
    var o: block.Options = .{ .stash_rows = ring };
    var f = @import("forward.zig").Forward.init(a, &cfg, &w, o, undefined, undefined);
    var state: fp.State = .{ .mode = .cone };
    f.prefill_state = &state;
    // the price: the served wrapper adds the ring in cone mode and nothing in full mode
    const cone_fp = @import("forward_prefill_cone.zig");
    try t.expectEqual(@as(u64, 7) + cone.stashBytes(&cfg, ring), cone_fp.bootWorkspace(&f, 7));
    state.mode = .full;
    try t.expectEqual(@as(u64, 7), cone_fp.bootWorkspace(&f, 7));
    // the refusals: the function the model start calls
    state.mode = .cone;
    try fp.refuseUnsupported(&f, true, .verify);
    try t.expectError(error.BadKnob, fp.refuseUnsupported(&f, false, .verify));
    try t.expectError(error.BadKnob, fp.refuseUnsupported(&f, true, .prefill));
    f.opts.pf4k = true;
    try fp.refuseUnsupported(&f, true, .verify);
    f.opts.pf4k = false;
    f.opts.pf_tbo = true;
    try t.expectError(error.BadKnob, fp.refuseUnsupported(&f, true, .verify));
    f.opts.pf_tbo = false;
    // a front stage is headless: the cone is refused there, full mode still passes
    f.front_stage = true;
    try t.expectError(error.BadKnob, fp.refuseUnsupported(&f, true, .verify));
    state.mode = .full;
    try fp.refuseUnsupported(&f, true, .verify);
    f.front_stage = false;
    // replay's own rule is unchanged: tbo is allowed there
    state.mode = .replay;
    try fp.refuseUnsupported(&f, true, .verify);
    _ = &o;
}

test "cone: the session tag the store sees is the mode's, through Sessions.tag" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    var f = @import("forward.zig").Forward.init(a, &cfg, &w, .{}, undefined, undefined);
    var state: fp.State = .{ .mode = .cone };
    f.prefill_state = &state;
    var s: @import("sessions_gpu.zig").Sessions = undefined;
    s.f = &f;
    try t.expectEqual(ced.tag_cone, s.tag());
    state.mode = .full;
    try t.expectEqual(ced.tag_fast, s.tag());
    state.mode = .replay;
    try t.expectEqual(ced.tag, s.tag());
}

test "cone: the model start calls the priced workspace and the refusal once each" {
    const model_src = @embedFile("cuda_model.zig");
    const auto_src = @embedFile("kv_pool_auto.zig");
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, model_src, "kv_auto.bootSetup("));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, auto_src, "forward_prefill_cone.zig\").bootWorkspace(&m.f, ws)"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, model_src, "pf.refuseUnsupported(&m.f, o.own_prefill, m.gt.prompt_tail)"));
}

test "cone refusals: PF_4K is supported; remaining unsupported combinations are refused by name" {
    try t.expectEqual(@as(?[]const u8, null), pk.coneRefusal(true, .verify, false, false));
    try t.expectEqual(@as(?[]const u8, null), pk.coneRefusal(true, .verify, true, false));
    try t.expectEqualStrings("TF_DSV41_OWN_PREFILL=0", pk.coneRefusal(false, .verify, false, false) orelse "none");
    try t.expectEqualStrings("TF_DSV41_PROMPT_TAIL=prefill", pk.coneRefusal(true, .prefill, false, false) orelse "none");
    try t.expectEqualStrings("TF_DSV41_PF_TBO=1", pk.coneRefusal(true, .verify, false, true) orelse "none");
}

test "cone: PF_4K passes while PF_TBO is still refused through served readers, and decoder releases k4ws first" {
    const Fake = struct {
        var pairs: []const [2][]const u8 = &.{};
        fn get(name: []const u8) ?[]const u8 {
            for (pairs) |p| if (std.mem.eql(u8, p[0], name)) return p[1];
            return null;
        }
    };
    defer Fake.pairs = &.{};
    Fake.pairs = &.{ .{ "TF_DSV41_PF_4K", "1" }, .{ "TF_DSV41_PF_4K_MEMORY_OK", "1" } };
    try t.expectEqual(@as(?[]const u8, null), pk.coneRefusal(true, try pk.promptTail(&Fake.get), try pk.pf4k(&Fake.get), try pk.pfTbo(&Fake.get)));
    Fake.pairs = &.{ .{ "TF_DSV41_PF_4K", "1" }, .{ "TF_DSV41_PF_4K_MEMORY_OK", "1" }, .{ "TF_DSV41_PF_TBO", "1" } };
    try t.expectEqualStrings("TF_DSV41_PF_TBO=1", pk.coneRefusal(true, try pk.promptTail(&Fake.get), try pk.pf4k(&Fake.get), try pk.pfTbo(&Fake.get)) orelse "");
    const cone_src = @embedFile("forward_prefill_cone.zig");
    const rel = std.mem.indexOf(u8, cone_src, "try pf.k4Release(f);") orelse return error.TestUnexpectedResult;
    const loop = std.mem.indexOf(u8, cone_src, "while (at < end)") orelse return error.TestUnexpectedResult;
    try t.expect(rel < loop);
}
