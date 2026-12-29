//! Served knob readers and fused dense prefill on the production emitter.
const std = @import("std");
const testing = std.testing;
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const check = @import("calls_check.zig");
const pk = @import("serve_knobs.zig");
const knob_types = @import("knob_types.zig");
const Config = @import("config.zig").Config;

// CED replay's programs on the same emitter (TF_DSV41_PREFILL=replay)
test {
    _ = @import("serve_tp_settings_test.zig");
    _ = @import("ced_test.zig");
    _ = @import("cone.zig");
    _ = @import("cone_test.zig");
    _ = @import("multi_test.zig");
    _ = @import("pf4k_test.zig");
    _ = @import("pfovl_test.zig");
    _ = @import("pftbo_test.zig");
    _ = @import("streamrb_test.zig");
}

const Fake = struct {
    var pairs: []const [2][]const u8 = &.{};
    fn get(name: []const u8) ?[]const u8 {
        for (pairs) |p| if (std.mem.eql(u8, p[0], name)) return p[1];
        return null;
    }
};

test "router grouping/rotation fusion is explicitly opt-in" {
    Fake.pairs = &.{};
    try testing.expect(!(try pk.routerGroupRot(&Fake.get)));
    for ([_][]const u8{ "0", "", " " }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_ROUTER_GROUP_ROT", value }};
        try testing.expect(!(try pk.routerGroupRot(&Fake.get)));
    }
    for ([_][]const u8{ "false", "yes", "2" }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_ROUTER_GROUP_ROT", value }};
        try testing.expectError(error.InvalidEnvironment, pk.routerGroupRot(&Fake.get));
    }
    Fake.pairs = &.{.{ "TF_DSV41_ROUTER_GROUP_ROT", " 1 " }};
    try testing.expect((try pk.routerGroupRot(&Fake.get)));
    Fake.pairs = &.{};
}

test "pfdense.pick: the override, the table (its small config at few rows), the heuristic; stages must divide K" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const entries = try knob_types.PfDense.parseTable(arena.allocator(),
        \\{"4096,1024": {"cfg": 1, "group": 4, "small": 3, "small_rows": 512}, "1024, 7168": {"cfg": 7}}
    );
    const p: knob_types.PfDense = .{ .entries = entries };
    try testing.expectEqual([2]u32{ 1, 4 }, p.pick(4096, 1024, 10, 2048));
    try testing.expectEqual([2]u32{ 3, 4 }, p.pick(4096, 1024, 10, 512));
    try testing.expectEqual([2]u32{ 7, 8 }, p.pick(1024, 7168, 8, 2048));
    // Untabled shapes use the 48-SM heuristic: BM 128 at 512 CTAs, BM 64 for a sparse last wave.
    try testing.expectEqual([2]u32{ 0, 8 }, p.pick(4096, 4096, 10, 2048));
    try testing.expectEqual([2]u32{ 3, 8 }, (knob_types.PfDense{}).pick(4096, 1024, 10, 2048));
    const o: knob_types.PfDense = .{ .entries = entries, .override = .{ 5, 2 } };
    try testing.expectEqual([2]u32{ 5, 2 }, o.pick(4096, 1024, 10, 2048));
    try testing.expectError(error.BadTable, knob_types.PfDense.parseTable(arena.allocator(), "{\"4096\": {\"cfg\": 1}}"));
    try testing.expectError(error.BadTable, knob_types.PfDense.parseTable(arena.allocator(), "{\"4096,128\": {\"group\": 1}}"));
    try testing.expect(knob_types.PfDense.eligible(4096, 1024, 16, false));
    try testing.expect(!knob_types.PfDense.eligible(4096, 1024, 16, true)); // dense3 never repacks 16-bit words
    try testing.expect(!knob_types.PfDense.eligible(4096, 1024, 6, false));
    try testing.expect(!knob_types.PfDense.eligible(4160, 1024, 8, false));
}

test "serve knob readers: PF_DENSE modes, prefill rows, prefetch ahead, prefill mode" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    Fake.pairs = &.{};
    try testing.expect(try pk.pfDense(aa, testing.io, &Fake.get) == null);
    try testing.expectEqual(@as(?u32, null), try pk.prefillRows(&Fake.get));
    try testing.expect(!(try pk.prefetchAhead(&Fake.get)));
    try testing.expectEqual(pk.PrefillMode.full, try pk.prefillMode(&Fake.get));
    Fake.pairs = &.{ .{ "TF_DSV41_PF_DENSE", "off" }, .{ "TF_DSV41_PREFILL_CHUNK", "2048" }, .{ "TF_DSV41_PREFILL_ROWS", "1024" }, .{ "TF_DSV41_PREFETCH_AHEAD", "1" }, .{ "TF_DSV41_PREFILL", "replay" } };
    try testing.expect(try pk.pfDense(aa, testing.io, &Fake.get) == null);
    try testing.expectEqual(@as(?u32, 1024), try pk.prefillRows(&Fake.get));
    try testing.expect((try pk.prefetchAhead(&Fake.get)));
    try testing.expectEqual(pk.PrefillMode.replay, try pk.prefillMode(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PREFILL", "cone" }};
    try testing.expectEqual(pk.PrefillMode.cone, try pk.prefillMode(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PREFILL", "suffix" }};
    try testing.expectError(error.InvalidEnvironment, pk.prefillMode(&Fake.get));
    Fake.pairs = &.{ .{ "TF_DSV41_PF_DENSE", "fused" }, .{ "TF_DSV41_PF_DENSE_CFG", "3,16" } };
    const p = (try pk.pfDense(aa, testing.io, &Fake.get)).?;
    try testing.expectEqual(@as(?[2]u32, .{ 3, 16 }), p.override);
    try testing.expect(!p.k10_wave);
    Fake.pairs = &.{ .{ "TF_DSV41_PF_DENSE", "fused" }, .{ "TF_DSV41_PF_DENSE_K10_WAVE", "1" } };
    const wave = (try pk.pfDense(aa, testing.io, &Fake.get)).?;
    try testing.expectEqual([2]u32{ 5, 8 }, wave.pick(4096, 4096, 10, 2048));
    Fake.pairs = &.{ .{ "TF_DSV41_PF_DENSE", "fused" }, .{ "TF_DSV41_PF_DENSE_K10_WAVE", "2" } };
    try testing.expectError(error.InvalidEnvironment, pk.pfDense(aa, testing.io, &Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PF_DENSE", "tiles" }};
    try testing.expectError(error.InvalidEnvironment, pk.pfDense(aa, testing.io, &Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PREFILL_ROWS", "3840" }};
    try testing.expectEqual(@as(?u32, 3840), try pk.prefillRows(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PREFILL_ROWS", "3856" }};
    try testing.expectError(error.InvalidEnvironment, pk.prefillRows(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PREFILL_ROWS", "1000" }};
    try testing.expectError(error.InvalidEnvironment, pk.prefillRows(&Fake.get));
    // the served table file through the reader
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pfdense-table.json", .data = "{\"4096,1024\": {\"cfg\": 2, \"group\": 8}}" });
    const path = try tmp.dir.realPathFileAlloc(testing.io, "pfdense-table.json", aa);
    Fake.pairs = &.{ .{ "TF_DSV41_PF_DENSE", "fused" }, .{ "TF_DSV41_PF_DENSE_TABLE", path } };
    const t = (try pk.pfDense(aa, testing.io, &Fake.get)).?;
    try testing.expectEqual([2]u32{ 2, 8 }, t.pick(4096, 1024, 10, 2048));
    Fake.pairs = &.{};
}

test "TF_DSV41_PROMPT_TAIL: Python's server splits a prompt at its last token, Forward.prompt does not" {
    Fake.pairs = &.{};
    defer Fake.pairs = &.{};
    try testing.expectEqual(pk.PromptTail.verify, try pk.promptTail(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PROMPT_TAIL", "prefill" }};
    try testing.expectEqual(pk.PromptTail.prefill, try pk.promptTail(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_PROMPT_TAIL", "decode" }};
    try testing.expectError(error.InvalidEnvironment, pk.promptTail(&Fake.get));
    // pieces prefill [0, n - 1), the finals make prompt[-1] the pending row (a 1-token prompt: no piece)
    for ([_]usize{ 1, 2, 45, 2048, 2049, 4097 }) |n| {
        const v = pk.promptSplit(n, .verify);
        try testing.expectEqual(n - 1, v.prefill);
        try testing.expectEqual(@as(usize, 1), v.window);
        const p = pk.promptSplit(n, .prefill);
        try testing.expectEqual(n, p.prefill);
        try testing.expectEqual(@as(usize, 0), p.window);
    }
}

fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    // x3gm's K2s present (gate_forward.widths reads them from the pack): two widths a layer
    for (0..40) |L| try w.gm.put(a, @intCast(L), .{ (1 << 3) | (1 << 4), (1 << 3) | (1 << 4) });
    return w;
}

fn isDense(c: calls.Call) bool {
    const n = c.name;
    return std.mem.eql(u8, n, "_gemm") or std.mem.eql(u8, n, "tensorfold_exl3_linear_v4.rot_in") or
        std.mem.eql(u8, n, "tensorfold_exl3_linear_v4.unpack") or std.mem.eql(u8, n, "tf_dsv41_dense3_v1.unpack") or
        std.mem.eql(u8, n, "tf_dsv41_pfdense_v1.gemm");
}

fn tensor(x: calls.Arg) calls.Tensor {
    return x.t;
}

fn roleName(t: calls.Tensor) []const u8 {
    return switch (t.role) {
        .buf => |b| b,
        .weight => |w| w,
        .empty => "",
    };
}

test "TF_DSV41_PF_DENSE=fused on the prefill emitter: one fused GEMM a projection, the same reads and writes" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const cfg: Config = .{};
    var w = try widths(aa);
    const layers = [_]u32{ 1, 2, 3 };
    const pfd: knob_types.PfDense = .{};
    for ([_]i64{ 2048, 300, 12 }) |n| {
        const off = try bp.emitPrefill(aa, &cfg, &w, .{}, &layers, n, 0, true);
        const on = try bp.emitPrefill(aa, &cfg, &w, .{ .pfd = &pfd }, &layers, n, 0, true);
        // every call that is not a dense projection's: the same, in the same order
        var i: usize = 0;
        var j: usize = 0;
        var gemms: usize = 0;
        var fused: usize = 0;
        var left: usize = 0; // ineligible widths keep the unpack + `_gemm`
        while (true) {
            while (i < off.len and isDense(off[i])) : (i += 1) {
                if (std.mem.eql(u8, off[i].name, "_gemm")) gemms += 1;
            }
            while (j < on.len and isDense(on[j])) : (j += 1) {
                if (std.mem.eql(u8, on[j].name, "tf_dsv41_pfdense_v1.gemm")) fused += 1;
                if (std.mem.eql(u8, on[j].name, "_gemm")) left += 1;
            }
            if (i == off.len or j == on.len) break;
            try testing.expectEqualStrings(off[i].name, on[j].name);
            try testing.expectEqual(off[i].args.len, on[j].args.len);
            i += 1;
            j += 1;
        }
        try testing.expectEqual(off.len, i);
        try testing.expectEqual(on.len, j);
        try testing.expect(fused > 0 and left < gemms);
        // each fused GEMM: rot_in's workspace in, the unpack's words, the strides, svh, the whole output, the pick
        for (on, 0..) |c, k| {
            if (!std.mem.eql(u8, c.name, "tf_dsv41_pfdense_v1.gemm")) continue;
            const prev = on[k - 1];
            try testing.expectEqualStrings("tensorfold_exl3_linear_v4.rot_in", prev.name);
            const xh = tensor(c.args[0].arg);
            try testing.expectEqualStrings("s.pf.xh", roleName(xh));
            try testing.expectEqualStrings("s.pf.xh", roleName(tensor(prev.args[2].arg)));
            const words = tensor(c.args[1].arg);
            const out = tensor(c.args[6].arg);
            const k2: u32 = @intCast(c.args[7].arg.i);
            const K: usize = @intCast(xh.shape[1]);
            const N: usize = @intCast(out.shape[1]);
            try testing.expectEqual(xh.shape[0], n);
            try testing.expectEqual(out.shape[0], n);
            try testing.expectEqual(@as(i64, 1), out.stride[1]);
            try testing.expect(c.args[5].arg == .none);
            const lanes = c.args[8].arg.b;
            try testing.expect(knob_types.PfDense.eligible(@intCast(K), @intCast(N), k2, lanes));
            const name = roleName(words);
            try testing.expect(std.mem.endsWith(u8, name, if (lanes) ".lanes" else if (words.shape.len == 3) ".trellis" else if (N == 128) ".trellis" else ".T"));
            // the words cover the whole layer: K / 16 k steps of every 128-column block
            const tw: i64 = 4 * @as(i64, k2);
            var numel: i64 = 1;
            for (words.shape) |d| numel *= d;
            try testing.expectEqual(@as(i64, @intCast(K / 16 * N / 128)) * 8 * tw, numel);
            const pick = pfd.pick(K, N, k2, @intCast(n));
            try testing.expectEqual(@as(i64, pick[0]), c.args[9].arg.i);
            try testing.expectEqual(@as(i64, pick[1]), c.args[10].arg.i);
        }
        // the W_q workspace is gone: no role reads or writes "s.pf.w"
        for (on) |c| for (c.args) |x| if (x.arg == .t) try testing.expect(!std.mem.eql(u8, roleName(x.arg.t), "s.pf.w"));
    }
}

test "the stream top-k's resident scratch for the boot check: none under the threshold, stream_topk.BUDGET at 1M" {
    const cfg: Config = .{};
    // 4,096 positions: no layer sees 4,096 compressed keys
    try testing.expectEqual(@as(u64, 0), pk.streamScratch(&cfg, 4096, 2048));
    // At 1M context, 2K segments stream 1K rows per 256 MiB launch; 512 rows fit in 128 MiB.
    try testing.expectEqual(@as(u64, 256 << 20), pk.streamScratch(&cfg, 1 << 20, 2048));
    try testing.expectEqual(@as(u64, 128 << 20), pk.streamScratch(&cfg, 1 << 20, 512));
    // the emitter's own L.ix.stream at the limit's last segment is the same size
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var w = try widths(aa);
    const layers = [_]u32{ 0, 1, 2, 3 };
    const cs = try bp.emitPrefill(aa, &cfg, &w, .{ .limit = 1 << 20, .rope_rows = (1 << 20) + 2048 }, &layers, 2048, (1 << 20) - 2048, false);
    var most: u64 = 0;
    for (cs) |c| for (c.args) |x| if (x.arg == .t and x.arg.t.role == .buf and std.mem.eql(u8, x.arg.t.role.buf, "L.ix.stream")) {
        var n: u64 = 8;
        for (x.arg.t.shape) |d| n *= @intCast(d);
        most = @max(most, n);
    };
    try testing.expectEqual(pk.streamScratch(&cfg, 1 << 20, 2048), most);
}

test "KV producer norm/store fusion is separately opt-in" {
    Fake.pairs = &.{};
    try testing.expect(!(try pk.kvNormStore(&Fake.get)));
    for ([_][]const u8{ "0", "", " " }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_KV_NORM_STORE", value }};
        try testing.expect(!(try pk.kvNormStore(&Fake.get)));
    }
    for ([_][]const u8{ "false", "yes", "2" }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_KV_NORM_STORE", value }};
        try testing.expectError(error.InvalidEnvironment, pk.kvNormStore(&Fake.get));
    }
    Fake.pairs = &.{.{ "TF_DSV41_ROUTER_GROUP_ROT", "1" }};
    try testing.expect(!(try pk.kvNormStore(&Fake.get)));
    Fake.pairs = &.{.{ "TF_DSV41_KV_NORM_STORE", " 1 " }};
    try testing.expect((try pk.kvNormStore(&Fake.get)));
    try testing.expect(!(try pk.routerGroupRot(&Fake.get)));
    Fake.pairs = &.{};
}

test "float linear projections are opt-in" {
    Fake.pairs = &.{};
    try testing.expect(!(try pk.floatLinear(&Fake.get)));
    for ([_][]const u8{ "0", "", " " }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_FLOAT_LINEAR", value }};
        try testing.expect(!(try pk.floatLinear(&Fake.get)));
    }
    for ([_][]const u8{ "false", "yes", "2" }) |value| {
        Fake.pairs = &.{.{ "TF_DSV41_FLOAT_LINEAR", value }};
        try testing.expectError(error.InvalidEnvironment, pk.floatLinear(&Fake.get));
    }
    Fake.pairs = &.{.{ "TF_DSV41_FLOAT_LINEAR", " 1 " }};
    try testing.expect((try pk.floatLinear(&Fake.get)));
    Fake.pairs = &.{};
}

test "the prefill mode joins the TP settings agreement: cuda_model sets family_settings from prefillMode after fromEnv" {
    const t = std.testing;
    const src = @embedFile("cuda_model.zig");
    const from_env = std.mem.indexOf(u8, src, "m.tcfg = if (o.place) |p| try p.config() else try tp.Config.fromEnv();") orelse return error.TestUnexpectedResult;
    const mode = std.mem.indexOf(u8, src, "const prefill_mode = try @import(\"serve_knobs.zig\").prefillModeFor(") orelse return error.TestUnexpectedResult;
    const set = std.mem.indexOf(u8, src, "m.tcfg.family_settings = switch (prefill_mode)") orelse return error.TestUnexpectedResult;
    const open = std.mem.indexOf(u8, src, "m.session.open(&m.driver, m.tcfg, image)") orelse return error.TestUnexpectedResult;
    try t.expect(from_env < mode and mode < set and set < open);
    try t.expect(std.mem.indexOf(u8, src, "\"TF_DSV41_PREFILL=\" ++ @tagName(md)") != null);
    try t.expect(std.mem.indexOf(u8, src, ".full => \"\"") != null);
}

test "bit-exact served TTFT defaults: cone, pfDense, gm_v2, prefetchAhead respect EXL3 gating and opt-outs" {
    const gm2 = @import("gm2pf.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var w = try widths(aa);
    Fake.pairs = &.{};
    defer Fake.pairs = &.{};
    // Unset: EXL3 enables fused dense prefill, x3gm v2 (.one), exact cone prefill, and Engram prefetch-ahead
    try testing.expect((try pk.pfDenseFor(aa, testing.io, &Fake.get, .exl3)) != null);
    try testing.expectEqual(knob_types.GmMode.one, try gm2.modeFor(&Fake.get, .exl3, &w));
    try testing.expect(try pk.prefetchAheadDefault(&Fake.get));
    try testing.expectEqual(pk.PrefillMode.cone, try pk.prefillModeFor(&Fake.get, true, .verify, false, false, false));
    // Release FP8 keeps EXL3-only knobs off by default so release admission never trips BadKnob
    try testing.expect((try pk.pfDenseFor(aa, testing.io, &Fake.get, .release_fp8)) == null);
    try testing.expectEqual(knob_types.GmMode.off, try gm2.modeFor(&Fake.get, .release_fp8, &w));
    // Unsupported expert width disables default gm_v2 cleanly
    try w.gm.put(aa, 0, .{ 1 << 12, 1 << 12 });
    try testing.expectEqual(knob_types.GmMode.off, try gm2.modeFor(&Fake.get, .exl3, &w));
    // Incompatible flags fall back auto prefill mode to .full (never tripping cone refusal); PF_4K now keeps .cone
    try testing.expectEqual(pk.PrefillMode.full, try pk.prefillModeFor(&Fake.get, false, .verify, false, false, false));
    try testing.expectEqual(pk.PrefillMode.full, try pk.prefillModeFor(&Fake.get, true, .prefill, false, false, false));
    try testing.expectEqual(pk.PrefillMode.cone, try pk.prefillModeFor(&Fake.get, true, .verify, true, false, false));
    try testing.expectEqual(pk.PrefillMode.full, try pk.prefillModeFor(&Fake.get, true, .verify, false, true, false));
    try testing.expectEqual(pk.PrefillMode.full, try pk.prefillModeFor(&Fake.get, true, .verify, false, false, true));
    // Wide auto-3840 encoder workspace and GU2 defaults respect mode, format, and explicit opt-outs
    try testing.expectEqual(@as(u32, 3840), pk.widePrefillRows(&Fake.get, .exl3, .one, .cone, false, null));
    try testing.expectEqual(@as(u32, 3840), pk.widePrefillRows(&Fake.get, .exl3, .one, .replay, false, null));
    try testing.expectEqual(@as(u32, 0), pk.widePrefillRows(&Fake.get, .exl3, .one, .full, false, null));
    try testing.expectEqual(@as(u32, 0), pk.widePrefillRows(&Fake.get, .exl3, .off, .cone, false, null));
    try testing.expectEqual(@as(u32, 0), pk.widePrefillRows(&Fake.get, .exl3, .one, .cone, false, 2048));
    try testing.expectEqual(@as(u32, 4096), pk.widePrefillRows(&Fake.get, .exl3, .one, .cone, true, null));
    try testing.expect(try pk.gmGu2For(&Fake.get, .one));
    try testing.expect(!try pk.gmGu2For(&Fake.get, .off));
    try testing.expect(!try pk.gmGu2For(&Fake.get, .split));
    Fake.pairs = &.{ .{ "TF_DSV41_PF_4K", "0" }, .{ "TF_DSV41_GM_GU2", "0" } };
    try testing.expectEqual(@as(u32, 0), pk.widePrefillRows(&Fake.get, .exl3, .one, .cone, false, null));
    try testing.expect(!try pk.gmGu2For(&Fake.get, .one));
    // Explicit opt-outs win over defaults
    Fake.pairs = &.{
        .{ "TF_DSV41_PF_DENSE", "0" },
        .{ "TF_DSV41_GM_V2", "0" },
        .{ "TF_DSV41_PREFETCH_AHEAD", "0" },
        .{ "TF_DSV41_PREFILL", "full" },
    };
    try testing.expect((try pk.pfDenseFor(aa, testing.io, &Fake.get, .exl3)) == null);
    try testing.expectEqual(knob_types.GmMode.off, try gm2.modeFor(&Fake.get, .exl3, &w));
    try testing.expect(!(try pk.prefetchAheadDefault(&Fake.get)));
    try testing.expectEqual(pk.PrefillMode.full, try pk.prefillModeFor(&Fake.get, true, .verify, false, false, false));
    // Explicit EXL3-only knobs on release_fp8 still parse as on so cuda_format.checkKnobs refuses them
    Fake.pairs = &.{ .{ "TF_DSV41_PF_DENSE", "fused" }, .{ "TF_DSV41_GM_V2", "1" } };
    try testing.expect((try pk.pfDenseFor(aa, testing.io, &Fake.get, .release_fp8)) != null);
    try testing.expectEqual(knob_types.GmMode.one, try gm2.modeFor(&Fake.get, .release_fp8, &w));
    // Combined bit-exact defaults (cone + pfDense + gm_v2 + split KV) emit valid encoder and decoder programs
    const cfg: Config = .{};
    var w_ok = try widths(aa);
    const pfd_def = knob_types.PfDense{};
    const opts: block.Options = .{
        .world = 2,
        .rank = 0,
        .pfd = &pfd_def,
        .gm_v2 = .one,
        .stash_rows = try @import("cone.zig").ring(&cfg),
        .pool = .{ .comp_pages = 256, .ik_pages = 256, .pts = 160, .split = true },
    };
    var enc_layers: [21]u32 = undefined;
    for (&enc_layers, 0..) |*l, i| l.* = @intCast(i);
    var dec_layers: [20]u32 = undefined;
    for (&dec_layers, 0..) |*l, i| l.* = @intCast(20 + i);
    const enc_cs = try bp.emitReplay(aa, &cfg, &w_ok, opts, &enc_layers, 2048, 0, .encoder);
    const dec_cs = try bp.emitCone(aa, &cfg, &w_ok, opts, &dec_layers, 1072, 32768 - 1072, 32768 - 2672);
    try testing.expect(enc_cs.len > 0 and dec_cs.len > 0);
}

test "spark_b staged config with own_prefill=false and unset prefill env agrees on full and passes refuseUnsupported" {
    const sys_env = @import("sys").env;
    const cuda_stage = @import("cuda_stage.zig");
    const pf = @import("forward_prefill.zig");
    const names = [_][:0]const u8{
        "TF_DSV41_PREFILL",
        "TF_DSV41_OWN_PREFILL",
        "TF_DSV41_PROMPT_TAIL",
        "TF_DSV41_PF_4K",
        "TF_DSV41_PF_TBO",
        "TF_DSV41_BRANCHES",
    };
    for (names) |name| _ = sys_env.unsetenv(name);
    defer for (names) |name| {
        _ = sys_env.unsetenv(name);
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(aa);
    const opts = @import("cuda_model.zig").Options{
        .stage_rank = .spark_b,
        .drafts = false,
        .own_prefill = false,
    };
    try cuda_stage.validateOptions(opts);
    const startup_mode = try pk.prefillModeFor(
        &pk.env,
        opts.own_prefill,
        try pk.promptTail(&pk.env),
        try pk.pf4k(&pk.env),
        try pk.pfTbo(&pk.env),
        cuda_stage.isStaged(opts),
    );
    try testing.expectEqual(pk.PrefillMode.full, startup_mode);
    const backbone = try cuda_stage.backboneLayers(aa, &cfg, opts);
    var f = @import("forward.zig").Forward.init(aa, &cfg, &w, .{ .world = 1, .rank = 0 }, undefined, undefined);
    var state: pf.State = .{};
    f.prefill_state = &state;
    cuda_stage.configureForward(&f, backbone, opts);
    try @import("serve_knobs_apply.zig").applyFor(&f, aa, testing.io, 0, opts.own_prefill);
    try testing.expectEqual(startup_mode, pf.state(&f).mode);
    try pf.refuseUnsupported(&f, opts.own_prefill, try pk.promptTail(&pk.env));
    // Also verify legacy apply() respects f.stage_rank when called directly on a spark_b forward.
    try @import("serve_knobs_apply.zig").apply(&f, aa, testing.io, 0);
    try testing.expectEqual(pk.PrefillMode.full, pf.state(&f).mode);
}

test "TF_DSV41_INDEX_TP_SHARD: default on for TP>1, shards streamed indexer rows across ranks bit-exactly" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    Fake.pairs = &.{};
    defer Fake.pairs = &.{};
    // Knob default: on for world > 1, off for world == 1, explicit opt-out and validation
    try testing.expect(!(try pk.indexTpShardFor(&Fake.get, 1)));
    try testing.expect(try pk.indexTpShardFor(&Fake.get, 2));
    Fake.pairs = &.{.{ "TF_DSV41_INDEX_TP_SHARD", "0" }};
    try testing.expect(!(try pk.indexTpShardFor(&Fake.get, 2)));
    Fake.pairs = &.{.{ "TF_DSV41_INDEX_TP_SHARD", "1" }};
    try testing.expect(!(try pk.indexTpShardFor(&Fake.get, 1)));
    try testing.expect(try pk.indexTpShardFor(&Fake.get, 2));
    Fake.pairs = &.{.{ "TF_DSV41_INDEX_TP_SHARD", "yes" }};
    try testing.expectError(error.InvalidEnvironment, pk.indexTpShardFor(&Fake.get, 2));
    Fake.pairs = &.{};

    const cfg: Config = .{};
    var w = try widths(aa);
    const layers = [_]u32{ 0, 1, 2, 3 };
    const start: i64 = 65536;
    const n: i64 = 2048;
    const h: i64 = 1024;
    const qi_row_bytes: i64 = @as(i64, cfg.index_heads) * cfg.index_dim * 2;
    const w_row_bytes: i64 = @as(i64, cfg.index_heads) * 4;

    const base_o: block.Options = .{ .world = 2, .limit = 1 << 20, .rope_rows = (1 << 20) + 4096, .index_tp_shard = true };
    var o0 = base_o;
    o0.rank = 0;
    var o1 = base_o;
    o1.rank = 1;
    const cs0 = try bp.emitPrefill(aa, &cfg, &w, o0, &layers, n, start, false);
    const cs1 = try bp.emitPrefill(aa, &cfg, &w, o1, &layers, n, start, false);

    // Count _stream rows and select_gather on both ranks
    const Stats = struct {
        stream_rows: i64 = 0,
        min_qi_off: i64 = std.math.maxInt(i64),
        min_w_off: i64 = std.math.maxInt(i64),
        gathers: usize = 0,
        has_r1_pos: bool = false,
        fn scan(cs: []const calls.Call, expected_r1_pos: i64) @This() {
            var s: @This() = .{};
            for (cs) |c| {
                if (c.triton and std.mem.eql(u8, c.name, "_stream")) {
                    s.stream_rows += c.grid[0];
                    for (c.args) |x| {
                        if (std.mem.eql(u8, x.name, "QI")) s.min_qi_off = @min(s.min_qi_off, x.arg.t.offset);
                        if (std.mem.eql(u8, x.name, "W")) s.min_w_off = @min(s.min_w_off, x.arg.t.offset);
                    }
                }
                if (c.glue and std.mem.eql(u8, c.name, "glue.select_gather")) {
                    s.gathers += 1;
                }
                if (c.glue and std.mem.eql(u8, c.name, "glue.block_pos")) {
                    if (c.args[1].arg.i == expected_r1_pos) s.has_r1_pos = true;
                }
            }
            return s;
        }
    };
    const s0 = Stats.scan(cs0, start + h);
    const s1 = Stats.scan(cs1, start + h);
    // Layer 0 is the full index layer in layers[0..4]; each rank computes exactly h = n/2 rows + 1 all-gather
    try testing.expectEqual(h, s0.stream_rows);
    try testing.expectEqual(h, s1.stream_rows);
    try testing.expectEqual(@as(i64, 0), s0.min_qi_off);
    try testing.expectEqual(@as(i64, 0), s0.min_w_off);
    try testing.expectEqual(h * qi_row_bytes, s1.min_qi_off);
    try testing.expectEqual(h * w_row_bytes, s1.min_w_off);
    try testing.expect(s1.has_r1_pos);
    try testing.expectEqual(@as(usize, 1), s0.gathers);
    try testing.expectEqual(@as(usize, 1), s1.gathers);

    // Fallback when disabled, world==1, or ragged row count (not divisible by 16 * world)
    var o_off = o0;
    o_off.index_tp_shard = false;
    const cs_off = try bp.emitPrefill(aa, &cfg, &w, o_off, &layers, n, start, false);
    const s_off = Stats.scan(cs_off, start + h);
    try testing.expectEqual(n, s_off.stream_rows);
    try testing.expectEqual(@as(usize, 0), s_off.gathers);

    const cs_rag = try bp.emitPrefill(aa, &cfg, &w, o0, &layers, 2000, start, false);
    const s_rag = Stats.scan(cs_rag, start + 1000);
    try testing.expectEqual(@as(i64, 2000), s_rag.stream_rows);
    try testing.expectEqual(@as(usize, 0), s_rag.gathers);

    // Verify L.ix.sel_part size is identical across rank 0 and rank 1 buffer plans
    const buffers = @import("buffers.zig");
    var p0: buffers.Plan = .{ .a = aa };
    var p1: buffers.Plan = .{ .a = aa };
    try p0.add(cs0);
    try p1.add(cs1);
    const want_part: u64 = @intCast(h * cfg.index_topk * 4);
    try testing.expectEqual(want_part, p0.sizes.get("L.ix.sel_part").?);
    try testing.expectEqual(want_part, p1.sizes.get("L.ix.sel_part").?);
}

test "dense prefill: optional K2=10 wave fill respects explicit choices and other widths" {
    const PF = knob_types.PfDense;
    const tuned: PF = .{ .k10_wave = true };
    const plain: PF = .{};
    try testing.expectEqual([2]u32{ 5, 8 }, tuned.pick(4096, 4096, 10, 2048));
    try testing.expectEqual([2]u32{ 5, 8 }, tuned.pick(4096, 1024, 10, 2048));
    try testing.expectEqual([2]u32{ 4, 8 }, tuned.pick(4096, 1024, 10, 512));
    try testing.expectEqual([2]u32{ 6, 8 }, tuned.pick(4096, 512, 10, 256));
    try testing.expectEqual([2]u32{ 5, 8 }, tuned.pick(4096, 1024, 10, 641));
    try testing.expectEqual([2]u32{ 4, 8 }, tuned.pick(4096, 1024, 10, 640));
    try testing.expectEqual([2]u32{ 4, 8 }, tuned.pick(4096, 1024, 10, 321));
    try testing.expectEqual([2]u32{ 6, 8 }, tuned.pick(4096, 1024, 10, 320));
    for ([_]u32{ 8, 12, 16 }) |k2| {
        try testing.expectEqual(plain.pick(4096, 1024, k2, 2048), tuned.pick(4096, 1024, k2, 2048));
    }
    var chosen = tuned;
    chosen.entries = &.{.{ .k = 4096, .n = 1024, .cfg = 3, .group = 5 }};
    try testing.expectEqual([2]u32{ 3, 5 }, chosen.pick(4096, 1024, 10, 2048));
    chosen.override = .{ 1, 2 };
    try testing.expectEqual([2]u32{ 1, 2 }, chosen.pick(4096, 1024, 10, 2048));
}
