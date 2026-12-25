const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const prompt = @import("cuda_prefill.zig");

test "Qwen4 lanes: CUDA wide prompt opt-in is strict and requires a complete runtime" {
    var p: cfg.Problem = .{};
    for ([_]?[]const u8{ null, "", " \t", "0" }) |value| try t.expect(!try prompt.parse(value, &p));
    try t.expect(try prompt.parse("1", &p));
    try t.expectError(error.UnsupportedQwen4, prompt.parse("2", &p));
    try t.expect(std.mem.startsWith(u8, p.name(), prompt.name));
    const G = struct {
        last_state_only: bool = false,
        loaded: bool = true,
        prompt: ?u8 = 1,
        prompt_active: bool = false,
        pub fn supportsLastStateOnly(g: *const @This()) bool {
            return g.loaded;
        }
    };
    var e: struct {
        o: admission.Options = .{ .capacity = 512, .prefill_window = prompt.window, .budget = 1 },
        gpu: G = .{},
        c: struct { quant: struct { mode: enum { fp8_block, modelopt } = .fp8_block } = .{} } = .{},
        loop4hc: ?u8 = null,
        hc_cascade: ?u8 = null,
        trace: ?u8 = null,
    } = .{};
    prompt.activate(&e.gpu, true, true);
    try t.expect(e.gpu.last_state_only and e.gpu.prompt_active);
    prompt.activate(&e.gpu, true, false);
    try t.expect(e.gpu.last_state_only and !e.gpu.prompt_active);
    prompt.activate(&e.gpu, false, false);
    try t.expect(!e.gpu.last_state_only and !e.gpu.prompt_active);
    var empty: struct {} = .{};
    try t.expectError(error.UnsupportedQwen4, prompt.require(&empty, true, &p));
    try t.expectError(error.UnsupportedQwen4, prompt.require(&e.gpu, false, &p));
    try prompt.require(&e.gpu, true, &p);
    const ids: [513]u32 = @splat(0);
    var items: [2]struct { tokens: []const u32 } = @splat(.{ .tokens = ids[0..1] });
    const one = items[0..1];
    try t.expect(try prompt.lastOnly(&e, one, .last, true, &p));
    try t.expect(!try prompt.lastOnly(&e, one, .last, false, &p));
    try t.expectError(error.UnsupportedQwen4, prompt.lastOnly(&e, &items, .none, true, &p));
    try t.expectError(error.UnsupportedQwen4, prompt.lastOnly(&e, one, .all, true, &p));
    inline for (.{ "trace", "loop4hc", "hc_cascade" }) |field| {
        @field(e, field) = 1;
        try t.expectError(error.UnsupportedQwen4, prompt.lastOnly(&e, one, .none, true, &p));
        @field(e, field) = null;
    }
    one[0].tokens = &ids;
    try t.expectError(error.Qwen4BatchWindow, prompt.lastOnly(&e, one, .none, true, &p));
    one[0].tokens = ids[0..512];
    try t.expect(try prompt.lastOnly(&e, one, .none, true, &p));
    e.gpu.loaded = false;
    try t.expectError(error.UnsupportedQwen4, prompt.lastOnly(&e, one, .none, true, &p));
    e.gpu.loaded = true;
    e.gpu.prompt = null;
    try t.expectError(error.UnsupportedQwen4, prompt.require(&e.gpu, true, &p));
    e.c.quant.mode = .modelopt;
    try t.expect(!try prompt.lastOnly(&e, one, .none, true, &p));
    e.o.prefill_window = 0;
    try t.expect(!try prompt.lastOnly(&e, one, .none, true, &p));
}

test "Qwen4 lanes: CUDA prompt admission charges scratch without growing verification or frames" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    c.context = 8192;
    c.experts = 256;
    c.top_k = 8;
    var o: admission.Options = .{ .capacity = c.context, .streams = 4, .budget = std.math.maxInt(u64) };
    const base = try admission.Plan.make(&c, .cuda, 0, o, &p);
    o.prefill_window = prompt.window;
    try t.expectError(error.UnsupportedQwen4, prompt.check(&c, &p));
    c.quant.mode = .fp8_block;
    for ([_]usize{ 512, 1024, 2048, 4096, 8192 }) |n| {
        o.prefill_window = n;
        const plan = try admission.Plan.make(&c, .cuda, 0, o, &p);
        try t.expectEqual(n, plan.rows);
        try t.expectEqual(64, try admission.verifyRows(o));
        try t.expectEqual(base.state, plan.state);
        try t.expectEqual(base.last_logits, plan.last_logits);
        try t.expect(plan.scratch > base.scratch);
        var short = o;
        short.budget = plan.device - 1;
        try t.expectError(error.Qwen4PathDoesNotFit, admission.Plan.make(&c, .cuda, 0, short, &p));
    }
    o.prefill_window += 1;
    try t.expectError(error.UnsupportedQwen4, admission.Plan.make(&c, .cuda, 0, o, &p));
}

test "Qwen4 lanes: wide QSA pool and merge bounds across the first sparse row" {
    const qsa = @import("cuda_attention.zig");
    const g: qsa.Geometry = .{ .heads = 16, .kv = 2, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 512 };
    for ([_]usize{ 511, 512, 513, 2048, 2051, 2052, 2053, 8192 }) |live| {
        const call: qsa.Call = .{ .rows = @min(live, 2048), .start = live -| 2048, .capacity = 8192, .eps = 1e-6 };
        const z = try qsa.sizes(g, call);
        const plan = try @import("attention_plan.zig").Plan.init(g, call);
        try t.expectEqual(live > 2051, z.sparse);
        try t.expectEqual(live / 4 - call.start / 4, plan.pool_count);
        try t.expectEqual((@min(live, 2051) + 511) / 512, z.chunks);
        for (0..call.rows) |i| {
            const end = call.start + i + 1;
            const keys = if (end < 2052) end else 2048 + end % 4;
            try t.expectEqual(@as(i32, @intCast(keys)), plan.keys[i]);
            try t.expectEqual(@as(i32, @intCast(end / 4)), plan.complete[i]);
            try t.expectEqual(end >= 2052, plan.sparse[i] != 0);
            try t.expect((keys + 511) / 512 <= z.chunks);
            try t.expect(end / 4 <= z.score_stride);
        }
    }
}

test "Qwen4 frames: wide single segment keeps all or zero and returns to prefix verification" {
    const mock = @import("state_test.zig");
    const S = @import("state.zig").State(mock.Backend);
    var b: mock.Backend = .{};
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    c.context = 256;
    var state = try S.open(t.allocator, &b, &c, c.context, 16, std.math.maxInt(u64));
    defer state.close() catch unreachable;
    try state.reset();
    const tokens: [129]u32 = @splat(1);
    var batch: @import("batch_state.zig").Batch(S) = .{ .items = &.{.{ .state = &state, .tokens = &tokens }} };
    try t.expectError(error.Qwen4BatchWindow, batch.count());
    batch.last_only = true;
    for ([_]usize{ 0, 129 }) |n| {
        try batch.begin();
        try t.expectEqual(state.layout.state_bytes, (try state.rowSpan(.{ .bytes = state.layout.state_bytes })).len);
        try mock.complete(&state, &tokens);
        try t.expectError(error.Qwen4StatePhase, state.keep(1));
        try state.keep(n);
        try t.expectEqual(n, state.pos);
        const v = try state.current(.{ .bytes = 1 });
        try t.expectEqual(if (n == 0) @as(u8, 0) else 145, v.buffer[v.offset]);
    }
    try state.begin(2);
    try mock.complete(&state, &.{ 2, 3 });
    try state.keep(1);
    try t.expectEqual(130, state.pos);
}

test "Qwen4 lanes: wider prompt scratch never expands CUDA shared verification" {
    var f = try @import("lanes_adapter_test.zig").Fixture.open();
    defer f.close();
    if (@TypeOf(f.e.*).Gpu.kind != .cuda) return;
    f.e.o.prefill_window = 64;
    f.e.plan.rows = 64;
    try t.expectEqual(16, f.adapter.facts().batch_rows);
    try t.expectEqual(4, f.adapter.facts().exact_width);
}
