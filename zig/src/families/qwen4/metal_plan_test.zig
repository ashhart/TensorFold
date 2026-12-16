//! Compare the unloaded plan with the real host and engine under recording Metal storage.
const std = @import("std");
const t = std.testing;
const plan = @import("metal_plan.zig");
const cfg = @import("config.zig");
const core = @import("core");
const MetalGpu = support.RecordingGpu(.metal);
const support = @import("engine_test.zig");
const fake = @import("lanes_adapter_test.zig");
const D = struct {
    inner: fake.D,
    rows: usize,
    pub const bytes = @import("metal_draw.zig").drawBytes;
    pub fn deinitDrained(_: *D) void {}
    pub fn draw(d: *D, x: anytype, off: usize, positions: []const u64, sampling: ?core.lanes.Sampling, bits: []const u32) !void {
        return d.inner.draw(x, off, positions, sampling, bits);
    }
    pub fn read(d: *D, off: usize, out: []u32) !void {
        return d.inner.read(off, out);
    }
};
const P = struct {
    pub const Engine = @import("engine.zig").Engine(MetalGpu);
    pub const Drawer = D;
    a: std.mem.Allocator,
    storage: support.B = .{},
    var available: u64 = 0;
    pub const fitHint = plan.fitHint;
    pub fn open(a: std.mem.Allocator, _: std.Io, _: core.api.Open) !*P {
        const p = try a.create(P);
        p.* = .{ .a = a };
        return p;
    }
    pub fn room(_: *P, _: std.mem.Allocator, _: std.Io) !u64 {
        return available;
    }
    const Loader = struct {
        pub fn load(_: @This(), _: std.mem.Allocator, b: *support.B, _: *const cfg.Config, _: *cfg.Problem) !MetalGpu {
            return .{ .b = b };
        }
    };
    pub fn loader(_: *P) Loader {
        return .{};
    }
    pub fn drawer(_: *P, _: std.mem.Allocator, _: usize, rows: usize, _: usize) !D {
        return .{ .inner = .{ .rows = rows }, .rows = rows };
    }
    pub fn healthy(_: *const P) bool {
        return true;
    }
    pub fn close(p: *P) !void {
        try p.storage.drain();
        try t.expectEqual(@as(usize, 0), p.storage.held);
        p.a.destroy(p);
    }
};

test "plan: unloaded Metal plan agrees with actual host admission including auto streams" {
    const a = t.allocator;
    const f = try @import("device_fixture.zig").Fixture.open(a, t.io);
    defer f.close();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @import("device_fixture.zig").config, &p);
    defer c.deinit();
    const inventory = try plan.inventory(a, t.io, f.path, &c, &p);
    const H = @import("native_host.zig").Host(P, core.api, core.lanes);
    for ([_]usize{ 16, 32, 64 }) |context| {
        const base = try plan.fit(&c, inventory, .{ .context = @intCast(context), .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 }, 1 << 30, &p);
        const exact = base.plan.device + base.draw;
        for ([_]u64{ exact - 1, exact, exact + (16 << 20) }) |available| {
            P.available = available;
            for ([_]bool{ false, true }) |fixed| for ([_]?f64{ null, 0 }) |cache| {
                const o: plan.Options = .{ .context = @intCast(context), .lanes = if (fixed) 1 else 8, .lanes_fixed = fixed, .prompt_cache_gib = cache };
                p = .{};
                const expected = plan.fit(&c, inventory, o, available, &p);
                const actual = H.open(a, t.io, .{ .dir = f.path, .model_type = "qwen4", .context = o.context, .lanes = o.lanes, .lanes_fixed = fixed, .prompt_cache_gib = cache }, &p);
                if (expected) |fit| {
                    const opened = try actual;
                    defer opened.close(opened.ctx);
                    try t.expectEqual(@as(u32, @intCast(fit.streams)), opened.engine.info().lanes);
                } else |err| {
                    try t.expectError(err, actual);
                    if (available == exact and cache == null) {
                        try t.expect(p.fit_hint_len > 0);
                        try t.expect(std.mem.indexOf(u8, p.fit_hint[0..p.fit_hint_len], "--prompt-cache-gib ") != null);
                    }
                }
            };
        }
    }
}

test "plan: Compact-sized 24 GiB refusal names the largest fitting cache and context" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @import("device_fixture.zig").config, &p);
    defer c.deinit();
    c.context = 1 << 20;
    c.layers = 40;
    c.hidden = 2048;
    c.vocab = 248320;
    c.intermediate = 512;
    c.streams = 4;
    c.lowrank = 256;
    c.heads = 16;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.index_heads = 4;
    c.index_budget = 512;
    c.index_ratio = 4;
    c.key_heads = 16;
    c.value_heads = 32;
    c.ple_dim = 2048;
    c.experts = 256;
    c.top_k = 8;
    for (0..c.layers) |layer| c.kinds[layer] = if (layer % 4 == 3) .indexed_attention else .linear_attention;
    const GiB: u64 = 1 << 30;
    const available: u64 = 14 * GiB;
    // Model the report's 14 GiB grant and 32K cache-off ceiling; these are synthetic resident bytes.
    const options: plan.Options = .{ .context = 32768, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 };
    const empty = try plan.fit(&c, .{ .weights = 0 }, options, available, &p);
    const inventory: plan.Inventory = .{ .weights = available - empty.plan.device - empty.draw };
    var refused = options;
    refused.context = 4096;
    refused.prompt_cache_gib = null;
    try t.expectError(error.Qwen4PathDoesNotFit, plan.fit(&c, inventory, refused, available, &p));
    var buf: [256]u8 = undefined;
    const text = try plan.hint(&buf, &c, inventory, refused, available);
    try t.expect(std.mem.indexOf(u8, text, "--prompt-cache-gib ") != null);
    const start = std.mem.indexOf(u8, text, "--prompt-cache-gib ").? + "--prompt-cache-gib ".len;
    const end = std.mem.indexOfScalarPos(u8, text, start, ' ').?;
    const maximum = try std.fmt.parseFloat(f64, text[start..end]);
    var smaller = refused;
    smaller.prompt_cache_gib = maximum;
    _ = try plan.fit(&c, inventory, smaller, available, &p);
    smaller.prompt_cache_gib = maximum + 1.0 / 0x1p30;
    try t.expectError(error.Qwen4PathDoesNotFit, plan.fit(&c, inventory, smaller, available, &p));
    var long = options;
    long.context = 49152;
    const context_hint = try plan.hint(&buf, &c, inventory, long, available);
    try t.expect(std.mem.indexOf(u8, context_hint, "--context 32768 or less") != null);
    _ = try plan.fit(&c, inventory, options, available, &p);
    var next = options;
    next.context = 32769;
    try t.expectError(error.Qwen4PathDoesNotFit, plan.fit(&c, inventory, next, available, &p));
    std.debug.print("Compact modelled resident bytes={d}; cache hint={d:.30}; context hint={s}\n", .{ inventory.weights, maximum, context_hint });
    const impossible: plan.Inventory = .{ .weights = 24 * GiB };
    try t.expectEqualStrings("", try plan.hint(&buf, &c, impossible, refused, available));
}

/// A Qwen4-35B-A3B-shaped config: 256 experts, top 8, the 27B-style linear and indexed layers.
fn moeShape(c: *cfg.Config) void {
    c.context = 32768;
    c.layers = 40;
    c.hidden = 2048;
    c.vocab = 248320;
    c.intermediate = 512;
    c.streams = 4;
    c.lowrank = 256;
    c.heads = 16;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.index_heads = 4;
    c.index_budget = 512;
    c.index_ratio = 4;
    c.key_heads = 16;
    c.value_heads = 32;
    c.ple_dim = 2048;
    c.experts = 256;
    c.top_k = 8;
    for (0..c.layers) |layer| c.kinds[layer] = if (layer % 4 == 3) .indexed_attention else .linear_attention;
}

test "plan: wide prefill_window requires Metal 4 EXL3 and never fires for TFP6 or non-EXL3" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @import("device_fixture.zig").config, &p);
    defer c.deinit();
    moeShape(&c);
    const available: u64 = @as(u64, 128) << 30;
    const base: plan.Options = .{ .context = 32768, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 };
    var m4 = base;
    m4.metal4 = true;
    // TFP6 must stay at prefill_window = 16 (<= 128) even with Metal 4 and >= 64 GiB available.
    const tfp6_fit = try plan.fit(&c, .{ .weights = 20 << 30, .tfp6 = true }, m4, available, &p);
    try t.expectEqual(@as(usize, 16), tfp6_fit.plan.rows);
    // Non-EXL3 formats (BF16 MoE / EXLR8 / dense) stay at prefill_window = 16 even with Metal 4.
    const non_exl3_fit = try plan.fit(&c, .{ .weights = 20 << 30 }, m4, available, &p);
    try t.expectEqual(@as(usize, 16), non_exl3_fit.plan.rows);
    // EXL3 with Metal 4 off stays at prefill_window = 16.
    const exl3_m3_fit = try plan.fit(&c, .{ .weights = 20 << 30, .exl3 = true }, base, available, &p);
    try t.expectEqual(@as(usize, 16), exl3_m3_fit.plan.rows);
    // EXL3 with Metal 4 on selects wide prefill_window when memory permits.
    const exl3_m4_fit = try plan.fit(&c, .{ .weights = 20 << 30, .exl3 = true }, m4, available, &p);
    try t.expectEqual(@as(usize, 8192), exl3_m4_fit.plan.rows);
}

test {
    _ = @import("tfp6_prefill_rows.zig");
}

test "plan: TF_QWEN4_TFP6_PREFILL_ROWS widens only TFP6 prompt passes, on Metal 4 alone; 0 keeps 16 rows" {
    const a = t.allocator;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @import("device_fixture.zig").config, &p);
    defer c.deinit();
    moeShape(&c);
    const available: u64 = @as(u64, 128) << 30;
    const tfp6: plan.Inventory = .{ .weights = 20 << 30, .tfp6 = true };
    for ([_]bool{ false, true }) |metal4| {
        var o: plan.Options = .{ .context = 32768, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0, .metal4 = metal4 };
        try t.expectEqual(@as(usize, 16), (try plan.fit(&c, tfp6, o, available, &p)).plan.rows);
        for ([_]usize{ 32, 64, 128 }) |rows| {
            o.tfp6_prefill_rows = rows;
            try t.expectEqual(if (metal4) rows else 16, (try plan.fit(&c, tfp6, o, available, &p)).plan.rows); // 975-M1
            // EXL3 and the other formats keep their own windows
            try t.expectEqual(@as(usize, if (metal4) 8192 else 16), (try plan.fit(&c, .{ .weights = 20 << 30, .exl3 = true }, o, available, &p)).plan.rows);
            try t.expectEqual(@as(usize, 16), (try plan.fit(&c, .{ .weights = 20 << 30 }, o, available, &p)).plan.rows);
        }
    }
}
