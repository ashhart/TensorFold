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

test "plan: wide prefill_window requires Metal 4 EXL3 or TFQ and never fires for dense or Metal 3" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @import("device_fixture.zig").config, &p);
    defer c.deinit();
    moeShape(&c);
    const available: u64 = @as(u64, 128) << 30;
    const base: plan.Options = .{ .context = 32768, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 };
    var m4 = base;
    m4.metal4 = true;
    // TFQ with Metal 4 off stays at prefill_window = 16, and with Metal 4 on selects wide prefill_window.
    const tfp6_m3_fit = try plan.fit(&c, .{ .weights = 20 << 30, .tfp6 = true }, base, available, &p);
    try t.expectEqual(@as(usize, 16), tfp6_m3_fit.plan.rows);
    const tfp6_fit = try plan.fit(&c, .{ .weights = 20 << 30, .tfp6 = true }, m4, available, &p);
    try t.expectEqual(@as(usize, 8192), tfp6_fit.plan.rows);
    // Non-EXL3 formats (BF16 MoE / EXLR8 / dense) stay at prefill_window = 16 even with Metal 4.
    const non_exl3_fit = try plan.fit(&c, .{ .weights = 20 << 30 }, m4, available, &p);
    try t.expectEqual(@as(usize, 16), non_exl3_fit.plan.rows);
    // EXL3 with Metal 4 off stays at prefill_window = 16.
    const exl3_m3_fit = try plan.fit(&c, .{ .weights = 20 << 30, .exl3 = true }, base, available, &p);
    try t.expectEqual(@as(usize, 16), exl3_m3_fit.plan.rows);
    // EXL3 with Metal 4 on selects wide prefill_window when memory permits.
    const exl3_m4_fit = try plan.fit(&c, .{ .weights = 20 << 30, .exl3 = true }, m4, available, &p);
    try t.expectEqual(@as(usize, 8192), exl3_m4_fit.plan.rows);
    // Long contexts (> 262k) cap prefill_window to 2048 to keep scratch bounded.
    c.context = 1 << 20;
    var m4_1m = m4;
    m4_1m.context = 1 << 20;
    const exl3_1m_fit = try plan.fit(&c, .{ .weights = 20 << 30, .exl3 = true }, m4_1m, available, &p);
    try t.expectEqual(@as(usize, 2048), exl3_1m_fit.plan.rows);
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
        try t.expectEqual(@as(usize, if (metal4) 8192 else 16), (try plan.fit(&c, tfp6, o, available, &p)).plan.rows);
        for ([_]usize{ 32, 64, 128, 256 }) |rows| {
            o.tfp6_prefill_rows = rows;
            try t.expectEqual(if (metal4) rows else 16, (try plan.fit(&c, tfp6, o, available, &p)).plan.rows); // 975-M1
            // EXL3 and the other formats keep their own windows
            try t.expectEqual(@as(usize, if (metal4) 8192 else 16), (try plan.fit(&c, .{ .weights = 20 << 30, .exl3 = true }, o, available, &p)).plan.rows);
            try t.expectEqual(@as(usize, 16), (try plan.fit(&c, .{ .weights = 20 << 30 }, o, available, &p)).plan.rows);
        }
    }
}

test "plan: TF_QWEN4_WIDE_PROMPT reads TFP6 prompts 128 rows a pass without Metal 4 and changes nothing else" {
    const a = t.allocator;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @import("device_fixture.zig").config, &p);
    defer c.deinit();
    moeShape(&c);
    const available: u64 = @as(u64, 128) << 30;
    const tfp6: plan.Inventory = .{ .weights = 20 << 30, .tfp6 = true };
    var o: plan.Options = .{ .context = 32768, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 };
    const off = try plan.fit(&c, tfp6, o, available, &p);
    try t.expectEqual(@as(usize, 16), off.plan.rows);
    o.wide_prompt = true;
    const on = try plan.fit(&c, tfp6, o, available, &p);
    try t.expectEqual(@as(usize, 128), on.plan.rows);
    // One byte short of the wide plan, the open falls back to 16 rows.
    const need = on.plan.device + on.draw;
    try t.expectEqual(@as(usize, 128), (try plan.fit(&c, tfp6, o, need, &p)).plan.rows);
    try t.expectEqual(@as(usize, 16), (try plan.fit(&c, tfp6, o, need - 1, &p)).plan.rows);
    for ([_]plan.Inventory{ .{ .weights = 20 << 30, .exl3 = true }, .{ .weights = 20 << 30 } }) |other|
        try t.expectEqual(@as(usize, 16), (try plan.fit(&c, other, o, available, &p)).plan.rows);
    // Metal 4's kernel set keeps its own windows and TF_QWEN4_TFP6_PREFILL_ROWS.
    o.metal4 = true;
    try t.expectEqual(@as(usize, 8192), (try plan.fit(&c, tfp6, o, available, &p)).plan.rows);
    o.tfp6_prefill_rows = 32;
    try t.expectEqual(@as(usize, 32), (try plan.fit(&c, tfp6, o, available, &p)).plan.rows);
}

test "plan: TFQ prefill rows: every accepted value is a pass Experts.load takes; 0 and past 256 are not" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @import("device_fixture.zig").config, &p);
    defer c.deinit();
    moeShape(&c);
    const rows_env = @import("tfp6_prefill_rows.zig");
    const tfp6 = @import("metal_tfq6.zig");
    for ([_][]const u8{ "32", "64", "128", "256" }) |raw| try t.expect(tfp6.launchable(try rows_env.setting(raw), c.hidden, c.intermediate));
    for ([_]usize{ 1, 16, 17, 255 }) |rows| try t.expect(tfp6.launchable(rows, c.hidden, c.intermediate));
    try t.expect(!tfp6.launchable(0, c.hidden, c.intermediate));
    try t.expect(!tfp6.launchable(tfp6.max_rows + 1, c.hidden, c.intermediate));
    try t.expect(!tfp6.launchable(256, c.hidden + 64, c.intermediate));
    // verify batches (16 rows a stream, capped at 128) stay inside the same limit at every --parallel
    for ([_]usize{ 1, 8, 128 }, [_]usize{ 16, 128, 128 }) |streams, verify| {
        try t.expectEqual(verify, try @import("native_admission.zig").verifyRows(.{ .capacity = 32768, .streams = streams, .budget = 0 }));
        try t.expect(verify < tfp6.max_rows);
    }
}

test "plan: a wider TFQ pass charges its scratch, and a budget short of 256 rows falls back to 16, never 128" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @import("device_fixture.zig").config, &p);
    defer c.deinit();
    moeShape(&c);
    const tfp6: plan.Inventory = .{ .weights = 20 << 30, .tfp6 = true };
    var o: plan.Options = .{ .context = 32768, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0, .metal4 = true };
    var need: [5]u64 = undefined;
    var m3 = o;
    m3.metal4 = false;
    const base_fit = try plan.fit(&c, tfp6, m3, @as(u64, 128) << 30, &p);
    try t.expectEqual(@as(usize, 16), base_fit.plan.rows);
    need[0] = base_fit.plan.device + base_fit.draw;
    for ([_]usize{ 32, 64, 128, 256 }, 1..) |rows, i| {
        o.tfp6_prefill_rows = rows;
        const f = try plan.fit(&c, tfp6, o, @as(u64, 128) << 30, &p);
        try t.expectEqual(rows, f.plan.rows);
        need[i] = f.plan.device + f.draw;
        try t.expect(need[i] > need[i - 1]);
    }
    o.tfp6_prefill_rows = 256;
    try t.expectEqual(@as(usize, 256), (try plan.fit(&c, tfp6, o, need[4], &p)).plan.rows);
    const short = try plan.fit(&c, tfp6, o, need[4] - 1, &p);
    try t.expectEqual(@as(usize, 16), short.plan.rows);
    try t.expectEqual(need[0], short.plan.device + short.draw);
    try t.expectError(error.Qwen4PathDoesNotFit, plan.fit(&c, tfp6, o, need[0] - 1, &p));
}

fn RowsEngine(comptime backend: @import("native_admission.zig").Backend) type {
    return struct {
        const Gpu = struct {
            pub const kind = backend;
            last_only: bool,
            pub fn supportsLastStateOnly(g: *const Gpu) bool {
                return g.last_only;
            }
        };
        o: @import("native_admission.zig").Options,
        gpu: Gpu,
        trace: ?u8 = null,
        loop4hc: ?u8 = null,
        hc_cascade: ?struct { phase_gated: bool } = null,
    };
}

test "plan: prompt rows: only last-only Metal and CUDA passes take wide windows; every other pass keeps 16 rows" {
    const rows = @import("prompt_rows.zig").rows;
    for ([_]usize{ 0, 16, 32, 64, 128, 256 }) |pw| {
        const wide = @max(pw, 16);
        const o: @import("native_admission.zig").Options = .{ .capacity = 32768, .prefill_window = pw, .budget = 0 };
        var e: RowsEngine(.metal) = .{ .o = o, .gpu = .{ .last_only = true } };
        try t.expectEqual(wide, rows(e));
        e.hc_cascade = .{ .phase_gated = true };
        try t.expectEqual(wide, rows(e));
        e.hc_cascade = .{ .phase_gated = false };
        try t.expectEqual(@as(usize, 16), rows(e));
        e.hc_cascade = null;
        e.trace = 0;
        try t.expectEqual(@as(usize, 16), rows(e));
        e.trace = null;
        e.loop4hc = 0;
        try t.expectEqual(@as(usize, 16), rows(e));
        e.loop4hc = null;
        e.gpu.last_only = false;
        try t.expectEqual(@as(usize, 16), rows(e));
        try t.expectEqual(wide, rows(RowsEngine(.cuda){ .o = o, .gpu = .{ .last_only = true } }));
        try t.expectEqual(@as(usize, 16), rows(RowsEngine(.cuda){ .o = o, .gpu = .{ .last_only = false } }));
        try t.expectEqual(@as(usize, 16), rows(RowsEngine(.vulkan){ .o = o, .gpu = .{ .last_only = true } }));
    }
    // a short context caps the pass at the context, never past it
    const short: RowsEngine(.metal) = .{ .o = .{ .capacity = 100, .prefill_window = 256, .budget = 0 }, .gpu = .{ .last_only = true } };
    try t.expectEqual(@as(usize, 100), rows(short));
}

test "plan: UTQ inventory selects wide prefill on Metal 3 and Metal 4 and charges UTQ scratch" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @import("device_fixture.zig").config, &p);
    defer c.deinit();
    moeShape(&c);
    const utq_sizing = @import("metal_utq_weights.zig").Sizing(@import("core").utq_metal_layout, @import("core").utq);
    const utq: plan.Inventory = .{ .weights = 16 << 30, .utq = true, .utq_k_max = c.hidden };
    const s16 = try utq_sizing.scratchBytesForK(&c, utq.utq_k_max, 16);
    const s8192 = try utq_sizing.scratchBytesForK(&c, utq.utq_k_max, 8192);
    try t.expectEqual(utq.weights + s16, try utq.at(&c, 16));
    try t.expectEqual(utq.weights + s8192, try utq.at(&c, 8192));
    try t.expect(s8192 > s16);
    const available: u64 = @as(u64, 128) << 30;
    const base: plan.Options = .{ .context = 32768, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 };
    var m4 = base;
    m4.metal4 = true;
    const m3_fit = try plan.fit(&c, utq, base, available, &p);
    try t.expectEqual(@as(usize, 8192), m3_fit.plan.rows);
    const m4_fit = try plan.fit(&c, utq, m4, available, &p);
    try t.expectEqual(@as(usize, 8192), m4_fit.plan.rows);
    const min_utq: plan.Inventory = .{ .weights = 10 << 30, .utq = true };
    const min_fit = try plan.fit(&c, min_utq, base, @as(u64, 15) << 30, &p);
    try t.expectEqual(@as(usize, 16), min_fit.plan.rows);
    const exact16 = min_fit.plan.device + min_fit.draw;
    try t.expectError(error.Qwen4PathDoesNotFit, plan.fit(&c, min_utq, base, exact16 - 1, &p));
}

test "plan: 512-expert top-10 EXL3 requires Metal 4 kernels" {
    const admission = @import("native_admission.zig");
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @import("device_fixture.zig").config, &p);
    defer c.deinit();
    moeShape(&c);
    c.experts = 512;
    c.top_k = 10;
    c.intermediate = 640;
    c.quant.mode = .exl3;
    const available: u64 = @as(u64, 256) << 30;
    const base: plan.Options = .{ .context = 32768, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 };
    try t.expectError(error.UnsupportedQwen4, plan.fit(&c, .{ .weights = 120 << 30, .exl3 = true }, base, available, &p));
    try t.expectEqualStrings(admission.metal4_moe_refusal, p.name());
    var buf: [256]u8 = undefined;
    try t.expectEqualStrings("", try plan.hint(&buf, &c, .{ .weights = 120 << 30, .exl3 = true }, base, available));
    var m4 = base;
    m4.metal4 = true;
    try t.expectError(error.UnsupportedQwen4, plan.fit(&c, .{ .weights = 120 << 30 }, m4, available, &p));
    try t.expectError(error.UnsupportedQwen4, plan.fit(&c, .{ .weights = 120 << 30, .exl3 = true, .tfp6 = true }, m4, available, &p));
    const ok = try plan.fit(&c, .{ .weights = 120 << 30, .exl3 = true }, m4, available, &p);
    try t.expectEqual(@as(usize, 8192), ok.plan.rows);
}
