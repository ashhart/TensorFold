//! Production memory choices at exact fit boundaries without a device or model load.
const std = @import("std");
const memory = @import("families/qwen27/prompt_memory.zig");
const rows = @import("families/qwen27/prompt_rows.zig");
const Config = @import("families/qwen27/config.zig").Config;

fn config() Config {
    var c = Config{ .hidden = 5120, .intermediate = 17408, .layers = 64, .vocab = 248320, .heads = 24, .kv_heads = 4, .head_dim = 256, .k_heads = 16, .v_heads = 48, .dk = 128, .dv = 128, .conv_kernel = 4, .eps = 1e-6, .rope_dims = 64, .rope_theta = 1e7 };
    for (0..c.layers) |i| c.kinds[i] = if ((i + 1) % 4 == 0) .attention else .linear;
    return c;
}

fn fixture() memory.Fit {
    return .{ .config = config(), .context = 131072 + 128, .slots = 2, .shared = true, .current_rows = 512, .left = 0 };
}

test "qwen27 memory: the unshared prefix fits both streams where unused 512-row scratch cannot" {
    var f = fixture();
    f.shared = false;
    f.context = 32768 + 16;
    f.current_rows = 128;
    const geometry = try @import("families/qwen27/attention_plan.zig").Geometry.fromConfig(f.config, false);
    const selected = rows.frameRequested(15, false, null, geometry);
    try std.testing.expectEqual(@as(u32, 128), selected);
    f.left = try f.cost(selected, 2);
    try std.testing.expectEqual(@as(u32, 2), try f.streams(selected, true));
    try std.testing.expectError(error.TooManyStreams, f.streams(512, true));
    try std.testing.expectEqual(@as(u32, 1), try f.streams(512, false));
    f.slots = 1;
    f.left = try f.cost(selected, 1);
    try std.testing.expectEqual(@as(u32, 1), try f.streams(selected, true));
    try std.testing.expectError(error.TooManyStreams, f.streams(512, true));
    f.left -= 1;
    try std.testing.expectError(error.TooManyStreams, f.streams(selected, true));
}

test "qwen27 memory: a wide frame preserves all configured slots and the exact working-set boundary" {
    var f = fixture();
    const wide = try f.cost(2048, f.slots);
    const narrow = try f.cost(512, f.slots);
    try std.testing.expect(wide > narrow + (12 << 30));
    f.left = wide;
    try std.testing.expectEqual(@as(u32, 2048), try f.choose(rows.requested(17, false, null), false));
    f.left -= 1;
    try std.testing.expectEqual(@as(u32, 512), try f.choose(rows.requested(17, false, null), false));
    f.left = narrow;
    try std.testing.expectEqual(@as(u32, 512), try f.choose(rows.requested(17, false, null), false));
    try std.testing.expectEqual(@as(u32, 2), try f.streams(512, true));
    try std.testing.expectError(error.TooManyStreams, f.streams(2048, true));
    f.left = try f.cost(512, 1);
    try std.testing.expectEqual(@as(u32, 1), try f.streams(512, false));
    f.left -= 1;
    try std.testing.expectError(error.TooManyStreams, f.streams(512, false));
}

test "qwen27 memory: available bytes include free and inactive pages with checked arithmetic" {
    const policy = @import("sys").memory_policy;
    try std.testing.expectEqual(@as(?usize, 12 * 4096), policy.availableBytes(5, 7, 4096));
    try std.testing.expectEqual(@as(?usize, 7 * 16384), policy.availableBytes(0, 7, 16384));
    try std.testing.expectEqual(@as(?usize, 5 * 16384), policy.availableBytes(5, 0, 16384));
    try std.testing.expectEqual(@as(?usize, 0), policy.availableBytes(0, 0, 16384));
    try std.testing.expectEqual(@as(?usize, null), policy.availableBytes(1, 1, 0));
    try std.testing.expectEqual(@as(?usize, null), policy.availableBytes(std.math.maxInt(usize), 1, 4096));
    try std.testing.expectEqual(@as(?usize, null), policy.availableBytes(std.math.maxInt(usize) / 2, 1, 2));
}

test "qwen27 memory: the live available-memory reader is available only on macOS" {
    const available = @import("sys").memory_policy.available();
    if (@import("builtin").os.tag != .macos) {
        try std.testing.expectEqual(@as(?usize, null), available);
        return;
    }
    const bytes = available orelse return error.AvailableMemoryReadingFailed;
    try std.testing.expectEqual(@as(usize, 0), bytes % std.heap.pageSize());
}

test "qwen27 memory: live startup readings warn only past available memory or under pressure" {
    var f = fixture();
    f.left = try f.cost(512, f.slots);
    const page_size = 16384;
    const pages = try std.math.divCeil(usize, f.left, page_size);
    const reclaimed = @import("sys").memory_policy.availableBytes(1, pages - 1, page_size).?;
    try std.testing.expect(f.left > page_size);
    try std.testing.expectEqual(@as(?memory.Warning, null), try f.warning(512, f.slots, 128, reclaimed, 1));
    try std.testing.expectEqual(@as(?memory.Warning, null), try f.warning(512, f.slots, 128, f.left, 1));
    try std.testing.expectEqual(@as(?memory.Warning, null), try f.warning(512, f.slots, 128, null, null));
    const short = (try f.warning(512, f.slots, 128, f.left - 1, 1)).?;
    try std.testing.expectEqual(f.left, short.reserve);
    try std.testing.expectEqual(@as(u32, 1), short.streams.?);
    try std.testing.expect(short.context.? < f.context - 128);
    for ([_]u32{ 2, 4 }) |pressure| {
        const pressured = (try f.warning(512, f.slots, 128, f.left, pressure)).?;
        try std.testing.expectEqual(@as(?u32, null), pressured.streams);
        try std.testing.expectEqual(@as(?u32, null), pressured.context);
    }
    const unknown = (try f.warning(512, f.slots, 128, null, 4)).?;
    try std.testing.expectEqual(@as(?u32, null), unknown.context);
    try std.testing.expectEqual(@as(?u32, null), unknown.streams);
}

test "qwen27 memory: pressure-only warnings explain the pressure without repeating current settings" {
    var f = fixture();
    f.left = try f.cost(512, f.slots);
    for ([_]u32{ 2, 4 }) |pressure| {
        for ([_]usize{ f.left, f.left + (1 << 30) }) |available| {
            const warning = (try f.warning(512, f.slots, 128, available, pressure)).?;
            try std.testing.expectEqual(@as(?u32, null), warning.streams);
            try std.testing.expectEqual(@as(?u32, null), warning.context);
            var buffer: [1024]u8 = undefined;
            const message = try std.fmt.bufPrint(&buffer, "{f}", .{warning});
            try std.testing.expect(std.mem.indexOf(u8, message, "--parallel") == null);
            try std.testing.expect(std.mem.indexOf(u8, message, "--context") == null);
            try std.testing.expect(std.mem.indexOf(u8, message, "settings fit available memory") != null);
            try std.testing.expect(std.mem.indexOf(u8, message, "about memory pressure") != null);
        }
    }
}

test "qwen27 memory: startup recommendations fit the same drafted stream and scratch estimator" {
    for ([_]bool{ false, true }) |shared| {
        var f = fixture();
        f.shared = shared;
        f.slots = 4;
        f.ring = 2048 * 5 * 5120 * 2;
        f.planes = 7;
        f.left = try f.cost(512, f.slots);
        const free = try f.cost(512, 2);
        const warning = (try f.warning(512, f.slots, 128, free, 1)).?;
        try std.testing.expectEqual(@as(u32, 2), warning.streams.?);
        try std.testing.expect(warning.context.? < f.context - 128);
        var smaller = f;
        smaller.context = warning.context.? + 128;
        try std.testing.expect(try smaller.cost(512, f.slots) <= free);
        smaller.context += 1;
        try std.testing.expect(try smaller.cost(512, f.slots) > free);
        const empty = (try f.warning(512, f.slots, 128, 0, null)).?;
        try std.testing.expectEqual(@as(?u32, 0), empty.streams);
        try std.testing.expectEqual(@as(?u32, 0), empty.context);
        try std.testing.expectEqual(@as(u32, 4), try f.streams(512, true));
    }
}

test "qwen27 memory: startup warning explains known and unavailable readings" {
    const cases = [_]struct { warning: memory.Warning, text: []const u8 }{
        .{ .warning = .{ .reserve = 8 << 30, .available = 4 << 30, .pressure = 1, .streams = 1, .context = 8192 }, .text = "4.0 GiB available" },
        .{ .warning = .{ .reserve = 8 << 30, .available = null, .pressure = 4 }, .text = "available memory is unknown" },
        .{ .warning = .{ .reserve = 8 << 30, .available = 0, .pressure = null, .streams = 0, .context = 0 }, .text = "make memory available before starting" },
    };
    for (cases) |case| {
        var buffer: [1024]u8 = undefined;
        const message = try std.fmt.bufPrint(&buffer, "{f}", .{case.warning});
        try std.testing.expect(std.mem.indexOf(u8, message, "8.0 GiB") != null);
        try std.testing.expect(std.mem.indexOf(u8, message, case.text) != null);
    }
}

test "qwen27 memory: overrides keep their width and still refuse an unaffordable startup" {
    var f = fixture();
    f.left = try f.cost(512, 2);
    for ([_][]const u8{ "16", "512", "1024", "2048" }, [_]u32{ 16, 512, 1024, 2048 }) |text, width| {
        try std.testing.expectEqual(width, try f.choose(rows.requested(17, false, text), rows.override(text) != null));
    }
    try std.testing.expectError(error.TooManyStreams, f.streams(2048, true));
    try std.testing.expectEqual(@as(u32, 512), try f.choose(rows.requested(17, false, "invalid"), rows.override("invalid") != null));
}

test "qwen27 memory: startup counts shared scratch once and each slot's state, KV, ring and rollback bank" {
    var f = fixture();
    const narrow = try memory.runnerBytes(f.config, f.context, 1, 512, true, 0, 5);
    const old = @as(usize, f.context) * 16 * 2 * 1024 * 2 + (256 << 20);
    try std.testing.expect(narrow > old + (4 << 30));
    const wide = try memory.runnerBytes(f.config, f.context, 1, 2048, true, 0, 5);
    try std.testing.expect(wide > narrow + (12 << 30));
    try std.testing.expectEqual(wide - narrow + memory.frameBytes(f.config, 2048) - memory.frameBytes(f.config, 512), (try f.cost(2048, 1)) - (try f.cost(512, 1)));
    const ring = 2048 * 5 * 5120 * 2;
    try std.testing.expectEqual(@as(usize, 2 * ring), (try memory.runnerBytes(f.config, f.context, 2, 512, true, ring, 5)) - (try memory.runnerBytes(f.config, f.context, 2, 512, true, 0, 5)));
    f.context = 32768;
    try std.testing.expect(try f.cost(2048, 2) < wide);
    f.shared = false;
    const kv_and_slots = @as(usize, f.slots) * (@as(usize, f.context) * 16 * 2 * 1024 * 2 + (256 << 20));
    try std.testing.expect(try f.cost(512, 2) > kv_and_slots);
}

test "qwen27 memory: the development working-set cap cannot raise real capacity" {
    const real: usize = 192 << 30;
    try std.testing.expectEqual(real, try memory.workingSet(real, null));
    try std.testing.expectEqual(real, try memory.workingSet(real, "274877906944"));
    try std.testing.expectEqual(@as(usize, 40 << 30), try memory.workingSet(real, "42949672960"));
    for ([_][]const u8{ "", "0", "-1", "1.5", "18446744073709551616" }) |text| try std.testing.expectError(error.BadWorkingSetCap, memory.workingSet(real, text));
}

test "qwen27 memory: the margin is an eighth of the working set, 1 GiB on the smallest Macs and 8 GiB from 64 GiB" {
    try std.testing.expectEqual(@as(usize, 1 << 30), memory.margin(5_726_623_744));
    try std.testing.expectEqual(@as(usize, 11_453_251_584 / 8), memory.margin(11_453_251_584));
    try std.testing.expectEqual(@as(usize, 8 << 30), memory.margin(64 << 30));
    try std.testing.expectEqual(@as(usize, 8 << 30), memory.margin(192 << 30));
}

test "qwen27 memory: working sets account for weights and the margin" {
    var f = fixture();
    const weights: usize = 48 << 30;
    const wide = weights + (8 << 30) + try f.cost(2048, 2);
    const narrow = weights + (8 << 30) + try f.cost(512, 2);
    for ([_]usize{ wide, wide - 1, narrow }, [_]u32{ 2048, 512, 512 }) |working, want| {
        f.left = try memory.room(working, weights, null);
        try std.testing.expectEqual(want, try f.choose(2048, false));
    }
    try std.testing.expectEqual(@as(usize, (20 << 30) - (16 << 30) - (20 << 30) / 8), try memory.room(20 << 30, 16 << 30, null));
    try std.testing.expectEqual(@as(usize, (40 << 30) - (16 << 30) - (5 << 30)), try memory.room(192 << 30, 16 << 30, "42949672960"));
    try std.testing.expectEqual(@as(usize, 0), try memory.room(192 << 30, 200 << 30, null));
}

test "qwen27 memory: a frame that cannot fit 512 rows steps down to the narrowest that fits, never below 128" {
    var f = fixture();
    f.context = 4096;
    f.slots = 1;
    f.left = try f.cost(256, 1);
    try std.testing.expectEqual(@as(u32, 256), try f.choose(2048, false));
    try std.testing.expectEqual(@as(u32, 256), try f.choose(512, false));
    f.left -= 1;
    try std.testing.expectEqual(@as(u32, 128), try f.choose(512, false));
    f.left = 0;
    try std.testing.expectEqual(@as(u32, 128), try f.choose(512, false));
    try std.testing.expectEqual(@as(u32, 64), try f.choose(64, false));
    try std.testing.expectEqual(@as(u32, 1024), try f.choose(1024, true));
}

test "qwen27 memory: a wired-limit raise fits one stream only above the floor and rounds up to a whole MiB" {
    const mib: usize = 1 << 20;
    const used: usize = 60 << 30;
    const need: usize = 5 << 30;
    const total = used + need + (8 << 30);
    const least = total + (4 << 30); // the least RAM whose suggested limit leaves exactly the floor
    try std.testing.expectEqual(@as(?usize, total / mib), memory.wiredRaise(used, need, least));
    try std.testing.expectEqual(@as(?usize, null), memory.wiredRaise(used, need, least - 1));
    try std.testing.expectEqual(@as(?usize, null), memory.wiredRaise(used, need, total + (1 << 30)));
    try std.testing.expectEqual(@as(?usize, total / mib + 1), memory.wiredRaise(used, need + 1, least + mib));
}

test "qwen27 memory: the issue's 32 GB Mac now fits one stream, and a stream twice that size needs a raise" {
    const real: usize = 22_870_000_000; // Metal's working set on a 32 GB Mac
    const used: usize = 11_381_000_000; // weights and buffers
    const one: usize = 4_617_000_000; // one stream's scratch at this context
    try std.testing.expect(one <= try memory.room(real, used, null));
    const big: usize = 10_000_000_000;
    try std.testing.expect(big > try memory.room(real, used, null));
    const mb = memory.wiredRaise(used, big, 32 << 30) orelse return error.NoRaise;
    try std.testing.expectEqual(@as(usize, 23975), mb);
    try std.testing.expectEqual(@as(?usize, null), memory.wiredRaise(used, big, 16 << 30));
}

test "qwen27 memory: a refusal advises lowering parallel, the raise, or lowering context when RAM cannot" {
    const real: usize = 22_870_000_000;
    const used: usize = 11_381_000_000;
    const big: usize = 10_000_000_000;
    const cases = [_]struct { advice: memory.Advice, text: []const u8 }{
        .{ .advice = memory.advice(real, used, null, 4_617_000_000, 32 << 30), .text = ": lower --parallel or --context" },
        .{ .advice = memory.advice(real, used, null, big, 32 << 30), .text = ": Metal lets this Mac use 21.3 GiB; sudo sysctl iogpu.wired_limit_mb=23975 raises that limit enough for one stream at this context until reboot (or lower --context)" },
        .{ .advice = memory.advice(real, used, null, big, 16 << 30), .text = ": no wired-limit raise fits one stream and leaves 4 GiB of this Mac's 16.0 GiB of RAM to the system: lower --context" },
        .{ .advice = memory.advice(real, used, null, big, 26 << 30), .text = ": no wired-limit raise fits one stream and leaves 4 GiB of this Mac's 26.0 GiB of RAM to the system: lower --context" },
        .{ .advice = memory.advice(real, used, "10737418240", big, 32 << 30), .text = ": lower --parallel or --context" },
        .{ .advice = memory.advice(real, used, "1.5", big, 32 << 30), .text = ": lower --parallel or --context" },
        .{ .advice = memory.advice(real, used, "274877906944", big, 32 << 30), .text = ": Metal lets this Mac use 21.3 GiB; sudo sysctl iogpu.wired_limit_mb=23975 raises that limit enough for one stream at this context until reboot (or lower --context)" },
        .{ .advice = memory.advice(real, used, null, big, null), .text = ": no wired-limit raise is known to fit one stream: lower --context" },
    };
    for (cases) |c| {
        var buf: [512]u8 = undefined;
        try std.testing.expectEqualStrings(c.text, try std.fmt.bufPrint(&buf, "{f}", .{c.advice}));
    }
}

const kv_grow = @import("families/qwen27/kv_grow.zig");

test "qwen27 memory: grow-as-used K/V is off unless TF_Q27_KV_GROW names a 16-row step" {
    try std.testing.expectEqual(@as(?u32, null), try kv_grow.step(null));
    try std.testing.expectEqual(@as(?u32, null), try kv_grow.step("0"));
    try std.testing.expectEqual(@as(?u32, 4096), try kv_grow.step("4096"));
    try std.testing.expectEqual(@as(?u32, 16), try kv_grow.step("16"));
    for ([_][]const u8{ "", "-1", "15", "4097", "x", "99999999999" }) |text| try std.testing.expectError(error.BadKvGrowStep, kv_grow.step(text));
}

test "qwen27 memory: the TF_Q27_KV_GROW row accepts exactly the texts kv_grow.step accepts" {
    const settings = @import("sys").environment;
    const texts = [_][]const u8{ "0", "16", "4096", "4294967280", "+32", "1_6", "", " ", "8", "24", "15", " 16", "16 ", "-16", "x", "4294967296", "0x10" };
    for (texts) |text| {
        const reader = if (kv_grow.step(text)) |_| true else |_| false;
        const row = if (settings.parse("TF_Q27_KV_GROW", text)) |_| true else |_| false;
        try std.testing.expectEqual(reader, row);
    }
}

test "qwen27 memory: a slot starts at one step and grows to the need, a quarter more, or the context" {
    // first rows: one step, never past the context
    try std.testing.expectEqual(@as(u32, 4096), kv_grow.first(4096, 32784));
    try std.testing.expectEqual(@as(u32, 2000), kv_grow.first(4096, 2000));
    // enough already: unchanged
    try std.testing.expectEqual(@as(u32, 4096), kv_grow.rows(4096, 4096, 4096, 32784));
    try std.testing.expectEqual(@as(u32, 4096), kv_grow.rows(4096, 10, 4096, 32784));
    // the need rounded up to the step
    try std.testing.expectEqual(@as(u32, 8192), kv_grow.rows(4096, 4097, 4096, 32784));
    try std.testing.expectEqual(@as(u32, 32768), kv_grow.rows(4096, 30001, 4096, 32784));
    // a quarter more than held when that is past the rounded need
    try std.testing.expectEqual(@as(u32, 20480), kv_grow.rows(16384, 16385, 4096, 32784));
    try std.testing.expectEqual(@as(u32, 20480), kv_grow.rows(16384, 16385, 16, 32784));
    // never past the context
    try std.testing.expectEqual(@as(u32, 32784), kv_grow.rows(32768, 32780, 4096, 32784));
    try std.testing.expectEqual(@as(u32, 32784), kv_grow.rows(28672, 28673, 4096, 32784));
}

test "qwen27 memory: an emptied slot takes its prompt's rows at once, at least one step, at most the context" {
    try std.testing.expectEqual(@as(u32, 4096), kv_grow.admitted(1, 4096, 131088));
    try std.testing.expectEqual(@as(u32, 4096), kv_grow.admitted(4096, 4096, 131088));
    try std.testing.expectEqual(@as(u32, 8192), kv_grow.admitted(4097, 4096, 131088));
    // one growth for a 65,536-token prompt, where growing from the first rows takes ten
    try std.testing.expectEqual(@as(u32, 65536), kv_grow.admitted(65536, 4096, 131088));
    try std.testing.expectEqual(@as(u32, 131088), kv_grow.admitted(131080, 4096, 131088));
    try std.testing.expectEqual(@as(u32, 2000), kv_grow.admitted(64, 4096, 2000));
}

test "qwen27 memory: growing moves every K/V head to its place in the wider buffer" {
    // 4 heads of dim 256 in bf16: head h starts at h * rows * 256 * 2 bytes
    var moves: [4]kv_grow.Move = undefined;
    const got = kv_grow.moves(&moves, 4, 256, 4096, 8192);
    try std.testing.expectEqual(@as(usize, 4), got.len);
    for (got, 0..) |m, h| {
        try std.testing.expectEqual(h * 4096 * 256 * 2, m.from);
        try std.testing.expectEqual(h * 8192 * 256 * 2, m.to);
        try std.testing.expectEqual(@as(usize, 4096 * 256 * 2), m.len);
    }
    // the old buffer's bytes are exactly covered, the new head regions never overlap
    try std.testing.expectEqual(@as(usize, 4 * 4096 * 256 * 2), got[3].from + got[3].len);
    try std.testing.expect(got[2].to + got[2].len <= got[3].to);
    // a slot's bytes at a row count, for the residency set and the memory receipts
    try std.testing.expectEqual(@as(usize, 8 * 2 * 4096 * 1024 * 2), kv_grow.slotBytes(8, 1024, 4096));
}

const tap_ring = @import("families/qwen27/tap_ring.zig");
const Ring = tap_ring.Ring;
const mtl_fake = @import("metal");

/// A ring that starts at `held` rows and grows by tap_ring.grow, as a parked slot's ring does.
const Growing = struct {
    buf: mtl_fake.Buffer,
    held: u32,
    window: u32,
    stride: usize,
    asks: u32 = 0,
    fn make(n: u32, stride: usize) !mtl_fake.Buffer {
        const data = try std.testing.allocator.alignedAlloc(u8, .@"16", n * stride);
        @memset(data, 0);
        return .{ .id = n, .data = data };
    }
    fn free(b: mtl_fake.Buffer) void {
        std.testing.allocator.free(b.data);
    }
    fn run(ctx: *anyopaque, want: u32) anyerror!mtl_fake.Buffer {
        const g: *Growing = @ptrCast(@alignCast(ctx));
        g.asks += 1;
        if (want <= g.held) return g.buf;
        const next = tap_ring.grownRows(g.held, want, 16, g.window);
        const fresh = try make(next, g.stride);
        tap_ring.carry(g.buf, fresh, g.held, g.stride);
        free(g.buf);
        g.buf = fresh;
        g.held = next;
        return fresh;
    }
};

test "qwen27 memory: a growing taps ring holds the same rows at the same places as a whole-window ring" {
    const window: u32 = 64;
    const stride: usize = 4;
    var whole_end: u64 = 0;
    var grow_end: u64 = 0;
    const whole_buf = try Growing.make(window, stride);
    defer Growing.free(whole_buf);
    var g = Growing{ .buf = try Growing.make(16, stride), .held = 16, .window = window, .stride = stride };
    defer Growing.free(g.buf);
    const whole = Ring{ .buf = whole_buf, .end = &whole_end, .window = window, .stride = stride };
    var growing = Ring{ .buf = g.buf, .end = &grow_end, .window = window, .stride = stride, .grow = .{ .ctx = &g, .run = Growing.run } };
    const src = try Growing.make(128, stride);
    defer Growing.free(src);
    var next: u32 = 1;
    for ([_]u32{ 5, 11, 1, 20, 30, 40 }) |n| { // past 16, 32 and the 64-row window: grows, then wraps
        for (0..n) |i| std.mem.writeInt(u32, src.contents()[i * stride ..][0..4], next + @as(u32, @intCast(i)), .little);
        next += n;
        try whole.absorb(src, 0, n);
        try growing.absorb(src, 0, n);
        try std.testing.expectEqual(whole_end, grow_end);
        const first = whole_end -| window;
        for (first..whole_end) |pos| {
            const at = (pos % window) * stride;
            try std.testing.expectEqualSlices(u8, whole_buf.contents()[at..][0..stride], g.buf.contents()[at..][0..stride]);
        }
    }
    try std.testing.expectEqual(window, g.held); // a wrapped ring holds the whole window
    // a restore into the ring asks for its rows first; a held ring is not asked to grow
    var restored = Ring{ .buf = g.buf, .end = &grow_end, .window = window, .stride = stride, .grow = .{ .ctx = &g, .run = Growing.run } };
    try restored.hold(200);
    try std.testing.expectEqual(window, g.held);
    try std.testing.expectEqual(@as(u32, 16), tap_ring.grownRows(16, 3, 16, 64));
    try std.testing.expectEqual(@as(u32, 48), tap_ring.grownRows(16, 33, 16, 64));
    try std.testing.expectEqual(@as(u32, 64), tap_ring.grownRows(48, 49, 16, 64));
}

test "qwen27 memory: absorbBytes past the window keeps the trailing window rows bit-exact" {
    const window: u32 = 16;
    const stride: usize = 4;
    const whole_buf = try Growing.make(window, stride);
    defer Growing.free(whole_buf);
    var g = Growing{ .buf = try Growing.make(8, stride), .held = 8, .window = window, .stride = stride };
    defer Growing.free(g.buf);
    var whole_end: u64 = 5;
    var grow_end: u64 = 5;
    const whole = Ring{ .buf = whole_buf, .end = &whole_end, .window = window, .stride = stride };
    const growing = Ring{ .buf = g.buf, .end = &grow_end, .window = window, .stride = stride, .grow = .{ .ctx = &g, .run = Growing.run } };
    const src = try Growing.make(80, stride);
    defer Growing.free(src);
    var seed_val: u32 = 100;
    for ([_]u32{ 53, 16, 17, 1 }) |n| {
        const start = whole_end;
        for (0..n) |i| std.mem.writeInt(u32, src.contents()[i * stride ..][0..4], seed_val + @as(u32, @intCast(i)), .little);
        try whole.absorb(src, 0, n);
        try growing.absorb(src, 0, n);
        try std.testing.expectEqual(start + n, whole_end);
        try std.testing.expectEqual(whole_end, grow_end);
        const keep = @min(n, window);
        for (0..keep) |k| {
            const idx = n - keep + k;
            const at = ((start + idx) % window) * stride;
            const want = src.contents()[idx * stride ..][0..stride];
            try std.testing.expectEqualSlices(u8, want, whole_buf.contents()[at..][0..stride]);
            try std.testing.expectEqualSlices(u8, want, g.buf.contents()[at..][0..stride]);
        }
        seed_val += n;
    }
}

test "qwen27 memory: startup reserve includes mixed-stack and byte-sum prompt stage buffers" {
    const c27 = config();
    var c9 = c27;
    c9.hidden = 4096;
    c9.intermediate = 12288;
    c9.layers = 36;
    c9.heads = 16;
    c9.kv_heads = 4;
    c9.k_heads = 16;
    c9.v_heads = 32;
    const s27 = memory.quantStageBytes(c27, 512);
    const s9 = memory.quantStageBytes(c9, 512);
    try std.testing.expect(s27 >= 512 * 17408 * 2 + 512 * (17408 / 64) * 4);
    try std.testing.expect(s9 >= 512 * 12288 * 2 + 512 * (12288 / 64) * 4);
    try std.testing.expect(s27 > s9);
}

test "qwen27 memory: default keeps main admission bytes and each opt-in adds only its own scratch" {
    var f = fixture();
    const base = try memory.runnerBytes(f.config, f.context, f.slots, f.current_rows, f.shared, f.ring, f.planes);
    try std.testing.expectEqual(base, try f.cost(f.current_rows, f.slots));
    f.stack_rows = true;
    const stage = memory.quantStageBytesFor(f.config, f.current_rows, true, false, 0);
    try std.testing.expectEqual(base + stage, try f.cost(f.current_rows, f.slots));
    f.five_bytes = true;
    try std.testing.expectEqual(base + memory.quantStageBytes(f.config, f.current_rows), try f.cost(f.current_rows, f.slots));
    f.stack_rows = false;
    try std.testing.expectEqual(base + memory.quantStageBytesFor(f.config, f.current_rows, false, true, 0), try f.cost(f.current_rows, f.slots));
}

const start_charge = @import("families/qwen27/start_charge.zig");

test "qwen27 memory: startup reads both scratch switches strictly, byte codes only on tensor units" {
    const values = [_]?[]const u8{ null, "0", "1" };
    for ([_]bool{ false, true }) |units| for (values) |stack| for (values) |five| {
        const s = try start_charge.Scratch.of(units, stack, five, 0);
        try std.testing.expectEqual(stack != null and stack.?[0] == '1', s.stack_rows);
        try std.testing.expectEqual(units and five != null and five.?[0] == '1', s.five_bytes);
    };
    try std.testing.expectError(error.InvalidEnvironment, start_charge.Scratch.of(false, "yes", null, 0));
    try std.testing.expectError(error.InvalidEnvironment, start_charge.Scratch.of(true, null, "yes", 0));
    try std.testing.expect(!(try start_charge.Scratch.of(false, null, "yes", 0)).five_bytes);
}

test "qwen27 memory: the fit quote charges each scratch switch at live startup's exact bytes" {
    const c = config();
    const rows_value = "512";
    const base: start_charge.Start = .{ .c = c, .window = 128, .shared = true, .generation = 17, .current = 512, .held = 40 << 30, .left = 1 << 40, .working_set = 96 << 30, .scratch = .{} };
    const plain = try start_charge.charge(base, 32768, 2, true, 5, rows_value);
    for ([_]start_charge.Scratch{ .{ .stack_rows = true }, .{ .five_bytes = true }, .{ .stack_rows = true, .five_bytes = true }, .{ .staged = 6144 } }) |scratch| {
        var s = base;
        s.scratch = scratch;
        const quote = try start_charge.charge(s, 32768, 2, true, 5, rows_value);
        const stage = memory.quantStageBytesFor(c, 512, scratch.stack_rows, scratch.five_bytes, scratch.staged);
        try std.testing.expect(stage > 0);
        try std.testing.expectEqual(plain.total + stage, quote.total);
        // serve's own sequence beside a loaded model: the same Fit, rows, streams and cost
        var live = start_charge.fit(c, 32768, s.window, 2, s.shared, 0, 5, s.current, quote.total - s.held, scratch);
        const rows_live = try start_charge.rows(live, s.generation, s.window, rows_value);
        try std.testing.expectEqual(quote.rows, rows_live);
        try std.testing.expectEqual(@as(u32, 2), try live.streams(rows_live, true));
        live.left -= 1;
        try std.testing.expectError(error.TooManyStreams, live.streams(rows_live, true));
        s.left = quote.total - s.held;
        try std.testing.expectEqual(@as(u32, 2), (try start_charge.charge(s, 32768, 2, true, 5, rows_value)).slots);
        s.left -= 1;
        try std.testing.expectEqual(@as(u32, 0), (try start_charge.charge(s, 32768, 2, true, 5, rows_value)).slots);
        s.scratch = .{};
        try std.testing.expectEqual(@as(u32, 2), (try start_charge.charge(s, 32768, 2, true, 5, rows_value)).slots);
    }
}

test "qwen27 memory: a mixed stack's decoded rows are charged with prompt staging off, to the byte" {
    const off = try start_charge.Scratch.of(true, null, null, 6144); // oQ2's and oQ4e's widest lane member, in_proj_z
    try std.testing.expect(!off.stack_rows and !off.five_bytes);
    const c = config();
    const stage = 128 * 6144 * 2;
    for ([_]u32{ 128, 512, 2048 }) |r| {
        var plain = start_charge.fit(c, 131072, 128, 2, true, 0, 5, 512, 0, .{});
        var mixed = start_charge.fit(c, 131072, 128, 2, true, 0, 5, 512, 0, off);
        try std.testing.expectEqual(try plain.cost(r, 2) + stage, try mixed.cost(r, 2)); // whatever the prompt frame
        mixed.left = try mixed.cost(r, 2);
        try std.testing.expectEqual(@as(u32, 2), try mixed.streams(r, true));
        mixed.left -= 1;
        try std.testing.expectError(error.TooManyStreams, mixed.streams(r, true));
        plain.left = mixed.left;
        try std.testing.expectEqual(@as(u32, 2), try plain.streams(r, true)); // the charge alone refuses it
    }
    // one buffer holds either stage: a prompt chunk's covers the decoded rows', except in a frame under 128 rows
    const on = memory.quantStageBytesFor(c, 512, true, false, 0);
    try std.testing.expectEqual(on, memory.quantStageBytesFor(c, 512, true, false, 17408));
    try std.testing.expectEqual(memory.quantStageBytesFor(c, 128, true, false, 0), memory.quantStageBytesFor(c, 64, true, false, 17408));
}
