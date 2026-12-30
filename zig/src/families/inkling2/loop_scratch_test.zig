//! Model.init's one transient arena through the real allocation, failure, round and boot-pack paths, without a GPU.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const plan = @import("plan.zig");
const ops = @import("ops.zig");
const engine = @import("loop_engine.zig");
const weights = @import("loop_weights.zig");
const scratch = @import("loop_scratch.zig");
const rec = @import("loop_graph_recording.zig");
const fixture = @import("loop_graph_fixture.zig");
const cuda_pack = @import("cuda_pack.zig");
const sys = @import("sys");
const t = std.testing;
const mib = 1 << 20;

/// A DeviceBuffer hook handing out 512-byte aligned addresses and counting the live ones.
const Track = struct {
    live: i64 = 0,
    made: usize = 0,
    next: u64 = 0x200_0000_0000, // past the test Vmm's 64 GiB from 0x100_0000_0000
    intervals: [64][2]u64 = undefined,
    count: usize = 0,
    fn alloc(ctx: *anyopaque, len: usize) ?u64 {
        const r: *Track = @ptrCast(@alignCast(ctx));
        const at = r.next;
        r.live += 1;
        r.made += 1;
        r.next += std.mem.alignForward(u64, len, 512);
        if (r.count < r.intervals.len) {
            r.intervals[r.count] = .{ at, at + len };
            r.count += 1;
        }
        return at;
    }
    fn free(ctx: *anyopaque, _: u64) bool {
        const r: *Track = @ptrCast(@alignCast(ctx));
        r.live -= 1;
        return true;
    }
    fn hook(r: *Track) cuda.memory.Hook {
        return .{ .ctx = r, .alloc = alloc, .free = free };
    }
};

fn memset(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) i32 {
    return 0;
}

/// The recording driver with the slot grow's memset; every allocation goes to an installed hook.
fn driver() cuda.Driver {
    var d = rec.driver();
    d.api.cuMemsetD8Async = memset;
    return d;
}

/// Unsets the settings these tests read (pass rows, graph capture) and restores the caller's values.
const EnvGuard = struct {
    const names = [_][:0]const u8{ "TF_INKLING2_PROMPT_ROWS", "TF_GRAPH_CACHE" };
    saved: [names.len]?[:0]u8 = @splat(null),
    fn init() !EnvGuard {
        var g: EnvGuard = .{};
        errdefer for (g.saved) |v| if (v) |x| t.allocator.free(x);
        for (names, &g.saved) |n, *v| if (sys.getenv(n)) |x| {
            v.* = try t.allocator.dupeSentinel(u8, x, 0);
        };
        for (names) |n| _ = sys.env.unsetenv(n);
        return g;
    }
    fn restore(g: *EnvGuard) void {
        for (names, g.saved) |n, v| if (v) |x| {
            _ = sys.env.setenv(n, x.ptr, 1);
            t.allocator.free(x);
        };
    }
};

fn miniWeights(a: std.mem.Allocator) !weights.Weights {
    var why: config.Why = .{};
    var w: weights.Weights = undefined;
    w.c = try config.parse(a, @import("config_test.zig").mini, &why);
    var precisions: [24]plan.Precision = @splat(.nvfp4);
    w.p = try plan.build(&w.c.text, &precisions);
    return w;
}

/// The transient buffer of `m`: the one holding `t`; fails unless every transient field lies in it as planned.
fn expectArena(m: *const engine.Model, a: *const scratch.Arena) !cuda.DeviceBuffer {
    var found: ?cuda.DeviceBuffer = null;
    for (m.buffers.items) |b| if (m.s.t >= b.ptr and m.s.t < b.ptr + b.len) {
        try t.expect(found == null);
        found = b;
    };
    const arena = found orelse return error.TestUnexpectedResult;
    try t.expectEqual(a.bytes, arena.len);
    var r: std.EnumArray(scratch.Buf, [2]u64) = .initUndefined();
    inline for (comptime std.enums.values(scratch.Buf)) |b| {
        const at: u64 = @field(m.s, @tagName(b));
        try t.expectEqual(a.ptr(arena.ptr, b), at);
        try t.expect(at % 256 == 0 and at >= arena.ptr and at + a.len.get(b) <= arena.ptr + arena.len);
        r.set(b, .{ at, at + a.len.get(b) });
    }
    try t.expectEqual(@as(?[2]scratch.Buf, null), scratch.overlapping(r));
    try t.expect(scratch.Arena.disjoint(r.get(.t), r.get(.logits)));
    return arena;
}

test "Inkling scratch: Model.init allocates 19 persistent buffers and one arena, and deinit frees every one" {
    var env = try EnvGuard.init();
    defer env.restore();
    var a: std.heap.ArenaAllocator = .init(t.allocator);
    defer a.deinit();
    const w = try miniWeights(a.allocator());
    const c = w.c.text;
    var d = driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    for ([_]usize{ 65536, 262144 }, [_]usize{ 1168, 1324 }) |context, saved| {
        rec.reset();
        rec.uploads = 0;
        var track: Track = .{};
        const before = cuda.memory.currentHook();
        cuda.memory.setHook(track.hook());
        defer cuda.memory.setHook(before);
        var m = try engine.Model.init(t.allocator, &d, s, &w, context);
        var freed = false;
        defer if (!freed) m.deinit();
        const rows = m.pass_rows;
        const sizes = try scratch.sizesFor(&c, rows, engine.prompt_rows, engine.round_rows, context);
        const plan_ = try scratch.planArena(sizes);
        try t.expectEqual(@as(usize, 6 + 5 + ops.max_blocks + 1), m.buffers.items.len);
        const arena = try expectArena(&m, &plan_);
        var held: usize = 0;
        for (m.buffers.items) |b| held += b.len;
        const h: usize = c.hidden;
        const K = @import("kernels.zig");
        var persistent: usize = 3 * rows * 4 + (5 + ops.max_blocks) * rows * h * 2;
        for ([_]usize{ engine.max_slots * @sizeOf(K.Seg), engine.max_slots * 24, engine.max_slots * 2 * 128 * @sizeOf(K.Tile) }) |x| persistent += @max(x, 256);
        try t.expectEqual(persistent + arena.len, held);
        try t.expect(try scratch.unaliasedBytes(sizes) - arena.len > saved * mib);
        m.deinit();
        freed = true;
        try t.expectEqual(@as(i64, 0), track.live);
    }
}

test "Inkling scratch: Model.init out of device memory at any allocation leaks no buffer" {
    var env = try EnvGuard.init();
    defer env.restore();
    var a: std.heap.ArenaAllocator = .init(t.allocator);
    defer a.deinit();
    const w = try miniWeights(a.allocator());
    var d = driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var track: Track = .{};
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(track.hook());
    defer cuda.memory.setHook(before);
    rec.reset();
    rec.uploads = 0;
    var order: [32]usize = undefined;
    var n: usize = 0;
    {
        var m = try engine.Model.init(t.allocator, &d, s, &w, 65536);
        defer m.deinit();
        for (m.buffers.items) |b| {
            order[n] = b.len;
            n += 1;
        }
        const slot = engine.slotAllocs(&m.layout, m.w);
        for ([_]usize{ slot[1], slot[2], slot[3], slot[0] }) |len| { // newSlot's three, then the slots' caches
            order[n] = len;
            n += 1;
        }
    }
    try t.expectEqual(@as(i64, 0), track.live);
    const transient = 6 + 5; // ids..bank1 come first, the arena next, the blocks after it
    try t.expect(order[transient] > 900 * mib);
    var budget: usize = 0;
    for (order[0..n]) |len| {
        const used = cuda.memory.usage(false);
        const previous = try cuda.memory.setAllocationLimit(used.device + used.host + budget);
        defer _ = cuda.memory.setAllocationLimit(previous) catch unreachable;
        try t.expectError(error.OutOfDeviceMemory, engine.Model.init(t.allocator, &d, s, &w, 65536));
        try t.expectEqual(@as(i64, 0), track.live);
        try t.expectEqual(used.device, cuda.memory.usage(false).device);
        budget += len;
    }
}

test "Inkling scratch: a Model.init arena runs the 48-visit prompt, graph-captured decode and tap paths" {
    var env = try EnvGuard.init();
    defer env.restore();
    rec.reset();
    var d = driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    f.enableDSpark();
    var track: Track = .{};
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(track.hook());
    defer cuda.memory.setHook(before);
    rec.uploads = 0;
    var m = try engine.Model.init(t.allocator, &d, s, &f.weights, 65536);
    var freed = false;
    defer if (!freed) m.deinit();
    const plan_ = try scratch.plan(&f.weights.c.text, m.pass_rows, engine.prompt_rows, engine.round_rows, 65536);
    _ = try expectArena(&m, &plan_);
    rec.uploads = 0;
    try m.addSlots(s, 3);
    try m.prepareTaps();
    try m.prepareDFlashTaps();
    var tokens: [engine.prompt_rows]u32 = undefined;
    for (&tokens, 0..) |*x, i| x.* = @intCast(i % 1000 + 1);
    rec.uploads = 0;
    rec.executed = .{};
    try m.forward(&f.kernels, s, &tokens, 0, tokens.len - 1, 1, false);
    try t.expect(rec.executed.kernels > 1000);
    for (0..2) |step| {
        const chains = [_]engine.Model.Chain{
            .{ .slot = 0, .p0 = 2048 + step, .tokens = tokens[0..4] },
            .{ .slot = 1, .p0 = 100 + step, .tokens = tokens[4..5] },
            .{ .slot = 2, .p0 = 7000 + step, .tokens = tokens[5..21] },
        };
        rec.uploads = 0;
        rec.executed = .{};
        try m.forwardChains(&f.kernels, s, &chains, 0, 21, true);
        try t.expect(rec.executed.kernels > 1000);
        try t.expectEqual(step + 1, rec.launches);
        try t.expectEqual(@as(usize, 1), rec.live);
    }
    _ = try expectArena(&m, &plan_);
    m.deinit();
    freed = true;
    try t.expectEqual(@as(i64, 0), track.live);
    try t.expectEqual(@as(usize, 0), rec.live);
}

/// A VMM backend over addresses only: chunks follow each other, and the live bytes are counted.
const Vmm = struct {
    next: u64 = 0x100_0000_0000,
    live: u64 = 0,
    fn chunk(ctx: *anyopaque, len: usize) ?u64 {
        const v: *Vmm = @ptrCast(@alignCast(ctx));
        const at = v.next;
        v.next += len;
        v.live += len;
        return at;
    }
    fn release(ctx: *anyopaque, _: u64, len: usize) void {
        const v: *Vmm = @ptrCast(@alignCast(ctx));
        v.live -= len;
    }
    fn backend(v: *Vmm) cuda.arena.Backend {
        return .{ .ctx = v, .granularity = 2 << 20, .chunk = chunk, .release = release, .name = "test-vmm" };
    }
};

test "Inkling scratch: the boot pack packs the arena 512-byte aligned and leaves slot 0 unpacked" {
    var env = try EnvGuard.init();
    defer env.restore();
    var a: std.heap.ArenaAllocator = .init(t.allocator);
    defer a.deinit();
    const w = try miniWeights(a.allocator());
    var d = driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var track: Track = .{};
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(track.hook());
    defer cuda.memory.setHook(before);
    var vmm: Vmm = .{};
    const vmm_range = [2]u64{ vmm.next, vmm.next + (64 << 30) };
    const bp = try cuda_pack.BootPack.initForTest(t.allocator, vmm.backend(), vmm_range, null, true);
    var bp_freed = false;
    defer if (!bp_freed) bp.deinit(t.allocator);
    rec.reset();
    rec.uploads = 0;
    bp.begin();
    var m = engine.Model.init(t.allocator, &d, s, &w, 65536) catch |e| {
        bp.end();
        return e;
    };
    var freed = false;
    defer if (!freed) m.deinit();
    bp.end();
    try t.expectEqual(@as(u64, 0), bp.pack.stats.freed);
    try t.expectEqual(@as(u64, m.buffers.items.len), bp.pack.stats.buffers);
    const plan_ = try scratch.plan(&w.c.text, m.pass_rows, engine.prompt_rows, engine.round_rows, 65536);
    const arena = try expectArena(&m, &plan_);
    try t.expectEqual(@as(u64, 0), arena.ptr % 512);
    try t.expect(arena.owner.?.ctx == @as(*anyopaque, @ptrCast(&bp.pack)));
    inline for (comptime std.enums.values(scratch.Buf)) |b| try t.expectEqual(@as(u64, 0), @field(m.s, @tagName(b)) % 16);
    try t.expect(m.caches.owner.?.ctx == @as(*anyopaque, @ptrCast(&track)));
    try t.expect(m.slots[0].sites.owner.?.ctx == @as(*anyopaque, @ptrCast(&track)));
    for ([_]u64{ m.caches.ptr, m.slots[0].sites.ptr }) |at| try t.expect(at < vmm_range[0] or at >= vmm_range[1]);
    m.deinit();
    freed = true;
    try t.expectEqual(@as(i64, 0), track.live);
    bp.deinit(t.allocator);
    bp_freed = true;
    try t.expectEqual(@as(u64, 0), vmm.live);
}

test "Inkling scratch: Model.init refuses an unrepresentable context or window before any allocation" {
    var env = try EnvGuard.init();
    defer env.restore();
    var a: std.heap.ArenaAllocator = .init(t.allocator);
    defer a.deinit();
    const w = try miniWeights(a.allocator());
    var wide = w;
    wide.c.text.window = std.math.maxInt(u32);
    var d = driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var track: Track = .{};
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(track.hook());
    defer cuda.memory.setHook(before);
    const used = cuda.memory.usage(false);
    try t.expectError(error.BadScratchShape, engine.Model.init(t.allocator, &d, s, &w, 1 << 32));
    try t.expectError(error.BadScratchShape, engine.Model.init(t.allocator, &d, s, &wide, 65536));
    try t.expectEqual(@as(usize, 0), track.made);
    try t.expectEqual(@as(i64, 0), track.live);
    try t.expectEqual(used.device, cuda.memory.usage(false).device);
}

const oracle = [_][]const scratch.Buf{
    &.{ .messages, .raw, .zeta, .normalized },
    &.{ .messages, .normalized, .q_raw, .k_raw, .v_raw, .rel_raw, .gate, .sink, .k_dynamic, .v_dynamic },
    &.{ .messages, .q_raw, .rel_raw, .gate, .sink, .k_raw, .v_raw, .k_dynamic, .v_dynamic, .k_conv, .v_conv },
    &.{ .messages, .q_raw, .k_conv, .v_conv, .rel_raw, .sink, .gate, .q_prepared, .rel_prepared, .rel_table, .part_o, .part_ml, .attn_heads },
    &.{ .messages, .attn_heads, .attn_out },
    &.{ .messages, .attn_out, .t },
    &.{ .messages, .t, .raw, .zeta, .normalized },
    &.{ .t, .normalized, .route_scores, .route_pick, .route_weights },
    &.{ .t, .normalized, .route_pick, .route_weights, .moe_scratch, .moe_out },
    &.{ .t, .moe_out },
    &.{ .hidden, .logits },
    &.{ .t, .logits },
};

fn liveMask(b: scratch.Buf, table: []const []const scratch.Buf) u32 {
    var mask: u32 = 0;
    for (table, 0..) |live, i| for (live) |x| {
        if (x == b) mask |= @as(u32, 1) << @intCast(i);
    };
    return mask;
}

fn independent(ranges: std.EnumArray(scratch.Buf, [2]u64)) ?[2]scratch.Buf {
    for (oracle) |live| for (live, 0..) |x, i| for (live[i + 1 ..]) |y| {
        if (!scratch.Arena.disjoint(ranges.get(x), ranges.get(y))) return .{ x, y };
    };
    return null;
}

fn independentSound(sizes: scratch.Sizes, a: *const scratch.Arena) !void {
    for (std.enums.values(scratch.Buf)) |b| {
        try t.expectEqual(@as(usize, 0), a.off.get(b) % 256);
        try t.expectEqual(@as(usize, 0), a.len.get(b) % 256);
        try t.expect(a.len.get(b) >= sizes.get(b) and a.off.get(b) + a.len.get(b) <= a.bytes);
    }
    const ranges = a.ranges(0);
    try t.expectEqual(@as(?[2]scratch.Buf, null), independent(ranges));
    for (std.enums.values(scratch.Buf)) |x| for (std.enums.values(scratch.Buf)) |y| {
        if (@backingInt(x) >= @backingInt(y)) continue;
        if (!scratch.Arena.disjoint(ranges.get(x), ranges.get(y))) {
            try t.expectEqual(@as(u32, 0), liveMask(x, &oracle) & liveMask(y, &oracle));
        }
    };
}

fn phaseCanaries(host: []u8, a: *const scratch.Arena, table: []const []const scratch.Buf) !void {
    for (table) |live| {
        @memset(host, 0);
        for (live) |b| {
            const range = a.ranges(0).get(b);
            const lo: usize = @intCast(range[0]);
            const hi: usize = @intCast(range[1]);
            @memset(host[lo..hi], @backingInt(b) + 1);
        }
        for (live) |b| {
            const range = a.ranges(0).get(b);
            const lo: usize = @intCast(range[0]);
            const hi: usize = @intCast(range[1]);
            for (host[lo..hi]) |byte| try t.expectEqual(@as(u8, @backingInt(b) + 1), byte);
        }
    }
}

test "loop_scratch: independent consumer liveness rejects reuse before last use across boundaries" {
    for (std.enums.values(scratch.Buf)) |b| {
        try t.expectEqual(liveMask(b, &scratch.phases), liveMask(b, &oracle));
    }
    for ([_][2]usize{ .{ 255, 256 }, .{ 256, 257 }, .{ 511, 512 }, .{ 512, 513 }, .{ 0, 1023 } }) |pair| {
        for (pair[0]..pair[1] + 1) |n| {
            var sizes: scratch.Sizes = .initFill(64);
            sizes.set(.logits, n);
            sizes.set(.t, n +% 1);
            const a = try scratch.planArena(sizes);
            try independentSound(sizes, &a);
        }
    }
    var arena_state: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena_state.deinit();
    var why: config.Why = .{};
    const mini = try config.parse(arena_state.allocator(), @import("config_test.zig").mini, &why);
    const tiny = try config.parse(arena_state.allocator(), @import("config_test.zig").tiny_mini, &why);
    for ([_]*const config.Text{ &mini.text, &tiny.text }) |c| for ([_]usize{ 2048, 2049, 4096 }) |rows| {
        for ([_]usize{ 65535, 65536, 65537, 262143, 262144, 262145 }) |context| {
            const sizes = try scratch.sizesFor(c, rows, 2048, 128, context);
            const a = try scratch.planArena(sizes);
            try independentSound(sizes, &a);
        }
    };
    const sizes: scratch.Sizes = .initFill(64);
    const a = try scratch.planArena(sizes);
    const host = try t.allocator.alloc(u8, a.bytes);
    defer t.allocator.free(host);
    try phaseCanaries(host, &a, &oracle);
    var mutated = a;
    mutated.off.set(.raw, a.off.get(.messages));
    try t.expect(independent(mutated.ranges(0)) != null);
    mutated = a;
    mutated.off.set(.logits, a.off.get(.t));
    try t.expectEqual(@as(?[2]scratch.Buf, .{ .t, .logits }), independent(mutated.ranges(0)));
}

test "loop_scratch: recorded Model.init arena contains every planned buffer across taps and decode" {
    var env = try EnvGuard.init();
    defer env.restore();
    rec.reset();
    var d = driver();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var f: fixture.Fixture = undefined;
    try f.init(&d);
    defer f.deinit();
    f.enableDSpark();
    var track: Track = .{};
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(track.hook());
    defer cuda.memory.setHook(before);
    rec.uploads = 0;
    var m = try engine.Model.init(t.allocator, &d, s, &f.weights, 65536);
    defer m.deinit();
    const plan_ = try scratch.plan(&f.weights.c.text, m.pass_rows, engine.prompt_rows, engine.round_rows, 65536);
    _ = try expectArena(&m, &plan_);
    try t.expectEqual(@as(usize, 0), plan_.off.get(.t));
    const base = m.s.t;
    const arena_interval = [2]u64{ base, base + plan_.bytes };
    var recorded_arena = false;
    for (track.intervals[0..track.count]) |iv| {
        if (iv[0] == arena_interval[0] and iv[1] == arena_interval[1]) recorded_arena = true;
        if (iv[0] < arena_interval[1] and arena_interval[0] < iv[1] and !(iv[0] == arena_interval[0] and iv[1] == arena_interval[1])) return error.ArenaOverlapsAllocation;
    }
    try t.expect(recorded_arena);
    try independentSound(try scratch.sizesFor(&f.weights.c.text, m.pass_rows, engine.prompt_rows, engine.round_rows, 65536), &plan_);
    try m.prepareTaps();
    try m.prepareDFlashTaps();
    const taps = m.s.taps;
    try t.expect(taps < base or taps >= base + plan_.bytes);
    try t.expect(m.taps < base or m.taps >= base + plan_.bytes);
    try t.expect(taps != 0 and m.taps != 0);
}
