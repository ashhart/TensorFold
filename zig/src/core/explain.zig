//! Opt-in, deduplicated kernel/path explanations; dispatch decisions stay in their existing selectors.
const std = @import("std");
const builtin = @import("builtin");
const environment = @import("sys").environment;

pub const name = "TF_EXPLAIN";

pub const Group = enum {
    qwen_cuda_attention,
    qwen_cuda_projection,
    qwen_cuda_experts,
    qwen_cuda_recurrence,
    qwen_cuda_launch,
    qwen_metal_attention,
    qwen_metal_projection,
    qwen_metal_recurrence,
    qwen_metal_head,
    qwen_metal_lanes,
    inkling_metal_attention,
    inkling_metal_projection,
    inkling_metal_experts,
    inkling_metal_gates,
    inkling_metal_roles,
};

/// A decision's shape class, not a device pointer or a request identity.
pub const Shape = struct {
    rows: u32 = 0,
    context: u32 = 0,
    segments: u32 = 0,
    format: u16 = 0,
    flags: u32 = 0,
    n: u32 = 0,
    k: u32 = 0,
};

pub const Key = struct { group: Group, shape: Shape = .{} };

/// Row buckets cover every existing selector threshold without making each token a new shape class.
pub fn rowClass(rows: usize) u32 {
    if (rows <= 1) return 1;
    if (rows <= 4) return 4;
    if (rows <= 8) return 8;
    if (rows <= 16) return 16;
    if (rows <= 32) return 32;
    if (rows <= 64) return 64;
    if (rows <= 128) return 128;
    if (rows <= 256) return 256;
    if (rows <= 1024) return 1024;
    return 1025;
}

/// Context buckets preserve the FP8 MT2 thresholds and long-prompt classes.
pub fn contextClass(tokens: usize) u32 {
    if (tokens < 8192) return 0;
    if (tokens <= 131071) return 8192;
    if (tokens <= 1048576) return 131072;
    return 1048577;
}

pub fn parse(raw: ?[]const u8) !bool {
    return environment.value(bool, name, raw, false);
}

var test_enabled: ?bool = null;

pub fn setEnabledForTest(value: bool) void {
    if (!builtin.is_test) @compileError("setEnabledForTest is test-only");
    test_enabled = value;
}

pub fn enabled() bool {
    if (builtin.is_test) if (test_enabled) |value| return value;
    const S = struct {
        var value: ?bool = null;
    };
    if (S.value) |v| return v;
    const v = environment.read(bool, name, false) catch false;
    S.value = v;
    return v;
}

var seen: std.AutoHashMapUnmanaged(Key, void) = .empty;
var seen_lock: std.atomic.Mutex = .unlocked;
var allocation_failed = false;

fn first(key: Key) bool {
    while (!seen_lock.tryLock()) std.atomic.spinLoopHint();
    defer seen_lock.unlock();
    const entry = seen.getOrPut(std.heap.page_allocator, key) catch {
        if (!allocation_failed) std.log.warn("TF_EXPLAIN: key allocation failed; later logs may be incomplete", .{});
        allocation_failed = true;
        return false;
    };
    return !entry.found_existing;
}

/// `writer` captures tests; null uses the process logger. Off returns before map or formatting work.
pub fn emit(on: bool, key: Key, chosen: []const u8, alternatives: []const u8, writer: ?*std.Io.Writer) bool {
    if (!on or !first(key)) return false;
    var buf: [2048]u8 = undefined;
    const s = key.shape;
    const text = std.fmt.bufPrint(&buf, "TF_EXPLAIN {t}: shape rows={d} context={d} segments={d} format={d}" ++
        " flags=0x{x} n={d} k={d}; chosen={s}; {s}\n", .{
        key.group, s.rows, s.context, s.segments, s.format, s.flags, s.n, s.k, chosen, alternatives,
    }) catch {
        std.log.warn("TF_EXPLAIN {t}: explanation exceeds the fixed line buffer", .{key.group});
        return false;
    };
    if (writer) |w| {
        w.writeAll(text) catch return false;
    } else {
        std.log.info("{s}", .{std.mem.trimEnd(u8, text, "\n")});
    }
    return true;
}

pub fn report(key: Key, chosen: []const u8, alternatives: []const u8) void {
    _ = emit(enabled(), key, chosen, alternatives, null);
}

pub fn resetForTest() void {
    std.debug.assert(builtin.is_test);
    test_enabled = null;
    while (!seen_lock.tryLock()) std.atomic.spinLoopHint();
    defer seen_lock.unlock();
    seen.clearRetainingCapacity();
    allocation_failed = false;
}

test "TF_EXPLAIN: strict off default, complete captured decision, and one line per group and shape" {
    try std.testing.expect(!try parse(null));
    try std.testing.expect(!try parse(""));
    try std.testing.expect(try parse("1"));
    try std.testing.expectError(error.InvalidEnvironment, parse("on"));
    resetForTest();
    defer resetForTest();
    const key: Key = .{ .group = .inkling_metal_experts, .shape = .{ .rows = 8, .format = 2, .flags = 1 } };
    var off_buf: [64]u8 = undefined;
    var off = std.Io.Writer.fixed(&off_buf);
    try std.testing.expect(!emit(false, key, "grouped", "mma: rows below 8", &off));
    try std.testing.expectEqual(@as(usize, 0), off.buffered().len);
    var buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try std.testing.expect(emit(
        true,
        key,
        "tf_ink2_expert_grouped",
        "no faster registered TFQ3/TFQ5 path for this stored format; mma: format differs",
        &w,
    ));
    try std.testing.expect(!emit(true, key, "duplicate must not appear", "duplicate", &w));
    var other = key;
    other.shape.rows = 16;
    try std.testing.expect(emit(true, other, "tf_ink2_expert_mma", "grouped: rows at least 8 and MMA loaded", &w));
    const text = w.buffered();
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, text, "TF_EXPLAIN"));
    try std.testing.expect(std.mem.indexOf(u8, text, "chosen=tf_ink2_expert_grouped") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "mma: format differs") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "chosen=tf_ink2_expert_mma") != null);
    try std.testing.expectEqual(@as(u32, 32), rowClass(17));
    try std.testing.expectEqual(@as(u32, 8192), contextClass(8192));
    try std.testing.expectEqual(@as(u32, 131072), contextClass(131072));
}
