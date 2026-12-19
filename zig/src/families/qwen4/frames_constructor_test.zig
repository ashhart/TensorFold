//! The real default Engine constructor records host allocation shapes and verifies cold cleanup.
const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const fixture = @import("engine_test.zig");
const E = @import("engine.zig").Engine(fixture.G);
const fitq_index_bytes = @sizeOf(@FieldType(@import("core").checkpoint.Checkpoint, "fitq"));
// Keep the constructor's default-path allocation record; Windows mapped-file descriptors vary.
const default_record: ?[]const u8 = if (@import("builtin").os.tag == .windows)
    null // State and Slot sizes and allocation counts remain frozen below.
else
    "9f5b37013026262a7423e0be9594da6d956c854b17479027686d6d9b2eec7904";
const Host = struct {
    sha: std.crypto.hash.sha2.Sha256 = .init(.{}),
    live: usize = 0,
    calls: usize = 0,
    fail_at: usize = 0,
    owner: ?[*]u8 = null,
    fn note(h: *Host, values: []const usize) void {
        for (values) |v| h.sha.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, v)));
    }
    fn alloc(ctx: *anyopaque, n: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.calls += 1;
        // The first allocation owns the checkpoint's FITQ index; compare the rest with the frozen constructor.
        const owner = h.calls == 1;
        if (owner) std.debug.assert(n == @sizeOf(E));
        h.note(&.{ 1, if (owner) n - fitq_index_bytes else n, alignment.toByteUnits() });
        if (h.calls == h.fail_at) return null;
        const out = t.allocator.rawAlloc(n, alignment, ra) orelse return null;
        if (owner) h.owner = out;
        h.live += n;
        return out;
    }
    fn free(ctx: *anyopaque, bytes: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.note(&.{ 2, if (h.owner == bytes.ptr) bytes.len - fitq_index_bytes else bytes.len, alignment.toByteUnits() });
        h.live -= bytes.len;
        t.allocator.rawFree(bytes, alignment, ra);
    }
    fn allocator(h: *Host) std.mem.Allocator {
        return .{ .ptr = h, .vtable = &.{ .alloc = alloc, .free = free, .resize = std.mem.Allocator.noResize, .remap = std.mem.Allocator.noRemap } };
    }
};
test "Qwen4 frames: default State and Slot contain no replay metadata" {
    // Paged State adds its pool handle; the constructor record below freezes size and allocation behavior.
    comptime {
        if (@typeInfo(E.State).@"struct".field_names.len != 18 or @alignOf(E.State) != 8)
            @compileError("Qwen4 frames: main State shape changed");
        if (@typeInfo(E.Slot).@"struct".field_names.len != 7 or @alignOf(E.Slot) != 8)
            @compileError("Qwen4 frames: main Slot shape changed");
        if (@sizeOf(E.State) != 66296 or @sizeOf(E.Slot) != 66384)
            @compileError("Qwen4 frames: paged-owner state/slot size changed");
    }
    try t.expect(!@hasField(E.State, "replay"));
    try t.expect(!@hasField(E.State, "generation"));
    try t.expect(!@hasField(E.Slot, "replay"));
    try t.expect(!@hasField(E.Slot, "generation"));
}
test "Qwen4 frames: default constructor allocation shape is frozen and failure cleanup holds" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const mem = arena.allocator();
    const text = @embedFile("fixtures/native-dense.json");
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(mem, text, &problem);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").write(tmp, mem, &c, false);
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const o: @import("native_admission.zig").Options = .{ .capacity = 32, .window = 4, .streams = 2, .budget = std.math.maxInt(u64) };
    var h: Host = .{};
    var b: fixture.B = .{};
    h.note(&.{ @sizeOf(E.State), @sizeOf(E.Slot), @alignOf(E.State), @alignOf(E.Slot) });
    const e = try E.open(h.allocator(), t.io, path, &b, o, &problem, fixture.Loader{});
    try t.expectEqual(@as(usize, 2), e.slots.len);
    const calls = h.calls;
    const device_calls = b.allocs;
    try e.close();
    try t.expectEqual(@as(usize, 0), h.live);
    try t.expectEqual(@as(usize, 0), b.held);
    const hex = std.fmt.bytesToHex(h.sha.finalResult(), .lower);
    std.debug.print("default constructor State={d} Slot={d} host_calls={d} device_calls={d} record={s}\n", .{ @sizeOf(E.State), @sizeOf(E.Slot), calls, device_calls, hex });
    try t.expectEqual(@as(usize, 75), calls);
    try t.expectEqual(@as(usize, 56), device_calls);
    if (default_record) |record| try t.expectEqualStrings(record, &hex);
    for (1..calls + 1) |fail_at| {
        var failing: Host = .{ .fail_at = fail_at };
        var backend: fixture.B = .{};
        if (E.open(failing.allocator(), t.io, path, &backend, o, &problem, fixture.Loader{})) |opened| {
            try opened.close();
        } else |err| try t.expectEqual(error.OutOfMemory, err);
        try t.expectEqual(@as(usize, 0), failing.live);
        try t.expectEqual(@as(usize, 0), backend.held);
    }
    for (1..device_calls + 1) |fail_at| {
        var failing: Host = .{};
        var backend: fixture.B = .{ .fail_alloc = fail_at };
        try t.expectError(error.PlantedAllocation, E.open(failing.allocator(), t.io, path, &backend, o, &problem, fixture.Loader{}));
        try t.expectEqual(@as(usize, 0), failing.live);
        try t.expectEqual(@as(usize, 0), backend.held);
    }
}
