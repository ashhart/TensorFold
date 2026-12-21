//! The real default Engine constructor records host allocation shapes and verifies cold cleanup.
const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const fixture = @import("engine_test.zig");
const E = @import("engine.zig").Engine(fixture.G);
const fitq_index_bytes = @sizeOf(@FieldType(@import("core").checkpoint.Checkpoint, "fitq"));
const safetensors_file_bytes = @sizeOf(@import("core").safetensors.File);
// File.filtered adds one aligned word to safetensors.File across Linux, macOS, and Windows.
const file_filtered_bytes = @alignOf(@import("core").safetensors.File);
// Engine holds Options twice (o and mapped_selection.?.options); unmapped fits in existing padding.
const stream_opt_bytes = 2 * @sizeOf(@FieldType(@import("native_admission.zig").Options, "expert_cache_bytes"));
const ple_dir_bytes = @sizeOf(@FieldType(@import("native_admission.zig").Options, "ple_dir"));
const sioq_owner_bytes = @sizeOf(@FieldType(@import("reader.zig").Reader, "sioq")) +
    @sizeOf(@FieldType(@import("device_weights.zig").Placed(fixture.B), "sioq_hi")) +
    2 * ple_dir_bytes;
const owner_extra_bytes = fitq_index_bytes + stream_opt_bytes + sioq_owner_bytes;
// Main e2a3e09dda: Windows mapped-file descriptors differ; State and Slot have the same 64-bit shape on all three OSes.
const main_record = if (@import("builtin").os.tag == .windows)
    "7ff49b1d1ae8a079f1a73ee80f636eb9d7e4f8de29ae71ec1e0f0399d73a9408"
else
    "54283c62243e3e2b592f7a3bdb1d274d2c861d2b489bc905d6346785ce401992";
const Host = struct {
    sha: std.crypto.hash.sha2.Sha256 = .init(.{}),
    live: usize = 0,
    calls: usize = 0,
    fail_at: usize = 0,
    owner: ?[*]u8 = null,
    shard_slot: ?[*]u8 = null,
    fn note(h: *Host, values: []const usize) void {
        for (values) |v| h.sha.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, v)));
    }
    fn alloc(ctx: *anyopaque, n: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.calls += 1;
        // First allocation owns FITQ+cache budget+SiOQ fields; shard-slot owns File.filtered; compare rest.
        const owner = h.calls == 1;
        if (owner) std.debug.assert(n == @sizeOf(E));
        const shard_slot = !owner and h.shard_slot == null and n == safetensors_file_bytes;
        const recorded = if (owner) n - owner_extra_bytes else if (shard_slot) n - file_filtered_bytes else n;
        h.note(&.{ 1, recorded, alignment.toByteUnits() });
        if (h.calls == h.fail_at) return null;
        const out = t.allocator.rawAlloc(n, alignment, ra) orelse return null;
        if (owner) h.owner = out;
        if (shard_slot) h.shard_slot = out;
        h.live += n;
        return out;
    }
    fn free(ctx: *anyopaque, bytes: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const recorded = if (h.owner == bytes.ptr)
            bytes.len - owner_extra_bytes
        else if (h.shard_slot == bytes.ptr)
            bytes.len - file_filtered_bytes
        else
            bytes.len;
        h.note(&.{ 2, recorded, alignment.toByteUnits() });
        h.live -= bytes.len;
        t.allocator.rawFree(bytes, alignment, ra);
    }
    fn allocator(h: *Host) std.mem.Allocator {
        return .{ .ptr = h, .vtable = &.{ .alloc = alloc, .free = free, .resize = std.mem.Allocator.noResize, .remap = std.mem.Allocator.noRemap } };
    }
};
test "Qwen4 frames: default State and Slot contain no replay metadata" {
    // Frozen main shape checks also reject a new field that fits in existing padding, including in cross-compiles.
    comptime {
        if (@typeInfo(E.State).@"struct".field_names.len != 16 or @sizeOf(E.State) != 66272 or @alignOf(E.State) != 8)
            @compileError("Qwen4 frames: main State shape changed");
        if (@typeInfo(E.Slot).@"struct".field_names.len != 7 or @sizeOf(E.Slot) != 66360 or @alignOf(E.Slot) != 8)
            @compileError("Qwen4 frames: main Slot shape changed");
    }
    try t.expect(!@hasField(E.State, "replay"));
    try t.expect(!@hasField(E.State, "generation"));
    try t.expect(!@hasField(E.Slot, "replay"));
    try t.expect(!@hasField(E.Slot, "generation"));
}
test "Qwen4 frames: default constructor matches main host allocations and failure cleanup" {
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
    try t.expectEqualStrings(main_record, &hex);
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
