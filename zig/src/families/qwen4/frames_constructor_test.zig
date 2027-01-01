//! The real default Engine constructor records host allocation shapes and verifies cold cleanup.
const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const fixture = @import("engine_test.zig");
const E = @import("engine.zig").Engine(fixture.G);
const fitq_index_bytes = @sizeOf(@FieldType(@import("core").checkpoint.Checkpoint, "fitq"));
const entropy_ptr_bytes = @sizeOf(@FieldType(@import("core").checkpoint.Checkpoint, "entropy"));
const safetensors_file_bytes = @sizeOf(@import("core").safetensors.File);
const admission = @import("native_admission.zig");
const paged_option_fields_bytes = @sizeOf(struct {
    page_tokens: @FieldType(admission.Options, "page_tokens"),
    prefix_cache_bytes: @FieldType(admission.Options, "prefix_cache_bytes"),
    prefix_snaps: @FieldType(admission.Options, "prefix_snaps"),
    prefix_cache_auto: @FieldType(admission.Options, "prefix_cache_auto"),
});
const paged_plan_fields_bytes = @sizeOf(struct {
    paged: @FieldType(admission.Plan, "paged"),
    page_tokens: @FieldType(admission.Plan, "page_tokens"),
    page_count: @FieldType(admission.Plan, "page_count"),
    aggregate_pages: @FieldType(admission.Plan, "aggregate_pages"),
    page_bytes: @FieldType(admission.Plan, "page_bytes"),
    page_budget: @FieldType(admission.Plan, "page_budget"),
    page_fixed_bytes: @FieldType(admission.Plan, "page_fixed_bytes"),
    state_run_pages: @FieldType(admission.Plan, "state_run_pages"),
    state_useful_bytes_per_lane: @FieldType(admission.Plan, "state_useful_bytes_per_lane"),
    prefix_pages: @FieldType(admission.Plan, "prefix_pages"),
    prefix_snaps: @FieldType(admission.Plan, "prefix_snaps"),
    prefix_snapshot_bytes: @FieldType(admission.Plan, "prefix_snapshot_bytes"),
    host_metadata_lower_bound_bytes: @FieldType(admission.Plan, "host_metadata_lower_bound_bytes"),
});
// File.filtered adds one aligned word to safetensors.File across Linux, macOS, and Windows.
const file_filtered_bytes = @alignOf(@import("core").safetensors.File);
// Engine holds Options twice (o and mapped_selection.?.options); unmapped fits in existing padding.
const stream_opt_bytes = 2 * @sizeOf(@FieldType(@import("native_admission.zig").Options, "expert_cache_bytes"));
const utq_embed_bytes = @sizeOf(@FieldType(@import("reader.zig").Reader, "utq_embedding"));
// Paging adds the Engine's shared pool pointer; normalize it out against main's resident owner.
const page_owner_bytes = @sizeOf(@FieldType(E, "pages"));
// The owner stores Options and Plan directly and inside mapped selection; strip both paged extensions.
const paged_selection_bytes = 2 * (paged_option_fields_bytes + paged_plan_fields_bytes);
const owner_extra_bytes =
    fitq_index_bytes + entropy_ptr_bytes + stream_opt_bytes + utq_embed_bytes + page_owner_bytes + paged_selection_bytes;
// Paged State and Slot each grow by 24 bytes; their exact candidate sizes are asserted above.
const paged_state_slot_overhead: usize = 24;
const constructor_streams: usize = 2;
// Single-pass Plan.read drops 5 redundant index/validate allocs (75->70); Windows safetensors.File is +16B.
const main_record = if (@import("builtin").os.tag == .windows)
    "01cfc91b92d2c5ce6e30e4518cf2b0981b52808cbda508f20549b774199d9ec1"
else
    "d25e42b08c2d3ce0275fa25e79f149baa5d55b385e17d793dc758d2ce51f15f5";
const Host = struct {
    sha: std.crypto.hash.sha2.Sha256 = .init(.{}),
    live: usize = 0,
    calls: usize = 0,
    fail_at: usize = 0,
    owner: ?[*]u8 = null,
    slots: ?[*]u8 = null,
    shard_slot: ?[*]u8 = null,
    fn note(h: *Host, values: []const usize) void {
        for (values) |v| h.sha.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, v)));
    }
    fn alloc(ctx: *anyopaque, n: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.calls += 1;
        // First allocation owns FITQ, stream options, and the page pointer; compare resident bytes.
        const owner = h.calls == 1;
        if (owner) std.debug.assert(n == @sizeOf(E));
        const slots = !owner and h.slots == null and n == constructor_streams * @sizeOf(E.Slot);
        const shard_slot = !owner and h.shard_slot == null and n == safetensors_file_bytes;
        const recorded = if (owner) n - owner_extra_bytes else if (slots) n - paged_state_slot_overhead * constructor_streams else if (shard_slot) n - file_filtered_bytes else n;
        h.note(&.{ 1, recorded, alignment.toByteUnits() });
        if (h.calls == h.fail_at) return null;
        const out = t.allocator.rawAlloc(n, alignment, ra) orelse return null;
        if (owner) h.owner = out;
        if (slots) h.slots = out;
        if (shard_slot) h.shard_slot = out;
        h.live += n;
        return out;
    }
    fn free(ctx: *anyopaque, bytes: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const slots = h.slots == bytes.ptr;
        const recorded = if (h.owner == bytes.ptr)
            bytes.len - owner_extra_bytes
        else if (slots)
            bytes.len - paged_state_slot_overhead * constructor_streams
        else if (h.shard_slot == bytes.ptr)
            bytes.len - file_filtered_bytes
        else
            bytes.len;
        h.note(&.{ 2, recorded, alignment.toByteUnits() });
        if (slots) h.slots = null;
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
    const o: @import("native_admission.zig").Options = .{ .capacity = 32, .window = 4, .streams = constructor_streams, .budget = std.math.maxInt(u64) };
    var h: Host = .{};
    var b: fixture.B = .{};
    h.note(&.{ @sizeOf(E.State) - paged_state_slot_overhead, @sizeOf(E.Slot) - paged_state_slot_overhead, @alignOf(E.State), @alignOf(E.Slot) });
    const e = try E.open(h.allocator(), t.io, path, &b, o, &problem, fixture.Loader{});
    try t.expectEqual(@as(usize, 2), e.slots.len);
    const calls = h.calls;
    const device_calls = b.allocs;
    try e.close();
    try t.expectEqual(@as(usize, 0), h.live);
    try t.expectEqual(@as(usize, 0), b.held);
    const hex = std.fmt.bytesToHex(h.sha.finalResult(), .lower);
    std.debug.print("default constructor State={d} Slot={d} host_calls={d} device_calls={d} record={s}\n", .{ @sizeOf(E.State), @sizeOf(E.Slot), calls, device_calls, hex });
    try t.expectEqual(@as(usize, 70), calls);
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
