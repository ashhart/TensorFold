//! Native snapshot packing round-trips actual frame-owner bytes across capacities and fails closed before writes.
const std = @import("std");
const cfg = @import("config.zig");
const support = @import("state_test.zig");
const State = @import("state.zig").State(support.Backend);
const Snap = @import("snapshot.zig").Snapshot(support.Backend);
const Page = @import("kv_pages.zig").Page;
const PagedPages = @import("paged_pages.zig").Pages(support.Backend);
const StateLayout = @import("state_layout.zig").Layout;
const a = std.testing.allocator;

fn pagePool(b: *support.Backend, c: *const cfg.Config, capacity: usize) !*PagedPages {
    const page = try Page.layout(c, 16);
    const state_layout = try StateLayout.of(c, capacity);
    const run_bytes = try std.math.mul(usize, state_layout.state_bytes, 6);
    const pool_layout = page.poolLayout(0, 0, run_bytes);
    const page_count = pool_layout.runPages() + pool_layout.pages(capacity) + 1;
    return PagedPages.init(a, b, page, pool_layout, state_layout, 6, 1, capacity, page_count, std.math.maxInt(u64));
}

fn prefix(s: *State) ![]u8 {
    const v = try s.current(.{ .bytes = s.layout.state_bytes });
    return v.buffer[v.offset..][0..v.len];
}
test "Qwen4 prompt state: exact frame and KV prefix, complete pooled blocks, different destination capacity" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var b: support.Backend = .{};
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer s.close() catch unreachable;
    var dest = try State.open(a, &b, &c, 64, 4, std.math.maxInt(u64));
    defer dest.close() catch unreachable;
    try s.reset();
    try s.begin(3);
    try support.complete(&s, &.{ 1, 2, 3 });
    try s.keep(3);
    const l = s.layout.layers[1];
    const d = dest.layout.layers[1];
    for ([_]@import("state_layout.zig").Range{ l.key, l.value, l.index, l.pooled }, 0..) |range, i| @memset(s.buffer[range.offset..][0..range.bytes], @intCast(41 + i));
    try dest.reset();
    try dest.begin(1);
    try support.complete(&dest, &.{9});
    try dest.keep(1);
    // Resident restore retains its historical overwrite behavior for an already populated destination.
    const charge = try Snap.charge(&s);
    var snap = try Snap.open(a, &s, @splat(1), charge);
    defer snap.close() catch unreachable;
    try snap.capture(&s, @splat(1));
    try snap.restore(&dest, @splat(1));
    try std.testing.expectEqualSlices(u8, try prefix(&s), try prefix(&dest));
    try std.testing.expectEqualSlices(u32, s.history(), dest.history());
    const lengths = [_]usize{ 3 * c.kv_heads * c.head_dim * 2, 3 * c.kv_heads * c.head_dim * 2, 3 * c.index_dim * 2, 3 / c.index_ratio * c.index_dim * 2 };
    for ([_]@import("state_layout.zig").Range{ d.key, d.value, d.index, d.pooled }, lengths, 0..) |range, n, i| {
        for (dest.buffer[range.offset..][0..n]) |byte| try std.testing.expectEqual(@as(u8, @intCast(41 + i)), byte);
        try std.testing.expectEqual(@as(u8, 0xcc), dest.buffer[range.offset + n]);
    }
    try std.testing.expectEqual(charge, snap.charged);
    try dest.begin(1);
    try support.complete(&dest, &.{4});
    try dest.keep(1);
    try std.testing.expectEqual(@as(usize, 4), dest.pos);
}
test "Qwen4 prompt state: budget, identity and unpublished snapshots refuse without allocation or mutation" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var b: support.Backend = .{};
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer s.close() catch unreachable;
    try s.reset();
    const allocations = b.allocs;
    try std.testing.expectError(error.Qwen4SnapshotBudget, Snap.open(a, &s, @splat(1), 0));
    try std.testing.expectEqual(allocations, b.allocs);
    var snap = try Snap.open(a, &s, @splat(1), std.math.maxInt(u64));
    try std.testing.expectError(error.Qwen4SnapshotPhase, snap.restore(&s, @splat(1)));
    try snap.capture(&s, @splat(1));
    const copies = b.copies;
    try std.testing.expectError(error.Qwen4SnapshotIdentity, snap.restore(&s, @splat(2)));
    try std.testing.expectEqual(copies, b.copies);
    b.fail_copy = true;
    try std.testing.expectError(error.PlantedCopy, snap.capture(&s, @splat(1)));
    b.fail_copy = false;
    try std.testing.expectError(error.Qwen4SnapshotPhase, snap.restore(&s, @splat(1)));
    try snap.capture(&s, @splat(1));
    b.fail_drain = true;
    try std.testing.expectError(error.PlantedDrain, snap.close());
    try std.testing.expectEqual(@as(usize, 2), b.live);
    b.fail_drain = false;
    try snap.close();
    try std.testing.expectEqual(@as(usize, 1), b.live);
}
test "Qwen4 prompt state: a full prompt includes its own last logits, with no target replay or stale result" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var b: support.Backend = .{};
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer s.close() catch unreachable;
    try s.reset();
    try s.begin(2);
    try support.complete(&s, &.{ 3, 5 });
    try s.keep(2);
    const Tensor = @import("arena.zig").Arena(support.Backend).Tensor;
    const buffer = try b.allocate(c.vocab * 2);
    defer b.release(buffer);
    const last: Tensor = .{ .buffer = buffer, .offset = 0, .rows = 1, .width = c.vocab, .kind = .bf16 };
    @memset(buffer, 0x3f);
    var snap = try Snap.open(a, &s, @splat(4), try Snap.charge(&s));
    defer snap.close() catch unreachable;
    try snap.capture(&s, @splat(4));
    var short_logits = last;
    short_logits.buffer = buffer[0 .. buffer.len - 1];
    const before_bad_capture = b.copies;
    try std.testing.expectError(error.Qwen4SnapshotLogits, snap.captureWithLogits(&s, @splat(4), short_logits));
    try std.testing.expectEqual(before_bad_capture, b.copies);
    const before = b.copies;
    try std.testing.expectError(error.Qwen4SnapshotLogits, snap.restoreWithLogits(&s, @splat(4), last));
    try std.testing.expectEqual(before, b.copies);
    try snap.captureWithLogits(&s, @splat(4), last);
    @memset(buffer, 0);
    try s.reset();
    const before_bad_restore = b.copies;
    try std.testing.expectError(error.Qwen4SnapshotLogits, snap.restoreWithLogits(&s, @splat(4), short_logits));
    try std.testing.expectEqual(before_bad_restore, b.copies);
    try std.testing.expectEqual(@as(usize, 0), s.pos);
    try snap.restoreWithLogits(&s, @splat(4), last);
    try std.testing.expectEqual(@as(usize, 2), s.pos);
    try std.testing.expectEqualSlices(u32, &.{ 3, 5 }, s.history());
    for (buffer) |byte| try std.testing.expectEqual(@as(u8, 0x3f), byte);
}

test "Qwen4 snapshot malformed extents and destination state refuse before copies" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var b: support.Backend = .{};
    var source = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer source.close() catch unreachable;
    var destination = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer destination.close() catch unreachable;
    try source.reset();
    try source.begin(2);
    try support.complete(&source, &.{ 7, 11 });
    try source.keep(2);
    var snap = try Snap.open(a, &source, @splat(9), try Snap.charge(&source));
    defer snap.close() catch unreachable;
    try snap.capture(&source, @splat(9));
    const original_bytes = snap.bytes;
    const original_payload = snap.payload_bytes;
    const original_tokens = snap.tokens;
    const original_buffer = snap.buffer;
    const before = b.copies;

    snap.bytes -= 1;
    try std.testing.expectError(error.Qwen4SnapshotLayout, snap.restore(&destination, @splat(9)));
    try std.testing.expectEqual(before, b.copies);
    try std.testing.expectEqual(@as(usize, 0), destination.pos);
    snap.bytes = original_bytes;

    snap.payload_bytes -= 1;
    try std.testing.expectError(error.Qwen4SnapshotLayout, snap.restore(&destination, @splat(9)));
    try std.testing.expectEqual(before, b.copies);
    snap.payload_bytes = original_payload;

    snap.tokens = original_tokens[0 .. original_tokens.len - 1];
    try std.testing.expectError(error.Qwen4SnapshotTokens, snap.restore(&destination, @splat(9)));
    try std.testing.expectEqual(before, b.copies);
    snap.tokens = original_tokens;

    snap.buffer = original_buffer[0 .. original_buffer.len - 1];
    try std.testing.expectError(error.Qwen4SnapshotExtent, snap.restore(&destination, @splat(9)));
    try std.testing.expectEqual(before, b.copies);
    snap.buffer = original_buffer;
}

test "Qwen4 snapshot refuses a nonempty paged destination" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    var b: support.Backend = .{};
    const pages = try pagePool(&b, &c, 32);
    defer pages.deinit();
    var source = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer source.close() catch unreachable;
    var destination = try State.openPagedWithLayout(a, &b, &c, pages.state_layout, 4, std.math.maxInt(u64), pages, 0);
    defer destination.close() catch unreachable;
    try source.reset();
    try source.begin(2);
    try support.complete(&source, &.{ 3, 5 });
    try source.keep(2);
    var snap = try Snap.open(a, &source, @splat(8), try Snap.charge(&source));
    defer snap.close() catch unreachable;
    try snap.capture(&source, @splat(8));

    try destination.reset();
    try pages.admit(0, pages.pool_layout.pages(1), 0);
    try destination.begin(1);
    try support.complete(&destination, &.{9});
    try destination.keep(1);
    const frame = try destination.current(.{ .bytes = destination.layout.state_bytes });
    const frame_before = try a.dupe(u8, frame.buffer[frame.offset..][0..frame.len]);
    defer a.free(frame_before);
    const table_view = pages.tableView(0);
    const table_before = try a.dupe(u8, pages.tables[table_view.offset..][0..table_view.bytes]);
    defer a.free(table_before);
    const lease_before = try a.dupe(u32, pages.leases[0].ids.items);
    defer a.free(lease_before);
    const pos_before = destination.pos;
    const base_pos_before = destination.base_pos;
    const rows_before = destination.rows;
    const base_valid_before = destination.base_flags.valid;
    const phase_before = destination.phase;
    const census_before = pages.pool.census();
    const before = b.copies;
    try std.testing.expectError(error.Qwen4SnapshotDestination, snap.restore(&destination, @splat(8)));
    try std.testing.expectEqual(before, b.copies);
    try std.testing.expectEqual(pos_before, destination.pos);
    try std.testing.expectEqual(base_pos_before, destination.base_pos);
    try std.testing.expectEqual(rows_before, destination.rows);
    try std.testing.expectEqual(base_valid_before, destination.base_flags.valid);
    try std.testing.expectEqual(phase_before, destination.phase);
    try std.testing.expectEqualSlices(u32, &.{9}, destination.history());
    try std.testing.expectEqualSlices(u8, frame_before, frame.buffer[frame.offset..][0..frame.len]);
    try std.testing.expectEqualSlices(u8, table_before, pages.tables[table_view.offset..][0..table_view.bytes]);
    try std.testing.expectEqualSlices(u32, lease_before, pages.leases[0].ids.items);
    const census_after = pages.pool.census();
    try std.testing.expectEqual(census_before.total, census_after.total);
    try std.testing.expectEqual(census_before.free, census_after.free);
    try std.testing.expectEqual(census_before.promised, census_after.promised);
    try std.testing.expectEqual(census_before.kept, census_after.kept);
    try std.testing.expectEqual(census_before.leased, census_after.leased);
    try std.testing.expectEqual(census_before.pending, census_after.pending);
}

test "Qwen4 snapshot-with-logits clean capacity refusal leaves the paged destination recoverable" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    var b: support.Backend = .{};
    const pages = try pagePool(&b, &c, 32);
    defer pages.deinit();
    var source = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer source.close() catch unreachable;
    var destination = try State.openPagedWithLayout(a, &b, &c, pages.state_layout, 4, std.math.maxInt(u64), pages, 0);
    defer destination.close() catch unreachable;
    try destination.reset();
    try source.reset();
    try source.begin(2);
    try support.complete(&source, &.{ 3, 5 });
    try source.keep(2);
    const Tensor = @import("arena.zig").Arena(support.Backend).Tensor;
    const logits_buffer = try b.allocate(c.vocab * 2);
    defer b.release(logits_buffer);
    const logits: Tensor = .{ .buffer = logits_buffer, .offset = 0, .rows = 1, .width = c.vocab, .kind = .bf16 };
    var snap = try Snap.open(a, &source, @splat(7), try Snap.charge(&source));
    defer snap.close() catch unreachable;
    try snap.captureWithLogits(&source, @splat(7), logits);

    var blocker: @import("core").kv_pool.Lease = .{};
    try pages.pool.promise(&blocker, pages.pool.available());
    defer pages.pool.finish(&blocker);
    const table_view = pages.tableView(0);
    const table_before = try a.dupe(u8, pages.tables[table_view.offset..][0..table_view.bytes]);
    defer a.free(table_before);
    const lease_before = try a.dupe(u32, pages.leases[0].ids.items);
    defer a.free(lease_before);
    const current = try destination.current(.{ .bytes = destination.layout.state_bytes });
    const frame_before = try a.dupe(u8, current.buffer[current.offset..][0..current.len]);
    defer a.free(frame_before);
    const census_before = pages.pool.census();
    const copies_before = b.copies;
    try std.testing.expectError(error.LaneMemory, snap.restoreWithLogits(&destination, @splat(7), logits));
    const refusal_census = pages.pool.census();
    const refusal_table = pages.tables[table_view.offset..][0..table_view.bytes];
    const refusal_frame = current.buffer[current.offset..][0..current.len];
    const unchanged = b.copies == copies_before and destination.pos == 0 and destination.base_pos == 0 and destination.rows == 0 and
        !destination.base_flags.valid and destination.phase == .ready and std.mem.eql(u8, table_before, refusal_table) and
        std.mem.eql(u32, lease_before, pages.leases[0].ids.items) and std.mem.eql(u8, frame_before, refusal_frame) and
        census_before.total == refusal_census.total and census_before.free == refusal_census.free and
        census_before.promised == refusal_census.promised and census_before.kept == refusal_census.kept and
        census_before.leased == refusal_census.leased and census_before.pending == refusal_census.pending;
    if (!unchanged) std.debug.print("R15-06 refusal state: copies={d}/{d} pos={d} base={d} rows={d} valid={} phase={t} table_same={} lease_same={} frame_same={} free={d}/{d} promised={d}/{d} kept={d}/{d} leased={d}/{d} pending={d}/{d}\n", .{
        copies_before,
        b.copies,
        destination.pos,
        destination.base_pos,
        destination.rows,
        destination.base_flags.valid,
        destination.phase,
        std.mem.eql(u8, table_before, refusal_table),
        std.mem.eql(u32, lease_before, pages.leases[0].ids.items),
        std.mem.eql(u8, frame_before, refusal_frame),
        census_before.free,
        refusal_census.free,
        census_before.promised,
        refusal_census.promised,
        census_before.kept,
        refusal_census.kept,
        census_before.leased,
        refusal_census.leased,
        census_before.pending,
        refusal_census.pending,
    });
    try std.testing.expectEqual(copies_before, b.copies);
    try std.testing.expectEqual(@as(usize, 0), destination.pos);
    try std.testing.expectEqual(@as(usize, 0), destination.base_pos);
    try std.testing.expectEqual(@as(usize, 0), destination.rows);
    try std.testing.expect(destination.base_flags.valid == false);
    try std.testing.expectEqualStrings("ready", @tagName(destination.phase));
    try std.testing.expectEqualSlices(u8, table_before, pages.tables[table_view.offset..][0..table_view.bytes]);
    try std.testing.expectEqualSlices(u32, lease_before, pages.leases[0].ids.items);
    try std.testing.expectEqualSlices(u8, frame_before, current.buffer[current.offset..][0..current.len]);
    const census_after = pages.pool.census();
    try std.testing.expectEqual(census_before.total, census_after.total);
    try std.testing.expectEqual(census_before.free, census_after.free);
    try std.testing.expectEqual(census_before.promised, census_after.promised);
    try std.testing.expectEqual(census_before.kept, census_after.kept);
    try std.testing.expectEqual(census_before.leased, census_after.leased);
    try std.testing.expectEqual(census_before.pending, census_after.pending);

    pages.pool.unpromise(&blocker);
    try snap.restoreWithLogits(&destination, @splat(7), logits);
    try std.testing.expectEqual(@as(usize, 2), destination.pos);
    try std.testing.expectEqualStrings("ready", @tagName(destination.phase));

    // A repaired upload failure poisons the destination but restores page ownership and its retry credit.
    try destination.reset();
    const before_repair_failure = pages.pool.census();
    const table_before_repair_failure = try a.dupe(u8, pages.tables[table_view.offset..][0..table_view.bytes]);
    defer a.free(table_before_repair_failure);
    const frame_after_reset = try destination.current(.{ .bytes = destination.layout.state_bytes });
    const frame_before_repair_failure = try a.dupe(u8, frame_after_reset.buffer[frame_after_reset.offset..][0..frame_after_reset.len]);
    defer a.free(frame_before_repair_failure);
    const copies_before_repair_failure = b.copies;
    b.fail_write = true;
    try std.testing.expectError(error.PlantedWrite, snap.restoreWithLogits(&destination, @splat(7), logits));
    try std.testing.expectEqualStrings("poisoned", @tagName(destination.phase));
    try std.testing.expectEqual(@as(usize, 0), destination.pos);
    try std.testing.expectEqual(@as(usize, 0), pages.leases[0].ids.items.len);
    // After a repaired table-write rollback, this lease keeps its page credit for a recoverable retry.
    try std.testing.expectEqual(@as(usize, 1), pages.leases[0].promised);
    try std.testing.expectEqual(copies_before_repair_failure, b.copies);
    try std.testing.expect(!pages.pool.quarantined.load(.acquire));
    const table_after_repair_failure = pages.tables[table_view.offset..][0..table_view.bytes];
    var repaired_id: u32 = undefined;
    @memcpy(std.mem.asBytes(&repaired_id), table_after_repair_failure[0..@sizeOf(u32)]);
    try std.testing.expectEqual(@import("core").kv_pool.retirement.none, repaired_id);
    try std.testing.expectEqualSlices(u8, table_before_repair_failure[@sizeOf(u32)..], table_after_repair_failure[@sizeOf(u32)..]);
    try std.testing.expectEqualSlices(u8, frame_before_repair_failure, frame_after_reset.buffer[frame_after_reset.offset..][0..frame_after_reset.len]);
    const after_repair_failure = pages.pool.census();
    try std.testing.expectEqual(before_repair_failure.total, after_repair_failure.total);
    try std.testing.expectEqual(before_repair_failure.free, after_repair_failure.free);
    try std.testing.expectEqual(before_repair_failure.promised + pages.leases[0].promised, after_repair_failure.promised);
    try std.testing.expectEqual(before_repair_failure.kept, after_repair_failure.kept);
    try std.testing.expectEqual(before_repair_failure.leased, after_repair_failure.leased);
    try std.testing.expectEqual(before_repair_failure.pending, after_repair_failure.pending);
    try std.testing.expectError(error.Qwen4SnapshotPhase, snap.restoreWithLogits(&destination, @splat(7), logits));
}
