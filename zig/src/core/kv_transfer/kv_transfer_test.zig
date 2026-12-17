const std = @import("std");
const testing = std.testing;
const env = @import("envelope.zig");
const mesh = @import("mesh_link.zig");
const allocator = testing.allocator;
const payload = [_]u8{ 0x00, 0x80, 0xc0, 0x7f, 0x00, 0x00, 0x80, 0x3f };
const header: env.Header = .{
    .model_sha = @splat(0x31),
    .weight_format = .tfq,
    .layer_id = 0x01020304,
    .page_index = 0x0102030405060708,
    .token_count = 2,
    .kv_dtype = .bf16,
    .byte_len = payload.len,
};

fn frame(alloc: std.mem.Allocator, epoch: u64) ![]u8 {
    var table = env.TransferPinTable.init(alloc);
    defer table.deinit() catch unreachable;
    try table.addPage(1, &payload);
    const lease = try table.beginTransfer(1, epoch);
    defer lease.complete() catch unreachable;
    return lease.frame(alloc, header);
}

test "canonical header and exact wire digest match an independent SHA-256 vector" {
    const wire = try frame(allocator, 9);
    defer allocator.free(wire);
    const suffix = [_]u8{
        1, 0, 4, 3, 2, 1, 8, 7, 6, 5, 4, 3, 2, 1, 2, 0, 0, 0, 1, 8, 0, 0, 0, 0, 0, 0, 0,
    };
    try testing.expectEqualSlices(u8, &header.model_sha, wire[0..32]);
    try testing.expectEqualSlices(u8, &suffix, wire[32..env.header_len]);
    const checksum = [_]u8{
        0x7d, 0x6f, 0x5e, 0x51, 0xb3, 0xd6, 0xfb, 0xc3, 0xa4, 0x61, 0x0b, 0x17, 0xd2, 0x04, 0x4f, 0xa9,
        0x6a, 0x2c, 0xf3, 0x5d, 0x65, 0xda, 0x45, 0x78, 0xd6, 0x77, 0xd7, 0xe7, 0x63, 0xcb, 0xba, 0xd8,
    };
    try testing.expectEqualSlices(u8, &checksum, wire[env.header_len + 8 .. env.payload_offset]);
    try testing.expectEqualSlices(u8, &payload, wire[env.payload_offset..]);
    var received = try env.receive(allocator, wire, header, 9);
    defer received.deinit();
    try testing.expectEqualDeep(header, received.header);
    try testing.expectEqualSlices(u8, &payload, received.payload);
    wire[env.payload_offset] ^= 1;
    try testing.expectEqualSlices(u8, &payload, received.payload);
}

test "every single payload bit and checksum corruption is rejected" {
    const wire = try frame(allocator, 9);
    defer allocator.free(wire);
    for (env.payload_offset..wire.len) |i| {
        for (0..8) |bit| {
            const mask = @as(u8, 1) << @intCast(bit);
            wire[i] ^= mask;
            try testing.expectError(error.ChecksumMismatch, env.receive(allocator, wire, header, 9));
            wire[i] ^= mask;
        }
    }
    wire[env.header_len + 8] ^= 1;
    try testing.expectError(error.ChecksumMismatch, env.receive(allocator, wire, header, 9));
}

test "all byte values survive SHA block boundaries in every KV dtype" {
    var bytes: [256]u8 = undefined;
    for (&bytes, 0..) |*byte, i| byte.* = @intCast(i);
    var table = env.TransferPinTable.init(allocator);
    defer table.deinit() catch unreachable;
    try table.addPage(1, &bytes);
    const lease = try table.beginTransfer(1, 1);
    defer lease.complete() catch unreachable;
    inline for (.{ env.KvDtype.bf16, env.KvDtype.f16, env.KvDtype.f32 }) |dtype| {
        var typed = header;
        typed.kv_dtype = dtype;
        typed.byte_len = bytes.len;
        const wire = try lease.frame(allocator, typed);
        defer allocator.free(wire);
        var received = try env.receive(allocator, wire, typed, 1);
        defer received.deinit();
        try testing.expectEqualSlices(u8, &bytes, wire[env.payload_offset..]);
        try testing.expectEqualSlices(u8, &bytes, received.payload);
    }
}

test "all expected header fields and malformed wire encodings are checked" {
    const wire = try frame(allocator, 9);
    defer allocator.free(wire);
    var changed: [6]env.Header = .{ header, header, header, header, header, header };
    changed[0].model_sha[0] ^= 1;
    changed[1].layer_id += 1;
    changed[2].page_index += 1;
    changed[3].token_count += 1;
    changed[4].kv_dtype = .f16;
    changed[5].byte_len += 2;
    for (changed) |expected| try testing.expectError(error.HeaderMismatch, env.receive(allocator, wire, expected, 9));
    wire[34] ^= 1;
    try testing.expectError(error.HeaderMismatch, env.receive(allocator, wire, header, 9));
    var matching = header;
    matching.layer_id ^= 1;
    try testing.expectError(error.ChecksumMismatch, env.receive(allocator, wire, matching, 9));
    wire[34] ^= 1;
    wire[32] = 0xff;
    try testing.expectError(error.UnsupportedWeightFormat, env.receive(allocator, wire, header, 9));
    wire[32] = 1;
    wire[50] = 0xff;
    try testing.expectError(error.UnsupportedDtype, env.receive(allocator, wire, header, 9));
    wire[50] = 1;
    wire[46..50].* = .{ 0, 0, 0, 0 };
    try testing.expectError(error.InvalidGeometry, env.receive(allocator, wire, header, 9));
}

test "truncated trailing oversized and stale frames refuse before allocation" {
    const wire = try frame(allocator, 9);
    defer allocator.free(wire);
    var failing = testing.FailingAllocator.init(allocator, .{ .fail_index = 0 });
    const no_alloc = failing.allocator();
    for (0..env.payload_offset) |length|
        try testing.expectError(error.TruncatedFrame, env.receive(no_alloc, wire[0..length], header, 9));
    try testing.expectError(error.LengthMismatch, env.receive(no_alloc, wire[0 .. wire.len - 1], header, 9));
    const trailing = try allocator.alloc(u8, wire.len + 1);
    defer allocator.free(trailing);
    @memcpy(trailing[0..wire.len], wire);
    trailing[wire.len] = 0;
    try testing.expectError(error.LengthMismatch, env.receive(no_alloc, trailing, header, 9));
    try testing.expectError(error.StaleEpoch, env.receive(no_alloc, wire, header, 10));
    try testing.expectError(error.StaleEpoch, env.receive(no_alloc, wire, header, 0));
    var huge = header;
    huge.byte_len = std.math.maxInt(u64) - 1;
    wire[0..env.header_len].* = huge.encode();
    try testing.expectError(error.LengthMismatch, env.receive(no_alloc, wire, huge, 9));
    try testing.expectEqual(@as(usize, 0), failing.alloc_index);
}

test "cancelled prefill cannot free or revoke any peer read lease" {
    var table = env.TransferPinTable.init(allocator);
    defer table.deinit() catch unreachable;
    var original = payload;
    try table.addPage(7, &original);
    original[0] ^= 1;
    try testing.expectError(error.PageLive, table.reclaim(7));
    try testing.expectError(error.UnknownPage, table.reclaim(8));
    const first = try table.beginTransfer(7, 1);
    const second = try table.beginTransfer(7, 2);
    try table.retire(7);
    try testing.expectError(error.RetiredPage, table.beginTransfer(7, 3));
    try testing.expectError(error.TransferInFlight, table.reclaim(7));
    try testing.expectError(error.TransferInFlight, table.deinit());
    try testing.expectEqualSlices(u8, &payload, try first.payload());
    const copy = first;
    try first.complete();
    try testing.expectError(error.UnknownLease, copy.complete());
    try testing.expectError(error.TransferInFlight, table.reclaim(7));
    try second.requestAbort();
    try testing.expectError(error.AbortPending, second.frame(allocator, header));
    try testing.expectError(error.TransferInFlight, table.reclaim(7));
    try testing.expectEqualSlices(u8, &payload, try second.payload());
    try second.verifiedAbort();
    try table.reclaim(7);
    try testing.expectError(error.UnknownPage, table.reclaim(7));
    try table.addPage(7, &payload);
    const reused = try table.beginTransfer(7, 4);
    try testing.expectError(error.UnknownLease, copy.complete());
    try testing.expectError(error.TransferInFlight, table.reclaim(7));
    try reused.complete();
}

test "leases refuse premature abort duplicate pages invalid epochs and counter exhaustion" {
    var table = env.TransferPinTable.init(allocator);
    defer table.deinit() catch unreachable;
    try table.addPage(1, &payload);
    try testing.expectError(error.DuplicatePage, table.addPage(1, &payload));
    try testing.expectError(error.StaleEpoch, table.beginTransfer(1, 0));
    try testing.expectError(error.UnknownPage, table.beginTransfer(2, 1));
    try testing.expectError(error.PageLive, table.reclaim(1));
    const lease = try table.beginTransfer(1, 1);
    try testing.expectError(error.AbortNotRequested, lease.verifiedAbort());
    var invalid = header;
    invalid.byte_len = 6;
    try testing.expectError(error.LengthMismatch, lease.frame(allocator, invalid));
    invalid = header;
    invalid.byte_len = 7;
    try testing.expectError(error.InvalidGeometry, lease.frame(allocator, invalid));
    try lease.complete();
    table.pages.items[0].pins = std.math.maxInt(u32);
    try testing.expectError(error.Overflow, table.beginTransfer(1, 1));
    table.pages.items[0].pins = 0;
    table.next_lease = std.math.maxInt(u64);
    try testing.expectError(error.Overflow, table.beginTransfer(1, 1));
    try table.retire(1);
    try table.reclaim(1);
}

fn allocationScenario(alloc: std.mem.Allocator) !void {
    var table = env.TransferPinTable.init(alloc);
    var guards: [24]env.LeaseGuard = undefined;
    var active: usize = 0;
    defer {
        for (guards[0..active]) |guard| guard.complete() catch unreachable;
        table.deinit() catch unreachable;
    }
    for (0..guards.len) |id| {
        try table.addPage(id, &payload);
        guards[active] = try table.beginTransfer(id, 5);
        active += 1;
    }
    const wire = try guards[0].frame(alloc, header);
    defer alloc.free(wire);
    var received = try env.receive(alloc, wire, header, 5);
    defer received.deinit();
    try table.retire(1);
    try testing.expectError(error.TransferInFlight, table.reclaim(1));
}

test "every allocation failure cleans owned pages frames and receiver buffers" {
    try testing.checkAllAllocationFailures(allocator, allocationScenario, .{});
}

test "allocation refusal never releases a live transfer pin" {
    var failing = testing.FailingAllocator.init(allocator, .{});
    var table = env.TransferPinTable.init(failing.allocator());
    defer table.deinit() catch unreachable;
    try table.addPage(1, &payload);
    failing.fail_index = failing.alloc_index;
    try testing.expectError(error.OutOfMemory, table.beginTransfer(1, 1));
    try testing.expectEqual(@as(usize, 0), table.leases.items.len);
    try testing.expectEqual(@as(u32, 0), table.pages.items[0].pins);
    try testing.expectEqual(@as(u64, 1), table.next_lease);
    failing.fail_index = std.math.maxInt(usize);
    const lease = try table.beginTransfer(1, 1);
    failing.fail_index = failing.alloc_index;
    try testing.expectError(error.OutOfMemory, lease.frame(failing.allocator(), header));
    try table.retire(1);
    try testing.expectError(error.TransferInFlight, table.reclaim(1));
    try lease.complete();
    try table.reclaim(1);
}

const nodes = [_]mesh.Capabilities{
    .{ .node_id = 20, .prefill_tflops = 200, .decode_gbps = 100, .free_vram_bytes = 1 << 30, .link_gbps = 100 },
    .{ .node_id = 10, .prefill_tflops = 10, .decode_gbps = 1000, .free_vram_bytes = 1 << 30, .link_gbps = 100 },
};
const demand: mesh.Demand = .{ .prefill_flops = 1e12, .decode_bytes = 1e9, .weight_bytes = 1 << 20, .kv_bytes = 1 << 10 };

test "measured capabilities assign prefill and decode deterministically in either input order" {
    const expected = try mesh.plan(&nodes, demand);
    try testing.expectEqual(@as(u64, 20), expected.prefill_id);
    try testing.expectEqual(@as(u64, 10), expected.decode_id);
    const reversed = [_]mesh.Capabilities{ nodes[1], nodes[0] };
    try testing.expectEqualDeep(expected, try mesh.plan(&reversed, demand));
    var tied = [_]mesh.Capabilities{ nodes[0], nodes[0], nodes[0] };
    tied[0].node_id = 3;
    tied[1].node_id = 1;
    tied[2].node_id = 2;
    const tie = try mesh.plan(&tied, demand);
    try testing.expectEqual(@as(u64, 1), tie.prefill_id);
    try testing.expectEqual(@as(u64, 2), tie.decode_id);
    const permutations = [_][3]usize{ .{ 0, 2, 1 }, .{ 1, 0, 2 }, .{ 1, 2, 0 }, .{ 2, 0, 1 }, .{ 2, 1, 0 } };
    for (permutations) |order| {
        const permuted = [_]mesh.Capabilities{ tied[order[0]], tied[order[1]], tied[order[2]] };
        try testing.expectEqualDeep(tie, try mesh.plan(&permuted, demand));
    }
}

test "memory admission and link bandwidth change placement and latency" {
    var expanded = [_]mesh.Capabilities{ nodes[0], nodes[1], nodes[0] };
    expanded[2].node_id = 30;
    expanded[2].prefill_tflops = 400;
    expanded[2].free_vram_bytes = 0;
    try testing.expectEqual(@as(u64, 20), (try mesh.plan(&expanded, demand)).prefill_id);
    expanded[2].free_vram_bytes = 1 << 30;
    try testing.expectEqual(@as(u64, 30), (try mesh.plan(&expanded, demand)).prefill_id);
    expanded[2].link_gbps = 0.000001;
    try testing.expectEqual(@as(u64, 20), (try mesh.plan(&expanded, demand)).prefill_id);
    var slow = nodes;
    slow[0].link_gbps = 1;
    try testing.expect((try mesh.plan(&slow, demand)).estimated_seconds > (try mesh.plan(&nodes, demand)).estimated_seconds);
    try testing.expectError(error.NoPlacement, mesh.plan(&.{}, demand));
    try testing.expectError(error.NoPlacement, mesh.plan(nodes[0..1], demand));
    slow[0].free_vram_bytes = 0;
    try testing.expectError(error.NoPlacement, mesh.plan(&slow, demand));
}

test "planner refuses duplicate nonfinite negative and overflowing measurements" {
    try testing.expectError(error.DuplicateNode, mesh.plan(&.{ nodes[0], nodes[0] }, demand));
    const bad = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), -1, 0 };
    for (bad) |value| {
        inline for (.{ "prefill_tflops", "decode_gbps", "link_gbps" }) |field| {
            var invalid = nodes;
            @field(invalid[0], field) = value;
            try testing.expectError(error.InvalidMeasurement, mesh.plan(&invalid, demand));
        }
        var invalid = demand;
        invalid.prefill_flops = value;
        try testing.expectError(error.InvalidMeasurement, mesh.plan(&nodes, invalid));
    }
    inline for (.{ "prefill_tflops", "decode_gbps", "link_gbps" }) |field| {
        var invalid = nodes;
        @field(invalid[0], field) = std.math.floatMax(f64);
        try testing.expectError(error.Overflow, mesh.plan(&invalid, demand));
    }
    var invalid = demand;
    invalid.weight_bytes = std.math.maxInt(u64);
    try testing.expectError(error.Overflow, mesh.plan(&nodes, invalid));
    invalid = demand;
    invalid.kv_bytes = std.math.maxInt(u64) / 8 + 1;
    try testing.expectError(error.Overflow, mesh.plan(&nodes, invalid));
    invalid = demand;
    invalid.decode_bytes = 0;
    try testing.expectError(error.InvalidDemand, mesh.plan(&nodes, invalid));
    var tiny = nodes;
    tiny[0].prefill_tflops = 1e-300;
    tiny[1].prefill_tflops = 1e-300;
    invalid = demand;
    invalid.prefill_flops = std.math.floatMax(f64);
    try testing.expectError(error.Overflow, mesh.plan(&tiny, invalid));
}

test "sleep reboot and link loss fence frames and select local execution until handshake" {
    var link = try mesh.MeshLink.init(5, .{});
    const old_wire = try frame(allocator, 5);
    defer allocator.free(old_wire);
    try link.acceptFrame(5);
    var initial = try link.receive(allocator, old_wire, header);
    initial.deinit();
    try testing.expectEqual(mesh.Execution.peer, link.execution());
    try link.drop();
    try testing.expectEqual(mesh.State.degraded, link.state);
    try testing.expectEqual(mesh.Execution.local, link.execution());
    try testing.expectError(error.StaleEpoch, link.acceptFrame(5));
    try testing.expectError(error.LinkUnavailable, link.acceptFrame(6));
    try testing.expectError(error.LinkUnavailable, link.receive(allocator, old_wire, header));
    try link.drop();
    try testing.expectEqual(@as(u64, 6), link.epoch);
    const ticket = try link.scheduleReconnect(100);
    try testing.expectEqual(mesh.State.reconnecting, link.state);
    try testing.expectError(error.BackoffPending, link.recover(ticket, 6, 109));
    try testing.expectError(error.StaleEpoch, link.recover(ticket, 5, 110));
    try link.recover(ticket, 6, 110);
    try link.acceptFrame(6);
    try testing.expectEqual(mesh.Execution.peer, link.execution());
    try testing.expectError(error.StaleEpoch, link.receive(allocator, old_wire, header));
    try link.peerReboot(40);
    try testing.expectError(error.StaleEpoch, link.acceptFrame(6));
    try testing.expectError(error.StaleEpoch, link.peerReboot(40));
    try testing.expectError(error.StaleEpoch, link.recover(ticket, 40, 200));
    const reboot = try link.scheduleReconnect(200);
    try link.recover(reboot, 40, reboot.at_ms);
    try link.acceptFrame(40);
    const current = try frame(allocator, 40);
    defer allocator.free(current);
    var received = try link.receive(allocator, current, header);
    defer received.deinit();
}

test "link drop does not unpin a failed prefill page" {
    var table = env.TransferPinTable.init(allocator);
    defer table.deinit() catch unreachable;
    try table.addPage(1, &payload);
    var link = try mesh.MeshLink.init(1, .{});
    const lease = try link.beginTransfer(&table, 1);
    try link.drop();
    try testing.expectError(error.LinkUnavailable, link.beginTransfer(&table, 1));
    try table.retire(1);
    try lease.requestAbort();
    try testing.expectError(error.TransferInFlight, table.reclaim(1));
    try testing.expectEqualSlices(u8, &payload, try lease.payload());
    try lease.verifiedAbort();
    try table.reclaim(1);
}

test "backoff is exponential capped retry bounded and rejects stale handshakes" {
    var link = try mesh.MeshLink.init(1, .{ .initial_ms = 3, .max_ms = 10, .max_attempts = 6 });
    try link.drop();
    var now: u64 = 0;
    var previous: ?mesh.Retry = null;
    for ([_]u64{ 3, 6, 10, 10, 10, 10 }, 1..) |delay, attempt| {
        const ticket = try link.scheduleReconnect(now);
        try testing.expectEqual(delay, ticket.delay_ms);
        try testing.expectEqual(attempt, ticket.attempt);
        try testing.expectError(error.BackoffPending, link.scheduleReconnect(ticket.at_ms - 1));
        if (previous) |stale| try testing.expectError(error.StaleAttempt, link.recover(stale, link.epoch, ticket.at_ms));
        previous = ticket;
        now = ticket.at_ms;
        try testing.expectEqual(mesh.Execution.local, link.execution());
    }
    try testing.expectError(error.RetryExhausted, link.scheduleReconnect(now));
    try testing.expectEqual(mesh.State.failed_closed, link.state);
    try testing.expectError(error.LinkUnavailable, link.recover(previous.?, link.epoch, now));
    try testing.expectError(error.LinkUnavailable, link.peerReboot(50));
    try testing.expectError(error.LinkUnavailable, link.scheduleReconnect(now));
}

test "recovery resets retry budget and arithmetic exhaustion fails closed" {
    try testing.expectError(error.StaleEpoch, mesh.MeshLink.init(0, .{}));
    try testing.expectError(error.InvalidBackoff, mesh.MeshLink.init(1, .{ .initial_ms = 0 }));
    try testing.expectError(error.InvalidBackoff, mesh.MeshLink.init(1, .{ .initial_ms = 20, .max_ms = 10 }));
    try testing.expectError(error.InvalidBackoff, mesh.MeshLink.init(1, .{ .max_attempts = 0 }));
    var link = try mesh.MeshLink.init(1, .{ .max_attempts = 1 });
    try testing.expectError(error.LinkUnavailable, link.scheduleReconnect(0));
    try link.drop();
    const ticket = try link.scheduleReconnect(0);
    try link.recover(ticket, link.epoch, ticket.at_ms);
    try link.drop();
    try testing.expectEqual(@as(u64, 10), (try link.scheduleReconnect(ticket.at_ms)).delay_ms);
    var exhausted = try mesh.MeshLink.init(std.math.maxInt(u64), .{});
    try testing.expectError(error.Overflow, exhausted.drop());
    try testing.expectEqual(mesh.Execution.local, exhausted.execution());
    try testing.expectEqual(mesh.State.failed_closed, exhausted.state);
    var clock = try mesh.MeshLink.init(1, .{});
    try clock.drop();
    try testing.expectError(error.Overflow, clock.scheduleReconnect(std.math.maxInt(u64)));
    try testing.expectEqual(mesh.State.failed_closed, clock.state);
    var cap = try mesh.MeshLink.init(1, .{ .initial_ms = std.math.maxInt(u64), .max_ms = std.math.maxInt(u64) });
    try cap.drop();
    try testing.expectEqual(std.math.maxInt(u64), (try cap.scheduleReconnect(0)).delay_ms);
    try testing.expectEqual(std.math.maxInt(u64), cap.delay_ms);
}
