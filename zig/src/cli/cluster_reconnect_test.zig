//! Unit, backoff, reboot-recovery, MTU, identity, and OS-remediation tests for cluster_reconnect.
const std = @import("std");
const rc = @import("cluster_reconnect.zig");

const t = std.testing;

test "subnet matcher validates IPv4 /24, IPv6 /64 link-local, partial prefixes, and bad inputs" {
    const v4_a = try rc.IpAddr.parse("169.254.42.1");
    const v4_b = try rc.IpAddr.parse("169.254.42.2");
    const v4_other = try rc.IpAddr.parse("169.254.43.2");
    try t.expect(v4_a.isLinkLocal());
    try t.expect(try rc.sameSubnet(v4_a, v4_b, 24));
    try t.expect(!try rc.sameSubnet(v4_a, v4_other, 24));
    try t.expect(try rc.sameSubnet(v4_a, v4_other, 16));
    try t.expect(try rc.sameSubnet(v4_a, try rc.IpAddr.parse("169.254.42.126"), 25));
    try t.expect(!try rc.sameSubnet(v4_a, try rc.IpAddr.parse("169.254.42.129"), 25));

    const v6_a = try rc.IpAddr.parse("fe80::1a2b:3c4d:0000:0001");
    const v6_b = try rc.IpAddr.parse("fe80::aaaa:bbbb:cccc:dddd");
    const v6_other = try rc.IpAddr.parse("fe80:0:0:1::2");
    try t.expect(v6_a.isLinkLocal());
    try t.expect(try rc.sameSubnet(v6_a, v6_b, 64));
    try t.expect(!try rc.sameSubnet(v6_a, v6_other, 64));
    try t.expect(try rc.sameSubnet(try rc.IpAddr.parse("fe80::1"), try rc.IpAddr.parse("fe80::7fff:0:0:2"), 65));
    try t.expect(!try rc.sameSubnet(try rc.IpAddr.parse("fe80::1"), try rc.IpAddr.parse("fe80::8000:0:0:2"), 65));

    try t.expectError(error.AddressFamilyMismatch, rc.sameSubnet(v4_a, v6_a, 24));
    try t.expectError(error.InvalidPrefixLength, rc.sameSubnet(v4_a, v4_b, 33));
    try t.expectError(error.InvalidPrefixLength, rc.sameSubnet(v6_a, v6_b, 0));
    try t.expectError(error.InvalidAddress, rc.IpAddr.parse("0192.0.2.1"));
    try t.expectError(error.InvalidAddress, rc.IpAddr.parse("fe80::1%en5"));
    try t.expectError(error.InvalidAddress, rc.IpAddr.parse("not-an-ip"));
}

test "capped exponential backoff schedule is deterministic, jitter-free, and overflow-safe" {
    const a = t.allocator;
    const cfg: rc.BackoffConfig = .{ .initial_ms = 250, .max_ms = 2_000, .max_attempts = 6 };
    try cfg.validate();

    const sched = try cfg.buildSchedule(a);
    defer a.free(sched);
    try t.expectEqualSlices(u64, &[_]u64{ 250, 500, 1_000, 2_000, 2_000, 2_000 }, sched);
    try t.expectEqual(@as(u64, 7_750), cfg.totalBudgetMs());
    try t.expectEqual(@as(?u64, null), cfg.delayForAttempt(6));

    const huge: rc.BackoffConfig = .{ .initial_ms = 1_000, .max_ms = 30_000, .max_attempts = 100 };
    try t.expectEqual(@as(?u64, 30_000), huge.delayForAttempt(90));
    try t.expectError(error.InvalidBackoffConfig, (rc.BackoffConfig{ .initial_ms = 0, .max_ms = 1000, .max_attempts = 3 }).validate());
    try t.expectError(error.InvalidBackoffConfig, (rc.BackoffConfig{ .initial_ms = 500, .max_ms = 200, .max_attempts = 3 }).validate());
    try t.expectError(error.InvalidBackoffConfig, (rc.BackoffConfig{ .initial_ms = 500, .max_ms = 1000, .max_attempts = 0 }).validate());
}

test "transient carrier drop retries with capped backoff, recovers cleanly, and exhausts at cap" {
    const a = t.allocator;
    var planner = try rc.ReconnectPlanner.init(a, .linux, .{ .initial_ms = 200, .max_ms = 500, .max_attempts = 3 });
    defer planner.deinit();

    const peer: rc.PeerExpectation = .{ .expected_iface = "thunderbolt0", .transport = .usb4, .peer_ip = "169.254.42.2", .peer_mtu = 9000 };
    const down_ifaces = [_]rc.InterfaceState{.{ .name = "thunderbolt0", .transport = .usb4, .admin_up = true, .carrier_up = false, .ip = "169.254.42.1", .mtu = 9000 }};

    const want_delays = [_]?u64{ 200, 400, 500, null };
    const want_actions = [_]rc.DecisionKind{ .retry_wait, .retry_wait, .retry_wait, .exhausted };
    for (want_delays, want_actions) |wd, wa| {
        var d = try planner.evaluate(&down_ifaces, peer);
        defer d.deinit(a);
        try t.expectEqual(wa, d.action);
        try t.expectEqual(rc.IssueKind.carrier_down, d.issue);
        try t.expectEqual(wd, d.delay_ms);
    }

    const up_ifaces = [_]rc.InterfaceState{.{ .name = "thunderbolt0", .transport = .usb4, .admin_up = true, .carrier_up = true, .ip = "169.254.42.1", .mtu = 9000 }};
    var ok = try planner.evaluate(&up_ifaces, peer);
    defer ok.deinit(a);
    try t.expectEqual(rc.DecisionKind.ready, ok.action);
    try t.expectEqual(@as(u32, 0), planner.consecutive_retries);
    try t.expectEqual(@as(usize, 5), planner.history.items.len);
}

test "authoritative hardware identity handles reused old name, conflicts, ambiguity, and transport mismatch" {
    const a = t.allocator;
    var planner = try rc.ReconnectPlanner.init(a, .linux, .{});
    defer planner.deinit();

    const reused_name = [_]rc.InterfaceState{
        .{ .name = "enp195s0u1", .hw_id = "aa:bb:cc:dd:ee:99", .transport = .usb4, .ip = "169.254.42.1", .mtu = 9000 },
        .{ .name = "enp196s0u1", .hw_id = "aa:bb:cc:dd:ee:01", .transport = .usb4, .ip = "169.254.42.1", .mtu = 9000 },
    };
    const hw_peer: rc.PeerExpectation = .{ .expected_iface = "enp195s0u1", .expected_hw_id = "aa:bb:cc:dd:ee:01", .transport = .usb4, .peer_ip = "169.254.42.2", .peer_mtu = 9000 };
    var d_reused = try planner.evaluate(&reused_name, hw_peer);
    defer d_reused.deinit(a);
    try t.expectEqual(rc.DecisionKind.fail_fast, d_reused.action);
    try t.expectEqual(rc.IssueKind.interface_renamed, d_reused.issue);
    try t.expectEqualStrings("enp196s0u1", d_reused.detected_iface.?);

    const conflicting_id = [_]rc.InterfaceState{
        .{ .name = "enp195s0u1", .hw_id = "aa:bb:cc:dd:ee:99", .transport = .usb4, .ip = "169.254.42.1", .mtu = 9000 },
    };
    var d_conflict = try planner.evaluate(&conflicting_id, hw_peer);
    defer d_conflict.deinit(a);
    try t.expectEqual(rc.DecisionKind.fail_fast, d_conflict.action);
    try t.expectEqual(rc.IssueKind.interface_identity_mismatch, d_conflict.issue);

    const unrelated_only = [_]rc.InterfaceState{
        .{ .name = "enp197s0u1", .hw_id = "aa:bb:cc:dd:ee:77", .transport = .usb4, .ip = "169.254.42.1", .mtu = 9000 },
    };
    var d_missing_hw = try planner.evaluate(&unrelated_only, hw_peer);
    defer d_missing_hw.deinit(a);
    try t.expectEqual(rc.DecisionKind.fail_fast, d_missing_hw.action);
    try t.expectEqual(rc.IssueKind.interface_missing, d_missing_hw.issue);
    try t.expectEqual(@as(?[]u8, null), d_missing_hw.detected_iface);

    const ambiguous_no_hw = [_]rc.InterfaceState{
        .{ .name = "enp196s0u1", .transport = .usb4, .ip = "169.254.99.1", .mtu = 9000 },
        .{ .name = "enp197s0u1", .transport = .usb4, .ip = "169.254.98.1", .mtu = 9000 },
    };
    var d_ambig = try planner.evaluate(&ambiguous_no_hw, .{ .expected_iface = "enp195s0u1", .transport = .usb4, .peer_ip = "169.254.42.2", .peer_mtu = 9000 });
    defer d_ambig.deinit(a);
    try t.expectEqual(rc.IssueKind.interface_missing, d_ambig.issue);
    try t.expectEqual(@as(?[]u8, null), d_ambig.detected_iface);

    const wrong_tr = [_]rc.InterfaceState{
        .{ .name = "enp195s0u1", .hw_id = "aa:bb:cc:dd:ee:01", .transport = .tcp, .ip = "169.254.42.1", .mtu = 9000 },
    };
    var d_tr = try planner.evaluate(&wrong_tr, hw_peer);
    defer d_tr.deinit(a);
    try t.expectEqual(rc.DecisionKind.fail_fast, d_tr.action);
    try t.expectEqual(rc.IssueKind.transport_mismatch, d_tr.issue);
}

test "MTU minimum is enforced on both local and peer ends even with require_mtu_exact disabled" {
    const a = t.allocator;
    var planner = try rc.ReconnectPlanner.init(a, .linux, .{});
    defer planner.deinit();

    const local_ok = [_]rc.InterfaceState{.{ .name = "enp1s0", .transport = .rdma, .ip = "169.254.42.1", .mtu = 4096, .rdma_hca_present = true, .rdma_port_active = true }};
    const local_low = [_]rc.InterfaceState{.{ .name = "enp1s0", .transport = .rdma, .ip = "169.254.42.1", .mtu = 1500, .rdma_hca_present = true, .rdma_port_active = true }};

    var d_peer_low = try planner.evaluate(&local_ok, .{ .expected_iface = "enp1s0", .transport = .rdma, .peer_ip = "169.254.42.2", .peer_mtu = 1500, .require_mtu_exact = false, .require_rdma_hca = true });
    defer d_peer_low.deinit(a);
    try t.expectEqual(rc.DecisionKind.fail_fast, d_peer_low.action);
    try t.expectEqual(rc.IssueKind.peer_mtu_below_minimum, d_peer_low.issue);
    try t.expect(std.mem.indexOf(u8, d_peer_low.remediation, "peer host") != null);
    const local_jumbo = [_]rc.InterfaceState{.{ .name = "enp1s0", .transport = .rdma, .ip = "169.254.42.1", .mtu = 9000, .rdma_hca_present = true, .rdma_port_active = true }};
    var d_jumbo = try planner.evaluate(&local_jumbo, .{ .expected_iface = "enp1s0", .transport = .rdma, .peer_ip = "169.254.42.2", .peer_mtu = 1500, .require_mtu_exact = false, .require_rdma_hca = true });
    defer d_jumbo.deinit(a);
    try t.expect(std.mem.indexOf(u8, d_jumbo.remediation, "4096") != null);
    try t.expect(std.mem.indexOf(u8, d_jumbo.remediation, "9000") == null);

    var d_local_low = try planner.evaluate(&local_low, .{ .expected_iface = "enp1s0", .transport = .rdma, .peer_ip = "169.254.42.2", .peer_mtu = 4096, .require_mtu_exact = false, .require_rdma_hca = true });
    defer d_local_low.deinit(a);
    try t.expectEqual(rc.DecisionKind.fail_fast, d_local_low.action);
    try t.expectEqual(rc.IssueKind.mtu_below_minimum, d_local_low.issue);

    var d_both_ok = try planner.evaluate(&local_ok, .{ .expected_iface = "enp1s0", .transport = .rdma, .peer_ip = "169.254.42.2", .peer_mtu = 9000, .require_mtu_exact = false, .require_rdma_hca = true });
    defer d_both_ok.deinit(a);
    try t.expectEqual(rc.DecisionKind.ready, d_both_ok.action);

    var d_unknown_ok = try planner.evaluate(&local_ok, .{ .expected_iface = "enp1s0", .transport = .rdma, .peer_ip = "169.254.42.2", .peer_mtu = null, .require_mtu_exact = true, .require_rdma_hca = true });
    defer d_unknown_ok.deinit(a);
    try t.expectEqual(rc.DecisionKind.ready, d_unknown_ok.action);

    var d_unknown_low = try planner.evaluate(&local_low, .{ .expected_iface = "enp1s0", .transport = .rdma, .peer_ip = "169.254.42.2", .peer_mtu = null, .require_mtu_exact = false, .require_rdma_hca = true });
    defer d_unknown_low.deinit(a);
    try t.expectEqual(rc.IssueKind.mtu_below_minimum, d_unknown_low.issue);
}

test "permanent config mismatches and RDMA states classify fail_fast vs retry_wait" {
    const a = t.allocator;
    var planner = try rc.ReconnectPlanner.init(a, .macos, .{});
    defer planner.deinit();

    const base_peer: rc.PeerExpectation = .{ .expected_iface = "en5", .transport = .rdma, .peer_ip = "fe80::2", .peer_mtu = 4096, .require_rdma_hca = true };
    const cases = [_]struct { state: rc.InterfaceState, want_action: rc.DecisionKind, want_issue: rc.IssueKind }{
        .{ .state = .{ .name = "en5", .transport = .rdma, .admin_up = false, .carrier_up = false, .ip = "fe80::1", .mtu = 4096, .rdma_hca_present = true, .rdma_port_active = true }, .want_action = .fail_fast, .want_issue = .admin_down },
        .{ .state = .{ .name = "en5", .transport = .rdma, .ip = null, .mtu = 4096, .rdma_hca_present = true, .rdma_port_active = true }, .want_action = .fail_fast, .want_issue = .missing_local_ip },
        .{ .state = .{ .name = "en5", .transport = .rdma, .ip = "fe80::2", .mtu = 4096, .rdma_hca_present = true, .rdma_port_active = true }, .want_action = .fail_fast, .want_issue = .duplicate_ip },
        .{ .state = .{ .name = "en5", .transport = .rdma, .ip = "fe80:0:0:9::1", .mtu = 4096, .rdma_hca_present = true, .rdma_port_active = true }, .want_action = .fail_fast, .want_issue = .subnet_mismatch },
        .{ .state = .{ .name = "en5", .transport = .rdma, .ip = "169.254.42.1", .mtu = 4096, .rdma_hca_present = true, .rdma_port_active = true }, .want_action = .fail_fast, .want_issue = .address_family_mismatch },
        .{ .state = .{ .name = "en5", .transport = .rdma, .ip = "fe80::1", .mtu = 9000, .rdma_hca_present = true, .rdma_port_active = true }, .want_action = .fail_fast, .want_issue = .mtu_mismatch },
        .{ .state = .{ .name = "en5", .transport = .rdma, .ip = "fe80::1", .mtu = 4096, .rdma_hca_present = false, .rdma_port_active = false }, .want_action = .fail_fast, .want_issue = .rdma_hca_missing },
        .{ .state = .{ .name = "en5", .transport = .rdma, .ip = "fe80::1", .mtu = 4096, .rdma_hca_present = true, .rdma_port_active = false }, .want_action = .retry_wait, .want_issue = .rdma_port_initializing },
    };
    for (cases) |c| {
        planner.reset();
        const list = [_]rc.InterfaceState{c.state};
        var dec = try planner.evaluate(&list, base_peer);
        defer dec.deinit(a);
        try t.expectEqual(c.want_action, dec.action);
        try t.expectEqual(c.want_issue, dec.issue);
    }
}

test "OS remediation hints isolate platforms and safely quote or refuse shell metacharacters" {
    const a = t.allocator;
    const all_issues = [_]rc.IssueKind{
        .interface_missing,       .interface_renamed, .interface_identity_mismatch, .transport_mismatch,
        .admin_down,              .carrier_down,      .missing_local_ip,            .invalid_address,
        .address_family_mismatch, .duplicate_ip,      .subnet_mismatch,             .mtu_below_minimum,
        .peer_mtu_below_minimum,  .mtu_mismatch,      .rdma_hca_missing,            .rdma_port_initializing,
        .peer_unreachable,
    };
    const linux_only = [_][]const u8{ "ip link", "ip -br", "boltctl", "modprobe", "thunderbolt-net", "nmcli", "rdma link", "enp" };
    const macos_only = [_][]const u8{ "networksetup", "system_profiler", "SPThunderbolt", "bridge0", "ifconfig" };
    const win_only = [_][]const u8{ "Get-NetAdapter", "Enable-NetAdapter", "Get-NetIPAddress" };

    for (all_issues) |issue| {
        const mac_hint = try rc.formatRemediation(a, .macos, issue, "en5", "en6", 4096, .usb4);
        defer a.free(mac_hint);
        for (linux_only) |bad| try t.expect(std.mem.indexOf(u8, mac_hint, bad) == null);
        for (win_only) |bad| try t.expect(std.mem.indexOf(u8, mac_hint, bad) == null);

        const lin_hint = try rc.formatRemediation(a, .linux, issue, "enp195s0u1", "enp196s0u1", 4096, .usb4);
        defer a.free(lin_hint);
        for (macos_only) |bad| try t.expect(std.mem.indexOf(u8, lin_hint, bad) == null);
        for (win_only) |bad| try t.expect(std.mem.indexOf(u8, lin_hint, bad) == null);

        const win_hint = try rc.formatRemediation(a, .windows, issue, "Ethernet 2", "USB4 Link #2", 4096, .rdma);
        defer a.free(win_hint);
        for (linux_only) |bad| try t.expect(std.mem.indexOf(u8, win_hint, bad) == null);
        for (macos_only) |bad| try t.expect(std.mem.indexOf(u8, win_hint, bad) == null);
    }

    const unsafe_unix = [_][]const u8{ "en5; id", "en5$(whoami)", "en5' && id", "en5\nid", "en5 | cat" };
    for (unsafe_unix) |bad| {
        const m = try rc.formatRemediation(a, .macos, .admin_down, bad, null, 4096, .usb4);
        defer a.free(m);
        try t.expect(std.mem.indexOf(u8, m, bad) == null);
        try t.expect(std.mem.indexOf(u8, m, "networksetup -listallhardwareports") != null);

        const l = try rc.formatRemediation(a, .linux, .admin_down, bad, null, 4096, .usb4);
        defer a.free(l);
        try t.expect(std.mem.indexOf(u8, l, bad) == null);
        try t.expect(std.mem.indexOf(u8, l, "ip -br link") != null);
    }

    const win_quoted = try rc.formatRemediation(a, .windows, .admin_down, "Bob's $(NIC) #2", null, 4096, .usb4);
    defer a.free(win_quoted);
    try t.expect(std.mem.indexOf(u8, win_quoted, "'Bob''s $(NIC) #2'") != null);

    const win_ctrl = try rc.formatRemediation(a, .windows, .admin_down, "Ethernet\n2", null, 4096, .usb4);
    defer a.free(win_ctrl);
    try t.expect(std.mem.indexOf(u8, win_ctrl, "Ethernet\n2") == null);
    try t.expect(std.mem.indexOf(u8, win_ctrl, "Get-NetAdapter") != null);
    const bad_det = try rc.formatRemediation(a, .linux, .interface_renamed, "enp1s0", "enp2s0$(id)", 4096, .usb4);
    defer a.free(bad_det);
    try t.expect(std.mem.indexOf(u8, bad_det, "enp2s0") == null);
    try t.expect(std.mem.indexOf(u8, bad_det, "ip -br link") != null);

    var lin_p = try rc.ReconnectPlanner.init(a, .linux, .{});
    defer lin_p.deinit();
    try t.expectError(error.InvalidInterfaceName, lin_p.evaluate(&.{}, .{ .expected_iface = "enp1s0; id", .peer_ip = "169.254.42.2" }));

    var win_p = try rc.ReconnectPlanner.init(a, .windows, .{});
    defer win_p.deinit();
    const win_ifaces = [_]rc.InterfaceState{.{ .name = "Ethernet 2", .transport = .usb4, .ip = "169.254.42.1", .mtu = 1500 }};
    var w_ok = try win_p.evaluate(&win_ifaces, .{ .expected_iface = "Ethernet 2", .transport = .usb4, .peer_ip = "169.254.42.2", .peer_mtu = 1500 });
    defer w_ok.deinit(a);
    try t.expectEqual(rc.DecisionKind.ready, w_ok.action);
}

test "renderDecisionJson and renderDecisionText emit valid structured diagnostics" {
    const a = t.allocator;
    var planner = try rc.ReconnectPlanner.init(a, .macos, .{});
    defer planner.deinit();
    const ifaces = [_]rc.InterfaceState{.{ .name = "bridge0", .transport = .usb4, .ip = "169.254.10.1", .mtu = 1500 }};
    var dec = try planner.evaluate(&ifaces, .{ .expected_iface = "bridge0", .transport = .usb4, .peer_ip = "169.254.10.2", .peer_mtu = 1500, .peer_reachable = false });
    defer dec.deinit(a);
    try t.expectEqual(rc.DecisionKind.retry_wait, dec.action);
    var json_out: std.Io.Writer.Allocating = .init(a);
    defer json_out.deinit();
    try rc.renderDecisionJson(&dec, &json_out.writer);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, json_out.written(), .{});
    defer parsed.deinit();
    try t.expectEqualStrings("retry_wait", parsed.value.object.get("action").?.string);
    var txt_out: std.Io.Writer.Allocating = .init(a);
    defer txt_out.deinit();
    try rc.renderDecisionText(&dec, &txt_out.writer);
    try t.expect(std.mem.indexOf(u8, txt_out.written(), "action: retry_wait") != null);
}
