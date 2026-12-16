//! Thunderbolt, USB4, and RDMA link validation and reboot-recovery planner.
const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;

pub const HostOs = enum {
    macos,
    linux,
    windows,

    pub fn current() HostOs {
        return switch (builtin.os.tag) {
            .macos => .macos,
            .windows => .windows,
            else => .linux,
        };
    }
};

pub const LinkTransport = enum {
    usb4,
    rdma,
    tcp,

    pub fn recommendedMinMtu(self: LinkTransport) u32 {
        return switch (self) {
            .rdma => 4096,
            .usb4, .tcp => 1500,
        };
    }
};

pub fn isValidPosixIface(s: []const u8) bool {
    if (s.len == 0 or s.len > 32 or !std.ascii.isAlphabetic(s[0])) return false;
    for (s) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.' or ch == ':')) return false;
    return true;
}

pub fn isValidWindowsAdapter(s: []const u8) bool {
    if (s.len == 0 or s.len > 64) return false;
    var non_space = false;
    for (s) |ch| {
        if (ch < 0x20 or ch == 0x7f) return false;
        if (ch != ' ') non_space = true;
    }
    return non_space;
}

pub fn isValidIfaceForOs(os: HostOs, s: []const u8) bool {
    return switch (os) {
        .windows => isValidWindowsAdapter(s),
        .macos, .linux => isValidPosixIface(s),
    };
}

fn quotePowerShell(a: Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '\'');
    for (raw) |ch| {
        if (ch == '\'') try out.appendSlice(a, "''") else try out.append(a, ch);
    }
    try out.append(a, '\'');
    return out.toOwnedSlice(a);
}

fn parseIpv4(raw: []const u8) ?[4]u8 {
    if (raw.len < 7 or raw.len > 15) return null;
    var out: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, raw, '.');
    var idx: usize = 0;
    while (it.next()) |part| {
        if (idx >= 4 or part.len == 0 or part.len > 3) return null;
        if (part.len > 1 and part[0] == '0') return null;
        var val: u16 = 0;
        for (part) |ch| {
            if (!std.ascii.isDigit(ch)) return null;
            val = val * 10 + (ch - '0');
        }
        if (val > 255) return null;
        out[idx] = @intCast(val);
        idx += 1;
    }
    return if (idx == 4) out else null;
}

fn parseHexGroup(part: []const u8) ?u16 {
    if (part.len == 0 or part.len > 4) return null;
    var val: u16 = 0;
    for (part) |ch| {
        const d: u16 = if (ch >= '0' and ch <= '9')
            ch - '0'
        else if (ch >= 'a' and ch <= 'f')
            ch - 'a' + 10
        else if (ch >= 'A' and ch <= 'F')
            ch - 'A' + 10
        else
            return null;
        val = (val << 4) | d;
    }
    return val;
}

fn parseIpv6Half(slice: []const u8, groups: *[8]u16, allow_v4: bool) ?usize {
    if (slice.len == 0) return 0;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, slice, ':');
    while (it.next()) |part| {
        if (part.len == 0) return null;
        if (allow_v4 and std.mem.indexOfScalar(u8, part, '.') != null) {
            if (it.peek() != null or count + 2 > 8) return null;
            const v4 = parseIpv4(part) orelse return null;
            groups[count] = (@as(u16, v4[0]) << 8) | v4[1];
            groups[count + 1] = (@as(u16, v4[2]) << 8) | v4[3];
            return count + 2;
        }
        if (count >= 8) return null;
        groups[count] = parseHexGroup(part) orelse return null;
        count += 1;
    }
    return count;
}

fn parseIpv6(raw: []const u8) ?[16]u8 {
    if (raw.len < 2 or raw.len > 45) return null;
    if (std.mem.indexOfScalar(u8, raw, '%') != null) return null;
    var left: [8]u16 = @splat(0);
    var right: [8]u16 = @splat(0);
    var full: [8]u16 = @splat(0);
    if (std.mem.indexOf(u8, raw, "::")) |sep| {
        if (std.mem.indexOf(u8, raw[sep + 2 ..], "::") != null) return null;
        const ln = parseIpv6Half(raw[0..sep], &left, false) orelse return null;
        const rn = parseIpv6Half(raw[sep + 2 ..], &right, true) orelse return null;
        if (ln + rn >= 8) return null;
        for (0..ln) |i| full[i] = left[i];
        for (0..rn) |i| full[8 - rn + i] = right[i];
    } else {
        if ((parseIpv6Half(raw, &full, true) orelse return null) != 8) return null;
    }
    var out: [16]u8 = undefined;
    for (0..8) |i| std.mem.writeInt(u16, out[i * 2 ..][0..2], full[i], .big);
    return out;
}

pub const IpAddr = union(enum) {
    ipv4: [4]u8,
    ipv6: [16]u8,

    pub fn parse(raw: []const u8) !IpAddr {
        if (raw.len == 0) return error.InvalidAddress;
        for (raw) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidAddress;
        const trimmed = if (raw.len >= 2 and raw[0] == '[' and raw[raw.len - 1] == ']') raw[1 .. raw.len - 1] else raw;
        if (parseIpv4(trimmed)) |v4| return .{ .ipv4 = v4 };
        if (parseIpv6(trimmed)) |v6| return .{ .ipv6 = v6 };
        return error.InvalidAddress;
    }

    pub fn isLinkLocal(self: IpAddr) bool {
        return switch (self) {
            .ipv4 => |b| b[0] == 169 and b[1] == 254,
            .ipv6 => |b| b[0] == 0xfe and (b[1] & 0xc0) == 0x80,
        };
    }

    pub fn isUnspecified(self: IpAddr) bool {
        return switch (self) {
            .ipv4 => |b| std.mem.allEqual(u8, &b, 0),
            .ipv6 => |b| std.mem.allEqual(u8, &b, 0),
        };
    }

    pub fn eql(a: IpAddr, b: IpAddr) bool {
        return switch (a) {
            .ipv4 => |va| switch (b) {
                .ipv4 => |vb| std.mem.eql(u8, &va, &vb),
                .ipv6 => false,
            },
            .ipv6 => |va| switch (b) {
                .ipv6 => |vb| std.mem.eql(u8, &va, &vb),
                .ipv4 => false,
            },
        };
    }
};

fn prefixMatchBytes(a: []const u8, b: []const u8, bits: u8) bool {
    const full_bytes: usize = bits / 8;
    const rem_bits: u3 = @intCast(bits % 8);
    if (!std.mem.eql(u8, a[0..full_bytes], b[0..full_bytes])) return false;
    if (rem_bits == 0) return true;
    const mask: u8 = @as(u8, 0xff) << (@as(u3, 0) -% rem_bits);
    return (a[full_bytes] & mask) == (b[full_bytes] & mask);
}

pub fn sameSubnet(local: IpAddr, peer: IpAddr, prefix_len: u8) !bool {
    return switch (local) {
        .ipv4 => |va| switch (peer) {
            .ipv4 => |vb| {
                if (prefix_len == 0 or prefix_len > 32) return error.InvalidPrefixLength;
                return prefixMatchBytes(&va, &vb, prefix_len);
            },
            .ipv6 => error.AddressFamilyMismatch,
        },
        .ipv6 => |va| switch (peer) {
            .ipv6 => |vb| {
                if (prefix_len == 0 or prefix_len > 128) return error.InvalidPrefixLength;
                return prefixMatchBytes(&va, &vb, prefix_len);
            },
            .ipv4 => error.AddressFamilyMismatch,
        },
    };
}

pub const InterfaceState = struct {
    name: []const u8,
    hw_id: ?[]const u8 = null,
    transport: LinkTransport = .usb4,
    admin_up: bool = true,
    carrier_up: bool = true,
    ip: ?[]const u8 = null,
    prefix_len: ?u8 = null,
    mtu: u32 = 1500,
    rdma_hca_present: bool = false,
    rdma_port_active: bool = false,
    rdma_hca_name: ?[]const u8 = null,
};

pub const PeerExpectation = struct {
    expected_iface: []const u8,
    expected_hw_id: ?[]const u8 = null,
    transport: LinkTransport = .usb4,
    peer_ip: []const u8,
    peer_prefix_len: ?u8 = null,
    peer_mtu: ?u32 = 1500,
    min_mtu: ?u32 = null,
    require_mtu_exact: bool = true,
    require_rdma_hca: bool = false,
    peer_reachable: bool = true,
};

pub const IssueKind = enum {
    none,
    interface_missing,
    interface_renamed,
    interface_identity_mismatch,
    transport_mismatch,
    admin_down,
    carrier_down,
    missing_local_ip,
    invalid_address,
    address_family_mismatch,
    duplicate_ip,
    subnet_mismatch,
    mtu_below_minimum,
    peer_mtu_below_minimum,
    mtu_mismatch,
    rdma_hca_missing,
    rdma_port_initializing,
    peer_unreachable,

    pub fn isTransient(self: IssueKind) bool {
        return switch (self) {
            .carrier_down, .rdma_port_initializing, .peer_unreachable => true,
            else => false,
        };
    }
};

pub const BackoffConfig = struct {
    initial_ms: u64 = 250,
    max_ms: u64 = 15_000,
    max_attempts: u32 = 8,

    pub fn validate(self: BackoffConfig) !void {
        if (self.initial_ms == 0 or self.max_ms < self.initial_ms or self.max_attempts == 0) return error.InvalidBackoffConfig;
    }

    pub fn delayForAttempt(self: BackoffConfig, attempt: u32) ?u64 {
        if (self.initial_ms == 0 or self.max_ms < self.initial_ms or attempt >= self.max_attempts) return null;
        var delay = self.initial_ms;
        var step: u32 = 0;
        while (step < attempt and delay < self.max_ms) : (step += 1) delay = @min(self.max_ms, delay *| 2);
        return delay;
    }

    pub fn totalBudgetMs(self: BackoffConfig) u64 {
        var total: u64 = 0;
        var i: u32 = 0;
        while (i < self.max_attempts) : (i += 1) {
            const d = self.delayForAttempt(i) orelse break;
            total +|= d;
        }
        return total;
    }

    pub fn buildSchedule(self: BackoffConfig, a: Allocator) ![]u64 {
        try self.validate();
        const out = try a.alloc(u64, self.max_attempts);
        for (0..self.max_attempts) |i| out[i] = self.delayForAttempt(@intCast(i)).?;
        return out;
    }
};

pub const DecisionKind = enum { ready, retry_wait, fail_fast, exhausted };

pub const PlanDecision = struct {
    action: DecisionKind,
    issue: IssueKind,
    attempt: u32,
    delay_ms: ?u64,
    detected_iface: ?[]u8 = null,
    summary: []u8,
    remediation: []u8,

    pub fn deinit(self: *PlanDecision, a: Allocator) void {
        if (self.detected_iface) |s| a.free(s);
        a.free(self.summary);
        a.free(self.remediation);
    }
};

pub const HistoryEntry = struct { attempt: u32, action: DecisionKind, issue: IssueKind, delay_ms: ?u64 };

fn sharesPeerSubnet(it: InterfaceState, peer: PeerExpectation) bool {
    const raw = it.ip orelse return false;
    const local_ip = IpAddr.parse(raw) catch return false;
    const peer_ip = IpAddr.parse(peer.peer_ip) catch return false;
    const def: u8 = if (local_ip == .ipv4) 24 else 64;
    const prefix = it.prefix_len orelse peer.peer_prefix_len orelse def;
    return sameSubnet(local_ip, peer_ip, prefix) catch false;
}

fn findHeuristicRename(os: HostOs, interfaces: []const InterfaceState, peer: PeerExpectation) ?[]const u8 {
    var match: ?[]const u8 = null;
    var count: usize = 0;
    var subnet_match: ?[]const u8 = null;
    var subnet_count: usize = 0;
    for (interfaces) |it| {
        if (it.transport != peer.transport or std.mem.eql(u8, it.name, peer.expected_iface) or !isValidIfaceForOs(os, it.name)) continue;
        match = it.name;
        count += 1;
        if (sharesPeerSubnet(it, peer)) {
            subnet_match = it.name;
            subnet_count += 1;
        }
    }
    if (count == 1) return match;
    if (subnet_count == 1) return subnet_match;
    return null;
}

const Diagnosis = struct { issue: IssueKind, detected_iface: ?[]const u8 = null, target_mtu: u32 };

fn resolveInterface(os: HostOs, interfaces: []const InterfaceState, peer: PeerExpectation, target_mtu: u32) union(enum) { ok: InterfaceState, fail: Diagnosis } {
    var by_name: ?InterfaceState = null;
    for (interfaces) |it| {
        if (std.mem.eql(u8, it.name, peer.expected_iface)) {
            by_name = it;
            break;
        }
    }
    if (peer.expected_hw_id) |want_hw| {
        var hw_match: ?InterfaceState = null;
        var hw_count: usize = 0;
        for (interfaces) |it| {
            if (it.hw_id) |hw| {
                if (std.ascii.eqlIgnoreCase(hw, want_hw)) {
                    hw_match = it;
                    hw_count += 1;
                }
            }
        }
        if (hw_count > 1) return .{ .fail = .{ .issue = .interface_missing, .target_mtu = target_mtu } };
        if (hw_match) |it| {
            if (it.transport != peer.transport) return .{ .fail = .{ .issue = .transport_mismatch, .target_mtu = target_mtu } };
            if (!std.mem.eql(u8, it.name, peer.expected_iface)) {
                const cand = if (isValidIfaceForOs(os, it.name)) it.name else null;
                return .{ .fail = .{ .issue = .interface_renamed, .detected_iface = cand, .target_mtu = target_mtu } };
            }
            return .{ .ok = it };
        }
        if (by_name != null) return .{ .fail = .{ .issue = .interface_identity_mismatch, .target_mtu = target_mtu } };
        return .{ .fail = .{ .issue = .interface_missing, .target_mtu = target_mtu } };
    }
    if (by_name) |it| {
        if (it.transport != peer.transport) return .{ .fail = .{ .issue = .transport_mismatch, .target_mtu = target_mtu } };
        return .{ .ok = it };
    }
    if (findHeuristicRename(os, interfaces, peer)) |cand| {
        return .{ .fail = .{ .issue = .interface_renamed, .detected_iface = cand, .target_mtu = target_mtu } };
    }
    return .{ .fail = .{ .issue = .interface_missing, .target_mtu = target_mtu } };
}

fn diagnose(os: HostOs, interfaces: []const InterfaceState, peer: PeerExpectation) Diagnosis {
    const min_mtu = peer.min_mtu orelse peer.transport.recommendedMinMtu();
    const target_mtu = if (peer.peer_mtu) |pm| @max(min_mtu, pm) else min_mtu;
    const need_rdma = peer.require_rdma_hca or peer.transport == .rdma;
    const iface = switch (resolveInterface(os, interfaces, peer, target_mtu)) {
        .ok => |it| it,
        .fail => |d| return d,
    };
    if (!iface.admin_up) return .{ .issue = .admin_down, .target_mtu = target_mtu };
    if (!iface.carrier_up) return .{ .issue = .carrier_down, .target_mtu = target_mtu };
    if (need_rdma and !iface.rdma_hca_present) return .{ .issue = .rdma_hca_missing, .target_mtu = target_mtu };
    const local_ip_raw = iface.ip orelse return .{ .issue = .missing_local_ip, .target_mtu = target_mtu };
    if (local_ip_raw.len == 0) return .{ .issue = .missing_local_ip, .target_mtu = target_mtu };
    const local_ip = IpAddr.parse(local_ip_raw) catch return .{ .issue = .invalid_address, .target_mtu = target_mtu };
    const peer_ip = IpAddr.parse(peer.peer_ip) catch return .{ .issue = .invalid_address, .target_mtu = target_mtu };
    if (local_ip.isUnspecified() or peer_ip.isUnspecified()) return .{ .issue = .invalid_address, .target_mtu = target_mtu };
    if (std.meta.activeTag(local_ip) != std.meta.activeTag(peer_ip)) return .{ .issue = .address_family_mismatch, .target_mtu = target_mtu };
    if (local_ip.eql(peer_ip)) return .{ .issue = .duplicate_ip, .target_mtu = target_mtu };
    if (iface.prefix_len != null and peer.peer_prefix_len != null and iface.prefix_len.? != peer.peer_prefix_len.?) {
        return .{ .issue = .subnet_mismatch, .target_mtu = target_mtu };
    }
    const prefix = iface.prefix_len orelse peer.peer_prefix_len orelse if (local_ip == .ipv4) @as(u8, 24) else @as(u8, 64);
    const matched = sameSubnet(local_ip, peer_ip, prefix) catch return .{ .issue = .subnet_mismatch, .target_mtu = target_mtu };
    if (!matched) return .{ .issue = .subnet_mismatch, .target_mtu = target_mtu };
    if (iface.mtu < min_mtu) return .{ .issue = .mtu_below_minimum, .target_mtu = target_mtu };
    if (peer.peer_mtu) |pm| {
        if (pm < min_mtu) return .{ .issue = .peer_mtu_below_minimum, .target_mtu = min_mtu };
        if (peer.require_mtu_exact and iface.mtu != pm) return .{ .issue = .mtu_mismatch, .target_mtu = pm };
    }
    if (need_rdma and !iface.rdma_port_active) return .{ .issue = .rdma_port_initializing, .target_mtu = target_mtu };
    if (!peer.peer_reachable) return .{ .issue = .peer_unreachable, .target_mtu = target_mtu };
    return .{ .issue = .none, .target_mtu = target_mtu };
}

pub const ReconnectPlanner = struct {
    allocator: Allocator,
    os: HostOs,
    backoff: BackoffConfig,
    consecutive_retries: u32 = 0,
    history: std.ArrayList(HistoryEntry) = .empty,

    pub fn init(a: Allocator, os: HostOs, backoff: BackoffConfig) !ReconnectPlanner {
        try backoff.validate();
        return .{ .allocator = a, .os = os, .backoff = backoff };
    }

    pub fn deinit(self: *ReconnectPlanner) void {
        self.history.deinit(self.allocator);
    }

    pub fn reset(self: *ReconnectPlanner) void {
        self.consecutive_retries = 0;
    }

    pub fn evaluate(self: *ReconnectPlanner, interfaces: []const InterfaceState, peer: PeerExpectation) !PlanDecision {
        if (!isValidIfaceForOs(self.os, peer.expected_iface)) return error.InvalidInterfaceName;
        const diag = diagnose(self.os, interfaces, peer);
        const a = self.allocator;
        var action: DecisionKind = .ready;
        var attempt_num: u32 = self.consecutive_retries;
        var delay_ms: ?u64 = null;
        if (diag.issue == .none) {
            self.consecutive_retries = 0;
            attempt_num = 0;
            action = .ready;
        } else if (diag.issue.isTransient()) {
            if (self.backoff.delayForAttempt(self.consecutive_retries)) |d| {
                action = .retry_wait;
                delay_ms = d;
                attempt_num = self.consecutive_retries;
                self.consecutive_retries += 1;
            } else {
                action = .exhausted;
                attempt_num = self.consecutive_retries;
            }
        } else {
            action = .fail_fast;
            attempt_num = self.consecutive_retries;
        }
        const detected = if (diag.detected_iface) |name| try a.dupe(u8, name) else null;
        errdefer if (detected) |s| a.free(s);
        const summary = try formatSummary(a, action, diag.issue, peer.expected_iface, diag.detected_iface, delay_ms);
        errdefer a.free(summary);
        const remediation = try formatRemediation(a, self.os, diag.issue, peer.expected_iface, diag.detected_iface, diag.target_mtu, peer.transport);
        errdefer a.free(remediation);
        try self.history.append(a, .{ .attempt = attempt_num, .action = action, .issue = diag.issue, .delay_ms = delay_ms });
        return .{ .action = action, .issue = diag.issue, .attempt = attempt_num, .delay_ms = delay_ms, .detected_iface = detected, .summary = summary, .remediation = remediation };
    }
};

fn formatSummary(a: Allocator, action: DecisionKind, issue: IssueKind, expected_iface: []const u8, detected: ?[]const u8, delay_ms: ?u64) ![]u8 {
    return switch (action) {
        .ready => std.fmt.allocPrint(a, "link {s} healthy and peer reachable", .{expected_iface}),
        .retry_wait => std.fmt.allocPrint(a, "transient {s} on {s}; retry in {d} ms", .{ @tagName(issue), expected_iface, delay_ms.? }),
        .exhausted => std.fmt.allocPrint(a, "retry budget exhausted for {s} on {s}", .{ @tagName(issue), expected_iface }),
        .fail_fast => if (detected) |cand|
            std.fmt.allocPrint(a, "permanent {s}: {s} renamed to {s}", .{ @tagName(issue), expected_iface, cand })
        else
            std.fmt.allocPrint(a, "permanent {s} on {s}", .{ @tagName(issue), expected_iface }),
    };
}

pub fn formatRemediation(a: Allocator, os: HostOs, issue: IssueKind, expected_iface: []const u8, detected_iface: ?[]const u8, target_mtu: u32, transport: LinkTransport) ![]u8 {
    _ = transport;
    if (issue == .none) return a.dupe(u8, "no action required");
    const safe_exp = isValidIfaceForOs(os, expected_iface);
    const safe_det = if (detected_iface) |d| isValidIfaceForOs(os, d) else true;
    if (!safe_exp or !safe_det) {
        return switch (os) {
            .macos => a.dupe(u8, "unsupported interface name; inspect macOS ports manually via 'networksetup -listallhardwareports'"),
            .linux => a.dupe(u8, "unsupported interface name; inspect Linux links manually via 'ip -br link'"),
            .windows => a.dupe(u8, "unsupported adapter name; inspect adapters manually via 'Get-NetAdapter'"),
        };
    }
    return switch (os) {
        .macos => formatMacosHint(a, issue, expected_iface, detected_iface, target_mtu),
        .linux => formatLinuxHint(a, issue, expected_iface, detected_iface, target_mtu),
        .windows => formatWindowsHint(a, issue, expected_iface, detected_iface, target_mtu),
    };
}

fn formatMacosHint(a: Allocator, issue: IssueKind, iface: []const u8, detected: ?[]const u8, mtu: u32) ![]u8 {
    const det = detected orelse "en*";
    return switch (issue) {
        .none => a.dupe(u8, "no action required"),
        .interface_missing => std.fmt.allocPrint(a, "check Thunderbolt cable and verify bridge0 or en* with 'networksetup -listallhardwareports' and 'system_profiler SPThunderboltDataType' (expected '{s}')", .{iface}),
        .interface_renamed => std.fmt.allocPrint(a, "macOS interface '{s}' moved to '{s}' after reboot; verify via 'networksetup -listallhardwareports' and pass --iface '{s}'", .{ iface, det, det }),
        .interface_identity_mismatch => std.fmt.allocPrint(a, "macOS interface '{s}' no longer matches expected hardware identity; inspect 'networksetup -listallhardwareports' and 'ifconfig' before rejoining", .{iface}),
        .transport_mismatch => std.fmt.allocPrint(a, "macOS interface '{s}' does not match required transport; verify Thunderbolt/RDMA mapping via 'networksetup -listallhardwareports' and 'ibv_devinfo'", .{iface}),
        .admin_down => std.fmt.allocPrint(a, "enable macOS interface with: sudo ifconfig '{s}' up", .{iface}),
        .carrier_down => std.fmt.allocPrint(a, "waiting for Thunderbolt carrier on '{s}'; check cable seating or 'system_profiler SPThunderboltDataType'", .{iface}),
        .missing_local_ip, .invalid_address, .address_family_mismatch, .duplicate_ip, .subnet_mismatch => std.fmt.allocPrint(a, "inspect macOS address via: ifconfig '{s}' (align both Macs to one IPv4 /24 or IPv6 /64 subnet on bridge0/en*)", .{iface}),
        .mtu_below_minimum, .mtu_mismatch => std.fmt.allocPrint(a, "align local macOS MTU with: sudo ifconfig '{s}' mtu {d}", .{ iface, mtu }),
        .peer_mtu_below_minimum => std.fmt.allocPrint(a, "peer MTU is below minimum ({d}) while local '{s}' is adequate; raise MTU on the peer host to at least {d}", .{ mtu, iface, mtu }),
        .rdma_hca_missing => std.fmt.allocPrint(a, "check macOS RDMA verbs device (rdma_en*) with 'ibv_devinfo' and verify Thunderbolt RDMA is active for '{s}'", .{iface}),
        .rdma_port_initializing => std.fmt.allocPrint(a, "macOS RDMA verbs port for '{s}' is still activating; monitor state with 'ibv_devinfo'", .{iface}),
        .peer_unreachable => std.fmt.allocPrint(a, "link '{s}' is up but peer did not reply; confirm coordinator status and verify: ifconfig '{s}'", .{ iface, iface }),
    };
}

fn formatLinuxHint(a: Allocator, issue: IssueKind, iface: []const u8, detected: ?[]const u8, mtu: u32) ![]u8 {
    const det = detected orelse "enp*";
    return switch (issue) {
        .none => a.dupe(u8, "no action required"),
        .interface_missing => std.fmt.allocPrint(a, "verify USB4 cable, run 'sudo modprobe thunderbolt-net', and inspect 'boltctl list' and 'ip -br link' (expected '{s}')", .{iface}),
        .interface_renamed => std.fmt.allocPrint(a, "Linux interface '{s}' renamed to '{s}' after reboot; inspect 'ip -br link' and pass --iface '{s}'", .{ iface, det, det }),
        .interface_identity_mismatch => std.fmt.allocPrint(a, "Linux interface '{s}' no longer matches expected hardware identity; inspect 'ip -br link' and 'boltctl list' before rejoining", .{iface}),
        .transport_mismatch => std.fmt.allocPrint(a, "Linux interface '{s}' does not match required transport; verify link type with 'ip -br link' and 'rdma link show'", .{iface}),
        .admin_down => std.fmt.allocPrint(a, "bring up Linux link via: sudo ip link set dev '{s}' up", .{iface}),
        .carrier_down => std.fmt.allocPrint(a, "waiting for peer carrier on '{s}'; check USB4 authorization with 'boltctl list' and 'ip -br link'", .{iface}),
        .missing_local_ip, .invalid_address, .address_family_mismatch, .duplicate_ip, .subnet_mismatch => std.fmt.allocPrint(a, "inspect Linux link via: ip -br addr show dev '{s}' (align both nodes to one /24 or /64 subnet via 'nmcli' or 'ip addr')", .{iface}),
        .mtu_below_minimum, .mtu_mismatch => std.fmt.allocPrint(a, "align local Linux MTU via: sudo ip link set dev '{s}' mtu {d}", .{ iface, mtu }),
        .peer_mtu_below_minimum => std.fmt.allocPrint(a, "peer MTU is below minimum ({d}) while local '{s}' is adequate; raise MTU on the peer host to at least {d}", .{ mtu, iface, mtu }),
        .rdma_hca_missing => std.fmt.allocPrint(a, "verify Linux RDMA HCA via 'rdma link show' and 'ibv_devinfo' for '{s}'", .{iface}),
        .rdma_port_initializing => std.fmt.allocPrint(a, "Linux RDMA HCA port for '{s}' is still initializing; monitor via 'rdma link show' and 'ibv_devinfo'", .{iface}),
        .peer_unreachable => std.fmt.allocPrint(a, "link '{s}' is up but peer did not reply; confirm coordinator status and check: ip -br addr show dev '{s}'", .{ iface, iface }),
    };
}

fn formatWindowsHint(a: Allocator, issue: IssueKind, iface: []const u8, detected: ?[]const u8, mtu: u32) ![]u8 {
    const q_iface = try quotePowerShell(a, iface);
    defer a.free(q_iface);
    const q_det = if (detected) |d| try quotePowerShell(a, d) else try a.dupe(u8, "'Ethernet'");
    defer a.free(q_det);
    return switch (issue) {
        .none => a.dupe(u8, "no action required"),
        .interface_missing => std.fmt.allocPrint(a, "verify adapter {s} with Get-NetAdapter and check cabling", .{q_iface}),
        .interface_renamed => std.fmt.allocPrint(a, "adapter {s} renamed to {s} after reboot; inspect Get-NetAdapter and pass --iface {s}", .{ q_iface, q_det, q_det }),
        .interface_identity_mismatch => std.fmt.allocPrint(a, "adapter {s} no longer matches expected hardware identity; inspect Get-NetAdapter before rejoining", .{q_iface}),
        .transport_mismatch => std.fmt.allocPrint(a, "adapter {s} does not match required transport; verify with Get-NetAdapter and Get-NetAdapterRdma", .{q_iface}),
        .admin_down => std.fmt.allocPrint(a, "enable adapter with: Enable-NetAdapter -Name {s}", .{q_iface}),
        .carrier_down => std.fmt.allocPrint(a, "waiting for media carrier on {s}; inspect: Get-NetAdapter -Name {s}", .{ q_iface, q_iface }),
        .missing_local_ip, .invalid_address, .address_family_mismatch, .duplicate_ip, .subnet_mismatch => std.fmt.allocPrint(a, "inspect with: Get-NetIPAddress -InterfaceAlias {s} (align matching /24 or /64 subnet)", .{q_iface}),
        .mtu_below_minimum, .mtu_mismatch => std.fmt.allocPrint(a, "set local MTU to {d} on {s} via Set-NetAdapterAdvancedProperty", .{ mtu, q_iface }),
        .peer_mtu_below_minimum => std.fmt.allocPrint(a, "peer MTU is below minimum ({d}) while local {s} is adequate; raise MTU on the peer host to at least {d}", .{ mtu, q_iface, mtu }),
        .rdma_hca_missing => std.fmt.allocPrint(a, "verify RDMA adapter with Get-NetAdapterRdma for {s}", .{q_iface}),
        .rdma_port_initializing => std.fmt.allocPrint(a, "RDMA adapter {s} is initializing; monitor via Get-NetAdapterRdma", .{q_iface}),
        .peer_unreachable => std.fmt.allocPrint(a, "adapter {s} is up but peer did not reply; confirm coordinator status and Get-NetIPAddress", .{q_iface}),
    };
}

pub fn renderDecisionJson(decision: *const PlanDecision, w: *std.Io.Writer) !void {
    try std.json.Stringify.value(.{ .action = @tagName(decision.action), .issue = @tagName(decision.issue), .attempt = decision.attempt, .delay_ms = decision.delay_ms, .detected_iface = decision.detected_iface, .summary = decision.summary, .remediation = decision.remediation }, .{}, w);
    try w.writeByte('\n');
}

pub fn renderDecisionText(decision: *const PlanDecision, w: *std.Io.Writer) !void {
    try w.print("action: {s}\nissue: {s}\nsummary: {s}\n", .{ @tagName(decision.action), @tagName(decision.issue), decision.summary });
    if (decision.delay_ms) |d| try w.print("retry_after_ms: {d}\n", .{d});
    if (decision.detected_iface) |cand| try w.print("detected_iface: {s}\n", .{cand});
    try w.print("remediation: {s}\n", .{decision.remediation});
}
