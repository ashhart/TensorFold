//! Pure link-recovery identity, backoff, and quarantine state machine for fabric interconnects.
const std = @import("std");

/// Physical interconnect class enforced during reconnect validation.
pub const TransportKind = enum {
    usb4,
    thunderbolt_rdma,
    roce_rdma,
    tcp,

    /// Minimum safe MTU required for this transport class before resuming traffic.
    pub fn recommendedMinMtu(self: TransportKind) u32 {
        return switch (self) {
            .thunderbolt_rdma => 4096,
            .usb4, .tcp => 1500,
            .roce_rdma => 1024,
        };
    }
};

/// Peer link identity verified before admitting a reconnected fabric endpoint.
pub const EndpointIdentity = struct {
    iface: []const u8,
    transport: TransportKind,
    peer_id: u64,
    subnet_hash: u64,
    local_mtu: u32,
    peer_mtu: u32,
};

/// Specific validation failure returned when a candidate link fails identity, MTU, or communicator checks.
pub const IdentityRejection = enum {
    invalid_iface,
    iface_mismatch,
    transport_mismatch,
    peer_id_mismatch,
    subnet_mismatch,
    mtu_too_small,
    communicator_mismatch,
    stale_endpoint,
};

/// Deterministic bounded exponential backoff and flap-storm quarantine policy.
pub const BackoffPolicy = struct {
    initial_ms: u64 = 100,
    max_ms: u64 = 5_000,
    multiplier: u64 = 2,
    max_attempts_per_op: u32 = 4,
    max_flaps_in_window: u32 = 5,
    flap_window_ms: u64 = 30_000,
};

/// Operational health state of a monitored fabric link.
pub const LinkState = enum { healthy, degraded, reconnecting, quarantined };

/// Controls whether endpoint swaps occur only at collective boundaries or also on idle point-to-point calls.
pub const RecoveryMode = enum { boundary_only, point_to_point };

/// Counters recording link flaps, reconnect attempts, identity rejections, and quarantines.
pub const RecoveryStats = struct {
    flaps_detected: u64 = 0,
    reconnect_attempts: u64 = 0,
    reconnect_successes: u64 = 0,
    identity_rejections: u64 = 0,
    quarantined_events: u64 = 0,
    total_backoff_ms: u64 = 0,
};

/// Validates interface name syntax: 1..64 strict printable ASCII bytes (0x20..0x7e) with at least one non-space.
pub fn isValidIfaceName(name: []const u8) bool {
    if (name.len == 0 or name.len > 64) return false;
    var has_visible = false;
    for (name) |ch| {
        if (ch < 0x20 or ch > 0x7e) return false;
        if (ch != ' ') has_visible = true;
    }
    return has_visible;
}

/// Checks an observed reconnected endpoint against the expected interface, transport, peer, subnet, and MTU.
pub fn validateEndpointIdentity(expected: EndpointIdentity, observed: EndpointIdentity) ?IdentityRejection {
    if (!isValidIfaceName(observed.iface)) return .invalid_iface;
    if (!std.mem.eql(u8, observed.iface, expected.iface)) return .iface_mismatch;
    if (observed.transport != expected.transport) return .transport_mismatch;
    if (observed.peer_id != expected.peer_id) return .peer_id_mismatch;
    if (observed.subnet_hash != expected.subnet_hash) return .subnet_mismatch;
    const min_mtu = expected.transport.recommendedMinMtu();
    if (observed.local_mtu < min_mtu or observed.peer_mtu < min_mtu) return .mtu_too_small;
    if (observed.local_mtu < expected.local_mtu or observed.peer_mtu < expected.peer_mtu) return .mtu_too_small;
    return null;
}

const max_window_slots = 32;

/// Pure flap-window circuit breaker, backoff calculator, and endpoint-identity guard.
pub const Controller = struct {
    expected: EndpointIdentity,
    policy: BackoffPolicy,
    state: LinkState = .healthy,
    stats: RecoveryStats = .{},
    last_rejection: ?IdentityRejection = null,
    flap_times: [max_window_slots]u64 = @splat(0),
    flap_head: usize = 0,
    flap_count: usize = 0,

    /// Initializes a healthy controller pinned to `expected` peer identity and `policy`.
    pub fn init(expected: EndpointIdentity, policy: BackoffPolicy) Controller {
        return .{ .expected = expected, .policy = policy };
    }

    /// Computes capped exponential reconnect delay in milliseconds for 1-based `attempt`.
    pub fn computeBackoffMs(self: *const Controller, attempt: u32) u64 {
        const mult = @max(self.policy.multiplier, 1);
        var delay = self.policy.initial_ms;
        if (attempt > 1) {
            var step: u32 = 1;
            while (step < attempt) : (step += 1) {
                delay = std.math.mul(u64, delay, mult) catch self.policy.max_ms;
                if (delay >= self.policy.max_ms) {
                    delay = self.policy.max_ms;
                    break;
                }
            }
        }
        return @min(delay, self.policy.max_ms);
    }

    /// Records a transport flap at `now_ms`; returns false once the flap-storm circuit breaker quarantines.
    pub fn recordFlap(self: *Controller, now_ms: u64) bool {
        self.stats.flaps_detected += 1;
        if (self.state == .quarantined) return false;
        self.pruneWindow(now_ms);
        self.pushFlap(now_ms);
        if (self.flap_count >= self.policy.max_flaps_in_window) {
            self.state = .quarantined;
            self.stats.quarantined_events += 1;
            return false;
        }
        self.state = .reconnecting;
        return true;
    }

    /// Records an identity, communicator, or stale-endpoint rejection and quarantines the link.
    pub fn recordRejection(self: *Controller, why: IdentityRejection) void {
        self.last_rejection = why;
        self.stats.identity_rejections += 1;
        self.state = .quarantined;
        self.stats.quarantined_events += 1;
    }

    /// Marks the link healthy after both endpoint identity and communicator checks succeed.
    pub fn markReconnected(self: *Controller) void {
        self.state = .healthy;
        self.last_rejection = null;
        self.stats.reconnect_successes += 1;
    }

    /// Validates `observed` identity and transitions to healthy or quarantined accordingly.
    pub fn admitReconnect(self: *Controller, observed: EndpointIdentity) ?IdentityRejection {
        if (validateEndpointIdentity(self.expected, observed)) |why| {
            self.recordRejection(why);
            return why;
        }
        self.markReconnected();
        return null;
    }

    /// Clears quarantine and flap history after explicit operator intervention.
    pub fn resetQuarantine(self: *Controller) void {
        self.state = .healthy;
        self.flap_count = 0;
        self.flap_head = 0;
        self.last_rejection = null;
    }

    fn pruneWindow(self: *Controller, now_ms: u64) void {
        while (self.flap_count > 0) {
            const oldest = self.flap_times[self.flap_head];
            if (now_ms >= oldest and now_ms - oldest > self.policy.flap_window_ms) {
                self.flap_head = (self.flap_head + 1) % max_window_slots;
                self.flap_count -= 1;
            } else break;
        }
    }

    fn pushFlap(self: *Controller, now_ms: u64) void {
        if (self.flap_count == max_window_slots) {
            self.flap_head = (self.flap_head + 1) % max_window_slots;
            self.flap_count -= 1;
        }
        const tail = (self.flap_head + self.flap_count) % max_window_slots;
        self.flap_times[tail] = now_ms;
        self.flap_count += 1;
    }
};
