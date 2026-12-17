const std = @import("std");
const envelope = @import("envelope.zig");

pub const Capabilities = struct {
    node_id: u64,
    prefill_tflops: f64,
    decode_gbps: f64,
    free_vram_bytes: u64,
    link_gbps: f64,
};

pub const Demand = struct {
    prefill_flops: f64,
    decode_bytes: u64,
    weight_bytes: u64,
    kv_bytes: u64,
};

pub const Plan = struct { prefill_id: u64, decode_id: u64, estimated_seconds: f64 };

fn positive(value: f64) !f64 {
    if (!std.math.isFinite(value) or value <= 0) return error.InvalidMeasurement;
    return value;
}

fn rate(value: f64, scale: f64) !f64 {
    const result = try positive(value) * scale;
    if (!std.math.isFinite(result)) return error.Overflow;
    return result;
}

/// Minimize measured prefill, transfer and decode time, breaking exact ties by stable node IDs.
pub fn plan(nodes: []const Capabilities, demand: Demand) !Plan {
    _ = try positive(demand.prefill_flops);
    if (demand.decode_bytes == 0 or demand.kv_bytes == 0) return error.InvalidDemand;
    const memory = try std.math.add(u64, demand.weight_bytes, demand.kv_bytes);
    const bits = try std.math.mul(u64, demand.kv_bytes, 8);
    for (nodes, 0..) |node, i| {
        _ = try rate(node.prefill_tflops, 1e12);
        _ = try rate(node.decode_gbps, 1e9);
        _ = try rate(node.link_gbps, 1e9);
        for (nodes[0..i]) |other| if (node.node_id == other.node_id) return error.DuplicateNode;
    }
    var best: ?Plan = null;
    for (nodes) |prefill| {
        if (prefill.free_vram_bytes < memory) continue;
        for (nodes) |decode| {
            if (decode.node_id == prefill.node_id or decode.free_vram_bytes < memory) continue;
            const seconds = demand.prefill_flops / try rate(prefill.prefill_tflops, 1e12) +
                @as(f64, @floatFromInt(demand.decode_bytes)) / try rate(decode.decode_gbps, 1e9) +
                @as(f64, @floatFromInt(bits)) / try rate(@min(prefill.link_gbps, decode.link_gbps), 1e9);
            if (!std.math.isFinite(seconds) or seconds <= 0) return error.Overflow;
            const candidate: Plan = .{
                .prefill_id = prefill.node_id,
                .decode_id = decode.node_id,
                .estimated_seconds = seconds,
            };
            if (best) |current| {
                if (seconds > current.estimated_seconds) continue;
                if (seconds == current.estimated_seconds and
                    (candidate.prefill_id > current.prefill_id or
                        (candidate.prefill_id == current.prefill_id and candidate.decode_id >= current.decode_id)))
                    continue;
            }
            best = candidate;
        }
    }
    return best orelse error.NoPlacement;
}

pub const State = enum { connected, degraded, reconnecting, failed_closed };
pub const Execution = enum { peer, local };
pub const Backoff = struct { initial_ms: u64 = 10, max_ms: u64 = 1000, max_attempts: u32 = 8 };
pub const Retry = struct { epoch: u64, attempt: u32, delay_ms: u64, at_ms: u64 };

/// The owner serializes events and supplies a durably monotonic, mutually agreed session epoch.
pub const MeshLink = struct {
    state: State = .connected,
    epoch: u64,
    policy: Backoff,
    attempts: u32 = 0,
    retry: ?Retry = null,
    delay_ms: u64,

    pub fn init(epoch: u64, policy: Backoff) !MeshLink {
        if (epoch == 0) return error.StaleEpoch;
        if (policy.initial_ms == 0 or policy.max_ms < policy.initial_ms or policy.max_attempts == 0)
            return error.InvalidBackoff;
        return .{ .epoch = epoch, .policy = policy, .delay_ms = policy.initial_ms };
    }

    pub fn execution(self: *const MeshLink) Execution {
        return if (self.state == .connected) .peer else .local;
    }

    pub fn acceptFrame(self: *const MeshLink, epoch: u64) !void {
        if (epoch != self.epoch) return error.StaleEpoch;
        if (self.state != .connected) return error.LinkUnavailable;
    }

    pub fn beginTransfer(self: *const MeshLink, table: *envelope.TransferPinTable, page_id: u64) !envelope.LeaseGuard {
        try self.acceptFrame(self.epoch);
        return table.beginTransfer(page_id, self.epoch);
    }

    pub fn receive(self: *const MeshLink, allocator: std.mem.Allocator, wire: []const u8, expected: envelope.Header) !envelope.ReceivedPage {
        try self.acceptFrame(self.epoch);
        return envelope.receive(allocator, wire, expected, self.epoch);
    }

    /// Dropping or sleeping fences the old session immediately; it never releases transfer leases.
    pub fn drop(self: *MeshLink) !void {
        if (self.state != .connected) return;
        self.state = .degraded;
        self.epoch = std.math.add(u64, self.epoch, 1) catch {
            self.state = .failed_closed;
            return error.Overflow;
        };
        self.attempts = 0;
        self.retry = null;
        self.delay_ms = self.policy.initial_ms;
    }

    pub fn peerReboot(self: *MeshLink, new_epoch: u64) !void {
        if (self.state == .failed_closed) return error.LinkUnavailable;
        if (new_epoch <= self.epoch) return error.StaleEpoch;
        self.epoch = new_epoch;
        self.state = .degraded;
        self.attempts = 0;
        self.retry = null;
        self.delay_ms = self.policy.initial_ms;
    }

    /// Calling again after a deadline records a failed attempt and schedules the next bounded delay.
    pub fn scheduleReconnect(self: *MeshLink, now_ms: u64) !Retry {
        if (self.state != .degraded and self.state != .reconnecting) return error.LinkUnavailable;
        if (self.retry) |pending| if (now_ms < pending.at_ms) return error.BackoffPending;
        if (self.attempts == self.policy.max_attempts) {
            self.state = .failed_closed;
            self.retry = null;
            return error.RetryExhausted;
        }
        const deadline = std.math.add(u64, now_ms, self.delay_ms) catch {
            self.state = .failed_closed;
            self.retry = null;
            return error.Overflow;
        };
        self.attempts += 1;
        const ticket: Retry = .{
            .epoch = self.epoch,
            .attempt = self.attempts,
            .delay_ms = self.delay_ms,
            .at_ms = deadline,
        };
        self.retry = ticket;
        self.state = .reconnecting;
        self.delay_ms = if (self.delay_ms > self.policy.max_ms / 2) self.policy.max_ms else self.delay_ms * 2;
        return ticket;
    }

    /// A matching handshake may restore peer execution only for the current retry and fenced epoch.
    pub fn recover(self: *MeshLink, ticket: Retry, peer_epoch: u64, now_ms: u64) !void {
        if (ticket.epoch != self.epoch or peer_epoch != self.epoch) return error.StaleEpoch;
        if (self.state != .reconnecting) return error.LinkUnavailable;
        const pending = self.retry orelse return error.LinkUnavailable;
        if (!std.meta.eql(ticket, pending)) return error.StaleAttempt;
        if (now_ms < pending.at_ms) return error.BackoffPending;
        self.state = .connected;
        self.retry = null;
        self.attempts = 0;
        self.delay_ms = self.policy.initial_ms;
    }
};
