//! Shared constants and data types for the opt-in SiOQ-Switch multi-model scheduler.
const std = @import("std");

pub const stats_path = "/v1/sioq/switch/stats";
pub const config_path = "/v1/sioq/switch/config";
pub const cost_path = "/v1/sioq/switch/cost";
pub const prefetch_path = "/v1/switch/prefetch";

pub const max_models = 16;
pub const num_classes = 3;

pub const Policy = enum {
    bw_umb,
    sticky,
    fifo,

    pub fn parse(s: []const u8) ?Policy {
        if (std.mem.eql(u8, s, "bw_umb")) return .bw_umb;
        if (std.mem.eql(u8, s, "sticky")) return .sticky;
        if (std.mem.eql(u8, s, "fifo")) return .fifo;
        return null;
    }
};

pub const SlaClass = enum(u8) {
    interactive = 0,
    agent = 1,
    batch = 2,

    pub fn parse(raw: ?[]const u8) SlaClass {
        const s = raw orelse return .agent;
        if (std.ascii.eqlIgnoreCase(s, "interactive")) return .interactive;
        if (std.ascii.eqlIgnoreCase(s, "batch")) return .batch;
        return .agent;
    }

    pub fn value(self: SlaClass) f64 {
        return switch (self) {
            .interactive => 10.0,
            .agent => 6.0,
            .batch => 3.0,
        };
    }

    pub fn alpha(self: SlaClass) f64 {
        return switch (self) {
            .interactive => 30.0,
            .agent => 12.0,
            .batch => 4.0,
        };
    }

    pub fn deadlineS(self: SlaClass) f64 {
        return switch (self) {
            .interactive => 18.0,
            .agent => 45.0,
            .batch => 120.0,
        };
    }
};

pub const GateState = enum(u8) {
    open,
    draining_for_switch,
    switching,
};

pub const Timing = struct {
    stage_ms: u64 = 0,
    drain_ms: u64 = 0,
    unload_ms: u64 = 0,
    load_ms: u64 = 0,
    commit_ms: u64 = 0,
    total_ms: u64 = 0,
};

pub const SwitchReq = struct {
    model: []const u8,
};

pub const ParsedReq = union(enum) { ok: SwitchReq, bad: []const u8 };

pub const ModelSlot = struct {
    target: []u8,
    dir: []u8,
    alias: []u8,
    weight_bytes: u64 = 0,
    emp_service_s: [num_classes]f64 = .{ 2.0, 5.0, 8.0 },
    emp_prefill_tps: f64 = 2200.0,
    emp_decode_tps: f64 = 60.0,
    arrival_rate_ewma: f64 = 0.0,
    last_arrival_ns: i96 = 0,
    pinned: bool = false,
};

pub const Waiter = struct {
    model_idx: usize,
    sla: SlaClass,
    arrive_ns: i96,
    admitted_ns: i96 = 0,
    est_service_s: f64,
    est_prefill_s: f64 = 0.2,
    fifo_seq: u64 = 0,
    admitted: bool = false,
    failed: bool = false,
    cancelled_by_peer: bool = false,
    err_buf: [256]u8 = undefined,
    err_len: usize = 0,
    err_code: []const u8 = "model_switch_load_failed",
    cond: std.Io.Condition = .init,
    next: ?*Waiter = null,

    pub fn setErr(w: *Waiter, code: []const u8, msg: []const u8) void {
        w.err_code = code;
        const n = @min(msg.len, w.err_buf.len);
        @memcpy(w.err_buf[0..n], msg[0..n]);
        w.err_len = n;
    }

    pub fn errMsg(w: *const Waiter) []const u8 {
        return w.err_buf[0..w.err_len];
    }
};

pub const SwitchRecord = struct {
    from_idx: ?usize,
    to_idx: usize,
    timing: Timing,
};

pub const SwitchOutcome = struct {
    ok: bool = false,
    unloaded: bool = false,
    timing: Timing = .{},
    err_code: []const u8 = "",
    err_buf: [256]u8 = undefined,
    err_len: usize = 0,

    pub fn fail(unloaded: bool, code: []const u8, msg: []const u8) SwitchOutcome {
        var out: SwitchOutcome = .{ .ok = false, .unloaded = unloaded, .err_code = code };
        const n = @min(msg.len, out.err_buf.len);
        @memcpy(out.err_buf[0..n], msg[0..n]);
        out.err_len = n;
        return out;
    }

    pub fn errMsg(self: *const SwitchOutcome) []const u8 {
        return self.err_buf[0..self.err_len];
    }
};
