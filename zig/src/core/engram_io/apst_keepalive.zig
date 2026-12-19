const std = @import("std");

pub const probe_bytes = 4096;
pub const Config = struct { idle_threshold_ms: u64 = 25, max_backoff_ms: u64 = 1000, probe_offset: u64 = 0 };
pub const Probe = struct { id: u64, descriptor: usize, offset: u64, buffer: *align(probe_bytes) [probe_bytes]u8 };
pub const Poll = union(enum) { pending, read: usize, failed };
pub const SubmitError = error{ WouldBlock, Io };

// Callbacks must return immediately; successful submit borrows the buffer until a terminal poll result.
pub const ProbeBackend = struct {
    context: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        submit: *const fn (*anyopaque, Probe) SubmitError!void,
        poll: *const fn (*anyopaque, u64) Poll,
    };
};

pub const Event = enum { disabled, suppressed, waiting, submitted, pending, completed, backoff, busy };

// Keep this object and its descriptor stable while pending; requestStop then tick until quiescent before disposal.
pub const Governor = struct {
    config: Config,
    backend: ProbeBackend,
    descriptor: usize,
    buffer: [probe_bytes]u8 align(probe_bytes) = undefined,
    clock_ms: u64,
    last_activity_ms: u64,
    retry_at_ms: u64 = 0,
    backoff_ms: u64 = 0,
    probe_id: u64 = 0,
    pending: bool = false,
    stopped: bool = false,

    pub fn init(config: Config, backend: ProbeBackend, descriptor: usize, file_bytes: u64, now_ms: u64) !Governor {
        if (config.probe_offset % probe_bytes != 0 or config.probe_offset > file_bytes or
            file_bytes - config.probe_offset < probe_bytes) return error.InvalidProbeRegion;
        if (config.max_backoff_ms < @max(config.idle_threshold_ms, 1)) return error.InvalidBackoff;
        return .{
            .config = config,
            .backend = backend,
            .descriptor = descriptor,
            .clock_ms = now_ms,
            .last_activity_ms = now_ms,
        };
    }

    fn clock(self: *Governor, now_ms: u64) u64 {
        self.clock_ms = @max(now_ms, self.clock_ms);
        return self.clock_ms;
    }

    // Call on real Engram I/O as well as passing serving_busy to tick; successful reads reset error backoff.
    pub fn noteIo(self: *Governor, now_ms: u64) void {
        self.last_activity_ms = self.clock(now_ms);
        self.retry_at_ms = 0;
        self.backoff_ms = 0;
    }

    pub fn requestStop(self: *Governor) void {
        self.stopped = true;
    }

    pub fn quiescent(self: *const Governor) bool {
        return !self.pending;
    }

    fn failure(self: *Governor, now_ms: u64) Event {
        const base = @max(self.config.idle_threshold_ms, 1);
        self.backoff_ms = if (self.backoff_ms == 0) base else @min(self.backoff_ms *| 2, self.config.max_backoff_ms);
        self.retry_at_ms = now_ms +| self.backoff_ms;
        return .backoff;
    }

    // One poll or one submit per tick, without allocation, sleeping, waiting or synchronous file I/O.
    pub fn tick(self: *Governor, now_ms: u64, serving_busy: bool) Event {
        const now = self.clock(now_ms);
        if (serving_busy) self.last_activity_ms = now;
        if (self.pending) {
            switch (self.backend.vtable.poll(self.backend.context, self.probe_id)) {
                .pending => return .pending,
                .failed => {
                    self.pending = false;
                    return self.failure(now);
                },
                .read => |bytes| {
                    self.pending = false;
                    if (bytes != probe_bytes) return self.failure(now);
                    self.noteIo(now);
                    return .completed;
                },
            }
        }
        if (self.stopped or self.config.idle_threshold_ms == 0) return .disabled;
        if (serving_busy) return .suppressed;
        if (now < self.retry_at_ms) return .backoff;
        if (now - self.last_activity_ms < self.config.idle_threshold_ms) return .waiting;
        if (self.probe_id == std.math.maxInt(u64)) {
            self.stopped = true;
            return .disabled;
        }
        self.probe_id += 1;
        self.backend.vtable.submit(self.backend.context, .{
            .id = self.probe_id,
            .descriptor = self.descriptor,
            .offset = self.config.probe_offset,
            .buffer = &self.buffer,
        }) catch |err| {
            if (err == error.WouldBlock) {
                self.retry_at_ms = now +| @max(self.config.idle_threshold_ms, 1);
                return .busy;
            }
            return self.failure(now);
        };
        self.pending = true;
        return .submitted;
    }
};
