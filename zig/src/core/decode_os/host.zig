//! The host's side of one stream: open, arm a launch, drain its ring, settle it, and arm again until it ends.
const std = @import("std");
const cb = @import("control_block.zig");
const ring = @import("ring.zig");
const tree_round = @import("../tree_round.zig");

pub const Options = struct {
    /// Device addresses of the ring and the KV page table, which the host only passes on.
    ring_address: u64,
    table_address: u64,
    seed: u64 = 0,
    vocab: u32,
    page_rows: u32,
    budget: u32,
    burst_rounds: u32,
    window: u32 = 1,
    stops: []const u32 = &.{},
    /// Rows already cached, and the token after them that the first round consumes.
    kv_rows: u32,
    pending: u32,
};

/// Where a completed launch left the stream: all a host loop needs to carry on from it.
pub const Settled = struct {
    phase: cb.Phase,
    fault: cb.Fault,
    kv_rows: u32,
    draw_at: u64,
    pending: u32,
    emitted: u32,
    /// Drafted rounds thrown away because a row went nonfinite.
    retries: u32,
};

/// One thread drives a stream; `requestYield` and `cancel` may come from any other.
pub const Stream = struct {
    block: *cb.DecodeControlBlock,
    words: []u32,
    stage: enum { ready, launched, over } = .ready,
    launch: u24 = 0,
    delivered: u32 = 0,
    end: ?cb.Phase = null,

    pub fn open(block: *cb.DecodeControlBlock, words: []u32, o: Options) !Stream {
        if (words.len < 2 or words.len > cb.max_slots or !std.math.isPowerOfTwo(words.len)) return error.BadRingSize;
        if (o.vocab == 0 or o.vocab > cb.max_vocab) return error.BadVocab;
        if (o.pending >= o.vocab) return error.BadPendingToken;
        if (o.page_rows == 0) return error.BadPageRows;
        if (o.budget == 0 or o.burst_rounds == 0) return error.NothingToDecode;
        if (o.window == 0 or o.window > tree_round.max_rows) return error.BadWindow;
        if (o.stops.len > cb.max_stops) return error.TooManyStops;
        for (o.stops) |id| if (id >= o.vocab) return error.BadStopToken;
        block.* = .{
            .setup = .{
                .ring = o.ring_address,
                .kv_table = o.table_address,
                .seed = o.seed,
                .ring_slots = @intCast(words.len),
                .vocab = o.vocab,
                .page_rows = o.page_rows,
                .budget = o.budget,
                .burst_rounds = o.burst_rounds,
                .window = o.window,
                .stop_count = @intCast(o.stops.len),
            },
            .device = .{ .draw_at = @as(u64, o.kv_rows) + 1, .kv_rows = o.kv_rows, .pending = o.pending },
        };
        @memcpy(block.setup.stops[0..o.stops.len], o.stops);
        @memset(words, 0);
        return .{ .block = block, .words = words };
    }

    /// Starts a launch over the table's first `kv_pages` entries. Every round encoded for it carries this id.
    pub fn arm(self: *Stream, kv_pages: u32) !u24 {
        switch (self.stage) {
            .ready => {},
            .launched => return error.LaunchNotSettled,
            .over => return error.StreamOver,
        }
        const block = self.block;
        if (@atomicLoad(u32, &block.host.cancel, .acquire) != 0) return error.Cancelled;
        if (kv_pages < block.setup.kv_pages) return error.PagesTakenBack;
        const rows = @as(u64, kv_pages) * block.setup.page_rows;
        if (rows > std.math.maxInt(u32)) return error.TooManyPages;
        if (rows <= block.device.kv_rows) return error.NoKvRoom;
        const launch = std.math.add(u24, self.launch, 1) catch return error.TooManyLaunches;
        block.setup.kv_pages = kv_pages;
        block.device.rounds = 0;
        @atomicStore(u32, &block.host.yield, 0, .release);
        @atomicStore(u32, &block.device.state, cb.stateWord(launch, .running), .release);
        self.stage = .launched;
        self.launch = launch;
        self.end = null;
        return launch;
    }

    /// Copies out what has landed, while the launch runs or after it; the launch's `end` repeats once reached.
    pub fn drain(self: *Stream, out: []u32) !ring.Drained {
        if (self.end != null) return .{ .tokens = out[0..0], .end = self.end };
        const consumer: ring.Consumer = .{ .words = self.words, .tail = &self.block.host.tail };
        const got = try consumer.drain(out);
        for (got.tokens) |id| if (id >= self.block.setup.vocab) return error.BadRingRecord;
        self.delivered += @intCast(got.tokens.len);
        self.end = got.end;
        return got;
    }

    /// Closes a launch the backend has reported complete, once `drain` has returned its end.
    pub fn settle(self: *Stream) !Settled {
        if (self.stage != .launched) return error.NothingLaunched;
        const end = self.end orelse return error.EndNotDrained;
        const device = &self.block.device;
        if (@atomicLoad(u32, &device.state, .acquire) != cb.stateWord(self.launch, end)) return error.BlockDisagrees;
        if (device.head != self.block.host.tail or device.emitted != self.delivered) return error.BlockDisagrees;
        if (device.draw_at != @as(u64, device.kv_rows) + 1) return error.BlockDisagrees;
        const fault = std.enums.fromInt(cb.Fault, device.fault) orelse return error.BlockDisagrees;
        if ((fault != .none) != (end == .fault)) return error.BlockDisagrees;
        self.stage = if (end.resumable()) .ready else .over;
        return .{
            .phase = end,
            .fault = fault,
            .kv_rows = device.kv_rows,
            .draw_at = device.draw_at,
            .pending = device.pending,
            .emitted = device.emitted,
            .retries = device.retries,
        };
    }

    /// Halts the running launch at its next gate. Between launches there is nothing to yield, so `arm` drops it.
    pub fn requestYield(self: *Stream) void {
        @atomicStore(u32, &self.block.host.yield, 1, .release);
    }

    /// Ends the stream at its next gate, or makes the next `arm` return `error.Cancelled`; it is never dropped.
    pub fn cancel(self: *Stream) void {
        @atomicStore(u32, &self.block.host.cancel, 1, .release);
    }
};
