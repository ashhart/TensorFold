//! The 512 bytes one stream's host and its device rounds share; control_block.h declares them for shaders.
const std = @import("std");
const tree_round = @import("../tree_round.zig");

pub const abi_version: u32 = 1;
pub const block_bytes: u32 = 512;
pub const max_stops = 32;
pub const max_slots: u32 = 1 << 20;
pub const max_vocab: u32 = 1 << 24;

/// `burst_done` to `yielded` end a launch and the host may arm the next one; `eos` to `fault` end the stream.
pub const Phase = enum(u32) {
    idle = 0,
    running = 1,
    burst_done = 2,
    ring_full = 3,
    kv_full = 4,
    yielded = 5,
    eos = 16,
    length = 17,
    cancelled = 18,
    fault = 19,

    pub fn halted(p: Phase) bool {
        return p != .idle and p != .running;
    }

    pub fn resumable(p: Phase) bool {
        return switch (p) {
            .burst_done, .ring_full, .kv_full, .yielded => true,
            .idle, .running, .eos, .length, .cancelled, .fault => false,
        };
    }
};

/// `tree_round.Status` by value, then a verdict its decoder refuses.
pub const Fault = enum(u32) { none, nonfinite, bad_tree, bad_pick, bad_result };

/// The state word: the launch that owns the stream above its phase, so one store moves both.
pub fn stateWord(launch: u24, phase: Phase) u32 {
    return (@as(u32, launch) << 8) | @backingInt(phase);
}

/// Written by the host between launches; a running device only reads it.
pub const Setup = extern struct {
    abi: u32 = abi_version,
    bytes: u32 = block_bytes,
    /// Device address of the token ring, one u32 a slot.
    ring: u64,
    /// Device address of the active KV page table: u32 page ids, as `tf_page_offset` reads them.
    kv_table: u64,
    /// The sampler's key; a row draws at `Device.draw_at` plus its depth in the draft tree.
    seed: u64,
    ring_slots: u32,
    vocab: u32,
    page_rows: u32,
    /// Leading entries of `kv_table` this stream may write through; `arm` sets it and it never shrinks.
    kv_pages: u32 = 0,
    /// Tokens the whole stream may emit.
    budget: u32,
    /// Rounds after which a launch halts; the backend encodes at least this many.
    burst_rounds: u32,
    /// Most rows a round may verify, the pending token included.
    window: u32,
    stop_count: u32,
    reserved: [16]u32 = @splat(0),
    stops: [max_stops]u32 = @splat(tree_round.invalid_token),
};

pub const no_round = tree_round.Match{ .rows = 0, .vocab = 0, .budget = 0 };

/// Written by the device while a launch runs; the host reads it only after that launch has completed.
pub const Device = extern struct {
    state: u32 = stateWord(0, .idle),
    /// Ring records published since the stream opened, wrapping.
    head: u32 = 0,
    emitted: u32 = 0,
    rounds: u32 = 0,
    /// The draw counter: the position the pending row's pick is keyed by, always `kv_rows + 1`.
    draw_at: u64,
    /// Rows of the last opened round the stream kept, as a set of bits; zero until that round commits.
    accept_mask: u64 = 0,
    kv_rows: u32,
    /// The newest token, not yet in the cache: row 0 of the next round.
    pending: u32,
    fault: u32 = 0,
    /// Set when a drafted round met a nonfinite row: the next round verifies the pending row alone.
    undrafted: u32 = 0,
    retries: u32 = 0,
    reserved: [3]u32 = @splat(0),
    /// The open round's shape, laid out as the tree-round kernels take it; no rows while none is open.
    round: tree_round.Match = no_round,
    reserved_round: [12]u32 = @splat(0),
};

/// The only words the host changes while a launch runs; a round that reads one late is late, never wrong.
pub const Host = extern struct {
    /// Ring records the consumer has taken; their slots may be written again.
    tail: u32 = 0,
    yield: u32 = 0,
    cancel: u32 = 0,
    reserved: [29]u32 = @splat(0),
};

/// One section a writer, each on its own 128-byte lines.
pub const DecodeControlBlock = extern struct {
    setup: Setup align(128),
    device: Device align(128),
    host: Host align(128) = .{},
};

comptime {
    std.debug.assert(@sizeOf(Setup) == 256 and @sizeOf(Device) == 128 and @sizeOf(Host) == 128);
    std.debug.assert(@sizeOf(DecodeControlBlock) == block_bytes and @alignOf(DecodeControlBlock) == 128);
}
