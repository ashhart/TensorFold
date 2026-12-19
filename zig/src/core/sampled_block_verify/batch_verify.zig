//! Batch-invariant multi-stream block verifier (`c = 1..64`) with isolated per-stream RNG and sampling state.
const std = @import("std");
const block_verify = @import("block_verify.zig");

pub const max_batch_streams: usize = 64;

pub const Error = block_verify.Error || error{
    EmptyBatch,
    BatchTooLarge,
    DuplicateStreamId,
};

pub const BlockSpec = union(enum) {
    linear: block_verify.LinearBlockSpec,
    tree: block_verify.TreeBlockSpec,
};

pub const StreamRequest = struct {
    stream_id: u64,
    rng: block_verify.DeterministicRng,
    sampling: block_verify.SamplingConfig,
    block: BlockSpec,
};

pub const StreamOutcome = struct {
    stream_id: u64,
    outcome: block_verify.VerifyOutcome,

    /// Checks bit-for-bit equality across stream ID, accepted tokens, bonus token and RNG state.
    pub fn eql(a: StreamOutcome, b: StreamOutcome) bool {
        return a.stream_id == b.stream_id and block_verify.VerifyOutcome.eql(a.outcome, b.outcome);
    }
};

pub const BatchResult = struct {
    outcomes: []StreamOutcome,

    /// Releases the owned outcome slice.
    pub fn deinit(self: *BatchResult, allocator: std.mem.Allocator) void {
        allocator.free(self.outcomes);
        self.* = undefined;
    }

    /// Looks up a stream outcome by its unique `stream_id`.
    pub fn findByStreamId(self: *const BatchResult, stream_id: u64) ?StreamOutcome {
        for (self.outcomes) |entry| {
            if (entry.stream_id == stream_id) return entry;
        }
        return null;
    }
};

/// Verifies one stream in complete isolation from any surrounding batch.
pub fn verifySingleStream(allocator: std.mem.Allocator, req: StreamRequest) Error!StreamOutcome {
    const outcome = switch (req.block) {
        .linear => |spec| try block_verify.verifyLinearBlock(allocator, spec, req.sampling, req.rng),
        .tree => |spec| try block_verify.verifyTreeBlock(allocator, spec, req.sampling, req.rng),
    };
    return .{
        .stream_id = req.stream_id,
        .outcome = outcome,
    };
}

/// Verifies `1..64` concurrent streams with bit-for-bit invariance across batch size and permutation.
pub fn verifyBatch(allocator: std.mem.Allocator, requests: []const StreamRequest) Error!BatchResult {
    if (requests.len == 0) return error.EmptyBatch;
    if (requests.len > max_batch_streams) return error.BatchTooLarge;

    for (requests, 0..) |req, i| {
        for (requests[i + 1 ..]) |other| {
            if (req.stream_id == other.stream_id) return error.DuplicateStreamId;
        }
    }

    const outcomes = try allocator.alloc(StreamOutcome, requests.len);
    errdefer allocator.free(outcomes);

    for (requests, 0..) |req, idx| {
        outcomes[idx] = try verifySingleStream(allocator, req);
    }
    return .{ .outcomes = outcomes };
}
