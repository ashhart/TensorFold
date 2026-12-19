//! Fixed-address two-phase collective control; device launchers must supply system-scope release/acquire fences.
const std = @import("std");

pub const max_world = 8;
pub const ProtocolError = error{ InvalidWorld, InvalidRank, InvalidStep, DuplicateRank, PeerTimeout };

pub const SeqCompare = struct {
    /// Live sequences must be separated by fewer than 2^31 steps; the half-range point is not ordered.
    pub fn reached(observed: u32, target: u32) bool {
        return @as(i32, @bitCast(observed -% target)) >= 0;
    }
};

/// One producer and consumer per rank, one advance coordinator, and no host reset between graph replays.
pub const StepControl = extern struct {
    step_seq: u32,
    world: u32,
    max_spins: u32,
    ready_seq: [max_world]u32,
    consumed_seq: [max_world]u32,

    pub fn init(world: u32, completed_seq: u32, max_spins: u32) ProtocolError!StepControl {
        if (world != 2 and world != 4 and world != 8) return error.InvalidWorld;
        return .{
            .step_seq = completed_seq +% 1,
            .world = world,
            .max_spins = max_spins,
            .ready_seq = @splat(completed_seq),
            .consumed_seq = @splat(completed_seq),
        };
    }

    pub fn current(self: *const StepControl) u32 {
        return @atomicLoad(u32, &self.step_seq, .acquire);
    }

    fn check(self: *const StepControl, rank: u32, seq: u32) ProtocolError!void {
        if (rank >= self.world) return error.InvalidRank;
        if (seq != self.current()) return error.InvalidStep;
    }

    /// Payload writes precede this release; publishing a rank twice would race readers and is refused.
    pub fn publish(self: *StepControl, rank: u32, seq: u32) ProtocolError!void {
        try self.check(rank, seq);
        if (SeqCompare.reached(@atomicLoad(u32, &self.ready_seq[rank], .acquire), seq))
            return error.DuplicateRank;
        @atomicStore(u32, &self.ready_seq[rank], seq, .release);
    }

    fn waitPhase(self: *const StepControl, marks: []const u32, seq: u32) ProtocolError!void {
        if (seq != self.current()) return error.InvalidStep;
        var spins: u32 = 0;
        while (spins < self.max_spins) : (spins += 1) {
            var complete = true;
            for (marks) |*mark| {
                if (!SeqCompare.reached(@atomicLoad(u32, mark, .acquire), seq)) complete = false;
            }
            if (complete) return;
        }
        return error.PeerTimeout;
    }

    pub fn waitReady(self: *const StepControl, seq: u32) ProtocolError!void {
        try self.waitPhase(self.ready_seq[0..self.world], seq);
    }

    /// All payload reads must finish before a consumer acknowledges the step.
    pub fn consume(self: *StepControl, rank: u32, seq: u32) ProtocolError!void {
        try self.check(rank, seq);
        try self.waitReady(seq);
        if (SeqCompare.reached(@atomicLoad(u32, &self.consumed_seq[rank], .acquire), seq))
            return error.DuplicateRank;
        @atomicStore(u32, &self.consumed_seq[rank], seq, .release);
    }

    /// Only the coordinator advances; a timeout preserves all markers for retry or explicit teardown.
    pub fn advance(self: *StepControl, seq: u32) ProtocolError!u32 {
        try self.waitPhase(self.consumed_seq[0..self.world], seq);
        @atomicStore(u32, &self.step_seq, seq +% 1, .release);
        return seq +% 1;
    }
};

/// Host reference storage is allocated during preparation; submit, reduce and advance allocate nothing.
pub const FixedOrder = struct {
    control: StepControl,
    values: []f32,
    width: usize,

    pub fn init(gpa: std.mem.Allocator, world: u32, width: usize, completed: u32, spins: u32) !FixedOrder {
        const control = try StepControl.init(world, completed, spins);
        if (width == 0) return error.InvalidShape;
        const count = std.math.mul(usize, width, world) catch return error.InvalidShape;
        return .{ .control = control, .values = try gpa.alloc(f32, count), .width = width };
    }

    pub fn deinit(self: *FixedOrder, gpa: std.mem.Allocator) void {
        gpa.free(self.values);
        self.* = undefined;
    }

    pub fn submit(self: *FixedOrder, rank: u32, seq: u32, row: []const f32) !void {
        try self.control.check(rank, seq);
        if (row.len != self.width) return error.InvalidShape;
        if (SeqCompare.reached(@atomicLoad(u32, &self.control.ready_seq[rank], .acquire), seq))
            return error.DuplicateRank;
        const start = @as(usize, rank) * self.width;
        std.mem.copyForwards(f32, self.values[start..][0..self.width], row);
        try self.control.publish(rank, seq);
    }

    pub fn reduce(self: *FixedOrder, rank: u32, seq: u32, output: []f32) !void {
        @setFloatMode(.strict);
        try self.control.check(rank, seq);
        if (output.len != self.width) return error.InvalidShape;
        const scratch_start = @intFromPtr(self.values.ptr);
        const output_start = @intFromPtr(output.ptr);
        if (output_start < scratch_start + self.values.len * @sizeOf(f32) and
            scratch_start < output_start + output.len * @sizeOf(f32)) return error.AliasedOutput;
        if (SeqCompare.reached(@atomicLoad(u32, &self.control.consumed_seq[rank], .acquire), seq))
            return error.DuplicateRank;
        try self.control.waitReady(seq);
        for (output, 0..) |*out, col| {
            var sum: f32 = self.values[col];
            for (1..self.control.world) |peer| sum += self.values[peer * self.width + col];
            out.* = sum;
        }
        try self.control.consume(rank, seq);
    }
};
