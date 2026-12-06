//! TF_QWEN4_EXPERT_BLOCKS_CHECK: the batched and the block expert paths both run; the device counts differing words.
const std = @import("std");

/// TF_QWEN4_EXPERT_BLOCKS_CHECK: unset, blank or 0 is off; 1 runs every expert pass twice and logs the counts.
pub fn enabled() !bool {
    return @import("sys").environment.read(bool, "TF_QWEN4_EXPERT_BLOCKS_CHECK", false);
}

/// A compared result: where its snapshot sits and the count it adds to.
pub const Slot = enum {
    picks,
    weights,
    shared,
    routed,
    mix,
    fn offset(s: Slot) usize {
        return switch (s) {
            .shared => 0,
            .routed => 2 << 20,
            .mix => 20 << 20,
            .picks => 22 << 20,
            .weights => 23 << 20,
        };
    }
    fn count(s: Slot) u32 {
        return switch (s) {
            .picks, .weights => 0,
            .shared => 1,
            .routed => 2,
            .mix => 3,
        };
    }
};
const count_names = [_][]const u8{ "expert choice", "shared expert", "routed experts", "expert mix" };
const snapshot_bytes = 24 << 20;
const count_bytes = 4 * 2 * count_names.len;
/// Device bytes the check allocates: the batched path's snapshot and two counts per compared result.
pub const scratch_bytes = snapshot_bytes + count_bytes;

pub fn Check(comptime M: type) type {
    return struct {
        const Self = @This();
        keep_pipe: M.Pipeline,
        count_pipe: M.Pipeline,
        snapshot: M.Buffer,
        counts: M.Buffer,
        reported: [2 * count_names.len]u32 = @splat(0),
        passes: usize = 0,

        /// `lib` holds moe_route_group.metal's q4_check_keep and q4_check_count.
        pub fn init(backend: anytype, device: M.Device, lib: M.Library) !Self {
            const keep_pipe = try M.Pipeline.init(device, lib, "q4_check_keep", false);
            errdefer keep_pipe.deinit();
            const count_pipe = try M.Pipeline.init(device, lib, "q4_check_count", false);
            errdefer count_pipe.deinit();
            const snapshot = try backend.allocate(snapshot_bytes);
            errdefer snapshot.deinit();
            const counts = try backend.allocate(count_bytes);
            @memset(counts.contents()[0..count_bytes], 0);
            std.log.info("qwen4 expert blocks check: every expert pass runs twice", .{});
            return .{ .keep_pipe = keep_pipe, .count_pipe = count_pipe, .snapshot = snapshot, .counts = counts };
        }
        pub fn deinit(c: *Self) void {
            c.keep_pipe.deinit();
            c.count_pipe.deinit();
            c.snapshot.deinit();
            c.counts.deinit();
        }
        /// Keep `bytes` of the batched path's result; false when the result is larger than its slot.
        pub fn keep(c: *const Self, enc: M.ComputeEncoder, buffer: M.Buffer, offset: usize, bytes: usize, slot: Slot) bool {
            const room = switch (slot) {
                .shared => Slot.routed.offset(),
                .routed => Slot.mix.offset(),
                .mix => Slot.picks.offset(),
                .picks => Slot.weights.offset(),
                .weights => snapshot_bytes,
            } - slot.offset();
            if (bytes > room) return false;
            const n: u32 = @intCast(bytes / 2);
            enc.setPipeline(c.keep_pipe);
            enc.setBuffer(buffer, offset, 0);
            enc.setBuffer(c.snapshot, slot.offset(), 1);
            enc.setBytes(std.mem.asBytes(&n), 2);
            enc.dispatchThreads(.{ .width = n }, .{ .width = 32 });
            enc.barrier();
            return true;
        }
        /// Count the 16-bit words of the block path's result that differ from the kept ones.
        pub fn compare(c: *const Self, enc: M.ComputeEncoder, buffer: M.Buffer, offset: usize, bytes: usize, slot: Slot) void {
            const p = [2]u32{ @intCast(bytes / 2), slot.count() };
            enc.setPipeline(c.count_pipe);
            enc.setBuffer(buffer, offset, 0);
            enc.setBuffer(c.snapshot, slot.offset(), 1);
            enc.setBuffer(c.counts, 0, 2);
            enc.setBytes(std.mem.asBytes(&p), 3);
            enc.dispatchThreads(.{ .width = p[0] }, .{ .width = 32 });
            enc.barrier();
        }
        /// Totals of the finished passes: logged when a difference count has grown and every eighth pass.
        pub fn report(c: *Self) void {
            c.passes += 1;
            const now = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(c.counts.contents()[0..count_bytes])));
            var grew = false;
            for (0..count_names.len) |i| grew = grew or now[2 * i] != c.reported[2 * i];
            if (!grew and c.passes % 8 != 0) return;
            for (count_names, 0..) |name, i|
                std.log.info("QWEN4_EXPERT_BLOCKS_CHECK {s}: {d} of {d} words differ", .{ name, now[2 * i], now[2 * i + 1] });
            @memcpy(&c.reported, now);
        }
    };
}
