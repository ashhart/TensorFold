//! Tap-ring views also admit zero-plane drafters borrowing target state without a tap allocation.
const lanes = @import("lanes");
const record_readback = @import("cuda_record_readback.zig");

pub fn rows(self: anytype, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !lanes.backend.Features {
    if (taps.len == 0 and self.solospec != null and self.e.solospec != null) {
        _ = try self.cacheOf(stream);
        return .{ .buffer = 0, .offset = start, .rows = count, .row_bytes = 0, .space = .device, .dtype = .bf16 };
    }
    return record_readback.features(self, stream, taps, start, count);
}
