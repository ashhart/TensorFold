//! Optional completion logprobs for Flash Next lane rounds.
const lanes = @import("lanes");
const normalize = @import("xpu_logrow.zig").row;

pub fn Rows(comptime Backend: type, comptime supported: bool) type {
    return struct {
        pub const first_row = if (supported) first else null;

        /// Keep only the requested prompt row before binding another stream's sequence.
        pub fn capture(b: *Backend, s: *const lanes.Stream, pick: u32) !?lanes.LogprobRow {
            if (comptime !supported) return null;
            const k = s.logprobs orelse return null;
            try b.e.fetchLogits(b.logits);
            return normalize(b.logits, pick, k);
        }

        fn first(ptr: *anyopaque, s: *lanes.Stream) anyerror!lanes.LogprobRow {
            const b: *Backend = @ptrCast(@alignCast(ptr));
            const lane = b.lane_of.getPtr(s) orelse return error.NoLogits;
            return lane.first_row orelse error.NoLogits;
        }

        /// Read the sub-batch once if any stream requests probabilities.
        pub fn fetch(b: *Backend, windows: []const lanes.backend.Window, total: usize) !void {
            if (comptime !supported) return;
            for (windows) |w| if (w.stream.logprobs != null) {
                try b.e.rowLogits(b.row_logits[0 .. total * b.e.vocab()]);
                return;
            };
        }

        pub fn write(b: *Backend, base: usize, w: lanes.backend.Window, out: lanes.backend.Verified) void {
            if (comptime !supported) return;
            const k = w.stream.logprobs orelse return;
            const vocab = b.e.vocab();
            for (out.rows, out.sampled, 0..) |*row, pick, i| {
                row.* = normalize(b.row_logits[(base + i) * vocab ..][0..vocab], pick, k);
            }
        }
    };
}
