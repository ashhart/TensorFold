//! Opt-in plain token flights; tap consumers and constrained rows retain synchronous host selection.
const std = @import("std");
const cfg = @import("../config.zig");
const img = @import("images.zig");
const lanes = @import("lanes");

pub const Options = struct {
    capacity: usize,
    streams: u32 = 4,
    budget: u64,
    images: ?img.Encoder = null,
    gpu_tokens: bool = false,
    exact_draws: bool = true, // verify rows' exact GPU candidates, the host's keyed draw finishing each; tokens unchanged
};

/// Mini's DSpark ABI is fixed: four visit taps in checkpoint order.
pub fn validateTaps(c: *const cfg.Config, taps: []const u32) !void {
    const mtp = c.mtp orelse return error.UnsupportedInkling2Taps;
    const expected = [_]u32{ 5, 23, 41, 48 };
    if (mtp.taps_n != expected.len or !std.mem.eql(u32, mtp.taps[0..mtp.taps_n], &expected) or !std.mem.eql(u32, taps, &expected))
        return error.UnsupportedInkling2Taps;
}

pub fn target(enabled: bool, prepared: bool, drafter: bool) bool {
    return enabled and !prepared and !drafter;
}

pub fn request(enabled: bool, prepared: bool, drafter: bool, stream: *const lanes.Stream) bool {
    return target(enabled, prepared, drafter) and stream.grammar == null and stream.logprobs == null;
}

/// Verify rows exact GPU candidates serve, drafted too: unmasked keyed top-k to 128, no penalties or logprobs.
pub fn exact(enabled: bool, stream: *const lanes.Stream, masked: bool) bool {
    const s = stream.sampling orelse return false;
    if (!enabled or masked or stream.grammar != null or stream.logprobs != null or stream.penalties.active()) return false;
    return s.temperature > 0 and s.top_k >= 1 and s.top_k <= lanes.exact_topk.max_k;
}
