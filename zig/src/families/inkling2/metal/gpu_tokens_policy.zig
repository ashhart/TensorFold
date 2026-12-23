//! Opt-in plain token flights; tap consumers and constrained rows retain synchronous host selection.
const std = @import("std");
const cfg = @import("../config.zig");
const img = @import("images.zig");
const lanes = @import("lanes");

pub const Options = struct { capacity: usize, streams: u32 = 4, copy_drafts: bool = true, budget: u64, images: ?img.Encoder = null, gpu_tokens: bool = false };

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

/// Unconstrained verify rows draw synchronously on GPU with a drafter/tap consumer; grammar and logprobs stay on host.
pub fn verifyDraws(prepared: bool, drafter: bool, stream: *const lanes.Stream) bool {
    return (prepared or drafter) and stream.grammar == null and stream.logprobs == null;
}
