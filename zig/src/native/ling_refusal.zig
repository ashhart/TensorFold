//! What the CUDA server refuses for Ling's MTP flags; cuda_refusal.backend calls it after the other families.
const std = @import("std");
const api = @import("engine_api");
const backend = @import("cuda_refusal.zig").backend;

/// Ling-3.1 and Ling-3.2, text and vision checkpoints alike.
pub fn is(o: api.Open) bool {
    return std.mem.eql(u8, o.model_type, "bailing_hybrid") or std.mem.eql(u8, o.model_type, "bailing_moe_v3_vl");
}

/// Ling's MTP layer takes --mtp-drafts and refuses --mtp-confidence.
pub fn refusal(o: api.Open) ?[]const u8 {
    if (is(o) and o.mtp_confidence != null) return "--mtp-confidence is not supported by Ling's MTP layer";
    return null;
}

test "Ling takes --mtp-drafts and refuses --mtp-confidence" {
    for ([_][]const u8{ "bailing_hybrid", "bailing_moe_v3_vl" }) |t| {
        try std.testing.expect(backend(.{ .dir = "d", .model_type = t, .mtp_drafts = 2 }) == null);
        try std.testing.expect(backend(.{ .dir = "d", .model_type = t, .mtp_drafts = 0 }) == null);
        try std.testing.expect(backend(.{ .dir = "d", .model_type = t, .mtp_confidence = 0.5 }) != null);
    }
}
