//! CUDA sharing preflight also runs in release_refusal, before any family or page adapter is loaded.
const std = @import("std");
const api = @import("engine_api");

pub fn eligible(model: []const u8) bool {
    return std.mem.eql(u8, model, "spark2_5");
}

pub fn plainConfidential(o: api.Open) bool {
    return o.confidential and o.confidential_keep_seconds == 0;
}

/// Only an explicit positive count conflicts with learning. Missing counts leave admission to the load policy.
pub fn explicitRefusal(o: api.Open) ?[]const u8 {
    if (!eligible(o.model_type) or (o.learn == null and !o.learn_conversations)) return null;
    const value = api.profile.given(.TF_KV_SHARE) orelse return null;
    const count = std.fmt.parseInt(usize, value, 10) catch return "TF_KV_SHARE needs a nonnegative state count";
    if (count == 0) return null;
    const why = " writes the host prompt cache and TF_KV_SHARE keeps prompts as pool pages: serve with one of the two";
    return if (o.learn_conversations) "--learn-conversations" ++ why else "--learn" ++ why;
}
