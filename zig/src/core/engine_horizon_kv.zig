//! Shared `--horizon-kv` refusal helper for backends and families without paged radix cold-tier support.
const std = @import("std");
const Open = @import("engine_api.zig").Open;

/// Non-null when `o` passes `--horizon-kv` to a backend or family that does not serve it.
pub fn refusal(o: Open) ?[]const u8 {
    if (o.horizon_kv != null) {
        return "--horizon-kv: requires the CUDA paged radix engine (TF_KV_SHARE with GLM CUDA); serve without it";
    }
    return null;
}

test "horizon kv open refusal names the flag and allows unset" {
    try std.testing.expect(refusal(.{ .dir = "d", .model_type = "qwen3_5" }) == null);
    try std.testing.expectStringStartsWith(
        refusal(.{ .dir = "d", .model_type = "qwen3_5", .horizon_kv = "/tmp/hkv" }).?,
        "--horizon-kv:",
    );
}
