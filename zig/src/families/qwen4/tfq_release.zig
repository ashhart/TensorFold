//! Release identity and mixed dense storage for the republished Qwen4 TFQ packs.
const std = @import("std");
const v2b_config_sha = "e932acd58836dbb67c0ee07d364d96046f35908e98e1799225831a670cc60edf";

pub fn v2b(bytes: []const u8) bool {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), v2b_config_sha);
}

pub fn bf16(name: []const u8) bool {
    for ([_][]const u8{ ".mlp.gate", ".mlp.shared_expert_gate", ".linear_attn.in_proj_a", ".linear_attn.in_proj_b" }) |tail|
        if (std.mem.endsWith(u8, name, tail)) return true;
    if (std.mem.startsWith(u8, name, "mtp.")) {
        for ([_][]const u8{ ".input_mix_weight_down", ".input_mix_weight_up", ".block_inject_weight" }) |tail|
            if (std.mem.endsWith(u8, name, tail)) return true;
    }
    return false;
}
