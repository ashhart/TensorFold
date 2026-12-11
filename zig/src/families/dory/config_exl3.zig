//! EXL3 quantization config parsing and tests for Dory Metal checkpoints.
const std = @import("std");
const config = @import("config.zig");
const Quant = config.Quant;
const Why = config.Why;

/// Validate EXL3 pack metadata (dory-exl3-fp8-v2, dory-exl3-v3, dory-exl3-mixed-v1, dory-exl3-k5-v1).
pub fn parseExl3(q: std.json.ObjectMap, why: *Why) !Quant {
    if (q.get("format")) |fmt| {
        const ok = fmt == .string and (std.mem.eql(u8, fmt.string, "dory-exl3-fp8-v2") or
            std.mem.eql(u8, fmt.string, "dory-exl3-v3") or
            std.mem.eql(u8, fmt.string, "dory-exl3-mixed-v1") or
            std.mem.eql(u8, fmt.string, "dory-exl3-k5-v1"));
        if (!ok) {
            why.set("EXL3 format is not dory-exl3-fp8-v2, dory-exl3-v3, or dory-exl3-mixed-v1", .{});
            return error.UnsupportedQuantization;
        }
    }
    if (q.get("linear_k")) |k| {
        const ok = (k == .integer and k.integer >= 1 and k.integer <= 8) or
            (k == .string and std.mem.eql(u8, k.string, "mixed"));
        if (!ok) {
            why.set("EXL3 linear_k must be an integer in 1..8 or mixed", .{});
            return error.UnsupportedQuantization;
        }
    }
    if (q.get("linear_codebook")) |cb| {
        const ok = cb == .string and (std.mem.eql(u8, cb.string, "mcg") or
            std.mem.eql(u8, cb.string, "mul1") or
            std.mem.eql(u8, cb.string, "inst3"));
        if (!ok) {
            why.set("EXL3 linear_codebook must be mcg, mul1, or inst3", .{});
            return error.UnsupportedQuantization;
        }
    }
    if (q.get("embed_format")) |ef| {
        const ok = ef == .string and (std.mem.eql(u8, ef.string, "exl3_k3_mcg_row_local") or
            std.mem.eql(u8, ef.string, "exl3_k4_mcg_row_local") or
            std.mem.eql(u8, ef.string, "exl3_k5_mcg_row_local") or
            std.mem.eql(u8, ef.string, "exl3_row_local") or
            std.mem.eql(u8, ef.string, "bf16"));
        if (!ok) {
            why.set("EXL3 embed_format must be exl3_k3/k4/k5_mcg_row_local or bf16", .{});
            return error.UnsupportedQuantization;
        }
    }
    if (q.get("lm_head_format")) |hf| {
        const ok = hf == .string and (std.mem.eql(u8, hf.string, "fp8_e4m3_block_128x128") or
            std.mem.eql(u8, hf.string, "bf16") or
            std.mem.eql(u8, hf.string, "exl3") or
            std.mem.startsWith(u8, hf.string, "exl3_"));
        if (!ok) {
            why.set("EXL3 lm_head_format must be fp8_e4m3_block_128x128, exl3*, or bf16", .{});
            return error.UnsupportedQuantization;
        }
    }
    return .exl3;
}

const testing = std.testing;

const exl3_config =
    \\{"quant_method": "exl3", "format": "dory-exl3-fp8-v2", "linear_k": 4, "linear_codebook": "mcg",
    \\ "embed_format": "exl3_k4_mcg_row_local", "lm_head_format": "fp8_e4m3_block_128x128",
    \\ "shared_group_suh": true, "bits": 4.0}
;

test "EXL3+FP8 quantization_config parses to exl3 and refuses unknown format or codebook" {
    var why: Why = .{};
    const t = try config.pinnedText(testing.allocator);
    defer testing.allocator.free(t);
    const at = std.mem.indexOf(u8, t, "\"quantization_config\"").?;
    const end = std.mem.indexOf(u8, t, "\"head_dim\"").?;
    const ex = try std.mem.concat(testing.allocator, u8, &.{ t[0..at], "\"quantization_config\": ", exl3_config, ", ", t[end..] });
    defer testing.allocator.free(ex);
    const c = try config.parse(testing.allocator, ex, &why);
    try testing.expectEqual(Quant.exl3, c.quant);
    const bad_fmt = try std.mem.replaceOwned(u8, testing.allocator, ex, "dory-exl3-fp8-v2", "dory-exl3-unknown");
    defer testing.allocator.free(bad_fmt);
    try testing.expectError(error.UnsupportedQuantization, config.parse(testing.allocator, bad_fmt, &why));
    const bad_cb = try std.mem.replaceOwned(u8, testing.allocator, ex, "\"mcg\"", "\"bogus\"");
    defer testing.allocator.free(bad_cb);
    try testing.expectError(error.UnsupportedQuantization, config.parse(testing.allocator, bad_cb, &why));

    const mixed_cfg =
        \\{"quant_method": "exl3", "format": "dory-exl3-mixed-v1", "linear_k": "mixed", "linear_codebook": "mcg",
        \\ "embed_format": "exl3_k3_mcg_row_local", "lm_head_format": "exl3_k5_mcg",
        \\ "shared_group_suh": true, "bits": 3.7}
    ;
    const ex_mix = try std.mem.concat(testing.allocator, u8, &.{ t[0..at], "\"quantization_config\": ", mixed_cfg, ", ", t[end..] });
    defer testing.allocator.free(ex_mix);
    const cm = try config.parse(testing.allocator, ex_mix, &why);
    try testing.expectEqual(Quant.exl3, cm.quant);
}
