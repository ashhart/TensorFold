//! The HIP families' contract entries, one line a family: `tf-hip-kernel-contract image <group>` runs one.
pub const Profile = @import("contract_entry.zig").Profile;
pub const Entry = @import("contract_entry.zig").Entry;

const nc = @import("nemochonk/contract.zig");
const arch = @import("hip").kernels.arch;
// The host runner compiles every entry. Other targets contain only traps for this family.
const nano = if (arch.len == 0 or @import("std").mem.eql(u8, arch, "gfx1151")) [_]Entry{
    .{ .group = .nemochonk_mxfp4, .run = nc.mxfp4 },
    .{ .group = .nemochonk_dense, .run = nc.dense },
    .{ .group = .nemochonk_gdp, .run = nc.gdp },
    .{ .group = .nemochonk_dsa, .run = nc.dsa },
} else [_]Entry{};

pub const entries = [_]Entry{
    .{ .group = .draft_wmma, .wmma12_only = true, .run = @import("contract_draft_wmma.zig").run },
    .{ .group = .exl3, .run = @import("contract_exl3_entry.zig").run },
    .{ .group = .exl3_hc, .run = @import("contract_exl3_hc.zig").run },
    .{ .group = .exl3_mul24, .wmma12_only = true, .run = @import("contract_exl3_mul24.zig").run },
    .{ .group = .glm_ocr, .run = @import("contract_glm_ocr.zig").run },
    .{ .group = .inkling2, .run = @import("contract_inkling2.zig").run },
    .{ .group = .inkling2_loop, .run = @import("contract_inkling2_loop.zig").run },
    .{ .group = .inkling2_experts, .run = @import("contract_inkling2_experts.zig").run },
    .{ .group = .inkling2_dense, .run = @import("contract_inkling2_dense.zig").run },
    .{ .group = .inkling2_logits, .run = @import("contract_inkling2_logits.zig").run },
    .{ .group = .inkling2_conv, .run = @import("contract_inkling2_conv.zig").run },
    .{ .group = .inkling2_norms, .run = @import("contract_inkling2_norms.zig").run },
    .{ .group = .joint_schema, .run = @import("contract_joint_schema.zig").run },
    .{ .group = .lighton_ocr, .run = @import("contract_lighton.zig").run },
    .{ .group = .qwen_vision, .run = @import("contract_qwen_vision.zig").run },
    .{ .group = .tfq6, .run = @import("contract_tfq6.zig").run },
    .{ .group = .sioq_v098, .run = @import("contract_sioq_v098.zig").run },
    .{ .group = .mg_prefill, .wmma12_only = true, .run = @import("contract_mg_prefill.zig").run },
    .{ .group = .muse_glimmer, .run = @import("contract_muse_glimmer.zig").run },
    .{ .group = .mg_attention, .run = @import("contract_mg_attn.zig").run },
    .{ .group = .muse_glimmer_vision, .run = @import("contract_muse_glimmer_vision.zig").run },
} ++ nano;

comptime { // one entry a group, so `image <group>` never has to choose
    for (entries, 0..) |e, i| for (entries[0..i]) |f| {
        if (e.group == f.group) @compileError("two contract entries for group " ++ @tagName(e.group));
    };
}

test {
    _ = @import("nemochonk/contract_host.zig");
}

test "NemoChonk gate: all four WMMA11 selectors resolve exactly their own contract records" {
    const std = @import("std");
    const a = std.testing.allocator;
    const table = @import("core").contract.hip_records.records;
    const select = @import("contract_select.zig");
    var bad: []const u8 = "";
    try std.testing.expectEqual(4, nano.len);
    for (nano, [_]usize{ 9, 10, 5, 13 }) |expected, count| {
        const name = @tagName(expected.group);
        const choice = try select.resolve(a, &entries, &table, name, &bad);
        defer a.free(choice.records);
        try std.testing.expect(!choice.entry.wmma12_only);
        try std.testing.expectEqual(expected.group, choice.entry.group);
        try std.testing.expectEqual(count, choice.records.len);
        for (choice.records) |r| try std.testing.expectEqualStrings(name, r.launch.image);
    }
}
