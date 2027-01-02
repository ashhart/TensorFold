//! The HIP families' contract entries, one line a family: `tf-hip-kernel-contract image <group>` runs one.
pub const Profile = @import("contract_entry.zig").Profile;
pub const Entry = @import("contract_entry.zig").Entry;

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
    .{ .group = .p2p_comm, .run = @import("contract_p2p.zig").run },
};

comptime { // one entry a group, so `image <group>` never has to choose
    for (entries, 0..) |e, i| for (entries[0..i]) |f| {
        if (e.group == f.group) @compileError("two contract entries for group " ++ @tagName(e.group));
    };
}
