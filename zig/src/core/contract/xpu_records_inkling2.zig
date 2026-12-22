//! Inkling 2's XPU attention launches: its image, the frozen baseline's and the planted kernels, as ocloc builds them.
const std = @import("std");
const limits = @import("xpu_limits.zig");
const Record = @import("xpu_records.zig").Record;

const native = limits.Format.native;

pub const records = [_]Record{
    .{
        .launch = .{ .name = "inkling2 ink2_prep", .symbol = "ink2_prep", .image = "inkling2_attention", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 ink2_rel_table", .symbol = "ink2_rel_table", .image = "inkling2_attention", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 ink2_attn", .symbol = "ink2_attn", .image = "inkling2_attention", .format = native, .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 ink2_attn_pq", .symbol = "ink2_attn_pq", .image = "inkling2_attention", .format = native, .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 ink2_attn_pf", .symbol = "ink2_attn_pf", .image = "inkling2_attention", .format = native, .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 ink2_merge", .symbol = "ink2_merge", .image = "inkling2_attention", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream ink2_prep", .symbol = "ink2_prep", .image = "contract_inkling2_upstream", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream ink2_rel_table", .symbol = "ink2_rel_table", .image = "contract_inkling2_upstream", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream ink2_attn", .symbol = "ink2_attn", .image = "contract_inkling2_upstream", .format = native, .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream ink2_attn_pq", .symbol = "ink2_attn_pq", .image = "contract_inkling2_upstream", .format = native, .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream ink2_merge", .symbol = "ink2_merge", .image = "contract_inkling2_upstream", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted ink2_attn with P cut to bf16 by truncation", .symbol = "tf_ctl_ink2_attn_ptrunc", .image = "contract_inkling2_controls", .format = native, .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted ink2_attn summing a tile's 16-key blocks last to first", .symbol = "tf_ctl_ink2_attn_kblock", .image = "contract_inkling2_controls", .format = native, .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted ink2_attn_pf folded last to first", .symbol = "tf_ctl_ink2_attn_pf_chunks", .image = "contract_inkling2_controls", .format = native, .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted ink2_attn_pf folding without their last chunk", .symbol = "tf_ctl_ink2_attn_pf_chunk", .image = "contract_inkling2_controls", .format = native, .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted ink2_attn_pf summing a tile's 16-key blocks last to first in a prompt fold", .symbol = "tf_ctl_ink2_attn_pf_kblock", .image = "contract_inkling2_controls", .format = native, .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted ink2_attn_pf folding without the sink", .symbol = "tf_ctl_ink2_attn_pf_sink", .image = "contract_inkling2_controls", .format = native, .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted ink2_attn_pf folding without the gate", .symbol = "tf_ctl_ink2_attn_pf_gate", .image = "contract_inkling2_controls", .format = native, .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted ink2_attn_pf skipping a pass that has live slots", .symbol = "tf_ctl_ink2_attn_pf_dead", .image = "contract_inkling2_controls", .format = native, .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 }},
    },

    .{
        .launch = .{ .name = "inkling2 tiny sliding ink2_attn", .symbol = "ink2_attn", .image = "inkling2_attention_tiny_sliding", .format = native, .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny sliding upstream ink2_attn", .symbol = "ink2_attn", .image = "contract_inkling2_upstream_tiny_sliding", .format = native, .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny sliding ink2_attn_pq", .symbol = "ink2_attn_pq", .image = "inkling2_attention_tiny_sliding", .format = native, .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny sliding upstream ink2_attn_pq", .symbol = "ink2_attn_pq", .image = "contract_inkling2_upstream_tiny_sliding", .format = native, .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny sliding ink2_prep", .symbol = "ink2_prep", .image = "inkling2_attention_tiny_sliding", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny sliding ink2_rel_table", .symbol = "ink2_rel_table", .image = "inkling2_attention_tiny_sliding", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny sliding ink2_attn_pf", .symbol = "ink2_attn_pf", .image = "inkling2_attention_tiny_sliding", .format = native, .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny sliding ink2_merge", .symbol = "ink2_merge", .image = "inkling2_attention_tiny_sliding", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny sliding upstream ink2_merge", .symbol = "ink2_merge", .image = "contract_inkling2_upstream_tiny_sliding", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny global ink2_attn", .symbol = "ink2_attn", .image = "inkling2_attention_tiny_global", .format = native, .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny global upstream ink2_attn", .symbol = "ink2_attn", .image = "contract_inkling2_upstream_tiny_global", .format = native, .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny global ink2_attn_pq", .symbol = "ink2_attn_pq", .image = "inkling2_attention_tiny_global", .format = native, .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny global upstream ink2_attn_pq", .symbol = "ink2_attn_pq", .image = "contract_inkling2_upstream_tiny_global", .format = native, .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 28672, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny global ink2_prep", .symbol = "ink2_prep", .image = "inkling2_attention_tiny_global", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny global ink2_rel_table", .symbol = "ink2_rel_table", .image = "inkling2_attention_tiny_global", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny global ink2_attn_pf", .symbol = "ink2_attn_pf", .image = "inkling2_attention_tiny_global", .format = native, .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 7168, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny global ink2_merge", .symbol = "ink2_merge", .image = "inkling2_attention_tiny_global", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny global upstream ink2_merge", .symbol = "ink2_merge", .image = "contract_inkling2_upstream_tiny_global", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 tiny planted ink2_attn summing a tile's 16-key blocks last to first", .symbol = "tf_ctl_ink2_attn_kblock", .image = "contract_inkling2_controls_tiny_global", .format = native, .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe log", .symbol = "probe_log", .image = "contract_probe", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe rsqrt", .symbol = "probe_rsqrt", .image = "contract_probe", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted ink2_prep with the value norm taking 1 / native sqrt for rsqrt", .symbol = "ink2_prep", .image = "contract_inkling2_prep_rsqrt", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted ink2_prep with the clip taking the native sqrt", .symbol = "ink2_prep", .image = "contract_inkling2_prep_sqrt", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
};

test "the Inkling 2 launches of one symbol share their geometry: the live rig looks a launch up by symbol" {
    for (records) |r| for (@import("xpu_records.zig").records) |q| {
        if (!std.mem.eql(u8, r.launch.symbol, q.launch.symbol)) continue;
        try std.testing.expectEqual(q.launch.threads, r.launch.threads);
        try std.testing.expectEqual(q.launch.slm, r.launch.slm);
        try std.testing.expectEqual(q.launch.sub_group, r.launch.sub_group);
    };
}
