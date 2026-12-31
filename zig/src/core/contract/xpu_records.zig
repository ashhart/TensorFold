//! The XPU launches gate 5 checks: Qwen3.8-27B glue and decode attention, their recorded compiles, and controls.
const std = @import("std");
const limits = @import("xpu_limits.zig");

const X = limits.XpuLaunch;
const U = limits.XpuUsage;

/// A launch and what ocloc made of it per card class; `compiled` false or `later_pending`: declaration only.
pub const Record = struct { launch: X, usage: [limits.xe.len]U, compiled: bool = true, later_pending: bool = false };

const glue = limits.Format.native;

fn nativeRecord(comptime image: []const u8, comptime symbol: []const u8, threads: u32, slm: u32, simd: u32) Record {
    return .{
        .launch = .{ .name = symbol, .symbol = symbol, .image = image, .format = glue, .threads = .{ threads, 1, 1 }, .slm = slm, .sub_group = simd, .grf = 128 },
        .usage = .{.{ .threads = .{ threads, 1, 1 }, .slm = slm, .sub_group = simd, .grf = 128 }},
    };
}

/// Qwen3.8-27B glue and attention, including the replaced pair and the attention-specific shape control.
const qwen27 = [_]Record{
    nativeRecord("tfq6", "tfq6_unpack_tile", 64, 0, 32),
    nativeRecord("tfq6", "tfq6_a8_prepare", 128, 1056, 32),
    nativeRecord("tfq6", "tfq6_a8_project", 128, 512, 32),
    nativeRecord("tfq6", "tfq6_slot_prepare", 128, 1056, 32),
    nativeRecord("tfq6", "tfq6_slot_project", 128, 512, 32),
    nativeRecord("tfq6", "tfq6_routed_sum", 128, 0, 32),
    nativeRecord("tfq6", "tfq6_add_shared", 128, 0, 32),
    nativeRecord("flashnext_ultra", "fn_hc_writeback_only", 256, 0, 16),
    nativeRecord("flashnext_ultra", "fn_rmsnorm_rows", 256, 1024, 16),
    nativeRecord("flashnext_ultra", "fn_ple_conv", 512, 0, 16),
    nativeRecord("flashnext_ultra", "fn_qsa_scores", 256, 16384, 16),
    nativeRecord("flashnext_ultra", "fn_qsa_select", 256, 3104, 16),
    nativeRecord("flashnext_ultra", "fn_hc_writeback_norm", 256, 1024, 16),
    nativeRecord("flashnext_ultra", "fn_ple_gate", 512, 2048, 16),
    nativeRecord("flashnext_ultra", "fn_gdn_front", 256, 1024, 16),
    nativeRecord("flashnext_ultra", "fn_gdn_rows", 16, 0, 16),
    nativeRecord("flashnext_ultra", "fn_gdn_norm", 128, 512, 16),
    nativeRecord("flashnext_ultra", "fn_attn_prep", 256, 1024, 16),
    nativeRecord("flashnext_ultra", "fn_qsa_pool", 128, 1024, 16),
    nativeRecord("flashnext_ultra", "fn_attn_sparse", 128, 8256, 16),
    nativeRecord("flashnext_ultra", "fn_attn_merge", 16, 0, 16),
    nativeRecord("flashnext_ultra", "fn_attn_gate", 256, 0, 16),
    nativeRecord("flashnext_ultra", "fn_route_topk", 128, 64, 16),
    nativeRecord("flashnext_ultra", "fn_ultra_dense", 64, 0, 16),
    nativeRecord("flashnext_ultra", "fn_ultra_hc_down", 64, 0, 16),
    nativeRecord("flashnext_ultra", "fn_ultra_hc_upmix", 64, 0, 16),
    nativeRecord("flashnext_fp8", "fn_moe_up_1", 64, 512, 16),
    nativeRecord("flashnext_fp8", "fn_moe_up_dpas", 256, 8320, 16),
    nativeRecord("flashnext_fp8", "fn_moe_down_1", 64, 256, 16),
    nativeRecord("flashnext_fp8", "fn_moe_down_dpas", 128, 8192, 16),
    nativeRecord("flashnext_fp8", "fn_qsa_select", 256, 3104, 16),
    nativeRecord("flashnext_fp8", "fn_split_columns", 256, 0, 16),
    nativeRecord("flashnext_fp8", "fn_moe_combine_pair", 256, 0, 16),
    nativeRecord("flashnext_fp8", "fn_gdn_rows_prefill", 16, 0, 16),
    .{
        .launch = .{ .name = "add_rmsnorm", .symbol = "add_rmsnorm", .image = "glue", .format = glue, .threads = .{ 128, 1, 1 }, .slm = 10272, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 10272, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "add_rmsnorm_dec", .symbol = "add_rmsnorm_dec", .image = "glue", .format = glue, .threads = .{ 512, 1, 1 }, .slm = 10368, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 512, 1, 1 }, .slm = 10368, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "gated_norm", .symbol = "gated_norm", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 12288, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 12288, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "swiglu", .symbol = "swiglu", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 2048, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 2048, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "argmax", .symbol = "argmax", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 2048, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 2048, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "topk_part", .symbol = "topk_part", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "topk_merge", .symbol = "topk_merge", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "embed", .symbol = "embed", .image = "glue", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp2_allreduce_f16", .symbol = "tp2_allreduce_f16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp4_allreduce_f16", .symbol = "tp4_allreduce_f16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp2_rs_f16", .symbol = "tp2_rs_f16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp4_rs_f16", .symbol = "tp4_rs_f16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp2_allreduce_bf16", .symbol = "tp2_allreduce_bf16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp4_allreduce_bf16", .symbol = "tp4_allreduce_bf16", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp2_allreduce_f32", .symbol = "tp2_allreduce_f32", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp4_allreduce_f32", .symbol = "tp4_allreduce_f32", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "tp4_rs_f32", .symbol = "tp4_rs_f32", .image = "tp", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "attn_decode", .symbol = "attn_decode", .image = "decode", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "attn_decode1", .symbol = "attn_decode1", .image = "decode", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    nativeRecord("drafter128", "dscore4", 16, 0, 16),
    nativeRecord("drafter128", "dchain_s", 64, 4096, 16),
    .{
        .launch = .{ .name = "attn_merge", .symbol = "attn_merge", .image = "decode", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "upstream attn_decode", .symbol = "attn_decode", .image = "contract_attn_upstream", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "upstream attn_merge", .symbol = "attn_merge", .image = "contract_attn_upstream", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted attn_merge dropping last slice", .symbol = "tf_ctl_attn_drop_slice", .image = "contract_gate_controls", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted attn_decode with its exponential vector half filled", .symbol = "tf_ctl_attn_exp_lanes", .image = "contract_gate_controls", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "upstream standalone attn_merge", .symbol = "attn_merge", .image = "contract_merge_upstream", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "planted attn_merge weighing past its last slice", .symbol = "tf_ctl_attn_merge_unguarded", .image = "contract_gate_controls", .format = glue, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    prefRecord("attn_pref", 4096),
    prefRecord("attn_pref8", 4096),
    prefRecord("attn_tail", 0),
    prefRecord("attn_merge2", 0),
};

/// Every registered launch: the Qwen3.8-27B glue and attention, then Inkling 2's (xpu_records_inkling2*.zig).
pub const records = qwen27 ++ @import("xpu_records_inkling2.zig").records ++ @import("xpu_records_inkling2_glue.zig").records ++ @import("xpu_records_inkling2_loop.zig").records ++ @import("xpu_records_inkling2_experts.zig").records ++ @import("xpu_records_inkling2_dspark.zig").records ++ @import("xpu_records_inkling2_vision.zig").records;

/// XPU_ATTN_PREF's decode-image launches (attn_pref's 8-query tile: 4096 SLM bytes); no Intel GPU receipt yet.
fn prefRecord(comptime symbol: []const u8, slm: u32) Record {
    return .{
        .launch = .{ .name = symbol, .symbol = symbol, .image = "decode", .format = glue, .threads = .{ 16, 1, 1 }, .slm = slm, .sub_group = 16, .grf = 256 },
        .usage = .{.{}},
        .later_pending = true,
    };
}

/// Gate 5's planted XPU controls: one for each fit rule the audit must fire.
pub const controls = [_]Record{
    .{
        .launch = .{ .name = "control: 2048 work-items a work-group", .symbol = "tf_ctl_wide_group", .image = "contract_controls", .format = glue, .threads = .{ 2048, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "control: 200 work-items, not a multiple of sub-group 16", .symbol = "tf_ctl_wide_group", .image = "contract_controls", .format = glue, .threads = .{ 200, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "control: 160 KiB of SLM", .symbol = "tf_ctl_big_slm", .image = "contract_controls", .format = glue, .threads = .{ 256, 1, 1 }, .slm = 160 * 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 160 * 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "control: 1024 work-items at 256 GRF", .symbol = "tf_ctl_large_grf", .image = "contract_controls", .format = glue, .threads = .{ 1024, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 1024, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "control: sub-group 32 at 256 GRF", .symbol = "tf_ctl_subgroup32", .image = "contract_controls", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 32, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 32, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "control: sub-group 8", .symbol = "tf_ctl_subgroup8", .image = "contract_controls_sg8", .format = glue, .threads = .{ 256, 1, 1 }, .sub_group = 8, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 8, .grf = 256 }},
        .compiled = false,
    },
};

fn empty(u: U) bool {
    return u.grf == 0 and u.sub_group == 0 and u.threads[0] == 0;
}

/// Every record's problems on every card class, printed; returns how many (a record with no compile is one).
pub fn check(a: std.mem.Allocator, list: []const Record, quiet: bool) !usize {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var n: usize = 0;
    for (list) |r| for (limits.xe, r.usage) |t, u| {
        if (!r.compiled or r.later_pending) {
            n += try limits.fits(r.launch, t, &out, a);
            continue;
        }
        if (empty(u)) {
            try out.print(a, "{s} on {s}: no compiled usage recorded\n", .{ r.launch.name, t.name });
            n += 1;
        } else n += try limits.xpu(r.launch, u, t, &out, a);
    };
    if (!quiet and out.items.len > 0) std.debug.print("{s}", .{out.items});
    return n;
}

/// A planted control needs a compiled usage and a real limit violation on every card class; returns missed rows.
pub fn controlProblems(a: std.mem.Allocator, r: Record, quiet: bool) !usize {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var n: usize = 0;
    for (limits.xe, r.usage) |t, u| {
        if (!r.compiled) {
            if (try limits.fits(r.launch, t, &out, a) == 0) {
                n += 1;
                try out.print(a, "{s} on {s}: planted control fits\n", .{ r.launch.name, t.name });
            }
        } else if (empty(u)) {
            n += 1;
            try out.print(a, "{s} on {s}: no compiled usage for control\n", .{ r.launch.name, t.name });
        } else if (try limits.fits(r.launch, t, &out, a) == 0) {
            n += 1;
            try out.print(a, "{s} on {s}: planted control fits\n", .{ r.launch.name, t.name });
        }
    }
    if (!quiet and n != 0) std.debug.print("{s}", .{out.items});
    return n;
}

test "every registered XPU launch fits the BMG card, and each planted control breaks one" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 0), try check(a, &records, false));
    for (controls) |r| try std.testing.expectEqual(@as(usize, 0), try controlProblems(a, r, true));
    for (controls) |r| {
        var good = r;
        good.launch.threads = .{ 256, 1, 1 };
        good.launch.slm = 0;
        good.launch.sub_group = 16;
        for (&good.usage) |*u| u.* = .{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 };
        try std.testing.expectEqual(@as(usize, 0), try check(a, &.{good}, true));
    }
}

test "a pending receipt is checked from its declaration, and a declaration that cannot fit still fails" {
    const a = std.testing.allocator;
    var pending: usize = 0;
    for (records) |r| if (r.later_pending) {
        pending += 1;
        try std.testing.expect(empty(r.usage[0]));
        var wide = r;
        wide.launch.threads = .{ 2048, 1, 1 };
        try std.testing.expect(try check(a, &.{wide}, true) > 0);
        var done = r;
        done.later_pending = false;
        try std.testing.expectEqual(@as(usize, 1), try check(a, &.{done}, true));
    };
    try std.testing.expectEqual(@as(usize, 4), pending);
}

test "a control cannot fit or lack a compile on any card class" {
    const a = std.testing.allocator;
    for (controls) |r| {
        for (limits.xe, 0..) |_, i| {
            var legal = r;
            legal.launch.threads = .{ 256, 1, 1 };
            legal.launch.slm = 0;
            legal.launch.sub_group = 16;
            legal.usage[i] = .{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 };
            try std.testing.expectEqual(@as(usize, 1), try controlProblems(a, legal, true));
            if (!r.compiled) continue;
            var missing = r;
            missing.usage[i] = .{};
            try std.testing.expectEqual(@as(usize, 1), try controlProblems(a, missing, true));
        }
    }
}
