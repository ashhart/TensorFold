const std = @import("std");
const hip = @import("hip_records.zig");

test "table rows: HIP base records retain all original values and order" {
    try std.testing.expectEqual(@as(usize, 41), hip.own_count);
    try std.testing.expectEqual(@as(usize, 450), hip.base_records.len);
    const fnd = @import("hip_records_flashnext_decode.zig").records;
    const hs = @import("hip_records_head_screen.zig").records;
    const m24 = @import("hip_records_exl3_mul24.zig").records;
    const sioq = @import("hip_records_sioq_v098.zig").records;
    const nvfp4_wmma = @import("hip_records_nvfp4.zig").wmma_records;
    const mg_prefill = @import("hip_records_mg_prefill.zig").records;
    const draft_ext = @import("hip_records_draft_ext.zig").records;
    const mg_txt = @import("hip_records_muse_glimmer.zig").records;
    const mg_attn = @import("hip_records_mg_attention.zig").records;
    const mg_vis = @import("hip_records_muse_glimmer_vision.zig").records;
    const exl3_grp = @import("hip_records_exl3_grouped.zig").records;
    const p2p = @import("hip_records_p2p.zig").records;
    const hs_ext = @import("hip_records_head_screen_ext.zig").records;
    try std.testing.expectEqual(@as(usize, 458 + fnd.len + hs.len + m24.len + sioq.len + nvfp4_wmma.len + mg_prefill.len + draft_ext.len + mg_txt.len + mg_attn.len + mg_vis.len + exl3_grp.len + p2p.len + hs_ext.len), hip.records.len);
    const bytes = try std.json.Stringify.valueAlloc(std.testing.allocator, hip.records[0..hip.base_records.len], .{});
    defer std.testing.allocator.free(bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    try std.testing.expectEqualStrings("dfc595e8aa2004f2140b3b809bc7ba0e6546855da8fc9c9b634ef8f861085a40", &std.fmt.bytesToHex(digest, .lower));
}

test "table rows: EXL3 extensions follow the frozen base exactly once in symbol order" {
    const extensions = @import("hip_records_exl3.zig").routed_records;
    const symbols = [_][]const u8{
        "tf_exl3_rot_in_routed",     "tf_exl3_linear_routed_k4",  "tf_exl3_linear_routed_k6",
        "tf_exl3_linear_routed_k8",  "tf_exl3_linear_routed_k10", "tf_exl3_linear_routed_k12",
        "tf_exl3_linear_routed_k16", "tf_exl3_plain",
    };
    try std.testing.expectEqual(symbols.len, extensions.len);
    const fnd = @import("hip_records_flashnext_decode.zig").records;
    const hs = @import("hip_records_head_screen.zig").records;
    const m24 = @import("hip_records_exl3_mul24.zig").records;
    const sioq = @import("hip_records_sioq_v098.zig").records;
    const nvfp4_wmma = @import("hip_records_nvfp4.zig").wmma_records;
    const mg_prefill = @import("hip_records_mg_prefill.zig").records;
    const draft_ext = @import("hip_records_draft_ext.zig").records;
    const mg_txt = @import("hip_records_muse_glimmer.zig").records;
    const mg_attn = @import("hip_records_mg_attention.zig").records;
    const mg_vis = @import("hip_records_muse_glimmer_vision.zig").records;
    const exl3_grp = @import("hip_records_exl3_grouped.zig").records;
    const p2p = @import("hip_records_p2p.zig").records;
    const hs_ext = @import("hip_records_head_screen_ext.zig").records;
    try std.testing.expectEqual(hip.base_records.len + extensions.len + fnd.len + hs.len + m24.len + sioq.len + nvfp4_wmma.len + mg_prefill.len + draft_ext.len + mg_txt.len + mg_attn.len + mg_vis.len + exl3_grp.len + p2p.len + hs_ext.len, hip.records.len);
    for (symbols, extensions, hip.records[hip.base_records.len..][0..extensions.len]) |symbol, expected, actual| {
        try std.testing.expectEqualStrings(symbol, actual.launch.symbol);
        try std.testing.expect(std.meta.eql(expected, actual));
        var count: usize = 0;
        for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
}

test "table rows: flashnext decode fusion extensions follow EXL3 routed records uniquely" {
    const routed = @import("hip_records_exl3.zig").routed_records;
    const fnd = @import("hip_records_flashnext_decode.zig").records;
    const start = hip.base_records.len + routed.len;
    for (fnd, hip.records[start..][0..fnd.len]) |expected, actual| {
        try std.testing.expect(std.meta.eql(expected, actual));
        var count: usize = 0;
        for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, expected.launch.symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
}

test "table rows: head screen and exl3_mul24/exl3_hc extensions follow flashnext decode fusion records uniquely" {
    const routed = @import("hip_records_exl3.zig").routed_records;
    const fnd = @import("hip_records_flashnext_decode.zig").records;
    const hs = @import("hip_records_head_screen.zig").records;
    const m24 = @import("hip_records_exl3_mul24.zig").records;
    const sioq = @import("hip_records_sioq_v098.zig").records;
    const nvfp4_wmma = @import("hip_records_nvfp4.zig").wmma_records;
    const mg_prefill = @import("hip_records_mg_prefill.zig").records;
    const draft_ext = @import("hip_records_draft_ext.zig").records;
    const mg_txt = @import("hip_records_muse_glimmer.zig").records;
    const mg_attn = @import("hip_records_mg_attention.zig").records;
    const mg_vis = @import("hip_records_muse_glimmer_vision.zig").records;
    const exl3_grp = @import("hip_records_exl3_grouped.zig").records;
    const p2p = @import("hip_records_p2p.zig").records;
    const hs_ext = @import("hip_records_head_screen_ext.zig").records;
    const hs_start = hip.base_records.len + routed.len + fnd.len;
    const m24_start = hs_start + hs.len;
    const sioq_start = m24_start + m24.len;
    try std.testing.expectEqual(sioq_start + sioq.len + nvfp4_wmma.len + mg_prefill.len + draft_ext.len + mg_txt.len + mg_attn.len + mg_vis.len + exl3_grp.len + p2p.len + hs_ext.len, hip.records.len);
    for (hs, hip.records[hs_start..m24_start]) |expected, actual| {
        try std.testing.expect(std.meta.eql(expected, actual));
        var count: usize = 0;
        for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, expected.launch.symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
    for (m24, hip.records[m24_start..sioq_start]) |expected, actual| {
        try std.testing.expect(std.meta.eql(expected, actual));
        var count: usize = 0;
        for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, expected.launch.symbol)) {
            count += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), count);
    }
}

test "table rows: SiOQ v0.9.8, NVFP4 WMMA, mg_prefill, draft_ext and muse_glimmer extensions follow exl3_mul24 records uniquely" {
    const routed = @import("hip_records_exl3.zig").routed_records;
    const fnd = @import("hip_records_flashnext_decode.zig").records;
    const hs = @import("hip_records_head_screen.zig").records;
    const m24 = @import("hip_records_exl3_mul24.zig").records;
    const sioq = @import("hip_records_sioq_v098.zig").records;
    const nvfp4_wmma = @import("hip_records_nvfp4.zig").wmma_records;
    const mg_prefill = @import("hip_records_mg_prefill.zig").records;
    const draft_ext = @import("hip_records_draft_ext.zig").records;
    const mg_txt = @import("hip_records_muse_glimmer.zig").records;
    const mg_attn = @import("hip_records_mg_attention.zig").records;
    const mg_vis = @import("hip_records_muse_glimmer_vision.zig").records;
    const exl3_grp = @import("hip_records_exl3_grouped.zig").records;
    const p2p = @import("hip_records_p2p.zig").records;
    const hs_ext = @import("hip_records_head_screen_ext.zig").records;
    const start = hip.base_records.len + routed.len + fnd.len + hs.len + m24.len;
    const wmma_start = start + sioq.len;
    const mg_start = wmma_start + nvfp4_wmma.len;
    const draft_start = mg_start + mg_prefill.len;
    const txt_start = draft_start + draft_ext.len;
    const attn_start = txt_start + mg_txt.len;
    const vis_start = attn_start + mg_attn.len;
    const grp_start = vis_start + mg_vis.len;
    const p2p_start = grp_start + exl3_grp.len;
    const hs_ext_start = p2p_start + p2p.len;
    try std.testing.expectEqual(hs_ext_start + hs_ext.len, hip.records.len);
    inline for (.{ .{ sioq, start }, .{ nvfp4_wmma, wmma_start }, .{ mg_prefill, mg_start }, .{ draft_ext, draft_start }, .{ mg_txt, txt_start }, .{ mg_attn, attn_start }, .{ mg_vis, vis_start }, .{ exl3_grp, grp_start }, .{ p2p, p2p_start }, .{ hs_ext, hs_ext_start } }) |pair| {
        for (pair[0], hip.records[pair[1]..][0..pair[0].len]) |expected, actual| {
            try std.testing.expect(std.meta.eql(expected, actual));
            var count: usize = 0;
            for (hip.records) |r| if (std.mem.eql(u8, r.launch.symbol, expected.launch.symbol)) {
                count += 1;
            };
            try std.testing.expectEqual(@as(usize, 1), count);
        }
    }
}
