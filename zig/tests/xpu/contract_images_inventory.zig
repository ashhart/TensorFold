//! The XPU contract images' inventory: xpu_contract.zig copies what it embeds, prebuilt or generated.
const std = @import("std");

/// Every name the generated `xpu_contract_images.zig` embeds.
pub const embedded = [_][]const u8{ "glue", "tp", "decode", "contract_attn_upstream", "contract_merge_upstream", "contract_controls", "contract_gate_controls", "flashnext_fp8", "flashnext35_gdnexact", "flashnext35_ctrlfast", "flashnext_ultra", "tfq6", "inkling2_attention", "contract_inkling2_upstream", "contract_inkling2_controls", "contract_probe", "contract_inkling2_prep_rsqrt", "contract_inkling2_prep_sqrt", "inkling2_glue", "inkling2_glue_tiny", "contract_inkling2_glue_upstream", "contract_inkling2_glue_c_sum", "contract_inkling2_glue_c_round", "contract_inkling2_glue_c_recip", "contract_inkling2_glue_c_tie", "contract_inkling2_glue_c_slice", "contract_probe_glue", "contract_inkling2_glue_c_fold", "contract_inkling2_glue_c_math" };

/// The names the generated branch compiles with ocloc, from xpu_contract.zig's own lists.
pub const generated = [_][]const u8{ "glue", "tp", "contract_controls", "contract_gate_controls", "decode", "contract_attn_upstream", "contract_merge_upstream", "flashnext_fp8", "flashnext35_gdnexact", "flashnext35_ctrlfast", "flashnext_ultra", "tfq6", "inkling2_attention", "contract_inkling2_upstream", "contract_inkling2_controls", "contract_probe", "contract_inkling2_prep_rsqrt", "contract_inkling2_prep_sqrt", "inkling2_glue", "inkling2_glue_tiny", "contract_inkling2_glue_upstream", "contract_inkling2_glue_c_sum", "contract_inkling2_glue_c_round", "contract_inkling2_glue_c_recip", "contract_inkling2_glue_c_tie", "contract_inkling2_glue_c_slice", "contract_probe_glue", "contract_inkling2_glue_c_fold", "contract_inkling2_glue_c_math" };

test "xpu contract inventory: every embedded image is copied by both branches" {
    for (embedded) |name| {
        var found = false;
        for (generated) |g| if (std.mem.eql(u8, name, g)) {
            found = true;
        };
        try std.testing.expectEqual(true, found);
    }
    for (generated) |name| {
        var found = false;
        for (embedded) |e| if (std.mem.eql(u8, name, e)) {
            found = true;
        };
        try std.testing.expectEqual(true, found);
    }
}

test "xpu contract inventory: the builder's embed list matches the inventory" {
    // xpu_contract.zig passes its module's embed names: an @embedFile with no inventory row, or the reverse, fails
    const names = @import("xpu_contract_inventory_options").embeds;
    try std.testing.expectEqual(embedded.len, names.len);
    for (embedded, names) |e, n| try std.testing.expectEqualStrings(e, n);
}
