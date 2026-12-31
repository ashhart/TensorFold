//! The live resolver with distinct inert image bytes and no CUDA calls.
const std = @import("std");
const limits = @import("contract_limits.zig");

fn resolve(name: []const u8) ![]const u8 {
    return limits.image(name);
}

test "contract image: GLM top1 selects its own image" {
    try std.testing.expectEqualStrings("glm_glue", try resolve("glm_glue"));
}

test "contract image: GLM decode gather-post selects the RoCE gather image" {
    try std.testing.expectEqualStrings("roce_gather", try resolve("roce_gather"));
}

test "contract image: qmm prefill launch fusion selects its own image" {
    try std.testing.expectEqualStrings("qmm_prefill", try resolve("qmm_prefill"));
}

test "contract image: only explicit controls select the controls image" {
    try std.testing.expectEqualStrings("contract_controls", try resolve("contract_controls"));
    try std.testing.expectEqualStrings("h3", try resolve("h3"));
    try std.testing.expectEqualStrings("sample", try resolve("sample"));
    for ([_][]const u8{ "unknown_image", "glm_glu", "", "contract_control", "GLM_GLUE" }) |name|
        try std.testing.expectError(error.UnknownContractImage, resolve(name));
}

test "contract image: every registered DeepSeek image selects distinct matching bytes" {
    const registry = @import("core").contract.registry;
    var names: std.StringHashMapUnmanaged(void) = .empty;
    defer names.deinit(std.testing.allocator);
    for (registry.all_cuda) |r| {
        if (!std.mem.startsWith(u8, r.launch.image, "dsv41_")) continue;
        try std.testing.expectEqualStrings(r.launch.image, try resolve(r.launch.image));
        try names.put(std.testing.allocator, r.launch.image, {});
    }
    try std.testing.expectEqual(@as(usize, 35), names.count());
}

test "contract image: all Qwen4 launches select their own embedded images" {
    const registry = @import("core").contract.registry;
    var names: std.StringHashMapUnmanaged(void) = .empty;
    defer names.deinit(std.testing.allocator);
    var count: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.startsWith(u8, r.launch.image, "qwen4_")) continue;
        try std.testing.expectEqualStrings(r.launch.image, try resolve(r.launch.image));
        try names.put(std.testing.allocator, r.launch.image, {});
        count += 1;
    }
    // Main's 226 launches plus the four prompt-state GDN launches.
    try std.testing.expectEqual(@as(usize, 230), count);
    try std.testing.expectEqual(@as(usize, 6), names.count());
}

test "contract image: every registered CUDA launch and control selects its own image" {
    const core_contract = @import("core").contract;
    const registry = core_contract.registry;
    for (registry.all_cuda ++ registry.cuda_controls ++ core_contract.volta_cuda_records.sm70) |r|
        try std.testing.expectEqualStrings(r.launch.image, try resolve(r.launch.image));
    try std.testing.expectEqualStrings("contract_volta_controls", try resolve("contract_volta_controls"));
}

test "contract image: EXLR8 projection and dense launches select distinct matching bytes" {
    for ([_][]const u8{ "exlr8", "exlr8_dense" }) |name|
        try std.testing.expectEqualStrings(name, try resolve(name));
    for ([_][]const u8{ "exlr8_dens", "EXLR8", "exlr8_controls" }) |name|
        try std.testing.expectError(error.UnknownContractImage, resolve(name));
}

test "contract image: Thor sparse union selects its own embedded image" {
    try std.testing.expectEqualStrings("thor_union", try resolve("thor_union"));
}

test "contract image: Thor VL1 mask selects its own embedded image" {
    try std.testing.expectEqualStrings("thor_vl1_mask", try resolve("thor_vl1_mask"));
}

test "contract image: Gemma MoE selects its embedded image for every new symbol" {
    try std.testing.expectEqualStrings("gemma4_moe", try resolve("gemma4_moe"));
    const cat = @import("core").contract.gemma_moe;
    for (cat.records) |r| try std.testing.expectEqualStrings(r.launch.image, try resolve(r.launch.image));
}

test "contract image: NemoChonk nc_head_screen selects its embedded image for all 14 symbols" {
    try std.testing.expectEqualStrings("nc_head_screen", try resolve("nc_head_screen"));
    const registry = @import("core").contract.registry;
    var count: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.eql(u8, r.launch.image, "nc_head_screen")) continue;
        try std.testing.expectEqualStrings("nc_head_screen", try resolve(r.launch.image));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 14), count);
}

test "contract image: NemoChonk nc_dsa_topk_par selects its embedded image for all 4 symbols" {
    try std.testing.expectEqualStrings("nc_dsa_topk_par", try resolve("nc_dsa_topk_par"));
    const registry = @import("core").contract.registry;
    var count: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.eql(u8, r.launch.image, "nc_dsa_topk_par")) continue;
        try std.testing.expectEqualStrings("nc_dsa_topk_par", try resolve(r.launch.image));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), count);
}

test "contract image: NemoChonk nc_tp selects its embedded image for all 11 symbols" {
    try std.testing.expectEqualStrings("nc_tp", try resolve("nc_tp"));
    const registry = @import("core").contract.registry;
    var count: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.eql(u8, r.launch.image, "nc_tp")) continue;
        try std.testing.expectEqualStrings("nc_tp", try resolve(r.launch.image));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 11), count);
}

test "contract image: NemoChonk vision selects nc_vision for all 9 launches" {
    try std.testing.expectEqualStrings("nc_vision", try resolve("nc_vision"));
    const registry = @import("core").contract.registry;
    var count: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.eql(u8, r.launch.image, "nc_vision")) continue;
        try std.testing.expectEqualStrings("nc_vision", try resolve(r.launch.image));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 9), count);
}

test "contract image: UTQ selects its embedded image for every registered symbol" {
    try std.testing.expectEqualStrings("utq", try resolve("utq"));
    const registry = @import("core").contract.registry;
    var count: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.eql(u8, r.launch.image, "utq")) continue;
        try std.testing.expectEqualStrings("utq", try resolve(r.launch.image));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 137), count);
}

test "contract image: Flash Next INT8-g16 QSA selects flashnext_qsa_int8 for all 12 launches" {
    try std.testing.expectEqualStrings("flashnext_qsa_int8", try resolve("flashnext_qsa_int8"));
    const registry = @import("core").contract.registry;
    var count: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.eql(u8, r.launch.image, "flashnext_qsa_int8")) continue;
        try std.testing.expectEqualStrings("flashnext_qsa_int8", try resolve(r.launch.image));
        count += 1;
    }
    try std.testing.expectEqual(@as(usize, 12), count);
}
