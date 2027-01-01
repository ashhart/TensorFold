//! Shared request-capacity calculations for paged Qwen4 admission.
const std = @import("std");
const kv = @import("core").kv_pool;

pub const paged_execution_refusal = "TF_QWEN4_KV_PAGES is not qualified with loop4hc or HC cascade";
pub fn pagedExecutionRefusal(paged: bool, loop4hc: bool, hc_cascade: bool) ?[]const u8 {
    return if (paged and (loop4hc or hc_cascade)) paged_execution_refusal else null;
}
pub fn requestPagesAfterPrefix(layout: kv.Layout, tokens: u64, reusable_prefix_pages: usize) usize {
    return layout.pages(tokens) -| reusable_prefix_pages;
}
pub fn requestPagesForFit(layout: kv.Layout, tokens: u64, reusable_prefix_pages: usize, reclaimable_prefix_pages: usize) usize {
    return std.math.add(usize, requestPagesAfterPrefix(layout, tokens, reusable_prefix_pages), reclaimable_prefix_pages) catch std.math.maxInt(usize);
}
pub fn requestExceedsCapacity(layout: kv.Layout, tokens: u64, capacity_pages: usize) bool {
    return layout.pages(tokens) > capacity_pages;
}
pub fn effectiveSingleRequestTokens(logical_context: u64, capacity_pages: usize, page_tokens: u32) u64 {
    const pages = std.math.cast(u64, capacity_pages) orelse return logical_context;
    const physical = std.math.mul(u64, pages, page_tokens) catch std.math.maxInt(u64);
    return @min(logical_context, physical);
}

test "Qwen4 paged execution refuses loop4hc and HC cascade plans" {
    try std.testing.expect(pagedExecutionRefusal(false, true, true) == null);
    try std.testing.expect(pagedExecutionRefusal(true, false, false) == null);
    try std.testing.expectEqualStrings(paged_execution_refusal, pagedExecutionRefusal(true, true, false).?);
    try std.testing.expectEqualStrings(paged_execution_refusal, pagedExecutionRefusal(true, false, true).?);
    try std.testing.expectEqualStrings(paged_execution_refusal, pagedExecutionRefusal(true, true, true).?);
}

test "Qwen4 admission separates new pages, cache-held pages, and total capacity" {
    const layout: kv.Layout = .{ .fixed_bytes = 0, .token_bytes = 1, .page_tokens = 16, .snap_bytes = 0 };
    try std.testing.expectEqual(@as(usize, 10), requestPagesAfterPrefix(layout, 145, 0));
    try std.testing.expectEqual(@as(usize, 7), requestPagesAfterPrefix(layout, 145, 3));
    try std.testing.expect(requestPagesAfterPrefix(layout, 145, 0) > 7);
    try std.testing.expect(requestPagesAfterPrefix(layout, 145, 3) <= 7);
    try std.testing.expectEqual(@as(usize, 10), requestPagesForFit(layout, 145, 3, 3));
    try std.testing.expectEqual(@as(usize, 7), requestPagesForFit(layout, 145, 3, 0));
    try std.testing.expect(requestExceedsCapacity(layout, 145, 7));
    try std.testing.expect(!requestExceedsCapacity(layout, 145, 10));
    try std.testing.expectEqual(@as(usize, 0), requestPagesAfterPrefix(layout, 145, 11));
    const effective = effectiveSingleRequestTokens(145, 7, layout.page_tokens);
    try std.testing.expectEqual(@as(u64, 112), effective);
    try std.testing.expect(!requestExceedsCapacity(layout, effective, 7));
    try std.testing.expect(requestExceedsCapacity(layout, effective + 1, 7));
    try std.testing.expectEqual(@as(u64, 145), effectiveSingleRequestTokens(145, 10, layout.page_tokens));
}
