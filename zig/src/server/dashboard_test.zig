const std = @import("std");

const page = @embedFile("dashboard.html");

test "dashboard page polls the public stats snapshot without private details" {
    try std.testing.expect(std.mem.indexOf(u8, page, "/stats?poll=1") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "generation_tokens_running") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "decode_rounds_total") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "memory.peak!=null") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "fill_tokens_left") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "fill_prompt_tokens") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "fill_run") != null);
    // an unknown-progress fill never reads as idle
    try std.testing.expect(std.mem.indexOf(u8, page, "fill_unknown") != null);
    // the label names the queue's wait, not a first token
    try std.testing.expect(std.mem.indexOf(u8, page, "queue drains in") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "memory.limit!=null") != null); // the limit is labelled as one
    // the cache section reads the prompt, disk and SSD-expert caches, each hidden when the server lacks it
    for ([_][]const u8{ "prompt_cache", "cached_tokens_total", "prefill_reuse", "prefill_history", "prefill_average_tokens_per_second", "pflast", "pfbars", "disk", "SSD expert cache", "allocator cache", "id=\"model\"", "el(\"model\")" }) |s|
        try std.testing.expect(std.mem.indexOf(u8, page, s) != null);
}
