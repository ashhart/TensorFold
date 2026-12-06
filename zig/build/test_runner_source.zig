//! Generates a patched test_runner.zig with runtime --tf-filter= support and optional macOS zero-frame tracking.
const std = @import("std");

fn replaceExact(a: std.mem.Allocator, source: []const u8, before: []const u8, after: []const u8, expected: usize) ![]u8 {
    if (std.mem.count(u8, source, before) != expected) return error.UnsupportedTestRunner;
    return std.mem.replaceOwned(u8, a, source, before, after);
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 3 or args.len > 4) return error.BadArguments;
    const zero_frame = if (args.len == 4) blk: {
        if (std.mem.eql(u8, args[3], "--zero-frame")) break :blk true;
        if (std.mem.eql(u8, args[3], "--filter-only")) break :blk false;
        return error.BadArguments;
    } else true;

    var out = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], a, .limited(1024 * 1024));

    if (zero_frame) {
        const alloc_before = "testing.allocator_instance = .init(std.heap.page_allocator, .{";
        out = try replaceExact(a, out, alloc_before, alloc_before ++ " .stack_trace_frames = 0,", 5);
    }

    // 1. Add dynamic filter state and helper right after log_err_count.
    out = try replaceExact(
        a,
        out,
        "var log_err_count: usize = 0;",
        "var log_err_count: usize = 0;\n" ++
            "var tf_filters: std.ArrayList([]const u8) = .empty;\n" ++
            "var tf_selected: std.ArrayList(usize) = .empty;\n" ++
            "var tf_selected_ready: bool = false;\n" ++
            "var tf_shard_index: usize = 0;\n" ++
            "var tf_shard_count: usize = 1;\n" ++
            "fn tfIsUnnamed(name: []const u8) bool {\n" ++
            "    const idx = std.mem.lastIndexOf(u8, name, \".test_\") orelse return false;\n" ++
            "    const suffix = name[idx + \".test_\".len ..];\n" ++
            "    if (suffix.len == 0) return false;\n" ++
            "    for (suffix) |c| if (c < '0' or c > '9') return false;\n" ++
            "    return true;\n" ++
            "}\n" ++
            "fn tfMatches(name: []const u8) bool {\n" ++
            "    if (tf_filters.items.len == 0 or tfIsUnnamed(name)) return true;\n" ++
            "    for (tf_filters.items) |flt| {\n" ++
            "        if (std.mem.indexOf(u8, name, flt) != null) return true;\n" ++
            "    }\n" ++
            "    return false;\n" ++
            "}\n" ++
            "fn tfSelected(name: []const u8, index: usize) bool {\n" ++
            "    if (tf_shard_count > 1 and (index % tf_shard_count) != tf_shard_index) return false;\n" ++
            "    return tfMatches(name);\n" ++
            "}\n" ++
            "fn tfEnsureSelected() !void {\n" ++
            "    if (tf_selected_ready) return;\n" ++
            "    tf_selected.clearRetainingCapacity();\n" ++
            "    for (builtin.test_functions, 0..) |test_fn, orig_i| {\n" ++
            "        if (tfSelected(test_fn.name, orig_i)) try tf_selected.append(std.heap.page_allocator, orig_i);\n" ++
            "    }\n" ++
            "    tf_selected_ready = true;\n" ++
            "}",
        1,
    );

    // 2. Parse repeatable --tf-filter=<substr> flags alongside --listen=-, --seed=, --cache-dir=.
    out = try replaceExact(
        a,
        out,
        "        } else if (std.mem.startsWith(u8, arg, \"--cache-dir\")) {\n" ++
            "            opt_cache_dir = arg[\"--cache-dir=\".len..];",
        "        } else if (std.mem.startsWith(u8, arg, \"--cache-dir\")) {\n" ++
            "            opt_cache_dir = arg[\"--cache-dir=\".len..];\n" ++
            "        } else if (std.mem.startsWith(u8, arg, \"--tf-filter=\")) {\n" ++
            "            tf_filters.append(std.heap.page_allocator, arg[\"--tf-filter=\".len..]) catch @panic(\"OOM\");\n" ++
            "        } else if (std.mem.startsWith(u8, arg, \"--tf-shard=\")) {\n" ++
            "            const spec = arg[\"--tf-shard=\".len..];\n" ++
            "            const slash = std.mem.indexOfScalar(u8, spec, '/') orelse @panic(\"bad --tf-shard\");\n" ++
            "            tf_shard_index = std.fmt.parseInt(usize, spec[0..slash], 10) catch @panic(\"bad --tf-shard\");\n" ++
            "            tf_shard_count = std.fmt.parseInt(usize, spec[slash + 1 ..], 10) catch @panic(\"bad --tf-shard\");\n" ++
            "            if (tf_shard_count == 0 or tf_shard_index >= tf_shard_count) @panic(\"bad --tf-shard\");",
        1,
    );

    // 3. Filter reported metadata in server mode and maintain reported->builtin index mapping.
    out = try replaceExact(
        a,
        out,
        "                const test_fns = builtin.test_functions;\n" ++
            "                const names = try gpa.alloc(u32, test_fns.len);\n" ++
            "                defer gpa.free(names);\n" ++
            "                const expected_panic_msgs = try gpa.alloc(u32, test_fns.len);\n" ++
            "                defer gpa.free(expected_panic_msgs);\n" ++
            "\n" ++
            "                for (test_fns, names, expected_panic_msgs) |test_fn, *name, *expected_panic_msg| {\n" ++
            "                    name.* = @intCast(string_bytes.items.len);\n" ++
            "                    try string_bytes.ensureUnusedCapacity(gpa, test_fn.name.len + 1);\n" ++
            "                    string_bytes.appendSliceAssumeCapacity(test_fn.name);\n" ++
            "                    string_bytes.appendAssumeCapacity(0);\n" ++
            "                    expected_panic_msg.* = 0;\n" ++
            "                }",
        "                const test_fns = builtin.test_functions;\n" ++
            "                try tfEnsureSelected();\n" ++
            "                const names = try gpa.alloc(u32, tf_selected.items.len);\n" ++
            "                defer gpa.free(names);\n" ++
            "                const expected_panic_msgs = try gpa.alloc(u32, tf_selected.items.len);\n" ++
            "                defer gpa.free(expected_panic_msgs);\n" ++
            "\n" ++
            "                for (tf_selected.items, names, expected_panic_msgs) |orig_i, *name, *expected_panic_msg| {\n" ++
            "                    const test_fn = test_fns[orig_i];\n" ++
            "                    name.* = @intCast(string_bytes.items.len);\n" ++
            "                    try string_bytes.ensureUnusedCapacity(gpa, test_fn.name.len + 1);\n" ++
            "                    string_bytes.appendSliceAssumeCapacity(test_fn.name);\n" ++
            "                    string_bytes.appendAssumeCapacity(0);\n" ++
            "                    expected_panic_msg.* = 0;\n" ++
            "                }",
        1,
    );

    // 4. Map reported test index back to builtin.test_functions index in .run_test.
    out = try replaceExact(
        a,
        out,
        "                const test_fn = builtin.test_functions[index];",
        "                try tfEnsureSelected();\n" ++
            "                const test_fn = builtin.test_functions[tf_selected.items[index]];",
        1,
    );

    // 5. Filter terminal mode runs too (when invoked directly without --listen=-).
    out = try replaceExact(
        a,
        out,
        "    for (test_fn_list, 0..) |test_fn, i| {",
        "    for (test_fn_list, 0..) |test_fn, i| {\n" ++
            "        if (!tfSelected(test_fn.name, i)) continue;",
        1,
    );

    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[2], .data = out });
}
