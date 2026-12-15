//! Source-only fast_norm fold and norm-site checks that need no Vulkan headers, shader compiler or device.
const std = @import("std");
const sources = @import("vulkan_comp_sources");
const select = @import("norm_select.zig");
const t = std.testing;

test "fast_norm folds run every shuffle in uniform control flow" {
    inline for (.{ sources.fast_norm, sources.fast_norm_gated }) |src| {
        const start = std.mem.indexOf(u8, src, "#ifdef SUBGROUP_FOLD\n        //").?;
        const fold = src[start .. std.mem.indexOf(u8, src[start..], "#else").? + start];
        try t.expect(std.mem.indexOf(u8, fold, "float p = lid < 32u") != null);
        try t.expect(std.mem.indexOf(u8, fold, "precise") == null);
        try t.expect(std.mem.indexOf(u8, fold, "if (lid == 0u) reduced = p;") != null);
        try t.expect(std.mem.indexOf(u8, fold, "if (lid < 32u)") == null);
        try t.expect(std.mem.indexOf(u8, fold, "subgroupElect") == null);
    }
}

const Frame = struct { fold: bool, keep: bool };

/// The text a build without SUBGROUP_FOLD compiles: SUBGROUP_FOLD-only lines and their directives removed.
fn defaultSource(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var stack: [16]Frame = undefined;
    var depth: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const d = std.mem.trim(u8, line, " \t");
        var directive = true;
        if (std.mem.startsWith(u8, d, "#if")) {
            if (depth == stack.len) return error.SourceFormat;
            const fold = std.mem.eql(u8, d, "#ifdef SUBGROUP_FOLD") or std.mem.eql(u8, d, "#ifndef SUBGROUP_FOLD");
            stack[depth] = .{ .fold = fold, .keep = !std.mem.eql(u8, d, "#ifdef SUBGROUP_FOLD") };
            depth += 1;
            directive = fold;
        } else if (std.mem.startsWith(u8, d, "#el")) {
            if (depth == 0) return error.SourceFormat;
            if (stack[depth - 1].fold) {
                if (!std.mem.eql(u8, d, "#else")) return error.SourceFormat;
                stack[depth - 1].keep = !stack[depth - 1].keep;
            } else directive = false;
        } else if (std.mem.startsWith(u8, d, "#endif")) {
            if (depth == 0) return error.SourceFormat;
            depth -= 1;
            directive = stack[depth].fold;
        } else directive = false;
        if (directive) continue;
        const kept = for (stack[0..depth]) |frame| {
            if (!frame.keep) break false;
        } else true;
        if (!kept) continue;
        try out.appendSlice(allocator, line);
        try out.append(allocator, '\n');
    }
    if (depth != 0) return error.SourceFormat;
    return out.toOwnedSlice(allocator);
}

/// The default image keeps the plain tree: no subgroup ops and no qualifier that pins contraction.
fn ungated(text: []const u8) !void {
    const plain = try defaultSource(t.allocator, text);
    defer t.allocator.free(plain);
    if (std.mem.indexOf(u8, plain, "for (uint s = 128u; s > 0u; s >>= 1u)") == null) return error.SourceFormat;
    if (std.mem.indexOf(u8, plain, "subgroup") != null) return error.UngatedFold;
    if (std.mem.indexOf(u8, plain, "precise") != null or std.mem.indexOf(u8, plain, "NoContraction") != null) return error.UngatedQualifier;
}

test "norm default source: the SUBGROUP_FOLD-off text keeps the tree with no ungated qualifier" {
    inline for (.{ sources.fast_norm, sources.fast_norm_gated }) |text| try ungated(text);
}

test "norm default source: a precise accumulator or an ungated shuffle is rejected" {
    inline for (.{ sources.fast_norm, sources.fast_norm_gated }) |text| {
        const acc = try std.mem.replaceOwned(u8, t.allocator, text, "float acc = 0.0;", "precise float acc = 0.0;");
        defer t.allocator.free(acc);
        try t.expect(!std.mem.eql(u8, acc, text));
        try t.expectError(error.UngatedQualifier, ungated(acc));
        const tree = try std.mem.replaceOwned(u8, t.allocator, text, "if (lid < s) red[lid] += red[lid + s];", "if (lid < s) { precise float r = red[lid] + red[lid + s]; red[lid] = r; }");
        defer t.allocator.free(tree);
        try t.expect(!std.mem.eql(u8, tree, text));
        try t.expectError(error.UngatedQualifier, ungated(tree));
        // The same qualifier inside the fold branch only is not part of the default image.
        const fold = try std.mem.replaceOwned(u8, t.allocator, text, "float p = lid < 32u", "precise float p = lid < 32u");
        defer t.allocator.free(fold);
        try ungated(fold);
        const ext = try std.mem.replaceOwned(u8, t.allocator, text, "#ifdef SUBGROUP_FOLD\n#extension", "#ifdef ORACLE_NOT_FOLD\n#extension");
        defer t.allocator.free(ext);
        try t.expectError(error.UngatedFold, ungated(ext));
    }
}

/// Each production init reads the opt-in, gates it on shuffle32 and routes every named site through pick.
fn wired(text: []const u8, names: []const []const u8) !void {
    for ([_][]const u8{
        "const sg_opt = norm_sg_optin.fromProcess() catch return error.Invalid;",
        "const sg = sg_opt and subgroup.shuffle32(dev.features, dev.v11, dev.v13);",
    }) |line| if (std.mem.count(u8, text, line) != 1) return error.SiteWiring;
    var buf: [96]u8 = undefined;
    for (names) |name| {
        const call = try std.fmt.bufPrint(&buf, "norm_select.pick(shaders, \"{s}\", sg)", .{name});
        if (std.mem.count(u8, text, call) != 1) return error.SiteWiring;
        const raw = try std.fmt.bufPrint(&buf, "shaders.{s}_sg", .{name});
        if (std.mem.indexOf(u8, text, raw) != null) return error.SiteWiring;
    }
}

test "norm sites: norm_mlp wires four ordinary sites and gdn two gated sites through the tested choice" {
    try wired(sources.norm_mlp_zig, &select.ordinary);
    try wired(sources.gdn_zig, &select.gated);
}

test "norm sites: a site that bypasses the opt-in or the capability check is rejected" {
    const forced = try std.mem.replaceOwned(u8, t.allocator, sources.norm_mlp_zig, "\"norm_f32_in\", sg)", "\"norm_f32_in\", true)");
    defer t.allocator.free(forced);
    try t.expectError(error.SiteWiring, wired(forced, &select.ordinary));
    const ungate = try std.mem.replaceOwned(u8, t.allocator, sources.gdn_zig, "sg_opt and subgroup.shuffle32(", "sg_opt or subgroup.shuffle32(");
    defer t.allocator.free(ungate);
    try t.expectError(error.SiteWiring, wired(ungate, &select.gated));
}
