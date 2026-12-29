//! Static FITQ 2.0 Metal kernel-symbol check for macro-expanded and direct MSL entry points.
const std = @import("std");

pub fn defines(source: []const u8, symbol: []const u8) bool {
    var buf: [160]u8 = undefined;
    const literal = std.fmt.bufPrint(&buf, "void {s}(", .{symbol}) catch return false;
    if (std.mem.indexOf(u8, source, literal) != null) return true;

    const prefix = "tf_fitq2_gemv_bw_";
    if (!std.mem.startsWith(u8, symbol, prefix)) return false;
    const rest = symbol[prefix.len..];
    const split = std.mem.indexOfScalar(u8, rest, '_') orelse return false;
    const name = rest[0..split];
    const suffix = rest[split + 1 ..];
    const is_it2 = std.mem.eql(u8, name, "fq3") or std.mem.eql(u8, name, "fq4");
    const macro = if (is_it2) "TF_FQ2_DEF_IT2" else "TF_FQ2_DEF_APEX";
    const invocation = std.fmt.bufPrint(&buf, "\n{s}({s},", .{ macro, name }) catch return false;
    if (std.mem.indexOf(u8, source, invocation) == null) return false;
    const define = std.fmt.bufPrint(&buf, "#define {s}(", .{macro}) catch return false;
    const start = std.mem.indexOf(u8, source, define) orelse return false;
    const next_def = std.mem.indexOfPos(u8, source, start + 1, "\n#define ") orelse source.len;
    const next_inv = std.mem.indexOfPos(u8, source, start, "\nTF_FQ2_DEF_") orelse source.len;
    const body = source[start..@min(next_def, next_inv)];
    for ([_][]const u8{ "TF_FQ2_K32", "TF_FQ2_K64", "TF_FQ2_K128" }) |qual| {
        const decl = std.fmt.bufPrint(&buf, "{s} void {s}##NAME##_{s}(", .{ qual, prefix, suffix }) catch return false;
        if (std.mem.indexOf(u8, body, decl) != null) return true;
    }
    return false;
}
