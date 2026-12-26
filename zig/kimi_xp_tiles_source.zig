//! Kimi K3's routed expert kernels as text: only whole tiles take the unmasked path, the tail keeps its masks.
const std = @import("std");

const kernel_text = @embedFile("kernels/metal/kimi/experts.metal");
const header_text = @embedFile("kernels/metal/core/mxfp4_experts.h");

pub const Error = error{
    WholeTilesNotFloored,
    FullLoopPastWhole,
    FullTileOffWhole,
    TailOnFullPath,
    TailNotGuarded,
    TailWriteUnmasked,
    StageUnmasked,
    ChainUnmasked,
    FullNotDefaultOff,
    FullNotPassedOn,
    OutOfMemory,
};

const kinds = [_]struct { tile: []const u8, args: []const u8 }{
    .{ .tile = "k3_up_tile", .args = "xs, X, pairs, act, a, first, count" },
    .{ .tile = "k3_down_tile", .args = "xs, act, pairs, out, a, first, count" },
};

/// `text` without `//` comments, so a commented-out line can neither satisfy nor break a check.
fn code(gpa: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const end = std.mem.indexOf(u8, line, "//") orelse line.len;
        try out.appendSlice(gpa, line[0..end]);
        try out.append(gpa, '\n');
    }
    return out.toOwnedSlice(gpa);
}

fn once(text: []const u8, needle: []const u8) bool {
    return std.mem.count(u8, text, needle) == 1;
}

/// The kernels' slot loops: `whole` floored to RP, full tiles over [0, whole) from r0, one masked tail from whole.
pub fn checkKernel(gpa: std.mem.Allocator, text: []const u8) Error!void {
    const c = try code(gpa, text);
    defer gpa.free(c);
    if (std.mem.count(u8, c, "const uint whole = count / RP * RP;") != kinds.len) return error.WholeTilesNotFloored;
    if (std.mem.count(u8, c, "_tile<RP, true>(") != kinds.len) return error.TailOnFullPath;
    if (std.mem.count(u8, c, "_tile<RP, false>(") != kinds.len) return error.TailNotGuarded;
    for (kinds) |k| {
        var buf: [256]u8 = undefined;
        const loop = std.fmt.bufPrint(&buf, "for (uint r0 = 0; r0 < whole; r0 += RP)\n    {s}<RP, true>(", .{k.tile}) catch unreachable;
        if (!once(c, loop)) return error.FullLoopPastWhole;
        var buf2: [256]u8 = undefined;
        const full = std.fmt.bufPrint(&buf2, "{s}<RP, true>({s}, r0, n, c,", .{ k.tile, k.args }) catch unreachable;
        if (!once(c, full)) return error.FullTileOffWhole;
        var buf3: [256]u8 = undefined;
        const tail = std.fmt.bufPrint(&buf3, "if (whole < count) {s}<RP, false>({s}, whole, n, c,", .{ k.tile, k.args }) catch unreachable;
        if (!once(c, tail)) return error.TailNotGuarded;
    }
    if (std.mem.count(u8, c, "if (c == 0 && (FULL || uint(r) < rn)) ") != kinds.len) return error.TailWriteUnmasked;
    if (std.mem.count(u8, c, "k3_stage<RP, FULL>(") != kinds.len) return error.FullNotPassedOn;
    if (!once(c, "k3_xp_chains<RP, 2, FULL>(") or !once(c, "k3_xp_chains<RP, 1, FULL>(")) return error.FullNotPassedOn;
}

/// The shared staging and chains: masked unless FULL, and FULL off by default for every other caller.
pub fn checkHeader(gpa: std.mem.Allocator, text: []const u8) Error!void {
    const c = try code(gpa, text);
    defer gpa.free(c);
    if (!once(c, "const uint rn = FULL ? uint(RP) : min(uint(RP), count - r0);")) return error.StageUnmasked;
    if (!once(c, "if (!FULL && uint(r) >= rn) break;")) return error.ChainUnmasked;
    if (!once(c, "template <int RP, bool FULL = false>\ninline uint k3_stage(")) return error.FullNotDefaultOff;
    if (!once(c, "template <int RP, int NW, bool FULL = false>\ninline void k3_xp_chains(")) return error.FullNotDefaultOff;
}

test "the routed expert kernels and their shared header pass as written" {
    try checkKernel(std.testing.allocator, kernel_text);
    try checkHeader(std.testing.allocator, header_text);
}

const Plant = struct { from: []const u8, to: []const u8, want: Error };

fn planted(gpa: std.mem.Allocator, text: []const u8, p: Plant, check: *const fn (std.mem.Allocator, []const u8) Error!void) !void {
    if (std.mem.count(u8, text, p.from) == 0) return error.PlantMissing;
    const bad = try std.mem.replaceOwned(u8, gpa, text, p.from, p.to);
    defer gpa.free(bad);
    try std.testing.expectError(p.want, check(gpa, bad));
}

test "planted faults: a tail on the full path, unfloored or overrun whole tiles, dropped masks are refused" {
    const gpa = std.testing.allocator;
    const kernel_plants = [_]Plant{
        .{ .from = "if (whole < count) k3_up_tile<RP, false>", .to = "if (whole < count) k3_up_tile<RP, true>", .want = error.TailOnFullPath },
        .{ .from = "if (whole < count) k3_down_tile<RP, false>", .to = "k3_down_tile<RP, false>", .want = error.TailNotGuarded },
        .{ .from = "const uint whole = count / RP * RP;", .to = "const uint whole = (count + RP - 1) / RP * RP;", .want = error.WholeTilesNotFloored },
        .{ .from = "r0 < whole; r0 += RP)\n    k3_down_tile", .to = "r0 < count; r0 += RP)\n    k3_down_tile", .want = error.FullLoopPastWhole },
        .{ .from = "count, r0, n, c, t, nsg * 32, wp, ws);\n  if (whole < count) k3_up", .to = "count, r0 + 1, n, c, t, nsg * 32, wp, ws);\n  if (whole < count) k3_up", .want = error.FullTileOffWhole },
        .{ .from = "if (c == 0 && (FULL || uint(r) < rn)) out", .to = "if (c == 0) out", .want = error.TailWriteUnmasked },
        .{ .from = "k3_stage<RP, FULL>(xs, act", .to = "k3_stage<RP, true>(xs, act", .want = error.FullNotPassedOn },
        .{ .from = "  if (whole < count) k3_up_tile", .to = "  // if (whole < count) k3_up_tile", .want = error.TailNotGuarded },
    };
    for (kernel_plants) |p| try planted(gpa, kernel_text, p, &checkKernel);
    const header_plants = [_]Plant{
        .{ .from = "FULL ? uint(RP) : min(uint(RP), count - r0)", .to = "uint(RP)", .want = error.StageUnmasked },
        .{ .from = "if (!FULL && uint(r) >= rn) break;", .to = "", .want = error.ChainUnmasked },
        .{ .from = "if (!FULL && uint(r) >= rn) break;", .to = "// if (!FULL && uint(r) >= rn) break;", .want = error.ChainUnmasked },
        .{ .from = "template <int RP, bool FULL = false>", .to = "template <int RP, bool FULL = true>", .want = error.FullNotDefaultOff },
        .{ .from = "template <int RP, int NW, bool FULL = false>", .to = "template <int RP, int NW, bool FULL>", .want = error.FullNotDefaultOff },
    };
    for (header_plants) |p| try planted(gpa, header_text, p, &checkHeader);
}
