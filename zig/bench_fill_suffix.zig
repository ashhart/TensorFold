//! ABBA: `zig run bench_fill_suffix.zig -O ReleaseFast -lc -- <len> <iters> 16 4 32 8 [period]` (0 = random).
const std = @import("std");
const fill = @import("src/core/lanes/fill.zig");

fn referenceCandidates(a: std.mem.Allocator, context: []const u32, longest: usize, shortest: usize, span: usize, most: usize) ![]fill.Proposal {
    var out: std.ArrayList(fill.Proposal) = .empty;
    errdefer {
        for (out.items) |p| a.free(p.tokens);
        out.deinit(a);
    }
    if (context.len < shortest + 1 or shortest == 0) return out.toOwnedSlice(a);
    var n = @min(longest, context.len - 1);
    while (n >= shortest and out.items.len < most) : (n -= 1) {
        const tail = context[context.len - n ..];
        var i = context.len - n;
        while (i > 0 and out.items.len < most) {
            i -= 1;
            if (!std.mem.eql(u32, context[i .. i + n], tail)) continue;
            const next = context[i + n .. @min(i + n + span, context.len)];
            if (seenA(out.items, next)) continue;
            try out.append(a, .{ .tokens = try a.dupe(u32, next), .weight = @floatFromInt(n) });
        }
    }
    return out.toOwnedSlice(a);
}

fn seenA(have: []const fill.Proposal, next: []const u32) bool {
    for (have) |p| if (std.mem.eql(u32, p.tokens, next)) return true;
    return false;
}

fn same(want: []const fill.Proposal, got: []const fill.Proposal) bool {
    if (want.len != got.len) return false;
    for (want, got) |w, g| {
        if (w.weight != g.weight or w.recalled != g.recalled or !std.mem.eql(u32, w.tokens, g.tokens)) return false;
    }
    return true;
}

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const len: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 8192;
    const iters: usize = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 9;
    // the production call: windows.zig candidates() -> longest_graft 16, cfg.fill_match, room, most 8
    const longest: usize = if (args.len > 3) try std.fmt.parseInt(usize, args[3], 10) else 16;
    const shortest: usize = if (args.len > 4) try std.fmt.parseInt(usize, args[4], 10) else 4;
    const span: usize = if (args.len > 5) try std.fmt.parseInt(usize, args[5], 10) else 32;
    const most: usize = if (args.len > 6) try std.fmt.parseInt(usize, args[6], 10) else 8;
    const period: u32 = if (args.len > 7) try std.fmt.parseInt(u32, args[7], 10) else 0;

    var rng = std.Random.DefaultPrng.init(0x51ed274b);
    const ctx = try arena.alloc(u32, len);
    for (ctx, 0..) |*t, i| t.* = if (period == 0) rng.random().uintLessThan(u32, 23) else @intCast(i % period);

    var a_ns: i128 = 0;
    var b_ns: i128 = 0;
    var a_med: [64]i128 = undefined;
    var b_med: [64]i128 = undefined;
    var it: usize = 0;
    while (it < iters) : (it += 1) {
        // ABBA
        var t0 = nowNs();
        const ra = try referenceCandidates(arena, ctx, longest, shortest, span, most);
        const ta = nowNs() - t0;
        t0 = nowNs();
        const rb = try fill.suffixCandidates(arena, ctx, longest, shortest, span, most);
        const tb = nowNs() - t0;
        if (!same(ra, rb)) return error.Mismatch;
        t0 = nowNs();
        const rb2 = try fill.suffixCandidates(arena, ctx, longest, shortest, span, most);
        const tb2 = nowNs() - t0;
        t0 = nowNs();
        const ra2 = try referenceCandidates(arena, ctx, longest, shortest, span, most);
        const ta2 = nowNs() - t0;
        if (!same(ra2, rb2)) return error.Mismatch;
        if (!same(ra, ra2)) return error.Mismatch;
        fill.freeProposals(arena, ra);
        fill.freeProposals(arena, ra2);
        fill.freeProposals(arena, rb);
        fill.freeProposals(arena, rb2);
        a_ns += ta + ta2;
        b_ns += tb + tb2;
        if (it < 64) {
            a_med[it] = @divTrunc(ta + ta2, 2);
            b_med[it] = @divTrunc(tb + tb2, 2);
        }
    }
    const calls = @as(i128, @intCast(iters * 2));
    std.debug.print("len={d} iters={d}x2 longest={d} shortest={d} span={d} most={d} period={d}\n", .{ len, iters, longest, shortest, span, most, period });
    std.debug.print("A(rescan)  total {d} us  mean {d} us/call\n", .{ @divTrunc(a_ns, 1000), @divTrunc(a_ns, calls * 1000) });
    std.debug.print("B(single)  total {d} us  mean {d} us/call\n", .{ @divTrunc(b_ns, 1000), @divTrunc(b_ns, calls * 1000) });
    if (a_ns > 0) std.debug.print("B is {d:.2}x A\n", .{@as(f64, @floatFromInt(a_ns)) / @as(f64, @floatFromInt(b_ns))});
}
