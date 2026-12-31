const builtin = @import("builtin");
const std = @import("std");
const t = std.testing;
const st = @import("session_cmd_test.zig");

test "session_cmd: thaw with --out in a missing directory leaves the chain untouched" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const s = try st.l30Setup(a, io, &tmp);
    const snap1 = try std.fmt.allocPrint(a, "{s}/snap1.tfsnap", .{s.base});
    const snap2 = try std.fmt.allocPrint(a, "{s}/snap2.tfsnap", .{s.base});
    const snap2_bad = try std.fmt.allocPrint(a, "{s}/nope/snap2.tfsnap", .{s.base});
    const receipt2 = try std.fmt.allocPrint(a, "{s}/receipt2.json", .{s.base});
    const chain = try std.fmt.allocPrint(a, "{s}/chain.json", .{s.base});
    const fz = try st.call(a, io, &.{
        "freeze", "--model", s.model,   "--tokens", st.REVIEW_TOKS, "--steps",     "3",
        "--out",  snap1,     "--chain", chain,      "--session-id", "sess-cli-p1",
    });
    try t.expectEqual(@as(u8, 0), fz.rc);
    const before = try std.Io.Dir.cwd().readFileAlloc(io, chain, a, .limited(1 << 20));
    const bad = try st.call(a, io, &.{
        "thaw",  "--model", s.model,   "--in", snap1,       "--steps", "3",
        "--out", snap2_bad, "--chain", chain,  "--receipt", receipt2,
    });
    try t.expectEqual(@as(u8, 1), bad.rc);
    try t.expect(std.mem.indexOf(u8, bad.err, "--out") != null);
    const after = try std.Io.Dir.cwd().readFileAlloc(io, chain, a, .limited(1 << 20));
    try t.expectEqualStrings(before, after);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, snap2_bad, .{}));
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, receipt2, .{}));
    const retry = try st.call(a, io, &.{
        "thaw", "--model", s.model, "--in", snap1, "--steps", "3", "--out", snap2, "--chain", chain,
    });
    try t.expectEqual(@as(u8, 0), retry.rc);
    try t.expect(std.mem.indexOf(u8, retry.out, "\"chain_turn\":1") != null);
}

test "session_cmd: a relative destination aliasing an absolute one is refused with exit 2" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const s = try st.l30Setup(a, io, &tmp);
    const saved = try std.process.currentPathAlloc(io, a);
    defer std.process.setCurrentPath(io, saved) catch {};
    try std.process.setCurrentPath(io, s.base);
    const abs_dst = try std.fmt.allocPrint(a, "{s}/both.json", .{s.base});
    const fz = try st.call(a, io, &.{
        "freeze", "--model",   s.model,   "--tokens", st.REVIEW_TOKS, "--steps",        "3",
        "--out",  "both.json", "--chain", abs_dst,    "--session-id", "sess-cli-alias",
    });
    try t.expectEqual(@as(u8, 2), fz.rc);
    try t.expect(std.mem.indexOf(u8, fz.err, "distinct") != null);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, abs_dst, .{}));
    const snap1 = try std.fmt.allocPrint(a, "{s}/snap1.tfsnap", .{s.base});
    const chain_abs = try std.fmt.allocPrint(a, "{s}/chain-r5.json", .{s.base});
    const fz2 = try st.call(a, io, &.{
        "freeze", "--model", s.model,   "--tokens", st.REVIEW_TOKS, "--steps",         "3",
        "--out",  snap1,     "--chain", chain_abs,  "--session-id", "sess-cli-alias2",
    });
    try t.expectEqual(@as(u8, 0), fz2.rc);
    const before = try std.Io.Dir.cwd().readFileAlloc(io, chain_abs, a, .limited(1 << 20));
    const th = try st.call(a, io, &.{
        "thaw",  "--model",       s.model,   "--in",    snap1, "--steps", "3",
        "--out", "chain-r5.json", "--chain", chain_abs,
    });
    try t.expectEqual(@as(u8, 2), th.rc);
    try t.expect(std.mem.indexOf(u8, th.err, "distinct") != null);
    const after = try std.Io.Dir.cwd().readFileAlloc(io, chain_abs, a, .limited(1 << 20));
    try t.expectEqualStrings(before, after);
}

test "session_cmd: hard-linked destination paths are refused with exit 2" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const s = try st.l30Setup(a, io, &tmp);
    const snap1 = try std.fmt.allocPrint(a, "{s}/snap1.tfsnap", .{s.base});
    const chain = try std.fmt.allocPrint(a, "{s}/chain-r6.json", .{s.base});
    const chain_alias = try std.fmt.allocPrint(a, "{s}/chain-alias.json", .{s.base});
    const receipt_alias = try std.fmt.allocPrint(a, "{s}/receipt-alias.json", .{s.base});
    const chain2 = try std.fmt.allocPrint(a, "{s}/chain-r6b.json", .{s.base});
    const fz = try st.call(a, io, &.{
        "freeze", "--model", s.model,   "--tokens", st.REVIEW_TOKS, "--steps",     "3",
        "--out",  snap1,     "--chain", chain,      "--session-id", "sess-cli-hl",
    });
    try t.expectEqual(@as(u8, 0), fz.rc);
    try std.Io.Dir.cwd().hardLink(chain, std.Io.Dir.cwd(), chain_alias, io, .{});
    const before = try std.Io.Dir.cwd().readFileAlloc(io, chain, a, .limited(1 << 20));
    const th = try st.call(a, io, &.{
        "thaw",  "--model",   s.model,   "--in", snap1, "--steps", "3",
        "--out", chain_alias, "--chain", chain,
    });
    try t.expectEqual(@as(u8, 2), th.rc);
    try t.expect(std.mem.indexOf(u8, th.err, "distinct") != null);
    const after = try std.Io.Dir.cwd().readFileAlloc(io, chain, a, .limited(1 << 20));
    try t.expectEqualStrings(before, after);
    try std.Io.Dir.cwd().hardLink(snap1, std.Io.Dir.cwd(), receipt_alias, io, .{});
    const fz2 = try st.call(a, io, &.{
        "freeze",       "--model", s.model,     "--tokens",    st.REVIEW_TOKS, "--steps", "3",
        "--out",        snap1,     "--receipt", receipt_alias, "--chain",      chain2,    "--session-id",
        "sess-cli-hl2",
    });
    try t.expectEqual(@as(u8, 2), fz2.rc);
    try t.expect(std.mem.indexOf(u8, fz2.err, "distinct") != null);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, chain2, .{}));
}
