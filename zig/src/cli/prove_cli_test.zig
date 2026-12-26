//! `tensorfold prove` CLI end to end on temporary files: keygen, sign, verify, chain, refusals and exit codes.

const std = @import("std");
const builtin = @import("builtin");
const t = std.testing;
const seal = @import("verify_seal.zig");
const prove = @import("prove.zig");

fn hx(comptime c: u8) []const u8 {
    return comptime &@as([64]u8, @splat(c));
}

fn sealText(a: std.mem.Allocator, url: []const u8, logit: []const u8) ![]u8 {
    var cs: [2]seal.CheckResult = undefined;
    for (&cs, [_]seal.CheckName{ .drafted_equals_plain, .concurrent_equals_solo }) |*c, name| c.* = .{
        .name = name,
        .passed = true,
        .token_count = 32,
        .baseline_token_sha256 = hx('a'),
        .candidate_token_sha256 = hx('a'),
        .baseline_content_sha256 = hx('c'),
        .candidate_content_sha256 = hx('c'),
        .baseline_logit_sha256 = logit,
        .candidate_logit_sha256 = logit,
    };
    return seal.encodeJsonAlloc(a, seal.buildReceipt(url, "demo", seal.sha256Hex("p"), 32, 16, &cs));
}

const Run = struct { code: u8, out: []const u8, err: []const u8 };

fn call(a: std.mem.Allocator, args: []const []const u8) !Run {
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const code = try prove.run(a, t.io, &out.writer, &err.writer, args);
    return .{ .code = code, .out = out.written(), .err = err.written() };
}

test "prove CLI: keygen, sign two backends, verify pinned with every requirement, then chain a second receipt" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", tmp.sub_path[0..] });
    const p = struct {
        fn at(al: std.mem.Allocator, d: []const u8, name: []const u8) ![]const u8 {
            return std.fs.path.join(al, &.{ d, name });
        }
    }.at;
    const key = try p(a, dir, "signer.key");
    const cuda = try p(a, dir, "cuda.json");
    const metal = try p(a, dir, "metal.json");
    const first = try p(a, dir, "r1.json");
    const second = try p(a, dir, "r2.json");
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cuda, .data = try sealText(a, "http://cuda", hx('1')) });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = metal, .data = try sealText(a, "http://metal", hx('1')) });

    const kg = try call(a, &.{ "keygen", "--out", key });
    try t.expectEqual(@as(u8, 0), kg.code);
    try t.expect(std.mem.startsWith(u8, kg.out, "public key "));
    const pubkey = std.mem.trimEnd(u8, kg.out["public key ".len..], "\n");
    try t.expectEqual(@as(usize, 64), pubkey.len);
    const again = try call(a, &.{ "keygen", "--out", key });
    try t.expectEqual(@as(u8, 1), again.code);
    try t.expect(std.mem.indexOf(u8, again.err, "never overwritten") != null);
    if (comptime builtin.os.tag != .windows) {
        const st = try std.Io.Dir.cwd().statFile(io, key, .{});
        try t.expectEqual(@as(u32, 0o600), @as(u32, @intCast(st.permissions.toMode() & 0o777)));
    }

    const cuda_arg = try std.fmt.allocPrint(a, "cuda={s}", .{cuda});
    const metal_arg = try std.fmt.allocPrint(a, "metal={s}", .{metal});
    const signed = try call(a, &.{ "sign", "--key", key, "--seal", cuda_arg, "--seal", metal_arg, "--out", first });
    try t.expectEqual(@as(u8, 0), signed.code);
    try t.expect(std.mem.indexOf(u8, signed.out, "verdict PROVEN") != null);
    try t.expect(std.mem.indexOf(u8, signed.out, "concurrency cuda C=1 vs cuda C=16: exact") != null);
    try t.expect(std.mem.indexOf(u8, signed.out, "speculation cuda C=1 vs cuda C=1 drafted: exact") != null);
    try t.expect(std.mem.indexOf(u8, signed.out, "backend     cuda C=1 vs metal C=1: exact") != null);

    const verified = try call(a, &.{ "verify", first, "--pubkey", pubkey, "--require", "speculation,concurrency,backend", "--require-concurrency", "16" });
    try t.expectEqual(@as(u8, 0), verified.code);
    try t.expect(std.mem.indexOf(u8, verified.out, "OK: receipt verified") != null);
    const unpinned = try call(a, &.{ "verify", first });
    try t.expectEqual(@as(u8, 0), unpinned.code);
    try t.expect(std.mem.indexOf(u8, unpinned.out, "signer not pinned") != null);
    const wrong = try call(a, &.{ "verify", first, "--pubkey", hx('5'), "--json" });
    try t.expectEqual(@as(u8, 1), wrong.code);
    try t.expect(std.mem.indexOf(u8, wrong.out, "\"problem\":\"signer_not_pinned\"") != null);
    const wide = try call(a, &.{ "verify", first, "--require-concurrency", "32" });
    try t.expectEqual(@as(u8, 1), wide.code);

    // an edited byte in the stored receipt fails verification
    const text = try std.Io.Dir.cwd().readFileAlloc(io, first, a, .limited(1 << 20));
    const forged = try std.mem.replaceOwned(u8, a, text, "http://metal", "http://metax");
    const forged_path = try p(a, dir, "forged.json");
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = forged_path, .data = forged });
    const caught = try call(a, &.{ "verify", forged_path, "--json" });
    try t.expectEqual(@as(u8, 1), caught.code);
    try t.expect(std.mem.indexOf(u8, caught.out, "\"problem\":\"digest_mismatch\"") != null);
    // plain output names the problem of a forged receipt, or of another signer's, and prints none of its claims
    const plain = try call(a, &.{ "verify", forged_path });
    try t.expectEqual(@as(u8, 1), plain.code);
    try t.expectEqualStrings("FAIL: receipt_sha256 does not match the canonical receipt digest\n", plain.out);
    const other = try call(a, &.{ "verify", first, "--pubkey", hx('5') });
    try t.expectEqualStrings("FAIL: receipt is signed by a key other than the pinned --pubkey\n", other.out);

    // a leaf naming a source that is not there is refused on every path that reads a receipt
    const stray = try std.mem.replaceOwned(u8, a, text, "\"source\": 1,", "\"source\": 99999999,");
    const stray_path = try p(a, dir, "stray.json");
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = stray_path, .data = stray });
    for ([_][]const []const u8{
        &.{ "verify", stray_path },
        &.{ "verify", stray_path, "--json" },
        &.{ "sign", "--key", key, "--seal", cuda_arg, "--prev", stray_path },
    }) |args| {
        const refused = try call(a, args);
        try t.expectEqual(@as(u8, 1), refused.code);
        try t.expectEqualStrings("", refused.out);
        try t.expect(std.mem.indexOf(u8, refused.err, "is not a prove receipt") != null);
    }

    // the second receipt names the first as prev; a forged prev is refused before signing
    const chained = try call(a, &.{ "sign", "--key", key, "--seal", cuda_arg, "--prev", first, "--out", second });
    try t.expectEqual(@as(u8, 0), chained.code);
    const r1 = try prove.json.decode(a, text);
    const r2 = try prove.json.decode(a, try std.Io.Dir.cwd().readFileAlloc(io, second, a, .limited(1 << 20)));
    try t.expectEqualSlices(u8, &r1.receipt_sha256, &r2.prev_sha256);
    const bad_prev = try call(a, &.{ "sign", "--key", key, "--seal", cuda_arg, "--prev", forged_path });
    try t.expectEqual(@as(u8, 1), bad_prev.code);
    try t.expect(std.mem.indexOf(u8, bad_prev.err, "does not verify") != null);

    // a backend whose logit digest differs signs a NOT_PROVEN receipt and exits 1
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = metal, .data = try sealText(a, "http://metal", hx('2')) });
    const diverged = try call(a, &.{ "sign", "--key", key, "--seal", cuda_arg, "--seal", metal_arg });
    try t.expectEqual(@as(u8, 1), diverged.code);
    try t.expect(std.mem.indexOf(u8, diverged.out, "\"verdict\": \"NOT_PROVEN\"") != null);
    const dup = try call(a, &.{ "sign", "--key", key, "--seal", cuda_arg, "--seal", cuda_arg });
    try t.expectEqual(@as(u8, 1), dup.code);
    try t.expect(std.mem.indexOf(u8, dup.err, "share a label") != null);
}

test "prove CLI: argument parsing refuses what it does not know" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const []const u8{
        &.{},
        &.{"bogus"},
        &.{"keygen"},
        &.{ "keygen", "--out" },
        &.{ "sign", "--key", "k" },
        &.{ "sign", "--seal", "s.json" },
        &.{ "sign", "--key", "k", "--seal", "s", "--force" },
        &.{"verify"},
        &.{ "verify", "a.json", "b.json" },
        &.{ "verify", "a.json", "--require", "speed" },
        &.{ "verify", "a.json", "--require-concurrency", "1" },
        &.{ "verify", "a.json", "--require-concurrency", "x" },
    }) |args| {
        try t.expect(try prove.parseArgs(a, args) == null);
        try t.expectEqual(@as(u8, 2), (try call(a, args)).code);
    }
    try t.expectEqual(@as(u8, 0), (try call(a, &.{"--help"})).code);
    const v = (try prove.parseArgs(a, &.{ "verify", "r.json", "--require", "backend,concurrency", "--require-concurrency", "16" })).?.verify;
    try t.expectEqualSlices(prove.receipt.Axis, &.{ .backend, .concurrency }, v.axes);
    try t.expectEqual(@as(?u32, 16), v.concurrency);
    const s = (try prove.parseArgs(a, &.{ "sign", "--key", "k", "--seal", "x.json", "--seal", "m=y.json" })).?.sign;
    try t.expectEqual(@as(usize, 2), s.seals.len);
    try t.expectEqualStrings("x.json", prove.splitSeal(s.seals[0]).label);
    try t.expectEqualStrings("m", prove.splitSeal(s.seals[1]).label);
    try t.expectEqualStrings("y.json", prove.splitSeal(s.seals[1]).path);
    try t.expectEqual(@as(u8, 2), (try call(a, &.{ "verify", "r.json", "--pubkey", "ABC" })).code);
}
