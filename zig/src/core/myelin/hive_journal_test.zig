const std = @import("std");
const builtin = @import("builtin");
const t = std.testing;
const jr = @import("hive_journal.zig");

fn joinPath(a: std.mem.Allocator, tmp: *t.TmpDir, name: []const u8) ![]u8 {
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    return std.fs.path.join(a, &.{ root, name });
}

fn hex64(seed: []const u8) [64]u8 {
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(seed, &d, .{});
    return std.fmt.bytesToHex(d, .lower);
}

fn fillSample(genomes: *[2]jr.GenomeSummary, bundle: []const u8) jr.Snapshot {
    genomes[0] = .{ .genome_id = "genome_a", .chip_norm = "m5u", .arch = "arm64", .gain_pct = 4.5, .bit_exact = true, .bundle_sha256 = bundle, .votes_up = 7, .votes_down = 1, .status = "verified" };
    genomes[1] = .{ .genome_id = "genome-b", .chip_norm = "m5u", .arch = "x86_64", .gain_pct = -0.25, .bit_exact = false, .bundle_sha256 = "", .votes_up = 2, .votes_down = 3, .status = "quarantined" };
    return .{ .enabled = true, .publish = true, .verify = true, .registry_url = "https://hive.tensorfold.example/v1", .idle_cadence_s = 42, .thermal_budget_ms_per_min = 2500, .genomes = genomes[0..] };
}

fn writeRel(tmp: *t.TmpDir, name: []const u8, data: []const u8) !void {
    try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = data });
}

fn readRel(a: std.mem.Allocator, tmp: *t.TmpDir, name: []const u8) ![]u8 {
    return tmp.dir.readFileAlloc(t.io, name, a, .limited(4 * 1024 * 1024));
}

test "snapshot missing file returns fail-closed default-off state" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try joinPath(a, &tmp, "missing.json");
    defer a.free(path);
    var doc = try jr.loadSnapshot(a, t.io, path);
    defer doc.deinit();
    try t.expect(!doc.state.enabled and !doc.state.publish and !doc.state.verify);
    try t.expectEqual(@as(usize, 0), doc.state.genomes.len);
}

test "snapshot atomic round-trip preserves config and bounded genome summaries" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try joinPath(a, &tmp, "state.json");
    defer a.free(path);
    const bundle = hex64("bundle-seed");
    var genomes: [2]jr.GenomeSummary = undefined;
    const snap = fillSample(&genomes, &bundle);
    try jr.saveSnapshot(a, t.io, path, snap);
    var doc = try jr.loadSnapshot(a, t.io, path);
    defer doc.deinit();
    try t.expect(doc.state.enabled and doc.state.publish and doc.state.verify);
    try t.expectEqualStrings("https://hive.tensorfold.example/v1", doc.state.registry_url);
    try t.expectEqual(@as(u32, 42), doc.state.idle_cadence_s);
    try t.expectEqual(@as(u32, 2500), doc.state.thermal_budget_ms_per_min);
    try t.expectEqual(@as(usize, 2), doc.state.genomes.len);
    try t.expectEqualStrings("genome_a", doc.state.genomes[0].genome_id);
    try t.expectEqualStrings(&bundle, doc.state.genomes[0].bundle_sha256);
    try t.expect(doc.state.genomes[0].bit_exact);
    try t.expectEqual(@as(f64, 4.5), doc.state.genomes[0].gain_pct);
    try t.expectEqual(@as(u32, 7), doc.state.genomes[0].votes_up);
    try t.expectEqualStrings("quarantined", doc.state.genomes[1].status);
    const raw = try readRel(a, &tmp, "state.json");
    defer a.free(raw);
    try t.expect(std.mem.indexOf(u8, raw, "myelin.hive.state.v1") != null);
    try t.expect(std.mem.indexOf(u8, raw, "snapshot_sha256") != null);
}

test "snapshot rejects digest tamper, content tamper and schema mismatch" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try joinPath(a, &tmp, "state.json");
    defer a.free(path);
    var genomes: [2]jr.GenomeSummary = undefined;
    const snap = fillSample(&genomes, "");
    try jr.saveSnapshot(a, t.io, path, snap);

    const original = try readRel(a, &tmp, "state.json");
    defer a.free(original);

    const digest = try a.dupe(u8, original);
    defer a.free(digest);
    const dpos = std.mem.indexOf(u8, digest, "\"snapshot_sha256\":\"").? + 19;
    digest[dpos] = if (digest[dpos] == 'a') 'b' else 'a';
    try writeRel(&tmp, "state.json", digest);
    try t.expectError(error.DigestMismatch, jr.loadSnapshot(a, t.io, path));

    const content = try a.dupe(u8, original);
    defer a.free(content);
    const cpos = std.mem.indexOf(u8, content, "\"idle_cadence_s\":42").?;
    content[cpos + 18] = '3';
    try writeRel(&tmp, "state.json", content);
    try t.expectError(error.DigestMismatch, jr.loadSnapshot(a, t.io, path));

    const schema_bad = try a.dupe(u8, original);
    defer a.free(schema_bad);
    const spos = std.mem.indexOf(u8, schema_bad, "myelin.hive.state.v1").?;
    schema_bad[spos + 18] = '2';
    try writeRel(&tmp, "state.json", schema_bad);
    try t.expectError(error.SchemaMismatch, jr.loadSnapshot(a, t.io, path));
}

test "snapshot rejects oversized files, traversal and NUL paths" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const big_path = try joinPath(a, &tmp, "big.json");
    defer a.free(big_path);
    const big = try a.alloc(u8, jr.max_snapshot_bytes + 1);
    defer a.free(big);
    @memset(big, 'x');
    try writeRel(&tmp, "big.json", big);
    try t.expectError(error.Oversized, jr.loadSnapshot(a, t.io, big_path));

    var small_genomes: [2]jr.GenomeSummary = undefined;
    const snap = fillSample(&small_genomes, "");
    try t.expectError(error.UnsafePath, jr.saveSnapshot(a, t.io, "../escape.json", snap));
    try t.expectError(error.UnsafePath, jr.loadSnapshot(a, t.io, "sub/../state.json"));
    try t.expectError(error.UnsafePath, jr.loadSnapshot(a, t.io, "bad\x00.json"));
    try t.expectError(error.UnsafePath, jr.saveSnapshot(a, t.io, "nul\x00name", snap));
}

test "snapshot rejects symlinks on POSIX" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const link_path = try joinPath(a, &tmp, "link.json");
    defer a.free(link_path);
    var genomes: [2]jr.GenomeSummary = undefined;
    const snap = fillSample(&genomes, "");
    try jr.saveSnapshot(a, t.io, link_path, snap);
    try tmp.dir.symLink(t.io, "state-real.json", "state-link.json", .{});
    const slink = try joinPath(a, &tmp, "state-link.json");
    defer a.free(slink);
    try t.expectError(error.SymlinkRejected, jr.saveSnapshot(a, t.io, slink, snap));
    try t.expectError(error.SymlinkRejected, jr.loadSnapshot(a, t.io, slink));
    try tmp.dir.symLink(t.io, "state-real.json", "dangling.json", .{});
    const dangling = try joinPath(a, &tmp, "dangling.json");
    defer a.free(dangling);
    try t.expectError(error.SymlinkRejected, jr.loadSnapshot(a, t.io, dangling));
}

test "journal valid multi-entry hash chain and readEntries" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try joinPath(a, &tmp, "journal.jsonl");
    defer a.free(path);
    const e1 = try jr.appendEntry(a, t.io, path, .{ .ts_ms = 1000, .action = .enable, .genome_id = "genome_a", .bit_exact = true, .gain_pct = 1.5, .detail = "first entry" });
    const e2 = try jr.appendEntry(a, t.io, path, .{ .ts_ms = 2000, .action = .verify_pass, .genome_id = "genome-b", .bit_exact = true, .gain_pct = 2.25, .detail = "second entry" });
    const e3 = try jr.appendEntry(a, t.io, path, .{ .ts_ms = 3000, .action = .publish, .genome_id = "genome_c", .bit_exact = false, .gain_pct = -1.0, .detail = "third entry" });
    try t.expectEqual(@as(u64, 1), e1.seq);
    try t.expectEqual(@as(u64, 2), e2.seq);
    try t.expectEqual(@as(u64, 3), e3.seq);
    try t.expectEqualSlices(u8, &jr.genesis_hash, &e1.prev_hash);
    try t.expectEqualSlices(u8, &e1.entry_hash, &e2.prev_hash);
    try t.expectEqualSlices(u8, &e2.entry_hash, &e3.prev_hash);
    const rep = try jr.verifyChain(a, t.io, path);
    try t.expect(rep.valid);
    try t.expectEqual(@as(usize, 3), rep.count);
    try t.expectEqual(@as(u64, 3), rep.last_seq);
    try t.expectEqualSlices(u8, &e3.entry_hash, &rep.last_hash);
    const entries = try jr.readEntries(a, t.io, path);
    defer jr.freeEntries(a, entries);
    try t.expectEqual(@as(usize, 3), entries.len);
    try t.expectEqual(jr.Action.enable, entries[0].action);
    try t.expectEqual(jr.Action.verify_pass, entries[1].action);
    try t.expectEqual(jr.Action.publish, entries[2].action);
    try t.expectEqualStrings("first entry", entries[0].detail);
    try t.expectEqualStrings("genome-b", entries[1].genome_id);
    try t.expectEqual(@as(i64, 3000), entries[2].ts_ms);
}

test "journal detects single-byte tamper" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try joinPath(a, &tmp, "journal.jsonl");
    defer a.free(path);
    _ = try jr.appendEntry(a, t.io, path, .{ .ts_ms = 10, .action = .sync, .genome_id = "g1", .bit_exact = true, .gain_pct = 0.5, .detail = "alpha" });
    const data = try readRel(a, &tmp, "journal.jsonl");
    defer a.free(data);
    const pos = std.mem.indexOf(u8, data, "alpha").?;
    data[pos] = 'b';
    try writeRel(&tmp, "journal.jsonl", data);
    const rep = try jr.verifyChain(a, t.io, path);
    try t.expect(!rep.valid);
    try t.expectEqual(jr.ChainFailure.bad_entry_hash, rep.fail_reason);
    try t.expectEqual(@as(u64, 1), rep.fail_seq);
}

fn linesOf(data: []const u8, out: *[8][]const u8) usize {
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, data, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (n < out.len) out[n] = line;
        n += 1;
    }
    return n;
}

fn joinLines(a: std.mem.Allocator, parts: []const []const u8) ![]u8 {
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(a);
    for (parts) |p| {
        try list.appendSlice(a, p);
        try list.append(a, '\n');
    }
    return list.toOwnedSlice(a);
}

test "journal detects deleted lines, reordered lines and truncated tails" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try joinPath(a, &tmp, "journal.jsonl");
    defer a.free(path);
    _ = try jr.appendEntry(a, t.io, path, .{ .ts_ms = 1, .action = .enable, .genome_id = "g1", .detail = "one" });
    _ = try jr.appendEntry(a, t.io, path, .{ .ts_ms = 2, .action = .sync, .genome_id = "g2", .detail = "two" });
    _ = try jr.appendEntry(a, t.io, path, .{ .ts_ms = 3, .action = .publish, .genome_id = "g3", .detail = "three" });
    const original = try readRel(a, &tmp, "journal.jsonl");
    defer a.free(original);
    var lines: [8][]const u8 = undefined;
    const n = linesOf(original, &lines);
    try t.expectEqual(@as(usize, 3), n);

    const deleted = try joinLines(a, &.{ lines[0], lines[2] });
    defer a.free(deleted);
    try writeRel(&tmp, "journal.jsonl", deleted);
    const rep_del = try jr.verifyChain(a, t.io, path);
    try t.expect(!rep_del.valid);
    try t.expectEqual(jr.ChainFailure.sequence_gap, rep_del.fail_reason);
    try t.expectEqual(@as(u64, 2), rep_del.fail_seq);

    const reordered = try joinLines(a, &.{ lines[0], lines[2], lines[1] });
    defer a.free(reordered);
    try writeRel(&tmp, "journal.jsonl", reordered);
    const rep_reorder = try jr.verifyChain(a, t.io, path);
    try t.expect(!rep_reorder.valid);
    try t.expectEqual(jr.ChainFailure.sequence_gap, rep_reorder.fail_reason);
    try t.expectEqual(@as(u64, 2), rep_reorder.fail_seq);

    try writeRel(&tmp, "journal.jsonl", original[0 .. original.len - 5]);
    const rep_trunc = try jr.verifyChain(a, t.io, path);
    try t.expect(!rep_trunc.valid);
    try t.expectEqual(jr.ChainFailure.truncated_tail, rep_trunc.fail_reason);
    try t.expectEqual(@as(u64, 3), rep_trunc.fail_seq);
}

test "journal sanitizes newlines, control bytes, secrets and userinfo in detail" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try joinPath(a, &tmp, "journal.jsonl");
    defer a.free(path);
    const raw_detail = "token=supersecret\nnext\x07 https://alice:pw\x40hive.example/x";
    _ = try jr.appendEntry(a, t.io, path, .{ .ts_ms = 5, .action = .verify_reject, .genome_id = "g9", .bit_exact = false, .gain_pct = 0.0, .detail = raw_detail });
    const entries = try jr.readEntries(a, t.io, path);
    defer jr.freeEntries(a, entries);
    const d = entries[0].detail;
    try t.expect(d.len <= jr.max_detail);
    try t.expect(std.mem.indexOfScalar(u8, d, '\n') == null);
    try t.expect(std.mem.indexOfScalar(u8, d, 0x07) == null);
    try t.expect(std.mem.indexOf(u8, d, "supersecret") == null);
    try t.expect(std.mem.indexOf(u8, d, "alice") == null);
    try t.expect(std.mem.indexOf(u8, d, "pw") == null);
    try t.expect(std.mem.indexOf(u8, d, "[redacted]") != null);
    const file = try readRel(a, &tmp, "journal.jsonl");
    defer a.free(file);
    var newlines: usize = 0;
    for (file) |c| if (c == '\n') {
        newlines += 1;
    };
    try t.expectEqual(@as(usize, 1), newlines);
    var long_buf: [400]u8 = undefined;
    @memset(&long_buf, 'a');
    const suffix = "token=zz-secret";
    @memcpy(long_buf[long_buf.len - suffix.len ..], suffix);
    _ = try jr.appendEntry(a, t.io, path, .{ .ts_ms = 6, .action = .quarantine, .genome_id = "g9", .detail = &long_buf });
    const entries2 = try jr.readEntries(a, t.io, path);
    defer jr.freeEntries(a, entries2);
    try t.expect(entries2[1].detail.len <= jr.max_detail);
}

test "snapshot and journal files are strict 0600 on POSIX" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const spath = try joinPath(a, &tmp, "perm-state.json");
    defer a.free(spath);
    const jpath = try joinPath(a, &tmp, "perm-journal.jsonl");
    defer a.free(jpath);
    var genomes: [2]jr.GenomeSummary = undefined;
    const snap = fillSample(&genomes, "");
    try jr.saveSnapshot(a, t.io, spath, snap);
    _ = try jr.appendEntry(a, t.io, jpath, .{ .ts_ms = 1, .action = .enable, .genome_id = "g1" });
    const sst = try tmp.dir.statFile(t.io, "perm-state.json", .{});
    const jst = try tmp.dir.statFile(t.io, "perm-journal.jsonl", .{});
    if (@hasDecl(std.Io.File.Permissions, "toMode")) {
        try t.expectEqual(@as(u32, 0o600), @as(u32, @intCast(sst.permissions.toMode() & 0o777)));
        try t.expectEqual(@as(u32, 0o600), @as(u32, @intCast(jst.permissions.toMode() & 0o777)));
    }
}

test "quarantine snapshots corrupt journal aside atomically and keeps valid files" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try joinPath(a, &tmp, "q-journal.jsonl");
    defer a.free(path);
    _ = try jr.appendEntry(a, t.io, path, .{ .ts_ms = 1, .action = .enable, .genome_id = "g1", .detail = "one" });
    try t.expect((try jr.quarantineCorrupt(a, t.io, path)) == null);
    _ = try jr.appendEntry(a, t.io, path, .{ .ts_ms = 2, .action = .sync, .genome_id = "g2", .detail = "two" });
    const original = try readRel(a, &tmp, "q-journal.jsonl");
    defer a.free(original);
    try writeRel(&tmp, "q-journal.jsonl", original[0 .. original.len - 3]);
    const corrupt_bytes = try readRel(a, &tmp, "q-journal.jsonl");
    defer a.free(corrupt_bytes);
    const qpath = (try jr.quarantineCorrupt(a, t.io, path)) orelse return error.TestUnexpectedResult;
    defer a.free(qpath);
    try t.expectError(error.FileNotFound, tmp.dir.openFile(t.io, "q-journal.jsonl", .{}));
    const qbytes = try tmp.dir.readFileAlloc(t.io, std.fs.path.basename(qpath), a, .limited(1024 * 1024));
    defer a.free(qbytes);
    try t.expectEqualSlices(u8, corrupt_bytes, qbytes);
}

fn oomEncode(a: std.mem.Allocator) !void {
    var genomes: [2]jr.GenomeSummary = undefined;
    const snap = fillSample(&genomes, "");
    const bytes = try jr.encodeSnapshot(a, snap);
    a.free(bytes);
}

fn oomLoad(a: std.mem.Allocator, path: []const u8) !void {
    var doc = try jr.loadSnapshot(a, t.io, path);
    doc.deinit();
}

fn oomVerify(a: std.mem.Allocator, path: []const u8) !void {
    const rep = try jr.verifyChain(a, t.io, path);
    if (!rep.valid) return error.BadChain;
}

test "allocation failure leaves no leaks in encode, snapshot decode and chain verify" {
    const a = t.allocator;
    try t.checkAllAllocationFailures(a, oomEncode, .{});
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const spath = try joinPath(a, &tmp, "oom-state.json");
    defer a.free(spath);
    const jpath = try joinPath(a, &tmp, "oom-journal.jsonl");
    defer a.free(jpath);
    var genomes: [2]jr.GenomeSummary = undefined;
    const snap = fillSample(&genomes, "");
    try jr.saveSnapshot(a, t.io, spath, snap);
    try t.checkAllAllocationFailures(a, oomLoad, .{spath});
    _ = try jr.appendEntry(a, t.io, jpath, .{ .ts_ms = 1, .action = .enable, .genome_id = "g1", .detail = "oom check" });
    try t.checkAllAllocationFailures(a, oomVerify, .{jpath});
    try t.checkAllAllocationFailures(a, oomReadEntries, .{jpath});
}

fn oomReadEntries(a: std.mem.Allocator, path: []const u8) !void {
    const entries = try jr.readEntries(a, t.io, path);
    jr.freeEntries(a, entries);
}

test "journal hash chain authenticates bit_exact, gain_pct and pipe-containing detail unambiguously" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try joinPath(a, &tmp, "auth.jsonl");
    defer a.free(path);
    _ = try jr.appendEntry(a, t.io, path, .{
        .ts_ms = 100,
        .action = .verify_reject,
        .genome_id = "bad_g",
        .bit_exact = false,
        .gain_pct = -50.0,
        .detail = "a|b|c",
    });
    const original = try readRel(a, &tmp, "auth.jsonl");
    defer a.free(original);

    const flip_exact = try std.mem.replaceOwned(u8, a, original, "\"bit_exact\":false", "\"bit_exact\":true");
    defer a.free(flip_exact);
    try writeRel(&tmp, "auth.jsonl", flip_exact);
    const rep_exact = try jr.verifyChain(a, t.io, path);
    try t.expect(!rep_exact.valid);
    try t.expectEqual(jr.ChainFailure.bad_entry_hash, rep_exact.fail_reason);
    try t.expectError(error.CorruptJournal, jr.readEntries(a, t.io, path));

    const flip_gain = try std.mem.replaceOwned(u8, a, original, "-50", "9999");
    defer a.free(flip_gain);
    try writeRel(&tmp, "auth.jsonl", flip_gain);
    const rep_gain = try jr.verifyChain(a, t.io, path);
    try t.expect(!rep_gain.valid);
    try t.expectEqual(jr.ChainFailure.bad_entry_hash, rep_gain.fail_reason);

    // Pipe delimiter in detail must not collide across distinct (genome_id, detail) splits.
    const p1 = try joinPath(a, &tmp, "p1.jsonl");
    defer a.free(p1);
    const p2 = try joinPath(a, &tmp, "p2.jsonl");
    defer a.free(p2);
    const h1 = try jr.appendEntry(a, t.io, p1, .{ .ts_ms = 1, .action = .sync, .genome_id = "a", .detail = "b|c" });
    const h2 = try jr.appendEntry(a, t.io, p2, .{ .ts_ms = 1, .action = .sync, .genome_id = "ab", .detail = "|c" });
    try t.expect(!std.mem.eql(u8, &h1.entry_hash, &h2.entry_hash));

    // Reject empty/whitespace lines, trailing garbage, and NUL bytes in journal.
    const with_blank = try std.fmt.allocPrint(a, "{s}\n", .{original});
    defer a.free(with_blank);
    try writeRel(&tmp, "auth.jsonl", with_blank);
    try t.expectEqual(jr.ChainFailure.corrupt_line, (try jr.verifyChain(a, t.io, path)).fail_reason);

    const with_nul = try std.fmt.allocPrint(a, "{s}\x00\n", .{original});
    defer a.free(with_nul);
    try writeRel(&tmp, "auth.jsonl", with_nul);
    try t.expectEqual(jr.ChainFailure.corrupt_line, (try jr.verifyChain(a, t.io, path)).fail_reason);
}

test "journal redacts Authorization Bearer/Basic, JSON-quoted secrets, api-key and standalone Bearer" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try joinPath(a, &tmp, "redact.jsonl");
    defer a.free(path);
    const cases = [_]struct { raw: []const u8, leak: []const u8 }{
        .{ .raw = "Authorization: Bearer sk_live_SECRET1", .leak = "sk_live_SECRET1" },
        .{ .raw = "Authorization: Basic dXNlcjpwYXNz", .leak = "dXNlcjpwYXNz" },
        .{ .raw = "{\"token\":\"JSON_SECRET2\"}", .leak = "JSON_SECRET2" },
        .{ .raw = "X-Api-Key: HEADER_SECRET3", .leak = "HEADER_SECRET3" },
        .{ .raw = "Bearer STANDALONE_SECRET4", .leak = "STANDALONE_SECRET4" },
    };
    for (cases, 0..) |tc, idx| {
        _ = try jr.appendEntry(a, t.io, path, .{ .ts_ms = @intCast(idx + 1), .action = .sync, .genome_id = "g1", .detail = tc.raw });
    }
    const entries = try jr.readEntries(a, t.io, path);
    defer jr.freeEntries(a, entries);
    for (cases, 0..) |tc, idx| {
        try t.expect(std.mem.indexOf(u8, entries[idx].detail, tc.leak) == null);
        try t.expect(std.mem.indexOf(u8, entries[idx].detail, "[redacted]") != null);
    }
}
