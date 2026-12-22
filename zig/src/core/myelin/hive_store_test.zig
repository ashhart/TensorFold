//! Adversarial admission, cross-language vectors, quorum and persistence tests.
const std = @import("std");
const builtin = @import("builtin");
const crypto = @import("hive_crypto.zig");
const store = @import("hive_store.zig");
const Store = store.Store;
const t = std.testing;
const a = t.allocator;
const Value = std.json.Value;
const seed_hex = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
const pub_hex = "03a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b8";
const gid = "abc123def456789012345678";
const sha = "6923dd1bc0460082c5d55a831908c24a282860b7f1cd6c2b79cf1bc8857c639c";
const fixture =
    \\{"schema":"myelin.pckg.v2","genome_id":"abc123def456789012345678","payload":{"source":"kernel","code_sha256":"6923dd1bc0460082c5d55a831908c24a282860b7f1cd6c2b79cf1bc8857c639c"},"proof":{"bit_exact":true,"gain_pct":12.5},"hardware":{"chip_norm":"apple-m5-max","backend":"metal"},"publisher_pubkey":"03a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b8","signature":"e588b4e3b46e1318eab652c53e373e4997e29f7a858c3a936c6d661ea87ea611a4043fb4ac130ff54abb915f506a832d63b518e03786efe38f095feeb94a7e0c"}
;
const pckg_message =
    "myelin.pckg.v2\n{s67656e6f6d655f6964:s616263313233646566343536373839303132333435363738,s6861726477617" ++
    "265:{s6261636b656e64:s6d6574616c,s636869705f6e6f726d:s6170706c652d6d352d6d6178},s7061796c6f6164:{s63" ++
    "6f64655f736861323536:s363932336464316263303436303038326335643535613833313930386332346132383238363062" ++
    "37663163643663326237396366316263383835376336333963,s736f75726365:s6b65726e656c},s70726f6f66:{s626974" ++
    "5f6578616374:t,s6761696e5f706374:d4029000000000000},s7075626c69736865725f7075626b6579:s3033613130376" ++
    "2666633636531306265316437306464313865373462633039393637653464363330396261353064356631646463383636343" ++
    "132353533316238,s736368656d61:s6d79656c696e2e70636b672e7632}";
const vote_message =
    "myelin.vote.v2\n{s636869705f6e6f726d:s6170706c652d6d352d6d6178,s636f64655f736861323536:s6161616161616" ++
    "1616161616161616161616161616161616161616161616161616161616161616161616161616161616161616161616161616" ++
    "161616161616161,s6761696e5f706374:d4029000000000000,s67656e6f6d655f6964:s616263313233646566343536373" ++
    "839303132333435363738}";
const vote_signature =
    "bd7073f9044264080f365c7bff250ed41e0f1df6457421cb8b7c364b68a4156d54490983169e3fbf759fd7cf155f190cf4d28286d19dd57180b19ad8eea3ff00";

fn pair(byte: u8) !crypto.Ed25519.KeyPair {
    return crypto.Ed25519.KeyPair.generateDeterministic(@splat(byte));
}

fn signDocument(doc: *std.json.Parsed(Value), kp: crypto.Ed25519.KeyPair, vote: bool) ![]u8 {
    const arena = doc.arena.allocator();
    const pubkey = std.fmt.bytesToHex(kp.public_key.toBytes(), .lower);
    try doc.value.object.put(arena, if (vote) "voter_pubkey" else "publisher_pubkey", .{ .string = try arena.dupe(u8, &pubkey) });
    const message = try if (vote) crypto.voteMessage(a, doc.value) else crypto.signingMessage(a, doc.value);
    defer a.free(message);
    const signature = try crypto.sign(kp, message);
    try doc.value.object.put(arena, "signature", .{ .string = try arena.dupe(u8, &signature) });
    return std.json.Stringify.valueAlloc(a, doc.value, .{});
}

fn changed(bytes: []const u8, parent: ?[]const u8, key: []const u8, value: Value, kp: ?crypto.Ed25519.KeyPair, vote: bool) ![]u8 {
    var doc = try crypto.parse(a, bytes, crypto.max_genome_bytes);
    defer doc.deinit();
    const target = if (parent) |p| doc.value.object.getPtr(p).? else &doc.value;
    try target.object.put(doc.arena.allocator(), key, value);
    return if (kp) |signer| signDocument(&doc, signer, vote) else std.json.Stringify.valueAlloc(a, doc.value, .{});
}

fn voteBytes(kp: crypto.Ed25519.KeyPair, gain: f64) ![]u8 {
    const raw = try std.fmt.allocPrint(a, "{{\"genome_id\":\"{s}\",\"code_sha256\":\"{s}\",\"chip_norm\":\"apple-m5-max\",\"gain_pct\":{d}}}", .{ gid, sha, gain });
    defer a.free(raw);
    var doc = try crypto.parse(a, raw, crypto.max_vote_bytes);
    defer doc.deinit();
    return signDocument(&doc, kp, true);
}

fn trust(s: *Store, kp: crypto.Ed25519.KeyPair) !void {
    const key = std.fmt.bytesToHex(kp.public_key.toBytes(), .lower);
    try s.setPinned(&.{ pub_hex, &key });
}

test "hive: exact Worker PCKG canonical bytes and independent Ed25519 signature" {
    var doc = try crypto.parse(a, fixture, crypto.max_genome_bytes);
    defer doc.deinit();
    const message = try crypto.signingMessage(a, doc.value);
    defer a.free(message);
    try t.expectEqualStrings(pckg_message, message);
    const kp = try crypto.keyPair(seed_hex);
    try t.expectEqualStrings(pub_hex, &std.fmt.bytesToHex(kp.public_key.toBytes(), .lower));
    const signature = try crypto.sign(kp, message);
    try t.expectEqualStrings(try crypto.string(crypto.field(doc.value, "signature")), &signature);
    _ = try crypto.verifyPckg(a, doc.value, &.{kp.public_key.toBytes()});
}

test "hive: exact signed_votes test seed pubkey vote bytes and signature" {
    const raw = "{\"genome_id\":\"abc123def456789012345678\",\"code_sha256\":\"" ++ repeated('a', 64) ++
        "\",\"chip_norm\":\"apple-m5-max\",\"gain_pct\":12.5}";
    var doc = try crypto.parse(a, raw, crypto.max_vote_bytes);
    defer doc.deinit();
    const message = try crypto.voteMessage(a, doc.value);
    defer a.free(message);
    try t.expectEqualStrings(vote_message, message);
    try t.expectEqualStrings(vote_signature, &try crypto.sign(try crypto.keyPair(seed_hex), message));
    try crypto.verify(pub_hex, message, vote_signature);
}

test "hive: canonical types sorting UTF8 ASCII keys and positive zero" {
    const cases = [_]struct { json: []const u8, expected: []const u8 }{
        .{ .json = "{\"z\":[null,true,false,1,0.0,\"é\"],\"a\":{},\"hive\":99,\"signature\":\"x\"}", .expected = "myelin.pckg.v2\n{s61:{},s7a:[n,t,f,d3ff0000000000000,d0000000000000000,sc3a9]}" },
        .{ .json = "{\"n\":9007199254740993}", .expected = "myelin.pckg.v2\n{s6e:d4340000000000000}" },
        .{ .json = "{\"n\":5e-324}", .expected = "myelin.pckg.v2\n{s6e:d0000000000000001}" },
    };
    for (cases) |case| {
        var doc = try crypto.parse(a, case.json, 1024);
        defer doc.deinit();
        const message = try crypto.signingMessage(a, doc.value);
        defer a.free(message);
        try t.expectEqualStrings(case.expected, message);
    }
    var bad = try crypto.parse(a, "{\"é\":1}", 1024);
    defer bad.deinit();
    try t.expectError(error.NonAsciiKey, crypto.signingMessage(a, bad.value));
    var empty = try crypto.parse(a, "{}", 16);
    defer empty.deinit();
    const message = try crypto.voteMessage(a, empty.value);
    defer a.free(message);
    try t.expectEqualStrings("myelin.vote.v2\n{s636869705f6e6f726d:n,s636f64655f736861323536:n,s6761696e5f706374:n,s67656e6f6d655f6964:n}", message);
}

test "hive: strict hex keypair validation exact pin matching and gain bounds" {
    const kp = try crypto.keyPair(seed_hex);
    const secret_hex = std.fmt.bytesToHex(kp.secret_key.toBytes(), .lower);
    try t.expectEqualDeep(kp, try crypto.keyPair(&secret_hex));
    var wrong = secret_hex;
    wrong[127] = if (wrong[127] == '0') '1' else '0';
    try t.expectError(error.KeyMismatch, crypto.keyPair(&wrong));
    try t.expectError(error.InvalidHex, crypto.publicKey(pub_hex[0..62]));
    try t.expectError(error.InvalidHex, crypto.hexBytes(32, repeated('g', 64)));
    try t.expectError(error.InvalidHex, crypto.hexBytes(32, " " ++ pub_hex));
    try t.expect(crypto.pinned(kp.public_key.toBytes(), &.{kp.public_key.toBytes()}));
    try t.expect(!crypto.pinned(kp.public_key.toBytes(), &.{(try pair(2)).public_key.toBytes()}));
    for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |n|
        try t.expectError(error.InvalidNumber, crypto.gainPct(.{ .float = n }));
    for ([_]f64{ -0.01, 500.01 }) |n| try t.expectError(error.InvalidGain, crypto.gainPct(.{ .float = n }));
    for ([_]f64{ 0, 500 }) |n| try t.expectEqual(n, try crypto.gainPct(.{ .float = n }));
    try t.expectError(error.InvalidNumber, crypto.gainPct(.{ .string = "1" }));
    for ([_][]const u8{ "", "../x", "a b", repeated('a', 65) }) |id| try t.expectError(error.InvalidGenomeId, crypto.genomeId(id));
    try crypto.genomeId("worker_ID-01");
    for ([_][]const u8{ repeated('a', 63), repeated('A', 64), repeated('z', 64) }) |hash| try t.expectError(error.InvalidCodeSha, crypto.codeSha(hash));
}

test "hive: signed votes replace a unique voter and publisher never counts twice" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    const voter = try pair(2);
    try trust(&s, voter);
    try s.publish(fixture);
    try s.publish(fixture);
    try t.expectEqual(@as(usize, 1), try s.verifications(gid));
    for ([_]f64{ 5.5, 7.2 }) |gain| {
        const vote = try voteBytes(voter, gain);
        defer a.free(vote);
        try s.vote(vote);
        try t.expectEqual(@as(usize, 2), try s.verifications(gid));
    }
    const own = try voteBytes(try crypto.keyPair(seed_hex), 6);
    defer a.free(own);
    try s.vote(own);
    try t.expectEqual(@as(usize, 2), try s.verifications(gid));
    try t.expectEqual(@as(usize, 2), s.votes.items.len);
    try t.expectEqual(@as(f64, 7.2), try crypto.gainPct(crypto.field(s.votes.items[0].document.value, "gain_pct")));
}

test "hive: unsigned metadata cannot inflate consensus" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    try trust(&s, try pair(2));
    var unsigned = try crypto.parse(a, "{\"voters\":[\"" ++ pub_hex ++ "\"],\"verifications\":999999}", 1024);
    defer unsigned.deinit();
    const forged = try changed(fixture, null, "hive", unsigned.value, null, false);
    defer a.free(forged);
    try s.publish(forged);
    try t.expectEqual(@as(usize, 1), try s.verifications(gid));
    const safe = (try s.genome(a, gid)).?;
    defer a.free(safe);
    try t.expect(std.mem.indexOf(u8, safe, "verifications") == null);
    const injected = try std.fmt.allocPrint(a, "{{\"schema\":\"myelin.hive.store.v1\",\"genomes\":[{s}],\"votes\":[],\"voters\":[\"{s}\"],\"verifications\":999}}", .{ fixture, pub_hex });
    defer a.free(injected);
    try t.expect(try s.loadJson(injected));
    try t.expectEqual(@as(usize, 1), try s.verifications(gid));
}

test "hive: invalid vote envelopes never enter the store" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    const voter = try pair(2);
    try trust(&s, voter);
    try s.publish(fixture);
    const good = try voteBytes(voter, 6);
    defer a.free(good);
    const cases = [_]struct { key: []const u8, value: Value, signer: ?crypto.Ed25519.KeyPair, err: anyerror }{
        .{ .key = "signature", .value = .{ .string = repeated('0', 128) }, .signer = null, .err = error.InvalidSignature },
        .{ .key = "signature", .value = .null, .signer = null, .err = error.ExpectedString },
        .{ .key = "genome_id", .value = .{ .string = "other_01" }, .signer = voter, .err = error.UnknownGenome },
        .{ .key = "code_sha256", .value = .{ .string = repeated('b', 64) }, .signer = voter, .err = error.CodeMismatch },
        .{ .key = "code_sha256", .value = .{ .string = repeated('g', 64) }, .signer = voter, .err = error.InvalidCodeSha },
        .{ .key = "gain_pct", .value = .{ .float = 501 }, .signer = voter, .err = error.InvalidGain },
        .{ .key = "gain_pct", .value = .{ .float = -1 }, .signer = voter, .err = error.InvalidGain },
        .{ .key = "gain_pct", .value = .{ .string = "NaN" }, .signer = null, .err = error.InvalidNumber },
        .{ .key = "gain_pct", .value = .{ .number_string = "1e999" }, .signer = null, .err = error.InvalidNumber },
        .{ .key = "gain_pct", .value = .{ .number_string = "-1e999" }, .signer = null, .err = error.InvalidNumber },
        .{ .key = "gain_pct", .value = .{ .number_string = "-0.0" }, .signer = null, .err = error.InvalidNumber },
        .{ .key = "gain_pct", .value = .{ .float = 7 }, .signer = null, .err = error.InvalidSignature },
        .{ .key = "voter_pubkey", .value = .{ .string = pub_hex }, .signer = null, .err = error.InvalidSignature },
    };
    for (cases) |case| {
        const bad = try changed(good, null, case.key, case.value, case.signer, true);
        defer a.free(bad);
        try t.expectError(case.err, s.vote(bad));
    }
    const outsider = try voteBytes(try pair(3), 6);
    defer a.free(outsider);
    try t.expectError(error.Unpinned, s.vote(outsider));
    try t.expectEqual(@as(usize, 1), try s.verifications(gid));
}

test "hive: signed PCKG admission validates source proof and publisher" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    try s.setPinned(&.{pub_hex});
    const kp = try crypto.keyPair(seed_hex);
    const cases = [_]struct { parent: ?[]const u8, key: []const u8, value: Value, err: anyerror }{
        .{ .parent = "payload", .key = "source", .value = .{ .string = "tampered" }, .err = error.CodeMismatch },
        .{ .parent = "payload", .key = "code_sha256", .value = .{ .string = repeated('A', 64) }, .err = error.InvalidCodeSha },
        .{ .parent = "proof", .key = "bit_exact", .value = .{ .bool = false }, .err = error.NotExact },
        .{ .parent = "proof", .key = "gain_pct", .value = .{ .float = 501 }, .err = error.InvalidGain },
        .{ .parent = "hardware", .key = "chip_norm", .value = .{ .string = "unknown-chip" }, .err = error.InvalidHardware },
        .{ .parent = "hardware", .key = "chip_norm", .value = .{ .string = " Unknown CHIP! " }, .err = error.InvalidHardware },
        .{ .parent = "hardware", .key = "backend", .value = .{ .string = " " }, .err = error.InvalidHardware },
        .{ .parent = null, .key = "genome_id", .value = .{ .string = "../bad" }, .err = error.InvalidGenomeId },
        .{ .parent = null, .key = "schema", .value = .{ .string = "legacy" }, .err = error.InvalidSchema },
    };
    for (cases) |case| {
        const bad = try changed(fixture, case.parent, case.key, case.value, kp, false);
        defer a.free(bad);
        try t.expectError(case.err, s.publish(bad));
    }
    const tampered = try changed(fixture, "proof", "gain_pct", .{ .float = 20 }, null, false);
    defer a.free(tampered);
    try t.expectError(error.InvalidSignature, s.publish(tampered));
    const outsider = try changed(fixture, null, "genome_id", .{ .string = gid }, try pair(3), false);
    defer a.free(outsider);
    try t.expectError(error.Unpinned, s.publish(outsider));
}

test "hive: same-id conflicts compare all canonical signed fields and exact signature" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    try s.setPinned(&.{pub_hex});
    try s.publish(fixture);
    const conflicting = try changed(fixture, null, "published_at", .{ .string = "2027-01-01T00:00:00Z" }, try crypto.keyPair(seed_hex), false);
    defer a.free(conflicting);
    try t.expectError(error.PublishConflict, s.publish(conflicting));
    var doc = try crypto.parse(a, fixture, crypto.max_genome_bytes);
    defer doc.deinit();
    const sig = try crypto.string(crypto.field(doc.value, "signature"));
    const upper = try std.ascii.allocUpperString(a, sig);
    defer a.free(upper);
    const different_sig = try changed(fixture, null, "signature", .{ .string = upper }, null, false);
    defer a.free(different_sig);
    try t.expectError(error.PublishConflict, s.publish(different_sig));
}

test "hive: current pins revoke voter publisher and genome access immediately" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    const voter = try pair(2);
    try trust(&s, voter);
    try s.publish(fixture);
    const vote = try voteBytes(voter, 6);
    defer a.free(vote);
    try s.vote(vote);
    try s.setPinned(&.{pub_hex});
    try t.expectEqual(@as(usize, 1), try s.verifications(gid));
    const other_key = std.fmt.bytesToHex(voter.public_key.toBytes(), .lower);
    try s.setPinned(&.{&other_key});
    try t.expectEqual(@as(usize, 0), try s.verifications(gid));
    try t.expectEqual(@as(?[]u8, null), try s.genome(a, gid));
    try t.expectError(error.Unpinned, s.vote(vote));
    try trust(&s, voter);
    try t.expectEqual(@as(usize, 2), try s.verifications(gid));
}

test "hive: stored signatures and bindings are reverified at every quorum read" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    const voter = try pair(2);
    try trust(&s, voter);
    try s.publish(fixture);
    const vote = try voteBytes(voter, 6);
    defer a.free(vote);
    try s.vote(vote);
    var doc = &s.votes.items[0].document;
    try doc.value.object.put(doc.arena.allocator(), "gain_pct", .{ .float = 20 });
    try t.expectEqual(@as(usize, 1), try s.verifications(gid));
    try s.vote(vote);
    doc = &s.genomes.items[0].document;
    try doc.value.object.getPtr("proof").?.object.put(doc.arena.allocator(), "gain_pct", .{ .float = 20 });
    try t.expectEqual(@as(usize, 0), try s.verifications(gid));
    try t.expectEqual(@as(?[]u8, null), try s.genome(a, gid));
    try t.expectError(error.InvalidSignature, s.vote(vote));
}

test "hive: storage id must match even a valid signed replacement" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    const voter = try pair(2);
    try trust(&s, voter);
    try s.publish(fixture);
    const vote = try voteBytes(voter, 6);
    defer a.free(vote);
    try s.vote(vote);
    const doc = &s.genomes.items[0].document;
    try doc.value.object.put(doc.arena.allocator(), "genome_id", .{ .string = "other_01" });
    const replacement = try signDocument(doc, try crypto.keyPair(seed_hex), false);
    defer a.free(replacement);
    _ = try crypto.verifyPckg(a, doc.value, s.keys);
    for ([_][]const u8{ gid, "other_01" }) |id| {
        try t.expectEqual(@as(usize, 0), try s.verifications(id));
        try t.expectEqual(@as(?[]u8, null), try s.genome(a, id));
    }
    try t.expectError(error.WrongGenome, s.vote(vote));
}

test "hive: negative zero proof is refused and positive zero survives persistence" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    try s.setPinned(&.{pub_hex});
    const bad = try changed(fixture, "proof", "gain_pct", .{ .number_string = "-0.0" }, null, false);
    defer a.free(bad);
    try t.expectError(error.InvalidNumber, s.publish(bad));
    const good = try changed(fixture, "proof", "gain_pct", .{ .float = 0.0 }, try crypto.keyPair(seed_hex), false);
    defer a.free(good);
    try s.publish(good);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try s.save(tmp.dir, "store.json");
    try t.expect(try s.load(tmp.dir, "store.json"));
    try t.expectEqual(@as(usize, 1), try s.verifications(gid));
}

test {
    _ = @import("hive_canonical_test.zig");
}

fn repeated(comptime byte: u8, comptime n: usize) *const [n]u8 {
    return &@as([n]u8, @splat(byte));
}

test "hive: atomic private replacement reload and failed publication preserve the file" {
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var s = Store.init(a, t.io);
    defer s.deinit();
    const voter = try pair(2);
    try trust(&s, voter);
    try s.publish(fixture);
    try s.save(tmp.dir, "store.json");
    const vote = try voteBytes(voter, 6);
    defer a.free(vote);
    try s.vote(vote);
    try s.save(tmp.dir, "store.json");
    if (builtin.os.tag != .windows) {
        const stat = try tmp.dir.statFile(t.io, "store.json", .{});
        try t.expectEqual(@as(std.posix.mode_t, 0o600), stat.permissions.toMode() & 0o777);
    }
    var loaded = Store.init(a, t.io);
    defer loaded.deinit();
    try trust(&loaded, voter);
    try t.expect(try loaded.load(tmp.dir, "store.json"));
    try t.expectEqual(@as(usize, 2), try loaded.verifications(gid));
    const copy = (try loaded.genome(a, gid)).?;
    defer a.free(copy);
    try loaded.publish(copy);
    try t.expectEqualStrings(vote, loaded.votes.items[0].bytes);
    try tmp.dir.createDir(t.io, "blocked", .default_dir);
    if (s.save(tmp.dir, "blocked")) |_| return error.ExpectedFailure else |_| {}
    try t.expect(try loaded.load(tmp.dir, "store.json"));
    try t.expectEqual(@as(usize, 2), try loaded.verifications(gid));
    var it = tmp.dir.iterate();
    var count: usize = 0;
    while (try it.next(t.io)) |_| count += 1;
    try t.expectEqual(@as(usize, 2), count);
}

test "hive: corrupt truncated legacy and unsigned snapshots fail closed transactionally" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var s = Store.init(a, t.io);
    defer s.deinit();
    try s.setPinned(&.{pub_hex});
    try s.publish(fixture);
    try s.save(tmp.dir, "store.json");
    const bytes = try tmp.dir.readFileAlloc(t.io, "store.json", a, .limited(store.max_file_bytes));
    defer a.free(bytes);
    for (0..bytes.len) |end| try t.expect(!try s.loadJson(bytes[0..end]));
    for ([_][]const u8{ "null", "[]", "{}", "{\"genomes\":[],\"voters\":[1],\"verifications\":999}", "{\"schema\":\"myelin.hive.store.v1\",\"genomes\":{},\"votes\":[]}", "{\"schema\":\"myelin.hive.store.v1\",\"genomes\":[],\"votes\":[{\"voter\":\"x\",\"gain_pct\":1}]}", "{\"schema\":1,\"schema\":2}", "{\"x\":NaN}", "}" }) |invalid|
        try t.expect(!try s.loadJson(invalid));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "corrupt.json", .data = "{" });
    try t.expect(!try s.load(tmp.dir, "corrupt.json"));
    try t.expect(!try s.load(tmp.dir, "missing.json"));
    try t.expectEqual(@as(usize, 1), try s.verifications(gid));
    const forged = try std.fmt.allocPrint(a, "{{\"schema\":\"myelin.hive.store.v1\",\"genomes\":[{s}],\"votes\":[{{\"genome_id\":\"{s}\",\"voter_pubkey\":\"{s}\",\"code_sha256\":\"{s}\",\"gain_pct\":1}}]}}", .{ fixture, gid, pub_hex, sha });
    defer a.free(forged);
    try t.expect(!try s.loadJson(forged));
    try t.expectEqual(@as(usize, 1), try s.verifications(gid));
}

test "hive: explicit JSON byte nesting record and trust-list bounds" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    try s.setPinned(&.{pub_hex});
    const big = try a.alloc(u8, store.max_file_bytes + 1);
    defer a.free(big);
    @memset(big, ' ');
    try t.expect(!try s.loadJson(big));
    try t.expectError(error.TooLarge, s.publish(big[0 .. crypto.max_genome_bytes + 1]));
    try t.expectError(error.TooLarge, s.vote(big[0 .. crypto.max_vote_bytes + 1]));
    const deep = repeated('[', 33) ++ "0" ++ repeated(']', 33);
    try t.expectError(error.TooDeep, crypto.parse(a, deep, 1024));
    const many_keys: [store.max_keys + 1][]const u8 = @splat(pub_hex);
    try t.expectError(error.TooManyKeys, s.setPinned(&many_keys));
    try t.expectError(error.InvalidHex, s.setPinned(&.{"bad"}));
    try s.publish(fixture);
    for (1..store.max_genomes) |i| {
        const id = try std.fmt.allocPrint(a, "cap_{d}", .{i});
        defer a.free(id);
        const bytes = try changed(fixture, null, "genome_id", .{ .string = id }, try crypto.keyPair(seed_hex), false);
        defer a.free(bytes);
        try s.publish(bytes);
    }
    const overflow = try changed(fixture, null, "genome_id", .{ .string = "overflow" }, try crypto.keyPair(seed_hex), false);
    defer a.free(overflow);
    try t.expectError(error.TooManyGenomes, s.publish(overflow));
    try t.expectEqual(@as(usize, 1), try s.verifications(gid));
}

fn concurrentVote(s: *Store, vote: []const u8, failed: *std.atomic.Value(bool)) void {
    for (0..16) |_| {
        s.vote(vote) catch {
            failed.store(true, .monotonic);
            return;
        };
        const count = s.verifications(gid) catch {
            failed.store(true, .monotonic);
            return;
        };
        if (count != 2) failed.store(true, .monotonic);
    }
}

test "hive: concurrent duplicate votes serialize to one full envelope" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    const voter = try pair(2);
    try trust(&s, voter);
    try s.publish(fixture);
    const vote = try voteBytes(voter, 6);
    defer a.free(vote);
    var failed: std.atomic.Value(bool) = .init(false);
    var threads: [4]std.Thread = undefined;
    var started: usize = 0;
    defer for (threads[0..started]) |thread| thread.join();
    for (&threads) |*thread| {
        thread.* = try std.Thread.spawn(.{}, concurrentVote, .{ &s, vote, &failed });
        started += 1;
    }
    for (threads) |thread| thread.join();
    started = 0;
    try t.expect(!failed.load(.monotonic));
    try t.expectEqual(@as(usize, 1), s.votes.items.len);
    try t.expectEqual(@as(usize, 2), try s.verifications(gid));
}

test "hive: full vote capacity still permits replacing an existing voter" {
    var s = Store.init(a, t.io);
    defer s.deinit();
    const publisher = try crypto.keyPair(seed_hex);
    var voters: [129]crypto.Ed25519.KeyPair = undefined;
    var hex_keys: [130][64]u8 = undefined;
    var pins: [130][]const u8 = undefined;
    hex_keys[0] = std.fmt.bytesToHex(publisher.public_key.toBytes(), .lower);
    for (&voters, 0..) |*voter, i| {
        voter.* = try pair(@intCast(i + 1));
        hex_keys[i + 1] = std.fmt.bytesToHex(voter.public_key.toBytes(), .lower);
    }
    for (&hex_keys, &pins) |*key, *pin| pin.* = key;
    try s.setPinned(&pins);
    for (0..8) |i| {
        const id = try std.fmt.allocPrint(a, "votes_{d}", .{i});
        defer a.free(id);
        const genome = try changed(fixture, null, "genome_id", .{ .string = id }, publisher, false);
        defer a.free(genome);
        try s.publish(genome);
        for (voters[0..128]) |voter| {
            const base = try voteBytes(voter, 6);
            defer a.free(base);
            const vote = try changed(base, null, "genome_id", .{ .string = id }, voter, true);
            defer a.free(vote);
            try s.vote(vote);
        }
    }
    try t.expectEqual(@as(usize, store.max_votes), s.votes.items.len);
    const base = try voteBytes(voters[0], 7);
    defer a.free(base);
    const replacement = try changed(base, null, "genome_id", .{ .string = "votes_0" }, voters[0], true);
    defer a.free(replacement);
    try s.vote(replacement);
    const extra = try changed(base, null, "genome_id", .{ .string = "votes_0" }, voters[128], true);
    defer a.free(extra);
    try t.expectError(error.TooManyVotes, s.vote(extra));
    try t.expectEqual(@as(usize, 129), try s.verifications("votes_0"));
}

test "hive: maximum admitted nesting survives the store wrapper and reload" {
    var doc = try crypto.parse(a, fixture, crypto.max_genome_bytes);
    defer doc.deinit();
    var nested = Value{ .null = {} };
    for (0..crypto.max_depth - 1) |_| {
        var array = std.json.Array.init(doc.arena.allocator());
        try array.append(nested);
        nested = .{ .array = array };
    }
    try doc.value.object.put(doc.arena.allocator(), "nested", nested);
    const bytes = try signDocument(&doc, try crypto.keyPair(seed_hex), false);
    defer a.free(bytes);
    var s = Store.init(a, t.io);
    defer s.deinit();
    try s.setPinned(&.{pub_hex});
    try s.publish(bytes);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try s.save(tmp.dir, "store.json");
    try t.expect(try s.load(tmp.dir, "store.json"));
    try t.expectEqual(@as(usize, 1), try s.verifications(gid));
}
