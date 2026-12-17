//! Host tests for slice 1: digests, path refusal, the exactness seal and the profile store.

const std = @import("std");
const testing = std.testing;
const Sha256 = std.crypto.hash.sha2.Sha256;
const fp = @import("fingerprint.zig");
const knobs = @import("knobs.zig");
const gate = @import("verify_gate.zig");
const store = @import("profile.zig");
const gov = @import("governor.zig");
const Config = knobs.CandidateConfig;
const sep = std.fs.path.sep;

pub const ada: fp.HardwareFingerprint = .{
    .backend = .cuda,
    .device_name = "NVIDIA RTX 6000 Ada",
    .arch_tag = "sm89",
    .core_count = 142,
    .memory_gib = 48,
    .driver_tag = "560.35 linux-6.8",
};
pub const pkey: fp.ProfileKey = .{ .hardware = ada, .model_revision = "qwen3-8b rev 3f2a9c", .binary_build = "build 0.9.1+abc" };

pub fn storeKey() !store.StoreKey {
    return store.StoreKey.of(pkey);
}

pub fn cfg(chunk: knobs.PrefillChunk, depth: u8, dispatch: knobs.DispatchTag) Config {
    return .{ .prefill_chunk = chunk, .domain = .mixed, .draft_depth = .{ .value = depth }, .dispatch = dispatch, .concurrency = 1 };
}

fn manualText(h: *Sha256, text: []const u8) void {
    manualInt(h, @intCast(text.len));
    h.update(text);
}

fn manualInt(h: *Sha256, v: u32) void {
    h.update(&[_]u8{ @truncate(v), @truncate(v >> 8), @truncate(v >> 16), @truncate(v >> 24) });
}

test "a hardware digest is the length-prefixed field encoding, stable and sensitive to every field" {
    var h = Sha256.init(.{});
    for ([_][]const u8{ "tensorfold.autotune.hw.v1", "cuda", ada.device_name, ada.arch_tag }) |t| manualText(&h, t);
    manualInt(&h, 142);
    manualInt(&h, 48);
    manualText(&h, ada.driver_tag);
    const want = std.fmt.bytesToHex(h.finalResult(), .lower);
    try testing.expectEqualStrings(&want, &(try ada.hwHash()));
    try testing.expectEqualStrings(&want, &(try pkey.hwHash()));
    var changed = [_]fp.HardwareFingerprint{ ada, ada, ada, ada, ada, ada };
    changed[0].backend = .hip;
    changed[1].device_name = "NVIDIA RTX 6000 Ad";
    changed[2].arch_tag = "sm90";
    changed[3].core_count = 141;
    changed[4].memory_gib = 47;
    changed[5].driver_tag = "560.36 linux-6.8";
    for (changed) |c| try testing.expect(!std.mem.eql(u8, &want, &(try c.hwHash())));
    var shifted = ada;
    shifted.device_name = "NVIDIA RTX 6000";
    shifted.arch_tag = "Ada sm89";
    try testing.expect(!std.mem.eql(u8, &want, &(try shifted.hwHash())));
}

test "the model digest ignores the binary, which gets its own digest" {
    var h = Sha256.init(.{});
    manualText(&h, "tensorfold.autotune.model.v1");
    manualText(&h, pkey.model_revision);
    try testing.expectEqualStrings(&std.fmt.bytesToHex(h.finalResult(), .lower), &(try pkey.modelHash()));
    var rebuilt = pkey;
    rebuilt.binary_build = "build 0.9.2+def";
    try testing.expectEqualStrings(&(try pkey.modelHash()), &(try rebuilt.modelHash()));
    try testing.expect(!std.mem.eql(u8, &(try pkey.binaryHash()), &(try rebuilt.binaryHash())));
    try fp.checkHex(&(try pkey.modelHash()));
}

test "fingerprint fields refuse separators, dot-dot, control bytes, edge spaces and overlong text" {
    const bad = [_]struct { []const u8, fp.Error }{
        .{ "../etc", error.BadFieldByte },  .{ "a/b", error.BadFieldByte },
        .{ "a\\b", error.BadFieldByte },    .{ "C:dev", error.BadFieldByte },
        .{ "gpu\x00", error.BadFieldByte }, .{ "gpu\n", error.BadFieldByte },
        .{ "..", error.BadFieldShape },     .{ "rev..1", error.BadFieldShape },
        .{ " lead", error.BadFieldShape },  .{ "trail ", error.BadFieldShape },
        .{ "", error.EmptyField },          .{ "a*b", error.BadFieldByte },
        .{ "~root", error.BadFieldByte },   .{ "gpu\xc3\xa9", error.BadFieldByte },
    };
    for (bad) |case| {
        var hw = ada;
        hw.device_name = case[0];
        try testing.expectError(case[1], hw.hwHash());
        var k = pkey;
        k.model_revision = case[0];
        try testing.expectError(case[1], k.modelHash());
    }
    const long: [fp.max_field_len + 1]u8 = @splat('a');
    var hw = ada;
    hw.arch_tag = &long;
    try testing.expectError(error.FieldTooLong, hw.hwHash());
    hw.arch_tag = long[0..fp.max_field_len];
    _ = try hw.hwHash();
    hw.core_count = 0;
    try testing.expectError(error.ZeroCount, hw.hwHash());
}

test "only 64 lowercase hex digits pass as a path segment" {
    const good = try pkey.modelHash();
    try fp.checkHex(&good);
    var upper = good;
    upper[0] = 'A';
    try testing.expectError(error.BadHex, fp.checkHex(&upper));
    try testing.expectError(error.BadHex, fp.checkHex(good[0..63]));
    try testing.expectError(error.BadHex, fp.checkHex(good ++ "0"));
    var dotted = good;
    @memcpy(dotted[0..3], "../");
    try testing.expectError(error.BadHex, fp.checkHex(&dotted));
    var slash = good;
    slash[10] = sep;
    try testing.expectError(error.BadHex, fp.checkHex(&slash));
}

test "candidate ids round-trip and refuse out-of-range fields, wrong tags and bad text" {
    const c: Config = .{ .prefill_chunk = .c4096, .domain = .json, .draft_depth = try .init(16), .dispatch = .dedup_4cta, .concurrency = 64 };
    const id = try c.id();
    try testing.expect(c.eql(try id.decode()));
    try testing.expect(id.eql(try knobs.CandidateId.parse(&id.text())));
    try testing.expectEqual(@as(u32, 4096), c.prefill_chunk.tokens());
    try testing.expect((try Config.canonical.id()).eql(try knobs.CandidateId.parse(&(try Config.canonical.id()).text())));
    try testing.expectError(error.DraftDepthRange, knobs.DraftDepth.init(0));
    try testing.expectError(error.DraftDepthRange, knobs.DraftDepth.init(17));
    var bad = c;
    bad.draft_depth = .{ .value = 0 };
    try testing.expectError(error.DraftDepthRange, bad.id());
    bad.draft_depth = .{ .value = 17 };
    try testing.expectError(error.DraftDepthRange, bad.id());
    bad = c;
    bad.concurrency = 0;
    try testing.expectError(error.ConcurrencyRange, bad.id());
    bad.concurrency = 65;
    try testing.expectError(error.ConcurrencyRange, bad.id());
    for ([_]u32{ 0, 0xa0000000, 0xa1040000, 0xa1800000, 0xa1000700, 0xa1020000 | (64 << 11) }) |raw|
        try testing.expectError(error.BadCandidateId, (knobs.CandidateId{ .raw = raw }).decode());
    for ([_][]const u8{ "", "a100000", "a10000000", "A1000000", "a10000g0", "../../..", "a1\\00000" }) |s|
        try testing.expectError(error.BadCandidateId, knobs.CandidateId.parse(s));
    try testing.expect(knobs.DispatchTag.metal_nax.runsOn(.metal) and !knobs.DispatchTag.metal_nax.runsOn(.cuda));
    try testing.expect(knobs.DispatchTag.cuda_graph.runsOn(.cuda) and !knobs.DispatchTag.cuda_graph.runsOn(.cpu));
}

pub const ref_tokens = [_]u32{ 151644, 872, 198, 9707, 11, 1879, 0, 4294967295 };
pub const ref_logits = [_]f32{ -0.0, 0.0, 1.0, -3.25, 1.0e-45, -1.0e-45, 3.4028235e38, 0.33333334 };

pub fn refWords() [ref_logits.len]u32 {
    return @bitCast(ref_logits);
}

test "one ULP, one zero sign and one token each fail closed with a blacklist marker" {
    const words = refWords();
    const ref = try gate.seal(&ref_tokens, .{ .f32 = &words });
    try testing.expectEqual(gate.ExactnessVerdict.exact, gate.verifyCandidate(ref, &ref_tokens, .fromFloats(&ref_logits)));
    for (0..words.len) |i| for ([_]u32{ 1, 0x8000_0000 }) |flip| {
        var w = words;
        w[i] ^= flip;
        if (gate.hasNonFinite(.{ .f32 = &w })) continue;
        try testing.expectEqual(gate.ExactnessVerdict.logit_bit_mismatch, gate.verifyCandidate(ref, &ref_tokens, .{ .f32 = &w }));
    };
    var ulp_up = ref_logits;
    ulp_up[2] = std.math.nextAfter(f32, 1.0, 2.0);
    try testing.expectEqual(gate.ExactnessVerdict.logit_bit_mismatch, gate.verifyCandidate(ref, &ref_tokens, .fromFloats(&ulp_up)));
    for (0..ref_tokens.len) |i| {
        var t = ref_tokens;
        t[i] +%= 1;
        try testing.expectEqual(gate.ExactnessVerdict.token_mismatch, gate.verifyCandidate(ref, &t, .{ .f32 = &words }));
    }
    try testing.expectEqual(gate.ExactnessVerdict.token_mismatch, gate.verifyCandidate(ref, ref_tokens[0..7], .{ .f32 = &words }));
    try testing.expectEqual(gate.ExactnessVerdict.logit_bit_mismatch, gate.verifyCandidate(ref, &ref_tokens, .{ .f32 = words[0..7] }));
    const halves: [8]u16 = @splat(0x3f80);
    try testing.expectEqual(gate.ExactnessVerdict.logit_bit_mismatch, gate.verifyCandidate(ref, &ref_tokens, .{ .bf16 = &halves }));
    const id = try Config.canonical.id();
    try testing.expectEqual(null, gate.markerFor(id, .exact));
    for ([_]gate.ExactnessVerdict{ .token_mismatch, .logit_bit_mismatch, .non_finite }) |v|
        try testing.expectEqual(v, gate.markerFor(id, v).?.verdict);
}

test "bf16 seals distinguish one ULP and a zero's sign" {
    const halves = [_]u16{ 0x0000, 0x8000, 0x3f80, 0xc050, 0x0001, 0x7f7f };
    const ref = try gate.seal(&ref_tokens, .{ .bf16 = &halves });
    try testing.expectEqual(gate.ExactnessVerdict.exact, gate.verifyCandidate(ref, &ref_tokens, .{ .bf16 = &halves }));
    for (0..halves.len) |i| for ([_]u16{ 1, 0x8000 }) |flip| {
        var h = halves;
        h[i] ^= flip;
        try testing.expectEqual(gate.ExactnessVerdict.logit_bit_mismatch, gate.verifyCandidate(ref, &ref_tokens, .{ .bf16 = &h }));
    };
}

test "NaN and infinity are refused in the reference and in every candidate, f32 and bf16" {
    for ([_]u32{ 0x7fc0_0000, 0x7f80_0001, 0xffc0_0000, 0x7f80_0000, 0xff80_0000, 0x7fff_ffff }) |bad| {
        var w = refWords();
        w[5] = bad;
        try testing.expectError(error.NonFinite, gate.seal(&ref_tokens, .{ .f32 = &w }));
        const ref = try gate.seal(&ref_tokens, .{ .f32 = &refWords() });
        try testing.expectEqual(gate.ExactnessVerdict.non_finite, gate.verifyCandidate(ref, &ref_tokens, .{ .f32 = &w }));
        try testing.expectEqual(gate.ExactnessVerdict.non_finite, gate.verifyCandidate(ref, ref_tokens[1..], .{ .f32 = &w }));
    }
    for ([_]u16{ 0x7fc0, 0x7f81, 0x7f80, 0xff80, 0xffc1 }) |bad| {
        const h = [_]u16{ 0x3f80, bad };
        try testing.expectError(error.NonFinite, gate.seal(&ref_tokens, .{ .bf16 = &h }));
    }
    const edge = [_]u32{ 0x7f7f_ffff, 0xff7f_ffff, 0x0000_0001, 0x8000_0000 };
    _ = try gate.seal(&ref_tokens, .{ .f32 = &edge });
}

pub const fast150 = cfg(.c4096, 4, .default);
pub const noise50 = cfg(.c1024, 4, .default);
pub const edge149 = cfg(.c512, 4, .default);
pub const fast300 = cfg(.c2048, 4, .cuda_graph);

pub fn tmpStore(tmp: *testing.TmpDir) store.ProfileStore {
    return .{ .dir = tmp.dir, .io = testing.io };
}

fn sealedWinner(c: Config, gain: u32) !store.Winner {
    const r = (try gate.seal(&ref_tokens, .fromFloats(&ref_logits))).seal();
    return .{ .id = try c.id(), .gain_bps = gain, .verified = true, .reference = r, .candidate = r };
}

fn sample(a: std.mem.Allocator) !store.Profile {
    var p = store.Profile.init(try storeKey());
    errdefer p.deinit(a);
    try p.promote(a, try sealedWinner(fast150, 150));
    var json = fast300;
    json.domain = .json;
    try p.promote(a, try sealedWinner(json, 420));
    try p.blacklist(a, .{ .id = try edge149.id(), .verdict = .logit_bit_mismatch });
    return p;
}

test "profiles save atomically under <hw><sep><model>.json and reload exactly" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const s = tmpStore(&tmp);
    const key = try storeKey();
    try testing.expectEqual(store.Miss.absent, (try s.load(a, key)).miss);
    var p = try sample(a);
    defer p.deinit(a);
    try s.save(a, &p);
    try s.save(a, &p);
    const want_path = (try pkey.hwHash()) ++ [_]u8{sep} ++ (try pkey.modelHash()) ++ ".json".*;
    var buf: [store.path_len]u8 = undefined;
    try testing.expectEqualStrings(&want_path, try store.relativePath(&buf, key));
    _ = try tmp.dir.statFile(testing.io, &want_path, .{});
    var hw_dir = try tmp.dir.openDir(testing.io, &key.hw, .{ .iterate = true });
    defer hw_dir.close(testing.io);
    var it = hw_dir.iterate();
    var entries: usize = 0;
    while (try it.next(testing.io)) |e| : (entries += 1) try testing.expectEqualStrings(want_path[65..], e.name);
    try testing.expectEqual(@as(usize, 1), entries);
    var loaded = (try s.load(a, key)).hit;
    defer loaded.deinit(a);
    const x = try p.encode(a);
    defer a.free(x);
    const y = try loaded.encode(a);
    defer a.free(y);
    try testing.expectEqualStrings(x, y);
    try testing.expect(loaded.isBlacklisted(try edge149.id()));
    try testing.expectEqual(@as(u32, 420), loaded.winnerFor(.json).?.gain_bps);
    try testing.expect(try s.remove(key));
    try testing.expect(!try s.remove(key));
    try tmp.dir.createDirPath(testing.io, &want_path);
    try testing.expect(std.meta.isError(s.save(a, &p)));
    var after = hw_dir.iterate();
    var left: usize = 0;
    while (try after.next(testing.io)) |e| : (left += 1) try testing.expectEqualStrings(want_path[65..], e.name);
    try testing.expectEqual(@as(usize, 1), left);
    const root = try store.defaultRoot(a, "home");
    defer a.free(root);
    try testing.expectEqualStrings("home" ++ [_]u8{sep} ++ ".tensorfold" ++ [_]u8{sep} ++ "tuned", root);
}

fn missFor(a: std.mem.Allocator, text: []const u8, key: store.StoreKey) !store.Miss {
    const got = try store.decode(a, text, key);
    return switch (got) {
        .miss => |m| m,
        .hit => |h| {
            var p = h;
            p.deinit(a);
            return error.UnexpectedHit;
        },
    };
}

fn swap(a: std.mem.Allocator, text: []const u8, old: []const u8, new: []const u8) ![]u8 {
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, text, old));
    return std.mem.replaceOwned(u8, a, text, old, new);
}

test "a stale binary, other key, schema, corrupt text or unverified winner is a clean miss" {
    const a = testing.allocator;
    var p = try sample(a);
    defer p.deinit(a);
    const good = try p.encode(a);
    defer a.free(good);
    const key = p.key;
    var stale = key;
    stale.binary = try (fp.ProfileKey{ .hardware = ada, .model_revision = pkey.model_revision, .binary_build = "b2" }).binaryHash();
    try testing.expectEqual(store.Miss.stale_binary, try missFor(a, good, stale));
    var other = key;
    other.model[0] ^= 1;
    try testing.expectEqual(store.Miss.key_mismatch, try missFor(a, good, other));
    const r = std.fmt.bytesToHex(p.winners.items[0].reference, .lower);
    var forged = r;
    forged[0] = if (r[0] == '0') '1' else '0';
    const edits = [_]struct { []const u8, []const u8, store.Miss }{
        .{ "\"schema\":1", "\"schema\":2", .schema_mismatch },
        .{ "\"schema\":1", "\"schema\":\"1\"", .corrupt },
        .{ "\"gain_bps\":150,\"verified\":true", "\"gain_bps\":150,\"verified\":false", .unverified },
        .{ "\"candidate\":\"" ++ r ++ "\"}],\"black", "\"candidate\":\"" ++ forged ++ "\"}],\"black", .unverified },
        .{ "\"gain_bps\":150", "\"gain_bps\":-150", .corrupt },
        .{ "\"gain_bps\":150", "\"gain_bps\":0", .corrupt },
        .{ "\"verdict\":\"logit_bit_mismatch\"", "\"verdict\":\"exact\"", .corrupt },
        .{ "\"verdict\":\"logit_bit_mismatch\"", "\"verdict\":\"drift\"", .corrupt },
        .{ "\"blacklisted\":[", "\"extra\":0,\"blacklisted\":[", .corrupt },
        .{ "\"blacklisted\":[", "\"winners\":[],\"blacklisted\":[", .corrupt },
        .{ "]}\n", "]", .corrupt },
        .{ "]}\n", "]}", .corrupt },
        .{ "{\"schema\":1,", "{ \"schema\":1,", .corrupt },
    };
    for (edits) |e| {
        const text = try swap(a, good, e[0], e[1]);
        defer a.free(text);
        try testing.expectEqual(e[2], try missFor(a, text, key));
    }
    const fast_id = try fast150.id();
    var json_cfg = fast300;
    json_cfg.domain = .json;
    const two_mixed = try swap(a, good, &(try json_cfg.id()).text(), &(try noise50.id()).text());
    defer a.free(two_mixed);
    try testing.expectEqual(store.Miss.corrupt, try missFor(a, two_mixed, key));
    const marker = "{\"id\":\"" ++ (try edge149.id()).text() ++ "\",\"verdict\":\"logit_bit_mismatch\"}";
    const twice = try swap(a, good, marker, marker ++ "," ++ marker);
    defer a.free(twice);
    try testing.expectEqual(store.Miss.corrupt, try missFor(a, twice, key));
    const id_text = try swap(a, good, &fast_id.text(), "../../..");
    defer a.free(id_text);
    try testing.expectEqual(store.Miss.corrupt, try missFor(a, id_text, key));
    const hw_text = try swap(a, good, &key.hw, "..\\..\\" ++ key.hw[6..]);
    defer a.free(hw_text);
    try testing.expectEqual(store.Miss.corrupt, try missFor(a, hw_text, key));
    for ([_][]const u8{ "", "{", "null", "[]", "{\"schema\":1}", "\x00\xff", good[0 .. good.len / 2] }) |t|
        try testing.expect((try missFor(a, t, key)) == .corrupt or (try missFor(a, t, key)) == .schema_mismatch);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const s = tmpStore(&tmp);
    var buf: [store.path_len]u8 = undefined;
    try tmp.dir.createDirPath(testing.io, &key.hw);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = try store.relativePath(&buf, key), .data = "{\"schema\":1,\"hw\":" });
    try testing.expectEqual(store.Miss.corrupt, (try s.load(a, key)).miss);
    const huge: [store.max_profile_bytes]u8 = @splat(' ');
    try tmp.dir.writeFile(testing.io, .{ .sub_path = try store.relativePath(&buf, key), .data = &huge });
    try testing.expectEqual(store.Miss.too_large, (try s.load(a, key)).miss);
    try s.save(a, &p);
    try testing.expectEqual(store.Miss.stale_binary, (try s.load(a, stale)).miss);
}
