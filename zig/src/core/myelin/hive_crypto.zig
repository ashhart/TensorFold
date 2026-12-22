//! Worker-compatible typed canonical messages and Ed25519 envelope admission.
const std = @import("std");
const Allocator = std.mem.Allocator;
pub const Value = std.json.Value;
pub const Ed25519 = std.crypto.sign.Ed25519;
pub const max_genome_bytes = 256 * 1024;
pub const max_vote_bytes = 16 * 1024;
pub const max_depth = 32;
const max_message_bytes = 1024 * 1024;

pub fn hexBytes(comptime n: usize, text: []const u8) ![n]u8 {
    if (text.len != n * 2) return error.InvalidHex;
    var bytes: [n]u8 = undefined;
    _ = std.fmt.hexToBytes(&bytes, text) catch return error.InvalidHex;
    return bytes;
}

pub fn keyPair(text: []const u8) !Ed25519.KeyPair {
    if (text.len == 64) return Ed25519.KeyPair.generateDeterministic(try hexBytes(32, text));
    const secret = try hexBytes(64, text);
    const pair = try Ed25519.KeyPair.generateDeterministic(secret[0..32].*);
    if (!std.crypto.timing_safe.eql([32]u8, pair.public_key.toBytes(), secret[32..].*))
        return error.KeyMismatch;
    return pair;
}

pub fn publicKey(text: []const u8) !Ed25519.PublicKey {
    return Ed25519.PublicKey.fromBytes(try hexBytes(32, text));
}

pub fn pinned(key: [32]u8, keys: []const [32]u8) bool {
    var found: u8 = 0;
    for (keys) |candidate| found |= @intFromBool(std.crypto.timing_safe.eql([32]u8, key, candidate));
    return found != 0;
}

pub fn sign(pair: Ed25519.KeyPair, message: []const u8) ![128]u8 {
    return std.fmt.bytesToHex((try pair.sign(message, null)).toBytes(), .lower);
}

pub fn verify(key: []const u8, message: []const u8, signature: []const u8) !void {
    const sig = Ed25519.Signature.fromBytes(try hexBytes(64, signature));
    sig.verify(message, try publicKey(key)) catch return error.InvalidSignature;
}

pub fn parse(a: Allocator, bytes: []const u8, limit: usize) !std.json.Parsed(Value) {
    return parseDepth(a, bytes, limit, max_depth);
}

pub fn parseDepth(a: Allocator, bytes: []const u8, limit: usize, depth_limit: usize) !std.json.Parsed(Value) {
    if (bytes.len > limit) return error.TooLarge;
    var scanner = std.json.Scanner.initCompleteInput(a, bytes);
    defer scanner.deinit();
    var depth: usize = 0;
    while (true) {
        switch (try scanner.next()) {
            .object_begin, .array_begin => {
                depth += 1;
                if (depth > depth_limit) return error.TooDeep;
            },
            .object_end, .array_end => {
                if (depth == 0) return error.InvalidJson;
                depth -= 1;
            },
            .end_of_document => break,
            else => {},
        }
    }
    return std.json.parseFromSlice(Value, a, bytes, .{ .allocate = .alloc_always, .parse_numbers = false });
}

pub fn field(value: Value, name: []const u8) Value {
    return if (value == .object) value.object.get(name) orelse .null else .null;
}

pub fn string(value: Value) ![]const u8 {
    return if (value == .string) value.string else error.ExpectedString;
}

pub fn number(value: Value) !f64 {
    const n: f64 = switch (value) {
        .float => |n| n,
        .integer => |n| @floatFromInt(n),
        .number_string => |s| std.fmt.parseFloat(f64, s) catch return error.InvalidNumber,
        else => return error.InvalidNumber,
    };
    if (!std.math.isFinite(n) or (n == 0 and std.math.signbit(n))) return error.InvalidNumber;
    return n;
}

pub fn gainPct(value: Value) !f64 {
    const n = try number(value);
    if (n < 0 or n > 500) return error.InvalidGain;
    return n;
}

pub fn genomeId(text: []const u8) !void {
    if (text.len == 0 or text.len > 64) return error.InvalidGenomeId;
    for (text) |c| if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '-') return error.InvalidGenomeId;
}

pub fn codeSha(text: []const u8) !void {
    if (text.len != 64) return error.InvalidCodeSha;
    for (text) |c| if (!std.ascii.isDigit(c) and !(c >= 'a' and c <= 'f')) return error.InvalidCodeSha;
}

fn hex(out: *std.Io.Writer.Allocating, bytes: []const u8) !void {
    if (bytes.len > max_message_bytes / 2 or out.written().len + bytes.len * 2 > max_message_bytes)
        return error.TooLarge;
    const alphabet = "0123456789abcdef";
    for (bytes) |c| try out.writer.writeAll(&.{ alphabet[c >> 4], alphabet[c & 15] });
}

fn less(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn object(a: Allocator, out: *std.Io.Writer.Allocating, value: Value, depth: usize, pckg: bool) anyerror!void {
    const keys = try a.dupe([]const u8, value.object.keys());
    defer a.free(keys);
    std.mem.sort([]const u8, keys, {}, less);
    try out.writer.writeByte('{');
    var first = true;
    for (keys) |key| {
        if (pckg and (std.mem.eql(u8, key, "signature") or std.mem.eql(u8, key, "hive"))) continue;
        for (key) |c| if (c > 127) return error.NonAsciiKey;
        if (!first) try out.writer.writeByte(',');
        first = false;
        try out.writer.writeByte('s');
        try hex(out, key);
        try out.writer.writeByte(':');
        try canonical(a, out, value.object.get(key).?, depth + 1);
    }
    try out.writer.writeByte('}');
}

fn canonical(a: Allocator, out: *std.Io.Writer.Allocating, value: Value, depth: usize) anyerror!void {
    if (depth > max_depth) return error.TooDeep;
    if (out.written().len > max_message_bytes) return error.TooLarge;
    switch (value) {
        .null => try out.writer.writeByte('n'),
        .bool => |b| try out.writer.writeByte(if (b) 't' else 'f'),
        .integer, .float, .number_string => {
            const bits: u64 = @bitCast(try number(value));
            try out.writer.print("d{x:0>16}", .{bits});
        },
        .string => |s| {
            if (!std.unicode.utf8ValidateSlice(s)) return error.InvalidUtf8;
            try out.writer.writeByte('s');
            try hex(out, s);
        },
        .array => |items| {
            try out.writer.writeByte('[');
            for (items.items, 0..) |item, i| {
                if (i != 0) try out.writer.writeByte(',');
                try canonical(a, out, item, depth + 1);
            }
            try out.writer.writeByte(']');
        },
        .object => try object(a, out, value, depth, false),
    }
}

pub fn signingMessage(a: Allocator, value: Value) ![]u8 {
    if (value != .object) return error.ExpectedObject;
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try out.writer.writeAll("myelin.pckg.v2\n");
    try object(a, &out, value, 0, true);
    return out.toOwnedSlice();
}

pub fn voteMessage(a: Allocator, value: Value) ![]u8 {
    if (value != .object) return error.ExpectedObject;
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try out.writer.writeAll("myelin.vote.v2\n{");
    for ([_][]const u8{ "chip_norm", "code_sha256", "gain_pct", "genome_id" }, 0..) |key, i| {
        if (i != 0) try out.writer.writeByte(',');
        try out.writer.writeByte('s');
        try hex(&out, key);
        try out.writer.writeByte(':');
        try canonical(a, &out, field(value, key), 1);
    }
    try out.writer.writeByte('}');
    return out.toOwnedSlice();
}

pub const Genome = struct { id: []const u8, sha: []const u8, publisher: [32]u8 };

fn namedChip(chip: []const u8) bool {
    var normalized: [12]u8 = undefined;
    var len: usize = 0;
    var separator = false;
    for (chip) |c| {
        if (!std.ascii.isAlphanumeric(c)) {
            separator = len != 0;
            continue;
        }
        if (separator) {
            if (len == normalized.len) return true;
            normalized[len] = '-';
            len += 1;
            separator = false;
        }
        if (len == normalized.len) return true;
        normalized[len] = std.ascii.toLower(c);
        len += 1;
    }
    return len != 0 and !std.mem.eql(u8, normalized[0..len], "unknown-chip");
}

pub fn verifyPckg(a: Allocator, value: Value, keys: []const [32]u8) !Genome {
    if (!std.mem.eql(u8, try string(field(value, "schema")), "myelin.pckg.v2")) return error.InvalidSchema;
    const id = try string(field(value, "genome_id"));
    try genomeId(id);
    const payload = field(value, "payload");
    const source = try string(field(payload, "source"));
    if (source.len == 0 or source.len > 128 * 1024) return error.InvalidSource;
    const sha = try string(field(payload, "code_sha256"));
    try codeSha(sha);
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &hash, .{});
    if (!std.mem.eql(u8, &std.fmt.bytesToHex(hash, .lower), sha)) return error.CodeMismatch;
    const proof = field(value, "proof");
    const exact = field(proof, "bit_exact");
    if (exact != .bool or !exact.bool) return error.NotExact;
    _ = try gainPct(field(proof, "gain_pct"));
    const hardware = field(value, "hardware");
    const chip = try string(field(hardware, "chip_norm"));
    if (!namedChip(chip)) return error.InvalidHardware;
    if (std.mem.trim(u8, try string(field(hardware, "backend")), " \t\r\n").len == 0)
        return error.InvalidHardware;
    const pubhex = try string(field(value, "publisher_pubkey"));
    const pubkey = try hexBytes(32, pubhex);
    if (!pinned(pubkey, keys)) return error.Unpinned;
    const message = try signingMessage(a, value);
    defer a.free(message);
    try verify(pubhex, message, try string(field(value, "signature")));
    return .{ .id = id, .sha = sha, .publisher = pubkey };
}

pub fn verifyVote(a: Allocator, value: Value, keys: []const [32]u8, genome: Genome) ![32]u8 {
    const id = try string(field(value, "genome_id"));
    const sha = try string(field(value, "code_sha256"));
    try genomeId(id);
    try codeSha(sha);
    if (!std.mem.eql(u8, genome.id, id)) return error.WrongGenome;
    if (!std.mem.eql(u8, genome.sha, sha)) return error.CodeMismatch;
    _ = try gainPct(field(value, "gain_pct"));
    const pubhex = try string(field(value, "voter_pubkey"));
    const pubkey = try hexBytes(32, pubhex);
    if (!pinned(pubkey, keys)) return error.Unpinned;
    const message = try voteMessage(a, value);
    defer a.free(message);
    try verify(pubhex, message, try string(field(value, "signature")));
    return pubkey;
}
