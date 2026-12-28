//! Ed25519 signed JSON execution receipts for exact agent hibernation, thawing, and COW branch forks.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

/// 2^64 as f64: a rounded value must stay below it before `@intFromFloat` to u64.
const u64_bound: f64 = 18446744073709551616.0;

pub const Ed25519 = std.crypto.sign.Ed25519;
pub const domain = "tensorfold-hibernation-receipt-v1\n";
pub const schema_version: u32 = 1;

pub const ReceiptFields = struct {
    model_digest: [32]u8,
    contract_digest: [32]u8,
    prompt_hash: [32]u8,
    state_hash: [32]u8,
    tfsnap_sha256: [32]u8,
    continuation_hash: [32]u8,
    parent_state_hash: [32]u8 = @splat(0),
    prompt_tokens: u32,
    prefix_generated_tokens: u32,
    continuation_tokens: u32,
    branch_id: u32 = 0,
    sampling_mode: []const u8,
    seed: u64 = 0,
    temperature_e6: u64 = 0,
    uncompressed_bytes: u64,
    compressed_tfsnap_bytes: u64,
    compression_ratio_e6: u64,
    freeze_us: u64,
    thaw_us: u64,
    code_rev: []const u8,
    exact_match: bool,
};

pub const VerifiedReceipt = struct {
    gpa: Allocator,
    fields: ReceiptFields,
    sampling_mode_owned: []u8,
    code_rev_owned: []u8,
    public_key: [32]u8,
    signature: [64]u8,

    pub fn deinit(self: *VerifiedReceipt) void {
        self.gpa.free(self.sampling_mode_owned);
        self.gpa.free(self.code_rev_owned);
        self.* = undefined;
    }
};

pub const VerifyError = Allocator.Error || error{
    InvalidReceiptJson,
    MissingReceiptField,
    InvalidHexField,
    UnsupportedReceiptVersion,
    UntrustedPublicKey,
    InvalidSignature,
    ExactMatchFalse,
};

/// Computes `uncompressed / compressed` scaled by 1e6 (0 when compressed is 0).
pub fn ratioE6(uncompressed: u64, compressed: u64) u64 {
    if (compressed == 0) return 0;
    const scaled = @as(u128, uncompressed) * 1_000_000;
    return @intCast(@min(scaled / compressed, std.math.maxInt(u64)));
}

/// Converts a non-negative finite float temperature to fixed 1e6 integer units for canonical signing.
pub fn floatToE6(v: f64) u64 {
    if (!std.math.isFinite(v) or v <= 0.0) return 0;
    const scaled = @round(v * 1_000_000.0);
    if (!(scaled < u64_bound)) return std.math.maxInt(u64);
    return @intFromFloat(scaled);
}

/// `v * scale` rounded to u64, or null when `v` is NaN, infinite, negative or the result leaves u64.
pub fn scaledU64(v: f64, scale: f64) ?u64 {
    if (!std.math.isFinite(v) or v < 0.0) return null;
    const scaled = @round(v * scale);
    if (!std.math.isFinite(scaled) or !(scaled < u64_bound)) return null;
    return @intFromFloat(scaled);
}

/// Loads an Ed25519 signing key from a 32-byte raw or 64-hex seed file, or generates and saves a fresh key.
pub fn loadOrCreateKeyPair(gpa: Allocator, io: std.Io, key_path: ?[]const u8) !Ed25519.KeyPair {
    const path = key_path orelse return Ed25519.KeyPair.generate(io);
    if (readKeyFile(io, gpa, path)) |raw| {
        defer gpa.free(raw);
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        var seed: [Ed25519.KeyPair.seed_length]u8 = undefined;
        if (raw.len == seed.len) {
            @memcpy(&seed, raw);
        } else if (trimmed.len == seed.len * 2) {
            _ = std.fmt.hexToBytes(&seed, trimmed) catch return error.InvalidKeyFile;
        } else {
            return error.InvalidKeyFile;
        }
        return try Ed25519.KeyPair.generateDeterministic(seed);
    } else |err| switch (err) {
        error.FileNotFound => {
            const kp = Ed25519.KeyPair.generate(io);
            const seed = kp.secret_key.seed();
            const hex = std.fmt.bytesToHex(seed, .lower);
            var f = try std.Io.Dir.cwd().createFile(io, path, .{ .exclusive = true, .permissions = key_permissions });
            defer f.close(io);
            try f.writeStreamingAll(io, &hex);
            return kp;
        },
        else => return err,
    }
}

/// A new key file is owner read and write only (0o600) where the platform has POSIX modes.
const key_permissions: std.Io.File.Permissions = if (builtin.os.tag == .windows) .default_file else .fromMode(0o600);

/// The key file's bytes, never through a final symlink.
fn readKeyFile(io: std.Io, gpa: Allocator, path: []const u8) ![]u8 {
    var f = try std.Io.Dir.cwd().openFile(io, path, .{ .follow_symlinks = false, .allow_directory = false });
    defer f.close(io);
    var r = f.reader(io, &.{});
    return r.interface.allocRemaining(gpa, .limited(256)) catch |e| switch (e) {
        error.ReadFailed => r.err.?,
        else => |x| x,
    };
}

fn appendCanonicalMessage(gpa: Allocator, out: *std.ArrayList(u8), f: ReceiptFields, pub_key: [32]u8) !void {
    const m_hex = std.fmt.bytesToHex(f.model_digest, .lower);
    const c_hex = std.fmt.bytesToHex(f.contract_digest, .lower);
    const p_hex = std.fmt.bytesToHex(f.prompt_hash, .lower);
    const s_hex = std.fmt.bytesToHex(f.state_hash, .lower);
    const t_hex = std.fmt.bytesToHex(f.tfsnap_sha256, .lower);
    const k_hex = std.fmt.bytesToHex(f.continuation_hash, .lower);
    const ps_hex = std.fmt.bytesToHex(f.parent_state_hash, .lower);
    const pk_hex = std.fmt.bytesToHex(pub_key, .lower);
    const line = try std.fmt.allocPrint(
        gpa,
        "{s}v={d}\nmodel={s}\ncontract={s}\nprompt={s}\nstate={s}\ntfsnap={s}\ncont={s}\nparent={s}\n" ++
            "ptok={d}\nprefix={d}\nctok={d}\nbranch={d}\nmode={s}\nseed={d}\ntemp_e6={d}\n" ++
            "uncomp={d}\ncomp={d}\nratio_e6={d}\nfreeze_us={d}\nthaw_us={d}\nrev={s}\nexact={d}\npk={s}\n",
        .{
            domain,
            schema_version,
            &m_hex,
            &c_hex,
            &p_hex,
            &s_hex,
            &t_hex,
            &k_hex,
            &ps_hex,
            f.prompt_tokens,
            f.prefix_generated_tokens,
            f.continuation_tokens,
            f.branch_id,
            f.sampling_mode,
            f.seed,
            f.temperature_e6,
            f.uncompressed_bytes,
            f.compressed_tfsnap_bytes,
            f.compression_ratio_e6,
            f.freeze_us,
            f.thaw_us,
            f.code_rev,
            @intFromBool(f.exact_match),
            &pk_hex,
        },
    );
    defer gpa.free(line);
    try out.appendSlice(gpa, line);
}

fn appendEscapedJsonString(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(gpa, '"');
    for (s) |ch| switch (ch) {
        '"' => try out.appendSlice(gpa, "\\\""),
        '\\' => try out.appendSlice(gpa, "\\\\"),
        '\n' => try out.appendSlice(gpa, "\\n"),
        '\r' => try out.appendSlice(gpa, "\\r"),
        '\t' => try out.appendSlice(gpa, "\\t"),
        else => if (ch < 0x20) {
            var buf: [6]u8 = undefined;
            const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{ch}) catch unreachable;
            try out.appendSlice(gpa, esc);
        } else try out.append(gpa, ch),
    };
    try out.append(gpa, '"');
}

/// Signs `fields` with Ed25519 under `domain` and renders the canonical JSON receipt document.
pub fn signToJson(gpa: Allocator, f: ReceiptFields, kp: Ed25519.KeyPair) ![]u8 {
    const pub_bytes = kp.public_key.toBytes();
    var msg: std.ArrayList(u8) = .empty;
    defer msg.deinit(gpa);
    try appendCanonicalMessage(gpa, &msg, f, pub_bytes);
    const sig = try kp.sign(msg.items, null);

    const m_hex = std.fmt.bytesToHex(f.model_digest, .lower);
    const c_hex = std.fmt.bytesToHex(f.contract_digest, .lower);
    const p_hex = std.fmt.bytesToHex(f.prompt_hash, .lower);
    const s_hex = std.fmt.bytesToHex(f.state_hash, .lower);
    const t_hex = std.fmt.bytesToHex(f.tfsnap_sha256, .lower);
    const k_hex = std.fmt.bytesToHex(f.continuation_hash, .lower);
    const ps_hex = std.fmt.bytesToHex(f.parent_state_hash, .lower);
    const pk_hex = std.fmt.bytesToHex(pub_bytes, .lower);
    const sig_hex = std.fmt.bytesToHex(sig.toBytes(), .lower);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const head = try std.fmt.allocPrint(
        gpa,
        "{{\n" ++
            "  \"schema_version\": {d},\n" ++
            "  \"model_digest\": \"{s}\",\n" ++
            "  \"contract_digest\": \"{s}\",\n" ++
            "  \"prompt_hash\": \"{s}\",\n" ++
            "  \"state_hash\": \"{s}\",\n" ++
            "  \"tfsnap_sha256\": \"{s}\",\n" ++
            "  \"continuation_hash\": \"{s}\",\n" ++
            "  \"parent_state_hash\": \"{s}\",\n" ++
            "  \"prompt_tokens\": {d},\n" ++
            "  \"prefix_generated_tokens\": {d},\n" ++
            "  \"continuation_tokens\": {d},\n" ++
            "  \"branch_id\": {d},\n" ++
            "  \"sampling_mode\": ",
        .{
            schema_version,
            &m_hex,
            &c_hex,
            &p_hex,
            &s_hex,
            &t_hex,
            &k_hex,
            &ps_hex,
            f.prompt_tokens,
            f.prefix_generated_tokens,
            f.continuation_tokens,
            f.branch_id,
        },
    );
    defer gpa.free(head);
    try out.appendSlice(gpa, head);
    try appendEscapedJsonString(gpa, &out, f.sampling_mode);

    const mid = try std.fmt.allocPrint(
        gpa,
        ",\n" ++
            "  \"seed\": {d},\n" ++
            "  \"temperature\": {d}.{d:0>6},\n" ++
            "  \"uncompressed_bytes\": {d},\n" ++
            "  \"compressed_tfsnap_bytes\": {d},\n" ++
            "  \"compression_ratio\": {d}.{d:0>6},\n" ++
            "  \"freeze_ms\": {d}.{d:0>3},\n" ++
            "  \"thaw_ms\": {d}.{d:0>3},\n" ++
            "  \"code_rev\": ",
        .{
            f.seed,
            f.temperature_e6 / 1_000_000,
            f.temperature_e6 % 1_000_000,
            f.uncompressed_bytes,
            f.compressed_tfsnap_bytes,
            f.compression_ratio_e6 / 1_000_000,
            f.compression_ratio_e6 % 1_000_000,
            f.freeze_us / 1000,
            f.freeze_us % 1000,
            f.thaw_us / 1000,
            f.thaw_us % 1000,
        },
    );
    defer gpa.free(mid);
    try out.appendSlice(gpa, mid);
    try appendEscapedJsonString(gpa, &out, f.code_rev);

    const tail = try std.fmt.allocPrint(
        gpa,
        ",\n" ++
            "  \"exact_match\": {s},\n" ++
            "  \"public_key\": \"{s}\",\n" ++
            "  \"signature\": \"{s}\"\n" ++
            "}}\n",
        .{
            if (f.exact_match) "true" else "false",
            &pk_hex,
            &sig_hex,
        },
    );
    defer gpa.free(tail);
    try out.appendSlice(gpa, tail);
    return out.toOwnedSlice(gpa);
}

fn parseHexArray(comptime N: usize, obj: std.json.ObjectMap, key: []const u8) VerifyError![N]u8 {
    const val = obj.get(key) orelse return error.MissingReceiptField;
    if (val != .string or val.string.len != N * 2) return error.InvalidHexField;
    var out: [N]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, val.string) catch return error.InvalidHexField;
    return out;
}

fn parseU64Field(obj: std.json.ObjectMap, key: []const u8) VerifyError!u64 {
    const val = obj.get(key) orelse return error.MissingReceiptField;
    return switch (val) {
        .integer => |i| if (i >= 0) @intCast(i) else error.InvalidReceiptJson,
        else => error.InvalidReceiptJson,
    };
}

fn parseU32Field(obj: std.json.ObjectMap, key: []const u8) VerifyError!u32 {
    const v = try parseU64Field(obj, key);
    if (v > std.math.maxInt(u32)) return error.InvalidReceiptJson;
    return @intCast(v);
}

fn parseScaledDecimal(obj: std.json.ObjectMap, key: []const u8, scale: f64) VerifyError!u64 {
    const val = obj.get(key) orelse return error.MissingReceiptField;
    const f: f64 = switch (val) {
        .float => |x| x,
        .integer => |i| @floatFromInt(i),
        else => return error.InvalidReceiptJson,
    };
    return scaledU64(f, scale) orelse error.InvalidReceiptJson;
}

/// Strictly verifies a signed JSON hibernation receipt with Ed25519 `verifyStrict` over every bound field.
pub fn verifyJson(gpa: Allocator, json_bytes: []const u8, expected_pubkey: ?[32]u8) VerifyError!VerifiedReceipt {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{}) catch return error.InvalidReceiptJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidReceiptJson;
    const obj = parsed.value.object;

    const ver = try parseU32Field(obj, "schema_version");
    if (ver != schema_version) return error.UnsupportedReceiptVersion;

    const mode_val = obj.get("sampling_mode") orelse return error.MissingReceiptField;
    if (mode_val != .string) return error.InvalidReceiptJson;
    const rev_val = obj.get("code_rev") orelse return error.MissingReceiptField;
    if (rev_val != .string) return error.InvalidReceiptJson;
    const exact_val = obj.get("exact_match") orelse return error.MissingReceiptField;
    if (exact_val != .bool) return error.InvalidReceiptJson;

    const pub_bytes = try parseHexArray(32, obj, "public_key");
    const sig_bytes = try parseHexArray(64, obj, "signature");
    if (expected_pubkey) |want| {
        if (!std.mem.eql(u8, &pub_bytes, &want)) return error.UntrustedPublicKey;
    }

    const mode_owned = try gpa.dupe(u8, mode_val.string);
    errdefer gpa.free(mode_owned);
    const rev_owned = try gpa.dupe(u8, rev_val.string);
    errdefer gpa.free(rev_owned);

    const fields: ReceiptFields = .{
        .model_digest = try parseHexArray(32, obj, "model_digest"),
        .contract_digest = try parseHexArray(32, obj, "contract_digest"),
        .prompt_hash = try parseHexArray(32, obj, "prompt_hash"),
        .state_hash = try parseHexArray(32, obj, "state_hash"),
        .tfsnap_sha256 = try parseHexArray(32, obj, "tfsnap_sha256"),
        .continuation_hash = try parseHexArray(32, obj, "continuation_hash"),
        .parent_state_hash = try parseHexArray(32, obj, "parent_state_hash"),
        .prompt_tokens = try parseU32Field(obj, "prompt_tokens"),
        .prefix_generated_tokens = try parseU32Field(obj, "prefix_generated_tokens"),
        .continuation_tokens = try parseU32Field(obj, "continuation_tokens"),
        .branch_id = try parseU32Field(obj, "branch_id"),
        .sampling_mode = mode_owned,
        .seed = try parseU64Field(obj, "seed"),
        .temperature_e6 = try parseScaledDecimal(obj, "temperature", 1_000_000.0),
        .uncompressed_bytes = try parseU64Field(obj, "uncompressed_bytes"),
        .compressed_tfsnap_bytes = try parseU64Field(obj, "compressed_tfsnap_bytes"),
        .compression_ratio_e6 = try parseScaledDecimal(obj, "compression_ratio", 1_000_000.0),
        .freeze_us = try parseScaledDecimal(obj, "freeze_ms", 1000.0),
        .thaw_us = try parseScaledDecimal(obj, "thaw_ms", 1000.0),
        .code_rev = rev_owned,
        .exact_match = exact_val.bool,
    };

    var msg: std.ArrayList(u8) = .empty;
    defer msg.deinit(gpa);
    try appendCanonicalMessage(gpa, &msg, fields, pub_bytes);

    const pk = Ed25519.PublicKey.fromBytes(pub_bytes) catch return error.InvalidSignature;
    const sig = Ed25519.Signature.fromBytes(sig_bytes);
    sig.verifyStrict(msg.items, pk) catch return error.InvalidSignature;

    return .{
        .gpa = gpa,
        .fields = fields,
        .sampling_mode_owned = mode_owned,
        .code_rev_owned = rev_owned,
        .public_key = pub_bytes,
        .signature = sig_bytes,
    };
}
