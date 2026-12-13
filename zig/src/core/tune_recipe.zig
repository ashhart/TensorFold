//! A sealed per-device recipe: exact overrides, the fingerprint they were measured on and the exactness receipt.

const std = @import("std");
const sys = @import("sys");
const atomic_file = sys.atomic_file;
const fingerprint = @import("tune_fingerprint.zig");
const registry = @import("tune_registry.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Fingerprint = fingerprint.Fingerprint;
pub const Override = @import("tune_profile.zig").Override;

pub const schema_version: u32 = 1;
/// No recipe below this committed-throughput gain is written or loaded: noise never replaces the defaults.
pub const min_gain_floor_pct: f64 = 3.0;
pub const max_file_bytes: usize = 64 * 1024;
pub const max_overrides: usize = 64;

/// What the gate compared besides token ids: every logit, or each position's top-20 log-probability row (f32 bits).
pub const Evidence = enum { full_logits, logprobs };

/// The proof a recipe carries: the same tokens and logit evidence as the defaults on the corpus, and the speed it won.
pub const Receipt = struct {
    corpus_sha256: []const u8,
    prompts: u32,
    tokens_sha256: []const u8,
    logits_sha256: []const u8,
    logit_evidence: Evidence,
    baseline_tok_s: f64,
    candidate_tok_s: f64,
    baseline_ttft_ms: f64,
    candidate_ttft_ms: f64,
    gain_pct: f64,
    min_gain_pct: f64,
};

pub const Body = struct {
    schema_version: u32 = schema_version,
    fingerprint_id: []const u8,
    fingerprint: Fingerprint,
    overrides: []const Override,
    receipt: Receipt,
    created_utc: []const u8,
};

/// The file: the body and the SHA-256 of its canonical (compact JSON) bytes.
pub const File = struct { recipe: Body, sha256: []const u8 };

pub const Rejection = error{
    Malformed,
    UnsupportedSchema,
    Tampered,
    FingerprintInconsistent,
    DeviceMismatch,
    EngineMismatch,
    ModelMismatch,
    ReceiptInvalid,
    BelowGainFloor,
    NoOverrides,
    DuplicateOverride,
    UnknownKnob,
    NotExact,
    InvalidCandidateValue,
    InvalidEnvironmentValue,
    GuardRefused,
};

/// SHA-256 over the body's compact JSON, as `encode` writes and `decode` re-derives it.
pub fn seal(a: Allocator, body: Body) ![64]u8 {
    const canonical = try std.json.Stringify.valueAlloc(a, body, .{});
    defer a.free(canonical);
    var d: [32]u8 = undefined;
    Sha256.hash(canonical, &d, .{});
    return std.fmt.bytesToHex(d, .lower);
}

pub fn encode(a: Allocator, body: Body) ![]u8 {
    const digest = try seal(a, body);
    return std.json.Stringify.valueAlloc(a, File{ .recipe = body, .sha256 = &digest }, .{ .whitespace = .indent_2 });
}

pub const Decoded = struct {
    parsed: std.json.Parsed(File),

    pub fn body(d: *const Decoded) Body {
        return d.parsed.value.recipe;
    }

    pub fn deinit(d: *Decoded) void {
        d.parsed.deinit();
        d.* = undefined;
    }
};

/// Strict parse (no unknown or repeated field), then the seal: any edited byte of a value is `Tampered`.
pub fn decode(a: Allocator, bytes: []const u8) (Rejection || error{OutOfMemory})!Decoded {
    if (bytes.len > max_file_bytes) return error.Malformed;
    var parsed = std.json.parseFromSlice(File, a, bytes, .{ .allocate = .alloc_always }) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.Malformed,
    };
    errdefer parsed.deinit();
    if (parsed.value.recipe.schema_version != schema_version) return error.UnsupportedSchema;
    const expect = try seal(a, parsed.value.recipe);
    if (!std.mem.eql(u8, &expect, parsed.value.sha256)) return error.Tampered;
    return .{ .parsed = parsed };
}

pub fn isHex64(text: []const u8) bool {
    if (text.len != 64) return false;
    for (text) |ch| if (!(std.ascii.isDigit(ch) or (ch >= 'a' and ch <= 'f'))) return false;
    return true;
}

fn finiteAtLeast(x: f64, floor: f64) bool {
    return std.math.isFinite(x) and x >= floor;
}

/// The receipt's own consistency: hashes, prompt count, finite rates and a gain at or above the floor.
pub fn checkReceipt(r: Receipt) Rejection!void {
    if (!isHex64(r.corpus_sha256) or !isHex64(r.tokens_sha256) or !isHex64(r.logits_sha256)) return error.ReceiptInvalid;
    if (r.prompts == 0) return error.ReceiptInvalid;
    if (!finiteAtLeast(r.baseline_ttft_ms, 0) or !finiteAtLeast(r.candidate_ttft_ms, 0)) return error.ReceiptInvalid;
    if (!std.math.isFinite(r.baseline_tok_s) or r.baseline_tok_s <= 0) return error.ReceiptInvalid;
    if (!std.math.isFinite(r.candidate_tok_s) or r.candidate_tok_s <= 0) return error.ReceiptInvalid;
    if (!std.math.isFinite(r.gain_pct) or !std.math.isFinite(r.min_gain_pct)) return error.ReceiptInvalid;
    if (r.min_gain_pct < min_gain_floor_pct) return error.BelowGainFloor;
    if (r.gain_pct < r.min_gain_pct) return error.BelowGainFloor;
    if (r.candidate_tok_s < r.baseline_tok_s * (1.0 + r.min_gain_pct / 100.0)) return error.BelowGainFloor;
}

/// Everything a loader requires before applying `body`; `live` and `target` null check the file's shape alone.
pub fn verify(body: Body, live: ?Fingerprint, target: ?registry.Target) Rejection!void {
    if (body.schema_version != schema_version) return error.UnsupportedSchema;
    fingerprint.validate(body.fingerprint) catch return error.Malformed;
    if (body.created_utc.len == 0) return error.Malformed;
    const own = fingerprint.id(body.fingerprint);
    if (!std.mem.eql(u8, &own, body.fingerprint_id)) return error.FingerprintInconsistent;
    if (live) |fp| if (fingerprint.mismatch(body.fingerprint, fp)) |part| return switch (part) {
        .device => error.DeviceMismatch,
        .engine => error.EngineMismatch,
        .model => error.ModelMismatch,
    };
    try checkReceipt(body.receipt);
    if (body.overrides.len == 0) return error.NoOverrides;
    if (body.overrides.len > max_overrides) return error.Malformed;
    for (body.overrides, 0..) |ov, i| {
        for (body.overrides[0..i]) |prev| if (std.mem.eql(u8, prev.name, ov.name)) return error.DuplicateOverride;
        if (target) |t| try registry.checkOverride(ov.name, ov.value, t) else try registry.checkOverrideShape(ov.name, ov.value);
    }
}

/// `dir/<fingerprint id>.json`.
pub fn pathFor(a: Allocator, dir: []const u8, fp: Fingerprint) ![]u8 {
    const hex = fingerprint.id(fp);
    const name = try std.fmt.allocPrint(a, "{s}.json", .{&hex});
    defer a.free(name);
    return std.fs.path.join(a, &.{ dir, name });
}

/// Writes `body` atomically at its fingerprint's path under `dir` after checking its shape; returns the path.
pub fn save(a: Allocator, io: std.Io, dir: []const u8, body: Body) ![]u8 {
    try verify(body, null, null);
    const encoded = try encode(a, body);
    defer a.free(encoded);
    const path = try pathFor(a, dir, body.fingerprint);
    errdefer a.free(path);
    try std.Io.Dir.cwd().createDirPath(io, dir);
    try atomic_file.replace(a, path, &.{ encoded, "\n" });
    return path;
}

pub const LoadError = Rejection || error{ OutOfMemory, NotFound, Unreadable };

/// The recipe at `path`, decoded and sealed; NotFound when there is none, Unreadable when it cannot be read.
pub fn load(a: Allocator, io: std.Io, path: []const u8) LoadError!Decoded {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_file_bytes + 1)) catch |e| switch (e) {
        error.FileNotFound => return error.NotFound,
        error.OutOfMemory => return error.OutOfMemory,
        error.StreamTooLong => return error.Malformed,
        else => return error.Unreadable,
    };
    defer a.free(bytes);
    return decode(a, bytes);
}
