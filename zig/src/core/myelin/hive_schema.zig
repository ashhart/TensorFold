//! Myelin Hive v1 strict zero-logs schema, ScheduleDNA allowlist, canonical JSON, and Ed25519 verification.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const schema_version = "tensorfold.myelin.hive.v1";
pub const max_submit_bytes: usize = 8192;
pub const max_manifest_bytes: usize = 512 * 1024;
pub const max_manifest_winners: usize = 512;
pub const max_manifest_candidates: usize = 64;
pub const min_protocol_gain_pct: f64 = 1.5;
pub const min_client_push_gain_pct: f64 = 2.0;
pub const min_timing_us: f64 = 0.01;

/// Pinned production Ed25519 public key for `https://tensorfold.dev/api/myelin/v1`.
pub const default_pinned_pub_key_hex = "e6392310476288f450e2072ae7ba9b725a62ca54e93831211264db2b204fa11e";
pub const default_pinned_pub_key: [32]u8 = .{
    0xe6, 0x39, 0x23, 0x10, 0x47, 0x62, 0x88, 0xf4,
    0x50, 0xe2, 0x07, 0x2a, 0xe7, 0xba, 0x9b, 0x72,
    0x5a, 0x62, 0xca, 0x54, 0xe9, 0x38, 0x31, 0x21,
    0x12, 0x64, 0xdb, 0x2b, 0x20, 0x4f, 0xa1, 0x1e,
};

pub const zero_logs_statement =
    "Off by default (both fetch and push). Strict zero-logs: no IP addresses, no request logs, " ++
    "no prompts, no model names, no weights, no user IDs \xe2\x80\x94 only chip type, quantization, " ++
    "and anonymous 0-ULP kernel schedules.";

pub const Epilogue = enum {
    none,
    silu,
    gelu_tanh,
    gelu_exact,
    relu2,
    add_norm,
    argmax,

    pub fn parse(raw: []const u8) ?Epilogue {
        return std.meta.stringToEnum(Epilogue, raw);
    }
};

pub const ScheduleDna = struct {
    template_id: u16,
    tile_m: ?u16 = null,
    tile_n: ?u16 = null,
    tile_k: ?u16 = null,
    simdgroups: ?u16 = null,
    warps: ?u16 = null,
    threads_x: ?u16 = null,
    threads_y: ?u16 = null,
    unroll: ?u16 = null,
    split_k: ?u16 = null,
    vec_width: ?u16 = null,
    pipeline_stages: ?u16 = null,
    swizzle: ?u16 = null,
    use_nax: ?bool = null,
    use_mma: ?bool = null,
    use_shared_b: ?bool = null,
    fused_residual: ?bool = null,
    graph_replay: ?bool = null,
    epilogue: ?Epilogue = null,
};

pub const Submission = struct {
    chip_sku: []const u8,
    quantization: []const u8,
    codegen_rev: []const u8,
    op_kind: []const u8,
    shape_key: []const u8,
    schedule_dna: ScheduleDna,
    baseline_us: f64,
    candidate_us: f64,
    exact_0ulp: bool,
    witness_digest: []const u8,
};

pub const ManifestEntry = struct {
    id: [64]u8,
    quantization: []u8,
    codegen_rev: []u8,
    op_kind: []u8,
    shape_key: []u8,
    schedule_dna: ScheduleDna,
    witness_digest: [64]u8,
    baseline_us: f64,
    candidate_us: f64,
    gain_pct: f64,
    confirmations: u64,
    revision: u64 = 0,

    pub fn deinit(self: *ManifestEntry, a: Allocator) void {
        a.free(self.quantization);
        a.free(self.codegen_rev);
        a.free(self.op_kind);
        a.free(self.shape_key);
    }
};

pub const VerifiedManifest = struct {
    chip_sku: []u8,
    revision: u64,
    winners: []ManifestEntry,
    candidates: []ManifestEntry,

    pub fn deinit(self: *VerifiedManifest, a: Allocator) void {
        a.free(self.chip_sku);
        for (self.winners) |*e| e.deinit(a);
        a.free(self.winners);
        for (self.candidates) |*e| e.deinit(a);
        a.free(self.candidates);
    }
};

pub const SchemaError = error{
    PayloadTooLarge,
    InvalidJson,
    UnexpectedField,
    UnsupportedSchema,
    InvalidChipSku,
    InvalidQuantization,
    InvalidCodegenRev,
    InvalidOpKind,
    InvalidShapeKey,
    InvalidScheduleDna,
    NotBitExact,
    InvalidWitnessDigest,
    InvalidTimings,
    InsufficientGain,
    NonFiniteNumber,
    UnconfiguredPinnedKey,
    UnsignedManifest,
    InvalidSignatureEncoding,
    PublicKeyMismatch,
    InvalidPublicKey,
    SignatureVerificationFailed,
    ChipSkuMismatch,
    ManifestRollback,
    InvalidManifestEntry,
    ScheduleIdMismatch,
    TooManyEntries,
};

const quant_exact = [_][]const u8{
    "bf16",  "f16",   "fp16", "fp32",  "fp8",  "fp8_e4m3", "fp8_e5m2",
    "mxfp4", "nvfp4", "exl3", "exlr8", "fitq", "tfq",      "int8",
    "int4",
};

const op_kind_allowlist = [_][]const u8{
    "day0_gemm",
    "day0_qmm",
    "day0_qmv",
    "day0_add_norm",
    "day0_rms_norm",
    "day0_rope",
    "day0_attn",
    "day0_moe_decode",
    "day0_deltanet",
    "day0_mla",
    "day0_ssm",
    "day0_lm_head",
};

/// Matches `CHIP_SKU_RE = /^[a-z0-9][a-z0-9_-]{2,63}$/`.
pub fn isValidChipSku(v: []const u8) bool {
    if (v.len < 3 or v.len > 64) return false;
    if (!isLowerAlnum(v[0])) return false;
    for (v[1..]) |ch| if (!(isLowerAlnum(ch) or ch == '_' or ch == '-')) return false;
    return true;
}

/// Matches `CODEGEN_REV_RE = /^[a-z0-9][a-z0-9._-]{1,31}$/`.
pub fn isValidCodegenRev(v: []const u8) bool {
    if (v.len < 2 or v.len > 32) return false;
    if (!isLowerAlnum(v[0])) return false;
    for (v[1..]) |ch| if (!(isLowerAlnum(ch) or ch == '.' or ch == '_' or ch == '-')) return false;
    return true;
}

/// Matches `SHAPE_KEY_RE = /^[a-z0-9_=,:x.-]{3,96}$/`.
pub fn isValidShapeKey(v: []const u8) bool {
    if (v.len < 3 or v.len > 96) return false;
    for (v) |ch| {
        if (!(isLowerAlnum(ch) or ch == '_' or ch == '=' or ch == ',' or ch == ':' or ch == '.' or ch == '-')) {
            return false;
        }
    }
    return true;
}

/// Matches `SHA256_HEX_RE = /^[0-9a-f]{64}$/`.
pub fn isValidSha256Hex(v: []const u8) bool {
    if (v.len != 64) return false;
    for (v) |ch| if (!isLowerHex(ch)) return false;
    return true;
}

/// Matches `OP_KIND_ALLOWLIST` in `Website/myelin-worker/src/protocol.js`.
pub fn isValidOpKind(v: []const u8) bool {
    for (op_kind_allowlist) |allowed| if (std.mem.eql(u8, v, allowed)) return true;
    return false;
}

/// Matches `QUANT_EXACT` and `QUANT_PATTERN_RE` in `Website/myelin-worker/src/protocol.js`.
pub fn isValidQuantization(v: []const u8) bool {
    for (quant_exact) |allowed| if (std.mem.eql(u8, v, allowed)) return true;
    if (std.mem.startsWith(u8, v, "mlx_q")) {
        // mlx_q[23468]_g(32|64|128)
        if (v.len < 10) return false;
        const bits = v[5];
        if (bits != '2' and bits != '3' and bits != '4' and bits != '6' and bits != '8') return false;
        if (!std.mem.startsWith(u8, v[6..], "_g")) return false;
        const g = v[8..];
        return std.mem.eql(u8, g, "32") or std.mem.eql(u8, g, "64") or std.mem.eql(u8, g, "128");
    }
    if (std.mem.startsWith(u8, v, "exl3_") and std.mem.endsWith(u8, v, "bpw")) {
        // exl3_[1-8](_[0-9]{1,2})?bpw
        const mid = v["exl3_".len .. v.len - "bpw".len];
        if (mid.len == 1) return mid[0] >= '1' and mid[0] <= '8';
        if (mid.len == 3 or mid.len == 4) {
            if (mid[0] < '1' or mid[0] > '8' or mid[1] != '_') return false;
            for (mid[2..]) |ch| if (!std.ascii.isDigit(ch)) return false;
            return true;
        }
        return false;
    }
    if (std.mem.startsWith(u8, v, "fitq_")) {
        const rest = v["fitq_".len..];
        if (rest.len < 1 or rest.len > 12) return false;
        for (rest) |ch| if (!(isLowerAlnum(ch) or ch == '_')) return false;
        return true;
    }
    if (std.mem.startsWith(u8, v, "tfq")) {
        const rest = v["tfq".len..];
        if (rest.len == 0 or !std.ascii.isDigit(rest[0])) return false;
        const dlen: usize = if (rest.len >= 2 and std.ascii.isDigit(rest[1])) 2 else 1;
        const tail = rest[dlen..];
        if (tail.len > 12) return false;
        for (tail) |ch| if (!(isLowerAlnum(ch) or ch == '_')) return false;
        return true;
    }
    return false;
}

/// Validates a `ScheduleDna` struct against the strict numeric bounds in `protocol.js`.
pub fn validateScheduleDna(dna: ScheduleDna) SchemaError!void {
    if (dna.template_id > 4096) return error.InvalidScheduleDna;
    try checkOptBound(dna.tile_m, 1, 512);
    try checkOptBound(dna.tile_n, 1, 512);
    try checkOptBound(dna.tile_k, 1, 512);
    try checkOptBound(dna.simdgroups, 1, 64);
    try checkOptBound(dna.warps, 1, 64);
    try checkOptBound(dna.threads_x, 1, 1024);
    try checkOptBound(dna.threads_y, 1, 1024);
    try checkOptBound(dna.unroll, 1, 64);
    try checkOptBound(dna.split_k, 1, 64);
    try checkOptBound(dna.vec_width, 1, 16);
    try checkOptBound(dna.pipeline_stages, 1, 8);
    try checkOptBound(dna.swizzle, 0, 16);
}

fn checkOptBound(v: ?u16, lo: u16, hi: u16) SchemaError!void {
    if (v) |n| if (n < lo or n > hi) return error.InvalidScheduleDna;
}

/// Strictly parses `schedule_dna` JSON object, rejecting any raw GPU code or unknown fields.
pub fn parseScheduleDnaValue(val: std.json.Value) SchemaError!ScheduleDna {
    if (val != .object) return error.InvalidScheduleDna;
    const obj = val.object;
    if (obj.count() == 0 or obj.count() > 20) return error.InvalidScheduleDna;

    var template_id: ?u16 = null;
    var dna: ScheduleDna = .{ .template_id = 0 };
    var it = obj.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        const v = entry.value_ptr.*;
        if (std.mem.eql(u8, k, "template_id")) {
            template_id = try parseIntBound(v, 0, 4096);
        } else if (std.mem.eql(u8, k, "tile_m")) {
            dna.tile_m = try parseIntBound(v, 1, 512);
        } else if (std.mem.eql(u8, k, "tile_n")) {
            dna.tile_n = try parseIntBound(v, 1, 512);
        } else if (std.mem.eql(u8, k, "tile_k")) {
            dna.tile_k = try parseIntBound(v, 1, 512);
        } else if (std.mem.eql(u8, k, "simdgroups")) {
            dna.simdgroups = try parseIntBound(v, 1, 64);
        } else if (std.mem.eql(u8, k, "warps")) {
            dna.warps = try parseIntBound(v, 1, 64);
        } else if (std.mem.eql(u8, k, "threads_x")) {
            dna.threads_x = try parseIntBound(v, 1, 1024);
        } else if (std.mem.eql(u8, k, "threads_y")) {
            dna.threads_y = try parseIntBound(v, 1, 1024);
        } else if (std.mem.eql(u8, k, "unroll")) {
            dna.unroll = try parseIntBound(v, 1, 64);
        } else if (std.mem.eql(u8, k, "split_k")) {
            dna.split_k = try parseIntBound(v, 1, 64);
        } else if (std.mem.eql(u8, k, "vec_width")) {
            dna.vec_width = try parseIntBound(v, 1, 16);
        } else if (std.mem.eql(u8, k, "pipeline_stages")) {
            dna.pipeline_stages = try parseIntBound(v, 1, 8);
        } else if (std.mem.eql(u8, k, "swizzle")) {
            dna.swizzle = try parseIntBound(v, 0, 16);
        } else if (std.mem.eql(u8, k, "use_nax")) {
            dna.use_nax = try parseBoolVal(v);
        } else if (std.mem.eql(u8, k, "use_mma")) {
            dna.use_mma = try parseBoolVal(v);
        } else if (std.mem.eql(u8, k, "use_shared_b")) {
            dna.use_shared_b = try parseBoolVal(v);
        } else if (std.mem.eql(u8, k, "fused_residual")) {
            dna.fused_residual = try parseBoolVal(v);
        } else if (std.mem.eql(u8, k, "graph_replay")) {
            dna.graph_replay = try parseBoolVal(v);
        } else if (std.mem.eql(u8, k, "epilogue")) {
            if (v != .string) return error.InvalidScheduleDna;
            dna.epilogue = Epilogue.parse(v.string) orelse return error.InvalidScheduleDna;
        } else {
            return error.UnexpectedField;
        }
    }
    dna.template_id = template_id orelse return error.InvalidScheduleDna;
    try validateScheduleDna(dna);
    return dna;
}

fn parseIntBound(v: std.json.Value, lo: u16, hi: u16) SchemaError!u16 {
    if (v != .integer) return error.InvalidScheduleDna;
    if (v.integer < lo or v.integer > hi) return error.InvalidScheduleDna;
    return @intCast(v.integer);
}

fn parseBoolVal(v: std.json.Value) SchemaError!bool {
    if (v != .bool) return error.InvalidScheduleDna;
    return v.bool;
}

/// Computes `Math.round(v * 100) / 100` matching `protocol.js:round2`.
pub fn round2(v: f64) f64 {
    return @floor(v * 100.0 + 0.5) / 100.0;
}

/// Validates a `Submission` against strict zero-logs allowlist rules and returns `gain_pct`.
pub fn validateSubmission(sub: Submission, min_gain_pct: f64) SchemaError!f64 {
    if (!isValidChipSku(sub.chip_sku)) return error.InvalidChipSku;
    if (!isValidQuantization(sub.quantization)) return error.InvalidQuantization;
    if (!isValidCodegenRev(sub.codegen_rev)) return error.InvalidCodegenRev;
    if (!isValidOpKind(sub.op_kind)) return error.InvalidOpKind;
    if (!isValidShapeKey(sub.shape_key)) return error.InvalidShapeKey;
    if (!sub.exact_0ulp) return error.NotBitExact;
    if (!isValidSha256Hex(sub.witness_digest)) return error.InvalidWitnessDigest;
    if (!std.math.isFinite(sub.baseline_us) or !std.math.isFinite(sub.candidate_us)) return error.InvalidTimings;
    if (sub.baseline_us < min_timing_us or sub.candidate_us < min_timing_us or sub.baseline_us > 1e8 or sub.candidate_us >= sub.baseline_us) {
        return error.InvalidTimings;
    }
    const base_r = round2(sub.baseline_us);
    const cand_r = round2(sub.candidate_us);
    if (base_r < min_timing_us or cand_r < min_timing_us or cand_r >= base_r) return error.InvalidTimings;
    try validateScheduleDna(sub.schedule_dna);
    const gain_pct = round2(((base_r - cand_r) / base_r) * 100.0);
    if (!std.math.isFinite(gain_pct) or gain_pct < min_gain_pct) return error.InsufficientGain;
    return gain_pct;
}

/// Writes `ScheduleDna` in canonical sorted-key JSON matching `protocol.js:canonicalJson`.
pub fn writeCanonicalScheduleDna(w: *std.Io.Writer, dna: ScheduleDna) !void {
    try w.writeByte('{');
    var first = true;
    if (dna.epilogue) |ep| try writeStrField(w, &first, "epilogue", @tagName(ep));
    if (dna.fused_residual) |b| try writeBoolField(w, &first, "fused_residual", b);
    if (dna.graph_replay) |b| try writeBoolField(w, &first, "graph_replay", b);
    if (dna.pipeline_stages) |n| try writeIntField(w, &first, "pipeline_stages", n);
    if (dna.simdgroups) |n| try writeIntField(w, &first, "simdgroups", n);
    if (dna.split_k) |n| try writeIntField(w, &first, "split_k", n);
    if (dna.swizzle) |n| try writeIntField(w, &first, "swizzle", n);
    try writeIntField(w, &first, "template_id", dna.template_id);
    if (dna.threads_x) |n| try writeIntField(w, &first, "threads_x", n);
    if (dna.threads_y) |n| try writeIntField(w, &first, "threads_y", n);
    if (dna.tile_k) |n| try writeIntField(w, &first, "tile_k", n);
    if (dna.tile_m) |n| try writeIntField(w, &first, "tile_m", n);
    if (dna.tile_n) |n| try writeIntField(w, &first, "tile_n", n);
    if (dna.unroll) |n| try writeIntField(w, &first, "unroll", n);
    if (dna.use_mma) |b| try writeBoolField(w, &first, "use_mma", b);
    if (dna.use_nax) |b| try writeBoolField(w, &first, "use_nax", b);
    if (dna.use_shared_b) |b| try writeBoolField(w, &first, "use_shared_b", b);
    if (dna.vec_width) |n| try writeIntField(w, &first, "vec_width", n);
    if (dna.warps) |n| try writeIntField(w, &first, "warps", n);
    try w.writeByte('}');
}

/// Computes the deterministic SHA-256 schedule ID matching `protocol.js:validateSubmission`.
pub fn computeScheduleId(
    a: Allocator,
    chip_sku: []const u8,
    codegen_rev: []const u8,
    op_kind: []const u8,
    quantization: []const u8,
    dna: ScheduleDna,
    shape_key: []const u8,
) ![64]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    const w = &out.writer;
    var first = true;
    try w.writeByte('{');
    try writeStrField(w, &first, "chip_sku", chip_sku);
    try writeStrField(w, &first, "codegen_rev", codegen_rev);
    try writeStrField(w, &first, "op_kind", op_kind);
    try writeStrField(w, &first, "quantization", quantization);
    try w.writeAll(",\"schedule_dna\":");
    try writeCanonicalScheduleDna(w, dna);
    try writeStrField(w, &first, "shape_key", shape_key);
    try w.writeByte('}');

    var digest: [32]u8 = undefined;
    Sha256.hash(out.written(), &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

/// Serializes a validated `Submission` into canonical JSON containing ONLY allowlisted fields.
pub fn serializeSubmissionJsonAlloc(a: Allocator, sub: Submission, min_gain_pct: f64) ![]u8 {
    _ = try validateSubmission(sub, min_gain_pct);
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    var first = true;
    try w.writeByte('{');
    try writeNumField(w, &first, "baseline_us", round2(sub.baseline_us));
    try writeNumField(w, &first, "candidate_us", round2(sub.candidate_us));
    try writeStrField(w, &first, "chip_sku", sub.chip_sku);
    try writeStrField(w, &first, "codegen_rev", sub.codegen_rev);
    try writeBoolField(w, &first, "exact_0ulp", sub.exact_0ulp);
    try writeStrField(w, &first, "op_kind", sub.op_kind);
    try writeStrField(w, &first, "quantization", sub.quantization);
    try w.writeAll(",\"schedule_dna\":");
    try writeCanonicalScheduleDna(w, sub.schedule_dna);
    try writeStrField(w, &first, "schema", schema_version);
    try writeStrField(w, &first, "shape_key", sub.shape_key);
    try writeStrField(w, &first, "witness_digest", sub.witness_digest);
    try w.writeByte('}');
    const bytes = try out.toOwnedSlice();
    if (bytes.len > max_submit_bytes) {
        a.free(bytes);
        return error.PayloadTooLarge;
    }
    return bytes;
}

/// Canonical sorted-key JSON serializer matching `protocol.js:canonicalJson` byte-for-byte.
pub fn canonicalJsonAlloc(a: Allocator, val: std.json.Value) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    try writeCanonicalValue(a, &out.writer, val, 0);
    return out.toOwnedSlice();
}

fn writeCanonicalValue(a: Allocator, w: *std.Io.Writer, val: std.json.Value, depth: usize) !void {
    if (depth > 32) return error.InvalidJson;
    switch (val) {
        .null => try w.writeAll("null"),
        .bool => |b| try w.writeAll(if (b) "true" else "false"),
        .integer => |n| try w.print("{d}", .{n}),
        .float => |f| try writeCanonicalFloat(w, f),
        .number_string => |s| {
            if (std.fmt.parseInt(i64, s, 10)) |n| {
                try w.print("{d}", .{n});
            } else |_| {
                const f = std.fmt.parseFloat(f64, s) catch return error.InvalidJson;
                try writeCanonicalFloat(w, f);
            }
        },
        .string => |s| try writeJsonString(w, s),
        .array => |arr| {
            try w.writeByte('[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try w.writeByte(',');
                try writeCanonicalValue(a, w, item, depth + 1);
            }
            try w.writeByte(']');
        },
        .object => |obj| {
            const keys = try a.alloc([]const u8, obj.count());
            defer a.free(keys);
            var it = obj.iterator();
            var idx: usize = 0;
            while (it.next()) |e| : (idx += 1) keys[idx] = e.key_ptr.*;
            std.mem.sort([]const u8, keys, {}, lessThanStr);
            try w.writeByte('{');
            for (keys, 0..) |k, i| {
                if (i > 0) try w.writeByte(',');
                try writeJsonString(w, k);
                try w.writeByte(':');
                try writeCanonicalValue(a, w, obj.get(k).?, depth + 1);
            }
            try w.writeByte('}');
        },
    }
}

fn lessThanStr(_: void, lhs: []const u8, rhs: []const u8) bool {
    return std.mem.order(u8, lhs, rhs) == .lt;
}

fn isLowerAlnum(ch: u8) bool {
    return (ch >= 'a' and ch <= 'z') or (ch >= '0' and ch <= '9');
}

fn isLowerHex(ch: u8) bool {
    return (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f');
}

fn writeComma(w: *std.Io.Writer, first: *bool) !void {
    if (!first.*) try w.writeByte(',');
    first.* = false;
}

fn writeStrField(w: *std.Io.Writer, first: *bool, key: []const u8, val: []const u8) !void {
    try writeComma(w, first);
    try writeJsonString(w, key);
    try w.writeByte(':');
    try writeJsonString(w, val);
}

fn writeIntField(w: *std.Io.Writer, first: *bool, key: []const u8, val: anytype) !void {
    try writeComma(w, first);
    try writeJsonString(w, key);
    try w.print(":{d}", .{val});
}

fn writeBoolField(w: *std.Io.Writer, first: *bool, key: []const u8, val: bool) !void {
    try writeComma(w, first);
    try writeJsonString(w, key);
    try w.writeAll(if (val) ":true" else ":false");
}

fn writeNumField(w: *std.Io.Writer, first: *bool, key: []const u8, val: f64) !void {
    try writeComma(w, first);
    try writeJsonString(w, key);
    try w.writeByte(':');
    try writeCanonicalFloat(w, val);
}

/// Formats finite floats like JS `JSON.stringify` (shortest decimal, `-0` normalized to `0`).
pub fn writeCanonicalFloat(w: *std.Io.Writer, f: f64) !void {
    if (!std.math.isFinite(f)) return error.NonFiniteNumber;
    const norm = if (f == 0.0) 0.0 else f;
    try w.print("{d}", .{norm});
}

/// Escapes strings identically to ECMAScript `JSON.stringify` (raw UTF-8 for >= 0x20).
pub fn writeJsonString(w: *std.Io.Writer, text: []const u8) !void {
    try w.writeByte('"');
    for (text) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        0x08 => try w.writeAll("\\b"),
        0x0c => try w.writeAll("\\f"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (ch < 0x20) try w.print("\\u00{x:0>2}", .{ch}) else try w.writeByte(ch),
    };
    try w.writeByte('"');
}
