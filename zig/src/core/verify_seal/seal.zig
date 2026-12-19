const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Backend = enum { cuda, metal, cpu };
pub const WeightFormat = enum { TFQ, bf16, f16, f32 };
pub const KvMode = enum { fresh, prefix_cache_resume };
pub const SpeculativeMode = enum { disabled, enabled };

// Field order and integer bit encodings define schema 1's canonical JSON payload.
pub const Payload = struct {
    schema: u32 = 1,
    model_sha256: [32]u8,
    weight_format: WeightFormat = .TFQ,
    prompt_tokens: []const u32,
    generated_tokens: []const u32,
    top_logprob_bits: []const u32,
    backend_id: Backend,
    kv_mode: KvMode = .fresh,
    speculative_mode: SpeculativeMode = .disabled,
};

// Payload slices are borrowed and must remain alive; verify detects subsequent mutation.
pub const Seal = struct {
    payload: Payload,
    digest: [32]u8,
};

const CanonicalPayload = struct {
    schema: u32,
    model_sha256: [64]u8,
    weight_format: WeightFormat,
    prompt_tokens: []const u32,
    generated_tokens: []const u32,
    top_logprob_bits: []const u32,
    backend_id: Backend,
    kv_mode: KvMode,
    speculative_mode: SpeculativeMode,
};

const Wire = struct { payload: CanonicalPayload, sha256: []const u8 };

fn canonicalPayload(payload: Payload) CanonicalPayload {
    return .{
        .schema = payload.schema,
        .model_sha256 = std.fmt.bytesToHex(payload.model_sha256, .lower),
        .weight_format = payload.weight_format,
        .prompt_tokens = payload.prompt_tokens,
        .generated_tokens = payload.generated_tokens,
        .top_logprob_bits = payload.top_logprob_bits,
        .backend_id = payload.backend_id,
        .kv_mode = payload.kv_mode,
        .speculative_mode = payload.speculative_mode,
    };
}

fn decodePayload(wire: CanonicalPayload) !Payload {
    var model_sha256: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&model_sha256, &wire.model_sha256) catch return error.InvalidModelSha;
    return .{
        .schema = wire.schema,
        .model_sha256 = model_sha256,
        .weight_format = wire.weight_format,
        .prompt_tokens = wire.prompt_tokens,
        .generated_tokens = wire.generated_tokens,
        .top_logprob_bits = wire.top_logprob_bits,
        .backend_id = wire.backend_id,
        .kv_mode = wire.kv_mode,
        .speculative_mode = wire.speculative_mode,
    };
}

pub const ParsedSeal = struct {
    storage: std.json.Parsed(Wire),
    seal: Seal,

    pub fn deinit(self: ParsedSeal) void {
        self.storage.deinit();
    }
};

pub fn validate(payload: Payload) !void {
    if (payload.schema != 1) return error.UnsupportedSchema;
    if (payload.generated_tokens.len != payload.top_logprob_bits.len) return error.InvalidStepCount;
    for (payload.top_logprob_bits) |bits| {
        if (bits & 0x7f800000 == 0x7f800000) return error.NonFiniteLogprob;
    }
}

fn digestPayload(allocator: Allocator, payload: Payload) ![32]u8 {
    try validate(payload);
    const json = try std.json.Stringify.valueAlloc(allocator, canonicalPayload(payload), .{});
    defer allocator.free(json);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(json, &digest, .{});
    return digest;
}

pub fn build(allocator: Allocator, payload: Payload) !Seal {
    return .{ .payload = payload, .digest = try digestPayload(allocator, payload) };
}

pub fn verify(allocator: Allocator, receipt: Seal) !void {
    const expected = try digestPayload(allocator, receipt.payload);
    if (!std.mem.eql(u8, &expected, &receipt.digest)) return error.DigestMismatch;
}

pub fn toJson(allocator: Allocator, receipt: Seal) ![]u8 {
    try verify(allocator, receipt);
    const hex = std.fmt.bytesToHex(receipt.digest, .lower);
    return std.json.Stringify.valueAlloc(allocator, Wire{ .payload = canonicalPayload(receipt.payload), .sha256 = &hex }, .{});
}

// Parsing owns its slices, verifies the digest, and refuses alternative encodings of the same data.
pub fn fromJson(allocator: Allocator, json: []const u8) !ParsedSeal {
    const parsed = try std.json.parseFromSlice(Wire, allocator, json, .{ .allocate = .alloc_always });
    errdefer parsed.deinit();
    if (parsed.value.sha256.len != 64) return error.InvalidDigest;
    var digest: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&digest, parsed.value.sha256) catch return error.InvalidDigest;
    const receipt: Seal = .{ .payload = try decodePayload(parsed.value.payload), .digest = digest };
    const canonical = try toJson(allocator, receipt);
    defer allocator.free(canonical);
    if (!std.mem.eql(u8, canonical, json)) return error.NonCanonicalJson;
    return .{ .storage = parsed, .seal = receipt };
}

pub const Field = enum { model_sha256, weight_format, prompt_token, prompt_length, generated_token, generated_length, top_logprob_bits };

pub const Mismatch = struct {
    field: Field,
    step: ?usize = null,
    expected: u64,
    actual: u64,
    token_delta: ?i64 = null,
    bit_diff: u32 = 0,
};

pub const Comparison = union(enum) { equal, mismatch: Mismatch };

// Backend, KV and speculative provenance stay sealed but may differ for output parity.
pub fn compareSeals(allocator: Allocator, expected: Seal, actual: Seal) !Comparison {
    try verify(allocator, expected);
    try verify(allocator, actual);
    const a = expected.payload;
    const b = actual.payload;
    for (a.model_sha256, b.model_sha256, 0..) |left, right, index| {
        if (left != right) return mismatch(.model_sha256, index, left, right);
    }
    if (a.weight_format != b.weight_format)
        return mismatch(.weight_format, null, @backingInt(a.weight_format), @backingInt(b.weight_format));
    for (0..@min(a.prompt_tokens.len, b.prompt_tokens.len)) |index| {
        if (a.prompt_tokens[index] != b.prompt_tokens[index])
            return tokenMismatch(.prompt_token, index, a.prompt_tokens[index], b.prompt_tokens[index]);
    }
    if (a.prompt_tokens.len != b.prompt_tokens.len)
        return mismatch(.prompt_length, @min(a.prompt_tokens.len, b.prompt_tokens.len), a.prompt_tokens.len, b.prompt_tokens.len);
    for (0..@min(a.generated_tokens.len, b.generated_tokens.len)) |index| {
        if (a.generated_tokens[index] != b.generated_tokens[index])
            return tokenMismatch(.generated_token, index, a.generated_tokens[index], b.generated_tokens[index]);
        const left = a.top_logprob_bits[index];
        const right = b.top_logprob_bits[index];
        if (left != right) return .{ .mismatch = .{
            .field = .top_logprob_bits,
            .step = index,
            .expected = left,
            .actual = right,
            .bit_diff = left ^ right,
        } };
    }
    if (a.generated_tokens.len != b.generated_tokens.len)
        return mismatch(.generated_length, @min(a.generated_tokens.len, b.generated_tokens.len), a.generated_tokens.len, b.generated_tokens.len);
    return .equal;
}

fn mismatch(field: Field, step: ?usize, expected: u64, actual: u64) Comparison {
    return .{ .mismatch = .{ .field = field, .step = step, .expected = expected, .actual = actual } };
}

fn tokenMismatch(field: Field, step: usize, expected: u32, actual: u32) Comparison {
    var result = mismatch(field, step, expected, actual);
    result.mismatch.token_delta = @as(i64, actual) - @as(i64, expected);
    result.mismatch.bit_diff = expected ^ actual;
    return result;
}
