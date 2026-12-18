const std = @import("std");
const seal = @import("seal.zig");
const Allocator = std.mem.Allocator;
const Digest = [32]u8;

pub const windows = [_]u32{ 262_144, 524_288, 1_048_576 };
pub const fills = [_]u8{ 50, 100 };
pub const max_window_tokens = windows[windows.len - 1];
pub const Assertion = enum { drafted_vs_serial, cached_vs_cold, chunked_vs_whole, schema_draft_cache_vs_serial };
pub const Requirement = struct { assertion: Assertion, chunk_tokens: u32 = 0 };
pub const requirements = [_]Requirement{
    .{ .assertion = .drafted_vs_serial },
    .{ .assertion = .cached_vs_cold },
    .{ .assertion = .chunked_vs_whole, .chunk_tokens = 256 },
    .{ .assertion = .chunked_vs_whole, .chunk_tokens = 512 },
    .{ .assertion = .chunked_vs_whole, .chunk_tokens = 2048 },
    .{ .assertion = .schema_draft_cache_vs_serial },
};
pub const checkpoint_count = windows.len * fills.len;
pub const cell_count = checkpoint_count * requirements.len;

// Shared identity and prompt fields reconstruct each original schema 1 Seal without duplicating prompts.
pub const Evidence = struct {
    seal_sha256: Digest,
    generated_tokens: []const u32,
    top_logprob_bits: []const u32,
    kv_mode: seal.KvMode,
    speculative_mode: seal.SpeculativeMode,

    pub fn fromSeal(receipt: seal.Seal) Evidence {
        return .{
            .seal_sha256 = receipt.digest,
            .generated_tokens = receipt.payload.generated_tokens,
            .top_logprob_bits = receipt.payload.top_logprob_bits,
            .kv_mode = receipt.payload.kv_mode,
            .speculative_mode = receipt.payload.speculative_mode,
        };
    }
};

pub const Cell = struct {
    assertion: Assertion,
    chunk_tokens: u32,
    candidate: Evidence,
};

// Fill is prompt plus generated tokens; schema_serial is the constrained serial, fresh-cache oracle.
pub const Checkpoint = struct {
    context_window_tokens: u32,
    fill_percent: u8,
    prompt_tokens: []const u32,
    serial: Evidence,
    schema_serial: Evidence,
    json_schema_sha256: Digest,
    cells: []const Cell,
};

// Field order, enum names and numeric digest byte arrays define schema 2's canonical payload.
pub const Payload = struct {
    schema: u32 = 2,
    scope_digest: Digest,
    model_sha256: Digest,
    weight_format: seal.WeightFormat,
    backend_id: seal.Backend,
    checkpoints: []const Checkpoint,

    pub fn jsonStringify(self: Payload, stringify: *std.json.Stringify) !void {
        const previous = stringify.options.emit_strings_as_arrays;
        stringify.options.emit_strings_as_arrays = true;
        defer stringify.options.emit_strings_as_arrays = previous;
        try stringify.beginObject();
        inline for (@typeInfo(Payload).@"struct".field_names) |name| {
            try stringify.objectField(name);
            try stringify.write(@field(self, name));
        }
        try stringify.endObject();
    }
};

// Slices are borrowed; verification checks their current contents before permitting receipt carry.
pub const Receipt = struct { payload: Payload, digest: Digest };
const Wire = struct { payload: Payload, sha256: []const u8 };

pub const ParsedReceipt = struct {
    storage: std.json.Parsed(Wire),
    receipt: Receipt,

    pub fn deinit(self: ParsedReceipt) void {
        self.storage.deinit();
    }
};

fn validateShape(payload: Payload) !void {
    if (payload.schema != 2) return error.UnsupportedSchema;
    if (payload.checkpoints.len != checkpoint_count) return error.MissingCheckpoint;
    for (payload.checkpoints, 0..) |checkpoint, index| {
        if (checkpoint.context_window_tokens != windows[index / fills.len] or
            checkpoint.fill_percent != fills[index % fills.len]) return error.InvalidCheckpoint;
        if (checkpoint.cells.len != requirements.len) return error.MissingCell;
        if (checkpoint.prompt_tokens.len == 0 or checkpoint.prompt_tokens.len >= checkpoint.context_window_tokens)
            return error.InvalidPromptLength;
        for (checkpoint.cells, requirements) |cell, required| {
            if (cell.assertion != required.assertion or cell.chunk_tokens != required.chunk_tokens)
                return error.InvalidCell;
        }
        try validateBounds(checkpoint, checkpoint.serial);
        try validateBounds(checkpoint, checkpoint.schema_serial);
        for (checkpoint.cells) |cell| try validateBounds(checkpoint, cell.candidate);
    }
}

fn validateBounds(checkpoint: Checkpoint, evidence: Evidence) !void {
    if (evidence.generated_tokens.len == 0) return error.EmptyDecode;
    if (evidence.generated_tokens.len != evidence.top_logprob_bits.len) return error.InvalidStepCount;
    const occupied = std.math.add(usize, checkpoint.prompt_tokens.len, evidence.generated_tokens.len) catch
        return error.WindowOverflow;
    if (occupied > checkpoint.context_window_tokens) return error.WindowOverflow;
    const expected = @as(u64, checkpoint.context_window_tokens) * checkpoint.fill_percent / 100;
    if (occupied != expected) return error.InvalidFill;
}

pub fn referencedSeal(payload: Payload, checkpoint: Checkpoint, evidence: Evidence) seal.Seal {
    return .{ .digest = evidence.seal_sha256, .payload = .{
        .model_sha256 = payload.model_sha256,
        .weight_format = payload.weight_format,
        .prompt_tokens = checkpoint.prompt_tokens,
        .generated_tokens = evidence.generated_tokens,
        .top_logprob_bits = evidence.top_logprob_bits,
        .backend_id = payload.backend_id,
        .kv_mode = evidence.kv_mode,
        .speculative_mode = evidence.speculative_mode,
    } };
}

fn validateMode(evidence: Evidence, drafted: bool, cached: bool) !void {
    const speculative: seal.SpeculativeMode = if (drafted) .enabled else .disabled;
    const kv: seal.KvMode = if (cached) .prefix_cache_resume else .fresh;
    if (evidence.speculative_mode != speculative or evidence.kv_mode != kv) return error.InvalidMode;
}

fn validateEvidence(allocator: Allocator, payload: Payload) !void {
    for (payload.checkpoints) |checkpoint| {
        try validateMode(checkpoint.serial, false, false);
        try validateMode(checkpoint.schema_serial, false, false);
        try seal.verify(allocator, referencedSeal(payload, checkpoint, checkpoint.serial));
        try seal.verify(allocator, referencedSeal(payload, checkpoint, checkpoint.schema_serial));
        for (checkpoint.cells) |cell| {
            const combined = cell.assertion == .schema_draft_cache_vs_serial;
            try validateMode(cell.candidate, cell.assertion == .drafted_vs_serial or combined, cell.assertion == .cached_vs_cold or combined);
            try seal.verify(allocator, referencedSeal(payload, checkpoint, cell.candidate));
            const baseline = if (combined) checkpoint.schema_serial else checkpoint.serial;
            if (!std.mem.eql(u32, baseline.generated_tokens, cell.candidate.generated_tokens))
                return error.GeneratedTokensMismatch;
            if (!std.mem.eql(u32, baseline.top_logprob_bits, cell.candidate.top_logprob_bits))
                return error.LogprobBitsMismatch;
        }
    }
}

fn digestPayload(payload: Payload) !Digest {
    var buffer: [4096]u8 = undefined;
    var hashing: std.Io.Writer.Hashing(std.crypto.hash.sha2.Sha256) = .init(&buffer);
    try std.json.Stringify.value(payload, .{}, &hashing.writer);
    try hashing.writer.flush();
    var digest: Digest = undefined;
    hashing.hasher.final(&digest);
    return digest;
}

pub fn build(allocator: Allocator, payload: Payload) !Receipt {
    try validateShape(payload);
    try validateEvidence(allocator, payload);
    return .{ .payload = payload, .digest = try digestPayload(payload) };
}

pub fn verify(allocator: Allocator, receipt: Receipt) !void {
    try validateShape(receipt.payload);
    const expected = try digestPayload(receipt.payload);
    if (!std.mem.eql(u8, &expected, &receipt.digest)) return error.DigestMismatch;
    try validateEvidence(allocator, receipt.payload);
}

// This explicit archive operation has no imports or hooks in serving paths; allocation failure refuses carry.
pub fn canCarryReceipt(prev_receipt: Receipt, current_scope_digest: Digest) bool {
    if (!std.mem.eql(u8, &prev_receipt.payload.scope_digest, &current_scope_digest)) return false;
    verify(std.heap.page_allocator, prev_receipt) catch return false;
    return true;
}

pub fn toJson(allocator: Allocator, receipt: Receipt) ![]u8 {
    try verify(allocator, receipt);
    const hex = std.fmt.bytesToHex(receipt.digest, .lower);
    return std.json.Stringify.valueAlloc(allocator, Wire{ .payload = receipt.payload, .sha256 = &hex }, .{});
}

// Parsing owns all evidence and refuses every encoding that differs from the canonical byte stream.
pub fn fromJson(allocator: Allocator, json: []const u8) !ParsedReceipt {
    const parsed = try std.json.parseFromSlice(Wire, allocator, json, .{ .allocate = .alloc_always });
    errdefer parsed.deinit();
    if (parsed.value.sha256.len != 64) return error.InvalidDigest;
    var digest: Digest = undefined;
    _ = std.fmt.hexToBytes(&digest, parsed.value.sha256) catch return error.InvalidDigest;
    const receipt: Receipt = .{ .payload = parsed.value.payload, .digest = digest };
    const canonical = try toJson(allocator, receipt);
    defer allocator.free(canonical);
    if (!std.mem.eql(u8, canonical, json)) return error.NonCanonicalJson;
    return .{ .storage = parsed, .receipt = receipt };
}
