//! Binary wire format and strict compatibility fingerprinting for authenticated TCP Prefill->Decode handover.
const std = @import("std");
const fabric = @import("fabric");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const protocol_version: u16 = 1;
pub const max_prompt_tokens: u32 = 1 << 20;
pub const max_manifest_bytes: usize = 4 << 20;
pub const max_chunk_payload_bytes: usize = 8 << 20;
pub const max_reason_bytes: usize = 512;
pub const max_label_bytes: usize = 256;

pub const Kind = enum(u16) {
    prefill_req = 1,
    handover_meta = 2,
    state_chunk = 3,
    handover_commit = 4,
    handover_refuse = 5,
    cap_offer = 6,
};

pub const RefuseCode = enum(u16) {
    internal = 1,
    bad_request = 2,
    model_mismatch = 3,
    revision_mismatch = 4,
    quant_mismatch = 5,
    backend_mismatch = 6,
    kv_layout_mismatch = 7,
    geometry_mismatch = 8,
    dtype_mismatch = 9,
    checksum_mismatch = 10,
    truncated = 11,
    capacity_full = 12,
};

pub const WireError = error{
    Malformed,
    PromptTooLong,
    PromptHashMismatch,
    ChecksumMismatch,
    OutOfMemory,
};

pub const MatchError = error{
    ModelMismatch,
    RevisionMismatch,
    QuantMismatch,
    BackendMismatch,
    KvLayoutMismatch,
    GeometryMismatch,
    DtypeMismatch,
};

/// Immutable model, revision, quantization, backend, and KV/recurrent layout identity checked before handover.
pub const Fingerprint = struct {
    model_id: []const u8,
    revision_sha256: [32]u8,
    quant_tag: []const u8,
    backend: fabric.manifest.Backend,
    kv_layout_tag: u64,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_dtype: fabric.manifest.Dtype,
    recurrent_layers: u32 = 0,
    recurrent_state_bytes: u64 = 0,
    block_size: u32 = 1,
    vocab_size: u32,

    /// Canonical SHA-256 digest over every compatibility field with explicit length prefixes.
    pub fn digest(f: Fingerprint) [32]u8 {
        var h = Sha256.init(.{});
        h.update("TFDISAGG-FP-V1");
        hashSlice(&h, f.model_id);
        h.update(&f.revision_sha256);
        hashSlice(&h, f.quant_tag);
        const be: u8 = @backingInt(f.backend);
        const dt: u8 = @backingInt(f.kv_dtype);
        h.update(&.{ be, dt });
        hashInt(&h, u64, f.kv_layout_tag);
        hashInt(&h, u32, f.num_layers);
        hashInt(&h, u32, f.num_kv_heads);
        hashInt(&h, u32, f.head_dim);
        hashInt(&h, u32, f.recurrent_layers);
        hashInt(&h, u64, f.recurrent_state_bytes);
        hashInt(&h, u32, f.block_size);
        hashInt(&h, u32, f.vocab_size);
        return h.finalResult();
    }

    /// Fail-closed check: model, revision, quant, backend, KV layout, geometry, and dtype must all match.
    pub fn checkMatch(local: Fingerprint, remote: Fingerprint) MatchError!void {
        if (!std.mem.eql(u8, local.model_id, remote.model_id)) return error.ModelMismatch;
        if (!std.crypto.timing_safe.eql([32]u8, local.revision_sha256, remote.revision_sha256)) return error.RevisionMismatch;
        if (!std.mem.eql(u8, local.quant_tag, remote.quant_tag)) return error.QuantMismatch;
        if (local.backend != remote.backend) return error.BackendMismatch;
        if (local.kv_layout_tag != remote.kv_layout_tag) return error.KvLayoutMismatch;
        if (local.kv_dtype != remote.kv_dtype) return error.DtypeMismatch;
        if (local.num_layers != remote.num_layers or local.num_kv_heads != remote.num_kv_heads or
            local.head_dim != remote.head_dim or local.recurrent_layers != remote.recurrent_layers or
            local.recurrent_state_bytes != remote.recurrent_state_bytes or local.block_size != remote.block_size or
            local.vocab_size != remote.vocab_size) return error.GeometryMismatch;
        if (!std.crypto.timing_safe.eql([32]u8, local.digest(), remote.digest())) return error.KvLayoutMismatch;
    }
};

pub fn refuseCodeFor(err: anyerror) RefuseCode {
    return switch (err) {
        error.ModelMismatch => .model_mismatch,
        error.RevisionMismatch => .revision_mismatch,
        error.QuantMismatch => .quant_mismatch,
        error.BackendMismatch => .backend_mismatch,
        error.KvLayoutMismatch => .kv_layout_mismatch,
        error.GeometryMismatch => .geometry_mismatch,
        error.DtypeMismatch => .dtype_mismatch,
        error.ChecksumMismatch => .checksum_mismatch,
        else => .bad_request,
    };
}

pub fn errorFromRefuse(code: RefuseCode) anyerror {
    return switch (code) {
        .model_mismatch => error.ModelMismatch,
        .revision_mismatch => error.RevisionMismatch,
        .quant_mismatch => error.QuantMismatch,
        .backend_mismatch => error.BackendMismatch,
        .kv_layout_mismatch => error.KvLayoutMismatch,
        .geometry_mismatch => error.GeometryMismatch,
        .dtype_mismatch => error.DtypeMismatch,
        .checksum_mismatch => error.ChecksumMismatch,
        .truncated => error.TruncatedState,
        .capacity_full => error.CapacityFull,
        .bad_request => error.BadRequest,
        .internal => error.RemoteInternal,
    };
}

/// Bit-exact sampling parameters carried on the wire as IEEE-754 u32 bit patterns.
pub const SamplingSpec = struct {
    seed: u64,
    temperature_bits: u32,
    top_k: u32,
    top_p_bits: u32,
    min_p_bits: u32,

    pub fn fromFloats(seed: u64, temp: f32, top_k: u32, top_p_val: f32, min_p_val: f32) SamplingSpec {
        return .{
            .seed = seed,
            .temperature_bits = @bitCast(temp),
            .top_k = top_k,
            .top_p_bits = @bitCast(top_p_val),
            .min_p_bits = @bitCast(min_p_val),
        };
    }

    pub fn temperature(s: SamplingSpec) f32 {
        return @bitCast(s.temperature_bits);
    }

    pub fn topP(s: SamplingSpec) f32 {
        return @bitCast(s.top_p_bits);
    }

    pub fn minP(s: SamplingSpec) f32 {
        return @bitCast(s.min_p_bits);
    }
};

pub const PrefillRequest = struct {
    handoff_id: [16]u8,
    fingerprint: Fingerprint,
    prompt: []const u32,
    prompt_sha256: [32]u8,
    sampling: ?SamplingSpec = null,
    compute_first_token: bool = true,
    max_chunk_bytes: u32 = 1 << 20,
};

pub const HandoverMeta = struct {
    handoff_id: [16]u8,
    fingerprint: Fingerprint,
    prompt_len: u32,
    prompt_sha256: [32]u8,
    state_tokens: u32,
    first_token: ?u32,
    total_chunks: u32,
    total_state_bytes: u64,
    state_sha256: [32]u8,
    manifest_json: []const u8,
};

pub const StateChunk = struct {
    handoff_id: [16]u8,
    chunk_index: u32,
    layer_index: u32,
    kind: fabric.manifest.Kind,
    row_start: u64,
    rows: u64,
    payload_sha256: [32]u8,
    payload: []const u8,
};

pub const HandoverCommit = struct {
    handoff_id: [16]u8,
    accepted_chunks: u32,
    accepted_bytes: u64,
    state_sha256: [32]u8,
};

pub const HandoverRefuse = struct {
    handoff_id: [16]u8,
    code: RefuseCode,
    reason: []const u8,
};

/// Raw 32-byte SHA-256 of little-endian u32 prompt token IDs.
pub fn promptDigest(tokens: []const u32) [32]u8 {
    var h = Sha256.init(.{});
    for (tokens) |t| hashInt(&h, u32, t);
    return h.finalResult();
}

/// Per-chunk SHA-256 covering chunk identity, layer/row geometry, and raw KV/recurrent payload bytes.
pub fn chunkDigest(handoff_id: [16]u8, chunk_index: u32, layer_index: u32, kind: fabric.manifest.Kind, row_start: u64, rows: u64, payload: []const u8) [32]u8 {
    var h = Sha256.init(.{});
    h.update("TFDISAGG-CHUNK-V1");
    h.update(&handoff_id);
    hashInt(&h, u32, chunk_index);
    hashInt(&h, u32, layer_index);
    const k: u8 = @backingInt(kind);
    h.update(&.{k});
    hashInt(&h, u64, row_start);
    hashInt(&h, u64, rows);
    hashInt(&h, u64, payload.len);
    h.update(payload);
    return h.finalResult();
}

pub fn encodePrefillRequest(a: Allocator, req: PrefillRequest) WireError![]u8 {
    if (req.prompt.len == 0 or req.prompt.len > max_prompt_tokens) return error.PromptTooLong;
    var w: Writer = .{ .a = a };
    errdefer w.deinit();
    try w.int(u16, protocol_version);
    try w.bytes(&req.handoff_id);
    try writeFingerprint(&w, req.fingerprint);
    try w.int(u32, @intCast(req.prompt.len));
    try w.bytes(&req.prompt_sha256);
    for (req.prompt) |t| try w.int(u32, t);
    try w.int(u8, @intFromBool(req.sampling != null));
    if (req.sampling) |s| {
        try w.int(u64, s.seed);
        try w.int(u32, s.temperature_bits);
        try w.int(u32, s.top_k);
        try w.int(u32, s.top_p_bits);
        try w.int(u32, s.min_p_bits);
    }
    try w.int(u8, @intFromBool(req.compute_first_token));
    try w.int(u32, req.max_chunk_bytes);
    return w.toOwnedSlice();
}

pub fn decodePrefillRequest(a: Allocator, raw: []const u8) WireError!PrefillRequest {
    var r: Reader = .{ .buf = raw };
    if (try r.int(u16) != protocol_version) return error.Malformed;
    const handoff_id = (try r.bytes(16))[0..16].*;
    const fp = try readFingerprint(&r);
    const prompt_len = try r.int(u32);
    if (prompt_len == 0 or prompt_len > max_prompt_tokens) return error.PromptTooLong;
    const prompt_sha256 = (try r.bytes(32))[0..32].*;
    if (r.remaining() < @as(usize, prompt_len) * 4) return error.Malformed;
    const prompt = try a.alloc(u32, prompt_len);
    errdefer a.free(prompt);
    for (prompt) |*t| t.* = try r.int(u32);
    if (!std.crypto.timing_safe.eql([32]u8, promptDigest(prompt), prompt_sha256)) return error.PromptHashMismatch;
    const has_sampling = (try r.int(u8)) != 0;
    const sampling: ?SamplingSpec = if (has_sampling) .{
        .seed = try r.int(u64),
        .temperature_bits = try r.int(u32),
        .top_k = try r.int(u32),
        .top_p_bits = try r.int(u32),
        .min_p_bits = try r.int(u32),
    } else null;
    const compute_first_token = (try r.int(u8)) != 0;
    const max_chunk_bytes = try r.int(u32);
    if (r.remaining() != 0 or max_chunk_bytes == 0) return error.Malformed;
    return .{
        .handoff_id = handoff_id,
        .fingerprint = fp,
        .prompt = prompt,
        .prompt_sha256 = prompt_sha256,
        .sampling = sampling,
        .compute_first_token = compute_first_token,
        .max_chunk_bytes = max_chunk_bytes,
    };
}

pub fn encodeHandoverMeta(a: Allocator, meta: HandoverMeta) WireError![]u8 {
    if (meta.manifest_json.len > max_manifest_bytes) return error.Malformed;
    var w: Writer = .{ .a = a };
    errdefer w.deinit();
    try w.int(u16, protocol_version);
    try w.bytes(&meta.handoff_id);
    try writeFingerprint(&w, meta.fingerprint);
    try w.int(u32, meta.prompt_len);
    try w.bytes(&meta.prompt_sha256);
    try w.int(u32, meta.state_tokens);
    try w.int(u8, @intFromBool(meta.first_token != null));
    try w.int(u32, meta.first_token orelse 0);
    try w.int(u32, meta.total_chunks);
    try w.int(u64, meta.total_state_bytes);
    try w.bytes(&meta.state_sha256);
    try w.int(u32, @intCast(meta.manifest_json.len));
    try w.bytes(meta.manifest_json);
    return w.toOwnedSlice();
}

pub fn decodeHandoverMeta(raw: []const u8) WireError!HandoverMeta {
    var r: Reader = .{ .buf = raw };
    if (try r.int(u16) != protocol_version) return error.Malformed;
    const handoff_id = (try r.bytes(16))[0..16].*;
    const fp = try readFingerprint(&r);
    const prompt_len = try r.int(u32);
    const prompt_sha256 = (try r.bytes(32))[0..32].*;
    const state_tokens = try r.int(u32);
    const has_first = (try r.int(u8)) != 0;
    const first_val = try r.int(u32);
    const total_chunks = try r.int(u32);
    const total_state_bytes = try r.int(u64);
    const state_sha256 = (try r.bytes(32))[0..32].*;
    const manifest_len = try r.int(u32);
    if (manifest_len > max_manifest_bytes) return error.Malformed;
    const manifest_json = try r.bytes(manifest_len);
    if (r.remaining() != 0) return error.Malformed;
    return .{
        .handoff_id = handoff_id,
        .fingerprint = fp,
        .prompt_len = prompt_len,
        .prompt_sha256 = prompt_sha256,
        .state_tokens = state_tokens,
        .first_token = if (has_first) first_val else null,
        .total_chunks = total_chunks,
        .total_state_bytes = total_state_bytes,
        .state_sha256 = state_sha256,
        .manifest_json = manifest_json,
    };
}

pub fn encodeStateChunk(a: Allocator, chunk: StateChunk) WireError![]u8 {
    if (chunk.payload.len > max_chunk_payload_bytes) return error.Malformed;
    var w: Writer = .{ .a = a };
    errdefer w.deinit();
    try w.int(u16, protocol_version);
    try w.bytes(&chunk.handoff_id);
    try w.int(u32, chunk.chunk_index);
    try w.int(u32, chunk.layer_index);
    try w.int(u8, @backingInt(chunk.kind));
    try w.int(u64, chunk.row_start);
    try w.int(u64, chunk.rows);
    try w.bytes(&chunk.payload_sha256);
    try w.int(u32, @intCast(chunk.payload.len));
    try w.bytes(chunk.payload);
    return w.toOwnedSlice();
}

/// Decodes one state chunk and verifies its SHA-256 digest in constant time before exposing its bytes.
pub fn decodeStateChunk(raw: []const u8) WireError!StateChunk {
    var r: Reader = .{ .buf = raw };
    if (try r.int(u16) != protocol_version) return error.Malformed;
    const handoff_id = (try r.bytes(16))[0..16].*;
    const chunk_index = try r.int(u32);
    const layer_index = try r.int(u32);
    const kind = std.enums.fromInt(fabric.manifest.Kind, try r.int(u8)) orelse return error.Malformed;
    const row_start = try r.int(u64);
    const rows = try r.int(u64);
    const payload_sha256 = (try r.bytes(32))[0..32].*;
    const payload_len = try r.int(u32);
    if (payload_len > max_chunk_payload_bytes) return error.Malformed;
    const payload = try r.bytes(payload_len);
    if (r.remaining() != 0) return error.Malformed;
    const want = chunkDigest(handoff_id, chunk_index, layer_index, kind, row_start, rows, payload);
    if (!std.crypto.timing_safe.eql([32]u8, want, payload_sha256)) return error.ChecksumMismatch;
    return .{
        .handoff_id = handoff_id,
        .chunk_index = chunk_index,
        .layer_index = layer_index,
        .kind = kind,
        .row_start = row_start,
        .rows = rows,
        .payload_sha256 = payload_sha256,
        .payload = payload,
    };
}

pub fn encodeCommit(c: HandoverCommit) [62]u8 {
    var out: [62]u8 = undefined;
    std.mem.writeInt(u16, out[0..2], protocol_version, .little);
    out[2..18].* = c.handoff_id;
    std.mem.writeInt(u32, out[18..22], c.accepted_chunks, .little);
    std.mem.writeInt(u64, out[22..30], c.accepted_bytes, .little);
    out[30..62].* = c.state_sha256;
    return out;
}

pub fn decodeCommit(raw: []const u8) WireError!HandoverCommit {
    if (raw.len != 62 or std.mem.readInt(u16, raw[0..2], .little) != protocol_version) return error.Malformed;
    return .{
        .handoff_id = raw[2..18].*,
        .accepted_chunks = std.mem.readInt(u32, raw[18..22], .little),
        .accepted_bytes = std.mem.readInt(u64, raw[22..30], .little),
        .state_sha256 = raw[30..62].*,
    };
}

pub fn encodeRefuse(a: Allocator, ref: HandoverRefuse) WireError![]u8 {
    const reason = ref.reason[0..@min(ref.reason.len, max_reason_bytes)];
    var w: Writer = .{ .a = a };
    errdefer w.deinit();
    try w.int(u16, protocol_version);
    try w.bytes(&ref.handoff_id);
    try w.int(u16, @backingInt(ref.code));
    try w.int(u16, @intCast(reason.len));
    try w.bytes(reason);
    return w.toOwnedSlice();
}

pub fn decodeRefuse(raw: []const u8) WireError!HandoverRefuse {
    var r: Reader = .{ .buf = raw };
    if (try r.int(u16) != protocol_version) return error.Malformed;
    const handoff_id = (try r.bytes(16))[0..16].*;
    const code = std.enums.fromInt(RefuseCode, try r.int(u16)) orelse return error.Malformed;
    const len = try r.int(u16);
    if (len > max_reason_bytes) return error.Malformed;
    const reason = try r.bytes(len);
    if (r.remaining() != 0) return error.Malformed;
    return .{ .handoff_id = handoff_id, .code = code, .reason = reason };
}

fn writeFingerprint(w: *Writer, f: Fingerprint) WireError!void {
    if (f.model_id.len > max_label_bytes or f.quant_tag.len > max_label_bytes) return error.Malformed;
    try w.int(u16, @intCast(f.model_id.len));
    try w.bytes(f.model_id);
    try w.bytes(&f.revision_sha256);
    try w.int(u16, @intCast(f.quant_tag.len));
    try w.bytes(f.quant_tag);
    try w.int(u8, @backingInt(f.backend));
    try w.int(u64, f.kv_layout_tag);
    try w.int(u32, f.num_layers);
    try w.int(u32, f.num_kv_heads);
    try w.int(u32, f.head_dim);
    try w.int(u8, @backingInt(f.kv_dtype));
    try w.int(u32, f.recurrent_layers);
    try w.int(u64, f.recurrent_state_bytes);
    try w.int(u32, f.block_size);
    try w.int(u32, f.vocab_size);
}

fn readFingerprint(r: *Reader) WireError!Fingerprint {
    const model_len = try r.int(u16);
    if (model_len > max_label_bytes) return error.Malformed;
    const model_id = try r.bytes(model_len);
    const rev = (try r.bytes(32))[0..32].*;
    const quant_len = try r.int(u16);
    if (quant_len > max_label_bytes) return error.Malformed;
    const quant_tag = try r.bytes(quant_len);
    const backend = std.enums.fromInt(fabric.manifest.Backend, try r.int(u8)) orelse return error.Malformed;
    const kv_layout_tag = try r.int(u64);
    const num_layers = try r.int(u32);
    const num_kv_heads = try r.int(u32);
    const head_dim = try r.int(u32);
    const kv_dtype = std.enums.fromInt(fabric.manifest.Dtype, try r.int(u8)) orelse return error.Malformed;
    const recurrent_layers = try r.int(u32);
    const recurrent_state_bytes = try r.int(u64);
    const block_size = try r.int(u32);
    const vocab_size = try r.int(u32);
    if (block_size == 0 or vocab_size == 0) return error.Malformed;
    return .{
        .model_id = model_id,
        .revision_sha256 = rev,
        .quant_tag = quant_tag,
        .backend = backend,
        .kv_layout_tag = kv_layout_tag,
        .num_layers = num_layers,
        .num_kv_heads = num_kv_heads,
        .head_dim = head_dim,
        .kv_dtype = kv_dtype,
        .recurrent_layers = recurrent_layers,
        .recurrent_state_bytes = recurrent_state_bytes,
        .block_size = block_size,
        .vocab_size = vocab_size,
    };
}

fn hashSlice(h: *Sha256, s: []const u8) void {
    hashInt(h, u32, @intCast(s.len));
    h.update(s);
}

fn hashInt(h: *Sha256, comptime T: type, v: T) void {
    var b: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &b, v, .little);
    h.update(&b);
}

const Writer = struct {
    a: Allocator,
    list: std.ArrayList(u8) = .empty,

    fn deinit(w: *Writer) void {
        w.list.deinit(w.a);
    }

    fn int(w: *Writer, comptime T: type, v: T) WireError!void {
        var b: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &b, v, .little);
        try w.list.appendSlice(w.a, &b);
    }

    fn bytes(w: *Writer, s: []const u8) WireError!void {
        try w.list.appendSlice(w.a, s);
    }

    fn toOwnedSlice(w: *Writer) WireError![]u8 {
        return w.list.toOwnedSlice(w.a);
    }
};

const Reader = struct {
    buf: []const u8,
    at: usize = 0,

    fn remaining(r: *const Reader) usize {
        return r.buf.len - r.at;
    }

    fn int(r: *Reader, comptime T: type) WireError!T {
        const n = @sizeOf(T);
        if (r.remaining() < n) return error.Malformed;
        defer r.at += n;
        return std.mem.readInt(T, r.buf[r.at..][0..n], .little);
    }

    fn bytes(r: *Reader, n: usize) WireError![]const u8 {
        if (r.remaining() < n) return error.Malformed;
        defer r.at += n;
        return r.buf[r.at..][0..n];
    }
};
