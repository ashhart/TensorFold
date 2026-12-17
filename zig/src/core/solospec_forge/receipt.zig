//! SoloSpec publication gate: a sealed adapter's plan holds; it is bound, intact, bit-exact, accepted and faster.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const forge = @import("plan.zig");
pub const logits = @import("logits.zig");

pub const Digest = forge.Digest;
pub const format_name = "tfq.solospec.receipt.v2";
/// `,"seal":"` + 64 hex digits + `"}`, the fixed tail of every receipt.
pub const seal_tail_len = 9 + 64 + 2;
const head = "{\"format\":\"" ++ format_name ++ "\",";

pub const Error = logits.Error || error{
    PlanMismatch,
    WeightMismatch,
    AdapterSizeMismatch,
    AdapterFormat,
    AdapterDigestMismatch,
    AdapterTrailerMismatch,
    EmptyStream,
    ExactnessDivergence,
    TokenOutOfVocab,
    InvalidMeasurement,
    InvalidPolicy,
    AcceptanceBelowFloor,
    NoSpeedup,
    Overflow,
};

pub const FormatError = error{ NoSpaceLeft, InvalidUtf8 };

pub const Model = struct {
    name: []const u8,
    weight_sha256: Digest,
};

pub const Adapter = struct {
    name: []const u8,
    target_weight_sha256: Digest,
    sha256: Digest,
    bytes: []const u8,
};

pub const Wall = struct {
    tokens: u64,
    elapsed_ns: u64,
};

/// Both streams come from the same prompt and seed: the target alone, then the target drafting with the adapter.
pub const Measurement = struct {
    baseline_tokens: []const u32,
    candidate_tokens: []const u32,
    /// The target's logits for every emitted token, in each run; null means the evidence is missing.
    baseline_logits: ?logits.Trace,
    candidate_logits: ?logits.Trace,
    verify_rounds: u64,
    baseline: Wall,
    candidate: Wall,
};

pub const Policy = struct {
    min_accept_len_milli: u32 = 1500,
};

/// Why `verify` refused; for a divergence, the first differing index and both tokens (null past a stream's end).
pub const Failure = struct {
    err: Error,
    token_index: u64 = 0,
    expected: ?u32 = null,
    got: ?u32 = null,
    /// For a logit refusal past the shape checks: the flat element index and both bit patterns.
    logit: logits.Mismatch = .{},
};

/// Everything the receipt states; names are borrowed from the caller.
pub const Seal = struct {
    model_name: []const u8,
    adapter_name: []const u8,
    weight_sha256: Digest,
    plan_sha256: Digest,
    adapter_sha256: Digest,
    adapter_bytes: u64,
    rank: u16,
    draft_depth: u8,
    params: u64,
    tokens: u64,
    stream_sha256: Digest,
    logit_dtype: logits.Dtype,
    logit_rows: u64,
    logit_vocab: u64,
    logit_bytes: u64,
    logit_sha256: Digest,
    rounds: u64,
    mean_len_milli: u64,
    floor_milli: u32,
    baseline_tok_s_milli: u64,
    candidate_tok_s_milli: u64,
    speedup_milli: u64,
};

fn fail(out: ?*Failure, f: Failure) Error {
    if (out) |o| o.* = f;
    return f.err;
}

fn refuse(out: ?*Failure, err: Error) Error {
    return fail(out, .{ .err = err });
}

fn sha(bytes: []const u8) Digest {
    var d: Digest = undefined;
    Sha256.hash(bytes, &d, .{});
    return d;
}

pub fn streamDigest(tokens: []const u32) Digest {
    var h = Sha256.init(.{});
    h.update("tfq.solospec.stream.v1");
    for (tokens) |t| {
        var w: [4]u8 = undefined;
        std.mem.writeInt(u32, &w, t, .little);
        h.update(&w);
    }
    return h.finalResult();
}

/// Index of the first token where the streams differ (including one ending early), or null if identical.
pub fn firstDivergence(baseline: []const u32, candidate: []const u32) ?usize {
    const n = @min(baseline.len, candidate.len);
    for (baseline[0..n], candidate[0..n], 0..) |a, b, i| if (a != b) return i;
    return if (baseline.len == candidate.len) null else n;
}

fn tokSMilli(w: Wall) Error!u64 {
    const v = @as(u128, w.tokens) * 1_000_000_000_000 / w.elapsed_ns;
    return std.math.cast(u64, v) orelse error.Overflow;
}

/// Checks run in order and the first failure blocks publication; there is no partial or advisory seal.
pub fn verify(
    model: Model,
    adapter: Adapter,
    p: *const forge.Plan,
    m: Measurement,
    policy: Policy,
    failure: ?*Failure,
) Error!Seal {
    if (policy.min_accept_len_milli <= 1000) return refuse(failure, error.InvalidPolicy);
    forge.checkPlan(p) catch return refuse(failure, error.PlanMismatch);
    const want = model.weight_sha256;
    if (!std.mem.eql(u8, &p.request.geometry.target_weight_sha256, &want) or
        !std.mem.eql(u8, &adapter.target_weight_sha256, &want)) return refuse(failure, error.WeightMismatch);
    const bytes = adapter.bytes;
    if (bytes.len != p.artifact_bytes) return refuse(failure, error.AdapterSizeMismatch);
    if (!std.mem.eql(u8, bytes[0..forge.artifact_magic.len], forge.artifact_magic))
        return refuse(failure, error.AdapterFormat);
    if (!std.mem.eql(u8, &sha(bytes), &adapter.sha256)) return refuse(failure, error.AdapterDigestMismatch);
    const signed = bytes.len - forge.trailer_bytes;
    const trailer = bytes[signed..];
    if (!std.mem.eql(u8, &sha(bytes[0..signed]), trailer)) return refuse(failure, error.AdapterTrailerMismatch);

    const base = m.baseline_tokens;
    const cand = m.candidate_tokens;
    if (base.len == 0 or cand.len == 0) return refuse(failure, error.EmptyStream);
    if (firstDivergence(base, cand)) |i| return fail(failure, .{
        .err = error.ExactnessDivergence,
        .token_index = i,
        .expected = if (i < base.len) base[i] else null,
        .got = if (i < cand.len) cand[i] else null,
    });
    const vocab = p.request.geometry.vocab_size;
    for (cand, 0..) |t, i| {
        if (t >= vocab) return fail(failure, .{ .err = error.TokenOutOfVocab, .token_index = i, .got = t });
    }
    var at: logits.Mismatch = .{};
    logits.compare(m.baseline_logits, m.candidate_logits, cand.len, vocab, &at) catch |e| return fail(failure, .{
        .err = e,
        .token_index = at.index / vocab,
        .logit = at,
    });
    const trace = m.candidate_logits.?;

    const tokens: u64 = cand.len;
    const depth: u64 = p.request.draft_depth;
    const rounds = m.verify_rounds;
    const walls_ok = m.baseline.tokens != 0 and m.baseline.elapsed_ns != 0 and
        m.candidate.tokens != 0 and m.candidate.elapsed_ns != 0;
    if (rounds > tokens or @as(u128, rounds) * (depth + 1) < tokens or !walls_ok) // 0 rounds fail the 2nd test
        return refuse(failure, error.InvalidMeasurement);
    if (@as(u128, tokens) * 1000 < @as(u128, policy.min_accept_len_milli) * m.verify_rounds)
        return refuse(failure, error.AcceptanceBelowFloor);
    const gained = @as(u128, m.candidate.tokens) * m.baseline.elapsed_ns;
    const held = @as(u128, m.baseline.tokens) * m.candidate.elapsed_ns;
    if (gained <= held) return refuse(failure, error.NoSpeedup);

    const scaled = std.math.mul(u128, gained, 1000) catch return refuse(failure, error.Overflow);
    const speedup = scaled / held;
    return .{
        .model_name = model.name,
        .adapter_name = adapter.name,
        .weight_sha256 = want,
        .plan_sha256 = p.digest,
        .adapter_sha256 = adapter.sha256,
        .adapter_bytes = bytes.len,
        .rank = p.request.adapter_rank,
        .draft_depth = p.request.draft_depth,
        .params = p.params,
        .tokens = tokens,
        .stream_sha256 = streamDigest(cand),
        .logit_dtype = trace.dtype(),
        .logit_rows = trace.rows,
        .logit_vocab = trace.vocab,
        .logit_bytes = trace.byteLen() orelse return refuse(failure, error.Overflow),
        .logit_sha256 = logits.digest(trace),
        .rounds = m.verify_rounds,
        .mean_len_milli = @intCast(@as(u128, tokens) * 1000 / rounds),
        .floor_milli = policy.min_accept_len_milli,
        .baseline_tok_s_milli = tokSMilli(m.baseline) catch |e| return fail(failure, .{ .err = e }),
        .candidate_tok_s_milli = tokSMilli(m.candidate) catch |e| return fail(failure, .{ .err = e }),
        .speedup_milli = std.math.cast(u64, speedup) orelse return refuse(failure, error.Overflow),
    };
}

/// Receipt bytes go to a bounded buffer, a counter, a hash, or a byte-for-byte comparison with a document.
const Sink = struct {
    to: union(enum) { write: []u8, count, hash: *Sha256, compare: []const u8 },
    len: usize = 0,
    differs: bool = false,

    fn put(s: *Sink, bytes: []const u8) FormatError!void {
        switch (s.to) {
            .write => |buf| {
                if (buf.len - s.len < bytes.len) return error.NoSpaceLeft;
                @memcpy(buf[s.len..][0..bytes.len], bytes);
            },
            .count => {},
            .hash => |h| h.update(bytes),
            .compare => |doc| if (!s.differs and
                (doc.len - s.len < bytes.len or !std.mem.eql(u8, doc[s.len..][0..bytes.len], bytes)))
            {
                s.differs = true;
            },
        }
        s.len += bytes.len;
    }

    fn int(s: *Sink, v: u64) FormatError!void {
        var tmp: [20]u8 = undefined;
        try s.put(std.fmt.bufPrint(&tmp, "{d}", .{v}) catch unreachable);
    }

    fn hex(s: *Sink, d: Digest) FormatError!void {
        try s.put("\"");
        try s.put(&std.fmt.bytesToHex(d, .lower));
        try s.put("\"");
    }

    /// RFC 8259 string: strict UTF-8 in, `"` `\` and C0 controls escaped, everything else verbatim.
    fn str(s: *Sink, text: []const u8) FormatError!void {
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        try s.put("\"");
        var run: usize = 0;
        for (text, 0..) |c, i| {
            const esc: ?[]const u8 = switch (c) {
                '"' => "\\\"",
                '\\' => "\\\\",
                0x08 => "\\b",
                0x0c => "\\f",
                '\n' => "\\n",
                '\r' => "\\r",
                '\t' => "\\t",
                else => null,
            };
            if (esc == null and c >= 0x20) continue;
            try s.put(text[run..i]);
            run = i + 1;
            if (esc) |e| try s.put(e) else {
                const digits = "0123456789abcdef";
                try s.put(&[_]u8{ '\\', 'u', '0', '0', digits[c >> 4], digits[c & 15] });
            }
        }
        try s.put(text[run..]);
        try s.put("\"");
    }
};

fn body(s: *Sink, v: *const Seal) FormatError!void {
    try s.put(head ++ "\"target\":{\"name\":");
    try s.str(v.model_name);
    try s.put(",\"weight_sha256\":");
    try s.hex(v.weight_sha256);
    try s.put("},\"plan\":{\"format\":\"" ++ forge.plan_format ++ "\",\"sha256\":");
    try s.hex(v.plan_sha256);
    try s.put("},\"adapter\":{\"name\":");
    try s.str(v.adapter_name);
    try s.put(",\"sha256\":");
    try s.hex(v.adapter_sha256);
    try s.put(",\"bytes\":");
    try s.int(v.adapter_bytes);
    try s.put(",\"rank\":");
    try s.int(v.rank);
    try s.put(",\"draft_depth\":");
    try s.int(v.draft_depth);
    try s.put(",\"params\":");
    try s.int(v.params);
    try s.put("},\"exactness\":{\"tokens\":");
    try s.int(v.tokens);
    try s.put(",\"divergent_tokens\":0,\"stream_sha256\":");
    try s.hex(v.stream_sha256);
    try s.put(",\"logits\":{\"dtype\":\"");
    try s.put(@tagName(v.logit_dtype));
    try s.put("\",\"rows\":");
    try s.int(v.logit_rows);
    try s.put(",\"vocab\":");
    try s.int(v.logit_vocab);
    try s.put(",\"bytes\":");
    try s.int(v.logit_bytes);
    try s.put(",\"divergent_bits\":0,\"sha256\":");
    try s.hex(v.logit_sha256);
    try s.put("}},\"acceptance\":{\"rounds\":");
    try s.int(v.rounds);
    try s.put(",\"mean_len_milli\":");
    try s.int(v.mean_len_milli);
    try s.put(",\"floor_milli\":");
    try s.int(v.floor_milli);
    try s.put("},\"speed\":{\"baseline_tok_s_milli\":");
    try s.int(v.baseline_tok_s_milli);
    try s.put(",\"candidate_tok_s_milli\":");
    try s.int(v.candidate_tok_s_milli);
    try s.put(",\"speedup_milli\":");
    try s.int(v.speedup_milli);
    try s.put("}");
}

/// SHA-256 of the receipt without its seal member, i.e. `body ++ "}"`.
pub fn sealDigest(v: *const Seal) FormatError!Digest {
    var h = Sha256.init(.{});
    var s: Sink = .{ .to = .{ .hash = &h } };
    try body(&s, v);
    h.update("}");
    return h.finalResult();
}

fn whole(s: *Sink, v: *const Seal) FormatError!void {
    const d = try sealDigest(v);
    try body(s, v);
    try s.put(",\"seal\":");
    try s.hex(d);
    try s.put("}");
}

/// Canonical receipt: fixed key order, no whitespace, lowercase hex, sealed by the digest of everything before it.
pub fn format(v: *const Seal, buf: []u8) FormatError![]u8 {
    var s: Sink = .{ .to = .{ .write = buf } };
    try whole(&s, v);
    return buf[0..s.len];
}

/// Exact byte length `format` needs.
pub fn formatLen(v: *const Seal) FormatError!usize {
    var s: Sink = .{ .to = .count };
    try body(&s, v);
    return s.len + seal_tail_len;
}

pub fn formatAlloc(gpa: std.mem.Allocator, v: *const Seal) (FormatError || error{OutOfMemory})![]u8 {
    const out = try gpa.alloc(u8, try formatLen(v));
    errdefer gpa.free(out);
    const used = try format(v, out);
    std.debug.assert(used.len == out.len);
    return out;
}

/// True only if `doc` is byte for byte the canonical receipt of `v`, seal included.
pub fn isCanonical(v: *const Seal, doc: []const u8) FormatError!bool {
    var s: Sink = .{ .to = .{ .compare = doc } };
    try whole(&s, v);
    return !s.differs and s.len == doc.len;
}

test "seal tail length matches the writer" {
    try std.testing.expectEqual(@as(usize, seal_tail_len), ",\"seal\":\"".len + 64 + "\"}".len);
}
