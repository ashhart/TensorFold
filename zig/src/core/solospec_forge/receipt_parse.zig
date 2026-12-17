//! Strict receipt verification: RFC 8259 syntax, exact schema, format versions, invariants, seal, canonical bytes.

const std = @import("std");
const forge = @import("plan.zig");
const receipt = @import("receipt.zig");
const logits = receipt.logits;

const Digest = forge.Digest;
const Seal = receipt.Seal;

pub const Error = error{
    /// The document ends inside a value, or before the closing brace.
    Truncated,
    /// Not RFC 8259 JSON: bad token, raw control character, bad escape, lone surrogate or trailing bytes.
    Malformed,
    InvalidUtf8,
    DuplicateKey,
    UnknownField,
    MissingField,
    /// Valid JSON of the wrong kind; a number that is negative, fractional or has an exponent is not an integer.
    WrongType,
    NumberOutOfRange,
    UnsupportedFormat,
    /// Not exactly 64 lowercase hex digits.
    InvalidDigest,
    /// A value outside its domain: rank, depth, dtype, a zero count, an unbound target or a nonzero divergence.
    InvalidValue,
    /// Fields that contradict each other.
    Inconsistent,
    SealMismatch,
    /// Valid and sealed, but not byte for byte the canonical encoding.
    NonCanonical,
    /// The receipt does not describe this plan, or the plan itself does not hold.
    PlanMismatch,
    /// The caller's name buffer is too small; `doc.len` bytes always suffice.
    NoSpaceLeft,
};

/// The refusal, the object and key it concerns, and the byte offset where reading stopped.
pub const Where = struct {
    err: Error,
    object: []const u8 = "",
    key: []const u8 = "",
    at: usize = 0,
};

const Obj = enum { root, target, plan, adapter, exactness, logits, acceptance, speed };

fn keysOf(comptime o: Obj) []const []const u8 {
    return switch (o) {
        .root => &.{ "format", "target", "plan", "adapter", "exactness", "acceptance", "speed", "seal" },
        .target => &.{ "name", "weight_sha256" },
        .plan => &.{ "format", "sha256" },
        .adapter => &.{ "name", "sha256", "bytes", "rank", "draft_depth", "params" },
        .exactness => &.{ "tokens", "divergent_tokens", "stream_sha256", "logits" },
        .logits => &.{ "dtype", "rows", "vocab", "bytes", "divergent_bits", "sha256" },
        .acceptance => &.{ "rounds", "mean_len_milli", "floor_milli" },
        .speed => &.{ "baseline_tok_s_milli", "candidate_tok_s_milli", "speedup_milli" },
    };
}

/// What the document states, before any semantic check.
const Doc = struct {
    seal: Seal = undefined,
    format: []const u8 = "",
    plan_format: []const u8 = "",
    dtype: []const u8 = "",
    divergent_tokens: u64 = 0,
    divergent_bits: u64 = 0,
    digest: Digest = undefined,
};

const Kind = enum { object, string, number, other };

const Reader = struct {
    src: []const u8,
    pos: usize = 0,
    names: []u8,
    used: usize = 0,
    where: ?*Where,
    obj: []const u8 = "root",
    key: []const u8 = "",

    fn fail(r: *Reader, err: Error) Error {
        if (r.where) |w| w.* = .{ .err = err, .object = r.obj, .key = r.key, .at = r.pos };
        return err;
    }

    fn skipSpace(r: *Reader) void {
        while (r.pos < r.src.len and std.mem.indexOfScalar(u8, " \t\n\r", r.src[r.pos]) != null) r.pos += 1;
    }

    fn peek(r: *Reader) Error!u8 {
        r.skipSpace();
        if (r.pos >= r.src.len) return r.fail(error.Truncated);
        return r.src[r.pos];
    }

    fn eat(r: *Reader, c: u8) Error!void {
        if (try r.peek() != c) return r.fail(error.Malformed);
        r.pos += 1;
    }

    fn byte(r: *Reader) Error!u8 {
        if (r.pos >= r.src.len) return r.fail(error.Truncated);
        r.pos += 1;
        return r.src[r.pos - 1];
    }

    fn kind(r: *Reader, want: Kind) Error!void {
        const got: Kind = switch (try r.peek()) {
            '{' => .object,
            '"' => .string,
            '-', '0'...'9' => .number,
            '[' => .other,
            't', 'f', 'n' => |c| blk: {
                const lit: []const u8 = if (c == 't') "true" else if (c == 'f') "false" else "null";
                const rest = r.src[r.pos..];
                if (rest.len < lit.len and std.mem.startsWith(u8, lit, rest)) return r.fail(error.Truncated);
                if (!std.mem.startsWith(u8, rest, lit)) return r.fail(error.Malformed);
                break :blk .other;
            },
            else => return r.fail(error.Malformed),
        };
        if (got != want) return r.fail(error.WrongType);
    }

    fn hex4(r: *Reader) Error!u16 {
        var v: u16 = 0;
        for (0..4) |_| {
            const d = std.fmt.charToDigit(try r.byte(), 16) catch return r.fail(error.Malformed);
            v = v * 16 + d;
        }
        return v;
    }

    /// Decodes one string into `out`; `long` is set if it did not fit, and decoding still runs to its end.
    fn stringInto(r: *Reader, out: []u8, long: *bool) Error!usize {
        try r.kind(.string);
        r.pos += 1;
        var n: usize = 0;
        long.* = false;
        while (true) {
            var c = try r.byte();
            var tmp: [4]u8 = undefined;
            var piece: []const u8 = std.mem.asBytes(&c);
            if (c == '"') break;
            if (c < 0x20) return r.fail(error.Malformed);
            if (c == '\\') {
                c = try r.byte();
                const short: ?u8 = switch (c) {
                    '"', '\\', '/' => c,
                    'b' => 0x08,
                    'f' => 0x0c,
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    'u' => null,
                    else => return r.fail(error.Malformed),
                };
                if (short) |s| tmp[0] = s;
                piece = tmp[0..1];
                if (short == null) {
                    var cp: u21 = try r.hex4();
                    if (cp >= 0xdc00 and cp <= 0xdfff) return r.fail(error.Malformed);
                    if (cp >= 0xd800 and cp <= 0xdbff) {
                        if (try r.byte() != '\\' or try r.byte() != 'u') return r.fail(error.Malformed);
                        const lo = try r.hex4();
                        if (lo < 0xdc00 or lo > 0xdfff) return r.fail(error.Malformed);
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                    }
                    piece = tmp[0 .. std.unicode.utf8Encode(cp, &tmp) catch unreachable];
                }
            }
            if (long.* or out.len - n < piece.len) long.* = true else @memcpy(out[n..][0..piece.len], piece);
            n += piece.len;
        }
        if (!long.* and !std.unicode.utf8ValidateSlice(out[0..n])) return r.fail(error.InvalidUtf8);
        return n;
    }

    fn string(r: *Reader) Error![]const u8 {
        var long = false;
        const n = try r.stringInto(r.names[r.used..], &long);
        if (long) return r.fail(error.NoSpaceLeft);
        const out = r.names[r.used..][0..n];
        r.used += n;
        return out;
    }

    fn digest(r: *Reader) Error!Digest {
        const s = try r.string();
        var d: Digest = undefined;
        if (s.len != 64) return r.fail(error.InvalidDigest);
        for (s) |c| if (!std.ascii.isDigit(c) and (c < 'a' or c > 'f')) return r.fail(error.InvalidDigest);
        _ = std.fmt.hexToBytes(&d, s) catch unreachable;
        return d;
    }

    fn digits(r: *Reader) Error!usize {
        const start = r.pos;
        while (r.pos < r.src.len and std.ascii.isDigit(r.src[r.pos])) r.pos += 1;
        if (r.pos == r.src.len) return r.fail(error.Truncated);
        if (r.pos == start) return r.fail(error.Malformed);
        return r.pos - start;
    }

    /// RFC 8259 number grammar; only a plain unsigned integer that fits u64 is accepted.
    fn int(r: *Reader) Error!u64 {
        try r.kind(.number);
        const start = r.pos;
        const neg = r.src[r.pos] == '-';
        if (neg) r.pos += 1;
        if (r.pos == r.src.len) return r.fail(error.Truncated);
        if (r.src[r.pos] == '0') r.pos += 1 else _ = try r.digits();
        const whole_end = r.pos;
        if (r.pos < r.src.len and r.src[r.pos] == '.') {
            r.pos += 1;
            _ = try r.digits();
        }
        if (r.pos < r.src.len and (r.src[r.pos] == 'e' or r.src[r.pos] == 'E')) {
            r.pos += 1;
            if (r.pos < r.src.len and (r.src[r.pos] == '+' or r.src[r.pos] == '-')) r.pos += 1;
            _ = try r.digits();
        }
        if (neg or r.pos != whole_end) return r.fail(error.WrongType);
        return std.fmt.parseInt(u64, r.src[start..whole_end], 10) catch r.fail(error.NumberOutOfRange);
    }

    fn object(r: *Reader, d: *Doc, comptime o: Obj) Error!void {
        const keys = comptime keysOf(o);
        try r.kind(.object);
        r.pos += 1;
        var seen: [keys.len]bool = @splat(false);
        var more = try r.peek() != '}';
        while (more) {
            r.obj = @tagName(o);
            r.key = "";
            if (try r.peek() != '"') return r.fail(error.Malformed);
            var buf: [24]u8 = undefined;
            var long = false;
            const name = buf[0..@min(buf.len, try r.stringInto(&buf, &long))];
            const i = for (keys, 0..) |k, j| {
                if (!long and std.mem.eql(u8, k, name)) break j;
            } else return r.fail(error.UnknownField);
            r.key = keys[i];
            if (seen[i]) return r.fail(error.DuplicateKey);
            seen[i] = true;
            try r.eat(':');
            try r.value(d, o, i);
            r.obj = @tagName(o);
            r.key = keys[i];
            more = try r.peek() != '}';
            if (more) try r.eat(',');
        }
        r.pos += 1;
        for (seen, keys) |s, k| if (!s) {
            r.key = k;
            return r.fail(error.MissingField);
        };
    }

    fn value(r: *Reader, d: *Doc, comptime o: Obj, i: usize) Error!void {
        const v = &d.seal;
        switch (o) {
            .root => switch (i) {
                0 => d.format = try r.string(),
                1 => try r.object(d, .target),
                2 => try r.object(d, .plan),
                3 => try r.object(d, .adapter),
                4 => try r.object(d, .exactness),
                5 => try r.object(d, .acceptance),
                6 => try r.object(d, .speed),
                else => d.digest = try r.digest(),
            },
            .target => switch (i) {
                0 => v.model_name = try r.string(),
                else => v.weight_sha256 = try r.digest(),
            },
            .plan => switch (i) {
                0 => d.plan_format = try r.string(),
                else => v.plan_sha256 = try r.digest(),
            },
            .adapter => switch (i) {
                0 => v.adapter_name = try r.string(),
                1 => v.adapter_sha256 = try r.digest(),
                2 => v.adapter_bytes = try r.int(),
                3 => v.rank = std.math.cast(u16, try r.int()) orelse return r.fail(error.NumberOutOfRange),
                4 => v.draft_depth = std.math.cast(u8, try r.int()) orelse return r.fail(error.NumberOutOfRange),
                else => v.params = try r.int(),
            },
            .exactness => switch (i) {
                0 => v.tokens = try r.int(),
                1 => d.divergent_tokens = try r.int(),
                2 => v.stream_sha256 = try r.digest(),
                else => try r.object(d, .logits),
            },
            .logits => switch (i) {
                0 => d.dtype = try r.string(),
                1 => v.logit_rows = try r.int(),
                2 => v.logit_vocab = try r.int(),
                3 => v.logit_bytes = try r.int(),
                4 => d.divergent_bits = try r.int(),
                else => v.logit_sha256 = try r.digest(),
            },
            .acceptance => switch (i) {
                0 => v.rounds = try r.int(),
                1 => v.mean_len_milli = try r.int(),
                else => v.floor_milli = std.math.cast(u32, try r.int()) orelse
                    return r.fail(error.NumberOutOfRange),
            },
            .speed => switch (i) {
                0 => v.baseline_tok_s_milli = try r.int(),
                1 => v.candidate_tok_s_milli = try r.int(),
                else => v.speedup_milli = try r.int(),
            },
        }
    }

    fn at(r: *Reader, comptime o: Obj, comptime key: []const u8, err: Error) Error {
        r.obj = @tagName(o);
        r.key = key;
        return r.fail(err);
    }
};

/// Domain and cross-field rules every sealed receipt obeys, the ones `receipt.verify` enforces before it seals.
fn invariants(r: *Reader, d: *const Doc) Error!void {
    const v = &d.seal;
    if (std.mem.allEqual(u8, &v.weight_sha256, 0)) return r.at(.target, "weight_sha256", error.InvalidValue);
    if (v.adapter_bytes == 0) return r.at(.adapter, "bytes", error.InvalidValue);
    if (v.rank < forge.min_rank or v.rank > forge.max_rank) return r.at(.adapter, "rank", error.InvalidValue);
    if (v.draft_depth < forge.min_draft_depth or v.draft_depth > forge.max_draft_depth)
        return r.at(.adapter, "draft_depth", error.InvalidValue);
    if (v.params == 0) return r.at(.adapter, "params", error.InvalidValue);
    if (v.tokens == 0) return r.at(.exactness, "tokens", error.InvalidValue);
    if (v.logit_vocab == 0) return r.at(.logits, "vocab", error.InvalidValue);
    if (v.logit_rows != v.tokens) return r.at(.logits, "rows", error.Inconsistent);
    const cells = @as(u128, v.logit_rows) * v.logit_vocab;
    const size = std.math.mul(u128, cells, logits.dtypeBytes(v.logit_dtype)) catch std.math.maxInt(u128);
    if (size != v.logit_bytes) return r.at(.logits, "bytes", error.Inconsistent);
    if (v.rounds == 0) return r.at(.acceptance, "rounds", error.InvalidValue);
    if (v.floor_milli <= 1000) return r.at(.acceptance, "floor_milli", error.InvalidValue);
    if (v.rounds > v.tokens or @as(u128, v.rounds) * (@as(u64, v.draft_depth) + 1) < v.tokens)
        return r.at(.acceptance, "rounds", error.Inconsistent);
    if (v.mean_len_milli != @as(u128, v.tokens) * 1000 / v.rounds)
        return r.at(.acceptance, "mean_len_milli", error.Inconsistent);
    if (v.mean_len_milli < v.floor_milli) return r.at(.acceptance, "floor_milli", error.Inconsistent);
    const b: u136 = v.baseline_tok_s_milli;
    const c: u136 = v.candidate_tok_s_milli;
    const s: u136 = v.speedup_milli;
    if (c < b) return r.at(.speed, "candidate_tok_s_milli", error.Inconsistent);
    // Each value is a floor of an exact rate: s <= 1000 C/B < 1000 (c+1)/b and s + 1 > 1000 C/B > 1000 c/(b+1).
    if (s < 1000 or s * b >= 1000 * (c + 1) or (s + 1) * (b + 1) <= 1000 * c)
        return r.at(.speed, "speedup_milli", error.Inconsistent);
}

/// The sealed receipt `doc` states, or the first refusal; decoded names are stored in `names`.
pub fn parse(doc: []const u8, names: []u8, where: ?*Where) Error!Seal {
    var r: Reader = .{ .src = doc, .names = names, .where = where };
    var d: Doc = .{};
    try r.object(&d, .root);
    r.obj = "root";
    r.key = "";
    r.skipSpace();
    if (r.pos != doc.len) return r.fail(error.Malformed);
    if (!std.mem.eql(u8, d.format, receipt.format_name)) return r.at(.root, "format", error.UnsupportedFormat);
    if (!std.mem.eql(u8, d.plan_format, forge.plan_format)) return r.at(.plan, "format", error.UnsupportedFormat);
    d.seal.logit_dtype = logits.parseDtype(d.dtype) orelse return r.at(.logits, "dtype", error.InvalidValue);
    if (d.divergent_tokens != 0) return r.at(.exactness, "divergent_tokens", error.InvalidValue);
    if (d.divergent_bits != 0) return r.at(.logits, "divergent_bits", error.InvalidValue);
    const want = receipt.sealDigest(&d.seal) catch return r.at(.root, "seal", error.SealMismatch);
    if (!std.mem.eql(u8, &want, &d.digest)) return r.at(.root, "seal", error.SealMismatch);
    try invariants(&r, &d);
    const canonical = receipt.isCanonical(&d.seal, doc) catch false;
    if (!canonical) return r.at(.root, "", error.NonCanonical);
    return d.seal;
}

/// `parse`, then the plan must hold and match the stated digest, target, size, rank, depth, params and vocab.
pub fn check(doc: []const u8, p: *const forge.Plan, names: []u8, where: ?*Where) Error!Seal {
    var r: Reader = .{ .src = doc, .names = names, .where = where };
    forge.checkPlan(p) catch return r.at(.plan, "sha256", error.PlanMismatch);
    const v = try parse(doc, names, where);
    if (!std.mem.eql(u8, &v.plan_sha256, &p.digest)) return r.at(.plan, "sha256", error.PlanMismatch);
    const g = p.request.geometry;
    if (!std.mem.eql(u8, &v.weight_sha256, &g.target_weight_sha256))
        return r.at(.target, "weight_sha256", error.PlanMismatch);
    if (v.adapter_bytes != p.artifact_bytes) return r.at(.adapter, "bytes", error.PlanMismatch);
    if (v.rank != p.request.adapter_rank) return r.at(.adapter, "rank", error.PlanMismatch);
    if (v.draft_depth != p.request.draft_depth) return r.at(.adapter, "draft_depth", error.PlanMismatch);
    if (v.params != p.params) return r.at(.adapter, "params", error.PlanMismatch);
    if (v.logit_vocab != g.vocab_size) return r.at(.logits, "vocab", error.PlanMismatch);
    return v;
}
