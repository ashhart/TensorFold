//! FITQ 1.0 tensor records: the view a loader reads, and the refusal rules of one record (SPEC §3.4, §4.3, §5).

const std = @import("std");
const st = @import("safetensors.zig");
const json = @import("fitq_json.zig");
const codes = @import("fitq_codes.zig");
const codes2 = @import("fitq2_codes.zig");

pub const Code = codes.Code;
pub const Code2 = codes2.Code;
pub const DType = st.DType;
pub const max_rank = st.max_rank;
/// Upper bound on any single tensor dimension (generous for any real tensor; prevents hostile overflow).
pub const max_dim: u64 = 1 << 40;

/// Every way a file breaks SPEC §3.4; `Why` names the field.
pub const Refusal = error{
    BadMagic,
    BadContainerVersion,
    BadHeaderLength,
    BadHeaderPadding,
    HeaderNotCanonical,
    DuplicateKey,
    BadTopLevel,
    BadFormatName,
    BadVersion,
    EmptyTensors,
    BadFieldType,
    UnknownKind,
    BadRecordKeys,
    UnknownRecordKey,
    UnknownCode,
    BadCode,
    UnknownDType,
    BadShape,
    UnsupportedRank,
    BadCodeConstant,
    BadUnit,
    BadRotation,
    BadSignIn,
    BadSigns,
    BadParts,
    UnknownPart,
    BadPartSize,
    BadLayout,
    NonZeroGap,
    TrailingBytes,
    BadRowScale,
    BadSignBits,
    BadPadBits,
    BadBool,
    BadNames,
    MissingIntegrity,
    BadTensorHashes,
    TensorHashMismatch,
    BadSizes,
    WeightsMismatch,
    SignatureMismatch,
};

/// The field a refusal is about and why, filled when the caller passes one (else the reader logs it).
pub const Why = struct {
    buf: [320]u8 = undefined,
    len: usize = 0,

    pub fn text(self: *const Why) []const u8 {
        return self.buf[0..self.len];
    }
};

/// Records `field: why` in `why` (or logs it when there is none) and returns `err`.
pub fn refuse(why: ?*Why, err: Refusal, comptime fmt: []const u8, args: anytype) Refusal {
    if (why) |w| {
        w.len = if (std.fmt.bufPrint(&w.buf, fmt, args)) |t| t.len else |_| w.buf.len;
    } else std.log.err("FITQ file refused: " ++ fmt, args);
    return err;
}

pub const Kind = enum {
    @"packed",
    plain8,
    int8row,
    packedrow,
    exact,
    signs,

    pub fn parse(text: []const u8) ?Kind {
        return std.meta.stringToEnum(Kind, text);
    }

    /// A lookup table whose rows are streams of a code type (SPEC §5.6).
    pub fn codedRows(k: Kind) bool {
        return k == .packedrow;
    }
};

/// One part's place in the payload (offset counted from the payload's start).
pub const PartRef = struct {
    name: []const u8,
    offset: u64,
    nbytes: u64,
};

/// A record's parts as slices of the mapped file; a part the kind does not have is empty.
pub const Parts = struct {
    streams: []const u8 = &.{},
    s_row: []const u8 = &.{},
    out_signs: []const u8 = &.{},
    u8: []const u8 = &.{},
    scale: []const u8 = &.{},
    data: []const u8 = &.{},
    bits: []const u8 = &.{},
};

/// One tensor record, checked; names and slices live as long as the file.
pub const Record = struct {
    name: []const u8,
    kind: Kind,
    layer: i64,
    role: []const u8,
    rank: u8,
    shape: [max_rank]usize,
    /// packed, packedrow
    code: ?Code = null,
    /// FITQ 2.0 packed code (`fq0p5`..`fq6`); null for FITQ 1.0 records and non-packed kinds.
    code2: ?Code2 = null,
    /// True when `parts.s_row` stores FP32 scales (FITQ 2.0); false for FITQ 1.0 FP16 scales.
    s_row_f32: bool = false,
    /// True when `parts.streams` uses FITQ 2.0 input-major `[K/16, N/16, W]` tile order.
    input_major: bool = false,
    unit: f64 = 0,
    effort: []const u8 = "",
    /// packed, plain8 (1 = no rotation on that side)
    rot_in: usize = 1,
    rot_out: usize = 1,
    sign_in: ?[]const u8 = null,
    /// exact
    dtype: ?DType = null,
    /// signs
    n: usize = 0,
    block: usize = 0,
    parts: Parts = .{},
    /// In part-name order (the payload's order).
    refs: []const PartRef = &.{},

    pub fn dim(r: Record, i: usize) usize {
        return if (i < r.rank) r.shape[i] else 1;
    }

    pub fn numel(r: Record) usize {
        var n: usize = 1;
        for (r.shape[0..r.rank]) |d| n *= d;
        return n;
    }

    /// The unit as fp32 (SPEC §6.7; exact by the record's check).
    pub fn unit32(r: Record) f32 {
        return @floatCast(r.unit);
    }

    /// True for FITQ 2.0 records (FP32 row scales, input-major tiles, or a FITQ 2.0 packed code).
    pub fn isFitq2(r: Record) bool {
        return r.s_row_f32 or r.input_major or r.code2 != null;
    }

    /// An `exact` record as an ordinary tensor (null for every other kind).
    pub fn tensor(r: Record) ?st.Tensor {
        if (r.kind != .exact) return null;
        return .{ .dtype = r.dtype.?, .rank = r.rank, .shape = r.shape, .bytes = r.parts.data };
    }
};

/// The `exact` dtypes of SPEC §5.4 (F8_E8M0 is a safetensors dtype FITQ does not have).
pub fn exactDType(text: []const u8) ?DType {
    if (std.mem.eql(u8, text, "F8_E8M0")) return null;
    return DType.parse(text);
}

const common = [_][]const u8{ "kind", "layer", "parts", "role", "shape" };

/// The keys of a kind besides the common ones, sorted.
fn kindKeys(k: Kind) []const []const u8 {
    return switch (k) {
        .@"packed" => &.{ "L", "V", "centre", "code", "effort", "kS", "rot_in", "rot_out", "sign_in", "unit" },
        .plain8 => &.{ "rot_in", "rot_out", "sign_in" },
        .int8row => &.{},
        .packedrow => &.{ "L", "V", "centre", "code", "effort", "kS", "unit" },
        .exact => &.{"dtype"},
        .signs => &.{ "block", "n" },
    };
}

fn wanted(k: Kind, key: []const u8) bool {
    for (common) |c| if (std.mem.eql(u8, c, key)) return true;
    for (kindKeys(k)) |c| if (std.mem.eql(u8, c, key)) return true;
    return false;
}

fn pow2Dividing(b: u64, n: u64) bool {
    return b >= 1 and std.math.isPowerOfTwo(b) and n % b == 0;
}

/// Checks record `name` against every rule needing no payload byte (`tensors` resolves `sign_in`).
pub fn record(arena: std.mem.Allocator, name: []const u8, node: json.Node, tensors: json.Node, why: ?*Why) !Record {
    const members = node.object() orelse return refuse(why, error.BadFieldType, "tensors['{s}']: record is not an object", .{name});
    const kind_text = (node.get("kind") orelse return refuse(why, error.BadRecordKeys, "tensors['{s}']: key kind missing", .{name})).string() orelse
        return refuse(why, error.BadFieldType, "tensors['{s}'].kind: not a string", .{name});
    const kind = Kind.parse(kind_text) orelse return refuse(why, error.UnknownKind, "tensors['{s}'].kind: unknown kind '{s}'", .{ name, kind_text });
    for (members) |m| if (!wanted(kind, m.key)) return refuse(why, error.UnknownRecordKey, "tensors['{s}']: key {s} is not a {t} key", .{ name, m.key, kind });
    for (common) |c| if (node.get(c) == null) return refuse(why, error.BadRecordKeys, "tensors['{s}']: key {s} missing", .{ name, c });
    for (kindKeys(kind)) |c| if (node.get(c) == null) return refuse(why, error.BadRecordKeys, "tensors['{s}']: key {s} missing", .{ name, c });

    var r: Record = .{ .name = name, .kind = kind, .layer = 0, .role = "", .rank = 0, .shape = @splat(1) };
    r.layer = node.get("layer").?.int() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].layer: not an integer", .{name});
    r.role = node.get("role").?.string() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].role: not a string", .{name});
    try parseShape(&r, node, why);
    const parts = node.get("parts").?;
    if (parts.object() == null) return refuse(why, error.BadFieldType, "tensors['{s}'].parts: not an object", .{name});
    for (parts.object().?) |p| {
        const ok = p.node.v == .array and p.node.v.array.len == 2 and p.node.v.array[0].uint() != null and p.node.v.array[1].uint() != null;
        if (!ok) return refuse(why, error.BadFieldType, "tensors['{s}'].parts['{s}']: not [integer, integer]", .{ name, p.key });
    }

    switch (kind) {
        .@"packed", .plain8 => try checkMatrix(&r, node, tensors, why),
        .int8row, .packedrow => {
            if (r.rank != 2 or r.shape[0] < 1 or r.shape[1] < 1)
                return refuse(why, error.BadShape, "tensors['{s}'].shape: not [R, d] with R, d >= 1", .{name});
            if (kind == .packedrow and r.shape[1] % 32 != 0)
                return refuse(why, error.BadShape, "tensors['{s}'].shape: d = {d} is not a multiple of 32", .{ name, r.shape[1] });
        },
        .exact => try checkExact(&r, node, why),
        .signs => try checkSigns(&r, node, why),
    }
    if (kind == .@"packed" or kind.codedRows()) try code(&r, node, why);
    try partSizes(arena, &r, parts, why);
    return r;
}

/// Parses and bounds-checks a record's `shape` array into `r.rank` and `r.shape`.
pub fn parseShape(r: *Record, node: json.Node, why: ?*Why) Refusal!void {
    const name = r.name;
    const shape = node.get("shape") orelse return refuse(why, error.BadRecordKeys, "tensors['{s}']: key shape missing", .{name});
    if (shape.v != .array) return refuse(why, error.BadFieldType, "tensors['{s}'].shape: not an array", .{name});
    for (shape.v.array) |d| if (d.uint() == null) return refuse(why, error.BadFieldType, "tensors['{s}'].shape: not integers >= 0", .{name});
    if (shape.v.array.len > max_rank) return refuse(why, error.UnsupportedRank, "tensors['{s}'].shape: rank {d} above {d}", .{ name, shape.v.array.len, max_rank });
    r.rank = @intCast(shape.v.array.len);
    for (shape.v.array, 0..) |d, i| {
        const v = d.uint().?;
        if (v > max_dim) return refuse(why, error.BadShape, "tensors['{s}'].shape: dimension {d} exceeds limit {d}", .{ name, v, max_dim });
        r.shape[i] = std.math.cast(usize, v) orelse
            return refuse(why, error.BadShape, "tensors['{s}'].shape: a dimension too large", .{name});
    }
}

/// Validates an `exact` record's `dtype` and non-empty overflow-safe shape.
pub fn checkExact(r: *Record, node: json.Node, why: ?*Why) Refusal!void {
    const name = r.name;
    const t = (node.get("dtype") orelse return refuse(why, error.BadRecordKeys, "tensors['{s}']: key dtype missing", .{name})).string() orelse
        return refuse(why, error.BadFieldType, "tensors['{s}'].dtype: not a string", .{name});
    r.dtype = exactDType(t) orelse return refuse(why, error.UnknownDType, "tensors['{s}'].dtype: unknown dtype '{s}'", .{ name, t });
    var elems: u64 = 1;
    for (r.shape[0..r.rank]) |d| {
        if (d == 0) return refuse(why, error.BadShape, "tensors['{s}'].shape: no element", .{name});
        elems = std.math.mul(u64, elems, d) catch
            return refuse(why, error.BadShape, "tensors['{s}'].shape: element count overflows", .{name});
    }
}

/// Validates a `signs` record's `n` and `block` against its 1D shape.
pub fn checkSigns(r: *Record, node: json.Node, why: ?*Why) Refusal!void {
    const name = r.name;
    const n = (node.get("n") orelse return refuse(why, error.BadRecordKeys, "tensors['{s}']: key n missing", .{name})).uint() orelse
        return refuse(why, error.BadFieldType, "tensors['{s}'].n: not an integer >= 0", .{name});
    const b = (node.get("block") orelse return refuse(why, error.BadRecordKeys, "tensors['{s}']: key block missing", .{name})).uint() orelse
        return refuse(why, error.BadFieldType, "tensors['{s}'].block: not an integer >= 0", .{name});
    if (r.rank != 1 or n != r.shape[0] or n < 1) return refuse(why, error.BadSigns, "tensors['{s}'].n: {d} is < 1 or differs from shape[0]", .{ name, n });
    if (!pow2Dividing(b, n)) return refuse(why, error.BadSigns, "tensors['{s}'].block: {d} is not a power of two dividing {d}", .{ name, b, n });
    r.n = @intCast(n);
    r.block = @intCast(b);
}

/// Validates a `packed` or `plain8` matrix record's `[N, K]` shape, `rot_in`, `rot_out`, and `sign_in`.
pub fn checkMatrix(r: *Record, node: json.Node, tensors: json.Node, why: ?*Why) Refusal!void {
    const name = r.name;
    if (r.rank != 2 or r.shape[0] < 16 or r.shape[1] < 16 or r.shape[0] % 16 != 0 or r.shape[1] % 16 != 0)
        return refuse(why, error.BadShape, "tensors['{s}'].shape: not [N, K] with N, K positive multiples of 16", .{name});
    const n = r.shape[0];
    const k = r.shape[1];
    const rot_in = (node.get("rot_in") orelse return refuse(why, error.BadRecordKeys, "tensors['{s}']: key rot_in missing", .{name})).uint() orelse
        return refuse(why, error.BadFieldType, "tensors['{s}'].rot_in: not an integer >= 0", .{name});
    const rot_out = (node.get("rot_out") orelse return refuse(why, error.BadRecordKeys, "tensors['{s}']: key rot_out missing", .{name})).uint() orelse
        return refuse(why, error.BadFieldType, "tensors['{s}'].rot_out: not an integer >= 0", .{name});
    if (!pow2Dividing(rot_in, k)) return refuse(why, error.BadRotation, "tensors['{s}'].rot_in: {d} is not a power of two dividing {d}", .{ name, rot_in, k });
    if (!pow2Dividing(rot_out, n)) return refuse(why, error.BadRotation, "tensors['{s}'].rot_out: {d} is not a power of two dividing {d}", .{ name, rot_out, n });
    r.rot_in = @intCast(rot_in);
    r.rot_out = @intCast(rot_out);
    const si = node.get("sign_in") orelse return refuse(why, error.BadRecordKeys, "tensors['{s}']: key sign_in missing", .{name});
    switch (si.v) {
        .null => if (rot_in != 1) return refuse(why, error.BadSignIn, "tensors['{s}'].sign_in: null with rot_in = {d}", .{ name, rot_in }),
        .string => |s| {
            if (rot_in == 1) return refuse(why, error.BadSignIn, "tensors['{s}'].sign_in: '{s}' with rot_in = 1", .{ name, s });
            const rec = tensors.get(s) orelse return refuse(why, error.BadSignIn, "tensors['{s}'].sign_in: '{s}' names no signs record", .{ name, s });
            const kind = if (rec.get("kind")) |kn| kn.string() orelse "" else "";
            if (!std.mem.eql(u8, kind, "signs")) return refuse(why, error.BadSignIn, "tensors['{s}'].sign_in: '{s}' names no signs record", .{ name, s });
            const sn = if (rec.get("n")) |x| x.uint() else null;
            const sb = if (rec.get("block")) |x| x.uint() else null;
            if (sn != k or sb != rot_in)
                return refuse(why, error.BadSignIn, "tensors['{s}'].sign_in: '{s}' does not have n = {d}, block = {d}", .{ name, s, k, rot_in });
            r.sign_in = s;
        },
        else => return refuse(why, error.BadFieldType, "tensors['{s}'].sign_in: not a string or null", .{name}),
    }
}

fn code(r: *Record, node: json.Node, why: ?*Why) Refusal!void {
    const name = r.name;
    const text = node.get("code").?.string() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].code: not a string", .{name});
    const c = Code.parse(text) orelse return refuse(why, error.UnknownCode, "tensors['{s}'].code: unknown code type '{s}'", .{ name, text });
    const s = c.spec();
    r.code = c;
    r.effort = node.get("effort").?.string() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].effort: not a string", .{name});
    const consts = [_]struct { []const u8, u64 }{ .{ "L", s.L }, .{ "kS", s.kS }, .{ "V", s.V } };
    for (consts) |kv| {
        const v = node.get(kv[0]).?.uint() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].{s}: not an integer >= 0", .{ name, kv[0] });
        if (v != kv[1]) return refuse(why, error.BadCodeConstant, "tensors['{s}'].{s}: {d} != {s} constant {d}", .{ name, kv[0], v, c.name(), kv[1] });
    }
    const centre = node.get("centre").?.real() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].centre: not a real", .{name});
    if (centre != s.centre()) return refuse(why, error.BadCodeConstant, "tensors['{s}'].centre: {d} != {s} constant {d}", .{ name, centre, c.name(), s.centre() });
    const unit = node.get("unit").?.real() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].unit: not a real", .{name});
    if (!(unit > 0) or !std.math.isFinite(unit)) return refuse(why, error.BadUnit, "tensors['{s}'].unit: {d} is not finite and positive", .{ name, unit });
    if (@as(f64, @as(f32, @floatCast(unit))) != unit)
        return refuse(why, error.BadUnit, "tensors['{s}'].unit: {d} is not exactly an fp32 value ({s})", .{ name, unit, c.name() });
    r.unit = unit;
}

/// The size SPEC §5 gives each of the record's parts, in part-name order (offsets 0); null on overflow.
pub fn expectedParts(r: *const Record, out: *[3]PartRef) ?[]PartRef {
    const n: u64 = r.shape[0];
    const m = std.math.mul;
    const a = std.math.add;
    const signs4 = m(u64, 4, (a(u64, n, 31) catch return null) / 32) catch return null;
    var list: [3]PartRef = undefined;
    var len: usize = 0;
    switch (r.kind) {
        .@"packed", .plain8 => {
            const k: u64 = r.shape[1];
            if (r.rot_out > 1) {
                list[len] = .{ .name = "out_signs", .offset = 0, .nbytes = signs4 };
                len += 1;
            }
            const srow_bytes: u64 = if (r.s_row_f32) 4 else 2;
            list[len] = .{ .name = "s_row", .offset = 0, .nbytes = m(u64, srow_bytes, n) catch return null };
            len += 1;
            list[len] = switch (r.kind) {
                .@"packed" => blk: {
                    const tiles = m(u64, n / 16, k / 16) catch return null;
                    const w: u64 = if (r.code2) |c2| c2.spec().W else r.code.?.spec().W;
                    break :blk .{ .name = "streams", .offset = 0, .nbytes = m(u64, tiles, w * 4) catch return null };
                },
                else => .{ .name = "u8", .offset = 0, .nbytes = m(u64, n, k) catch return null },
            };
            len += 1;
        },
        .int8row, .packedrow => {
            const d: u64 = r.shape[1];
            const rd = m(u64, n, d) catch return null;
            list[0] = .{ .name = "scale", .offset = 0, .nbytes = m(u64, n, 2) catch return null };
            list[1] = switch (r.kind) {
                .int8row => .{ .name = "u8", .offset = 0, .nbytes = rd },
                else => blk: {
                    const rw: u64 = codes.rowWords(r.code.?, r.shape[1]);
                    const rb = m(u64, 4, rw) catch return null;
                    break :blk .{ .name = "streams", .offset = 0, .nbytes = m(u64, n, rb) catch return null };
                },
            };
            len = 2;
        },
        .exact => {
            var b: u64 = r.dtype.?.size();
            for (r.shape[0..r.rank]) |d| b = m(u64, b, d) catch return null;
            list[0] = .{ .name = "data", .offset = 0, .nbytes = b };
            len = 1;
        },
        .signs => {
            list[0] = .{ .name = "bits", .offset = 0, .nbytes = signs4 };
            len = 1;
        },
    }
    out.* = list;
    return out[0..len];
}

fn partSizes(arena: std.mem.Allocator, r: *Record, parts: json.Node, why: ?*Why) !void {
    var buf: [3]PartRef = undefined;
    const want = expectedParts(r, &buf) orelse return refuse(why, error.BadShape, "tensors['{s}'].shape: the size overflows", .{r.name});
    const have = parts.object().?;
    for (want) |w| if (parts.get(w.name) == null) return refuse(why, error.BadParts, "tensors['{s}'].parts: part {s} missing", .{ r.name, w.name });
    if (have.len != want.len) for (have) |h| {
        for (want) |w| {
            if (std.mem.eql(u8, w.name, h.key)) break;
        } else return refuse(why, error.UnknownPart, "tensors['{s}'].parts: part {s} is not a {t} part", .{ r.name, h.key, r.kind });
    };
    const refs = try arena.alloc(PartRef, want.len);
    for (want, refs, have) |w, *ref, h| {
        const nb = h.node.v.array[1].uint().?;
        if (nb != w.nbytes) return refuse(why, error.BadPartSize, "tensors['{s}'].parts['{s}']: nbytes {d} != {d}", .{ r.name, w.name, nb, w.nbytes });
        ref.* = .{ .name = w.name, .offset = h.node.v.array[0].uint().?, .nbytes = nb };
    }
    r.refs = refs;
}

/// Whether `record` refused an unknown extension record (SPEC §4.3: skipped, refused when needed).
pub fn skippable(err: anyerror) bool {
    return switch (err) {
        error.UnknownKind, error.UnknownCode, error.UnknownDType, error.UnknownRecordKey, error.UnknownPart => true,
        else => false,
    };
}

/// A record the reader does not know: still laid out and hashed; a loader needing it is refused.
pub const Skipped = struct {
    name: []const u8,
    err: Refusal,
    why: []const u8,
    role: []const u8,
    refs: []const PartRef,
};

/// The refusal of a loader that needs the skipped record `s`, naming it and why.
pub fn needed(why: ?*Why, s: *const Skipped) Refusal {
    return refuse(why, s.err, "{s} (needed)", .{s.why});
}

/// Validates common keys and part spans of a skipped record for layout and hash checks.
pub fn skipped(arena: std.mem.Allocator, name: []const u8, node: json.Node, err: Refusal, reason: []const u8, why: ?*Why) !Skipped {
    for (common) |c| if (node.get(c) == null) return refuse(why, error.BadRecordKeys, "tensors['{s}']: key {s} missing", .{ name, c });
    if (node.get("layer").?.int() == null) return refuse(why, error.BadFieldType, "tensors['{s}'].layer: not an integer", .{name});
    if (node.get("role").?.string() == null) return refuse(why, error.BadFieldType, "tensors['{s}'].role: not a string", .{name});
    const shape = node.get("shape").?;
    if (shape.v != .array) return refuse(why, error.BadFieldType, "tensors['{s}'].shape: not an array", .{name});
    for (shape.v.array) |d| if (d.uint() == null) return refuse(why, error.BadFieldType, "tensors['{s}'].shape: not integers >= 0", .{name});
    const parts = node.get("parts").?.object() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].parts: not an object", .{name});
    const refs = try arena.alloc(PartRef, parts.len);
    for (parts, refs) |p, *ref| {
        const ok = p.node.v == .array and p.node.v.array.len == 2 and p.node.v.array[0].uint() != null and p.node.v.array[1].uint() != null;
        if (!ok) return refuse(why, error.BadFieldType, "tensors['{s}'].parts['{s}']: not [integer, integer]", .{ name, p.key });
        ref.* = .{ .name = p.key, .offset = p.node.v.array[0].uint().?, .nbytes = p.node.v.array[1].uint().? };
    }
    return .{ .name = name, .err = err, .why = try arena.dupe(u8, reason), .role = node.get("role").?.string().?, .refs = refs };
}

/// One header record for file-wide layout, integrity and payload checks, in header order.
pub const Entry = struct {
    name: []const u8,
    role: []const u8,
    refs: []const PartRef,
    record: ?*Record,
};

/// Binds a record's part slices out of the payload after layout checks pass.
pub fn bindParts(r: *Record, payload: []const u8) void {
    for (r.refs) |ref| {
        const s = payload[@intCast(ref.offset)..][0..@intCast(ref.nbytes)];
        const fields = .{ "streams", "s_row", "out_signs", "u8", "scale", "data", "bits" };
        inline for (fields) |f| if (std.mem.eql(u8, ref.name, f)) {
            @field(r.parts, f) = s;
        };
    }
}

/// `meta.partial` of a layer-set file: its decoder layers and whether it holds the ends.
pub const Partial = struct {
    layers: []const usize,
    ends: bool,

    pub fn has(p: Partial, layer: usize) bool {
        return std.mem.indexOfScalar(usize, p.layers, layer) != null;
    }
};

/// `meta.names` MUST be an object of exactly `embedding`, `experts`, `head`, `layers` (non-empty strings).
pub fn checkNames(meta: json.Node, why: ?*Why) Refusal!void {
    const mn = meta.get("names") orelse
        return refuse(why, error.BadNames, "meta.names: missing (requires embedding, experts, head, layers)", .{});
    const members = mn.object() orelse return refuse(why, error.BadNames, "meta.names: not an object", .{});
    const keys = [_][]const u8{ "embedding", "experts", "head", "layers" };
    if (members.len != keys.len)
        return refuse(why, error.BadNames, "meta.names: not exactly embedding, experts, head, layers", .{});
    for (members, keys) |m, k| {
        if (!std.mem.eql(u8, m.key, k))
            return refuse(why, error.BadNames, "meta.names: not exactly embedding, experts, head, layers", .{});
        const v = m.node.string() orelse return refuse(why, error.BadNames, "meta.names.{s}: not a non-empty string", .{k});
        if (v.len == 0) return refuse(why, error.BadNames, "meta.names.{s}: empty string", .{k});
    }
}

/// Parses optional `meta.partial` (`null` or `{layers: [uint+], ends?: bool}`).
pub fn parsePartial(a: std.mem.Allocator, meta: json.Node, why: ?*Why) !?Partial {
    const p = meta.get("partial") orelse return null;
    if (p.v == .null) return null;
    const fields = p.object() orelse return refuse(why, error.BadFieldType, "meta.partial: not null or an object", .{});
    const list = p.get("layers") orelse return refuse(why, error.BadFieldType, "meta.partial.layers: missing", .{});
    const ends = p.get("ends");
    if (fields.len != @as(usize, 1) + @intFromBool(ends != null))
        return refuse(why, error.BadFieldType, "meta.partial: keys other than layers and ends", .{});
    if (ends != null and ends.?.v != .boolean) return refuse(why, error.BadFieldType, "meta.partial.ends: not a boolean", .{});
    if (list.v != .array or list.v.array.len == 0)
        return refuse(why, error.BadFieldType, "meta.partial.layers: not a non-empty array", .{});
    const layers = try a.alloc(usize, list.v.array.len);
    for (list.v.array, layers) |n, *l| {
        l.* = std.math.cast(usize, n.uint() orelse return refuse(why, error.BadFieldType, "meta.partial.layers: not integers", .{})) orelse
            return refuse(why, error.BadFieldType, "meta.partial.layers: not integers", .{});
    }
    return .{ .layers = layers, .ends = if (ends) |e| e.v.boolean else false };
}

fn byName(comptime T: type, items: []const T, name: []const u8) ?*const T {
    var lo: usize = 0;
    var hi = items.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        switch (std.mem.order(u8, items[mid].name, name)) {
            .eq => return &items[mid],
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
    }
    return null;
}

/// A container's records by name (sorted) and skipped unknown records (SPEC §4.3).
pub const Index = struct {
    records: []const Record,
    skipped: []const Skipped = &.{},
    version: u8 = 1,

    pub fn isFitq2(self: Index) bool {
        return self.version == 2;
    }

    pub fn find(self: Index, name: []const u8) ?*const Record {
        return byName(Record, self.records, name);
    }

    pub fn skip(self: Index, name: []const u8) ?*const Skipped {
        return byName(Skipped, self.skipped, name);
    }

    /// The record `name` a loader needs: null when absent; a skipped record is refused naming it and why.
    pub fn lookup(self: Index, name: []const u8, why: ?*Why) Refusal!?*const Record {
        if (self.find(name)) |r| return r;
        if (self.skip(name)) |s| return needed(why, s);
        return null;
    }
};
