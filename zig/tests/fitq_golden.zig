//! FITQ files against `fitq-golden/1` expectations: every enabled decode check is bit-exact (no tolerances).
//! By default only normative rotated/stored hashes are checked; derived original-basis `orig_f32_sha256` (SPEC §7.4)
//! is opt-in via `Options.check_orig` and fails hard on any hash mismatch, with margin/ULP printed as diagnostic only.

const std = @import("std");
const fitq = @import("fitq");
const summary = @import("fitq_summary.zig");

const Io = std.Io;
const Value = std.json.Value;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const format = "fitq-golden/1";

pub const Options = struct {
    /// Opt-in bit-exact check of derived `orig_f32_sha256` / `first16_orig` (off by default per SPEC §7.4).
    check_orig: bool = false,
};

/// The SPEC §5.4 name of an exact dtype.
pub fn dtypeName(d: fitq.Record) []const u8 {
    return switch (d.dtype.?) {
        .bool => "BOOL",
        .u8 => "U8",
        .i8 => "I8",
        .u16 => "U16",
        .i16 => "I16",
        .u32 => "U32",
        .i32 => "I32",
        .u64 => "U64",
        .i64 => "I64",
        .f16 => "F16",
        .bf16 => "BF16",
        .f32 => "F32",
        .f64 => "F64",
        .f8_e4m3 => "F8_E4M3",
        .f8_e5m2 => "F8_E5M2",
        .f8_e8m0 => unreachable,
    };
}

const Class = enum { matrix, table, exact, signs };

fn classOf(k: fitq.Kind) Class {
    return switch (k) {
        .@"packed", .plain8 => .matrix,
        .int8row, .packedrow => .table,
        .exact => .exact,
        .signs => .signs,
    };
}

fn keysOf(c: Class) []const []const u8 {
    return switch (c) {
        .matrix => &.{ "kind", "shape", "rotated_f32_sha256", "first16_rotated", "orig_f32_sha256", "first16_orig", "orig_f32_b64" },
        .table => &.{ "kind", "code", "shape", "values_f32_sha256", "first16" },
        .exact => &.{ "kind", "dtype", "shape", "raw_sha256" },
        .signs => &.{ "kind", "n", "block", "neg_sha256", "first16_neg" },
    };
}

fn hexEq(v: ?Value, d: [32]u8) bool {
    const s = if (v) |x| (if (x == .string) x.string else return false) else return false;
    var buf: [64]u8 = undefined;
    return std.mem.eql(u8, s, std.fmt.bufPrint(&buf, "{x}", .{&d}) catch unreachable);
}

fn int(v: ?Value) ?i64 {
    const x = v orelse return null;
    return if (x == .integer) x.integer else null;
}

fn f32Of(v: Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        .string => |s| if (std.mem.eql(u8, s, "nan")) std.math.nan(f32) else if (std.mem.eql(u8, s, "inf")) std.math.inf(f32) else if (std.mem.eql(u8, s, "-inf")) -std.math.inf(f32) else null,
        else => null,
    };
}

fn firstEq(v: ?Value, got: []const f32) bool {
    const x = v orelse return false;
    if (x != .array or x.array.items.len != got.len) return false;
    for (x.array.items, got) |e, g| {
        const f = f32Of(e) orelse return false;
        if (!(@as(u32, @bitCast(f)) == @as(u32, @bitCast(g)) or (std.math.isNan(f) and std.math.isNan(g)))) return false;
    }
    return true;
}

fn ordered(x: f32) i64 {
    const u: u32 = @bitCast(x);
    const mag: i64 = u & 0x7FFFFFFF;
    return if (u >> 31 != 0) -mag else mag;
}

const Fit = struct {
    margin: f64 = 0,
    ulps: u64 = 0,
    at: usize = 0,
};

fn fitOf(got: []const f32, ref: []const u8, k: usize) Fit {
    var f: Fit = .{};
    var lo: usize = 0;
    while (lo < got.len) : (lo += k) {
        var d: f64 = 0;
        var m: f64 = 0;
        for (got[lo..][0..k], lo..) |g, i| {
            const want: f32 = @bitCast(std.mem.readInt(u32, ref[4 * i ..][0..4], .little));
            if (!std.math.isFinite(want) or !std.math.isFinite(g)) return .{ .margin = std.math.inf(f64), .ulps = std.math.maxInt(u64), .at = i };
            d = @max(d, @abs(@as(f64, g) - want));
            m = @max(m, @abs(@as(f64, want)));
            const u = @abs(ordered(g) - ordered(want));
            if (u > f.ulps) {
                f.ulps = u;
                f.at = i;
            }
        }
        if (m == 0) {
            if (d > 0) f.margin = std.math.inf(f64);
        } else f.margin = @max(f.margin, d / (0x1p-22 * m));
    }
    return f;
}

fn shapeEq(v: ?Value, r: *const fitq.Record) bool {
    const x = v orelse return false;
    if (x != .array or x.array.items.len != r.rank) return false;
    for (x.array.items, r.shape[0..r.rank]) |e, d| if (int(e) != @as(i64, @intCast(d))) return false;
    return true;
}

fn tensor(gpa: std.mem.Allocator, w: *Io.Writer, label: []const u8, file: *const fitq.File, r: *const fitq.Record, e: Value, opts: Options) !usize {
    const c = classOf(r.kind);
    const keys = keysOf(c);
    var bad: std.ArrayList(u8) = .empty;
    defer bad.deinit(gpa);
    if (e != .object or e.object.count() != keys.len) try bad.appendSlice(gpa, " keys");
    if (e == .object) for (keys) |k| if (e.object.get(k) == null) try bad.print(gpa, " missing:{s}", .{k});
    if (bad.items.len > 0) return report(w, label, r.name, bad.items);
    const o = e.object;
    const want_orig = opts.check_orig and c == .matrix;
    var origs: std.ArrayList(f32) = .empty;
    defer origs.deinit(gpa);
    const s = try summary.summarize(gpa, file, r, want_orig, if (want_orig) &origs else null);
    const kind = o.get("kind").?;
    if (kind != .string or !std.mem.eql(u8, kind.string, @tagName(r.kind))) try bad.appendSlice(gpa, " kind");
    if (c != .signs and !shapeEq(o.get("shape"), r)) try bad.appendSlice(gpa, " shape");
    const rot = s.first_rotated[0..s.first];
    switch (c) {
        .matrix => {
            if (!hexEq(o.get("rotated_f32_sha256"), s.rotated)) try bad.appendSlice(gpa, " rotated_f32_sha256");
            if (!firstEq(o.get("first16_rotated"), rot)) try bad.appendSlice(gpa, " first16_rotated");
            if (want_orig) {
                if (!hexEq(o.get("orig_f32_sha256"), s.orig.?)) {
                    const b64 = o.get("orig_f32_b64").?;
                    const text = if (b64 == .string) b64.string else "";
                    const dec = std.base64.standard.Decoder;
                    const size = dec.calcSizeForSlice(text) catch 0;
                    const raw = try gpa.alloc(u8, size);
                    defer gpa.free(raw);
                    const ok_b64 = size == 4 * origs.items.len and (if (dec.decode(raw, text)) true else |_| false);
                    const fit: Fit = if (ok_b64) fitOf(origs.items, raw, r.shape[1]) else .{ .margin = std.math.inf(f64) };
                    const k = r.shape[1];
                    try bad.print(gpa, " orig_f32_sha256 (rowwise margin {e:.2}; most ulps {d} at [{d}, {d}])", .{ fit.margin, fit.ulps, fit.at / k, fit.at % k });
                }
                if (!firstEq(o.get("first16_orig"), s.first_orig[0..s.first])) try bad.appendSlice(gpa, " first16_orig");
            }
        },
        .table => {
            const code = o.get("code").?;
            const same = if (r.code) |cd| code == .string and fitq.Code.parse(code.string) == cd else code == .null;
            if (!same) try bad.appendSlice(gpa, " code");
            if (!hexEq(o.get("values_f32_sha256"), s.rotated)) try bad.appendSlice(gpa, " values_f32_sha256");
            if (!firstEq(o.get("first16"), rot)) try bad.appendSlice(gpa, " first16");
        },
        .exact => {
            const dt = o.get("dtype").?;
            if (dt != .string or !std.mem.eql(u8, dt.string, dtypeName(r.*))) try bad.appendSlice(gpa, " dtype");
            if (!hexEq(o.get("raw_sha256"), s.stored)) try bad.appendSlice(gpa, " raw_sha256");
        },
        .signs => {
            if (int(o.get("n")) != @as(i64, @intCast(r.n))) try bad.appendSlice(gpa, " n");
            if (int(o.get("block")) != @as(i64, @intCast(r.block))) try bad.appendSlice(gpa, " block");
            if (!hexEq(o.get("neg_sha256"), s.stored)) try bad.appendSlice(gpa, " neg_sha256");
            const neg = o.get("first16_neg").?;
            var ok = neg == .array and neg.array.items.len == s.first;
            if (ok) for (neg.array.items, s.first_stored[0..s.first]) |x, g| {
                if (int(x) != g) ok = false;
            };
            if (!ok) try bad.appendSlice(gpa, " first16_neg");
        },
    }
    return report(w, label, r.name, bad.items);
}

fn report(w: *Io.Writer, label: []const u8, name: []const u8, bad: []const u8) !usize {
    if (bad.len == 0) return 0;
    try w.print("FAIL {s} {s}:{s}\n", .{ label, name, bad });
    return 1;
}

/// Checks one `files` entry against the `.fitq` file at `path`; returns failure count.
pub fn entry(gpa: std.mem.Allocator, io: Io, w: *Io.Writer, label: []const u8, ent: Value, path: []const u8) !usize {
    return entryWith(gpa, io, w, label, ent, path, .{});
}

/// Checks one `files` entry against the `.fitq` file at `path` with explicit options; returns failure count.
pub fn entryWith(gpa: std.mem.Allocator, io: Io, w: *Io.Writer, label: []const u8, ent: Value, path: []const u8, opts: Options) !usize {
    var why: fitq.Why = .{};
    var file = fitq.File.open(gpa, io, path, .{ .why = &why, .every = true }) catch |err| {
        try w.print("FAIL {s}: refused ({t}: {s})\n", .{ label, err, why.text() });
        return 1;
    };
    defer file.close(io);
    var bad: usize = 0;
    if (ent != .object) {
        try w.print("FAIL {s}: entry is not an object\n", .{label});
        return 1;
    }
    var it = ent.object.iterator();
    while (it.next()) |kv| {
        const known = [_][]const u8{ "file_sha256", "bytes", "source_files", "tensors" };
        for (known) |k| {
            if (std.mem.eql(u8, k, kv.key_ptr.*)) break;
        } else {
            try w.print("FAIL {s}: unknown entry key {s}\n", .{ label, kv.key_ptr.* });
            bad += 1;
        }
    }
    const whole = file.base.map.memory;
    if (ent.object.get("file_sha256")) |fs| {
        var d: [32]u8 = undefined;
        Sha256.hash(whole, &d, .{});
        if (!hexEq(fs, d)) {
            try w.print("FAIL {s}: file_sha256\n", .{label});
            bad += 1;
        }
    }
    if (ent.object.get("bytes")) |b| if (int(b) != @as(i64, @intCast(whole.len))) {
        try w.print("FAIL {s}: bytes\n", .{label});
        bad += 1;
    };
    const tens = ent.object.get("tensors") orelse Value{ .object = .empty };
    if (tens != .object) return bad + 1;
    var ti = tens.object.iterator();
    while (ti.next()) |kv| {
        const r = file.record(kv.key_ptr.*) orelse {
            try w.print("FAIL {s} {s}: not in the file\n", .{ label, kv.key_ptr.* });
            bad += 1;
            continue;
        };
        bad += try tensor(gpa, w, label, &file, r, kv.value_ptr.*, opts);
    }
    try w.print("{s} {s}: {d} tensors checked of {d}, {d} failing\n", .{ if (bad == 0) "OK  " else "FAIL", label, tens.object.count(), file.records().len, bad });
    return bad;
}

/// Checks every entry of `expected` (or only `only`'s basename) on normative bit-exact fields.
pub fn check(gpa: std.mem.Allocator, io: Io, w: *Io.Writer, expected: []const u8, only: ?[]const u8) !usize {
    return checkWith(gpa, io, w, expected, only, .{});
}

/// Checks every entry of `expected` (or only `only`'s basename) with explicit options.
pub fn checkWith(gpa: std.mem.Allocator, io: Io, w: *Io.Writer, expected: []const u8, only: ?[]const u8, opts: Options) !usize {
    const text = try Io.Dir.cwd().readFileAlloc(io, expected, gpa, .limited(1 << 30));
    defer gpa.free(text);
    const parsed = try std.json.parseFromSlice(Value, gpa, text, .{});
    defer parsed.deinit();
    const root = parsed.value;
    const files = if (root == .object and root.object.get("format") != null and root.object.get("format").? == .string and
        std.mem.eql(u8, root.object.get("format").?.string, format)) root.object.get("files") else null;
    if (files == null or files.? != .object) {
        try w.print("FAIL {s}: not a {s} file\n", .{ expected, format });
        return 1;
    }
    var bad: usize = 0;
    var n: usize = 0;
    if (only) |p| {
        const key = std.fs.path.basename(std.mem.trimEnd(u8, p, "/"));
        const ent = files.?.object.get(key) orelse {
            try w.print("FAIL {s}: no entry {s}\n", .{ expected, key });
            return 1;
        };
        bad += try entryWith(gpa, io, w, key, ent, p, opts);
        n = 1;
    } else {
        const base = std.fs.path.dirname(expected) orelse ".";
        var it = files.?.object.iterator();
        while (it.next()) |kv| {
            const path = try std.fs.path.join(gpa, &.{ base, kv.key_ptr.* });
            defer gpa.free(path);
            bad += try entryWith(gpa, io, w, kv.key_ptr.*, kv.value_ptr.*, path, opts);
            n += 1;
        }
    }
    try w.print("check: {d} files, {d} failures\n", .{ n, bad });
    return bad;
}
