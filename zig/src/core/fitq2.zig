//! FITQ 2.0 sharded safetensors container reader and verifier (`fitq_manifest.json` + aligned shards).

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const st = @import("safetensors.zig");
const json = @import("fitq_json.zig");
const check = @import("fitq_check.zig");
const payload = @import("fitq_payload.zig");

pub const codes = @import("fitq2_codes.zig");
pub const Code = codes.Code;
pub const Fam = codes.Fam;

pub const manifest_filename = "fitq_manifest.json";
pub const expected_tile_order = "input_major";
pub const max_manifest_bytes: usize = 128 << 20;
const config_max_bytes: usize = 64 << 20;

pub const Refusal = check.Refusal || error{ BadTileOrder, BadShards, ShardHashMismatch, BadQuantConfig, UnsupportedFeature, AmbiguousFolder, NotRegularFile, MissingManifest };
pub const Options = struct { threads: ?usize = null, why: ?*check.Why = null, every: bool = false, check_config: bool = true, verify_payload: bool = true };
pub const ShardMeta = struct { file: []const u8, bytes: u64, data_offset: u64, sha256: [32]u8, group: []const u8 };

/// Checked FITQ 2.0 manifest parts shared between `Header` and `Container`.
pub const Head = struct {
    text: []const u8,
    root: json.Node,
    meta: json.Node,
    tensors: json.Node,
    snapshot: ?[]const u8,
    partial: ?check.Partial,
    shards: []const ShardMeta,
    records: []const check.Record,
    skipped: []const check.Skipped,
    weights_sha256: [32]u8,
    total_shard_bytes: u64,

    pub fn index(h: Head) check.Index {
        return .{ .records = h.records, .skipped = h.skipped, .version = 2 };
    }
};

pub const Header = struct {
    arena: std.heap.ArenaAllocator,
    head: Head,
    pub fn deinit(self: *Header) void {
        self.arena.deinit();
        self.* = undefined;
    }
    pub fn index(self: *const Header) check.Index {
        return self.head.index();
    }
};

/// Open FITQ 2.0 checkpoint: mapped shards in `files`, with `files[0].arena` owning `head` and `index`.
pub const Container = struct {
    gpa: Allocator,
    files: []st.File,
    head: Head,
    pub fn close(self: *Container, io: Io) void {
        for (self.files) |*f| f.close(io);
        self.gpa.free(self.files);
        self.* = undefined;
    }
    pub fn index(self: *const Container) check.Index {
        return self.head.index();
    }
    pub fn record(self: *const Container, name: []const u8) ?*const check.Record {
        return self.head.index().find(name);
    }
    pub fn records(self: *const Container) []const check.Record {
        return self.head.records;
    }
    pub fn exactTensor(self: *const Container, name: []const u8) ?st.Tensor {
        for (self.files) |*f| if (f.get(name)) |t| return t;
        return null;
    }
};

fn refuse(why: ?*check.Why, err: Refusal, comptime fmt: []const u8, args: anytype) Refusal {
    if (why) |w| w.len = if (std.fmt.bufPrint(&w.buf, fmt, args)) |t| t.len else |_| w.buf.len else std.log.err("FITQ 2.0 refused: " ++ fmt, args);
    return err;
}

/// True when `dir` holds `fitq_manifest.json` (refuses competing `model.fitq` with `error.AmbiguousFolder`).
pub fn isDir(io: Io, dir: []const u8) !bool {
    var d = Io.Dir.cwd().openDir(io, dir, .{}) catch |err| return if (err == error.FileNotFound or err == error.NotDir) false else err;
    defer d.close(io);
    const mst = d.statFile(io, manifest_filename, .{}) catch |err| return if (err == error.FileNotFound) false else err;
    if (d.statFile(io, "model.fitq", .{})) |_| return error.AmbiguousFolder else |err| if (err != error.FileNotFound) return err;
    return if (mst.kind == .file) true else error.NotRegularFile;
}

fn lowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    return true;
}

fn isSafeShardFile(name: []const u8) bool {
    if (name.len == 0 or name[0] == '.' or !std.mem.endsWith(u8, name, ".safetensors") or std.mem.indexOf(u8, name, "..") != null) return false;
    for (name) |c| if (c == '/' or c == '\\' or c < 0x20 or c == 0x7F) return false;
    return true;
}

fn nodeReal(n: json.Node) ?f64 {
    return switch (n.v) {
        .real => |r| r,
        .int => |s| std.fmt.parseFloat(f64, s) catch null,
        else => null,
    };
}

fn reqField(node: json.Node, key: []const u8, name: []const u8, why: ?*check.Why) Refusal!json.Node {
    return node.get(key) orelse refuse(why, error.BadRecordKeys, "tensors['{s}']: key {s} missing", .{ name, key });
}

fn reqStr(node: json.Node, key: []const u8, name: []const u8, why: ?*check.Why) Refusal![]const u8 {
    return (try reqField(node, key, name, why)).string() orelse refuse(why, error.BadFieldType, "tensors['{s}'].{s}: not string", .{ name, key });
}

/// Validates `config.json`'s `quantization_config` object for FITQ 2.0 (`quant_method` and `manifest`).
pub fn checkConfigObject(obj: std.json.ObjectMap, why: ?*check.Why) Refusal!void {
    const qc_val = obj.get("quantization_config") orelse (if (obj.get("text_config")) |tc| if (tc == .object) tc.object.get("quantization_config") else null else null) orelse return refuse(why, error.BadQuantConfig, "config.json: missing quantization_config", .{});
    if (qc_val != .object) return refuse(why, error.BadQuantConfig, "config.json: quantization_config not object", .{});
    const qc = qc_val.object;
    const qm = qc.get("quant_method") orelse return refuse(why, error.BadQuantConfig, "config.json: missing quant_method", .{});
    const mf = qc.get("manifest") orelse return refuse(why, error.BadQuantConfig, "config.json: missing manifest", .{});
    if (qm != .string or !std.mem.eql(u8, qm.string, "fitq") or mf != .string or !std.mem.eql(u8, mf.string, manifest_filename))
        return refuse(why, error.BadQuantConfig, "config.json: bad quant_method or manifest", .{});
    if (qc.get("tile_order")) |to| if (to != .string or !std.mem.eql(u8, to.string, expected_tile_order))
        return refuse(why, error.BadQuantConfig, "config.json: tile_order != '{s}'", .{expected_tile_order});
}

/// Reads and validates `dir/config.json` for FITQ 2.0 `quantization_config`.
pub fn checkConfig(gpa: Allocator, io: Io, dir: []const u8, why: ?*check.Why) !void {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(config_max_bytes)) catch |err| return switch (err) {
        error.FileNotFound, error.StreamTooLong => refuse(why, error.BadQuantConfig, "config.json: missing or oversized", .{}),
        else => err,
    };
    defer gpa.free(bytes);
    if (bytes.len == 0) return refuse(why, error.BadQuantConfig, "config.json: empty", .{});
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return refuse(why, error.BadQuantConfig, "config.json: invalid JSON", .{});
    defer parsed.deinit();
    if (parsed.value != .object) return refuse(why, error.BadQuantConfig, "config.json: root not object", .{});
    try checkConfigObject(parsed.value.object, why);
}

/// Refuses competing weight files (`.fitq` other than `drafter.fitq`, `.gguf`, unlisted shards) in a 2.0 folder.
pub fn checkNoCompetingFiles(io: Io, dir: Io.Dir, shards: []const ShardMeta, why: ?*check.Why) !void {
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (e.name.len == 0 or e.name[0] == '.' or (e.kind != .file and e.kind != .sym_link)) continue;
        if ((std.mem.endsWith(u8, e.name, ".fitq") and !std.mem.eql(u8, e.name, "drafter.fitq")) or
            std.ascii.endsWithIgnoreCase(e.name, ".gguf") or std.mem.endsWith(u8, e.name, ".tffpw") or std.mem.eql(u8, e.name, "pw_v3_tables.bin"))
            return refuse(why, error.AmbiguousFolder, "folder mixes fitq_manifest.json with {s}", .{e.name});
        if (std.mem.startsWith(u8, e.name, "model") and std.mem.endsWith(u8, e.name, ".safetensors")) {
            for (shards) |s| if (std.mem.eql(u8, s.file, e.name)) break else {} else return refuse(why, error.AmbiguousFolder, "folder has unlisted shard {s}", .{e.name});
        }
    }
}

/// Infers a short code summary (`meta.code.name`, uniform code, `"mixed"`, or null) for folder reporting.
pub fn inferDefaultCode(a: Allocator, meta: json.Node, records: []const check.Record) !?[]const u8 {
    if (meta.get("code")) |cn| if (cn.get("name")) |nm| if (nm.string()) |s| if (s.len > 0) return try a.dupe(u8, s);
    var seen: ?[]const u8 = null;
    for (records) |r| {
        const cname: []const u8 = switch (r.kind) {
            .@"packed" => if (r.code2) |c| c.name() else continue,
            .plain8 => "plain8",
            else => continue,
        };
        if (seen) |prev| {
            if (!std.mem.eql(u8, prev, cname)) return try a.dupe(u8, "mixed");
        } else seen = cname;
    }
    return if (seen) |s| try a.dupe(u8, s) else null;
}

/// Normative FITQ 2.0 float-free, layout-invariant `weights_sha256` over canonical manifest JSON text.
pub fn weightsSha256(text: []const u8, tensor_sha256: json.Node, tensors: json.Node) Refusal![32]u8 {
    const members = tensors.object() orelse return error.BadFieldType;
    var h = Sha256.init(.{});
    h.update("{\"tensor_sha256\":");
    h.update(text[tensor_sha256.begin..tensor_sha256.end]);
    h.update(",\"tensors\":{");
    for (members, 0..) |tm, ti| {
        if (ti > 0) h.update(",");
        h.update(text[tm.at..tm.node.begin]);
        h.update("{");
        var first = true;
        for (tm.node.object() orelse return error.BadFieldType) |rm| {
            if (std.mem.eql(u8, rm.key, "parts") or std.mem.eql(u8, rm.key, "shard")) continue;
            if (!first) h.update(",");
            first = false;
            if (std.mem.eql(u8, rm.key, "unit") and (rm.node.v == .real or rm.node.v == .int)) {
                const fv = nodeReal(rm.node) orelse return error.BadUnit;
                if (!std.math.isFinite(fv)) return error.BadUnit;
                var ubuf: [17]u8 = undefined;
                h.update(std.fmt.bufPrint(&ubuf, "\"unit\":\"{x:0>8}\"", .{@as(u32, @bitCast(@as(f32, @floatCast(fv))))}) catch unreachable);
            } else h.update(text[rm.at..rm.node.end]);
        }
        h.update("}");
    }
    h.update("}}");
    return h.finalResult();
}

const PartBinding = struct { logical: []const u8, st_name: []const u8 };
const Entry2 = struct { name: []const u8, shard: ?usize, parts: []const PartBinding, part_slices: [][]const u8, digest: [32]u8, record: ?*check.Record };
const ParsedManifest = struct { head: Head, entries: []Entry2 };

fn parseShards(a: Allocator, meta: json.Node, why: ?*check.Why) !struct { list: []ShardMeta, total: u64 } {
    const sn = meta.get("shards") orelse return refuse(why, error.BadShards, "meta.shards: missing", .{});
    if (sn.v != .array or sn.v.array.len == 0) return refuse(why, error.BadShards, "meta.shards: empty or not array", .{});
    const list = try a.alloc(ShardMeta, sn.v.array.len);
    var total: u64 = 0;
    for (sn.v.array, list, 0..) |item, *dst, idx| {
        if (item.object() == null) return refuse(why, error.BadShards, "meta.shards[{d}]: not object", .{idx});
        const file = (item.get("file") orelse return refuse(why, error.BadShards, "meta.shards[{d}].file: missing", .{idx})).string() orelse "";
        if (!isSafeShardFile(file)) return refuse(why, error.BadShards, "meta.shards[{d}].file: unsafe '{s}'", .{ idx, file });
        for (list[0..idx]) |prev| if (std.mem.eql(u8, prev.file, file)) return refuse(why, error.BadShards, "meta.shards[{d}]: duplicate '{s}'", .{ idx, file });
        const bytes = (item.get("bytes") orelse return refuse(why, error.BadShards, "meta.shards[{d}].bytes: missing", .{idx})).uint() orelse 0;
        const doff = (item.get("data_offset") orelse return refuse(why, error.BadShards, "meta.shards[{d}].data_offset: missing", .{idx})).uint() orelse 0;
        const hex = (item.get("sha256") orelse return refuse(why, error.BadShards, "meta.shards[{d}].sha256: missing", .{idx})).string() orelse "";
        const grp = (item.get("group") orelse return refuse(why, error.BadShards, "meta.shards[{d}].group: missing", .{idx})).string() orelse "";
        if (bytes < 8 or doff < 8 or doff > bytes or !lowerHex64(hex) or grp.len == 0)
            return refuse(why, error.BadShards, "meta.shards[{d}]: invalid shard metadata", .{idx});
        total = std.math.add(u64, total, bytes) catch return refuse(why, error.BadShards, "meta.shards: bytes overflow", .{});
        dst.* = .{ .file = file, .bytes = bytes, .data_offset = doff, .sha256 = payload.digestOf(hex), .group = grp };
    }
    return .{ .list = list, .total = total };
}

fn allowedKeyV2(k: check.Kind, key: []const u8) bool {
    for ([_][]const u8{ "kind", "layer", "parts", "role", "shape", "shard" }) |c| if (std.mem.eql(u8, c, key)) return true;
    const extra: []const []const u8 = switch (k) {
        .@"packed" => &.{ "L", "V", "centre", "code", "effort", "kS", "rot_in", "rot_out", "sign_in", "tile_order", "unit" },
        .plain8 => &.{ "effort", "rot_in", "rot_out", "sign_in" },
        .int8row => &.{},
        .packedrow => &.{ "L", "V", "centre", "code", "effort", "kS", "unit" },
        .exact => &.{"dtype"},
        .signs => &.{ "block", "n" },
    };
    for (extra) |c| if (std.mem.eql(u8, c, key)) return true;
    return false;
}

fn parseShardIdx(node: json.Node, name: []const u8, n_shards: usize, why: ?*check.Why) Refusal!?usize {
    const sn = node.get("shard") orelse return null;
    const u = sn.uint() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].shard: not uint", .{name});
    if (u >= n_shards) return refuse(why, error.BadShards, "tensors['{s}'].shard: {d} >= {d}", .{ name, u, n_shards });
    return @intCast(u);
}

fn parsePartsMap(a: Allocator, name: []const u8, node: json.Node, why: ?*check.Why) ![]PartBinding {
    const pm = (try reqField(node, "parts", name, why)).object() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].parts: not object", .{name});
    if (pm.len == 0) return refuse(why, error.BadParts, "tensors['{s}'].parts: empty", .{name});
    const out = try a.alloc(PartBinding, pm.len);
    for (pm, out) |m, *b| {
        const s = m.node.string() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].parts['{s}']: not string", .{ name, m.key });
        if (s.len == 0) return refuse(why, error.BadParts, "tensors['{s}'].parts['{s}']: empty", .{ name, m.key });
        b.* = .{ .logical = m.key, .st_name = s };
    }
    return out;
}

fn parsePackedCodeV2(r: *check.Record, node: json.Node, why: ?*check.Why) Refusal!void {
    const name = r.name;
    const ct = try reqStr(node, "code", name, why);
    if (codes.isV1ForbiddenName(ct)) return refuse(why, error.BadCode, "tensors['{s}'].code: FITQ 1.0 code '{s}' illegal in 2.0", .{ name, ct });
    const c = Code.parse(ct) orelse return refuse(why, error.UnknownCode, "tensors['{s}'].code: unknown '{s}'", .{ name, ct });
    const s = c.spec();
    r.code2 = c;
    r.s_row_f32 = true;
    r.input_major = true;
    if (node.get("effort")) |ef| r.effort = ef.string() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].effort: not string", .{name});
    if (node.get("tile_order")) |to| if (!std.mem.eql(u8, to.string() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].tile_order: not string", .{name}), expected_tile_order))
        return refuse(why, error.BadTileOrder, "tensors['{s}'].tile_order: not '{s}'", .{ name, expected_tile_order });
    for ([_]struct { []const u8, u64 }{ .{ "L", s.L }, .{ "V", s.V }, .{ "kS", s.kS } }) |kv| if (node.get(kv[0])) |kn| {
        if ((kn.uint() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].{s}: not uint", .{ name, kv[0] })) != kv[1])
            return refuse(why, error.BadCodeConstant, "tensors['{s}'].{s}: mismatch", .{ name, kv[0] });
    };
    if (node.get("centre")) |cn| if ((nodeReal(cn) orelse return refuse(why, error.BadFieldType, "tensors['{s}'].centre: not numeric", .{name})) != s.centre())
        return refuse(why, error.BadCodeConstant, "tensors['{s}'].centre: mismatch", .{name});
    const uv = nodeReal(try reqField(node, "unit", name, why)) orelse return refuse(why, error.BadFieldType, "tensors['{s}'].unit: not numeric", .{name});
    const u32v: f32 = if (std.math.isFinite(uv) and uv > 0) @floatCast(uv) else return refuse(why, error.BadUnit, "tensors['{s}'].unit: not finite positive", .{name});
    if (@as(f64, u32v) != uv or !codes.isNormalPositiveF32(@bitCast(u32v)))
        return refuse(why, error.BadUnit, "tensors['{s}'].unit: not exact normal positive FP32", .{name});
    r.unit = uv;
}

fn parseRecordV2(a: Allocator, name: []const u8, node: json.Node, tensors: json.Node, n_shards: usize, why: ?*check.Why) !struct { rec: check.Record, shard: ?usize, parts: []PartBinding } {
    const members = node.object() orelse return refuse(why, error.BadFieldType, "tensors['{s}']: not object", .{name});
    const kt = try reqStr(node, "kind", name, why);
    const kind = check.Kind.parse(kt) orelse return refuse(why, error.UnknownKind, "tensors['{s}'].kind: unknown '{s}'", .{ name, kt });
    for (members) |m| if (!allowedKeyV2(kind, m.key)) return refuse(why, error.UnknownRecordKey, "tensors['{s}']: unknown key '{s}'", .{ name, m.key });
    var r: check.Record = .{ .name = name, .kind = kind, .layer = (try reqField(node, "layer", name, why)).int() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].layer: not int", .{name}), .role = try reqStr(node, "role", name, why), .rank = 0, .shape = @splat(1) };
    try check.parseShape(&r, node, why);
    const shard_idx = try parseShardIdx(node, name, n_shards, why);
    const bindings = try parsePartsMap(a, name, node, why);
    switch (kind) {
        .@"packed" => {
            try check.checkMatrix(&r, node, tensors, why);
            try parsePackedCodeV2(&r, node, why);
        },
        .plain8 => {
            try check.checkMatrix(&r, node, tensors, why);
            r.s_row_f32 = true;
            if (node.get("effort")) |ef| r.effort = ef.string() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].effort: not string", .{name});
        },
        .int8row => {
            if (r.rank != 2 or r.shape[0] < 1 or r.shape[1] < 1)
                return refuse(why, error.BadShape, "tensors['{s}'].shape: not [R, d] with R, d >= 1", .{name});
        },
        .packedrow => {
            if (r.rank != 2 or r.shape[0] < 1 or r.shape[1] < 32 or r.shape[1] % 32 != 0)
                return refuse(why, error.BadShape, "tensors['{s}'].shape: not [R, d] with R >= 1 and d a positive multiple of 32", .{name});
            try parsePackedCodeV2(&r, node, why);
        },
        .exact => try check.checkExact(&r, node, why),
        .signs => try check.checkSigns(&r, node, why),
    }
    var pbuf: [3]check.PartRef = undefined;
    const want = check.expectedParts(&r, &pbuf) orelse return refuse(why, error.BadShape, "tensors['{s}'].shape: overflow", .{name});
    for (want) |w| for (bindings) |b| if (std.mem.eql(u8, b.logical, w.name)) break else {} else return refuse(why, error.BadParts, "tensors['{s}'].parts: missing '{s}'", .{ name, w.name });
    if (bindings.len != want.len) for (bindings) |b| for (want) |w| if (std.mem.eql(u8, w.name, b.logical)) break else {} else return refuse(why, error.UnknownPart, "tensors['{s}'].parts: unexpected '{s}'", .{ name, b.logical });
    return .{ .rec = r, .shard = shard_idx, .parts = bindings };
}

fn parseManifest(a: Allocator, text: []const u8, every: bool, why: ?*check.Why) !ParsedManifest {
    var fail: json.Fail = .{};
    const root = json.parse(a, text, &fail) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => |e| return refuse(why, e, "manifest: {s} at byte {d}", .{ fail.what, fail.at }),
    };
    const top = root.object() orelse return refuse(why, error.BadTopLevel, "manifest: not JSON object", .{});
    const keys = [_][]const u8{ "format", "meta", "tensors", "tile_order", "version" };
    if (top.len != keys.len) return refuse(why, error.BadTopLevel, "manifest: wrong top-level keys", .{});
    for (top, keys) |m, k| if (!std.mem.eql(u8, m.key, k)) return refuse(why, error.BadTopLevel, "manifest: wrong top-level keys", .{});
    if (!std.mem.eql(u8, root.get("format").?.string() orelse "", "FITQ")) return refuse(why, error.BadFormatName, "manifest.format != 'FITQ'", .{});
    if (root.get("version").?.uint() != 2) return refuse(why, error.BadVersion, "manifest.version != 2", .{});
    if (!std.mem.eql(u8, root.get("tile_order").?.string() orelse "", expected_tile_order))
        return refuse(why, error.BadTileOrder, "manifest.tile_order != '{s}'", .{expected_tile_order});
    const meta = root.get("meta").?;
    if (meta.object() == null) return refuse(why, error.BadFieldType, "manifest.meta: not object", .{});
    const snap = if (meta.get("snapshot")) |sn| switch (sn.v) {
        .null => null,
        .string => |s| s,
        else => return refuse(why, error.BadFieldType, "meta.snapshot: not string or null", .{}),
    } else null;
    try check.checkNames(meta, why);
    if (meta.get("required_features")) |rf| if (rf.v != .null) {
        if (rf.v != .array) return refuse(why, error.BadFieldType, "meta.required_features: not array", .{});
        for (rf.v.array) |item| {
            const feat = item.string() orelse return refuse(why, error.BadFieldType, "meta.required_features: non-string", .{});
            if (feat.len == 0) return refuse(why, error.BadFieldType, "meta.required_features: empty", .{});
            return refuse(why, error.UnsupportedFeature, "meta.required_features: unsupported '{s}'", .{feat});
        }
    };
    const partial = try check.parsePartial(a, meta, why);
    const shards = try parseShards(a, meta, why);
    const tensors = root.get("tensors").?;
    const tmembers = tensors.object() orelse return refuse(why, error.BadFieldType, "tensors: not object", .{});
    if (tmembers.len == 0) return refuse(why, error.EmptyTensors, "tensors: empty", .{});
    const ts = meta.get("tensor_sha256") orelse return refuse(why, error.MissingIntegrity, "meta.tensor_sha256: missing", .{});
    const sig = meta.get("signature") orelse return refuse(why, error.MissingIntegrity, "meta.signature: missing", .{});
    const ws = meta.get("weights_sha256") orelse return refuse(why, error.MissingIntegrity, "meta.weights_sha256: missing", .{});
    const tsm = ts.object() orelse return refuse(why, error.BadTensorHashes, "meta.tensor_sha256: not object", .{});
    if (tsm.len != tmembers.len) return refuse(why, error.BadTensorHashes, "meta.tensor_sha256: count mismatch", .{});
    const sig_hex = sig.string() orelse "";
    if (!lowerHex64(sig_hex) or sig.end - sig.begin != 66 or !std.mem.eql(u8, &payload.signatureStored(text, sig), &payload.digestOf(sig_hex)))
        return refuse(why, error.SignatureMismatch, "meta.signature: mismatch", .{});

    const entries = try a.alloc(Entry2, tmembers.len);
    var known: std.ArrayList(check.Record) = try .initCapacity(a, tmembers.len);
    var skips: std.ArrayList(check.Skipped) = .empty;
    for (tmembers, tsm, entries) |tm, hm, *ent| {
        if (!std.mem.eql(u8, tm.key, hm.key)) return refuse(why, error.BadTensorHashes, "meta.tensor_sha256: keys != tensors", .{});
        const hhex = hm.node.string() orelse "";
        if (!lowerHex64(hhex)) return refuse(why, error.BadTensorHashes, "meta.tensor_sha256['{s}']: bad hex", .{hm.key});
        var local: check.Why = .{};
        if (parseRecordV2(a, tm.key, tm.node, tensors, shards.list.len, &local)) |res| {
            known.appendAssumeCapacity(res.rec);
            ent.* = .{ .name = tm.key, .shard = res.shard, .parts = res.parts, .part_slices = try a.alloc([]const u8, res.parts.len), .digest = payload.digestOf(hhex), .record = &known.items[known.items.len - 1] };
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => |re| {
                if (!check.skippable(re)) return refuse(why, re, "{s}", .{local.text()});
                if (every) return refuse(why, re, "{s} (needed: every record)", .{local.text()});
                const sh_i = try parseShardIdx(tm.node, tm.key, shards.list.len, why);
                const bindings = try parsePartsMap(a, tm.key, tm.node, why);
                const role = try reqStr(tm.node, "role", tm.key, why);
                if ((try reqField(tm.node, "layer", tm.key, why)).int() == null or (try reqField(tm.node, "shape", tm.key, why)).v != .array)
                    return refuse(why, error.BadFieldType, "tensors['{s}']: bad layer/shape", .{tm.key});
                try skips.append(a, .{ .name = tm.key, .err = @errorCast(re), .why = try a.dupe(u8, local.text()), .role = role, .refs = &.{} });
                ent.* = .{ .name = tm.key, .shard = sh_i, .parts = bindings, .part_slices = try a.alloc([]const u8, bindings.len), .digest = payload.digestOf(hhex), .record = null };
            },
        }
    }
    const computed_w = weightsSha256(text, ts, tensors) catch |err| return refuse(why, err, "meta.weights_sha256: invalid", .{});
    const w_hex = ws.string() orelse "";
    if (!lowerHex64(w_hex) or !std.mem.eql(u8, &computed_w, &payload.digestOf(w_hex)))
        return refuse(why, error.WeightsMismatch, "meta.weights_sha256: mismatch", .{});
    return .{ .head = .{ .text = text, .root = root, .meta = meta, .tensors = tensors, .snapshot = snap, .partial = partial, .shards = shards.list, .records = known.items, .skipped = skips.items, .weights_sha256 = computed_w, .total_shard_bytes = shards.total }, .entries = entries };
}

fn checkPartEntry(r: *const check.Record, logical: []const u8, e: st.Entry, why: ?*check.Why) Refusal!void {
    const n = r.shape[0];
    const k = r.shape[1];
    const sw = (std.math.add(u64, n, 31) catch return error.BadShape) / 32;
    const ok: bool = switch (r.kind) {
        .@"packed" => if (std.mem.eql(u8, logical, "streams")) e.dtype == .u32 and e.rank == 3 and e.shape[0] == k / 16 and e.shape[1] == n / 16 and e.shape[2] == r.code2.?.spec().W else if (std.mem.eql(u8, logical, "s_row")) e.dtype == .f32 and e.rank == 1 and e.shape[0] == n else std.mem.eql(u8, logical, "out_signs") and e.dtype == .u32 and e.rank == 1 and e.shape[0] == sw,
        .plain8 => if (std.mem.eql(u8, logical, "u8")) e.dtype == .u8 and e.rank == 2 and e.shape[0] == n and e.shape[1] == k else if (std.mem.eql(u8, logical, "s_row")) e.dtype == .f32 and e.rank == 1 and e.shape[0] == n else std.mem.eql(u8, logical, "out_signs") and e.dtype == .u32 and e.rank == 1 and e.shape[0] == sw,
        .int8row => if (std.mem.eql(u8, logical, "scale")) e.dtype == .f16 and e.rank == 1 and e.shape[0] == n else std.mem.eql(u8, logical, "u8") and e.dtype == .u8 and e.rank == 2 and e.shape[0] == n and e.shape[1] == k,
        .packedrow => if (std.mem.eql(u8, logical, "scale")) e.dtype == .f16 and e.rank == 1 and e.shape[0] == n else std.mem.eql(u8, logical, "streams") and e.dtype == .u32 and e.rank == 2 and e.shape[0] == n and e.shape[1] >= 1,
        .signs => std.mem.eql(u8, logical, "bits") and e.dtype == .u32 and e.rank == 1 and e.shape[0] == sw,
        .exact => std.mem.eql(u8, logical, "data") and e.dtype == r.dtype.? and e.rank == r.rank and std.mem.eql(usize, e.shape[0..e.rank], r.shape[0..r.rank]),
    };
    if (!ok) return refuse(why, error.BadPartSize, "tensors['{s}'].parts['{s}']: safetensors dtype/shape mismatch", .{ r.name, logical });
}

const PartLoc = struct { si: usize, entry: st.Entry };

fn findPartInHeaders(headers: []const st.Header, shard_hint: ?usize, st_name: []const u8, rec_name: []const u8, why: ?*check.Why) Refusal!PartLoc {
    if (shard_hint) |si| return .{ .si = si, .entry = headers[si].get(st_name) orelse return refuse(why, error.BadParts, "tensors['{s}']: part '{s}' missing in shard {d}", .{ rec_name, st_name, si }) };
    var found: ?PartLoc = null;
    for (headers, 0..) |h, si| if (h.get(st_name)) |e| {
        if (found != null) return refuse(why, error.BadShards, "tensors['{s}']: part '{s}' ambiguous across shards", .{ rec_name, st_name });
        found = .{ .si = si, .entry = e };
    };
    return found orelse refuse(why, error.BadParts, "tensors['{s}']: part '{s}' missing from shards", .{ rec_name, st_name });
}

fn readManifestFile(gpa: Allocator, io: Io, dir: []const u8, why: ?*check.Why) ![]u8 {
    const is_v2 = isDir(io, dir) catch |err| return switch (err) {
        error.AmbiguousFolder => refuse(why, error.AmbiguousFolder, "folder mixes model.fitq with fitq_manifest.json", .{}),
        error.NotRegularFile => refuse(why, error.NotRegularFile, "fitq_manifest.json: not a regular file", .{}),
        else => err,
    };
    if (!is_v2) return refuse(why, error.MissingManifest, "fitq_manifest.json: missing", .{});
    const path = try std.fs.path.join(gpa, &.{ dir, manifest_filename });
    defer gpa.free(path);
    const buf = Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_manifest_bytes)) catch |err| return switch (err) {
        error.StreamTooLong => refuse(why, error.BadHeaderLength, "fitq_manifest.json: exceeds size limit", .{}),
        else => err,
    };
    if (buf.len == 0) {
        gpa.free(buf);
        return refuse(why, error.BadHeaderLength, "fitq_manifest.json: empty", .{});
    }
    return buf;
}

/// Header-only FITQ 2.0 check: manifest canonicality, signature, `weights_sha256`, and shard header geometry.
pub fn readHeader(gpa: Allocator, io: Io, dir: []const u8, why: ?*check.Why) !Header {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const raw = try readManifestFile(gpa, io, dir, why);
    defer gpa.free(raw);
    const pm = try parseManifest(a, try a.dupe(u8, raw), false, why);
    const metas = try gpa.alloc(st.Metadata, pm.head.shards.len);
    defer gpa.free(metas);
    var opened: usize = 0;
    defer for (metas[0..opened]) |*m| m.deinit();
    const hdrs = try gpa.alloc(st.Header, pm.head.shards.len);
    defer gpa.free(hdrs);
    for (pm.head.shards, 0..) |sh, si| {
        const sp = try std.fs.path.join(gpa, &.{ dir, sh.file });
        defer gpa.free(sp);
        metas[si] = st.Metadata.read(gpa, io, sp) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else refuse(why, error.BadShards, "meta.shards[{d}] '{s}': bad safetensors header", .{ si, sh.file });
        opened += 1;
        if (metas[si].file_size != sh.bytes or metas[si].data != sh.data_offset)
            return refuse(why, error.BadShards, "meta.shards[{d}] '{s}': bytes/data_offset mismatch", .{ si, sh.file });
        hdrs[si] = metas[si].names;
    }
    for (pm.entries) |ent| for (ent.parts) |pb| {
        const loc = try findPartInHeaders(hdrs, ent.shard, pb.st_name, ent.name, why);
        if (ent.record) |r| try checkPartEntry(r, pb.logical, loc.entry, why);
    };
    return .{ .arena = arena, .head = pm.head };
}

fn hashBytes(h: *Sha256, bytes: []const u8) void {
    var i: usize = 0;
    while (i < bytes.len) : (i += 1 << 24) h.update(bytes[i..@min(bytes.len, i + (1 << 24))]);
}

fn checkEntryValues(ent: *const Entry2, why: *check.Why) ?Refusal {
    var h = Sha256.init(.{});
    for (ent.part_slices) |s| hashBytes(&h, s);
    if (!std.mem.eql(u8, &h.finalResult(), &ent.digest))
        return refuse(why, error.TensorHashMismatch, "meta.tensor_sha256['{s}']: part hash mismatch", .{ent.name});
    const r = ent.record orelse return null;
    if (r.kind == .@"packed" or r.kind == .plain8) {
        var i: usize = 0;
        while (i < r.parts.s_row.len) : (i += 4) if (!codes.isNormalPositiveF32(std.mem.readInt(u32, r.parts.s_row[i..][0..4], .little)))
            return refuse(why, error.BadRowScale, "tensors['{s}'].parts['s_row']: row {d} not normal positive FP32", .{ r.name, i / 4 });
    }
    for ([_][]const u8{ "out_signs", "bits" }) |pn| {
        const s = if (std.mem.eql(u8, pn, "out_signs")) r.parts.out_signs else r.parts.bits;
        if (s.len > 0 and r.shape[0] % 32 != 0 and std.mem.readInt(u32, s[s.len - 4 ..][0..4], .little) >> @intCast(r.shape[0] % 32) != 0)
            return refuse(why, error.BadSignBits, "tensors['{s}'].parts['{s}']: non-zero unused sign bits", .{ r.name, pn });
    }
    if (r.kind == .exact and r.dtype.? == .bool) for (r.parts.data, 0..) |b, i| if (b > 1)
        return refuse(why, error.BadBool, "tensors['{s}'].parts['data']: BOOL byte {d} is {d}", .{ r.name, i, b });
    return null;
}

const VerifyJob = struct {
    entries: []const Entry2,
    next: std.atomic.Value(usize) = .init(0),
    results: []?Refusal,
    whys: []check.Why,
    fn run(job: *VerifyJob) void {
        while (true) {
            const idx = job.next.fetchAdd(1, .monotonic);
            if (idx >= job.entries.len) return;
            job.results[idx] = checkEntryValues(&job.entries[idx], &job.whys[idx]);
        }
    }
};

fn verifyShardsAndEntries(gpa: Allocator, files: []const st.File, shards: []const ShardMeta, entries: []const Entry2, threads: usize, why: ?*check.Why) !void {
    for (files, shards, 0..) |*f, sh, si| {
        var h = Sha256.init(.{});
        hashBytes(&h, f.map.memory);
        if (!std.mem.eql(u8, &h.finalResult(), &sh.sha256))
            return refuse(why, error.ShardHashMismatch, "meta.shards[{d}] '{s}': sha256 mismatch", .{ si, sh.file });
    }
    const results = try gpa.alloc(?Refusal, entries.len);
    defer gpa.free(results);
    const whys = try gpa.alloc(check.Why, entries.len);
    defer gpa.free(whys);
    var job: VerifyJob = .{ .entries = entries, .results = results, .whys = whys };
    const pool = try gpa.alloc(?std.Thread, @min(@max(threads, 1), @max(entries.len, 1)) - 1);
    defer gpa.free(pool);
    for (pool) |*t| t.* = std.Thread.spawn(.{}, VerifyJob.run, .{&job}) catch null;
    job.run();
    for (pool) |t| if (t) |th| th.join();
    for (results, whys) |res, *w| if (res) |err| return refuse(why, err, "{s}", .{w.text()});
}

/// Opens a FITQ 2.0 folder, mmaps all shards, binds `Record.parts` slices, and runs full integrity/value checks.
pub fn open(gpa: Allocator, io: Io, dir: []const u8, options: Options) !Container {
    const why = options.why;
    const raw = try readManifestFile(gpa, io, dir, why);
    defer gpa.free(raw);
    if (options.check_config) try checkConfig(gpa, io, dir, why);
    var probe_arena: std.heap.ArenaAllocator = .init(gpa);
    defer probe_arena.deinit();
    const probe = try parseManifest(probe_arena.allocator(), raw, options.every, why);
    const files = try gpa.alloc(st.File, probe.head.shards.len);
    errdefer gpa.free(files);
    var opened: usize = 0;
    errdefer for (files[0..opened]) |*f| f.close(io);
    for (probe.head.shards, 0..) |sh, si| {
        const sp = try std.fs.path.join(gpa, &.{ dir, sh.file });
        defer gpa.free(sp);
        files[si] = st.File.open(gpa, io, sp) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else refuse(why, error.BadShards, "meta.shards[{d}] '{s}': failed to open shard", .{ si, sh.file });
        opened += 1;
        if (files[si].map.memory.len != sh.bytes or files[si].data != sh.data_offset)
            return refuse(why, error.BadShards, "meta.shards[{d}] '{s}': bytes/data_offset mismatch", .{ si, sh.file });
    }
    const ck_a = files[0].arena.allocator();
    const pm = try parseManifest(ck_a, try ck_a.dupe(u8, raw), options.every, why);
    const hdrs = try gpa.alloc(st.Header, files.len);
    defer gpa.free(hdrs);
    for (files, hdrs) |f, *h| h.* = f.names;
    for (pm.entries) |*ent| {
        const refs = try ck_a.alloc(check.PartRef, ent.parts.len);
        for (ent.parts, refs, 0..) |pb, *ref, pi| {
            const loc = try findPartInHeaders(hdrs, ent.shard, pb.st_name, ent.name, why);
            if (ent.record) |r| try checkPartEntry(r, pb.logical, loc.entry, why);
            const f = &files[loc.si];
            const bytes = f.map.memory[f.data + loc.entry.begin .. f.data + loc.entry.end];
            ent.part_slices[pi] = bytes;
            ref.* = .{ .name = pb.logical, .offset = loc.entry.begin, .nbytes = loc.entry.end - loc.entry.begin };
            if (ent.record) |r| {
                inline for (.{ "streams", "s_row", "out_signs", "u8", "scale", "data", "bits" }) |fnm| if (std.mem.eql(u8, pb.logical, fnm)) {
                    @field(r.parts, fnm) = bytes;
                };
                if (r.kind == .exact and !std.mem.eql(u8, pb.st_name, r.name)) {
                    try f.names.put(f.arena.allocator(), try f.arena.allocator().dupe(u8, r.name), loc.entry);
                    hdrs[loc.si] = f.names;
                }
            }
        }
        if (ent.record) |r| r.refs = refs;
    }
    if (options.verify_payload) try verifyShardsAndEntries(gpa, files, pm.head.shards, pm.entries, options.threads orelse payload.default_threads, why);
    return .{ .gpa = gpa, .files = files, .head = pm.head };
}

/// Opens a FITQ 2.0 folder and transfers shard ownership into a `Checkpoint` struct of type `Ck`.
pub fn openCheckpoint(comptime Ck: type, gpa: Allocator, io: Io, dir: []const u8, options: Options) !Ck {
    var container = try open(gpa, io, dir, options);
    errdefer container.close(io);
    var ck: Ck = .{ .gpa = gpa, .io = io, .fitq = container.index() };
    errdefer ck.files.deinit(gpa);
    try ck.files.appendSlice(gpa, container.files);
    gpa.free(container.files);
    return ck;
}
