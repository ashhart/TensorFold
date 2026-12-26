//! FITQ model-folder discovery, sibling `meta.source_files` checks, and standalone drafter pairing.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const fitq = @import("fitq.zig");
const json = @import("fitq_json.zig");
const payload = @import("fitq_payload.zig");

pub const model_filename = "model.fitq";
pub const manifest_filename = fitq.v2.manifest_filename;
pub const drafter_filename = "drafter.fitq";

const config_filename = "config.json";
const config_max_bytes: usize = 64 << 20;
const tokenizer_files = [_][]const u8{
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
    "tekken.json",
    "tiktoken.model",
    "vocab.json",
};
const template_files = [_][]const u8{ "chat_template.jinja", "chat_template.json" };

/// Refusals specific to FITQ folder discovery, sibling verification, and drafter pairing.
pub const Refusal = error{
    NotRegularFile,
    MissingConfig,
    MissingTokenizer,
    AmbiguousFolder,
    BadSourceFiles,
    MissingSourceFile,
    SourceFileMismatch,
    PartialModel,
    DrafterNotModel,
    NotDrafter,
    BadDrafterMeta,
    DrafterNotFound,
    DrafterAmbiguous,
    DrafterTargetMismatch,
};

/// Container verification depth: header + signature + extents, or full payload hashes and values.
pub const Mode = enum { header, full };

/// How a standalone FITQ drafter binds to its target model.
pub const PairingKind = enum { pinned, generic };

pub const ModelOptions = struct {
    mode: Mode = .header,
    allow_partial: bool = false,
    check_source_files: bool = true,
    threads: ?usize = null,
    why: ?*fitq.Why = null,
};

pub const DrafterOptions = struct {
    mode: Mode = .header,
    check_source_files: bool = true,
    threads: ?usize = null,
    why: ?*fitq.Why = null,
};

/// Validated metadata for a discovered FITQ model folder (`model.fitq` + sibling config/tokenizer).
pub const ModelInfo = struct {
    arena: std.heap.ArenaAllocator,
    dir: []const u8,
    weights_path: []const u8,
    file_bytes: u64,
    weights_sha256: [32]u8,
    config_sha256: [32]u8,
    model_type: []const u8,
    snapshot: ?[]const u8,
    default_code: ?[]const u8,
    record_count: usize,
    source_files_verified: usize,
    has_chat_template: bool,
    format_version: u8 = 1,

    pub fn isFitq2(self: *const ModelInfo) bool {
        return self.format_version == 2;
    }

    pub fn deinit(self: *ModelInfo) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// Validated metadata for a standalone FITQ drafter container (`drafter.fitq`).
pub const DrafterInfo = struct {
    arena: std.heap.ArenaAllocator,
    path: []const u8,
    file_bytes: u64,
    weights_sha256: [32]u8,
    target_model_type: []const u8,
    target_config_sha256: [32]u8,
    target_weights_sha256: ?[32]u8,
    linear: ?[]const u8,
    source_prefix: ?[]const u8,
    record_count: usize,

    pub fn deinit(self: *DrafterInfo) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// A validated FITQ drafter paired with its target model.
pub const PairedDrafter = struct {
    info: DrafterInfo,
    pairing: PairingKind,
    bundled: bool,

    pub fn deinit(self: *PairedDrafter) void {
        self.info.deinit();
        self.* = undefined;
    }
};

fn refuse(why: ?*fitq.Why, err: Refusal, comptime fmt: []const u8, args: anytype) Refusal {
    if (why) |w| {
        w.len = if (std.fmt.bufPrint(&w.buf, fmt, args)) |t| t.len else |_| w.buf.len;
    } else std.log.err("FITQ folder refused: " ++ fmt, args);
    return err;
}

/// True when `dir` contains a regular FITQ 1.0 `model.fitq` file (following symlinks).
pub fn hasV1ModelFile(io: Io, dir: []const u8) bool {
    var d = Io.Dir.cwd().openDir(io, dir, .{}) catch return false;
    defer d.close(io);
    const st = d.statFile(io, model_filename, .{}) catch return false;
    return st.kind == .file;
}

/// True when `dir` contains a regular `model.fitq` (FITQ 1.0) or `fitq_manifest.json` (FITQ 2.0).
pub fn hasModelFile(io: Io, dir: []const u8) bool {
    var d = Io.Dir.cwd().openDir(io, dir, .{}) catch return false;
    defer d.close(io);
    if (d.statFile(io, model_filename, .{})) |st| if (st.kind == .file) return true else {} else |_| {}
    if (d.statFile(io, manifest_filename, .{})) |st| if (st.kind == .file) return true else {} else |_| {}
    return false;
}

/// True when `dir` contains a regular `drafter.fitq` file (following symlinks).
pub fn hasDrafterFile(io: Io, dir: []const u8) bool {
    var d = Io.Dir.cwd().openDir(io, dir, .{}) catch return false;
    defer d.close(io);
    const st = d.statFile(io, drafter_filename, .{}) catch return false;
    return st.kind == .file;
}

/// True when `path` is a `.fitq` file path or a directory holding any top-level `.fitq` file.
pub fn hasAnyFitqFile(io: Io, path: []const u8) bool {
    if (std.mem.endsWith(u8, path, fitq.file_extension)) return true;
    var d = Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |e| {
        if (e.name.len == 0 or e.name[0] == '.') continue;
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (std.mem.endsWith(u8, e.name, fitq.file_extension)) return true;
    }
    return false;
}

/// True when `dir` contains a bundled standalone FITQ drafter (`drafter.fitq` or `drafter/drafter.fitq`).
pub fn hasBundledDrafter(io: Io, dir: []const u8) bool {
    if (hasDrafterFile(io, dir)) return true;
    var d = Io.Dir.cwd().openDir(io, dir, .{}) catch return false;
    defer d.close(io);
    const st = d.statFile(io, "drafter/" ++ drafter_filename, .{}) catch return false;
    return st.kind == .file;
}

fn isCompetingWeightFile(name: []const u8) bool {
    if (std.mem.eql(u8, name, "model.safetensors.index.json")) return true;
    if (std.mem.startsWith(u8, name, "model") and std.mem.endsWith(u8, name, ".safetensors")) return true;
    if (std.ascii.endsWithIgnoreCase(name, ".gguf")) return true;
    if (std.mem.endsWith(u8, name, ".tffpw")) return true;
    if (std.mem.eql(u8, name, "pw_v3_tables.bin")) return true;
    return false;
}

fn isLowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    return true;
}

fn isPlainSourceName(name: []const u8) bool {
    if (name.len == 0 or std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    if (std.mem.endsWith(u8, name, fitq.file_extension)) return false;
    for (name) |c| {
        const ok = std.ascii.isAlphanumeric(c) or c == '_' or c == '.' or c == '-';
        if (!ok) return false;
    }
    return true;
}

fn hashFileStreaming(io: Io, dir: Io.Dir, name: []const u8) !struct { bytes: u64, digest: [32]u8 } {
    var file = try dir.openFile(io, name, .{});
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.NotRegularFile;
    var h = Sha256.init(.{});
    var buf: [64 << 10]u8 = undefined;
    var off: u64 = 0;
    while (off < st.size) {
        const want: usize = @intCast(@min(@as(u64, buf.len), st.size - off));
        const got = try file.readPositionalAll(io, buf[0..want], off);
        if (got != want) return error.EndOfStream;
        h.update(buf[0..got]);
        off += got;
    }
    return .{ .bytes = st.size, .digest = h.finalResult() };
}

/// Official FITQ 2.0 pins the pre-quantization source config in meta.model.config_sha256 and
/// the final config.json (with injected quantization_config) in meta.source_files.
fn sourceConfigHashMatches(meta: json.Node, digest: [32]u8) bool {
    const sf = meta.get("source_files") orelse return false;
    const so = sf.object() orelse return false;
    for (so) |entry| {
        if (!std.mem.eql(u8, entry.key, "config.json")) continue;
        const fields = entry.node.object() orelse return false;
        for (fields) |field| {
            if (!std.mem.eql(u8, field.key, "sha256")) continue;
            const hx = field.node.string() orelse return false;
            if (!isLowerHex64(hx)) return false;
            return std.mem.eql(u8, &payload.digestOf(hx), &digest);
        }
    }
    return false;
}

/// Validates `meta.source_files` schema and, when `dir` is non-null, verifies each sibling's size and SHA-256.
pub fn checkSourceFiles(io: Io, dir: ?[]const u8, meta: json.Node, why: ?*fitq.Why) !usize {
    const sf = meta.get("source_files") orelse return 0;
    if (sf.v == .null) return 0;
    const entries = sf.object() orelse
        return refuse(why, error.BadSourceFiles, "meta.source_files: not an object", .{});
    var open_dir: ?Io.Dir = if (dir) |p| try Io.Dir.cwd().openDir(io, p, .{}) else null;
    defer if (open_dir) |*d| d.close(io);
    for (entries) |entry| {
        if (!isPlainSourceName(entry.key))
            return refuse(why, error.BadSourceFiles, "meta.source_files['{s}']: invalid sibling file name", .{entry.key});
        const fields = entry.node.object() orelse
            return refuse(why, error.BadSourceFiles, "meta.source_files['{s}']: not an object", .{entry.key});
        if (fields.len != 2 or !std.mem.eql(u8, fields[0].key, "bytes") or !std.mem.eql(u8, fields[1].key, "sha256"))
            return refuse(why, error.BadSourceFiles, "meta.source_files['{s}']: keys must be exactly bytes and sha256", .{entry.key});
        const want_bytes = fields[0].node.uint() orelse
            return refuse(why, error.BadSourceFiles, "meta.source_files['{s}'].bytes: not an integer >= 0", .{entry.key});
        const want_hex = fields[1].node.string() orelse "";
        if (!isLowerHex64(want_hex))
            return refuse(why, error.BadSourceFiles, "meta.source_files['{s}'].sha256: not 64 lowercase hex digits", .{entry.key});
        if (open_dir) |d| {
            const got = hashFileStreaming(io, d, entry.key) catch |err| switch (err) {
                error.FileNotFound => return refuse(why, error.MissingSourceFile, "meta.source_files['{s}']: missing beside weights file", .{entry.key}),
                error.NotRegularFile => return refuse(why, error.SourceFileMismatch, "meta.source_files['{s}']: not a regular file", .{entry.key}),
                else => return err,
            };
            const want_digest = payload.digestOf(want_hex);
            if (got.bytes != want_bytes or !std.mem.eql(u8, &got.digest, &want_digest))
                return refuse(why, error.SourceFileMismatch, "meta.source_files['{s}']: bytes or sha256 mismatch (got {d}, expected {d})", .{ entry.key, got.bytes, want_bytes });
        }
    }
    return entries.len;
}

const OpenedMeta = struct {
    header_only: ?fitq.Header = null,
    full_file: ?fitq.File = null,
    v2_header: ?fitq.v2.Header = null,
    v2_full: ?fitq.v2.Container = null,
    meta: json.Node,
    partial: ?fitq.Partial,
    snapshot: ?[]const u8,
    weights_sha256: [32]u8,
    file_bytes: u64,
    record_count: usize,
    records: []const fitq.Record = &.{},
    shards: []const fitq.v2.ShardMeta = &.{},

    fn open(gpa: Allocator, io: Io, path: []const u8, mode: Mode, threads: ?usize, why: ?*fitq.Why) !OpenedMeta {
        switch (mode) {
            .header => {
                const hdr = try fitq.Header.read(gpa, io, path, why);
                return .{ .header_only = hdr, .meta = hdr.head.meta, .partial = hdr.partial, .snapshot = hdr.head.snapshot, .weights_sha256 = hdr.weights_sha256, .file_bytes = hdr.file_bytes, .record_count = hdr.head.records.len, .records = hdr.head.records };
            },
            .full => {
                const file = try fitq.File.open(gpa, io, path, .{ .threads = threads, .why = why });
                return .{ .full_file = file, .meta = file.root.get("meta").?, .partial = file.partial, .snapshot = file.snapshot, .weights_sha256 = file.weights_sha256, .file_bytes = file.base.map.memory.len, .record_count = file.records().len, .records = file.records() };
            },
        }
    }

    fn openV2(gpa: Allocator, io: Io, dir: []const u8, mode: Mode, threads: ?usize, why: ?*fitq.Why) !OpenedMeta {
        switch (mode) {
            .header => {
                const hdr = try fitq.v2.readHeader(gpa, io, dir, why);
                return .{ .v2_header = hdr, .meta = hdr.head.meta, .partial = hdr.head.partial, .snapshot = hdr.head.snapshot, .weights_sha256 = hdr.head.weights_sha256, .file_bytes = hdr.head.total_shard_bytes, .record_count = hdr.head.records.len, .records = hdr.head.records, .shards = hdr.head.shards };
            },
            .full => {
                const c = try fitq.v2.open(gpa, io, dir, .{ .threads = threads, .why = why, .check_config = false });
                return .{ .v2_full = c, .meta = c.head.meta, .partial = c.head.partial, .snapshot = c.head.snapshot, .weights_sha256 = c.head.weights_sha256, .file_bytes = c.head.total_shard_bytes, .record_count = c.head.records.len, .records = c.head.records, .shards = c.head.shards };
            },
        }
    }

    fn close(self: *OpenedMeta, io: Io) void {
        if (self.header_only) |*h| h.deinit();
        if (self.full_file) |*f| f.close(io);
        if (self.v2_header) |*h| h.deinit();
        if (self.v2_full) |*c| c.close(io);
        self.* = undefined;
    }
};

fn readConfigModelType(a: Allocator, io: Io, dir: Io.Dir, check_v2: bool, why: ?*fitq.Why) !struct { model_type: []const u8, sha256: [32]u8 } {
    var file = dir.openFile(io, config_filename, .{}) catch |err| switch (err) {
        error.FileNotFound => return refuse(why, error.MissingConfig, "config.json: missing in FITQ model folder", .{}),
        else => return err,
    };
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return refuse(why, error.MissingConfig, "config.json: not a regular file", .{});
    if (st.size == 0 or st.size > config_max_bytes)
        return refuse(why, error.MissingConfig, "config.json: invalid size {d}", .{st.size});
    const bytes = try a.alloc(u8, @intCast(st.size));
    if (try file.readPositionalAll(io, bytes, 0) != bytes.len) return error.EndOfStream;
    var digest: [32]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch
        return refuse(why, error.MissingConfig, "config.json: invalid JSON", .{});
    defer parsed.deinit();
    if (parsed.value != .object) return refuse(why, error.MissingConfig, "config.json: root is not a JSON object", .{});
    if (check_v2) try fitq.v2.checkConfigObject(parsed.value.object, why);
    const mt = extractModelType(parsed.value.object) orelse
        return refuse(why, error.MissingConfig, "config.json: missing non-empty model_type", .{});
    return .{ .model_type = try a.dupe(u8, mt), .sha256 = digest };
}

fn extractModelType(obj: std.json.ObjectMap) ?[]const u8 {
    if (obj.get("model_type")) |v| if (v == .string and v.string.len > 0) return v.string;
    if (obj.get("text_config")) |tc| if (tc == .object) {
        if (tc.object.get("model_type")) |v| if (v == .string and v.string.len > 0) return v.string;
    };
    return null;
}

fn hasTokenizer(io: Io, dir: Io.Dir) bool {
    for (tokenizer_files) |name| {
        const st = dir.statFile(io, name, .{}) catch continue;
        if (st.kind == .file) return true;
    }
    return false;
}

fn hasChatTemplate(io: Io, dir: Io.Dir) bool {
    for (template_files) |name| {
        const st = dir.statFile(io, name, .{}) catch continue;
        if (st.kind == .file) return true;
    }
    return false;
}

/// The original config.json's digest; null if `got` is not the file `meta` pins (2.0 pins its own in `source_files`).
fn sourceConfig(meta: json.Node, got: [32]u8, is_v2: bool) ?[32]u8 {
    const hex = ((meta.get("model") orelse return got).get("config_sha256") orelse return got).string() orelse return got;
    if (!isLowerHex64(hex)) return null;
    const named = payload.digestOf(hex);
    if (is_v2) if (meta.get("source_files")) |files| if (files.get("config.json")) |pin| {
        const have = (pin.get("sha256") orelse return null).string() orelse return null;
        return if (isLowerHex64(have) and std.mem.eql(u8, &payload.digestOf(have), &got)) named else null;
    };
    return if (std.mem.eql(u8, &named, &got)) named else null;
}

/// Discovers and validates a FITQ 1.0 or 2.0 model folder; returns `null` if `dir` is not a FITQ folder.
pub fn detectModel(gpa: Allocator, io: Io, dir_path: []const u8, opts: ModelOptions) !?ModelInfo {
    var d = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return null;
    defer d.close(io);
    const v1_st: ?Io.File.Stat = d.statFile(io, model_filename, .{}) catch |err| if (err == error.FileNotFound) null else return err;
    const v2_st: ?Io.File.Stat = d.statFile(io, manifest_filename, .{}) catch |err| if (err == error.FileNotFound) null else return err;
    if (v1_st != null and v2_st != null) return refuse(opts.why, error.AmbiguousFolder, "folder mixes model.fitq with fitq_manifest.json", .{});
    if (v1_st == null and v2_st == null) return null;
    const is_v2 = v2_st != null;
    if (if (is_v2) v2_st.?.kind != .file else v1_st.?.kind != .file)
        return refuse(opts.why, error.NotRegularFile, "{s}: not a regular file", .{if (is_v2) manifest_filename else model_filename});
    if (!is_v2) {
        var it = d.iterate();
        while (try it.next(io)) |e| {
            if (e.name.len == 0 or e.name[0] == '.' or (e.kind != .file and e.kind != .sym_link)) continue;
            if (isCompetingWeightFile(e.name)) return refuse(opts.why, error.AmbiguousFolder, "folder mixes model.fitq with {s}", .{e.name});
            if (std.mem.endsWith(u8, e.name, fitq.file_extension) and !std.mem.eql(u8, e.name, model_filename) and !std.mem.eql(u8, e.name, drafter_filename))
                return refuse(opts.why, error.AmbiguousFolder, "folder has extra FITQ file {s} beside model.fitq", .{e.name});
        }
    }

    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const cfg = try readConfigModelType(a, io, d, is_v2, opts.why);
    if (!hasTokenizer(io, d))
        return refuse(opts.why, error.MissingTokenizer, "FITQ model folder missing tokenizer file", .{});

    const weights_path = try std.fs.path.join(a, &.{ dir_path, if (is_v2) manifest_filename else model_filename });
    var opened = if (is_v2) try OpenedMeta.openV2(gpa, io, dir_path, opts.mode, opts.threads, opts.why) else try OpenedMeta.open(gpa, io, weights_path, opts.mode, opts.threads, opts.why);
    defer opened.close(io);
    if (is_v2) try fitq.v2.checkNoCompetingFiles(io, d, opened.shards, opts.why);

    if (opened.meta.get("drafter")) |dr| if (dr.v != .null)
        return refuse(opts.why, error.DrafterNotModel, "contains meta.drafter (use --drafter, not model path)", .{});
    if (opened.partial != null and !opts.allow_partial)
        return refuse(opts.why, error.PartialModel, "meta.partial marks a partial test file, not a complete model", .{});

    const sf_count = try checkSourceFiles(io, if (opts.check_source_files) dir_path else null, opened.meta, opts.why);

    const config_sha256 = sourceConfig(opened.meta, cfg.sha256, is_v2) orelse
        return refuse(opts.why, error.SourceFileMismatch, "config.json: sha256 differs from meta.model.config_sha256", .{});
    if (opened.meta.get("model")) |mn| if (mn.object() != null) {
        if (mn.get("model_type")) |mt| if (mt.string()) |mtype| {
            if (!std.mem.eql(u8, mtype, cfg.model_type))
                return refuse(opts.why, error.SourceFileMismatch, "config.json: model_type '{s}' differs from meta.model.model_type '{s}'", .{ cfg.model_type, mtype });
        };
    };

    const default_code = if (is_v2) try fitq.v2.inferDefaultCode(a, opened.meta, opened.records) else blk: {
        const cnode = opened.meta.get("code") orelse break :blk null;
        const name = (cnode.get("name") orelse break :blk null).string() orelse break :blk null;
        break :blk try a.dupe(u8, name);
    };
    const snapshot = if (opened.snapshot) |s| try a.dupe(u8, s) else null;
    const dir = try a.dupe(u8, dir_path); // before the arena is copied out: a block added later would be lost

    return .{
        .arena = arena,
        .dir = dir,
        .weights_path = weights_path,
        .file_bytes = opened.file_bytes,
        .weights_sha256 = opened.weights_sha256,
        .config_sha256 = config_sha256,
        .model_type = cfg.model_type,
        .snapshot = snapshot,
        .default_code = default_code,
        .record_count = opened.record_count,
        .source_files_verified = sf_count,
        .has_chat_template = hasChatTemplate(io, d),
        .format_version = if (is_v2) 2 else 1,
    };
}

/// Resolves `--drafter <path>` to one `.fitq` file: direct `.fitq`, `drafter.fitq`, or unique `*.fitq` in a folder.
pub fn resolveDrafterPath(gpa: Allocator, io: Io, dir_or_file: []const u8, why: ?*fitq.Why) ![]u8 {
    if (std.mem.endsWith(u8, dir_or_file, fitq.file_extension)) {
        const st = Io.Dir.cwd().statFile(io, dir_or_file, .{}) catch |err| switch (err) {
            error.FileNotFound => return refuse(why, error.DrafterNotFound, "drafter: '{s}' not found", .{dir_or_file}),
            else => return err,
        };
        if (st.kind != .file) return refuse(why, error.NotRegularFile, "drafter: '{s}' is not a regular file", .{dir_or_file});
        return gpa.dupe(u8, dir_or_file);
    }
    var d = Io.Dir.cwd().openDir(io, dir_or_file, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return refuse(why, error.DrafterNotFound, "drafter: '{s}' is not a readable directory", .{dir_or_file}),
        else => return err,
    };
    defer d.close(io);
    var has_drafter = false;
    var other_fitq: ?[]u8 = null;
    defer if (other_fitq) |p| gpa.free(p);
    var other_count: usize = 0;
    var competing: ?[]u8 = null;
    defer if (competing) |p| gpa.free(p);
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.name.len == 0 or e.name[0] == '.') continue;
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (std.mem.eql(u8, e.name, drafter_filename)) {
            has_drafter = true;
            continue;
        }
        if (isCompetingWeightFile(e.name)) {
            if (competing == null) competing = try gpa.dupe(u8, e.name);
            continue;
        }
        if (std.mem.endsWith(u8, e.name, fitq.file_extension)) {
            other_count += 1;
            if (other_fitq == null) other_fitq = try gpa.dupe(u8, e.name);
        }
    }
    if (has_drafter) {
        if (competing) |c|
            return refuse(why, error.DrafterAmbiguous, "drafter folder mixes drafter.fitq with {s}", .{c});
        return std.fs.path.join(gpa, &.{ dir_or_file, drafter_filename });
    }
    if (other_count == 0)
        return refuse(why, error.DrafterNotFound, "drafter folder has no .fitq file", .{});
    if (competing) |c|
        return refuse(why, error.DrafterAmbiguous, "drafter folder mixes FITQ file with {s}", .{c});
    if (other_count > 1)
        return refuse(why, error.DrafterAmbiguous, "drafter folder has {d} .fitq files without drafter.fitq", .{other_count});
    return std.fs.path.join(gpa, &.{ dir_or_file, other_fitq.? });
}

/// Opens and validates a standalone FITQ drafter file's container integrity and `meta.drafter` metadata.
pub fn inspectDrafter(gpa: Allocator, io: Io, path: []const u8, opts: DrafterOptions) !DrafterInfo {
    var opened = try OpenedMeta.open(gpa, io, path, opts.mode, opts.threads, opts.why);
    defer opened.close(io);
    if (opened.partial != null)
        return refuse(opts.why, error.PartialModel, "drafter: meta.partial is set; a drafter file must be complete", .{});
    const dnode = opened.meta.get("drafter") orelse
        return refuse(opts.why, error.NotDrafter, "meta.drafter: missing (not a FITQ drafter file)", .{});
    if (dnode.v == .null)
        return refuse(opts.why, error.NotDrafter, "meta.drafter: null (not a FITQ drafter file)", .{});
    if (dnode.object() == null)
        return refuse(opts.why, error.BadDrafterMeta, "meta.drafter: not an object", .{});
    const target = dnode.get("target") orelse
        return refuse(opts.why, error.BadDrafterMeta, "meta.drafter.target: missing", .{});
    if (target.object() == null)
        return refuse(opts.why, error.BadDrafterMeta, "meta.drafter.target: not an object", .{});
    const mtype = (target.get("model_type") orelse
        return refuse(opts.why, error.BadDrafterMeta, "meta.drafter.target.model_type: missing", .{})).string() orelse
        return refuse(opts.why, error.BadDrafterMeta, "meta.drafter.target.model_type: not a string", .{});
    if (mtype.len == 0)
        return refuse(opts.why, error.BadDrafterMeta, "meta.drafter.target.model_type: empty", .{});
    const cfg_hex = (target.get("config_sha256") orelse
        return refuse(opts.why, error.BadDrafterMeta, "meta.drafter.target.config_sha256: missing", .{})).string() orelse "";
    if (!isLowerHex64(cfg_hex))
        return refuse(opts.why, error.BadDrafterMeta, "meta.drafter.target.config_sha256: not 64 lowercase hex digits", .{});
    const target_weights: ?[32]u8 = blk: {
        const wn = target.get("weights_sha256") orelse break :blk null;
        if (wn.v == .null) break :blk null;
        const whex = wn.string() orelse "";
        if (!isLowerHex64(whex))
            return refuse(opts.why, error.BadDrafterMeta, "meta.drafter.target.weights_sha256: not 64 lowercase hex digits", .{});
        break :blk payload.digestOf(whex);
    };

    const parent = if (opts.check_source_files) (std.fs.path.dirname(path) orelse ".") else null;
    _ = try checkSourceFiles(io, parent, opened.meta, opts.why);

    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const linear = if (dnode.get("linear")) |ln| if (ln.string()) |s| try a.dupe(u8, s) else null else null;
    const prefix = blk: {
        const src = dnode.get("source") orelse break :blk null;
        const p = (src.get("prefix") orelse break :blk null).string() orelse break :blk null;
        break :blk try a.dupe(u8, p);
    };
    const owned_path = try a.dupe(u8, path);
    const owned_model_type = try a.dupe(u8, mtype);
    return .{
        .arena = arena,
        .path = owned_path,
        .file_bytes = opened.file_bytes,
        .weights_sha256 = opened.weights_sha256,
        .target_model_type = owned_model_type,
        .target_config_sha256 = payload.digestOf(cfg_hex),
        .target_weights_sha256 = target_weights,
        .linear = linear,
        .source_prefix = prefix,
        .record_count = opened.record_count,
    };
}

/// Checks that `drafter` pairs with `target` (`model_type`, `config_sha256`, and pinned `weights_sha256` if set).
pub fn pairDrafter(target: *const ModelInfo, drafter: *const DrafterInfo, why: ?*fitq.Why) Refusal!PairingKind {
    if (!std.mem.eql(u8, drafter.target_model_type, target.model_type))
        return refuse(why, error.DrafterTargetMismatch, "drafter target model_type '{s}' differs from target '{s}'", .{ drafter.target_model_type, target.model_type });
    if (!std.mem.eql(u8, &drafter.target_config_sha256, &target.config_sha256))
        return refuse(why, error.DrafterTargetMismatch, "drafter target config_sha256 differs from target config.json", .{});
    if (drafter.target_weights_sha256) |want| {
        if (!std.mem.eql(u8, &want, &target.weights_sha256))
            return refuse(why, error.DrafterTargetMismatch, "drafter target weights_sha256 differs from target model.fitq", .{});
        return .pinned;
    }
    return .generic;
}

/// Discovers and pairs an explicit or bundled standalone FITQ drafter for `target`; null only if unbundled.
pub fn discoverDrafter(gpa: Allocator, io: Io, target: *const ModelInfo, explicit: ?[]const u8, opts: DrafterOptions) !?PairedDrafter {
    if (explicit) |given| {
        const path = try resolveDrafterPath(gpa, io, given, opts.why);
        defer gpa.free(path);
        var info = try inspectDrafter(gpa, io, path, opts);
        errdefer info.deinit();
        const pairing = try pairDrafter(target, &info, opts.why);
        return .{ .info = info, .pairing = pairing, .bundled = false };
    }
    const direct = try std.fs.path.join(gpa, &.{ target.dir, drafter_filename });
    defer gpa.free(direct);
    const nested = try std.fs.path.join(gpa, &.{ target.dir, "drafter", drafter_filename });
    defer gpa.free(nested);
    const has_direct = isRegularFile(io, direct);
    const has_nested = isRegularFile(io, nested);
    if (has_direct and has_nested)
        return refuse(opts.why, error.DrafterAmbiguous, "model folder has both drafter.fitq and drafter/drafter.fitq", .{});
    const chosen = if (has_direct) direct else if (has_nested) nested else return null;
    var info = try inspectDrafter(gpa, io, chosen, opts);
    errdefer info.deinit();
    const pairing = try pairDrafter(target, &info, opts.why);
    return .{ .info = info, .pairing = pairing, .bundled = true };
}

fn isRegularFile(io: Io, path: []const u8) bool {
    const st = Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return st.kind == .file;
}

test {
    _ = @import("fitq_folder_test.zig");
}
