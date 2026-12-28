//! Fail-closed `.tfimage` detection, admission, metadata lookup, and byte-exact staging mount for `serve`.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const tfimage = @import("tfimage");

pub const Ed25519 = tfimage.signature.Ed25519;

var mount_seq: std.atomic.Value(u64) = .init(0);

/// Staged payloads can be private weights: owner-only where modes exist, else the platform's default access.
const stage_dir_mode: Io.File.Permissions = if (@hasDecl(Io.File.Permissions, "fromMode")) .fromMode(0o700) else .default_dir;
const stage_file_mode: Io.File.Permissions = if (@hasDecl(Io.File.Permissions, "fromMode")) .fromMode(0o600) else .default_file;

/// True when `path` ends with `.tfimage` (case-insensitive).
pub fn isTfimage(path: []const u8) bool {
    if (path.len <= 8) return false;
    return std.ascii.eqlIgnoreCase(path[path.len - 8 ..], ".tfimage");
}

/// Default staging parent directory for mounted `.tfimage` payloads, matching `start_cli.zig`.
pub fn defaultStageRoot(environ: ?*const std.process.Environ.Map) []const u8 {
    if (comptime builtin.os.tag == .windows) {
        if (environ) |e| return e.get("TEMP") orelse e.get("TMP") orelse ".";
        return ".";
    }
    if (environ) |e| return e.get("TMPDIR") orelse "/tmp";
    return "/tmp";
}

/// Builds a `tfimage.Trust` policy from an optional `--image-pubkey` hex string or key file path.
pub fn loadTrust(
    a: Allocator,
    io: Io,
    pubkey_spec: ?[]const u8,
    slot: *[1]Ed25519.PublicKey,
    problem: *[]const u8,
) !?tfimage.Trust {
    const spec = pubkey_spec orelse return .anyone;
    if (tfimage.signature.parsePublicKey(spec)) |pk| {
        slot[0] = pk;
        return .{ .signers = slot[0..1] };
    } else |_| {}
    const raw = std.Io.Dir.cwd().readFileAlloc(io, spec, a, .limited(4096)) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "invalid --image-pubkey '{s}' ({s})", .{ spec, @errorName(e) });
        return null;
    };
    slot[0] = tfimage.signature.parsePublicKey(raw) catch {
        problem.* = try std.fmt.allocPrint(a, "invalid Ed25519 public key in '{s}'", .{spec});
        return null;
    };
    return .{ .signers = slot[0..1] };
}

/// Verifies a `.tfimage` checkpoint end-to-end (header, signature, Merkle leaves, and checkpoint completeness).
pub fn admitPath(a: Allocator, io: Io, path: []const u8, problem: *[]const u8) !bool {
    var loc = (try openParentAndBase(a, io, path, problem)) orelse return false;
    defer loc.dir.close(io);
    var mapped = tfimage.Mapped.open(a, io, loc.dir, loc.base, .anyone) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        problem.* = try formatOpenError(a, path, e);
        return false;
    };
    defer mapped.close(a, io);
    mapped.image.verifyAll() catch |e| {
        problem.* = try std.fmt.allocPrint(a, "{s}: payload integrity check failed ({s})", .{ path, @errorName(e) });
        return false;
    };
    if (!try validateCheckpoint(a, &mapped.image, problem)) return false;
    problem.* = "";
    return true;
}

/// Reads the raw model_type (or manifest family) from a verified `.tfimage` without staging payloads.
pub fn modelType(a: Allocator, io: Io, path: []const u8, problem: *[]const u8) !?[]const u8 {
    var loc = (try openParentAndBase(a, io, path, problem)) orelse return null;
    defer loc.dir.close(io);
    var mapped = tfimage.Mapped.open(a, io, loc.dir, loc.base, .anyone) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        problem.* = try formatOpenError(a, path, e);
        return null;
    };
    defer mapped.close(a, io);
    if (findSection(&mapped.image, .config, "config.json")) |cfg| {
        const bytes = cfg.read() catch {
            problem.* = try std.fmt.allocPrint(a, "{s}: config.json failed Merkle verification", .{path});
            return null;
        };
        if (std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{})) |doc| {
            if (doc == .object) if (doc.object.get("model_type")) |mt| {
                if (mt == .string and mt.string.len > 0) return try a.dupe(u8, mt.string);
            };
        } else |_| {}
    }
    if (findSection(&mapped.image, .config, "params.json")) |params| {
        const bytes = params.read() catch {
            problem.* = try std.fmt.allocPrint(a, "{s}: params.json failed Merkle verification", .{path});
            return null;
        };
        if (std.mem.indexOf(u8, bytes, "\"hybrid_layer_pattern\"") != null and
            std.mem.indexOf(u8, bytes, "\"gdp\"") != null)
        {
            return "mistral_large5";
        }
    }
    return try a.dupe(u8, mapped.image.manifest.value.model.family);
}

/// Verified, byte-exact staging mount of a `.tfimage` checkpoint, deleted cleanly on `deinit`.
pub const Mount = struct {
    gpa: Allocator,
    root_dir: []const u8,
    serve_path: []const u8,
    model_name: []const u8,
    model_family: []const u8,
    image_id: [32]u8,
    signer: ?[32]u8,
    is_gguf: bool,

    pub fn open(
        gpa: Allocator,
        a: Allocator,
        io: Io,
        path: []const u8,
        trust: tfimage.Trust,
        stage_parent: []const u8,
        problem: *[]const u8,
    ) !?Mount {
        var loc = (try openParentAndBase(a, io, path, problem)) orelse return null;
        defer loc.dir.close(io);
        var mapped = tfimage.Mapped.open(gpa, io, loc.dir, loc.base, trust) catch |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            problem.* = try formatOpenError(a, path, e);
            return null;
        };
        defer mapped.close(gpa, io);
        mapped.image.verifyAll() catch |e| {
            problem.* = try std.fmt.allocPrint(a, "{s}: payload integrity check failed ({s})", .{ path, @errorName(e) });
            return null;
        };
        if (!try validateCheckpoint(a, &mapped.image, problem)) return null;

        const root_dir = (try createUniqueStageDir(gpa, a, io, stage_parent, mapped.image.id, problem)) orelse return null;
        var keep_stage = false;
        defer if (!keep_stage) {
            std.Io.Dir.cwd().deleteTree(io, root_dir) catch {};
            gpa.free(root_dir);
        };
        var stage_dir = std.Io.Dir.cwd().openDir(io, root_dir, .{}) catch |e| {
            problem.* = try std.fmt.allocPrint(a, "cannot open staging directory '{s}' ({s})", .{ root_dir, @errorName(e) });
            return null;
        };
        defer stage_dir.close(io);

        var gguf_rel: ?[]const u8 = null;
        var weights_count: usize = 0;
        var has_config = false;
        for (mapped.image.sections) |section| {
            if (section.kind != .config and section.kind != .tokenizer and section.kind != .weights) continue;
            if (!tfimage.layout.portable(section.name)) {
                problem.* = try std.fmt.allocPrint(a, "{s}: non-portable section name '{s}'", .{ path, section.name });
                return null;
            }
            if (!try extractVerifiedSection(a, io, stage_dir, section, problem)) return null;
            if (section.kind == .weights) {
                weights_count += 1;
                if (endsWithIgnoreCase(section.name, ".gguf")) gguf_rel = section.name;
            } else if (section.kind == .config and (std.mem.eql(u8, section.name, "config.json") or
                std.mem.eql(u8, section.name, "params.json")))
            {
                has_config = true;
            }
        }

        const is_gguf = !has_config and weights_count == 1 and gguf_rel != null;
        const serve_path = if (is_gguf)
            try std.fs.path.join(gpa, &.{ root_dir, gguf_rel.? })
        else
            root_dir;
        errdefer if (is_gguf) gpa.free(serve_path);

        const model_name = try gpa.dupe(u8, mapped.image.manifest.value.model.name);
        errdefer gpa.free(model_name);
        const model_family = try gpa.dupe(u8, mapped.image.manifest.value.model.family);
        errdefer gpa.free(model_family);

        keep_stage = true;
        return .{
            .gpa = gpa,
            .root_dir = root_dir,
            .serve_path = serve_path,
            .model_name = model_name,
            .model_family = model_family,
            .image_id = mapped.image.id,
            .signer = mapped.image.signer,
            .is_gguf = is_gguf,
        };
    }

    pub fn deinit(self: *Mount, io: Io) void {
        std.Io.Dir.cwd().deleteTree(io, self.root_dir) catch {};
        if (self.is_gguf) self.gpa.free(self.serve_path);
        self.gpa.free(self.root_dir);
        self.gpa.free(self.model_name);
        self.gpa.free(self.model_family);
        self.* = undefined;
    }
};

fn extractVerifiedSection(
    a: Allocator,
    io: Io,
    stage_dir: Io.Dir,
    section: tfimage.Section,
    problem: *[]const u8,
) !bool {
    if (std.fs.path.dirname(section.name)) |sub| {
        stage_dir.createDirPath(io, sub) catch |e| {
            problem.* = try std.fmt.allocPrint(a, "cannot create staged subdirectory '{s}' ({s})", .{ sub, @errorName(e) });
            return false;
        };
    }
    var file = stage_dir.createFile(io, section.name, .{ .exclusive = true, .permissions = stage_file_mode }) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot stage '{s}' ({s})", .{ section.name, @errorName(e) });
        return false;
    };
    defer file.close(io);

    var off: usize = 0;
    while (off < section.unverified.len) {
        const chunk_len = @min(section.unverified.len - off, tfimage.merkle.leaf_size);
        const chunk = section.readRange(off, chunk_len) catch |e| {
            problem.* = try std.fmt.allocPrint(a, "section '{s}' failed Merkle verification ({s})", .{ section.name, @errorName(e) });
            return false;
        };
        file.writeStreamingAll(io, chunk) catch |e| {
            problem.* = try std.fmt.allocPrint(a, "cannot write staged '{s}' ({s})", .{ section.name, @errorName(e) });
            return false;
        };
        off += chunk_len;
    }
    return true;
}

fn createUniqueStageDir(
    gpa: Allocator,
    a: Allocator,
    io: Io,
    stage_parent: []const u8,
    image_id: [32]u8,
    problem: *[]const u8,
) !?[]const u8 {
    std.Io.Dir.cwd().createDirPath(io, stage_parent) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot create staging root '{s}' ({s})", .{ stage_parent, @errorName(e) });
        return null;
    };
    var parent_dir = std.Io.Dir.cwd().openDir(io, stage_parent, .{}) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot open staging root '{s}' ({s})", .{ stage_parent, @errorName(e) });
        return null;
    };
    defer parent_dir.close(io);

    const id_hex = std.fmt.bytesToHex(image_id, .lower);
    const now_ns: u64 = @truncate(@as(u96, @bitCast(std.Io.Clock.awake.now(io).toNanoseconds())));
    var attempt: u32 = 0;
    while (attempt < 64) : (attempt += 1) {
        const seq = mount_seq.fetchAdd(1, .monotonic);
        const name = try std.fmt.allocPrint(a, "tfimage-serve-{s}-{x}-{d}", .{ id_hex[0..16], now_ns ^ seq, attempt });
        parent_dir.createDir(io, name, stage_dir_mode) catch |e| switch (e) {
            error.PathAlreadyExists => continue,
            else => {
                problem.* = try std.fmt.allocPrint(a, "cannot create staging directory in '{s}' ({s})", .{ stage_parent, @errorName(e) });
                return null;
            },
        };
        return try std.fs.path.join(gpa, &.{ stage_parent, name });
    }
    problem.* = try std.fmt.allocPrint(a, "cannot allocate unique staging directory in '{s}'", .{stage_parent});
    return null;
}

fn validateCheckpoint(a: Allocator, image: *const tfimage.Image, problem: *[]const u8) !bool {
    var weight_names: std.StringHashMapUnmanaged(void) = .empty;
    var weights_count: usize = 0;
    var gguf_weights: usize = 0;
    var tokenizer_count: usize = 0;
    var has_config = false;

    for (image.sections) |s| {
        if (s.kind == .weights) {
            weights_count += 1;
            if (endsWithIgnoreCase(s.name, ".gguf")) gguf_weights += 1;
            try weight_names.put(a, s.name, {});
        } else if (s.kind == .tokenizer) {
            tokenizer_count += 1;
        } else if (s.kind == .config) {
            if (std.mem.eql(u8, s.name, "config.json") or std.mem.eql(u8, s.name, "params.json")) has_config = true;
        }
    }
    if (weights_count == 0) {
        problem.* = "image contains no weight sections";
        return false;
    }
    const pure_gguf = gguf_weights == weights_count and !has_config;
    if (!pure_gguf) {
        if (!has_config) {
            problem.* = "image is missing config.json (or params.json)";
            return false;
        }
        if (tokenizer_count == 0) {
            problem.* = "image is missing tokenizer sections";
            return false;
        }
    }
    for (image.sections) |s| {
        if (s.kind != .config or !endsWithIgnoreCase(s.name, ".safetensors.index.json")) continue;
        const bytes = s.read() catch {
            problem.* = try std.fmt.allocPrint(a, "index section '{s}' failed Merkle verification", .{s.name});
            return false;
        };
        const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch {
            problem.* = try std.fmt.allocPrint(a, "index section '{s}' is not valid JSON", .{s.name});
            return false;
        };
        if (doc != .object) {
            problem.* = try std.fmt.allocPrint(a, "index section '{s}' is malformed", .{s.name});
            return false;
        }
        const wm = doc.object.get("weight_map") orelse {
            problem.* = try std.fmt.allocPrint(a, "index section '{s}' is missing weight_map", .{s.name});
            return false;
        };
        if (wm != .object) {
            problem.* = try std.fmt.allocPrint(a, "index section '{s}' weight_map is malformed", .{s.name});
            return false;
        }
        for (wm.object.values()) |v| {
            if (v != .string or !weight_names.contains(v.string)) {
                problem.* = try std.fmt.allocPrint(a, "index section '{s}' references missing weight shard", .{s.name});
                return false;
            }
        }
    }
    return true;
}

fn findSection(image: *const tfimage.Image, kind: tfimage.Kind, name: []const u8) ?tfimage.Section {
    for (image.group(kind, .any)) |s| if (std.mem.eql(u8, s.name, name)) return s;
    return null;
}

const OpenedParent = struct { dir: Io.Dir, base: []const u8 };

fn openParentAndBase(a: Allocator, io: Io, path: []const u8, problem: *[]const u8) !?OpenedParent {
    if (path.len == 0 or path[path.len - 1] == '/' or path[path.len - 1] == '\\') {
        problem.* = try std.fmt.allocPrint(a, "invalid .tfimage path '{s}'", .{path});
        return null;
    }
    const base = std.fs.path.basename(path);
    if (base.len == 0 or std.mem.eql(u8, base, ".") or std.mem.eql(u8, base, "..")) {
        problem.* = try std.fmt.allocPrint(a, "invalid .tfimage filename '{s}'", .{path});
        return null;
    }
    const parent = std.fs.path.dirname(path) orelse ".";
    const dir = std.Io.Dir.cwd().openDir(io, parent, .{}) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot open directory for '{s}' ({s})", .{ path, @errorName(e) });
        return null;
    };
    return .{ .dir = dir, .base = base };
}

fn formatOpenError(a: Allocator, path: []const u8, e: anyerror) ![]const u8 {
    return switch (e) {
        error.FileNotFound => try std.fmt.allocPrint(a, "image file not found: '{s}'", .{path}),
        error.NotAnImage => try std.fmt.allocPrint(a, "'{s}' is not a valid .tfimage file", .{path}),
        error.UnsupportedVersion => try std.fmt.allocPrint(a, "'{s}' uses an unsupported .tfimage format version", .{path}),
        error.Truncated, error.WrongSize => try std.fmt.allocPrint(a, "'{s}' is truncated or has a mismatched size", .{path}),
        error.WrongId => try std.fmt.allocPrint(a, "'{s}' failed image ID verification", .{path}),
        error.WrongRoot, error.PayloadTampered => try std.fmt.allocPrint(a, "'{s}' failed Merkle integrity verification", .{path}),
        error.Unsigned => try std.fmt.allocPrint(a, "'{s}' is unsigned, but --image-pubkey requires a signed image", .{path}),
        error.UntrustedSigner => try std.fmt.allocPrint(a, "'{s}' was signed by an untrusted key", .{path}),
        error.BadSignature => try std.fmt.allocPrint(a, "'{s}' has an invalid Ed25519 signature", .{path}),
        error.BadManifest => try std.fmt.allocPrint(a, "'{s}' has a malformed manifest", .{path}),
        else => try std.fmt.allocPrint(a, "cannot open '{s}' ({s})", .{ path, @errorName(e) }),
    };
}

fn endsWithIgnoreCase(text: []const u8, suffix: []const u8) bool {
    if (text.len < suffix.len) return false;
    return std.ascii.eqlIgnoreCase(text[text.len - suffix.len ..], suffix);
}

test "tfimage_loader: extension check is case-insensitive and refuses bare extension" {
    try std.testing.expect(isTfimage("model.tfimage"));
    try std.testing.expect(isTfimage("/var/models/qwen.TFIMAGE"));
    try std.testing.expect(!isTfimage(".tfimage"));
    try std.testing.expect(!isTfimage("model.gguf"));
}
