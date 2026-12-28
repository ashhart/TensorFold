//! Model checkpoint collection, Ed25519 key loading, and fail-closed `.tfimage` build/inspect/verify helpers.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const tfimage = @import("tfimage");
const cli_opts = @import("cli_build_options");

pub const Ed25519 = tfimage.signature.Ed25519;

pub const BuildOptions = struct {
    sign_key_path: ?[]const u8 = null,
    name: ?[]const u8 = null,
    family: ?[]const u8 = null,
};

pub const SectionSummary = struct {
    kind: []const u8,
    target: []const u8,
    name: []const u8,
    bytes: u64,
    leaves: u64,
};

pub const Summary = struct {
    image_id: [64]u8,
    engine: []const u8,
    model_name: []const u8,
    model_revision: []const u8,
    model_family: []const u8,
    file_bytes: u64,
    section_count: usize,
    leaf_count: u64,
    weights_bytes: u64,
    signed: bool,
    signer: ?[64]u8,
    targets: []const []const u8,
    sections: []const SectionSummary,
};

/// Loads an Ed25519 signing key pair from a 32/64-byte raw or 64/128-hex key file.
pub fn loadSignKey(a: Allocator, io: Io, path: []const u8, problem: *[]const u8) !?Ed25519.KeyPair {
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4096)) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot read signing key '{s}' ({s})", .{ path, @errorName(e) });
        return null;
    };
    return tfimage.signature.parseKeyPair(raw) catch {
        problem.* = try std.fmt.allocPrint(a, "invalid Ed25519 signing key in '{s}' (expected 32/64 raw bytes or 64/128 hex chars)", .{path});
        return null;
    };
}

/// Loads an Ed25519 public key from a 64-hex literal or a file holding 32 raw bytes or 64 hex chars.
pub fn loadPublicKey(a: Allocator, io: Io, spec: []const u8, problem: *[]const u8) !?Ed25519.PublicKey {
    if (tfimage.signature.parsePublicKey(spec)) |pk| return pk else |_| {}
    const raw = std.Io.Dir.cwd().readFileAlloc(io, spec, a, .limited(4096)) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "invalid --pubkey '{s}' (neither 64 hex chars nor readable key file: {s})", .{ spec, @errorName(e) });
        return null;
    };
    return tfimage.signature.parsePublicKey(raw) catch {
        problem.* = try std.fmt.allocPrint(a, "invalid Ed25519 public key in '{s}' (expected 32 raw bytes or 64 hex chars)", .{spec});
        return null;
    };
}

/// Builds a `.tfimage` atomically from a model directory or `.gguf` file and verifies every payload leaf back.
pub fn buildAndVerify(
    gpa: Allocator,
    a: Allocator,
    io: Io,
    input_path: []const u8,
    out_path: []const u8,
    opts: BuildOptions,
    problem: *[]const u8,
) !?Summary {
    if (!validOutPath(io, out_path)) {
        problem.* = try std.fmt.allocPrint(a, "output path '{s}' must name a regular file, not a directory", .{out_path});
        return null;
    }
    const key: ?Ed25519.KeyPair = if (opts.sign_key_path) |kp|
        (try loadSignKey(a, io, kp, problem)) orelse return null
    else
        null;

    var collected = (try collectModel(a, io, input_path, opts, problem)) orelse return null;
    defer collected.root_dir.close(io);

    const out_parent = std.fs.path.dirname(out_path) orelse ".";
    const out_base = std.fs.path.basename(out_path);
    std.Io.Dir.cwd().createDirPath(io, out_parent) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot create output directory '{s}' ({s})", .{ out_parent, @errorName(e) });
        return null;
    };
    var out_dir = std.Io.Dir.cwd().openDir(io, out_parent, .{}) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot open output directory '{s}' ({s})", .{ out_parent, @errorName(e) });
        return null;
    };
    defer out_dir.close(io);

    const built_id = tfimage.build(gpa, io, out_dir, out_base, .{
        .engine = cli_opts.version,
        .model = collected.model,
        .parts = collected.parts,
        .key = key,
    }) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        problem.* = try std.fmt.allocPrint(a, "failed to build image '{s}' ({s})", .{ out_path, @errorName(e) });
        return null;
    };

    var trust_keys: [1]Ed25519.PublicKey = undefined;
    const trust: tfimage.Trust = if (key) |kp| blk: {
        trust_keys[0] = kp.public_key;
        break :blk .{ .signers = trust_keys[0..1] };
    } else .anyone;
    var mapped = tfimage.Mapped.open(gpa, io, out_dir, out_base, trust) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        problem.* = try std.fmt.allocPrint(a, "read-back verification failed for '{s}' ({s})", .{ out_path, @errorName(e) });
        return null;
    };
    defer mapped.close(gpa, io);
    if (!std.mem.eql(u8, &mapped.image.id, &built_id)) {
        problem.* = "read-back image ID mismatch after build";
        return null;
    }
    mapped.image.verifyAll() catch |e| {
        problem.* = try std.fmt.allocPrint(a, "post-build payload verification failed ({s})", .{@errorName(e)});
        return null;
    };
    return try summarize(a, &mapped);
}

/// Opens and validates header, table, Merkle roots, signature block, and manifest of a `.tfimage`.
pub fn inspectImage(gpa: Allocator, a: Allocator, io: Io, path: []const u8, problem: *[]const u8) !?Summary {
    var loc = (try openParentAndBase(a, io, path, problem)) orelse return null;
    defer loc.dir.close(io);
    var mapped = tfimage.Mapped.open(gpa, io, loc.dir, loc.base, .anyone) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        problem.* = try formatOpenError(a, path, e);
        return null;
    };
    defer mapped.close(gpa, io);
    return try summarize(a, &mapped);
}

/// Performs fail-closed full verification of header, signature trust, Merkle roots, and every payload leaf.
pub fn verifyImage(
    gpa: Allocator,
    a: Allocator,
    io: Io,
    path: []const u8,
    pubkey_spec: ?[]const u8,
    problem: *[]const u8,
) !?Summary {
    var pubkeys: [1]Ed25519.PublicKey = undefined;
    const trust: tfimage.Trust = if (pubkey_spec) |spec| blk: {
        pubkeys[0] = (try loadPublicKey(a, io, spec, problem)) orelse return null;
        break :blk .{ .signers = pubkeys[0..1] };
    } else .anyone;

    var loc = (try openParentAndBase(a, io, path, problem)) orelse return null;
    defer loc.dir.close(io);
    var mapped = tfimage.Mapped.open(gpa, io, loc.dir, loc.base, trust) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        problem.* = try formatOpenError(a, path, e);
        return null;
    };
    defer mapped.close(gpa, io);
    mapped.image.verifyAll() catch |e| {
        problem.* = try std.fmt.allocPrint(a, "verification failed for '{s}': payload Merkle mismatch ({s})", .{ path, @errorName(e) });
        return null;
    };
    return try summarize(a, &mapped);
}

const Collected = struct {
    root_dir: Io.Dir,
    parts: []const tfimage.Part,
    model: tfimage.manifest.Model,
};

fn collectModel(a: Allocator, io: Io, input_path: []const u8, opts: BuildOptions, problem: *[]const u8) !?Collected {
    const st = std.Io.Dir.cwd().statFile(io, input_path, .{}) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot access model input '{s}' ({s})", .{ input_path, @errorName(e) });
        return null;
    };
    if (st.kind == .file) return try collectSingleGguf(a, io, input_path, st.size, opts, problem);
    if (st.kind != .directory) {
        problem.* = try std.fmt.allocPrint(a, "model input '{s}' is neither a directory nor a .gguf file", .{input_path});
        return null;
    }
    return try collectModelDir(a, io, input_path, opts, problem);
}

fn collectSingleGguf(
    a: Allocator,
    io: Io,
    input_path: []const u8,
    size: u64,
    opts: BuildOptions,
    problem: *[]const u8,
) !?Collected {
    if (!endsWithIgnoreCase(input_path, ".gguf")) {
        problem.* = try std.fmt.allocPrint(a, "single-file input '{s}' must be a .gguf checkpoint", .{input_path});
        return null;
    }
    if (size == 0) {
        problem.* = try std.fmt.allocPrint(a, "GGUF file '{s}' is empty", .{input_path});
        return null;
    }
    var loc = (try openParentAndBase(a, io, input_path, problem)) orelse return null;
    var keep_dir = false;
    defer if (!keep_dir) loc.dir.close(io);
    if (!tfimage.layout.portable(loc.base)) {
        problem.* = try std.fmt.allocPrint(a, "GGUF filename '{s}' is not a portable image section name", .{loc.base});
        return null;
    }
    const stem = loc.base[0 .. loc.base.len - 5];
    const name = opts.name orelse if (stem.len > 0) stem else "model";
    const family = opts.family orelse "gguf";
    if (!validManifestText(name, true) or !validManifestText(family, true)) {
        problem.* = "model name and family must be non-empty printable UTF-8";
        return null;
    }
    const parts = try a.alloc(tfimage.Part, 1);
    parts[0] = .{ .kind = .weights, .target = .any, .name = loc.base, .source = .{ .file = .{ .dir = loc.dir, .path = loc.base } } };
    keep_dir = true;
    return .{ .root_dir = loc.dir, .parts = parts, .model = .{ .name = name, .revision = "", .family = family } };
}

const WalkState = struct {
    a: Allocator,
    io: Io,
    root_dir: Io.Dir,
    root_real: []const u8,
    hf_blobs: ?[]const u8,
    parts: std.ArrayList(tfimage.Part) = .empty,
    seen_lower: std.StringHashMapUnmanaged(void) = .empty,
    weight_names: std.StringHashMapUnmanaged(void) = .empty,
    index_files: std.ArrayList([]const u8) = .empty,
    config_rel: ?[]const u8 = null,
    params_rel: ?[]const u8 = null,
    weights_count: usize = 0,
    gguf_weights: usize = 0,
    tokenizer_count: usize = 0,
    problem: *[]const u8,
};

fn collectModelDir(a: Allocator, io: Io, input_path: []const u8, opts: BuildOptions, problem: *[]const u8) !?Collected {
    const root_real = std.Io.Dir.cwd().realPathFileAlloc(io, input_path, a) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot resolve model directory '{s}' ({s})", .{ input_path, @errorName(e) });
        return null;
    };
    var root_dir = std.Io.Dir.cwd().openDir(io, root_real, .{ .iterate = true }) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot open model directory '{s}' ({s})", .{ input_path, @errorName(e) });
        return null;
    };
    var keep_dir = false;
    defer if (!keep_dir) root_dir.close(io);

    var state: WalkState = .{
        .a = a,
        .io = io,
        .root_dir = root_dir,
        .root_real = root_real,
        .hf_blobs = detectHfBlobs(a, io, root_real),
        .problem = problem,
    };
    if (!try walkDir(&state, root_dir, "", 0)) return null;
    if (!try checkCompleteness(&state)) return null;

    const model = (try deriveModelMeta(a, io, root_dir, root_real, &state, opts, problem)) orelse return null;
    keep_dir = true;
    return .{ .root_dir = root_dir, .parts = state.parts.items, .model = model };
}

fn walkDir(state: *WalkState, dir: Io.Dir, prefix: []const u8, depth: usize) !bool {
    var it = dir.iterate();
    while (try it.next(state.io)) |entry| {
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        const rel = if (prefix.len == 0)
            try state.a.dupe(u8, entry.name)
        else
            try std.fmt.allocPrint(state.a, "{s}/{s}", .{ prefix, entry.name });
        if (entry.kind == .directory) {
            if (depth >= 4) continue;
            var sub = dir.openDir(state.io, entry.name, .{ .iterate = true }) catch |e| {
                state.problem.* = try std.fmt.allocPrint(state.a, "cannot open subdirectory '{s}' ({s})", .{ rel, @errorName(e) });
                return false;
            };
            defer sub.close(state.io);
            if (!try walkDir(state, sub, rel, depth + 1)) return false;
            continue;
        }
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        const full = try std.fs.path.join(state.a, &.{ state.root_real, rel });
        const real = std.Io.Dir.cwd().realPathFileAlloc(state.io, full, state.a) catch |e| {
            state.problem.* = try std.fmt.allocPrint(state.a, "cannot resolve '{s}' ({s})", .{ rel, @errorName(e) });
            return false;
        };
        const inside_root = isWithin(real, state.root_real);
        const inside_blobs = if (state.hf_blobs) |b| isWithin(real, b) else false;
        if (!inside_root and !inside_blobs) {
            state.problem.* = try std.fmt.allocPrint(state.a, "refusing symlink outside model directory: '{s}'", .{rel});
            return false;
        }
        const st = std.Io.Dir.cwd().statFile(state.io, real, .{}) catch |e| {
            state.problem.* = try std.fmt.allocPrint(state.a, "cannot stat '{s}' ({s})", .{ rel, @errorName(e) });
            return false;
        };
        if (st.kind != .file) continue;
        const kind = classifyFile(entry.name) orelse continue;
        if (st.size == 0) {
            state.problem.* = try std.fmt.allocPrint(state.a, "model file '{s}' is empty", .{rel});
            return false;
        }
        if (!tfimage.layout.portable(rel)) {
            state.problem.* = try std.fmt.allocPrint(state.a, "non-portable model file name '{s}'", .{rel});
            return false;
        }
        const lower = try std.ascii.allocLowerString(state.a, rel);
        if ((try state.seen_lower.getOrPut(state.a, lower)).found_existing) {
            state.problem.* = try std.fmt.allocPrint(state.a, "case-colliding model file name '{s}'", .{rel});
            return false;
        }
        try state.parts.append(state.a, .{
            .kind = kind,
            .target = .any,
            .name = rel,
            .source = .{ .file = .{ .dir = state.root_dir, .path = rel } },
        });
        if (kind == .weights) {
            state.weights_count += 1;
            if (endsWithIgnoreCase(rel, ".gguf")) state.gguf_weights += 1;
            try state.weight_names.put(state.a, rel, {});
        } else if (kind == .tokenizer) {
            state.tokenizer_count += 1;
        } else if (kind == .config) {
            if (std.mem.eql(u8, rel, "config.json")) state.config_rel = rel;
            if (std.mem.eql(u8, rel, "params.json")) state.params_rel = rel;
            if (endsWithIgnoreCase(rel, ".safetensors.index.json")) try state.index_files.append(state.a, rel);
        }
    }
    return true;
}

fn checkCompleteness(state: *WalkState) !bool {
    if (state.weights_count == 0) {
        state.problem.* = "model directory contains no weight files";
        return false;
    }
    const pure_gguf = state.gguf_weights == state.weights_count and state.config_rel == null and state.params_rel == null;
    if (!pure_gguf) {
        if (state.config_rel == null and state.params_rel == null) {
            state.problem.* = "model directory is missing config.json (or params.json)";
            return false;
        }
        if (state.tokenizer_count == 0) {
            state.problem.* = "model directory is missing tokenizer files";
            return false;
        }
    }
    for (state.index_files.items) |idx_rel| {
        const raw = state.root_dir.readFileAlloc(state.io, idx_rel, state.a, .limited(64 << 20)) catch |e| {
            state.problem.* = try std.fmt.allocPrint(state.a, "cannot read index '{s}' ({s})", .{ idx_rel, @errorName(e) });
            return false;
        };
        const doc = std.json.parseFromSliceLeaky(std.json.Value, state.a, raw, .{}) catch {
            state.problem.* = try std.fmt.allocPrint(state.a, "invalid JSON in index '{s}'", .{idx_rel});
            return false;
        };
        if (doc != .object) {
            state.problem.* = try std.fmt.allocPrint(state.a, "invalid index object in '{s}'", .{idx_rel});
            return false;
        }
        const wm = doc.object.get("weight_map") orelse {
            state.problem.* = try std.fmt.allocPrint(state.a, "index '{s}' is missing weight_map", .{idx_rel});
            return false;
        };
        if (wm != .object) {
            state.problem.* = try std.fmt.allocPrint(state.a, "index '{s}' weight_map is not an object", .{idx_rel});
            return false;
        }
        for (wm.object.values()) |v| {
            if (v != .string or !tfimage.layout.portable(v.string)) {
                state.problem.* = try std.fmt.allocPrint(state.a, "index '{s}' contains invalid shard path", .{idx_rel});
                return false;
            }
            if (!state.weight_names.contains(v.string)) {
                state.problem.* = try std.fmt.allocPrint(state.a, "index '{s}' references missing weight shard '{s}'", .{ idx_rel, v.string });
                return false;
            }
        }
    }
    return true;
}

fn deriveModelMeta(
    a: Allocator,
    io: Io,
    root_dir: Io.Dir,
    root_real: []const u8,
    state: *const WalkState,
    opts: BuildOptions,
    problem: *[]const u8,
) !?tfimage.manifest.Model {
    const hf = parseHfCacheIdentity(a, root_real);
    const base_name = std.fs.path.basename(std.mem.trimEnd(u8, root_real, "/\\"));
    const name = opts.name orelse hf.name orelse if (base_name.len > 0) base_name else "model";
    const revision = hf.revision;
    const family = opts.family orelse try detectFamily(a, io, root_dir, state);
    if (!validManifestText(name, true) or !validManifestText(revision, false) or !validManifestText(family, true)) {
        problem.* = "model manifest fields must be printable UTF-8 with non-empty name and family";
        return null;
    }
    return .{ .name = name, .revision = revision, .family = family };
}

fn detectFamily(a: Allocator, io: Io, root_dir: Io.Dir, state: *const WalkState) ![]const u8 {
    if (state.config_rel) |rel| {
        if (root_dir.readFileAlloc(io, rel, a, .limited(64 << 20))) |raw| {
            if (std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{})) |doc| {
                if (doc == .object) if (doc.object.get("model_type")) |mt| {
                    if (mt == .string and validManifestText(mt.string, true)) return mt.string;
                };
            } else |_| {}
        } else |_| {}
    }
    if (state.params_rel) |rel| {
        if (root_dir.readFileAlloc(io, rel, a, .limited(2 << 20))) |raw| {
            if (std.mem.indexOf(u8, raw, "\"hybrid_layer_pattern\"") != null and std.mem.indexOf(u8, raw, "\"gdp\"") != null) {
                return "mistral_large5";
            }
        } else |_| {}
    }
    if (state.gguf_weights == state.weights_count) return "gguf";
    return "unknown";
}

fn classifyFile(name: []const u8) ?tfimage.Kind {
    if (endsWithIgnoreCase(name, ".safetensors") or endsWithIgnoreCase(name, ".gguf") or endsWithIgnoreCase(name, ".tfq") or endsWithIgnoreCase(name, ".exl3") or endsWithIgnoreCase(name, ".fitq")) return .weights;
    if (endsWithIgnoreCase(name, ".bin") or endsWithIgnoreCase(name, ".pt") or endsWithIgnoreCase(name, ".pth")) {
        if (std.ascii.eqlIgnoreCase(name, "training_args.bin") or std.ascii.eqlIgnoreCase(name, "optimizer.pt") or std.ascii.eqlIgnoreCase(name, "scheduler.pt")) return null;
        return .weights;
    }
    const tokenizers = [_][]const u8{ "tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json", "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt", "chat_template.jinja", "chat_template.json", "sentencepiece.bpe.model", "tiktoken.model", "spiece.model", "tekken.json" };
    for (tokenizers) |tok| if (std.mem.eql(u8, name, tok)) return .tokenizer;
    if (endsWithIgnoreCase(name, ".tiktoken") or endsWithIgnoreCase(name, ".spm") or endsWithIgnoreCase(name, ".jinja")) return .tokenizer;
    const configs = [_][]const u8{ "config.json", "generation_config.json", "params.json", "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json", "image_processor_config.json", "quantize_config.json", "quantization_config.json" };
    for (configs) |cfg| if (std.mem.eql(u8, name, cfg)) return .config;
    if (endsWithIgnoreCase(name, ".safetensors.index.json") or endsWithIgnoreCase(name, ".bin.index.json")) return .config;
    if (std.mem.startsWith(u8, name, "configuration_") and endsWithIgnoreCase(name, ".json")) return .config;
    return null;
}

fn summarize(a: Allocator, mapped: *const tfimage.Mapped) !Summary {
    const m = mapped.image.manifest.value;
    var leaf_count: u64 = 0;
    var weights_bytes: u64 = 0;
    const sections = try a.alloc(SectionSummary, mapped.image.sections.len);
    for (mapped.image.sections, sections) |s, *dst| {
        var tbuf: [tfimage.ChipTarget.text_size]u8 = undefined;
        const target_txt = if (s.target.eql(.any)) "any" else try a.dupe(u8, s.target.text(&tbuf));
        leaf_count += s.leaves.len;
        if (s.kind == .weights) weights_bytes += s.unverified.len;
        dst.* = .{ .kind = @tagName(s.kind), .target = target_txt, .name = try a.dupe(u8, s.name), .bytes = s.unverified.len, .leaves = s.leaves.len };
    }
    const targets = try a.alloc([]const u8, m.targets.len);
    for (m.targets, targets) |t, *dst| dst.* = try a.dupe(u8, t);
    return .{
        .image_id = std.fmt.bytesToHex(mapped.image.id, .lower),
        .engine = try a.dupe(u8, m.engine),
        .model_name = try a.dupe(u8, m.model.name),
        .model_revision = try a.dupe(u8, m.model.revision),
        .model_family = try a.dupe(u8, m.model.family),
        .file_bytes = mapped.map.memory.len,
        .section_count = mapped.image.sections.len,
        .leaf_count = leaf_count,
        .weights_bytes = weights_bytes,
        .signed = mapped.image.signer != null,
        .signer = if (mapped.image.signer) |pk| std.fmt.bytesToHex(pk, .lower) else null,
        .targets = targets,
        .sections = sections,
    };
}

const OpenedParent = struct { dir: Io.Dir, base: []const u8 };

fn openParentAndBase(a: Allocator, io: Io, path: []const u8, problem: *[]const u8) !?OpenedParent {
    if (path.len == 0 or path[path.len - 1] == '/' or path[path.len - 1] == '\\') {
        problem.* = try std.fmt.allocPrint(a, "invalid image path '{s}'", .{path});
        return null;
    }
    const base = std.fs.path.basename(path);
    if (base.len == 0 or std.mem.eql(u8, base, ".") or std.mem.eql(u8, base, "..")) {
        problem.* = try std.fmt.allocPrint(a, "invalid image filename '{s}'", .{path});
        return null;
    }
    const parent = std.fs.path.dirname(path) orelse ".";
    const dir = std.Io.Dir.cwd().openDir(io, parent, .{}) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "cannot open directory for '{s}' ({s})", .{ path, @errorName(e) });
        return null;
    };
    return .{ .dir = dir, .base = base };
}

fn validOutPath(io: Io, out_path: []const u8) bool {
    if (out_path.len == 0 or out_path[out_path.len - 1] == '/' or out_path[out_path.len - 1] == '\\') return false;
    const base = std.fs.path.basename(out_path);
    if (base.len == 0 or std.mem.eql(u8, base, ".") or std.mem.eql(u8, base, "..")) return false;
    if (std.Io.Dir.cwd().statFile(io, out_path, .{})) |st| {
        if (st.kind == .directory) return false;
    } else |_| {}
    return true;
}

fn formatOpenError(a: Allocator, path: []const u8, e: anyerror) ![]const u8 {
    return switch (e) {
        error.FileNotFound => try std.fmt.allocPrint(a, "image file not found: '{s}'", .{path}),
        error.NotAnImage => try std.fmt.allocPrint(a, "'{s}' is not a .tfimage file (bad magic)", .{path}),
        error.UnsupportedVersion => try std.fmt.allocPrint(a, "'{s}' uses an unsupported .tfimage format version", .{path}),
        error.Truncated, error.WrongSize => try std.fmt.allocPrint(a, "'{s}' is truncated or has a mismatched file size", .{path}),
        error.WrongId => try std.fmt.allocPrint(a, "'{s}' failed image ID check (header or section table tampered)", .{path}),
        error.WrongRoot, error.PayloadTampered => try std.fmt.allocPrint(a, "'{s}' failed Merkle integrity verification", .{path}),
        error.Unsigned => try std.fmt.allocPrint(a, "'{s}' is unsigned, but --pubkey requires a signed image", .{path}),
        error.UntrustedSigner => try std.fmt.allocPrint(a, "'{s}' was signed by an untrusted key", .{path}),
        error.BadSignature => try std.fmt.allocPrint(a, "'{s}' has an invalid Ed25519 signature", .{path}),
        error.BadManifest => try std.fmt.allocPrint(a, "'{s}' has a malformed or non-canonical manifest", .{path}),
        else => try std.fmt.allocPrint(a, "cannot open '{s}' ({s})", .{ path, @errorName(e) }),
    };
}

fn detectHfBlobs(a: Allocator, io: Io, root_real: []const u8) ?[]const u8 {
    const snapshots = std.fs.path.dirname(root_real) orelse return null;
    if (!std.mem.eql(u8, std.fs.path.basename(snapshots), "snapshots")) return null;
    const repo_dir = std.fs.path.dirname(snapshots) orelse return null;
    const blobs = std.fs.path.join(a, &.{ repo_dir, "blobs" }) catch return null;
    return std.Io.Dir.cwd().realPathFileAlloc(io, blobs, a) catch null;
}

fn parseHfCacheIdentity(a: Allocator, root_real: []const u8) struct { name: ?[]const u8, revision: []const u8 } {
    const rev = std.fs.path.basename(root_real);
    const snapshots = std.fs.path.dirname(root_real) orelse return .{ .name = null, .revision = "" };
    if (!std.mem.eql(u8, std.fs.path.basename(snapshots), "snapshots")) return .{ .name = null, .revision = "" };
    const repo_dir = std.fs.path.dirname(snapshots) orelse return .{ .name = null, .revision = "" };
    const repo_base = std.fs.path.basename(repo_dir);
    if (!std.mem.startsWith(u8, repo_base, "models--")) return .{ .name = null, .revision = "" };
    const rest = repo_base["models--".len..];
    const sep = std.mem.indexOf(u8, rest, "--") orelse return .{ .name = null, .revision = "" };
    const owner = rest[0..sep];
    const repo = rest[sep + 2 ..];
    if (owner.len == 0 or repo.len == 0) return .{ .name = null, .revision = "" };
    const joined = std.fmt.allocPrint(a, "{s}/{s}", .{ owner, repo }) catch return .{ .name = null, .revision = "" };
    const clean_rev = if (rev.len == 40 and isHex(rev)) rev else "";
    return .{ .name = joined, .revision = clean_rev };
}

fn isHex(s: []const u8) bool {
    for (s) |c| if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F'))) return false;
    return true;
}

fn isWithin(child: []const u8, parent: []const u8) bool {
    if (std.mem.eql(u8, child, parent)) return true;
    if (!std.mem.startsWith(u8, child, parent) or child.len <= parent.len) return false;
    return parent[parent.len - 1] == '/' or parent[parent.len - 1] == '\\' or child[parent.len] == '/' or child[parent.len] == '\\';
}

fn endsWithIgnoreCase(text: []const u8, suffix: []const u8) bool {
    return text.len >= suffix.len and std.ascii.eqlIgnoreCase(text[text.len - suffix.len ..], suffix);
}

fn validManifestText(text: []const u8, require_non_empty: bool) bool {
    if ((require_non_empty and text.len == 0) or !std.unicode.utf8ValidateSlice(text)) return false;
    for (text) |c| if (c < 0x20 or c == 0x7f) return false;
    return true;
}
