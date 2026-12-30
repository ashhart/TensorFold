//! Shared pre-upload metadata and tokenizer validation for Inkling 2 Mini DFlash2, DSpark and Semi-AR loaders.
const std = @import("std");
const dm = @import("core").draft_metadata;
const target_config = @import("config.zig");
const semiar = @import("semiar_config.zig");

pub const ValidateError = dm.Error || dm.TokenizerError || semiar.Error || error{
    BadDFlash2Config,
    NotDFlash2Config,
    DSparkNotConfigured,
};

/// The target as every Inkling 2 drafter's shared checks read it.
fn targetMeta(target: *const target_config.Config, tok: dm.TokenizerDigest) dm.TargetMetadata {
    return .{
        .family = .inkling2,
        .position_kind = .relative_bias,
        .hidden_size = target.text.hidden,
        .vocab_size = target.text.vocab,
        .unpadded_vocab_size = target.text.unpadded_vocab,
        .effective_depth = target.text.visitCount(),
        .allow_final_norm_tap = true,
        .tokenizer = tok,
        .rope = .{ .head_dim = target.text.local.dim },
    };
}

fn readOptU32(o: std.json.ObjectMap, key: []const u8, bad: dm.Error) ValidateError!?u32 {
    const v = o.get(key) orelse return null;
    if (v == .null) return null;
    if (v != .integer or v.integer < 0) return bad;
    if (v.integer > std.math.maxInt(u32)) return error.DimensionOverflow;
    return @intCast(v.integer);
}

fn readOptF64(o: std.json.ObjectMap, key: []const u8, bad: dm.Error) ValidateError!?f64 {
    const v = o.get(key) orelse return null;
    if (v == .null) return null;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |fl| fl,
        else => bad,
    };
}

const MropeOpt = struct {
    section: ?[3]u32 = null,
    interleaved: ?bool = null,
};

fn parseRopeType(o: std.json.ObjectMap) dm.RopeType {
    const v = o.get("rope_type") orelse o.get("type") orelse return .default;
    if (v == .null) return .default;
    if (v != .string) return .unknown;
    if (std.mem.eql(u8, v.string, "default")) return .default;
    if (std.mem.eql(u8, v.string, "linear")) return .linear;
    if (std.mem.eql(u8, v.string, "dynamic")) return .dynamic;
    if (std.mem.eql(u8, v.string, "yarn")) return .yarn;
    if (std.mem.eql(u8, v.string, "longrope")) return .longrope;
    return .unknown;
}

fn checkRopeScalingField(root: std.json.ObjectMap, diag: ?*dm.Diagnostic) ValidateError!void {
    const v = root.get("rope_scaling") orelse return;
    if (v == .null) return;
    if (v != .object) {
        if (diag) |d| d.set("Inkling 2 DFlash2 rope_scaling must be null or default object", .{});
        return error.RopeScalingMismatch;
    }
    if (parseRopeType(v.object) != .default) {
        if (diag) |d| d.set("Inkling 2 DFlash2 executes only default RoPE (rope_scaling unsupported)", .{});
        return error.RopeScalingMismatch;
    }
    const factor = try readOptF64(v.object, "factor", error.RopeScalingMismatch) orelse 1.0;
    if (factor != 1.0) {
        if (diag) |d| d.set("Inkling 2 DFlash2 executes only rope_scaling factor 1.0", .{});
        return error.RopeScalingMismatch;
    }
}

fn parseOptMrope(o: std.json.ObjectMap) ValidateError!MropeOpt {
    var out: MropeOpt = .{};
    if (o.get("mrope_interleaved")) |v| {
        if (v != .null) {
            if (v != .bool) return error.MropeSectionMismatch;
            out.interleaved = v.bool;
        }
    }
    if (o.get("mrope_section")) |v| {
        if (v != .null) {
            if (v != .array or v.array.items.len != 3) return error.MropeSectionMismatch;
            var sec: [3]u32 = undefined;
            for (v.array.items, &sec) |item, *dst| {
                if (item != .integer or item.integer < 0) return error.MropeSectionMismatch;
                if (item.integer > std.math.maxInt(u32)) return error.DimensionOverflow;
                dst.* = @intCast(item.integer);
            }
            out.section = sec;
        }
    }
    return out;
}

/// Validates raw DFlash2 config.json text and tokenizer identity against an Inkling 2 target before weight upload.
pub fn validateDFlash2Json(
    gpa: std.mem.Allocator,
    io: std.Io,
    target: *const target_config.Config,
    target_dir: ?[]const u8,
    drafter_dir: ?[]const u8,
    text: []const u8,
    diag: ?*dm.Diagnostic,
) ValidateError!dm.ResolvedMetadata {
    var doc = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.BadDFlash2Config;
    defer doc.deinit();
    if (doc.value != .object) return error.BadDFlash2Config;
    const root = doc.value.object;
    const arch = root.get("architectures") orelse return error.NotDFlash2Config;
    if (arch != .array or arch.array.items.len == 0 or arch.array.items[0] != .string or
        !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) return error.NotDFlash2Config;
    const dc_val = root.get("dflash_config") orelse return error.BadDFlash2Config;
    if (dc_val != .object) return error.BadDFlash2Config;
    const dc = dc_val.object;

    var taps_buf: [dm.max_taps]u32 = undefined;
    var taps_len: usize = 0;
    if (dc.get("target_layer_ids")) |taps_v| {
        if (taps_v != .array) return error.BadDFlash2Config;
        if (taps_v.array.items.len > dm.max_taps) {
            if (diag) |d| d.set("dflash_config.target_layer_ids length ({d}) exceeds max ({d})", .{ taps_v.array.items.len, dm.max_taps });
            return error.TooManyTapLayers;
        }
        for (taps_v.array.items, 0..) |item, i| {
            if (item != .integer or item.integer < 0) return error.BadDFlash2Config;
            if (item.integer > std.math.maxInt(u32)) return error.DimensionOverflow;
            taps_buf[i] = @intCast(item.integer);
        }
        taps_len = taps_v.array.items.len;
    }

    const rope_obj: std.json.ObjectMap = if (root.get("rope_parameters")) |rp| blk: {
        if (rp != .object) return error.BadDFlash2Config;
        break :blk rp.object;
    } else root;
    const rope_type = parseRopeType(rope_obj);
    const rope_factor = try readOptF64(rope_obj, "factor", error.RopeScalingMismatch) orelse
        try readOptF64(root, "factor", error.RopeScalingMismatch) orelse 1.0;
    const theta = try readOptF64(rope_obj, "rope_theta", error.MissingRopeTheta) orelse
        try readOptF64(root, "rope_theta", error.MissingRopeTheta);
    const partial = try readOptF64(rope_obj, "partial_rotary_factor", error.RopeScalingMismatch) orelse
        try readOptF64(root, "partial_rotary_factor", error.RopeScalingMismatch) orelse 1.0;
    const mrope = try parseOptMrope(rope_obj);

    const target_tok: dm.TokenizerDigest = if (target_dir) |td| try dm.hashTokenizerFile(gpa, io, td) else .absent;
    const draft_tok: dm.TokenizerDigest = if (drafter_dir) |dd| try dm.hashTokenizerFile(gpa, io, dd) else .absent;

    const t_meta = targetMeta(target, target_tok);
    const d_meta: dm.DrafterMetadata = .{
        .kind = .dflash2,
        .hidden_size = try readOptU32(root, "hidden_size", error.HiddenSizeMismatch),
        .input_encoder_width = try readOptU32(dc, "input_encoder_width", error.InputEncoderWidthMismatch),
        .vocab_size = try readOptU32(root, "vocab_size", error.VocabSizeMismatch),
        .draft_vocab_size = try readOptU32(root, "draft_vocab_size", error.VocabSizeMismatch),
        .declared_target_depth = try readOptU32(dc, "num_target_layers", error.TargetDepthMismatch) orelse
            try readOptU32(root, "num_target_layers", error.TargetDepthMismatch),
        .tap_layers = taps_buf[0..taps_len],
        .mask_token_id = try readOptU32(dc, "mask_token_id", error.MaskTokenOutOfRange),
        .q_heads = try readOptU32(root, "num_attention_heads", error.InvalidHeadGeometry),
        .kv_heads = try readOptU32(root, "num_key_value_heads", error.InvalidHeadGeometry),
        .tokenizer = draft_tok,
        .tokenizer_policy = .borrow_if_absent,
        .rope = .{
            .theta = theta,
            .rope_type = rope_type,
            .factor = rope_factor,
            .partial_rotary_factor = partial,
            .head_dim = try readOptU32(root, "head_dim", error.InvalidHeadGeometry),
            .mrope_section = mrope.section,
            .mrope_interleaved = mrope.interleaved,
        },
        .rope_policy = .independent_profile,
    };
    const resolved = try dm.validate(t_meta, d_meta, diag);
    try checkRopeScalingField(root, diag);
    if (rope_type != .default or rope_factor != 1.0) {
        if (diag) |d| d.set("Inkling 2 DFlash2 executes only default unscaled RoPE (got {s}, factor={d})", .{ @tagName(rope_type), rope_factor });
        return error.RopeScalingMismatch;
    }
    if (partial != 1.0 or resolved.rotary_dim != d_meta.rope.head_dim.?) {
        if (diag) |d| d.set("Inkling 2 DFlash2 executes full-width RoPE only (partial_rotary_factor={d} unsupported)", .{partial});
        return error.RopeScalingMismatch;
    }
    if (mrope.section != null or (mrope.interleaved orelse false)) {
        if (diag) |d| d.set("Inkling 2 DFlash2 executes plain 1D RoPE only (M-RoPE declarations unsupported)", .{});
        return error.MropeSectionMismatch;
    }
    return resolved;
}

/// Validates Inkling 2 DSpark metadata from target.mtp without filesystem tokenizer access.
pub fn validateDSparkConfig(target: *const target_config.Config, diag: ?*dm.Diagnostic) ValidateError!dm.ResolvedMetadata {
    const mtp = target.mtp orelse return error.DSparkNotConfigured;
    const t_meta = targetMeta(target, .absent);
    const d_meta: dm.DrafterMetadata = .{
        .kind = .dspark,
        .hidden_size = target.text.hidden,
        .vocab_size = target.text.vocab,
        .tap_layers = mtp.taps[0..mtp.taps_n],
        .q_heads = mtp.q_heads,
        .kv_heads = mtp.kv_heads,
        .rope = .{
            .theta = mtp.rope_theta,
            .rope_type = .default,
            .factor = 1.0,
            .partial_rotary_factor = 1.0,
            .head_dim = mtp.head_dim,
        },
        .rope_policy = .independent_profile,
    };
    return dm.validate(t_meta, d_meta, diag);
}

/// Validates Inkling 2 DSpark metadata and optional tokenizer identity before any weight upload.
pub fn validateDSpark(
    gpa: std.mem.Allocator,
    io: std.Io,
    target: *const target_config.Config,
    target_dir: ?[]const u8,
    drafter_path: []const u8,
    diag: ?*dm.Diagnostic,
) ValidateError!dm.ResolvedMetadata {
    const mtp = target.mtp orelse return error.DSparkNotConfigured;
    const target_tok: dm.TokenizerDigest = if (target_dir) |td| try dm.hashTokenizerFile(gpa, io, td) else .absent;
    const draft_dir: ?[]const u8 = if (std.mem.endsWith(u8, drafter_path, ".safetensors")) blk: {
        const parent = std.fs.path.dirname(drafter_path) orelse break :blk null;
        if (target_dir) |td| if (std.mem.eql(u8, parent, td)) break :blk null;
        break :blk parent;
    } else drafter_path;
    const draft_tok: dm.TokenizerDigest = if (draft_dir) |dd| try dm.hashTokenizerFile(gpa, io, dd) else .absent;
    const t_meta = targetMeta(target, target_tok);
    const d_meta: dm.DrafterMetadata = .{
        .kind = .dspark,
        .hidden_size = target.text.hidden,
        .vocab_size = target.text.vocab,
        .tap_layers = mtp.taps[0..mtp.taps_n],
        .q_heads = mtp.q_heads,
        .kv_heads = mtp.kv_heads,
        .tokenizer = draft_tok,
        .tokenizer_policy = .borrow_if_absent,
        .rope = .{
            .theta = mtp.rope_theta,
            .rope_type = .default,
            .factor = 1.0,
            .partial_rotary_factor = 1.0,
            .head_dim = mtp.head_dim,
        },
        .rope_policy = .independent_profile,
    };
    return dm.validate(t_meta, d_meta, diag);
}

/// The drafter a folder's config.json names; DSpark is everything else, as the loaders' fallback always was.
pub const Kind = enum { dflash2, semiar, dspark };

/// The refusal every engine gives a Semi-AR drafter until one serves the architecture.
pub fn semiARProblem(a: std.mem.Allocator) ![]const u8 {
    return std.fmt.allocPrint(a, "--drafter: no native Inkling 2 Mini engine serves {s} drafters yet ({s})", .{ semiar.architecture, @errorName(error.SemiARArchitectureUnsupported) });
}

/// Says which drafter `dir`'s config.json names, read once, before an engine forks on DFlash2 or DSpark.
pub fn classify(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) Kind {
    if (std.mem.endsWith(u8, dir, ".safetensors")) return .dspark;
    const path = std.fs.path.join(gpa, &.{ dir, "config.json" }) catch return .dspark;
    defer gpa.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return .dspark;
    defer gpa.free(bytes);
    var doc = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return .dspark;
    defer doc.deinit();
    if (doc.value != .object) return .dspark;
    const root = doc.value.object;
    if ((semiar.recognized(root) catch return .semiar) == .yes) return .semiar;
    const arch = root.get("architectures") orelse return .dspark;
    if (arch != .array or arch.array.items.len == 0 or arch.array.items[0] != .string) return .dspark;
    return if (std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) .dflash2 else .dspark;
}

/// Validates a Semi-AR config.json and tokenizer identity against an Inkling 2 target before any weight upload.
pub fn validateSemiARJson(
    gpa: std.mem.Allocator,
    io: std.Io,
    target: *const target_config.Config,
    target_dir: ?[]const u8,
    drafter_dir: ?[]const u8,
    text: []const u8,
    diag: ?*dm.Diagnostic,
) ValidateError!dm.ResolvedMetadata {
    const config = try semiar.parse(gpa, text);
    const target_tok: dm.TokenizerDigest = if (target_dir) |td| try dm.hashTokenizerFile(gpa, io, td) else .absent;
    const draft_tok: dm.TokenizerDigest = if (drafter_dir) |dd| try dm.hashTokenizerFile(gpa, io, dd) else .absent;
    // The shared checks read the same fields for every block drafter.
    const d_meta: dm.DrafterMetadata = .{
        .kind = .dflash2,
        .hidden_size = semiar.hidden,
        .vocab_size = semiar.padded_vocab,
        .declared_target_depth = config.target_layers,
        .tap_layers = &semiar.taps,
        .mask_token_id = semiar.mask,
        .q_heads = semiar.q_heads,
        .kv_heads = semiar.kv_heads,
        .tokenizer = draft_tok,
        .tokenizer_policy = .borrow_if_absent,
        .rope = .{ .theta = semiar.theta, .rope_type = .default, .factor = 1.0, .partial_rotary_factor = 1.0, .head_dim = semiar.head_dim },
        .rope_policy = .independent_profile,
    };
    return dm.validate(targetMeta(target, target_tok), d_meta, diag);
}
