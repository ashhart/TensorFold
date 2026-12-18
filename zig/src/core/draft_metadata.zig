//! Strict <1ms typed draft-vs-target metadata validation before any drafter weight upload.
const std = @import("std");

pub const max_taps: usize = 16;
pub const max_tokenizer_bytes: usize = 64 << 20;

pub const Family = enum { qwen4, inkling2, generic };
pub const DrafterKind = enum { dflash2, mtp, dspark };
pub const RopeType = enum { default, linear, dynamic, yarn, longrope, unknown };
pub const PositionKind = enum { rope, relative_bias };
pub const RopePolicy = enum { match_target, independent_profile };
pub const TokenizerPolicy = enum { borrow_if_absent, require_both };

pub const Error = error{
    HiddenSizeMismatch,
    InputEncoderWidthMismatch,
    VocabSizeMismatch,
    TokenizerIdentityMismatch,
    MissingTargetDepth,
    TargetDepthMismatch,
    EmptyTapLayers,
    TooManyTapLayers,
    TapLayerOutOfRange,
    DuplicateTapLayer,
    MissingRopeTheta,
    RopeThetaMismatch,
    RopeScalingMismatch,
    MissingMropeSections,
    MropeSectionMismatch,
    InvalidPleInvariants,
    PleMetadataMismatch,
    InvalidHeadGeometry,
    MaskTokenOutOfRange,
    DimensionOverflow,
};

pub const TokenizerError = error{
    TokenizerReadFailed,
    TokenizerTooLarge,
    OutOfMemory,
};

pub const TokenizerDigest = union(enum) {
    absent,
    present: [32]u8,
};

pub const RopeMetadata = struct {
    theta: ?f64 = null,
    rope_type: RopeType = .default,
    factor: f64 = 1.0,
    partial_rotary_factor: ?f64 = null,
    head_dim: ?u32 = null,
    mrope_section: ?[3]u32 = null,
    mrope_interleaved: ?bool = null,
};

pub const PleMetadata = struct {
    enabled: bool = false,
    ple_heads: u32 = 0,
    ple_head_dim: u32 = 0,
    ple_width: u32 = 0,
    ple_layer_count: u32 = 0,
};

pub const TargetMetadata = struct {
    family: Family = .generic,
    position_kind: PositionKind = .rope,
    hidden_size: u32,
    vocab_size: u32,
    unpadded_vocab_size: ?u32 = null,
    effective_depth: u32,
    allow_final_norm_tap: bool = false,
    tokenizer: TokenizerDigest = .absent,
    rope: RopeMetadata = .{},
    ple: PleMetadata = .{},
};

pub const DrafterMetadata = struct {
    kind: DrafterKind = .dflash2,
    hidden_size: ?u32 = null,
    input_encoder_width: ?u32 = null,
    vocab_size: ?u32 = null,
    draft_vocab_size: ?u32 = null,
    declared_target_depth: ?u32 = null,
    tap_layers: []const u32 = &.{},
    mask_token_id: ?u32 = null,
    q_heads: ?u32 = null,
    kv_heads: ?u32 = null,
    tokenizer: TokenizerDigest = .absent,
    tokenizer_policy: TokenizerPolicy = .borrow_if_absent,
    rope: RopeMetadata = .{},
    rope_policy: RopePolicy = .match_target,
    ple: ?PleMetadata = null,
};

pub const DerivedFields = struct {
    target_depth: bool = false,
    input_encoder_width: bool = false,
    vocab_size: bool = false,
    rope_theta: bool = false,
    partial_rotary_factor: bool = false,
    head_dim: bool = false,
    mrope_section: bool = false,
    mrope_interleaved: bool = false,
    ple_head_dim: bool = false,
    tokenizer_borrowed: bool = false,
};

pub const ResolvedMetadata = struct {
    hidden_size: u32,
    input_encoder_width: u32,
    vocab_size: u32,
    effective_depth: u32,
    rope_theta: f64,
    rotary_dim: u32,
    mrope_section: ?[3]u32,
    mrope_interleaved: ?bool,
    ple_heads: u32,
    ple_head_dim: u32,
    ple_width: u32,
    derived: DerivedFields = .{},
};

pub const Diagnostic = struct {
    buf: [256]u8 = undefined,
    len: usize = 0,

    pub fn set(self: *Diagnostic, comptime fmt: []const u8, args: anytype) void {
        var w: std.Io.Writer = .fixed(&self.buf);
        w.print(fmt, args) catch {};
        self.len = w.end;
    }

    pub fn text(self: *const Diagnostic) []const u8 {
        return self.buf[0..self.len];
    }
};

fn fail(diag: ?*Diagnostic, err: Error, comptime fmt: []const u8, args: anytype) Error {
    if (diag) |d| d.set(fmt, args);
    return err;
}

fn validatePle(ple: PleMetadata, depth: u32, derived_hd: *bool, diag: ?*Diagnostic) Error!PleMetadata {
    if (!ple.enabled) {
        if (ple.ple_heads != 0 or ple.ple_head_dim != 0 or ple.ple_width != 0 or ple.ple_layer_count != 0) {
            return fail(diag, error.InvalidPleInvariants, "PLE disabled but nonzero PLE metadata declared", .{});
        }
        return ple;
    }
    if (ple.ple_heads == 0 or ple.ple_width == 0) {
        return fail(diag, error.InvalidPleInvariants, "PLE enabled with zero ple_heads ({d}) or ple_width ({d})", .{ ple.ple_heads, ple.ple_width });
    }
    if (ple.ple_layer_count > depth) {
        return fail(diag, error.InvalidPleInvariants, "ple_layer_count ({d}) exceeds target depth ({d})", .{ ple.ple_layer_count, depth });
    }
    var resolved = ple;
    if (resolved.ple_head_dim == 0) {
        if (resolved.ple_width % resolved.ple_heads != 0) {
            return fail(diag, error.InvalidPleInvariants, "ple_width ({d}) not divisible by ple_heads ({d})", .{ resolved.ple_width, resolved.ple_heads });
        }
        resolved.ple_head_dim = resolved.ple_width / resolved.ple_heads;
        derived_hd.* = true;
    } else {
        const prod = std.math.mul(u32, resolved.ple_heads, resolved.ple_head_dim) catch {
            return fail(diag, error.DimensionOverflow, "ple_heads * ple_head_dim overflow", .{});
        };
        if (prod != resolved.ple_width) {
            return fail(diag, error.InvalidPleInvariants, "ple_heads ({d}) * ple_head_dim ({d}) != ple_width ({d})", .{ resolved.ple_heads, resolved.ple_head_dim, resolved.ple_width });
        }
    }
    return resolved;
}

fn computeRotaryDim(head_dim: u32, factor: f64, diag: ?*Diagnostic) Error!u32 {
    if (head_dim == 0 or head_dim % 2 != 0) {
        return fail(diag, error.InvalidHeadGeometry, "head_dim ({d}) must be positive and even", .{head_dim});
    }
    if (!std.math.isFinite(factor) or factor <= 0.0 or factor > 1.0) {
        return fail(diag, error.RopeScalingMismatch, "partial_rotary_factor ({d}) out of (0, 1]", .{factor});
    }
    const raw = @as(f64, @floatFromInt(head_dim)) * factor;
    if (raw != @floor(raw) or raw <= 0.0 or raw > @as(f64, @floatFromInt(head_dim))) {
        return fail(diag, error.RopeScalingMismatch, "partial_rotary_factor ({d}) * head_dim ({d}) is not an integer", .{ factor, head_dim });
    }
    const rotary: u32 = @intFromFloat(raw);
    if (rotary == 0 or rotary % 2 != 0) {
        return fail(diag, error.RopeScalingMismatch, "rotary_dim ({d}) must be positive and even", .{rotary});
    }
    return rotary;
}

fn validateMrope(sec: [3]u32, rotary_dim: u32, diag: ?*Diagnostic) Error!void {
    const sum01 = std.math.add(u32, sec[0], sec[1]) catch return fail(diag, error.DimensionOverflow, "mrope_section addition overflow", .{});
    const sum = std.math.add(u32, sum01, sec[2]) catch return fail(diag, error.DimensionOverflow, "mrope_section addition overflow", .{});
    const doubled = std.math.mul(u32, sum, 2) catch return fail(diag, error.DimensionOverflow, "mrope_section sum * 2 overflow", .{});
    if (sum == 0 or doubled != rotary_dim) {
        return fail(diag, error.MropeSectionMismatch, "mrope_section sum ({d}) * 2 != rotary_dim ({d})", .{ sum, rotary_dim });
    }
}

fn validateTokenizer(
    target_tok: TokenizerDigest,
    draft_tok: TokenizerDigest,
    policy: TokenizerPolicy,
    derived: *DerivedFields,
    diag: ?*Diagnostic,
) Error!void {
    switch (target_tok) {
        .present => |th| switch (draft_tok) {
            .present => |dh| {
                if (!std.mem.eql(u8, &th, &dh)) {
                    return fail(diag, error.TokenizerIdentityMismatch, "drafter tokenizer.json SHA-256 does not match target", .{});
                }
            },
            .absent => switch (policy) {
                .borrow_if_absent => derived.tokenizer_borrowed = true,
                .require_both => return fail(diag, error.TokenizerIdentityMismatch, "drafter tokenizer.json is absent under require_both policy", .{}),
            },
        },
        .absent => switch (draft_tok) {
            .present => return fail(diag, error.TokenizerIdentityMismatch, "drafter ships tokenizer.json but target tokenizer.json is absent", .{}),
            .absent => switch (policy) {
                .borrow_if_absent => {},
                .require_both => return fail(diag, error.TokenizerIdentityMismatch, "both target and drafter tokenizer.json are absent", .{}),
            },
        },
    }
}

fn validateTargetPosition(target: TargetMetadata, draft: DrafterMetadata, diag: ?*Diagnostic) Error!void {
    if (target.position_kind == .relative_bias) {
        if (draft.rope_policy == .match_target) {
            return fail(diag, error.RopeScalingMismatch, "match_target RoPE policy cannot bind to relative_bias target", .{});
        }
        if (target.rope.mrope_section != null or (target.rope.mrope_interleaved orelse false)) {
            return fail(diag, error.MropeSectionMismatch, "relative_bias target cannot declare mrope_section", .{});
        }
        if (target.rope.head_dim) |thd| {
            if (thd == 0 or thd % 2 != 0) {
                return fail(diag, error.InvalidHeadGeometry, "target head_dim ({d}) must be positive and even", .{thd});
            }
        }
        return;
    }
    if (target.rope.rope_type == .unknown) {
        return fail(diag, error.RopeScalingMismatch, "target declares unknown rope_type", .{});
    }
    if (!std.math.isFinite(target.rope.factor) or target.rope.factor <= 0.0) {
        return fail(diag, error.RopeScalingMismatch, "target rope scaling factor must be finite and positive", .{});
    }
    if (target.rope.theta) |tt| {
        if (!std.math.isFinite(tt) or tt <= 0.0) {
            return fail(diag, error.MissingRopeTheta, "target rope_theta ({d}) must be finite and positive", .{tt});
        }
    }
    if (target.rope.head_dim) |thd| {
        if (thd == 0 or thd % 2 != 0) {
            return fail(diag, error.InvalidHeadGeometry, "target head_dim ({d}) must be positive and even", .{thd});
        }
    }
    if ((target.rope.mrope_interleaved orelse false) and target.rope.mrope_section == null) {
        return fail(diag, error.MissingMropeSections, "target sets mrope_interleaved=true without mrope_section", .{});
    }
    if (target.rope.mrope_section) |tsec| {
        const t_hd = target.rope.head_dim orelse return fail(diag, error.InvalidHeadGeometry, "target mrope_section requires target head_dim", .{});
        const t_pf = target.rope.partial_rotary_factor orelse return fail(diag, error.RopeScalingMismatch, "target mrope_section requires target partial_rotary_factor", .{});
        const t_rotary = try computeRotaryDim(t_hd, t_pf, diag);
        try validateMrope(tsec, t_rotary, diag);
    }
}

const ResolvedRope = struct {
    theta: f64,
    rotary_dim: u32,
    mrope_section: ?[3]u32,
    mrope_interleaved: ?bool,
};

fn validateRope(target: TargetMetadata, draft: DrafterMetadata, derived: *DerivedFields, diag: ?*Diagnostic) Error!ResolvedRope {
    try validateTargetPosition(target, draft, diag);

    const rope_theta = blk: {
        switch (draft.rope_policy) {
            .match_target => {
                const tt = target.rope.theta orelse return fail(diag, error.MissingRopeTheta, "target omitted rope_theta under match_target policy", .{});
                if (draft.rope.theta) |dt| {
                    if (!std.math.isFinite(dt) or dt <= 0.0) {
                        return fail(diag, error.MissingRopeTheta, "drafter rope_theta ({d}) must be finite and positive", .{dt});
                    }
                    if (dt != tt) {
                        return fail(diag, error.RopeThetaMismatch, "drafter rope_theta ({d}) != target rope_theta ({d})", .{ dt, tt });
                    }
                    break :blk dt;
                }
                derived.rope_theta = true;
                break :blk tt;
            },
            .independent_profile => {
                const dt = draft.rope.theta orelse return fail(diag, error.MissingRopeTheta, "drafter omitted rope_theta under independent_profile policy", .{});
                if (!std.math.isFinite(dt) or dt <= 0.0) {
                    return fail(diag, error.MissingRopeTheta, "drafter rope_theta ({d}) must be finite and positive", .{dt});
                }
                break :blk dt;
            },
        }
    };

    if (draft.rope.rope_type == .unknown) {
        return fail(diag, error.RopeScalingMismatch, "drafter declares unknown rope_type", .{});
    }
    if (!std.math.isFinite(draft.rope.factor) or draft.rope.factor <= 0.0) {
        return fail(diag, error.RopeScalingMismatch, "drafter rope scaling factor must be finite and positive", .{});
    }
    if (draft.rope_policy == .match_target) {
        if (draft.rope.rope_type != target.rope.rope_type or draft.rope.factor != target.rope.factor) {
            return fail(diag, error.RopeScalingMismatch, "drafter rope scaling ({s}, {d}) != target ({s}, {d})", .{ @tagName(draft.rope.rope_type), draft.rope.factor, @tagName(target.rope.rope_type), target.rope.factor });
        }
    }

    const eff_head_dim = blk: {
        if (draft.rope.head_dim) |hd| {
            if (hd == 0 or hd % 2 != 0) {
                return fail(diag, error.InvalidHeadGeometry, "drafter head_dim ({d}) must be positive and even", .{hd});
            }
            if (draft.rope_policy == .match_target) {
                if (target.rope.head_dim) |thd| {
                    if (hd != thd) {
                        return fail(diag, error.InvalidHeadGeometry, "drafter head_dim ({d}) != target head_dim ({d})", .{ hd, thd });
                    }
                }
            }
            break :blk hd;
        }
        if (draft.rope_policy == .match_target) {
            if (target.rope.head_dim) |thd| {
                derived.head_dim = true;
                break :blk thd;
            }
        }
        return fail(diag, error.InvalidHeadGeometry, "drafter head_dim is missing", .{});
    };

    const eff_partial = blk: {
        if (draft.rope.partial_rotary_factor) |pf| {
            if (draft.rope_policy == .match_target) {
                if (target.rope.partial_rotary_factor) |tpf| {
                    if (pf != tpf) {
                        return fail(diag, error.RopeScalingMismatch, "drafter partial_rotary_factor ({d}) != target ({d})", .{ pf, tpf });
                    }
                }
            }
            break :blk pf;
        }
        if (draft.rope_policy == .match_target) {
            if (target.rope.partial_rotary_factor) |tpf| {
                derived.partial_rotary_factor = true;
                break :blk tpf;
            }
        }
        return fail(diag, error.RopeScalingMismatch, "drafter partial_rotary_factor is missing", .{});
    };

    const rotary_dim = try computeRotaryDim(eff_head_dim, eff_partial, diag);

    var resolved_interleaved = draft.rope.mrope_interleaved;
    const resolved_mrope: ?[3]u32 = blk: {
        if (draft.rope.mrope_section) |dsec| {
            try validateMrope(dsec, rotary_dim, diag);
            if (draft.rope_policy == .match_target) {
                if (target.rope.mrope_section) |tsec| {
                    if (!std.mem.eql(u32, &dsec, &tsec)) {
                        return fail(diag, error.MropeSectionMismatch, "drafter mrope_section does not match target mrope_section", .{});
                    }
                }
                if (draft.rope.mrope_interleaved != null and target.rope.mrope_interleaved != null and draft.rope.mrope_interleaved.? != target.rope.mrope_interleaved.?) {
                    return fail(diag, error.MropeSectionMismatch, "drafter mrope_interleaved does not match target", .{});
                }
                if (resolved_interleaved == null and target.rope.mrope_interleaved != null) {
                    resolved_interleaved = target.rope.mrope_interleaved;
                    derived.mrope_interleaved = true;
                }
            }
            break :blk dsec;
        }
        if (draft.rope_policy == .match_target) {
            if (target.rope.mrope_section) |tsec| {
                try validateMrope(tsec, rotary_dim, diag);
                if (draft.rope.mrope_interleaved != null and target.rope.mrope_interleaved != null and draft.rope.mrope_interleaved.? != target.rope.mrope_interleaved.?) {
                    return fail(diag, error.MropeSectionMismatch, "drafter mrope_interleaved does not match target", .{});
                }
                derived.mrope_section = true;
                if (resolved_interleaved == null and target.rope.mrope_interleaved != null) {
                    resolved_interleaved = target.rope.mrope_interleaved;
                    derived.mrope_interleaved = true;
                }
                break :blk tsec;
            }
        }
        if (draft.rope.mrope_interleaved orelse false) {
            return fail(diag, error.MissingMropeSections, "mrope_interleaved=true without mrope_section", .{});
        }
        break :blk null;
    };

    return .{
        .theta = rope_theta,
        .rotary_dim = rotary_dim,
        .mrope_section = resolved_mrope,
        .mrope_interleaved = resolved_interleaved,
    };
}

/// Validates drafter metadata against target invariants before any device upload.
pub fn validate(
    target: TargetMetadata,
    draft: DrafterMetadata,
    diag: ?*Diagnostic,
) Error!ResolvedMetadata {
    if (diag) |d| d.len = 0;

    if (target.hidden_size == 0) return fail(diag, error.HiddenSizeMismatch, "target hidden_size is 0", .{});
    if (target.vocab_size == 0) return fail(diag, error.VocabSizeMismatch, "target vocab_size is 0", .{});
    if (target.effective_depth == 0) return fail(diag, error.MissingTargetDepth, "target effective_depth is 0", .{});
    if (target.unpadded_vocab_size) |uv| {
        if (uv == 0 or uv > target.vocab_size) {
            return fail(diag, error.VocabSizeMismatch, "target unpadded_vocab ({d}) exceeds vocab_size ({d})", .{ uv, target.vocab_size });
        }
    }

    var derived: DerivedFields = .{};

    const hidden = draft.hidden_size orelse return fail(diag, error.HiddenSizeMismatch, "drafter hidden_size is missing", .{});
    if (hidden != target.hidden_size) {
        return fail(diag, error.HiddenSizeMismatch, "drafter hidden_size ({d}) != target hidden_size ({d})", .{ hidden, target.hidden_size });
    }

    const vocab = blk: {
        if (draft.vocab_size) |v| {
            if (v == 0 or v != target.vocab_size) {
                return fail(diag, error.VocabSizeMismatch, "drafter vocab_size ({d}) != target vocab_size ({d})", .{ v, target.vocab_size });
            }
            break :blk v;
        }
        if (draft.kind == .mtp) {
            derived.vocab_size = true;
            break :blk target.vocab_size;
        }
        return fail(diag, error.VocabSizeMismatch, "drafter vocab_size is missing", .{});
    };

    if (draft.draft_vocab_size) |dv| {
        if (dv == 0 or dv > vocab) {
            return fail(diag, error.VocabSizeMismatch, "draft_vocab_size ({d}) outside 1..{d}", .{ dv, vocab });
        }
    }

    if (draft.mask_token_id) |mask| {
        if (mask >= vocab) {
            return fail(diag, error.MaskTokenOutOfRange, "mask_token_id ({d}) >= vocab_size ({d})", .{ mask, vocab });
        }
    }

    try validateTokenizer(target.tokenizer, draft.tokenizer, draft.tokenizer_policy, &derived, diag);

    const depth = blk: {
        if (draft.declared_target_depth) |d| {
            if (d != target.effective_depth) {
                return fail(diag, error.TargetDepthMismatch, "drafter target depth ({d}) != target effective_depth ({d})", .{ d, target.effective_depth });
            }
            break :blk d;
        }
        derived.target_depth = true;
        break :blk target.effective_depth;
    };

    if (draft.tap_layers.len > max_taps) {
        return fail(diag, error.TooManyTapLayers, "tap_layers length ({d}) exceeds max ({d})", .{ draft.tap_layers.len, max_taps });
    }
    if ((draft.kind == .dflash2 or draft.kind == .dspark) and draft.tap_layers.len == 0) {
        return fail(diag, error.EmptyTapLayers, "{s} drafter requires at least one tap layer", .{@tagName(draft.kind)});
    }
    for (draft.tap_layers, 0..) |tap, i| {
        const in_bounds = if (target.allow_final_norm_tap) tap <= depth else tap < depth;
        if (!in_bounds) {
            return fail(diag, error.TapLayerOutOfRange, "tap layer ({d}) out of bounds for target depth ({d})", .{ tap, depth });
        }
        for (draft.tap_layers[0..i]) |prev| {
            if (prev == tap) {
                return fail(diag, error.DuplicateTapLayer, "duplicate tap layer id ({d})", .{tap});
            }
        }
    }

    const tap_count: u32 = @intCast(if (draft.tap_layers.len > 0) draft.tap_layers.len else 1);
    const expected_encoder_width = std.math.mul(u32, hidden, tap_count) catch {
        return fail(diag, error.DimensionOverflow, "hidden ({d}) * tap_count ({d}) overflow", .{ hidden, tap_count });
    };
    const encoder_width = blk: {
        if (draft.input_encoder_width) |w| {
            if (w != expected_encoder_width) {
                return fail(diag, error.InputEncoderWidthMismatch, "input_encoder_width ({d}) != hidden ({d}) * taps ({d})", .{ w, hidden, tap_count });
            }
            break :blk w;
        }
        derived.input_encoder_width = true;
        break :blk expected_encoder_width;
    };

    if (draft.q_heads != null or draft.kv_heads != null) {
        const qh = draft.q_heads orelse return fail(diag, error.InvalidHeadGeometry, "drafter q_heads missing", .{});
        const kvh = draft.kv_heads orelse return fail(diag, error.InvalidHeadGeometry, "drafter kv_heads missing", .{});
        if (qh == 0 or kvh == 0 or qh % kvh != 0) {
            return fail(diag, error.InvalidHeadGeometry, "drafter q_heads ({d}) not divisible by kv_heads ({d})", .{ qh, kvh });
        }
    }

    const rope = try validateRope(target, draft, &derived, diag);

    const target_ple = try validatePle(target.ple, depth, &derived.ple_head_dim, diag);
    if (draft.ple) |dple| {
        var ignored_derived = false;
        const checked_dple = try validatePle(dple, depth, &ignored_derived, diag);
        if (checked_dple.enabled != target_ple.enabled or
            checked_dple.ple_heads != target_ple.ple_heads or
            checked_dple.ple_head_dim != target_ple.ple_head_dim or
            checked_dple.ple_width != target_ple.ple_width)
        {
            return fail(diag, error.PleMetadataMismatch, "drafter PLE metadata does not match target PLE invariants", .{});
        }
    }

    return .{
        .hidden_size = hidden,
        .input_encoder_width = encoder_width,
        .vocab_size = vocab,
        .effective_depth = depth,
        .rope_theta = rope.theta,
        .rotary_dim = rope.rotary_dim,
        .mrope_section = rope.mrope_section,
        .mrope_interleaved = rope.mrope_interleaved,
        .ple_heads = target_ple.ple_heads,
        .ple_head_dim = target_ple.ple_head_dim,
        .ple_width = target_ple.ple_width,
        .derived = derived,
    };
}

/// Computes SHA-256 of `<dir>/tokenizer.json` with an explicit byte limit, distinguishing absence from errors.
pub fn hashTokenizerFileLimited(
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    limit: usize,
) TokenizerError!TokenizerDigest {
    const path = std.fs.path.join(a, &.{ dir, "tokenizer.json" }) catch return error.OutOfMemory;
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(limit)) catch |err| switch (err) {
        error.FileNotFound => return .absent,
        error.OutOfMemory => return error.OutOfMemory,
        error.StreamTooLong => return error.TokenizerTooLarge,
        else => return error.TokenizerReadFailed,
    };
    defer a.free(bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return .{ .present = digest };
}

/// Computes SHA-256 of `<dir>/tokenizer.json`, returning `.absent` only on FileNotFound and failing closed on errors.
pub fn hashTokenizerFile(a: std.mem.Allocator, io: std.Io, dir: []const u8) TokenizerError!TokenizerDigest {
    return hashTokenizerFileLimited(a, io, dir, max_tokenizer_bytes);
}
