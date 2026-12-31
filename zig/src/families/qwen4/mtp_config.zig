//! Whether a Qwen4 config's MTP head is the one the native drafter runs; plain decoding never asks.
const std = @import("std");
const dm = @import("core").draft_metadata;
const cfg = @import("config.zig");
const f = @import("fields.zig");

pub const MropeFields = struct {
    section: ?[3]u32 = null,
    interleaved: ?bool = null,
};

fn parseMropeSection(val: std.json.Value) dm.Error![3]u32 {
    if (val != .array or val.array.items.len != 3) return error.MropeSectionMismatch;
    var out: [3]u32 = undefined;
    for (val.array.items, &out) |item, *dst| {
        if (item != .integer or item.integer < 0) return error.MropeSectionMismatch;
        if (item.integer > std.math.maxInt(u32)) return error.DimensionOverflow;
        dst.* = @intCast(item.integer);
    }
    return out;
}

/// Parses declared M-RoPE fields from a Qwen4 rope_parameters object, refusing unrepresentable values.
pub fn parseMropeObject(obj: f.Object) dm.Error!MropeFields {
    var out: MropeFields = .{};
    if (obj.get("mrope_interleaved")) |v| {
        if (v != .null) {
            if (v != .bool) return error.MropeSectionMismatch;
            out.interleaved = v.bool;
        }
    }
    if (obj.get("mrope_section")) |v| {
        if (v != .null) out.section = try parseMropeSection(v);
    }
    return out;
}

/// Parses declared M-RoPE fields from a Qwen4 target text_config object, refusing unrepresentable values.
pub fn parseTargetMrope(text: f.Object) dm.Error!MropeFields {
    const rope = text.get("rope_parameters") orelse return .{};
    if (rope == .null) return .{};
    if (rope != .object) return error.RopeScalingMismatch;
    return parseMropeObject(rope.object);
}

fn parseOptU32(obj: f.Object, key: []const u8, bad: dm.Error) dm.Error!?u32 {
    const v = obj.get(key) orelse return null;
    if (v == .null) return null;
    if (v != .integer or v.integer <= 0) return bad;
    if (v.integer > std.math.maxInt(u32)) return error.DimensionOverflow;
    return @intCast(v.integer);
}

fn parseOptF64(obj: f.Object, key: []const u8, bad: dm.Error) dm.Error!?f64 {
    const v = obj.get(key) orelse return null;
    if (v == .null) return null;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |fl| fl,
        else => bad,
    };
}

const RefusalKind = union(enum) {
    ok,
    static: []const u8,
    validated: struct { err: dm.Error, diag: dm.Diagnostic },
};

fn evaluate(c: *const cfg.Config) RefusalKind {
    if (c.mtp_layers == 0) return .{ .static = "the checkpoint declares no MTP layer (mtp_num_hidden_layers is 0)" };
    if (c.experts == 0) return .{ .static = "MTP drafting needs a routed Qwen4 checkpoint" };
    if (c.mtp_layers != 1) return .{ .static = "mtp_num_hidden_layers must be 1" };
    if (c.text.get("mtp_use_dedicated_embeddings")) |v| if (!(v == .null or (v == .bool and !v.bool)))
        return .{ .static = "mtp_use_dedicated_embeddings must be false" };

    var mtp_theta: ?f64 = null;
    var mtp_partial: ?f64 = null;
    var mtp_head_dim: ?u32 = null;
    var mtp_hidden: ?u32 = null;
    var mtp_vocab: ?u32 = null;
    var mtp_mrope: MropeFields = .{};

    if (c.text.get("mtp")) |m| {
        if (m != .null) {
            if (m != .object) return .{ .static = "mtp must be an object" };
            if (m.object.get("num_hidden_layers")) |v| if (!(v == .integer and v.integer == 1))
                return .{ .static = "mtp.num_hidden_layers must be 1" };
            if (m.object.get("layer_types")) |v| if (v != .array or v.array.items.len != 1 or !f.word(v.array.items[0], "full_attention"))
                return .{ .static = "mtp.layer_types must be [full_attention]" };
            if (m.object.get("rope_theta")) |v| {
                var p: cfg.Problem = .{};
                const theta = f.number(v, "mtp.rope_theta", &p) catch return .{ .static = "mtp.rope_theta must be a number" };
                mtp_theta = theta;
            }
            if (m.object.get("mtp_use_hidden_state_from_layer")) |v| if (v != .null)
                return .{ .static = "mtp.mtp_use_hidden_state_from_layer must be null" };
            mtp_partial = parseOptF64(m.object, "partial_rotary_factor", error.RopeScalingMismatch) catch |err| {
                var diag: dm.Diagnostic = .{};
                diag.set("mtp.partial_rotary_factor is not a valid number", .{});
                return .{ .validated = .{ .err = err, .diag = diag } };
            };
            mtp_head_dim = parseOptU32(m.object, "head_dim", error.InvalidHeadGeometry) catch |err| {
                var diag: dm.Diagnostic = .{};
                diag.set("mtp.head_dim is not a valid positive u32", .{});
                return .{ .validated = .{ .err = err, .diag = diag } };
            };
            mtp_hidden = parseOptU32(m.object, "hidden_size", error.HiddenSizeMismatch) catch |err| {
                var diag: dm.Diagnostic = .{};
                diag.set("mtp.hidden_size is not a valid positive u32", .{});
                return .{ .validated = .{ .err = err, .diag = diag } };
            };
            mtp_vocab = parseOptU32(m.object, "vocab_size", error.VocabSizeMismatch) catch |err| {
                var diag: dm.Diagnostic = .{};
                diag.set("mtp.vocab_size is not a valid positive u32", .{});
                return .{ .validated = .{ .err = err, .diag = diag } };
            };
            mtp_mrope = parseMropeObject(m.object) catch |err| {
                var diag: dm.Diagnostic = .{};
                diag.set("mtp.mrope_section or mtp.mrope_interleaved is invalid", .{});
                return .{ .validated = .{ .err = err, .diag = diag } };
            };
        }
    }

    const target_mrope = parseTargetMrope(c.text) catch |err| {
        var diag: dm.Diagnostic = .{};
        diag.set("rope_parameters.mrope_section or mrope_interleaved is invalid", .{});
        return .{ .validated = .{ .err = err, .diag = diag } };
    };

    const t_ple: dm.PleMetadata = if (c.ple_count > 0) blk: {
        const ple_width = std.math.cast(u32, c.ple_dim) orelse {
            var diag: dm.Diagnostic = .{};
            diag.set("ple_embed_dim exceeds u32", .{});
            return .{ .validated = .{ .err = error.DimensionOverflow, .diag = diag } };
        };
        break :blk .{
            .enabled = true,
            .ple_heads = @intCast((c.ngram - 1) * c.ngram_heads),
            .ple_head_dim = 0,
            .ple_width = ple_width,
            .ple_layer_count = @intCast(c.ple_count),
        };
    } else .{};
    const t_meta: dm.TargetMetadata = .{
        .family = .qwen4,
        .position_kind = .rope,
        .hidden_size = @intCast(c.hidden),
        .vocab_size = @intCast(c.vocab),
        .effective_depth = @intCast(c.layers),
        .rope = .{
            .theta = c.theta,
            .rope_type = .default,
            .factor = 1.0,
            .partial_rotary_factor = @as(f64, @floatFromInt(c.rotary)) / @as(f64, @floatFromInt(c.head_dim)),
            .head_dim = @intCast(c.head_dim),
            .mrope_section = target_mrope.section,
            .mrope_interleaved = target_mrope.interleaved,
        },
        .ple = t_ple,
    };
    const d_meta: dm.DrafterMetadata = .{
        .kind = .mtp,
        .hidden_size = mtp_hidden orelse @as(u32, @intCast(c.hidden)),
        .vocab_size = mtp_vocab,
        .rope = .{
            .theta = mtp_theta,
            .rope_type = .default,
            .factor = 1.0,
            .partial_rotary_factor = mtp_partial,
            .head_dim = mtp_head_dim,
            .mrope_section = mtp_mrope.section,
            .mrope_interleaved = mtp_mrope.interleaved,
        },
        .rope_policy = .match_target,
    };
    var diag: dm.Diagnostic = .{};
    _ = dm.validate(t_meta, d_meta, &diag) catch |err| {
        return .{ .validated = .{ .err = err, .diag = diag } };
    };
    return .ok;
}

/// Validates MTP metadata against the target and records the named error and diagnostic in `why`.
pub fn check(c: *const cfg.Config, why: *cfg.Problem) !void {
    switch (evaluate(c)) {
        .ok => return,
        .static => |reason| return why.reject(reason),
        .validated => |v| {
            if (v.err == error.RopeThetaMismatch) return why.reject("mtp.rope_theta must equal the model's rope_theta");
            var buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&buf, "mtp ({s}): {s}", .{ @errorName(v.err), v.diag.text() }) catch @errorName(v.err);
            return why.reject(msg);
        },
    }
}

/// Null: exactly one full-attention MTP layer on the model's own embeddings, RoPE and final hidden rows.
pub fn refusal(c: *const cfg.Config) ?[]const u8 {
    return switch (evaluate(c)) {
        .ok => null,
        .static => |reason| reason,
        .validated => |v| switch (v.err) {
            error.RopeThetaMismatch => "mtp.rope_theta must equal the model's rope_theta",
            error.DimensionOverflow => "mtp: DimensionOverflow in target/drafter metadata",
            error.MropeSectionMismatch => "mtp: MropeSectionMismatch in mrope_section layout",
            error.MissingMropeSections => "mtp: MissingMropeSections for mrope_interleaved=true",
            error.InvalidPleInvariants, error.PleMetadataMismatch => "mtp: InvalidPleInvariants in target PLE metadata",
            error.RopeScalingMismatch => "mtp: RopeScalingMismatch in partial_rotary_factor or scaling",
            error.InvalidHeadGeometry => "mtp: InvalidHeadGeometry in head_dim",
            error.HiddenSizeMismatch => "mtp: HiddenSizeMismatch against target",
            error.VocabSizeMismatch => "mtp: VocabSizeMismatch against target",
            else => "mtp: drafter metadata does not match target",
        },
    };
}

test "Qwen4 MTP config: the published head is admitted; any other shape names its field" {
    const a = std.testing.allocator;
    const Case = struct { mtp: []const u8, want: ?[]const u8 };
    const cases = [_]Case{
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"hybrid\": true, \"layer_types\": [\"full_attention\"], \"num_hidden_layers\": 1, \"rope_theta\": 10000, \"mtp_use_hidden_state_from_layer\": null}, \"mtp_use_dedicated_embeddings\": false", .want = null },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1", .want = null },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp\": null", .want = null },
        .{ .mtp = "\"mtp_num_hidden_layers\": 0", .want = "the checkpoint declares no MTP layer (mtp_num_hidden_layers is 0)" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 2", .want = "mtp_num_hidden_layers must be 1" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp_use_dedicated_embeddings\": true", .want = "mtp_use_dedicated_embeddings must be false" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"layer_types\": [\"linear_attention\"]}", .want = "mtp.layer_types must be [full_attention]" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"rope_theta\": 1}", .want = "mtp.rope_theta must equal the model's rope_theta" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"num_hidden_layers\": 2}", .want = "mtp.num_hidden_layers must be 1" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"mtp_use_hidden_state_from_layer\": 3}", .want = "mtp.mtp_use_hidden_state_from_layer must be null" },
    };
    for (cases) |case| {
        const text = try @import("mtp_fixture.zig").config(a, case.mtp);
        defer a.free(text);
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, text, &p);
        defer c.deinit();
        const got = refusal(&c);
        if (case.want) |want| try std.testing.expectEqualStrings(want, got.?) else try std.testing.expect(got == null);
    }
}

test "Qwen4 MTP config: absent or null mtp object still validates target mrope and overflow invariants" {
    const a = std.testing.allocator;
    const base = try @import("mtp_fixture.zig").config(a, "\"mtp_num_hidden_layers\": 1");
    defer a.free(base);

    const bad_sum = try std.mem.replaceOwned(u8, a, base, "\"partial_rotary_factor\":0.5", "\"partial_rotary_factor\":0.5,\"mrope_section\":[2,2,2]");
    defer a.free(bad_sum);
    var p: cfg.Problem = .{};
    var c1 = try cfg.parse(a, bad_sum, &p);
    defer c1.deinit();
    var why: cfg.Problem = .{};
    try std.testing.expectError(error.UnsupportedQwen4, check(&c1, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.name(), "MropeSectionMismatch") != null);

    const bad_double = try std.mem.replaceOwned(u8, a, base, "\"partial_rotary_factor\":0.5", "\"partial_rotary_factor\":0.5,\"mrope_section\":[2147483648,0,0]");
    defer a.free(bad_double);
    var c2 = try cfg.parse(a, bad_double, &p);
    defer c2.deinit();
    try std.testing.expectError(error.UnsupportedQwen4, check(&c2, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.name(), "DimensionOverflow") != null);

    const bad_u32 = try std.mem.replaceOwned(u8, a, base, "\"partial_rotary_factor\":0.5", "\"partial_rotary_factor\":0.5,\"mrope_section\":[5000000000,0,0]");
    defer a.free(bad_u32);
    var c3 = try cfg.parse(a, bad_u32, &p);
    defer c3.deinit();
    try std.testing.expectError(error.UnsupportedQwen4, check(&c3, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.name(), "DimensionOverflow") != null);

    const bad_interleaved = try std.mem.replaceOwned(u8, a, base, "\"partial_rotary_factor\":0.5", "\"partial_rotary_factor\":0.5,\"mrope_interleaved\":true");
    defer a.free(bad_interleaved);
    var c4 = try cfg.parse(a, bad_interleaved, &p);
    defer c4.deinit();
    try std.testing.expectError(error.UnsupportedQwen4, check(&c4, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.name(), "MissingMropeSections") != null);

    const good_mrope = try std.mem.replaceOwned(u8, a, base, "\"partial_rotary_factor\":0.5", "\"partial_rotary_factor\":0.5,\"mrope_section\":[1,1,0],\"mrope_interleaved\":true");
    defer a.free(good_mrope);
    var c5 = try cfg.parse(a, good_mrope, &p);
    defer c5.deinit();
    try check(&c5, &why);

    // Without M-RoPE sections, a mismatched explicit mtp.head_dim still fails closed under match_target.
    const bad_hd_text = try @import("mtp_fixture.zig").config(a, "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"head_dim\": 16}");
    defer a.free(bad_hd_text);
    var c6 = try cfg.parse(a, bad_hd_text, &p);
    defer c6.deinit();
    try std.testing.expectError(error.UnsupportedQwen4, check(&c6, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.name(), "InvalidHeadGeometry") != null);

    const good_hd_text = try @import("mtp_fixture.zig").config(a, "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"head_dim\": 8}");
    defer a.free(good_hd_text);
    var c7 = try cfg.parse(a, good_hd_text, &p);
    defer c7.deinit();
    try check(&c7, &why);
}

test "qwen4 mtp config: ple_embed_dim exceeding u32 fails closed with DimensionOverflow" {
    const a = std.testing.allocator;
    const base = try @import("mtp_fixture.zig").config(a, "\"mtp_num_hidden_layers\": 1");
    defer a.free(base);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, base, &p);
    defer c.deinit();
    c.ple_dim = @as(usize, std.math.maxInt(u32)) + 1;
    var why: cfg.Problem = .{};
    try std.testing.expectError(error.UnsupportedQwen4, check(&c, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.name(), "DimensionOverflow") != null);
}
