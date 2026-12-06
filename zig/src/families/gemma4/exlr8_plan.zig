//! Kindling AI's EXLR8 Gemma release: every stored form has an explicit slot or a documented unbound tower.
const std = @import("std");
const shared = @import("qwen_exlr8");
const V = std.json.Value;
pub const Problem = shared.plan.Problem;
pub const default_profile = "bit217";
pub const profile_reason = "unknown Gemma profile; see the release card and FORMAT.md manifests";
pub const Role = enum { target, vocab, ple, audio, vision };
pub const Format = enum { plain, trellis, row_trellis, bf16 };
pub const Entry = struct {
    file: []const u8,
    stored: []const u8,
    canonical: []const u8,
    role: Role,
    layer: ?usize,
    shape: []const usize,
    width: u8 = 0,
    format: Format = .plain,
    selected: bool = true,
    pub fn matrix(e: Entry) bool {
        return e.format != .plain;
    }
};
pub const Plan = struct {
    entries: []const Entry,
    physical: usize,
    matrices: usize,
    profile: []const u8,
    pub fn find(p: Plan, name: []const u8) ?Entry {
        for (p.entries) |e| if (e.selected and std.mem.eql(u8, e.canonical, name)) return e;
        return null;
    }
};
pub fn supports(profile: []const u8) bool {
    return std.mem.eql(u8, profile, "bit217") or std.mem.eql(u8, profile, "bit245") or std.mem.eql(u8, profile, "bit309");
}
pub fn openFile(relative: []const u8) bool {
    return !std.mem.eql(u8, relative, "dense/exlr8-extra-audio.safetensors") and !std.mem.eql(u8, relative, "dense/exlr8-extra-vision.safetensors");
}
fn object(v: ?V) !std.json.ObjectMap {
    const x = v orelse return error.GemmaExlr8Metadata;
    return if (x == .object) x.object else error.GemmaExlr8Metadata;
}
fn string(v: ?V) ![]const u8 {
    const x = v orelse return error.GemmaExlr8Metadata;
    return if (x == .string) x.string else error.GemmaExlr8Metadata;
}
fn dims(a: std.mem.Allocator, value: V) ![]const usize {
    const ar = (try object(value)).get("shape") orelse return error.GemmaExlr8Shape;
    if (ar != .array or ar.array.items.len > 5) return error.GemmaExlr8Shape;
    const out = try a.alloc(usize, ar.array.items.len);
    for (ar.array.items, out) |v, *d| {
        if (v != .integer or v.integer <= 0) return error.GemmaExlr8Shape;
        d.* = std.math.cast(usize, v.integer) orelse return error.GemmaExlr8Shape;
    }
    return out;
}
fn expect(a: std.mem.Allocator, h: std.json.ObjectMap, name: []const u8, dtype: []const u8, shape: []const usize, file: []const u8, why: *Problem) !void {
    const t = h.get(name) orelse {
        why.set(file, name, "missing tensor; FORMAT.md dense/extra records");
        return error.GemmaExlr8MissingTensor;
    };
    if (!std.mem.eql(u8, try string((try object(t)).get("dtype")), dtype) or !std.mem.eql(usize, try dims(a, t), shape)) {
        why.set(file, name, "dtype/shape disagrees with Gemma config and FORMAT.md");
        return error.GemmaExlr8Shape;
    }
    const offsets = (try object(t)).get("data_offsets") orelse return error.GemmaExlr8Shape;
    if (offsets != .array or offsets.array.items.len != 2) return error.GemmaExlr8Shape;
    var bytes: usize = if (std.mem.eql(u8, dtype, "U8")) 1 else if (std.mem.eql(u8, dtype, "U64") or std.mem.eql(u8, dtype, "I64")) 8 else 2;
    for (shape) |d| bytes = try std.math.mul(usize, bytes, d);
    const lo = offsets.array.items[0];
    const hi = offsets.array.items[1];
    if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer or hi.integer - lo.integer != bytes) return error.GemmaExlr8Shape;
}
pub fn projection(name: []const u8, layer: usize) ?[2]usize {
    const dh: usize = if (layer % 6 == 5) 512 else 256;
    if (std.mem.eql(u8, name, "self_attn.q_proj")) return .{ 8 * dh, 2560 };
    if (std.mem.eql(u8, name, "self_attn.k_proj") or std.mem.eql(u8, name, "self_attn.v_proj")) return .{ 2 * dh, 2560 };
    if (std.mem.eql(u8, name, "self_attn.o_proj")) return .{ 2560, 8 * dh };
    if (std.mem.eql(u8, name, "mlp.gate_proj") or std.mem.eql(u8, name, "mlp.up_proj")) return .{ 10240, 2560 };
    if (std.mem.eql(u8, name, "mlp.down_proj")) return .{ 2560, 10240 };
    if (std.mem.eql(u8, name, "per_layer_input_gate")) return .{ 256, 2560 };
    if (std.mem.eql(u8, name, "per_layer_projection")) return .{ 2560, 256 };
    return null;
}
fn plainShape(name: []const u8, layer: usize) ?[]const usize {
    for ([_][]const u8{ "input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight", "post_per_layer_input_norm.weight" }) |n| if (std.mem.eql(u8, name, n)) return &.{2560};
    if (std.mem.eql(u8, name, "layer_scalar")) return &.{1};
    if (std.mem.eql(u8, name, "self_attn.q_norm.weight") or std.mem.eql(u8, name, "self_attn.k_norm.weight")) return if (layer % 6 == 5) &.{512} else &.{256};
    return null;
}
const Builder = struct {
    a: std.mem.Allocator,
    why: *Problem,
    entries: std.ArrayList(Entry) = .empty,
    physical: usize = 0,
    matrices: usize = 0,
    fn matrix(b: *Builder, h: std.json.ObjectMap, file: []const u8, base: []const u8, role: Role, layer: ?usize, selections: ?std.json.ObjectMap, consumed: *std.StringHashMapUnmanaged(void)) !void {
        var name = base;
        var width: u8 = 4;
        var selected = true;
        const width_suffix = std.mem.lastIndexOf(u8, base, ".k");
        if (width_suffix != null and width_suffix.? + 2 < base.len and std.ascii.isDigit(base[width_suffix.? + 2])) {
            const at = width_suffix.?;
            name = base[0..at];
            width = std.fmt.parseInt(u8, base[at + 2 ..], 10) catch return error.GemmaExlr8Width;
            if (width != 2 and width != 3) return error.GemmaExlr8Width;
            const v = selections.?.get(name) orelse {
                b.why.set(file, base, "no documented manifest selection");
                return error.GemmaExlr8Profile;
            };
            selected = v == .integer and v.integer == width;
        }
        const shape: [2]usize = if (role == .target) projection(name, layer.?) orelse {
            b.why.set(file, base, "no Gemma slot; FORMAT.md dense matrix");
            return error.GemmaExlr8Tensor;
        } else if (role == .vocab and std.mem.eql(u8, name, "embed_tokens")) .{ 262144, 2560 } else if (role == .ple and std.mem.eql(u8, name, "model.language_model.embed_tokens_per_layer")) .{ 262144, 10752 } else {
            b.why.set(file, base, "unknown matrix; FORMAT.md extra/vocab names");
            return error.GemmaExlr8Tensor;
        };
        const bf = try std.fmt.allocPrint(b.a, "{s}.bf16", .{base});
        const format: Format = if (h.contains(bf)) .bf16 else if (role == .ple) .row_trellis else .trellis;
        const bf_expected = role == .vocab or (role == .target and (std.mem.startsWith(u8, name, "per_layer_") or (layer.? >= 24 and (std.mem.eql(u8, name, "self_attn.k_proj") or std.mem.eql(u8, name, "self_attn.v_proj")))));
        if ((role == .ple and format != .row_trellis) or (bf_expected and format != .bf16) or (!bf_expected and role != .ple and format != .trellis)) {
            b.why.set(file, base, "stored form disagrees with FORMAT.md and the Gemma release card");
            return error.GemmaExlr8Record;
        }
        if (role == .target and selections.?.contains(name) and name.len == base.len) {
            b.why.set(file, base, "missing width suffix selected by Gemma manifest");
            return error.GemmaExlr8Width;
        }
        if (format == .bf16) width = 0;
        var sharded = shape[0];
        if (format == .trellis and (std.mem.eql(u8, name, "mlp.down_proj") or std.mem.eql(u8, name, "self_attn.o_proj"))) sharded = shape[1];
        const suffixes: []const []const u8 = switch (format) {
            .bf16 => &.{ "record", "checksum", "bf16" },
            .trellis => &.{ "record", "checksum", "trellis.pmcgx", "suh", "svh" },
            .row_trellis => &.{ "record", "checksum", "rows.pmcgx", "suh", "svh" },
            else => unreachable,
        };
        for (suffixes, 0..) |suffix, i| {
            const key = try std.fmt.allocPrint(b.a, "{s}.{s}", .{ base, suffix });
            const shape_: []const usize = switch (i) {
                0 => &.{8},
                1 => &.{(shape[0] + 127) / 128},
                2 => switch (format) {
                    .bf16 => &shape,
                    .trellis => &.{ sharded / 128, (shape[0] * shape[1] * width / 8) / (sharded / 128) },
                    .row_trellis => &.{ shape[0], shape[1] * width / 8 },
                    else => unreachable,
                },
                3 => &.{shape[1]},
                else => &.{shape[0]},
            };
            const actual = if (i == 1 and format == .trellis) &[_]usize{sharded / 128} else shape_;
            try expect(b.a, h, key, if (i == 0) "I64" else if (i == 1) "U64" else if (i == 2 and format != .bf16) "U8" else if (i == 2) "BF16" else "F16", actual, file, b.why);
            try consumed.put(b.a, key, {});
            b.physical += 1;
        }
        const canonical = if (role == .target) try std.fmt.allocPrint(b.a, "language_model.model.layers.{d}.{s}.weight", .{ layer.?, name }) else if (role == .vocab) try b.a.dupe(u8, "language_model.model.embed_tokens.weight") else try b.a.dupe(u8, "language_model.model.embed_tokens_per_layer.weight");
        try b.entries.append(b.a, .{ .file = file, .stored = base, .canonical = canonical, .role = role, .layer = layer, .shape = try b.a.dupe(usize, &shape), .width = width, .format = format, .selected = selected });
        b.matrices += 1;
    }
};
pub fn inspect(a: std.mem.Allocator, headers: V, manifest: V, profile: []const u8, why: *Problem) !Plan {
    why.* = .{};
    const m = try object(manifest);
    if (!supports(profile) or !std.mem.eql(u8, try string(m.get("name")), profile)) {
        why.set("manifest", profile, "unknown profile; card lists bit217, bit245, bit309");
        return error.GemmaExlr8Profile;
    }
    if (!std.mem.eql(u8, try string(m.get("format")), "exlr8-v4-manifest")) return error.GemmaExlr8Profile;
    if ((try object(m.get("layers"))).count() != 0) return error.GemmaExlr8Profile;
    const required = try object(m.get("requires"));
    if (!std.mem.eql(u8, try string(required.get("mixing")), "none")) return error.GemmaExlr8Profile;
    const stores = required.get("stores") orelse return error.GemmaExlr8Profile;
    if (stores != .array or stores.array.items.len != 0) return error.GemmaExlr8Profile;
    const books = required.get("trellis") orelse return error.GemmaExlr8Profile;
    if (books != .array) return error.GemmaExlr8Profile;
    for (books.array.items) |book| {
        const s = try string(book);
        if (!std.mem.eql(u8, s, "k2 pmcgx") and !std.mem.eql(u8, s, "k3 pmcgx") and !std.mem.eql(u8, s, "k4 pmcgx")) {
            why.set("manifest", s, "unsupported book; FORMAT.md codebooks");
            return error.GemmaExlr8Book;
        }
    }
    const dense = try object(m.get("dense"));
    if (dense.count() != 42) return error.GemmaExlr8Profile;
    const catalog = try object(headers);
    var iter = catalog.iterator();
    var seen: [42]bool = @splat(false);
    var b: Builder = .{ .a = a, .why = why };
    while (iter.next()) |item| {
        const file = item.key_ptr.*;
        const h = try object(item.value_ptr.*);
        var role: Role = .target;
        var layer: ?usize = null;
        if (std.mem.startsWith(u8, file, "dense/exlr8-dense-")) {
            if (!std.mem.endsWith(u8, file, ".safetensors")) return error.GemmaExlr8File;
            layer = std.fmt.parseInt(usize, file[18 .. file.len - 12], 10) catch return error.GemmaExlr8File;
            if (layer.? >= 42 or seen[layer.?]) return error.GemmaExlr8File;
            seen[layer.?] = true;
        } else if (std.mem.eql(u8, file, "dense/exlr8-vocab.safetensors")) role = .vocab else if (std.mem.eql(u8, file, "dense/exlr8-extra-ple.safetensors")) role = .ple else if (std.mem.eql(u8, file, "dense/exlr8-extra-audio.safetensors")) role = .audio else if (std.mem.eql(u8, file, "dense/exlr8-extra-vision.safetensors")) role = .vision else {
            why.set(file, "file", "not documented by FORMAT.md or Gemma card");
            return error.GemmaExlr8File;
        }
        const meta = try object(h.get("__metadata__"));
        inline for (.{ .{ "format", "exlr8-v4" }, .{ "hidden_size", "2560" }, .{ "num_hidden_layers", "42" }, .{ "first_moe_layer", "42" }, .{ "n_routed_experts", "0" }, .{ "moe_intermediate_size", "0" }, .{ "model", "Gemma4ForConditionalGeneration" } }) |pair| {
            if (!std.mem.eql(u8, try string(meta.get(pair[0])), pair[1])) {
                why.set(file, pair[0], "Gemma release metadata mismatch");
                return error.GemmaExlr8Metadata;
            }
        }
        var consumed: std.StringHashMapUnmanaged(void) = .empty;
        var selections: ?std.json.ObjectMap = null;
        if (layer) |id| {
            selections = try object(dense.get(try std.fmt.allocPrint(a, "{d}", .{id})));
            if (selections.?.count() != 4) return error.GemmaExlr8Profile;
            for ([_][]const u8{ "self_attn.q_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" }) |name| {
                const v = selections.?.get(name) orelse return error.GemmaExlr8Profile;
                if (v != .integer or (v.integer != 2 and v.integer != 3)) {
                    why.set(file, name, "profile width; Gemma card");
                    return error.GemmaExlr8Width;
                }
                const want: i64 = if (std.mem.eql(u8, profile, "bit309") or (std.mem.eql(u8, profile, "bit245") and std.mem.eql(u8, name, "mlp.down_proj"))) 3 else 2;
                if (v.integer != want) {
                    why.set(file, name, "selection disagrees with the named profile in the Gemma card");
                    return error.GemmaExlr8Width;
                }
                const record = try std.fmt.allocPrint(a, "{s}.k{d}.record", .{ name, v.integer });
                if (!h.contains(record)) {
                    why.set(file, record, "missing selected matrix");
                    return error.GemmaExlr8MissingTensor;
                }
            }
        }
        var trellis = false;
        for (h.keys()) |name| if (std.mem.endsWith(u8, name, ".record")) {
            try b.matrix(h, file, name[0 .. name.len - 7], role, layer, selections, &consumed);
            trellis = trellis or b.entries.items[b.entries.items.len - 1].width != 0;
        };
        if (trellis and !std.mem.eql(u8, try string(meta.get("codebooks")), "pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding")) {
            why.set(file, "codebooks", "unsupported book; FORMAT.md PMCGX definition");
            return error.GemmaExlr8Book;
        }
        for (h.keys()) |name| {
            if (std.mem.eql(u8, name, "__metadata__") or std.mem.startsWith(u8, name, "__pad.") or consumed.contains(name)) continue;
            const shape = try dims(a, h.get(name).?);
            var canonical = name;
            if (role == .target) {
                const want = plainShape(name, layer.?) orelse {
                    why.set(file, name, "no Gemma slot; FORMAT.md stored vectors");
                    return error.GemmaExlr8Tensor;
                };
                try expect(a, h, name, "BF16", want, file, why);
                canonical = try std.fmt.allocPrint(a, "language_model.model.layers.{d}.{s}", .{ layer.?, name });
            } else if (role == .vocab) {
                if (!std.mem.eql(u8, name, "norm.weight")) {
                    why.set(file, name, "unknown vocabulary slot; FORMAT.md");
                    return error.GemmaExlr8Tensor;
                }
                try expect(a, h, name, "BF16", &.{2560}, file, why);
                canonical = "language_model.model.norm.weight";
            } else if (role == .ple) {
                const want: []const usize = if (std.mem.eql(u8, name, "model.language_model.per_layer_model_projection.weight")) &.{ 10752, 2560 } else if (std.mem.eql(u8, name, "model.language_model.per_layer_projection_norm.weight")) &.{256} else {
                    why.set(file, name, "unknown per-layer input; Gemma card/config");
                    return error.GemmaExlr8Tensor;
                };
                try expect(a, h, name, "BF16", want, file, why);
                canonical = try std.mem.concat(a, u8, &.{ "language_model.model.", name[21..] });
            } else try expect(a, h, name, "BF16", shape, file, why);
            try b.entries.append(a, .{ .file = file, .stored = name, .canonical = canonical, .role = role, .layer = layer, .shape = shape });
            b.physical += 1;
        }
    }
    for (seen, 0..) |present, id| if (!present) {
        why.set(try std.fmt.allocPrint(a, "dense/exlr8-dense-{d:0>3}.safetensors", .{id}), "file", "missing layer");
        return error.GemmaExlr8MissingTensor;
    };
    const plan: Plan = .{ .entries = try b.entries.toOwnedSlice(a), .physical = b.physical, .matrices = b.matrices, .profile = profile };
    for (0..42) |id| {
        for ([_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "per_layer_input_gate", "per_layer_projection" }) |name| {
            const key = try std.fmt.allocPrint(a, "language_model.model.layers.{d}.{s}.weight", .{ id, name });
            if (plan.find(key) == null) {
                why.set("dense", key, "missing required projection");
                return error.GemmaExlr8MissingTensor;
            }
        }
        for ([_][]const u8{ "input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight", "post_per_layer_input_norm.weight", "layer_scalar", "self_attn.q_norm.weight", "self_attn.k_norm.weight" }) |name| {
            const key = try std.fmt.allocPrint(a, "language_model.model.layers.{d}.{s}", .{ id, name });
            if (plan.find(key) == null) {
                why.set("dense", key, "missing required vector");
                return error.GemmaExlr8MissingTensor;
            }
        }
    }
    for ([_][]const u8{ "embed_tokens.weight", "norm.weight", "embed_tokens_per_layer.weight", "per_layer_model_projection.weight", "per_layer_projection_norm.weight" }) |name| {
        const key = try std.mem.concat(a, u8, &.{ "language_model.model.", name });
        if (plan.find(key) == null) {
            why.set("dense", key, "missing model tensor");
            return error.GemmaExlr8MissingTensor;
        }
    }
    return plan;
}
pub fn validateMatrix(m: anytype, e: Entry, why: *Problem) !void {
    const format_ok = switch (e.format) {
        .trellis => m.record.format == .trellis,
        .row_trellis => m.record.format == .row_trellis,
        .bf16 => m.record.format == .bf16,
        else => false,
    };
    if (e.format == .row_trellis and (m.record.side != .output or m.record.channels != 1)) {
        why.set(e.file, e.stored, "row trellis side/unit; FORMAT.md row trellis");
        return error.GemmaExlr8Record;
    }
    if (!format_ok or m.record.out != e.shape[0] or m.record.in != e.shape[1] or (e.width != 0 and (m.book != .pmcgx or m.record.halfWidth() != 2 * e.width))) {
        why.set(e.file, e.stored, "record format/book/shape disagrees with Gemma config and manifest");
        return error.GemmaExlr8Record;
    }
}
