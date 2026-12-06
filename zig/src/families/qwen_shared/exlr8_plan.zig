//! Qwen3.8-27B EXLR8 tensor placement shared by its Metal and CUDA adapters; no device allocation occurs here.
const std = @import("std");
const V = std.json.Value;
const shapes = @import("exlr8_shapes.zig");
pub const hidden = shapes.hidden;
pub const intermediate = shapes.intermediate;
pub const vocab = shapes.vocab;
pub const layers = shapes.layers;
pub const projection = shapes.projection;
const linear = shapes.linear;
const plainShape = shapes.plainShape;
const mtpShape = shapes.mtpShape;
const visionShape = shapes.visionShape;
pub const Role = enum { target, vocab, mtp, vision };
pub const Entry = struct {
    file: []const u8,
    stored: []const u8,
    canonical: []const u8,
    role: Role,
    layer: ?usize,
    shape: []const usize,
    width: u8 = 0,
    pub fn matrix(e: Entry) bool {
        return e.width != 0;
    }
};
pub const Problem = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,
    pub fn text(p: *const Problem) []const u8 {
        return p.buf[0..p.len];
    }
    pub fn set(p: *Problem, file: []const u8, tensor: []const u8, reason: []const u8) void {
        const msg = std.fmt.bufPrint(&p.buf, "EXLR8 {s}: {s}: {s}", .{ file, tensor, reason }) catch "EXLR8 tensor diagnostic too long";
        if (msg.ptr != &p.buf) @memcpy(p.buf[0..msg.len], msg);
        p.len = msg.len;
    }
};
pub const Plan = struct {
    entries: []const Entry,
    physical: usize,
    matrices: usize,
    profile: []const u8,
    pub fn find(p: Plan, canonical: []const u8) ?Entry {
        for (p.entries) |e| if (std.mem.eql(u8, e.canonical, canonical)) return e;
        return null;
    }
};
fn object(v: ?V) !std.json.ObjectMap {
    const x = v orelse return error.QwenExlr8Metadata;
    return if (x == .object) x.object else error.QwenExlr8Metadata;
}
fn string(v: ?V) ![]const u8 {
    const x = v orelse return error.QwenExlr8Metadata;
    return if (x == .string) x.string else error.QwenExlr8Metadata;
}
fn shape(a: std.mem.Allocator, t: V) ![]const usize {
    const o = try object(t);
    const ar = o.get("shape") orelse return error.QwenExlr8Shape;
    if (ar != .array or ar.array.items.len == 0 or ar.array.items.len > 5) return error.QwenExlr8Shape;
    const dims = try a.alloc(usize, ar.array.items.len);
    for (ar.array.items, dims) |item, *dim| {
        if (item != .integer or item.integer <= 0) return error.QwenExlr8Shape;
        dim.* = std.math.cast(usize, item.integer) orelse return error.QwenExlr8Shape;
    }
    return dims;
}
fn matches(a: std.mem.Allocator, header: std.json.ObjectMap, name: []const u8, dtype: []const u8, dims: []const usize, why: *Problem, file: []const u8) !void {
    const t = header.get(name) orelse {
        why.set(file, name, "missing tensor");
        return error.QwenExlr8MissingTensor;
    };
    const actual_shape = shape(a, t) catch |err| {
        why.set(file, name, "malformed shape");
        return err;
    };
    const actual_dtype = string((try object(t)).get("dtype")) catch |err| {
        why.set(file, name, "missing dtype");
        return err;
    };
    if (!std.mem.eql(u8, actual_dtype, dtype) or !std.mem.eql(usize, actual_shape, dims)) {
        why.set(file, name, "dtype or shape");
        return error.QwenExlr8Shape;
    }
}
const Builder = struct {
    a: std.mem.Allocator,
    why: *Problem,
    entries: std.ArrayList(Entry) = .empty,
    physical: usize = 0,
    matrices: usize = 0,
    fn plain(b: *Builder, file: []const u8, name: []const u8, h: std.json.ObjectMap, role: Role, layer: ?usize) !void {
        var canonical = name;
        const dims = switch (role) {
            .target => plainShape(name, layer.?),
            .vocab => if (std.mem.eql(u8, name, "lm_head.weight") or std.mem.eql(u8, name, "model.language_model.embed_tokens.weight")) @as(?[]const usize, &.{ vocab, hidden }) else if (std.mem.eql(u8, name, "model.language_model.norm.weight")) @as(?[]const usize, &.{hidden}) else null,
            .mtp => mtpShape(name),
            .vision => visionShape(name),
        } orelse {
            b.why.set(file, name, "no family slot");
            return error.QwenExlr8UnknownTensor;
        };
        try matches(b.a, h, name, "BF16", dims, b.why, file);
        if (role == .target) canonical = try std.fmt.allocPrint(b.a, "model.layers.{d}.{s}", .{ layer.?, name });
        if (role == .vocab and std.mem.startsWith(u8, name, "model.language_model.")) canonical = try std.mem.concat(b.a, u8, &.{ "model.", name[21..] });
        try b.entries.append(b.a, .{ .file = file, .stored = name, .canonical = canonical, .role = role, .layer = layer, .shape = dims });
        b.physical += 1;
    }
    fn matrix(b: *Builder, file: []const u8, base: []const u8, h: std.json.ObjectMap, widths: std.json.ObjectMap, layer: usize, consumed: *std.StringHashMapUnmanaged(void)) !void {
        const dot = std.mem.lastIndexOfScalar(u8, base, '.') orelse return error.QwenExlr8Width;
        const module = base[0..dot];
        const dims = projection(module, layer) orelse {
            b.why.set(file, base, "no projection slot");
            return error.QwenExlr8UnknownTensor;
        };
        const k = widths.get(module) orelse {
            b.why.set(file, base, "missing profile selection");
            return error.QwenExlr8Profile;
        };
        if (k != .integer or (k.integer != 2 and k.integer != 3)) {
            b.why.set(file, base, "unsupported profile width");
            return error.QwenExlr8Width;
        }
        const suffix = try std.fmt.allocPrint(b.a, "k{d}", .{k.integer});
        if (!std.mem.eql(u8, base[dot + 1 ..], suffix)) {
            b.why.set(file, base, "profile selects another width");
            return error.QwenExlr8Width;
        }
        const fields = [_][]const u8{ "record", "checksum", "trellis.pmcgx", "suh", "svh" };
        const data_name = try std.fmt.allocPrint(b.a, "{s}.trellis.pmcgx", .{base});
        const data = h.get(data_name) orelse {
            b.why.set(file, data_name, "missing pmcgx bytes");
            return error.QwenExlr8Book;
        };
        const data_shape = try shape(b.a, data);
        if (data_shape.len != 2 or (data_shape[0] != dims[0] / 128 and data_shape[0] != dims[1] / 128) or data_shape[0] * data_shape[1] != dims[0] * dims[1] * @as(usize, @intCast(k.integer)) / 8) {
            b.why.set(file, base, "trellis entry geometry");
            return error.QwenExlr8Shape;
        }
        for (fields, 0..) |field, i| {
            const n = try std.fmt.allocPrint(b.a, "{s}.{s}", .{ base, field });
            const want: []const usize = switch (i) {
                0 => &.{8},
                1 => &.{data_shape[0]},
                2 => data_shape,
                3 => &.{dims[1]},
                else => &.{dims[0]},
            };
            try matches(b.a, h, n, switch (i) {
                0 => "I64",
                1 => "U64",
                2 => "U8",
                else => "F16",
            }, want, b.why, file);
            try consumed.put(b.a, n, {});
        }
        try b.entries.append(b.a, .{ .file = file, .stored = base, .canonical = try std.fmt.allocPrint(b.a, "model.layers.{d}.{s}.weight", .{ layer, module }), .role = .target, .layer = layer, .shape = try b.a.dupe(usize, &dims), .width = @intCast(k.integer) });
        b.physical += 5;
        b.matrices += 1;
    }
};
pub fn inspect(a: std.mem.Allocator, headers: V, manifest: V, profile: []const u8, why: *Problem) !Plan {
    why.* = .{};
    const m = try object(manifest);
    const format = try string(m.get("format"));
    if (!std.mem.eql(u8, format, "exlr8-v2-manifest") and !std.mem.eql(u8, format, "exlr8-v4-manifest")) return error.NotQwenExlr8Manifest;
    if (!std.mem.eql(u8, try string(m.get("name")), profile) or !std.mem.eql(u8, profile, "bit235")) {
        why.set("manifest", profile, "unknown profile");
        return error.QwenExlr8Profile;
    }
    if ((try object(m.get("layers"))).count() != 0) return error.QwenExlr8Experts;
    if (m.get("requires")) |required| {
        const req = try object(required);
        if (req.get("mixing")) |mixing| if (!std.mem.eql(u8, try string(mixing), "none")) {
            why.set("manifest", "requires.mixing", "unsupported mixing");
            return error.QwenExlr8Profile;
        };
        if (req.get("stores")) |stores| if (stores != .array or stores.array.items.len != 0) {
            why.set("manifest", "requires.stores", "no native expert stores");
            return error.QwenExlr8Profile;
        };
        if (req.get("trellis")) |trellis| {
            if (trellis != .array) return error.QwenExlr8Profile;
            for (trellis.array.items) |item| {
                const book = try string(item);
                if (!std.mem.eql(u8, book, "k2 pmcgx") and !std.mem.eql(u8, book, "k3 pmcgx")) {
                    why.set("manifest", book, "unsupported required codebook");
                    return error.QwenExlr8Book;
                }
            }
        }
    }
    const dense = try object(m.get("dense"));
    if (dense.count() != layers) return error.QwenExlr8Layers;
    var b: Builder = .{ .a = a, .why = why };
    const catalog = try object(headers);
    var iter = catalog.iterator();
    var seen: [layers]bool = @splat(false);
    while (iter.next()) |file| {
        const path = file.key_ptr.*;
        var role: Role = .target;
        var layer: ?usize = null;
        if (std.mem.startsWith(u8, path, "dense/exlr8-dense-") and std.mem.endsWith(u8, path, ".safetensors")) {
            layer = std.fmt.parseInt(usize, path[18 .. path.len - 12], 10) catch return error.QwenExlr8File;
            if (layer.? >= layers or seen[layer.?]) return error.QwenExlr8Layers;
            seen[layer.?] = true;
        } else if (std.mem.eql(u8, path, "dense/exlr8-vocab.safetensors")) {
            role = .vocab;
        } else if (std.mem.eql(u8, path, "dense/exlr8-extra-mtp.safetensors")) role = .mtp else if (std.mem.eql(u8, path, "dense/exlr8-extra-vision.safetensors")) role = .vision else {
            why.set(path, "file", "no family slot");
            return error.QwenExlr8File;
        }
        const h = try object(file.value_ptr.*);
        const meta = try object(h.get("__metadata__"));
        const version = try string(meta.get("format"));
        if (!std.mem.eql(u8, version, "exlr8-v2") and !std.mem.eql(u8, version, "exlr8-v4")) return error.QwenExlr8Version;
        inline for (.{ .{ "hidden_size", "5120" }, .{ "moe_intermediate_size", "0" }, .{ "n_routed_experts", "0" }, .{ "num_hidden_layers", "64" }, .{ "first_moe_layer", "64" }, .{ "model", "Qwen3_5ForConditionalGeneration" }, .{ "tensor_prefix", "model.language_model.layers." } }) |item| {
            if (!std.mem.eql(u8, try string(meta.get(item[0])), item[1])) {
                why.set(path, item[0], "family metadata mismatch");
                return error.QwenExlr8Geometry;
            }
        }
        var consumed: std.StringHashMapUnmanaged(void) = .empty;
        if (role == .target) {
            const definitions = try string(meta.get("codebooks") orelse meta.get("codebook"));
            if (!std.mem.eql(u8, definitions, "pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding")) {
                why.set(path, "codebooks", "unsupported book");
                return error.QwenExlr8Book;
            }
            const id = try std.fmt.allocPrint(a, "{d}", .{layer.?});
            const selections = try object(dense.get(id));
            if (selections.count() != (if (linear(layer.?)) @as(usize, 6) else 7)) return error.QwenExlr8Profile;
            for (h.keys()) |name| if (std.mem.endsWith(u8, name, ".record")) try b.matrix(path, name[0 .. name.len - 7], h, selections, layer.?, &consumed);
            var selected = selections.iterator();
            while (selected.next()) |item| {
                if (projection(item.key_ptr.*, layer.?) == null) {
                    why.set(path, item.key_ptr.*, "no projection slot");
                    return error.QwenExlr8UnknownTensor;
                }
                if (item.value_ptr.* != .integer or item.value_ptr.integer < 2 or item.value_ptr.integer > 3) {
                    why.set(path, item.key_ptr.*, "profile width");
                    return error.QwenExlr8Width;
                }
                const record = try std.fmt.allocPrint(a, "{s}.k{d}.record", .{ item.key_ptr.*, item.value_ptr.integer });
                if (!h.contains(record)) {
                    why.set(path, record, "missing tensor");
                    return error.QwenExlr8MissingTensor;
                }
            }
        }
        if (role == .target) {
            for ([_][]const u8{ "input_layernorm.weight", "post_attention_layernorm.weight", "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight", "linear_attn.conv1d.weight", "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight" }) |name| {
                if (plainShape(name, layer.?)) |dims| try matches(a, h, name, "BF16", dims, why, path);
            }
        }
        if (role == .vocab) {
            for ([_][]const u8{ "model.language_model.embed_tokens.weight", "model.language_model.norm.weight", "lm_head.weight" }) |name| {
                if (!h.contains(name)) {
                    why.set(path, name, "missing tensor");
                    return error.QwenExlr8MissingTensor;
                }
            }
        }
        if (role == .mtp or role == .vision) for (try shapes.extraNames(a, role == .mtp)) |name| {
            if (!h.contains(name)) {
                why.set(path, name, "missing tensor");
                return error.QwenExlr8MissingTensor;
            }
        };
        const plain_count_before = b.entries.items.len;
        for (h.keys()) |name| {
            if (std.mem.eql(u8, name, "__metadata__") or std.mem.startsWith(u8, name, "__pad.") or consumed.contains(name)) continue;
            try b.plain(path, name, h, role, layer);
        }
        const expected: ?usize = switch (role) {
            .mtp => 15,
            .vision => 333,
            else => null,
        };
        if (expected) |count| if (b.entries.items.len - plain_count_before != count) {
            why.set(path, "plain tensors", "missing required family slots");
            return error.QwenExlr8MissingTensor;
        };
    }
    for ([_][]const u8{ "dense/exlr8-extra-mtp.safetensors", "dense/exlr8-extra-vision.safetensors", "dense/exlr8-vocab.safetensors" }) |path| if (!catalog.contains(path)) {
        why.set(path, "file", "missing family tensors");
        return error.QwenExlr8MissingTensor;
    };
    for (seen, 0..) |present, id| if (!present) {
        why.set(try std.fmt.allocPrint(a, "dense/exlr8-dense-{d:0>3}.safetensors", .{id}), "file", "missing layer");
        return error.QwenExlr8Layers;
    };
    if (b.matrices != 400) return error.QwenExlr8MissingTensor;
    return .{ .entries = try b.entries.toOwnedSlice(a), .physical = b.physical, .matrices = b.matrices, .profile = profile };
}
