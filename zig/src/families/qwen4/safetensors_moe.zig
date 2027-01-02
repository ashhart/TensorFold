//! Safetensors-backed Qwen4 MoE routed expert layouts: ModelOpt NVFP4, Block-FP8 [128,128], and BF16.
const std = @import("std");
const canonicalModelType = @import("checkpoint_config").canonicalModelType;
const core = @import("core");
const st = core.safetensors;
const keys = core.quant.keys;
const cfg = @import("config.zig");
const f = @import("fields.zig");
const moe = @import("moe_geometry.zig");

pub const projections = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };

pub const Format = enum {
    none,
    nvfp4,
    fp8_block128,
    mlx4_stacked,
    bf16_stacked,
    bf16_stacked_weight,
    bf16_per_expert,

    pub fn isBf16(self: Format) bool {
        return self == .bf16_stacked or self == .bf16_stacked_weight or self == .bf16_per_expert;
    }
};

pub const DirFormat = enum { none, nvfp4, fp8_block128, bf16 };

fn same(e: st.Entry, dtype: st.DType, dims: []const usize) bool {
    if (e.dtype != dtype or e.rank != dims.len) return false;
    for (dims, 0..) |d, i| if (e.shape[i] != d) return false;
    var nbytes: usize = dtype.size();
    for (dims) |d| nbytes = std.math.mul(usize, nbytes, d) catch return false;
    return e.end >= e.begin and e.end - e.begin == nbytes;
}

fn scalarF32(map: st.Header, name: []const u8, p: *cfg.Problem) !void {
    const e = map.get(name) orelse return p.reject(name);
    if (!same(e, .f32, &.{}) and !same(e, .f32, &.{1})) return p.reject(name);
}

pub fn detectLayer(prefix: []const u8, map: st.Header) Format {
    var b: [320]u8 = undefined;
    if (std.mem.endsWith(u8, prefix, ".experts")) {
        const mlp_prefix = prefix[0 .. prefix.len - ".experts".len];
        const sw = std.fmt.bufPrint(&b, "{s}.switch_mlp.gate_proj.weight", .{mlp_prefix}) catch return .none;
        if (map.get(sw)) |e| if (e.dtype == .u32) return .mlx4_stacked;
    }
    if (map.contains(std.fmt.bufPrint(&b, "{s}.gate_up_proj", .{prefix}) catch return .none)) return .bf16_stacked;
    if (map.contains(std.fmt.bufPrint(&b, "{s}.gate_up_proj.weight", .{prefix}) catch return .none)) return .bf16_stacked_weight;
    const first = std.fmt.bufPrint(&b, "{s}.0.gate_proj.weight", .{prefix}) catch return .none;
    if (map.get(first)) |e| return switch (e.dtype) {
        .u8 => .nvfp4,
        .f8_e4m3 => .fp8_block128,
        .bf16 => .bf16_per_expert,
        else => .none,
    };
    return .none;
}

/// Uniform safetensors routed-expert layout across every layer, cross-checked against config quantization.
pub fn detect(c: *const cfg.Config, ns_prefix: []const u8, map: st.Header, p: *cfg.Problem) !Format {
    if (c.experts == 0 or c.layers == 0 or c.quant.mode == .exl3 or c.quant.mode == .utq) return .none;
    var found: ?Format = null;
    var lb: [256]u8 = undefined;
    for (0..c.layers) |layer| {
        const pre = try std.fmt.bufPrint(&lb, "{s}layers.{d}.mlp.experts", .{ ns_prefix, layer });
        const fmt = detectLayer(pre, map);
        if (found) |prior| {
            if (fmt != prior) return p.reject(pre);
        } else found = fmt;
        if (fmt == .none) continue;
        const recipe = try c.quant.of(pre, p);
        switch (fmt) {
            .nvfp4 => if (c.quant.mode != .modelopt or recipe.format != .nvfp4 or recipe.group != 16) return p.reject(pre),
            .fp8_block128 => if (c.quant.mode != .fp8_block or recipe.format != .fp8 or recipe.group != 128) return p.reject(pre),
            .mlx4_stacked => if (c.quant.mode != .mlx or c.quant.default.format != .mlx4 or c.quant.default.group != 64 or c.hidden % 64 != 0 or c.intermediate % 64 != 0) return p.reject(pre),
            .bf16_stacked, .bf16_stacked_weight, .bf16_per_expert => if (recipe.format != .bf16) return p.reject(pre),
            .none => unreachable,
        }
    }
    return found orelse .none;
}

/// Validate every safetensors routed-expert header and mark them used in the checkpoint admission sink.
pub fn admit(c: *const cfg.Config, ns_prefix: []const u8, fmt: Format, map: st.Header, sink: anytype, p: *cfg.Problem) !void {
    if (fmt == .none) return;
    var lb: [256]u8 = undefined;
    var b: [320]u8 = undefined;
    for (0..c.layers) |layer| {
        const pre = try std.fmt.bufPrint(&lb, "{s}layers.{d}.mlp.experts", .{ ns_prefix, layer });
        switch (fmt) {
            .none => unreachable,
            .bf16_stacked, .bf16_stacked_weight => {
                const sfx: []const u8 = if (fmt == .bf16_stacked) "" else ".weight";
                const gu_name = try std.fmt.bufPrint(&b, "{s}.gate_up_proj{s}", .{ pre, sfx });
                const gu = map.get(gu_name) orelse return p.reject(gu_name);
                if (!same(gu, .bf16, &.{ c.experts, 2 * c.intermediate, c.hidden })) return p.reject(gu_name);
                try sink.mark(gu_name);
                const dn_name = try std.fmt.bufPrint(&b, "{s}.down_proj{s}", .{ pre, sfx });
                const dn = map.get(dn_name) orelse return p.reject(dn_name);
                if (!same(dn, .bf16, &.{ c.experts, c.hidden, c.intermediate })) return p.reject(dn_name);
                try sink.mark(dn_name);
                sink.stats.matrices += 2;
            },
            .bf16_per_expert => {
                for (0..c.experts) |ei| inline for (projections, 0..) |proj, j| {
                    const n = if (j == 2) c.hidden else c.intermediate;
                    const k = if (j == 2) c.intermediate else c.hidden;
                    const w_name = try std.fmt.bufPrint(&b, "{s}.{d}.{s}.weight", .{ pre, ei, proj });
                    const w = map.get(w_name) orelse return p.reject(w_name);
                    if (!same(w, .bf16, &.{ n, k })) return p.reject(w_name);
                    try sink.mark(w_name);
                    sink.stats.matrices += 1;
                };
            },
            .fp8_block128 => try admitFp8Block128(c, pre, map, sink, p),
            .mlx4_stacked => {
                const mlp_pre = pre[0 .. pre.len - ".experts".len];
                _ = @import("vulkan_mlx4.zig").validateStackedExpertsLayer(map, mlp_pre, c.experts, c.hidden, c.intermediate) catch return p.reject(mlp_pre);
                inline for (projections) |proj| {
                    const w_name = try std.fmt.bufPrint(&b, "{s}.switch_mlp.{s}.weight", .{ mlp_pre, proj });
                    const w_idx = map.getIndex(w_name) orelse return p.reject(w_name);
                    const stored = map.keys()[w_idx];
                    const stem = stored[0 .. stored.len - ".weight".len];
                    const r = try c.quant.of(stem, p);
                    if (r.format != .mlx4 or r.group != 64) return p.reject(stem);
                    try sink.recordProjection(stem);
                    for ([_][]const u8{ "weight", "scales", "biases" }) |tail| {
                        try sink.mark(try std.fmt.bufPrint(&b, "{s}.switch_mlp.{s}.{s}", .{ mlp_pre, proj, tail }));
                    }
                    sink.stats.matrices += 1;
                }
            },
            .nvfp4 => {
                if (c.hidden % 32 != 0 or c.intermediate % 32 != 0) return p.reject(pre);
                const first_name = try std.fmt.bufPrint(&b, "{s}.0.gate_proj.weight", .{pre});
                const first_idx = map.getIndex(first_name) orelse return p.reject(first_name);
                const stored = map.keys()[first_idx];
                try sink.recordProjection(stored[0 .. stored.len - ".0.gate_proj.weight".len]);
                for (0..c.experts) |ei| inline for (projections, 0..) |proj, j| {
                    const n = if (j == 2) c.hidden else c.intermediate;
                    const k = if (j == 2) c.intermediate else c.hidden;
                    const w_name = try std.fmt.bufPrint(&b, "{s}.{d}.{s}.weight", .{ pre, ei, proj });
                    const w = map.get(w_name) orelse return p.reject(w_name);
                    if (!same(w, .u8, &.{ n, k / 2 })) return p.reject(w_name);
                    try sink.mark(w_name);
                    const s_name = try std.fmt.bufPrint(&b, "{s}.{d}.{s}.weight_scale", .{ pre, ei, proj });
                    const s = map.get(s_name) orelse return p.reject(s_name);
                    if (!same(s, .f8_e4m3, &.{ n, k / 16 })) return p.reject(s_name);
                    try sink.mark(s_name);
                    const g_name = try std.fmt.bufPrint(&b, "{s}.{d}.{s}.weight_scale_2", .{ pre, ei, proj });
                    try scalarF32(map, g_name, p);
                    try sink.mark(g_name);
                    for ([_][]const u8{ "input_scale", "input_scale_2" }) |tail| {
                        const cal = try std.fmt.bufPrint(&b, "{s}.{d}.{s}.{s}", .{ pre, ei, proj, tail });
                        if (map.contains(cal)) {
                            try scalarF32(map, cal, p);
                            try sink.mark(cal);
                        }
                    }
                    sink.stats.matrices += 1;
                };
            },
        }
    }
}

/// One split routed layer, shared by the text model and the MTP head.
pub fn admitFp8Block128(c: *const cfg.Config, pre: []const u8, map: st.Header, sink: anytype, p: *cfg.Problem) !void {
    var b: [320]u8 = undefined;
    if (c.hidden % 128 != 0 or c.intermediate % 128 != 0) return p.reject(pre);
    for (0..c.experts) |ei| inline for (projections, 0..) |proj, j| {
        const n = if (j == 2) c.hidden else c.intermediate;
        const k = if (j == 2) c.intermediate else c.hidden;
        const w_name = try std.fmt.bufPrint(&b, "{s}.{d}.{s}.weight", .{ pre, ei, proj });
        const w = map.get(w_name) orelse return p.reject(w_name);
        if (!same(w, .f8_e4m3, &.{ n, k })) return p.reject(w_name);
        try sink.mark(w_name);
        const s_name = try std.fmt.bufPrint(&b, "{s}.{d}.{s}.weight_scale_inv", .{ pre, ei, proj });
        const s = map.get(s_name) orelse return p.reject(s_name);
        if (!same(s, .f32, &.{ n / 128, k / 128 }) and !same(s, .bf16, &.{ n / 128, k / 128 })) return p.reject(s_name);
        try sink.mark(s_name);
        sink.stats.matrices += 1;
    };
}

fn hasFile(io: std.Io, dir: []const u8, rel: []const u8) bool {
    var b: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&b, "{s}/{s}", .{ dir, rel }) catch return false;
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

fn hasExternalExperts(io: std.Io, dir: []const u8) bool {
    return hasFile(io, dir, "moe_L00.tffp5") or hasFile(io, dir, "pw_v5_tables.bin") or
        hasFile(io, dir, "moe_L00.tffp6") or hasFile(io, dir, "dense/exlr8-vocab.safetensors");
}

fn intEq(o: std.json.ObjectMap, key: []const u8, want: i64) bool {
    const v = o.get(key) orelse return false;
    return v == .integer and v.integer == want;
}

fn quantObject(root: std.json.ObjectMap, text: std.json.ObjectMap) ?std.json.ObjectMap {
    for ([_]std.json.ObjectMap{ root, text }) |src| {
        for ([_][]const u8{ "quantization_config", "quantization" }) |key| if (src.get(key)) |v| {
            if (v == .object and v.object.count() > 0) return v.object;
        };
    }
    return null;
}

/// Detect a 35B qwen4_moe safetensors checkpoint (NVFP4, Block-FP8, or BF16) from config.json alone.
pub fn dirFormat(a: std.mem.Allocator, io: std.Io, dir: []const u8, tag: []const u8) DirFormat {
    const canon = canonicalModelType(tag);
    if (!std.mem.eql(u8, canon, "qwen4_exp") and !std.mem.eql(u8, canon, "qwen4_exp_text")) return .none;
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return .none;
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return .none;
    defer a.free(bytes);
    return configFormat(a, bytes, hasExternalExperts(io, dir));
}

pub fn configFormat(a: std.mem.Allocator, bytes: []const u8, external_experts: bool) DirFormat {
    const doc = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return .none;
    defer doc.deinit();
    if (doc.value != .object) return .none;
    const root = doc.value.object;
    const mt = root.get("model_type") orelse return .none;
    if (!f.word(mt, "qwen4_moe") and !f.word(mt, "qwen4_moe_text")) return .none;
    const text = if (root.get("text_config")) |v| (if (v == .object) v.object else return .none) else root;
    if (!intEq(text, "hidden_size", 2048) or !intEq(text, "num_experts", moe.experts) or
        !intEq(text, "num_experts_per_tok", moe.top) or !intEq(text, "moe_intermediate_size", moe.intermediate))
        return .none;
    const q = quantObject(root, text) orelse return if (external_experts) .none else .bf16;
    const method = q.get("quant_method") orelse return .none;
    if (f.word(method, "fp8")) {
        const bs = q.get("weight_block_size") orelse return .none;
        if (bs != .array or bs.array.items.len != 2) return .none;
        for (bs.array.items) |v| if (v != .integer or v.integer != 128) return .none;
        return .fp8_block128;
    }
    if (f.word(method, "modelopt")) {
        if (!f.word(q.get("quant_algo") orelse return .none, "MIXED_PRECISION")) return .none;
        const ql = q.get("quantized_layers") orelse return .none;
        if (ql != .object) return .none;
        var it = ql.object.iterator();
        while (it.next()) |e| {
            if (!std.mem.eql(u8, keys.canonical(e.key_ptr.*), "layers.0.mlp.experts")) continue;
            if (e.value_ptr.* != .object) return .none;
            const algo = e.value_ptr.object.get("quant_algo") orelse return .none;
            if (f.word(algo, "NVFP4") or f.word(algo, "W4A16_NVFP4")) return .nvfp4;
        }
    }
    return .none;
}

pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8, tag: []const u8) bool {
    return dirFormat(a, io, dir, tag) != .none;
}
