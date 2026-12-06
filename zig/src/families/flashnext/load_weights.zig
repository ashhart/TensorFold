//! Metadata-only upper bounds for transformed packs and their overlapping host construction storage.
const std = @import("std");
const tfq3_files = @import("tfq3_files.zig");
const shape_mod = @import("shape.zig");
const add = std.math.add;
const mul = std.math.mul;
pub const conversion_scratch_copies = 2;
pub const Width = struct { bits: u8, group: u16 };

pub const Inventory = struct {
    raw: u64 = 0,
    source: u64 = 0,
    decode: u64 = 0,
    prompt: u64 = 0,
    tensors: u64 = 0,
    routed: u64 = 0,
    ple: u64 = 0,
    expert_parts: [9]u64 = @splat(0),
    experts: u64 = 512,
    shape: shape_mod.Shape = shape_mod.flashnext_125b,
    has_mtp: bool = true,

    /// Source pages, one retained output phase and operation-local fusion/regroup/gather/tile storage.
    pub fn building(p: Inventory) !u64 {
        return add(u64, p.source, try add(u64, @max(p.decode, p.prompt), try mul(u64, p.decode, conversion_scratch_copies)));
    }

    pub fn resident(p: Inventory) !u64 {
        return add(u64, p.decode, p.prompt);
    }

    /// Raw expert, embedding and PLE tensors already fit in the original checkpoint-byte charge.
    pub fn include(p: *Inventory, name: []const u8, e: anytype) !void {
        return p.includeWidth(name, e, .{ .bits = 2, .group = 128 });
    }

    pub fn includeWidth(p: *Inventory, name: []const u8, e: anytype, width: Width) !void {
        const bytes: u64 = e.end - e.begin;
        if (!packedTensor(name)) {
            if (rawTensor(name)) {
                p.raw = try add(u64, p.raw, bytes);
                if (expertPart(name)) |part| {
                    if (p.experts == 0 or bytes == 0 or bytes % p.experts != 0) return error.BadExpertTensor;
                    p.routed = try add(u64, p.routed, bytes);
                    p.expert_parts[part] = @max(p.expert_parts[part], bytes / p.experts);
                }
                if (std.mem.indexOf(u8, name, ".ngram_embedding.") != null)
                    p.ple = try add(u64, p.ple, bytes);
            }
            return;
        }
        const bound: u64 = switch (e.dtype) {
            .u32 => if (std.mem.endsWith(u8, name, ".weight")) try codeBytes(name, bytes, width) else bytes,
            .bf16 => try mul(u64, bytes, if (std.mem.endsWith(u8, name, ".scales") or std.mem.endsWith(u8, name, ".biases")) @as(u64, width.group / 32) else @as(u64, 2)),
            else => bytes,
        };
        p.source = try add(u64, p.source, bytes);
        p.decode = try add(u64, p.decode, if (headTensor(name)) try mul(u64, bound, 2) else bound);
        // Include an extra full head for every possible draft vocabulary, not just its selected rows.
        p.prompt = try add(u64, p.prompt, if (headTensor(name)) try mul(u64, bound, 2) else bytes);
        p.tensors = try add(u64, p.tensors, 1);
    }
};

/// Stored routed components; shared experts and projection packs stay resident.
fn expertPart(name: []const u8) ?usize {
    const bases = [_][]const u8{ ".mlp.switch_mlp.gate_proj.", ".mlp.switch_mlp.up_proj.", ".mlp.switch_mlp.down_proj." };
    for (bases, 0..) |base, i| if (std.mem.indexOf(u8, name, base) != null) {
        for ([_][]const u8{ "weight", "scales", "biases" }, 0..) |suffix, j|
            if (std.mem.endsWith(u8, name, suffix)) return i * 3 + j;
    };
    return null;
}

fn headTensor(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "language_model.lm_head.") or std.mem.startsWith(u8, name, "lm_head.");
}

fn rawTensor(name: []const u8) bool {
    const payload = std.mem.endsWith(u8, name, ".weight") or std.mem.endsWith(u8, name, ".scales") or std.mem.endsWith(u8, name, ".biases");
    return payload and (std.mem.indexOf(u8, name, ".ngram_embedding.") != null or
        std.mem.startsWith(u8, name, "language_model.model.embed_tokens.") or
        std.mem.startsWith(u8, name, "model.embed_tokens.") or
        std.mem.indexOf(u8, name, ".mlp.switch_mlp.") != null or std.mem.indexOf(u8, name, ".mlp.shared_expert.") != null);
}

fn packedTensor(name: []const u8) bool {
    const text = std.mem.startsWith(u8, name, "language_model.") or
        std.mem.startsWith(u8, name, "mtp.") or
        std.mem.startsWith(u8, name, "lm_head.") or
        std.mem.startsWith(u8, name, "model.layers.") or
        std.mem.startsWith(u8, name, "model.hyper_connection_mixer.");
    if (!text) return false;
    return std.mem.indexOf(u8, name, ".ngram_embedding.") == null and
        std.mem.indexOf(u8, name, ".embed_tokens.") == null and
        std.mem.indexOf(u8, name, ".mlp.switch_mlp.") == null and
        std.mem.indexOf(u8, name, ".mlp.shared_expert.") == null;
}

fn codeBytes(name: []const u8, bytes: u64, width: Width) !u64 {
    const bits = width.bits;
    if (bits < 2 or bits > 8 or bits == 7) return error.UnsupportedQuantization;
    if (std.mem.endsWith(u8, name, ".gate.weight") or std.mem.endsWith(u8, name, ".shared_expert_gate.weight"))
        return std.math.divCeil(u64, try mul(u64, bytes, 16), bits);
    if (std.mem.indexOf(u8, name, "hyper_connection") != null)
        return std.math.divCeil(u64, try mul(u64, bytes, 8), bits);
    return bytes;
}

/// Checkpoint maps are unpopulated; only their common validated headers are accessed, never tensor payloads.
pub fn read(comptime Checkpoint: type, comptime Mlx: type, a: std.mem.Allocator, io: std.Io, dir: []const u8) !Inventory {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const cfg_path = try std.fs.path.join(alloc, &.{ dir, "config.json" });
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, alloc, .limited(1 << 26));
    const cfg = try std.json.parseFromSliceLeaky(std.json.Value, alloc, cfg_bytes, .{});
    if (cfg != .object) return error.InvalidFlashConfig;
    const root = cfg.object;
    const text = if (root.get("text_config")) |v| if (v == .object and v.object.count() > 0) v.object else root else root;
    const quant = quant: {
        for ([_]std.json.ObjectMap{ root, text }) |source| for ([_][]const u8{ "quantization", "quantization_config" }) |key| {
            if (source.get(key)) |v| if (v == .object and v.object.count() > 0) break :quant v.object;
        };
        return error.MissingAffineConfig;
    };
    const widths = (try Mlx.detect(alloc, .{ .root = root, .quantization = quant })) orelse return error.UnsupportedQuantization;
    const detected = shape_mod.fromTextJson(text) catch null;
    const experts: u64 = if (text.get("num_experts")) |v| if (v == .integer and v.integer > 0) @intCast(v.integer) else 512 else 512;
    var out: Inventory = .{ .experts = experts, .shape = detected orelse shape_mod.flashnext_125b, .has_mtp = detected == null or detected.?.id == .flashnext_125b };
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(a);
    var lm_seen: usize = 0;
    for ([_][]const u8{ "language_model.", "mtp." }) |prefix| {
        var ck = try Checkpoint.openModelPrefix(a, io, dir, prefix);
        defer ck.close();
        for (ck.files.items) |*file| {
            var it = file.names.iterator();
            while (it.next()) |item| {
                if ((try seen.getOrPut(a, item.key_ptr.*)).found_existing) return error.DuplicateTensor;
                const name = item.key_ptr.*;
                if (std.mem.startsWith(u8, name, "language_model.")) lm_seen += 1;
                if (std.mem.startsWith(u8, name, "language_model.mtp.") or std.mem.startsWith(u8, name, "mtp.")) out.has_mtp = true;
                const stem = for ([_][]const u8{ ".weight", ".scales", ".biases" }) |suffix| {
                    if (std.mem.endsWith(u8, name, suffix)) break name[0 .. name.len - suffix.len];
                } else name;
                const entry = item.value_ptr.*;
                const q = if (packedTensor(name) and (entry.dtype == .u32 or std.mem.endsWith(u8, name, ".scales") or std.mem.endsWith(u8, name, ".biases"))) try widths.width(stem) else widths.global;
                try out.includeWidth(name, entry, .{ .bits = q.bits, .group = q.group });
            }
        }
    }
    if (lm_seen == 0) {
        var ck = try Checkpoint.openModelPrefixes(a, io, dir, &.{ "model.embed_tokens.", "model.hyper_connection_mixer.", "model.layers.", "lm_head." });
        defer ck.close();
        for (ck.files.items) |*file| {
            var it = file.names.iterator();
            while (it.next()) |item| {
                if ((try seen.getOrPut(a, item.key_ptr.*)).found_existing) return error.DuplicateTensor;
                const name = item.key_ptr.*;
                const stem = for ([_][]const u8{ ".weight", ".scales", ".biases" }) |suffix| {
                    if (std.mem.endsWith(u8, name, suffix)) break name[0 .. name.len - suffix.len];
                } else name;
                const entry = item.value_ptr.*;
                const q = if (packedTensor(name) and (entry.dtype == .u32 or std.mem.endsWith(u8, name, ".scales") or std.mem.endsWith(u8, name, ".biases"))) try widths.width(stem) else widths.global;
                try out.includeWidth(name, entry, .{ .bits = q.bits, .group = q.group });
            }
        }
    }
    const tfq3 = try tfq3_files.scan(io, dir, tfq3_files.max_layers);
    if (tfq3.any) {
        out.raw = try add(u64, out.raw, tfq3.total_bytes);
    }
    return out;
}

test "Flash Next memory: transformed weights and conversion overlap are not hidden in the runtime reserve" {
    const Entry = struct { dtype: enum { u32, bf16, f32 }, begin: usize = 0, end: usize };
    var p: Inventory = .{};
    try p.include("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight", Entry{ .dtype = .u32, .end = 1 << 30 });
    try p.include("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", Entry{ .dtype = .u32, .end = 1 << 30 });
    try std.testing.expectEqual(@as(u64, 0), p.source);
    try p.include("language_model.model.layers.0.self_attn.q_proj.weight", Entry{ .dtype = .u32, .end = 100 });
    try p.include("language_model.model.layers.0.self_attn.q_proj.scales", Entry{ .dtype = .bf16, .end = 20 });
    try p.include("language_model.model.layers.0.mlp.gate.weight", Entry{ .dtype = .u32, .end = 10 });
    try std.testing.expectEqual(@as(u64, 260), p.decode);
    try std.testing.expectEqual(@as(u64, 130), p.prompt);
    try std.testing.expectEqual(@as(u64, 910), try p.building());
    try std.testing.expectEqual(@as(u64, 390), try p.resident());
    var overflow: Inventory = .{ .decode = std.math.maxInt(u64) };
    try std.testing.expectError(error.Overflow, overflow.building());
}

test "Flash Next memory: declared code widths and groups price each transformed tensor" {
    const Entry = struct { dtype: enum { u32, bf16, f32 }, begin: usize = 0, end: usize };
    for ([_]u8{ 2, 3, 4, 5, 6, 8 }, [_]u64{ 960, 640, 480, 384, 320, 240 }) |bits, router| {
        var native: Inventory = .{};
        try native.includeWidth("language_model.model.layers.0.self_attn.q_proj.weight", Entry{ .dtype = .u32, .end = 120 }, .{ .bits = bits, .group = 32 });
        try std.testing.expectEqual(@as(u64, 120), native.decode);
        var gate: Inventory = .{};
        try gate.includeWidth("language_model.model.layers.0.mlp.gate.weight", Entry{ .dtype = .u32, .end = 120 }, .{ .bits = bits, .group = 32 });
        try std.testing.expectEqual(router, gate.decode);
    }
    for ([_]u16{ 32, 64, 128 }, [_]u64{ 20, 40, 80 }) |group, bytes| {
        var scale: Inventory = .{};
        try scale.includeWidth("language_model.model.layers.0.self_attn.q_proj.scales", Entry{ .dtype = .bf16, .end = 20 }, .{ .bits = 4, .group = group });
        try std.testing.expectEqual(bytes, scale.decode);
    }
}

test "Flash Next memory: 256-expert inventory divides routed parts by 256 instead of 512" {
    const Entry = struct { dtype: enum { u32, bf16, f32 }, begin: usize = 0, end: usize };
    var p: Inventory = .{ .experts = 256, .shape = @import("shape.zig").qwen4_35b, .has_mtp = false };
    try p.includeWidth("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight", Entry{ .dtype = .u32, .end = 256 * 1024 }, .{ .bits = 8, .group = 64 });
    try std.testing.expectEqual(@as(u64, 256 * 1024), p.routed);
    try std.testing.expectEqual(@as(u64, 1024), p.expert_parts[0]);
    try std.testing.expectError(error.BadExpertTensor, p.includeWidth("language_model.model.layers.0.mlp.switch_mlp.up_proj.weight", Entry{ .dtype = .u32, .end = 255 }, .{ .bits = 8, .group = 64 }));
}

test "Flash Next memory: top-level model.*/lm_head.* tensors price identically while vision_tower is ignored" {
    const Entry = struct { dtype: enum { u32, bf16, f32 }, begin: usize = 0, end: usize };
    var p: Inventory = .{ .experts = 256, .shape = @import("shape.zig").qwen4_35b, .has_mtp = false };
    try p.includeWidth("model.embed_tokens.weight", Entry{ .dtype = .u32, .end = 4096 }, .{ .bits = 4, .group = 64 });
    try p.includeWidth("model.layers.1.ple.ple_embedding.ngram_embedding.0.weight", Entry{ .dtype = .u32, .end = 8192 }, .{ .bits = 4, .group = 64 });
    try p.includeWidth("model.layers.0.mlp.switch_mlp.gate_proj.weight", Entry{ .dtype = .u32, .end = 256 * 512 }, .{ .bits = 4, .group = 64 });
    try p.includeWidth("model.layers.0.self_attn.q_proj.weight", Entry{ .dtype = .u32, .end = 1000 }, .{ .bits = 4, .group = 64 });
    try p.includeWidth("lm_head.weight", Entry{ .dtype = .u32, .end = 2000 }, .{ .bits = 4, .group = 64 });
    try p.includeWidth("model.vision_tower.blocks.0.attn.qkv.weight", Entry{ .dtype = .bf16, .end = 99999 }, .{ .bits = 4, .group = 64 });
    try std.testing.expectEqual(@as(u64, 4096 + 8192 + 256 * 512), p.raw);
    try std.testing.expectEqual(@as(u64, 8192), p.ple);
    try std.testing.expectEqual(@as(u64, 256 * 512), p.routed);
    try std.testing.expectEqual(@as(u64, 3000), p.source);
    try std.testing.expectEqual(@as(u64, 1000 + 4000), p.decode);
    try std.testing.expectEqual(@as(u64, 1000 + 4000), p.prompt);
    try std.testing.expectEqual(@as(u64, 2), p.tensors);
}
