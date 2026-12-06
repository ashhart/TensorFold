//! A small safetensors checkpoint through the production GLM CUDA loader, without a CUDA device.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const weights = @import("cuda_weights.zig");
const Config = @import("config.zig").Config;
const Share = @import("cuda_shard.zig").Share;
const t = std.testing;

const Entry = struct { dtype: []const u8, shape: []const usize, data_offsets: [2]usize };
const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    mul1: bool = true,
    headers: std.StringArrayHashMapUnmanaged(Entry) = .empty,
    data: std.ArrayList(u8) = .empty,

    fn add(f: *Fixture, name: []const u8, dtype: []const u8, shape: []const usize) !void {
        const a = f.arena.allocator();
        var size: usize = if (std.mem.eql(u8, dtype, "F32") or std.mem.eql(u8, dtype, "I32")) 4 else 2;
        for (shape) |d| size *= d;
        const start = f.data.items.len;
        try f.data.appendNTimes(a, 0, size);
        if (std.mem.endsWith(u8, name, ".mul1")) std.mem.writeInt(u32, f.data.items[start..][0..4], 0x83dcd12d, .little);
        if (std.mem.endsWith(u8, name, ".mcg")) std.mem.writeInt(u32, f.data.items[start..][0..4], 0xcbac1fed, .little);
        if (std.mem.eql(u8, dtype, "BF16")) {
            for (0..size / 2) |i| std.mem.writeInt(u16, f.data.items[start + 2 * i ..][0..2], 0x3f00 + @as(u16, @intCast((std.hash.Wyhash.hash(0, name) +% i) % 64)), .little);
        }
        if (std.mem.eql(u8, dtype, "F16")) {
            var i = start;
            while (i < start + size) : (i += 2) std.mem.writeInt(u16, f.data.items[i..][0..2], 0x3c00, .little);
        }
        try f.headers.put(a, try a.dupe(u8, name), .{ .dtype = dtype, .shape = try a.dupe(usize, shape), .data_offsets = .{ start, start + size } });
    }
    fn linear(f: *Fixture, name: []const u8, k: usize, n: usize, bits: usize) !void {
        const a = f.arena.allocator();
        if (!f.mul1 and std.mem.indexOf(u8, name, ".mlp.experts.") == null) {
            if (std.mem.endsWith(u8, name, "qkv_proj")) {
                const prefix = name[0 .. name.len - "qkv_proj".len];
                for ([_][]const u8{ "q", "k", "v" }) |letter|
                    try f.plain(try std.fmt.allocPrint(a, "{s}{s}_proj.weight", .{ prefix, letter }), &.{ n / 3, k });
                return;
            }
            return f.plain(try std.fmt.allocPrint(a, "{s}.weight", .{name}), &.{ n, k });
        }
        try f.add(try std.fmt.allocPrint(a, "{s}.trellis", .{name}), "I16", &.{ k / 16, n / 16, bits * 16 });
        try f.add(try std.fmt.allocPrint(a, "{s}.suh", .{name}), "F16", &.{k});
        try f.add(try std.fmt.allocPrint(a, "{s}.svh", .{name}), "F16", &.{n});
        try f.add(try std.fmt.allocPrint(a, "{s}.{s}", .{ name, if (f.mul1) "mul1" else "mcg" }), "I32", &.{1});
    }
    fn plain(f: *Fixture, name: []const u8, shape: []const usize) !void {
        return f.add(name, "BF16", shape);
    }
    pub fn jsonStringify(f: *const Fixture, json: *std.json.Stringify) !void {
        try json.beginObject();
        for (f.headers.keys(), f.headers.values()) |key, value| {
            try json.objectField(key);
            try json.write(value);
        }
        try json.endObject();
    }
    fn write(f: *Fixture, dir: std.Io.Dir) !void {
        const a = f.arena.allocator();
        const json = try std.json.Stringify.valueAlloc(a, f, .{});
        const length = std.mem.alignForward(usize, json.len, 8);
        var bytes: std.ArrayList(u8) = .empty;
        try bytes.appendNTimes(a, 0, 8);
        std.mem.writeInt(u64, bytes.items[0..8], length, .little);
        try bytes.appendSlice(a, json);
        try bytes.appendNTimes(a, ' ', length - json.len);
        try bytes.appendSlice(a, f.data.items);
        try dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = bytes.items });
        try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"quantization_config\":{\"quant_method\":\"exl3\"}}" });
    }
};

const Device = struct {
    var next: u64 = 0x100000;
    var count: usize = 0;
    var addresses: [256]u64 = undefined;
    var hashes: [256][32]u8 = undefined;
    fn alloc(p: *u64, n: usize) callconv(.c) c_int {
        p.* = next;
        next += n + 4096;
        return 0;
    }
    fn free(_: u64) callconv(.c) c_int {
        return 0;
    }
    fn copy(ptr: u64, bytes: ?*const anyopaque, len: usize) callconv(.c) c_int {
        addresses[count] = ptr;
        std.crypto.hash.sha2.Sha256.hash(@as([*]const u8, @ptrCast(bytes.?))[0..len], &hashes[count], .{});
        count += 1;
        return 0;
    }
    fn fill(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
        return 0;
    }
};

fn fixture(f: *Fixture) !void {
    const p = "model.language_model.";
    const a = f.arena.allocator();
    for (0..2) |layer| {
        for ([_][]const u8{ "input_layernorm.weight", "post_attention_layernorm.weight" }) |name|
            try f.plain(try std.fmt.allocPrint(a, p ++ "layers.{d}.{s}", .{ layer, name }), &.{128});
        for ([_][]const u8{ "attn", "ffn" }) |site| {
            try f.plain(try std.fmt.allocPrint(a, p ++ "layers.{d}.hc_{s}_fn", .{ layer, site }), &.{1});
            for ([_][]const u8{ "base", "scale" }) |name|
                try f.add(try std.fmt.allocPrint(a, p ++ "layers.{d}.hc_{s}_{s}", .{ layer, site, name }), "F32", &.{1});
        }
    }
    const kda = p ++ "layers.0.self_attn.";
    try f.linear(kda ++ "qkv_proj", 128, 384, 4);
    try f.linear(kda ++ "o_proj", 128, 128, 4);
    inline for (.{ "f_a", "g_a", "f_b", "g_b" }) |name| try f.plain(kda ++ name ++ "_proj.weight", &.{ 128, 128 });
    try f.plain(kda ++ "b_proj.weight", &.{ 1, 128 });
    if (f.mul1) try f.plain(kda ++ "conv1d.weight", &.{ 384, 1, 4 }) else {
        inline for (.{ "q", "k", "v" }) |name| try f.plain(kda ++ name ++ "_conv1d.weight", &.{ 128, 1, 4 });
    }
    try f.add(kda ++ "A_log", "F32", &.{1});
    try f.add(kda ++ "dt_bias", "F32", &.{128});
    try f.plain(kda ++ "o_norm.weight", &.{128});
    const mla = p ++ "layers.1.self_attn.";
    inline for (.{ "q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj", "indexer.wq_b" }) |name|
        try f.linear(mla ++ name, 128, 128, 4);
    inline for (.{ "q_a_layernorm.weight", "kv_a_layernorm.weight", "indexer.k_norm.weight", "indexer.k_norm.bias" }) |name|
        try f.plain(mla ++ name, &.{128});
    try f.plain(mla ++ "kv_b_proj.weight", &.{ 256, 128 });
    try f.plain(mla ++ "indexer.wk.weight", &.{ 128, 128 });
    try f.plain(mla ++ "indexer.weights_proj.weight", &.{ 1, 128 });
    inline for (.{ "gate_proj", "up_proj", "down_proj" }) |name| {
        try f.linear(p ++ "layers.0.mlp." ++ name, 128, 128, 4);
        try f.linear(p ++ "layers.1.mlp.shared_experts." ++ name, 128, 128, 4);
        try f.linear(p ++ "layers.1.mlp.experts.0." ++ name, 128, 128, 2);
    }
    try f.plain(p ++ "layers.1.mlp.gate.weight", &.{ 1, 128 });
    try f.add(p ++ "layers.1.mlp.gate.e_score_correction_bias", "F32", &.{1});
    try f.plain(p ++ "embed_tokens.weight", &.{ 256, 128 });
    try f.plain(p ++ "norm.weight", &.{128});
    try f.linear("lm_head", 128, 256, 5);
}

fn run(use_mul1: bool) ![32]u8 {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var f: Fixture = .{ .arena = .init(t.allocator), .mul1 = use_mul1 };
    defer f.arena.deinit();
    try fixture(&f);
    try f.write(tmp.dir);
    var c: Config = .{ .hidden = 128, .layers = 2, .run = 2, .vocab = 256, .dense_layers = 1, .dense_inter = 128, .moe_inter = 128, .shared_inter = 128, .experts = 1, .own = .{ 0, 1 }, .topk = 1, .kda_heads = 1, .mla_heads = 1, .kda_dim = 128, .q_lora = 128, .kv_lora = 128, .nope = 128, .v_dim = 128, .i_heads = 1, .i_dim = 128, .kpool = 1, .exl3 = true, .head_unit = 128, .mtp = 0 };
    c.exl3_mul1 = use_mul1;
    Device.count = 0;
    Device.next = 0x100000;
    c.mla.set(1);
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Device.alloc;
    d.api.cuMemFree_v2 = Device.free;
    d.api.cuMemcpyHtoD_v2 = Device.copy;
    d.api.cuMemsetD8Async = Device.fill;
    d.api.cuStreamSynchronize = Device.sync;
    var runtime: @import("cuda_mul1.zig").Runtime = .{ .dense = .{ .d = &d, .lin = undefined }, .owns_module = false };
    defer runtime.deinit();
    const tools: weights.Tools = .{ .pack_dense = undefined, .lane = undefined, .mul1 = if (use_mul1) &runtime else null };
    var w = try weights.load(t.allocator, t.io, &d, .{ .d = &d, .handle = null }, tools, dir, c, try Share.of(&c, 0, 1), &.{ 0, 1 }, false);
    defer w.deinit();
    try t.expectEqualStrings(if (use_mul1) "exl3_split" else "bf16", @tagName(w.layers[0].mixer.kda.proj));
    try t.expectEqualStrings(if (use_mul1) "exl3" else "bf16", @tagName(w.layers[0].mixer.kda.o));
    try t.expectEqualStrings(if (use_mul1) "exl3" else "bf16", @tagName(w.layers[0].ffn.dense.w));
    const mla = w.layers[1].mixer.mla;
    try t.expectEqualStrings(if (use_mul1) "exl3_pair" else "bf16", @tagName(mla.proj));
    try t.expectEqualStrings(if (use_mul1) "exl3" else "bf16", @tagName(mla.q_b));
    try t.expectEqualStrings(if (use_mul1) "exl3" else "bf16", @tagName(mla.o));
    try t.expectEqualStrings(if (use_mul1) "exl3" else "bf16", @tagName(mla.index.qb));
    try t.expectEqualStrings("bf16", @tagName(mla.index.kw));
    try t.expectEqualStrings(if (use_mul1) "exl3_pair" else "bf16", @tagName(w.layers[1].ffn.moe.shared_gu));
    try t.expectEqualStrings(if (use_mul1) "exl3" else "bf16", @tagName(w.layers[1].ffn.moe.shared_down));
    try t.expectEqualStrings(if (use_mul1) "exl3" else "bf16", @tagName(w.head));
    var sum: std.crypto.hash.sha2.Sha256 = .init(.{});
    for (w.named.items) |n| {
        sum.update(n.name);
        var size: [8]u8 = undefined;
        std.mem.writeInt(u64, &size, n.len, .little);
        sum.update(&size);
        var found = false;
        for (Device.addresses[0..Device.count], Device.hashes[0..Device.count]) |address, hash| {
            if (address == n.ptr) {
                sum.update(&hash);
                found = true;
                break;
            }
        }
        try t.expect(found);
    }
    return sum.finalResult();
}

test "GLM EXL3: production loader reaches every mul1 non-expert path without plain matrix substitutes" {
    _ = try run(true);
}

test "GLM EXL3: existing mcg and BF16 checkpoint uploads retain their bytes" {
    const hash = try run(false);
    // Parent ab4bd592d's named upload bytes, with synthetic device addresses reset before each load.
    const expected = [_]u8{ 0x65, 0xef, 0xd7, 0xf7, 0x58, 0x5e, 0x1b, 0x31, 0xae, 0x83, 0x27, 0xae, 0xc5, 0x9f, 0x00, 0x76, 0x5e, 0x19, 0x10, 0x96, 0x21, 0xbb, 0xb6, 0x1e, 0x6e, 0x63, 0xca, 0xc6, 0x88, 0x6c, 0x0d, 0xe8 };
    try t.expectEqualSlices(u8, &expected, &hash);
}
