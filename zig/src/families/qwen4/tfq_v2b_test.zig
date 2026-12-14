//! Published V2b metadata exercises native admission without checkpoint payloads or a device.
const std = @import("std");
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const st = @import("core").safetensors;
const a = std.testing.allocator;

fn inventory(mem: std.mem.Allocator) !st.Header {
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, mem, @embedFile("fixtures/tfq-v2b-headers.json"), .{});
    var all: st.Header = .empty;
    for (doc.object.values()) |file| {
        const json = try std.json.Stringify.valueAlloc(mem, file, .{});
        const header = try st.parseHeader(mem, json, std.math.maxInt(usize));
        for (header.keys(), header.values()) |name, entry| {
            try std.testing.expect(!all.contains(name));
            try all.put(mem, name, entry);
        }
    }
    return all;
}

test "Qwen4 V2b: real config and complete six-shard tensor inventory admit" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var p: cfg.Problem = .{};
    var c = cfg.parse(a, @embedFile("fixtures/tfq-v2b-config.json"), &p) catch |err| {
        std.debug.print("V2b config refused: {s} ({t})\n", .{ p.name(), err });
        return err;
    };
    defer c.deinit();
    const map = try inventory(arena.allocator());
    const ns = try @import("reader.zig").namespace(map, &p);
    try std.testing.expectEqual(weights.Namespace.conditional, ns);
    const stats = weights.admitLayout(a, &c, ns, map, .tfp6, &p) catch |err| {
        std.debug.print("V2b tensor refused: {s} ({t})\n", .{ p.name(), err });
        return err;
    };
    try std.testing.expectEqual(@as(usize, 2227), map.count());
    try std.testing.expectEqual(weights.PackedPle.scaled_fp8, stats.packed_ple);
    try std.testing.expectEqual(@as(usize, 1675), stats.tensors);
    _ = try @import("native_admission.zig").check(&c, .metal, &p);
    try std.testing.expectEqual(@as(usize, 128), count(map, .f8_e4m3));
    try std.testing.expectEqual(@as(usize, 3), count(map, .i64));
    const missing = "model.language_model.embed_tokens.scales";
    var damaged = map;
    try std.testing.expect(damaged.swapRemove(missing));
    try std.testing.expectError(error.UnsupportedQwen4, weights.admitLayout(a, &c, ns, damaged, .tfp6, &p));
    try std.testing.expectEqualStrings(missing, p.name());
}

test "Qwen4 V2b: unsupported PLE dtype refuses its tensor and mixed storage stays release scoped" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tfq-v2b-config.json"), &p);
    defer c.deinit();
    var map = try inventory(mem);
    const shard = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    map.getPtr(shard).?.dtype = .f8_e5m2;
    try std.testing.expectError(error.UnsupportedQwen4, weights.admitLayout(a, &c, .conditional, map, .tfp6, &p));
    try std.testing.expectEqualStrings(shard, p.name());
    map.getPtr(shard).?.dtype = .f8_e4m3;
    c.tfq_v2b = false;
    try std.testing.expectError(error.UnsupportedQwen4, weights.admitLayout(a, &c, .conditional, map, .tfp6, &p));
    try std.testing.expectEqualStrings("model.language_model.layers.0.mlp.gate.weight", p.name());
}

test "Qwen4 V2b: MTP head admits its mixed BF16/Q8 tensors and stays release scoped" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tfq-v2b-config.json"), &p);
    defer c.deinit();
    const map = try inventory(arena.allocator());
    weights.admitMtp(a, &c, map, &p) catch |err| {
        std.debug.print("V2b MTP tensor refused: {s} ({t})\n", .{ p.name(), err });
        return err;
    };
    const missing = "mtp.fc_embedding.scales";
    var damaged = try map.clone(arena.allocator());
    try std.testing.expect(damaged.swapRemove(missing));
    try std.testing.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, damaged, &p));
    try std.testing.expectEqualStrings(missing, p.name());
    c.tfq_v2b = false;
    try std.testing.expectError(error.UnsupportedQwen4, weights.admitMtp(a, &c, map, &p));
    try std.testing.expectEqualStrings("mtp.hyper_connection_mixer.input_mix_weight_down.weight", p.name());
}

fn count(map: st.Header, dtype: st.DType) usize {
    var n: usize = 0;
    for (map.values()) |entry| if (entry.dtype == dtype) {
        n += 1;
    };
    return n;
}

test "Qwen4 V2b: old Ultra config stays BF16 and differing declarations refuse by name" {
    var p: cfg.Problem = .{};
    var old = try cfg.parse(a, @embedFile("fixtures/tfq-ultra-config.json"), &p);
    defer old.deinit();
    try std.testing.expectEqual(@import("quant.zig").Format.bf16, old.quant.default.format);
    try std.testing.expect(!old.tfq_v2b);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, mem, @embedFile("fixtures/tfq-v2b-config.json"), .{});
    try doc.object.getPtr("quantization_config").?.object.put(mem, "bits", .{ .integer = 4 });
    const bad = try std.json.Stringify.valueAlloc(mem, doc, .{});
    try std.testing.expectError(error.UnsupportedQwen4, cfg.parse(a, bad, &p));
    try std.testing.expectEqualStrings("quantization", p.name());
}

test "Qwen4 V2b: declaration equality compares nested values and ignores object key order" {
    const cases = [_][]const u8{
        \\{"bits":8,"group_size":64,"x":{"bits":4,"enabled":true},"v":[1,null,"x"]}
        ,
        \\{"v":[1,null,"x"],"x":{"enabled":true,"bits":4},"group_size":64,"bits":8}
        ,
        \\{"bits":8,"group_size":64,"x":{"bits":4,"enabled":false},"v":[1,null,"x"]}
        ,
        \\{"bits":8,"group_size":64,"x":{"bits":4,"enabled":true},"v":[1,null,"y"]}
        ,
        \\{"bits":8,"group_size":64,"x":{"bits":4,"enabled":true},"v":[1,null]}
        ,
        \\{"bits":8,"group_size":64,"x":{"bits":4},"v":[1,null,"x"]}
        ,
    };
    for (cases, 0..) |other, i| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const mem = arena.allocator();
        const json = try std.fmt.allocPrint(mem, "{{\"quantization\":{s},\"quantization_config\":{s}}}", .{ cases[0], other });
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, mem, json, .{});
        var p: cfg.Problem = .{};
        const parsed = @import("quant.zig").parse(doc.object, doc.object, &p);
        if (i < 2) {
            try std.testing.expectEqual(@import("quant.zig").Format.mlx8, (try parsed).default.format);
        } else {
            try std.testing.expectError(error.UnsupportedQwen4, parsed);
            try std.testing.expectEqualStrings("quantization", p.name());
        }
    }
}
