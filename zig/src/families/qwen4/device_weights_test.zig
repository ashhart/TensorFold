//! Actual mapped checkpoints exercise the same placement owner used by native device adapters.
const std = @import("std");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const fixture = @import("reader_fixture.zig");
const Placed = @import("device_weights.zig").Placed;
const a = std.testing.allocator;
const Recording = struct {
    pub const Buffer = []u8;
    live: usize = 0,
    calls: usize = 0,
    fail_at: ?usize = null,
    drain_fail: bool = false,
    pub fn allocationBytes(n: usize) !u64 {
        return std.mem.alignForward(usize, n, 256);
    }
    pub fn upload(r: *Recording, bytes: []const u8) !Buffer {
        r.calls += 1;
        if (r.calls == r.fail_at) return error.PlantedUpload;
        const copy = try a.dupe(u8, bytes);
        r.live += 1;
        return copy;
    }
    pub fn release(r: *Recording, bytes: Buffer) void {
        a.free(bytes);
        r.live -= 1;
    }
    pub fn drain(r: *Recording) !void {
        if (r.drain_fail) return error.PlantedDrain;
    }
};
test "Qwen4 placement: budget before upload mapped tables and failed-drain retention" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try fixture.write(tmp, mem, &c, false);
    var reader = try Reader.open(a, std.testing.io, path, &c, &problem);
    defer reader.close();
    var backend: Recording = .{};
    const Weights = Placed(Recording);
    try std.testing.expectError(error.Qwen4WeightsDoNotFit, Weights.open(a, &backend, &reader, &c, 0, &problem));
    try std.testing.expectEqual(@as(usize, 0), backend.calls);
    var weights = try Weights.open(a, &backend, &reader, &c, std.math.maxInt(u64), &problem);
    try std.testing.expect(weights.bytes > 0);
    try std.testing.expect(weights.matrices.contains("model.layers.0.mlp.gate_proj"));
    try std.testing.expect(!weights.matrices.contains("model.layers.0.ple.ple_embedding.ngram_embedding"));
    try std.testing.expect(!weights.matrices.contains("model.embed_tokens"));
    const matrix = weights.matrices.get("model.layers.0.mlp.gate_proj").?;
    try std.testing.expectEqual(@as(c_int, 16), matrix.params.k);
    try std.testing.expectEqualSlices(u8, (try reader.get("model.layers.0.mlp.gate_proj.weight")).bytes, matrix.weight);
    var row: [16]u16 = undefined;
    try weights.lookup("model.embed_tokens", 3, &row, &problem);
    try std.testing.expectError(error.TokenOutOfRange, weights.lookup("model.embed_tokens", 32, &row, &problem));
    backend.drain_fail = true;
    const live = backend.live;
    try std.testing.expectError(error.PlantedDrain, weights.close());
    try std.testing.expectEqual(live, backend.live);
    backend.drain_fail = false;
    try weights.close();
    try std.testing.expectEqual(@as(usize, 0), backend.live);
    for (1..live + 1) |fail| {
        backend.calls = 0;
        backend.fail_at = fail;
        try std.testing.expectError(error.PlantedUpload, Weights.open(a, &backend, &reader, &c, std.math.maxInt(u64), &problem));
        try std.testing.expectEqual(@as(usize, 0), backend.live);
    }
}

test "Qwen4 embedding accounting: tied heads count once and unsupported explicit placements refuse before allocation" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const embedding = @import("input_embedding.zig");
    for ([_]bool{ false, true }) |tied| {
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
        defer c.deinit();
        c.tie_embeddings = tied;
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try fixture.write(tmp, mem, &c, false);
        const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        var reader = try Reader.open(a, std.testing.io, path, &c, &p);
        defer reader.close();
        const bytes = try embedding.measure(Recording, &reader, &c, .auto, &p);
        const table = try embedding.weight(&reader);
        try std.testing.expectEqual(table.bytes.len, bytes.stored);
        try std.testing.expectEqual(bytes.stored, bytes.host_ram);
        try std.testing.expectEqual(tied, bytes.shared_head);
        try std.testing.expectEqual(@as(u64, if (tied) try Recording.allocationBytes(table.bytes.len) else 0), bytes.device);
        var backend: Recording = .{};
        if (tied) {
            try std.testing.expectError(error.UnsupportedQwen4, Placed(Recording).openFor(a, &backend, &reader, &c, std.math.maxInt(u64), .host, &p));
            try std.testing.expectEqualStrings("--embedding-residency host: tied lm_head", p.name());
            try std.testing.expectEqual(@as(usize, 0), backend.calls);
        }
        var weights = try Placed(Recording).open(a, &backend, &reader, &c, std.math.maxInt(u64), &p);
        defer weights.close() catch unreachable;
        try std.testing.expectEqual(tied, weights.matrices.contains("model.embed_tokens"));
    }
}

test "Qwen4 placement: real MLX4 MLX8 FP8 and NVFP4 storage retains A16 maps and row lookup" {
    for ([_][]const u8{
        "\"quantization\":{\"bits\":4,\"group_size\":32}",
        "\"quantization\":{\"bits\":8,\"group_size\":32}",
        "\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"FP8\"}",
        "\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\",\"group_size\":16}",
    }) |recipe| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const mem = arena.allocator();
        var doc = try std.json.parseFromSliceLeaky(std.json.Value, mem, @embedFile("fixtures/tiny-dense.json"), .{});
        for ([_][]const u8{ "hidden_size", "hc_lowrank", "intermediate_size", "num_attention_heads", "linear_num_value_heads", "ple_embed_dim" }, [_]i64{ 32, 32, 64, 4, 8, 128 }) |key, value| try doc.object.put(mem, key, .{ .integer = value });
        const text = try std.json.Stringify.valueAlloc(mem, doc, .{});
        const json = try std.fmt.allocPrint(mem, "{s},{s}}}", .{ text[0 .. text.len - 1], recipe });
        var problem: cfg.Problem = .{};
        var c = try cfg.parse(a, json, &problem);
        defer c.deinit();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        try fixture.write(tmp, mem, &c, false);
        var reader = try Reader.open(a, std.testing.io, path, &c, &problem);
        defer reader.close();
        var backend: Recording = .{};
        var weights = try Placed(Recording).open(a, &backend, &reader, &c, std.math.maxInt(u64), &problem);
        defer weights.close() catch unreachable;
        var row: [32]u16 = undefined;
        try weights.lookup("model.embed_tokens", 7, &row, &problem);
        for (row) |element| try std.testing.expectEqual(@as(u16, 0x3f00), element);
        try std.testing.expectError(error.Qwen4LookupShape, weights.lookup("model.embed_tokens", 7, row[0..16], &problem));
        var model = try @import("model.zig").Model(Recording).init(a, &weights, &problem);
        defer model.deinit();
        try std.testing.expectEqual(@as(usize, 2), model.layers.len);
        try std.testing.expectEqual(c.intermediate, @as(usize, @intCast(model.layers[0].dense.?.gate.params.n)));
        try std.testing.expect(!model.layers[0].mixer.linear.norm.centered);
        try std.testing.expect(model.layers[0].attention.norm.centered);
        try std.testing.expect(model.layers[0].attention.norm.prepared);
        try std.testing.expect(model.layers[0].mixer.linear.norm.mid_bf16);
        try std.testing.expect(model.layers[0].mixer.linear.conv_bf16);
        try std.testing.expectEqual(@as(f32, 1), std.mem.bytesToValue(f32, model.layers[0].attention.norm.buffer[0..4]));
        try std.testing.expectEqual(@as(f32, 0), std.mem.bytesToValue(f32, model.layers[0].mixer.linear.norm.buffer[0..4]));
        try std.testing.expect(model.layers[1].mixer.indexed.qn.centered);
        try std.testing.expectEqualStrings("model.layers.0.ple.ple_embedding.ngram_embedding", model.layers[0].ple.?.table);
        try std.testing.expectEqual(@as(usize, c.ngram - 1), model.layers[0].ple.?.policy.ngram - 1);
        const policy = model.layers[0].ple.?.policy;
        try std.testing.expect(!@hasField(@TypeOf(policy), "a"));
        const history = try mem.alloc(u32, c.ngram - 1);
        @memset(history, c.ple_eos);
        const ids = try mem.alloc(usize, policy.sizes.len);
        try policy.step(history, 7, ids);
        try std.testing.expectEqual(@as(u32, 7), history[history.len - 1]);
        const wrong = weights.matrices.getPtr("model.layers.0.mlp.gate_proj").?;
        wrong.params.n -= 1;
        try std.testing.expectError(error.UnsupportedQwen4, @import("model.zig").Model(Recording).init(a, &weights, &problem));
        try std.testing.expectEqualStrings("model.layers.0.mlp.gate_proj", problem.name());
        wrong.params.n += 1;
        const projected = weights.matrices.get("model.layers.0.mlp.gate_proj").?;
        try std.testing.expectEqual(@as(c_int, 32), projected.params.k);
        try std.testing.expectEqual(@as(c_int, @intCast(@backingInt(c.quant.default.format))), @backingInt(projected.params.format));
        try std.testing.expectEqualSlices(u8, (try reader.get("model.layers.0.mlp.gate_proj.weight")).bytes, projected.weight);
    }
}

test "Qwen4 placement: original F32 convolution and norm storage survive exact preparation" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try fixture.writeF32Vectors(tmp, mem, &c);
    var reader = try Reader.open(a, std.testing.io, path, &c, &problem);
    defer reader.close();
    var backend: Recording = .{};
    var weights = try Placed(Recording).open(a, &backend, &reader, &c, std.math.maxInt(u64), &problem);
    defer weights.close() catch unreachable;
    var model = try @import("model.zig").Model(Recording).init(a, &weights, &problem);
    defer model.deinit();
    const linear = model.layers[0].mixer.linear;
    try std.testing.expect(!linear.conv_bf16);
    try std.testing.expect(!linear.norm.mid_bf16);
    try std.testing.expectEqual(@as(u4, 7), @import("cuda_gdn.zig").weightFlags(linear.conv_bf16, linear.norm.mid_bf16));
    for ([_][]const u8{ "model.layers.0.linear_attn.conv1d.weight", "model.layers.0.linear_attn.norm.weight", "model.layers.0.linear_attn.A_log", "model.layers.0.linear_attn.dt_bias" }) |name| {
        const tensor = try reader.get(name);
        try std.testing.expectEqual(@TypeOf(tensor.dtype).f32, tensor.dtype);
        try std.testing.expectEqualSlices(u8, tensor.bytes, weights.vectors.get(name).?);
    }
    const hc = try reader.get("model.layers.0.attn_hyper_connection.hc_norm.weight");
    const raw = std.mem.bytesAsSlice(f32, hc.bytes);
    const prepared = std.mem.bytesAsSlice(f32, model.layers[0].attention.norm.buffer);
    for (raw, prepared) |v, actual| try std.testing.expectEqual(@as(f32, 1) + v, actual);
}
test "Qwen4 placement: an EXLR8 release folder uploads the same matrices, rows and PLE rows as a plain folder" {
    const exlr8 = @import("exlr8_fixture.zig");
    for ([_]@import("weights.zig").PackedPle{ .scaled_fp8, .bf16 }) |ple| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        var problem: cfg.Problem = .{};
        var c = try exlr8.config(&problem);
        defer c.deinit();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const f = try exlr8.folders(tmp, arena.allocator(), &c, ple);
        var readers: [2]Reader = .{ try Reader.open(a, std.testing.io, f.plain, &c, &problem), undefined };
        defer readers[0].close();
        readers[1] = try Reader.open(a, std.testing.io, f.release, &c, &problem);
        defer readers[1].close();
        var backends: [2]Recording = .{ .{}, .{} };
        var placed: [2]Placed(Recording) = .{ try Placed(Recording).open(a, &backends[0], &readers[0], &c, std.math.maxInt(u64), &problem), undefined };
        defer placed[0].close() catch unreachable;
        placed[1] = try Placed(Recording).open(a, &backends[1], &readers[1], &c, std.math.maxInt(u64), &problem);
        defer placed[1].close() catch unreachable;
        try std.testing.expectEqual(placed[0].bytes, placed[1].bytes);
        try std.testing.expectEqual(placed[0].matrices.count(), placed[1].matrices.count());
        var it = placed[0].matrices.iterator();
        while (it.next()) |e| try std.testing.expectEqualSlices(u8, e.value_ptr.weight, placed[1].matrices.get(e.key_ptr.*).?.weight);
        const table = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding";
        var rows: [2][16]u16 = undefined;
        const last = readers[0].header.get(table ++ ".shard_0.weight").?.shape[0] * c.ngram_parts - 1;
        for ([_]usize{ 0, 1, last }) |id| {
            for (&placed, &rows) |*w, *row| try w.lookup(table, id, row[0..4], &problem);
            try std.testing.expectEqualSlices(u16, rows[0][0..4], rows[1][0..4]);
            for (&placed, &rows) |*w, *row| try w.lookup("model.language_model.embed_tokens", id % c.vocab, row, &problem);
            try std.testing.expectEqualSlices(u16, &rows[0], &rows[1]);
        }
    }
}

test "Qwen4 placement: rowBytes names the stored bytes lookup reads, and nothing past the table" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.writeNonzero(tmp, mem, &c);
    var reader = try Reader.open(a, std.testing.io, try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path}), &c, &problem);
    defer reader.close();
    var backend: Recording = .{};
    var weights = try Placed(Recording).open(a, &backend, &reader, &c, std.math.maxInt(u64), &problem);
    defer weights.close() catch {};
    var rows: [2][16]u16 = undefined;
    for (&rows, 3..) |*row, id| {
        try weights.lookup("model.embed_tokens", id, row, &problem);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(row), (try weights.rowBytes("model.embed_tokens", id, row.len, &problem)).?);
    }
    try std.testing.expect(!std.mem.eql(u16, &rows[0], &rows[1])); // the fixture's rows differ, so a wrong row is seen
    try std.testing.expect((try weights.rowBytes("model.embed_tokens", 32, 16, &problem)) == null);
}

test "Qwen4 V2b placement: Q8 g64 and BF16 stay stored while scaled FP8 rows cross shard seams exactly" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var doc = try std.json.parseFromSliceLeaky(std.json.Value, mem, @embedFile("fixtures/tiny-dense.json"), .{});
    for ([_][]const u8{
        "hidden_size",            "hc_lowrank",          "intermediate_size",     "num_attention_heads", "linear_num_key_heads",
        "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "ple_embed_dim",
    }, [_]i64{ 64, 64, 128, 8, 4, 4, 16, 16, 256 }) |key, value| try doc.object.put(mem, key, .{ .integer = value });
    const raw = try std.json.Stringify.valueAlloc(mem, doc, .{});
    const json = try std.fmt.allocPrint(mem, "{s},\"quantization\":{{\"bits\":8,\"group_size\":64}}}}", .{raw[0 .. raw.len - 1]});
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, json, &p);
    defer c.deinit();
    c.experts = 256;
    c.top_k = 8;
    c.intermediate = 512;
    c.tfq_v2b = true;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try fixture.writeTfp6(tmp, mem, &c);
    var reader = try Reader.openLayout(a, std.testing.io, path, &c, .tfp6, &p);
    defer reader.close();
    var backend: Recording = .{};
    var placed = try Placed(Recording).open(a, &backend, &reader, &c, std.math.maxInt(u64), &p);
    defer placed.close() catch unreachable;
    for ([_][]const u8{ "model.layers.0.mlp.gate", "model.layers.0.mlp.shared_expert_gate", "model.layers.0.linear_attn.in_proj_a", "model.layers.0.linear_attn.in_proj_b" }) |name| {
        const matrix = placed.matrices.get(name).?;
        try std.testing.expectEqual(@import("core").weight_only.Format.bf16, matrix.params.format);
        const key = try std.fmt.allocPrint(mem, "{s}.weight", .{name});
        try std.testing.expectEqualSlices(u8, (try reader.get(key)).bytes, matrix.weight);
    }
    for ([_][]const u8{ "lm_head", "model.layers.0.linear_attn.in_proj_qkv", "model.layers.1.self_attn.q_proj" }) |name| {
        const matrix = placed.matrices.get(name).?;
        try std.testing.expectEqual(@import("core").weight_only.Format.mlx8, matrix.params.format);
        try std.testing.expectEqual(@as(c_int, 64), matrix.params.group);
        inline for (.{ "weight", "scales", "biases" }) |tail| {
            const key = try std.fmt.allocPrint(mem, "{s}.{s}", .{ name, tail });
            try std.testing.expectEqualSlices(u8, (try reader.get(key)).bytes, @field(matrix, tail));
        }
    }
    var embedding: [64]u16 = undefined;
    try placed.lookup("model.embed_tokens", 7, &embedding, &p);
    for (embedding) |v| try std.testing.expectEqual(@as(u16, 0x3f00), v);
    const table = "model.layers.0.ple.ple_embedding.ngram_embedding";
    const first = try reader.get(table ++ ".shard_0.weight");
    for ([_]usize{ 0, first.shape[0] - 1, first.shape[0], 2 * first.shape[0] - 1 }) |id| {
        var row: [64]u16 = undefined;
        try placed.lookup(table, id, &row, &p);
        for (row, 0..) |v, i| try std.testing.expectEqual(([_]u16{ 0x3f00, 0xbf80, 0x3a80, 0x4360 })[i % 4], v);
    }
    try std.testing.expect(!placed.matrices.contains(table));
    try std.testing.expect(!placed.vectors.contains(table ++ ".weight_scale"));
    try std.testing.expectError(error.Qwen4LookupShape, placed.lookup(table, 2 * first.shape[0], &embedding, &p));
}
