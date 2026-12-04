//! Molmo3 host admission: the pinned config and shard-header catalogues, and refusals for each kind of mismatch.
const std = @import("std");
const config = @import("config.zig");
const layout = @import("layout.zig");

// allenai/Molmo3-4B at 59552be9728184f8ed4a852100119619032ee864 (Apache-2.0).
const official_config = @embedFile("fixtures/config.json");
/// The shard headers' tensors, split by shard so each file stays within the line cap.
const catalogues = [_][]const u8{ @embedFile("fixtures/tensors-00001-00003.tsv"), @embedFile("fixtures/tensors-00004.tsv") };

/// `official_config` with its only `from` replaced by `to`.
fn edited(a: std.mem.Allocator, from: []const u8, to: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, official_config, from) orelse return error.TestEditNotFound;
    try std.testing.expect(std.mem.indexOfPos(u8, official_config, at + 1, from) == null);
    return std.mem.replaceOwned(u8, a, official_config, from, to);
}

test "Molmo3 config: the pinned 4B config parses to its own numbers" {
    const cfg = try config.parse(std.testing.allocator, official_config);
    try std.testing.expect(std.meta.eql(cfg, config.molmo3_4b));
    try std.testing.expectEqual(@as(usize, 36), cfg.text.layers);
    try std.testing.expectEqual(@as(f64, 5e6), cfg.text.theta);
    try std.testing.expectEqual(@as(usize, 25), cfg.vision.layers);
    try std.testing.expectEqual([2]usize{ 24, 18 }, cfg.adapter.feature_layers);
    try std.testing.expectEqual(@as(u32, 151939), cfg.tokens.image_col);
}

test "Molmo3 config: each changed field is refused by kind" {
    const a = std.testing.allocator;
    const Case = struct { []const u8, []const u8, anyerror };
    const cases = [_]Case{
        .{ "\"model_type\": \"molmo3\"", "\"model_type\": \"molmo2\"", error.UnsupportedMolmo3Config },
        .{ "\"dtype\": \"float32\"", "\"dtype\": \"bfloat16\"", error.UnsupportedMolmo3Config },
        .{ "\"Molmo3ForConditionalGeneration\"", "\"Molmo3ForCausalLM\"", error.UnsupportedMolmo3Config },
        .{ "\"qk_norm_type\": \"qwen3\"", "\"qk_norm_type\": \"olmo\"", error.UnsupportedMolmo3Config },
        .{ "\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"", error.UnsupportedMolmo3Config },
        .{ "\"rope_type\": \"default\"", "\"rope_type\": \"default\", \"factor\": 2.0", error.UnsupportedMolmo3Config },
        .{ "\"hidden_act\": \"gelu_pytorch_tanh\"", "\"hidden_act\": \"gelu\"", error.UnsupportedMolmo3Config },
        .{ "\"mlp_bias\": false", "\"mlp_bias\": true", error.UnsupportedMolmo3Config },
        .{ "\"use_cache\": true", "\"use_cache\": true, \"sliding_window\": 4096", error.UnsupportedMolmo3Config },
        .{ "\"rope_theta\": 5000000.0", "\"rope_theta\": 1000000.0", error.UnsupportedMolmo3Geometry },
        .{ "\"num_hidden_layers\": 36", "\"num_hidden_layers\": 28", error.UnsupportedMolmo3Geometry },
        .{ "\"vocab_size\": 152064", "\"vocab_size\": 153600", error.UnsupportedMolmo3Geometry },
        .{ "\"num_key_value_heads\": 8", "\"num_key_value_heads\": 3", error.BadMolmo3Text },
        .{ "\"num_hidden_layers\": 25", "\"num_hidden_layers\": 24", error.BadMolmo3Adapter },
        .{ "    24,\n      18\n", "    24,\n      24\n", error.BadMolmo3Adapter },
        .{ "    24,\n      18\n", "    24\n", error.UnsupportedMolmo3Geometry },
        .{ "    378,\n      378\n", "    378,\n      392\n", error.UnsupportedMolmo3Geometry },
        .{ "\"num_position_embeddings\": 729", "\"num_position_embeddings\": 576", error.BadMolmo3Vision },
        .{ "\"text_hidden_size\": 2560", "\"text_hidden_size\": 2048", error.BadMolmo3Adapter },
        .{ "\"image_col_id\": 151939", "\"image_col_id\": 152064", error.BadMolmo3Tokens },
        .{ "\"subpatch_hidden_size\": 512", "\"subpatch_hidden_size\": 256", error.UnsupportedMolmo3Geometry },
        .{ "\"hidden_size\": 2560", "\"hidden_size\": \"2560\"", error.BadMolmo3Config },
    };
    for (cases) |case| {
        const text = try edited(a, case[0], case[1]);
        defer a.free(text);
        _ = config.parse(a, text) catch |err| {
            if (err != case[2]) {
                std.debug.print("edit {s} -> {s}: {s}, wanted {s}\n", .{ case[0], case[1], @errorName(err), @errorName(case[2]) });
                return error.TestUnexpectedError;
            }
            continue;
        };
        std.debug.print("edit {s} -> {s} was admitted\n", .{ case[0], case[1] });
        return error.TestExpectedError;
    }
    try std.testing.expectError(error.BadMolmo3Config, config.parse(a, "[]"));
    try std.testing.expectError(error.BadMolmo3Config, config.parse(a, "{}"));
    try std.testing.expect(std.meta.isError(config.parse(a, "{")));
}

const Table = std.StringArrayHashMapUnmanaged(layout.Found);

/// The pinned checkpoint's 733 tensors as its four shard headers list them, from the committed catalogue.
fn official(a: std.mem.Allocator) !Table {
    var table: Table = .empty;
    errdefer table.deinit(a);
    for (catalogues) |catalogue| {
        var lines = std.mem.splitScalar(u8, catalogue, '\n');
        while (lines.next()) |line| {
            if (line.len == 0 or line[0] == '#') continue;
            var fields = std.mem.splitScalar(u8, line, '\t');
            const name = fields.next().?;
            var found: layout.Found = .{ .dtype = layout.DType.parse(fields.next().?).?, .rank = 0, .shape = @splat(0) };
            var dims = std.mem.splitScalar(u8, fields.next().?, ',');
            while (dims.next()) |dim| : (found.rank += 1) found.shape[found.rank] = try std.fmt.parseInt(usize, dim, 10);
            try std.testing.expect(fields.next() == null);
            if (try table.fetchPut(a, name, found) != null) return error.TestDuplicateName;
        }
    }
    try std.testing.expectEqual(@as(usize, 733), table.count());
    return table;
}

/// An index over a table, offering `find` and `keys` as a checkpoint index does.
const Index = struct {
    table: *const Table,

    const Names = struct {
        keys: []const []const u8,
        at: usize = 0,

        pub fn next(self: *Names) ?[]const u8 {
            if (self.at == self.keys.len) return null;
            defer self.at += 1;
            return self.keys[self.at];
        }
    };

    pub fn find(self: Index, name: []const u8) !?layout.Found {
        return self.table.get(name);
    }

    pub fn keys(self: Index) Names {
        return .{ .keys = self.table.keys() };
    }
};

fn checkTable(table: *const Table, diag: *layout.Diag) !void {
    return layout.check(std.testing.allocator, config.molmo3_4b, Index{ .table = table }, diag);
}

test "Molmo3 layout: the pinned shard headers are admitted, every tensor F32, none left over" {
    const a = std.testing.allocator;
    var table = try official(a);
    defer table.deinit(a);
    var diag: layout.Diag = .{};
    try checkTable(&table, &diag);
    for (table.values()) |found| try std.testing.expectEqual(layout.DType.f32, found.dtype);

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const want = try layout.expected(arena.allocator(), try config.parse(a, official_config));
    try std.testing.expectEqual(table.count(), want.len);
    var groups: [4]usize = @splat(0);
    for (want) |t| groups[@backingInt(t.group)] += 1;
    try std.testing.expectEqual([4]usize{ 292, 403, 10, 28 }, groups);
}

test "Molmo3 layout: a missing, extra, reshaped or retyped tensor is refused and named" {
    const a = std.testing.allocator;
    var table = try official(a);
    defer table.deinit(a);
    var diag: layout.Diag = .{};

    const gone = "model.transformer.blocks.35.k_norm.weight";
    const kept = table.fetchOrderedRemove(gone).?;
    try std.testing.expectError(error.MissingMolmo3Tensor, checkTable(&table, &diag));
    try std.testing.expectEqualStrings(gone, diag.name());
    try table.put(a, gone, kept.value);
    try checkTable(&table, &diag);

    const extra = "model.vit.transformer.resblocks.25.attention.wq.weight";
    try table.put(a, extra, table.get("model.vit.transformer.resblocks.24.attention.wq.weight").?);
    try std.testing.expectError(error.UnexpectedMolmo3Tensor, checkTable(&table, &diag));
    try std.testing.expectEqualStrings(extra, diag.name());
    _ = table.orderedRemove(extra);
    try checkTable(&table, &diag);

    const Edit = struct { []const u8, usize, usize, anyerror };
    const edits = [_]Edit{
        .{ "model.transformer.blocks.0.att_proj.weight", 0, 4096, error.Molmo3TensorShape },
        .{ "model.vit.patch_embedding.weight", 1, 1176, error.Molmo3TensorShape },
        .{ "model.connector.positional_embeddings.bias", 1, 1152, error.Molmo3TensorShape },
        .{ "model.mask_affinity.conv.weight", 3, 1, error.Molmo3TensorShape },
    };
    for (edits) |e| {
        const slot = table.getPtr(e[0]).?;
        const before = slot.*;
        slot.shape[e[1]] = e[2];
        try std.testing.expectError(e[3], checkTable(&table, &diag));
        try std.testing.expectEqualStrings(e[0], diag.name());
        slot.* = before;
    }

    const flat = table.getPtr("model.vit.positional_embedding").?;
    flat.rank = 3;
    flat.shape[2] = 1;
    try std.testing.expectError(error.Molmo3TensorShape, checkTable(&table, &diag));
    flat.rank = 2;
    flat.shape[2] = 0;

    for ([_]layout.DType{ .bf16, .f16, .f64 }) |dtype| {
        const head = table.getPtr("lm_head.weight").?;
        head.dtype = dtype;
        try std.testing.expectError(error.Molmo3TensorDtype, checkTable(&table, &diag));
        try std.testing.expectEqualStrings("lm_head.weight", diag.name());
        head.dtype = .f32;
    }
    try checkTable(&table, &diag);
}
