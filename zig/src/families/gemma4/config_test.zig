//! Parameterized Gemma 4 config admission tests: runs every check under the selected width policy.
const std = @import("std");

pub fn Tests(comptime cfg: type) type {
    return struct {
        const fixture = @embedFile("fixtures/config.json");
        /// 4-bit 12B config as tools/zig/gemma4_12b_convert.py writes it: unified model types (text model part).
        const fixture_12b = @embedFile("fixtures/config_12b.json");
        /// The E4B's config as its converter writes it: the text model's part, a quantization table, no towers.
        const fixture_e4b = @embedFile("fixtures/config_e4b.json");
        /// The 26B-A4B MoE's config: 30 layers, 128 experts top-8, parallel dense MLP, 8-bit router.proj.
        const fixture_26b = @embedFile("fixtures/config_26b_a4b.json");

        fn boundaryFixture(base: []const u8, key: []const u8, value: []const u8, root_eos: bool) ![]u8 {
            const a = std.testing.allocator;
            var p = try std.json.parseFromSlice(std.json.Value, a, base, .{});
            defer p.deinit();
            const v = try std.json.parseFromSlice(std.json.Value, a, value, .{});
            defer v.deinit();
            if (root_eos) {
                try p.value.object.put(p.arena.allocator(), key, v.value);
            } else {
                if (std.mem.eql(u8, key, "eos_token_id")) _ = p.value.object.swapRemove(key);
                const text = p.value.object.getPtr("text_config").?;
                try text.object.put(p.arena.allocator(), key, v.value);
            }
            return std.json.Stringify.valueAlloc(a, p.value, .{});
        }

        test "Gemma context boundaries refuse before unsigned conversion in both geometries" {
            const a = std.testing.allocator;
            for ([_][]const u8{ fixture, fixture_12b }) |base| {
                for ([_][]const u8{ "-9223372036854775808", "-1", "0", "262145", "9223372036854775807" }) |value| {
                    const bytes = try boundaryFixture(base, "max_position_embeddings", value, false);
                    defer a.free(bytes);
                    try std.testing.expectError(error.BadGemmaContext, cfg.parse(a, bytes));
                }
                for ([_][]const u8{ "1", "262144" }) |value| {
                    const bytes = try boundaryFixture(base, "max_position_embeddings", value, false);
                    defer a.free(bytes);
                    const c = try cfg.parse(a, bytes);
                    try std.testing.expectEqual(try std.fmt.parseInt(usize, value, 10), c.context);
                }
            }
        }

        test "Gemma EOS scalar and array boundaries are checked at root and text fallback" {
            const a = std.testing.allocator;
            for ([_][]const u8{ fixture, fixture_12b }) |base| {
                for ([_]bool{ false, true }) |root_eos| {
                    for ([_][]const u8{
                        "-1",   "262144",         "4294967296",   "9223372036854775807",
                        "[-1]", "[1,4294967296]", "[0,1,2,3,-1]", "[]",
                        "null", "\"1\"",
                    }) |value| {
                        const bytes = try boundaryFixture(base, "eos_token_id", value, root_eos);
                        defer a.free(bytes);
                        try std.testing.expectError(error.BadGemmaEos, cfg.parse(a, bytes));
                    }
                    for ([_][]const u8{ "0", "262143", "[0,262143]" }) |value| {
                        const bytes = try boundaryFixture(base, "eos_token_id", value, root_eos);
                        defer a.free(bytes);
                        const c = try cfg.parse(a, bytes);
                        try std.testing.expect(c.eos_count > 0);
                        for (c.eos[0..c.eos_count]) |id| try std.testing.expect(id < cfg.vocab);
                    }
                }
            }
        }

        fn edited(gpa: std.mem.Allocator, from: []const u8, to: []const u8) ![]u8 {
            return std.mem.replaceOwned(u8, gpa, fixture, from, to);
        }

        fn edited12b(gpa: std.mem.Allocator, edits: []const [2][]const u8) ![]u8 {
            var bytes = try gpa.dupe(u8, fixture_12b);
            for (edits) |e| {
                const next = try std.mem.replaceOwned(u8, gpa, bytes, e[0], e[1]);
                gpa.free(bytes);
                bytes = next;
            }
            return bytes;
        }

        fn editedE4b(gpa: std.mem.Allocator, from: []const u8, to: []const u8) ![]u8 {
            return std.mem.replaceOwned(u8, gpa, fixture_e4b, from, to);
        }

        fn edited26b(gpa: std.mem.Allocator, from: []const u8, to: []const u8) ![]u8 {
            return std.mem.replaceOwned(u8, gpa, fixture_26b, from, to);
        }

        test "the 31B 4-bit checkpoint's config is admitted, with its context and end tokens" {
            const c = try cfg.parse(std.testing.allocator, fixture);
            try std.testing.expectEqualStrings("31B", c.geo.name);
            try std.testing.expectEqual(cfg.dense31b, c.geo);
            try std.testing.expectEqual(@as(usize, 262144), c.context);
            try std.testing.expectEqualSlices(u32, &.{ 1, 106, 50 }, c.eos[0..c.eos_count]);
        }

        test "the 12B's unified text model is admitted with its own geometry" {
            const c = try cfg.parse(std.testing.allocator, fixture_12b);
            try std.testing.expectEqualStrings("12B", c.geo.name);
            try std.testing.expectEqual(cfg.unified12b, c.geo);
            try std.testing.expectEqual(@as(usize, 48), c.geo.layers);
            try std.testing.expectEqual(@as(usize, 262144), c.context);
            try std.testing.expectEqualSlices(u32, &.{ 1, 106, 50 }, c.eos[0..c.eos_count]);
        }

        test "the E4B's per-layer inputs, shared caches and separate values are admitted as geometry" {
            const c = try cfg.parse(std.testing.allocator, fixture_e4b);
            try std.testing.expectEqualStrings("E4B", c.geo.name);
            try std.testing.expectEqual(cfg.e4b, c.geo);
            try std.testing.expectEqual(@as(usize, 42), c.geo.layers);
            try std.testing.expectEqual(@as(usize, 512), c.geo.sliding_window);
            try std.testing.expectEqual(@as(usize, 2), c.geo.kvHeads(23));
            try std.testing.expectEqual(@as(usize, 65536), c.context);
            try std.testing.expectEqualSlices(u32, &.{ 1, 106 }, c.eos[0..c.eos_count]);
            const heads = try editedE4b(std.testing.allocator, "\"num_global_key_value_heads\": null", "\"num_global_key_value_heads\": 2");
            defer std.testing.allocator.free(heads);
            try std.testing.expectEqual(cfg.e4b, (try cfg.parse(std.testing.allocator, heads)).geo);
        }

        test "the 26B-A4B MoE config is admitted with 128 experts, top-8, 30 layers and 8-bit router" {
            const c = try cfg.parse(std.testing.allocator, fixture_26b);
            try std.testing.expectEqualStrings("26B-A4B", c.geo.name);
            try std.testing.expectEqual(cfg.moe26b, c.geo);
            try std.testing.expect(c.geo.isMoe());
            try std.testing.expectEqual(@as(usize, 30), c.geo.layers);
            try std.testing.expectEqual(@as(usize, 128), c.geo.num_experts);
            try std.testing.expectEqual(@as(usize, 8), c.geo.top_k_experts);
            try std.testing.expectEqual(@as(usize, 704), c.geo.moe_intermediate);
            try std.testing.expectEqual(@as(usize, 262144), c.context);
            try std.testing.expectEqualSlices(u32, &.{ 1, 106, 50 }, c.eos[0..c.eos_count]);
            try std.testing.expectEqual(@as(?cfg.widths.Width, .{ .bits = 8, .group = 64 }), c.widths.router[0]);
            try std.testing.expectEqual(@as(?cfg.widths.Width, .{ .bits = 8, .group = 64 }), c.widths.router[29]);
            try std.testing.expectEqual(cfg.widths.fast, c.widths.expert_gate[0]);
            try std.testing.expectError(error.GemmaMoeNotServed, c.requireDense());
        }

        test "malformed 26B-A4B MoE configs are refused by name" {
            const gpa = std.testing.allocator;
            const cases = .{
                .{ "\"num_experts\": 128", "\"num_experts\": 64", error.UnsupportedGemmaGeometry },
                .{ "\"top_k_experts\": 8", "\"top_k_experts\": 4", error.UnsupportedGemmaGeometry },
                .{ "\"moe_intermediate_size\": 704", "\"moe_intermediate_size\": 1024", error.UnsupportedGemmaGeometry },
                .{ "\"num_experts\": 128", "\"num_experts\": null", error.BadGemmaConfig },
                .{ "\"hidden_size_per_layer_input\": 0", "\"hidden_size_per_layer_input\": 256", error.BadGemmaConfig },
                .{ "\"num_hidden_layers\": 30", "\"num_hidden_layers\": 48", error.UnsupportedGemmaGeometry },
            };
            inline for (cases) |case| {
                const bytes = try edited26b(gpa, case[0], case[1]);
                defer gpa.free(bytes);
                try std.testing.expectError(case[2], cfg.parse(gpa, bytes));
            }
        }

        test "a backend that serves no E-series refuses each of its three needs by name" {
            for ([_]cfg.Geometry{ cfg.dense31b, cfg.unified12b }) |g| try (cfg.Config{ .geo = g, .context = 1 }).requireDense();
            try std.testing.expectError(error.GemmaPerLayerInputsNotServed, (try cfg.parse(std.testing.allocator, fixture_e4b)).requireDense());
            var geo = cfg.dense31b;
            geo.layer_input = 256;
            try std.testing.expectError(error.GemmaPerLayerInputsNotServed, (cfg.Config{ .geo = geo, .context = 1 }).requireDense());
            geo = cfg.dense31b;
            geo.shared_layers = 18;
            try std.testing.expectError(error.GemmaSharedKvNotServed, (cfg.Config{ .geo = geo, .context = 1 }).requireDense());
            geo = cfg.dense31b;
            geo.keys_are_values = false;
            try std.testing.expectError(error.GemmaKeysNotValues, (cfg.Config{ .geo = geo, .context = 1 }).requireDense());
        }

        test "malformed E-series geometries are refused, and well-formed other sizes are not the E4B" {
            const gpa = std.testing.allocator;
            const cases = .{
                .{ "\"num_kv_shared_layers\": 18", "\"num_kv_shared_layers\": 42", error.BadGemmaConfig },
                .{ "\"num_kv_shared_layers\": 18", "\"num_kv_shared_layers\": -1", error.BadGemmaConfig },
                .{ "\"num_kv_shared_layers\": 18", "\"num_kv_shared_layers\": 41", error.BadGemmaConfig },
                .{ "\"num_kv_shared_layers\": 18", "\"num_kv_shared_layers\": 37", error.BadGemmaConfig },
                .{ "\"hidden_size_per_layer_input\": 256", "\"hidden_size_per_layer_input\": 0", error.BadGemmaConfig },
                .{ "\"vocab_size_per_layer_input\": 262144", "\"vocab_size_per_layer_input\": 0", error.BadGemmaConfig },
                .{ "\"num_kv_shared_layers\": 18", "\"num_kv_shared_layers\": 12", error.UnsupportedGemmaGeometry },
                .{ "\"hidden_size_per_layer_input\": 256", "\"hidden_size_per_layer_input\": 128", error.UnsupportedGemmaGeometry },
                .{ "\"vocab_size_per_layer_input\": 262144", "\"vocab_size_per_layer_input\": 1024", error.UnsupportedGemmaGeometry },
                .{ "\"attention_k_eq_v\": false", "\"attention_k_eq_v\": true", error.UnsupportedGemmaGeometry },
                .{ "\"num_global_key_value_heads\": null", "\"num_global_key_value_heads\": 4", error.UnsupportedGemmaGeometry },
                .{ "\"sliding_window\": 512", "\"sliding_window\": 1024", error.UnsupportedGemmaGeometry },
                .{ "\"num_hidden_layers\": 42", "\"num_hidden_layers\": 48", error.UnsupportedGemmaGeometry },
            };
            inline for (cases) |c| {
                const bytes = try editedE4b(gpa, c[0], c[1]);
                defer gpa.free(bytes);
                try std.testing.expect(!std.mem.eql(u8, bytes, fixture_e4b));
                try std.testing.expectError(c[2], cfg.parse(gpa, bytes));
            }
        }

        test "the E4B's caches belong to its first 24 layers, every other geometry's to all" {
            try std.testing.expectEqual(@as(usize, 24), cfg.e4b.cacheLayers());
            try std.testing.expectEqual(@as(usize, 60), cfg.dense31b.cacheLayers());
            try std.testing.expectEqual(@as(usize, 48), cfg.unified12b.cacheLayers());
            for (cfg.e4b.cacheLayers()..cfg.e4b.layers) |i| try std.testing.expect(cfg.cacheOwner(i, cfg.e4b.cacheLayers()).? < cfg.e4b.cacheLayers());
        }

        test "the cache a shared layer reads is the last layer of its kind before the shared ones" {
            try std.testing.expectEqual(@as(?usize, 5), cfg.cacheOwner(5, 24));
            try std.testing.expectEqual(@as(?usize, 22), cfg.cacheOwner(24, 24));
            try std.testing.expectEqual(@as(?usize, 22), cfg.cacheOwner(40, 24));
            try std.testing.expectEqual(@as(?usize, 23), cfg.cacheOwner(29, 24));
            try std.testing.expectEqual(@as(?usize, 23), cfg.cacheOwner(41, 24));
            try std.testing.expectEqual(@as(?usize, 0), cfg.cacheOwner(1, 1));
            try std.testing.expectEqual(@as(?usize, null), cfg.cacheOwner(5, 1));
        }

        test "a model type with the other geometry's sizes is refused" {
            const gpa = std.testing.allocator;
            const dense12b = try edited12b(gpa, &.{.{ "\"model_type\": \"gemma4_unified\",", "\"model_type\": \"gemma4\"," }});
            defer gpa.free(dense12b);
            try std.testing.expectError(error.UnsupportedGemmaGeometry, cfg.parse(gpa, dense12b));
            const unified31b = try edited(gpa, "\"model_type\": \"gemma4\"", "\"model_type\": \"gemma4_unified\"");
            defer gpa.free(unified31b);
            const unified31b_text = try std.mem.replaceOwned(u8, gpa, unified31b, "\"gemma4_text\"", "\"gemma4_unified_text\"");
            defer gpa.free(unified31b_text);
            try std.testing.expectError(error.UnsupportedGemmaGeometry, cfg.parse(gpa, unified31b_text));
            const sixty = try edited12b(gpa, &.{.{ "\"num_hidden_layers\": 48", "\"num_hidden_layers\": 60" }});
            defer gpa.free(sixty);
            try std.testing.expectError(error.UnsupportedGemmaGeometry, cfg.parse(gpa, sixty));
            const wide = try edited12b(gpa, &.{.{ "\"num_key_value_heads\": 8", "\"num_key_value_heads\": 16" }});
            defer gpa.free(wide);
            try std.testing.expectError(error.UnsupportedGemmaGeometry, cfg.parse(gpa, wide));
        }

        test "each other unified layout is refused by name" {
            const gpa = std.testing.allocator;
            const cases = .{
                .{ "\"model_type\": \"gemma4_unified_text\"", "\"model_type\": \"gemma4_text\"", error.GemmaUnifiedNotServed },
                .{ "\"hidden_size_per_layer_input\": 0", "\"hidden_size_per_layer_input\": 256", error.UnsupportedGemmaGeometry },
                .{ "\"num_kv_shared_layers\": 0", "\"num_kv_shared_layers\": 18", error.UnsupportedGemmaGeometry },
                .{ "\"enable_moe_block\": false", "\"enable_moe_block\": true", error.GemmaMoeNotServed },
                .{ "\"bits\": 4", "\"bits\": 7", error.UnsupportedGemmaQuantization },
            };
            inline for (cases) |c| {
                const bytes = try edited12b(gpa, &.{.{ c[0], c[1] }});
                defer gpa.free(bytes);
                try std.testing.expect(!std.mem.eql(u8, bytes, fixture_12b));
                try std.testing.expectError(c[2], cfg.parse(gpa, bytes));
            }
        }

        test "each other Gemma 4 layout is refused by name" {
            const gpa = std.testing.allocator;
            const cases = .{
                .{ "\"enable_moe_block\": false", "\"enable_moe_block\": true", error.BadGemmaConfig },
                .{ "\"model_type\": \"gemma4\"", "\"model_type\": \"gemma4_unified\"", error.GemmaUnifiedNotServed },
                .{ "\"attention_k_eq_v\": true", "\"attention_k_eq_v\": false", error.BadGemmaConfig },
                .{ "\"num_kv_shared_layers\": 0", "\"num_kv_shared_layers\": 18", error.BadGemmaConfig },
                .{ "\"hidden_size_per_layer_input\": 0", "\"hidden_size_per_layer_input\": 256", error.UnsupportedGemmaGeometry },
                .{ "\"sliding_window\": 1024", "\"sliding_window\": 512", error.UnsupportedGemmaGeometry },
            };
            inline for (cases) |c| {
                const bytes = try edited(gpa, c[0], c[1]);
                defer gpa.free(bytes);
                try std.testing.expect(!std.mem.eql(u8, bytes, fixture));
                try std.testing.expectError(c[2], cfg.parse(gpa, bytes));
            }
        }

        test "other widths are admitted per module, and quantization_config must agree" {
            const gpa = std.testing.allocator;
            const eight = try edited12b(gpa, &.{.{ "\"bits\": 4", "\"bits\": 8" }}); // both tables
            defer gpa.free(eight);
            const c8 = try cfg.parse(gpa, eight);
            try std.testing.expectEqual(@as(u8, 8), c8.widths.of(47, .down).bits);
            try std.testing.expect(!c8.widths.allFast(c8.geo.layers));
            try std.testing.expect((try cfg.parse(gpa, fixture_12b)).widths.allFast(48));
            const entry = "\"group_size\": 64, \"language_model.model.layers.0.mlp.down_proj\": {\"bits\": 8, \"group_size\": 64},";
            const one = try edited(gpa, "\"quantization\": {\n        \"group_size\": 64,", "\"quantization\": {" ++ entry);
            defer gpa.free(one);
            try std.testing.expect(!std.mem.eql(u8, one, fixture));
            try std.testing.expectError(error.UnsupportedGemmaQuantization, cfg.parse(gpa, one)); // quantization_config disagrees
            const both = try edited(gpa, "\"group_size\": 64,", entry);
            defer gpa.free(both);
            const c = try cfg.parse(gpa, both);
            try std.testing.expectEqual(@as(u8, 8), c.widths.of(0, .down).bits);
            try std.testing.expectEqual(@as(u8, 4), c.widths.of(1, .down).bits);
        }

        test "the E4B's global layers store a v_proj, so an entry for it is read" {
            const gpa = std.testing.allocator;
            const entry = "\"group_size\": 64, \"language_model.model.layers.5.self_attn.v_proj\": {\"bits\": 8, \"group_size\": 64},";
            const bytes = try editedE4b(gpa, "\"group_size\": 64,", entry);
            defer gpa.free(bytes);
            const c = try cfg.parse(gpa, bytes);
            try std.testing.expectEqual(@as(u8, 8), c.widths.of(5, .v).bits);
            try std.testing.expectEqual(@as(u8, 4), c.widths.of(4, .v).bits);
        }

        test "layer kinds, head dims and the proportional RoPE table" {
            try std.testing.expect(!cfg.global(0) and cfg.global(5) and cfg.global(59) and !cfg.global(58));
            try std.testing.expectEqual(@as(usize, 512), cfg.headDim(11));
            try std.testing.expectEqual(@as(usize, 16), cfg.dense31b.kvHeads(1));
            try std.testing.expectEqual(@as(usize, 1), cfg.unified12b.kvHeads(47));
            try std.testing.expectEqual(@as(usize, 4096), cfg.dense31b.kvWidth());
            try std.testing.expectEqual(@as(usize, 2048), cfg.unified12b.kvWidth());
            var g: [cfg.global_dim / 2]f32 = undefined;
            cfg.inverseFrequencies(true, &g);
            try std.testing.expectEqual(@as(f32, 1.0), g[0]);
            try std.testing.expect(g[63] > 0 and g[64] == 0 and g[255] == 0);
            var s: [cfg.sliding_dim / 2]f32 = undefined;
            cfg.inverseFrequencies(false, &s);
            try std.testing.expect(s[127] > 0 and s[127] < s[1]);
        }

        test "selected widths policy rejects out-of-policy widths and does not conflate distinct policies" {
            const log_level = std.testing.log_level;
            std.testing.log_level = .err;
            defer std.testing.log_level = log_level;
            const gpa = std.testing.allocator;
            const cases = .{
                .{ "\"group_size\": 64", "\"group_size\": 32", error.GemmaWidthNotRead },
                .{ "\"group_size\": 64", "\"group_size\": 128", error.GemmaWidthNotRead },
                .{ "\"mode\": \"affine\"", "\"mode\": \"mxfp4\"", error.UnsupportedGemmaQuantization },
            };
            inline for (cases) |case| {
                const bad = try edited12b(gpa, &.{.{ case[0], case[1] }});
                defer gpa.free(bad);
                try std.testing.expectError(case[2], cfg.parse(gpa, bad));
            }
            const base_config = @import("config_base.zig");
            const FourOnly = struct {
                pub const group = 64;
                pub const Widths = struct { bits: u8 = 4 };
                pub const Error = error{UnsupportedGemmaQuantization} || std.mem.Allocator.Error;
                pub fn read(_: std.mem.Allocator, quant: std.json.ObjectMap, _: usize, _: bool, _: bool) Error!Widths {
                    const b = quant.get("bits") orelse return error.UnsupportedGemmaQuantization;
                    if (b != .integer or b.integer != 4) return error.UnsupportedGemmaQuantization;
                    return .{ .bits = 4 };
                }
            };
            const EightOnly = struct {
                pub const group = 64;
                pub const Widths = struct { bits: u8 = 8 };
                pub const Error = error{GemmaWidthNotRead} || std.mem.Allocator.Error;
                pub fn read(_: std.mem.Allocator, quant: std.json.ObjectMap, _: usize, _: bool, _: bool) Error!Widths {
                    const b = quant.get("bits") orelse return error.GemmaWidthNotRead;
                    if (b != .integer or b.integer != 8) return error.GemmaWidthNotRead;
                    return .{ .bits = 8 };
                }
            };
            const P4 = base_config.WithWidths(FourOnly);
            const P8 = base_config.WithWidths(EightOnly);
            try std.testing.expect(P4.Config != P8.Config);
            const eight = try edited12b(gpa, &.{.{ "\"bits\": 4", "\"bits\": 8" }});
            defer gpa.free(eight);
            try std.testing.expectEqual(@as(u8, 4), (try P4.parse(gpa, fixture_12b)).widths.bits);
            try std.testing.expectError(error.UnsupportedGemmaQuantization, P4.parse(gpa, eight));
            try std.testing.expectEqual(@as(u8, 8), (try P8.parse(gpa, eight)).widths.bits);
            try std.testing.expectError(error.GemmaWidthNotRead, P8.parse(gpa, fixture_12b));
        }
    };
}
