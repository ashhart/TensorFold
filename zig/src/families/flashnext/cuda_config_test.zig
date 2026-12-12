const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! ModelOpt mixed-precision (BF16, MXFP8/32, NVFP4/16) admission tests for Flash Next CUDA.
        const std = @import("std");
        const config = @import("cuda_config.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const gdn = @import("cuda_gdn.zig").NS(S);
        const widths = @import("cuda_widths.zig").NS(S);

        fn served(a: std.mem.Allocator, text: *std.json.ObjectMap, rope_params: *std.json.ObjectMap, mtp: *std.json.ObjectMap, kinds: *std.json.Array, ple: *std.json.Array) !void {
            const shapes = [_]struct { []const u8, i64 }{
                .{ "hidden_size", wt.dims },
                .{ "num_hidden_layers", wt.layers_n },
                .{ "full_attention_interval", 4 },
                .{ "vocab_size", wt.vocab },
                .{ "num_attention_heads", wt.q_heads },
                .{ "num_key_value_heads", wt.kv_heads },
                .{ "head_dim", wt.head_dim },
                .{ "num_experts", wt.experts_n },
                .{ "moe_intermediate_size", wt.moe_w },
                .{ "hc_count", wt.streams },
                .{ "hc_lowrank", wt.low },
                .{ "linear_num_key_heads", gdn.nk },
                .{ "linear_num_value_heads", gdn.nv },
                .{ "linear_key_head_dim", gdn.dk },
                .{ "linear_value_head_dim", gdn.dv },
                .{ "linear_conv_kernel_dim", gdn.taps },
                .{ "indexer_n_heads", wt.index_heads },
                .{ "indexer_head_dim", wt.index_dim },
                .{ "indexer_compress_ratio", wt.index_ratio },
                .{ "mtp_num_hidden_layers", 1 },
            };
            for (shapes) |s| try text.put(a, s[0], .{ .integer = s[1] });
            try text.put(a, "num_experts_per_tok", .{ .integer = @intCast(widths.default.top_k) });
            try text.put(a, "shared_expert_intermediate_size", .{ .integer = @intCast(widths.default.shared) });
            try text.put(a, "rms_norm_eps", .{ .float = 1e-06 });
            try text.put(a, "output_gate_type", .{ .string = "sigmoid" });
            try text.put(a, "hidden_act", .{ .string = "silu" });
            try text.put(a, "attention_bias", .{ .bool = false });
            try text.put(a, "partial_rotary_factor", .{ .float = 0.25 });
            try text.put(a, "indexer_budget", .{ .integer = 2048 });
            try text.put(a, "ple_conv_kernel_size", .{ .integer = 4 });
            try text.put(a, "ngram_size", .{ .integer = 3 });
            for (0..wt.layers_n) |i| try kinds.append(.{ .string = if (wt.linearLayer(i)) "linear_attention" else "full_attention" });
            try text.put(a, "layer_types", .{ .array = kinds.* });
            try ple.append(.{ .integer = 2 });
            try text.put(a, "ple_layer_ids", .{ .array = ple.* });
            try rope_params.put(a, "rope_theta", .{ .integer = 10_000_000 });
            try rope_params.put(a, "partial_rotary_factor", .{ .float = 0.25 });
            try rope_params.put(a, "type", .{ .string = "default" });
            try text.put(a, "rope_parameters", .{ .object = rope_params.* });
            try mtp.put(a, "rope_theta", .{ .integer = 10_000_000 });
            try text.put(a, "mtp", .{ .object = mtp.* });
        }

        fn quantEntry(a: std.mem.Allocator, algo: []const u8, group: i64) !std.json.Value {
            var p: std.json.ObjectMap = .empty;
            try p.put(a, "quant_algo", .{ .string = algo });
            try p.put(a, "group_size", .{ .integer = group });
            return .{ .object = p };
        }

        fn addLayerPart(a: std.mem.Allocator, entries: *std.json.ObjectMap, layer: usize, prefix: []const u8, part: []const u8, algo: []const u8, group: i64) !void {
            const name = try std.fmt.allocPrint(a, "model.language_model.layers.{d}.{s}.{s}", .{ layer, prefix, part });
            try entries.put(a, name, try quantEntry(a, algo, group));
        }

        fn addMxfp8(a: std.mem.Allocator, entries: *std.json.ObjectMap, layer: usize, prefix: []const u8, part: []const u8) !void {
            try addLayerPart(a, entries, layer, prefix, part, "MXFP8", 32);
        }

        fn addNvfp4(a: std.mem.Allocator, entries: *std.json.ObjectMap, layer: usize, prefix: []const u8, part: []const u8) !void {
            try addLayerPart(a, entries, layer, prefix, part, "NVFP4", 16);
        }

        fn addQ2FullLayers(a: std.mem.Allocator, entries: *std.json.ObjectMap, hc_algo: []const u8, hc_group: i64, head_algo: []const u8, head_group: i64) !void {
            for (0..wt.layers_n) |layer| {
                const routed = try std.fmt.allocPrint(a, "model.language_model.layers.{d}.mlp.experts", .{layer});
                try entries.put(a, routed, try quantEntry(a, "NVFP4", 16));
                const prefix = if (wt.linearLayer(layer)) "linear_attn" else "self_attn";
                const parts: []const []const u8 = if (wt.linearLayer(layer)) &.{ "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj" } else &.{ "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj", "o_proj" };
                for (parts) |part| try addNvfp4(a, entries, layer, prefix, part);
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |part| try addNvfp4(a, entries, layer, "mlp.shared_expert", part);
                for ([_][]const u8{ "attn_hyper_connection", "mlp_hyper_connection" }) |hc_kind| {
                    for ([_][]const u8{ "input_mix_weight_down", "block_inject_weight", "input_mix_weight_up" }) |part| {
                        try addLayerPart(a, entries, layer, hc_kind, part, hc_algo, hc_group);
                    }
                }
            }
            try entries.put(a, "lm_head", try quantEntry(a, head_algo, head_group));
        }

        test "mixed precision requires every routed, shared and attention declaration and refuses altered formats" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var text: std.json.ObjectMap = .empty;
            var rope_params: std.json.ObjectMap = .empty;
            var mtp: std.json.ObjectMap = .empty;
            var kinds: std.json.Array = .init(a);
            var ple: std.json.Array = .init(a);
            try served(a, &text, &rope_params, &mtp, &kinds, &ple);
            var quant: std.json.ObjectMap = .empty;
            try quant.put(a, "quant_method", .{ .string = "modelopt" });
            try quant.put(a, "quant_algo", .{ .string = "MIXED_PRECISION" });
            var entries: std.json.ObjectMap = .empty;
            for (0..wt.layers_n) |layer| {
                const routed = try std.fmt.allocPrint(a, "model.language_model.layers.{d}.mlp.experts", .{layer});
                var nv: std.json.ObjectMap = .empty;
                try nv.put(a, "quant_algo", .{ .string = "NVFP4" });
                try nv.put(a, "group_size", .{ .integer = 16 });
                try nv.put(a, "weight_scale_encoding", .{ .string = "csf" });
                try entries.put(a, routed, .{ .object = nv });
                const prefix = if (wt.linearLayer(layer)) "linear_attn" else "self_attn";
                const parts: []const []const u8 = if (wt.linearLayer(layer)) &.{ "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj" } else &.{ "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj", "o_proj" };
                for (parts) |part| try addMxfp8(a, &entries, layer, prefix, part);
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |part| try addMxfp8(a, &entries, layer, "mlp.shared_expert", part);
            }
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expect(config.modeloptMismatch(text, quant) == null);
            const cases = [_]struct { name: []const u8, field: []const u8, value: std.json.Value, refused: []const u8 }{
                .{ .name = std.fmt.comptimePrint("model.language_model.layers.{d}.mlp.experts", .{wt.layers_n - 1}), .field = "group_size", .value = .{ .integer = 32 }, .refused = "quantization_config.routed_experts" },
                .{ .name = "model.language_model.layers.0.mlp.experts", .field = "weight_scale_encoding", .value = .{ .string = "other" }, .refused = "quantization_config.weight_scale_encoding" },
                .{ .name = "model.language_model.layers.17.mlp.shared_expert.down_proj", .field = "quant_algo", .value = .{ .string = "NVFP4" }, .refused = "quantization_config.shared_expert" },
                .{ .name = "model.language_model.layers.0.linear_attn.in_proj_b", .field = "group_size", .value = .{ .integer = 16 }, .refused = "quantization_config.attention_projection" },
                .{ .name = std.fmt.comptimePrint("model.language_model.layers.{d}.self_attn.indexer.index_qk_proj", .{wt.layers_n - 1}), .field = "quant_algo", .value = .{ .string = "FP8" }, .refused = "quantization_config.attention_projection" },
            };
            for (cases) |c| {
                const entry = entries.getPtr(c.name).?;
                const original = entry.object.get(c.field).?;
                try entry.object.put(a, c.field, c.value);
                try std.testing.expectEqualStrings(c.refused, config.modeloptMismatch(text, quant) orelse "accepted");
                try entry.object.put(a, c.field, original);
            }
            try quant.put(a, "kv_cache_quant_algo", .{ .string = "FP8" });
            try std.testing.expectEqualStrings("quantization_config.kv_cache_quant_algo", config.modeloptMismatch(text, quant).?);
            try quant.put(a, "kv_cache_quant_algo", .null);
            try std.testing.expect(config.modeloptMismatch(text, quant) == null);
            // a projection loaded alone may be BF16 (unlisted); a stitched group may not mix MXFP8 and BF16 parts
            _ = entries.swapRemove(std.fmt.comptimePrint("model.language_model.layers.{d}.self_attn.o_proj", .{wt.layers_n - 1}));
            _ = entries.swapRemove("model.language_model.layers.3.mlp.shared_expert.up_proj");
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expect(config.modeloptMismatch(text, quant) == null);
            _ = entries.swapRemove(std.fmt.comptimePrint("model.language_model.layers.{d}.self_attn.k_proj", .{wt.layers_n - 1}));
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.attention_projection", config.modeloptMismatch(text, quant).?);
            try addMxfp8(a, &entries, wt.layers_n - 1, "self_attn", "k_proj");
            _ = entries.swapRemove("model.language_model.layers.0.linear_attn.in_proj_a");
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.attention_projection", config.modeloptMismatch(text, quant).?);
        }

        test "NVIDIA's NVFP4 layout passes, NVFP4/16 shared projection passes, and unsupported formats are refused" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var text: std.json.ObjectMap = .empty;
            var rope_params: std.json.ObjectMap = .empty;
            var mtp: std.json.ObjectMap = .empty;
            var kinds: std.json.Array = .init(a);
            var ple: std.json.Array = .init(a);
            try served(a, &text, &rope_params, &mtp, &kinds, &ple);
            var quant: std.json.ObjectMap = .empty;
            try quant.put(a, "quant_method", .{ .string = "modelopt" });
            try quant.put(a, "quant_algo", .{ .string = "MIXED_PRECISION" });
            var entries: std.json.ObjectMap = .empty;
            for (0..wt.layers_n) |layer| {
                try entries.put(a, try std.fmt.allocPrint(a, "model.language_model.layers.{d}.mlp.experts", .{layer}), try quantEntry(a, "NVFP4", 16));
            }
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expect(config.modeloptMismatch(text, quant) == null);
            // NVFP4 group-16 on a shared projection is supported by the native loader
            try addNvfp4(a, &entries, 5, "mlp.shared_expert", "gate_proj");
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expect(config.modeloptMismatch(text, quant) == null);
            // unsupported format or wrong group_size on a shared projection is still refused
            try addLayerPart(a, &entries, 5, "mlp.shared_expert", "gate_proj", "FP8", 128);
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.shared_expert", config.modeloptMismatch(text, quant).?);
            try addLayerPart(a, &entries, 5, "mlp.shared_expert", "gate_proj", "NVFP4", 32);
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.shared_expert", config.modeloptMismatch(text, quant).?);
        }

        test "Q2-full and all-NVFP4 declarations pass native config.read admission, while mixed groups and bad HC or head fail by name" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var text: std.json.ObjectMap = .empty;
            var rope_params: std.json.ObjectMap = .empty;
            var mtp: std.json.ObjectMap = .empty;
            var kinds: std.json.Array = .init(a);
            var ple: std.json.Array = .init(a);
            try served(a, &text, &rope_params, &mtp, &kinds, &ple);
            var quant: std.json.ObjectMap = .empty;
            try quant.put(a, "quant_method", .{ .string = "modelopt" });
            try quant.put(a, "quant_algo", .{ .string = "MIXED_PRECISION" });
            var entries: std.json.ObjectMap = .empty;
            try addQ2FullLayers(a, &entries, "MXFP8", 32, "MXFP8", 32);
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expect(config.modeloptMismatch(text, quant) == null);

            // End-to-end config.read on a serialized config.json in tmpDir.
            var root: std.json.ObjectMap = .empty;
            try root.put(a, "text_config", .{ .object = text });
            try root.put(a, "quantization_config", .{ .object = quant });
            try root.put(a, "tie_word_embeddings", .{ .bool = false });
            const json_bytes = try std.json.Stringify.valueAlloc(a, std.json.Value{ .object = root }, .{});
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = json_bytes });
            const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
            const checked = try config.read(a, std.testing.io, dir);
            try std.testing.expectEqual(config.Mode.modelopt, checked.mode);
            try std.testing.expectEqual(widths.default, checked.widths);

            // All-NVFP4 (including HC, hyper_connection_mixer, language_model.lm_head, and PLE) passes.
            var all_nv: std.json.ObjectMap = .empty;
            try addQ2FullLayers(a, &all_nv, "NVFP4", 16, "NVFP4", 16);
            try all_nv.put(a, "model.language_model.hyper_connection_mixer.input_mix_weight_down", try quantEntry(a, "NVFP4", 16));
            try all_nv.put(a, "model.language_model.hyper_connection_mixer.input_mix_weight_up", try quantEntry(a, "MXFP8", 32));
            try all_nv.put(a, "language_model.lm_head", try quantEntry(a, "NVFP4", 16));
            try addNvfp4(a, &all_nv, wt.ple_layer, "ple", "key_proj");
            try addMxfp8(a, &all_nv, wt.ple_layer, "ple", "value_proj");
            try quant.put(a, "quantized_layers", .{ .object = all_nv });
            try std.testing.expect(config.modeloptMismatch(text, quant) == null);

            // Stitched NVFP4+MXFP8 or NVFP4+BF16 groups must be refused.
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try addMxfp8(a, &entries, 0, "linear_attn", "in_proj_z");
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.attention_projection", config.modeloptMismatch(text, quant).?);
            try addNvfp4(a, &entries, 0, "linear_attn", "in_proj_z");
            _ = entries.swapRemove("model.language_model.layers.3.self_attn.v_proj");
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.attention_projection", config.modeloptMismatch(text, quant).?);
            try addNvfp4(a, &entries, 3, "self_attn", "v_proj");

            // Hyper-connection refusals: mixed down+inject, BF16 down with quantized up, bad mixer format.
            _ = entries.swapRemove("model.language_model.layers.0.attn_hyper_connection.block_inject_weight");
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.hyper_connection", config.modeloptMismatch(text, quant).?);
            _ = entries.swapRemove("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down");
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.hyper_connection", config.modeloptMismatch(text, quant).?);
            try addMxfp8(a, &entries, 0, "attn_hyper_connection", "input_mix_weight_down");
            try addMxfp8(a, &entries, 0, "attn_hyper_connection", "block_inject_weight");
            try entries.put(a, "model.language_model.hyper_connection_mixer.input_mix_weight_up", try quantEntry(a, "MXFP8", 32));
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.hyper_connection", config.modeloptMismatch(text, quant).?);
            _ = entries.swapRemove("model.language_model.hyper_connection_mixer.input_mix_weight_up");

            // lm_head and PLE refusals.
            try entries.put(a, "lm_head", try quantEntry(a, "FP8", 128));
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.lm_head", config.modeloptMismatch(text, quant).?);
            try entries.put(a, "lm_head", try quantEntry(a, "MXFP8", 32));
            try entries.put(a, "language_model.lm_head", try quantEntry(a, "NVFP4", 16));
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.lm_head", config.modeloptMismatch(text, quant).?);
            _ = entries.swapRemove("language_model.lm_head");
            try addLayerPart(a, &entries, wt.ple_layer, "ple", "key_proj", "FP8", 128);
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.ple_projection", config.modeloptMismatch(text, quant).?);
            _ = entries.swapRemove("model.language_model.layers.1.ple.key_proj");
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expect(config.modeloptMismatch(text, quant) == null);

            // Each specialization still refuses another model width.
            try text.put(a, "hidden_size", .{ .integer = if (flashnext_geom.isQwen4Moe(S)) flashnext_geom.flashnext.dims else flashnext_geom.qwen4_moe.dims });
            try std.testing.expectEqualStrings("hidden_size", config.modeloptMismatch(text, quant).?);
        }
    };
}
