const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The GPTQ `quantization_config` at the config check: selection, refusals, census probes, order, MTP layer.
        const std = @import("std");
        const core = @import("core");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const widths = @import("cuda_widths.zig").NS(S);
        const cfg = @import("cuda_config.zig").NS(S);
        const fx = @import("cuda_config_gptq_fixture.zig").NS(S);
        const Fixture = fx.Fixture;
        const Q = fx.Q;
        const expectAdmits = fx.expectAdmits;
        const expectRefuses = fx.expectRefuses;
        const gptq = fx.gptq;
        const r_embed = fx.r_embed;
        const r_fc = fx.r_fc;
        const r_gate = fx.r_gate;
        const r_hyper = fx.r_hyper;
        const r_layer48 = fx.r_layer48;
        const r_linear = fx.r_linear;
        const r_ple = fx.r_ple;
        const r_self = fx.r_self;
        const r_shared = fx.r_shared;
        const r_visual = fx.r_visual;
        const rules = fx.rules;
        const testing = fx.testing;

        // ---- 1: the live config -------------------------------------------------------------------------------------

        test "Qwen3.8 Flash Next INT4-AutoRound: the published GPTQ quantization_config is admitted, both spellings of a skip rule" {
            var f: Fixture = undefined;
            try f.init(true);
            defer f.deinit();
            try f.quant(.{});
            var v: cfg.Verdict = .{ .mode = .tfq3 };
            try cfg.judge(testing.allocator, f.root, false, &v);
            try testing.expectEqual(@as(?[]const u8, null), v.name());
            // the ModelOpt-equivalent selection, with the text config's top-5 and 1,280 widths
            try testing.expectEqual(cfg.Mode.modelopt, v.mode);
            try testing.expectEqual(widths.Widths{ .top_k = 5, .shared = 1280 }, cfg.widthsOf(f.text).widths);
            // the synthetic fixture's spelling, `{"bits": 4}` in the skip rules, is admitted beside it
            try expectAdmits(.{ .skip_value = "{\"bits\": 4}" });
            // neither field the checkpoint lacks is required
            try expectAdmits(.{ .format = null });
            try expectAdmits(.{ .format = "\"gptq\"" });
        }

        test "the read of a folder holding only config.json admits the published config and names a refused field" {
            const io = testing.io;
            const gpa = testing.allocator;
            var f: Fixture = undefined;
            try f.init(true);
            defer f.deinit();
            try f.quant(.{});
            var tmp = testing.tmpDir(.{});
            defer tmp.cleanup();
            const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
            defer gpa.free(dir);
            var out: std.Io.Writer.Allocating = .init(gpa);
            defer out.deinit();
            try std.json.Stringify.value(std.json.Value{ .object = f.root }, .{}, &out.writer);
            try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = out.written() });
            // no shard, no index: admission depends on config.json alone
            const checked = try cfg.read(gpa, io, dir);
            try testing.expectEqual(cfg.Mode.modelopt, checked.mode);
            try testing.expectEqual(widths.Widths{ .top_k = 5, .shared = 1280 }, checked.widths);
            try f.quant(.{ .bits = "8" });
            out.clearRetainingCapacity();
            try std.json.Stringify.value(std.json.Value{ .object = f.root }, .{}, &out.writer);
            try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = out.written() });
            try testing.expectError(error.UnsupportedCheckpoint, cfg.read(gpa, io, dir));
        }

        // ---- 2: selection ----

        /// A ModelOpt NVFP4 block as the base admits it: routed experts NVFP4 group 16, others unlisted (BF16).
        fn modeloptText(a: std.mem.Allocator, extra: []const u8) ![]u8 {
            var out: std.Io.Writer.Allocating = .init(a);
            const w = &out.writer;
            try w.writeAll("{\"quant_method\": \"modelopt\", \"quant_algo\": \"MIXED_PRECISION\"");
            try w.writeAll(extra);
            try w.writeAll(", \"quantized_layers\": {");
            for (0..wt.layers_n) |l| {
                if (l != 0) try w.writeAll(", ");
                try w.print("\"model.language_model.layers.{d}.mlp.experts\": {{\"quant_algo\": \"NVFP4\", \"group_size\": 16}}", .{l});
            }
            try w.writeAll("}}");
            return out.toOwnedSlice();
        }

        test "selection: TFQ3 first, affine beside anything, ModelOpt unchanged, GPTQ by the word, everything else by name" {
            // TFQ3 and affine select themselves, and affine wins over a GPTQ quantization_config beside it
            {
                var f: Fixture = undefined;
                try f.init(false);
                defer f.deinit();
                var v: cfg.Verdict = .{ .mode = .modelopt };
                try cfg.judge(testing.allocator, f.root, true, &v);
                try testing.expectEqual(cfg.Mode.tfq3, v.mode);
                try testing.expectEqual(@as(?[]const u8, null), v.name());
                try f.set("quantization", "{\"bits\": 4, \"group_size\": 32}");
                try testing.expectEqual(@as(?[]const u8, null), try f.judgedAs(.affine));
                try f.quant(.{});
                try testing.expectEqual(@as(?[]const u8, null), try f.judgedAs(.affine));
                // the same pair at the target's widths is the affine path's refusal, not a GPTQ one
                var g: Fixture = undefined;
                try g.init(true);
                defer g.deinit();
                try g.set("quantization", "{\"bits\": 4, \"group_size\": 32}");
                try g.quant(.{});
                try testing.expectEqualStrings("num_experts_per_tok", (try g.judgedAs(.affine)) orelse "admitted");
            }
            // ModelOpt: the accept and each refusal are the base's, found by the base's own function
            {
                var f: Fixture = undefined;
                try f.init(true);
                defer f.deinit();
                const a = f.arena.allocator();
                try f.set("quantization_config", try modeloptText(a, ""));
                try testing.expectEqual(@as(?[]const u8, null), try f.judged());
                const refusals = [_]struct { extra: []const u8, name: []const u8 }{
                    .{ .extra = ", \"kv_cache_quant_algo\": \"FP8\"", .name = "quantization_config.kv_cache_quant_algo" },
                };
                for (refusals) |r| {
                    try f.set("quantization_config", try modeloptText(a, r.extra));
                    try testing.expectEqualStrings(r.name, (try f.judged()) orelse "admitted");
                }
                try f.set("quantization_config", "{\"quant_method\": \"modelopt\", \"quant_algo\": \"FP8\"}");
                try testing.expectEqualStrings("quantization_config.quant_algo", (try f.judged()) orelse "admitted");
                try f.set("quantization_config", "{\"quant_method\": \"modelopt\", \"quant_algo\": \"MIXED_PRECISION\"}");
                try testing.expectEqualStrings("quantization_config.quantized_layers", (try f.judged()) orelse "admitted");
                // judged exactly as the base's function judges the root block
                const q = f.root.get("quantization_config").?.object;
                try testing.expectEqualStrings(cfg.modeloptMismatch(f.text, q).?, (try f.judged()).?);
            }
            // the word decides: GPTQ in any case is this piece's; any other word, number, null or none is refused
            try expectAdmits(.{ .method = "\"GPTQ\"" });
            try expectAdmits(.{ .method = "\"GpTq\"" });
            for ([_][]const u8{ "\"auto_round\"", "\"auto-round\"", "\"autoround\"", "\"awq\"", "\"compressed-tensors\"", "\"fp8\"", "\"bitsandbytes\"", "4", "null" }) |m| {
                try expectRefuses(.{ .method = m }, "quantization_config.quant_method");
            }
            {
                var f: Fixture = undefined;
                try f.init(true);
                defer f.deinit();
                try f.set("quantization_config", "{\"bits\": 4, \"group_size\": 128}");
                try testing.expectEqualStrings("quantization_config.quant_method", (try f.judged()) orelse "admitted");
                try f.set("quantization_config", "[1]");
                try testing.expectEqualStrings("quantization_config.quant_method", (try f.judged()) orelse "admitted");
                _ = f.root.swapRemove("quantization_config");
                try testing.expectEqualStrings("quantization", (try f.judged()) orelse "admitted");
            }
            try placements();
        }

        /// Where the block sits: the root's decides; `text_config`'s only when the root has none, and only GPTQ there.
        fn placements() !void {
            var f: Fixture = undefined;
            try f.init(true);
            defer f.deinit();
            const a = f.arena.allocator();
            const live = try (Q{}).text(a);
            const modelopt = try modeloptText(a, "");
            // root gptq alone is admitted; text_config gptq alone is admitted
            try f.set("quantization_config", live);
            try testing.expectEqual(@as(?[]const u8, null), try f.judged());
            _ = f.root.swapRemove("quantization_config");
            try f.setText("quantization_config", live);
            try testing.expectEqual(@as(?[]const u8, null), try f.judged());
            // text_config modelopt alone is `quantization`, so ModelOpt is exactly what it was
            try f.setText("quantization_config", modelopt);
            try testing.expectEqualStrings("quantization", (try f.judged()) orelse "admitted");
            // text_config with any other word is refused by the word
            try f.setText("quantization_config", "{\"quant_method\": \"awq\"}");
            try testing.expectEqualStrings("quantization_config.quant_method", (try f.judged()) orelse "admitted");
            // the two blocks disagree: root modelopt with text gptq, and the reverse; root auto_round with text gptq
            try f.set("quantization_config", modelopt);
            try f.setText("quantization_config", live);
            try testing.expectEqualStrings("quantization_config.quant_method", (try f.judged()) orelse "admitted");
            try f.set("quantization_config", live);
            try f.setText("quantization_config", modelopt);
            try testing.expectEqualStrings("quantization_config.quant_method", (try f.judged()) orelse "admitted");
            try f.set("quantization_config", "{\"quant_method\": \"auto_round\"}");
            try f.setText("quantization_config", live);
            try testing.expectEqualStrings("quantization_config.quant_method", (try f.judged()) orelse "admitted");
            // both gptq: equal is admitted as the root, unequal is refused as the block
            try f.set("quantization_config", live);
            try f.setText("quantization_config", live);
            try testing.expectEqual(@as(?[]const u8, null), try f.judged());
            try f.setText("quantization_config", try (Q{ .group_size = "64" }).text(a));
            try testing.expectEqualStrings("quantization_config", (try f.judged()) orelse "admitted");
            // a ModelOpt root is judged on the root alone, whatever text_config holds beside it
            try f.set("quantization_config", modelopt);
            try f.setText("quantization_config", modelopt);
            try testing.expectEqual(@as(?[]const u8, null), try f.judged());
        }

        // ---- 3: the dialect, one field at a time --------------------------------------------------------------------

        test "dialect refusals from the published text, one field at a time: the field's own name" {
            const Case = struct { q: Q, name: []const u8 };
            const bits = "quantization_config.bits";
            const group = "quantization_config.group_size";
            const sym = "quantization_config.sym";
            const act = "quantization_config.desc_act";
            const format = "quantization_config.checkpoint_format";
            const head = "quantization_config.lm_head";
            const dynamic = "quantization_config.dynamic";
            const cases = [_]Case{
                .{ .q = .{ .bits = "3" }, .name = bits },
                .{ .q = .{ .bits = "8" }, .name = bits },
                .{ .q = .{ .bits = null }, .name = bits },
                .{ .q = .{ .bits = "4.0" }, .name = bits },
                .{ .q = .{ .group_size = "32" }, .name = group },
                .{ .q = .{ .group_size = "64" }, .name = group },
                .{ .q = .{ .group_size = "-1" }, .name = group },
                .{ .q = .{ .group_size = null }, .name = group },
                .{ .q = .{ .sym = "false" }, .name = sym },
                .{ .q = .{ .sym = null }, .name = sym },
                .{ .q = .{ .sym = "\"true\"" }, .name = sym },
                .{ .q = .{ .desc_act = "true" }, .name = act },
                .{ .q = .{ .desc_act = "\"false\"" }, .name = act },
                .{ .q = .{ .desc_act = "null" }, .name = act },
                .{ .q = .{ .desc_act = "0" }, .name = act },
                .{ .q = .{ .format = "\"gptq_v2\"" }, .name = format },
                .{ .q = .{ .format = "\"marlin\"" }, .name = format },
                .{ .q = .{ .format = "\"GPTQ\"" }, .name = format },
                .{ .q = .{ .format = "1" }, .name = format },
                .{ .q = .{ .format = "null" }, .name = format },
                .{ .q = .{ .lm_head = "false" }, .name = head },
                .{ .q = .{ .lm_head = null }, .name = head },
                .{ .q = .{ .lm_head = "false", .no_head_rule = true }, .name = head },
                .{ .q = .{ .lm_head = null, .no_head_rule = true }, .name = head },
                .{ .q = .{ .lm_head = "\"true\"" }, .name = head },
                .{ .q = .{ .dynamic = null, .first = null, .last = "\"-:.*lm_head$\": {}" }, .name = head },
                .{ .q = .{ .dynamic = "[]" }, .name = dynamic },
                .{ .q = .{ .dynamic = "\"x\"" }, .name = dynamic },
            };
            for (cases) |c| try expectRefuses(c.q, c.name);
            // `dynamic` absent is its own refusal: the text has no such field to write, so cut it from the object
            {
                var f: Fixture = undefined;
                try f.init(true);
                defer f.deinit();
                try f.set("quantization_config", "{\"quant_method\": \"gptq\", \"bits\": 4, \"group_size\": 128, \"sym\": true, \"lm_head\": true}");
                try testing.expectEqualStrings(dynamic, (try f.judged()) orelse "admitted");
            }
            // the head's flag is checked beside a head the rules store, and on its own where no rule names the head
            try expectAdmits(.{ .no_head_rule = true });
            try expectRefuses(.{ .lm_head = "false", .first = "\"+:.*lm_head.*\": {}" }, head);
        }

        test "rule refusals name the rule key: no prefix, a pattern outside the matcher, a value that is not 4 and 128" {
            const bad_patterns = [_][]const u8{ "(a)", "[a]", "^a", "a|b", "\\\\d", "a?", "a{2}", "", "\\\\b", "*a" };
            for (bad_patterns) |p| {
                var key_buf: [64]u8 = undefined;
                const rule = try std.fmt.bufPrint(&key_buf, "\"-:{s}\": {{}}", .{p});
                var f: Fixture = undefined;
                try f.init(true);
                defer f.deinit();
                try f.quant(.{ .last = rule });
                const got = (try f.judged()) orelse "admitted";
                try testing.expect(std.mem.startsWith(u8, got, "quantization_config.dynamic -:"));
                // the one rule appended last is the first failure
                const parsed = f.root.get("quantization_config").?.object.get("dynamic").?.object;
                const last_key = parsed.keys()[parsed.count() - 1];
                try testing.expectEqualStrings(got["quantization_config.dynamic ".len..], last_key);
            }
            try expectRefuses(.{ .last = "\"no prefix\": {}" }, "quantization_config.dynamic no prefix");
            try expectRefuses(.{ .last = "\"+.*x\": {}" }, "quantization_config.dynamic +.*x");
            const values = [_][]const u8{ "5", "true", "\"x\"", "[]", "{\"bits\": 8}", "{\"bits\": 3}", "{\"bits\": \"8\"}", "{\"bits\": 8.0}", "{\"bits\": 4.0}", "{\"bits\": true}", "{\"bits\": null}", "{\"group_size\": 64}", "{\"group_size\": \"128\"}", "{\"group_size\": 128.0}", "{\"group_size\": null}", "{\"bits\": 4, \"group_size\": 32}" };
            for (values) |v| {
                var buf: [96]u8 = undefined;
                const rule = try std.fmt.bufPrint(&buf, "\"-:.*extra\": {s}", .{v});
                try expectRefuses(.{ .last = rule }, "quantization_config.dynamic -:.*extra");
            }
            // the admitted values: `{}`, null, 4 and 128 as integers
            for ([_][]const u8{ "{}", "null", "{\"bits\": 4}", "{\"group_size\": 128}", "{\"bits\": 4, \"group_size\": 128}" }) |v| {
                var buf: [96]u8 = undefined;
                const rule = try std.fmt.bufPrint(&buf, "\"-:.*extra\": {s}", .{v});
                try expectAdmits(.{ .last = rule });
            }
        }

        // ---- 4: the census ----

        test "census: dropping a skip that covers a probed family is refused; an unprobed one is not; experts are never skipped" {
            for ([_]usize{ r_linear, r_self, r_hyper, r_shared, r_embed, r_gate }) |i| {
                try expectRefuses(.{ .drop = i }, "quantization_config.dynamic");
            }
            for ([_]usize{ r_visual, r_ple, r_fc, r_layer48 }) |i| try expectAdmits(.{ .drop = i });
            for ([_][]const u8{ "\"-:.*experts.*\": {}", "\"-:.*mlp.*\": {}", "\"-:.*layers\\\\.3\\\\..*\": {}", "\"-:.*layers\\\\.47\\\\..*\": {}", "\"-:.*experts\\\\.511\\\\..*\": {}", "\"-:.*experts\\\\.0\\\\..*\": {}", "\"-:.*down_proj$\": {}" }) |r| {
                try expectRefuses(.{ .last = r }, "quantization_config.routed_experts");
                // the same skip written before the others is still a skip: the experts' rule goes by position
                try expectRefuses(.{ .first = r }, "quantization_config.routed_experts");
            }
            // a `+:` over a skipped family: the last match wins, so after the skip it stores the family int4 (refused)
            for ([_][]const u8{ "linear_attn", "self_attn", "shared_expert", "hyper_connection", "embed", "mlp\\\\.gate" }) |fam| {
                var buf: [96]u8 = undefined;
                const rule = try std.fmt.bufPrint(&buf, "\"+:.*{s}.*\": {{}}", .{fam});
                try expectRefuses(.{ .last = rule }, "quantization_config.dynamic");
                try expectAdmits(.{ .first = rule });
            }
            // other patterns that keep the same modules unquantized are admitted
            try expectAdmits(.{ .drop = r_linear, .last = "\"-:.*linear_attn\\\\.in_proj_.*\": {}, \"-:.*linear_attn\\\\.out_proj$\": {}" });
            // a skip over a probed module and a probed expert: the experts' refusal is the first
            try expectRefuses(.{ .last = "\"-:.*proj.*\": {}" }, "quantization_config.routed_experts");
            // a probe of every layer: skipping one layer's mixer is refused even when every other layer is right
            try expectRefuses(.{ .drop = r_self, .last = "\"-:.*layers\\\\.3\\\\.self_attn.*\": {}" }, "quantization_config.dynamic");
        }

        test "census probes: the checkpoint's names, every layer, both ends of the experts, no MTP and no visual tower" {
            var names: struct {
                count: usize = 0,
                routed: usize = 0,
                keep: usize = 0,
                bad: usize = 0,
                first_expert: bool = false,
                last_expert: bool = false,
                pub fn visit(self: *@This(), name: []const u8, int4: bool) ?[]const u8 {
                    self.count += 1;
                    if (int4) self.routed += 1 else self.keep += 1;
                    if (std.mem.startsWith(u8, name, "mtp.") or std.mem.indexOf(u8, name, "visual") != null) self.bad += 1;
                    if (std.mem.indexOf(u8, name, ".experts.0.") != null) self.first_expert = true;
                    if (std.mem.indexOf(u8, name, ".experts.511.") != null) self.last_expert = true;
                    return null;
                }
            } = .{};
            var buf: [256]u8 = undefined;
            try testing.expectEqual(@as(?[]const u8, null), cfg.probes(&buf, &names));
            // 48 layers x 2 experts x 3 projections
            try testing.expectEqual(@as(usize, 288), names.routed);
            // 36 linear layers x 5 and 12 full layers x 5 mixers, 7 more every layer, and 2 outside the layers
            try testing.expectEqual(@as(usize, 48 * 5 + 48 * 7 + 2), names.keep);
            try testing.expectEqual(@as(usize, 0), names.bad);
            try testing.expect(names.first_expert and names.last_expert);
        }

        // ---- 5: order and determinism ----

        test "two failures report the first in the family's order, and the answer repeats" {
            var f: Fixture = undefined;
            try f.init(true);
            defer f.deinit();
            try f.setText("hidden_size", "4096");
            try f.quant(.{ .bits = "8" });
            for (0..3) |_| try testing.expectEqualStrings("quantization_config.bits", (try f.judged()) orelse "admitted");
            try f.quant(.{});
            for (0..3) |_| try testing.expectEqualStrings("hidden_size", (try f.judged()) orelse "admitted");
            // a census refusal comes before the shape's
            try f.quant(.{ .drop = r_gate });
            try testing.expectEqualStrings("quantization_config.dynamic", (try f.judged()) orelse "admitted");
            try f.setText("hidden_size", "2560");
            try f.set("tie_word_embeddings", "true");
            try f.quant(.{});
            for (0..3) |_| try testing.expectEqualStrings("tie_word_embeddings", (try f.judged()) orelse "admitted");
            try f.set("tie_word_embeddings", "false");
            try testing.expectEqual(@as(?[]const u8, null), try f.judged());
        }

        test "the dialect refusal carries the reader's own sentence beside the field name" {
            var f: Fixture = undefined;
            try f.init(true);
            defer f.deinit();
            try f.quant(.{ .group_size = "64" });
            var v: cfg.Verdict = .{ .mode = .modelopt };
            try cfg.judge(testing.allocator, f.root, false, &v);
            try testing.expectEqualStrings("quantization_config.group_size", v.name().?);
            try testing.expect(std.mem.indexOf(u8, v.why.text(), "64") != null);
            try f.quant(.{ .drop = r_gate });
            var w: cfg.Verdict = .{ .mode = .modelopt };
            try cfg.judge(testing.allocator, f.root, false, &w);
            try testing.expectEqual(@as(usize, 0), w.why.len);
        }

        // ---- 6: the MTP layer is not the rules' business ----

        test "the MTP layer: admitted with BF16 mtp experts beside it, and no probe names an mtp tensor" {
            var f: Fixture = undefined;
            try f.init(true);
            defer f.deinit();
            try f.quant(.{});
            try testing.expectEqual(@as(?[]const u8, null), try f.judged());
            // by the rules' default the MTP experts read as int4, which they are not stored as: admission must not ask
            var why: core.modelopt.Why = .{};
            var c = (try gptq.config(testing.allocator, f.root, &why)).?;
            defer c.deinit();
            try testing.expect(c.quantized("mtp.layers.0.mlp.experts.0.gate_proj"));
            try testing.expect(!wt.hostOnly("model.language_model.layers.0.mlp.experts.0.gate_proj"));
            try testing.expect(wt.hostOnly("mtp.layers.0.mlp.experts.0.gate_proj.weight"));
            // a config that skips them, or stores them, is admitted all the same: nothing probed depends on `mtp.`
            try expectAdmits(.{ .last = "\"-:mtp\\\\..*\": {}" });
            try expectAdmits(.{ .last = "\"+:mtp\\\\..*\": {}" });
        }
    };
}
