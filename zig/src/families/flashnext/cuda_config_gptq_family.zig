const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The GPTQ family of the Flash Next CUDA config check: block pick, dialect rules, the census and the verdict.
        const std = @import("std");
        const core = @import("core");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const config = @import("cuda_config.zig").NS(S);
        const gptq = core.quant.gptq;
        const Why = core.modelopt.Why;
        const Want = config.Want;
        const object = @import("cuda_config_helpers.zig").object;
        const holds = @import("cuda_config_helpers.zig").holds;
        const given = @import("cuda_config_helpers.zig").given;
        const textOf = config.textOf;
        const Mode = config.Mode;
        const tfq3Mismatch = config.tfq3Mismatch;
        const exl3Mismatch = config.exl3Mismatch;
        const fp8Mismatch = config.fp8Mismatch;
        const mismatch = config.mismatch;
        const modeloptMismatch = config.modeloptMismatch;
        const geometry = config.geometry;

        /// What `judge` decided: the family the config selects and the first differing field, if any.
        pub const Verdict = struct {
            mode: Mode,
            /// the dialect reader's own sentence, kept for a dialect refusal
            why: Why = .{},
            buf: [400]u8 = undefined,
            len: usize = 0,

            /// The first differing field or rule key, null when the config is admitted.
            pub fn name(self: *const Verdict) ?[]const u8 {
                return if (self.len == 0) null else self.buf[0..self.len];
            }

            fn refuse(self: *Verdict, comptime fmt: []const u8, args: anytype) void {
                var w: std.Io.Writer = .fixed(&self.buf);
                w.print(fmt, args) catch {};
                self.len = w.end;
            }
        };

        /// The family `root` selects and its first differing field; TFQ3 detection reads the folder (caller passes it).
        pub fn judge(gpa: std.mem.Allocator, root: std.json.ObjectMap, is_tfq3: bool, v: *Verdict) !void {
            const text = textOf(root);
            const quant = if (root.get("quantization")) |q| (if (q == .object) q.object else null) else null;
            const qc = object(root, "quantization_config");
            const qcfg = qc orelse object(text, "quantization_config");
            const is_exl3 = if (qcfg) |q| holds(q.get("quant_method") orelse .null, .{ .word = "exl3" }) else false;
            var field: ?[]const u8 = null;
            if (is_tfq3) {
                v.mode = .tfq3;
                field = tfq3Mismatch(text, quant);
            } else if (is_exl3) {
                v.mode = .exl3;
                field = exl3Mismatch(text, qcfg.?);
            } else if (quant != null) {
                v.mode = .affine;
                field = mismatch(text, quant);
            } else if (config.fp8Admitted() and config.isFp8(qc)) {
                v.mode = .fp8;
                field = if (qc) |q| fp8Mismatch(text, q) else "quantization";
            } else {
                // GPTQ and ModelOpt both serve their per-tensor stored forms through the one mode value
                v.mode = .modelopt;
                switch (pick(root)) {
                    .refused => |f| field = f,
                    .modelopt => |q| field = modeloptMismatch(text, q),
                    .gptq => |q| field = try gptqField(gpa, q, text, v),
                }
            }
            if (field == null) if (given(root, "tie_word_embeddings")) |t| if (!holds(t, .{ .flag = false })) {
                field = "tie_word_embeddings";
            };
            if (field) |f| if (v.len == 0) v.refuse("{s}", .{f});
        }

        const Pick = union(enum) { gptq: std.json.ObjectMap, modelopt: std.json.ObjectMap, refused: []const u8 };

        fn isGptq(q: std.json.ObjectMap) bool {
            const method = core.modelopt.text(q.get("quant_method")) orelse return false;
            return std.ascii.eqlIgnoreCase(method, "gptq");
        }

        /// Which block's family a config selects: the root's `quantization_config`, else a GPTQ one in `text_config`.
        fn pick(root: std.json.ObjectMap) Pick {
            const tc = object(root, "text_config");
            const tv: ?std.json.Value = if (tc) |t| t.get("quantization_config") else null;
            const tq: ?std.json.ObjectMap = if (tv) |x| (if (x == .object) x.object else null) else null;
            if (root.get("quantization_config")) |rv| {
                if (rv != .object) return .{ .refused = "quantization_config.quant_method" };
                const rq = rv.object;
                if (tq) |t| if (isGptq(rq) or isGptq(t)) {
                    if (!(isGptq(rq) and isGptq(t))) return .{ .refused = "quantization_config.quant_method" };
                    if (!jsonEql(rv, tv.?)) return .{ .refused = "quantization_config" };
                };
                return if (isGptq(rq)) .{ .gptq = rq } else .{ .modelopt = rq };
            }
            if (tv != null and tq == null) return .{ .refused = "quantization_config.quant_method" };
            const t = tq orelse return .{ .refused = "quantization" };
            if (isGptq(t)) return .{ .gptq = t };
            if (holds(t.get("quant_method") orelse return .{ .refused = "quantization_config.quant_method" }, .{ .word = "modelopt" })) return .{ .refused = "quantization" };
            return .{ .refused = "quantization_config.quant_method" };
        }

        fn jsonEql(a: std.json.Value, b: std.json.Value) bool {
            if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
            return switch (a) {
                .null => true,
                .bool => |x| x == b.bool,
                .integer => |x| x == b.integer,
                .float => |x| x == b.float,
                .number_string => |x| std.mem.eql(u8, x, b.number_string),
                .string => |x| std.mem.eql(u8, x, b.string),
                .array => |x| blk: {
                    if (x.items.len != b.array.items.len) break :blk false;
                    for (x.items, b.array.items) |l, r| if (!jsonEql(l, r)) break :blk false;
                    break :blk true;
                },
                .object => |x| blk: {
                    if (x.count() != b.object.count()) break :blk false;
                    var it = x.iterator();
                    while (it.next()) |kv| {
                        const other = b.object.get(kv.key_ptr.*) orelse break :blk false;
                        if (!jsonEql(kv.value_ptr.*, other)) break :blk false;
                    }
                    break :blk true;
                },
            };
        }

        /// The GPTQ family's check, in refusal order: the dialect and rules, the census, then the text config.
        fn gptqField(gpa: std.mem.Allocator, block: std.json.ObjectMap, text: std.json.ObjectMap, v: *Verdict) !?[]const u8 {
            // the reader judges exactly the block the family selected: it is handed no other
            var only: std.json.ObjectMap = .empty;
            defer only.deinit(gpa);
            try only.put(gpa, "quantization_config", .{ .object = block });
            var cfg = (gptq.config(gpa, only, &v.why) catch |e| switch (e) {
                error.UnsupportedQuantization => return dialectName(block, v),
                else => |other| return other,
            }) orelse unreachable;
            defer cfg.deinit();
            if (try ruleValues(block, v)) |f| return f;
            if (!holds(block.get("lm_head") orelse .null, .{ .flag = true })) {
                v.why.set("quantization_config.lm_head: {s}, the flag must be true beside rules that store the head int4", .{if (block.get("lm_head") == null) "absent" else "not true"});
                return "quantization_config.lm_head";
            }
            if (census(&cfg)) |f| return f;
            return geometry(text);
        }

        /// The field or rule key the reader's sentence names, as `quantization_config.<field>` or `... dynamic <key>`.
        fn dialectName(block: std.json.ObjectMap, v: *Verdict) []const u8 {
            const sentence = v.why.text();
            const rule = "quantization_config.dynamic ";
            if (std.mem.startsWith(u8, sentence, rule)) if (object(block, "dynamic")) |dyn| {
                var best: ?[]const u8 = null;
                var it = dyn.iterator();
                while (it.next()) |kv| {
                    const key = kv.key_ptr.*;
                    if (sentence.len > rule.len + key.len and std.mem.startsWith(u8, sentence[rule.len..], key) and sentence[rule.len + key.len] == ':') {
                        if (best == null or key.len > best.?.len) best = key;
                    }
                }
                if (best) |key| {
                    v.refuse("{s}{s}", .{ rule, key });
                    return v.buf[0..v.len];
                }
            };
            const cut = std.mem.indexOfScalar(u8, sentence, ':') orelse sentence.len;
            v.refuse("{s}", .{sentence[0..cut]});
            return v.buf[0..v.len];
        }

        /// A rule's `bits` and `group_size`, when present, must be the integers 4 and 128; names the first rule key.
        fn ruleValues(block: std.json.ObjectMap, v: *Verdict) !?[]const u8 {
            const dyn = object(block, "dynamic") orelse return null;
            var it = dyn.iterator();
            while (it.next()) |kv| {
                const o = if (kv.value_ptr.* == .object) kv.value_ptr.object else continue;
                for ([_]Want{ .{ .name = "bits", .value = gptq.bits }, .{ .name = "group_size", .value = gptq.group } }) |w| {
                    const found = o.get(w.name) orelse continue;
                    if (found == .integer and found.integer == w.value) continue;
                    v.refuse("quantization_config.dynamic {s}", .{kv.key_ptr.*});
                    v.why.set("quantization_config.dynamic {s}: {s} is not the integer {d}", .{ kv.key_ptr.*, w.name, w.value });
                    return v.buf[0..v.len];
                }
            }
            return null;
        }

        /// The census: the rules store every probed routed expert int4 and every probed other module unquantized.
        fn census(cfg: *const gptq.Config) ?[]const u8 {
            var buf: [256]u8 = undefined;
            var placed: struct {
                cfg: *const gptq.Config,
                pub fn visit(self: *@This(), name: []const u8, int4: bool) ?[]const u8 {
                    if (self.cfg.quantized(name) == int4) return null;
                    return if (int4) "quantization_config.routed_experts" else "quantization_config.dynamic";
                }
            } = .{ .cfg = cfg };
            return probes(&buf, &placed);
        }

        /// Every module the census probes, and whether the rules must store it int4; `visit` returns a refusal.
        pub fn probes(buf: []u8, visitor: anytype) ?[]const u8 {
            const lm = "model.language_model.";
            for (0..wt.layers_n) |layer| {
                for ([_]usize{ 0, wt.experts_n - 1 }) |expert| for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |part| {
                    const name = std.fmt.bufPrint(buf, lm ++ "layers.{d}.mlp.experts.{d}.{s}", .{ layer, expert, part }) catch unreachable;
                    if (visitor.visit(name, true)) |f| return f;
                };
            }
            for (0..wt.layers_n) |layer| {
                const mixers: []const []const u8 = if (wt.linearLayer(layer))
                    &.{ "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a", "linear_attn.out_proj" }
                else
                    &.{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.indexer.index_qk_proj" };
                const rest: []const []const u8 = &.{ "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj", "mlp.shared_expert_gate", "mlp.gate", "attn_hyper_connection.input_mix_weight_up", "mlp_hyper_connection.input_mix_weight_up" };
                for ([_][]const []const u8{ mixers, rest }) |group| for (group) |part| {
                    const name = std.fmt.bufPrint(buf, lm ++ "layers.{d}.{s}", .{ layer, part }) catch unreachable;
                    if (visitor.visit(name, false)) |f| return f;
                };
            }
            for ([_][]const u8{ lm ++ "embed_tokens", lm ++ "hyper_connection_mixer.input_mix_weight_up" }) |name| {
                if (visitor.visit(name, false)) |f| return f;
            }
            return null;
        }
    };
}
