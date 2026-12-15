const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The GPTQ config tests' shared fixture: the published rules, the quantization_config builder, the config.
        const std = @import("std");
        const core = @import("core");
        const cfg = @import("cuda_config.zig").NS(S);

        pub const gptq = core.quant.gptq;
        pub const testing = std.testing;
        pub const Obj = std.json.ObjectMap;

        // ---- the published quantization_config, rule by rule --------------------------------------------------------

        pub const Rule = struct { key: []const u8, value: []const u8 };

        /// Each rule exactly as the checkpoint's config.json writes it (JSON source text); skips carry `{}`.
        pub const rules = [_]Rule{
            .{ .key = "+:.*lm_head$", .value = "{\"bits\": 4}" },
            .{ .key = "-:.*linear_attn.*", .value = "{}" },
            .{ .key = "-:.*self_attn.*", .value = "{}" },
            .{ .key = "-:.*hyper_connection.*", .value = "{}" },
            .{ .key = "-:.*visual.*", .value = "{}" },
            .{ .key = "-:.*shared_expert.*", .value = "{}" },
            .{ .key = "-:.*\\\\.ple\\\\..*", .value = "{}" },
            .{ .key = "-:.*embed.*", .value = "{}" },
            .{ .key = "-:.*fc_hidden.*", .value = "{}" },
            .{ .key = "-:.*layers\\\\.48\\\\..*", .value = "{}" },
            .{ .key = "-:.*\\\\.gate$", .value = "{}" },
        };
        pub const r_head = 0;
        pub const r_linear = 1;
        pub const r_self = 2;
        pub const r_hyper = 3;
        pub const r_visual = 4;
        pub const r_shared = 5;
        pub const r_ple = 6;
        pub const r_embed = 7;
        pub const r_fc = 8;
        pub const r_layer48 = 9;
        pub const r_gate = 10;

        /// The block with one thing changed at a time; the default is the published text.
        pub const Q = struct {
            method: []const u8 = "\"gptq\"",
            bits: ?[]const u8 = "4",
            group_size: ?[]const u8 = "128",
            sym: ?[]const u8 = "true",
            desc_act: ?[]const u8 = "false",
            format: ?[]const u8 = null,
            lm_head: ?[]const u8 = "true",
            /// the whole `dynamic` value, replacing the rules
            dynamic: ?[]const u8 = null,
            drop: ?usize = null,
            /// raw `"key": value` rules put first and last
            first: ?[]const u8 = null,
            last: ?[]const u8 = null,
            /// the skip rules' value: the published `{}` or the synthetic `{"bits": 4}`
            skip_value: ?[]const u8 = null,
            /// the head's `+:` rule left out
            no_head_rule: bool = false,

            pub fn text(q: Q, a: std.mem.Allocator) ![]u8 {
                var out: std.Io.Writer.Allocating = .init(a);
                const w = &out.writer;
                try w.print("{{\"quant_method\": {s}", .{q.method});
                if (q.bits) |v| try w.print(", \"bits\": {s}", .{v});
                if (q.group_size) |v| try w.print(", \"group_size\": {s}", .{v});
                if (q.desc_act) |v| try w.print(", \"desc_act\": {s}", .{v});
                if (q.sym) |v| try w.print(", \"sym\": {s}", .{v});
                if (q.format) |v| try w.print(", \"checkpoint_format\": {s}", .{v});
                if (q.lm_head) |v| try w.print(", \"lm_head\": {s}", .{v});
                if (q.dynamic) |d| {
                    try w.print(", \"dynamic\": {s}}}", .{d});
                    return out.toOwnedSlice();
                }
                try w.writeAll(", \"dynamic\": {");
                var first = true;
                if (q.first) |r| {
                    try w.writeAll(r);
                    first = false;
                }
                for (rules, 0..) |r, i| {
                    if (q.drop == i or (q.no_head_rule and i == r_head)) continue;
                    if (!first) try w.writeAll(", ");
                    first = false;
                    const value = if (q.skip_value != null and i != r_head) q.skip_value.? else r.value;
                    try w.print("\"{s}\": {s}", .{ r.key, value });
                }
                if (q.last) |r| {
                    if (!first) try w.writeAll(", ");
                    try w.writeAll(r);
                }
                try w.writeAll("}}");
                return out.toOwnedSlice();
            }
        };

        /// A config.json's top-level object at the target's shapes (48 layers, 512 experts, top-5, 1,280-wide shared).
        pub const Fixture = struct {
            arena: std.heap.ArenaAllocator,
            root: Obj = .empty,
            text: Obj = .empty,
            rope: Obj = .empty,
            mtp: Obj = .empty,
            kinds: std.json.Array = undefined,
            ple: std.json.Array = undefined,

            pub fn init(f: *Fixture, top5: bool) !void {
                f.arena = .init(testing.allocator);
                f.root = .empty;
                f.text = .empty;
                f.rope = .empty;
                f.mtp = .empty;
                const a = f.arena.allocator();
                f.kinds = .init(a);
                f.ple = .init(a);
                try cfg.served(a, &f.text, &f.rope, &f.mtp, &f.kinds, &f.ple);
                if (top5) {
                    try f.text.put(a, "num_experts_per_tok", .{ .integer = 5 });
                    try f.text.put(a, "shared_expert_intermediate_size", .{ .integer = 1280 });
                }
                try f.root.put(a, "text_config", .{ .object = f.text });
            }

            pub fn deinit(f: *Fixture) void {
                f.arena.deinit();
            }

            pub fn set(f: *Fixture, name: []const u8, json: []const u8) !void {
                const a = f.arena.allocator();
                try f.root.put(a, name, try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}));
            }

            pub fn setText(f: *Fixture, name: []const u8, json: []const u8) !void {
                const a = f.arena.allocator();
                var t = f.root.get("text_config").?.object;
                try t.put(a, name, try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}));
                try f.root.put(a, "text_config", .{ .object = t });
            }

            pub fn quant(f: *Fixture, q: Q) !void {
                try f.set("quantization_config", try q.text(f.arena.allocator()));
            }

            /// The name the config check refuses with, or null when it admits (as the family `want`).
            pub fn judgedAs(f: *Fixture, want: cfg.Mode) !?[]const u8 {
                var v: cfg.Verdict = .{ .mode = .tfq3 };
                try cfg.judge(testing.allocator, f.root, false, &v);
                if (v.name()) |n| return try f.arena.allocator().dupe(u8, n);
                try testing.expectEqual(want, v.mode);
                return null;
            }

            pub fn judged(f: *Fixture) !?[]const u8 {
                return f.judgedAs(.modelopt);
            }
        };

        pub fn expectAdmits(q: Q) !void {
            var f: Fixture = undefined;
            try f.init(true);
            defer f.deinit();
            try f.quant(q);
            try testing.expectEqual(@as(?[]const u8, null), try f.judged());
        }

        pub fn expectRefuses(q: Q, want: []const u8) !void {
            var f: Fixture = undefined;
            try f.init(true);
            defer f.deinit();
            try f.quant(q);
            try testing.expectEqualStrings(want, (try f.judged()) orelse "admitted");
        }
    };
}
