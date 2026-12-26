const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Block-FP8 mixer load on the host: refusals, the BF16 tail, the shared expert, the head split and the census.
        const std = @import("std");
        const cuda = @import("cuda");
        const core = @import("core");
        const source = @import("cuda_blockfp8_load.zig");
        const heads_cut = @import("heads_cut.zig").NS(S);
        const loader = @import("cuda_projection_load.zig").NS(S);
        const batch_state = @import("cuda_batch_state.zig").NS(S);
        const Cut = @import("cuda_modelopt_experts.zig").NS(S).Cut;
        const Why = core.modelopt.Why;
        const testing = std.testing;
        const fx = @import("cuda_blockfp8_load_fixture.zig");
        const expectOracle = fx.expectOracle;
        const Fake = fx.Fake;
        const Part = fx.Part;
        const attention = fx.attention;
        const dims = fx.dims;
        const inverse = fx.inverse;
        const join = fx.join;
        const linear = fx.linear;
        const putBf16 = fx.putBf16;
        const putBlock = fx.putBlock;
        const putGroup = fx.putGroup;

        /// The refusal for `names` of `prefix` at (n, k): its error; the reason names `tensor` and says `reason`.
        fn expectRefusal(f: *Fake, want: anyerror, prefix: []const u8, names: []const []const u8, n: usize, k: usize, tensor: []const u8, reason: []const u8) !void {
            var why: Why = .{};
            // testing.allocator reports a leak, so a refused load also proves it kept nothing
            const got = source.read(testing.allocator, f, prefix, names, n, k, &why);
            if (got) |*value| {
                var v = value.*;
                v.deinit(testing.allocator);
                return error.TestExpectedError;
            } else |e| try testing.expectEqual(want, e);
            if (std.mem.indexOf(u8, why.text(), tensor) == null or std.mem.indexOf(u8, why.text(), reason) == null) {
                std.debug.print("refusal text: {s}\nwanted tensor {s} and reason {s}\n", .{ why.text(), tensor, reason });
                return error.TestExpectedEqual;
            }
        }

        fn plain(f: *Fake, prefix: []const u8, n: usize, k: usize) !void {
            try putBlock(f, prefix, "", n, k, 1);
        }

        fn replace(f: *Fake, name: []const u8, dtype: core.safetensors.DType, shape: [2]usize, bytes: []u8) !void {
            for (f.entries.items) |*e| if (std.mem.eql(u8, e.name, name)) {
                f.a.free(e.bytes);
                e.dtype = dtype;
                e.shape = shape;
                e.bytes = bytes;
                return;
            };
            return error.MissingTensor;
        }

        test "refusal matrix: each stored form section 3 and 8 refuse, naming the tensor and the reason, loading nothing" {
            const a = testing.allocator;
            const one = [_][]const u8{""};
            const two = [_][]const u8{ ".a", ".b" };

            { // both scale kinds beside an e4m3 weight
                var f: Fake = .{ .a = a };
                defer f.deinit();
                try plain(&f, "m", 128, 128);
                try f.put("m.weight_scale", .u8, .{ 128, 4 }, try a.alloc(u8, 512));
                try expectRefusal(&f, error.UnsupportedQuantization, "m", &one, 128, 128, "m.weight", "ambiguous");
            }
            { // a scale without FP8 codes
                var f: Fake = .{ .a = a };
                defer f.deinit();
                try putBf16(&f, "m", "", 128, 128, 3);
                try f.put("m.weight_scale_inv", .f32, .{ 1, 1 }, try a.alloc(u8, 4));
                try expectRefusal(&f, error.UnsupportedQuantization, "m", &one, 128, 128, "m.weight", "scale without FP8 codes");
            }
            { // the scale is not fp32
                var f: Fake = .{ .a = a };
                defer f.deinit();
                try plain(&f, "m", 128, 128);
                try replace(&f, "m.weight_scale_inv", .bf16, .{ 1, 1 }, try a.alloc(u8, 2));
                try expectRefusal(&f, error.UnexpectedTensor, "m", &one, 128, 128, "m.weight_scale_inv", "only f32");
            }
            { // a transposed grid, then a partial one
                var f: Fake = .{ .a = a };
                defer f.deinit();
                try plain(&f, "m", 256, 128);
                try replace(&f, "m.weight_scale_inv", .f32, .{ 1, 2 }, try a.alloc(u8, 8));
                try expectRefusal(&f, error.UnexpectedTensor, "m", &one, 256, 128, "m.weight_scale_inv", "shape 1 x 2");
                try replace(&f, "m.weight_scale_inv", .f32, .{ 1, 1 }, try a.alloc(u8, 4));
                try expectRefusal(&f, error.UnexpectedTensor, "m", &one, 256, 128, "m.weight_scale_inv", "2 x 1 expected");
            }
            { // a part whose inputs differ from the group's
                var f: Fake = .{ .a = a };
                defer f.deinit();
                try putBlock(&f, "m", ".a", 128, 128, 1);
                try putBlock(&f, "m", ".b", 128, 256, 2);
                try expectRefusal(&f, error.UnexpectedTensor, "m", &two, 256, 128, "m.b.weight", "256 inputs, the group has 128");
            }
            { // block-FP8 beside an MXFP8 part
                var f: Fake = .{ .a = a };
                defer f.deinit();
                try putBlock(&f, "m", ".a", 128, 128, 1);
                try f.put("m.b.weight", .f8_e4m3, .{ 128, 128 }, try a.alloc(u8, 128 * 128));
                try f.put("m.b.weight_scale", .u8, .{ 128, 4 }, try a.alloc(u8, 512));
                try expectRefusal(&f, error.UnsupportedQuantization, "m", &two, 256, 128, "m.b.weight", "mixed format");
            }
            { // a block-FP8 part after a BF16 part
                var f: Fake = .{ .a = a };
                defer f.deinit();
                try putBf16(&f, "m", ".a", 128, 128, 1);
                try putBlock(&f, "m", ".b", 128, 128, 2);
                try expectRefusal(&f, error.UnexpectedTensor, "m", &two, 256, 128, "m.b.weight", "must lead");
            }
            { // rows or inputs that are not whole blocks
                var f: Fake = .{ .a = a };
                defer f.deinit();
                try plain(&f, "m", 128, 128);
                try replace(&f, "m.weight", .f8_e4m3, .{ 64, 128 }, try a.alloc(u8, 64 * 128));
                try expectRefusal(&f, error.UnexpectedTensor, "m", &one, 64, 128, "m.weight", "64 x 128");
                try replace(&f, "m.weight", .f8_e4m3, .{ 128, 192 }, try a.alloc(u8, 128 * 192));
                try expectRefusal(&f, error.UnexpectedTensor, "m", &one, 128, 192, "m.weight", "128 x 192");
            }
            { // zero rows, zero inputs
                var f: Fake = .{ .a = a };
                defer f.deinit();
                try plain(&f, "m", 128, 128);
                try replace(&f, "m.weight", .f8_e4m3, .{ 0, 128 }, try a.alloc(u8, 0));
                try expectRefusal(&f, error.UnexpectedTensor, "m", &one, 0, 128, "m", "zero rows");
                try expectRefusal(&f, error.UnexpectedTensor, "m", &one, 128, 128, "m.weight", "0 x 128");
                try replace(&f, "m.weight", .f8_e4m3, .{ 128, 0 }, try a.alloc(u8, 0));
                try expectRefusal(&f, error.UnexpectedTensor, "m", &one, 128, 128, "m.weight", "128 x 0");
            }
            { // the caller's row count is not the parts' sum
                var f: Fake = .{ .a = a };
                defer f.deinit();
                try putBlock(&f, "m", ".a", 128, 128, 1);
                try putBf16(&f, "m", ".b", 32, 128, 2);
                try expectRefusal(&f, error.UnexpectedTensor, "m", &two, 192, 128, "m", "160 rows");
            }
            { // a projection with an e4m3 weight and no scale of either kind is not block-FP8; the MXFP8 reader names its missing scale
                var f: Fake = .{ .a = a };
                defer f.deinit();
                try f.put("m.weight", .f8_e4m3, .{ 128, 128 }, try a.alloc(u8, 128 * 128));
                try testing.expect(!source.isBlock(&f, "m"));
                try testing.expect(!source.anyBlock(&f, "m", &one));
                try testing.expectError(error.MissingTensor, loader.readMicro(a, &f, "m"));
            }
        }

        test "detection reads the index alone: the scale tensor's name decides, never the weight bytes" {
            var f: Fake = .{ .a = testing.allocator };
            defer f.deinit();
            try plain(&f, "m", 128, 128);
            try f.put("n.weight", .f8_e4m3, .{ 128, 128 }, try testing.allocator.alloc(u8, 128 * 128));
            f.opened = 0;
            try testing.expect(source.isBlock(&f, "m"));
            try testing.expect(!source.isBlock(&f, "n"));
            try testing.expect(source.anyBlock(&f, "", &.{ "n", "m" }));
            try testing.expectEqual(@as(usize, 0), f.opened);
        }

        test "tail: BF16 rows stay stored bytes in the trailing run, zero-coded with scale 1.0 in the packed matrix" {
            const a = testing.allocator;
            for ([_]struct { prefix: []const u8, parts: []const Part, tail: usize, from: usize }{
                .{ .prefix = "attn", .parts = &attention, .tail = 640, .from = 13312 },
                .{ .prefix = "gdn", .parts = &linear, .tail = 96, .from = 16384 },
            }) |c| {
                var f: Fake = .{ .a = a, .churn = true };
                defer f.deinit();
                const n = try putGroup(&f, c.prefix, dims, c.parts);
                var names: [6][]const u8 = undefined;
                for (c.parts, 0..) |p, i| names[i] = p.name;
                var value = try source.read(a, &f, c.prefix, names[0..c.parts.len], n, dims, null);
                defer value.deinit(a);
                try testing.expectEqual(c.tail, value.tail_rows);
                try testing.expectEqual(c.from, value.tailFrom());
                try testing.expectEqual(c.tail * dims * 2, value.tail.len);
                var at: usize = 0;
                var buf: [256]u8 = undefined;
                for (c.parts) |p| if (p.bf16) {
                    const w = f.stored(join(&buf, c.prefix, p.name, "weight"));
                    try testing.expectEqualSlices(u8, w.bytes, value.tail[at..][0..w.bytes.len]); // the stored bytes, unchanged
                    at += w.bytes.len;
                };
                try testing.expectEqual(value.tail.len, at);
                const inv = try inverse(a, n, dims);
                defer a.free(inv);
                const groups = dims / 64;
                for (c.from..n) |r| for (0..dims) |col| {
                    try testing.expectEqual(@as(u8, 0), value.codes[inv[r * dims + col]]);
                    try testing.expectEqual(@as(f32, 1.0), value.scales[(r / 64 * groups + col / 64) * 64 + r % 64]);
                };
                // the scratch plane holds capacity x tail rows of bf16, and nothing for a model without a tail
                const cap = 64;
                const base = batch_state.Scratch.bytes(cap, .{});
                try testing.expectEqual(base + cap * c.tail * 2, batch_state.Scratch.bytes(cap, .{ .tail = c.tail }));
            }
        }

        test "a projection with no BF16 tail keeps none, and the tail record sees through to the borrowed weight" {
            const a = testing.allocator;
            var f: Fake = .{ .a = a };
            defer f.deinit();
            try plain(&f, "m", 256, 256);
            var value = try source.read(a, &f, "m", &.{""}, 256, 256, null);
            defer value.deinit(a);
            try testing.expectEqual(@as(usize, 0), value.tail_rows);
            try testing.expectEqual(@as(usize, 0), value.tail.len);
            try testing.expectEqual(@as(usize, 256), value.tailFrom());
        }

        test "shared expert: the 1,280-row and the 640-row forms load through the same branch" {
            const a = testing.allocator;
            for ([_]usize{ 1280, 640 }) |width| {
                var f: Fake = .{ .a = a, .churn = true };
                defer f.deinit();
                try putBlock(&f, "gate", "", width, dims, 1);
                try putBlock(&f, "up", "", width, dims, 2);
                try putBlock(&f, "down", "", dims, width, 3);
                for ([_]struct { p: []const u8, n: usize, k: usize }{ .{ .p = "gate", .n = width, .k = dims }, .{ .p = "up", .n = width, .k = dims }, .{ .p = "down", .n = dims, .k = width } }) |c| {
                    try testing.expect(source.isBlock(&f, c.p));
                    var value = try source.read(a, &f, c.p, &.{""}, c.n, c.k, null);
                    defer value.deinit(a);
                    try testing.expectEqual(c.n, value.n);
                    try testing.expectEqual(@as(usize, 0), value.tail_rows);
                    try expectOracle(&f, c.p, &.{.{ .name = "", .rows = c.n }}, c.k);
                }
            }
        }

        test "tensor parallel: world = 2 is refused by name through the cut loaders, world = 1 loads" {
            const a = testing.allocator;
            var f: Fake = .{ .a = a };
            defer f.deinit();
            const n = try putGroup(&f, "attn", dims, &attention);
            try plain(&f, "o", dims, 6144);
            const driver: *const cuda.Driver = undefined; // a refusal returns before the driver is touched
            const cut = try Cut.init(dims, 2, 0);
            var why: Why = .{};
            try testing.expectError(error.UnsupportedQuantization, source.refuseCut(&f, "o", &.{""}, &why));
            try testing.expect(std.mem.indexOf(u8, why.text(), "o.weight_scale_inv") != null);
            try testing.expect(std.mem.indexOf(u8, why.text(), "world > 1") != null);
            const before = source.cut_refusals.load(.monotonic);
            try testing.expectError(error.UnsupportedQuantization, loader.loadCut(a, driver, &f, "o", dims, 6144, cut, .rows));
            try testing.expectEqual(before + 1, source.cut_refusals.load(.monotonic)); // the block-FP8 refusal, not the generic dtype one
            const ranges = [_]loader.Ranges{ loader.Ranges.of(&.{.{ .from = 0, .to = 6144 }}), loader.Ranges.of(&.{.{ .from = 0, .to = 256 }}), loader.Ranges.of(&.{.{ .from = 0, .to = 256 }}), loader.Ranges.of(&.{.{ .from = 0, .to = 320 }}) };
            try testing.expectError(error.UnsupportedQuantization, loader.loadStitchedCut(a, driver, &f, "attn", &heads_cut.attention_parts, &ranges, n / 2, dims, 1));
            try testing.expectEqual(before + 2, source.cut_refusals.load(.monotonic));
            why = .{};
            try testing.expectError(error.UnsupportedQuantization, source.refuseCut(&f, "attn", &heads_cut.attention_parts, &why));
            try testing.expect(std.mem.indexOf(u8, why.text(), "attn.q_proj.weight_scale_inv") != null);
            // the whole projection (world = 1) loads
            var whole = try source.read(a, &f, "attn", &heads_cut.attention_parts, n, dims, null);
            whole.deinit(a);
            try source.refuseCut(&f, "plain", &.{""}, null); // a projection that is not block-FP8 is not this loader's to refuse
        }

        test "the boot line names the block-FP8 path with its projection and tail counts" {
            var buf: [160]u8 = undefined;
            const text = source.formatLine(&buf, 240, 48).?;
            try testing.expectEqualStrings("block-FP8 mixers: 240 projections (48 with a BF16 tail) on the fp8g lane", text);
            try testing.expect(source.formatLine(&buf, 0, 0) == null);
        }

        // ---- the INT4 AutoRound checkpoint's census ----

        /// The shape facts of the checkpoint's config.json that fix every mixer's row count (spec section 2.2).
        const config_text =
            \\{"hidden_size": 2560, "num_hidden_layers": 48, "full_attention_interval": 4,
            \\ "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256,
            \\ "index_n_heads": 4, "index_head_dim": 128,
            \\ "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            \\ "shared_expert_intermediate_size": 1280}
        ;

        const Names = struct {
            a: std.mem.Allocator,
            list: std.ArrayList([]u8) = .empty,

            fn add(self: *Names, comptime fmt: []const u8, args: anytype) !void {
                try self.list.append(self.a, try std.fmt.allocPrint(self.a, fmt, args));
            }

            pub fn has(self: *const Names, name: []const u8) bool {
                for (self.list.items) |n| if (std.mem.eql(u8, n, name)) return true;
                return false;
            }

            fn deinit(self: *Names) void {
                for (self.list.items) |n| self.a.free(n);
                self.list.deinit(self.a);
            }
        };

        test "Qwen3.8 Flash Next 125B-A5B INT4 AutoRound: the census is 300 block-FP8 pairs, 240 resident projections and 84 BF16 tails" {
            const a = testing.allocator;
            var parsed = try std.json.parseFromSlice(std.json.Value, a, config_text, .{});
            defer parsed.deinit();
            const c = parsed.value.object;
            const layers: usize = @intCast(c.get("num_hidden_layers").?.integer);
            const every: usize = @intCast(c.get("full_attention_interval").?.integer);
            const heads: usize = @intCast(c.get("num_attention_heads").?.integer);
            const kv: usize = @intCast(c.get("num_key_value_heads").?.integer);
            const hd: usize = @intCast(c.get("head_dim").?.integer);
            const ih: usize = @intCast(c.get("index_n_heads").?.integer);
            const idim: usize = @intCast(c.get("index_head_dim").?.integer);
            const nk: usize = @intCast(c.get("linear_num_key_heads").?.integer);
            const nv: usize = @intCast(c.get("linear_num_value_heads").?.integer);
            const dk: usize = @intCast(c.get("linear_key_head_dim").?.integer);
            const dv: usize = @intCast(c.get("linear_value_head_dim").?.integer);
            const shared: usize = @intCast(c.get("shared_expert_intermediate_size").?.integer);
            // every row count of section 2.2 follows from the config
            try testing.expectEqual(@as(usize, 12288), heads * 2 * hd); // q_proj
            try testing.expectEqual(@as(usize, 512), kv * hd); // k_proj, v_proj
            try testing.expectEqual(@as(usize, 640), (ih + 1) * idim); // index_qk_proj, the BF16 tail
            try testing.expectEqual(@as(usize, 6144), heads * hd); // o_proj inputs
            try testing.expectEqual(@as(usize, 10240), 2 * nk * dk + nv * dv); // in_proj_qkv
            try testing.expectEqual(@as(usize, 6144), nv * dv); // in_proj_z, out_proj inputs
            try testing.expectEqual(@as(usize, 13952), 12288 + 512 + 512 + 640);
            try testing.expectEqual(@as(usize, 16480), 10240 + 6144 + 48 + 48);
            try testing.expectEqual(@as(usize, 1280), shared);

            var idx: Names = .{ .a = a };
            defer idx.deinit();
            for (0..layers) |l| {
                if ((l + 1) % every == 0) {
                    for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "o_proj" }) |m| try idx.add("l{d}.self_attn.{s}.weight_scale_inv", .{ l, m });
                    try idx.add("l{d}.self_attn.indexer.index_qk_proj.weight", .{l});
                } else {
                    for ([_][]const u8{ "in_proj_qkv", "in_proj_z", "out_proj" }) |m| try idx.add("l{d}.linear_attn.{s}.weight_scale_inv", .{ l, m });
                    for ([_][]const u8{ "in_proj_b", "in_proj_a" }) |m| try idx.add("l{d}.linear_attn.{s}.weight", .{ l, m });
                }
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |m| try idx.add("l{d}.mlp.shared_expert.{s}.weight_scale_inv", .{ l, m });
                // BF16 beside them, never block-FP8: the router gate, the shared expert's gate, the HC mixers
                for ([_][]const u8{ "mlp.gate", "mlp.shared_expert_gate", "attn_hyper_connection.down", "mlp_hyper_connection.up" }) |m| try idx.add("l{d}.{s}.weight", .{ l, m });
            }
            for (0..layers) |l| for ([_][]const u8{ "mlp.gate", "mlp.shared_expert_gate", "attn_hyper_connection.down", "mlp_hyper_connection.up" }) |m| {
                var buf: [128]u8 = undefined;
                try testing.expect(!source.isBlock(&idx, std.fmt.bufPrint(&buf, "l{d}.{s}", .{ l, m }) catch unreachable));
            };

            var pairs: usize = 0;
            var resident: usize = 0;
            var tails: usize = 0;
            var outside: usize = 0;
            var buf: [128]u8 = undefined;
            for (0..layers) |l| {
                const full = (l + 1) % every == 0;
                const mix = if (full) "self_attn" else "linear_attn";
                const stitched = if (full) &heads_cut.attention_parts else &heads_cut.delta_parts;
                const prefix = std.fmt.bufPrint(&buf, "l{d}.{s}", .{ l, mix }) catch unreachable;
                var group_pairs: usize = 0;
                var group_tail: usize = 0;
                for (stitched) |part| {
                    var nb: [160]u8 = undefined;
                    const module = std.fmt.bufPrint(&nb, "{s}{s}", .{ prefix, part }) catch unreachable;
                    if (source.isBlock(&idx, module)) group_pairs += 1 else group_tail += 1;
                }
                pairs += group_pairs;
                tails += group_tail;
                resident += 1; // the stitched projection
                var ob: [160]u8 = undefined;
                if (source.isBlock(&idx, std.fmt.bufPrint(&ob, "{s}.{s}", .{ prefix, if (full) "o_proj" else "out_proj" }) catch unreachable)) {
                    pairs += 1;
                    resident += 1;
                }
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |m| {
                    var sb: [160]u8 = undefined;
                    if (source.isBlock(&idx, std.fmt.bufPrint(&sb, "l{d}.mlp.shared_expert.{s}", .{ l, m }) catch unreachable)) {
                        pairs += 1;
                        resident += 1;
                    }
                }
            }
            for (idx.list.items) |name| if (std.mem.endsWith(u8, name, ".weight_scale_inv")) {
                const fam = std.mem.indexOf(u8, name, ".self_attn.") != null or std.mem.indexOf(u8, name, ".linear_attn.") != null or std.mem.indexOf(u8, name, ".mlp.shared_expert.") != null;
                if (!fam) outside += 1;
            };
            try testing.expectEqual(@as(usize, 300), pairs);
            try testing.expectEqual(@as(usize, 240), resident);
            try testing.expectEqual(@as(usize, 84), tails);
            try testing.expectEqual(@as(usize, 0), outside);
            // The census leaves the GPTQ admission to the composed test, which needs the int4 piece's admission.
        }
    };
}
