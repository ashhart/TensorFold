//! Ornith-1.5-9B EXLR8 K2/K3/K4: real-header placement per width, variant selection and synthetic record checks.
const std = @import("std");
const plan = @import("src/families/qwen_shared/exlr8_plan.zig");
const shapes = @import("src/families/qwen_shared/exlr8_shapes.zig");
const reader = @import("src/families/qwen_shared/exlr8_reader.zig");
const ex = @import("src/core/exlr8.zig");
const fixture = @import("src/core/exlr8_layer_fixture.zig");
const R = reader.Reader(ex);
const inputs = @import("qwen_exlr8_ornith_inputs");
const a = std.testing.allocator;
const widths = [_][]const u8{ "k2", "k3", "k4" };
const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    headers: std.json.Value,
    manifests: [3]std.json.Value,
    fn open() !Fixture {
        if (inputs.headers.len == 0 or inputs.manifests.len == 0) return error.SkipZigTest;
        var arena = std.heap.ArenaAllocator.init(a);
        errdefer arena.deinit();
        const alloc = arena.allocator();
        const h = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, inputs.headers, alloc, .limited(8 << 20));
        const headers = try std.json.parseFromSliceLeaky(std.json.Value, alloc, h, .{});
        var parsed: [3]std.json.Value = undefined;
        for (widths, &parsed) |name, *m| {
            const path = try std.fmt.allocPrint(alloc, "{s}{s}.json", .{ inputs.manifests, name });
            const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, alloc, .limited(1 << 20));
            m.* = try std.json.parseFromSliceLeaky(std.json.Value, alloc, text, .{});
        }
        return .{ .arena = arena, .headers = headers, .manifests = parsed };
    }
    fn inspect(f: *Fixture, i: usize, why: *plan.Problem) !plan.Plan {
        return plan.inspect(f.arena.allocator(), f.headers, f.manifests[i], widths[i], why);
    }
};
/// Every canonical name the Metal (qwen27/exlr8_weights.zig) and CUDA (qwen3_5/cuda_exlr8_weights.zig) loaders request.
fn served(alloc: std.mem.Allocator) ![][]const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    const common = [_][]const u8{ "input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight" };
    const attention = [_][]const u8{ "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight" };
    const linear = [_][]const u8{ "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight", "linear_attn.out_proj.weight", "linear_attn.conv1d.weight", "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight" };
    for (0..32) |id| {
        const slots: []const []const u8 = if ((id + 1) % 4 == 0) &attention else &linear;
        for ([_][]const []const u8{ &common, slots }) |group| for (group) |n| try names.append(alloc, try std.fmt.allocPrint(alloc, "model.layers.{d}.{s}", .{ id, n }));
    }
    try names.appendSlice(alloc, &.{ "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.fc.weight", "mtp.norm.weight" });
    for (common ++ attention) |n| try names.append(alloc, try std.fmt.allocPrint(alloc, "mtp.layers.0.{s}", .{n}));
    return names.toOwnedSlice(alloc);
}
test "Ornith EXLR8 real headers: each width binds every text tensor in the BF16 Qwen3.5 slots" {
    var f = try Fixture.open();
    defer f.arena.deinit();
    const alloc = f.arena.allocator();
    const names = try served(alloc);
    for (0..3) |i| {
        var why: plan.Problem = .{};
        const p = f.inspect(i, &why) catch |e| {
            std.debug.print("{s}: {s}\n", .{ widths[i], why.text() });
            return e;
        };
        try std.testing.expectEqual(@as(usize, 200), p.matrices);
        try std.testing.expectEqual(@as(usize, 400), p.unselected);
        try std.testing.expectEqual(@as(usize, 1575), p.physical);
        try std.testing.expectEqual(@as(usize, 775), p.entries.len);
        try std.testing.expectEqual(@as(usize, 4096), p.dims.hidden);
        var requested: usize = 0;
        for (names) |name| {
            const e = p.find(name) orelse {
                std.debug.print("{s}: no entry for {s}\n", .{ widths[i], name });
                return error.TestUnexpectedResult;
            };
            requested += 1;
            const is_matrix = std.mem.startsWith(u8, name, "model.layers.") and shapes.projection(shapes.ornith9b, name[std.mem.indexOfScalarPos(u8, name, 13, '.').? + 1 .. name.len - 7], e.layer.?) != null;
            try std.testing.expectEqual(is_matrix, e.matrix());
            if (is_matrix) {
                try std.testing.expectEqual(@as(u8, @intCast(i + 2)), e.width);
                try std.testing.expect(std.mem.endsWith(u8, e.stored, widths[i]));
            }
        }
        var bound: usize = 0;
        for (p.entries) |e| bound += @intFromBool(e.role != .vision);
        try std.testing.expectEqual(bound, requested);
        try std.testing.expectEqualSlices(usize, &.{ 8192, 4096 }, p.find("model.layers.0.linear_attn.in_proj_qkv.weight").?.shape);
        try std.testing.expectEqualSlices(usize, &.{ 4096, 12288 }, p.find("model.layers.3.mlp.down_proj.weight").?.shape);
        try std.testing.expectEqualSlices(usize, &.{ 8192, 1, 4 }, p.find("model.layers.0.linear_attn.conv1d.weight").?.shape);
        try std.testing.expectEqualSlices(usize, &.{ 4096, 8192 }, p.find("mtp.fc.weight").?.shape);
        try std.testing.expectEqualSlices(usize, &.{ 4096, 4608 }, p.find("model.visual.merger.linear_fc2.weight").?.shape);
    }
}
test "Ornith EXLR8 real headers: every stored tensor is bound, an unselected width, or alignment padding" {
    var f = try Fixture.open();
    defer f.arena.deinit();
    for (0..3) |i| {
        var why: plan.Problem = .{};
        const p = try f.inspect(i, &why);
        var it = f.headers.object.iterator();
        while (it.next()) |file| for (file.value_ptr.object.keys()) |name| {
            if (std.mem.eql(u8, name, "__metadata__") or std.mem.startsWith(u8, name, "__pad.")) continue;
            var hit = false;
            for (p.entries) |e| if (std.mem.eql(u8, e.file, file.key_ptr.*) and std.mem.startsWith(u8, name, e.stored) and (name.len == e.stored.len or name[e.stored.len] == '.')) {
                hit = true;
            };
            const other = for (widths, 0..) |w, j| {
                if (j != i and std.mem.indexOf(u8, name, try std.fmt.allocPrint(f.arena.allocator(), ".{s}.", .{w})) != null) break true;
            } else false;
            if (hit == other) {
                std.debug.print("{s}: {s} {s} bound={} unselected={}\n", .{ widths[i], file.key_ptr.*, name, hit, other });
                return error.TestUnexpectedResult;
            }
        };
    }
}
test "Ornith EXLR8 real headers: missing selected width, bad unselected width and wrong manifests refuse by name" {
    var f = try Fixture.open();
    defer f.arena.deinit();
    const alloc = f.arena.allocator();
    var why: plan.Problem = .{};
    try std.testing.expectError(error.QwenExlr8Profile, plan.inspect(alloc, f.headers, f.manifests[2], "k5", &why));
    const h = f.headers.object.getPtr("dense/exlr8-dense-003.safetensors").?;
    const removed = h.object.fetchSwapRemove("self_attn.o_proj.k4.record").?;
    try std.testing.expectError(error.QwenExlr8Width, f.inspect(2, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "self_attn.o_proj.k") != null);
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "dense-003") != null);
    try h.object.put(alloc, removed.key, removed.value);
    _ = try f.inspect(2, &why);
    const svh = h.object.getPtr("self_attn.o_proj.k2.svh").?.object.getPtr("shape").?;
    svh.array.items[0] = .{ .integer = 4095 };
    try std.testing.expectError(error.QwenExlr8Shape, f.inspect(2, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "self_attn.o_proj.k2.svh") != null);
    svh.array.items[0] = .{ .integer = 4096 };
    const layer = f.manifests[2].object.getPtr("dense").?.object.getPtr("5").?;
    layer.object.getPtr("mlp.up_proj").?.* = .{ .integer = 5 };
    try std.testing.expectError(error.QwenExlr8Width, f.inspect(2, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "mlp.up_proj") != null);
    layer.object.getPtr("mlp.up_proj").?.* = .{ .integer = 4 };
    const named = f.manifests[2].object.getPtr("name").?;
    named.* = .{ .string = "bit235" };
    try std.testing.expectError(error.QwenExlr8Book, plan.inspect(alloc, f.headers, f.manifests[2], "bit235", &why));
    named.* = .{ .string = "k4" };
    f.manifests[2].object.getPtr("requires").?.object.getPtr("trellis").?.array.items[0] = .{ .string = "k5 pmcgx" };
    try std.testing.expectError(error.QwenExlr8Book, f.inspect(2, &why));
}
fn manifests(dir: std.Io.Dir, names: []const []const u8) !void {
    try dir.createDirPath(std.testing.io, "manifests");
    for (names) |name| {
        const path = try std.fmt.allocPrint(a, "manifests/exlr8-manifest-{s}.json", .{name});
        defer a.free(path);
        const text = try std.fmt.allocPrint(a, "{{\"format\":\"exlr8-v4-manifest\",\"name\":\"{s}\",\"layers\":{{}},\"dense\":{{}}}}", .{name});
        defer a.free(text);
        try dir.writeFile(std.testing.io, .{ .sub_path = path, .data = text });
    }
}
test "Ornith EXLR8 variant: no flag reads k4, --variant reads its manifest, and an absent variant is refused by name" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);
    try manifests(tmp.dir, &.{ "k2", "k3", "k4" });
    for ([_]?[]const u8{ null, "k2", "k3", "k4" }, [_][]const u8{ "k4", "k2", "k3", "k4" }) |variant, want| {
        const got = (try R.selected(a, std.testing.io, root, variant)).?;
        defer a.free(got);
        try std.testing.expectEqualStrings(want, got);
    }
    var why: plan.Problem = .{};
    try std.testing.expectError(error.QwenExlr8Profile, R.open(a, std.testing.io, root, "k5", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "k5") != null);
    try std.testing.expectError(error.QwenExlr8Profile, R.open(a, std.testing.io, root, "bit235", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "bit235") != null);
    try manifests(tmp.dir, &.{"bit235"});
    const legacy = (try R.selected(a, std.testing.io, root, null)).?;
    defer a.free(legacy);
    try std.testing.expectEqualStrings("bit235", legacy);
}
const meta = "{\"format\":\"exlr8-v4\",\"scheme\":\"exlr8-trellis-v4\",\"codebooks\":\"pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding\",\"layer\":\"0\"}";
/// A 256 x 256 input-side matrix at K2, K3 and K4, each width with its own record, checksum and side vectors.
fn synthetic(alloc: std.mem.Allocator, dir: std.Io.Dir, path: []const u8, corrupt: bool) !void {
    var b = try fixture.Builder.init(alloc, meta);
    const su = try alloc.alloc(f16, 256);
    const sv = try alloc.alloc(f16, 256);
    for (su, sv, 0..) |*u, *v, i| {
        u.* = @as(f16, @floatFromInt(1 + i % 7)) / 8;
        v.* = @as(f16, @floatFromInt(2 + i % 5)) / 4;
    }
    for ([_]u8{ 2, 3, 4 }) |k| {
        const rec = try alloc.alloc(i64, 8);
        @memcpy(rec, &[_]i64{ 1, 256, 256, k, 2, 128, 0, 0 });
        const data = try alloc.alloc(u8, 2 * 256 * 16 * @as(usize, k));
        for (data, 0..) |*x, i| x.* = @truncate((i *% 37) ^ (i >> 8) ^ k);
        const sums = try alloc.alloc(u64, 2);
        for (sums, 0..) |*s, blk| {
            var x = ex.xxhash64.Hasher.init(0);
            x.update(data[blk * data.len / 2 ..][0 .. data.len / 2]);
            x.update(std.mem.sliceAsBytes(su[blk * 128 ..][0..128]));
            x.update(std.mem.sliceAsBytes(sv));
            s.* = x.final() ^ @intFromBool(corrupt and k == 4);
        }
        const name = struct {
            fn of(al: std.mem.Allocator, w: u8, part: []const u8) ![]const u8 {
                return std.fmt.allocPrint(al, "mlp.down_proj.k{d}.{s}", .{ w, part });
            }
        }.of;
        _ = try b.add(try name(alloc, k, "checksum"), "U64", &.{2}, std.mem.sliceAsBytes(sums), 16);
        _ = try b.add(try name(alloc, k, "record"), "I64", &.{8}, std.mem.sliceAsBytes(rec), 64);
        _ = try b.add(try name(alloc, k, "suh"), "F16", &.{256}, std.mem.sliceAsBytes(su), 512);
        _ = try b.add(try name(alloc, k, "svh"), "F16", &.{256}, std.mem.sliceAsBytes(sv), 512);
        _ = try b.add(try name(alloc, k, "trellis.pmcgx"), "U8", &.{ 2, data.len / 2 }, data, data.len);
    }
    try b.write(dir, path);
}
test "Ornith EXLR8 records: the selected K4 record and checksum validate, and a flipped checksum or other width refuses" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try synthetic(alloc, tmp.dir, "good.safetensors", false);
    try synthetic(alloc, tmp.dir, "bad.safetensors", true);
    const self = try a.create(R);
    self.* = .{ .allocator = a, .arena = std.heap.ArenaAllocator.init(a) };
    defer self.deinit(std.testing.io);
    for ([_][]const u8{ "good.safetensors", "bad.safetensors" }) |rel| {
        var file = try ex.safetensors.File.open(a, std.testing.io, try std.fmt.allocPrint(alloc, "{s}/{s}", .{ root, rel }));
        errdefer file.close(std.testing.io);
        try self.files.append(a, .{ .relative = rel, .file = file, .view = try ex.metadata.View.parse(self.arena.allocator(), file.map.memory) });
    }
    var why: plan.Problem = .{};
    var e: plan.Entry = .{ .file = "good.safetensors", .stored = "mlp.down_proj.k4", .canonical = "model.layers.0.mlp.down_proj.weight", .role = .target, .layer = 0, .shape = &.{ 256, 256 }, .width = 4 };
    const m = try self.matrix(e, &why);
    try std.testing.expectEqual(@as(u8, 8), m.record.halfWidth());
    e.width = 3;
    try std.testing.expectError(error.QwenExlr8Shape, self.matrix(e, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "mlp.down_proj.k4") != null);
    e.width = 4;
    e.file = "bad.safetensors";
    try std.testing.expectError(error.Exlr8ChecksumMismatch, self.matrix(e, &why));
    e.stored = "mlp.down_proj.k2";
    e.width = 2;
    _ = try self.matrix(e, &why);
}
