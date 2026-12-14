//! A folder fixture.zig writes opens to the weight map's tensors, each the fill's bytes; a planted fault is named.
const std = @import("std");
const core = @import("core");
const synth = @import("synth.zig");
const edit = @import("config_edit.zig");
const load = @import("load.zig");

const t = std.testing;
const io = t.io;

fn path(a: std.mem.Allocator, tmp: t.TmpDir) ![]u8 {
    const cwd = try std.process.currentPathAlloc(io, a);
    return std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
}

fn expectFill(ck: *core.checkpoint.Checkpoint, a: std.mem.Allocator, name: []const u8) !void {
    const got = try ck.get(name);
    const want = try a.alloc(u8, got.bytes.len);
    try synth.fill(name, got.dtype, got.shape[0..got.rank], 0, want);
    try t.expectEqualSlices(u8, want, got.bytes);
}

test "a written folder opens to exactly the weight map, every tensor on 16 bytes and the fill's bytes" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const json = try edit.edited(a, &edit.small);
    try load.fixture.write(t.allocator, io, tmp.dir, json, false);
    var f = try load.open(t.allocator, io, try path(a, tmp));
    defer f.close();
    try t.expectEqual(@as(u32, 4), f.config.layers);
    var p: load.config.Problem = .{};
    const specs = try synth.specs(a, &try load.config.parse(a, json, &p));
    try t.expectEqual(@as(usize, 1), f.ck.files.items.len);
    try t.expectEqual(specs.len, f.ck.files.items[0].names.count());
    for (f.ck.files.items[0].names.values()) |e| try t.expectEqual(@as(usize, 0), e.begin % 16);
    const sampled = [_][]const u8{
        specs[0].name,
        "model.layers.1.self_attn.core_attention.indexer.wq_b.weight",
        "model.layers.3.block_sparse_moe.experts.7.w2.weight_scale_inv",
        specs[specs.len - 1].name,
    };
    for (sampled) |n| try expectFill(&f.ck, a, n);
}

test "a tensor missing, of another dtype or shape, or not in the map is named by the header check" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const json = try edit.edited(a, &edit.small);
    var p: load.config.Problem = .{};
    const c = try load.config.parse(a, json, &p);
    var specs: std.ArrayList(synth.Spec) = .empty;
    for (try synth.specs(a, &c)) |s| {
        var x = s;
        if (std.mem.eql(u8, s.name, "model.norm.weight")) continue; // missing
        if (std.mem.eql(u8, s.name, "model.layers.0.input_layernorm.weight")) x.dtype = .f32; // another dtype
        if (std.mem.eql(u8, s.name, "model.layers.2.post_attention_layernorm.weight")) x.dims = &.{65}; // another shape
        try specs.append(a, x);
    }
    try specs.append(a, .{ .name = "model.layers.0.extra.weight", .dtype = .bf16, .dims = &.{4} }); // not in the map
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });
    try load.fixture.writeTensors(t.allocator, io, tmp.dir, "model.safetensors", specs.items, null);
    var ck = try core.checkpoint.Checkpoint.openModel(t.allocator, io, try path(a, tmp));
    defer ck.close();
    const r = try load.checkHeaders(a, &c, &ck);
    try t.expect(!r.clean());
    try t.expectEqualDeep(@as([]const []const u8, &.{"model.norm.weight"}), r.missing.items);
    try t.expectEqual(@as(usize, 2), r.wrong.items.len);
    try t.expectEqualStrings("model.layers.0.input_layernorm.weight", r.wrong.items[0]);
    try t.expectEqualStrings("model.layers.2.post_attention_layernorm.weight", r.wrong.items[1]);
    try t.expectEqualDeep(@as([]const []const u8, &.{"model.layers.0.extra.weight"}), r.unknown.items);
}

fn bf16s(a: std.mem.Allocator, bytes: []const u8) ![]f32 {
    const out = try a.alloc(f32, bytes.len / 2);
    for (out, 0..) |*x, i| x.* = @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)) << 16);
    return out;
}

test "a decisive folder: MultiMax the identity, the head the embedding a row on at 2^-10, routers 2^-7, biases ranked" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try load.fixture.write(t.allocator, io, tmp.dir, try edit.edited(a, &edit.small), true);
    var f = try load.open(t.allocator, io, try path(a, tmp));
    defer f.close();
    for ((try f.ck.get("model.lm_head.multimax_ts")).bytes) |b| try t.expectEqual(@as(u8, 0), b);
    // the head's row v: the embedding's row v + 1 (the last row the first) at 2^-10
    const embed = try bf16s(a, (try f.ck.get("model.embed_tokens.weight")).bytes);
    const head = try bf16s(a, (try f.ck.get("lm_head.weight")).bytes);
    const hidden: usize = f.config.hidden;
    const vocab: usize = f.config.vocab;
    for (0..vocab) |v| for (0..hidden) |c| try t.expectEqual(std.math.ldexp(embed[((v + 1) % vocab) * hidden + c], -10), head[v * hidden + c]);
    try expectFill(&f.ck, a, "model.layers.1.self_attn.q_a_proj.weight"); // the rest is synth's
    try expectFill(&f.ck, a, "model.layers.2.self_attn.core_attention.compressor.linear_wgate.weight");
    const gate = try f.ck.get("model.layers.1.block_sparse_moe.gate.weight_1");
    const plain = try a.alloc(u8, gate.bytes.len);
    try synth.fill("model.layers.1.block_sparse_moe.gate.weight_1", gate.dtype, gate.shape[0..gate.rank], 0, plain);
    for (try bf16s(a, gate.bytes), try bf16s(a, plain)) |got, want| try t.expectEqual(std.math.ldexp(want, -7), got);
    const bias = std.mem.bytesAsSlice(f32, (try f.ck.get("model.layers.3.block_sparse_moe.e_score_correction_bias")).bytes);
    try t.expectEqualSlices(f32, &.{ 2, -1, -2, -3, 1, -4, -5, -6 }, @alignCast(bias)); // top 2: experts 0 and 4
}
