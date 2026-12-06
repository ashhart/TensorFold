//! An EXLR8 release folder through the text loader's own traversal: the same tensors, bytes and order as a BF16 folder.
const std = @import("std");
const t = std.testing;
const core = @import("core");
const config = @import("config.zig");
const plan = @import("plan.zig");
const weights = @import("weights.zig");
const fixture = @import("exlr8_fixture.zig");
const a = t.allocator;

const Fake = struct {
    pub fn free(_: *Fake) void {}
};

/// weights.fill's loader with every upload recorded by name and bytes; routed experts are the EXLR8 core's.
const Recorder = struct {
    w: *weights.Weights(Fake),
    names: std.ArrayList([]const u8) = .empty,
    bytes: std.ArrayList([]const u8) = .empty,
    mem: std.mem.Allocator,
    pending: []const u8 = "",

    pub fn experts(_: *Recorder, _: *core.Checkpoint, _: *const config.Config, _: plan.Plan, _: u32, _: *weights.Layer) !void {}

    pub fn put(r: *Recorder, b: []const u8) !u64 {
        try r.names.append(r.mem, r.pending);
        try r.bytes.append(r.mem, try r.mem.dupe(u8, b));
        r.pending = "";
        return r.bytes.items.len;
    }

    pub fn tensor(r: *Recorder, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: core.safetensors.DType, dims: []const usize) !u64 {
        r.pending = try std.fmt.allocPrint(r.mem, fmt, args);
        return r.put((try ck.expect(r.pending, dtype, dims)).bytes);
    }
};

fn record(mem: std.mem.Allocator, dir: []const u8, c: *const config.Config) !Recorder {
    var ck = try core.Checkpoint.openModel(a, t.io, dir);
    defer ck.close();
    try ck.skip("model.visual."); // as the CUDA opener does: Mini serves text on CUDA
    var prec: [config.max_layers]plan.Precision = @splat(.nvfp4);
    const p = try plan.build(&c.text, prec[0..c.text.layers]);
    const w = try mem.create(weights.Weights(Fake));
    w.* = .{ .gpa = mem, .c = c.*, .p = p };
    w.layers = try mem.alloc(weights.Layer, c.text.layers);
    w.attn_queries = try mem.alloc(u64, c.text.layers);
    w.mlp_queries = try mem.alloc(u64, c.text.layers);
    var r: Recorder = .{ .w = w, .mem = mem };
    try weights.fill(&r, &ck, c, p);
    return r;
}

test "Inkling 2 EXLR8: weights.fill binds every non-expert tensor of a release folder as of a plain BF16 folder" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var why: config.Why = .{};
    const c = try config.parse(a, try fixture.configText(mem), &why);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const f = try fixture.folders(tmp, mem, &c);
    const plain = try record(mem, f.plain, &c);
    const rel = try record(mem, f.release, &c);
    try t.expectEqual(plain.names.items.len, rel.names.items.len);
    for (plain.names.items, rel.names.items, plain.bytes.items, rel.bytes.items) |pn, rn, pb, rb| {
        try t.expectEqualStrings(pn, rn);
        try t.expectEqualSlices(u8, pb, rb);
    }
    // The vocabulary, norm and query tensors, then each of the 18 layers' attention, convolutions and router.
    try t.expect(plain.names.items.len > 18 * 20);
    try t.expectEqualStrings("model.llm.embed.weight", rel.names.items[0]);
}
