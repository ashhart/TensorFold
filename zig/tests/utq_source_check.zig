//! Optional CPU integration check. See docs/utq.md for the source revision and command.
const std = @import("std");
const utq = @import("utq_format");

// UTQ 0.1.0 reference/utq_decode_ref.py, expert-major INT8 codes and little-endian rotated FP32.
const Projection = struct { name: []const u8, codes: []const u8, rotated: []const u8 };
const expected = [_]Projection{
    .{ .name = "model.language_model.layers.0.linear_attn.in_proj_qkv", .codes = "cd0a94c61f1bf0c7ad5c3d0e900fac4ad69879dd9ce1832fdbd44058b8fcff06", .rotated = "8f81c23595e741aba89ffe1122296c49cb17e18fd1dcf97c546c8a8b40a3d85a" },
    .{ .name = "model.language_model.layers.0.linear_attn.in_proj_z", .codes = "ec01d0422e0f6d87ed82edfd090e599d4daf8c48226ce6598a86195016c09907", .rotated = "615d7f3dc94fb92c0bea5d1efc6ab0b087d85c14fb139b68472ab3c6b8bf4704" },
    .{ .name = "model.language_model.layers.0.mlp.experts.down_proj", .codes = "f6bfcf94f097ab5c92b3eeb1cb1fe591193a2eb2a3c0910aa3d8bb7f2317b6b0", .rotated = "7514100f1b86ff10e40a54f18c0f7d53f7865249db9ea16808426dda3d6d30ca" },
    .{ .name = "model.language_model.layers.0.mlp.experts.gate_proj", .codes = "8e851932101594b1591c8511b19196d13a0b43015b7e5da0480e530dcb754b65", .rotated = "dcf8760f067f8cfe1e5c8537a3a3ac8b2b54cdb783ecab1b0c87af0063b1094b" },
    .{ .name = "model.language_model.layers.0.mlp.experts.up_proj", .codes = "34c10dae43a8b0ad211c28d90809ccb4526fd906767e0ad7eeebfef6bc6cef8b", .rotated = "c1cf5a810660dd5c0255ec8cb2e5acaea70dd59dca7fc7f1e2d734af44d1e4ba" },
    .{ .name = "model.language_model.layers.0.mlp.shared_expert.down_proj", .codes = "d10494ab284474d9642d634e20cb18d8bc453e6045336a86a5d56e9cbcc46b4e", .rotated = "055f10983a511fbba00e4dda4cf98fe4ee3ff237692beb772e4efb5753496820" },
    .{ .name = "model.language_model.layers.0.mlp.shared_expert.gate_proj", .codes = "347805b604983218237ccf390d9b8f7e698a2163e825711306aefd8dfaed2525", .rotated = "d1b0c0e18aaab8a2ebc7e40342714709eaf5c67c66a43c9d1adec3498e171b8a" },
    .{ .name = "model.language_model.layers.0.mlp.shared_expert.up_proj", .codes = "b41820498b1cd6b943f2835c7ae59109aa6e19c551aca6070e917f29469ec30f", .rotated = "77ce28aee3331c1b18763560057a460803147a1689fbfeb263f49b77ff6f2369" },
};

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.ExpectedSourceShardPath;
    const raw = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], a, .limited(423572352 + 1));
    defer a.free(raw);
    if (!std.mem.eql(u8, &utq.luts.sha256Hex(raw), "d6cf1949a374da2c11b50a2fbba9767dc2064b50d36634e0b7485b493058b0d6")) return error.ShardHashMismatch;
    var shard = try utq.shard.validateBytes(a, raw, .{});
    defer shard.deinit();
    const data = raw[@intCast(shard.data_start)..];
    if (shard.trellis_tensors.count() != expected.len) return error.UnexpectedProjectionCount;
    for (expected) |e| {
        const t = shard.trellis_tensors.get(e.name) orelse return error.MissingProjection;
        const tw = data[@intCast(t.trellis.begin)..@intCast(t.trellis.end)];
        const sr = data[@intCast(t.scales.begin)..@intCast(t.scales.end)];
        const cb = t.codebook orelse return error.MissingCodebook;
        const d = try utq.format.decodeCodesAndWrot(a, tw, sr, t.experts, t.n_rt, t.n_cb, t.bpw_x2, cb);
        defer d.deinit(a);
        if (!std.mem.eql(u8, &utq.luts.sha256Hex(std.mem.sliceAsBytes(d.q_i8)), e.codes)) return error.CodeHashMismatch;
        if (!std.mem.eql(u8, &utq.luts.sha256Hex(d.w_rot_le), e.rotated)) return error.RotatedHashMismatch;
    }
    std.debug.print("Source shard verified. All 16 decoded hashes match.\n", .{});
}
