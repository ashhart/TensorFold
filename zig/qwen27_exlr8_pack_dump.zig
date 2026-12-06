//! Diagnostic for a canonical family tensor: the exact served pack as little-endian FP32 and SHA256.
const std = @import("std");
const shared = @import("qwen_exlr8");
const ex = @import("exlr8");
pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 4 or args.len % 2 != 0) {
        std.debug.print("usage: tf-qwen27-exlr8-pack-dump DIR CANONICAL_TENSOR OUTPUT.f32 [CANONICAL_TENSOR OUTPUT.f32 ...]\n", .{});
        return;
    }
    var why: shared.plan.Problem = .{};
    const reader = (shared.Reader(ex).open(a, io, args[1], "bit235", &why) catch |err| {
        std.debug.print("{s}\n", .{why.text()});
        return err;
    }) orelse return error.NotQwenExlr8Manifest;
    defer reader.deinit(io);
    var pair: usize = 2;
    while (pair < args.len) : (pair += 2) {
        const e = try reader.entry(args[pair], &why);
        var count: usize = 1;
        for (e.shape) |dim| count = try std.math.mul(usize, count, dim);
        const values = try a.alloc(f32, count);
        defer a.free(values);
        if (e.matrix()) {
            var p = ex.pack.Pack.init(a);
            defer p.deinit();
            const m = try reader.matrix(e, &why);
            const t = (try p.linear(m, .{ 0, e.shape[0] }, .{ 0, e.shape[1] })).trellis;
            try shared.host_values.materialize(ex, &p, t, m.book, values);
        } else {
            const tensor = try reader.tensor(e);
            if (tensor.dtype != .bf16) return error.QwenExlr8PlainFormat;
            for (values, 0..) |*v, i| v.* = @bitCast(@as(u32, std.mem.readInt(u16, tensor.bytes[i * 2 ..][0..2], .little)) << 16);
        }
        const bytes = try a.alloc(u8, count * 4);
        defer a.free(bytes);
        for (values, 0..) |v, i| std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(v), .little);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[pair + 1], .data = bytes });
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
        std.debug.print("{s} {s} sha256={s}\n", .{ e.file, e.stored, std.fmt.bytesToHex(digest, .lower) });
    }
}
