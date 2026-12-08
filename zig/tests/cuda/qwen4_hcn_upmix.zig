//! Compare both k=256 HCN fusions with the stock Qwen4 launches on the same stream.
const std = @import("std");
const C = @import("cuda");
const F = @import("qwen4").family;
const core = @import("core");
const check = @import("check.zig");
const G = F.cuda_gpu.Gpu(C);
const B = G.Storage;
const A = F.arena.Arena(B);

pub fn run(a: std.mem.Allocator, b: *B, loader: anytype) !void {
    var problem: F.Problem = .{};
    var c = try F.config.parse(a, F.device_fixture.config, &problem);
    defer c.deinit();
    c.hidden = 2048;
    c.streams = 4;
    c.lowrank = 256;
    var g = try loader.load(a, b, &c, &problem);
    defer g.close() catch {};
    var scratch = try A.open(b, 8 << 20, 8 << 20);
    defer scratch.close() catch {};
    var prng = std.Random.DefaultPrng.init(0x48434e);
    const random = prng.random();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const weights = try mem.alloc(u16, 8192 * 256);
    const metadata = try mem.alloc(u16, 8192 * 4);
    const biases = try mem.alloc(u16, metadata.len);
    for (metadata, biases) |*s, *v| {
        s.* = core.bf16_round.bits(random.float(f32) / 256);
        v.* = core.bf16_round.bits(-random.float(f32) / 2);
    }
    const sc = try b.upload(std.mem.sliceAsBytes(metadata));
    defer b.release(sc);
    const bs = try b.upload(std.mem.sliceAsBytes(biases));
    defer b.release(bs);
    for ([_]core.weight_only.Format{ .bf16, .mlx8 }) |fmt| {
        const bytes = std.mem.sliceAsBytes(weights);
        if (fmt == .bf16) {
            for (weights) |*w| w.* = core.bf16_round.bits(random.float(f32) - 0.5);
        } else random.bytes(bytes[0 .. bytes.len / 2]);
        const weight_buf = try b.upload(bytes[0..if (fmt == .bf16) bytes.len else bytes.len / 2]);
        defer b.release(weight_buf);
        const w: F.model.Model(B).Matrix = .{ .weight = weight_buf, .scales = sc, .biases = bs, .params = .{ .rows = 1, .n = 8192, .k = 256, .group = 64, .format = fmt, .scale_kind = .bf16, .global_scale = 1 } };
        for ([_]usize{ 1, 15, 16, 17, 128 }) |rows| {
            try scratch.rewind(0);
            _ = try scratch.take(1, 8, .bf16); // nonzero input and output offsets
            const low = try scratch.take(rows, 256, .bf16);
            const normed = try scratch.take(rows, 8192, .bf16);
            const up = try scratch.take(rows, 8192, .bf16);
            const ref = try scratch.take(rows, 2048, .bf16);
            const sums = try scratch.take(rows, 64, .f32);
            const out = try scratch.take(rows, 2048, .bf16);
            for ([_]A.Tensor{ low, normed }) |x| {
                const data = try mem.alloc(u16, x.rows * x.width);
                for (data) |*v| v.* = core.bf16_round.bits(random.float(f32) * 4 - 2);
                try b.write(x.buffer, x.offset, std.mem.sliceAsBytes(data));
            }
            try check.expect(g.canHcnUpMix(w, low, normed, 4), "k=256 admission", .{});
            var down = w;
            down.params.n = 256;
            down.params.k = 8192;
            const proj = try scratch.take(rows, 256, .bf16);
            const act_ref = try scratch.take(rows, 256, .bf16);
            const act = try scratch.take(rows, 256, .bf16);
            try check.expect(g.canHcnDownAct(down, normed, 4), "k=256 down admission", .{});
            var other = w;
            other.params.format = .mlx4;
            try check.expect(!g.canHcnUpMix(other, low, normed, 4), "MLX4 uses the generic path", .{});
            var exl3_w = w;
            exl3_w.exl3_halves = 16;
            try check.expect(!g.canHcnUpMix(exl3_w, low, normed, 4), "EXL3 uses the generic path", .{});
            var exl3_down = down;
            exl3_down.exl3_halves = 16;
            try check.expect(!g.canHcnDownAct(exl3_down, normed, 4), "EXL3 down uses the generic path", .{});
            try check.expect(!g.canHcnDownAct(down, normed, 2), "two streams use the generic path", .{});
            try g.project(down, normed, proj);
            try g.hcActivation(proj, act_ref, 4, false);
            try g.hcnDownAct(down, normed, act);
            const expected_low = try mem.alloc(u8, try act.bytes());
            const actual_low = try mem.alloc(u8, expected_low.len);
            try b.read(act_ref.buffer, act_ref.offset, expected_low);
            try b.read(act.buffer, act.offset, actual_low);
            try check.sameBytes("Qwen4 k=256 fused down+activation", actual_low, expected_low);
            try g.project(w, low, up);
            try g.hcMix(up, normed, ref, sums);
            try g.hcnUpMix(w, low, normed, out);
            const want = try mem.alloc(u8, try ref.bytes());
            const got = try mem.alloc(u8, want.len);
            try b.read(ref.buffer, ref.offset, want);
            try b.read(out.buffer, out.offset, got);
            try check.sameBytes("Qwen4 k=256 fused up+mix", got, want);
            check.pass("Qwen4 k=256 {s}, {d} rows: {d} output bytes equal stock", .{ @tagName(fmt), rows, got.len });
        }
    }
}
