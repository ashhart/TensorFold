//! NemoChonk's real 3-bit routed experts (768 to 4096 and back) through the HIP routed EXL3 path, against exl3_format.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3.zig");
const fmt = core.exl3_format;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const four = [_]usize{ 0, 1, 7, 511 }; // stack slots 0..3: first, second, a middle and the last expert of a layer
const ids = [_]i32{ 0, 1, 2, 3, 3, 2, 1, 0 }; // pairs, each its own random input row

/// One projection's stack of the picked experts: trellis words, suh rows [experts, k] and svh rows [experts, n].
pub const Stack = struct {
    halves: u16,
    k: usize,
    n: usize,
    trellis: []i16,
    suh: []f16,
    svh: []f16,

    pub fn load(ck: *core.checkpoint.Checkpoint, layer: usize, proj: []const u8, picks: []const usize) !Stack {
        var buf: [160]u8 = undefined;
        var s: Stack = undefined;
        for (picks, 0..) |e, i| {
            const stem = try std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.ffn.experts.{d}.{s}", .{ layer, e, proj });
            const n0 = stem.len;
            const t = try ck.get(try std.fmt.bufPrint(buf[n0..], "{s}.trellis", .{stem}));
            const su = try ck.get(try std.fmt.bufPrint(buf[n0..], "{s}.suh", .{stem}));
            const sv = try ck.get(try std.fmt.bufPrint(buf[n0..], "{s}.svh", .{stem}));
            if (i == 0) {
                s = .{ .halves = @intCast(t.dim(2) / 8), .k = t.dim(0) * 16, .n = t.dim(1) * 16, .trellis = undefined, .suh = undefined, .svh = undefined };
                s.trellis = try gpa.alloc(i16, picks.len * t.numel());
                s.suh = try gpa.alloc(f16, picks.len * s.k);
                s.svh = try gpa.alloc(f16, picks.len * s.n);
            }
            @memcpy(std.mem.sliceAsBytes(s.trellis[i * t.numel() ..][0..t.numel()]), t.bytes);
            @memcpy(std.mem.sliceAsBytes(s.suh[i * s.k ..][0..s.k]), su.bytes);
            @memcpy(std.mem.sliceAsBytes(s.svh[i * s.n ..][0..s.n]), sv.bytes);
        }
        return s;
    }

    pub fn free(s: Stack) void {
        gpa.free(s.trellis);
        gpa.free(s.suh);
        gpa.free(s.svh);
    }
};

/// Run `ids` through the stack on the device and compare each pair with x . W in float64 from exl3_format.dequantize.
fn check(t: *Rig, s: Stack, name: []const u8) !void {
    var rng: rig.Rng = .{ .state = 0x5EED_0000 + s.k };
    const pairs = ids.len;
    const x = try gpa.alloc(u16, pairs * s.k);
    defer gpa.free(x);
    for (x) |*v| v.* = t.bits(@floatCast(rng.normal()));
    var dx = try t.upload(x);
    defer dx.free();
    var dids = try t.upload(&ids);
    defer dids.free();
    var dt = try t.upload(s.trellis);
    defer dt.free();
    var dsu = try t.upload(s.suh);
    defer dsu.free();
    var dsv = try t.upload(s.svh);
    defer dsv.free();
    var dxh = try t.alloc(pairs * s.k * 2);
    defer dxh.free();
    var dy = try t.alloc(pairs * s.n * 4);
    defer dy.free();
    const r: exl3.Route = .{ .ids = at(dids), .experts = four.len, .pairs = pairs };
    try exl3.rotInRouted(&t.on, at(dx), t.kind(), 1, at(dsu), r, at(dxh), s.k, t.stream.handle);
    try exl3.linearRouted(&t.on, at(dxh), at(dt), s.halves, at(dsv), r, at(dy), 0, s.n, s.k, s.n, t.stream.handle);
    try t.stream.synchronize();
    const got = try rig.download(f32, dy);
    defer gpa.free(got);

    const w = try gpa.alloc(f64, s.k * s.n);
    defer gpa.free(w);
    const scratch = try gpa.alloc(f64, s.k * s.n * 2);
    defer gpa.free(scratch);
    const words = s.trellis.len / four.len;
    var worst_rel: f64 = 0;
    var worst_cos: f64 = 1;
    for (0..four.len) |e| {
        fmt.dequantize(.{ .halves = s.halves }, .mul1, s.trellis[e * words ..][0..words], s.k / 16, s.n / 16, s.suh[e * s.k ..][0..s.k], s.svh[e * s.n ..][0..s.n], w, scratch);
        for (ids, 0..) |id, p| {
            if (id != e) continue;
            var dot: f64 = 0;
            var nw: f64 = 0;
            var ng: f64 = 0;
            var err: f64 = 0;
            for (0..s.n) |j| {
                var want: f64 = 0;
                for (0..s.k) |i| want += t.value(x[p * s.k + i]) * w[i * s.n + j];
                const have: f64 = got[p * s.n + j];
                dot += want * have;
                nw += want * want;
                ng += have * have;
                err += (have - want) * (have - want);
            }
            worst_rel = @max(worst_rel, @sqrt(err / nw));
            worst_cos = @min(worst_cos, dot / @sqrt(nw * ng));
        }
    }
    std.debug.print("  nemochonk {s} {d}x{d} ({d} bits): worst relative rms error {e:.3}, worst cosine {d:.7}\n", .{ name, s.k, s.n, s.halves / 2, worst_rel, worst_cos });
    // fp16 rot_in rounding alone bounds the error near 2^-11 relative; a decode or scale fault is orders larger
    try std.testing.expect(worst_rel < 2e-3 and worst_cos > 0.99999);
}

test "NemoChonk 3.12 bpw experts: the routed rot_in and linear equal x . W in float64, when TF_NEMOCHONK_EXL3 is set" {
    const dir = std.mem.span(std.c.getenv("TF_NEMOCHONK_EXL3") orelse return error.SkipZigTest);
    if (dir.len == 0) return error.SkipZigTest;
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, std.testing.io, dir);
    defer ck.close();
    const t = try Rig.open(1 << 20);
    defer t.close();
    for ([_][]const u8{ "w1", "w2" }) |proj| {
        const s = try Stack.load(&ck, 3, proj, &four);
        defer s.free();
        try check(t, s, proj);
    }
}
