//! Synthetic Qwen4 FITQ records use the first-party container writer and the real tensor walk.
const std = @import("std");
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const fixture = fq.fixture;
const cfg = @import("config.zig");
const schema = @import("weights.zig");

pub fn config(a: std.mem.Allocator) !cfg.Config {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    c.layers = 1;
    c.hidden = 512;
    c.vocab = 128;
    c.intermediate = 128;
    c.ple_count = 0;
    c.ple = @splat(false);
    c.lowrank = 16;
    c.kinds[0] = .linear_attention;
    return c;
}

pub fn addMatrix(f: *fixture.Fixture, name: []const u8, cd: ?fq.Code, n: usize, k: usize, rot: usize, sign: ?[]const u8) !void {
    const a = f.a;
    const ri = try std.fmt.allocPrint(a, "{d}", .{rot});
    const sn = if (sign) |s| try std.fmt.allocPrint(a, "\"{s}\"", .{s}) else "null";
    const srow = try fixture.scales(a, n);
    var fields: std.ArrayList(fixture.Field) = .empty;
    try fields.appendSlice(a, &.{ .{ .key = "rot_in", .text = ri }, .{ .key = "rot_out", .text = "1" }, .{ .key = "sign_in", .text = sn } });
    if (cd) |code| {
        const spec = code.spec();
        const centre = if (@mod(spec.centre256, 256) == 0)
            try std.fmt.allocPrint(a, "{d}.0", .{@divExact(spec.centre256, 256)})
        else
            try std.fmt.allocPrint(a, "{d}", .{@as(f64, @floatFromInt(spec.centre256)) / 256});
        try fields.appendSlice(a, &.{
            .{ .key = "code", .text = try std.fmt.allocPrint(a, "\"{s}\"", .{code.name()}) },
            .{ .key = "effort", .text = "\"1x\"" },
            .{ .key = "unit", .text = "0.125" },
            .{ .key = "centre", .text = centre },
            .{ .key = "L", .text = try std.fmt.allocPrint(a, "{d}", .{spec.L}) },
            .{ .key = "kS", .text = try std.fmt.allocPrint(a, "{d}", .{spec.kS}) },
            .{ .key = "V", .text = "4" },
        });
        try f.add(name, "packed", &.{ n, k }, fields.items, &.{
            .{ .name = "streams", .bytes = try fixture.fill(a, n / 16 * (k / 16) * spec.W * 4, 7) },
            .{ .name = "s_row", .bytes = srow },
        });
    } else try f.add(name, "plain8", &.{ n, k }, fields.items, &.{
        .{ .name = "u8", .bytes = try fixture.fill(a, n * k, 9) },
        .{ .name = "s_row", .bytes = srow },
    });
}

pub fn addSigns(f: *fixture.Fixture, name: []const u8, n: usize, block: usize) !void {
    const bits = try f.a.alloc(u8, (n + 31) / 32 * 4);
    @memset(bits, 0);
    try f.add(name, "signs", &.{n}, &.{
        .{ .key = "n", .text = try std.fmt.allocPrint(f.a, "{d}", .{n}) },
        .{ .key = "block", .text = try std.fmt.allocPrint(f.a, "{d}", .{block}) },
    }, &.{.{ .name = "bits", .bytes = bits }});
}

const Sink = struct {
    f: *fixture.Fixture,
    coded_dense: bool,
    pub fn take(s: *@This(), stem: []const u8, w: schema.Want) !void {
        const a = s.f.a;
        const matrix = w.role == .matrix or w.role == .embedding;
        const name = if (matrix) try std.fmt.allocPrint(a, "{s}.weight", .{stem}) else try a.dupe(u8, stem);
        if (s.coded_dense and w.role == .matrix and w.shape.dims[0] % 16 == 0 and w.shape.dims[1] % 16 == 0) {
            return addMatrix(s.f, name, .t4, w.shape.dims[0], w.shape.dims[1], 1, null);
        }
        var n: usize = 1;
        for (w.shape.dims[0..w.shape.rank]) |d| n *= d;
        const bytes = try a.alloc(u8, n * 2);
        @memset(bytes, 0);
        try s.f.add(name, "exact", w.shape.dims[0..w.shape.rank], &.{.{ .key = "dtype", .text = "\"BF16\"" }}, &.{.{ .name = "data", .bytes = bytes }});
    }
};

pub fn model(a: std.mem.Allocator, c: *const cfg.Config, split: bool, mixed: bool) !fixture.Fixture {
    var f: fixture.Fixture = .{ .a = a };
    try f.meta.append(a, .{ .key = "activation_route", .text = "\"a8\"" });
    try f.meta.append(a, .{ .key = "names", .text = "{\"embedding\":\"model.embed_tokens.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.layers.\"}" });
    var sink: Sink = .{ .f = &f, .coded_dense = true };
    var p: cfg.Problem = .{};
    try schema.walk(c, .causal, &sink, &p);
    if (c.experts > 0) {
        try addSigns(&f, "s.gu", c.hidden, 512);
        try addSigns(&f, "s.down", c.intermediate, 128);
    }
    for (0..c.layers) |layer| for (0..c.experts) |id| {
        const gu: ?fq.Code = if (!mixed) .t3p5 else switch (id % 3) {
            0 => .t3p5,
            1 => .t4,
            else => null,
        };
        const dn: ?fq.Code = if (!mixed) .t4 else switch (id % 3) {
            0 => null,
            1 => .t3p5,
            else => .t4,
        };
        const pre = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.experts.{d}", .{ layer, id });
        if (split) {
            try addMatrix(&f, try std.fmt.allocPrint(a, "{s}.gate_proj.weight", .{pre}), gu, c.intermediate, c.hidden, 512, "s.gu");
            try addMatrix(&f, try std.fmt.allocPrint(a, "{s}.up_proj.weight", .{pre}), gu, c.intermediate, c.hidden, 512, "s.gu");
        } else try addMatrix(&f, try std.fmt.allocPrint(a, "{s}.gate_up_proj.weight", .{pre}), gu, 2 * c.intermediate, c.hidden, 512, "s.gu");
        try addMatrix(&f, try std.fmt.allocPrint(a, "{s}.down_proj.weight", .{pre}), dn, c.hidden, c.intermediate, 128, "s.down");
    };
    return f;
}

pub fn write(tmp: std.testing.TmpDir, f: *fixture.Fixture, tamper: fixture.Tamper) !void {
    const io = std.testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "model.fitq", .data = try f.image(tamper) });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
}
