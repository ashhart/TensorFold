//! FITQ folders through detection and the dry run sizing the arena: whole folders admitted, damaged ones refused.
const std = @import("std");
const core = @import("core");
const geometry = @import("cuda_geometry.zig");
const tfq5w = @import("cuda_tfq5_weights.zig");
const Engine = @import("cuda_engine.zig").Engine;
const fx = core.fitq.fixture;
const t = std.testing;

test {
    _ = @import("cuda_fitq_contract.zig");
}

/// Hidden 256, intermediate 256, vocabulary 32, one linear-attention layer then one full-attention layer.
const config =
    \\{"model_type":"qwen3_5","tie_word_embeddings":false,"text_config":{"model_type":"qwen3_5_text",
    \\ "attention_bias":false,"attn_output_gate":true,"hidden_act":"silu","head_dim":256,"linear_key_head_dim":128,
    \\ "linear_value_head_dim":128,"linear_conv_kernel_dim":4,"hidden_size":256,"intermediate_size":256,
    \\ "num_hidden_layers":2,"vocab_size":32,"linear_num_key_heads":1,"linear_num_value_heads":1,
    \\ "num_attention_heads":1,"num_key_value_heads":1,"rms_norm_eps":1e-06,"max_position_embeddings":262144,
    \\ "layer_types":["linear_attention","full_attention"],
    \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}
;

/// The arena bytes the dry run of the whole fixture asks for on the base this contract builds on.
const whole_bytes: usize = 25088;

const Embed = enum { int8row, plain8, rotated, exact, short };

/// One damage to the whole fixture: a projection dropped, reshaped or stored exact, or another embedding.
const Damage = struct {
    drop: ?[]const u8 = null,
    reshape: ?struct { []const u8, usize, usize } = null,
    exact: ?[]const u8 = null,
    embed: Embed = .int8row,
};

fn zeros(a: std.mem.Allocator, n: usize) ![]u8 {
    const out = try a.alloc(u8, n);
    @memset(out, 0);
    return out;
}

fn exact(f: *fx.Fixture, name: []const u8, dtype: []const u8, shape: []const usize) !void {
    var n: usize = if (std.mem.eql(u8, dtype, "F32")) 4 else 2;
    for (shape) |d| n *= d;
    const kind = try std.fmt.allocPrint(f.a, "\"{s}\"", .{dtype});
    try f.add(name, "exact", shape, &.{.{ .key = "dtype", .text = kind }}, &.{.{ .name = "data", .bytes = try zeros(f.a, n) }});
}

/// A plain8 [n, k] matrix, unrotated unless `rot_out` > 1.
fn plain8(f: *fx.Fixture, name: []const u8, n: usize, k: usize, rot_out: usize) !void {
    const fields = [_]fx.Field{
        .{ .key = "rot_in", .text = "1" },
        .{ .key = "rot_out", .text = try std.fmt.allocPrint(f.a, "{d}", .{rot_out}) },
        .{ .key = "sign_in", .text = "null" },
    };
    var parts: [3]fx.Part = .{
        .{ .name = "u8", .bytes = try fx.fill(f.a, n * k, n + k) },
        .{ .name = "s_row", .bytes = try fx.scales(f.a, n) },
        undefined,
    };
    if (rot_out > 1) parts[2] = .{ .name = "out_signs", .bytes = try zeros(f.a, 4 * ((n + 31) / 32)) };
    try f.add(name, "plain8", &.{ n, k }, &fields, parts[0..if (rot_out > 1) 3 else 2]);
}

/// A t4 [n, k] matrix without rotations.
fn t4(f: *fx.Fixture, name: []const u8, n: usize, k: usize) !void {
    const fields = [_]fx.Field{
        .{ .key = "code", .text = "\"t4\"" },              .{ .key = "effort", .text = "\"2x\"" },
        .{ .key = "unit", .text = "0.12019883841276169" }, .{ .key = "centre", .text = "28.5" },
        .{ .key = "L", .text = "32" },                     .{ .key = "kS", .text = "16" },
        .{ .key = "V", .text = "4" },                      .{ .key = "rot_in", .text = "1" },
        .{ .key = "rot_out", .text = "1" },                .{ .key = "sign_in", .text = "null" },
    };
    try f.add(name, "packed", &.{ n, k }, &fields, &.{
        .{ .name = "streams", .bytes = try fx.fill(f.a, n / 16 * (k / 16) * 32 * 4, n * k) },
        .{ .name = "s_row", .bytes = try fx.scales(f.a, n) },
    });
}

fn matrix(f: *fx.Fixture, d: Damage, name: []const u8, n: usize, k: usize) !void {
    if (d.drop) |x| if (std.mem.eql(u8, x, name)) return;
    if (d.exact) |x| if (std.mem.eql(u8, x, name)) return exact(f, name, "BF16", &.{ n, k });
    if (d.reshape) |x| if (std.mem.eql(u8, x[0], name)) return plain8(f, name, x[1], x[2], 1);
    if (std.mem.endsWith(u8, name, "down_proj.weight")) return t4(f, name, n, k);
    return plain8(f, name, n, k, 1);
}

/// The FITQ image of the config's model, every record its loader reads, with `d` applied.
fn image(a: std.mem.Allocator, d: Damage) ![]u8 {
    var f: fx.Fixture = .{ .a = a };
    try f.meta.append(a, .{ .key = "activation_route", .text = "\"a8\"" });
    try f.meta.append(a, .{ .key = "model", .text = "{\"config_sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\",\"model_type\":\"qwen3_5\"}" });
    try f.meta.append(a, .{ .key = "names", .text = "{\"embedding\":\"model.embed_tokens\",\"experts\":\"mlp.experts\",\"head\":\"lm_head\",\"layers\":\"model.layers.\"}" });
    try f.meta.append(a, .{ .key = "partial", .text = "null" });
    const embed = "model.embed_tokens.weight";
    switch (d.embed) {
        .int8row => try f.add(embed, "int8row", &.{ 32, 256 }, &.{}, &.{
            .{ .name = "scale", .bytes = try fx.scales(a, 32) },
            .{ .name = "u8", .bytes = try fx.fill(a, 32 * 256, 1) },
        }),
        .plain8 => try plain8(&f, embed, 32, 256, 1),
        .rotated => try plain8(&f, embed, 32, 256, 16),
        .exact => try exact(&f, embed, "BF16", &.{ 32, 256 }),
        .short => try f.add(embed, "int8row", &.{ 16, 256 }, &.{}, &.{
            .{ .name = "scale", .bytes = try fx.scales(a, 16) },
            .{ .name = "u8", .bytes = try fx.fill(a, 16 * 256, 1) },
        }),
    }
    try matrix(&f, d, "lm_head.weight", 32, 256);
    try exact(&f, "model.norm.weight", "BF16", &.{256});
    for (0..2) |i| {
        const p = try std.fmt.allocPrint(a, "model.layers.{d}.", .{i});
        const name = struct {
            fn of(al: std.mem.Allocator, pre: []const u8, s: []const u8) ![]const u8 {
                return std.mem.concat(al, u8, &.{ pre, s });
            }
        }.of;
        try exact(&f, try name(a, p, "input_layernorm.weight"), "BF16", &.{256});
        try exact(&f, try name(a, p, "post_attention_layernorm.weight"), "BF16", &.{256});
        if (i == 0) {
            try matrix(&f, d, try name(a, p, "linear_attn.in_proj_qkv.weight"), 384, 256);
            try matrix(&f, d, try name(a, p, "linear_attn.in_proj_z.weight"), 128, 256);
            try matrix(&f, d, try name(a, p, "linear_attn.out_proj.weight"), 256, 128);
            try exact(&f, try name(a, p, "linear_attn.in_proj_a.weight"), "BF16", &.{ 1, 256 });
            try exact(&f, try name(a, p, "linear_attn.in_proj_b.weight"), "BF16", &.{ 1, 256 });
            try exact(&f, try name(a, p, "linear_attn.conv1d.weight"), "BF16", &.{ 384, 1, 4 });
            try exact(&f, try name(a, p, "linear_attn.norm.weight"), "BF16", &.{128});
            try exact(&f, try name(a, p, "linear_attn.A_log"), "F32", &.{1});
            try exact(&f, try name(a, p, "linear_attn.dt_bias"), "BF16", &.{1});
        } else {
            try matrix(&f, d, try name(a, p, "self_attn.q_proj.weight"), 512, 256);
            try matrix(&f, d, try name(a, p, "self_attn.k_proj.weight"), 256, 256);
            try matrix(&f, d, try name(a, p, "self_attn.v_proj.weight"), 256, 256);
            try matrix(&f, d, try name(a, p, "self_attn.o_proj.weight"), 256, 256);
            try exact(&f, try name(a, p, "self_attn.q_norm.weight"), "BF16", &.{256});
            try exact(&f, try name(a, p, "self_attn.k_norm.weight"), "BF16", &.{256});
        }
        try matrix(&f, d, try name(a, p, "mlp.gate_proj.weight"), 256, 256);
        try matrix(&f, d, try name(a, p, "mlp.up_proj.weight"), 256, 256);
        try matrix(&f, d, try name(a, p, "mlp.down_proj.weight"), 256, 256);
    }
    return f.image(.{});
}

const Folder = struct {
    tmp: std.testing.TmpDir,
    dir: []const u8,

    fn init(d: Damage) !Folder {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
        try tmp.dir.writeFile(t.io, .{ .sub_path = core.fitq.folder.model_filename, .data = try image(arena.allocator(), d) });
        return .{ .tmp = tmp, .dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path}) };
    }

    fn deinit(f: *Folder) void {
        t.allocator.free(f.dir);
        f.tmp.cleanup();
    }

    /// The dry run the engine sizes its arena from, on the folder's own geometry and checkpoint.
    fn measure(f: *const Folder) !usize {
        const g = try geometry.Geometry.read(t.allocator, t.io, f.dir);
        try t.expect(g.fitq);
        var ck = try core.checkpoint.fitq_model.open(t.allocator, t.io, f.dir);
        defer ck.close();
        var e: Engine = undefined;
        e.g = g;
        e.host_embed = null;
        return tfq5w.measure(&e, &ck);
    }
};

fn refused(err: anyerror, d: Damage) !void {
    var f: Folder = try .init(d);
    defer f.deinit();
    try t.expectError(err, f.measure());
}

test "FITQ contract: a whole folder is detected as FITQ and its dry run sizes the arena as before" {
    var f: Folder = try .init(.{});
    defer f.deinit();
    const g = try geometry.Geometry.read(t.allocator, t.io, f.dir);
    try t.expect(g.fitq and !g.tfq5 and !g.tfq3 and !g.exl3 and !g.bf16 and !g.kinds.modelopt);
    const bytes = try f.measure();
    try t.expectEqual(whole_bytes, bytes);
}

test "FITQ contract: without a regular model.fitq the folder keeps its own format" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
    const plain = try geometry.Geometry.read(t.allocator, t.io, dir);
    try t.expect(!plain.fitq and plain.bf16);
    try tmp.dir.createDir(t.io, core.fitq.folder.model_filename, .default_dir);
    const named = try geometry.Geometry.read(t.allocator, t.io, dir);
    try t.expect(!named.fitq and named.bf16);
    try t.expectEqualDeep(plain, named);
}

test "FITQ contract: a missing projection or head is refused by the dry run" {
    try refused(error.MissingTensor, .{ .drop = "model.layers.1.self_attn.k_proj.weight" });
    try refused(error.MissingTensor, .{ .drop = "model.layers.0.linear_attn.in_proj_qkv.weight" });
    try refused(error.MissingTensor, .{ .drop = "lm_head.weight" });
}

test "FITQ contract: a projection of another shape is refused by the dry run" {
    try refused(error.UnexpectedTensor, .{ .reshape = .{ "model.layers.0.mlp.up_proj.weight", 512, 256 } });
    try refused(error.UnexpectedTensor, .{ .reshape = .{ "model.layers.0.linear_attn.out_proj.weight", 128, 256 } });
    try refused(error.UnexpectedTensor, .{ .reshape = .{ "lm_head.weight", 32, 512 } });
}

test "FITQ contract: a projection stored exact is refused by the dry run" {
    try refused(error.UnexpectedTensor, .{ .exact = "model.layers.0.linear_attn.in_proj_z.weight" });
    try refused(error.UnexpectedTensor, .{ .exact = "model.layers.1.mlp.down_proj.weight" });
}

test "FITQ contract: exact and rotated embeddings are refused, unrotated plain8 rows still admitted" {
    try refused(error.UnexpectedTensor, .{ .embed = .exact });
    try refused(error.UnexpectedTensor, .{ .embed = .rotated });
    try refused(error.UnexpectedTensor, .{ .embed = .short });
    var f: Folder = try .init(.{ .embed = .plain8 });
    defer f.deinit();
    try t.expectEqual(whole_bytes, try f.measure());
}

test "FITQ contract: FITQ 2.0 manifest, plain8, and packed records are explicitly refused at Qwen3.5 CUDA boundaries" {
    const storage = @import("cuda_fitq_storage.zig");
    const contract = @import("cuda_fitq_contract.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
    try tmp.dir.writeFile(t.io, .{ .sub_path = core.fitq.v2.manifest_filename, .data = "{}" });
    try t.expectError(error.UnsupportedFitqVersion, geometry.Geometry.read(t.allocator, t.io, dir));

    var ck = try core.checkpoint.fitq_model.open(t.allocator, t.io, "zig/tests/fixtures/fitq2_golden/mixed16");
    defer ck.close();
    const index = ck.fitq orelse return error.TestUnexpectedResult;
    try t.expect(index.isFitq2());
    const p8 = index.find("m.plain8") orelse return error.TestUnexpectedResult;
    const fq4 = index.find("m.fq4") orelse return error.TestUnexpectedResult;
    try t.expectError(error.UnsupportedFitqVersion, storage.recordCode(p8));
    try t.expectError(error.UnsupportedFitqVersion, storage.recordCode(fq4));
    try t.expectError(error.UnsupportedFitqVersion, storage.Plan.of(index, 16, 1));
    const single_p8 = [_]core.fitq.Record{p8.*};
    try t.expectError(error.UnsupportedFitqVersion, storage.Plan.of(.{ .records = &single_p8 }, 16, 1));
    try t.expectError(error.UnsupportedFitqVersion, contract.projection(index, "m.plain8", 16, 16));
    try t.expectError(error.UnsupportedFitqVersion, contract.projection(index, "m.fq4", 32, 32));
    try t.expectError(error.UnsupportedFitqVersion, contract.projection(.{ .records = &single_p8 }, "m.plain8", 16, 16));
    try t.expectError(error.UnsupportedFitqVersion, contract.embedding(p8, 16, 16));
    try t.expectError(error.UnsupportedFitqVersion, contract.embedding(fq4, 32, 32));
}
