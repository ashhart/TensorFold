//! Day-0 transformer configs: valid geometries parse field for field, and each malformation has its own error.
const std = @import("std");
const t = std.testing;
const flux = @import("flux3_klein.zig");
const geo = @import("geometry.zig");
const qwen = @import("qwen_image_2_1.zig");
const dt = @import("dtype.zig");

pub const flux_sample =
    \\{"_class_name": "Flux3Transformer2DModel", "_diffusers_version": "0.38.0", "attention_head_dim": 128,
    \\ "axes_dims_rope": [32, 32, 32, 32], "eps": 1e-06, "guidance_embeds": false, "in_channels": 128,
    \\ "joint_attention_dim": 7680, "mlp_ratio": 3.0, "num_attention_heads": 24, "num_layers": 5,
    \\ "num_single_layers": 20, "out_channels": null, "patch_size": 1, "rope_theta": 2000, "timestep_guidance_channels": 256}
;

pub const qwen_sample =
    \\{"_class_name": "QwenImage21Transformer2DModel", "attention_head_dim": 128, "axes_dims_rope": [16, 56, 56],
    \\ "causal_condition": true, "context_in_dim": 4096, "eps": 1e-06, "in_channels": 64, "mlp_ratio": 3,
    \\ "num_attention_heads": 32, "num_layers": 32, "out_channels": 64, "patch_size": 1}
;

/// `sample` with exactly one occurrence of `from` replaced; a replacement that matches nothing fails the test.
pub fn edited(a: std.mem.Allocator, sample: []const u8, from: []const u8, to: []const u8) ![]u8 {
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, sample, from));
    return std.mem.replaceOwned(u8, a, sample, from, to);
}

const Case = struct { from: []const u8, to: []const u8, err: anyerror };

fn refuses(comptime parse: anytype, sample: []const u8, cases: []const Case) !void {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    for (cases) |c| {
        const text = try edited(arena.allocator(), sample, c.from, c.to);
        if (parse(t.allocator, text)) |_| {
            std.debug.print("accepted: {s} -> {s}\n", .{ c.from, c.to });
            return error.TestUnexpectedResult;
        } else |e| if (e != c.err) {
            std.debug.print("{s} -> {s}: {s}, want {s}\n", .{ c.from, c.to, @errorName(e), @errorName(c.err) });
            return error.TestUnexpectedError;
        }
    }
}

test "Day-0 FLUX.3 [klein]: a well-formed config parses field for field" {
    const g = try flux.parse(t.allocator, flux_sample);
    try t.expectEqual(@as(u32, 5), g.double_layers);
    try t.expectEqual(@as(u32, 20), g.single_layers);
    try t.expectEqual(@as(u32, 24), g.heads);
    try t.expectEqual(@as(u32, 128), g.head_dim);
    try t.expectEqual(@as(u32, 3072), g.hidden);
    try t.expectEqual(@as(u32, 9216), g.mlp_width);
    try t.expectEqual(@as(u32, 128), g.in_channels);
    try t.expectEqual(@as(u32, 128), g.out_channels);
    try t.expectEqual(@as(u32, 1), g.patch);
    try t.expectEqual(@as(u32, 7680), g.context);
    try t.expectEqual(@as(u32, 256), g.time_dim);
    try t.expectEqualSlices(u32, &.{ 32, 32, 32, 32 }, g.rope());
    try t.expectEqual(@as(f64, 2000), g.theta);
    try t.expectEqual(@as(f64, 1e-6), g.eps);
    try t.expect(!g.guidance and g.dtype == null);
    try flux.validate(&g);
}

test "Day-0 FLUX.3 [klein]: optional keys take their defaults; declared dtype, guidance and channels are kept" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text = try edited(a, flux_sample, "\"patch_size\": 1, ", "");
    text = try edited(a, text, "\"eps\": 1e-06, ", "");
    text = try edited(a, text, "\"mlp_ratio\": 3.0, ", "");
    text = try edited(a, text, ", \"timestep_guidance_channels\": 256", "");
    text = try edited(a, text, "\"out_channels\": null", "\"out_channels\": 128, \"torch_dtype\": \"bfloat16\"");
    text = try edited(a, text, "\"guidance_embeds\": false", "\"guidance_embeds\": true");
    text = try edited(a, text, "[32, 32, 32, 32]", "[64, 64]");
    const g = try flux.parse(t.allocator, text);
    try t.expectEqual(@as(u32, 1), g.patch);
    try t.expectEqual(@as(f64, 1e-6), g.eps);
    try t.expectEqual(@as(u32, 9216), g.mlp_width);
    try t.expectEqual(@as(u32, 256), g.time_dim);
    try t.expectEqual(@as(u32, 128), g.out_channels);
    try t.expectEqual(@as(?dt.Dtype, .bf16), g.dtype);
    try t.expect(g.guidance);
    try t.expectEqualSlices(u32, &.{ 64, 64 }, g.rope());
    const single_only = try edited(a, flux_sample, "\"num_layers\": 5", "\"num_layers\": 0");
    try t.expectEqual(@as(u32, 0), (try flux.parse(t.allocator, single_only)).double_layers);
    const patched = try edited(a, flux_sample, "\"patch_size\": 1", "\"patch_size\": 2");
    try t.expectEqual(@as(u32, 2), (try flux.parse(t.allocator, patched)).patch);
}

test "Day-0 FLUX.3 [klein]: each malformed field, dimension or type is refused by its own error" {
    try refuses(flux.parse, flux_sample, &.{
        .{ .from = "Flux3Transformer2DModel", .to = "Flux2Transformer2DModel", .err = error.NotFlux3Klein },
        .{ .from = "Flux3Transformer2DModel", .to = "flux3transformer2dmodel", .err = error.NotFlux3Klein },
        .{ .from = "\"_class_name\": \"Flux3Transformer2DModel\", ", .to = "", .err = error.BadConfig },
        .{ .from = "\"_class_name\": \"Flux3Transformer2DModel\"", .to = "\"_class_name\": 3", .err = error.BadConfig },
        .{ .from = "\"num_attention_heads\": 24", .to = "\"num_attention_heads\": 0", .err = error.BadField },
        .{ .from = "\"num_attention_heads\": 24", .to = "\"num_attention_heads\": 24.0", .err = error.BadField },
        .{ .from = "\"num_attention_heads\": 24", .to = "\"num_attention_heads\": \"24\"", .err = error.BadField },
        .{ .from = "\"num_attention_heads\": 24", .to = "\"num_attention_heads\": -24", .err = error.BadField },
        .{ .from = "\"num_attention_heads\": 24", .to = "\"num_attention_heads\": 257", .err = error.BadField },
        .{ .from = "\"num_attention_heads\": 24, ", .to = "", .err = error.MissingField },
        .{ .from = "\"attention_head_dim\": 128", .to = "\"attention_head_dim\": 130", .err = error.RopeMismatch },
        .{ .from = "\"attention_head_dim\": 128", .to = "\"attention_head_dim\": 1", .err = error.BadField },
        .{ .from = "[32, 32, 32, 32]", .to = "[32, 32, 32, 30]", .err = error.RopeMismatch },
        .{ .from = "[32, 32, 32, 32]", .to = "[33, 31, 32, 32]", .err = error.RopeMismatch },
        .{ .from = "[32, 32, 32, 32]", .to = "[]", .err = error.BadField },
        .{ .from = "[32, 32, 32, 32]", .to = "[32, 32, 32, 16, 16]", .err = error.BadField },
        .{ .from = "[32, 32, 32, 32]", .to = "[32, 32, 32, 0]", .err = error.BadField },
        .{ .from = "[32, 32, 32, 32]", .to = "128", .err = error.BadField },
        .{ .from = "\"in_channels\": 128", .to = "\"in_channels\": 0", .err = error.BadField },
        .{ .from = "\"in_channels\": 128", .to = "\"in_channels\": 4097", .err = error.BadField },
        .{ .from = "\"out_channels\": null", .to = "\"out_channels\": 64", .err = error.ChannelMismatch },
        .{ .from = "\"patch_size\": 1", .to = "\"patch_size\": 3", .err = error.PatchMismatch },
        .{ .from = "\"patch_size\": 1", .to = "\"patch_size\": 0", .err = error.BadField },
        .{ .from = "\"patch_size\": 1", .to = "\"patch_size\": 9", .err = error.BadField },
        .{ .from = "\"joint_attention_dim\": 7680, ", .to = "", .err = error.MissingField },
        .{ .from = "\"joint_attention_dim\": 7680", .to = "\"joint_attention_dim\": 0", .err = error.BadField },
        .{ .from = "\"mlp_ratio\": 3.0", .to = "\"mlp_ratio\": 0", .err = error.BadField },
        .{ .from = "\"mlp_ratio\": 3.0", .to = "\"mlp_ratio\": 2.9999", .err = error.MlpNotWhole },
        .{ .from = "\"mlp_ratio\": 3.0", .to = "\"mlp_ratio\": \"3\"", .err = error.BadField },
        .{ .from = "\"mlp_ratio\": 3.0", .to = "\"mlp_ratio\": 17", .err = error.BadField },
        .{ .from = "\"timestep_guidance_channels\": 256", .to = "\"timestep_guidance_channels\": 255", .err = error.OddTimeDim },
        .{ .from = "\"timestep_guidance_channels\": 256", .to = "\"timestep_guidance_channels\": 0", .err = error.BadField },
        .{ .from = ", \"rope_theta\": 2000", .to = "", .err = error.MissingField },
        .{ .from = "\"rope_theta\": 2000", .to = "\"rope_theta\": -1", .err = error.BadField },
        .{ .from = "\"rope_theta\": 2000", .to = "\"rope_theta\": 0", .err = error.BadField },
        .{ .from = "\"eps\": 1e-06", .to = "\"eps\": 0", .err = error.BadField },
        .{ .from = "\"eps\": 1e-06", .to = "\"eps\": 0.5", .err = error.BadField },
        .{ .from = "\"guidance_embeds\": false", .to = "\"guidance_embeds\": \"no\"", .err = error.BadField },
        .{ .from = "\"guidance_embeds\": false", .to = "\"guidance_embeds\": false, \"torch_dtype\": \"float8_e4m3fn\"", .err = error.UnsupportedDtype },
        .{ .from = "\"guidance_embeds\": false", .to = "\"guidance_embeds\": false, \"torch_dtype\": 16", .err = error.BadField },
        .{ .from = "\"num_layers\": 5", .to = "\"num_layers\": 257", .err = error.BadField },
        .{ .from = "{\"_class_name\"", .to = "[{\"_class_name\"", .err = error.BadConfig },
        .{ .from = "\"timestep_guidance_channels\": 256}", .to = "\"timestep_guidance_channels\": 256", .err = error.BadConfig },
    });
}

test "Day-0 FLUX.3 [klein]: no blocks, over-wide heads and hand-built mismatches are refused" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var none = try edited(a, flux_sample, "\"num_layers\": 5", "\"num_layers\": 0");
    none = try edited(a, none, "\"num_single_layers\": 20", "\"num_single_layers\": 0");
    try t.expectError(error.NoLayers, flux.parse(t.allocator, none));
    var wide = try edited(a, flux_sample, "\"num_attention_heads\": 24", "\"num_attention_heads\": 256");
    wide = try edited(a, wide, "\"attention_head_dim\": 128", "\"attention_head_dim\": 512");
    try t.expectError(error.WidthTooLarge, flux.parse(t.allocator, wide));
    var g = try flux.parse(t.allocator, flux_sample);
    g.hidden += 1;
    try t.expectError(error.WidthMismatch, flux.validate(&g));
    g = try flux.parse(t.allocator, flux_sample);
    g.axes_len = 0;
    try t.expectError(error.RopeMismatch, flux.validate(&g));
    g = try flux.parse(t.allocator, flux_sample);
    g.theta = std.math.nan(f64);
    try t.expectError(error.BadField, flux.validate(&g));
}

test "Day-0 FLUX.3 [klein]: image sizes map to latent grids; empty, unaligned and overflowing sizes do not" {
    const g = try flux.parse(t.allocator, flux_sample);
    const grid = try g.grid(1024, 768);
    try t.expectEqual(@as(u32, 48), grid.rows);
    try t.expectEqual(@as(u32, 64), grid.columns);
    for ([_][2]usize{ .{ 0, 1024 }, .{ 1024, 0 }, .{ 1000, 1024 }, .{ 1024, 1020 } }) |wh|
        try t.expectError(error.BadImageSize, g.grid(wh[0], wh[1]));
    try t.expectError(error.ImageTooLarge, g.grid(1 << 20, 1 << 20));
    try t.expectError(error.ImageTooLarge, g.grid(std.math.maxInt(usize) - 15, 16));
}

test "Day-0 Qwen-Image-2.1: the released config parses to the released geometry" {
    const g = try qwen.parse(t.allocator, qwen_sample);
    try t.expect(std.meta.eql(g, qwen.released));
    try t.expect(qwen.isReleased(&g));
    try qwen.validate(&g);
    const grid = try g.grid(1344, 768);
    try t.expectEqual(@as(u32, 48), grid.rows);
    try t.expectEqual(@as(u32, 84), grid.columns);
}

test "Day-0 Qwen-Image-2.1: other well-formed geometries parse but are not the released one" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const deeper = try qwen.parse(t.allocator, try edited(a, qwen_sample, "\"num_layers\": 32", "\"num_layers\": 40"));
    try t.expectEqual(@as(u32, 40), deeper.layers);
    try t.expect(!qwen.isReleased(&deeper));
    var narrow_text = try edited(a, qwen_sample, "\"attention_head_dim\": 128", "\"attention_head_dim\": 64");
    narrow_text = try edited(a, narrow_text, "[16, 56, 56]", "[8, 28, 28]");
    const narrow = try qwen.parse(t.allocator, narrow_text);
    try t.expectEqual(@as(u32, 2048), narrow.hidden);
    try t.expectEqual(@as(u32, 6144), narrow.mlp_width);
    try t.expect(!qwen.isReleased(&narrow));
    const typed = try qwen.parse(t.allocator, try edited(a, qwen_sample, "\"patch_size\": 1", "\"patch_size\": 1, \"torch_dtype\": \"torch.bfloat16\""));
    try t.expectEqual(@as(?dt.Dtype, .bf16), typed.dtype);
    try t.expect(qwen.isReleased(&typed));
    const acausal = try qwen.parse(t.allocator, try edited(a, qwen_sample, "\"causal_condition\": true", "\"causal_condition\": false"));
    try t.expect(!acausal.causal and !qwen.isReleased(&acausal));
    const implied = try qwen.parse(t.allocator, try edited(a, qwen_sample, "\"out_channels\": 64, ", ""));
    try t.expect(qwen.isReleased(&implied));
}

test "Day-0 Qwen-Image-2.1: each malformed field, dimension or type is refused by its own error" {
    try refuses(qwen.parse, qwen_sample, &.{
        .{ .from = "QwenImage21Transformer2DModel", .to = "QwenImageTransformer2DModel", .err = error.NotQwenImage21 },
        .{ .from = "QwenImage21Transformer2DModel", .to = "Flux3Transformer2DModel", .err = error.NotQwenImage21 },
        .{ .from = "[16, 56, 56]", .to = "[16, 56, 54]", .err = error.RopeMismatch },
        .{ .from = "[16, 56, 56]", .to = "[16, 112]", .err = error.RopeMismatch },
        .{ .from = "[16, 56, 56]", .to = "[16, 56, 56, 0]", .err = error.BadField },
        .{ .from = "[16, 56, 56]", .to = "[15, 57, 56]", .err = error.RopeMismatch },
        .{ .from = "\"causal_condition\": true, ", .to = "", .err = error.MissingField },
        .{ .from = "\"causal_condition\": true", .to = "\"causal_condition\": \"true\"", .err = error.BadField },
        .{ .from = "\"eps\": 1e-06", .to = "\"eps\": null", .err = error.BadField },
        .{ .from = "\"eps\": 1e-06, ", .to = "", .err = error.MissingField },
        .{ .from = "\"mlp_ratio\": 3", .to = "\"mlp_ratio\": 3.5", .err = error.BadField },
        .{ .from = "\"mlp_ratio\": 3", .to = "\"mlp_ratio\": 0", .err = error.BadField },
        .{ .from = "\"patch_size\": 1", .to = "\"patch_size\": 3", .err = error.PatchMismatch },
        .{ .from = "\"patch_size\": 1", .to = "\"patch_size\": 0", .err = error.BadField },
        .{ .from = "\"out_channels\": 64", .to = "\"out_channels\": 32", .err = error.ChannelMismatch },
        .{ .from = "\"context_in_dim\": 4096", .to = "\"context_in_dim\": 0", .err = error.BadField },
        .{ .from = "\"context_in_dim\": 4096", .to = "\"context_in_dim\": 65537", .err = error.BadField },
        .{ .from = "\"num_layers\": 32", .to = "\"num_layers\": 0", .err = error.BadField },
        .{ .from = "\"num_attention_heads\": 32", .to = "\"num_attention_heads\": 300", .err = error.BadField },
        .{ .from = "\"in_channels\": 64", .to = "\"in_channels\": 64.5", .err = error.BadField },
        .{ .from = "\"patch_size\": 1", .to = "\"patch_size\": 1, \"torch_dtype\": \"int8\"", .err = error.UnsupportedDtype },
        .{ .from = "\"patch_size\": 1}", .to = "\"patch_size\": 1", .err = error.BadConfig },
    });
}

test "Day-0 Qwen-Image-2.1: image sizes and hand-built mismatches" {
    const g = try qwen.parse(t.allocator, qwen_sample);
    for ([_][2]usize{ .{ 0, 768 }, .{ 1344, 0 }, .{ 1000, 768 }, .{ 1344, 760 } }) |wh|
        try t.expectError(error.BadImageSize, g.grid(wh[0], wh[1]));
    try t.expectError(error.ImageTooLarge, g.grid(1 << 20, 1 << 20));
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var wide = try edited(arena.allocator(), qwen_sample, "\"num_attention_heads\": 32", "\"num_attention_heads\": 256");
    wide = try edited(arena.allocator(), wide, "\"attention_head_dim\": 128", "\"attention_head_dim\": 512");
    try t.expectError(error.WidthTooLarge, qwen.parse(t.allocator, wide));
    var bad = g;
    bad.mlp_width += 1;
    try t.expectError(error.MlpNotWhole, qwen.validate(&bad));
    bad = g;
    bad.layers = 0;
    try t.expectError(error.NoLayers, qwen.validate(&bad));
    bad = g;
    bad.eps = std.math.inf(f64);
    try t.expectError(error.BadField, qwen.validate(&bad));
}

test "Day-0 hand-built geometries: patch and layer scalars are refused by name before any arithmetic" {
    const q = try qwen.parse(t.allocator, qwen_sample);
    const fl = try flux.parse(t.allocator, flux_sample);
    for ([_]u32{ 1, 2, 8 }) |p| {
        var good = q;
        good.patch = p;
        try qwen.validate(&good);
        var fine = fl;
        fine.patch = p;
        try flux.validate(&fine);
    }
    // 0 divides by zero, 9 is past the parser's bound and 2^16 squared overflows u32
    for ([_]u32{ 0, 9, 1 << 16, std.math.maxInt(u32) }) |p| {
        var bad = q;
        bad.patch = p;
        try t.expectError(error.BadPatch, qwen.validate(&bad));
        var off = fl;
        off.patch = p;
        try t.expectError(error.BadPatch, flux.validate(&off));
    }
    var most = fl;
    most.double_layers = 256;
    most.single_layers = 256;
    try flux.validate(&most);
    for ([_][2]u32{ .{ std.math.maxInt(u32), 1 }, .{ 1, std.math.maxInt(u32) }, .{ 257, 0 }, .{ 0, 257 } }) |ds| {
        var deep = fl;
        deep.double_layers = ds[0];
        deep.single_layers = ds[1];
        try t.expectError(error.TooManyLayers, flux.validate(&deep));
    }
}

test "Day-0 FLUX.3 [klein]: hand-built mlp_width enforces bounds before grid arithmetic" {
    const fl = try flux.parse(t.allocator, flux_sample);
    const max_mlp: u32 = geo.max_mlp_width;
    for ([_]u32{ 1, fl.mlp_width, max_mlp }) |w| {
        var ok = fl;
        ok.mlp_width = w;
        try flux.validate(&ok);
        try t.expectEqual(geo.Grid{ .rows = 1, .columns = 1 }, try ok.grid(16, 16));
    }
    for ([_]u32{ 0, max_mlp + 1, std.math.maxInt(u32) }) |w| {
        var bad = fl;
        bad.mlp_width = w;
        try t.expectError(error.MlpNotWhole, flux.validate(&bad));
    }
    for ([_]u32{ (std.math.maxInt(u32) / 2) + 1, std.math.maxInt(u32) }) |w| {
        var huge = fl;
        huge.mlp_width = w;
        try t.expectError(error.ImageTooLarge, huge.grid(16, 16));
    }
}
