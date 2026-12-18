//! Base vs Instruct through Model.load's real pre-device admission, layout, weight selection and visit plan (no GPU).
const std = @import("std");
const builtin = @import("builtin");
const cfg = @import("../config.zig");
const names = @import("../names.zig");
const plan = @import("../plan.zig");
const admission = @import("admission.zig");
const ink2_tfq3 = @import("tfq3.zig");
const tfq5 = @import("tfq3_format").tfq5;
const st = @import("core").safetensors;
const flat = @import("../mini_base_test.zig").buildFlatBaseJson;
const t = std.testing;

const instruct_json = @embedFile("../fixtures/mini_config.json");
const nvfp4 = "\"quantization_config\": {\"quant_method\": \"modelopt\", \"quant_algo\": \"NVFP4\"},";
const affine = "\"quantization\": {\"mode\": \"affine\", \"bits\": 4, \"group_size\": 64},";
const visual = "model.visual.blocks.0.attn.qkv.weight";
const tower = "model.vision_tower.embeddings.patch_embedding.weight";

/// The release Instruct config with the Base EOS: the multimodal Base checkpoint's metadata.
fn baseEos(a: std.mem.Allocator) ![]u8 {
    return std.mem.replaceOwned(u8, a, instruct_json, "\"eos_token_id\": 200006,", "\"eos_token_id\": 199999,");
}

const Names = struct {
    a: std.mem.Allocator,
    list: std.ArrayList([]const u8) = .empty,

    pub fn put(n: *Names, name: []const u8, _: st.DType, _: []const u64) !void {
        try n.list.append(n.a, try n.a.dupe(u8, name));
    }
};

/// The tensor names config `c`'s checkpoint holds (names.zig's map), as the shard headers would list them.
fn checkpointNames(a: std.mem.Allocator, c: *const cfg.Config) ![]const []const u8 {
    var prec: [24]plan.Precision = undefined;
    for (&prec, 0..) |*p, i| p.* = if (i < 20) .nvfp4 else .mxfp8;
    var sink: Names = .{ .a = a };
    try names.all(c, &prec, .model, &sink);
    return sink.list.items;
}

/// A safetensors shard whose header lists `tensors`, each one BF16 element.
fn writeShard(a: std.mem.Allocator, dir: std.Io.Dir, sub: []const u8, tensors: []const []const u8) !void {
    var hdr: std.ArrayList(u8) = .empty;
    try hdr.append(a, '{');
    for (tensors, 0..) |n, i| {
        if (i > 0) try hdr.append(a, ',');
        const entry = "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[{d},{d}]}}";
        try hdr.print(a, entry, .{ n, 2 * i, 2 * i + 2 });
    }
    try hdr.append(a, '}');
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, hdr.items.len, .little);
    const data = try a.alloc(u8, 2 * tensors.len);
    @memset(data, 0);
    try dir.writeFile(t.io, .{ .sub_path = sub, .data = try std.mem.concat(a, u8, &.{ &len, hdr.items, data }) });
}

const Pack = struct {
    tmp: t.TmpDir,
    path: []const u8,

    fn init(a: std.mem.Allocator, config: []const u8, shards: []const []const []const u8) !Pack {
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
        for (shards, 0..) |tensors, i| {
            const name = try std.fmt.allocPrint(a, "model-{d:0>5}-of-{d:0>5}.safetensors", .{ i + 1, shards.len });
            try writeShard(a, tmp.dir, name, tensors);
        }
        return .{ .tmp = tmp, .path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path}) };
    }

    fn file(p: *Pack, a: std.mem.Allocator, sub: []const u8, words: []const u32) !void {
        const bytes = try a.alloc(u8, 4 * words.len);
        for (words, 0..) |w, i| std.mem.writeInt(u32, bytes[4 * i ..][0..4], w, .little);
        try p.tmp.dir.writeFile(t.io, .{ .sub_path = sub, .data = bytes });
    }
};

/// The text tensors the loader reads from every shard: st.parseHeaderPrefixes over the admitted prefixes, sorted.
fn selected(a: std.mem.Allocator, adm: *const admission.Admitted) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    for (adm.files) |path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(t.io, path, a, .limited(1 << 26));
        const hlen: usize = @intCast(std.mem.readInt(u64, bytes[0..8], .little));
        const prefixes = admission.selectedPrefixes(adm.config.quant);
        const header = try st.parseHeaderPrefixes(a, bytes[8..][0..hlen], bytes.len - 8 - hlen, prefixes);
        try out.appendSlice(a, header.keys());
    }
    std.mem.sort([]const u8, out.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.lt);
    return out.items;
}

/// Where `needle` sits in `src`; a missing line fails the test.
fn at(src: []const u8, needle: []const u8) !usize {
    return std.mem.indexOf(u8, src, needle) orelse error.TestUnexpectedResult;
}

/// Whether two admitted checkpoints run one engine path: layer formats, layer plan, visit plan and selected tensors.
fn samePath(a: std.mem.Allocator, x: *const admission.Admitted, y: *const admission.Admitted) !bool {
    if (!std.mem.eql(plan.Precision, &x.layout.precisions, &y.layout.precisions)) return false;
    const p = &x.layout.plan;
    const q = &y.layout.plan;
    if (p.n != q.n or p.n_visits != q.n_visits or p.final_sources != q.final_sources) return false;
    for (p.layers[0..p.n], q.layers[0..q.n]) |l, m| if (!std.meta.eql(l, m)) return false;
    for (p.visits[0..p.n_visits], q.visits[0..q.n_visits]) |v, w| if (!std.meta.eql(v, w)) return false;
    const sx = try selected(a, x);
    const sy = try selected(a, y);
    if (sx.len != sy.len) return false;
    for (sx, sy) |m, n| if (!std.mem.eql(u8, m, n)) return false;
    return true;
}

test "inkling2 mini base admission: no-vision NVFP4 and affine packs with image-tower headers are refused pre-device" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: cfg.Why = .{};
    const nv_json = try flat(a, "inkling2_loop_text", "\"eos_token_id\": 199999,", "", nvfp4);
    const af_json = try flat(a, "inkling2_loop", "\"eos_token_id\": [199999],", "\"vision_config\": null,", affine);
    const text = try checkpointNames(a, &try cfg.parse(a, nv_json, &why));
    const af_text = [_][]const u8{ "model.language_model.embed_tokens.weight", "lm_head.weight" };
    const Case = struct { config: []const u8, text: []const []const u8 };
    for ([_]Case{ .{ .config = nv_json, .text = text }, .{ .config = af_json, .text = &af_text } }) |case| {
        var ok = try Pack.init(a, case.config, &.{case.text});
        defer ok.tmp.cleanup();
        var adm = try admission.admitDir(t.allocator, t.io, ok.path);
        defer adm.deinit(t.allocator);
        try t.expect(!adm.config.has_vision);
        try t.expectEqual(cfg.Variant.base, adm.config.variant);
        for ([_][]const u8{ visual, tower }) |extra| {
            var bad = try Pack.init(a, case.config, &.{ case.text, &.{extra} });
            defer bad.tmp.cleanup();
            try t.expectError(error.UnexpectedVisionWeights, admission.admitDir(t.allocator, t.io, bad.path));
        }
    }
    const instruct = try cfg.parse(a, instruct_json, &why);
    const with_vision = try checkpointNames(a, &instruct);
    try t.expect(with_vision.len > text.len);
    const vlm_base = try baseEos(a);
    for ([_][]const u8{ instruct_json, vlm_base }) |config| {
        var mm = try Pack.init(a, config, &.{ with_vision, &.{tower} });
        defer mm.tmp.cleanup();
        var adm = try admission.admitDir(t.allocator, t.io, mm.path);
        defer adm.deinit(t.allocator);
        try t.expect(adm.config.has_vision);
    }
    const opener = @embedFile("../../../native/inkling2.zig");
    const admit_at = try at(opener, "admission.zig\").admitDir(gpa, io, o.dir)");
    try t.expect(admit_at < try at(opener, "visionAdmissionRefusal(&admitted.config, o.vision != null)"));
    try t.expect(admit_at < try at(opener, "mtl.objc.Pool.push()"));
    try t.expect(admit_at < try at(opener, "Model.load(gpa, io, o.dir)"));
}

test "inkling2 mini base admission: the layout mirror and prefixes are bound to Model.load's pinned source" {
    const src = @embedFile("model.zig");
    const lines = [_][]const u8{
        "try admitConfig(&m.config);",
        "if (m.config.quant != .mlx_affine4 and tfq5_store.hasMoeLayer(gpa, io, dir, i)) {",
        "} else if (m.config.quant != .mlx_affine4 and ink2_tfq3.hasLayer(dir, i)) {",
        "if (!has_tables and !has_tables4) return error.MissingTfq3Tables;",
        "p.* = if (i < 20) .nvfp4 else .mxfp8;",
        "m.weight_plan = try layer_plan.build(&m.config.text, &precisions);",
        "if (m.weight_plan.n_visits != 48) return error.UnsupportedInkling2Loop;",
        "addFileSplitPrefixes(m.device, path, \"\", &.{ \"" ++ admission.affine_prefixes[0] ++ "\", \"" ++
            admission.affine_prefixes[1] ++ "\" }, null);",
        "addFileSelected(m.device, path, \"\", \"" ++ admission.text_prefix ++ "\");",
        "m.device = try mtl.Device.init();",
    };
    for (lines) |line| {
        const found = std.mem.indexOf(u8, src, line) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(?usize, null), std.mem.indexOfPos(u8, src, found + 1, line));
    }
    const device_at = std.mem.indexOf(u8, src, lines[lines.len - 1]).?;
    try t.expect(std.mem.indexOf(u8, src, lines[0]).? < device_at);
    try t.expect(device_at < std.mem.indexOf(u8, src, lines[1]).?);
}

test "inkling2 mini base parity: Base and Instruct share production admission, layout, weight selection and visits" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: cfg.Why = .{};
    const instruct = try cfg.parse(a, instruct_json, &why);
    const with_vision = try checkpointNames(a, &instruct);
    const vlm_base = try baseEos(a);
    const text_base = try flat(a, "inkling2_loop_text", "\"eos_token_id\": 199999,", "", nvfp4);
    const text = try checkpointNames(a, &try cfg.parse(a, text_base, &why));
    var pi = try Pack.init(a, instruct_json, &.{with_vision});
    defer pi.tmp.cleanup();
    var pv = try Pack.init(a, vlm_base, &.{with_vision});
    defer pv.tmp.cleanup();
    var pt = try Pack.init(a, text_base, &.{ text[0 .. text.len / 2], text[text.len / 2 ..] });
    defer pt.tmp.cleanup();
    var inst = try admission.admitDir(t.allocator, t.io, pi.path);
    defer inst.deinit(t.allocator);
    var vlm = try admission.admitDir(t.allocator, t.io, pv.path);
    defer vlm.deinit(t.allocator);
    var base = try admission.admitDir(t.allocator, t.io, pt.path);
    defer base.deinit(t.allocator);

    try t.expectEqual(cfg.Variant.instruct, inst.config.variant);
    try t.expectEqual(cfg.Variant.base, vlm.config.variant);
    try t.expectEqual(cfg.Variant.base, base.config.variant);
    try t.expect(std.meta.eql(inst.config.text, base.config.text));
    try t.expect(std.meta.eql(inst.config.text, vlm.config.text));
    try t.expectEqual(@as(u32, 48), base.layout.plan.n_visits);
    for (base.layout.precisions, 0..) |p, i| try t.expectEqual(if (i < 20) plan.Precision.nvfp4 else .mxfp8, p);
    try t.expect(try samePath(a, &inst, &vlm));
    try t.expect(try samePath(a, &inst, &base));
    const picked = try selected(a, &base);
    try t.expectEqual(text.len, picked.len);
    for (picked) |n| try t.expect(std.mem.startsWith(u8, n, admission.text_prefix));

    try pt.file(a, "layer_07.tffpw", &.{ ink2_tfq3.magic_layer, ink2_tfq3.format_version, 0, 1 });
    if (builtin.os.tag == .windows) { // TFQ3 packs load only on Metal: Windows never reads a TFQ3 header
        try pt.file(a, "pw_v3_tables.bin", &.{ ink2_tfq3.magic_tables, ink2_tfq3.format_version });
        try t.expect(!ink2_tfq3.hasLayer(pt.path, 7) and !ink2_tfq3.hasTables(pt.path));
    } else {
        try t.expectError(error.MissingTfq3Tables, admission.admitDir(t.allocator, t.io, pt.path));
        try pt.file(a, "pw_v3_tables.bin", &.{ ink2_tfq3.magic_tables, ink2_tfq3.format_version });
        var tfq3_base = try admission.admitDir(t.allocator, t.io, pt.path);
        defer tfq3_base.deinit(t.allocator);
        try t.expectEqual(plan.Precision.tfq3, tfq3_base.layout.plan.at(7).precision);
        try t.expect(!try samePath(a, &inst, &tfq3_base));
    }
    try pt.tmp.dir.deleteFile(t.io, "layer_07.tffpw");
    try pt.file(a, "moe_L03.tffp5", &.{ tfq5.magic_tfp5, tfq5.format_version, 1, 0 });
    var tfq5_base = try admission.admitDir(t.allocator, t.io, pt.path);
    defer tfq5_base.deinit(t.allocator);
    try t.expectEqual(plan.Precision.tfq5, tfq5_base.layout.precisions[3]);
    try t.expect(!try samePath(a, &inst, &tfq5_base));
    try pt.tmp.dir.deleteFile(t.io, "moe_L03.tffp5");

    var affine_base = base;
    affine_base.config.quant = .mlx_affine4;
    try t.expectEqual(@as(usize, 0), (try selected(a, &affine_base)).len);
    try t.expect(!try samePath(a, &inst, &affine_base));

    var shifted = base;
    shifted.config.text.loop.?.core_start = 0;
    shifted.config.text.loop.?.core_end = 12;
    try t.expectError(error.UnsupportedInkling2Loop, admission.admitConfig(&shifted.config));
    shifted.layout = try admission.layout(t.allocator, t.io, pt.path, &shifted.config);
    try t.expectEqual(@as(u32, 48), shifted.layout.plan.n_visits);
    try t.expect(!try samePath(a, &inst, &shifted));
    var two = base.config;
    two.text.loop.?.passes = 2;
    try t.expectError(error.UnsupportedInkling2Loop, admission.layout(t.allocator, t.io, pt.path, &two));
}

test {
    _ = @import("tfq6_admission_test.zig");
}
