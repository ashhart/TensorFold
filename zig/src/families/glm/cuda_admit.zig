//! GLM's CUDA admission from config.json: TFQ by its files, EXL3 and FITQ 2.0 by their blocks, the rest ModelOpt.
const std = @import("std");
const core = @import("core");
const cfg = @import("config.zig");
const exl3 = @import("cuda_exl3.zig");
const formats = @import("cuda_formats.zig");
const v2 = core.fitq.v2;

/// The FITQ release whose records cuda_fitq_load reads; config.json's `version` names it.
pub const fitq_version = "2.0";

/// Whether the engine reads this checkpoint; `is_tfq` from cuda_tfq3.isTfq3 (its tables, not config.json).
pub fn admit(gpa: std.mem.Allocator, config_json: []const u8, is_tfq: bool, why: *core.modelopt.Why) !void {
    if (is_tfq or plain(gpa, config_json)) return;
    if (isFitq(gpa, config_json)) return fitqBlock(gpa, config_json, why);
    return if (exl3.isExl3(gpa, config_json)) exl3.admit(gpa, config_json, why) else formats.admit(gpa, config_json, why);
}

/// `admit`, then a FITQ checkpoint's fitq_manifest.json in `dir`: present, a regular file, no model.fitq beside it.
pub fn admitIn(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, config_json: []const u8, is_tfq: bool, why: *core.modelopt.Why) !void {
    try admit(gpa, config_json, is_tfq, why);
    if (is_tfq or !isFitq(gpa, config_json)) return;
    const found = v2.isDir(io, dir) catch |e| {
        why.set("{s}: {t}", .{ v2.manifest_filename, e });
        return e;
    };
    if (found) return;
    why.set("config.json declares FITQ {s}, but the folder has no {s}", .{ fitq_version, v2.manifest_filename });
    return error.MissingManifest;
}

/// Whether config.json's quantization block is FITQ's, as config_dsa reads it (top level, else text_config's).
pub fn isFitq(gpa: std.mem.Allocator, config_json: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object and cfg.isFitq(cfg.quantBlock(parsed.value.object));
}

/// Whether the experts read config.json's ModelOpt recipes: not for TFQ, EXL3, FITQ or GLM-5.4's own releases.
pub fn modelOpt(gpa: std.mem.Allocator, config_json: []const u8, is_tfq: bool) bool {
    return !(is_tfq or exl3.isExl3(gpa, config_json) or isFitq(gpa, config_json) or plain(gpa, config_json));
}

/// FITQ's block: `version` "2.0", and core's check of its manifest name and tile order; else refused by name.
fn fitqBlock(gpa: std.mem.Allocator, config_json: []const u8, why: *core.modelopt.Why) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, config_json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedQuant;
    const q = cfg.quantBlock(parsed.value.object) orelse return error.UnsupportedQuant;
    const v = q.get("version") orelse .null;
    if (v != .string or !std.mem.eql(u8, v.string, fitq_version)) {
        why.set("FITQ version {s}: this engine reads FITQ {s} checkpoints", .{ if (v == .string) v.string else if (v == .null) "missing" else "not a string", fitq_version });
        return error.UnsupportedQuant;
    }
    var fw: core.fitq.Why = .{};
    v2.checkConfigObject(parsed.value.object, &fw) catch |e| {
        why.set("FITQ {s}: {s}", .{ fitq_version, fw.text() });
        return e;
    };
}

/// GLM-5.4's own releases: a glm_loop config that names no quantization anywhere, or MXFP8 as zai-org writes it.
pub fn plain(gpa: std.mem.Allocator, config_json: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const root = parsed.value.object;
    const t = root.get("model_type") orelse return false;
    if (t != .string or !std.mem.eql(u8, t.string, @import("config_loop.zig").model_type)) return false;
    const text = root.get("text_config") orelse return false;
    if (text != .object or text.object.contains("quantization_config")) return false;
    return releasedMxfp8(root.get("quantization_config") orelse return true);
}

/// `quantization_config` as zai-org writes it: e4m3 codes, a ue8m0 scale to every 1x32 block, the rest bf16.
fn releasedMxfp8(q: std.json.Value) bool {
    if (q != .object) return false;
    inline for (.{ .{ "quant_method", "mxfp8" }, .{ "fmt", "e4m3" }, .{ "scale_fmt", "ue8m0" } }) |w| {
        const v = q.object.get(w[0]) orelse return false;
        if (v != .string or !std.mem.eql(u8, v.string, w[1])) return false;
    }
    const b = q.object.get("weight_block_size") orelse return false;
    if (b != .array or b.array.items.len != 2) return false;
    for (b.array.items, [_]i64{ 1, 32 }) |v, want| if (v != .integer or v.integer != want) return false;
    return true;
}

/// Refuses a release whose own routed experts would load, in `layers` body layers: no kernel reads them as stored.
pub fn experts(gpa: std.mem.Allocator, config_json: []const u8, c: *const cfg.Config, layers: usize, tfq6: bool) !void {
    if (!tfq6 and layers > c.dense_layers and plain(gpa, config_json)) return error.LoopFormat;
}

const testing = std.testing;

/// The block of zai-org/GLM-5.4 at e123c583d8, its module list cut.
const released = "\"quantization_config\": {\"activation_scheme\": \"dynamic\", \"fmt\": \"e4m3\", \"modules_to_not_convert\": [\"lm_head\"], \"quant_method\": \"mxfp8\", \"scale_fmt\": \"ue8m0\", \"weight_block_size\": [1, 32]}";

test "GLM-5.4 config: the bf16 and MXFP8 releases are admitted; another type's, or any other block, is not plain" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    try admit(gpa, @embedFile("glm54_config_fixture.json"), false, &why);
    try admit(gpa, "{\"model_type\": \"glm_loop\", \"text_config\": {}, " ++ released ++ "}", false, &why);
    for ([_][]const u8{
        "{\"model_type\": \"glm5_next\", \"text_config\": {}}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {}, \"quantization_config\": {\"quant_method\": \"mxfp8\"}}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {\"quantization_config\": {\"quant_method\": \"awq\"}}}",
        "{\"model_type\": \"glm_loop\"}",
        "{\"model_type\": \"glm5_next\", \"text_config\": {}, " ++ released ++ "}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {}, \"quantization_config\": {\"quant_method\": \"mxfp8\", \"fmt\": \"e4m3\", \"scale_fmt\": \"ue8m0\", \"weight_block_size\": [1, 16]}}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {}, \"quantization_config\": {\"quant_method\": \"mxfp8\", \"fmt\": \"e5m2\", \"scale_fmt\": \"ue8m0\", \"weight_block_size\": [1, 32]}}",
        "{\"model_type\": \"glm_loop\", \"text_config\": {}, \"quantization_config\": {\"quant_method\": \"mxfp8\", \"fmt\": \"e4m3\", \"scale_fmt\": \"bf16\", \"weight_block_size\": [1, 32]}}",
        "[]",
    }) |text| try testing.expect(!plain(gpa, text));
}

/// The quantization block of 0xSero/GLM-5.3-Flash-EXL3-Spark at 2642851741 (its other fields left out).
pub const spark_mul1 =
    \\{"model_type": "glm5_next", "quantization_config": {"quant_method": "exl3", "version": "1.4.4", "bits": 2.05,
    \\ "head_bits": 5, "out_scales": "always", "codebook": "mul1"}}
;

test "GLM EXL3: the CUDA checkpoints served on 2866350d5c are still admitted" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    const kept = [_][]const u8{
        // the Mia-AiLab pack: mcg routed experts, the rest bf16
        \\{"quantization_config": {"quant_method": "exl3", "bits": 4, "codebook": "mcg", "head_bits": 16}}
        ,
        // the 3.5 bpw routed-experts-only pack: an average, no "bits"
        \\{"quantization_config": {"quant_method": "exl3", "avg_bits": 3.5039, "codebook": "mcg", "head_bits": 16, "scope": "glm53_routed_experts_only"}}
        ,
        // GLM-5.3-Flash NVFP4 (ModelOpt), one GB10 and two
        \\{"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "config_groups":
        \\ {"g": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}}}
        ,
        // ModelOpt MIXED_PRECISION
        \\{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {
        \\ "model.language_model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4", "group_size": 16}}}}
    };
    for (kept) |text| try admit(gpa, text, false, &why);
    // TFQ-4.5bit: its tables decide, whatever config.json declares
    for (kept ++ [_][]const u8{ spark_mul1, "{}" }) |text| try admit(gpa, text, true, &why);
}

test "GLM EXL3: an all-EXL3 mul1 checkpoint is refused by name, before any weight is read" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    try testing.expectError(error.UnsupportedQuant, admit(gpa, spark_mul1, false, &why));
    try testing.expectEqualStrings(exl3.mul1_refusal, why.text());
    // a mul1 block under text_config is the same kind
    try testing.expectError(error.UnsupportedQuant, admit(gpa, "{\"text_config\": {\"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 4, \"codebook\": \"mul1\"}}}", false, &why));
    try testing.expectEqualStrings(exl3.mul1_refusal, why.text());
}

test "GLM-5.4 config: a release is refused by its routed experts, unless TFQ v6 holds them or no routed layer loads" {
    const gpa = testing.allocator;
    const bf16 = @embedFile("glm54_config_fixture.json");
    const mxfp8 = try std.mem.concat(gpa, u8, &.{ "{", released, ",", bf16[1..] });
    defer gpa.free(mxfp8);
    const c = try @import("config_dsa.zig").of(gpa, bf16);
    for ([_][]const u8{ bf16, mxfp8 }) |text| {
        for ([_]usize{ c.dense_layers + 1, c.layers }) |layers| {
            try testing.expectError(error.LoopFormat, experts(gpa, text, &c, layers, false));
            try experts(gpa, text, &c, layers, true);
        }
        try experts(gpa, text, &c, c.dense_layers, false); // TF_GLM_LAYERS stops before them
    }
    try experts(gpa, "{\"model_type\": \"glm_loop\", \"text_config\": {}, \"quantization_config\": {\"quant_method\": \"fitq\"}}", &c, c.layers, false);
}

/// A glm5_next FITQ 2.0 checkpoint's quantization block, as FITQ's published configs write it.
pub const fitq2_block =
    \\{"model_type": "glm5_next", "quantization_config": {"quant_method": "fitq", "version": "2.0",
    \\ "manifest": "fitq_manifest.json", "tile_order": "input_major"}}
;

test "GLM FITQ: a glm5_next FITQ 2.0 checkpoint is admitted by its block and manifest, not by ModelOpt's gate" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    try testing.expectError(error.NotModelOpt, formats.admit(gpa, fitq2_block, &why));
    try testing.expectError(error.NotModelOpt, @import("cuda_experts.zig").wantsBlock32(gpa, fitq2_block));
    try admit(gpa, fitq2_block, false, &why);
    try testing.expect(isFitq(gpa, fitq2_block) and !modelOpt(gpa, fitq2_block, false));
    const nested = "{\"text_config\": {\"quantization_config\": {\"quant_method\": \"fitq\", \"version\": \"2.0\", \"manifest\": \"fitq_manifest.json\"}}}";
    try admit(gpa, nested, false, &why);
    try testing.expect(!modelOpt(gpa, nested, false));
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", gpa);
    defer gpa.free(dir);
    try testing.expectError(error.MissingManifest, admitIn(gpa, testing.io, dir, fitq2_block, false, &why));
    try testing.expectEqualStrings("config.json declares FITQ 2.0, but the folder has no fitq_manifest.json", why.text());
    try tmp.dir.writeFile(testing.io, .{ .sub_path = v2.manifest_filename, .data = "{}" });
    try admitIn(gpa, testing.io, dir, fitq2_block, false, &why);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.fitq", .data = "" });
    try testing.expectError(error.AmbiguousFolder, admitIn(gpa, testing.io, dir, fitq2_block, false, &why));
    // TFQ's tables, and the other formats, read no manifest
    try admitIn(gpa, testing.io, "/nonexistent", fitq2_block, true, &why);
    try admitIn(gpa, testing.io, "/nonexistent", "{\"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 4, \"codebook\": \"mcg\"}}", false, &why);
    try testing.expect(modelOpt(gpa, "{\"quantization_config\": {\"quant_method\": \"modelopt\", \"quant_algo\": \"NVFP4\"}}", false));
    try testing.expect(!modelOpt(gpa, spark_mul1, false) and !modelOpt(gpa, "{}", true));
}

test "GLM FITQ: another version, manifest name or tile order is refused by name before the folder is read" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    const cases = [_]struct { from: []const u8, to: []const u8, err: anyerror, why: []const u8 }{
        .{ .from = "\"version\": \"2.0\"", .to = "\"version\": \"2.0-dev\"", .err = error.UnsupportedQuant, .why = "FITQ version 2.0-dev: this engine reads FITQ 2.0 checkpoints" },
        .{ .from = "\"version\": \"2.0\"", .to = "\"version\": \"1.0\"", .err = error.UnsupportedQuant, .why = "FITQ version 1.0: this engine reads FITQ 2.0 checkpoints" },
        .{ .from = "\"version\": \"2.0\"", .to = "\"version\": 2.0", .err = error.UnsupportedQuant, .why = "FITQ version not a string: this engine reads FITQ 2.0 checkpoints" },
        .{ .from = "\"version\": \"2.0\",", .to = "", .err = error.UnsupportedQuant, .why = "FITQ version missing: this engine reads FITQ 2.0 checkpoints" },
        .{ .from = "fitq_manifest.json", .to = "model.fitq", .err = error.BadQuantConfig, .why = "FITQ 2.0: config.json: bad quant_method or manifest" },
        .{ .from = "\"manifest\": \"fitq_manifest.json\", ", .to = "", .err = error.BadQuantConfig, .why = "FITQ 2.0: config.json: missing manifest" },
        .{ .from = "input_major", .to = "output_major", .err = error.BadQuantConfig, .why = "FITQ 2.0: config.json: tile_order != 'input_major'" },
    };
    for (cases) |x| {
        const text = try std.mem.replaceOwned(u8, gpa, fitq2_block, x.from, x.to);
        defer gpa.free(text);
        try testing.expect(!std.mem.eql(u8, text, fitq2_block));
        try testing.expectError(x.err, admitIn(gpa, testing.io, "/nonexistent", text, false, &why));
        try testing.expectEqualStrings(x.why, why.text());
    }
}

test "GLM FITQ: the CUDA engine admits by the folder and reads ModelOpt recipes only for ModelOpt checkpoints" {
    const src = @embedFile("cuda_engine.zig");
    try testing.expect(std.mem.indexOf(u8, src, "@import(\"cuda_admit.zig\").admitIn(gpa, io, checkpoint, text, is_tfq3, &why)") != null);
    try testing.expect(std.mem.indexOf(u8, src, "if (@import(\"cuda_admit.zig\").modelOpt(gpa, text, is_tfq3)) try @import(\"cuda_experts.zig\").wantsBlock32") != null);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "wantsBlock32("));
}

test "GLM FITQ: GLM-5.4's folder is admitted by the same block" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    const loop = try std.mem.replaceOwned(u8, gpa, fitq2_block, "glm5_next", @import("config_loop.zig").model_type);
    defer gpa.free(loop);
    try admit(gpa, loop, false, &why);
    try testing.expect(!modelOpt(gpa, loop, false));
}
