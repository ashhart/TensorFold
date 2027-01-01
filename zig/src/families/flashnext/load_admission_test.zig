//! Load admission reads config and index fixtures without any device or checkpoint payload.
const std = @import("std");
const admission = @import("load_admission.zig");
const config = @import("config.zig");
const shape = @import("flashnext_memory").shape;
const a = std.testing.allocator;
const io = std.testing.io;
const checked_config = @embedFile("fixtures/config.json");
const checked_index = @embedFile("fixtures/index.json");
const index_zig = @import("index.zig");
const q35_config = @embedFile("fixtures/qwen4_35b_8bit_config.json");
const q35_index = @embedFile("fixtures/qwen4_35b_8bit_index.json");
const q35_config_sha = "a84b6e964281f06a112de6b7be4ac6d78a411fe13a7d31de7e114b0003f01f2a";
const q35_index_sha = "692c0f8ec32a1f116c870bea15c98b15946b97ca008e8a7cb96efa250c039c15";
const q35_4bit_config = @embedFile("fixtures/qwen4_35b_4bit_config.json");
const q35_4bit_index = @embedFile("fixtures/qwen4_35b_4bit_index.json");
const q35_4bit_config_sha = "437067504388d4462cf21df0ca2f9efea7109512146956791e0e3feeab4f50db";
const q35_4bit_index_sha = "4bad7e8963ea62c61c6ac3d0d09c8368fbdb61a73e12d995fb76a29ae6b5712d";

fn fixture(tmp: std.testing.TmpDir, bytes: []const u8, index: []const u8) ![:0]u8 {
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    return tmp.dir.realPathFileAlloc(io, ".", a);
}

fn overridden(path: []const u8, value: []const u8) ![]u8 {
    const declaration = try std.fmt.allocPrint(a, "\"mode\": \"affine\", \"{s}\": {s}", .{ path, value });
    defer a.free(declaration);
    return std.mem.replaceOwned(u8, a, checked_config, "\"mode\": \"affine\"", declaration);
}

test "Flash Next load admits a four-bit group-32 checkpoint without touching any weights or cache" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try std.mem.replaceOwned(u8, a, checked_config, "\"bits\": 6", "\"bits\": 4");
    defer a.free(bytes);
    var metadata = try config.parse(a, bytes);
    defer metadata.deinit();
    try std.testing.expectEqual(@as(u8, 4), metadata.global_affine.bits);
    try std.testing.expectEqual(@as(usize, 32), metadata.global_affine.group);
    const dir = try fixture(tmp, bytes, checked_index);
    defer a.free(dir);
    try admission.check(a, io, dir);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, "model-00001-of-00030.safetensors", .{}));
    try std.testing.expectError(error.FileNotFound, tmp.dir.openDir(io, "zig-pack", .{}));
}

test "load admission accepts the supported text and MTP matrices without reading any weight shard" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fixture(tmp, checked_config, checked_index);
    defer a.free(dir);
    try admission.check(a, io, dir);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, "model-00001-of-00030.safetensors", .{}));
    try std.testing.expectError(error.FileNotFound, tmp.dir.openDir(io, "zig-pack", .{}));
}

test "a global group of 64 or 128 is admitted for every matrix, and the n-gram tables' 160-wide rows refuse it" {
    for ([_][]const u8{ "64", "128" }) |group| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const declaration = try std.fmt.allocPrint(a, "\"group_size\": {s}", .{group});
        defer a.free(declaration);
        const bytes = try std.mem.replaceOwned(u8, a, checked_config, "\"group_size\": 32", declaration);
        defer a.free(bytes);
        const dir = try fixture(tmp, bytes, checked_index);
        defer a.free(dir);
        var refusal: @import("index.zig").Refusal = .{};
        try std.testing.expectError(error.UnsupportedFlashAffineKernel, admission.checkWith(a, io, dir, &refusal));
        try std.testing.expect(std.mem.indexOf(u8, refusal.name(), ".ple.ple_embedding.ngram_embedding.shard_0") != null);
    }
}

test "text and MTP overrides at other widths are admitted, and a stored matrix declared plain is refused" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    for ([_]struct { path: []const u8, value: []const u8 }{
        .{ .path = "language_model.model.layers.0.linear_attn.in_proj_qkv", .value = "{\"bits\":4,\"group_size\":32}" },
        .{ .path = "model.layers.0.linear_attn.in_proj_qkv.weight", .value = "{\"bits\":6,\"group_size\":64}" },
        .{ .path = "language_model.mtp.layers.0.self_attn.q_proj", .value = "{\"bits\":3,\"group_size\":128}" },
    }) |override| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const bytes = try overridden(override.path, override.value);
        defer a.free(bytes);
        const dir = try fixture(tmp, bytes, checked_index);
        defer a.free(dir);
        try admission.check(a, io, dir);
    }
    for ([_]struct { path: []const u8, value: []const u8 }{
        .{ .path = "language_model.lm_head", .value = "{}" },
        .{ .path = "language_model.model.embed_tokens", .value = "false" },
    }) |override| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const bytes = try overridden(override.path, override.value);
        defer a.free(bytes);
        const dir = try fixture(tmp, bytes, checked_index);
        defer a.free(dir);
        var c = try config.parse(a, bytes);
        defer c.deinit();
        _ = try @import("index.zig").admit(a, checked_index, &c);
        try std.testing.expectError(error.UnsupportedFlashAffineKernel, admission.check(a, io, dir));
    }
}

test "unquantized norms and irrelevant vision overrides do not reject supported text kernels" {
    const vision_index = try std.mem.replaceOwned(u8, a, checked_index, "\"weight_map\":{", "\"weight_map\":{\"vision_tower.extra.weight\":\"model-00001-of-00030.safetensors\",\"vision_tower.extra.scales\":\"model-00001-of-00030.safetensors\",\"vision_tower.extra.biases\":\"model-00001-of-00030.safetensors\",");
    defer a.free(vision_index);
    for ([_]struct { path: []const u8, value: []const u8 }{
        .{ .path = "language_model.model.layers.0.attn_hyper_connection.hc_norm", .value = "false" },
        .{ .path = "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight", .value = "{\"bits\":4,\"group_size\":64}" },
        .{ .path = "vision_tower.extra", .value = "{\"bits\":4,\"group_size\":64}" },
        .{ .path = "language_model.model.layers.0.linear_attn.in_proj_qkv", .value = "{\"bits\":6,\"group_size\":32}" },
        .{ .path = "language_model.model.layers.0.linear_attn.in_proj_qkv", .value = "true" },
    }) |override| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const bytes = try overridden(override.path, override.value);
        defer a.free(bytes);
        const dir = try fixture(tmp, bytes, vision_index);
        defer a.free(dir);
        try admission.check(a, io, dir);
    }
}

test "generic four-bit config and index metadata remain supported outside runtime admission" {
    const bytes = try std.mem.replaceOwned(u8, a, checked_config, "\"bits\": 6", "\"bits\": 4");
    defer a.free(bytes);
    var c = try config.parse(a, bytes);
    defer c.deinit();
    const inventory = try @import("index.zig").admit(a, checked_index, &c);
    try std.testing.expect(inventory.required_names > 3300);
}

test "normal and dump load paths admit before any engine device or pack work and render the human refusal" {
    const engine = @embedFile("engine.zig");
    try std.testing.expect(std.mem.indexOf(u8, engine, "pub const loadWith = @import(\"engine_load.zig\").loadWith;") != null);
    try std.testing.expect(std.mem.indexOf(u8, engine, "pub const loadConfigured = @import(\"engine_load.zig\").loadConfigured;") != null);
    const source = @embedFile("engine_load.zig");
    const wrapper = entryBody(source, "pub fn loadWith(").?;
    try std.testing.expect(std.mem.startsWith(u8, wrapper, "return loadConfigured(gpa, io, model_dir, dump_dir, speed_up, .{});"));
    try std.testing.expect(admissionFirst(source));
    const native = @embedFile("../../native/flashnext_open.zig");
    const open = std.mem.indexOf(u8, native, "fn openFlashNext(").?;
    const mapping = std.mem.indexOfPos(u8, native, open, "tf.flashnext_engine.quantizationProblem(e)");
    try std.testing.expect(mapping != null);
    const problem = admission.problemFor(error.UnsupportedFlashAffineKernel).?;
    try std.testing.expect(std.mem.indexOf(u8, problem, "2- to 8-bit weights in groups of 32, 64 or 128") != null);
    try std.testing.expect(admission.problemFor(error.OutOfMemory) == null);
}

test "the Flash Next open path validates the environment before any engine device or pack work" {
    const body = entryBody(@embedFile("cuda_lanes_load.zig"), "pub fn open(") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.startsWith(u8, body, "try @import(\"env_validate.zig\").startup();"));
}

test "a module the device kernels cannot read is refused under its checkpoint tensor name, whatever its key's prefix" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try overridden("model.layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight", "{\"bits\":8,\"group_size\":64}");
    defer a.free(bytes);
    const dir = try fixture(tmp, bytes, checked_index);
    defer a.free(dir);
    var refusal: @import("index.zig").Refusal = .{};
    try std.testing.expectError(error.UnsupportedFlashAffineKernel, admission.checkWith(a, io, dir, &refusal));
    try std.testing.expectEqualStrings("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_3", refusal.name());
    try std.testing.expectEqual(@as(u8, 8), refusal.width.?.bits);
    try std.testing.expectEqual(@as(u16, 64), refusal.width.?.group);
}

test "an index keeping the MTP head at top-level mtp (oMLX) is admitted as one keeping it under language_model" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const index = try std.mem.replaceOwned(u8, a, checked_index, "\"language_model.mtp.", "\"mtp.");
    defer a.free(index);
    try std.testing.expect(std.mem.indexOf(u8, index, "\"mtp.fc_embedding.weight\"") != null);
    const dir = try fixture(tmp, checked_config, index);
    defer a.free(dir);
    try admission.check(a, io, dir);
    const missing = try std.mem.replaceOwned(u8, a, index, "\"mtp.fc_hidden.weight\"", "\"mtp.fc_hidden.other\"");
    defer a.free(missing);
    var tmp2 = std.testing.tmpDir(.{});
    defer tmp2.cleanup();
    const dir2 = try fixture(tmp2, checked_config, missing);
    defer a.free(dir2);
    try std.testing.expectError(error.MissingFlashTensor, admission.check(a, io, dir2));
}

test "the width and layout refusals past admission map to text a user can act on" {
    for ([_]anyerror{ error.InvalidAffineShape, error.ExpertGateUpWidths, error.NgramTableWidths, error.LaneRowsNotFours, error.TooManyLaneMembers }) |e|
        try std.testing.expectEqualStrings(admission.stored_problem, admission.problemFor(e).?);
    try std.testing.expectEqualStrings(admission.speed_up_problem, admission.problemFor(error.SpeedUpNeeds6Bit32).?);
    try std.testing.expectEqualStrings(admission.scale_problem, admission.problemFor(error.NgramTableScale).?);
}

fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn expectNoPayload(tmp: std.testing.TmpDir) !void {
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, "model-00001-of-00012.safetensors", .{}));
    try std.testing.expectError(error.FileNotFound, tmp.dir.openDir(io, "zig-pack", .{}));
}

test "the pinned Qwen4-35B-A3B-8bit metadata is byte-identical to its public revision" {
    try std.testing.expectEqualStrings(q35_config_sha, &sha256Hex(q35_config));
    try std.testing.expectEqualStrings(q35_index_sha, &sha256Hex(q35_index));
}

test "the pinned Qwen4-35B-A3B-4bit metadata is byte-identical to its public revision" {
    try std.testing.expectEqualStrings(q35_4bit_config_sha, &sha256Hex(q35_4bit_config));
    try std.testing.expectEqualStrings(q35_4bit_index_sha, &sha256Hex(q35_4bit_index));
}

test "35B admits --ple-on-ssd and --horizon-kv across layouts while refusing --ssd-experts and --fsr-route-trace" {
    const Settings = @import("window_config.zig").Settings;
    const paged: Settings = .{ .capacity = 65536, .horizon = .{ .dir = "kv" } };
    const unpaged: Settings = .{ .capacity = 32768, .horizon = .{ .dir = "kv" } }; // the window holds all of it
    const ple_only: Settings = .{ .ple_on_ssd = true };
    const experts_only: Settings = .{ .ssd_experts = 8 << 30 };
    const trace_only: Settings = .{ .fsr_trace = "route.jsonl" };
    const ple_experts: Settings = .{ .ple_on_ssd = true, .ssd_experts = 8 << 30 };
    const ple_trace: Settings = .{ .ple_on_ssd = true, .fsr_trace = "route.jsonl" };
    const all_fsr: Settings = .{ .ple_on_ssd = true, .ssd_experts = 8 << 30, .fsr_trace = "route.jsonl" };
    for ([_][]const u8{ q35_4bit_config, q35_config, checked_config }, [_][]const u8{ q35_4bit_index, q35_index, checked_index }, 0..) |cfg, idx, i| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try fixture(tmp, cfg, idx);
        defer a.free(dir);
        const admitted = try admission.checkAdmitted(a, io, dir);
        try std.testing.expectEqual(i == 0, admitted.bare_text);
        try admission.checkFsr(admitted, .{});
        try admission.checkFsr(admitted, ple_only);
        try admission.checkFsr(admitted, unpaged);
        for ([_]bool{ false, true }) |head| {
            var model = admitted;
            model.has_mtp = head;
            if (i < 2 and !head) try admission.checkFsr(model, paged) else try std.testing.expectError(error.HorizonNeedsQwen435B, admission.checkFsr(model, paged));
        }
        if (i == 2) {
            for ([_]Settings{ experts_only, trace_only, ple_experts, ple_trace, all_fsr }) |opt|
                try admission.checkFsr(admitted, opt);
        } else {
            const exp_err = if (i == 0) error.BareTextSsdExpertsUnsupported else error.FlashNext35BSsdExpertsUnsupported;
            const tr_err = if (i == 0) error.BareTextFsrTraceUnsupported else error.FlashNext35BFsrTraceUnsupported;
            const reason = if (i == 0) "bare text tensor layout" else "Qwen4-35B-A3B";
            for ([_]Settings{ experts_only, ple_experts }) |opt| {
                try std.testing.expectError(exp_err, admission.checkFsr(admitted, opt));
                const msg = admission.problemFor(exp_err).?;
                try std.testing.expect(std.mem.indexOf(u8, msg, "--ssd-experts") != null);
                try std.testing.expect(std.mem.indexOf(u8, msg, reason) != null);
            }
            for ([_]Settings{ trace_only, ple_trace }) |opt| {
                try std.testing.expectError(tr_err, admission.checkFsr(admitted, opt));
                const msg = admission.problemFor(tr_err).?;
                try std.testing.expect(std.mem.indexOf(u8, msg, "--fsr-route-trace") != null);
                try std.testing.expect(std.mem.indexOf(u8, msg, reason) != null);
            }
        }
        if (i == 0) try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, "model-00001-of-00007.safetensors", .{}));
        try expectNoPayload(tmp);
    }
}

test "inspect and check admit the pinned 4-bit 35B metadata and refuse malformed variants" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fixture(tmp, q35_4bit_config, q35_4bit_index);
    defer a.free(dir);
    var refusal: index_zig.Refusal = .{};
    const admitted = try admission.inspect(a, io, dir, &refusal);
    try std.testing.expectEqual(shape.Id.qwen4_35b, admitted.shape.id);
    try std.testing.expect(!admitted.has_mtp);
    try std.testing.expectEqual(admitted, try admission.checkAdmitted(a, io, dir));
    try std.testing.expect(admission.openRefusal(admitted, false, false, null, null) == null);
    try std.testing.expect(admission.openRefusal(admitted, true, false, null, null) != null);
    try std.testing.expect(admission.openRefusal(admitted, false, true, null, null) != null);
    try std.testing.expect(admission.openRefusal(admitted, false, false, 2, null) != null);
    try std.testing.expect(admission.openRefusal(admitted, false, false, null, 0.5) != null);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, "model-00001-of-00007.safetensors", .{}));
    try std.testing.expectError(error.FileNotFound, tmp.dir.openDir(io, "zig-pack", .{}));

    // Missing n-gram table, partial PLE constants, unquantized PLE table, or partial block_inject_weight refuse.
    const missing_head = try std.mem.replaceOwned(u8, a, q35_4bit_index, "\"model.layers.1.ple.ple_embedding.ngram_embedding.15.weight\"", "\"model.layers.1.ple.ple_embedding.ngram_embedding.other\"");
    defer a.free(missing_head);
    const partial_ple = try std.mem.replaceOwned(u8, a, q35_4bit_index, "\"weight_map\": {", "\"weight_map\": {\"model.layers.1.ple.ple_embedding.layer_multipliers\": \"model-00001-of-00007.safetensors\",");
    defer a.free(partial_ple);
    const partial_inject = try std.mem.replaceOwned(u8, a, q35_4bit_index, "\"weight_map\": {", "\"weight_map\": {\"model.layers.0.attn_hyper_connection.block_inject_weight.scales\": \"model-00001-of-00007.safetensors\",");
    defer a.free(partial_inject);
    for ([_][]const u8{ missing_head, partial_ple, partial_inject }) |bad| {
        var t = std.testing.tmpDir(.{});
        defer t.cleanup();
        const d = try fixture(t, q35_4bit_config, bad);
        defer a.free(d);
        try std.testing.expectError(error.MissingFlashTensor, admission.check(a, io, d));
    }
    const no_scales = try std.mem.replaceOwned(u8, a, q35_4bit_index, "\"model.layers.1.ple.ple_embedding.ngram_embedding.0.scales\"", "\"model.layers.1.ple.ple_embedding.ngram_embedding.0.other_s\"");
    defer a.free(no_scales);
    const unquant_ple = try std.mem.replaceOwned(u8, a, no_scales, "\"model.layers.1.ple.ple_embedding.ngram_embedding.0.biases\"", "\"model.layers.1.ple.ple_embedding.ngram_embedding.0.other_b\"");
    defer a.free(unquant_ple);
    var t2 = std.testing.tmpDir(.{});
    defer t2.cleanup();
    const d2 = try fixture(t2, q35_4bit_config, unquant_ple);
    defer a.free(d2);
    try std.testing.expectError(error.IncompleteFlashAffine, admission.check(a, io, d2));
}

test "inspect admits the pinned 35B metadata without touching any shard or pack directory" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fixture(tmp, q35_config, q35_index);
    defer a.free(dir);
    var refusal: index_zig.Refusal = .{};
    const admitted = try admission.inspect(a, io, dir, &refusal);
    try std.testing.expectEqual(shape.Id.qwen4_35b, admitted.shape.id);
    try std.testing.expect(!admitted.has_mtp);
    try expectNoPayload(tmp);
}

test "inspect reports the 125B fixture with its MTP head" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fixture(tmp, checked_config, checked_index);
    defer a.free(dir);
    var refusal: index_zig.Refusal = .{};
    const admitted = try admission.inspect(a, io, dir, &refusal);
    try std.testing.expectEqual(shape.Id.flashnext_125b, admitted.shape.id);
    try std.testing.expect(admitted.has_mtp);
}

test "check admits the pinned 35B metadata without touching any shard or pack directory" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fixture(tmp, q35_config, q35_index);
    defer a.free(dir);
    const admitted = try admission.checkAdmitted(a, io, dir);
    try std.testing.expectEqual(shape.Id.qwen4_35b, admitted.shape.id);
    try std.testing.expect(!admitted.has_mtp);
    try admission.check(a, io, dir);
    try expectNoPayload(tmp);
}

test "openRefusal rejects unsupported 35B modes and missing MTP options before load" {
    for ([_]bool{ false, true }) |bare| {
        const s35: admission.Admitted = .{ .shape = shape.qwen4_35b, .has_mtp = false, .bare_text = bare };
        try std.testing.expect(admission.openRefusal(s35, false, false, null, null) == null);
        try std.testing.expect(admission.openRefusal(s35, false, false, 0, null) == null);
        try std.testing.expect(admission.openRefusal(s35, true, false, null, null) != null);
        try std.testing.expect(admission.openRefusal(s35, false, true, null, null) != null);
        try std.testing.expect(admission.openRefusal(s35, false, false, 2, null) != null);
        try std.testing.expect(admission.openRefusal(s35, false, false, null, 0.5) != null);
    }
    const s125: admission.Admitted = .{ .shape = shape.flashnext_125b, .has_mtp = true };
    try std.testing.expect(admission.openRefusal(s125, true, true, 2, 0.5) == null);
}

test "Agnes 3.1 Pro refuses the two-Mac pair, learning, MTP options and SSD experts by name" {
    const agnes: admission.Admitted = .{ .shape = shape.agnes_198b, .has_mtp = false };
    try std.testing.expect(admission.openRefusal(agnes, false, false, null, null) == null);
    for ([_]?[]const u8{ admission.openRefusal(agnes, true, false, null, null), admission.openRefusal(agnes, false, true, null, null) }) |text|
        try std.testing.expect(std.mem.indexOf(u8, text.?, "Agnes 3.1 Pro") != null);
    try std.testing.expect(admission.openRefusal(agnes, false, false, 2, null) != null);
    try admission.checkFsr(agnes, .{});
    for ([_]@import("window_config.zig").Settings{ .{ .ssd_experts = 8 << 30 }, .{ .fsr_trace = "route.jsonl" } }) |opt|
        try std.testing.expectError(error.AgnesSsdExpertsUnsupported, admission.checkFsr(agnes, opt));
}

test "a 35B index with a partial MTP head is refused for the missing tensors" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const partial = try std.mem.replaceOwned(u8, a, q35_index, "\"weight_map\": {", "\"weight_map\": {\"language_model.mtp.fc_embedding.weight\": \"model-00001-of-00012.safetensors\",");
    defer a.free(partial);
    try std.testing.expect(partial.len > q35_index.len);
    const dir = try fixture(tmp, q35_config, partial);
    defer a.free(dir);
    var refusal: index_zig.Refusal = .{};
    try std.testing.expectError(error.MissingFlashTensor, admission.inspect(a, io, dir, &refusal));
}

/// The 125B text config declared with 40 layers, its `layer_types` cut by two 3-linear/1-full groups.
fn fortyLayers() ![]u8 {
    const group = "            \"linear_attention\",\n            \"linear_attention\",\n            \"linear_attention\",\n            \"full_attention\"";
    const tail = ",\n" ++ group ++ ",\n" ++ group ++ "\n        ],\n        \"linear_conv_kernel_dim\"";
    const kept = try std.mem.replaceOwned(u8, a, checked_config, tail, "\n        ],\n        \"linear_conv_kernel_dim\"");
    defer a.free(kept);
    try std.testing.expect(kept.len < checked_config.len);
    return std.mem.replaceOwned(u8, a, kept, "\"num_hidden_layers\": 48", "\"num_hidden_layers\": 40");
}

fn expectShapeRefused(config_bytes: []const u8, index_bytes: []const u8) !void {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fixture(tmp, config_bytes, index_bytes);
    defer a.free(dir);
    var refusal: index_zig.Refusal = .{};
    try std.testing.expectError(error.UnsupportedFlashShape, admission.inspect(a, io, dir, &refusal));
    try std.testing.expectError(error.UnsupportedFlashShape, admission.check(a, io, dir));
}

test "a 125B config declared with 40 layers is refused by both inspect and check" {
    const bytes = try fortyLayers();
    defer a.free(bytes);
    try expectShapeRefused(bytes, checked_index);
}

test "configs mixing the 125B and 35B geometry are refused by both inspect and check" {
    const ple_35b = "\"ple_layer_ids\": [\n            2\n        ]";
    for ([_]struct { base: []const u8, index: []const u8, from: []const u8, to: []const u8 }{
        .{ .base = checked_config, .index = checked_index, .from = "\"hidden_size\": 2560", .to = "\"hidden_size\": 2048" },
        .{ .base = checked_config, .index = checked_index, .from = "\"num_experts\": 512", .to = "\"num_experts\": 256" },
        .{ .base = q35_config, .index = q35_index, .from = "\"num_attention_heads\": 16", .to = "\"num_attention_heads\": 24" },
        .{ .base = q35_config, .index = q35_index, .from = "\"linear_num_value_heads\": 32", .to = "\"linear_num_value_heads\": 48" },
        .{ .base = q35_config, .index = q35_index, .from = ple_35b, .to = "\"ple_layer_ids\": [3]" },
    }) |mix| {
        try std.testing.expect(std.mem.indexOf(u8, mix.base, mix.from) != null);
        const bytes = try std.mem.replaceOwned(u8, a, mix.base, mix.from, mix.to);
        defer a.free(bytes);
        try expectShapeRefused(bytes, mix.index);
    }
}

test "the shape refusals map to text a user can act on" {
    try std.testing.expectEqualStrings(admission.shape_problem, admission.problemFor(error.UnsupportedFlashShape).?);
    try std.testing.expectEqualStrings(admission.runtime_shape_problem, admission.problemFor(error.UnsupportedFlashShapeRuntime).?);
}

fn entryBody(source: []const u8, name: []const u8) ?[]const u8 {
    const entry = std.mem.indexOf(u8, source, name) orelse return null;
    const brace = std.mem.indexOfScalarPos(u8, source, entry, '{') orelse return null;
    return std.mem.trimStart(u8, source[brace + 1 ..], " \t\r\n");
}

fn admissionFirst(source: []const u8) bool {
    var body = entryBody(source, "pub fn loadConfigured(") orelse return false;
    const startup = "try @import(\"env_validate.zig\").startup();";
    if (!std.mem.startsWith(u8, body, startup)) return false;
    body = std.mem.trimStart(u8, body[startup.len..], " \t\r\n");
    const weights = "try @import(\"mtp_weights.zig\").refuse(\"Metal\", try @import(\"mtp_weights.zig\").format());";
    if (!std.mem.startsWith(u8, body, weights)) return false;
    body = std.mem.trimStart(u8, body[weights.len..], " \t\r\n");
    const admitted = "const admitted = try load_admission.checkAdmitted(gpa, io, model_dir);";
    if (!std.mem.startsWith(u8, body, admitted)) return false;
    body = std.mem.trimStart(u8, body[admitted.len..], " \t\r\n");
    const fsr = "try load_admission.checkFsr(admitted, window);";
    if (!std.mem.startsWith(u8, body, fsr)) return false;
    body = std.mem.trimStart(u8, body[fsr.len..], " \t\r\n");
    const paired = "const paired = speed_up != null or platform.c.getenv(\"TF_FLASHNEXT_TP\") != null;";
    if (!std.mem.startsWith(u8, body, paired)) return false;
    body = std.mem.trimStart(u8, body[paired.len..], " \t\r\n");
    return std.mem.startsWith(u8, body, "try fz.window_config.validateForShape(admitted.shape, window, paired);");
}

test "the load's embedding row check names tensors both 35B index layouts hold" {
    for ([_][]const u8{ q35_4bit_index, q35_index }) |bytes| {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        defer parsed.deinit();
        const map = parsed.value.object.get("weight_map").?.object;
        const root = try index_zig.textRoot(map);
        for ([_][]const u8{ "weight", "scales", "biases" }) |part| {
            const name = try index_zig.embedName(a, root, part);
            defer a.free(name);
            try std.testing.expect(map.get(name) != null);
        }
    }
}
