//! glm5_next FITQ 2.0 from config.json to the loader: admitIn admits it, config_dsa.of selects cuda_fitq_load.
const std = @import("std");
const core = @import("core");
const admit = @import("cuda_admit.zig");
const cfg = @import("config.zig");
const config_dsa = @import("config_dsa.zig");

const testing = std.testing;
const v2 = core.fitq.v2;
const block = "\"quantization_config\": {\"quant_method\": \"fitq\", \"version\": \"2.0\", \"manifest\": \"fitq_manifest.json\", \"tile_order\": \"input_major\"}, ";

/// A small GLM-5.3-Flash text_config with `block` placed at the top level or in text_config.
fn flashFitq(gpa: std.mem.Allocator, nested: bool) ![]u8 {
    const plain = try cfg.textConfig(gpa, 2, 1, &.{1}, 16, 8192, 4096);
    defer gpa.free(plain);
    const at = if (nested) "\"text_config\": {" else "{\"model_type\": \"glm5_next\", ";
    const with = try std.mem.concat(gpa, u8, &.{ at, block });
    defer gpa.free(with);
    const text = try std.mem.replaceOwned(u8, gpa, plain, at, with);
    if (std.mem.eql(u8, text, plain)) return error.FixtureUnchanged;
    return text;
}

test "GLM FITQ: glm5_next FITQ 2.0 passes admitIn, then config_dsa.of sets the FITQ loader's flags at either level" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = v2.manifest_filename, .data = "{}" });
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", gpa);
    defer gpa.free(dir);
    for ([_]bool{ false, true }) |nested| {
        const text = try flashFitq(gpa, nested);
        defer gpa.free(text);
        var why: core.modelopt.Why = .{};
        try admit.admitIn(gpa, testing.io, dir, text, false, &why);
        // the engine's own parse after admission: glm5_next falls through to config.parse
        const c = try config_dsa.of(gpa, text);
        try testing.expect(c.fitq and c.exl3 and c.exl3_mul1 and !c.dsa);
        try testing.expectEqual(@as(u32, 128), c.head_unit);
        try testing.expectEqual(c.fitq, (try cfg.parse(gpa, text)).fitq);
    }
}

test "GLM FITQ: bf16 and EXL3 glm5_next configs keep their flags; FITQ's are the same through both parsers" {
    const gpa = testing.allocator;
    const plain = try cfg.textConfig(gpa, 2, 1, &.{1}, 16, 8192, 4096);
    defer gpa.free(plain);
    const bf16 = try config_dsa.of(gpa, plain);
    try testing.expect(!bf16.fitq and !bf16.exl3 and !bf16.exl3_mul1 and bf16.head_unit == 64);
    const mcg = try std.mem.replaceOwned(u8, gpa, plain, "\"text_config\": {", "\"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 4, \"codebook\": \"mcg\"}, \"text_config\": {");
    defer gpa.free(mcg);
    const e = try config_dsa.of(gpa, mcg);
    try testing.expect(e.exl3 and !e.exl3_mul1 and !e.fitq and e.head_unit == 128);
    // full GLM-5.3 (config_dsa.parse) maps the same block to the same four fields
    const dsa_json = try config_dsa.dsaConfig(gpa, 4, 1, 16, 8192);
    defer gpa.free(dsa_json);
    const dsa_fitq = try std.mem.replaceOwned(u8, gpa, dsa_json, "\"exl3\", \"codebook\": \"mcg\", \"head_bits\": 16", "\"fitq\", \"version\": \"2.0\", \"manifest\": \"fitq_manifest.json\"");
    defer gpa.free(dsa_fitq);
    const flash_fitq = try flashFitq(gpa, false);
    defer gpa.free(flash_fitq);
    const d = try config_dsa.of(gpa, dsa_fitq);
    const f = try config_dsa.of(gpa, flash_fitq);
    try testing.expect(d.dsa and !f.dsa);
    try testing.expect(d.fitq == f.fitq and d.exl3 == f.exl3 and d.exl3_mul1 == f.exl3_mul1 and d.head_unit == f.head_unit);
}

test "GLM FITQ: the engine parses with config_dsa.of after admitIn, and the weights open the FITQ pack on c.fitq" {
    const engine = @embedFile("cuda_engine.zig");
    const admitted = std.mem.indexOf(u8, engine, "@import(\"cuda_admit.zig\").admitIn(gpa, io, checkpoint, text, is_tfq3, &why)") orelse return error.NoAdmission;
    const parsed = std.mem.indexOf(u8, engine, "@import(\"config_dsa.zig\").of(gpa, text)") orelse return error.NoParse;
    try testing.expect(admitted < parsed);
    const weights = @embedFile("cuda_weights.zig");
    try testing.expect(std.mem.indexOf(u8, weights, "if (c.fitq) try @import(\"cuda_fitq_load.zig\").Pack.open(gpa, io, dir)") != null);
}

test "GLM FITQ: a glm5_next FITQ 2.0 checkpoint with 1 MTP layer loads without local MTP when drafts are on by default" {
    const gpa = testing.allocator;
    const mtp = @import("cuda_mtp_load.zig");
    const weights = @import("cuda_weights.zig");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = v2.manifest_filename, .data = "{}" });
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", gpa);
    defer gpa.free(dir);
    const text = try flashFitq(gpa, false);
    defer gpa.free(text);
    var why: core.modelopt.Why = .{};
    try admit.admitIn(gpa, testing.io, dir, text, false, &why);
    const c = try config_dsa.of(gpa, text);
    try testing.expect(c.fitq and c.exl3_mul1 and c.mtp == 1);
    // server default drafts, no external drafter: the engine's selection loads no local MTP, so the guard passes
    try testing.expectEqual(weights.MtpLoad.none, mtp.mode(&c, false, true, false));
    try testing.expectEqual(weights.MtpLoad.draft_only, mtp.mode(&c, false, true, true));
    const share = try @import("cuda_shard.zig").Share.of(&c, 0, 1);
    try testing.expectError(error.Mul1MtpNotLoaded, weights.load(gpa, testing.io, undefined, undefined, undefined, dir, c, share, &.{}, .full));
    const past = weights.load(gpa, testing.io, undefined, undefined, undefined, dir, c, share, &.{}, mtp.mode(&c, false, true, false));
    try testing.expectError(error.NoSafetensors, past); // the guard passed; the fixture folder has no weights
    // GLM-5.4's loop drafts from a FITQ 2.0 pack: its MTP layer is chosen, and the guard lets it load
    var looped = c;
    looped.loop.body = 1;
    try testing.expectEqual(weights.MtpLoad.full, mtp.mode(&looped, false, true, false));
    try testing.expectError(error.NoSafetensors, weights.load(gpa, testing.io, undefined, undefined, undefined, dir, looped, share, &.{}, .full));
    // bf16 and EXL3 mcg keep their local MTP layer; TFQ3's loader keeps its own; no drafts loads none
    const plain = try cfg.textConfig(gpa, 2, 1, &.{1}, 16, 8192, 4096);
    defer gpa.free(plain);
    const mcg = try std.mem.replaceOwned(u8, gpa, plain, "\"text_config\": {", "\"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 4, \"codebook\": \"mcg\"}, \"text_config\": {");
    defer gpa.free(mcg);
    for ([_][]const u8{ plain, mcg }) |t| {
        const k = try config_dsa.of(gpa, t);
        try testing.expect(k.mtp == 1 and !k.exl3_mul1 and mtp.local(&k, false));
        try testing.expectEqual(weights.MtpLoad.full, mtp.mode(&k, false, true, false));
        try testing.expectEqual(weights.MtpLoad.none, mtp.mode(&k, false, false, false));
    }
    try testing.expectEqual(weights.MtpLoad.full, mtp.mode(&c, true, true, false));
    // the engine selects through mtp.mode before e.mtp and weights.load read it
    const engine = @embedFile("cuda_engine.zig");
    const pick = std.mem.indexOf(u8, engine, "const mtp_load = @import(\"cuda_mtp_load.zig\").mode(&c, is_tfq3, o.mtp, o.drafter);") orelse return error.NoSelection;
    const held = std.mem.indexOf(u8, engine, ".mtp = mtp_load != .none, .has_drafter = o.drafter") orelse return error.NoEngineMtp;
    const loaded = std.mem.indexOf(u8, engine, "checkpoint, c, share, layers, mtp_load)") orelse return error.NoLoad;
    try testing.expect(pick < held and held < loaded);
}
