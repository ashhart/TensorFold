//! Folder admission and the serve answer: the release admitted, each planted fault refused by its file or tensor.
const std = @import("std");
const cfg = @import("config.zig");
const names = @import("names.zig");
const checkpoint = @import("checkpoint.zig");
const serve = @import("serve.zig");
const fx = @import("fixture_dir.zig");

const io = std.testing.io;

fn admitDir(a: std.mem.Allocator, dir: []const u8) !struct { k: ?checkpoint.Checkpoint, why: []const u8 } {
    var why: []const u8 = "";
    const k = try checkpoint.admit(a, io, dir, &why);
    return .{ .k = k, .why = why };
}

fn expectRefused(a: std.mem.Allocator, dir: []const u8, want: []const u8) !void {
    const got = try admitDir(a, dir);
    if (got.k != null) return error.TestExpectedRefusal;
    if (std.mem.indexOf(u8, got.why, want) == null) {
        std.debug.print("want \"{s}\" in \"{s}\"\n", .{ want, got.why });
        return error.TestWrongRefusal;
    }
}

test "checkpoint: the TFQ-4.50 release folder is admitted and serve names its shape, then refuses for want of kernels" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fx.release(a, &tmp);
    const got = try admitDir(a, dir);
    const k = got.k orelse {
        std.debug.print("refused: {s}\n", .{got.why});
        return error.TestUnexpectedRefusal;
    };
    try std.testing.expectEqual(names.Layout.tfq, k.layout);
    try std.testing.expectEqual(@as(u64, 2656162688), k.stored_bytes);
    try std.testing.expectEqual(@as(u64, 27 * 65536), k.expert_bytes); // 483 records of 128 bytes from byte 64
    try std.testing.expectEqual(@as(u32, 1), k.files);
    const msg = try serve.refusal(a, io, dir);
    try std.testing.expectEqualStrings("no TensorFold release serves minicpm5_moe checkpoints yet: this checkpoint passes host admission (28 layers, 1 dense, 160 routed experts top 16 plus 1 shared, TFQ-4.50 expert sidecars; 2657932160 weight bytes, 28672 key/value bytes a token over a 524288-token window), but no Metal or CUDA kernels run it (see docs/recipes/minicpm5-moe.md)", msg);
}

test "checkpoint: missing, stray, dense-layer and malformed sidecars are refused by file name" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Plant = enum { missing, dense, beyond, count, magic };
    const wants = [_][]const u8{ "moe_L05.tffp6: FileNotFound (layer 5 routes to experts)", "moe_L00.tffp6 is present, but layer 0 is dense (first_k_dense_replace 1)", "moe_L28.tffp6 names no layer of this 28-layer model", "moe_L09.tffp6 holds 482 tensors; 160 routed experts and 1 shared need 483", "moe_L13.tffp6 is not a TFQ v6 sidecar" };
    for ([_]Plant{ .missing, .dense, .beyond, .count, .magic }, wants) |plant, want| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try fx.release(a, &tmp);
        switch (plant) {
            .missing => try tmp.dir.deleteFile(io, "moe_L05.tffp6"),
            .dense => try fx.sidecar(tmp.dir, "moe_L00.tffp6", 483),
            .beyond => try fx.sidecar(tmp.dir, "moe_L28.tffp6", 483),
            .count => try fx.sidecar(tmp.dir, "moe_L09.tffp6", 482),
            .magic => try tmp.dir.writeFile(io, .{ .sub_path = "moe_L13.tffp6", .data = &@as([16384]u8, @splat(7)) }),
        }
        try expectRefused(a, dir, want);
    }
}

test "checkpoint: a sidecar must hold its records, scales and words in order inside the file, and only known flags" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fmt = @import("tfq3_format").tfq6;
    const whole = fx.container(483);
    const k16 = fmt.align_16k;
    const Case = struct { h: fmt.Tfp6Header, size: u64, want: ?[]const u8 };
    var cases: [11]Case = @splat(.{ .h = whole, .size = whole.off_weights, .want = null });
    cases[1].h.flags = fmt.flag_a8_hadamard;
    cases[2].h.flags = fmt.flag_has_su;
    cases[2].want = "header flags name no TFQ v6 feature";
    cases[3].h.off_meta = 16;
    cases[3].want = "tensor records start inside the header";
    cases[4].h.off_su_sv += k16; // scales fill their section exactly
    cases[4].h.off_weights += k16;
    cases[4].h.total_scale_halfs = k16 / 2;
    cases[4].size += k16;
    cases[5] = cases[4];
    cases[5].h.total_scale_halfs += 1;
    cases[5].want = "scales run past the vectors";
    cases[6].h.total_scale_halfs = std.math.maxInt(u64);
    cases[6].want = "scale count overflows";
    cases[7].h.total_weight_words = std.math.maxInt(u64);
    cases[7].want = "weight word count overflows";
    cases[8].h.total_weight_words = 1;
    cases[8].want = "weight words run past the end of the file (65536 bytes)";
    cases[9].h.off_su_sv += k16;
    cases[9].want = "vectors start past the weight words";
    cases[10].h.off_scales = k16; // the header-only block: 483 records from byte 64 need 61888 bytes
    cases[10].want = "tensor records run past the scales";
    for (cases) |case| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try fx.release(a, &tmp);
        try fx.sidecarWith(tmp.dir, "moe_L07.tffp6", case.h, case.size);
        const want = case.want orelse {
            const got = try admitDir(a, dir);
            if (got.k == null) std.debug.print("refused: {s}\n", .{got.why});
            try std.testing.expect(got.k != null);
            continue;
        };
        try expectRefused(a, dir, try std.fmt.allocPrint(a, "moe_L07.tffp6 is not a whole TFQ v6 sidecar: its {s}", .{want}));
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fx.release(a, &tmp);
    try fx.headerOnly(tmp.dir, "moe_L07.tffp6", 483);
    try expectRefused(a, dir, "moe_L07.tffp6 is not a whole TFQ v6 sidecar: its tensor records run past the scales (16384 bytes)");
}

/// The release folder with the non-expert header from `tensors`, the index from `index_tensors`, `total` overriding.
fn folderWith(a: std.mem.Allocator, tmp: *std.testing.TmpDir, tensors: []const names.Tensor, index_tensors: []const names.Tensor, total: ?u64) ![]const u8 {
    const dir = try fx.release(a, tmp);
    try fx.safetensors(a, tmp.dir, fx.nonmoe, tensors);
    var index = try fx.indexFor(a, index_tensors, fx.nonmoe);
    if (total) |n| index = try std.mem.replaceOwned(u8, a, index, try std.fmt.allocPrint(a, "{d}", .{names.totalBytes(index_tensors)}), try std.fmt.allocPrint(a, "{d}", .{n}));
    try tmp.dir.writeFile(io, .{ .sub_path = checkpoint.index_name, .data = index });
    return dir;
}

test "checkpoint: index and header faults are refused by the tensor they touch" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: []const u8 = "";
    const c = (try cfg.parse(a, fx.config_json, &why)).?;
    const good = try names.list(a, c, .tfq);
    const extra = try std.mem.concat(a, names.Tensor, &.{ good, &.{.{ .name = "model.layers.0.self_attn.q_norm.weight", .rows = 128, .cols = 0, .dtype = .bf16 }} });
    const short = good[0 .. good.len - 1];
    const bias = try a.dupe(names.Tensor, good);
    const q4096 = try a.dupe(names.Tensor, good);
    for (bias, q4096) |*b, *q| {
        if (std.mem.endsWith(u8, b.name, "layers.3.mlp.gate.e_score_correction_bias")) b.dtype = .bf16;
        if (std.mem.eql(u8, q.name, "model.layers.2.self_attn.q_proj.weight")) q.rows = 4096;
    }
    const cases = [_]struct { header: []const names.Tensor, index: []const names.Tensor, total: ?u64 = null, want: []const u8 }{
        .{ .header = good, .index = good, .total = 2656162690, .want = "metadata.total_size is 2656162690; this config's tfq layout stores 2656162688" },
        .{ .header = extra, .index = extra, .want = "tensor model.layers.0.self_attn.q_norm.weight is not part of the minicpm5_moe tfq layout" },
        .{ .header = short, .index = short, .want = "lacks tensor lm_head.weight (tfq layout)" },
        .{ .header = bias, .index = good, .want = "model.layers.3.mlp.gate.e_score_correction_bias must be F32 [160] inside the file" },
        .{ .header = q4096, .index = good, .want = "model.layers.2.self_attn.q_proj.weight must be BF16 [8192, 2048] inside the file" },
        .{ .header = short, .index = good, .want = "does not store lm_head.weight, which the index places there" },
    };
    for (cases) |case| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try expectRefused(a, try folderWith(a, &tmp, case.header, case.index, case.total), case.want);
    }
}

test "checkpoint: config faults and a missing folder are refused before any weight file is read" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try fx.release(a, &tmp);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try @import("config_test.zig").edited(a, "\"use_cache\": true,", "\"use_cache\": true, \"dim_model_base\": 256,") });
    try expectRefused(a, dir, "config.json: config key \"dim_model_base\" is not implemented for minicpm5_moe");
    const msg = try serve.refusal(a, io, dir);
    try std.testing.expect(std.mem.startsWith(u8, msg, "no TensorFold release serves minicpm5_moe checkpoints yet, and this one fails host admission: config.json: config key \"dim_model_base\""));
    try expectRefused(a, "/nonexistent/minicpm5", "config.json: FileNotFound");
}

test "checkpoint: a BF16 folder in one model.safetensors is admitted with its experts; sidecars or dense-layer experts are not" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const config = try fx.smallConfig(a, 3, 1);
    var why: []const u8 = "";
    const c = (try cfg.parse(a, config, &why)).?;
    const all = try names.list(a, c, .bf16);
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
        try fx.safetensors(a, tmp.dir, checkpoint.single_name, all);
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        const k = (try admitDir(a, dir)).k orelse return error.TestUnexpectedRefusal;
        try std.testing.expectEqual(names.Layout.bf16, k.layout);
        try std.testing.expectEqual(names.totalBytes(all), k.stored_bytes);
        try std.testing.expectEqual(@as(u64, 2 * 3 * 256 * (4 * 128 + 128) * 2), k.expert_bytes);
        try fx.sidecar(tmp.dir, "moe_L01.tffp6", 15);
        try expectRefused(a, dir, "moe_L01.tffp6 sits beside a BF16 checkpoint");
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    const stray: names.Tensor = .{ .name = "model.layers.0.mlp.experts.0.up_proj.weight", .rows = 128, .cols = 256, .dtype = .bf16 };
    try fx.safetensors(a, tmp.dir, checkpoint.single_name, try std.mem.concat(a, names.Tensor, &.{ all, &.{stray} }));
    try expectRefused(a, try tmp.dir.realPathFileAlloc(io, ".", a), "tensor model.layers.0.mlp.experts.0.up_proj.weight is not part of the minicpm5_moe bf16 layout");
}
