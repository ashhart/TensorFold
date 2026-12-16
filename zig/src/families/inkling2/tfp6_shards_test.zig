//! Inkling 2 Mini TFQ6 (`moe_L*.tffp6`) detection, validation, kernel bindings, sizing and expert arithmetic.
const std = @import("std");
const st = @import("core").safetensors;
const names = @import("names.zig");
const plan = @import("plan.zig");
const shards = @import("tfp6_shards.zig");
const fixture = @import("tfp6_fixture.zig");
const loop_model = @import("loop_model.zig");

const t = std.testing;
const format = shards.format;
const empty: st.Header = .empty;

const Tmp = struct {
    tmp: std.testing.TmpDir,
    path: []u8,

    fn init() !Tmp {
        const tmp = t.tmpDir(.{});
        return .{ .tmp = tmp, .path = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path}) };
    }
    fn deinit(d: *Tmp) void {
        t.allocator.free(d.path);
        d.tmp.cleanup();
    }
};

fn detect(d: *const Tmp, entries: st.Header, layers: u32, out: []plan.Precision) !void {
    return names.precisionsWithDir(t.allocator, t.io, entries, layers, d.path, out);
}

test "TFQ6 shards alone resolve every Mini layer to tfq6 instead of a missing w13_weight" {
    var d = try Tmp.init();
    defer d.deinit();
    var prec: [3]plan.Precision = undefined;
    try t.expectError(error.NoExperts, detect(&d, empty, 3, &prec));
    try t.expect(!try shards.scan(t.allocator, t.io, d.path, 3));
    try fixture.writeLayers(t.allocator, t.io, d.tmp.dir, 3, .{});
    try t.expect(try shards.scan(t.allocator, t.io, d.path, 3));
    try detect(&d, empty, 3, &prec);
    for (prec) |p| try t.expectEqual(plan.Precision.tfq6, p);
    const p = try plan.build(&(try @import("names_test.zig").loadMini(t.allocator)).text, &@as([24]plan.Precision, @splat(.tfq6)));
    try t.expectEqual(plan.Precision.tfq6, p.at(0).precision);
}

test "TFQ6 detection refuses a partial set, a corrupt header, a short file and a directory by name" {
    var d = try Tmp.init();
    defer d.deinit();
    var prec: [3]plan.Precision = undefined;
    try fixture.writeLayers(t.allocator, t.io, d.tmp.dir, 2, .{});
    try t.expectError(error.MissingTfq6Shard, detect(&d, empty, 3, &prec));
    try fixture.writeLayers(t.allocator, t.io, d.tmp.dir, 3, .{});
    try detect(&d, empty, 3, &prec);

    var bad: [64]u8 = @splat(0);
    std.mem.writeInt(u32, bad[0..4], format.magic_tfp6, .little);
    std.mem.writeInt(u32, bad[4..8], format.format_version - 1, .little);
    try d.tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01.tffp6", .data = &bad });
    try t.expectError(error.InvalidTfq6Shard, detect(&d, empty, 3, &prec));
    std.mem.writeInt(u32, bad[0..4], 0x35504654, .little);
    std.mem.writeInt(u32, bad[4..8], format.format_version, .little);
    try d.tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01.tffp6", .data = &bad });
    try t.expectError(error.InvalidTfq6Shard, detect(&d, empty, 3, &prec));
    try d.tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01.tffp6", .data = "TFP6" });
    try t.expectError(error.InvalidTfq6Shard, detect(&d, empty, 3, &prec));
    try d.tmp.dir.deleteFile(t.io, "moe_L01.tffp6");
    try d.tmp.dir.createDirPath(t.io, "moe_L01.tffp6");
    try t.expectError(error.InvalidTfq6Shard, detect(&d, empty, 3, &prec));
}

test "TFQ6 detection takes the unpadded name and refuses w13_weight beside the shards" {
    var d = try Tmp.init();
    defer d.deinit();
    const bytes = try fixture.build(t.allocator, .{});
    defer t.allocator.free(bytes);
    try d.tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L0.tffp6", .data = bytes });
    try d.tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L1.tffp6", .data = bytes });
    var prec: [2]plan.Precision = undefined;
    try detect(&d, empty, 2, &prec);
    try t.expectEqual(plan.Precision.tfq6, prec[1]);
    var entries: st.Header = .empty;
    defer entries.deinit(t.allocator);
    try entries.put(t.allocator, "model.llm.layers.1.mlp.experts.w13_weight", .{ .dtype = .u8, .rank = 3, .shape = .{ 4, 256, 128, 1, 1 }, .begin = 0, .end = 0 });
    try t.expectError(error.AmbiguousExpertFormat, detect(&d, entries, 2, &prec));
}

test "TFQ6 layer validation fails closed on checksum, geometry, expert count and A16 projections" {
    const a = t.allocator;
    const g: shards.Geometry = .{ .experts = 4, .hidden = 256, .inter = 128, .topk = 2 };
    const good = try fixture.build(a, .{});
    defer a.free(good);
    const views = try shards.open(a, good, g);
    views.deinit(a);

    const flipped = try a.dupe(u8, good);
    defer a.free(flipped);
    flipped[@intCast(views.shard.header.off_weights + 9)] ^= 0x10;
    try t.expectError(error.Tfq6ChecksumMismatch, shards.open(a, flipped, g));
    try t.expectError(error.InvalidTfq6Geometry, shards.open(a, good, .{ .experts = 4, .hidden = 256, .inter = 256, .topk = 2 }));
    try t.expectError(error.InvalidTfq6ExpertCount, shards.open(a, good, .{ .experts = 3, .hidden = 256, .inter = 128, .topk = 2 }));
    try t.expectError(error.InvalidTfq6Geometry, shards.open(a, good, .{ .experts = 4, .hidden = 200, .inter = 128, .topk = 2 }));
    const extra = try fixture.build(a, .{ .extra = 1 });
    defer a.free(extra);
    try t.expectError(error.InvalidTfq6ExpertCount, shards.open(a, extra, g));

    const a16 = try fixture.build(a, .{ .flags = format.flag_has_su | format.flag_has_sv });
    defer a.free(a16);
    const v16 = try shards.open(a, a16, g);
    defer v16.deinit(a);
    var descs: [shards.projections * 4]shards.Desc = undefined;
    try t.expectError(error.Tfq6ExpertNotA8, shards.describe(v16, &descs));
    var mixed = v16.routed[0].up.*;
    mixed.flags |= format.flag_a8_hadamard | format.flag_per_rowblk_rate;
    try t.expectError(error.Tfq6ExpertMixedRate, shards.descriptor(&mixed));
    var padded = v16.routed[0].up.*;
    padded.flags |= format.flag_a8_hadamard;
    padded.orig_c = padded.c - 1;
    try t.expectError(error.InvalidTfq6Geometry, shards.descriptor(&padded));
}

fn halves(bytes: []const u8, at: u64, n: usize) []align(1) const u16 {
    return std.mem.bytesAsSlice(u16, bytes[@intCast(at)..][0 .. n * 2]);
}

test "TFQ6 descriptors address the same words, scales and vectors the format reference reads, bit for bit" {
    const a = t.allocator;
    const g: shards.Geometry = .{ .experts = 4, .hidden = 256, .inter = 128, .topk = 2 };
    const bytes = try fixture.build(a, .{ .seed = 77 });
    defer a.free(bytes);
    const views = try shards.open(a, bytes, g);
    defer views.deinit(a);
    var descs: [shards.projections * 4]shards.Desc = undefined;
    try shards.describe(views, &descs);
    const h = views.shard.header;
    var x: [256]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(5);
    for (&x) |*v| v.* = prng.random().float(f32) * 2 - 1;
    for (views.routed, 0..) |e, i| for ([_]shards.Projection{ .gate, .up, .down }, [_]@TypeOf(e.gate){ e.gate, e.up, e.down }) |p, m| {
        const d = descs[shards.descOffset(g.experts, p) / @sizeOf(shards.Desc) + i];
        try t.expectEqual(m.flags, d.flags);
        const n_words: usize = @intCast(try format.tensorU32Words(m.r, m.c, d.rate_x2));
        const words = std.mem.bytesAsSlice(u32, bytes[@intCast(h.off_weights + d.word_off * 4)..][0 .. n_words * 4]);
        const scales = halves(bytes, h.off_scales + @as(u64, d.sc_off) * 2, @intCast(format.matScales(m.r, m.c)));
        const su = halves(bytes, h.off_su_sv + @as(u64, d.su_off) * 2, m.c);
        const sv = halves(bytes, h.off_su_sv + @as(u64, d.sv_off) * 2, m.r);
        try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(views.shard.tensorWords(m)), std.mem.sliceAsBytes(words)));
        try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(views.shard.tensorScales(m)), std.mem.sliceAsBytes(scales)));
        var by_desc: [256]f64 = undefined;
        var by_meta: [256]f64 = undefined;
        try format.matvecRef(words, scales, m.r, m.c, d.rate_x2, su, sv, x[0..m.c], true, by_desc[0..m.r]);
        try shards.matvec(views.shard, m, x[0..m.c], by_meta[0..m.r]);
        try t.expectEqualSlices(u64, @ptrCast(by_meta[0..m.r]), @ptrCast(by_desc[0..m.r]));
    };
}

/// The dense matrix the shard stores, decoded tile by tile: diag(S_v) H Q H diag(S_u) with H the block FWHT-128.
fn dense(a: std.mem.Allocator, shard: format.Tfp6Shard, m: *align(1) const format.Tfp6TensorMeta) ![]f64 {
    const q = try a.alloc(f64, @as(usize, m.r) * m.c);
    errdefer a.free(q);
    const rp = try format.rateSpec(m.rate_x2);
    const words = shard.tensorWords(m);
    const scales = shard.tensorScales(m);
    const nbc = m.c / 128;
    var tile: [256]i8 = undefined;
    for (0..m.r / 128) |br| for (0..nbc) |bc| {
        const idx = br * nbc + bc;
        const s = @as(f64, @floatCast(@as(f16, @bitCast(scales[idx])))) * @as(f64, rp.unitF32());
        for (0..8) |tc8| for (0..8) |tr8| {
            try format.decodeTileI8(words[idx * rp.block128Words() + (8 * tc8 + tr8) * rp.w_tot ..][0..rp.w_tot], m.rate_x2, &tile, null);
            for (0..16) |lr| for (0..16) |lc| {
                q[(br * 128 + tr8 * 16 + lr) * m.c + bc * 128 + tc8 * 16 + lc] = @as(f64, @floatFromInt(tile[lr * 16 + lc])) * s;
            };
        };
    };
    var col: [128]f64 = undefined;
    for (0..m.r) |r| for (0..nbc) |bc| {
        const row = q[r * m.c + bc * 128 ..][0..128];
        format.fwht128(row);
        for (row, 0..) |*v, j| v.* *= @floatCast(@as(f16, @bitCast(shard.tensorSu(m).?[bc * 128 + j])));
    };
    for (0..m.c) |c| for (0..m.r / 128) |br| {
        for (&col, 0..) |*v, j| v.* = q[(br * 128 + j) * m.c + c];
        format.fwht128(&col);
        for (col, 0..) |v, j| q[(br * 128 + j) * m.c + c] = v * @as(f64, @floatCast(@as(f16, @bitCast(shard.tensorSv(m).?[br * 128 + j]))));
    };
    return q;
}

test "TFQ6 dequantized projections equal the format reference's unquantized-activation product" {
    const a = t.allocator;
    const bytes = try fixture.build(a, .{ .seed = 91 });
    defer a.free(bytes);
    const views = try shards.open(a, bytes, .{ .experts = 4, .hidden = 256, .inter = 128, .topk = 2 });
    defer views.deinit(a);
    var x: [256]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(17);
    for (&x) |*v| v.* = prng.random().float(f32) * 2 - 1;
    for ([_]*align(1) const format.Tfp6TensorMeta{ views.routed[2].gate, views.routed[3].down }) |m| {
        const q = try dense(a, views.shard, m);
        defer a.free(q);
        var want: [256]f64 = undefined;
        try format.matvecRef(views.shard.tensorWords(m), views.shard.tensorScales(m), m.r, m.c, m.rate_x2, views.shard.tensorSu(m), views.shard.tensorSv(m), x[0..m.c], false, want[0..m.r]);
        for (0..m.r) |r| {
            var got: f64 = 0;
            for (0..m.c) |c| got += q[r * m.c + c] * x[c];
            try t.expectApproxEqRel(want[r], got, 1e-9);
        }
    }
}

test "TFQ6 expert activation is Mini's softcapped SwiGLU on BF16 sums, with one BF16 rounding" {
    var prng = std.Random.DefaultPrng.init(0xACE);
    const r = prng.random();
    for (0..20000) |_| {
        const g = (r.float(f32) * 2 - 1) * 12;
        const u = (r.float(f32) * 2 - 1) * 60;
        const want: f32 = @floatCast(loop_model.expertActivation(loop_model.bf16(g), loop_model.bf16(u)));
        try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(shards.act(g, u, 4, 25))));
    }
    try t.expectEqual(@as(f32, 0), shards.act(0, 7, 4, 25));
}

test "TFQ6 expert reference runs gate, up, the activation and down in that order" {
    const a = t.allocator;
    const bytes = try fixture.build(a, .{ .seed = 5 });
    defer a.free(bytes);
    const views = try shards.open(a, bytes, .{ .experts = 4, .hidden = 256, .inter = 128, .topk = 2 });
    defer views.deinit(a);
    var x: [256]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) / 16;
    var out: [256]f64 = undefined;
    try shards.expertRef(a, views.shard, views.routed[1], &x, 4, 25, &out);
    var g: [128]f64 = undefined;
    var u: [128]f64 = undefined;
    var h: [128]f32 = undefined;
    try shards.matvec(views.shard, views.routed[1].gate, &x, &g);
    try shards.matvec(views.shard, views.routed[1].up, &x, &u);
    for (&h, g, u) |*v, gv, uv| v.* = shards.act(@floatCast(gv), @floatCast(uv), 4, 25);
    var want: [256]f64 = undefined;
    try shards.matvec(views.shard, views.routed[1].down, &h, &want);
    try t.expectEqualSlices(u64, @ptrCast(&want), @ptrCast(&out));
    var nonzero = false;
    for (out) |v| nonzero = nonzero or v != 0;
    try t.expect(nonzero);
}

test "TFQ6 Metal store sizing counts maps, descriptors and the launch scratch at Mini geometry" {
    const g: shards.Geometry = .{ .experts = 128, .hidden = 2304, .inter = 1152, .topk = 8 };
    try g.check();
    try t.expectEqual(@as(u64, 15360), shards.descriptorBytes(128));
    try t.expectEqual(@as(u64, 640), shards.routedTiles(1024, g));
    try t.expectEqual(@as(u64, 129), shards.routedTiles(1, g));
    try t.expectEqual(@as(u64, 10240 + 32768), shards.scratchBytes(1024, g));
    try t.expectEqual(@as(u64, 7 << 30) + 24 * 15360 + 43008, shards.storeBytes(7 << 30, 24, 1024, g));
    try t.expectEqual(@as(usize, 1 * 128 * 40), shards.descOffset(128, .up));
    try t.expectEqual(@as(usize, 2 * 128 * 40), shards.descOffset(128, .down));
    try t.expectError(error.InvalidTfq6Geometry, (shards.Geometry{ .experts = 128, .hidden = 2304, .inter = 1100, .topk = 8 }).check());
    try t.expectError(error.InvalidTfq6Geometry, (shards.Geometry{ .experts = 4, .hidden = 2304, .inter = 1152, .topk = 8 }).check());

    var d = try Tmp.init();
    defer d.deinit();
    try fixture.writeLayers(t.allocator, t.io, d.tmp.dir, 2, .{});
    const one = try fixture.build(t.allocator, .{});
    defer t.allocator.free(one);
    try t.expectEqual(@as(u64, 2 * one.len), try shards.shardBytes(t.allocator, t.io, d.path, 2));
    try t.expectError(error.MissingTfq6Shard, shards.shardBytes(t.allocator, t.io, d.path, 3));
    try d.tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01.tffp6", .data = one[0 .. one.len - 8] });
    try t.expectError(error.InvalidTfq6Shard, shards.shardBytes(t.allocator, t.io, d.path, 2));
}

test "TFQ6 activation rounding to BF16 is nearest with ties to even" {
    const cases = [_][2]u32{ .{ 0x3F808000, 0x3F800000 }, .{ 0x3F818000, 0x3F820000 }, .{ 0x3F808001, 0x3F810000 }, .{ 0xBF817FFF, 0xBF810000 } };
    for (cases) |c| try t.expectEqual(c[1], @as(u32, @bitCast(shards.roundBf16(@bitCast(c[0])))));
}

test "Metal Model.load TFQ6 admission rejects mixed safetensors before planning" {
    const admission = @import("metal/tfq6_admission.zig");
    var d = try Tmp.init();
    defer d.deinit();
    const path = try std.fmt.allocPrintSentinel(t.allocator, "{s}/weights.safetensors", .{d.path}, 0);
    defer t.allocator.free(path);
    const files = [_][:0]const u8{path};
    try t.expect(!try admission.selected(t.allocator, t.io, d.path, &files, 2));
    try fixture.writeLayers(t.allocator, t.io, d.tmp.dir, 2, .{});
    for ([_]bool{ false, true }) |mixed| {
        const name = if (mixed) "model.llm.layers.1.mlp.experts.w13_weight" else "model.llm.norm.weight";
        const json = try std.fmt.allocPrint(t.allocator, "{{\"{s}\":{{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}}}", .{name});
        defer t.allocator.free(json);
        const data = try t.allocator.alloc(u8, 8 + json.len + 1);
        defer t.allocator.free(data);
        std.mem.writeInt(u64, data[0..8], json.len, .little);
        @memcpy(data[8..][0..json.len], json);
        data[data.len - 1] = 0;
        try d.tmp.dir.writeFile(t.io, .{ .sub_path = "weights.safetensors", .data = data });
        if (mixed) {
            try t.expectError(error.AmbiguousExpertFormat, admission.selected(t.allocator, t.io, d.path, &files, 2));
        } else try t.expect(try admission.selected(t.allocator, t.io, d.path, &files, 2));
    }
    const source = @embedFile("metal/model.zig");
    try t.expect(std.mem.indexOf(u8, source, "tfp6_admission.selected").? < std.mem.indexOf(u8, source, "m.weight_plan =").?);
}
