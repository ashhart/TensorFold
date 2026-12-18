//! Published metadata predicates only; synthetic payload controls never stand in for missing checkpoint bytes.
const std = @import("std");
const host = @import("dsv41");
const facts = @import("dsv41_published");
const admission = @import("load_admission.zig");
const weights = @import("weights.zig");
const x3w = @import("weights_exl3.zig");
const lane = @import("exl3_lane.zig");
const pipelines = @import("pipelines.zig");
const dspark_weights = @import("dspark_weights.zig");
const x3 = @import("exl3_proj").exl3_projection;
const t = std.testing;
const Pack = host.pack.Pack;
const Info = host.pack.Info;
const Config = host.config.Config;
const query = "layers.0.attn.wq_a";
const param = "layers.1.engram.q_weight";

fn config(exl3: bool) !Config {
    return Config.parse(t.allocator, if (exl3) facts.exl3_config else facts.fp8_config);
}

/// File positions are unused: no mapped placement or payload read is performed on this metadata-only pack.
fn pack(exl3: bool) !Pack {
    var p = Pack.init(t.allocator);
    errdefer p.deinit();
    const a = p.arena.allocator();
    const text = if (exl3) facts.exl3_tensors else facts.fp8_tensors;
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
    if (parsed.object.get("schema_version").?.integer != 1) return error.FixtureVersion;
    var it = parsed.object.get("tensors").?.object.iterator();
    while (it.next()) |entry| {
        const v = entry.value_ptr.object;
        const shape = v.get("shape").?.array.items;
        const offsets = v.get("data_offsets").?.array.items;
        const dtype = host.pack.DType.parse(v.get("dtype").?.string) orelse return error.FixtureDType;
        const shard = v.get("shard").?.string;
        const file: u32 = for (p.files.items, 0..) |name, i| {
            if (std.mem.eql(u8, name, shard)) break @intCast(i);
        } else blk: {
            const id: u32 = @intCast(p.files.items.len);
            try p.files.append(a, shard);
            break :blk id;
        };
        var info: Info = .{
            .file = file,
            .dtype = dtype,
            .rank = @intCast(shape.len),
            .shape = @splat(0),
            .start = 0,
            .nbytes = @intCast(offsets[1].integer - offsets[0].integer),
        };
        var expected: u64 = dtype.size();
        for (shape, 0..) |d, i| {
            info.shape[i] = @intCast(d.integer);
            expected = try std.math.mul(u64, expected, info.shape[i]);
        }
        if (expected != info.nbytes) return error.FixtureExtent;
        try p.names.put(a, entry.key_ptr.*, info);
    }
    return p;
}

fn loader(p: *Pack) weights.Loader {
    return .{ .a = p.arena.allocator(), .pack = p };
}

fn named(p: *Pack, prefix: []const u8, suffix: []const u8) ![]const u8 {
    return std.fmt.allocPrint(p.arena.allocator(), "{s}.{s}", .{ prefix, suffix });
}

fn tensor(p: *Pack, prefix: []const u8, suffix: []const u8) !*Info {
    return p.names.getPtr(try named(p, prefix, suffix)) orelse error.FixtureTensor;
}

fn add(p: *Pack, prefix: []const u8, suffix: []const u8, info: Info) !void {
    try p.names.put(p.arena.allocator(), try named(p, prefix, suffix), info);
}

fn recount(info: *Info) void {
    info.nbytes = info.dtype.size();
    for (info.dims()) |n| info.nbytes *= n;
}

fn paramSpec(c: *const Config) host.names.NativeSpec {
    return .{ .suffix = "engram.q_weight", .store = .param, .rank = 2, .shape = .{ c.hc_mult, c.hidden } };
}

test "published admission: actual config formats and default drafts predicate, without a device" {
    const exl3 = try config(true);
    const fp8 = try config(false);
    try t.expectEqual(host.config.Format.exl3, exl3.format);
    try t.expectEqual(host.config.Format.release_fp8, fp8.format);
    try t.expectEqual(@as(u32, 3), exl3.mtp_layers);
    try pipelines.check(&exl3);
    try pipelines.check(&fp8);
    // both formats run a block drafter: the MTP shapes, not the storage, decide admission
    try admission.checkDrafts(&exl3, true);
    try admission.checkDrafts(&exl3, false);
    try admission.checkDrafts(&fp8, true);
    var no_mtp = exl3;
    no_mtp.mtp_layers = 0;
    try admission.checkDrafts(&no_mtp, true);
    try t.expectError(error.NoDspark, dspark_weights.load(t.allocator, t.io, undefined, undefined, &no_mtp));
    var no_targets = exl3;
    no_targets.dspark_targets = host.config.Ids.of(&.{});
    try t.expectError(error.DsparkOnExl3, admission.checkDrafts(&no_targets, true));
    var no_experts = exl3;
    no_experts.dspark_experts = 0;
    try t.expectError(error.DsparkOnExl3, admission.checkDrafts(&no_experts, true));
    var no_block = exl3;
    no_block.dspark_block = 0;
    try t.expectError(error.DsparkOnExl3, admission.checkDrafts(&no_block, true));
    var wide_block = exl3;
    wide_block.dspark_block = 17;
    try t.expectError(error.DsparkOnExl3, admission.checkDrafts(&wide_block, true));
    var no_picks = exl3;
    no_picks.dspark_topk = 0;
    try t.expectError(error.DsparkOnExl3, admission.checkDrafts(&no_picks, true));
}

test "published admission: EXL3 groups keep real mixed widths instead of a four-bit fallback" {
    var p = try pack(true);
    defer p.deinit();
    const c = try config(true);
    var l = loader(&p);
    const cases = [_]struct { name: []const u8, k: u32, n: u32, halves: u16 }{
        .{ .name = query, .k = c.hidden, .n = c.q_lora, .halves = 8 },
        .{ .name = "layers.0.ffn.experts.0.w1", .k = c.hidden, .n = c.expert_width, .halves = 5 },
        .{ .name = "head", .k = c.hidden, .n = c.vocab, .halves = 12 },
    };
    for (cases) |case| {
        const stored = try host.projection.trellisGroup(&p, case.name);
        try t.expect(stored == .exl3);
        const placed = try x3w.group(&l, case.name, case.k, case.n);
        try t.expectEqual(case.halves, placed.halves);
        try t.expectEqual(x3w.Book.mul1, placed.book);
        try t.expect(!placed.signs);
    }
}

test "published admission: release keeps FP8 projections and its stored MXFP4 expert" {
    var p = try pack(false);
    defer p.deinit();
    const c = try config(false);
    var l = loader(&p);
    const dense = try host.projection.read(&p, query);
    try t.expect(dense == .fp8_block);
    const placed = try l.fp8("layers.0", "attn.wq_a", c.hidden, c.q_lora);
    try t.expectEqual(c.hidden, placed.k);
    try t.expectEqual(c.q_lora, placed.n);
    const expert = try host.projection.read(&p, "layers.0.ffn.experts.0.w1");
    try t.expect(expert == .mxfp4);
    try t.expectEqual(@as(usize, c.hidden), expert.mxfp4.k);
    try t.expectEqual(@as(usize, c.expert_width), expert.mxfp4.n);
    _ = try l.mxfp4("layers.0", 0, .w1, &c);
    try t.expectError(error.UnsupportedProjection, x3w.group(&l, query, c.hidden, c.q_lora));
    var other = try pack(true);
    defer other.deinit();
    var exl3_loader = loader(&other);
    try t.expectError(error.UnsupportedProjection, exl3_loader.fp8("layers.0", "attn.wq_a", c.hidden, c.q_lora));
}

test "published admission: config-derived group capacity and Hadamard shape refusals" {
    var c = try config(true);
    c.o_groups = lane.max_groups + 1;
    try t.expectError(error.UnsupportedShape, lane.check(&c));
    var l: weights.Loader = .{ .a = t.allocator, .pack = undefined };
    try t.expectError(error.UnsupportedShape, x3w.place(&l, t.allocator, "layers.0", &c, 0));
    c = try config(true);
    c.q_lora += 1;
    try t.expectError(error.UnsupportedExl3Shape, lane.check(&c));
}

test "published admission: real group with varied storage, shape and unsupported width" {
    var p = try pack(true);
    defer p.deinit();
    const c = try config(true);
    var l = loader(&p);
    try t.expectError(error.BadProjectionShape, x3w.group(&l, query, c.hidden + 128, c.q_lora));
    const trellis = try tensor(&p, query, "trellis");
    const original = trellis.*;
    trellis.dtype = .bf16;
    try t.expectError(error.BadTrellis, x3w.group(&l, query, c.hidden, c.q_lora));
    trellis.* = original;
    trellis.shape[2] = 20;
    recount(trellis);
    try t.expectError(error.BadTrellis, x3w.group(&l, query, c.hidden, c.q_lora));
    trellis.* = original;
    trellis.shape[2] = 72;
    recount(trellis);
    try t.expectError(error.UnsupportedExl3Width, x3w.group(&l, query, c.hidden, c.q_lora));
}

test "published admission: a removed required trellis never becomes an implicit fallback" {
    var p = try pack(true);
    defer p.deinit();
    const c = try config(true);
    var l = loader(&p);
    try t.expect(p.names.orderedRemove(try named(&p, query, "trellis")));
    try t.expectError(error.MissingTensor, x3w.group(&l, query, c.hidden, c.q_lora));
}

test "published admission: real scales with one malformed dimension or an ambiguous sibling" {
    var p = try pack(true);
    defer p.deinit();
    const c = try config(true);
    var l = loader(&p);
    const su = try tensor(&p, query, "suh");
    const original = su.*;
    su.shape[0] -= 1;
    recount(su);
    try t.expectError(error.BadScales, x3w.group(&l, query, c.hidden, c.q_lora));
    su.* = original;
    var signs = original;
    signs.dtype = .i16;
    signs.shape[0] = c.hidden / 16;
    recount(&signs);
    try add(&p, query, "su", signs);
    try t.expectError(error.AmbiguousScales, x3w.group(&l, query, c.hidden, c.q_lora));
}

test "published admission: biased trellis and malformed or incompatible marker metadata" {
    const c = try config(true);
    {
        var p = try pack(true);
        defer p.deinit();
        var l = loader(&p);
        const bias = (try tensor(&p, query, "svh")).*;
        try add(&p, query, "bias", bias);
        try t.expectError(error.UnsupportedBias, x3w.group(&l, query, c.hidden, c.q_lora));
    }
    {
        var p = try pack(true);
        defer p.deinit();
        var l = loader(&p);
        const marker = try tensor(&p, query, "mul1");
        marker.rank = 1;
        marker.shape[0] = 1;
        try t.expectError(error.BadMarker, x3w.group(&l, query, c.hidden, c.q_lora));
    }
    {
        var p = try pack(true);
        defer p.deinit();
        var l = loader(&p);
        const name = "layers.0.ffn.experts.0.w1";
        const marker = (try tensor(&p, name, "mul1")).*;
        _ = p.names.orderedRemove(try named(&p, name, "mul1"));
        try t.expectError(error.BadMarker, x3w.group(&l, name, c.hidden, c.expert_width));
        try add(&p, name, "mcg", marker);
        const placed = try x3w.group(&l, name, c.hidden, c.expert_width);
        try t.expectEqual(.mcg, placed.book);
        try t.expectEqual(@as(u16, 5), placed.halves);
    }
}

test "published admission: native parameters remain BF16, F16 param variant is refused" {
    for ([_]bool{ true, false }) |exl3| {
        var p = try pack(exl3);
        defer p.deinit();
        const c = try config(exl3);
        const info = p.names.getPtr(param).?;
        try t.expect(info.is(.bf16, &.{ c.hc_mult, c.hidden }));
        var l = loader(&p);
        _ = try l.native("layers.1", paramSpec(&c));
        try t.expectEqual(weights.Into.raw, l.items.items[0].into);
        info.shape[0] += 1;
        recount(info);
        try t.expectError(error.BadNativeTensor, l.native("layers.1", paramSpec(&c)));
        info.shape[0] -= 1;
        recount(info);
        // A synthetic dtype variant selects exact narrowing; this is not a published F32 payload claim.
        info.dtype = .f32;
        recount(info);
        _ = try l.native("layers.1", paramSpec(&c));
        try t.expectEqual(weights.Into.bf16_exact, l.items.items[l.items.items.len - 1].into);
        info.dtype = .f16;
        recount(info);
        try t.expectError(error.UnsupportedNative, l.native("layers.1", paramSpec(&c)));
    }
}

test "published admission: real router gate and bias keep each pack's accepted native dtype" {
    for ([_]bool{ true, false }) |exl3| {
        var p = try pack(exl3);
        defer p.deinit();
        const c = try config(exl3);
        const specs = try host.names.blockNatives(&c, 0);
        var l = loader(&p);
        var checked: usize = 0;
        for (specs.items()) |spec| {
            const gate = std.mem.eql(u8, spec.suffix, "ffn.gate.weight");
            const bias = std.mem.eql(u8, spec.suffix, "ffn.gate.bias");
            if (!gate and !bias) continue;
            const info = try p.need(try named(&p, "layers.0", spec.suffix));
            const dtype: host.pack.DType = if (exl3) .f16 else if (gate) .bf16 else .f32;
            try t.expectEqual(dtype, info.dtype);
            _ = try l.native("layers.0", spec);
            checked += 1;
        }
        try t.expectEqual(@as(usize, 2), checked);
    }
}

test "published admission: top native facts and malformed variants refuse before device access" {
    for ([_]bool{ true, false }) |exl3| {
        const c = try config(exl3);
        for ([_][]const u8{ "embed.weight", "norm.weight", "head.weight" }) |name| {
            if (exl3 and std.mem.eql(u8, name, "head.weight")) continue;
            var p = try pack(exl3);
            defer p.deinit();
            const info = p.names.getPtr(name).?;
            const shape: []const usize = if (std.mem.eql(u8, name, "norm.weight"))
                &.{c.hidden}
            else
                &.{ c.vocab, c.hidden };
            try t.expect(info.is(.bf16, shape));
            info.shape[0] += 1;
            recount(info);
            try t.expectError(error.BadNativeTensor, weights.loadTopFrom(t.allocator, t.io, undefined, &p, &c, null));
        }
    }
}

test "published admission: descriptor stride and scratch arithmetic reject before device access" {
    var p = try pack(true);
    defer p.deinit();
    const c = try config(true);
    var l = loader(&p);
    const placed = try x3w.group(&l, query, c.hidden, c.q_lora);
    var m: x3.Matrix = .{
        .trellis = undefined,
        .suh = undefined,
        .svh = undefined,
        .k = placed.k,
        .n = placed.n,
        .width = .{ .halves = placed.halves },
        .codebook = placed.book,
        .tile_n_stride = 1,
    };
    try t.expectError(error.InvalidExl3Stride, x3.descriptor(m));
    m.tile_n_stride = std.math.maxInt(usize) - 1;
    try t.expectError(error.Overflow, x3.descriptor(m));
    try t.expectError(error.InvalidExl3Rows, x3.scratchBytes(c.hidden, c.q_lora, 0));
    try t.expectError(error.Overflow, x3.scratchBytes(0xffffff80, 0xffffff80, 0xffffff80));
}

test "published admission: mapped shard capacity includes the arena, with one excess shard negative" {
    var p = try pack(true);
    defer p.deinit();
    var l = loader(&p);
    for (0..weights.max_shard_backing) |i| try l.note(.{ .id = @ptrFromInt(0x1000 + i * 16) });
    try l.note(.{ .id = @ptrFromInt(0x1000) });
    try t.expectEqual(@as(u8, weights.max_shard_backing), l.nback);
    try t.expectError(error.TooManyBackingBuffers, l.note(.{ .id = @ptrFromInt(0x2000) }));
}

test "published admission: synthetic marker value control, published marker payload is unavailable" {
    var p = try pack(true);
    defer p.deinit();
    const c = try config(true);
    var l = loader(&p);
    var placed = try x3w.group(&l, query, c.hidden, c.q_lora);
    placed.marker = .{ .off = 0 };
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, x3.format.Mul1Mul, .little);
    try x3w.checkMarker(placed, &bytes);
    bytes[0] ^= 1;
    try t.expectError(error.BadMarker, x3w.checkMarker(placed, &bytes));
}

test "published admission: synthetic F32 exactness control, published parameters do not select it" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const head = "{\"p\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var bytes: [8 + head.len + 4]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], head.len, .little);
    @memcpy(bytes[8..][0..head.len], head);
    std.mem.writeInt(u32, bytes[8 + head.len ..][0..4], 0x3f800001, .little);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = &bytes });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var p = try Pack.open(t.allocator, t.io, dir);
    defer p.deinit();
    var l = loader(&p);
    const placed = try l.add(try p.need("p"), .bf16_exact, 8);
    const out = try t.allocator.alloc(u8, l.size);
    defer t.allocator.free(out);
    try t.expectError(error.InexactNative, l.fill(t.io, out));
    std.mem.writeInt(u32, bytes[8 + head.len ..][0..4], 0x3f800000, .little);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = &bytes });
    try l.fill(t.io, out);
    try t.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, out[placed.off..][0..2], .little));
}
