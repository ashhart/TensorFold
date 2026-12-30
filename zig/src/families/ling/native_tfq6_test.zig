//! Tiny TFQ6 files built in memory: what Ling's loader takes from them and what it refuses. No GPU.
const std = @import("std");
const tfq6 = @import("tfq6");
const native = @import("native_tfq6.zig");
const mtl = @import("metal");
const Why = @import("config.zig").Why;

const format = tfq6.format;
const t = std.testing;
const page = format.align_16k;

pub const Spec = struct { name: []const u8, r: u32, c: u32, orig_r: u32 = 0, orig_c: u32 = 0, rate: u32 = 12, flags: u32 = 0 };

/// A valid shard holding `specs` with random words; core has no public writer, so this follows its format test.
pub fn build(a: std.mem.Allocator, specs: []const Spec, seed: u64) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var scales: u64 = 0;
    var signs: u64 = 0;
    var words: u64 = 0;
    for (specs) |s| {
        scales += format.matScales(s.r, s.c);
        if (s.flags & format.flag_has_su != 0) signs += s.c;
        if (s.flags & format.flag_has_sv != 0) signs += s.r;
        words += try format.tensorU32Words(s.r, s.c, s.rate);
    }
    const off_scales = format.alignUp16k(64 + specs.len * @sizeOf(format.Tfp6TensorMeta));
    const off_signs = format.alignUp16k(off_scales + scales * 2);
    const off_words = format.alignUp16k(off_signs + signs * 2 + 1);
    const buf = try a.alloc(u8, @intCast(format.alignUp16k(off_words + words * 4)));
    errdefer a.free(buf);
    @memset(buf, 0);
    for (std.mem.bytesAsSlice(u16, buf[@intCast(off_scales)..][0..@intCast(scales * 2)])) |*v| v.* = @bitCast(@as(f16, 0.125));
    for (std.mem.bytesAsSlice(u16, buf[@intCast(off_signs)..][0..@intCast(signs * 2)])) |*v| v.* = @bitCast(@as(f16, if (rng.boolean()) 1.0 else -1.0));
    for (std.mem.bytesAsSlice(u32, buf[@intCast(off_words)..][0..@intCast(words * 4)])) |*v| v.* = rng.int(u32);
    var sc: u32 = 0;
    var sg: u32 = 0;
    var wd: u64 = 0;
    for (specs, 0..) |s, i| {
        var m = std.mem.zeroes(format.Tfp6TensorMeta);
        @memcpy(m.name[0..s.name.len], s.name);
        m.r = s.r;
        m.c = s.c;
        m.orig_r = s.orig_r;
        m.orig_c = s.orig_c;
        m.rate_x2 = s.rate;
        m.flags = s.flags;
        m.sc_off = sc;
        sc += @intCast(format.matScales(s.r, s.c));
        if (s.flags & format.flag_has_su != 0) {
            m.su_off = sg;
            sg += s.c;
        }
        if (s.flags & format.flag_has_sv != 0) {
            m.sv_off = sg;
            sg += s.r;
        }
        m.word_off = wd;
        m.word_count = try format.tensorU32Words(s.r, s.c, s.rate);
        wd += m.word_count;
        m.weight_xxh64 = std.hash.XxHash64.hash(0, buf[@intCast(off_words + m.word_off * 4)..][0..@intCast(m.word_count * 4)]);
        @memcpy(buf[64 + i * @sizeOf(format.Tfp6TensorMeta) ..][0..@sizeOf(format.Tfp6TensorMeta)], std.mem.asBytes(&m));
    }
    const any_a8 = for (specs) |s| {
        if (s.flags & format.flag_a8_hadamard != 0) break true;
    } else false;
    const h: format.Tfp6Header = .{ .magic = format.magic_tfp6, .version = format.format_version, .num_tensors = @intCast(specs.len), .flags = if (any_a8) format.flag_a8_hadamard else 0, .off_meta = 64, .off_scales = off_scales, .off_su_sv = off_signs, .off_weights = off_words, .total_scale_halfs = scales, .total_weight_words = words };
    @memcpy(buf[0..64], std.mem.asBytes(&h));
    return buf;
}

pub const both = format.flag_has_su | format.flag_has_sv;

test "Ling TFQ6 dense: a tiny shard round trip gives each matrix's words, scales and signs, padded or not" {
    const a = t.allocator;
    const specs = [_]Spec{
        .{ .name = "model.layers.0.attention.f_proj", .r = 128, .c = 256, .flags = both },
        .{ .name = "model.layers.0.attention.b_proj", .r = 128, .c = 128, .orig_r = 100, .rate = 7 },
    };
    const buf = try build(a, &specs, 1);
    defer a.free(buf);
    const view = try format.validateTfp6Shard(buf);
    var why: Why = .{};

    const f = (try native.place(view, specs[0].name, 128, 256, &why)).?;
    const fm = view.find(specs[0].name).?;
    try t.expectEqual(@intFromPtr(view.tensorWords(fm).ptr) - @intFromPtr(buf.ptr), f.words);
    try t.expectEqual(@intFromPtr(view.tensorScales(fm).ptr) - @intFromPtr(buf.ptr), f.scales);
    try t.expectEqual(@intFromPtr(view.tensorSu(fm).?.ptr) - @intFromPtr(buf.ptr), f.su.?);
    try t.expectEqual(@intFromPtr(view.tensorSv(fm).?.ptr) - @intFromPtr(buf.ptr), f.sv.?);
    try t.expectEqual(@as(u32, 12), f.rate_x2);

    const b = (try native.place(view, specs[1].name, 100, 128, &why)).?;
    try t.expect(b.su == null and b.sv == null);
    try t.expectEqual([4]u32{ 128, 128, 100, 128 }, [4]u32{ b.r, b.c, b.orig_r, b.orig_c });
    try t.expectEqual(@as(u32, 7), b.rate_x2);

    // core's reference product runs on exactly the views the offsets name
    var x: [256]f32 = @splat(0.25);
    var y: [128]f64 = undefined;
    try format.matvecRef(view.tensorWords(fm), view.tensorScales(fm), 128, 256, 12, view.tensorSu(fm), view.tensorSv(fm), &x, false, &y);
    for (y) |v| try t.expect(std.math.isFinite(v));

    // a module no shard holds comes from the safetensors: not an error here
    try t.expectEqual(@as(?native.Place, null), try native.place(view, "model.layers.0.attention.o_proj", 128, 128, &why));
    try t.expectEqual(@as(usize, 0), why.text().len);
}

test "Ling TFQ6 dense: another shape, low or mixed rates and A8 inputs are refused by name" {
    const a = t.allocator;
    const name = "model.layers.1.mlp.gate_proj";
    var why: Why = .{};
    {
        const buf = try build(a, &.{.{ .name = name, .r = 256, .c = 128 }}, 2);
        defer a.free(buf);
        const view = try format.validateTfp6Shard(buf);
        try t.expectError(error.InvalidTfq6Geometry, native.place(view, name, 128, 128, &why));
        try t.expect(std.mem.indexOf(u8, why.text(), "is 256x128 in the TFQ6 file, the config wants 128x128") != null);
        // mixed row-block rates: the flag alone, on a copy of the metadata
        var metas = [1]format.Tfp6TensorMeta{view.metas[0]};
        metas[0].flags |= format.flag_per_rowblk_rate;
        var mixed = view;
        mixed.metas = &metas;
        try t.expectError(error.UnsupportedTfq6Form, native.place(mixed, name, 256, 128, &why));
    }
    const cases = [_]Spec{
        .{ .name = name, .r = 128, .c = 128, .rate = 2 },
        .{ .name = name, .r = 128, .c = 128, .flags = format.flag_a8_hadamard },
    };
    for (cases) |spec| {
        const buf = try build(a, &.{spec}, 3);
        defer a.free(buf);
        why = .{};
        try t.expectError(error.UnsupportedTfq6Form, native.place(try format.validateTfp6Shard(buf), name, 128, 128, &why));
        try t.expect(std.mem.indexOf(u8, why.text(), name) != null);
    }
}

pub fn expertSpecs(comptime experts: usize, hidden: u32, inter: u32, rate: u32, flags: u32) [experts * 3]Spec {
    var out: [experts * 3]Spec = undefined;
    inline for (0..experts) |e| {
        out[e * 3] = .{ .name = std.fmt.comptimePrint("e{d:0>3}.gate", .{e}), .r = inter, .c = hidden, .rate = rate, .flags = flags };
        out[e * 3 + 1] = .{ .name = std.fmt.comptimePrint("e{d:0>3}.up", .{e}), .r = inter, .c = hidden, .rate = rate, .flags = flags };
        out[e * 3 + 2] = .{ .name = std.fmt.comptimePrint("e{d:0>3}.down", .{e}), .r = hidden, .c = inter, .rate = rate, .flags = flags };
    }
    return out;
}

test "Ling TFQ6 experts: a tiny layer round trip fills the descriptors the shared kernels read" {
    const a = t.allocator;
    const specs = expertSpecs(2, 128, 256, 5, both);
    const buf = try build(a, &specs, 4);
    defer a.free(buf);
    var descs: [2]native.ExpertDesc = undefined;
    var why: Why = .{};
    const h = try native.describeAll(a, buf, .{ .experts = 2, .hidden = 128, .intermediate = 256 }, &descs, "moe_L04.tffp6", &why);
    const view = try format.validateTfp6Shard(buf);
    try t.expectEqual(view.header.off_weights, h.off_weights);
    for (descs, 0..) |d, e| for ([3][]const u8{ "gate", "up", "down" }, 0..) |part, i| {
        var name: [16]u8 = undefined;
        const m = view.find(try std.fmt.bufPrint(&name, "e{d:0>3}.{s}", .{ e, part })).?;
        try t.expectEqual(m.word_off, d.w_off[i]);
        try t.expectEqual(m.sc_off, d.sc_off[i]);
        try t.expectEqual(m.su_off, d.su_off[i]);
        try t.expectEqual(m.sv_off, d.sv_off[i]);
        try t.expectEqual(@as(u8, 5), d.rate_x2[i]);
        // gate and up carry their own sign vectors here, so their input rotation is not shared
        try t.expectEqual(@as(u8, 0), d.flags);
    };
    // without sign vectors gate and up share one rotation
    const plain = expertSpecs(1, 128, 128, 6, 0);
    const buf2 = try build(a, &plain, 5);
    defer a.free(buf2);
    _ = try native.describeAll(a, buf2, .{ .experts = 1, .hidden = 128, .intermediate = 128 }, descs[0..1], "moe_L05.tffp6", &why);
    try t.expectEqual(@as(u8, 1), descs[0].flags);
    try t.expectEqual(format.no_vec, descs[0].su_off[2]);
}

test "Ling TFQ6 experts: cut, damaged, short of experts, other sizes and A8 files are refused by name" {
    const a = t.allocator;
    const specs = expertSpecs(2, 128, 256, 5, both);
    const buf = try build(a, &specs, 6);
    defer a.free(buf);
    var descs: [3]native.ExpertDesc = undefined;
    var why: Why = .{};
    const g: native.Geometry = .{ .experts = 2, .hidden = 128, .intermediate = 256 };

    // truncated: a whole page short, and not on a page boundary
    try t.expectError(error.InvalidTfq6Shard, native.describeAll(a, buf[0 .. buf.len - page], g, descs[0..2], "moe_L09.tffp6", &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "moe_L09.tffp6 is damaged or cut short") != null);
    try t.expectError(error.InvalidTfq6Shard, native.describeAll(a, buf[0 .. buf.len - 100], g, descs[0..2], "moe_L09.tffp6", &why));
    try t.expectError(error.InvalidTfq6Shard, native.describeAll(a, buf[0..32], g, descs[0..2], "moe_L09.tffp6", &why));
    // one flipped weight bit
    buf[buf.len - page] ^= 1;
    try t.expectError(error.Tfq6ChecksumMismatch, native.describeAll(a, buf, g, descs[0..2], "moe_L09.tffp6", &why));
    buf[buf.len - page] ^= 1;
    _ = try native.describeAll(a, buf, g, descs[0..2], "moe_L09.tffp6", &why);

    // the config wants three experts, or another width
    why = .{};
    try t.expectError(error.InvalidTfq6ExpertCount, native.describeAll(a, buf, .{ .experts = 3, .hidden = 128, .intermediate = 256 }, &descs, "moe_L09.tffp6", &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "does not hold 3 experts of 256x128") != null);
    try t.expectError(error.InvalidTfq6Geometry, native.describeAll(a, buf, .{ .experts = 2, .hidden = 128, .intermediate = 128 }, descs[0..2], "moe_L09.tffp6", &why));

    // A8 experts are another kernel family's form
    const a8 = expertSpecs(1, 128, 128, 8, format.flag_a8_hadamard);
    const buf2 = try build(a, &a8, 7);
    defer a.free(buf2);
    why = .{};
    try t.expectError(error.UnsupportedTfq6Form, native.describeAll(a, buf2, .{ .experts = 1, .hidden = 128, .intermediate = 128 }, descs[0..1], "moe_L10.tffp6", &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "moe_L10.tffp6: only uniform-rate A16 experts") != null);
}

test "Ling TFQ6 files: a shard cut short on disk is refused though its mapping is a whole page longer" {
    const a = t.allocator;
    const io = t.io;
    const specs = expertSpecs(2, 128, 256, 5, both);
    const buf = try build(a, &specs, 8);
    defer a.free(buf);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var descs: [2]native.ExpertDesc = undefined;
    const g: native.Geometry = .{ .experts = 2, .hidden = 128, .intermediate = 256 };
    for ([_]usize{ 0, 100, page }) |cut| {
        try tmp.dir.writeFile(io, .{ .sub_path = "moe_L04.tffp6", .data = buf[0 .. buf.len - cut] });
        var name: [std.fs.max_path_bytes]u8 = undefined;
        const path = try std.fmt.bufPrintSentinel(&name, ".zig-cache/tmp/{s}/moe_L04.tffp6", .{&tmp.sub_path}, 0);
        const file = try mtl.MappedFile.open(path);
        defer file.deinit();
        // 100 bytes short still maps every page of the whole file, the missing end read as zeros
        try t.expectEqual(buf.len - @as(usize, if (cut == page) page else 0), file.bytes.len);
        try t.expectEqual(buf.len - cut, native.written(file).len);
        var why: Why = .{};
        if (cut == 0) {
            _ = try format.validateTfp6Shard(native.written(file));
            _ = try native.describeAll(a, native.written(file), g, &descs, "moe_L04.tffp6", &why);
        } else {
            try t.expectError(error.InvalidTfq6Shard, format.validateTfp6Shard(native.written(file)));
            try t.expectError(error.InvalidTfq6Shard, native.describeAll(a, native.written(file), g, &descs, "moe_L04.tffp6", &why));
            try t.expect(std.mem.indexOf(u8, why.text(), "moe_L04.tffp6 is damaged or cut short") != null);
        }
    }
}

test "Ling TFQ6 experts: mixed rates and padded shapes are refused in the descriptor" {
    var metas = [3]format.Tfp6TensorMeta{ std.mem.zeroes(format.Tfp6TensorMeta), std.mem.zeroes(format.Tfp6TensorMeta), std.mem.zeroes(format.Tfp6TensorMeta) };
    for (&metas) |*m| {
        m.r = 128;
        m.c = 128;
        m.rate_x2 = 5;
    }
    const x: tfq6.layout.Expert = .{ .gate = &metas[0], .up = &metas[1], .down = &metas[2] };
    _ = try native.describe(x);
    for (&metas) |*m| {
        m.flags = format.flag_per_rowblk_rate;
        try t.expectError(error.UnsupportedTfq6Form, native.describe(x));
        m.flags = 0;
        m.orig_r = 100;
        try t.expectError(error.InvalidTfq6Geometry, native.describe(x));
        m.orig_r = 0;
        for ([_]u32{ 0, 13 }) |rate| {
            m.rate_x2 = rate;
            try t.expectError(error.InvalidTfq6Rate, native.describe(x));
        }
        m.rate_x2 = 5;
    }
}

test "Ling TFQ6 scratch: a 512-row step's rotations and the routed experts' slices never overlap" {
    const rows = 512;
    const hidden = 4096;
    // KDA's step: q, k, v, f and g read the same rows, q and f through the same signs; then one wide matrix
    const cap = rows * 4 * hidden * 4;
    var r: native.Rotations = .{};
    const key = struct {
        fn f(su: usize, c: u32) native.Rotations.Key {
            return .{ .x = 1, .x_off = 0, .signs = 7, .su = su, .c = c, .orig_c = c };
        }
    }.f;
    var ends: [4]usize = undefined;
    for ([_]usize{ 0, 4096, 8192, 12288 }, &ends, 0..) |su, *end, i| {
        const slot = r.place(key(su, hidden), rows, cap).?;
        try t.expect(slot.fresh);
        try t.expectEqual(i * rows * hidden * 4, slot.at);
        end.* = slot.at + rows * hidden * 4;
    }
    try t.expectEqual(cap, ends[3]);
    // the same input again shares its slice; other rows, or other signs, do not, and no fifth slice fits
    try t.expectEqual(native.Rotations.Slot{ .at = 0, .fresh = false }, r.place(key(0, hidden), rows, cap).?);
    var other = key(0, hidden);
    other.x_off = 8;
    try t.expectEqual(@as(?native.Rotations.Slot, null), r.place(other, rows, cap));
    try t.expectEqual(@as(?native.Rotations.Slot, null), r.place(key(16384, 128), 1, cap));
    try t.expectEqual(@as(usize, 4), r.n);
    // a full list refuses even where bytes remain
    var full: native.Rotations = .{};
    for (0..native.Rotations.max) |i| try t.expect(full.place(key(i, 128), 1, cap).?.fresh);
    try t.expectEqual(@as(?native.Rotations.Slot, null), full.place(key(99, 128), 1, cap));

    // sized for its widest step, at 32 rows as at 512, the scratch holds every small step's split sums too
    const steps = [_]native.Rotations.Step{
        .{ .cols = 5 * hidden, .out = 5 * 8192 }, // KDA: q, k, v, f, g
        .{ .cols = 2 * hidden, .out = 2 * 10240 }, // a dense MLP's gate and up
        .{ .cols = 10240, .out = hidden }, // its down
        .{ .cols = 2 * hidden, .out = 1536 + 576 }, // MLA's first products
    };
    var widest: native.Rotations.Step = .{};
    for (steps) |step| widest = widest.widest(step);
    try t.expectEqual(native.Rotations.Step{ .cols = 5 * hidden, .out = 5 * 8192 }, widest);
    for ([_]usize{ 32, rows }) |rows_max| {
        const room = native.Rotations.scratchBytes(rows_max, widest);
        for (steps) |step| for (1..rows_max + 1) |n| {
            var one: native.Rotations = .{};
            try t.expect(one.place(.{ .x = 1, .x_off = 0, .signs = 0, .su = null, .c = step.cols, .orig_c = step.cols }, n, room) != null);
            const small = n <= 16 and (step.out <= 128 * 128 or n <= 2);
            try t.expectEqual(small, one.splits(n, step.out, room));
            if (small) try t.expect(one.used + n * step.out * 4 <= room);
        };
    }
    // a graph whose widest step is one narrow, tall matrix: the sums need the room added for them, to the byte
    const lone: native.Rotations.Step = .{ .cols = hidden, .out = 128 * 128 };
    var tall: native.Rotations = .{};
    _ = tall.place(.{ .x = 1, .x_off = 0, .signs = 0, .su = null, .c = hidden, .orig_c = hidden }, 16, cap).?;
    try t.expect(tall.splits(16, lone.out, native.Rotations.scratchBytes(32, lone)));
    try t.expect(!tall.splits(16, lone.out, 32 * hidden * 4));
    var wide: native.Rotations = .{};
    _ = wide.place(.{ .x = 1, .x_off = 0, .signs = 0, .su = null, .c = 32768 + 128, .orig_c = 32768 + 128 }, 1, cap).?;
    try t.expect(!wide.splits(1, 128, cap));
    // without a rotated input there is nothing to split, and sums that do not fit are refused
    const none: native.Rotations = .{};
    try t.expect(!none.splits(1, 128, cap));
    try t.expect(!r.splits(1, 128, cap));

    // the routed experts at Ling-3.3-flash's sizes: each slice ends where the next begins or before, in order
    const s = native.ExpertScratch.of(rows, 8, hidden, 1280);
    const sizes = native.ExpertScratch.sizes(rows, 8, hidden, 1280);
    for (s.at, sizes, 0..) |at, n, i| {
        try t.expectEqual(@as(usize, 0), at % 256);
        try t.expect(at + n <= if (i + 1 < s.at.len) s.at[i + 1] else s.bytes);
    }
    // 4096 pairs: gate and up inputs are BF16 rows a pair, their products FP32 for both, the down products FP32
    try t.expectEqual(@as(usize, 4096 * hidden * 2), sizes[4]);
    try t.expectEqual(@as(usize, 4096 * 1280 * 8), sizes[6]);
    try t.expectEqual(@as(usize, 4096 * hidden * 4), sizes[8]);
}

test "Ling TFQ6 experts: the window kernels take a layer of 2.5-bit experts of their sizes only" {
    var d: [2]native.ExpertDesc = @splat(std.mem.zeroes(native.ExpertDesc));
    for (&d) |*x| x.rate_x2 = @splat(5);
    try t.expect(native.windowed(&d, 4096, 1280));
    try t.expect(!native.windowed(&d, 2048, 1280));
    try t.expect(!native.windowed(&d, 4096, 1024));
    d[1].rate_x2[2] = 6;
    try t.expect(!native.windowed(&d, 4096, 1280));
}
