//! entropy load: coded MXFP4 and FP8 groups read through a Checkpoint bit for bit, and every damage refused.
const std = @import("std");
const testing = std.testing;
const Checkpoint = @import("checkpoint.zig").Checkpoint;
const fixture = @import("checkpoint_fixture.zig");
const load = @import("entropy_weight_load.zig");
const fp8 = @import("quant/fp8.zig");

const fp8_module = "model.layers.0.mlp.down_proj";
const fp8_weight = fp8_module ++ ".weight";
const gpt_blocks = "model.layers.0.mlp.experts.gate_up_proj_blocks";
const gpt_scales = "model.layers.0.mlp.experts.gate_up_proj_scales";
const ds_weight = "layers.3.ffn.experts.0.w1.weight";
const ds_scale = "layers.3.ffn.experts.0.w1.scale";
const coded_names = [_][]const u8{ fp8_weight, gpt_blocks, gpt_scales, ds_weight, ds_scale };

/// Codes as checkpoints hold them: exponents and magnitudes leaning small, NaN-free FP8, E8M0 scales near 2^0.
const Weights = struct {
    fp8_codes: [64 * 256]u8,
    gpt_codes: [2 * 32 * 4 * 16]u8,
    gpt_scales: [2 * 32 * 4]u8,
    ds_codes: [32 * 64]u8,
    ds_scales: [32 * 4]u8,

    fn init(seed: u64) Weights {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        var w: Weights = undefined;
        for (&w.fp8_codes) |*c| {
            const e: u8 = @min(15, 4 + r.uintLessThan(u8, 4) + r.uintLessThan(u8, 5));
            c.* = (r.int(u8) & 0x87) | (e << 3);
            if (c.* & 0x7F == 0x7F) c.* -= 1;
        }
        for ([_][]u8{ &w.gpt_codes, &w.ds_codes }) |codes| for (codes) |*c| {
            c.* = (r.int(u8) & 0x88) | r.uintLessThan(u8, 5) | (r.uintLessThan(u8, 6) << 4);
        };
        for ([_][]u8{ &w.gpt_scales, &w.ds_scales }) |scales| for (scales) |*s| {
            s.* = 118 + r.uintLessThan(u8, 12);
        };
        return w;
    }
};

const fp8_scale_inv = [_]f32{ 0.0123, 0.5 };
const norm = [_]u8{ 0x80, 0x3f, 0x00, 0x40, 0x40, 0x40, 0x80, 0xbf };

fn layout(dtype: []const u8, dims: []const usize) load.Layout {
    var l: load.Layout = .{ .dtype = load.dtypeTag(@import("safetensors.zig").DType.parse(dtype).?), .rank = @intCast(dims.len) };
    for (dims, 0..) |d, i| l.dims[i] = @intCast(d);
    return l;
}

const Folder = struct {
    tmp: testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    w: *Weights,
    path: [64]u8 = undefined,

    fn init() !Folder {
        var f: Folder = .{ .tmp = testing.tmpDir(.{}), .arena = .init(testing.allocator), .w = undefined };
        f.w = try f.arena.allocator().create(Weights);
        f.w.* = .init(0xe17);
        return f;
    }

    fn deinit(f: *Folder) void {
        f.arena.deinit();
        f.tmp.cleanup();
    }

    /// The checkpoint's tensors plain, or with its three groups coded and passed through `damage` first.
    fn entries(f: *Folder, coded: bool, damage: ?*const fn ([]fixture.Entry) anyerror!void) ![]fixture.Entry {
        const a = f.arena.allocator();
        var out: std.ArrayList(fixture.Entry) = .empty;
        try out.append(a, .{ .name = "model.norm.weight", .dtype = "BF16", .shape = &.{4}, .bytes = &norm });
        try out.append(a, .{ .name = fp8_module ++ ".weight_scale_inv", .dtype = "F32", .shape = &.{ 1, 2 }, .bytes = std.mem.sliceAsBytes(&fp8_scale_inv) });
        const w = f.w;
        if (!coded) {
            const plain = [_]fixture.Entry{
                .{ .name = fp8_weight, .dtype = "F8_E4M3", .shape = &.{ 64, 256 }, .bytes = &w.fp8_codes },
                .{ .name = gpt_blocks, .shape = &.{ 2, 32, 4, 16 }, .bytes = &w.gpt_codes },
                .{ .name = gpt_scales, .shape = &.{ 2, 32, 4 }, .bytes = &w.gpt_scales },
                .{ .name = ds_weight, .dtype = "I8", .shape = &.{ 32, 64 }, .bytes = &w.ds_codes },
                .{ .name = ds_scale, .dtype = "F8_E8M0", .shape = &.{ 32, 4 }, .bytes = &w.ds_scales },
            };
            try out.appendSlice(a, &plain);
            return out.toOwnedSlice(a);
        }
        const sources = [_]struct { []const u8, load.Source }{
            .{ fp8_weight, .{ .kind = .fp8, .shape = .{ .rows = 64, .groups = 8 }, .codes = &w.fp8_codes, .codes_layout = layout("F8_E4M3", &.{ 64, 256 }) } },
            .{ gpt_blocks, .{ .kind = .mxfp4, .shape = .{ .rows = 64, .groups = 4, .chains = 4 }, .codes = &w.gpt_codes, .codes_layout = layout("U8", &.{ 2, 32, 4, 16 }), .scales = &w.gpt_scales, .scales_layout = layout("U8", &.{ 2, 32, 4 }), .scales_name = gpt_scales } },
            .{ ds_weight, .{ .kind = .mxfp4, .shape = .{ .rows = 32, .groups = 4, .chains = 4, .blocks = 1 }, .codes = &w.ds_codes, .codes_layout = layout("I8", &.{ 32, 64 }), .scales = &w.ds_scales, .scales_layout = layout("F8_E8M0", &.{ 32, 4 }), .scales_name = ds_scale } },
        };
        for (sources) |s| for (try load.write(a, s[0], s[1])) |p| {
            try out.append(a, .{ .name = p.name, .dtype = p.dtype, .shape = try a.dupe(usize, &.{p.len}), .bytes = try a.dupe(u8, p.bytes) });
        };
        if (damage) |d| try d(out.items);
        return out.toOwnedSlice(a);
    }

    /// Writes the entries as one shard, `name`, and gives the folder's path.
    fn write(f: *Folder, name: []const u8, list: []const fixture.Entry) ![]const u8 {
        try fixture.write(f.arena.allocator(), testing.io, f.tmp.dir, name, list);
        return std.fmt.bufPrint(&f.path, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    }
};

fn openPair(plain: *Folder, coded: *Folder, damage: ?*const fn ([]fixture.Entry) anyerror!void) ![2]Checkpoint {
    var p = try Checkpoint.openModel(testing.allocator, testing.io, try plain.write("model.safetensors", try plain.entries(false, null)));
    errdefer p.close();
    const c = try Checkpoint.openModel(testing.allocator, testing.io, try coded.write("model.safetensors", try coded.entries(true, damage)));
    return .{ p, c };
}

test "entropy load: coded MXFP4 and FP8 tensors answer under their plain names with the very bytes, none left unused" {
    var pf = try Folder.init();
    defer pf.deinit();
    var cf = try Folder.init();
    defer cf.deinit();
    var cks = try openPair(&pf, &cf, null);
    defer for (&cks) |*ck| ck.close();
    try testing.expect(cks[1].entropy != null and cks[0].entropy == null);
    for (coded_names) |name| {
        try testing.expect(cks[1].has(name));
        const want = try cks[0].get(name);
        const got = try cks[1].expect(name, want.dtype, want.shape[0..want.rank]);
        try testing.expectEqualSlices(u8, want.bytes, got.bytes);
    }
    try testing.expectEqualSlices(u8, &norm, (try cks[1].get("model.norm.weight")).bytes);
    _ = try cks[1].get(fp8_module ++ ".weight_scale_inv");
    try testing.expectEqual(@as(usize, 0), cks[1].unused());
    try testing.expect(!cks[1].has(fp8_module ++ ".bias") and (try cks[1].stored("model.layers.0.missing")) == null);
}

/// y = W x in f32, each row summed in column order by fma: the bits a fixed-order projection gives.
fn project(rows: usize, k: usize, weightAt: anytype, ctx: anytype, y: []u32) void {
    for (0..rows) |r| {
        var acc: f32 = 0;
        for (0..k) |c| acc = @mulAdd(f32, weightAt(ctx, r, c), @as(f32, @floatFromInt(@as(i32, @intCast(c % 7)) - 3)) / 8, acc);
        y[r] = @bitCast(acc);
    }
}

fn fp8At(ref: []const f64, r: usize, c: usize) f32 {
    return @floatCast(ref[r * 256 + c]);
}

/// An MXFP4 weight as gpt-oss and DeepSeek V4.1 store it: two E2M1 codes a byte, low first, an E8M0 scale a group.
const Mxfp4 = struct {
    codes: []const u8,
    scales: []const u8,
    k: usize,

    fn at(m: Mxfp4, r: usize, c: usize) f32 {
        const e2m1 = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
        const b = m.codes[(r * m.k + c) / 2];
        const code = if (c % 2 == 0) b & 15 else b >> 4;
        return e2m1[code] * std.math.ldexp(@as(f32, 1), @as(i32, m.scales[(r * m.k + c) / 32]) - 127);
    }
};

test "entropy load: the shared FP8 reader and MXFP4 row products give the same bits from coded and plain weights" {
    var pf = try Folder.init();
    defer pf.deinit();
    var cf = try Folder.init();
    defer cf.deinit();
    var cks = try openPair(&pf, &cf, null);
    defer for (&cks) |*ck| ck.close();
    var refs: [2][64 * 256]f64 = undefined;
    var ys: [2][64]u32 = undefined;
    for (&cks, &refs, &ys) |*ck, *ref, *y| {
        try fp8.reference(try fp8.read(ck, fp8_module, 64, 256, .f32, null), ref);
        project(64, 256, fp8At, @as([]const f64, ref), y);
    }
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&refs[0]), std.mem.sliceAsBytes(&refs[1]));
    try testing.expectEqualSlices(u32, &ys[0], &ys[1]);
    try testing.expect(std.mem.indexOfNone(u32, &ys[0], &.{0}) != null);
    const mx = [_]struct { []const u8, []const u8, usize, usize }{ .{ gpt_blocks, gpt_scales, 64, 128 }, .{ ds_weight, ds_scale, 32, 128 } };
    for (mx) |m| {
        var my: [2][64]u32 = undefined;
        for (&cks, &my) |*ck, *y| {
            const w: Mxfp4 = .{ .codes = (try ck.get(m[0])).bytes, .scales = (try ck.get(m[1])).bytes, .k = m[3] };
            project(m[2], m[3], Mxfp4.at, w, y[0..m[2]]);
        }
        try testing.expectEqualSlices(u32, my[0][0..m[2]], my[1][0..m[2]]);
    }
}

test "entropy load: a group is decoded once, its codes and scales one buffer, kept until the checkpoint closes" {
    var cf = try Folder.init();
    defer cf.deinit();
    var ck = try Checkpoint.openModel(testing.allocator, testing.io, try cf.write("model.safetensors", try cf.entries(true, null)));
    defer ck.close();
    const blocks = try ck.get(gpt_blocks);
    const again = try ck.get(gpt_blocks);
    try testing.expectEqual(blocks.bytes.ptr, again.bytes.ptr);
    try testing.expectEqual(blocks.bytes.ptr + blocks.bytes.len, (try ck.get(gpt_scales)).bytes.ptr);
    ck.release();
    try testing.expectEqual(blocks.bytes.ptr, (try ck.get(gpt_blocks)).bytes.ptr);
}

test "entropy load: a range read of a coded tensor is refused by name, not served from its coded bytes" {
    var cf = try Folder.init();
    defer cf.deinit();
    var ck = try Checkpoint.openModel(testing.allocator, testing.io, try cf.write("model.safetensors", try cf.entries(true, null)));
    defer ck.close();
    var dest: [16]u8 = undefined;
    try testing.expectError(error.EntropyCodedRange, ck.readAt(gpt_blocks, 0, &dest));
    try testing.expectError(error.EntropyCodedRange, ck.locate(ds_weight));
}

test "entropy load: prefix-filtered, lazily mapped and added files find their groups too" {
    var cf = try Folder.init();
    defer cf.deinit();
    const dir = try cf.write("model.safetensors", try cf.entries(true, null));
    var some = try Checkpoint.openModelPrefix(testing.allocator, testing.io, dir, "model.");
    defer some.close();
    try testing.expect(some.has(gpt_scales) and some.has(fp8_weight) and !some.has(ds_weight));
    try testing.expectEqualSlices(u8, &cf.w.gpt_scales, (try some.get(gpt_scales)).bytes);
    if (comptime @import("safetensors.zig").File.Lazy.supported) {
        var lazy = try Checkpoint.openModelLazy(testing.allocator, testing.io, dir);
        defer lazy.close();
        try testing.expectEqualSlices(u8, &cf.w.ds_codes, (try lazy.get(ds_weight)).bytes);
    }
    var added: Checkpoint = .{ .gpa = testing.allocator, .io = testing.io };
    defer added.close();
    try added.add(dir, "model.safetensors");
    try testing.expectEqualSlices(u8, &cf.w.fp8_codes, (try added.get(fp8_weight)).bytes);
}

fn find(list: []fixture.Entry, name: []const u8) *fixture.Entry {
    for (list) |*e| if (std.mem.eql(u8, e.name, name)) return e;
    unreachable;
}

/// `name`'s bytes, writable: the fixture's are the arena's own copies.
fn bytesOf(list: []fixture.Entry, name: []const u8) []u8 {
    return @constCast(find(list, name).bytes);
}

/// A scales name that names a group's part: its bytes and their shape, alive as long as the test.
const part_name = gpt_blocks ++ load.tails.words;
const part_name_shape = [_]usize{part_name.len};

const Damage = struct {
    what: []const u8,
    at_open: bool,
    err: anyerror,
    apply: *const fn ([]fixture.Entry) anyerror!void,
};

const damages = [_]Damage{
    .{ .what = "a stream word flipped", .at_open = false, .err = error.EntropyChecksum, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            bytesOf(l, gpt_blocks ++ load.tails.words)[300] ^= 0x10;
        }
    }.f },
    .{ .what = "the digest changed", .at_open = false, .err = error.EntropyChecksum, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            bytesOf(l, fp8_weight ++ load.tails.meta)[100] ^= 1;
        }
    }.f },
    .{ .what = "a table entry longer than any code", .at_open = false, .err = error.BadEntropyTable, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            bytesOf(l, fp8_weight ++ load.tails.table)[4 * 7] = 0x1F;
        }
    }.f },
    .{ .what = "a table value outside its field", .at_open = false, .err = error.BadEntropyTable, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            bytesOf(l, ds_weight ++ load.tails.table)[4 * 300 + 1] |= 0x40;
        }
    }.f },
    .{ .what = "a strip start moved", .at_open = false, .err = error.BadEntropyStream, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            bytesOf(l, gpt_blocks ++ load.tails.starts)[4] +%= 1;
        }
    }.f },
    .{ .what = "the zero pad not zero", .at_open = false, .err = error.BadEntropyStream, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            const w = bytesOf(l, ds_weight ++ load.tails.words);
            w[w.len - 1] = 1;
        }
    }.f },
    .{ .what = "a bad magic", .at_open = true, .err = error.BadEntropyMeta, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            bytesOf(l, gpt_blocks ++ load.tails.meta)[0] ^= 0xFF;
        }
    }.f },
    .{ .what = "rows that disagree with the codes' dims", .at_open = true, .err = error.BadEntropyMeta, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            bytesOf(l, gpt_blocks ++ load.tails.meta)[12] = 32;
        }
    }.f },
    .{ .what = "a codes dtype no group has", .at_open = true, .err = error.BadEntropyMeta, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            bytesOf(l, fp8_weight ++ load.tails.meta)[28] = 2;
        }
    }.f },
    .{ .what = "a part of the wrong dtype", .at_open = true, .err = error.BadEntropyPart, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            find(l, ds_weight ++ load.tails.starts).dtype = "I32";
        }
    }.f },
    .{ .what = "a part missing", .at_open = true, .err = error.EntropyGroupPartial, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            find(l, fp8_weight ++ load.tails.table).name = "model.unrelated.table";
        }
    }.f },
    .{ .what = "a coded name stored plain as well", .at_open = true, .err = error.EntropyNameStored, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            find(l, "model.norm.weight").name = ds_scale;
        }
    }.f },
    .{ .what = "a scales name that is a part's", .at_open = true, .err = error.BadEntropyPart, .apply = struct {
        fn f(l: []fixture.Entry) anyerror!void {
            const e = find(l, gpt_blocks ++ load.tails.scales);
            e.bytes = part_name;
            e.shape = &part_name_shape;
        }
    }.f },
};

test "entropy load: damage to a table, stream, start, digest, header or name is refused, never served" {
    for (damages) |d| {
        var pf = try Folder.init();
        defer pf.deinit();
        var cf = try Folder.init();
        defer cf.deinit();
        if (d.at_open) {
            const result = openPair(&pf, &cf, d.apply);
            if (result) |opened| {
                var cks = opened;
                for (&cks) |*ck| ck.close();
                std.debug.print("{s}: opened\n", .{d.what});
                return error.TestUnexpectedResult;
            } else |err| if (err != d.err) {
                std.debug.print("{s}: {t}, expected {t}\n", .{ d.what, err, d.err });
                return err;
            }
            continue;
        }
        var cks = try openPair(&pf, &cf, d.apply);
        defer for (&cks) |*ck| ck.close();
        var refused: usize = 0;
        for (coded_names) |name| {
            const got = cks[1].get(name) catch |err| {
                if (err != d.err) std.debug.print("{s}: {s} {t}, expected {t}\n", .{ d.what, name, err, d.err });
                try testing.expectEqual(d.err, err);
                refused += 1;
                continue;
            };
            try testing.expectEqualSlices(u8, (try cks[0].get(name)).bytes, got.bytes);
        }
        try testing.expect(refused > 0);
    }
}

fn openAndRead(gpa: std.mem.Allocator, dir: []const u8) !void {
    var ck = try Checkpoint.openModel(gpa, testing.io, dir);
    defer ck.close();
    for (coded_names) |name| _ = try ck.get(name);
}

test "entropy load: a failed allocation while groups attach or decode leaves nothing behind" {
    var cf = try Folder.init();
    defer cf.deinit();
    const dir = try cf.write("model.safetensors", try cf.entries(true, null));
    var i: usize = 0;
    while (true) : (i += 1) {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = i, .resize_fail_index = 0 });
        openAndRead(failing.allocator(), dir) catch |err| if (!failing.has_induced_failure) return err;
        try testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
}
