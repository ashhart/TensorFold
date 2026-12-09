//! Kindling AI's two Inkling 2 Mini EXLR8 releases at their real expert headers: every unit of every manifest placed.
const std = @import("std");
const t = std.testing;
const ex = @import("core").exlr8;
const config = @import("config.zig");
const bind = @import("exlr8_bind.zig");
const fixture = @import("exlr8_fixture.zig");
const plan = @import("plan.zig");
const jobs = @import("exlr8_jobs.zig");
const a = t.allocator;

const files_txt = @embedFile("fixtures/exlr8_expert_files.txt");
const manifests_txt = @embedFile("fixtures/exlr8_manifests.txt");

const Tensor = struct { name: []const u8, dtype: []const u8, shape: []const usize, begin: usize, end: usize };
const Form = struct { meta: ?[]const u8, tensors: []const Tensor };

/// The fixture's form of `kind` files in `release`.
fn form(mem: std.mem.Allocator, release: []const u8, kind: []const u8) !Form {
    var lines = std.mem.tokenizeScalar(u8, files_txt, '\n');
    while (lines.next()) |line| {
        var f = std.mem.splitScalar(u8, line, ' ');
        if (!std.mem.eql(u8, f.next().?, "form") or !std.mem.eql(u8, f.next().?, release) or !std.mem.eql(u8, f.next().?, kind)) continue;
        var items = std.mem.splitScalar(u8, f.next().?, ',');
        const meta = f.rest();
        var tensors: std.ArrayList(Tensor) = .empty;
        while (items.next()) |item| {
            var p = std.mem.splitScalar(u8, item, ':');
            const name = p.next().?;
            const dtype = p.next().?;
            var shape: std.ArrayList(usize) = .empty;
            var d = std.mem.splitScalar(u8, p.next().?, 'x');
            while (d.next()) |x| try shape.append(mem, try std.fmt.parseInt(usize, x, 10));
            try tensors.append(mem, .{ .name = name, .dtype = dtype, .shape = shape.items, .begin = try std.fmt.parseInt(usize, p.next().?, 10), .end = try std.fmt.parseInt(usize, p.next().?, 10) });
        }
        return .{ .meta = if (std.mem.eql(u8, meta, "-")) null else meta, .tensors = tensors.items };
    }
    return error.NoForm;
}

/// The kinds (index, k2, k3, k4) the release ships for layer l.
fn kinds(release: []const u8, l: usize) ![]const u8 {
    var lines = std.mem.tokenizeScalar(u8, files_txt, '\n');
    var b: [32]u8 = undefined;
    const want = try std.fmt.bufPrint(&b, "layer {s} {d} ", .{ release, l });
    while (lines.next()) |line| if (std.mem.startsWith(u8, line, want)) return line[want.len..];
    return error.NoLayer;
}

/// Width files from the published headers: data at 65,536 as FORMAT.md writes it, tensors where their headers say.
fn widthFiles(mem: std.mem.Allocator, release: []const u8) ![]const []const bind.File {
    const per = try mem.alloc([]const bind.File, 24);
    for (per, 0..) |*out, l| {
        var list: std.ArrayList(bind.File) = .empty;
        var ks = std.mem.tokenizeScalar(u8, try kinds(release, l), ',');
        while (ks.next()) |k| {
            if (k[0] != 'k') continue;
            const fm = try form(mem, release, k);
            var f: bind.File = .{ .twice_k = 2 * (k[1] - '0'), .book = undefined, .start = undefined, .len = undefined, .stride = 0 };
            for (fm.tensors, 0..) |x, p| {
                try t.expectEqualStrings(([_][]const u8{ "trellis.gate.pmcgx", "trellis.up.pmcgx", "trellis.down.pmcgx" })[p], x.name);
                f.book = try bind.Book.parse(x.name[std.mem.lastIndexOfScalar(u8, x.name, '.').? + 1 ..]);
                f.start[p] = 65536 + x.begin;
                f.len[p] = x.end - x.begin;
            }
            f.stride = f.len[0] / (128 * 9);
            try t.expectEqual(@as(usize, 2304 * 8) * f.twice_k, f.stride);
            try list.append(mem, f);
        }
        out.* = list.items;
    }
    return per;
}

const Line = struct { file: []const u8, name: []const u8, counts: [3]usize, digits: []const u8 };

fn parseLine(text: []const u8) !Line {
    var f = std.mem.tokenizeScalar(u8, text, ' ');
    const file = f.next().?;
    const name = f.next().?;
    for (0..4) |_| _ = f.next();
    var c = std.mem.tokenizeScalar(u8, f.next().?, ',');
    var counts: [3]usize = undefined;
    for (&counts) |*x| x.* = try std.fmt.parseInt(usize, c.next().?, 10);
    return .{ .file = file, .name = name, .counts = counts, .digits = f.next().? };
}

test "Inkling 2 EXLR8 inventory: every unit of all eight manifests places in a width file its release ships, per the core" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var lines = std.mem.tokenizeScalar(u8, manifests_txt, '\n');
    var n: usize = 0;
    while (lines.next()) |text| : (n += 1) {
        const m = try parseLine(text);
        const release = m.file[0..std.mem.indexOfScalar(u8, m.file, '/').?];
        const d = try ex.manifest.Document.parse(mem, try fixture.manifest(mem, m.name, "", 128, 9, m.digits));
        var why: config.Why = .{};
        var tb = try bind.build(a, d, try widthFiles(mem, release), 128, 9, 2304, &why);
        defer tb.deinit();
        // Per-expert widths: each counted expert serves 27 units (3 projections of 9), every unit as its digit says.
        try t.expectEqual(@as(usize, 24 * 128 * 27), tb.slots.len);
        for (m.counts, [_]u8{ 4, 6, 8 }) |experts, w| try t.expectEqual(experts * 27, tb.count(w));
        for (m.digits, 0..) |digit, i| for ([_]bind.Proj{ .gate, .up, .down }) |p| for (0..9) |u| {
            const s = tb.at(i / 128, i % 128, p, u);
            try t.expectEqual(2 * (digit - '0'), s.twice_k);
            try t.expectEqual(bind.Book.pmcgx, s.book);
        };
        const k2: usize = 2304 * 16 * 2;
        try t.expectEqual(27 * (m.counts[0] * k2 + m.counts[1] * k2 / 2 * 3 + m.counts[2] * k2 * 2), tb.bytes());
    }
    try t.expectEqual(@as(usize, 8), n);
}

/// A sparse file: the header from a fixture form (layer set), padded to `start`, then zeros but for `writes`.
fn sparse(tmp: t.TmpDir, mem: std.mem.Allocator, path: []const u8, fm: Form, l: usize, start: ?usize, writes: []const struct { usize, []const u8 }) !usize {
    var h: std.ArrayList(u8) = .empty;
    try h.appendNTimes(mem, 0, 8);
    try h.append(mem, '{');
    if (fm.meta) |m| try h.print(mem, "\"__metadata__\":{s},\"layer\":\"{d}\"}},", .{ m[0 .. m.len - 1], l });
    var end: usize = 0;
    for (fm.tensors, 0..) |x, i| {
        try h.print(mem, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ if (i > 0) "," else "", x.name, x.dtype });
        for (x.shape, 0..) |d, j| try h.print(mem, "{s}{d}", .{ if (j > 0) "," else "", d });
        try h.print(mem, "],\"data_offsets\":[{d},{d}]}}", .{ x.begin, x.end });
        end = @max(end, x.end);
    }
    try h.append(mem, '}');
    if (start) |s| try h.appendNTimes(mem, ' ', s - h.items.len);
    std.mem.writeInt(u64, h.items[0..8], h.items.len - 8, .little);
    const file = try tmp.dir.createFile(t.io, path, .{});
    defer file.close(t.io);
    try file.writePositionalAll(t.io, h.items, 0);
    try file.setLength(t.io, h.items.len + end);
    for (writes) |w| try file.writePositionalAll(t.io, w[1], h.items.len + w[0]);
    return h.items.len;
}

fn tensorOf(fm: Form, name: []const u8) Tensor {
    for (fm.tensors) |x| if (std.mem.eql(u8, x.name, name)) return x;
    unreachable;
}

/// The release's expert files at their real headers, sparse: ±1 signs and FORMAT.md's records, no trellis bytes.
fn folder(tmp: t.TmpDir, mem: std.mem.Allocator, name: []const u8, layers: usize) ![]const u8 {
    try tmp.dir.createDirPath(t.io, "rel/experts");
    try tmp.dir.createDirPath(t.io, "rel/manifests");
    const index = try form(mem, name, "index");
    const signs = try mem.alloc(u8, 2304);
    @memset(signs, 1);
    for (0..layers) |l| {
        var writes: std.ArrayList(struct { usize, []const u8 }) = .empty;
        try writes.append(mem, .{ tensorOf(index, "signs.in").begin, signs });
        try writes.append(mem, .{ tensorOf(index, "signs.out").begin, signs });
        var ks = std.mem.tokenizeScalar(u8, try kinds(name, l), ',');
        while (ks.next()) |k| {
            if (k[0] != 'k') continue;
            const fm = try form(mem, name, k);
            const start = try sparse(tmp, mem, try std.fmt.allocPrint(mem, "rel/experts/exlr8-layer-{d:0>3}.{s}.safetensors", .{ l, k }), fm, l, 65536, &.{});
            const bytes: usize = 2304 * 16 * @as(usize, k[1] - '0');
            const rec = try mem.alloc(i64, 128 * 3 * 9 * 2);
            for (0..128) |e| for (0..3) |p| for (0..9) |u| {
                const at = (e * 3 + p) * 9 + u;
                rec[2 * at] = @intCast(start + fm.tensors[p].begin + (9 * e + u) * bytes);
                rec[2 * at + 1] = @intCast(bytes);
            };
            var b: [16]u8 = undefined;
            try writes.append(mem, .{ tensorOf(index, try std.fmt.bufPrint(&b, "{s}.index", .{k})).begin, std.mem.sliceAsBytes(rec) });
        }
        _ = try sparse(tmp, mem, try std.fmt.allocPrint(mem, "rel/experts/exlr8-layer-{d:0>3}.index.safetensors", .{l}), index, l, null, writes.items);
    }
    return std.fmt.allocPrint(mem, "{s}/rel", .{try tmp.dir.realPathFileAlloc(t.io, ".", mem)});
}

fn mini() !config.Config {
    var why: config.Why = .{};
    return config.parse(a, @import("config_test.zig").mini, &why);
}

test "Inkling 2 EXLR8 inventory: the core binds the bit225 release's 24 layers at their real headers, reused by 48 loop visits" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try folder(tmp, mem, "bit225", 24);
    var lines = std.mem.tokenizeScalar(u8, manifests_txt, '\n');
    const m = try parseLine(lines.next().?);
    try t.expectEqualStrings("bit225/bit225", m.file);
    try fixture.write(tmp, "rel/manifests/exlr8-manifest-bit225.json", try fixture.manifest(mem, "bit225_kl_k23", "", 128, 9, m.digits));
    const c = try mini();
    var why: config.Why = .{};
    var b = bind.bind(a, t.io, dir, "bit225", &c.text, false, &why) catch |e| {
        std.debug.print("{s}\n", .{why.text()});
        return e;
    };
    defer b.deinit(t.io);
    // The core's own view of each file gives the same table as the headers do.
    var want = try bind.build(a, try ex.manifest.Document.parse(mem, try fixture.manifest(mem, "bit225", "", 128, 9, m.digits)), try widthFiles(mem, "bit225"), 128, 9, 2304, &why);
    defer want.deinit();
    for (b.table.slots, want.slots) |got, w| try t.expectEqualDeep(w, got);
    try t.expectEqual(@as(usize, 2304 * 27), b.table.count(4));
    try t.expectEqual(@as(usize, 768 * 27), b.table.count(6));
    // The bit225 index lists K2, K3 and K4; the release ships K4 for no layer, and K3 for none of layers 0, 5 and 19.
    for (b.layers, 0..) |*l, i| {
        try t.expect(l.widths[4] and l.widths[6] and l.widths[8] and l.files[8] == null);
        try t.expectEqual(!(i == 0 or i == 5 or i == 19), l.files[6] != null);
    }
    // Loop reuse: 48 visits read 24 physical layers; the core's 12 layers serve three passes from the same slots.
    var prec: [24]plan.Precision = @splat(.nvfp4);
    const p = try plan.build(&c.text, &prec);
    try t.expectEqual(@as(u32, 48), p.n_visits);
    var seen: [24]u32 = @splat(0);
    for (p.visits[0..p.n_visits]) |v| {
        seen[v.layer] += 1;
        try t.expect(v.layer < b.table.layers);
    }
    for (seen, 0..) |s, l| try t.expectEqual(@as(u32, if (l >= 6 and l < 18) 3 else 1), s);
    try t.expectEqual(@as(usize, 24), b.layers.len);
}

test "Inkling 2 EXLR8 inventory: the K2/K3/K4 release is refused at its first index, which has no __metadata__" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try t.expectEqual(@as(?[]const u8, null), (try form(mem, "k2-k3-k4", "index")).meta);
    const dir = try folder(tmp, mem, "k2-k3-k4", 1);
    var lines = std.mem.tokenizeScalar(u8, manifests_txt, '\n');
    _ = lines.next();
    const c = try mini();
    while (lines.next()) |text| {
        const m = try parseLine(text);
        try fixture.write(tmp, try std.fmt.allocPrint(mem, "rel/manifests/exlr8-manifest-{s}.json", .{m.name}), try fixture.manifest(mem, m.name, "", 128, 9, m.digits));
        var why: config.Why = .{};
        try t.expectError(error.Exlr8Bind, bind.bind(a, t.io, dir, m.name, &c.text, false, &why));
        try t.expectEqualStrings("experts/exlr8-layer-000.index.safetensors: no __metadata__; FORMAT.md (all safetensors files) requires its format, and the index's geometry and widths", why.text());
    }
}

/// The table's units with their real widths and books, data and scales zero: jobs depend only on width and place.
const Widths = struct {
    table: *const bind.Table,
    l: usize,
    zeros: []const u8,

    const scales: [128]f16 = @splat(0);
    const signs_in: [jobs.hidden]i8 = @splat(1);

    pub fn half(s: Widths, e: usize, p: bind.Proj, u: usize) !ex.experts.Half {
        const slot = s.table.at(s.l, e, p, u);
        const block = scales[0..jobs.blocks];
        return .{ .k = 0, .half_width = slot.twice_k, .book = slot.book, .dims = jobs.hidden, .proj = p, .trellis = s.zeros[0 .. jobs.hidden * 8 * @as(usize, slot.twice_k)], .chan = &scales, .block = block, .signs = &signs_in, .checksum = 0, .base_verified = true };
    }

    pub fn signs(_: Widths) jobs.Signs {
        return .{ .in = &signs_in, .out = &signs_in };
    }
};

test "Inkling 2 EXLR8 inventory: the bit225 release's job tables pack every unit at its own width, 6,879,707,136 bytes" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var lines = std.mem.tokenizeScalar(u8, manifests_txt, '\n');
    const m = try parseLine(lines.next().?);
    var why: config.Why = .{};
    var table = try bind.build(a, try ex.manifest.Document.parse(mem, try fixture.manifest(mem, "bit225", "", 128, 9, m.digits)), try widthFiles(mem, "bit225"), 128, 9, 2304, &why);
    defer table.deinit();
    const zeros = try mem.alloc(u8, jobs.hidden * 8 * 8);
    @memset(zeros, 0);
    var units: [9]usize = @splat(0);
    var bytes: usize = 0;
    for (0..24) |l| {
        var layer = try jobs.Layer.init(a, Widths{ .table = &table, .l = l, .zeros = zeros }, 128);
        defer layer.deinit(a);
        const pk = &layer.pack;
        for (layer.descriptors, 0..) |d, e| {
            for (d.gu, 0..) |j, i| {
                const slot = table.at(l, e, if (i < 9) .gate else .up, i % 9);
                try t.expectEqual((try ex.codec.Trellis.init(slot.twice_k, .pmcgx)).gpuTag(), j.k);
                try t.expectEqual(@as(u32, 18), j.blocks);
                units[slot.twice_k] += 1;
                for (pk.bases.items[j.base..][0..18]) |at| try t.expect(at + 64 * 16 * @as(usize, slot.twice_k) <= pk.bytes.items.len);
            }
            const w = table.at(l, e, .down, 0).twice_k;
            units[w] += 9;
            for (d.down) |j| {
                try t.expectEqual((try ex.codec.Trellis.init(w, .pmcgx)).gpuTag(), j.k);
                try t.expectEqual(@as(u32, 9), j.blocks);
                for (pk.bases.items[j.base..][0..9]) |at| try t.expect(at + 64 * 16 * @as(usize, w) <= pk.bytes.items.len);
            }
            try t.expect(d.suh + 9 * 128 <= pk.halves.items.len and d.sv + 18 <= pk.halves.items.len);
        }
        bytes += pk.bytes.items.len;
    }
    try t.expectEqual(@as(usize, 62208), units[4]);
    try t.expectEqual(@as(usize, 20736), units[6]);
    try t.expectEqual(@as(usize, 6_879_707_136), bytes);
}
