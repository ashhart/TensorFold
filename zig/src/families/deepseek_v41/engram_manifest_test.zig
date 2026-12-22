//! engram_manifest.zig on synthetic releases: good passes; a flipped row, a moved tensor, no manifest refuse.
const std = @import("std");
const t = std.testing;
const er = @import("engram_rows.zig");
const ep = @import("engram_pack.zig");
const em = @import("engram_manifest.zig");
const pk = @import("pack.zig");

const rows = 300;

/// A release-style shard for `layer`: a bf16 norm of `norm` elements, then the table's random codes and scales.
fn release(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, layer: u32, seed: u64, norm: usize) !void {
    var wn: [64]u8 = undefined;
    var sn: [64]u8 = undefined;
    var nn: [64]u8 = undefined;
    const specs = [_]pk.Spec{
        .{ .name = try std.fmt.bufPrint(&nn, "norm{d}.weight", .{layer}), .dtype = "BF16", .shape = &.{norm}, .fill = 0 },
        .{ .name = try std.fmt.bufPrint(&wn, "layers.{d}.engram.embed.weight", .{layer}), .dtype = "F8_E4M3", .shape = &.{ rows, 256 }, .fill = 0 },
        .{ .name = try std.fmt.bufPrint(&sn, "layers.{d}.engram.embed.scale", .{layer}), .dtype = "F8_E8M0", .shape = &.{ rows, 8 }, .fill = 0 },
    };
    const img = try pk.image(a, &specs);
    defer a.free(img);
    const at: usize = 8 + @as(usize, @intCast(std.mem.readInt(u64, img[0..8], .little))) + 2 * norm;
    var prng = std.Random.DefaultPrng.init(seed);
    prng.random().bytes(img[at..]);
    var nb: [48]u8 = undefined;
    try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nb, "model-{d}.safetensors", .{layer}), .data = img });
}

/// The two-layer release in `src_dir`, packed to `out_dir`, with its manifest beside the tables.
fn packRelease(a: std.mem.Allocator, io: std.Io, src: []const u8, out: std.Io.Dir, seed: u64) !void {
    var p = try pk.Pack.open(a, io, src);
    defer p.deinit();
    const layers = try ep.layersOf(a, &p);
    defer a.free(layers);
    var plans: std.ArrayList(ep.Plan) = .empty;
    defer plans.deinit(a);
    var spans: std.ArrayList(ep.Span) = .empty;
    defer spans.deinit(a);
    for (layers) |l| {
        const tab = try ep.tableOf(&p, l);
        _ = try ep.pack(a, io, &p, out, l, ep.Span.whole(tab.rows), 77, null);
        try plans.append(a, tab);
        try spans.append(a, ep.Span.whole(tab.rows));
    }
    const out_dir = try out.realPathFileAlloc(io, ".", a);
    defer a.free(out_dir);
    const m = try em.Manifest.build(a, io, out_dir, &p, plans.items, spans.items, seed);
    defer m.deinit();
    try m.write(a, io, out_dir);
}

test "engram manifest: a good table passes, the parse holds its fields, and full verifies every byte" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try release(a, io, src.dir, 1, 7, 3);
    try release(a, io, src.dir, 14, 8, 3);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    try packRelease(a, io, sdir, out.dir, 11);
    const odir = try out.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    const ck = try em.check(a, io, sdir, odir, false);
    try t.expect(ck.samples > 0);
    // the manifest's bytes parse back: geometry, sample, both tables with their hashes
    var mpath: [512]u8 = undefined;
    const mpath_s = try std.fmt.bufPrint(&mpath, "{s}/{s}", .{ odir, em.filename });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, mpath_s, a, .limited(1 << 22));
    defer a.free(text);
    const m = try em.Manifest.parse(a, text);
    defer m.deinit();
    try t.expectEqual(@as(u64, 1), m.version);
    try t.expectEqual(@as(u64, er.row_bytes), m.rows);
    try t.expectEqual(@as(u32, 2), m.tables.len);
    try t.expectEqual(@as(usize, 4), m.sources.len);
    try t.expectEqual(@as(u32, 14), m.tables[1].layer);
    try t.expectEqual(@as(u64, rows), m.tables[1].hi);
    try t.expect(m.samples.len >= 49);
    const full = try em.check(a, io, sdir, odir, true);
    try t.expectEqual(ck.samples, full.samples);
    try t.expect(full.bytes > ck.bytes);
}

test "engram manifest: a flipped byte in a sampled row refuses the boot" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try release(a, io, src.dir, 1, 7, 3);
    try release(a, io, src.dir, 14, 8, 3);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    try packRelease(a, io, sdir, out.dir, 11);
    const odir = try out.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    // a sampled row that is neither the first nor the last
    const mpath = try std.fs.path.join(a, &.{ odir, em.filename });
    defer a.free(mpath);
    const mtext = try std.Io.Dir.cwd().readFileAlloc(io, mpath, a, .limited(1 << 22));
    defer a.free(mtext);
    const m = try em.Manifest.parse(a, mtext);
    defer m.deinit();
    const x = m.samples[1];
    try t.expect(x != 0 and x != rows - 1);
    var f = try out.dir.openFile(io, "engram-l14-r0of1.bin", .{ .mode = .read_write });
    defer f.close(io);
    var b: [1]u8 = undefined;
    const at = er.header_bytes + x * er.row_bytes + 10;
    _ = try f.readPositionalAll(io, &b, at);
    b[0] +%= 1;
    try f.writePositionalAll(io, &b, at);
    try t.expectError(error.EngramSampleMismatch, em.check(a, io, sdir, odir, false));
}

test "engram manifest: shards that moved in the release refuse the boot" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try release(a, io, src.dir, 1, 7, 3);
    try release(a, io, src.dir, 14, 8, 3);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    try packRelease(a, io, sdir, out.dir, 11);
    const odir = try out.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    // the same tensors in wider shards: the weight's offset moved, and its bytes are other bytes
    var other = t.tmpDir(.{});
    defer other.cleanup();
    try release(a, io, other.dir, 1, 7, 9);
    try release(a, io, other.dir, 14, 8, 9);
    const odir2 = try other.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir2);
    try t.expectError(error.EngramSourceMismatch, em.check(a, io, odir2, odir, false));
}

test "engram manifest: the manifest path rebuilds for existing tables and the boot passes" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try release(a, io, src.dir, 1, 7, 3);
    try release(a, io, src.dir, 14, 8, 3);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    try packRelease(a, io, sdir, out.dir, 11);
    const odir = try out.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    // the packed tables already exist; drop the manifest the packer wrote and rebuild it from the shards
    try out.dir.deleteFile(io, em.filename);
    const mr = try em.manifestFor(a, io, sdir, odir, 11);
    try t.expect(mr.tables == 2);
    const ck = try em.check(a, io, sdir, odir, false);
    try t.expect(ck.samples > 0);
    // the rebuilt manifest parses back with both tables and the same seeded sample
    const mpath = try std.fs.path.join(a, &.{ odir, em.filename });
    defer a.free(mpath);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, mpath, a, .limited(1 << 22));
    defer a.free(text);
    const m = try em.Manifest.parse(a, text);
    defer m.deinit();
    try t.expectEqual(@as(u32, 2), m.tables.len);
    try t.expectEqual(@as(u32, 14), m.tables[1].layer);
    try t.expect(m.samples.len >= 49);
}

test "engram manifest: a flipped table byte makes the manifest path refuse and write nothing" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try release(a, io, src.dir, 1, 7, 3);
    try release(a, io, src.dir, 14, 8, 3);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    try packRelease(a, io, sdir, out.dir, 11);
    const odir = try out.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    try out.dir.deleteFile(io, em.filename);
    // turn a byte in the last row, a sampled one by construction, then ask for the manifest back
    const x: u64 = rows - 1;
    var f = try out.dir.openFile(io, "engram-l14-r0of1.bin", .{ .mode = .read_write });
    defer f.close(io);
    var b: [1]u8 = undefined;
    const at = er.header_bytes + x * er.row_bytes + 10;
    _ = try f.readPositionalAll(io, &b, at);
    b[0] +%= 1;
    try f.writePositionalAll(io, &b, at);
    try t.expectError(error.EngramSampleMismatch, em.manifestFor(a, io, sdir, odir, 11));
    // the refusal wrote nothing: still no manifest, and no temp file left behind
    const mpath = try std.fs.path.join(a, &.{ odir, em.filename });
    defer a.free(mpath);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, mpath, .{}));
    const tpath = try std.fs.path.join(a, &.{ odir, em.tmp_name });
    defer a.free(tpath);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, tpath, .{}));
}

test "engram manifest: no manifest beside the tables refuses the boot" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try release(a, io, src.dir, 1, 7, 3);
    try release(a, io, src.dir, 14, 8, 3);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    try packRelease(a, io, sdir, out.dir, 11);
    const odir = try out.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    try out.dir.deleteFile(io, em.filename);
    try t.expectError(error.EngramManifestMissing, em.check(a, io, sdir, odir, false));
}

/// One packed table moved to rows [2^62, 2^62 + 300): shard header, manifest span and sample all shifted the same.
fn checkShifted() !void {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try release(a, io, src.dir, 1, 7, 3);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    try packRelease(a, io, sdir, out.dir, 11);
    const odir = try out.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    _ = try em.check(a, io, sdir, odir, false);
    const shift: u64 = 1 << 62;
    var f = try out.dir.openFile(io, "engram-l1-r0of1.bin", .{ .mode = .read_write });
    defer f.close(io);
    var hb: [48]u8 = undefined;
    _ = try f.readPositionalAll(io, &hb, 0);
    for ([_]usize{ 2, 3, 4 }) |w| std.mem.writeInt(u64, hb[8 * w ..][0..8], std.mem.readInt(u64, hb[8 * w ..][0..8], .little) + shift, .little);
    try f.writePositionalAll(io, &hb, 0);
    const mpath = try std.fs.path.join(a, &.{ odir, em.filename });
    defer a.free(mpath);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, mpath, a, .limited(1 << 22));
    defer a.free(text);
    var m = try em.Manifest.parse(a, text);
    defer m.deinit();
    const al = m.arena.allocator();
    const samples = try al.alloc(u64, m.samples.len);
    for (samples, m.samples) |*s, x| s.* = x + shift;
    const tables = try al.dupe(em.Table, m.tables);
    for (tables) |*x| x.* = .{ .layer = x.layer, .file = x.file, .lo = x.lo + shift, .hi = x.hi + shift, .total = x.total + shift, .size = x.size, .sha = x.sha };
    m.samples = samples;
    m.tables = tables;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = mpath, .data = try m.render() });
    try t.expectError(error.EngramShardCorrupt, em.check(a, io, sdir, odir, false));
}

// In a child: if checkText's `x * er.row_bytes` is unchecked, a safe build panics and only this test fails
test "engram manifest: a table whose rows start at 2^62 is refused, not read at offsets that wrap past 2^64" {
    try t.expectEqual(@import("sys").isolate.Outcome.passed, try @import("sys").isolate.run(checkShifted, .{}));
}

test "engram manifest: a rank's shard that starts past row 0 reads at its own offsets and guards both end rows" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try release(a, io, src.dir, 1, 7, 3);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    const odir = try out.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    var p = try pk.Pack.open(a, io, sdir);
    defer p.deinit();
    const span: ep.Span = .{ .rank = 1, .world = 3, .lo = 100, .hi = 233, .total = rows };
    _ = try ep.pack(a, io, &p, out.dir, 1, span, 50, null);
    const m = try em.Manifest.build(a, io, odir, &p, &.{try ep.tableOf(&p, 1)}, &.{span}, 5);
    defer m.deinit();
    try m.write(a, io, odir);
    const got = try em.check(a, io, sdir, odir, false);
    try t.expect(got.samples >= 2); // the two end rows at least, whatever the seeded rows hit
    for ([_]u64{ 0, span.hi - span.lo - 1 }) |local| {
        var f = try out.dir.openFile(io, "engram-l1-r1of3.bin", .{ .mode = .read_write });
        defer f.close(io);
        var b: [1]u8 = undefined;
        const at = er.header_bytes + local * er.row_bytes + 17;
        _ = try f.readPositionalAll(io, &b, at);
        b[0] +%= 1;
        try f.writePositionalAll(io, &b, at);
        try t.expectError(error.EngramSampleMismatch, em.check(a, io, sdir, odir, false));
        b[0] -%= 1;
        try f.writePositionalAll(io, &b, at);
        _ = try em.check(a, io, sdir, odir, false);
    }
}

test "engram manifest: tables whose release tensor the served pack omits still verify, and a flipped byte refuses" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    var ext = t.tmpDir(.{});
    defer ext.cleanup();
    try release(a, io, src.dir, 1, 7, 3);
    try release(a, io, src.dir, 14, 8, 3);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    try packRelease(a, io, sdir, out.dir, 11);
    const odir = try out.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    // a served checkpoint that packs the Engram tables away: no engram tensors in its pack
    {
        var nn: [64]u8 = undefined;
        const specs = [_]pk.Spec{
            .{ .name = try std.fmt.bufPrint(&nn, "norm1.weight", .{}), .dtype = "BF16", .shape = &.{3}, .fill = 0 },
        };
        const img = try pk.image(a, &specs);
        defer a.free(img);
        var nb: [64]u8 = undefined;
        try ext.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nb, "model-1.safetensors", .{}), .data = img });
    }
    const edir = try ext.dir.realPathFileAlloc(io, ".", a);
    defer a.free(edir);
    // the manifest's own shape and range still describe the shards; no row can be sampled
    const ck = try em.check(a, io, edir, odir, false);
    try t.expectEqual(@as(u64, 0), ck.samples);
    // every byte is still hashed when the boot asks for it
    const full = try em.check(a, io, edir, odir, true);
    try t.expectEqual(@as(u64, 0), full.samples);
    try t.expect(full.bytes > ck.bytes);
    // negative control: one flipped shard byte is still caught by the SHA-256
    var shard: [512]u8 = undefined;
    const spath = try std.fmt.bufPrint(&shard, "{s}/engram-l1-r0of1.bin", .{odir});
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, spath, a, .limited(1 << 26));
    defer a.free(bytes);
    bytes[bytes.len - 1] ^= 0x01;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = spath, .data = bytes });
    try t.expectError(error.EngramShardCorrupt, em.check(a, io, edir, odir, true));
}

test "engram manifest: a pack that carries the tensors with a mismatched shape still refuses" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try release(a, io, src.dir, 1, 7, 3);
    try release(a, io, src.dir, 14, 8, 3);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    try packRelease(a, io, sdir, out.dir, 11);
    const odir = try out.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    // the same pack, but layer 1's engram tensor declares a different row count: present, not absent
    var bad = t.tmpDir(.{});
    defer bad.cleanup();
    {
        var wn: [64]u8 = undefined;
        var sn: [64]u8 = undefined;
        var nn: [64]u8 = undefined;
        const specs = [_]pk.Spec{
            .{ .name = try std.fmt.bufPrint(&nn, "norm1.weight", .{}), .dtype = "BF16", .shape = &.{3}, .fill = 0 },
            .{ .name = try std.fmt.bufPrint(&wn, "layers.1.engram.embed.weight", .{}), .dtype = "F8_E4M3", .shape = &.{ rows + 1, 256 }, .fill = 0 },
            .{ .name = try std.fmt.bufPrint(&sn, "layers.1.engram.embed.scale", .{}), .dtype = "F8_E8M0", .shape = &.{ rows + 1, 8 }, .fill = 0 },
        };
        const img = try pk.image(a, &specs);
        defer a.free(img);
        var nb: [64]u8 = undefined;
        try bad.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&nb, "model-1.safetensors", .{}), .data = img });
    }
    const bdir = try bad.dir.realPathFileAlloc(io, ".", a);
    defer a.free(bdir);
    // a tensor that IS present but does not match the manifest is a mismatch, never an external table
    try t.expectError(error.EngramSourceMismatch, em.check(a, io, bdir, odir, false));
}

test "engram manifest: tables[].file rejects traversal, absolute, nested paths and symlinks" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try release(a, io, src.dir, 1, 7, 3);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    try packRelease(a, io, sdir, out.dir, 11);
    const odir = try out.dir.realPathFileAlloc(io, ".", a);
    defer a.free(odir);
    const mpath = try std.fs.path.join(a, &.{ odir, em.filename });
    defer a.free(mpath);
    const orig = try std.Io.Dir.cwd().readFileAlloc(io, mpath, a, .limited(1 << 22));
    defer a.free(orig);

    for ([_][]const u8{ "../secret", "/etc/passwd", "a/b", "a\\\\b", ".", "..", "" }) |bad| {
        const quoted = try std.fmt.allocPrint(a, "\"{s}\"", .{bad});
        defer a.free(quoted);
        const mutated = try std.mem.replaceOwned(u8, a, orig, "\"engram-l1-r0of1.bin\"", quoted);
        defer a.free(mutated);
        try t.expectError(error.EngramManifestBad, em.Manifest.parse(a, mutated));
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = mpath, .data = mutated });
        try t.expectError(error.EngramManifestBad, em.check(a, io, sdir, odir, false));
    }

    // Restore valid manifest, then replace shard with a symlink to a copy outside tables_dir: must refuse via NOFOLLOW.
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = mpath, .data = orig });
    var outside = t.tmpDir(.{});
    defer outside.cleanup();
    const shard_bytes = try out.dir.readFileAlloc(io, "engram-l1-r0of1.bin", a, .limited(1 << 24));
    defer a.free(shard_bytes);
    try outside.dir.writeFile(io, .{ .sub_path = "escaped.bin", .data = shard_bytes });
    const escaped = try outside.dir.realPathFileAlloc(io, "escaped.bin", a);
    defer a.free(escaped);
    try out.dir.deleteFile(io, "engram-l1-r0of1.bin");
    try out.dir.symLink(io, escaped, "engram-l1-r0of1.bin", .{});
    try t.expectError(error.EngramShardCorrupt, em.check(a, io, sdir, odir, false));
}
