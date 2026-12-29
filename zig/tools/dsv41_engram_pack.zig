//! `tf-dsv41-engram-pack`: the release's FP8 Engram tables as packed row shards, and a read-back check of them.
const std = @import("std");
const host = @import("dsv41");

const ep = host.engram_pack;
const em = host.engram_manifest;
const et = host.engram_tables;

const usage =
    \\usage: tf-dsv41-engram-pack pack     RELEASE_DIR OUT_DIR [--layers 1,14] [--chunk-rows N] [--seed S] [--rank R --world W]
    \\       tf-dsv41-engram-pack manifest RELEASE_DIR TABLES_DIR [--seed S]
    \\       tf-dsv41-engram-pack verify   RELEASE_DIR TABLES_DIR [--layers 1,14] [--samples N] [--seed S] [--rank R --world W]
    \\       tf-dsv41-engram-pack verify-inplace RELEASE_DIR [--packed TABLES_DIR] [--layers 1,14] [--samples N] [--seed S] --rank R --world W
    \\RELEASE_DIR holds the release's safetensors shards, index and config.json; OUT_DIR gets engram-l<L>-r<R>of<W>.bin
    \\(rank R of W's whole hash columns, the rows that rank reads; default rank 0 of 1, the whole table), the engram_dir
    \\of the server, and the engram-manifest.json beside them. pack streams each table (never holding it); manifest
    \\rebuilds the manifest for shards that already exist, proving its sampled rows against the release before it
    \\writes; verify decodes N random rows (default 100000, plus the first and last) of each shard through the
    \\server's reader and compares them with the release's own bytes.
    \\verify-inplace reads Linux release rows in place and also checks the rows at the rank span's alignment boundaries.
    \\
;

fn progress(layer: u32, done: u64, total: u64) void {
    if (done == total or (done / ep.default_chunk) % 256 == 0) std.debug.print("layer {d}: {d} / {d} rows\n", .{ layer, done, total });
}

fn layerList(a: std.mem.Allocator, text: []const u8) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    var it = std.mem.tokenizeScalar(u8, text, ',');
    while (it.next()) |x| try out.append(a, try std.fmt.parseInt(u32, x, 10));
    return out.toOwnedSlice(a);
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const inplace = args.len >= 2 and std.mem.eql(u8, args[1], "verify-inplace");
    if (args.len < (if (inplace) @as(usize, 3) else 4) or !(inplace or std.mem.eql(u8, args[1], "pack") or std.mem.eql(u8, args[1], "manifest") or std.mem.eql(u8, args[1], "verify"))) {
        std.debug.print("{s}", .{usage});
        return error.Usage;
    }
    var layers: ?[]u32 = null;
    var chunk: u64 = ep.default_chunk;
    var samples: u64 = 100_000;
    var seed: u64 = 1;
    if (inplace and @import("builtin").os.tag != .linux) return error.EngramInplaceRequiresLinux;
    var rank_arg: ?u32 = null;
    var world_arg: ?u32 = null;
    var packed_dir: ?[]const u8 = null;
    var i: usize = if (inplace) 3 else 4;
    while (i < args.len) : (i += 2) {
        if (i + 1 >= args.len) return error.Usage;
        const v = args[i + 1];
        if (std.mem.eql(u8, args[i], "--layers")) layers = try layerList(init.arena.allocator(), v) else if (!inplace and std.mem.eql(u8, args[i], "--chunk-rows")) chunk = try std.fmt.parseInt(u64, v, 10) else if (std.mem.eql(u8, args[i], "--samples")) samples = try std.fmt.parseInt(u64, v, 10) else if (std.mem.eql(u8, args[i], "--seed")) seed = try std.fmt.parseInt(u64, v, 10) else if (std.mem.eql(u8, args[i], "--rank")) rank_arg = try std.fmt.parseInt(u32, v, 10) else if (std.mem.eql(u8, args[i], "--world")) world_arg = try std.fmt.parseInt(u32, v, 10) else if (inplace and std.mem.eql(u8, args[i], "--packed")) packed_dir = v else return error.Usage;
    }
    if (inplace and (rank_arg == null or world_arg == null)) return error.InvalidEngramSpan;
    const rank = rank_arg orelse 0;
    const world = world_arg orelse 1;
    if (inplace and rank >= world) return error.InvalidEngramSpan;
    var pack = try host.pack.Pack.open(a, io, args[2]);
    defer pack.deinit();
    const found: []const u32 = if (inplace) &.{} else try ep.layersOf(a, &pack);
    defer a.free(found);
    const selected = layers orelse found;
    if (!inplace and selected.len == 0) return error.NoEngramTables;
    if (world == 0 or rank >= world) return error.Usage;
    // each layer's rows for this rank: its whole hash columns under the release's own Engram geometry
    const cfg = if (inplace) try host.config.Config.readBound(a, io, args[2], null, true) else try host.config.Config.read(a, io, args[2]);
    const ls = if (inplace and layers == null) cfg.engram_layers.items() else selected;
    if (ls.len == 0) return error.NoEngramTables;
    if (inplace and (cfg.engram_vocab == 0 or cfg.engram_vocab > std.math.maxInt(u32))) return error.EngramGeometryMismatch;
    if (inplace and world > std.math.maxInt(u32) - (cfg.engram_max_ngram - 1) * cfg.engram_heads) return error.InvalidEngramSpan;
    const spans = try init.arena.allocator().alloc(ep.Span, ls.len);
    for (ls, spans) |l, *sp| {
        sp.* = try et.rankRows(&cfg, l, rank, world);
        if (sp.total != (try ep.tableOf(&pack, l)).rows) return error.EngramGeometryMismatch;
    }
    if (inplace) {
        const v = try ep.verifyInplace(a, io, &pack, packed_dir, ls, spans, samples, seed);
        const seconds = @as(f64, @floatFromInt(v.elapsed_ns)) / std.time.ns_per_s;
        std.debug.print("{s}: {d} rows checked, {d} differing, {d} reads, {d} bytes read, {d:.3} seconds\n", .{ if (v.bad == 0) "PASS" else "FAIL", v.rows, v.bad, v.reads, v.bytes, seconds });
        if (v.bad != 0) return error.VerifyFailed;
        return;
    }
    if (std.mem.eql(u8, args[1], "manifest")) {
        const r = try em.manifestFor(a, io, args[2], args[3], seed);
        std.debug.print("{s}: {d} tables, {d} sampled rows against the release\n", .{ em.filename, r.tables, r.samples });
        return;
    }
    if (std.mem.eql(u8, args[1], "pack")) {
        var dir = try std.Io.Dir.cwd().createDirPathOpen(io, args[3], .{});
        defer dir.close(io);
        var plans: std.ArrayList(ep.Plan) = .empty;
        defer plans.deinit(a);
        for (ls, spans) |l, sp| {
            const rows = try ep.pack(a, io, &pack, dir, l, sp, chunk, progress);
            std.debug.print("layer {d}: rows {d}..{d} of {d} packed ({d}) for rank {d} of {d}\n", .{ l, sp.lo, sp.hi, sp.total, rows, rank, world });
            try plans.append(a, try ep.tableOf(&pack, l));
        }
        const m = try em.Manifest.build(a, io, args[3], &pack, plans.items, spans, seed);
        defer m.deinit();
        try m.write(a, io, args[3]);
        std.debug.print("{s}: {d} layers, {d} sampled rows\n", .{ em.filename, ls.len, m.samples.len });
    }
    const v = try ep.verify(a, io, &pack, args[3], ls, spans, samples, seed);
    std.debug.print("{s}: {d} rows read back through engram_rows, {d} differ\n", .{ if (v.bad == 0) "PASS" else "FAIL", v.rows, v.bad });
    if (v.bad != 0) return error.VerifyFailed;
}
