//! Multithreaded offline fp64 packer and verifier for Hy4-flash `.hy4e` Engram tables (100 B/row).
const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const config = @import("config.zig");
const engram_hash = @import("engram_hash.zig");
const ep = @import("../engram_fp8.zig");
const er = @import("engram_nvme.zig");
const partition = @import("partition.zig");
const reader = @import("engram_reader.zig");

const Config = config.Config;
const Io = std.Io;

pub const default_chunk: usize = 1 << 20;

pub fn headerOf(c: Config, slot: usize) ep.Header {
    var total: u64 = 0;
    for (c.engram_sizes[slot]) |s| total += s;
    return .{
        .layer = c.engram_ids[slot] - 1,
        .layer_id = c.engram_ids[slot],
        .seed = c.engram_seed,
        .rows = total,
        .sizes = c.engram_sizes[slot],
    };
}

pub fn checkHeaderConfig(h: ep.Header, c: Config, slot: usize, why: *config.Why) !void {
    if (h.layer_id != c.engram_ids[slot] or h.seed != c.engram_seed) {
        why.set("Engram pack layer_id {d} seed {d} != config layer_id {d} seed {d}", .{ h.layer_id, h.seed, c.engram_ids[slot], c.engram_seed });
        return error.UnsupportedEngram;
    }
    for (h.sizes, c.engram_sizes[slot], 0..) |got, want, i| if (got != want) {
        why.set("Engram pack layer {d} head {d}: {d} rows != config {d}", .{ h.layer, i, got, want });
        return error.UnsupportedEngram;
    };
}

pub const TableLoc = struct {
    shard_path: []u8,
    data_offset: u64,
    rows: u64,

    pub fn deinit(t: *TableLoc, gpa: std.mem.Allocator) void {
        gpa.free(t.shard_path);
        t.* = undefined;
    }
};

/// Locates `model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight` without mapping every shard.
pub fn locateTable(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, layer: usize) !TableLoc {
    var tbuf: [128]u8 = undefined;
    const tname = try std.fmt.bufPrint(&tbuf, "model.layers.{d}.engram_layer.multi_head_embedding.embedding.weight", .{layer});
    const idx_path = try std.fs.path.join(gpa, &.{ model_dir, "model.safetensors.index.json" });
    defer gpa.free(idx_path);
    const shard_path = blk: {
        if (Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(1 << 26))) |text| {
            defer gpa.free(text);
            var parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.BadIndex;
            const wm = parsed.value.object.get("weight_map") orelse return error.BadIndex;
            if (wm != .object) return error.BadIndex;
            const sv = wm.object.get(tname) orelse return error.MissingEngramTable;
            if (sv != .string) return error.BadIndex;
            break :blk try std.fs.path.join(gpa, &.{ model_dir, sv.string });
        } else |e| switch (e) {
            error.FileNotFound => break :blk try std.fs.path.join(gpa, &.{ model_dir, "model.safetensors" }),
            else => return e,
        }
    };
    errdefer gpa.free(shard_path);
    const f = try Io.Dir.cwd().openFile(io, shard_path, .{});
    defer f.close(io);
    var len_bytes: [8]u8 = undefined;
    if (try f.readPositionalAll(io, &len_bytes, 0) != 8) return error.BadSafetensors;
    const hlen = std.mem.readInt(u64, &len_bytes, .little);
    if (hlen == 0 or hlen > (1 << 26)) return error.BadSafetensors;
    const hjson = try gpa.alloc(u8, @intCast(hlen));
    defer gpa.free(hjson);
    if (try f.readPositionalAll(io, hjson, 8) != hjson.len) return error.BadSafetensors;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, hjson, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadSafetensors;
    const entry = parsed.value.object.get(tname) orelse return error.MissingEngramTable;
    if (entry != .object) return error.BadSafetensors;
    const dtype = entry.object.get("dtype") orelse return error.BadSafetensors;
    if (dtype != .string or !std.mem.eql(u8, dtype.string, "BF16")) return error.UnexpectedTensor;
    const shape = entry.object.get("shape") orelse return error.BadSafetensors;
    if (shape != .array or shape.array.items.len != 2) return error.UnexpectedTensor;
    if (shape.array.items[0] != .integer or shape.array.items[0].integer <= 0) return error.UnexpectedTensor;
    if (shape.array.items[1] != .integer or shape.array.items[1].integer != ep.dim) return error.UnexpectedTensor;
    const rows: u64 = @intCast(shape.array.items[0].integer);
    const offs = entry.object.get("data_offsets") orelse return error.BadSafetensors;
    if (offs != .array or offs.array.items.len != 2) return error.BadSafetensors;
    if (offs.array.items[0] != .integer or offs.array.items[1] != .integer or offs.array.items[0].integer < 0) return error.BadSafetensors;
    const off0: u64 = @intCast(offs.array.items[0].integer);
    const off1: u64 = @intCast(offs.array.items[1].integer);
    if (off1 < off0 or off1 - off0 != rows * ep.dim * 2) return error.BadSafetensors;
    const base = 8 + hlen + off0;
    if (base + (off1 - off0) > try f.length(io)) return error.BadSafetensors;
    return .{ .shard_path = shard_path, .data_offset = base, .rows = rows };
}

fn packSlice(in_bytes: []const u8, out_bytes: []u8, r0: usize, r1: usize) void {
    for (r0..r1) |i| ep.packRow(in_bytes[i * ep.dim * 2 ..][0 .. ep.dim * 2], out_bytes[i * ep.row_bytes ..][0..ep.row_bytes]);
}

fn dropCache(file: Io.File, off: u64, len: u64) void {
    if (comptime builtin.os.tag == .linux) {
        _ = std.os.linux.fadvise(file.handle, @intCast(off), @intCast(len), std.os.linux.POSIX_FADV.DONTNEED);
    }
}

pub const Progress = *const fn (layer: usize, done: u64, total: u64) void;

/// Streams layer `layer`'s bf16 Engram table into `<out_dir>/engram_layer<layer>.hy4e` across `threads` workers.
pub fn packLayer(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, out_dir: Io.Dir, c: Config, layer: usize, chunk_rows: usize, threads: usize, progress: ?Progress) !u64 {
    var why: config.Why = .{};
    try engram_hash.check(c, &why);
    return packLayerRaw(gpa, io, model_dir, out_dir, c, layer, chunk_rows, threads, progress);
}

fn packLayerRaw(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, out_dir: Io.Dir, c: Config, layer: usize, chunk_rows: usize, threads: usize, progress: ?Progress) !u64 {
    if (chunk_rows == 0) return error.InvalidChunk;
    const slot = c.engramSlot(layer) orelse return error.NotEngramLayer;
    const head = headerOf(c, slot);
    var loc = try locateTable(gpa, io, model_dir, layer);
    defer loc.deinit(gpa);
    if (loc.rows != head.rows) return error.UnexpectedTensor;

    const shard = try Io.Dir.cwd().openFile(io, loc.shard_path, .{});
    defer shard.close(io);
    var nbuf: [64]u8 = undefined;
    const name = try ep.fileName(&nbuf, layer);
    var pbuf: [72]u8 = undefined;
    const part = try std.fmt.bufPrint(&pbuf, "{s}.part", .{name});
    const out_file = try out_dir.createFile(io, part, .{});
    var closed = false;
    errdefer {
        if (!closed) out_file.close(io);
        out_dir.deleteFile(io, part) catch {};
    }
    const hbytes = head.encode();
    try out_file.writePositionalAll(io, &hbytes, 0);

    const step: usize = @intCast(@min(@as(u64, chunk_rows), head.rows));
    const in_buf = try gpa.alloc(u8, step * ep.dim * 2);
    defer gpa.free(in_buf);
    const out_buf = try gpa.alloc(u8, step * ep.row_bytes);
    defer gpa.free(out_buf);
    const max_workers = @max(@min(threads, 64), 1);
    const pool = try gpa.alloc(std.Thread, max_workers);
    defer gpa.free(pool);

    var done: u64 = 0;
    while (done < head.rows) {
        const k: usize = @intCast(@min(@as(u64, step), head.rows - done));
        const in_off = loc.data_offset + done * ep.dim * 2;
        if (try shard.readPositionalAll(io, in_buf[0 .. k * ep.dim * 2], in_off) != k * ep.dim * 2) return error.ShortRead;
        dropCache(shard, in_off & ~@as(u64, 4095), k * ep.dim * 2);

        const workers = @min(max_workers, @max((k + 4095) / 4096, 1));
        if (workers <= 1) {
            packSlice(in_buf, out_buf, 0, k);
        } else {
            const share = (k + workers - 1) / workers;
            var spawned: usize = 0;
            for (0..workers) |w| {
                const r0 = w * share;
                if (r0 >= k) break;
                const r1 = @min(r0 + share, k);
                pool[spawned] = try std.Thread.spawn(.{ .stack_size = 1 << 19 }, packSlice, .{ in_buf, out_buf, r0, r1 });
                spawned += 1;
            }
            for (pool[0..spawned]) |th| th.join();
        }
        try out_file.writePositionalAll(io, out_buf[0 .. k * ep.row_bytes], ep.header_bytes + done * ep.row_bytes);
        done += k;
        if ((done / step) % 8 == 0) {
            try out_file.sync(io);
            dropCache(out_file, 0, ep.header_bytes + done * ep.row_bytes);
        }
        if (progress) |cb| cb(layer, done, head.rows);
    }
    try out_file.sync(io);
    dropCache(out_file, 0, 0);
    out_file.close(io);
    closed = true;
    try out_dir.rename(part, out_dir, name, io);
    return head.rows;
}

pub const Verified = struct { rows: u64 = 0, bad: u64 = 0 };

/// Verifies `samples` random rows plus boundary rows of `<engram_dir>/engram_layer<layer>.hy4e` against the shard.
pub fn verifyLayer(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, engram_dir: []const u8, c: Config, layer: usize, samples: usize, seed: u64) !Verified {
    const slot = c.engramSlot(layer) orelse return error.NotEngramLayer;
    var loc = try locateTable(gpa, io, model_dir, layer);
    defer loc.deinit(gpa);
    var nbuf: [64]u8 = undefined;
    const ppath = try std.fs.path.join(gpa, &.{ engram_dir, try ep.fileName(&nbuf, layer) });
    defer gpa.free(ppath);
    const pfile = try Io.Dir.cwd().openFile(io, ppath, .{});
    defer pfile.close(io);
    var hb: [ep.header_bytes]u8 = undefined;
    if (try pfile.readPositionalAll(io, &hb, 0) != ep.header_bytes) return error.BadHy4EngramPack;
    const h = try ep.Header.parse(&hb, try pfile.length(io));
    var why: config.Why = .{};
    try checkHeaderConfig(h, c, slot, &why);

    const shard = try Io.Dir.cwd().openFile(io, loc.shard_path, .{});
    defer shard.close(io);
    var ids: std.ArrayList(u64) = .empty;
    defer ids.deinit(gpa);
    try ids.append(gpa, 0);
    try ids.append(gpa, h.rows - 1);
    var acc: u64 = 0;
    for (h.sizes) |s| {
        try ids.append(gpa, acc);
        try ids.append(gpa, acc + s - 1);
        acc += s;
    }
    var prng = std.Random.DefaultPrng.init(seed ^ layer);
    const rng = prng.random();
    for (0..samples) |_| try ids.append(gpa, rng.uintLessThan(u64, h.rows));

    var v: Verified = .{};
    var bf_row: [ep.dim * 2]u8 = undefined;
    var want_rec: [ep.row_bytes]u8 = undefined;
    var got_rec: [ep.row_bytes]u8 = undefined;
    for (ids.items) |r| {
        if (try shard.readPositionalAll(io, &bf_row, loc.data_offset + r * ep.dim * 2) != bf_row.len) return error.ShortRead;
        if (try pfile.readPositionalAll(io, &got_rec, ep.header_bytes + r * ep.row_bytes) != got_rec.len) return error.ShortRead;
        ep.packRow(&bf_row, &want_rec);
        v.rows += 1;
        if (!std.mem.eql(u8, &want_rec, &got_rec)) v.bad += 1;
    }
    return v;
}

test "packLayer and verifyLayer round-trip a synthetic safetensors shard and match NVMe vs resident across world 1, 2 and 4" {
    const a = testing.allocator;
    const io = testing.io;
    const release_cfg = @embedFile("fixtures/config.json");
    var why: config.Why = .{};
    var c = try config.parse(a, release_cfg, &why);
    const small_sizes = [16]u64{ 503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607 };
    c.engram_sizes[0] = small_sizes;
    const h = headerOf(c, 0);
    const total: usize = @intCast(h.rows);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const model_dir = try std.fs.path.join(a, &.{ root, "model" });
    defer a.free(model_dir);
    const out_path = try std.fs.path.join(a, &.{ root, "out" });
    defer a.free(out_path);
    var mdir = try std.Io.Dir.cwd().createDirPathOpen(io, model_dir, .{});
    defer mdir.close(io);
    var odir = try std.Io.Dir.cwd().createDirPathOpen(io, out_path, .{});
    defer odir.close(io);

    const payload_len = total * ep.dim * 2;
    const hjson = try std.fmt.allocPrint(
        a,
        "{{\"model.layers.1.engram_layer.multi_head_embedding.embedding.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},96],\"data_offsets\":[0,{d}]}}}}",
        .{ total, payload_len },
    );
    defer a.free(hjson);
    const shard_bytes = try a.alloc(u8, 8 + hjson.len + payload_len);
    defer a.free(shard_bytes);
    std.mem.writeInt(u64, shard_bytes[0..8], hjson.len, .little);
    @memcpy(shard_bytes[8..][0..hjson.len], hjson);
    var prng = std.Random.DefaultPrng.init(77);
    const bf_in = shard_bytes[8 + hjson.len ..];
    for (0..total * ep.dim) |i| {
        const u: u16 = @intCast(prng.random().uintLessThan(u32, 0x4200));
        std.mem.writeInt(u16, bf_in[2 * i ..][0..2], u, .little);
    }
    try mdir.writeFile(io, .{ .sub_path = "model.safetensors", .data = shard_bytes });

    const packed_rows = try packLayerRaw(a, io, model_dir, odir, c, 1, 2048, 2, null);
    try testing.expectEqual(h.rows, packed_rows);
    const ver = try verifyLayer(a, io, model_dir, out_path, c, 1, 128, 7);
    try testing.expectEqual(@as(u64, 0), ver.bad);
    try testing.expect(ver.rows >= 128);

    const ppath = try std.fs.path.join(a, &.{ out_path, "engram_layer1.hy4e" });
    defer a.free(ppath);
    const file_bytes = try Io.Dir.cwd().readFileAlloc(io, ppath, a, .limited(1 << 24));
    defer a.free(file_bytes);
    for ([_]usize{ 1, 2, 4 }) |world| {
        for (0..world) |rk| {
            const p = try partition.Engram.of(c, rk, world);
            const sh = p.rows(c, 0);
            const spec: er.OpenSpec = .{ .path = ppath, .lo = sh.lo, .len = sh.len, .row_bytes = ep.row_bytes };
            const nvme = try er.Rows.open(a, io, &.{spec}, 4096);
            defer nvme.close();
            var res = reader.Reader{
                .gpa = a,
                .c = c,
                .at = .{ .rank = rk, .world = world },
                .part = p,
                .mode = .resident,
                .slots = try a.dupe(usize, &.{0}),
                .shares = try a.dupe(partition.Share, &.{sh}),
                .resident = blk: {
                    const arr = try a.alloc([]u8, 1);
                    arr[0] = try a.dupe(u8, file_bytes[ep.header_bytes + sh.lo * ep.row_bytes ..][0 .. sh.len * ep.row_bytes]);
                    break :blk arr;
                },
            };
            defer res.close();

            var q: [64]i64 = undefined;
            q[0] = @intCast(sh.lo);
            q[1] = @intCast(sh.lo + sh.len - 1);
            for (q[2..]) |*id| id.* = @intCast(sh.lo + prng.random().uintLessThan(usize, sh.len));
            var got_nvme: [q.len * ep.row_bytes]u8 = undefined;
            var got_res: [q.len * ep.row_bytes]u8 = undefined;
            try nvme.rawRows(0, &q, &got_nvme);
            try res.fetch(0, &q, &got_res);
            try testing.expectEqualSlices(u8, &got_nvme, &got_res);
        }
    }
}
