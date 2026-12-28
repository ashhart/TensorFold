//! FITQ folder discovery and logical headers for Qwen4's ordinary exact tensors and lookup rows.
const std = @import("std");
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const contract = @import("cuda_fitq_contract.zig");
const cfg = @import("config.zig");
const reader = @import("reader.zig");

pub fn marked(io: std.Io, dir: []const u8) !bool {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{}) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return false,
        else => return err,
    };
    defer d.close(io);
    const has_v1 = if (d.statFile(io, fq.folder.model_filename, .{})) |_| true else |err| switch (err) {
        error.FileNotFound => false,
        else => return err,
    };
    const has_v2 = if (d.statFile(io, fq.folder.manifest_filename, .{})) |_| true else |err| switch (err) {
        error.FileNotFound => false,
        else => return err,
    };
    if (has_v1 and has_v2) return error.AmbiguousFolder;
    if (!has_v1 and !has_v2) return false;
    try rejectCompeting(io, d);
    return true;
}

fn rejectCompeting(io: std.Io, dir: std.Io.Dir) !void {
    if (dir.statFile(io, "dense/exlr8-vocab.safetensors", .{})) |_| {
        return error.AmbiguousFolder;
    } else |err| switch (err) {
        error.FileNotFound, error.NotDir => {},
        else => return err,
    }
    var scan = try dir.openDir(io, ".", .{ .iterate = true });
    defer scan.close(io);
    var it = scan.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.endsWith(u8, entry.name, ".tffp5") or std.mem.endsWith(u8, entry.name, ".tffp6") or
            std.mem.eql(u8, entry.name, "pw_v5_tables.bin")) return error.AmbiguousFolder;
    }
}

pub fn openOrLayout(comptime has_fitq: bool, a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, shared: @import("weights.zig").SharedExpert, p: *cfg.Problem) !reader.Reader {
    if (try marked(io, dir)) {
        if (!has_fitq) return error.MissingFitq;
        return open(a, io, dir, c, p);
    }
    return reader.Reader.openLayout(a, io, dir, c, shared, p);
}

pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, p: *cfg.Problem) !reader.Reader {
    if (!try marked(io, dir)) return error.MissingFitq;
    var why: fq.Why = .{};
    var info = (try fq.folder.detectModel(a, io, dir, .{ .why = &why })) orelse return error.MissingFitq;
    defer info.deinit();
    if (!std.mem.eql(u8, info.model_type, "qwen4") and !std.mem.eql(u8, info.model_type, "qwen4_text") and
        !std.mem.eql(u8, info.model_type, "qwen4_moe") and !std.mem.eql(u8, info.model_type, "qwen4_moe_text"))
        return p.reject("FITQ model_type");
    var ck = try core.checkpoint.fitq_model.open(a, io, dir);
    errdefer ck.close();
    var header: core.safetensors.Header = .empty;
    errdefer header.deinit(a);
    for (ck.fitq.?.records) |*r| {
        if (r.kind == .signs) continue;
        const dtype = if (r.kind == .exact) r.dtype.? else core.safetensors.DType.bf16;
        var bytes: usize = dtype.size();
        for (r.shape[0..r.rank]) |n| bytes = try std.math.mul(usize, bytes, n);
        try header.put(a, r.name, .{ .dtype = dtype, .rank = r.rank, .shape = r.shape, .begin = 0, .end = bytes });
    }
    const ns = try reader.namespace(header, p);
    try reader.normPolicy(ns, c, p);
    const inv = try contract.inventory(a, ck.fitq.?, c, ns, header, p);
    defer contract.freeInventory(a, inv);
    var out: reader.Reader = .{ .a = a, .checkpoint = ck, .header = header, .namespace = ns, .stats = inv.stats };
    errdefer close(&out);
    try out.constants(c, p);
    return out;
}

pub fn get(r: *reader.Reader, record: *const fq.Record) !core.safetensors.Tensor {
    if (r.checkpoint.copies) |cache| if (cache.get(record.name)) |bytes| return tensor(record, bytes);
    if (!std.mem.endsWith(u8, record.name, "embed_tokens.weight") and
        std.mem.indexOf(u8, record.name, ".ple.ple_embedding.ngram_embedding") == null) return error.UnsupportedFitqKind;
    try contract.rows(record);
    const n = record.shape[0];
    const k = record.shape[1];
    const step = @min(n, fq.decode.rowStep(record));
    const q = try r.a.alloc(u8, step * k);
    defer r.a.free(q);
    const w = try r.a.alloc(f32, step * k);
    defer r.a.free(w);
    const bytes = try r.a.alloc(u8, try std.math.mul(usize, try std.math.mul(usize, n, k), 2));
    errdefer r.a.free(bytes);
    var lo: usize = 0;
    while (lo < n) : (lo += step) {
        const hi = @min(n, lo + step);
        fq.decode.rows(record, lo, hi, q, w);
        for (w[0 .. (hi - lo) * k], 0..) |v, i| {
            std.mem.writeInt(u16, bytes[2 * (lo * k + i) ..][0..2], core.bf16_round.bits(v), .little);
        }
    }
    const Cache = std.StringHashMapUnmanaged([]const u8);
    var created = false;
    const cache = if (r.checkpoint.copies) |p| @constCast(p) else blk: {
        const p = try r.a.create(Cache);
        p.* = .empty;
        r.checkpoint.copies = p;
        created = true;
        break :blk p;
    };
    errdefer if (created) {
        cache.deinit(r.a);
        r.a.destroy(cache);
        r.checkpoint.copies = null;
    };
    try cache.put(r.a, record.name, bytes);
    return tensor(record, bytes);
}

fn tensor(record: *const fq.Record, bytes: []const u8) core.safetensors.Tensor {
    return .{ .dtype = .bf16, .rank = 2, .shape = record.shape, .bytes = bytes };
}

pub fn rowCount(r: *const reader.Reader) usize {
    return if (r.checkpoint.copies) |cache| cache.count() else 0;
}

pub fn close(r: *reader.Reader) void {
    if (r.checkpoint.fitq == null) return;
    const cache = @constCast(r.checkpoint.copies orelse return);
    var it = cache.valueIterator();
    while (it.next()) |bytes| r.a.free(bytes.*);
    cache.deinit(r.a);
    r.a.destroy(cache);
    r.checkpoint.copies = null;
}
