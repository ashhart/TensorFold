//! Qwen4 FITQ 1.0 folder discovery and Metal-validated checkpoint opener.
const std = @import("std");
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const contract = @import("metal_fitq_contract.zig");
const cfg = @import("config.zig");
const reader = @import("reader.zig");

/// Reports whether `dir` is a FITQ 1.0 model folder and rejects competing packed checkpoint markers.
pub fn marked(io: std.Io, dir: []const u8) !bool {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{}) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return false,
        else => return err,
    };
    defer d.close(io);
    _ = d.statFile(io, fq.folder.model_filename, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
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

/// Builds the logical safetensors header view over all non-sign FITQ records.
pub fn buildHeader(a: std.mem.Allocator, index: fq.Index) !core.safetensors.Header {
    var header: core.safetensors.Header = .empty;
    errdefer header.deinit(a);
    for (index.records) |*r| {
        if (r.kind == .signs) continue;
        const dtype = if (r.kind == .exact) r.dtype.? else core.safetensors.DType.bf16;
        var bytes: usize = dtype.size();
        for (r.shape[0..r.rank]) |n| bytes = try std.math.mul(usize, bytes, n);
        try header.put(a, r.name, .{ .dtype = dtype, .rank = r.rank, .shape = r.shape, .begin = 0, .end = bytes });
    }
    return header;
}

/// Opens a Qwen4 FITQ 1.0 folder and validates every record against Metal 3.2 rules before returning.
pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, p: *cfg.Problem) !reader.Reader {
    if (!try marked(io, dir)) return error.MissingFitq;
    var why: fq.Why = .{};
    var info = (try fq.folder.detectModel(a, io, dir, .{ .why = &why })) orelse return error.MissingFitq;
    defer info.deinit();
    if (!std.mem.eql(u8, info.model_type, "qwen4") and !std.mem.eql(u8, info.model_type, "qwen4_text") and
        !std.mem.eql(u8, info.model_type, "qwen4_moe") and !std.mem.eql(u8, info.model_type, "qwen4_moe_text"))
        return p.reject("FITQ model_type");
    var ck = try core.checkpoint.fitq_model.open(a, io, dir);
    var transferred = false;
    errdefer if (!transferred) ck.close();
    var header = try buildHeader(a, ck.fitq.?);
    errdefer if (!transferred) header.deinit(a);
    const ns = try reader.namespace(header, p);
    try reader.normPolicy(ns, c, p);
    const inv = try contract.inventory(a, ck.fitq.?, c, ns, header, p);
    defer contract.freeInventory(a, inv);
    var out: reader.Reader = .{ .a = a, .checkpoint = ck, .header = header, .namespace = ns, .stats = inv.stats };
    transferred = true;
    errdefer out.close();
    try out.constants(c, p);
    return out;
}

/// Opens a Qwen4 FITQ 1.0 folder and returns both the checked reader and its Metal inventory.
pub fn openWithInventory(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, p: *cfg.Problem) !struct { reader: reader.Reader, inventory: contract.Inventory } {
    var r = try open(a, io, dir, c, p);
    errdefer r.close();
    const inv = try contract.inventory(a, r.checkpoint.fitq.?, c, r.namespace, r.header, p);
    return .{ .reader = r, .inventory = inv };
}
