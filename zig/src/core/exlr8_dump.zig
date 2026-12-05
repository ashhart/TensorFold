//! Named EXLR8 tensors and complete expert projections as little-endian FP32 with hashes.
const std = @import("std");
const ex = @import("exlr8.zig");
const meta = ex.metadata;
const Io = std.Io;
pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 2) return usage();
    if (std.mem.eql(u8, args[1], "list") and (args.len == 3 or args.len == 4)) {
        var file = try ex.safetensors.File.open(a, io, args[2]);
        defer file.close(io);
        const view = try meta.View.parse(a, file.map.memory);
        for (view.names.keys(), view.names.values()) |name, entry| {
            if (std.mem.startsWith(u8, name, "__pad.")) continue;
            if (args.len == 4 and std.mem.indexOf(u8, name, args[3]) == null) continue;
            const line = try std.json.Stringify.valueAlloc(a, .{ .tensor = name, .dtype = @tagName(entry.dtype), .shape = entry.shape[0..entry.rank], .bytes = entry.end - entry.begin }, .{});
            std.debug.print("{s}\n", .{line});
        }
    } else if (std.mem.eql(u8, args[1], "profile") and args.len == 3) {
        const text = try Io.Dir.cwd().readFileAlloc(io, args[2], a, .limited(64 << 20));
        const document = try ex.manifest.Document.parse(a, text);
        std.debug.print("PASS profile {s}: {d} layers\n", .{ document.name, document.layers.count() });
    } else if (std.mem.eql(u8, args[1], "plain") and args.len == 5) {
        var file = try ex.safetensors.File.open(a, io, args[2]);
        defer file.close(io);
        const view = try meta.View.parse(a, file.map.memory);
        const tensor = view.get(args[3]) orelse return error.MissingExlr8Tensor;
        const values = try a.alloc(f32, tensor.bytes.len / tensor.dtype.size());
        for (values, 0..) |*value, i| value.* = switch (tensor.dtype) {
            .f16 => @as(f16, @bitCast(std.mem.readInt(u16, tensor.bytes[2 * i ..][0..2], .little))),
            .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, tensor.bytes[2 * i ..][0..2], .little)) << 16),
            .f32 => @bitCast(std.mem.readInt(u32, tensor.bytes[4 * i ..][0..4], .little)),
            else => return error.NotExlr8PlainFloat,
        };
        try save(a, io, args[4], args[2], args[3], tensor.shape[0..tensor.rank], values);
    } else if (std.mem.eql(u8, args[1], "dense") and (args.len == 5 or args.len == 9)) {
        var file = try ex.safetensors.File.open(a, io, args[2]);
        defer file.close(io);
        const view = try meta.View.parse(a, file.map.memory);
        var profile: ?ex.manifest.File = null;
        defer if (profile) |*p| p.deinit(io);
        var matrix: ex.dense.Matrix = undefined;
        if (args.len == 9) {
            profile = try ex.manifest.File.open(a, io, args[5], args[6]);
            const layer = try std.fmt.parseInt(usize, args[8], 10);
            matrix = try ex.dense.files.selected(view, a, args[3], profile.?.document, layer);
            if (profile.?.document.payload) |payload| matrix = try (try ex.manifest.Overlay.init(payload)).matrix(view, args[7], matrix);
        } else matrix = if (view.meta.contains("rows")) (try ex.dense.files.Split.fromView(view, a, args[3])).matrix else try ex.dense.Matrix.fromView(view, a, args[3]);
        const out = try a.alloc(f32, try std.math.mul(usize, matrix.record.out, matrix.record.in));
        try ex.dense.decode(matrix, a, out);
        try save(a, io, args[4], args[2], args[3], &.{ matrix.record.out, matrix.record.in }, out);
    } else if (std.mem.eql(u8, args[1], "expert") and (args.len == 8 or args.len == 9)) {
        const layer_id = try std.fmt.parseInt(u16, args[3], 10);
        const expert = try std.fmt.parseInt(usize, args[4], 10);
        const proj = std.meta.stringToEnum(ex.experts.Proj, args[5]) orelse return error.BadExlr8Projection;
        const store = try meta.Store.named(args[6]);
        var layer = try ex.experts.Layer.open(a, io, args[2], layer_id);
        defer layer.close(io);
        if (expert > layer.shape.experts) return error.BadExlr8Expert;
        const units = if (expert == layer.shape.experts) layer.shared_units else layer.shape.units();
        const intermediate = units * 128;
        const rows = if (proj == .down) layer.shape.hidden else intermediate;
        const cols = if (proj == .down) intermediate else layer.shape.hidden;
        const out = try a.alloc(f32, try std.math.mul(usize, rows, cols));
        const part = try a.alloc(f32, layer.shape.hidden * 128);
        var profile: ?ex.manifest.File = null;
        defer if (profile) |*p| p.deinit(io);
        if (args.len == 9) profile = try ex.manifest.File.open(a, io, args[2], args[8]);
        for (0..units) |unit| {
            const value = if (profile) |p| try layer.selected(p.document, expert, proj, unit) else try layer.unit(expert, proj, unit, store);
            try ex.experts.decodeUnit(a, value, part);
            if (proj == .down) {
                for (0..rows) |r| @memcpy(out[r * cols + unit * 128 ..][0..128], part[r * 128 ..][0..128]);
            } else @memcpy(out[unit * 128 * cols ..][0..part.len], part);
        }
        const name = try hfName(a, layer.view, layer_id, expert, proj, expert == layer.shape.experts);
        try save(a, io, args[7], args[2], name, &.{ rows, cols }, out);
    } else return usage();
}
fn hfName(a: std.mem.Allocator, view: meta.View, layer: usize, expert: usize, proj: ex.experts.Proj, shared: bool) ![]const u8 {
    const key = try std.fmt.allocPrint(a, "{s}{s}", .{ if (shared) "shared." else "", proj.name() });
    const pattern = if (view.meta.contains("expert_names")) try meta.string((try meta.object(try view.metadataJson(a, "expert_names"))).get(key)) else try std.fmt.allocPrint(a, "mlp.{s}.{s}_proj", .{ if (shared) "shared_experts" else "experts.{e}", proj.name() });
    const expanded = try std.mem.replaceOwned(u8, a, pattern, "{e}", try std.fmt.allocPrint(a, "{d}", .{expert}));
    const prefix = if (view.meta.get("hf_prefix")) |v| try meta.string(v) else try std.fmt.allocPrint(a, "{s}{d}.", .{ if (view.meta.get("tensor_prefix")) |v| try meta.string(v) else "model.layers.", layer });
    return std.fmt.allocPrint(a, "{s}{s}.weight", .{ prefix, expanded });
}
fn save(a: std.mem.Allocator, io: Io, path: []const u8, file: []const u8, tensor: []const u8, shape: []const usize, values: []const f32) !void {
    const bytes = try a.alloc(u8, values.len * 4);
    for (values, 0..) |v, i| std.mem.writeInt(u32, bytes[4 * i ..][0..4], @bitCast(v), .little);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const record = try std.json.Stringify.valueAlloc(a, .{ .format = "exlr8-fp32-dump-v1", .file = file, .tensor = tensor, .shape = shape, .dtype = "F32", .byte_order = "little", .bytes = bytes.len, .xxhash64 = try std.fmt.allocPrint(a, "{x:0>16}", .{ex.xxhash64.hash(0, bytes)}), .sha256 = std.fmt.bytesToHex(digest, .lower) }, .{ .whitespace = .indent_2 });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}.json", .{path}), .data = record });
    std.debug.print("{s}\n", .{record});
}
fn usage() error{Usage} {
    std.debug.print("tf-exlr8-dump list FILE [SUBSTRING]\n" ++ "tf-exlr8-dump profile FILE\n" ++ "tf-exlr8-dump plain FILE TENSOR OUT\n" ++ "tf-exlr8-dump dense FILE MATRIX OUT [ROOT PROFILE NAMESPACE LAYER]\n" ++
        "tf-exlr8-dump expert ROOT LAYER EXPERT gate|up|down STORE OUT [PROFILE]\n", .{});
    return error.Usage;
}
