//! CPU-only commands for the admitted adapter and serial oracle.
const std = @import("std");
const adapter = @import("loop_adapter.zig");
const reference = @import("loop_reference.zig");
const Config = @import("config.zig").Config;

const usage =
    \\usage: tf-dsv41-loop-check adapter BASE ADAPTER MANIFEST_SHA256 DEPTH
    \\       tf-dsv41-loop-check entry BASE ADAPTER MANIFEST_SHA256 ANCHOR PRIOR OUT
;

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 2 and std.mem.eql(u8, args[1], "--help")) {
        std.debug.print("{s}\n", .{usage});
        return 0;
    }
    run(init.gpa, init.io, args) catch |err| {
        std.debug.print("{t}\n{s}\n", .{ err, usage });
        return 1;
    };
    return 0;
}

fn run(a: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    if (args.len == 6 and std.mem.eql(u8, args[1], "adapter"))
        return check(a, io, args[2], args[3], try adapter.parseDigest(args[4]), try adapter.Depth.parse(args[5]));
    if (args.len == 8 and std.mem.eql(u8, args[1], "entry"))
        return entry(a, io, args[2], args[3], try adapter.parseDigest(args[4]), .{ args[5], args[6], args[7] });
    return error.BadArguments;
}

fn check(a: std.mem.Allocator, io: std.Io, base: []const u8, dir: []const u8, pin: adapter.Digest, depth: adapter.Depth) !void {
    const cfg = try Config.read(a, io, base);
    var model = try adapter.Adapter.open(a, io, dir, pin, &cfg);
    defer model.close(io);
    var fits: [adapter.world]adapter.Fit = undefined;
    for (&fits, 0..) |*f, rank| f.* = try model.fit(&cfg, depth, @intCast(rank), adapter.world);
    var buf: [512]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &buf);
    try std.json.Stringify.value(.{ .adapter_sha256 = std.fmt.bytesToHex(model.identity, .lower), .depth = @backingInt(depth), .core = .{ adapter.core_start, adapter.core_end }, .ranks = fits }, .{}, &out.interface);
    try out.interface.writeByte('\n');
    try out.interface.flush();
}

fn entry(a: std.mem.Allocator, io: std.Io, base: []const u8, dir: []const u8, pin: adapter.Digest, args: struct { []const u8, []const u8, []const u8 }) !void {
    const cfg = try Config.read(a, io, base);
    var model = try adapter.Adapter.open(a, io, dir, pin, &cfg);
    defer model.close(io);
    const weights = try model.entry(&cfg, 1);
    const cwd = std.Io.Dir.cwd();
    const old = try cwd.readFileAllocOptions(io, args[0], a, .limited(16 << 20), .of(u16), null);
    defer a.free(old);
    const past = try cwd.readFileAllocOptions(io, args[1], a, .limited(16 << 20), .of(u16), null);
    defer a.free(past);
    const hidden: usize = cfg.hidden;
    const hc: usize = cfg.hc_mult;
    const token_bytes = hc * hidden * @sizeOf(u16);
    if (old.len == 0 or old.len != past.len or old.len % token_bytes != 0) return error.BadLoopReferenceRows;
    const anchors: []const u16 = std.mem.bytesAsSlice(u16, old);
    const priors: []const u16 = std.mem.bytesAsSlice(u16, past);
    const out = try a.alloc(u16, anchors.len);
    defer a.free(out);
    const pair = try a.alloc(f32, 2 * hidden);
    defer a.free(pair);
    const mid = try a.alloc(f32, adapter.entry_rank);
    defer a.free(mid);
    const delta = try a.alloc(f32, hidden);
    defer a.free(delta);
    const work: reference.Work = .{ .pair = pair, .mid = mid, .delta = delta };
    for (0..old.len / token_bytes) |token| {
        for (0..hc) |stream| {
            const pos = (token * hc + stream) * hidden;
            try reference.entry(anchors[pos..][0..hidden], priors[pos..][0..hidden], weights, stream, work, out[pos..][0..hidden]);
        }
    }
    try cwd.writeFile(io, .{ .sub_path = args[2], .data = std.mem.sliceAsBytes(out) });
}

test "loop check refuses GPU and incomplete operations" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    try std.testing.expectError(error.BadArguments, run(a, io, &.{ "loop-check", "generate", "base", "adapter", "pin", "out" }));
    try std.testing.expectError(error.BadArguments, run(a, io, &.{ "loop-check", "entry", "base", "adapter", "pin" }));
    try std.testing.expectError(error.BadLoopDigest, run(a, io, &.{ "loop-check", "adapter", "base", "adapter", "pin", "2" }));
}
