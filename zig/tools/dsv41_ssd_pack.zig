//! `tf-dsv41-ssd-pack`: pack and verify DeepSeek-V4.1 routed experts into 4 KiB-aligned ESPA SSD packs.
const std = @import("std");
const host = @import("dsv41");

const ssd = host.ssd_expert_pack;

const usage =
    \\usage: tf-dsv41-ssd-pack pack   CHECKPOINT_DIR OUT_DIR  [--rank R --world W] [--layers LO-HI]
    \\       tf-dsv41-ssd-pack verify CHECKPOINT_DIR PACK_DIR [--rank R --world W] [--layers LO-HI]
    \\       tf-dsv41-ssd-pack check  PACK_DIR                [--rank R --world W]
    \\
;

pub const max_layer_range: u32 = 4096;

pub fn parseLayerRange(a: std.mem.Allocator, text: []const u8) ![]u32 {
    const dash = std.mem.indexOfScalar(u8, text, '-') orelse return error.Usage;
    const lo = try std.fmt.parseInt(u32, text[0..dash], 10);
    const hi = try std.fmt.parseInt(u32, text[dash + 1 ..], 10);
    if (lo > hi) return error.Usage;
    const count_u64 = @as(u64, hi) - @as(u64, lo) + 1;
    if (count_u64 > max_layer_range) return error.Usage;
    const count: usize = @intCast(count_u64);
    const out = try a.alloc(u32, count);
    for (out, 0..) |*dst, i| dst.* = lo + @as(u32, @intCast(i));
    return out;
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 3) {
        std.debug.print("{s}", .{usage});
        return error.Usage;
    }
    const cmd = args[1];
    const is_check = std.mem.eql(u8, cmd, "check");
    const is_pack = std.mem.eql(u8, cmd, "pack");
    const is_verify = std.mem.eql(u8, cmd, "verify");
    if (!is_check and !is_pack and !is_verify) {
        std.debug.print("{s}", .{usage});
        return error.Usage;
    }
    const opt_start: usize = if (is_check) 3 else 4;
    if (args.len < opt_start) {
        std.debug.print("{s}", .{usage});
        return error.Usage;
    }

    var rank: u32 = 0;
    var world: u32 = 1;
    var blocks: ?[]u32 = null;
    var i: usize = opt_start;
    while (i < args.len) : (i += 2) {
        if (i + 1 >= args.len) return error.Usage;
        if (std.mem.eql(u8, args[i], "--rank")) {
            rank = try std.fmt.parseInt(u32, args[i + 1], 10);
        } else if (std.mem.eql(u8, args[i], "--world")) {
            world = try std.fmt.parseInt(u32, args[i + 1], 10);
        } else if (std.mem.eql(u8, args[i], "--layers")) {
            blocks = try parseLayerRange(init.arena.allocator(), args[i + 1]);
        } else {
            return error.Usage;
        }
    }
    if (world == 0 or rank >= world) return error.Usage;

    // Validate configured opt-in SSD tier env values early (default off when unset).
    _ = try ssd.SsdConfig.fromEnv();

    if (is_check) {
        var dir = try std.Io.Dir.cwd().openDir(io, args[2], .{});
        defer dir.close(io);
        var loaded = try ssd.verifyPack(a, io, dir, rank, world);
        defer loaded.deinit();
        std.debug.print(
            "verified {s} rank {d}/{d}: {d} layers x {d} experts (stride {d} bytes)\n",
            .{
                @tagName(loaded.pack_manifest.layout.format),
                rank,
                world,
                loaded.pack_manifest.layout.num_layers,
                loaded.pack_manifest.layout.experts_per_layer,
                loaded.pack_manifest.layout.stride_bytes,
            },
        );
        return;
    }

    const cfg = try host.config.Config.read(a, io, args[2]);
    var pack = try host.pack.Pack.open(a, io, args[2]);
    defer pack.deinit();
    var pl = try host.plan.build(a, &cfg, &pack, .{
        .rank = rank,
        .world = world,
        .blocks = blocks,
        .float_linear = true,
    });
    defer pl.deinit();

    if (is_pack) {
        var out_dir = try std.Io.Dir.cwd().createDirPathOpen(io, args[3], .{});
        defer out_dir.close(io);
        const sum = try ssd.packFromPlan(a, io, &pack, &pl, out_dir);
        std.debug.print(
            "packed {s} rank {d}/{d}: {d} rows ({d} layers x {d} experts), stride {d} bytes, total {d} bytes\n",
            .{ @tagName(sum.format), rank, world, sum.rows_written, sum.num_layers, sum.experts_per_layer, sum.stride_bytes, sum.total_bytes },
        );
        return;
    }

    var pack_dir = try std.Io.Dir.cwd().openDir(io, args[3], .{});
    defer pack_dir.close(io);
    const checked = try ssd.verifyAgainstPlan(a, io, &pack, &pl, pack_dir);
    std.debug.print("verified {d} expert rows verbatim against source checkpoint (rank {d}/{d})\n", .{ checked, rank, world });
}

test "dsv41_ssd_pack: parseLayerRange uses checked bounds and refuses u32 overflow ranges" {
    const a = std.testing.allocator;
    const ok = try parseLayerRange(a, "2-4");
    defer a.free(ok);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3, 4 }, ok);
    try std.testing.expectError(error.Usage, parseLayerRange(a, "0-4294967295"));
    try std.testing.expectError(error.Usage, parseLayerRange(a, "0-4096"));
    try std.testing.expectError(error.Usage, parseLayerRange(a, "5-3"));
}
