//! `serve --auto-fit`: the contract `tensorfold fit` prints, applied before the load; zero-flag serve is unchanged.
const std = @import("std");
const cli = @import("cli.zig");

pub const flags = [_]cli.Flag{.{ .name = "--auto-fit", .kind = .store_true, .native = true }};

/// True when `name` is `--auto-fit`.
pub fn apply(out: *cli.Args, name: []const u8) bool {
    if (!std.mem.eql(u8, name, "--auto-fit")) return false;
    out.auto_fit = true;
    return true;
}

/// Under --auto-fit: the receipt `fit` gives these flags; a refusal stops the load, a fit fills an omitted context.
pub fn gate(a: std.mem.Allocator, io: std.Io, dir: []const u8, args: *cli.Args) !?[]const u8 {
    if (!args.auto_fit) return null;
    const fit = @import("checkpoint_cli").fit;
    const r = try fit.receipt(a, io, dir, fit.serveFlags(args.*), @import("checkpoint_cli").fit_source.source());
    var line: std.Io.Writer.Allocating = .init(a);
    try r.writeProse(&line.writer);
    const text = std.mem.trimEnd(u8, line.written(), "\n");
    if (r.exit() != 0) return try std.fmt.allocPrint(a, "--auto-fit: {s}", .{text});
    if (fit.serveContext(r)) |context| args.context = context;
    std.debug.print("[tensorfold] auto-fit: {s}\n", .{text});
    return null;
}

test "auto fit: --auto-fit is an opt-in native flag; zero-flag serve leaves it off" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var usage: cli.Usage = .{};
    try std.testing.expect(!(try cli.parse(arena.allocator(), &.{"model"}, &usage)).auto_fit);
    try std.testing.expect((try cli.parse(arena.allocator(), &.{ "model", "--auto-fit" }, &usage)).auto_fit);
    var known = false;
    for (cli.flags) |flag| known = known or (std.mem.eql(u8, flag.name, "--auto-fit") and flag.native and flag.kind == .store_true);
    try std.testing.expect(known);
}
