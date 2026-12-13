//! `serve --no-recipe`: serve the stock defaults even where a verified `tensorfold tune` recipe matches this device.
const std = @import("std");
const cli = @import("cli.zig");

pub const flags = [_]cli.Flag{.{ .name = "--no-recipe", .kind = .store_true, .native = true }};

/// True when `name` is `--no-recipe`.
pub fn apply(out: *cli.Args, name: []const u8) bool {
    if (!std.mem.eql(u8, name, "--no-recipe")) return false;
    out.no_recipe = true;
    return true;
}
