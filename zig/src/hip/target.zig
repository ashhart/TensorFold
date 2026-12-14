//! Exact base architecture and explicit code-object feature requirements.
const std = @import("std");

pub const Target = struct {
    base: []const u8,
    xnack: ?bool = null,
    sramecc: ?bool = null,

    pub fn parse(text: []const u8) ?Target {
        var parts = std.mem.splitScalar(u8, text, ':');
        const base = parts.next() orelse return null;
        if (base.len < 6 or base.len > 7 or !std.mem.startsWith(u8, base, "gfx")) return null;
        for (base[3..]) |c| if (!std.ascii.isDigit(c) and !(c >= 'a' and c <= 'f')) return null;
        var out: Target = .{ .base = base };
        while (parts.next()) |part| {
            if (part.len < 2) return null;
            const enabled = switch (part[part.len - 1]) {
                '+' => true,
                '-' => false,
                else => return null,
            };
            const name = part[0 .. part.len - 1];
            const field = if (std.mem.eql(u8, name, "xnack")) &out.xnack else if (std.mem.eql(u8, name, "sramecc")) &out.sramecc else return null;
            if (field.* != null) return null;
            field.* = enabled;
        }
        return out;
    }

    pub fn accepts(image: Target, device: Target) bool {
        if (!std.mem.eql(u8, image.base, device.base)) return false;
        if (image.xnack) |v| if (device.xnack == null or device.xnack.? != v) return false;
        if (image.sramecc) |v| if (device.sramecc == null or device.sramecc.? != v) return false;
        return true;
    }
};

test "target requirements accept generic images and refuse incompatible or unknown features" {
    const device = Target.parse("gfx942:sramecc+:xnack-").?;
    try std.testing.expect(Target.parse("gfx942").?.accepts(device));
    try std.testing.expect(Target.parse("gfx942:xnack-:sramecc+").?.accepts(device));
    for ([_][]const u8{ "gfx942:xnack+", "gfx942:sramecc-", "gfx943" }) |name|
        try std.testing.expect(!Target.parse(name).?.accepts(device));
    try std.testing.expect(!Target.parse("gfx942:xnack-").?.accepts(Target.parse("gfx942").?));
    for ([_][]const u8{ "", "gfx", "gfx942:", "gfx942:xnack", "gfx942:xnack-:xnack-", "gfx942:sramecc+:sramecc-", "gfx942:bad+", "gfx942:xnack-:" }) |name|
        try std.testing.expect(Target.parse(name) == null);
}
