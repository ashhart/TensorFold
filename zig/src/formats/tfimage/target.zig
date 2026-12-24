//! Chip tags: the one GPU or CPU that a kernel, tuned schedule or golden suite in a model image belongs to.
const std = @import("std");

pub const Family = enum(u16) { any = 0, apple = 1, cuda = 2, cpu = 3 };

/// The variants of a cpu tag. For apple the variant is the M generation, for cuda it is 10 * major + minor.
pub const arm64: u16 = 1;
pub const x86_64: u16 = 2;

pub const ChipTarget = struct {
    family: Family,
    variant: u16,

    /// The tag of what every chip shares, which is the checkpoint, its config and its tokenizer.
    pub const any: ChipTarget = .{ .family = .any, .variant = 0 };
    pub const text_size = 16;

    /// The tag for the numbers a driver reports, as in `of(.cuda, 121)`.
    pub fn of(family: Family, variant: u32) error{UnknownTarget}!ChipTarget {
        const known = switch (family) {
            .any => variant == 0,
            .apple => variant >= 1 and variant <= 99,
            .cuda => variant >= 50 and variant <= 999,
            .cpu => variant == arm64 or variant == x86_64,
        };
        if (!known) return error.UnknownTarget;
        return .{ .family = family, .variant = @intCast(variant) };
    }

    /// The tag as text: `apple-m5`, `cuda-sm121`, `cpu-arm64`.
    pub fn text(t: ChipTarget, buf: *[text_size]u8) []const u8 {
        return switch (t.family) {
            .any => "any",
            .apple => std.fmt.bufPrint(buf, "apple-m{d}", .{t.variant}) catch unreachable,
            .cuda => std.fmt.bufPrint(buf, "cuda-sm{d}", .{t.variant}) catch unreachable,
            .cpu => if (t.variant == arm64) "cpu-arm64" else "cpu-x86_64",
        };
    }

    /// Reads a chip's tag, spelled exactly as `text` writes it.
    pub fn parse(name: []const u8) error{UnknownTarget}!ChipTarget {
        if (std.mem.eql(u8, name, "cpu-arm64")) return of(.cpu, arm64);
        if (std.mem.eql(u8, name, "cpu-x86_64")) return of(.cpu, x86_64);
        const prefixes = [_]struct { []const u8, Family }{ .{ "apple-m", .apple }, .{ "cuda-sm", .cuda } };
        for (prefixes) |p| {
            if (!std.mem.startsWith(u8, name, p[0])) continue;
            const number = std.fmt.parseInt(u32, name[p[0].len..], 10) catch break;
            const tag = try of(p[1], number);
            // parseInt also reads "05", "+5" and "1_21", so the text has to match as well
            var buf: [text_size]u8 = undefined;
            if (!std.mem.eql(u8, tag.text(&buf), name)) break;
            return tag;
        }
        return error.UnknownTarget;
    }

    /// The tag as the section table stores it.
    pub fn code(t: ChipTarget) u32 {
        return @as(u32, @backingInt(t.family)) << 16 | t.variant;
    }

    pub fn fromCode(raw: u32) error{UnknownTarget}!ChipTarget {
        const high: u16 = @intCast(raw >> 16);
        const family = std.enums.fromInt(Family, high) orelse return error.UnknownTarget;
        return of(family, raw & 0xffff);
    }

    pub fn eql(t: ChipTarget, other: ChipTarget) bool {
        return t.code() == other.code();
    }

    /// Whether kernels built for `t` run on `host`. Only CUDA 8.x runs another chip's, and only an older minor's.
    pub fn runsOn(t: ChipTarget, host: ChipTarget) bool {
        if (t.family == .any or t.family != host.family) return false;
        if (t.variant == host.variant) return true;
        return t.family == .cuda and t.variant / 10 == 8 and host.variant / 10 == 8 and t.variant < host.variant;
    }
};

test "tfimage target: a tag has one spelling and one code" {
    const tags = [_][]const u8{ "apple-m1", "apple-m5", "cuda-sm70", "cuda-sm120", "cuda-sm121", "cpu-arm64", "cpu-x86_64" };
    var buf: [ChipTarget.text_size]u8 = undefined;
    for (tags) |name| {
        const tag = try ChipTarget.parse(name);
        try std.testing.expectEqualStrings(name, tag.text(&buf));
        try std.testing.expectEqual(tag, try ChipTarget.fromCode(tag.code()));
    }
    const unknown = [_][]const u8{ "", "any", "m5", "cuda-121", "cpu-riscv64", "apple-m0", "apple-m100", "cuda-sm9", "cuda-sm1210" };
    const misspelled = [_][]const u8{ "apple-m", "apple-m05", "apple-m+5", "apple-m1_0", "apple-m5 ", "Apple-m5", "cuda-sm", "cpu-arm64 " };
    for (unknown ++ misspelled) |name| try std.testing.expectError(error.UnknownTarget, ChipTarget.parse(name));
    const codes = [_]u32{ 0x0000_0001, 0x0001_0000, 0x0001_0064, 0x0002_0009, 0x0003_0003, 0x0004_0001, 0xffff_ffff };
    for (codes) |raw| try std.testing.expectError(error.UnknownTarget, ChipTarget.fromCode(raw));
}

test "tfimage target: kernels run on their own chip, or on a newer minor of CUDA 8.x" {
    const cases = [_]struct { []const u8, []const u8, bool }{
        .{ "apple-m5", "apple-m5", true },
        .{ "apple-m4", "apple-m5", false },
        .{ "apple-m5", "apple-m4", false },
        .{ "cuda-sm80", "cuda-sm86", true },
        .{ "cuda-sm86", "cuda-sm89", true },
        .{ "cuda-sm89", "cuda-sm86", false },
        .{ "cuda-sm89", "cuda-sm90", false },
        .{ "cuda-sm120", "cuda-sm121", false },
        .{ "cuda-sm121", "cuda-sm120", false },
        .{ "cpu-arm64", "cpu-arm64", true },
        .{ "cpu-arm64", "cpu-x86_64", false },
        .{ "cpu-arm64", "apple-m5", false },
    };
    for (cases) |case| {
        const kernels = try ChipTarget.parse(case[0]);
        try std.testing.expectEqual(case[2], kernels.runsOn(try ChipTarget.parse(case[1])));
    }
    try std.testing.expect(!ChipTarget.any.runsOn(.any));
}
