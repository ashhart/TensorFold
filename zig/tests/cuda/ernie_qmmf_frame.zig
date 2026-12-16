//! Per-thread frame size from a kernel's ELF64 .nv.info record, independent of the driver's local memory count.
const std = @import("std");

fn word(s: []const u8, at: usize) u32 {
    return std.mem.readInt(u32, s[at..][0..4], .little);
}

fn section(elf: []const u8, sh: []const u8) ![]const u8 {
    const off = std.mem.readInt(u64, sh[24..32], .little);
    const len = std.mem.readInt(u64, sh[32..40], .little);
    if (off > elf.len or len > elf.len - off) return error.BadElf;
    return elf[@intCast(off)..][0..@intCast(len)];
}

/// The symbol index is in the low 24 bits of .text.<kernel>'s sh_info, as in core.contract.cubin.
pub fn bytes(elf: []const u8, symbol: []const u8) !?u32 {
    if (elf.len < 64 or !std.mem.startsWith(u8, elf, "\x7fELF\x02\x01")) return error.BadElf;
    const off = std.mem.readInt(u64, elf[40..48], .little);
    const stride: usize = std.mem.readInt(u16, elf[58..60], .little);
    const n: usize = std.mem.readInt(u16, elf[60..62], .little);
    const names: usize = std.mem.readInt(u16, elf[62..64], .little);
    if (stride < 64 or off > elf.len or n > (elf.len - off) / stride or names >= n) return error.BadElf;
    const table = elf[@intCast(off)..];
    const strings = try section(elf, table[names * stride ..]);
    var info: []const u8 = &.{};
    var index: ?u32 = null;
    for (0..n) |i| {
        const sh = table[i * stride ..];
        const at = word(sh, 0);
        if (at >= strings.len) return error.BadElf;
        const name = std.mem.sliceTo(strings[at..], 0);
        if (std.mem.eql(u8, name, ".nv.info")) info = try section(elf, sh);
        if (std.mem.startsWith(u8, name, ".text.") and std.mem.eql(u8, name[6..], symbol)) index = word(sh, 44) & 0xffffff;
    }
    const sym = index orelse return null;
    var p: usize = 0;
    while (info.len - p >= 4) {
        const size: usize = if (info[p] == 4) std.mem.readInt(u16, info[p + 2 ..][0..2], .little) else 0;
        if (size > info.len - p - 4) return error.BadNvInfo;
        if (info[p + 1] == 0x11 and size == 8 and word(info, p + 4) == sym) return word(info, p + 8);
        p += 4 + size;
    }
    return null;
}

test "select the frame by kernel, distinguish zero from missing and refuse a truncated record" {
    const t = std.testing;
    var elf: [384]u8 = @splat(0);
    @memcpy(elf[0..6], "\x7fELF\x02\x01");
    elf[40] = 64;
    elf[58] = 64;
    elf[60] = 4;
    elf[62] = 1;
    const names = "\x00.text.up\x00.nv.info\x00";
    @memcpy(elf[320..][0..names.len], names);
    std.mem.writeInt(u64, elf[152..160], 320, .little);
    elf[160] = names.len;
    elf[192] = 1;
    elf[236] = 7;
    elf[239] = 254;
    elf[256] = 10;
    std.mem.writeInt(u64, elf[280..288], 352, .little);
    elf[288] = 24;
    @memcpy(elf[352..376], &[_]u8{ 4, 17, 8, 0, 6, 0, 0, 0, 8, 0, 0, 0, 4, 17, 8, 0, 7, 0, 0, 0, 40, 0, 0, 0 });
    try t.expectEqual(@as(?u32, 40), try bytes(&elf, "up"));
    elf[372] = 0;
    try t.expectEqual(@as(?u32, 0), try bytes(&elf, "up"));
    try t.expectEqual(@as(?u32, null), try bytes(&elf, "other"));
    elf[365] = 47;
    try t.expectEqual(@as(?u32, null), try bytes(&elf, "up"));
    elf[288] = 23;
    try t.expectError(error.BadNvInfo, bytes(&elf, "up"));
}
