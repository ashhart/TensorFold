//! Release payloads may not disclose the build root or absolute source/cache paths.
const std = @import("std");
const cubin = @import("contract").cubin;
const magic = "\x50\xed\x55\xba";

fn separator(c: u8) bool {
    return c == '/' or c == '\\';
}
fn boundary(c: u8) bool {
    return c <= ' ' or c == '"' or c == '\'' or c == '=' or c == '(' or c == '[';
}
fn equalPath(a: u8, b: u8) bool {
    return std.ascii.toLower(if (separator(a)) '/' else a) == std.ascii.toLower(b);
}
fn starts(path: []const u8, text: []const u8) bool {
    if (path.len < text.len) return false;
    for (path[0..text.len], text) |a, b| if (!equalPath(a, b)) return false;
    return true;
}
fn contains(path: []const u8, text: []const u8) bool {
    if (path.len < text.len) return false;
    for (0..path.len - text.len + 1) |i| if (starts(path[i..], text)) return true;
    return false;
}
fn absoluteAt(bytes: []const u8, i: usize) bool {
    if (i > 0 and !boundary(bytes[i - 1])) return false;
    if (separator(bytes[i])) return true;
    return i + 2 < bytes.len and std.ascii.isAlphabetic(bytes[i]) and bytes[i + 1] == ':' and separator(bytes[i + 2]);
}
// Isolated drive-like instruction bytes need two named components before they qualify as a text path.
fn driveTail(path: []const u8) bool {
    var named = false;
    var separated = false;
    for (path) |c| {
        if (c < ' ' or c == 127) break;
        if (separator(c)) {
            if (named) separated = true;
        } else if (c > ' ') {
            if (separated) return true;
            named = true;
        }
    }
    return false;
}
fn explicitPrivatePath(path: []const u8) bool {
    const named = if (path.len >= 3 and std.ascii.isAlphabetic(path[0]) and path[1] == ':' and separator(path[2])) path[2..] else path;
    for ([_][]const u8{ "/users/", "/home/", "/root/", "/build/", "/workspace/", "/workspaces/", "/__w/", "/agent/_work/" }) |prefix| {
        if (starts(named, prefix) and named.len > prefix.len and !boundary(named[prefix.len])) return true;
    }
    for ([_][]const u8{ "/zig/src/", "/zig/build/", "/zig/kernels/", "/zig-cache/", "/.zig-cache/" }) |part| {
        if (contains(path, part)) return true;
    }
    return false;
}
fn heuristicPrivatePath(path: []const u8) bool {
    if (path.len >= 3 and std.ascii.isAlphabetic(path[0]) and path[1] == ':' and separator(path[2]) and driveTail(path[3..]))
        return true;
    for ([_][]const u8{ ".zig", ".cu", ".cuh", ".c", ".cpp", ".h", ".hpp", ".metal", ".ptx", ".cubin", ".fatbin", ".o", ".obj" }) |ext| {
        if (path.len < ext.len) continue;
        for (0..path.len - ext.len + 1) |i| {
            if (i == 0 or separator(path[i - 1]) or !starts(path[i..], ext)) continue;
            const end = i + ext.len;
            if (end == path.len or boundary(path[end]) or path[end] == ':') return true;
        }
    }
    return false;
}
pub fn validRoot(root: []const u8) bool {
    if (root.len <= 1) return false;
    const drive = root.len >= 3 and std.ascii.isAlphabetic(root[0]) and root[1] == ':' and separator(root[2]);
    const unc = std.mem.startsWith(u8, root, "\\\\");
    if (!std.fs.path.isAbsolutePosix(root) and !drive and !unc) return false;
    var parts = std.mem.tokenizeAny(u8, if (drive) root[3..] else root, "/\\");
    var names: usize = 0;
    while (parts.next()) |part| {
        if (!std.mem.eql(u8, part, ".") and !std.mem.eql(u8, part, "..")) names += 1;
    }
    return names >= @as(usize, if (unc) 2 else 1);
}
fn rootLeak(a: std.mem.Allocator, bytes: []const u8, root: []const u8) !bool {
    if (!validRoot(root)) return false;
    if (std.mem.indexOf(u8, bytes, root) != null) return true;
    const wide = try std.unicode.utf8ToUtf16LeAlloc(a, root);
    defer a.free(wide);
    if (std.mem.indexOf(u8, bytes, std.mem.sliceAsBytes(wide)) != null) return true;
    for (wide) |*unit| unit.* = @byteSwap(unit.*);
    return std.mem.indexOf(u8, bytes, std.mem.sliceAsBytes(wide)) != null;
}
fn exemptSpan(ranges: []const [2]usize, start: usize, end: usize) bool {
    for (ranges) |r| {
        if (r[0] > start) return false;
        if (r[0] <= start and end <= r[1]) return true;
    }
    return false;
}
fn exemptRangeLessThan(_: void, lhs: [2]usize, rhs: [2]usize) bool {
    if (lhs[0] != rhs[0]) return lhs[0] < rhs[0];
    return lhs[1] < rhs[1];
}
fn sortExemptRanges(list: *std.ArrayList([2]usize)) void {
    if (list.items.len == 0) return;
    // Keep each exempt span distinct: merging adjacent ranges would let a candidate cross a section boundary.
    std.mem.sort([2]usize, list.items, {}, exemptRangeLessThan);
}
// Preserve whole-stream context; exempt a heuristic only when its entire raw byte span fits one range.
fn pathLeak(bytes: []const u8, ranges: []const [2]usize, offset: usize, stride: usize) bool {
    for (0..bytes.len) |i| {
        if (!absoluteAt(bytes, i)) continue;
        const quoted = i == 0 or bytes[i - 1] == 0 or bytes[i - 1] == '"' or bytes[i - 1] == '\'';
        var end = i;
        while (end < bytes.len and end - i < 32768 and bytes[end] >= ' ' and bytes[end] != 127 and bytes[end] != '"' and bytes[end] != '\'') : (end += 1) {
            if (!quoted and bytes[end] == ' ') break;
        }
        const path = bytes[i..end];
        if (explicitPrivatePath(path)) return true;
        if (std.unicode.utf8ValidateSlice(path) and heuristicPrivatePath(path) and
            !exemptSpan(ranges, offset + stride * i, offset + stride * end)) return true;
    }
    return false;
}
fn scanLeak(a: std.mem.Allocator, bytes: []const u8, ranges: []const [2]usize) !bool {
    if (pathLeak(bytes, ranges, 0, 1)) return true;
    for ([_]usize{ 0, 1 }) |offset| {
        for ([_]bool{ false, true }) |big| {
            var text: std.ArrayList(u8) = .empty;
            defer text.deinit(a);
            var i = offset;
            while (i + 1 < bytes.len) : (i += 2) {
                const low = bytes[i + @intFromBool(big)];
                const high = bytes[i + @intFromBool(!big)];
                try text.append(a, if (high == 0) low else '?');
            }
            if (pathLeak(text.items, ranges, offset, 2)) return true;
        }
    }
    return false;
}
fn rawLeak(a: std.mem.Allocator, bytes: []const u8, root: []const u8) !bool {
    if (try rootLeak(a, bytes, root)) return true;
    return scanLeak(a, bytes, &.{});
}
fn read(comptime T: type, bytes: []const u8, at: usize) T {
    return std.mem.readInt(T, bytes[at..][0..@sizeOf(T)], .little);
}
const em_cuda: u16 = 190;
const shf_merc: u64 = 0x1000_0000;
const SectionRange = struct { start: usize, end: usize, exempt: bool, merc_base: bool, merc_alias: bool };
fn rangeLessThan(_: void, lhs: SectionRange, rhs: SectionRange) bool {
    if (lhs.start != rhs.start) return lhs.start < rhs.start;
    if (lhs.end != rhs.end) return lhs.end < rhs.end;
    return @intFromBool(lhs.merc_alias) < @intFromBool(rhs.merc_alias);
}
fn inspectElf(a: std.mem.Allocator, bytes: []const u8, exec: ?*std.ArrayList([2]usize)) !void {
    if (!std.mem.startsWith(u8, bytes, "\x7fELF")) return;
    if (bytes.len < 64) return error.BadElf;
    if (bytes[4] != 2 or bytes[5] != 1) return error.UnsupportedElf;
    const allow_merc_alias = exec == null and read(u16, bytes, 18) == em_cuda;
    const at = std.math.cast(usize, read(u64, bytes, 40)) orelse return error.BadElf;
    const size: usize = read(u16, bytes, 58);
    const count: usize = read(u16, bytes, 60);
    if (count == 0) {
        if (read(u16, bytes, 62) != 0) return error.BadElf;
        if (at != 0) return error.UnsupportedExtendedElf;
        return;
    }
    const table_len = std.math.mul(usize, count, size) catch return error.BadElf;
    const end = std.math.add(usize, at, table_len) catch return error.BadElf;
    if (at < 64 or size < 64 or end > bytes.len) return error.BadElf;
    const strings: usize = read(u16, bytes, 62);
    if (strings >= count) return error.BadElf;
    // Every file-backed section must be valid and disjoint before any code bytes receive an exemption.
    var ranges: std.ArrayList(SectionRange) = .empty;
    defer ranges.deinit(a);
    for (0..count) |i| {
        const h = at + i * size;
        const kind = read(u32, bytes, h + 4);
        const flags = read(u64, bytes, h + 8);
        if (kind == 0 or kind == 8 or read(u64, bytes, h + 32) == 0) continue;
        const off = std.math.cast(usize, read(u64, bytes, h + 24)) orelse return error.BadElf;
        const len = std.math.cast(usize, read(u64, bytes, h + 32)) orelse return error.BadElf;
        const tail = std.math.add(usize, off, len) catch return error.BadElf;
        if (tail > bytes.len or off < 64 or (off < end and tail > at)) return error.BadElf;
        const non_exec = flags & 4 == 0;
        const merc_base = allow_merc_alias and non_exec and kind == 1 and flags & shf_merc == 0;
        const merc_alias = allow_merc_alias and non_exec and kind >= 0x7000_0000 and kind <= 0x7fff_ffff and flags & shf_merc != 0;
        try ranges.append(a, .{
            .start = off,
            .end = tail,
            .exempt = kind == 1 and flags & 4 != 0 and flags & 1 == 0,
            .merc_base = merc_base,
            .merc_alias = merc_alias,
        });
    }
    std.mem.sort(SectionRange, ranges.items, {}, rangeLessThan);
    var paired = false;
    for (ranges.items, 0..) |r, i| {
        if (i > 0 and ranges.items[i - 1].end > r.start) {
            const prev = ranges.items[i - 1];
            const exact_merc_pair = !paired and prev.merc_base and r.merc_alias and prev.start == r.start and prev.end == r.end;
            if (!exact_merc_pair) return error.BadElf;
            paired = true;
        } else {
            paired = false;
        }
        if (exec) |list| if (r.exempt) try list.append(a, .{ r.start, r.end });
    }
    var names: []const u8 = &.{};
    if (strings != 0) {
        const h = at + strings * size;
        if (read(u32, bytes, h + 4) != 3) return error.BadElf;
        const off = std.math.cast(usize, read(u64, bytes, h + 24)) orelse return error.BadElf;
        const len = std.math.cast(usize, read(u64, bytes, h + 32)) orelse return error.BadElf;
        if (len > 0) names = bytes[off..][0..len];
        if (names.len > 0 and (names[0] != 0 or names[names.len - 1] != 0)) return error.BadElf;
    }
    for (0..count) |i| {
        const h = at + i * size;
        if (read(u64, bytes, h + 8) & 0x800 != 0) return error.UnsupportedCompressedSection;
        if (read(u32, bytes, h + 4) == 0) continue;
        const n: usize = read(u32, bytes, h);
        if (strings == 0 or names.len == 0) {
            if (n != 0) return error.BadElf;
        } else {
            if (n >= names.len) return error.BadElf;
            if (std.mem.startsWith(u8, std.mem.sliceTo(names[n..], 0), ".zdebug_")) return error.UnsupportedCompressedSection;
        }
    }
}
// Exempts validated zstd cubin ciphertext at base only after every decoded image passes the leak checks.
fn inspectContainer(a: std.mem.Allocator, bytes: []const u8, root: []const u8, base: usize, exempt: *std.ArrayList([2]usize)) !void {
    var payloads: std.ArrayList([2]usize) = .empty;
    defer payloads.deinit(a);
    const head: usize = read(u16, bytes, 6);
    var at = head;
    while (at + 48 <= bytes.len) {
        const h: usize = read(u32, bytes, at + 4);
        const size = std.math.cast(usize, read(u64, bytes, at + 8)) orelse return error.BadFatbin;
        const start = std.math.add(usize, at, h) catch return error.BadFatbin;
        const end = std.math.add(usize, start, size) catch return error.BadFatbin;
        if (h < 48 or end > bytes.len) return error.BadFatbin;
        const payload = bytes[start..end];
        if (read(u16, bytes, at) != 2 and (read(u64, bytes, at + 40) & 0x2000 != 0 or std.mem.startsWith(u8, payload, "\x28\xb5\x2f\xfd"))) return error.UnsupportedImageEncoding;
        if (read(u16, bytes, at) == 2 and std.mem.startsWith(u8, payload, "\x28\xb5\x2f\xfd")) try payloads.append(a, .{ start, end });
        at = end;
    }
    if (bytes.len - at > 7 or !std.mem.allEqual(u8, bytes[at..], 0)) return error.BadFatbin;
    const images = try cubin.images(a, bytes);
    defer if (comptime @hasDecl(cubin, "freeImages")) cubin.freeImages(a, images) else a.free(images);
    for (images) |image| {
        if (!std.mem.startsWith(u8, image.elf, "\x7fELF")) return error.UnsupportedImageEncoding;
        try inspectElf(a, image.elf, null);
        if (try rawLeak(a, image.elf, root)) return error.PrivateBuildPath;
    }
    for (payloads.items) |span| try exempt.append(a, .{ base + span[0], base + span[1] });
}
const MachOSection = struct { start: usize, end: usize, exempt: bool };
const MachOSegment = struct { start: usize, end: usize };
fn machoSectionLessThan(_: void, lhs: MachOSection, rhs: MachOSection) bool {
    if (lhs.start != rhs.start) return lhs.start < rhs.start;
    return lhs.end < rhs.end;
}
fn machoSegmentLessThan(_: void, lhs: MachOSegment, rhs: MachOSegment) bool {
    if (lhs.start != rhs.start) return lhs.start < rhs.start;
    return lhs.end < rhs.end;
}
fn machoZerofill(flags: u32) bool {
    const kind = flags & 0xff;
    return kind == 0x1 or kind == 0xc or kind == 0x12;
}
/// Unknown protection bits, or an initial protection outside the maximum, make the whole image untrustworthy.
fn machoProtections(maxprot: u32, initprot: u32) bool {
    return maxprot <= 7 and initprot <= 7 and initprot & maxprot == initprot;
}
/// Only S_REGULAR sections with S_ATTR_PURE_INSTRUCTIONS in a non-writable executable segment are code.
fn machoCode(flags: u32, writable: bool, executable: bool) bool {
    return flags & 0xff == 0x0 and flags & 0x8000_0000 != 0 and !writable and executable;
}
/// Thin Mach-O signatures and pure-instruction sections can spell heuristic paths; malformed metadata never exempts.
fn inspectMachO(a: std.mem.Allocator, bytes: []const u8, exempt: *std.ArrayList([2]usize)) !void {
    if (bytes.len < 32 or read(u32, bytes, 0) != 0xfeedfacf) return;
    var sections: std.ArrayList(MachOSection) = .empty;
    defer sections.deinit(a);
    var segments: std.ArrayList(MachOSegment) = .empty;
    defer segments.deinit(a);
    var signature: ?[2]usize = null;
    const valid = blk: {
        if (read(u32, bytes, 4) == 0 or read(u32, bytes, 12) == 0) break :blk false;
        const ncmds: usize = read(u32, bytes, 16);
        const sizeofcmds: usize = read(u32, bytes, 20);
        const cmds_end = std.math.add(usize, 32, sizeofcmds) catch break :blk false;
        if (cmds_end > bytes.len) break :blk false;
        var at: usize = 32;
        for (0..ncmds) |_| {
            if (cmds_end - at < 8) break :blk false;
            const cmd = read(u32, bytes, at);
            const size: usize = read(u32, bytes, at + 4);
            // 64-bit load commands are eight-byte aligned, so unaligned sizes desynchronize the table.
            if (size < 8 or size % 8 != 0) break :blk false;
            const cmd_end = std.math.add(usize, at, size) catch break :blk false;
            if (cmd_end > cmds_end) break :blk false;
            switch (cmd) {
                0x19 => { // LC_SEGMENT_64
                    if (size < 72) break :blk false;
                    const nsects: usize = read(u32, bytes, at + 64);
                    const segments_len = std.math.add(usize, 72, std.math.mul(usize, nsects, 80) catch break :blk false) catch break :blk false;
                    if (segments_len != size) break :blk false;
                    const maxprot = read(u32, bytes, at + 56);
                    const initprot = read(u32, bytes, at + 60);
                    if (!machoProtections(maxprot, initprot)) break :blk false;
                    const seg_off = std.math.cast(usize, read(u64, bytes, at + 40)) orelse break :blk false;
                    const seg_len = std.math.cast(usize, read(u64, bytes, at + 48)) orelse break :blk false;
                    const seg_end = std.math.add(usize, seg_off, seg_len) catch break :blk false;
                    if (seg_end > bytes.len) break :blk false;
                    // File-backed segment ranges must stay disjoint, whatever their section count claims.
                    if (seg_len > 0) try segments.append(a, .{ .start = seg_off, .end = seg_end });
                    const writable = (initprot & 2) != 0 or (maxprot & 2) != 0;
                    const executable = (initprot & 4) != 0;
                    for (0..nsects) |section_i| {
                        const sh = at + 72 + section_i * 80;
                        const flags: u32 = read(u32, bytes, sh + 64);
                        if (machoZerofill(flags)) continue;
                        const section_len = std.math.cast(usize, read(u64, bytes, sh + 40)) orelse break :blk false;
                        if (section_len == 0) continue;
                        const section_off = std.math.cast(usize, read(u32, bytes, sh + 48)) orelse break :blk false;
                        const section_end = std.math.add(usize, section_off, section_len) catch break :blk false;
                        if (section_end > bytes.len or section_off < cmds_end or section_off < seg_off or section_end > seg_end) break :blk false;
                        try sections.append(a, .{
                            .start = section_off,
                            .end = section_end,
                            .exempt = machoCode(flags, writable, executable),
                        });
                    }
                },
                0x1d => { // LC_CODE_SIGNATURE
                    if (size != 16 or signature != null) break :blk false;
                    const dataoff = std.math.cast(usize, read(u32, bytes, at + 8)) orelse break :blk false;
                    const datasize = std.math.cast(usize, read(u32, bytes, at + 12)) orelse break :blk false;
                    const sig_end = std.math.add(usize, dataoff, datasize) catch break :blk false;
                    if (sig_end > bytes.len) break :blk false;
                    signature = .{ dataoff, sig_end };
                },
                else => {},
            }
            at = cmd_end;
        }
        if (at != cmds_end) break :blk false;
        std.mem.sort(MachOSegment, segments.items, {}, machoSegmentLessThan);
        for (segments.items, 0..) |segment, i| {
            if (i > 0 and segments.items[i - 1].end > segment.start) break :blk false;
        }
        std.mem.sort(MachOSection, sections.items, {}, machoSectionLessThan);
        for (sections.items, 0..) |section, i| {
            if (i > 0 and sections.items[i - 1].end > section.start) break :blk false;
        }
        if (signature) |sig| {
            if (sig[1] > sig[0]) {
                if (sig[0] < cmds_end) break :blk false;
                for (sections.items) |section| {
                    if (sig[0] < section.end and section.start < sig[1]) break :blk false;
                }
            }
        }
        break :blk true;
    };
    if (!valid) return;
    for (sections.items) |section| {
        if (section.exempt) try exempt.append(a, .{ section.start, section.end });
    }
    if (signature) |sig| {
        if (sig[1] > sig[0]) try exempt.append(a, sig);
    }
}
pub fn check(a: std.mem.Allocator, bytes: []const u8, root: []const u8) !void {
    if (try rootLeak(a, bytes, root)) return error.PrivateBuildPath;
    var exempt_ranges: std.ArrayList([2]usize) = .empty;
    defer exempt_ranges.deinit(a);
    try inspectElf(a, bytes, &exempt_ranges);
    try inspectMachO(a, bytes, &exempt_ranges);
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, bytes, at, magic)) |start| {
        at = start + 4;
        if (bytes.len - start < 16) {
            if (start == 0) return error.BadFatbin;
            continue;
        }
        const h: usize = read(u16, bytes, start + 6);
        const size = std.math.cast(usize, read(u64, bytes, start + 8)) orelse return error.BadFatbin;
        const body = std.math.add(usize, start, h) catch return error.BadFatbin;
        const end = std.math.add(usize, body, size) catch return error.BadFatbin;
        if (h < 16 or end > bytes.len) {
            if (start == 0) return error.BadFatbin;
            continue;
        }
        try inspectContainer(a, bytes[start..end], root, start, &exempt_ranges);
        at = end;
    }
    sortExemptRanges(&exempt_ranges);
    if (try scanLeak(a, bytes, exempt_ranges.items)) return error.PrivateBuildPath;
}
