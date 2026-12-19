//! Embedded EM_CUDA cubin Mercury alias section tests for release_paths.
const std = @import("std");
const paths = @import("release_paths.zig");
const base_test = @import("release_paths_test.zig");
const a = std.testing.allocator;
const root = "/opt/private-build-root";

fn setMachine(bytes: []u8, machine: u16) void {
    std.mem.writeInt(u16, bytes[18..20], machine, .little);
}

fn copyExtent(bytes: []u8, src_idx: usize, dst_idx: usize) void {
    const src = base_test.sectionHeader(bytes, src_idx);
    const dst = base_test.sectionHeader(bytes, dst_idx);
    const off = std.mem.readInt(u64, bytes[src + 24 ..][0..8], .little);
    const len = std.mem.readInt(u64, bytes[src + 32 ..][0..8], .little);
    base_test.sectionExtent(bytes, dst, off, len);
}

test "release paths: embedded EM_CUDA Mercury exact non-exec alias passes and still catches leaks" {
    const base_data = "clean-constant-payload-0123456789";
    for ([_]bool{ false, true }) |merc_first| {
        const specs: [2]base_test.SectionSpec = if (merc_first)
            .{ .{ .kind = 0x7000_007d, .flags = 0x1000_0002, .data = "pad" }, .{ .kind = 1, .flags = 2, .data = base_data } }
        else
            .{ .{ .kind = 1, .flags = 2, .data = base_data }, .{ .kind = 0x7000_007d, .flags = 0x1000_0002, .data = "pad" } };
        const obj = try base_test.elfWithSections(&specs);
        defer a.free(obj);
        setMachine(obj, 190);
        if (merc_first) copyExtent(obj, 3, 2) else copyExtent(obj, 2, 3);
        const embedded = try base_test.compressedElfFatbin(obj);
        defer a.free(embedded);
        try paths.check(a, embedded, root);
        // Top-level ELF with identical Mercury alias must still fail closed.
        try std.testing.expectError(error.BadElf, paths.check(a, obj, root));
    }

    const leaky = try base_test.elfWithSections(&.{
        .{ .kind = 1, .flags = 3, .data = "/opt/private-build-root/kernels/a.cu" },
        .{ .kind = 0x7000_0008, .flags = 0x1000_0003, .data = "pad" },
    });
    defer a.free(leaky);
    setMachine(leaky, 190);
    copyExtent(leaky, 2, 3);
    const leaky_fatbin = try base_test.compressedElfFatbin(leaky);
    defer a.free(leaky_fatbin);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, leaky_fatbin, root));
}

test "release paths: embedded EM_CUDA Mercury alias rejects partial, exec, non-CUDA, and triple overlaps" {
    const obj = try base_test.elfWithSections(&.{
        .{ .kind = 1, .flags = 2, .data = "0123456789abcdef" },
        .{ .kind = 0x7000_007c, .flags = 0x1000_0002, .data = "pad" },
    });
    defer a.free(obj);
    setMachine(obj, 190);
    const h_base = base_test.sectionHeader(obj, 2);
    const h_merc = base_test.sectionHeader(obj, 3);
    const base_off = std.mem.readInt(u64, obj[h_base + 24 ..][0..8], .little);
    const base_len = std.mem.readInt(u64, obj[h_base + 32 ..][0..8], .little);

    // Partial overlap fails closed.
    base_test.sectionExtent(obj, h_merc, base_off + 1, base_len - 1);
    const partial = try base_test.compressedElfFatbin(obj);
    defer a.free(partial);
    try std.testing.expectError(error.BadElf, paths.check(a, partial, root));

    // Exact span but non-EM_CUDA fails closed.
    base_test.sectionExtent(obj, h_merc, base_off, base_len);
    setMachine(obj, 183);
    const non_cuda = try base_test.compressedElfFatbin(obj);
    defer a.free(non_cuda);
    try std.testing.expectError(error.BadElf, paths.check(a, non_cuda, root));

    // Executable base or executable Mercury alias fails closed.
    setMachine(obj, 190);
    std.mem.writeInt(u64, obj[h_base + 8 ..][0..8], 6, .little);
    const exec_base = try base_test.compressedElfFatbin(obj);
    defer a.free(exec_base);
    try std.testing.expectError(error.BadElf, paths.check(a, exec_base, root));

    std.mem.writeInt(u64, obj[h_base + 8 ..][0..8], 2, .little);
    std.mem.writeInt(u64, obj[h_merc + 8 ..][0..8], 0x1000_0006, .little);
    const exec_merc = try base_test.compressedElfFatbin(obj);
    defer a.free(exec_merc);
    try std.testing.expectError(error.BadElf, paths.check(a, exec_merc, root));

    // Triple overlap (base + two Mercury aliases on the same span) fails closed.
    const triple = try base_test.elfWithSections(&.{
        .{ .kind = 1, .flags = 2, .data = "0123456789abcdef" },
        .{ .kind = 0x7000_007c, .flags = 0x1000_0002, .data = "p1" },
        .{ .kind = 0x7000_007d, .flags = 0x1000_0002, .data = "p2" },
    });
    defer a.free(triple);
    setMachine(triple, 190);
    copyExtent(triple, 2, 3);
    copyExtent(triple, 2, 4);
    const triple_fatbin = try base_test.compressedElfFatbin(triple);
    defer a.free(triple_fatbin);
    try std.testing.expectError(error.BadElf, paths.check(a, triple_fatbin, root));
}
