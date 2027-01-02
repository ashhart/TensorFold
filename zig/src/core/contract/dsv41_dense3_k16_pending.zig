//! dense3 K2=16 (#6994): launch geometry as resolved; compiled usage is unmeasured, so these records stay pending.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const R = registry.CudaRecord;

fn lanes(comptime wk: u32, comptime minb: u32) R {
    const sym = std.fmt.comptimePrint("_ZN12dsv41_dense319lanes_linear_kernelILi16ELi2ELi{d}ELi{d}EEEvN11dsv41_x3seg8LinTableEii", .{ wk, minb });
    return .{ .launch = .{ .name = "dsv41_dense3 " ++ sym, .image = "dsv41_dense3", .symbol = sym, .threads = wk * 32, .dynamic = wk * 8 * 128 * 4, .min_sm = 121 }, .usage = registry.none };
}

const unpack_sym = "_ZN12dsv41_dense319lanes_unpack_kernelILi16ELi2EEEvPKjP6__halfill";
pub const records = [_]R{
    lanes(4, 3),
    lanes(4, 4),
    lanes(8, 1),
    lanes(8, 2),
    .{ .launch = .{ .name = "dsv41_dense3 " ++ unpack_sym, .image = "dsv41_dense3", .symbol = unpack_sym, .threads = 32, .min_sm = 121 }, .usage = registry.none },
};

test "dense3 K2=16: no compiled usage is claimed for any compiler, so every applicable target stays pending" {
    for (records) |r| for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 } }) |v| {
        try std.testing.expectEqualDeep(registry.none, registry.usageFor(r, v));
    };
    try std.testing.expectEqual(@as(usize, records.len), try registry.checkCuda(std.testing.allocator, &records, true));
}

test "dense3 K2=16: geometry equals the K2=12 sibling declared for the same WK and MINB" {
    const all = @import("registry_joins.zig").all_cuda;
    for (records) |r| {
        var buf: [160]u8 = undefined;
        const at = std.mem.indexOf(u8, r.launch.symbol, "ILi16E").?;
        const sib = try std.fmt.bufPrint(&buf, "{s}ILi12E{s}", .{ r.launch.symbol[0..at], r.launch.symbol[at + 6 ..] });
        var found: usize = 0;
        for (all) |o| if (std.mem.eql(u8, o.launch.symbol, sib)) {
            found += 1;
            try std.testing.expectEqual(o.launch.threads, r.launch.threads);
            try std.testing.expectEqual(o.launch.dynamic, r.launch.dynamic);
            try std.testing.expectEqual(o.launch.min_sm, r.launch.min_sm);
        };
        try std.testing.expectEqual(@as(usize, 1), found);
    }
}

test "dense3 K2=16: the current registry retains both sides of the pending-record carry" {
    const all = @import("registry_joins.zig").all_cuda;
    const current = @import("gdn_vsplit_records.zig").records;
    for (records ++ current) |wanted| {
        var found: usize = 0;
        for (all) |entry| {
            if (!std.mem.eql(u8, entry.launch.image, wanted.launch.image) or !std.mem.eql(u8, entry.launch.symbol, wanted.launch.symbol)) continue;
            found += 1;
            try std.testing.expectEqualDeep(wanted.launch, entry.launch);
        }
        try std.testing.expectEqual(@as(usize, 1), found);
    }
    for (records) |entry| inline for (.{ limits.Nvcc{ .major = 13, .minor = 4 }, limits.Nvcc{ .major = 13, .minor = 5 } }) |compiler| {
        try std.testing.expectEqualDeep(registry.none, registry.usageFor(entry, compiler));
    };
}
