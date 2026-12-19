const std = @import("std");
const pcie = @import("pcie_check.zig");
const testing = std.testing;

fn report(cmdline: []const u8) !pcie.Report {
    return pcie.evaluate(.{
        .cmdline = cmdline,
        .nvidia_params = "EnablePCIERelaxedOrderingMode: 1",
        .memlock_bytes = null,
        .nofile_soft = null,
        .tp_world_size = 2,
        .has_nvlink = false,
    }, .{});
}

test "comma domain options use the final setting" {
    const cases = [_]struct { []const u8, pcie.IommuMode, pcie.Severity }{
        .{ "intel_iommu=on iommu=pt,nopt", .translated, .critical },
        .{ "intel_iommu=on iommu=nopt,pt", .passthrough, .ok },
        .{ "intel_iommu=on iommu=pt,nopt,pt,nopt", .translated, .critical },
        .{ "intel_iommu=on iommu=nopt,pt,nopt,pt", .passthrough, .ok },
    };
    for (cases) |c| {
        errdefer std.debug.print("cmdline: {s}\n", .{c[0]});
        try testing.expectEqual(c[1], pcie.iommuMode(c[0]));
        try testing.expectEqual(c[2], (try report(c[0])).get(.iommu).severity);
    }
}

test "separate passthrough and domain parameters keep boot order" {
    const cases = [_]struct { []const u8, pcie.IommuMode }{
        .{ "intel_iommu=on iommu=pt iommu.passthrough=0", .translated },
        .{ "intel_iommu=on iommu.passthrough=0 iommu=pt", .passthrough },
        .{ "iommu=nopt iommu.passthrough=1", .passthrough },
        .{ "iommu.passthrough=1 iommu=nopt", .translated },
        .{ "iommu=pt iommu.passthrough=0 iommu=unrelated", .translated },
        .{ "iommu.passthrough=0 iommu=pt iommu.passthrough=invalid", .passthrough },
    };
    for (cases) |c| {
        errdefer std.debug.print("cmdline: {s}\n", .{c[0]});
        try testing.expectEqual(c[1], pcie.iommuMode(c[0]));
    }
}

test "unknown vendor disable cannot hide another vendor's translation" {
    const cases = [_][]const u8{
        "amd_iommu=off intel_iommu=on iommu=nopt",
        "intel_iommu=on iommu=nopt amd_iommu=off",
        "intel_iommu=off amd_iommu=on iommu=nopt",
        "amd_iommu=on iommu=nopt intel_iommu=off",
    };
    for (cases) |cmdline| {
        errdefer std.debug.print("cmdline: {s}\n", .{cmdline});
        try testing.expect(pcie.iommuMode(cmdline) != .off);
        const r = try report(cmdline);
        try testing.expect(r.get(.iommu).severity != .ok);
        try testing.expect(r.worst() != .ok);
        try testing.expect(r.get(.iommu).remediation.len != 0);
    }
}

test "quoted separator stops IOMMU domain parsing" {
    const cmdline = "intel_iommu=on iommu=nopt \"--\" iommu=pt";
    try testing.expectEqual(pcie.IommuMode.translated, pcie.iommuMode(cmdline));
    try testing.expectEqual(pcie.Severity.critical, (try report(cmdline)).get(.iommu).severity);
    var it: pcie.CmdlineIterator = .{ .text = "\"--\" iommu=pt" };
    try testing.expect(it.next() == null);
    try testing.expect(it.next() == null);
}

test "quoted separator stops relaxed ordering fallback" {
    const key = "nvidia.NVreg_EnablePCIERelaxedOrderingMode";
    const cmdline = key ++ "=0 \"--\" " ++ key ++ "=1";
    try testing.expectEqualStrings("0", pcie.relaxedOrderingValue(null, cmdline).?);
    try testing.expect(pcie.relaxedOrderingValue(null, "\"--\" " ++ key ++ "=1") == null);
    try testing.expectEqualStrings("1", pcie.relaxedOrderingValue("EnablePCIERelaxedOrderingMode: 1", cmdline).?);
    const r = try pcie.evaluate(.{
        .cmdline = "iommu=pt " ++ cmdline,
        .nvidia_params = null,
        .memlock_bytes = null,
        .nofile_soft = null,
        .tp_world_size = 2,
        .has_nvlink = false,
    }, .{});
    try testing.expectEqual(pcie.Severity.warn, r.get(.relaxed_ordering).severity);
    try testing.expectEqual(@as(?u64, 0), r.get(.relaxed_ordering).observed);
}

test "active Intel and AMD vendors scope disables and report uncertainty when unknown" {
    const Case = struct { []const u8, pcie.IommuMode, pcie.IommuMode, pcie.IommuMode };
    const cases = [_]Case{
        .{ "amd_iommu=off intel_iommu=on iommu=nopt", .translated, .off, .uncertain },
        .{ "intel_iommu=on iommu=nopt amd_iommu=off", .translated, .off, .uncertain },
        .{ "intel_iommu=off amd_iommu=on iommu=nopt", .off, .translated, .uncertain },
        .{ "amd_iommu=on iommu=nopt intel_iommu=off", .off, .translated, .uncertain },
        .{ "amd_iommu=off intel_iommu=on", .translated, .off, .uncertain },
        .{ "intel_iommu=off amd_iommu=on", .off, .translated, .uncertain },
        .{ "amd_iommu=off intel_iommu=on iommu=pt", .passthrough, .off, .uncertain },
        .{ "intel_iommu=off amd_iommu=on iommu=pt", .off, .passthrough, .uncertain },
        .{ "intel_iommu=off", .off, .unspecified, .uncertain },
        .{ "amd_iommu=off", .unspecified, .off, .uncertain },
        .{ "intel_iommu=off amd_iommu=off iommu=nopt", .off, .off, .off },
        .{ "intel_iommu=on amd_iommu=on iommu=nopt", .translated, .translated, .translated },
        .{ "intel_iommu=off iommu=nopt", .off, .translated, .uncertain },
        .{ "amd_iommu=off iommu=nopt", .translated, .off, .uncertain },
        .{ "intel_iommu=off,on iommu=nopt", .translated, .translated, .translated },
        .{ "intel_iommu=on,off iommu=nopt", .off, .translated, .uncertain },
        .{ "intel_iommu=off intel_iommu=on iommu=pt", .passthrough, .passthrough, .passthrough },
        .{ "intel_iommu=on intel_iommu=off iommu=pt", .off, .passthrough, .uncertain },
        .{ "amd_iommu=off,on iommu=nopt", .translated, .off, .uncertain },
        .{ "amd_iommu=off amd_iommu=on iommu=nopt", .translated, .off, .uncertain },
        .{ "amd_iommu=off,force_enable iommu=nopt", .translated, .off, .uncertain },
        .{ "amd_iommu=force_enable iommu=nopt", .translated, .translated, .translated },
        .{ "amd_iommu=force_isolation iommu=pt", .passthrough, .translated, .uncertain },
        .{ "amd_iommu=off,force_isolation iommu=pt", .passthrough, .off, .uncertain },
        .{ "iommu=off intel_iommu=on iommu=pt", .off, .off, .off },
        .{ "iommu=pt,off,nopt", .off, .off, .off },
        .{ "iommu=off,pt iommu.passthrough=1", .off, .off, .off },
        .{ "intel_iommu=on iommu=nopt \"--\" intel_iommu=off", .translated, .translated, .translated },
    };
    for (cases) |c| {
        for ([_]?pcie.IommuVendor{ .intel, .amd, null }, 1..) |vendor, index| {
            const expected = switch (index) {
                1 => c[1],
                2 => c[2],
                else => c[3],
            };
            errdefer std.debug.print("cmdline: {s}, vendor: {?}\n", .{ c[0], vendor });
            try testing.expectEqual(expected, pcie.iommuModeForVendor(c[0], vendor));
            const r = try pcie.evaluate(.{
                .cmdline = c[0],
                .nvidia_params = "EnablePCIERelaxedOrderingMode: 1",
                .memlock_bytes = null,
                .nofile_soft = null,
                .tp_world_size = 2,
                .has_nvlink = false,
                .active_iommu_vendor = vendor,
            }, .{});
            const severity: pcie.Severity = switch (expected) {
                .off, .passthrough => .ok,
                .translated => .critical,
                .unspecified, .uncertain => .warn,
            };
            try testing.expectEqual(severity, r.get(.iommu).severity);
            try testing.expectEqual(severity, r.worst());
            if (severity == .ok) {
                try testing.expectEqualStrings("", r.get(.iommu).remediation);
            } else {
                try testing.expectEqualStrings(pcie.remedy.iommu, r.get(.iommu).remediation);
            }
        }
    }
}

test "domain selection survives unrelated values and requires exact keys and list items" {
    const cases = [_]struct { []const u8, pcie.IommuMode }{
        .{ "iommu=pt,force,on", .passthrough },
        .{ "iommu=nopt,force,on", .translated },
        .{ "iommu=pt iommu=force intel_iommu=on", .passthrough },
        .{ "iommu=nopt iommu=unrelated iommu.passthrough=invalid", .translated },
        .{ "iommu=pt,noptx iommu.passthrough=00", .passthrough },
        .{ "iommu=nopt,ptx xiommu=pt iommux=pt", .translated },
        .{ "iommu=nopt iommu.passthroughx=1", .translated },
        .{ "iommu=pt intel-iommu=on iommu.passthrough=off", .translated },
        .{ "iommu.passthrough=n \"iommu=pt,nopt,pt\"", .passthrough },
        .{ "iommu.passthrough=y iommu=\"pt,nopt\"", .translated },
        .{ "iommu=pt \"--\" iommu.passthrough=0", .passthrough },
        .{ "\"--\"=value iommu=pt", .passthrough },
        .{ "\"--\" iommu=nopt", .unspecified },
    };
    for (cases) |c| {
        errdefer std.debug.print("cmdline: {s}\n", .{c[0]});
        try testing.expectEqual(c[1], pcie.iommuMode(c[0]));
    }
}
