const std = @import("std");
const pcie = @import("pcie_check.zig");
const vram = @import("vram_budget.zig");
const scratch = @import("scratch_arena.zig");

const testing = std.testing;
const gib: u64 = 1 << 30;
const mib: u64 = 1 << 20;

const healthy_params =
    \\ResmanDebugLevel: 4294967295
    \\EnableMSI: 1
    \\RegistryDwords: ""
    \\EnablePCIERelaxedOrderingModeExtra: 0
    \\EnablePCIERelaxedOrderingMode: 1
    \\TemporaryFilePath: "/var/tmp"
    \\
;

const healthy: pcie.Input = .{
    .cmdline = "BOOT_IMAGE=/vmlinuz root=UUID=1 ro quiet intel_iommu=on iommu=pt\n",
    .nvidia_params = healthy_params,
    .memlock_bytes = null,
    .nofile_soft = 1048576,
    .tp_world_size = 4,
    .has_nvlink = false,
    .active_iommu_vendor = .intel,
};

fn ro(value: []const u8) pcie.Input {
    return with("nvidia_params", @as(?[]const u8, value));
}

fn with(comptime field: []const u8, value: anytype) pcie.Input {
    var in = healthy;
    @field(in, field) = value;
    return in;
}

test "cmdline iterator strips quotes, keeps order and stops at --" {
    var it: pcie.CmdlineIterator = .{ .text = "  a=1 \"b=two words\" c=\"x y\" flag\td=  -- e=5" };
    const want = [_]struct { []const u8, ?[]const u8 }{
        .{ "a", "1" }, .{ "b", "two words" }, .{ "c", "x y" }, .{ "flag", null }, .{ "d", "" },
    };
    for (want) |w| {
        const p = it.next().?;
        try testing.expectEqualStrings(w[0], p.key);
        if (w[1]) |v| try testing.expectEqualStrings(v, p.value.?) else try testing.expect(p.value == null);
    }
    try testing.expect(it.next() == null);
    try testing.expect(it.next() == null);
    var empty: pcie.CmdlineIterator = .{ .text = " \n\t " };
    try testing.expect(empty.next() == null);
}

test "cmdline values: last wins, dash equals underscore, bare key reads empty, -- hides the rest" {
    try testing.expectEqualStrings("pt", pcie.cmdlineValue("iommu=off iommu=pt", "iommu").?);
    try testing.expectEqualStrings("on", pcie.cmdlineValue("intel-iommu=on", "intel_iommu").?);
    try testing.expectEqualStrings("", pcie.cmdlineValue("quiet iommu", "iommu").?);
    try testing.expect(pcie.cmdlineValue("quiet -- iommu=off", "iommu") == null);
    try testing.expect(pcie.cmdlineValue("xiommu=off iommux=off", "iommu") == null);
    try testing.expect(!pcie.keyEql("iommu", "iommu.passthrough"));
}

test "iommu mode table" {
    const Case = struct { []const u8, pcie.IommuMode };
    const cases = [_]Case{
        .{ "", .unspecified },
        .{ "root=/dev/sda1 quiet", .unspecified },
        .{ "iommu=on", .translated },
        .{ "intel_iommu=on", .translated },
        .{ "intel_iommu=on,sm_on", .translated },
        .{ "amd_iommu=on", .translated },
        .{ "amd_iommu=force_isolation", .translated },
        .{ "iommu=force", .translated },
        .{ "iommu=pt iommu=nopt", .translated },
        .{ "iommu.passthrough=0", .translated },
        .{ "intel_iommu=on iommu=pt", .passthrough },
        .{ "amd_iommu=on iommu.passthrough=1", .passthrough },
        .{ "iommu.passthrough=y", .passthrough },
        .{ "iommu=nopt iommu=pt", .passthrough },
        .{ "\"iommu=pt\"", .passthrough },
        .{ "intel_iommu=off", .uncertain },
        .{ "amd_iommu=off intel_iommu=on", .uncertain },
        .{ "iommu=pt intel_iommu=off", .uncertain },
        .{ "iommu=off", .off },
        .{ "intel_iommu=on -- iommu=pt", .translated },
        .{ "intel_iommu=sm_on", .unspecified },
    };
    for (cases) |c| {
        errdefer std.debug.print("cmdline: {s}\n", .{c[0]});
        try testing.expectEqual(c[1], pcie.iommuMode(c[0]));
    }
}

test "nvidia params lookup is exact on the key" {
    try testing.expectEqualStrings("1", pcie.paramValue(healthy_params, "EnablePCIERelaxedOrderingMode").?);
    try testing.expectEqualStrings("/var/tmp", pcie.paramValue(healthy_params, "TemporaryFilePath").?);
    try testing.expectEqualStrings("", pcie.paramValue(healthy_params, "RegistryDwords").?);
    try testing.expect(pcie.paramValue(healthy_params, "EnablePCIERelaxedOrdering") == null);
    try testing.expect(pcie.paramValue("EnableMSI 1\n", "EnableMSI") == null);
    try testing.expectEqualStrings("2", pcie.paramValue("  EnableMSI :\t2\r\n", "EnableMSI").?);
    const opt = "nvidia.NVreg_EnablePCIERelaxedOrderingMode=1";
    try testing.expectEqualStrings("0", pcie.relaxedOrderingValue("EnablePCIERelaxedOrderingMode: 0", opt).?);
    try testing.expectEqualStrings("1", pcie.relaxedOrderingValue(null, opt).?);
    try testing.expectEqualStrings("1", pcie.relaxedOrderingValue("EnableMSI: 1", opt).?);
    try testing.expect(pcie.relaxedOrderingValue(null, null) == null);
}

test "limits parser reads soft limits from /proc/self/limits" {
    const text =
        \\Limit                     Soft Limit           Hard Limit           Units
        \\Max cpu time              unlimited            unlimited            seconds
        \\Max open files            1024                 1048576              files
        \\Max locked memoryx        1                    1                    bytes
        \\Max locked memory         8388608              8388608              bytes
        \\
    ;
    const l = try pcie.parseLimits(text);
    try testing.expectEqual(@as(?u64, 8388608), l.memlock_bytes);
    try testing.expectEqual(@as(?u64, 1024), l.nofile_soft);
    const unl = try pcie.parseLimits("Max locked memory unlimited unlimited bytes\nMax open files unlimited x\n");
    try testing.expectEqual(@as(?u64, null), unl.memlock_bytes);
    try testing.expectEqual(@as(?u64, null), unl.nofile_soft);
    const bad = [_][]const u8{
        "Max open files 1024 1 files\n",
        "Max locked memory 8M 8M bytes\nMax open files 1024 1 files\n",
        "Max locked memory -1 1 bytes\nMax open files 1024 1 files\n",
        "Max locked memory +8 1 bytes\nMax open files 1024 1 files\n",
        "Max locked memory\nMax open files 1024 1 files\n",
        "Max locked memory 99999999999999999999 1\nMax open files 1 1\n",
    };
    for (bad) |b| try testing.expectError(error.BadLimits, pcie.parseLimits(b));
}

test "healthy PCIe tensor-parallel host passes every check" {
    const r = try pcie.evaluate(healthy, .{});
    try testing.expectEqual(pcie.Severity.ok, r.worst());
    for (r.findings) |f| {
        try testing.expect(!f.skipped);
        try testing.expectEqualStrings("", f.remediation);
    }
    try testing.expectEqualStrings("IOMMU is in passthrough mode", r.get(.iommu).message);
    try testing.expectEqual(@as(?u64, 1), r.get(.relaxed_ordering).observed);
    try testing.expectEqual(@as(?u64, 1048576), r.get(.nofile).observed);
}

test "each PCIe fault gives its severity and exact remediation" {
    const ro_off = try pcie.evaluate(ro("EnablePCIERelaxedOrderingMode: 0"), .{});
    try testing.expectEqual(pcie.Severity.warn, ro_off.worst());
    try testing.expectEqual(@as(?u64, 0), ro_off.get(.relaxed_ordering).observed);
    try testing.expectEqualStrings(
        "add `options nvidia NVreg_EnablePCIERelaxedOrderingMode=1` to /etc/modprobe.d/nvidia.conf, " ++
            "rebuild the initramfs and reboot",
        ro_off.get(.relaxed_ordering).remediation,
    );
    const ro_two = try pcie.evaluate(ro("EnablePCIERelaxedOrderingMode: 2"), .{});
    try testing.expectEqual(pcie.Severity.warn, ro_two.get(.relaxed_ordering).severity);
    const ro_text = try pcie.evaluate(ro("EnablePCIERelaxedOrderingMode: 1x"), .{});
    try testing.expectEqual(pcie.Severity.warn, ro_text.get(.relaxed_ordering).severity);
    try testing.expectEqual(@as(?u64, null), ro_text.get(.relaxed_ordering).observed);
    const ro_plus = try pcie.evaluate(ro("EnablePCIERelaxedOrderingMode: +1"), .{});
    try testing.expectEqual(pcie.Severity.warn, ro_plus.get(.relaxed_ordering).severity);
    var unknown = with("nvidia_params", @as(?[]const u8, null));
    unknown.cmdline = "iommu=pt";
    const ro_unknown = try pcie.evaluate(unknown, .{});
    try testing.expectEqual(pcie.Severity.warn, ro_unknown.get(.relaxed_ordering).severity);
    try testing.expect(std.mem.indexOf(u8, ro_unknown.get(.relaxed_ordering).message, "unknown") != null);

    const translated = try pcie.evaluate(with("cmdline", @as(?[]const u8, "ro iommu=on")), .{});
    try testing.expectEqual(pcie.Severity.critical, translated.worst());
    try testing.expectEqualStrings(
        "add `iommu=pt` to the kernel command line (or turn the IOMMU off in firmware) and reboot",
        translated.get(.iommu).remediation,
    );
    const unset = try pcie.evaluate(with("cmdline", @as(?[]const u8, "ro quiet")), .{});
    try testing.expectEqual(pcie.Severity.warn, unset.get(.iommu).severity);
    const unread = try pcie.evaluate(with("cmdline", @as(?[]const u8, null)), .{});
    try testing.expectEqual(pcie.Severity.warn, unread.get(.iommu).severity);
    try testing.expectEqual(pcie.Severity.ok, unread.get(.relaxed_ordering).severity);
    const off = try pcie.evaluate(with("cmdline", @as(?[]const u8, "intel_iommu=off")), .{});
    try testing.expectEqual(pcie.Severity.ok, off.worst());
}

test "rlimit thresholds are exact at their edges" {
    const memlock_remedy = "raise RLIMIT_MEMLOCK to unlimited: `ulimit -l unlimited`, systemd " ++
        "`LimitMEMLOCK=infinity`, or a container's `--ulimit memlock=-1:-1`";
    const nofile_remedy = "raise RLIMIT_NOFILE to at least 65536: `ulimit -n 65536`, " ++
        "systemd `LimitNOFILE=65536`, " ++
        "or a container's `--ulimit nofile=65536:65536`";
    const Case = struct { pcie.Check, ?u64, pcie.Severity };
    const cases = [_]Case{
        .{ .memlock, 0, .critical },
        .{ .memlock, 8 * mib, .critical },
        .{ .memlock, 64 * mib - 1, .critical },
        .{ .memlock, 64 * mib, .warn },
        .{ .memlock, std.math.maxInt(u64), .warn },
        .{ .memlock, null, .ok },
        .{ .nofile, 0, .critical },
        .{ .nofile, 1023, .critical },
        .{ .nofile, 1024, .warn },
        .{ .nofile, 65535, .warn },
        .{ .nofile, 65536, .ok },
        .{ .nofile, null, .ok },
    };
    for (cases) |c| {
        const in = if (c[0] == .memlock) with("memlock_bytes", c[1]) else with("nofile_soft", c[1]);
        const f = (try pcie.evaluate(in, .{})).get(c[0]);
        try testing.expectEqual(c[2], f.severity);
        try testing.expectEqual(c[1], f.observed);
        const want = if (c[2] == .ok) "" else if (c[0] == .memlock) memlock_remedy else nofile_remedy;
        try testing.expectEqualStrings(want, f.remediation);
    }
    const strict: pcie.Policy = .{ .memlock_critical_below = 1 << 40, .nofile_critical_below = (1 << 20) + 1 };
    const r = try pcie.evaluate(with("memlock_bytes", @as(?u64, gib)), strict);
    try testing.expectEqual(pcie.Severity.critical, r.get(.memlock).severity);
    try testing.expectEqual(pcie.Severity.critical, r.get(.nofile).severity);
}

test "one GPU or NVLink skips PCIe checks but still checks rlimits" {
    var bad = healthy;
    bad.cmdline = "iommu=on";
    bad.nvidia_params = "EnablePCIERelaxedOrderingMode: 0";
    bad.memlock_bytes = 4 * mib;
    for ([_]struct { u32, bool, []const u8 }{
        .{ 1, false, "skipped: one GPU, no PCIe peer traffic" },
        .{ 1, true, "skipped: one GPU, no PCIe peer traffic" },
        .{ 8, true, "skipped: GPUs talk over NVLink" },
    }) |c| {
        var in = bad;
        in.tp_world_size = c[0];
        in.has_nvlink = c[1];
        const r = try pcie.evaluate(in, .{});
        for ([_]pcie.Check{ .relaxed_ordering, .iommu }) |check| {
            const f = r.get(check);
            try testing.expect(f.skipped);
            try testing.expectEqual(pcie.Severity.ok, f.severity);
            try testing.expectEqualStrings(c[2], f.message);
            try testing.expectEqualStrings("", f.remediation);
        }
        try testing.expectEqual(pcie.Severity.critical, r.get(.memlock).severity);
    }
    bad.tp_world_size = 2;
    const r2 = try pcie.evaluate(bad, .{});
    try testing.expect(!r2.get(.iommu).skipped);
    try testing.expectEqual(pcie.Severity.critical, r2.get(.iommu).severity);
    try testing.expectError(error.BadWorldSize, pcie.evaluate(with("tp_world_size", @as(u32, 0)), .{}));
}

test "preflight sources do no I/O" {
    const sources = [_][]const u8{
        @embedFile("pcie_check.zig"), @embedFile("vram_budget.zig"), @embedFile("scratch_arena.zig"),
    };
    const io = [_][]const u8{ "std.fs", "std.Io", "std.posix", "std.os", "std.process", "std.c." };
    for (sources) |s| for (io) |w| {
        try testing.expect(std.mem.indexOf(u8, s, w) == null);
    };
}

test "size parser accepts binary units and refuses everything else" {
    const ok = [_]struct { []const u8, u64 }{
        .{ "82G", 82 * gib },
        .{ "82g", 82 * gib },
        .{ "4096M", 4 * gib },
        .{ "1T", 1 << 40 },
        .{ "512k", 512 << 10 },
        .{ "2K", 2 << 10 },
        .{ "3m", 3 << 20 },
        .{ "1t", 1 << 40 },
        .{ "123", 123 },
        .{ "0013G", 13 * gib },
        .{ "16777215T", 16777215 << 40 },
        .{ "18446744073709551615", std.math.maxInt(u64) },
    };
    for (ok) |c| try testing.expectEqual(c[1], try vram.parseSize(c[0]));
    const Bad = struct { []const u8, vram.ParseError };
    const bad = [_]Bad{
        .{ "", error.InvalidSize },                      .{ "G", error.InvalidSize },
        .{ "-", error.InvalidSize },                     .{ "1.5G", error.InvalidSize },
        .{ "82GB", error.InvalidSize },                  .{ "82GiB", error.InvalidSize },
        .{ " 82G", error.InvalidSize },                  .{ "82G ", error.InvalidSize },
        .{ "+82G", error.InvalidSize },                  .{ "8_2G", error.InvalidSize },
        .{ "82X", error.InvalidSize },                   .{ "0x10", error.InvalidSize },
        .{ "-13G", error.InvalidSize },                  .{ "0", error.ZeroSize },
        .{ "0G", error.ZeroSize },                       .{ "000M", error.ZeroSize },
        .{ "16777216T", error.Overflow },                .{ "18446744073709551616", error.Overflow },
        .{ "99999999999999999999999G", error.Overflow },
    };
    for (bad) |c| {
        errdefer std.debug.print("input: '{s}'\n", .{c[0]});
        try testing.expectError(c[1], vram.parseSize(c[0]));
    }
}

test "limit parser: plain size caps, leading minus reserves, cap parser refuses minus" {
    try testing.expectEqual(vram.MemoryLimitMode{ .occupied_cap = 82 * gib }, try vram.parseLimit("82G"));
    try testing.expectEqual(vram.MemoryLimitMode{ .free_reserve = 13 * gib }, try vram.parseLimit("-13G"));
    try testing.expectEqual(vram.MemoryLimitMode{ .occupied_cap = 4 * gib }, try vram.parseLimit("4096M"));
    try testing.expectEqual(@as(u64, 82 * gib), try vram.parseCap("82G"));
    try testing.expectError(error.NegativeCap, vram.parseCap("-13G"));
    try testing.expectError(error.NegativeCap, vram.parseCap("-0"));
    try testing.expectError(error.ZeroSize, vram.parseCap("0G"));
    try testing.expectError(error.ZeroSize, vram.parseLimit("-0G"));
    try testing.expectError(error.InvalidSize, vram.parseLimit("--13G"));
    try testing.expectError(error.InvalidSize, vram.parseLimit("-"));
    try testing.expectError(error.InvalidSize, vram.parseLimit(""));
}

const need70: vram.Need = .{
    .weights_bytes = 70 * gib,
    .scratch_bytes = 2 * gib,
    .kv_bytes_per_token = 160 * 1024,
    .kv_page_tokens = 256,
    .min_kv_tokens = 4096,
};

fn snapWith(co_resident: u64) vram.Snapshot {
    const free = 96 * gib - mib * 600 - co_resident;
    return .{ .total_bytes = 96 * gib, .free_bytes = free, .co_resident_bytes = co_resident };
}

test "occupied cap sizes KV the same whatever else holds VRAM" {
    const cap: vram.MemoryLimitMode = .{ .occupied_cap = 82 * gib };
    const first = try vram.plan(cap, snapWith(0), need70);
    try testing.expect(first.ok());
    const room = 10 * gib;
    const want = (room / need70.kv_bytes_per_token) / 256 * 256;
    try testing.expectEqual(want, first.kv_tokens);
    try testing.expectEqual(@as(u64, 65536), first.kv_tokens);
    try testing.expectEqual(first.kv_tokens * need70.kv_bytes_per_token, first.kv_bytes);
    try testing.expectEqual(72 * gib + first.kv_bytes, first.own_bytes);
    try testing.expect(first.own_bytes <= 82 * gib);
    try testing.expect(!first.co_resident_warning);
    var co: u64 = 0;
    while (co <= 13 * gib + 400 * mib) : (co += 137 * mib) {
        const p = try vram.plan(cap, snapWith(co), need70);
        try testing.expect(p.ok());
        try testing.expectEqual(first.kv_tokens, p.kv_tokens);
        try testing.expectEqual(first.own_bytes, p.own_bytes);
        try testing.expectEqual(snapWith(co).free_bytes - p.own_bytes, p.headroom_bytes);
        try testing.expect(!p.co_resident_warning);
    }
}

test "free reserve shifts with co-resident use and warns" {
    const reserve: vram.MemoryLimitMode = .{ .free_reserve = 13 * gib };
    const alone = try vram.plan(reserve, snapWith(0), need70);
    const shared = try vram.plan(reserve, snapWith(4 * gib), need70);
    try testing.expect(alone.ok() and shared.ok());
    try testing.expect(!alone.co_resident_warning);
    try testing.expect(shared.co_resident_warning);
    try testing.expect(shared.kv_tokens < alone.kv_tokens);
    try testing.expectEqual(snapWith(4 * gib).free_bytes - 13 * gib, shared.budget_bytes);
    var buf: [256]u8 = undefined;
    const text = try vram.describe(shared, snapWith(4 * gib), &buf);
    try testing.expect(std.mem.endsWith(u8, text, vram.co_resident_note));
    try testing.expectEqualStrings(
        "; other processes hold VRAM, so KV size depends on start order: use --vram-cap",
        vram.co_resident_note,
    );
}

test "refusals carry the exact shortfall and never overcommit" {
    var buf: [256]u8 = undefined;
    const snap = snapWith(8 * gib);
    const over = try vram.plan(.{ .occupied_cap = 90 * gib }, snap, need70);
    try testing.expectEqual(vram.Refusal.cap_exceeds_free, over.refusal);
    try testing.expectEqual(90 * gib - snap.free_bytes, over.shortfall_bytes);
    try testing.expectEqual(@as(u64, 0), over.own_bytes + over.kv_tokens);
    try testing.expectEqualStrings(
        "--vram-cap 96636764160 exceeds free VRAM 93860134912 by 2776629248 bytes",
        try vram.describe(over, snap, &buf),
    );
    const at_free = try vram.plan(.{ .occupied_cap = snap.free_bytes }, snap, need70);
    try testing.expect(at_free.ok());
    try testing.expect(at_free.own_bytes <= snap.free_bytes);
    const one_over = try vram.plan(.{ .occupied_cap = snap.free_bytes + 1 }, snap, need70);
    try testing.expectEqual(@as(u64, 1), one_over.shortfall_bytes);

    const small = try vram.plan(.{ .occupied_cap = 71 * gib }, snap, need70);
    try testing.expectEqual(vram.Refusal.fixed_exceeds_budget, small.refusal);
    try testing.expectEqual(gib, small.shortfall_bytes);
    try testing.expectEqualStrings(
        "--vram-cap 76235669504 leaves 76235669504 bytes, weights and scratch need 77309411328: " ++
            "short by 1073741824 bytes",
        try vram.describe(small, snap, &buf),
    );
    const min_bytes = 4096 * need70.kv_bytes_per_token;
    const edge = try vram.plan(.{ .occupied_cap = 72 * gib + min_bytes }, snap, need70);
    try testing.expect(edge.ok());
    try testing.expectEqual(@as(u64, 4096), edge.kv_tokens);
    try testing.expectEqual(@as(u64, 0), edge.own_bytes - (72 * gib + min_bytes));
    const short = try vram.plan(.{ .occupied_cap = 72 * gib + min_bytes - 1 }, snap, need70);
    try testing.expectEqual(vram.Refusal.kv_below_minimum, short.refusal);
    try testing.expectEqual(@as(u64, 1), short.shortfall_bytes);
    try testing.expectEqualStrings(
        "--vram-cap 77980499967 leaves no room for the minimum KV cache: short by 1 bytes",
        try vram.describe(short, snap, &buf),
    );

    const deep = try vram.plan(.{ .free_reserve = 100 * gib }, snap, need70);
    try testing.expectEqual(vram.Refusal.reserve_exceeds_free, deep.refusal);
    try testing.expectEqual(100 * gib - snap.free_bytes, deep.shortfall_bytes);
    try testing.expect(deep.co_resident_warning);
    try testing.expectEqualStrings(
        "reserve 107374182400 exceeds free VRAM 93860134912 by 13514047488 bytes" ++ vram.co_resident_note,
        try vram.describe(deep, snap, &buf),
    );
    const tight = try vram.plan(.{ .free_reserve = snap.free_bytes - 72 * gib }, snap, need70);
    try testing.expectEqual(vram.Refusal.kv_below_minimum, tight.refusal);
    try testing.expectEqual(min_bytes, tight.shortfall_bytes);
}

test "page rounding, min/max tokens and the minimum's own page rounding" {
    const snap: vram.Snapshot = .{ .total_bytes = gib, .free_bytes = gib, .co_resident_bytes = 0 };
    const base: vram.Need = .{
        .weights_bytes = 0,
        .scratch_bytes = 0,
        .kv_bytes_per_token = 1000,
        .kv_page_tokens = 16,
    };
    const p = try vram.plan(.{ .occupied_cap = 1000 * 47 + 999 }, snap, base);
    try testing.expectEqual(@as(u64, 32), p.kv_tokens);
    try testing.expectEqual(@as(u64, 32000), p.own_bytes);
    var capped = base;
    capped.max_kv_tokens = 40;
    const q = try vram.plan(.{ .occupied_cap = gib }, snap, capped);
    try testing.expectEqual(@as(u64, 32), q.kv_tokens);
    var min = base;
    min.min_kv_tokens = 17;
    const r = try vram.plan(.{ .occupied_cap = 1000 * 31 }, snap, min);
    try testing.expectEqual(vram.Refusal.kv_below_minimum, r.refusal);
    try testing.expectEqual(@as(u64, 1000 * 32 - 1000 * 31), r.shortfall_bytes);
    const s = try vram.plan(.{ .occupied_cap = 1000 * 32 }, snap, min);
    try testing.expectEqual(@as(u64, 32), s.kv_tokens);
}

test "invalid inputs and overflow are errors, not plans" {
    const snap: vram.Snapshot = .{ .total_bytes = 10 * gib, .free_bytes = 8 * gib, .co_resident_bytes = gib };
    const need: vram.Need = .{ .weights_bytes = gib, .scratch_bytes = 0, .kv_bytes_per_token = 1 };
    const cap: vram.MemoryLimitMode = .{ .occupied_cap = 4 * gib };
    try testing.expectError(error.InvalidLimit, vram.plan(.{ .occupied_cap = 0 }, snap, need));
    try testing.expectError(error.InvalidLimit, vram.plan(.{ .free_reserve = 0 }, snap, need));
    const bad_snaps = [_]vram.Snapshot{
        .{ .total_bytes = gib, .free_bytes = gib + 1, .co_resident_bytes = 0 },
        .{ .total_bytes = 10 * gib, .free_bytes = 8 * gib, .co_resident_bytes = 2 * gib + 1 },
    };
    for (bad_snaps) |b| try testing.expectError(error.InvalidSnapshot, vram.plan(cap, b, need));
    const edge: vram.Snapshot = .{ .total_bytes = 10 * gib, .free_bytes = 8 * gib, .co_resident_bytes = 2 * gib };
    try testing.expect((try vram.plan(cap, edge, need)).ok());
    var n = need;
    n.kv_bytes_per_token = 0;
    try testing.expectError(error.InvalidNeed, vram.plan(cap, snap, n));
    n = need;
    n.kv_page_tokens = 0;
    try testing.expectError(error.InvalidNeed, vram.plan(cap, snap, n));
    n = need;
    n.min_kv_tokens = 0;
    try testing.expectError(error.InvalidNeed, vram.plan(cap, snap, n));
    n = need;
    n.kv_page_tokens = 16;
    n.min_kv_tokens = 10;
    n.max_kv_tokens = 15;
    try testing.expectError(error.InvalidNeed, vram.plan(cap, snap, n));
    n.max_kv_tokens = 16;
    try testing.expect((try vram.plan(cap, snap, n)).ok());
    n = need;
    n.weights_bytes = std.math.maxInt(u64);
    n.scratch_bytes = 1;
    try testing.expectError(error.Overflow, vram.plan(cap, snap, n));
    n = need;
    n.weights_bytes = 4 * gib;
    n.kv_bytes_per_token = 1 << 40;
    n.min_kv_tokens = 1 << 30;
    try testing.expectError(error.Overflow, vram.plan(cap, snap, n));
}

test "randomized plans: within budget, maximal, and cap independent of co-resident use" {
    var prng = std.Random.DefaultPrng.init(0x5eed_3900);
    const rnd = prng.random();
    var refused: usize = 0;
    for (0..20000) |_| {
        const total = rnd.intRangeAtMost(u64, 1, 256 * gib);
        const free = rnd.intRangeAtMost(u64, 0, total);
        const co = rnd.intRangeAtMost(u64, 0, total - free);
        const snap: vram.Snapshot = .{ .total_bytes = total, .free_bytes = free, .co_resident_bytes = co };
        const page = rnd.intRangeAtMost(u64, 1, 512);
        const need: vram.Need = .{
            .weights_bytes = rnd.intRangeAtMost(u64, 0, total),
            .scratch_bytes = rnd.intRangeAtMost(u64, 0, 4 * gib),
            .kv_bytes_per_token = rnd.intRangeAtMost(u64, 1, 4 * mib),
            .kv_page_tokens = page,
            .min_kv_tokens = rnd.intRangeAtMost(u64, 1, 4 * page),
            .max_kv_tokens = rnd.intRangeAtMost(u64, 4 * page, 1 << 24),
        };
        const limit = rnd.intRangeAtMost(u64, 1, total + gib);
        const mode: vram.MemoryLimitMode = if (rnd.boolean())
            .{ .occupied_cap = limit }
        else
            .{ .free_reserve = limit };
        const p = try vram.plan(mode, snap, need);
        if (!p.ok()) {
            refused += 1;
            try testing.expect(p.shortfall_bytes > 0);
            try testing.expectEqual(@as(u64, 0), p.own_bytes);
            continue;
        }
        try testing.expect(p.own_bytes <= p.budget_bytes and p.own_bytes <= free);
        try testing.expectEqual(free - p.own_bytes, p.headroom_bytes);
        try testing.expectEqual(@as(u64, 0), p.kv_tokens % page);
        try testing.expect(p.kv_tokens >= need.min_kv_tokens and p.kv_tokens <= need.max_kv_tokens);
        const more = p.kv_tokens + page;
        const fits_more = more <= need.max_kv_tokens and
            p.fixed_bytes + more * need.kv_bytes_per_token <= p.budget_bytes;
        try testing.expect(!fits_more);
        if (mode == .occupied_cap) {
            const other: vram.Snapshot = .{
                .total_bytes = total + 64 * gib,
                .free_bytes = free + 64 * gib,
                .co_resident_bytes = co,
            };
            const again = try vram.plan(mode, other, need);
            try testing.expectEqual(p.kv_tokens, again.kv_tokens);
        } else try testing.expectEqual(co > 0, p.co_resident_warning);
    }
    try testing.expect(refused > 1000 and refused < 19000);
}

test "scratch arena: a 2,500-candidate sweep stays inside max_bytes" {
    const max: usize = 1 << 16;
    var host = try scratch.HostArena.init(testing.allocator, max);
    defer host.deinit(testing.allocator);
    const lo = @intFromPtr(host.bytes.ptr);
    var prng = std.Random.DefaultPrng.init(39);
    const rnd = prng.random();
    var rejected: u64 = 0;
    var peak: usize = 0;
    for (0..2500) |i| {
        const want = rnd.intRangeAtMost(usize, 0, max + max / 8);
        host.beginTrial(want) catch |e| {
            try testing.expectEqual(error.OversizeTrial, e);
            try testing.expect(want > max);
            rejected += 1;
            continue;
        };
        var used: usize = 0;
        while (true) {
            const len = rnd.intRangeAtMost(usize, 0, 4096);
            const al = @as(usize, 1) << rnd.intRangeAtMost(u6, 0, 8);
            const s = host.take(len, al) catch |e| {
                try testing.expectEqual(error.TrialOverrun, e);
                break;
            };
            const at = @intFromPtr(s.ptr);
            try testing.expect(at % al == 0 and at >= lo + used and at + len <= lo + want);
            @memset(s, @truncate(i));
            used = at + len - lo;
        }
        peak = @max(peak, used);
        try testing.expect(host.arena.peak_used_bytes <= max);
    }
    try testing.expectEqual(@as(u64, 2500), host.arena.trials_run + host.arena.rejected_oversize_trials);
    try testing.expectEqual(rejected, host.arena.rejected_oversize_trials);
    try testing.expect(rejected > 100);
    try testing.expectEqual(@as(u64, peak), host.arena.peak_used_bytes);
    try testing.expectEqual(max, host.bytes.len);
    try testing.expectEqual(lo, @intFromPtr(host.bytes.ptr));
}
