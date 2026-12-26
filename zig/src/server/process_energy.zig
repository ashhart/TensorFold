//! Darwin process energy and CPU-time counters from rusage_info_v6; null on other platforms or failed reads.
const std = @import("std");
const builtin = @import("builtin");

pub const Snapshot = struct {
    energy_nj: u64,
    user_time_ns: u64,
    system_time_ns: u64,
};

// Darwin's rusage_info_v6 ABI, including every trailing field the kernel writes but we never publish.
const RUsage = extern struct {
    uuid: [16]u8,
    user_time: u64,
    system_time: u64,
    pkg_idle_wkups: u64,
    interrupt_wkups: u64,
    pageins: u64,
    wired_size: u64,
    resident_size: u64,
    phys_footprint: u64,
    proc_start_abstime: u64,
    proc_exit_abstime: u64,
    child_user_time: u64,
    child_system_time: u64,
    child_pkg_idle_wkups: u64,
    child_interrupt_wkups: u64,
    child_pageins: u64,
    child_elapsed_abstime: u64,
    diskio_bytesread: u64,
    diskio_byteswritten: u64,
    cpu_time_qos_default: u64,
    cpu_time_qos_maintenance: u64,
    cpu_time_qos_background: u64,
    cpu_time_qos_utility: u64,
    cpu_time_qos_legacy: u64,
    cpu_time_qos_user_initiated: u64,
    cpu_time_qos_user_interactive: u64,
    billed_system_time: u64,
    serviced_system_time: u64,
    logical_writes: u64,
    lifetime_max_phys_footprint: u64,
    instructions: u64,
    cycles: u64,
    billed_energy: u64,
    serviced_energy: u64,
    interval_max_phys_footprint: u64,
    runnable_time: u64,
    flags: u64,
    user_ptime: u64,
    system_ptime: u64,
    pinstructions: u64,
    pcycles: u64,
    energy_nj: u64,
    penergy_nj: u64,
    secure_time_in_system: u64,
    secure_ptime_in_system: u64,
    neural_footprint: u64,
    lifetime_max_neural_footprint: u64,
    interval_max_neural_footprint: u64,
    conclave_footprint: u64,
    page_wait_time_mach: u64,
    page_cache_hits: u64,
    reserved: [6]u64,
};

extern "c" fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *anyopaque) c_int;
extern "c" fn getpid() c_int;

/// Converts Mach absolute ticks to nanoseconds with saturating u128 math; null on zero denominator.
pub fn ticksToNs(ticks: u64, numer: u32, denom: u32) ?u64 {
    if (denom == 0) return null;
    const scaled = (@as(u128, ticks) * @as(u128, numer)) / @as(u128, denom);
    return @intCast(@min(scaled, std.math.maxInt(u64)));
}

/// One kernel sample; energy is cumulative nanojoules and CPU times are Mach-timebase-scaled nanoseconds.
pub fn read() ?Snapshot {
    if (comptime builtin.os.tag != .macos) return null;
    var info: RUsage = undefined;
    if (proc_pid_rusage(getpid(), 6, &info) != 0) return null;
    var tb: std.c.mach_timebase_info_data = undefined;
    if (std.c.mach_timebase_info(&tb) != 0 or tb.numer == 0 or tb.denom == 0) return null;
    const user_ns = ticksToNs(info.user_time, tb.numer, tb.denom) orelse return null;
    const system_ns = ticksToNs(info.system_time, tb.numer, tb.denom) orelse return null;
    return .{
        .energy_nj = info.energy_nj,
        .user_time_ns = user_ns,
        .system_time_ns = system_ns,
    };
}

test "Darwin v6 energy fields use the documented ABI layout" {
    try std.testing.expectEqual(@as(usize, 464), @sizeOf(RUsage));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(RUsage, "user_time"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(RUsage, "system_time"));
    try std.testing.expectEqual(@as(usize, 336), @offsetOf(RUsage, "energy_nj"));
    try std.testing.expectEqual(@as(usize, 344), @offsetOf(RUsage, "penergy_nj"));
    try std.testing.expectEqual(@as(usize, 416), @offsetOf(RUsage, "reserved"));
}

test "Mach tick-to-nanosecond conversion scales 125/3, 1/1, rejects zero denom and saturates" {
    try std.testing.expectEqual(@as(?u64, 0), ticksToNs(0, 125, 3));
    try std.testing.expectEqual(@as(?u64, 100_889_083), ticksToNs(2_421_338, 125, 3));
    try std.testing.expectEqual(@as(?u64, 12_345), ticksToNs(12_345, 1, 1));
    try std.testing.expectEqual(@as(?u64, null), ticksToNs(1, 125, 0));
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), ticksToNs(std.math.maxInt(u64), 125, 3));
}

test "kernel energy counters read on macOS and are null elsewhere" {
    if (builtin.os.tag != .macos) {
        try std.testing.expect(read() == null);
        return;
    }
    const first = read() orelse return error.NoProcessEnergy;
    try std.testing.expect(first.user_time_ns > 0);
    try std.testing.expect(first.system_time_ns > 0);
    const second = read() orelse return error.NoProcessEnergy;
    try std.testing.expect(second.user_time_ns >= first.user_time_ns);
    try std.testing.expect(second.energy_nj >= first.energy_nj);
}
