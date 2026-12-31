const std = @import("std");
const builtin = @import("builtin");

pub const max_top_k = 64;
pub const Residency = enum { gpu_resident, cpu_l3_warm, host_ram, nvme_cold };
pub const Dispatch = enum { gpu_only, gpu_resident, gpu_streamed_h2d, cpu_coexec };

pub const Slot = struct {
    expert_id: u32,
    weight: f32,
    residency: Residency,
    expert_bytes: u64,
};

pub const Config = struct {
    enabled: bool = false,
    pcie_bytes_per_second: f64,
    gpu_bytes_per_second: f64,
    cpu_bytes_per_second: f64,
    cpu_l3_bytes_per_second: f64 = 0,
    cpu_setup_ns: u64 = 0,
    gpu_tail_ns: u64 = 0,
    max_cpu_experts_per_step: usize = 0,
    cpu_budget_ns: u64 = 0,
};

pub const Error = error{
    EmptyRouting,
    TooManySlots,
    InvalidWeight,
    InvalidBandwidth,
    InvalidExpertSize,
    InvalidCpuLimit,
    Overflow,
};

pub const Plan = struct {
    top_k: usize,
    dispatch: [max_top_k]Dispatch = @splat(.gpu_only),
    cpu_experts: usize = 0,
    cpu_completion_ns: u64 = 0,
    gpu_completion_ns: u64 = 0,
    gpu_only_completion_ns: u64 = 0,
};

fn validRate(rate: f64) bool {
    return std.math.isFinite(rate) and rate > 0;
}

fn validOptionalRate(rate: f64) bool {
    return std.math.isFinite(rate) and rate >= 0 and !std.math.signbit(rate);
}

/// Whole CPU-offloaded experts that fit in `fill_percent` (clamped to <= 95%) of an L3 cache slice.
pub fn warmL3Slots(l3_bytes: u64, expert_bytes: u64, fill_percent: u8) u64 {
    if (l3_bytes == 0 or expert_bytes == 0) return 0;
    const pct: u128 = @min(fill_percent, 95);
    const usable: u128 = (@as(u128, l3_bytes) * pct) / 100;
    return @intCast(usable / @as(u128, expert_bytes));
}

/// Parses Linux sysfs `<digits>[K|M|G]` (optional trailing space); malformed returns 0, overflow saturates.
pub fn parseSysfsSize(buf: []const u8) u64 {
    var val: u64 = 0;
    var i: usize = 0;
    while (i < buf.len and buf[i] >= '0' and buf[i] <= '9') : (i += 1) {
        val = val *| 10 +| (buf[i] - '0');
    }
    if (i == 0 or val == 0) return 0;
    var scale: u64 = 1;
    if (i < buf.len) {
        switch (buf[i]) {
            'K', 'k' => {
                scale = 1024;
                i += 1;
            },
            'M', 'm' => {
                scale = 1024 * 1024;
                i += 1;
            },
            'G', 'g' => {
                scale = 1024 * 1024 * 1024;
                i += 1;
            },
            else => {},
        }
    }
    while (i < buf.len) : (i += 1) {
        if (buf[i] != '\n' and buf[i] != '\r' and buf[i] != ' ' and buf[i] != '\t') return 0;
    }
    return val *| scale;
}

fn readLinuxSysfs(path: [*:0]const u8, out: []u8) ?[]const u8 {
    if (builtin.os.tag != .linux) return null;
    const fd_rc = std.os.linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (std.os.linux.errno(fd_rc) != .SUCCESS) return null;
    const fd: std.os.linux.fd_t = @intCast(fd_rc);
    defer _ = std.os.linux.close(fd);
    const n_rc = std.os.linux.read(fd, out.ptr, out.len);
    if (std.os.linux.errno(n_rc) != .SUCCESS or n_rc == 0) return null;
    return out[0..n_rc];
}

/// Unified L3 cache slice size in bytes for cpu0 via Linux sysfs (0 if unavailable; cpu0 slice only on multi-CCD).
pub fn detectL3CacheBytes() u64 {
    if (builtin.os.tag != .linux) return 0;
    var path_buf: [96]u8 = undefined;
    var val_buf: [64]u8 = undefined;
    for (0..6) |idx| {
        const lv_s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "/sys/devices/system/cpu/cpu0/cache/index{d}/level", .{idx}) catch continue;
        path_buf[lv_s.len] = 0;
        const lv = readLinuxSysfs(@ptrCast(&path_buf), &val_buf) orelse continue;
        if (!std.mem.eql(u8, std.mem.trimEnd(u8, lv, " \t\r\n"), "3")) continue;
        const ty_s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "/sys/devices/system/cpu/cpu0/cache/index{d}/type", .{idx}) catch continue;
        path_buf[ty_s.len] = 0;
        const ty = readLinuxSysfs(@ptrCast(&path_buf), &val_buf) orelse continue;
        if (!std.mem.eql(u8, std.mem.trimEnd(u8, ty, " \t\r\n"), "Unified")) continue;
        const sz_s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "/sys/devices/system/cpu/cpu0/cache/index{d}/size", .{idx}) catch continue;
        path_buf[sz_s.len] = 0;
        const sz = readLinuxSysfs(@ptrCast(&path_buf), &val_buf) orelse continue;
        const bytes = parseSysfsSize(sz);
        if (bytes > 0) return bytes;
    }
    return 0;
}

// Exact ceiling in nanoseconds for the supplied binary f64 rate, without floating-point rounding.
fn duration(bytes: u64, rate: f64) Error!u64 {
    const bits: u64 = @bitCast(rate);
    const exponent = (bits >> 52) & 0x7ff;
    const fraction = bits & 0x000f_ffff_ffff_ffff;
    const mantissa: u128 = if (exponent == 0) fraction else fraction | (@as(u64, 1) << 52);
    const shift: i32 = if (exponent == 0) -1074 else @as(i32, @intCast(exponent)) - 1075;
    var numerator = try std.math.mul(u128, bytes, 1_000_000_000);
    var denominator = mantissa;
    if (shift >= 0) {
        if (shift >= 128) return 1;
        const scaled = @shlWithOverflow(denominator, @as(u7, @intCast(shift)));
        if (scaled[1] != 0) return 1;
        denominator = scaled[0];
    } else {
        if (shift <= -128) return error.Overflow;
        const scaled = @shlWithOverflow(numerator, @as(u7, @intCast(-shift)));
        if (scaled[1] != 0) return error.Overflow;
        numerator = scaled[0];
    }
    const rounded = try std.math.add(u128, numerator / denominator, @intFromBool(numerator % denominator != 0));
    return std.math.cast(u64, rounded) orelse error.Overflow;
}

fn cpuCoexecEligible(residency: Residency) bool {
    return residency == .host_ram or residency == .cpu_l3_warm;
}

// Slots are visited in routing order; repeated expert IDs are separate, conservatively charged dispatches.
pub fn plan(slots: []const Slot, config: Config) Error!Plan {
    if (slots.len == 0) return error.EmptyRouting;
    if (slots.len > max_top_k) return error.TooManySlots;
    if (!validRate(config.pcie_bytes_per_second) or !validRate(config.gpu_bytes_per_second) or
        !validRate(config.cpu_bytes_per_second) or !validOptionalRate(config.cpu_l3_bytes_per_second))
        return error.InvalidBandwidth;
    if (config.max_cpu_experts_per_step > max_top_k) return error.InvalidCpuLimit;
    for (slots) |slot| {
        if (!std.math.isFinite(slot.weight) or slot.weight < 0) return error.InvalidWeight;
        if (slot.expert_bytes == 0) return error.InvalidExpertSize;
    }
    var result: Plan = .{ .top_k = slots.len };
    if (!config.enabled) return result;

    const l3_rate = if (config.cpu_l3_bytes_per_second > 0) config.cpu_l3_bytes_per_second else config.cpu_bytes_per_second;
    var gpu_cost: [max_top_k]u64 = undefined;
    var cpu_cost: [max_top_k]u64 = undefined;
    var gpu_wait: [max_top_k]u64 = undefined;
    result.gpu_completion_ns = config.gpu_tail_ns;
    for (slots, 0..) |slot, i| {
        const resident = slot.residency == .gpu_resident;
        const h2d = if (resident) 0 else try duration(slot.expert_bytes, config.pcie_bytes_per_second);
        gpu_cost[i] = try std.math.add(u64, h2d, try duration(slot.expert_bytes, config.gpu_bytes_per_second));
        cpu_cost[i] = if (cpuCoexecEligible(slot.residency)) blk: {
            const rate = if (slot.residency == .cpu_l3_warm) l3_rate else config.cpu_bytes_per_second;
            break :blk try std.math.add(u64, config.cpu_setup_ns, try duration(slot.expert_bytes, rate));
        } else 0;
        gpu_wait[i] = try std.math.add(u64, h2d, config.gpu_tail_ns);
        result.gpu_completion_ns = try std.math.add(u64, result.gpu_completion_ns, gpu_cost[i]);
        result.dispatch[i] = if (resident) .gpu_resident else .gpu_streamed_h2d;
    }
    result.gpu_only_completion_ns = result.gpu_completion_ns;
    for (slots, 0..) |slot, i| {
        if (!cpuCoexecEligible(slot.residency) or result.cpu_experts == config.max_cpu_experts_per_step) continue;
        const cpu_end = try std.math.add(u64, result.cpu_completion_ns, cpu_cost[i]);
        const gpu_end = try std.math.sub(u64, result.gpu_completion_ns, gpu_cost[i]);
        if (cpu_end >= gpu_wait[i] or cpu_end > config.cpu_budget_ns or cpu_end > gpu_end) continue;
        result.dispatch[i] = .cpu_coexec;
        result.cpu_experts += 1;
        result.cpu_completion_ns = cpu_end;
        result.gpu_completion_ns = gpu_end;
    }
    return result;
}
