const std = @import("std");

pub const Tier = enum { nvme_local, sata_ssd, rotational_hdd, network_mount, tmpfs_ram, unknown };
pub const Device = enum { nvme, sata, rotational, usb2, unknown };
pub const FileSystem = enum { local, network, tmpfs };
pub const Role = enum { checkpoint, embedding, engram };
pub const Mode = enum { no_page_cache, mmap_sequential, pread_parallel };
pub const Placement = enum { unchanged, ram, nvme };

pub const Mount = struct {
    path: []const u8,
    filesystem: FileSystem = .local,
    device: Device = .unknown,
};

pub const Sample = struct {
    bytes: u64,
    elapsed_ms: f64,
    seek_ms: f64,
};

pub const Limits = struct {
    slow_mb_s: f64 = 100,
    high_seek_ms: f64 = 5,
    ram_available: u64 = 0,
    nvme_available: u64 = 0,
};

pub const Result = struct {
    tier: Tier,
    mb_s: f64,
    mode: Mode,
    slow: bool,
    placement: Placement,
    warning: ?[]const u8,
};

pub const Error = error{ InvalidPath, InvalidSize, Overflow, InvalidTiming, InvalidThreshold, AmbiguousMount };

fn validPath(path: []const u8) bool {
    if (path.len == 0 or path[0] != '/' or std.mem.indexOfScalar(u8, path, 0) != null) return false;
    var parts = std.mem.splitScalar(u8, path, '/');
    while (parts.next()) |part| if (std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, "..")) return false;
    return true;
}

fn trimmed(path: []const u8) []const u8 {
    var end = path.len;
    while (end > 1 and path[end - 1] == '/') : (end -= 1) {}
    return path[0..end];
}

fn contains(mount: []const u8, path: []const u8) bool {
    return std.mem.startsWith(u8, path, mount) and
        (mount.len == 1 or path.len == mount.len or path[mount.len] == '/');
}

/// Mount paths are absolute, normalized slash paths supplied by the platform adapter.
pub fn probe(path: []const u8, role: Role, offset: u64, size: u64, mounts: []const Mount, sample: Sample, limits: Limits) Error!Result {
    if (!validPath(path)) return error.InvalidPath;
    if (size == 0 or sample.bytes == 0) return error.InvalidSize;
    _ = std.math.add(u64, offset, size) catch return error.Overflow;
    if (!std.math.isFinite(sample.elapsed_ms) or sample.elapsed_ms <= 0 or
        !std.math.isFinite(sample.seek_ms) or sample.seek_ms <= 0) return error.InvalidTiming;
    if (!std.math.isFinite(limits.slow_mb_s) or limits.slow_mb_s <= 0 or
        !std.math.isFinite(limits.high_seek_ms) or limits.high_seek_ms <= 0) return error.InvalidThreshold;
    const mb_s = (@as(f64, @floatFromInt(sample.bytes)) / sample.elapsed_ms) / 1000;
    if (!std.math.isFinite(mb_s) or mb_s <= 0) return error.InvalidTiming;
    var selected: ?Mount = null;
    var longest: usize = 0;
    for (mounts, 0..) |mount, i| {
        if (!validPath(mount.path)) return error.InvalidPath;
        const name = trimmed(mount.path);
        for (mounts[0..i]) |other| {
            if (std.mem.eql(u8, name, trimmed(other.path))) return error.AmbiguousMount;
        }
        if (contains(name, path) and name.len > longest) {
            selected = mount;
            longest = name.len;
        }
    }
    const tier: Tier = if (selected) |mount| switch (mount.filesystem) {
        .network => .network_mount,
        .tmpfs => .tmpfs_ram,
        .local => switch (mount.device) {
            .nvme => .nvme_local,
            .sata => .sata_ssd,
            .rotational => .rotational_hdd,
            .usb2, .unknown => inferTier(mb_s, sample.seek_ms),
        },
    } else inferTier(mb_s, sample.seek_ms);
    const slow = tier != .tmpfs_ram and (mb_s < limits.slow_mb_s or sample.seek_ms > limits.high_seek_ms);
    const placement: Placement = if (!slow) .unchanged else if (size <= limits.ram_available)
        .ram
    else if (tier != .nvme_local and size <= limits.nvme_available)
        .nvme
    else
        .unchanged;
    const warning: ?[]const u8 = if (!slow) null else switch (role) {
        .checkpoint => switch (placement) {
            .ram => "Slow checkpoint storage: retain weights in available RAM.",
            .nvme => "Slow checkpoint storage: stage weights on available NVMe.",
            .unchanged => "Slow checkpoint storage: use bounded streaming; no faster tier fits.",
        },
        .embedding => switch (placement) {
            .ram => "Slow embedding storage: pin the table in available RAM.",
            .nvme => "Slow embedding storage: stage the table on available NVMe.",
            .unchanged => "Slow embedding storage: use bounded reads; no faster tier fits.",
        },
        .engram => switch (placement) {
            .ram => "Slow Engram storage: pin the table in available RAM.",
            .nvme => "Slow Engram storage: stage the table on available NVMe.",
            .unchanged => "Slow Engram storage: use bounded reads; no faster tier fits.",
        },
    };
    return .{
        .tier = tier,
        .mb_s = mb_s,
        .slow = slow,
        .placement = placement,
        .warning = warning,
        .mode = switch (tier) {
            .tmpfs_ram, .sata_ssd => .mmap_sequential,
            .network_mount, .unknown => .pread_parallel,
            .nvme_local, .rotational_hdd => .no_page_cache,
        },
    };
}

fn inferTier(mb_s: f64, seek_ms: f64) Tier {
    if (mb_s >= 1000 and seek_ms <= 1) return .nvme_local;
    if (mb_s >= 150 and seek_ms <= 2) return .sata_ssd;
    if (seek_ms > 5) return .rotational_hdd;
    return .unknown;
}
