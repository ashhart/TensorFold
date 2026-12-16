//! Pure OS-output parsers for `tensorfold doctor` (nvidia-smi, meminfo, vm_stat, ioreg, mounts, diskutil, df).
const std = @import("std");
const checks = @import("doctor_checks.zig");
const Allocator = std.mem.Allocator;

pub const CudaDeviceSelection = union(enum) {
    default,
    index: u32,
    invalid,
};

/// Parses TF_CUDA_DEVICE matching platform/environment.zig (blank -> default, trimmed u32 -> index, else invalid).
pub fn parseCudaDeviceEnv(raw: ?[]const u8) CudaDeviceSelection {
    const val = raw orelse return .default;
    if (std.mem.trim(u8, val, " \t\r\n").len == 0) return .default;
    const text = std.mem.trim(u8, val, " ");
    const idx = std.fmt.parseInt(u32, text, 10) catch return .invalid;
    return .{ .index = idx };
}

/// Formats a 16-byte CUDA CUuuid into nvidia-smi's canonical `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` form.
pub fn formatCudaUuid(bytes: [16]u8, out: *[40]u8) []const u8 {
    return std.fmt.bufPrint(
        out,
        "GPU-{x:0>2}{x:0>2}{x:0>2}{x:0>2}-{x:0>2}{x:0>2}-{x:0>2}{x:0>2}-{x:0>2}{x:0>2}-{x:0>2}{x:0>2}{x:0>2}{x:0>2}{x:0>2}{x:0>2}",
        .{ bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15] },
    ) catch unreachable;
}

const NvidiaRow = struct {
    index: u32,
    uuid: []const u8,
    name: []const u8,
    total: u64,
    free: ?u64,
    drv: []const u8,
};

fn isUuidToken(token: []const u8) bool {
    return std.mem.startsWith(u8, token, "GPU-") or std.mem.startsWith(u8, token, "MIG-");
}

fn findNvidiaRow(rows: []const NvidiaRow, token: []const u8) ?usize {
    if (std.fmt.parseInt(u32, token, 10) catch null) |wanted_idx| {
        for (rows, 0..) |r, i| if (r.index == wanted_idx) return i;
        return null;
    }
    if (isUuidToken(token)) {
        var matched: ?usize = null;
        for (rows, 0..) |r, i| {
            if (r.uuid.len == 0) continue;
            if (std.ascii.eqlIgnoreCase(r.uuid, token)) return i;
            if (token.len <= r.uuid.len and std.ascii.eqlIgnoreCase(r.uuid[0..token.len], token)) {
                if (matched != null) return null;
                matched = i;
            }
        }
        return matched;
    }
    return null;
}

fn fillAuthenticatedRow(out: *checks.GpuInfo, vis_count: usize, chosen: NvidiaRow) void {
    out.nvidia_smi_found = true;
    out.nvidia_gpu_count = @intCast(vis_count);
    out.nvidia_gpu_name = chosen.name;
    out.nvidia_vram_mib = chosen.total;
    out.nvidia_vram_free_mib = chosen.free;
    out.nvidia_unified_memory = chosen.total == 0;
    out.nvidia_driver_version = chosen.drv;
}

fn fillUnauthenticatedNvidia(
    out: *checks.GpuInfo,
    gpu_count: usize,
    drv: []const u8,
    label: []const u8,
    sel_err: checks.CudaSelectionError,
    req_dev: ?u32,
) void {
    out.nvidia_smi_found = true;
    out.nvidia_gpu_count = @intCast(gpu_count);
    out.nvidia_gpu_name = label;
    out.nvidia_vram_mib = 0;
    out.nvidia_vram_free_mib = null;
    out.nvidia_unified_memory = false;
    out.nvidia_selection_error = sel_err;
    out.nvidia_requested_device = req_dev;
    out.nvidia_driver_version = drv;
}

/// Parses nvidia-smi CSV and authenticates device identity via CUDA UUID, UUID visibility, or single GPU.
pub fn parseNvidiaSmi(
    text: []const u8,
    cuda_visible: ?[]const u8,
    cuda_device_raw: ?[]const u8,
    resolved_cuda_uuid: ?[]const u8,
) checks.GpuInfo {
    var out: checks.GpuInfo = .{ .os = .linux };
    var rows: [32]NvidiaRow = undefined;
    var count: usize = 0;

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        if (count >= rows.len) break;
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        var cols = std.mem.splitScalar(u8, line, ',');
        const c0 = std.mem.trim(u8, cols.next() orelse continue, " \t");
        const c1 = std.mem.trim(u8, cols.next() orelse continue, " \t");
        const c2 = std.mem.trim(u8, cols.next() orelse continue, " \t");
        const c3 = std.mem.trim(u8, cols.next() orelse continue, " \t");
        const c4 = cols.next();
        const c5 = cols.next();
        if (c4 != null and c5 != null) {
            const idx = std.fmt.parseInt(u32, c0, 10) catch continue;
            rows[count] = .{
                .index = idx,
                .uuid = c1,
                .name = c2,
                .total = std.fmt.parseInt(u64, c3, 10) catch 0,
                .free = std.fmt.parseInt(u64, std.mem.trim(u8, c4.?, " \t"), 10) catch null,
                .drv = std.mem.trim(u8, c5.?, " \t"),
            };
        } else {
            rows[count] = .{
                .index = @intCast(count),
                .uuid = "",
                .name = c0,
                .total = std.fmt.parseInt(u64, c1, 10) catch 0,
                .free = std.fmt.parseInt(u64, c2, 10) catch null,
                .drv = c3,
            };
        }
        count += 1;
    }
    if (count == 0) return out;

    if (cuda_visible) |vis_raw| {
        const trimmed = std.mem.trim(u8, vis_raw, " \t\r\n");
        if (trimmed.len == 0 or std.ascii.eqlIgnoreCase(trimmed, "none") or std.mem.eql(u8, trimmed, "-1") or std.ascii.eqlIgnoreCase(trimmed, "NoDevFiles")) return out;
    }

    const cuda_sel = parseCudaDeviceEnv(cuda_device_raw);
    if (cuda_sel == .invalid) {
        fillUnauthenticatedNvidia(&out, count, rows[0].drv, "NVIDIA GPU", .invalid_value, null);
        return out;
    }

    if (resolved_cuda_uuid) |want_uuid| {
        for (rows[0..count]) |r| {
            if (r.uuid.len > 0 and std.ascii.eqlIgnoreCase(r.uuid, want_uuid)) {
                fillAuthenticatedRow(&out, count, r);
                return out;
            }
        }
        fillUnauthenticatedNvidia(&out, count, rows[0].drv, "NVIDIA GPU", .none, null);
        return out;
    }

    const sel_pos: usize = switch (cuda_sel) {
        .default => 0,
        .index => |idx| idx,
        .invalid => unreachable,
    };

    if (cuda_visible) |vis_raw| {
        const trimmed = std.mem.trim(u8, vis_raw, " \t\r\n");
        var visible: [32]usize = undefined;
        var vis_is_uuid: [32]bool = undefined;
        var vis_count: usize = 0;
        var it = std.mem.splitScalar(u8, trimmed, ',');
        while (it.next()) |raw_tok| {
            const tok = std.mem.trim(u8, raw_tok, " \t");
            if (tok.len == 0) break;
            const hit = findNvidiaRow(rows[0..count], tok) orelse break;
            var dup = false;
            for (visible[0..vis_count]) |prev| if (prev == hit) {
                dup = true;
                break;
            };
            if (dup) break;
            if (vis_count < visible.len) {
                visible[vis_count] = hit;
                vis_is_uuid[vis_count] = isUuidToken(tok);
                vis_count += 1;
            }
        }
        if (vis_count == 0) return out;
        if (sel_pos >= vis_count) {
            fillUnauthenticatedNvidia(&out, vis_count, rows[0].drv, "NVIDIA GPU", .out_of_range, std.math.cast(u32, sel_pos));
            return out;
        }
        var authenticated = count == 1;
        if (!authenticated) {
            authenticated = true;
            for (0..sel_pos + 1) |k| if (!vis_is_uuid[k]) {
                authenticated = false;
                break;
            };
        }
        if (authenticated) {
            fillAuthenticatedRow(&out, vis_count, rows[visible[sel_pos]]);
        } else {
            fillUnauthenticatedNvidia(&out, vis_count, rows[0].drv, "NVIDIA GPU (multi-GPU)", .none, null);
        }
        return out;
    }

    if (sel_pos >= count) {
        fillUnauthenticatedNvidia(&out, count, rows[0].drv, "NVIDIA GPU", .out_of_range, std.math.cast(u32, sel_pos));
        return out;
    }
    if (count == 1) {
        fillAuthenticatedRow(&out, 1, rows[0]);
        return out;
    }
    fillUnauthenticatedNvidia(&out, count, rows[0].drv, "NVIDIA GPU (multi-GPU)", .none, null);
    return out;
}

/// Parses Linux /proc/meminfo for total/available RAM and swap in bytes.
pub fn parseMeminfo(text: []const u8) checks.MemoryInfo {
    var out: checks.MemoryInfo = .{ .os = .linux };
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const key = line[0..colon];
        var toks = std.mem.tokenizeAny(u8, std.mem.trim(u8, line[colon + 1 ..], " \t\r"), " \t");
        const bytes = (std.fmt.parseInt(u64, toks.next() orelse continue, 10) catch continue) *| 1024;
        if (std.mem.eql(u8, key, "MemTotal")) out.total_ram_bytes = bytes else if (std.mem.eql(u8, key, "MemAvailable")) out.available_ram_bytes = bytes else if (std.mem.eql(u8, key, "SwapTotal")) out.swap_total_bytes = bytes else if (std.mem.eql(u8, key, "SwapFree")) out.swap_free_bytes = bytes;
    }
    return out;
}

/// Parses macOS `vm_stat` output to estimate available RAM bytes (free + inactive + speculative + purgeable).
pub fn parseVmStat(text: []const u8) ?u64 {
    var page_size: u64 = 16384;
    var pages: u64 = 0;
    var found_any = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, "page size of ")) |at| {
            const rest = line[at + "page size of ".len ..];
            var end: usize = 0;
            while (end < rest.len and std.ascii.isDigit(rest[end])) end += 1;
            if (end > 0) page_size = std.fmt.parseInt(u64, rest[0..end], 10) catch page_size;
            continue;
        }
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const key = std.mem.trim(u8, line[0..colon], " \t");
        const is_avail = std.mem.eql(u8, key, "Pages free") or std.mem.eql(u8, key, "Pages inactive") or std.mem.eql(u8, key, "Pages speculative") or std.mem.eql(u8, key, "Pages purgeable");
        if (!is_avail) continue;
        const val_str = std.mem.trim(u8, line[colon + 1 ..], " \t\r.");
        const n = std.fmt.parseInt(u64, val_str, 10) catch continue;
        pages +|= n;
        found_any = true;
    }
    return if (found_any) pages *| page_size else null;
}

/// Parses macOS `sw_vers -productVersion` output such as "26.1.2".
pub fn parseSwVers(text: []const u8) struct { major: u16, minor: u16 } {
    var it = std.mem.splitScalar(u8, std.mem.trim(u8, text, " \t\r\n"), '.');
    return .{
        .major = std.fmt.parseInt(u16, it.next() orelse "", 10) catch 0,
        .minor = std.fmt.parseInt(u16, it.next() orelse "", 10) catch 0,
    };
}

/// Parses `ioreg -r -c AGXAccelerator -d 1` output for Apple Silicon GPU presence and core count.
pub fn parseIoregAgx(text: []const u8) struct { detected: bool, cores: u32 } {
    if (std.mem.indexOf(u8, text, "AGXAccelerator") == null) return .{ .detected = false, .cores = 0 };
    const needle = "\"gpu-core-count\" = ";
    const at = std.mem.indexOf(u8, text, needle) orelse return .{ .detected = true, .cores = 0 };
    const rest = text[at + needle.len ..];
    var end: usize = 0;
    while (end < rest.len and std.ascii.isDigit(rest[end])) end += 1;
    const cores = std.fmt.parseInt(u32, rest[0..end], 10) catch 0;
    return .{ .detected = true, .cores = cores };
}

fn classifyFsTypeName(fstype: []const u8) checks.FsKind {
    if (std.mem.eql(u8, fstype, "tmpfs")) return .tmpfs;
    if (std.mem.eql(u8, fstype, "ramfs")) return .ramfs;
    if (std.mem.startsWith(u8, fstype, "nfs") or std.mem.eql(u8, fstype, "cifs") or std.mem.eql(u8, fstype, "smb3") or std.mem.eql(u8, fstype, "smbfs") or std.mem.eql(u8, fstype, "afpfs") or std.mem.eql(u8, fstype, "9p")) return .network;
    if (std.mem.eql(u8, fstype, "fuse") or std.mem.startsWith(u8, fstype, "fuse.") or std.mem.eql(u8, fstype, "fuseblk") or std.mem.eql(u8, fstype, "macfuse") or std.mem.eql(u8, fstype, "osxfuse")) return .fuse;
    return .unknown;
}

/// Unescapes /proc/mounts octal sequences such as \040 (space) and \134 (backslash).
pub fn unescapeMountFieldAlloc(a: Allocator, raw: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '\\' and i + 3 < raw.len and raw[i + 1] >= '0' and raw[i + 1] <= '3' and raw[i + 2] >= '0' and raw[i + 2] <= '7' and raw[i + 3] >= '0' and raw[i + 3] <= '7') {
            const val: u8 = (raw[i + 1] - '0') * 64 + (raw[i + 2] - '0') * 8 + (raw[i + 3] - '0');
            try out.append(a, val);
            i += 4;
        } else {
            try out.append(a, raw[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(a);
}

fn mountMatchesPath(mp: []const u8, path: []const u8) bool {
    if (std.mem.eql(u8, mp, "/")) return std.mem.startsWith(u8, path, "/");
    return std.mem.startsWith(u8, path, mp) and (path.len == mp.len or path[mp.len] == '/');
}

/// Finds the longest-prefix mount entry in /proc/mounts for `path`, unescaping octal paths.
pub fn parseMountFs(a: Allocator, mounts_text: []const u8, path: []const u8) Allocator.Error!struct { fs: checks.FsKind, device: []const u8 } {
    var best_len: usize = 0;
    var best_fs: checks.FsKind = .unknown;
    var best_dev: []const u8 = "";
    var lines = std.mem.splitScalar(u8, mounts_text, '\n');
    while (lines.next()) |line| {
        var toks = std.mem.tokenizeAny(u8, line, " \t\r");
        const dev = toks.next() orelse continue;
        const raw_mp = toks.next() orelse continue;
        const fstype = toks.next() orelse continue;
        const mp = try unescapeMountFieldAlloc(a, raw_mp);
        defer a.free(mp);
        if (mountMatchesPath(mp, path) and mp.len >= best_len) {
            best_len = mp.len;
            best_fs = classifyFsTypeName(fstype);
            best_dev = dev;
        }
    }
    return .{ .fs = best_fs, .device = best_dev };
}

/// Parses macOS `mount` lines (`dev on /path (apfs, local, ...)`); local fs stays unknown until media is probed.
pub fn parseMacMountFs(mount_text: []const u8, path: []const u8) struct { fs: checks.FsKind, device: []const u8 } {
    var best_len: usize = 0;
    var best_fs: checks.FsKind = .unknown;
    var best_dev: []const u8 = "";
    var lines = std.mem.splitScalar(u8, mount_text, '\n');
    while (lines.next()) |line| {
        const on_idx = std.mem.indexOf(u8, line, " on ") orelse continue;
        const dev = std.mem.trim(u8, line[0..on_idx], " \t");
        const rest = line[on_idx + " on ".len ..];
        const paren = std.mem.lastIndexOf(u8, rest, " (") orelse continue;
        const mp = rest[0..paren];
        const opts = rest[paren + 2 ..];
        const comma = std.mem.indexOfAny(u8, opts, ",)") orelse opts.len;
        const fstype = std.mem.trim(u8, opts[0..comma], " \t");
        if (mountMatchesPath(mp, path) and mp.len >= best_len) {
            best_len = mp.len;
            best_fs = classifyFsTypeName(fstype);
            best_dev = dev;
        }
    }
    return .{ .fs = best_fs, .device = best_dev };
}

/// Parses `diskutil info <device>` output for Solid State media status on macOS.
pub fn parseDiskutilSolidState(text: []const u8) checks.FsKind {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (!std.mem.eql(u8, std.mem.trim(u8, line[0..colon], " \t"), "Solid State")) continue;
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t\r");
        if (std.ascii.eqlIgnoreCase(val, "Yes")) return .nvme_ssd;
        if (std.ascii.eqlIgnoreCase(val, "No")) return .hdd;
    }
    return .unknown;
}

/// Parses POSIX `df -k -P` output and returns available bytes.
pub fn parseDfKb(df_text: []const u8) ?u64 {
    var lines = std.mem.splitScalar(u8, df_text, '\n');
    _ = lines.next();
    const row = lines.next() orelse return null;
    var toks = std.mem.tokenizeAny(u8, row, " \t\r");
    _ = toks.next() orelse return null;
    _ = toks.next() orelse return null;
    _ = toks.next() orelse return null;
    const avail_kb = toks.next() orelse return null;
    const kb = std.fmt.parseInt(u64, avail_kb, 10) catch return null;
    return kb *| 1024;
}

/// Extracts the sysfs block device name for /sys/block/<dev>/queue/rotational, or null if unsupported.
pub fn stripBlockDevice(dev: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, dev, "/dev/")) return null;
    const base = dev["/dev/".len..];
    if (std.mem.indexOfScalar(u8, base, '/') != null) return null;
    if (std.mem.startsWith(u8, base, "dm-") or std.mem.startsWith(u8, base, "loop")) return null;
    if (std.mem.startsWith(u8, base, "nvme") or std.mem.startsWith(u8, base, "mmcblk")) {
        if (std.mem.lastIndexOfScalar(u8, base, 'p')) |idx| {
            if (idx > 0 and idx + 1 < base.len and std.ascii.isDigit(base[idx + 1])) return base[0..idx];
        }
        return base;
    }
    var end = base.len;
    while (end > 0 and std.ascii.isDigit(base[end - 1])) end -= 1;
    return if (end > 0) base[0..end] else null;
}

/// Checks /proc/self/status Groups line against /etc/group for render and video membership.
pub fn parseLinuxGroups(proc_status: []const u8, etc_group: []const u8) struct { render: bool, video: bool } {
    var render_gid: ?u32 = null;
    var video_gid: ?u32 = null;
    var glines = std.mem.splitScalar(u8, etc_group, '\n');
    while (glines.next()) |line| {
        var parts = std.mem.splitScalar(u8, std.mem.trimEnd(u8, line, "\r"), ':');
        const name = parts.next() orelse continue;
        _ = parts.next() orelse continue;
        const gid = std.fmt.parseInt(u32, parts.next() orelse continue, 10) catch continue;
        if (std.mem.eql(u8, name, "render")) render_gid = gid else if (std.mem.eql(u8, name, "video")) video_gid = gid;
    }
    var in_render = false;
    var in_video = false;
    var slines = std.mem.splitScalar(u8, proc_status, '\n');
    while (slines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "Groups:")) continue;
        var toks = std.mem.tokenizeAny(u8, line["Groups:".len..], " \t\r");
        while (toks.next()) |tok| {
            const gid = std.fmt.parseInt(u32, tok, 10) catch continue;
            if (render_gid != null and gid == render_gid.?) in_render = true;
            if (video_gid != null and gid == video_gid.?) in_video = true;
        }
    }
    return .{ .render = in_render, .video = in_video };
}
