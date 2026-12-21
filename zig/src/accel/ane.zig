//! Multi-generation Linux ANE DRM accel backend (ABI-1/2/3: M1..M6), multi-die discovery, and DVFS probe.
const std = @import("std");
const builtin = @import("builtin");
const ane_format = @import("ane_format.zig");
pub const wavefront = @import("ane_wavefront.zig");

pub const Error = error{
    NoNeuralEngine,
    Device,
    Version,
    Buffer,
    Program,
    Process,
    Exec,
    Release,
    OutOfMemory,
};

const linux = std.os.linux;

/// Supported Linux ANE DRM ABI generations: ABI-1 (M1/M1 Ultra), ABI-2 (M2), ABI-3 (M4/M5/M6).
pub const AbiGeneration = enum(u8) {
    abi1_m1 = 1,
    abi2_m2 = 2,
    abi3_m4_m6 = 3,

    pub fn label(self: AbiGeneration) []const u8 {
        return switch (self) {
            .abi1_m1 => "abi-1 (M1/M1 Ultra)",
            .abi2_m2 => "abi-2 (M2)",
            .abi3_m4_m6 => "abi-3 (M4/M5/M6)",
        };
    }
};

/// Negotiated per-device DRM ABI capabilities.
pub const AbiInfo = struct {
    generation: AbiGeneration,
    major: i32,
    minor: i32,
    patch: i32,
    supports_prog_lookup: bool,
    supports_dual_die: bool,
    default_priority: u32,
    max_binds: usize,
};

/// Target DVFS clock level for peak ANE throughput on Linux (`/sys/.../ane/perf_state`).
pub const optimal_dvfs_level: u32 = 5;

/// Parsed `/sys/.../ane/perf_state` DVFS telemetry.
pub const DvfsState = struct {
    level: u32,
    max_level: ?u32 = null,
    freq_mhz: ?u32 = null,

    pub fn isOptimal(self: DvfsState) bool {
        return self.level >= optimal_dvfs_level;
    }
};

/// Pure probe descriptor for unit-testing multi-die/dual-ANE node discovery without kernel hardware.
pub const NodeProbe = struct {
    minor: u8,
    major: i32,
    minor_ver: i32 = 0,
    patch_ver: i32 = 0,
    driver_name: []const u8 = "ane",
    dvfs: ?DvfsState = null,
};

/// Discovered logical ANE die produced by `discoverFromProbes`.
pub const DiscoveredNode = struct {
    minor: u8,
    die_index: u8,
    abi: AbiInfo,
    dvfs: ?DvfsState = null,
};

const DRM_ANE_BO_INIT = 0x1;
const DRM_ANE_BO_FREE = 0x2;
const DRM_ANE_PROG_LOAD = 0x4;
const DRM_ANE_PROC_CREATE = 0x5;
const DRM_ANE_EXEC = 0x6;
const DRM_ANE_PROG_LOOKUP = 0x7;
const DRM_ANE_PROG_RELEASE = 0x9;

const DRM_IOCTL_BASE = 'd';
const DRM_NR_BITS = 8;
const DRM_TYPE_BITS = 8;
const DRM_SIZE_BITS = 14;
const IOC_WRITE = 1;
const IOC_READ = 2;

fn iowr(nr: usize, size: usize) usize {
    const dir = (IOC_WRITE | IOC_READ) << @intCast(DRM_NR_BITS + DRM_TYPE_BITS + DRM_SIZE_BITS);
    const typ = @as(usize, DRM_IOCTL_BASE) << @intCast(DRM_NR_BITS);
    return dir | @as(usize, size) << @intCast(DRM_NR_BITS + DRM_TYPE_BITS) | typ | nr;
}

const DRM_IOCTL_VERSION = iowr(0x00, @sizeOf(DrmVersion));

pub const DrmVersion = extern struct {
    version_major: i32,
    version_minor: i32,
    version_patchlevel: i32,
    name_len: usize,
    name: usize,
    date_len: usize,
    date: usize,
    desc_len: usize,
    desc: usize,
};

const DrmAneBoInit = extern struct { handle: u32, pad: u32, size: u64, offset: u64 };
const DrmAneBoFree = extern struct { handle: u32, pad: u32 };
const DrmAneSection = extern struct { id: u32, bo_handle: u32, size: u64, offset: u64 };
const DrmAneGenericBind = extern struct { buffer_id: u32, bo_handle: u32, type: u32, pad: u32, size: u64 };

const max_load_secs = 8;
pub const max_binds = 32;
pub const max_accel_minors: u8 = 16;

const DrmAneProgLoad = extern struct {
    sections_ptr: u64,
    generic_ptr: u64,
    section_count: u32,
    generic_count: u32,
    prog_id_out: u32,
    pad: u32,
};

const DrmAneProgLookup = extern struct {
    digest_ptr: u64,
    digest_len: u32,
    pad: u32,
    found_out: u32,
    prog_id_out: u32,
};

const DrmAneProcCreate = extern struct { prog_id: u32, proc_id_out: u32 };

const DrmAneExecIo = extern struct {
    buffer_id: u32,
    bo_handle: u32,
    type: u32,
    flags: u32,
    dma: u64,
    size: u64,
};

const DrmAneExec = extern struct {
    prog_id: u32,
    proc_id: u32,
    priority: u32,
    timeout_ms: u32,
    count: u32,
    pad: u32,
    io_ptr: u64,
};

const DrmAneProgRelease = extern struct { prog_id: u32, pad: u32, held_out: u32 };

fn isAppleSiliconSuffix(suffix: []const u8) bool {
    if (suffix.len < 2 or suffix.len > 6) return false;
    const tag = std.ascii.toLower(suffix[0]);
    const rest = suffix[1..];
    if (tag == 'h' or tag == 'm') {
        if (rest.len > 2) return false;
        for (rest) |ch| if (!std.ascii.isDigit(ch)) return false;
        return true;
    }
    if (tag == 't') {
        if (rest.len != 4) return false;
        for (rest) |ch| if (!std.ascii.isHex(ch)) return false;
        return true;
    }
    return false;
}

/// Strictly validates known Linux ANE DRM driver names, rejecting empty strings and unrelated substrings.
pub fn isKnownAneDriverName(name: []const u8) bool {
    if (name.len == 0) return false;
    const exact = [_][]const u8{
        "ane",         "apple-ane",   "apple_ane",
        "omarchy-ane", "omarchy_ane", "asahi-ane",
        "asahi_ane",
    };
    for (exact) |ok| if (std.ascii.eqlIgnoreCase(name, ok)) return true;
    const prefixes = [_][]const u8{ "ane-", "apple-ane-", "omarchy-ane-", "asahi-ane-" };
    for (prefixes) |pref| {
        if (name.len > pref.len and std.ascii.eqlIgnoreCase(name[0..pref.len], pref)) {
            return isAppleSiliconSuffix(name[pref.len..]);
        }
    }
    return false;
}

/// Negotiates supported Linux ANE DRM ABI-1/2/3 capabilities and rejects empty, non-ANE, or unknown ABI majors.
pub fn negotiateAbi(major: i32, minor: i32, patch: i32, driver_name: []const u8) Error!AbiInfo {
    if (!isKnownAneDriverName(driver_name)) return Error.NoNeuralEngine;
    return switch (major) {
        1 => .{
            .generation = .abi1_m1,
            .major = major,
            .minor = minor,
            .patch = patch,
            .supports_prog_lookup = minor >= 1,
            .supports_dual_die = true,
            .default_priority = 1,
            .max_binds = 16,
        },
        2 => .{
            .generation = .abi2_m2,
            .major = major,
            .minor = minor,
            .patch = patch,
            .supports_prog_lookup = true,
            .supports_dual_die = true,
            .default_priority = 2,
            .max_binds = 16,
        },
        3 => .{
            .generation = .abi3_m4_m6,
            .major = major,
            .minor = minor,
            .patch = patch,
            .supports_prog_lookup = true,
            .supports_dual_die = true,
            .default_priority = 2,
            .max_binds = 32,
        },
        else => Error.Version,
    };
}

/// Filters and orders multi-die/dual-ANE nodes ascending by minor from raw probe descriptors.
pub fn discoverFromProbes(gpa: std.mem.Allocator, probes: []const NodeProbe) Error![]DiscoveredNode {
    var list: std.ArrayList(DiscoveredNode) = .empty;
    errdefer list.deinit(gpa);
    for (probes) |p| {
        const abi = negotiateAbi(p.major, p.minor_ver, p.patch_ver, p.driver_name) catch continue;
        try list.append(gpa, .{ .minor = p.minor, .die_index = 0, .abi = abi, .dvfs = p.dvfs });
    }
    if (list.items.len == 0) return Error.NoNeuralEngine;
    std.mem.sort(DiscoveredNode, list.items, {}, struct {
        fn lt(_: void, a: DiscoveredNode, b: DiscoveredNode) bool {
            return a.minor < b.minor;
        }
    }.lt);
    for (list.items, 0..) |*n, idx| n.die_index = @intCast(idx);
    return list.toOwnedSlice(gpa);
}

/// Parses `/sys/.../ane/perf_state` contents (key=value, P-state, or bare integer level).
pub fn parsePerfState(raw: []const u8) ?DvfsState {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    if (std.fmt.parseInt(u32, trimmed, 10)) |bare| return .{ .level = bare } else |_| {}
    if (trimmed.len >= 2 and (trimmed[0] == 'P' or trimmed[0] == 'p' or trimmed[0] == 'L' or trimmed[0] == 'l')) {
        if (std.fmt.parseInt(u32, trimmed[1..], 10)) |lvl| return .{ .level = lvl } else |_| {}
    }
    var level: ?u32 = null;
    var max_level: ?u32 = null;
    var freq_mhz: ?u32 = null;
    var tok = std.mem.tokenizeAny(u8, trimmed, " \t\r\n,;");
    while (tok.next()) |pair| {
        const sep = std.mem.indexOfAny(u8, pair, "=:") orelse continue;
        const k = std.mem.trim(u8, pair[0..sep], " \t");
        const v_raw = std.mem.trim(u8, pair[sep + 1 ..], " \t");
        const v_num = if (v_raw.len >= 2 and (v_raw[0] == 'P' or v_raw[0] == 'p')) v_raw[1..] else v_raw;
        const val = std.fmt.parseInt(u32, v_num, 10) catch continue;
        if (std.ascii.eqlIgnoreCase(k, "dvfs_level") or
            std.ascii.eqlIgnoreCase(k, "level") or
            std.ascii.eqlIgnoreCase(k, "state") or
            std.ascii.eqlIgnoreCase(k, "pstate"))
        {
            level = val;
        } else if (std.ascii.eqlIgnoreCase(k, "max_level") or std.ascii.eqlIgnoreCase(k, "max")) {
            max_level = val;
        } else if (std.ascii.eqlIgnoreCase(k, "freq_mhz") or std.ascii.eqlIgnoreCase(k, "mhz")) {
            freq_mhz = val;
        }
    }
    return if (level) |lvl| .{ .level = lvl, .max_level = max_level, .freq_mhz = freq_mhz } else null;
}

/// Reads and parses a sysfs `ane/perf_state` file at `path`.
pub fn probeDvfsAt(io: std.Io, path: []const u8) ?DvfsState {
    var f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer f.close(io);
    var buf: [512]u8 = undefined;
    var r = f.readerStreaming(io, &buf);
    var dst: [512]u8 = undefined;
    const n = r.interface.readSliceShort(&dst) catch return null;
    return parsePerfState(dst[0..n]);
}

/// Probes standard Linux sysfs `/sys/.../ane/perf_state` locations for accel `minor`.
pub fn probeDvfs(io: std.Io, minor: u8) ?DvfsState {
    if (comptime builtin.os.tag != .linux) return null;
    var buf: [128]u8 = undefined;
    const fmts = .{
        "/sys/class/accel/accel{d}/device/ane/perf_state",
        "/sys/class/accel/accel{d}/ane/perf_state",
        "/sys/class/drm/accel{d}/device/ane/perf_state",
    };
    inline for (fmts) |fmt| {
        if (std.fmt.bufPrint(&buf, fmt, .{minor})) |path| {
            if (probeDvfsAt(io, path)) |st| return st;
        } else |_| {}
    }
    return null;
}

fn ioctl(fd: std.posix.fd_t, request: usize, arg: ?*anyopaque) !void {
    if (comptime builtin.os.tag != .linux) return Error.NoNeuralEngine;
    const rc = linux.ioctl(fd, @truncate(request), @intFromPtr(arg));
    switch (linux.errno(rc)) {
        .SUCCESS => {},
        .INVAL => return Error.Program,
        .NODEV, .NXIO => return Error.NoNeuralEngine,
        .TIMEDOUT => return Error.Exec,
        else => return Error.Device,
    }
}

/// Two-step DRM version negotiation; fails closed if either ioctl fails or the driver name is empty/unknown.
pub fn queryVersionWith(ctx: anytype, comptime ioctl_fn: fn (@TypeOf(ctx), *DrmVersion) Error!void) Error!AbiInfo {
    var v = std.mem.zeroes(DrmVersion);
    try ioctl_fn(ctx, &v);
    if (v.name_len == 0 or v.name_len > 64) return Error.NoNeuralEngine;
    var name_buf: [64]u8 = @splat(0);
    v.name = @intFromPtr(&name_buf);
    v.date_len = 0;
    v.desc_len = 0;
    try ioctl_fn(ctx, &v);
    const got = @min(v.name_len, name_buf.len);
    const name_slice = std.mem.trimEnd(u8, name_buf[0..got], &.{0});
    return negotiateAbi(v.version_major, v.version_minor, v.version_patchlevel, name_slice);
}

fn queryVersion(fd: std.posix.fd_t) Error!AbiInfo {
    const FdCtx = struct {
        fd: std.posix.fd_t,
        fn call(self: @This(), v: *DrmVersion) Error!void {
            return ioctl(self.fd, DRM_IOCTL_VERSION, v);
        }
    };
    return queryVersionWith(FdCtx{ .fd = fd }, FdCtx.call);
}

/// One open accel node; `devices` enumerates all ABI-1/2/3 ANE nodes (dual-ANE M1 Ultra / M6 yield two dies).
pub const Device = struct {
    fd: std.posix.fd_t,
    minor: u8,
    die_index: u8,
    abi: AbiInfo,
    dvfs: ?DvfsState = null,
    path_buf: [32:0]u8 = @splat(0),
    path_len: u8 = 0,

    const node_prefix = "/dev/accel/accel";

    pub fn devicePath(d: *const Device) [:0]const u8 {
        return d.path_buf[0..d.path_len :0];
    }

    fn formatNodePath(minor: u8, buf: *[32:0]u8) u8 {
        @memset(buf, 0);
        const s = std.fmt.bufPrint(buf[0..31], node_prefix ++ "{d}", .{minor}) catch unreachable;
        buf[s.len] = 0;
        return @intCast(s.len);
    }

    /// Opens every present accel node whose driver negotiates ABI-1, ABI-2, or ABI-3, ascending minor.
    pub fn devices(gpa: std.mem.Allocator) Error![]Device {
        if (comptime builtin.os.tag != .linux) return Error.NoNeuralEngine;
        var list: std.ArrayList(Device) = .empty;
        errdefer {
            for (list.items) |d| d.deinit();
            list.deinit(gpa);
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        var minor: u8 = 0;
        while (minor < max_accel_minors) : (minor += 1) {
            var pbuf: [32:0]u8 = undefined;
            const plen = formatNodePath(minor, &pbuf);
            const rc = linux.open(pbuf[0..plen :0], .{ .ACCMODE = .RDWR }, 0);
            if (@as(isize, @bitCast(rc)) < 0) continue;
            const fd: std.posix.fd_t = @intCast(rc);
            const abi = queryVersion(fd) catch {
                _ = linux.close(fd);
                continue;
            };
            try list.append(gpa, .{
                .fd = fd,
                .minor = minor,
                .die_index = @intCast(list.items.len),
                .abi = abi,
                .dvfs = probeDvfs(io, minor),
                .path_buf = pbuf,
                .path_len = plen,
            });
        }
        if (list.items.len == 0) return Error.NoNeuralEngine;
        return list.toOwnedSlice(gpa);
    }

    pub fn deinit(d: Device) void {
        if (comptime builtin.os.tag != .linux) return;
        _ = linux.close(d.fd);
    }

    /// Opens a single accel minor and negotiates ABI-1/2/3 dynamically.
    pub fn init(minor: u8) Error!Device {
        if (comptime builtin.os.tag != .linux) return Error.NoNeuralEngine;
        var pbuf: [32:0]u8 = undefined;
        const plen = formatNodePath(minor, &pbuf);
        const rc = linux.open(pbuf[0..plen :0], .{ .ACCMODE = .RDWR }, 0);
        if (@as(isize, @bitCast(rc)) < 0) return Error.NoNeuralEngine;
        const fd: std.posix.fd_t = @intCast(rc);
        const abi = queryVersion(fd) catch |err| {
            _ = linux.close(fd);
            return err;
        };
        const io = std.Io.Threaded.global_single_threaded.io();
        return .{
            .fd = fd,
            .minor = minor,
            .die_index = 0,
            .abi = abi,
            .dvfs = probeDvfs(io, minor),
            .path_buf = pbuf,
            .path_len = plen,
        };
    }
};

/// A device-backed tensor: an ioctl BO mapped read-write; the driver BO is the shared pages (macOS: IOSurface).
pub const Buffer = struct {
    device: *const Device,
    handle: u32,
    map: []align(std.heap.page_size_min) u8,

    pub fn init(device: *const Device, bytes: usize) Error!Buffer {
        var args = DrmAneBoInit{ .size = bytes, .handle = 0, .pad = 0, .offset = 0 };
        ioctl(device.fd, iowr(0x40 + DRM_ANE_BO_INIT, @sizeOf(DrmAneBoInit)), &args) catch return Error.Buffer;
        const page = std.heap.pageSize();
        const map_len = std.mem.alignForward(usize, bytes, page);
        const map = std.posix.mmap(
            null,
            map_len,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .SHARED },
            device.fd,
            @intCast(args.offset),
        ) catch return Error.Buffer;
        return .{ .device = device, .handle = args.handle, .map = map[0..bytes] };
    }

    pub fn f16s(b: *const Buffer) []f16 {
        return @alignCast(std.mem.bytesAsSlice(f16, b.map));
    }

    pub fn deinit(b: *const Buffer) void {
        const page = std.heap.pageSize();
        const map_len = std.mem.alignForward(usize, b.map.len, page);
        std.posix.munmap(@alignCast(b.map.ptr[0..map_len]));
        var args = DrmAneBoFree{ .handle = b.handle, .pad = 0 };
        ioctl(b.device.fd, iowr(0x40 + DRM_ANE_BO_FREE, @sizeOf(DrmAneBoFree)), &args) catch {};
    }
};

/// A loaded program: sections resident in firmware, one process; deinit releases via DRM_ANE_PROG_RELEASE.
pub const Program = struct {
    device: *const Device,
    prog_id: u32,
    proc_id: u32,

    /// Loads `model`'s sections (dedup via digest when supported by negotiated ABI) and creates its process.
    pub fn init(gpa: std.mem.Allocator, device: *const Device, model: *const ane_format.Model) Error!Program {
        var secs: [max_load_secs]DrmAneSection = undefined;
        var sec_bos: [max_load_secs]Buffer = undefined;
        var n_secs: usize = 0;
        defer for (0..n_secs) |i| sec_bos[i].deinit();
        if (model.sections.len == 0 or model.sections.len > max_load_secs) return Error.Program;
        const bind_cap = @min(max_binds, device.abi.max_binds);
        if (model.io.len > bind_cap) return Error.Program;
        for (model.sections) |s| {
            sec_bos[n_secs] = try Buffer.init(device, s.bytes.len);
            @memcpy(sec_bos[n_secs].map, s.bytes);
            secs[n_secs] = .{ .id = s.id, .bo_handle = sec_bos[n_secs].handle, .size = s.bytes.len, .offset = 0 };
            n_secs += 1;
        }
        var binds: [max_binds]DrmAneGenericBind = undefined;
        for (model.io, 0..) |io, i| {
            binds[i] = .{
                .buffer_id = io.buffer_id,
                .bo_handle = 0,
                .type = switch (io.kind) {
                    .input, .scratch => 0,
                    .output => 1,
                },
                .pad = 0,
                .size = io.size,
            };
        }
        var load = DrmAneProgLoad{
            .sections_ptr = @intFromPtr(&secs),
            .generic_ptr = @intFromPtr(&binds),
            .section_count = @intCast(n_secs),
            .generic_count = @intCast(model.io.len),
            .prog_id_out = 0,
            .pad = 0,
        };
        var found_resident = false;
        if (device.abi.supports_prog_lookup) {
            const d = ane_format.digest(gpa, &model.sections) catch return Error.Program;
            var lookup = DrmAneProgLookup{
                .digest_ptr = @intFromPtr(&d),
                .digest_len = 32,
                .pad = 0,
                .found_out = 0,
                .prog_id_out = 0,
            };
            ioctl(device.fd, iowr(0x40 + DRM_ANE_PROG_LOOKUP, @sizeOf(DrmAneProgLookup)), &lookup) catch {};
            if (lookup.found_out == 1) {
                load.prog_id_out = lookup.prog_id_out;
                found_resident = true;
            }
        }
        if (!found_resident) {
            ioctl(device.fd, iowr(0x40 + DRM_ANE_PROG_LOAD, @sizeOf(DrmAneProgLoad)), &load) catch return Error.Program;
        }
        const prog_id = load.prog_id_out;
        var create = DrmAneProcCreate{ .prog_id = prog_id, .proc_id_out = 0 };
        ioctl(device.fd, iowr(0x40 + DRM_ANE_PROC_CREATE, @sizeOf(DrmAneProcCreate)), &create) catch return Error.Process;
        return .{ .device = device, .prog_id = prog_id, .proc_id = create.proc_id_out };
    }

    pub fn deinit(p: *const Program) void {
        var rel = DrmAneProgRelease{ .prog_id = p.prog_id, .pad = 0, .held_out = 0 };
        ioctl(p.device.fd, iowr(0x40 + DRM_ANE_PROG_RELEASE, @sizeOf(DrmAneProgRelease)), &rel) catch {};
    }

    /// Builds the exec_io list in the model's io order and runs once using the negotiated ABI priority.
    pub fn run(p: *const Program, buffers: []const *const Buffer, model: *const ane_format.Model) Error!void {
        const bind_cap = @min(max_binds, p.device.abi.max_binds);
        if (buffers.len != model.io.len or buffers.len > bind_cap) return Error.Exec;
        var ios: [max_binds]DrmAneExecIo = undefined;
        for (model.io, 0..) |io, i| {
            ios[i] = .{
                .buffer_id = io.buffer_id,
                .bo_handle = buffers[i].handle,
                .type = switch (io.kind) {
                    .input, .scratch => 0,
                    .output => 1,
                },
                .flags = 0,
                .dma = 0,
                .size = io.size,
            };
        }
        var args = DrmAneExec{
            .prog_id = p.prog_id,
            .proc_id = p.proc_id,
            .priority = p.device.abi.default_priority,
            .timeout_ms = 5000,
            .count = @intCast(buffers.len),
            .pad = 0,
            .io_ptr = @intFromPtr(&ios),
        };
        ioctl(p.device.fd, iowr(0x40 + DRM_ANE_EXEC, @sizeOf(DrmAneExec)), &args) catch return Error.Exec;
    }
};

test {
    _ = @import("ane_wavefront_test.zig");
}
