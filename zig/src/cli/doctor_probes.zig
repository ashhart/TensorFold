//! Real cross-platform local probes for `tensorfold doctor` with explicit reclaimable ownership.
const std = @import("std");
const builtin = @import("builtin");
const checks = @import("doctor_checks.zig");
pub const parsers = @import("doctor_parsers.zig");
const grammar_probe = @import("doctor_grammar.zig");
pub const apfs = @import("doctor_apfs.zig");
const Allocator = std.mem.Allocator;
pub const MacCapacity = apfs.MacCapacity;
pub const probeMacCapacityWith = apfs.probeMacCapacityWith;

pub const CudaDeviceSelection = parsers.CudaDeviceSelection;
pub const parseCudaDeviceEnv = parsers.parseCudaDeviceEnv;
pub const formatCudaUuid = parsers.formatCudaUuid;
pub const parseNvidiaSmi = parsers.parseNvidiaSmi;
pub const parseMeminfo = parsers.parseMeminfo;
pub const parseVmStat = parsers.parseVmStat;
pub const parseSwVers = parsers.parseSwVers;
pub const parseIoregAgx = parsers.parseIoregAgx;
pub const unescapeMountFieldAlloc = parsers.unescapeMountFieldAlloc;
pub const parseMountFs = parsers.parseMountFs;
pub const parseMacMountFs = parsers.parseMacMountFs;
pub const parseDiskutilSolidState = parsers.parseDiskutilSolidState;
pub const parseDfKb = parsers.parseDfKb;
pub const stripBlockDevice = parsers.stripBlockDevice;
pub const parseLinuxGroups = parsers.parseLinuxGroups;

pub const OwnedGrammarProbe = grammar_probe.OwnedGrammarProbe;
pub const LibOpenStatus = grammar_probe.LibOpenStatus;
pub const LibOpener = grammar_probe.LibOpener;
pub const encodeWindowsWidePath = grammar_probe.encodeWindowsWidePath;
pub const verifyDynLibUsable = grammar_probe.verifyDynLibUsable;
pub const probeGrammarWith = grammar_probe.probeGrammarWith;
pub const probeGrammarInDir = grammar_probe.probeGrammarInDir;

pub const ProbeOptions = struct {
    port: u16 = 8080,
    cache_dir: ?[]const u8 = null,
    spill_dir: ?[]const u8 = null,
};

pub const OwnedSnapshot = struct {
    arena: std.heap.ArenaAllocator,
    snapshot: checks.Snapshot,

    pub fn deinit(self: *OwnedSnapshot) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

pub const VolumeProbe = struct {
    resolved_path: []const u8 = "",
    fs: checks.FsKind = .unknown,
    free_bytes: ?u64 = null,
    raw_free_bytes: ?u64 = null,
    apfs_important_bytes: ?u64 = null,
    access: checks.AccessState = .probe_failed,
};

pub const OwnedVolumeProbe = struct {
    arena: std.heap.ArenaAllocator,
    volume: VolumeProbe,

    pub fn deinit(self: *OwnedVolumeProbe) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

const WinApi = if (builtin.os.tag == .windows) struct {
    const MemoryStatusEx = extern struct {
        len: u32 = @sizeOf(MemoryStatusEx),
        load: u32 = 0,
        total_phys: u64 = 0,
        avail_phys: u64 = 0,
        total_page: u64 = 0,
        avail_page: u64 = 0,
        total_virt: u64 = 0,
        avail_virt: u64 = 0,
        avail_ext: u64 = 0,
    };
    extern "kernel32" fn GlobalMemoryStatusEx(st: *MemoryStatusEx) callconv(.winapi) c_int;
    extern "kernel32" fn GetDiskFreeSpaceExW(dir: [*:0]const u16, avail: ?*u64, total: ?*u64, free: ?*u64) callconv(.winapi) c_int;
    extern "kernel32" fn SetDllDirectoryW(path: [*:0]const u16) callconv(.winapi) c_int;
    extern "kernel32" fn LoadLibraryW(name: [*:0]const u16) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(module: *anyopaque, name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn FreeLibrary(module: *anyopaque) callconv(.winapi) c_int;
} else struct {};

fn currentOs() checks.OsKind {
    return switch (builtin.os.tag) {
        .macos => .macos,
        .linux => .linux,
        .windows => .windows,
        else => .other,
    };
}

fn runProbeCmd(a: Allocator, io: std.Io, argv: []const []const u8) ?[]u8 {
    const r = std.process.run(a, io, .{
        .argv = argv,
        .stdout_limit = .limited(256 << 10),
        .stderr_limit = .limited(64 << 10),
        .timeout = .{ .duration = .{ .raw = .fromSeconds(3), .clock = .awake } },
    }) catch return null;
    a.free(r.stderr);
    if (!r.term.success()) {
        a.free(r.stdout);
        return null;
    }
    return r.stdout;
}

fn pathExists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// Streams up to 1 MiB from `path` so zero-stat Linux procfs files return full content.
pub fn readSmallFileAlloc(a: Allocator, io: std.Io, path: []const u8) ?[]u8 {
    var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var r = file.readerStreaming(io, &buf);
    return r.interface.allocRemaining(a, .limited(1 << 20)) catch null;
}

fn readSmallFile(a: Allocator, io: std.Io, path: []const u8) ?[]u8 {
    return readSmallFileAlloc(a, io, path);
}

fn probeRocmVram(a: Allocator, io: std.Io, hip_visible: ?[]const u8) struct { total: ?u64, avail: ?u64 } {
    if (comptime builtin.os.tag != .linux) return .{ .total = null, .avail = null };
    if (hip_visible) |raw| {
        const t = std.mem.trim(u8, raw, " \t\r\n");
        if (!std.mem.eql(u8, t, "0")) return .{ .total = null, .avail = null };
    }
    var amd_cards: [16]usize = undefined;
    var amd_count: usize = 0;
    for (0..16) |idx| {
        const vpath = std.fmt.allocPrint(a, "/sys/class/drm/card{d}/device/vendor", .{idx}) catch continue;
        const vend = readSmallFile(a, io, vpath) orelse continue;
        if (!std.mem.eql(u8, std.mem.trim(u8, vend, " \t\r\n"), "0x1002")) continue;
        amd_cards[amd_count] = idx;
        amd_count += 1;
    }
    if (amd_count != 1) return .{ .total = null, .avail = null };
    const idx = amd_cards[0];
    const tpath = std.fmt.allocPrint(a, "/sys/class/drm/card{d}/device/mem_info_vram_total", .{idx}) catch return .{ .total = null, .avail = null };
    const upath = std.fmt.allocPrint(a, "/sys/class/drm/card{d}/device/mem_info_vram_used", .{idx}) catch return .{ .total = null, .avail = null };
    const ttxt = readSmallFile(a, io, tpath) orelse return .{ .total = null, .avail = null };
    const total = std.fmt.parseInt(u64, std.mem.trim(u8, ttxt, " \t\r\n"), 10) catch return .{ .total = null, .avail = null };
    const avail: ?u64 = if (readSmallFile(a, io, upath)) |utxt| blk: {
        const used = std.fmt.parseInt(u64, std.mem.trim(u8, utxt, " \t\r\n"), 10) catch break :blk null;
        break :blk total -| used;
    } else null;
    return .{ .total = total, .avail = avail };
}

fn probeCudaDeviceUuid(a: Allocator, ordinal: u32) ?[]u8 {
    const dev_ord = std.math.cast(c_int, ordinal) orelse return null;
    const CuInit = *const fn (c_uint) callconv(.c) c_int;
    const CuDeviceGet = *const fn (*c_int, c_int) callconv(.c) c_int;
    const CuDeviceGetUuid = *const fn (*[16]u8, c_int) callconv(.c) c_int;
    var raw: [16]u8 = undefined;
    if (comptime builtin.os.tag == .windows) {
        var wide: [1024:0]u16 = undefined;
        const encoded = encodeWindowsWidePath(&wide, "nvcuda.dll") orelse return null;
        const empty_dir = [_:0]u16{};
        _ = WinApi.SetDllDirectoryW(&empty_dir);
        const mod = WinApi.LoadLibraryW(encoded.ptr) orelse return null;
        defer _ = WinApi.FreeLibrary(mod);
        const cu_init: CuInit = @ptrCast(@alignCast(WinApi.GetProcAddress(mod, "cuInit") orelse return null));
        const cu_get: CuDeviceGet = @ptrCast(@alignCast(WinApi.GetProcAddress(mod, "cuDeviceGet") orelse return null));
        const uuid_ptr = WinApi.GetProcAddress(mod, "cuDeviceGetUuid_v2") orelse WinApi.GetProcAddress(mod, "cuDeviceGetUuid") orelse return null;
        const cu_uuid: CuDeviceGetUuid = @ptrCast(@alignCast(uuid_ptr));
        var dev: c_int = 0;
        if (cu_init(0) != 0 or cu_get(&dev, dev_ord) != 0 or cu_uuid(&raw, dev) != 0) return null;
    } else if (comptime builtin.os.tag == .linux and builtin.link_libc) {
        var dl = std.DynLib.open("libcuda.so.1") catch return null;
        defer dl.close();
        const cu_init = dl.lookup(CuInit, "cuInit") orelse return null;
        const cu_get = dl.lookup(CuDeviceGet, "cuDeviceGet") orelse return null;
        const cu_uuid = dl.lookup(CuDeviceGetUuid, "cuDeviceGetUuid_v2") orelse dl.lookup(CuDeviceGetUuid, "cuDeviceGetUuid") orelse return null;
        var dev: c_int = 0;
        if (cu_init(0) != 0 or cu_get(&dev, dev_ord) != 0 or cu_uuid(&raw, dev) != 0) return null;
    } else {
        return null;
    }
    var buf: [40]u8 = undefined;
    return a.dupe(u8, formatCudaUuid(raw, &buf)) catch null;
}

fn probeLocalGpu(a: Allocator, io: std.Io, env: ?*const std.process.Environ.Map, os: checks.OsKind) checks.GpuInfo {
    var g: checks.GpuInfo = .{ .os = os };
    if (os == .macos) {
        g.arch_arm64 = builtin.cpu.arch == .aarch64;
        if (runProbeCmd(a, io, &.{ "/usr/bin/sw_vers", "-productVersion" })) |ver| {
            const v = parseSwVers(ver);
            g.macos_major = v.major;
            g.macos_minor = v.minor;
        }
        if (runProbeCmd(a, io, &.{ "/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string" })) |chip| {
            g.apple_chip = std.mem.trim(u8, chip, " \t\r\n");
        }
        if (runProbeCmd(a, io, &.{ "/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-d", "1" })) |agx| {
            const parsed = parseIoregAgx(agx);
            g.metal_device_detected = parsed.detected;
            g.metal_gpu_cores = parsed.cores;
            g.metal4_available = g.arch_arm64 == true and parsed.detected and g.macos_major >= 26;
        }
        return g;
    }
    const cuda_vis: ?[]const u8 = if (env) |m| m.get("CUDA_VISIBLE_DEVICES") else null;
    const cuda_dev_raw: ?[]const u8 = if (env) |m| m.get("TF_CUDA_DEVICE") else null;
    const cuda_sel = parseCudaDeviceEnv(cuda_dev_raw);
    if (@import("sys").nvidia.discover(a)) |inv| {
        defer a.free(inv.devices);
        g.cuda_init_error = inv.init_error;
        if (inv.devices.len > 0) {
            g.cuda_driver_api = inv.api;
            g.nvidia_gpu_count = @intCast(inv.devices.len);
            g.nvidia_driver_version = a.dupe(u8, inv.driver()) catch "";
            const ordinal: u32 = switch (cuda_sel) {
                .default => 0,
                .index => |idx| idx,
                .invalid => {
                    g.nvidia_selection_error = .invalid_value;
                    return g;
                },
            };
            if (ordinal >= inv.devices.len) {
                g.nvidia_selection_error = .out_of_range;
                g.nvidia_requested_device = ordinal;
                return g;
            }
            const gpu = &inv.devices[ordinal];
            g.nvidia_gpu_name = a.dupe(u8, gpu.name()) catch "";
            g.nvidia_unified_memory = gpu.unified;
            g.nvidia_vram_mib = (gpu.total orelse 0) >> 20;
            if (gpu.free) |free| g.nvidia_vram_free_mib = free >> 20;
            return g;
        }
    } else if (runProbeCmd(a, io, &.{ "nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits" })) |smi| {
        const cuda_uuid: ?[]const u8 = switch (cuda_sel) {
            .default => probeCudaDeviceUuid(a, 0),
            .index => |idx| probeCudaDeviceUuid(a, idx),
            .invalid => null,
        };
        const parsed = parseNvidiaSmi(smi, cuda_vis, cuda_dev_raw, cuda_uuid);
        if (parsed.nvidia_smi_found) {
            g.nvidia_smi_found = true;
            g.nvidia_gpu_name = parsed.nvidia_gpu_name;
            g.nvidia_gpu_count = parsed.nvidia_gpu_count;
            g.nvidia_vram_mib = parsed.nvidia_vram_mib;
            g.nvidia_vram_free_mib = parsed.nvidia_vram_free_mib;
            g.nvidia_unified_memory = parsed.nvidia_unified_memory;
            g.nvidia_selection_error = parsed.nvidia_selection_error;
            g.nvidia_requested_device = parsed.nvidia_requested_device;
            g.nvidia_driver_version = parsed.nvidia_driver_version;
            return g;
        }
    }
    if (os == .linux) {
        const hip_paths = [_][]const u8{ "/opt/rocm/lib/libamdhip64.so", "/usr/lib/x86_64-linux-gnu/libamdhip64.so", "/usr/lib64/libamdhip64.so" };
        for (hip_paths) |p| if (pathExists(io, p)) {
            g.rocm_hip_found = true;
            break;
        };
        g.rocm_kfd_exists = pathExists(io, "/dev/kfd");
        if (g.rocm_kfd_exists) {
            if (std.Io.Dir.cwd().openFile(io, "/dev/kfd", .{ .mode = .read_write })) |f| {
                f.close(io);
                g.rocm_kfd_accessible = true;
            } else |_| {}
        }
        if (readSmallFile(a, io, "/proc/self/status")) |st| {
            if (readSmallFile(a, io, "/etc/group")) |gr| {
                const mem = parseLinuxGroups(st, gr);
                g.rocm_in_render_group = mem.render;
                g.rocm_in_video_group = mem.video;
            }
        }
        const vk_paths = [_][]const u8{ "/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib64/libvulkan.so.1", "/usr/lib/aarch64-linux-gnu/libvulkan.so.1" };
        for (vk_paths) |p| if (pathExists(io, p)) {
            g.vulkan_available = true;
            g.vulkan_device_name = "Vulkan loader";
            break;
        };
    }
    return g;
}

fn probeBlockRotational(a: Allocator, io: std.Io, device: []const u8) checks.FsKind {
    if (comptime builtin.os.tag != .linux) return .unknown;
    const base = stripBlockDevice(device) orelse return .unknown;
    const rot_path = std.fmt.allocPrint(a, "/sys/block/{s}/queue/rotational", .{base}) catch return .unknown;
    const txt = readSmallFile(a, io, rot_path) orelse return .unknown;
    const t = std.mem.trim(u8, txt, " \t\r\n");
    if (std.mem.eql(u8, t, "0")) return .nvme_ssd;
    if (std.mem.eql(u8, t, "1")) return .hdd;
    return .unknown;
}

fn linuxStatfsResolved(path: []const u8) struct { fs: checks.FsKind, free_bytes: ?u64 } {
    if (comptime builtin.os.tag != .linux) return .{ .fs = .unknown, .free_bytes = null };
    const Statfs = extern struct {
        f_type: isize = 0,
        f_bsize: isize = 0,
        f_blocks: u64 = 0,
        f_bfree: u64 = 0,
        f_bavail: u64 = 0,
        f_files: u64 = 0,
        f_ffree: u64 = 0,
        f_fsid: [2]i32 = .{ 0, 0 },
        f_namelen: isize = 0,
        f_frsize: isize = 0,
        f_flags: isize = 0,
        f_spare: [4]isize = .{ 0, 0, 0, 0 },
    };
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len >= buf.len) return .{ .fs = .unknown, .free_bytes = null };
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    var st: Statfs = .{};
    const rc = std.os.linux.syscall2(.statfs, @intFromPtr(&buf), @intFromPtr(&st));
    if (std.os.linux.errno(rc) != .SUCCESS) return .{ .fs = .unknown, .free_bytes = null };
    const bsize: u64 = if (st.f_frsize > 0) @intCast(st.f_frsize) else if (st.f_bsize > 0) @intCast(st.f_bsize) else 4096;
    const free_b: u64 = st.f_bavail *| bsize;
    const magic: u64 = @bitCast(@as(i64, st.f_type));
    const fs: checks.FsKind = switch (magic) {
        0x01021994 => .tmpfs,
        0x858458f6 => .ramfs,
        0x6969, 0xff534d42, 0xfe534d42, 0x517b, 0x01021997 => .network,
        0x65735546, 0x65735543 => .fuse,
        else => .unknown,
    };
    return .{ .fs = fs, .free_bytes = free_b };
}

fn windowsDiskFree(path: []const u8) ?u64 {
    if (comptime builtin.os.tag != .windows) return null;
    var wide: [1024:0]u16 = undefined;
    const encoded = encodeWindowsWidePath(&wide, path) orelse return null;
    var avail: u64 = 0;
    if (WinApi.GetDiskFreeSpaceExW(encoded.ptr, &avail, null, null) == 0) return null;
    return avail;
}

/// Resolves relative/missing storage paths to their nearest existing ancestor with reclaimable ownership.
pub fn resolveAndProbeStorage(
    backing: Allocator,
    io: std.Io,
    os: checks.OsKind,
    mounts: []const u8,
    mac_mounts: []const u8,
    raw_path: []const u8,
) Allocator.Error!OwnedVolumeProbe {
    var arena = std.heap.ArenaAllocator.init(backing);
    errdefer arena.deinit();
    const vol = try resolveAndProbeStorageInternal(arena.allocator(), io, os, mounts, mac_mounts, raw_path);
    return .{ .arena = arena, .volume = vol };
}

fn resolveAndProbeStorageInternal(
    a: Allocator,
    io: std.Io,
    os: checks.OsKind,
    mounts: []const u8,
    mac_mounts: []const u8,
    raw_path: []const u8,
) Allocator.Error!VolumeProbe {
    if (raw_path.len == 0) return .{ .resolved_path = "", .access = .probe_failed };
    const abs_path: []u8 = if (std.fs.path.isAbsolute(raw_path))
        try a.dupe(u8, raw_path)
    else blk: {
        const cwd = std.Io.Dir.cwd().realPathFileAlloc(io, ".", a) catch return .{ .resolved_path = try a.dupe(u8, raw_path), .access = .probe_failed };
        break :blk try std.fs.path.join(a, &.{ cwd, raw_path });
    };

    var cur: []const u8 = abs_path;
    var resolved: []const u8 = abs_path;
    var found_kind: ?std.Io.File.Kind = null;
    var access_err: ?checks.AccessState = null;
    while (true) {
        if (std.Io.Dir.cwd().statFile(io, cur, .{})) |st| {
            found_kind = st.kind;
            resolved = std.Io.Dir.cwd().realPathFileAlloc(io, cur, a) catch cur;
            break;
        } else |e| switch (e) {
            error.FileNotFound => {
                const parent = std.fs.path.dirname(cur) orelse {
                    access_err = .probe_failed;
                    break;
                };
                if (std.mem.eql(u8, parent, cur)) {
                    access_err = .probe_failed;
                    break;
                }
                cur = parent;
            },
            error.NotDir => {
                access_err = .not_a_directory;
                break;
            },
            error.AccessDenied => {
                access_err = .access_denied;
                break;
            },
            else => {
                access_err = .probe_failed;
                break;
            },
        }
    }
    if (access_err) |ae| return .{ .resolved_path = abs_path, .access = ae };
    if (found_kind != .directory) return .{ .resolved_path = abs_path, .access = .not_a_directory };

    const access_state: checks.AccessState = blk: {
        std.Io.Dir.cwd().access(io, resolved, .{ .read = true, .write = true }) catch |e| switch (e) {
            error.AccessDenied => break :blk .access_denied,
            else => break :blk .probe_failed,
        };
        break :blk .ok;
    };

    var v: VolumeProbe = .{ .resolved_path = abs_path, .access = access_state };
    if (os == .linux) {
        const sf = linuxStatfsResolved(resolved);
        v.fs = sf.fs;
        v.free_bytes = sf.free_bytes;
        v.raw_free_bytes = sf.free_bytes;
        if (mounts.len > 0) {
            const m = try parseMountFs(a, mounts, resolved);
            if (v.fs == .unknown and m.fs != .unknown) v.fs = m.fs;
            if (v.fs == .unknown and m.device.len > 0) v.fs = probeBlockRotational(a, io, m.device);
        }
    } else if (os == .macos) {
        const cap = apfs.probeMacCapacity(a, io, resolved, runProbeCmd, parseDfKb);
        v.raw_free_bytes = cap.raw_free_bytes;
        v.apfs_important_bytes = cap.apfs_important_bytes;
        v.free_bytes = cap.effective_free_bytes;
        if (mac_mounts.len > 0) {
            const m = parseMacMountFs(mac_mounts, resolved);
            v.fs = m.fs;
            if (v.fs == .unknown and m.device.len > 0) {
                if (runProbeCmd(a, io, &.{ "/usr/sbin/diskutil", "info", m.device })) |du| v.fs = parseDiskutilSolidState(du);
            }
        }
    } else if (os == .windows) {
        v.free_bytes = windowsDiskFree(resolved);
        v.raw_free_bytes = v.free_bytes;
    }
    return v;
}

fn probePortAvailable(io: std.Io, port: u16) ?bool {
    if (port == 0) return null;
    const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    var srv = addr.listen(io, .{}) catch |e| switch (e) {
        error.AddressInUse => return false,
        else => return null,
    };
    srv.deinit(io);
    return true;
}

/// Resolves the active doctor backend from OS and probed GPU state.
pub fn resolveBackend(os: checks.OsKind, gpu: checks.GpuInfo) checks.BackendKind {
    if (os == .macos and gpu.metal_device_detected == true and gpu.arch_arm64 == true) return .metal;
    if (gpu.nvidia_smi_found or gpu.cuda_driver_api != null) return .cuda;
    if (gpu.rocm_hip_found) return .rocm;
    if (gpu.vulkan_available) return .vulkan;
    return .none;
}

/// Collects real OS, GPU, grammar, memory, storage, and environment diagnostics with reclaimable lifetime.
pub fn collectLocal(backing: Allocator, io: std.Io, env: ?*const std.process.Environ.Map, opts: ProbeOptions) Allocator.Error!OwnedSnapshot {
    var arena = std.heap.ArenaAllocator.init(backing);
    errdefer arena.deinit();
    const a = arena.allocator();

    const os = currentOs();
    const gpu = probeLocalGpu(a, io, env, os);
    const exe_dir: ?[]const u8 = if (std.process.executablePathAlloc(io, a) catch null) |exe| std.fs.path.dirname(exe) else null;
    const dyld_lib: ?[]const u8 = if (env) |m| m.get("DYLD_LIBRARY_PATH") else null;
    const dyld_fb: ?[]const u8 = if (env) |m| m.get("DYLD_FALLBACK_LIBRARY_PATH") else null;
    const grammar = try grammar_probe.probeGrammarInArena(&arena, io, os, exe_dir, dyld_lib, dyld_fb, verifyDynLibUsable);

    const backend = resolveBackend(os, gpu);
    const unified = (os == .macos and gpu.arch_arm64 == true) or (backend == .cuda and gpu.nvidia_unified_memory);
    var mem: checks.MemoryInfo = .{
        .os = os,
        .total_ram_bytes = std.process.totalSystemMemory() catch null,
        .unified_memory = unified,
        .gpu_backend = backend,
    };
    if (os == .linux) {
        if (readSmallFile(a, io, "/proc/meminfo")) |txt| {
            const parsed = parseMeminfo(txt);
            if (parsed.total_ram_bytes != null) mem.total_ram_bytes = parsed.total_ram_bytes;
            mem.available_ram_bytes = parsed.available_ram_bytes;
            mem.swap_total_bytes = parsed.swap_total_bytes;
            mem.swap_free_bytes = parsed.swap_free_bytes;
        }
    } else if (os == .macos) {
        if (runProbeCmd(a, io, &.{"/usr/bin/vm_stat"})) |vm| mem.available_ram_bytes = parseVmStat(vm);
        if (runProbeCmd(a, io, &.{ "/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb" })) |raw| {
            if (std.fmt.parseInt(u64, std.mem.trim(u8, raw, " \t\r\n"), 10) catch null) |mb| {
                if (mb > 0) mem.vram_total_bytes = mb << 20;
            }
        }
    } else if (comptime builtin.os.tag == .windows) {
        var st: WinApi.MemoryStatusEx = .{};
        if (WinApi.GlobalMemoryStatusEx(&st) != 0) {
            mem.total_ram_bytes = st.total_phys;
            mem.available_ram_bytes = st.avail_phys;
        }
    }
    var env_pairs: std.ArrayList([2][]const u8) = .empty;
    if (env) |m| {
        var it = m.iterator();
        while (it.next()) |ent| try env_pairs.append(a, .{ ent.key_ptr.*, ent.value_ptr.* });
    }
    if (backend == .cuda) {
        if (gpu.nvidia_vram_mib > 0) mem.vram_total_bytes = gpu.nvidia_vram_mib * (1 << 20);
        if (gpu.nvidia_vram_free_mib) |fm| mem.vram_available_bytes = fm * (1 << 20);
    } else if (backend == .rocm) {
        const hip_vis: ?[]const u8 = if (env) |m| m.get("HIP_VISIBLE_DEVICES") else null;
        const rv = probeRocmVram(a, io, hip_vis);
        mem.vram_total_bytes = rv.total;
        mem.vram_available_bytes = rv.avail;
    }
    const pool_total: ?u64 = if (unified) mem.total_ram_bytes else if (backend == .cuda or backend == .rocm) mem.vram_total_bytes else mem.total_ram_bytes;
    const mem_ov = checks.env.memoryOverridesFromPairs(env_pairs.items, os, backend, unified, pool_total);
    mem.memory_cap_bytes = mem_ov.cap_bytes;
    mem.memory_reserve_bytes = mem_ov.reserve_bytes;

    const home: ?[]const u8 = if (env) |m| (if (m.get("HOME")) |h| h else m.get("USERPROFILE")) else null;
    const cache_dir: []const u8 = opts.cache_dir orelse blk: {
        if (env) |m| {
            if (m.get("HF_HUB_CACHE")) |c| if (c.len > 0) break :blk c;
            if (m.get("HF_HOME")) |h| if (h.len > 0) break :blk try std.fs.path.join(a, &.{ h, "hub" });
        }
        if (home) |h| break :blk try std.fs.path.join(a, &.{ h, ".cache", "huggingface", "hub" });
        break :blk "";
    };
    const spill_dir: []const u8 = opts.spill_dir orelse blk: {
        if (home) |h| break :blk try std.fs.path.join(a, &.{ h, ".cache", "tensorfold", "spilled" });
        if (env) |m| {
            if (m.get("TMPDIR")) |t| if (t.len > 0) break :blk t;
            if (m.get("TEMP")) |t| if (t.len > 0) break :blk t;
            if (m.get("TMP")) |t| if (t.len > 0) break :blk t;
        }
        break :blk "";
    };

    const mounts = if (os == .linux) (readSmallFile(a, io, "/proc/mounts") orelse "") else "";
    const mac_mounts = if (os == .macos) (runProbeCmd(a, io, &.{"/sbin/mount"}) orelse "") else "";
    const cache_v = try resolveAndProbeStorageInternal(a, io, os, mounts, mac_mounts, cache_dir);
    const spill_v = try resolveAndProbeStorageInternal(a, io, os, mounts, mac_mounts, spill_dir);

    var env_info: checks.EnvHygieneInfo = .{
        .os = os,
        .backend = backend,
        .port = opts.port,
        .port_available = probePortAvailable(io, opts.port),
    };
    if (env) |m| {
        if (m.get("TENSORFOLD_API_KEY")) |raw_key| {
            env_info.api_key_set = true;
            const res = checks.validateApiKey(raw_key);
            env_info.api_key_valid = res.valid;
            env_info.api_key_issue = res.reason;
        }
        const hp: []const u8 = m.get("HTTP_PROXY") orelse m.get("http_proxy") orelse "";
        const hsp: []const u8 = m.get("HTTPS_PROXY") orelse m.get("https_proxy") orelse "";
        const ap: []const u8 = m.get("ALL_PROXY") orelse m.get("all_proxy") orelse "";
        const np: []const u8 = m.get("NO_PROXY") orelse m.get("no_proxy") orelse "";
        env_info.http_proxy_set = hp.len > 0;
        env_info.https_proxy_set = hsp.len > 0;
        env_info.all_proxy_set = ap.len > 0;
        env_info.no_proxy_value = np;

        env_info.env_issues = try checks.inspectEnvEntries(a, os, backend, unified, pool_total, env_pairs.items);
    }

    return .{
        .arena = arena,
        .snapshot = .{
            .os = os,
            .gpu = gpu,
            .grammar = grammar,
            .memory = mem,
            .storage = .{
                .os = os,
                .cache_dir = cache_v.resolved_path,
                .cache_fs = cache_v.fs,
                .cache_free_bytes = cache_v.free_bytes,
                .cache_raw_free_bytes = cache_v.raw_free_bytes,
                .cache_apfs_important_bytes = cache_v.apfs_important_bytes,
                .cache_access = cache_v.access,
                .spill_dir = spill_v.resolved_path,
                .spill_fs = spill_v.fs,
                .spill_free_bytes = spill_v.free_bytes,
                .spill_raw_free_bytes = spill_v.raw_free_bytes,
                .spill_apfs_important_bytes = spill_v.apfs_important_bytes,
                .spill_access = spill_v.access,
            },
            .env = env_info,
        },
    };
}

test {
    _ = @import("doctor_apfs.zig");
}
