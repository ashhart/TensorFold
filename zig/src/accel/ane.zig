//! The Neural Engine on Linux through the omarchy-ane driver's ABI-2 accel surface:
//! /dev/accel/accelN, BO_INIT/BO_FREE buffers, PROG_LOAD/PROC_CREATE/EXEC programs,
//! and the owner-voluntary PROG_RELEASE on close so multi-model sessions never pin
//! the firmware's 250-slot program table. The macOS counterpart is zig/src/metal/ane.zig.
const std = @import("std");
const ane_format = @import("ane_format.zig");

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

// ---- ABI-2 uapi (ane/src/uapi/drm/ane_accel.h) ----

const DRM_COMMAND_BASE = 0x40;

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
const DRM_DIR_NR_BITS = 2;
const IOC_WRITE = 1;
const IOC_READ = 2;

fn iowr(nr: usize, size: usize) usize {
    const dir = (IOC_WRITE | IOC_READ) << @intCast(DRM_DIR_NR_BITS + DRM_NR_BITS + DRM_TYPE_BITS + DRM_SIZE_BITS);
    const typ = @as(usize, DRM_IOCTL_BASE) << @intCast(DRM_NR_BITS + DRM_SIZE_BITS);
    return dir | typ | @as(usize, nr) << @intCast(DRM_SIZE_BITS) | size;
}

const DRM_IOCTL_VERSION = iowr(0x00, @sizeOf(DrmVersion));

const DrmVersion = extern struct {
    version_major: i32,
    version_minor: i32,
    version_patchlevel: i32,
    name_len: i32,
    name: usize,
    date_len: i32,
    date: usize,
    desc_len: i32,
    desc: usize,
};

const DrmAneBoInit = extern struct {
    size: u64,
    handle: u32,
    pad: u32,
    offset: u64,
};

const DrmAneBoFree = extern struct {
    handle: u32,
    pad: u32,
};

const DrmAneSection = extern struct {
    id: u32,
    bo_handle: u32,
    size: u64,
    offset: u64,
};

const DrmAneGenericBind = extern struct {
    buffer_id: u32,
    bo_handle: u32,
    type: u32,
    pad: u32,
    size: u64,
};

const max_load_secs = 8;
const max_binds = 16;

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

const DrmAneProcCreate = extern struct {
    prog_id: u32,
    pad: u32,
    proc_id_out: u32,
    pad2: u32,
};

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

const DrmAneProgRelease = extern struct {
    prog_id: u32,
    pad: u32,
    held_out: u32,
    pad2: u32,
};

const abi_major = 2; // ANE_ABI_M2_MAJOR

fn ioctl(fd: std.posix.fd_t, request: usize, arg: ?*anyopaque) !void {
    const rc = linux.ioctl(fd, @truncate(request), @intFromPtr(arg));
    switch (linux.errno(rc)) {
        .SUCCESS => {},
        .INVAL => return Error.Program,
        .NODEV, .NXIO => return Error.NoNeuralEngine,
        .TIMEDOUT => return Error.Exec,
        else => return Error.Device,
    }
}

/// One open accel node. Enumerate with `devices`; an M6-style dual-ANE board
/// shows two minors and each Device binds one independently.
pub const Device = struct {
    fd: std.posix.fd_t,
    path: [:0]const u8,

    const node_prefix = "/dev/accel/accel";

    /// Opens every present accel node whose driver reports ABI major 2, ascending minor.
    pub fn devices(gpa: std.mem.Allocator) Error![]Device {
        var list: std.ArrayList(Device) = .empty;
        errdefer list.deinit(gpa);
        var minor: u8 = 0;
        while (minor < 16) : (minor += 1) {
            const path = try std.fmt.allocPrintSentinel(gpa, node_prefix ++ "{d}", .{minor}, 0);
            defer gpa.free(path);
            const rc = linux.open(path, .{ .ACCMODE = .RDWR }, 0);
            if (@as(isize, @bitCast(rc)) < 0) continue;
            const fd: std.posix.fd_t = @intCast(rc);
            var v = DrmVersion{
                .version_major = 0,
                .version_minor = 0,
                .version_patchlevel = 0,
                .name_len = 0,
                .name = 0,
                .date_len = 0,
                .date = 0,
                .desc_len = 0,
                .desc = 0,
            };
            ioctl(fd, DRM_IOCTL_VERSION, &v) catch {
                _ = linux.close(fd);
                continue;
            };
            if (v.version_major != abi_major) {
                _ = linux.close(fd);
                continue;
            }
            try list.append(gpa, .{ .fd = fd, .path = path });
        }
        if (list.items.len == 0) return Error.NoNeuralEngine;
        return list.toOwnedSlice(gpa);
    }

    pub fn deinit(d: Device) void {
        _ = linux.close(d.fd);
    }

    /// The firmware program-table slot this binding releases on deinit, if it
    /// loaded one. The driver unloads at the last reference; see #638.
    pub fn init(gpa: std.mem.Allocator, minor: u8) Error!Device {
        const path = try std.fmt.allocPrintSentinel(gpa, node_prefix ++ "{d}", .{minor}, 0);
        errdefer gpa.free(path);
        const rc = linux.open(path, .{ .ACCMODE = .RDWR }, 0);
        if (@as(isize, @bitCast(rc)) < 0) return Error.NoNeuralEngine;
        const fd: std.posix.fd_t = @intCast(rc);
        var v = std.mem.zeroes(DrmVersion);
        ioctl(fd, DRM_IOCTL_VERSION, &v) catch {
            _ = linux.close(fd);
            return Error.NoNeuralEngine;
        };
        if (v.version_major != abi_major) {
            _ = linux.close(fd);
            return Error.Version;
        }
        return .{ .fd = fd, .path = path };
    }
};

/// A device-backed tensor: an ioctl BO mapped read-write. The macOS Surface
/// counterpart wraps an IOSurface; here the driver BO is the shared pages.
pub const Buffer = struct {
    device: *const Device,
    handle: u32,
    map: []align(std.heap.page_size_min) u8,

    pub fn init(device: *const Device, bytes: usize) Error!Buffer {
        var args = DrmAneBoInit{ .size = bytes, .handle = 0, .pad = 0, .offset = 0 };
        ioctl(device.fd, iowr(DRM_ANE_BO_INIT, @sizeOf(DrmAneBoInit)), &args) catch return Error.Buffer;
        const page = std.heap.pageSize();
        const map_len = std.mem.alignForward(usize, bytes, page);
        const map = std.posix.mmap(null, map_len, std.posix.PROT.READ | std.posix.PROT.WRITE, .{ .TYPE = .SHARED }, device.fd, @intCast(args.offset)) catch return Error.Buffer;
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
        ioctl(b.device.fd, iowr(DRM_ANE_BO_FREE, @sizeOf(DrmAneBoFree)), &args) catch {};
    }
};

/// A loaded program: sections resident in the firmware, one process attached.
/// deinit releases the binding's reference through DRM_ANE_PROG_RELEASE.
pub const Program = struct {
    device: *const Device,
    prog_id: u32,
    proc_id: u32,

    /// Loads `model`'s sections (deduplicated by the driver on the digest) and
    /// creates its process. Weight bytes are copied into section BOs first, so
    /// caller-owned storage is free to move afterwards.
    pub fn init(gpa: std.mem.Allocator, device: *const Device, model: *const ane_format.Model) Error!Program {
        var secs: [max_load_secs]DrmAneSection = undefined;
        var sec_bos: [max_load_secs]Buffer = undefined;
        var n_secs: usize = 0;
        defer for (0..n_secs) |i| sec_bos[i].deinit();
        if (model.sections.len == 0 or model.sections.len > max_load_secs) return Error.Program;
        for (model.sections) |s| {
            sec_bos[n_secs] = try Buffer.init(device, s.bytes.len);
            @memcpy(sec_bos[n_secs].map, s.bytes);
            secs[n_secs] = .{
                .id = s.id,
                .bo_handle = sec_bos[n_secs].handle,
                .size = s.bytes.len,
                .offset = 0,
            };
            n_secs += 1;
        }
        var binds: [max_binds]DrmAneGenericBind = undefined;
        if (model.io.len > max_binds) return Error.Program;
        for (model.io, 0..) |io, i| {
            binds[i] = .{
                .buffer_id = io.buffer_id,
                .bo_handle = 0, // the driver ignores binds on ABI 2; the LOAD record carries iova+size
                .type = switch (io.kind) {
                    .input => 0,
                    .output => 1,
                    .scratch => 0,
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
        // The digest lookup first: a resident program keeps its identity and
        // the reload costs one PROC_CREATE instead of a full section copy.
        const d = try ane_format.digest(gpa, model.sections);
        var lookup = DrmAneProgLookup{
            .digest_ptr = @intFromPtr(&d),
            .digest_len = 32,
            .pad = 0,
            .found_out = 0,
            .prog_id_out = 0,
        };
        ioctl(device.fd, iowr(DRM_ANE_PROG_LOOKUP, @sizeOf(DrmAneProgLookup)), &lookup) catch {};
        if (lookup.found_out == 1) {
            load.prog_id_out = lookup.prog_id_out;
        } else {
            ioctl(device.fd, iowr(DRM_ANE_PROG_LOAD, @sizeOf(DrmAneProgLoad)), &load) catch return Error.Program;
        }
        const prog_id = load.prog_id_out;
        var create = DrmAneProcCreate{ .prog_id = prog_id, .pad = 0, .proc_id_out = 0, .pad2 = 0 };
        ioctl(device.fd, iowr(DRM_ANE_PROC_CREATE, @sizeOf(DrmAneProcCreate)), &create) catch return Error.Process;
        return .{ .device = device, .prog_id = prog_id, .proc_id = create.proc_id_out };
    }

    pub fn deinit(p: *const Program) void {
        var rel = DrmAneProgRelease{ .prog_id = p.prog_id, .pad = 0, .held_out = 0, .pad2 = 0 };
        ioctl(p.device.fd, iowr(DRM_ANE_PROG_RELEASE, @sizeOf(DrmAneProgRelease)), &rel) catch {};
    }

    /// Builds the exec_io list for `buffers` in the model's io order and runs
    /// the program once; returns after the firmware has written every output.
    pub fn run(p: *const Program, buffers: []const *const Buffer, model: *const ane_format.Model) Error!void {
        if (buffers.len != model.io.len or buffers.len > max_binds) return Error.Exec;
        var ios: [max_binds]DrmAneExecIo = undefined;
        for (model.io, 0..) |io, i| {
            ios[i] = .{
                .buffer_id = io.buffer_id,
                .bo_handle = buffers[i].handle,
                .type = switch (io.kind) {
                    .input => 0,
                    .output => 1,
                    .scratch => 0,
                },
                .flags = 0,
                .dma = 0, // the in-tree header reserves dma; nonzero is refused
                .size = io.size,
            };
        }
        var args = DrmAneExec{
            .prog_id = p.prog_id,
            .proc_id = p.proc_id,
            .priority = 0,
            .timeout_ms = 5000,
            .count = @intCast(buffers.len),
            .pad = 0,
            .io_ptr = @intFromPtr(&ios),
        };
        ioctl(p.device.fd, iowr(DRM_ANE_EXEC, @sizeOf(DrmAneExec)), &args) catch return Error.Exec;
    }
};

test "digest matches the driver framing over ascending sections" {
    const a = std.testing.allocator;
    var one = [_]u8{ 1, 2, 3 };
    var two = [_]u8{ 9, 8 };
    var sections = [_]ane_format.Section{
        .{ .id = 2, .bytes = &two },
        .{ .id = 1, .bytes = &one },
    };
    const d = try ane_format.digest(a, &sections);
    // The driver (ane_t6021_rtclient_main.c) hashes {u64 id, u64 size, bytes}
    // per section, in the caller's order; digest() sorts ascending id first.
    var want: [32]u8 = undefined;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var hdr: [16]u8 = undefined;
    std.mem.writeInt(u64, hdr[0..8], 1, .little);
    std.mem.writeInt(u64, hdr[8..16], 3, .little);
    h.update(&hdr);
    h.update(&one);
    std.mem.writeInt(u64, hdr[0..8], 2, .little);
    std.mem.writeInt(u64, hdr[8..16], 2, .little);
    h.update(&hdr);
    h.update(&two);
    h.final(&want);
    try std.testing.expectEqualSlices(u8, &want, &d);
}

test "device enumeration opens ABI-2 nodes or reports none" {
    const rc = linux.open("/dev/accel/accel0", .{ .ACCMODE = .RDONLY }, 0);
    const has_node = @as(isize, @bitCast(rc)) >= 0;
    if (has_node) _ = linux.close(@intCast(rc));
    const a = std.testing.allocator;
    if (Device.devices(a)) |devs| {
        defer a.free(devs);
        try std.testing.expect(devs.len >= 1);
        for (devs) |d| d.deinit();
    } else |err| {
        // No accel nodes at all, or only non-ABI-2 ones: an ABI-1 t8103
        // driver reports major 1 and is correctly filtered out.
        try std.testing.expectEqual(Error.NoNeuralEngine, err);
    }
}
