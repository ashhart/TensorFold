// Clean-room pure-Zig AMD XDNA / AIE2P NPU discovery and MCDM runtime probe.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");

const is_windows = builtin.os.tag == .windows;
const is_linux = builtin.os.tag == .linux;

pub const AMD_VENDOR_ID: u32 = 0x1022;
pub const DEV_XDNA1_PHOENIX: u32 = 0x1502;
pub const DEV_XDNA2_STRIX: u32 = 0x17F0;
pub const DEV_XDNA2_KRACKAN: u32 = 0x17F1;

pub const WireProtocol = enum {
    unknown,
    direct,
    metadata,
    metadata_compact,

    pub fn label(self: WireProtocol) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .direct => "direct",
            .metadata => "metadata",
            .metadata_compact => "metadata_compact",
        };
    }
};

pub const SiliconProfile = struct {
    arch_name: []const u8,
    cols: u32,
    rows: u32,
    compute_tiles: u32,
    peak_tops: u32,
};

pub const NpuInfo = struct {
    backend: []const u8 = "none",
    arch_name: []const u8 = "Unknown NPU",
    adapter_name: [128]u8 = @splat(0),
    adapter_name_len: usize = 0,
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    sub_vendor_id: u32 = 0,
    sub_system_id: u32 = 0,
    revision_id: u32 = 0,
    luid_low: u32 = 0,
    luid_high: i32 = 0,
    cols: u32 = 0,
    rows: u32 = 0,
    compute_tiles: u32 = 0,
    peak_tops: u32 = 0,
    hardware_kind: u32 = 0,
    protocol: WireProtocol = .unknown,
    shared_kernel_buffers: bool = false,
    compute_only: bool = false,
    device_open_ok: bool = false,

    pub fn adapterLabel(self: *const NpuInfo) []const u8 {
        if (self.adapter_name_len > 0) return self.adapter_name[0..self.adapter_name_len];
        return self.arch_name;
    }
};

pub fn decodeSilicon(vendor_id: u32, device_id: u32) SiliconProfile {
    if (vendor_id == AMD_VENDOR_ID) {
        return switch (device_id) {
            DEV_XDNA2_STRIX => .{
                .arch_name = "AMD XDNA 2 (AIE2P Strix Halo / Strix Point)",
                .cols = 8,
                .rows = 4,
                .compute_tiles = 32,
                .peak_tops = 50,
            },
            DEV_XDNA2_KRACKAN => .{
                .arch_name = "AMD XDNA 2 (AIE2P Krackan)",
                .cols = 8,
                .rows = 4,
                .compute_tiles = 32,
                .peak_tops = 50,
            },
            DEV_XDNA1_PHOENIX => .{
                .arch_name = "AMD XDNA 1 (AIE2 Phoenix / Hawk Point)",
                .cols = 4,
                .rows = 4,
                .compute_tiles = 16,
                .peak_tops = 16,
            },
            else => .{
                .arch_name = "AMD XDNA NPU",
                .cols = 0,
                .rows = 0,
                .compute_tiles = 0,
                .peak_tops = 0,
            },
        };
    }
    return .{
        .arch_name = "MCDM Compute Accelerator",
        .cols = 0,
        .rows = 0,
        .compute_tiles = 0,
        .peak_tops = 0,
    };
}

// Windows WDDM / MCDM thunk ABI structures from d3dkmthk.h (x86_64 layout).
const NTSTATUS = i32;
const D3DKMT_HANDLE = u32;
const STATUS_SUCCESS: NTSTATUS = 0;
const STATUS_BUFFER_TOO_SMALL: NTSTATUS = @bitCast(@as(u32, 0xC0000023));

const KMTQAITYPE_UMDRIVERPRIVATE: u32 = 0;
const KMTQAITYPE_ADAPTERREGISTRYINFO: u32 = 8;
const KMTQAITYPE_ADAPTERTYPE: u32 = 15;
const KMTQAITYPE_PHYSICALADAPTERDEVICEIDS: u32 = 31;

const ADAPTERTYPE_COMPUTE_ONLY_BIT: u32 = @as(u32, 1) << 11;
const ADAPTERTYPE_SOFTWARE_BIT: u32 = @as(u32, 1) << 2;
const ENUM_FILTER_INCLUDE_COMPUTE_ONLY: u64 = 1;

const LUID = extern struct {
    low_part: u32 = 0,
    high_part: i32 = 0,
};

const D3DKMT_ADAPTERINFO = extern struct {
    h_adapter: D3DKMT_HANDLE = 0,
    adapter_luid: LUID = .{},
    num_of_sources: u32 = 0,
    present_move_regions_preferred: i32 = 0,
};

const D3DKMT_ENUMADAPTERS3 = extern struct {
    filter: u64 = 0,
    num_adapters: u32 = 0,
    adapters: ?[*]D3DKMT_ADAPTERINFO = null,
};

const D3DKMT_CLOSEADAPTER = extern struct {
    h_adapter: D3DKMT_HANDLE = 0,
};

const D3DKMT_QUERYADAPTERINFO = extern struct {
    h_adapter: D3DKMT_HANDLE = 0,
    query_type: u32 = 0,
    private_data: ?*anyopaque = null,
    private_data_size: u32 = 0,
};

const D3DKMT_DEVICE_IDS = extern struct {
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    sub_vendor_id: u32 = 0,
    sub_system_id: u32 = 0,
    revision_id: u32 = 0,
    bus_type: u32 = 0,
};

const D3DKMT_QUERY_DEVICE_IDS = extern struct {
    physical_adapter_index: u32 = 0,
    device_ids: D3DKMT_DEVICE_IDS = .{},
};

const D3DKMT_ADAPTERREGISTRYINFO = extern struct {
    adapter_string: [260]u16 = @splat(0),
    bios_string: [260]u16 = @splat(0),
    dac_type: [260]u16 = @splat(0),
    chip_type: [260]u16 = @splat(0),
};

const D3DKMT_CREATEDEVICE = extern struct {
    adapter_handle_or_ptr: usize = 0,
    flags: u32 = 0,
    h_device: D3DKMT_HANDLE = 0,
    command_buffer: ?*anyopaque = null,
    command_buffer_size: u32 = 0,
    allocation_list: ?*anyopaque = null,
    allocation_list_size: u32 = 0,
    patch_location_list: ?*anyopaque = null,
    patch_location_list_size: u32 = 0,
};

const D3DKMT_DESTROYDEVICE = extern struct {
    h_device: D3DKMT_HANDLE = 0,
};

const XdnaPrivateV1 = extern struct {
    reserved: u32 = 0,
    hardware_kind: u32 = 0,
};

const XdnaPrivateV2 = extern struct {
    reserved: u32 = 0,
    hardware_kind: u32 = 0,
    unshared_kernel_buffers: u8 = 0,
    pad: [3]u8 = @splat(0),
};

const PFN_D3DKMTEnumAdapters3 = *const fn (*D3DKMT_ENUMADAPTERS3) callconv(.winapi) NTSTATUS;
const PFN_D3DKMTQueryAdapterInfo = *const fn (*const D3DKMT_QUERYADAPTERINFO) callconv(.winapi) NTSTATUS;
const PFN_D3DKMTCreateDevice = *const fn (*D3DKMT_CREATEDEVICE) callconv(.winapi) NTSTATUS;
const PFN_D3DKMTDestroyDevice = *const fn (*const D3DKMT_DESTROYDEVICE) callconv(.winapi) NTSTATUS;
const PFN_D3DKMTCloseAdapter = *const fn (*const D3DKMT_CLOSEADAPTER) callconv(.winapi) NTSTATUS;

const win_k32 = if (is_windows) struct {
    extern "kernel32" fn CloseHandle(hObject: *anyopaque) callconv(.winapi) i32;
} else struct {};

pub fn closeWin32Handle(handle: *anyopaque) void {
    if (comptime is_windows) {
        _ = win_k32.CloseHandle(handle);
    }
}

fn copyUtf16Ascii(dst: []u8, src: []const u16) usize {
    var n: usize = 0;
    for (src) |ch| {
        if (ch == 0 or n >= dst.len) break;
        dst[n] = if (ch < 128) @intCast(ch) else '?';
        n += 1;
    }
    return n;
}

fn queryPrivateProtocol(
    query_fn: PFN_D3DKMTQueryAdapterInfo,
    h_adapter: D3DKMT_HANDLE,
) struct { protocol: WireProtocol, hardware_kind: u32, shared_kernel_buffers: bool } {
    var v1 = XdnaPrivateV1{};
    const q1 = D3DKMT_QUERYADAPTERINFO{
        .h_adapter = h_adapter,
        .query_type = KMTQAITYPE_UMDRIVERPRIVATE,
        .private_data = @ptrCast(&v1),
        .private_data_size = @sizeOf(XdnaPrivateV1),
    };
    const st1 = query_fn(&q1);
    if (st1 == STATUS_SUCCESS) {
        return .{
            .protocol = if (v1.hardware_kind == 0) .metadata_compact else .metadata,
            .hardware_kind = v1.hardware_kind,
            .shared_kernel_buffers = true,
        };
    }
    if (st1 == STATUS_BUFFER_TOO_SMALL) {
        var v2 = XdnaPrivateV2{};
        const q2 = D3DKMT_QUERYADAPTERINFO{
            .h_adapter = h_adapter,
            .query_type = KMTQAITYPE_UMDRIVERPRIVATE,
            .private_data = @ptrCast(&v2),
            .private_data_size = @sizeOf(XdnaPrivateV2),
        };
        if (query_fn(&q2) == STATUS_SUCCESS and v2.unshared_kernel_buffers <= 1) {
            return .{
                .protocol = .direct,
                .hardware_kind = v2.hardware_kind,
                .shared_kernel_buffers = (v2.unshared_kernel_buffers == 0),
            };
        }
    }
    return .{ .protocol = .unknown, .hardware_kind = 0, .shared_kernel_buffers = false };
}

fn probeWindowsMcdm(a: std.mem.Allocator) ?NpuInfo {
    const gdi = os.Lib.open(&.{"gdi32.dll"}) orelse return null;
    defer gdi.close();

    const enum_fn = gdi.sym(PFN_D3DKMTEnumAdapters3, "D3DKMTEnumAdapters3") orelse return null;
    const query_fn = gdi.sym(PFN_D3DKMTQueryAdapterInfo, "D3DKMTQueryAdapterInfo") orelse return null;
    const create_dev_fn = gdi.sym(PFN_D3DKMTCreateDevice, "D3DKMTCreateDevice") orelse return null;
    const destroy_dev_fn = gdi.sym(PFN_D3DKMTDestroyDevice, "D3DKMTDestroyDevice") orelse return null;
    const close_fn = gdi.sym(PFN_D3DKMTCloseAdapter, "D3DKMTCloseAdapter") orelse return null;

    var req = D3DKMT_ENUMADAPTERS3{
        .filter = ENUM_FILTER_INCLUDE_COMPUTE_ONLY,
        .num_adapters = 0,
        .adapters = null,
    };
    if (enum_fn(&req) != STATUS_SUCCESS or req.num_adapters == 0) return null;

    const list = a.alloc(D3DKMT_ADAPTERINFO, req.num_adapters) catch return null;
    defer a.free(list);
    @memset(list, .{});
    req.adapters = list.ptr;
    if (enum_fn(&req) != STATUS_SUCCESS or req.num_adapters == 0) return null;

    defer {
        for (list[0..req.num_adapters]) |ad| {
            if (ad.h_adapter != 0) {
                const cl = D3DKMT_CLOSEADAPTER{ .h_adapter = ad.h_adapter };
                _ = close_fn(&cl);
            }
        }
    }

    var best: ?NpuInfo = null;
    for (list[0..req.num_adapters]) |ad| {
        if (ad.h_adapter == 0) continue;

        var adapter_type: u32 = 0;
        const q_type = D3DKMT_QUERYADAPTERINFO{
            .h_adapter = ad.h_adapter,
            .query_type = KMTQAITYPE_ADAPTERTYPE,
            .private_data = @ptrCast(&adapter_type),
            .private_data_size = @sizeOf(u32),
        };
        if (query_fn(&q_type) != STATUS_SUCCESS) continue;
        if ((adapter_type & ADAPTERTYPE_COMPUTE_ONLY_BIT) == 0) continue;
        if ((adapter_type & ADAPTERTYPE_SOFTWARE_BIT) != 0) continue;

        var dev_ids = D3DKMT_QUERY_DEVICE_IDS{};
        const q_ids = D3DKMT_QUERYADAPTERINFO{
            .h_adapter = ad.h_adapter,
            .query_type = KMTQAITYPE_PHYSICALADAPTERDEVICEIDS,
            .private_data = @ptrCast(&dev_ids),
            .private_data_size = @sizeOf(D3DKMT_QUERY_DEVICE_IDS),
        };
        const has_ids = (query_fn(&q_ids) == STATUS_SUCCESS);
        const vid = if (has_ids) dev_ids.device_ids.vendor_id else 0;
        const did = if (has_ids) dev_ids.device_ids.device_id else 0;

        const sil = decodeSilicon(vid, did);
        const priv = queryPrivateProtocol(query_fn, ad.h_adapter);

        var info = NpuInfo{
            .backend = "Windows MCDM (gdi32 D3DKMT)",
            .arch_name = sil.arch_name,
            .vendor_id = vid,
            .device_id = did,
            .sub_vendor_id = if (has_ids) dev_ids.device_ids.sub_vendor_id else 0,
            .sub_system_id = if (has_ids) dev_ids.device_ids.sub_system_id else 0,
            .revision_id = if (has_ids) dev_ids.device_ids.revision_id else 0,
            .luid_low = ad.adapter_luid.low_part,
            .luid_high = ad.adapter_luid.high_part,
            .cols = sil.cols,
            .rows = sil.rows,
            .compute_tiles = sil.compute_tiles,
            .peak_tops = sil.peak_tops,
            .hardware_kind = priv.hardware_kind,
            .protocol = priv.protocol,
            .shared_kernel_buffers = priv.shared_kernel_buffers,
            .compute_only = true,
        };

        var reg_info = D3DKMT_ADAPTERREGISTRYINFO{};
        const q_reg = D3DKMT_QUERYADAPTERINFO{
            .h_adapter = ad.h_adapter,
            .query_type = KMTQAITYPE_ADAPTERREGISTRYINFO,
            .private_data = @ptrCast(&reg_info),
            .private_data_size = @sizeOf(D3DKMT_ADAPTERREGISTRYINFO),
        };
        if (query_fn(&q_reg) == STATUS_SUCCESS) {
            info.adapter_name_len = copyUtf16Ascii(&info.adapter_name, &reg_info.adapter_string);
        }

        var cdev = D3DKMT_CREATEDEVICE{
            .adapter_handle_or_ptr = @as(usize, ad.h_adapter),
        };
        if (create_dev_fn(&cdev) == STATUS_SUCCESS and cdev.h_device != 0) {
            info.device_open_ok = true;
            const ddev = D3DKMT_DESTROYDEVICE{ .h_device = cdev.h_device };
            _ = destroy_dev_fn(&ddev);
        }

        if (vid == AMD_VENDOR_ID) return info;
        if (best == null) best = info;
    }
    return best;
}

fn readSysfsHex(a: std.mem.Allocator, path: []const u8) ?u32 {
    const raw = os.readFileAlloc(a, path) catch return null;
    defer a.free(raw);
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    const hex = if (std.mem.startsWith(u8, trimmed, "0x") or std.mem.startsWith(u8, trimmed, "0X"))
        trimmed[2..]
    else
        trimmed;
    return std.fmt.parseInt(u32, hex, 16) catch null;
}

fn probeLinuxAccel(a: std.mem.Allocator) ?NpuInfo {
    var pbuf: [128]u8 = undefined;
    for (0..8) |idx| {
        const vpath = std.fmt.bufPrint(&pbuf, "/sys/class/accel/accel{d}/device/vendor", .{idx}) catch continue;
        const vid = readSysfsHex(a, vpath) orelse continue;
        if (vid != AMD_VENDOR_ID) continue;
        const dpath = std.fmt.bufPrint(&pbuf, "/sys/class/accel/accel{d}/device/device", .{idx}) catch continue;
        const did = readSysfsHex(a, dpath) orelse 0;
        const sil = decodeSilicon(vid, did);
        return .{
            .backend = "Linux DRM accel (amdxdna)",
            .arch_name = sil.arch_name,
            .vendor_id = vid,
            .device_id = did,
            .cols = sil.cols,
            .rows = sil.rows,
            .compute_tiles = sil.compute_tiles,
            .peak_tops = sil.peak_tops,
            .protocol = .direct,
            .shared_kernel_buffers = true,
            .compute_only = true,
            .device_open_ok = true,
        };
    }
    return null;
}

pub fn probe(a: std.mem.Allocator) ?NpuInfo {
    if (comptime is_windows) return probeWindowsMcdm(a);
    if (comptime is_linux) return probeLinuxAccel(a);
    return null;
}

test "xdna npu mcdm struct layouts and silicon decoder" {
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(LUID));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(D3DKMT_ADAPTERINFO));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(D3DKMT_CLOSEADAPTER));
    try std.testing.expectEqual(@as(usize, 28), @sizeOf(D3DKMT_QUERY_DEVICE_IDS));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(XdnaPrivateV1));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(XdnaPrivateV2));
    if (@sizeOf(usize) == 8) {
        try std.testing.expectEqual(@as(usize, 24), @sizeOf(D3DKMT_ENUMADAPTERS3));
        try std.testing.expectEqual(@as(usize, 24), @sizeOf(D3DKMT_QUERYADAPTERINFO));
        try std.testing.expectEqual(@as(usize, 64), @sizeOf(D3DKMT_CREATEDEVICE));
    }

    const strix = decodeSilicon(AMD_VENDOR_ID, DEV_XDNA2_STRIX);
    try std.testing.expectEqual(@as(u32, 8), strix.cols);
    try std.testing.expectEqual(@as(u32, 4), strix.rows);
    try std.testing.expectEqual(@as(u32, 32), strix.compute_tiles);
    try std.testing.expectEqual(@as(u32, 50), strix.peak_tops);

    const phx = decodeSilicon(AMD_VENDOR_ID, DEV_XDNA1_PHOENIX);
    try std.testing.expectEqual(@as(u32, 16), phx.compute_tiles);
    try std.testing.expectEqual(@as(u32, 16), phx.peak_tops);
}
