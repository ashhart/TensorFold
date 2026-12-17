const std = @import("std");

pub const Vendor = enum { nvidia, amd, apple, intel, other };
pub const FabricKind = enum { nvlink, pcie_p2p, thunderbolt5, usb4, roce_rdma, ethernet };

pub const DeviceNode = struct {
    device_id: u32,
    vendor: Vendor,
    free_vram_bytes: u64,
    mem_bw_gbps: u32,
    compute_tflops: u32,
    exactness_seal: [32]u8,
    pcie_relaxed_ordering: bool,
};

// Links are undirected; parallel edges are refused so input order never chooses a transport.
pub const FabricLink = struct {
    from_device_id: u32,
    to_device_id: u32,
    kind: FabricKind,
    bw_gbps: u32,
    rtt_us: u32,
};

pub const Error = error{
    EmptyCluster,
    TooManyDevices,
    DuplicateDeviceId,
    InvalidDeviceMemory,
    ExactnessSealMismatch,
    InvalidFabricLink,
    DuplicateFabricLink,
    DisconnectedTopology,
    ArithmeticOverflow,
};

pub fn validate(devices: []const DeviceNode, links: []const FabricLink) Error!void {
    if (devices.len == 0) return error.EmptyCluster;
    if (devices.len > std.math.maxInt(u32)) return error.TooManyDevices;
    for (devices) |device| {
        if (device.free_vram_bytes == 0 or device.mem_bw_gbps == 0) return error.InvalidDeviceMemory;
    }
    for (devices, 0..) |device, i| {
        for (devices[0..i]) |previous| {
            if (previous.device_id == device.device_id) return error.DuplicateDeviceId;
        }
    }
    for (devices) |device| {
        if (!std.mem.eql(u8, &device.exactness_seal, &devices[0].exactness_seal))
            return error.ExactnessSealMismatch;
    }
    for (links) |link| {
        if (link.from_device_id == link.to_device_id or link.bw_gbps == 0 or
            !contains(devices, link.from_device_id) or !contains(devices, link.to_device_id))
            return error.InvalidFabricLink;
    }
    for (links, 0..) |link, i| {
        for (links[0..i]) |previous| {
            if (samePair(link, previous.from_device_id, previous.to_device_id))
                return error.DuplicateFabricLink;
        }
    }
}

pub fn canonical(allocator: std.mem.Allocator, devices: []const DeviceNode) ![]DeviceNode {
    const sorted = try allocator.dupe(DeviceNode, devices);
    std.mem.sort(DeviceNode, sorted, {}, lessThan);
    return sorted;
}

pub fn usableBytes(device: DeviceNode, headroom_bps: u16) Error!u64 {
    if (headroom_bps > 10000) return error.InvalidDeviceMemory;
    return @intCast(@as(u128, device.free_vram_bytes) * (10000 - @as(u128, headroom_bps)) / 10000);
}

pub fn findLink(links: []const FabricLink, a: u32, b: u32) ?FabricLink {
    for (links) |link| {
        if (samePair(link, a, b)) return link;
    }
    return null;
}

fn samePair(link: FabricLink, a: u32, b: u32) bool {
    return (link.from_device_id == a and link.to_device_id == b) or
        (link.from_device_id == b and link.to_device_id == a);
}

fn contains(devices: []const DeviceNode, id: u32) bool {
    for (devices) |device| {
        if (device.device_id == id) return true;
    }
    return false;
}

fn lessThan(_: void, a: DeviceNode, b: DeviceNode) bool {
    return a.device_id < b.device_id;
}
