//! Mapped host-RAM backing and fail-fast kernel admission probe for Flash Next HIP `kv=host`.
const std = @import("std");
const hip = @import("hip");
const cache = @import("cache.zig");

/// Vector alignment required by Flash Next sparse KV and indexer kernels on mapped device pointers.
pub const min_align: usize = 16;
/// One OS page used by the startup fail-fast kernel probe before loading weights.
pub const probe_bytes: usize = 4096;

/// Owned mapped host memory and its validated `hipHostGetDevicePointer` device-accessible address.
pub const Storage = struct {
    host: hip.HostBuffer,
    dev: u64,

    /// Allocates mapped host bytes, translates via `hipHostGetDevicePointer`, and probes GPU kernel R/W access.
    pub fn init(d: *const hip.Runtime, l: *const hip.Launcher, stream: hip.Stream, bytes: usize) hip.Error!Storage {
        if (bytes == 0 or bytes % min_align != 0) return error.Invalid;
        var host = try hip.HostBuffer.allocMapped(d, bytes);
        errdefer host.free();
        const dev = host.device() catch |err| {
            std.debug.print("[tensorfold] {s} ({s})\n", .{ hip.mapped_host.kv_host_refusal, @errorName(err) });
            return error.MappedHostProbeFailed;
        };
        if (dev == 0 or dev % min_align != 0) {
            std.debug.print("[tensorfold] {s} (misaligned device pointer)\n", .{hip.mapped_host.kv_host_refusal});
            return error.MappedHostProbeFailed;
        }
        hip.mapped_host.probeKernel(host, l, stream) catch |err| {
            std.debug.print("[tensorfold] {s} ({s})\n", .{ hip.mapped_host.kv_host_refusal, @errorName(err) });
            return error.MappedHostProbeFailed;
        };
        @memset(host.bytes, 0);
        return .{ .host = host, .dev = dev };
    }

    /// Zeros the mapped host sparse KV arena on the CPU after the stream has synchronized.
    pub fn reset(s: *Storage) void {
        @memset(s.host.bytes, 0);
    }

    pub fn deinit(s: *Storage) void {
        s.host.free();
        s.* = undefined;
    }
};

/// Fail-fast admission probe run before weight loading when `kv=host` is requested.
pub fn admit(d: *const hip.Runtime, l: *const hip.Launcher, stream: hip.Stream) hip.Error!void {
    var probed = try Storage.init(d, l, stream, probe_bytes);
    probed.deinit();
}

/// Device VRAM bytes required for an MTP head cache under `kv_mode`.
pub fn headBytes(kv_mode: hip.Policy.Kv, hl: cache.Layout) usize {
    const main = if (kv_mode == .host) @max(hl.restBytes(), 4) else hl.bytes();
    return main + hl.cinBytes() + 4;
}

/// Whether weights, scratch, and non-sparse stream state fit in device VRAM when sparse KV lives on host.
pub fn fitsVram(room: u64, weights: u64, scratch: u64, stream: u64) bool {
    const need = weights +| scratch +| stream;
    return need <= room;
}
