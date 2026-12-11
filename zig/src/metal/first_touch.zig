//! Host-fenced first-touch page residency for mmapped weights before Metal GPU command buffers read them.
const std = @import("std");
const builtin = @import("builtin");

pub const default_chunk_bytes: usize = 16 * 1024 * 1024;
pub const default_slow_mb_per_sec: f64 = 150.0;
pub const default_min_measure_bytes: usize = 1024 * 1024;

/// Optional cancellation probe polled before each chunk and page stride during a first-touch walk.
pub const Cancel = struct {
    ctx: *anyopaque,
    cancelled: *const fn (ctx: *anyopaque) bool,

    pub fn isCancelled(self: Cancel) bool {
        return self.cancelled(self.ctx);
    }
};

/// Tuning knobs for bounded-chunk madvise and volatile page-stride residency warming.
pub const Options = struct {
    chunk_bytes: usize = default_chunk_bytes,
    slow_mb_per_sec: f64 = default_slow_mb_per_sec,
    min_measure_bytes: usize = default_min_measure_bytes,
    label: []const u8 = "weights",
    cancel: ?Cancel = null,
};

/// Telemetry returned by a host-fenced first-touch residency pass.
pub const Report = struct {
    bytes_touched: usize = 0,
    pages_touched: usize = 0,
    chunks_advised: usize = 0,
    elapsed_ns: u64 = 0,
    mb_per_sec: f64 = 0,
    cancelled: bool = false,
    slow_disk: bool = false,
    fenced: bool = false,
    checksum: u8 = 0,
};

/// Cross-platform POSIX host operations for page-stride weight residency on macOS and Linux.
pub const PosixOps = struct {
    pub fn pageSize() usize {
        return std.heap.pageSize();
    }

    pub fn adviseWillNeed(ptr: [*]const u8, len: usize) void {
        if (comptime builtin.os.tag == .windows) return;
        if (len == 0) return;
        const page = pageSize();
        const start = @intFromPtr(ptr) & ~(page - 1);
        const end = std.mem.alignForward(usize, @intFromPtr(ptr) + len, page);
        _ = std.c.madvise(@ptrFromInt(start), end - start, std.c.MADV.WILLNEED);
    }

    pub fn touchByte(ptr: *const volatile u8) u8 {
        return ptr.*;
    }

    var fence_word: std.atomic.Value(u32) = .init(0);

    pub fn fence() void {
        _ = fence_word.fetchAdd(1, .seq_cst);
    }

    pub fn monotonicNs() u64 {
        if (comptime builtin.os.tag == .windows) return 0;
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
    }

    pub fn warnSlowDisk(label: []const u8, bytes_touched: usize, mb_per_sec: f64, threshold_mb_per_sec: f64) void {
        std.log.warn(
            "{s}: slow weight first-touch ({d:.1} MB/s < {d:.1} MB/s over {d} B); storage may bottleneck load",
            .{ label, mb_per_sec, threshold_mb_per_sec, bytes_touched },
        );
    }
};

/// Parameterized host-fenced first-touch walker over a read-only weight byte slice.
pub fn FirstTouch(comptime Ops: type) type {
    return struct {
        /// Keep bytes mapped until return; cancellation polls between page faults and cannot interrupt blocked I/O.
        pub fn touch(bytes: []const u8, opts: Options) Report {
            if (bytes.len == 0) return .{};
            const raw_page = Ops.pageSize();
            const page = if (raw_page == 0) 4096 else raw_page;
            const raw_chunk = if (opts.chunk_bytes == 0) default_chunk_bytes else opts.chunk_bytes;
            const chunk_step = ((@max(raw_chunk, page) + page - 1) / page) * page;
            const t0 = Ops.monotonicNs();
            var report: Report = .{};
            var checksum: u8 = 0;
            const base = @intFromPtr(bytes.ptr);
            var chunk_start: usize = 0;
            while (chunk_start < bytes.len) {
                if (opts.cancel) |c| if (c.isCancelled()) {
                    report.cancelled = true;
                    break;
                };
                const rem = (base + chunk_start) % page;
                const chunk_cap = chunk_step - rem;
                const chunk_end = chunk_start + @min(chunk_cap, bytes.len - chunk_start);
                Ops.adviseWillNeed(bytes.ptr + chunk_start, chunk_end - chunk_start);
                report.chunks_advised += 1;
                var off = chunk_start;
                while (off < chunk_end) {
                    if (opts.cancel) |c| if (c.isCancelled()) {
                        report.cancelled = true;
                        break;
                    };
                    const vptr: *const volatile u8 = @ptrCast(bytes.ptr + off);
                    checksum ^= Ops.touchByte(vptr);
                    report.pages_touched += 1;
                    const step = if (off == chunk_start and rem != 0) page - rem else page;
                    const page_end = off + @min(step, chunk_end - off);
                    report.bytes_touched += page_end - off;
                    if (page_end >= chunk_end) break;
                    off = page_end;
                }
                if (report.cancelled) break;
                chunk_start = chunk_end;
            }
            if (report.pages_touched > 0) {
                Ops.fence();
                report.fenced = true;
            }
            std.mem.doNotOptimizeAway(checksum);
            report.checksum = checksum;
            const t1 = Ops.monotonicNs();
            report.elapsed_ns = t1 -| t0;
            if (report.elapsed_ns > 0 and report.bytes_touched > 0) {
                const bytes_f: f64 = @floatFromInt(report.bytes_touched);
                const ns_f: f64 = @floatFromInt(report.elapsed_ns);
                report.mb_per_sec = (bytes_f * 1000.0) / ns_f;
                const slow = report.bytes_touched >= opts.min_measure_bytes and
                    opts.slow_mb_per_sec > 0 and
                    report.mb_per_sec < opts.slow_mb_per_sec;
                if (!report.cancelled and slow) {
                    report.slow_disk = true;
                    Ops.warnSlowDisk(opts.label, report.bytes_touched, report.mb_per_sec, opts.slow_mb_per_sec);
                }
            }
            return report;
        }
    };
}

pub const Host = FirstTouch(PosixOps);

/// Convenience entry point for host-fenced first-touch weight residency on the active OS.
pub fn touch(bytes: []const u8, opts: Options) Report {
    return Host.touch(bytes, opts);
}
