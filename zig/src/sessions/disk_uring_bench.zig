//! Matched before/after reads for sessions/disk.zig: sequential preadAll chunks vs the io_uring batch reader.
//! Random 1 MiB-aligned chunk reads (the readFile ids geometry) from one file, arms alternated A B B A per
//! round, page cache dropped for the file before every arm (POSIX_FADV_DONTNEED), every arm of a round reading
//! the same extents. Usage: mflashkv_disk_bench <file> <reads> <rounds>

const std = @import("std");
const linux = std.os.linux;
const disk_uring = @import("sessions/disk_uring.zig");
const lanes_mod = @import("sessions/lanes.zig");
const block = lanes_mod.block;
const posix = std.posix;

pub fn main(init: std.process.Init) !void {
    const gpa = init.arena.allocator();
    const args = try init.minimal.args.toSlice(gpa);
    if (args.len < 4) return error.InvalidArguments;
    const path = try gpa.dupe(u8, args[1]);
    const pathz = try gpa.allocSentinel(u8, path.len, 0);
    @memcpy(pathz, path);
    const n: usize = try std.fmt.parseInt(usize, args[2], 10);
    const rounds: usize = try std.fmt.parseInt(usize, args[3], 10);
    const io = init.io;
    var dir = std.Io.Dir.cwd();
    const opened = try dir.openFile(io, pathz, .{ .mode = .read_only });
    defer opened.close(io);
    // O_DIRECT when the filesystem allows it (the disk.zig openFile contract); buffers and offsets are aligned.
    var fd: linux.fd_t = opened.handle;
    const rc = linux.open(pathz, .{ .ACCMODE = .RDONLY, .DIRECT = true, .CLOEXEC = true }, 0);
    if (linux.errno(rc) == .SUCCESS) {
        _ = linux.close(fd);
        fd = @intCast(rc);
    }
    var st: linux.Statx = undefined;
    _ = linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true }, &st);
    const size: u64 = st.size;
    const chunk: usize = 1 << 20;
    const nchunks: u64 = @intCast((size + chunk - 1) / chunk);

    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rand = prng.random();

    var mbps_seq: [64]f64 = undefined;
    var mbps_ring: [64]f64 = undefined;
    var seq_n: usize = 0;
    var ring_n: usize = 0;

    const names = [_][]const u8{ "pread seq (before)", "uring batch (after)" };
    var r: usize = 0;
    while (r < rounds) : (r += 1) {
        var order: [2][]const u8 = undefined;
        if (r % 2 == 0) {
            order = .{ names[0], names[1] };
        } else {
            order = .{ names[1], names[0] };
        }
        // both arms of a round read the same extents
        const offs = try gpa.alloc(u64, n);
        defer gpa.free(offs);
        for (offs) |*o| o.* = rand.uintLessThan(u64, nchunks) * chunk;

        for (order) |name| {
            dropCache(pathz);
            const buf = try posix.mmap(null, chunk, linux.PROT{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
            defer posix.munmap(buf);
            const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
            var bytes: u64 = 0;
            if (std.mem.startsWith(u8, name, "pread")) {
                for (offs) |off| {
                    try lanes_mod.preadAll(fd, buf[0..chunk], off);
                    bytes += chunk;
                }
            } else {
                const spans = try gpa.alloc(disk_uring.Span, n);
                defer gpa.free(spans);
                for (offs, 0..) |off, i| spans[i] = .{ .buf = buf, .off = off };
                try disk_uring.readSpans(gpa, fd, spans);
                bytes = chunk * n;
            }
            const dt = std.Io.Clock.awake.now(io).toNanoseconds() - t0;
            const m = bytes / 1_000_000;
            const rate = @as(f64, @floatFromInt(m)) / (@as(f64, @floatFromInt(dt)) / 1e9);
            std.debug.print("{s}: {d} MB in {d:.3} s = {d:.0} MB/s\n", .{ name, m, @as(f64, @floatFromInt(dt)) / 1e9, rate });
            if (name[0] == 'p') {
                mbps_seq[seq_n] = rate;
                seq_n += 1;
            } else {
                mbps_ring[ring_n] = rate;
                ring_n += 1;
            }
        }
    }
    std.debug.print("MEDIAN pread seq (before): {d:.0} MB/s (n={d})\nMEDIAN uring batch (after): {d:.0} MB/s (n={d})\n", .{
        median(mbps_seq[0..seq_n]), seq_n,
        median(mbps_ring[0..ring_n]), ring_n,
    });
}

fn median(v: []f64) f64 {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return v[v.len / 2];
}

fn dropCache(pathz: [*:0]const u8) void {
    const opened_rc = linux.open(pathz, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(opened_rc) != .SUCCESS) return;
    const fd: linux.fd_t = @intCast(opened_rc);
    defer _ = linux.close(fd);
    _ = linux.fadvise(fd, 0, 0, linux.POSIX_FADV.DONTNEED);
}
