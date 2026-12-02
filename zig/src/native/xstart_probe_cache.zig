//! TF_X_PROBE_CACHE: --learn-conversations' identity probe kept in a small file, keyed on code, checkpoint and device.
const std = @import("std");
const linux = std.os.linux;
const cuda = @import("cuda");
const disk_identity = @import("disk_identity.zig");
const file_identity = @import("sys").file_identity;
const Allocator = std.mem.Allocator;

const magic = "TFXPC01\n";
const Record = extern struct { magic: [8]u8, key: [32]u8, hash: u64, rate: f64, check: u64 };
const Mode = enum { off, on, verify };

/// TF_X_PROBE_CACHE: 0 off, 1 use a kept record, verify runs the probe again and compares it with the record.
fn mode() Mode {
    const n = @import("sys").environment.read(u32, "TF_X_PROBE_CACHE", 0) catch 0;
    return switch (n) {
        0 => .off,
        1 => .on,
        else => .verify,
    };
}

fn readAll(a: Allocator, path: [:0]const u8) ![]u8 {
    const rc = linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(rc);
    defer _ = linux.close(fd);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var buf: [65536]u8 = undefined;
    while (true) {
        const n = linux.read(fd, &buf, buf.len);
        if (linux.errno(n) != .SUCCESS) return error.ReadFailed;
        if (n == 0) break;
        try out.appendSlice(a, buf[0..n]);
    }
    return out.toOwnedSlice(a);
}

fn part(h: *std.crypto.hash.sha2.Sha256, bytes: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, bytes.len, .little);
    h.update(&len);
    h.update(bytes);
}

fn lessThan(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.order(u8, x, y) == .lt;
}

fn key(comptime K: type, a: Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8) ![32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    part(&h, "x-start probe cache v1");
    part(&h, @typeName(K));
    file_identity.bind(&h, try file_identity.running(a, io));
    var name_buf: [256]u8 = undefined;
    const dev = try @import("cuda_disk.zig").deviceOf(ctx, &name_buf);
    part(&h, dev.name);
    h.update(std.mem.asBytes(&[_]u64{ dev.capability, dev.driver }));
    try disk_identity.checkpoint(&h, a, io, dir);
    const cmdline = try readAll(a, "/proc/self/cmdline");
    defer a.free(cmdline);
    var args = std.mem.splitScalar(u8, cmdline, 0);
    _ = args.next(); // the program name (a masked argv[0] names the same binary, bound above)
    var drafter: ?[]const u8 = null;
    var prev: []const u8 = "";
    while (args.next()) |arg| {
        part(&h, arg);
        if (std.mem.eql(u8, prev, "--drafter")) drafter = arg;
        prev = arg;
    }
    if (drafter) |d| {
        const path = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{d}, 0);
        defer a.free(path);
        var st: linux.Statx = undefined;
        const mask: linux.STATX = .{ .INO = true, .SIZE = true, .MTIME = true, .CTIME = true };
        if (linux.errno(linux.statx(linux.AT.FDCWD, path, 0, mask, &st)) == .SUCCESS) {
            h.update(std.mem.asBytes(&[_]u64{ st.dev_major, st.dev_minor, st.ino, st.size, @bitCast(st.mtime.sec), st.mtime.nsec, @bitCast(st.ctime.sec), st.ctime.nsec }));
        } else part(&h, "no drafter file");
    }
    const environ = try readAll(a, "/proc/self/environ");
    defer a.free(environ);
    var vars: std.ArrayList([]const u8) = .empty;
    defer vars.deinit(a);
    var it = std.mem.splitScalar(u8, environ, 0);
    while (it.next()) |kv| {
        // this switch and the observation-only ones are left out, so a verify start keys as a use
        const skip = for ([_][]const u8{ "TF_X_PROBE_CACHE", "TF_X_START_LOG=", "TF_X_START_HASH=" }) |q| {
            if (std.mem.startsWith(u8, kv, q)) break true;
        } else false;
        if (skip) continue;
        for ([_][]const u8{ "TF_", "TENSORFOLD_", "CUDA_", "NVIDIA_" }) |prefix| if (std.mem.startsWith(u8, kv, prefix)) {
            try vars.append(a, kv);
            break;
        };
    }
    std.mem.sort([]const u8, vars.items, {}, lessThan);
    for (vars.items) |kv| part(&h, kv);
    return h.finalResult();
}

fn pathOf(a: Allocator, k: [32]u8) ![:0]u8 {
    const environment = @import("sys").environment;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const set = try environment.path("TF_X_PROBE_CACHE_DIR", environment.rawText("TF_X_PROBE_CACHE_DIR"));
    const folder: []const u8 = if (set) |v| v else blk: {
        const home = std.c.getenv("HOME") orelse return error.NoHome;
        break :blk try std.fmt.bufPrint(&buf, "{s}/.cache/tensorfold/x-start-probe", .{std.mem.span(home)});
    };
    return std.fmt.allocPrintSentinel(a, "{s}/{s}.bin", .{ folder, std.fmt.bytesToHex(k, .lower) }, 0);
}

fn checkOf(r: Record) u64 {
    return std.hash.XxHash3.hash(0x7873, std.mem.asBytes(&r)[0..@offsetOf(Record, "check")]);
}

fn load(a: Allocator, path: [:0]const u8, k: [32]u8) ?Record {
    const bytes = readAll(a, path) catch return null;
    defer a.free(bytes);
    if (bytes.len != @sizeOf(Record)) return null;
    var r: Record = undefined;
    @memcpy(std.mem.asBytes(&r), bytes);
    if (!std.mem.eql(u8, &r.magic, magic) or !std.mem.eql(u8, &r.key, &k) or r.check != checkOf(r)) return null;
    if (!(r.rate > 0) or !std.math.isFinite(r.rate)) return null;
    return r;
}

fn save(a: Allocator, path: [:0]const u8, k: [32]u8, hash: u64, rate: f64) void {
    var r: Record = .{ .magic = magic.*, .key = k, .hash = hash, .rate = rate, .check = 0 };
    r.check = checkOf(r);
    const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return;
    var i: usize = 1;
    while (i <= slash) : (i += 1) {
        if (i != slash and path[i] != '/') continue;
        const z = a.dupeSentinel(u8, path[0..i], 0) catch return;
        defer a.free(z);
        _ = linux.mkdir(z, 0o755);
    }
    const tmp = std.fmt.allocPrintSentinel(a, "{s}.tmp.{d}", .{ path, linux.getpid() }, 0) catch return;
    defer a.free(tmp);
    const rc = linux.open(tmp, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
    if (linux.errno(rc) != .SUCCESS) return;
    const fd: linux.fd_t = @intCast(rc);
    const bytes = std.mem.asBytes(&r);
    const n = linux.write(fd, bytes.ptr, bytes.len);
    _ = linux.close(fd);
    if (linux.errno(n) != .SUCCESS or n != bytes.len or linux.errno(linux.rename(tmp, path)) != .SUCCESS) _ = linux.unlink(tmp);
}

/// K.probe, or its kept result (see the file's header).
pub fn probe(comptime K: type, a: Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, backend: anytype, target: anytype) !struct { hash: u64, rate: f64 } {
    const m = mode();
    if (m == .off) {
        const p = try K.probe(a, io, backend, target);
        return .{ .hash = p.hash, .rate = p.rate };
    }
    const k = key(K, a, io, ctx, dir) catch |err| {
        std.log.warn("x-start: probe cache off for this start: {s}", .{@errorName(err)});
        const p = try K.probe(a, io, backend, target);
        return .{ .hash = p.hash, .rate = p.rate };
    };
    const path = pathOf(a, k) catch null;
    defer if (path) |x| a.free(x);
    const kept: ?Record = if (path) |x| load(a, x, k) else null;
    if (m == .on) if (kept) |r| {
        std.log.info("x-start: probe cache hit: hash {x:0>16}, rate {d:.0} tokens/s (probe skipped)", .{ r.hash, r.rate });
        return .{ .hash = r.hash, .rate = r.rate };
    };
    const p = try K.probe(a, io, backend, target);
    if (kept) |r| {
        std.log.info("x-start: probe cache verify: kept hash {x:0>16} {s} fresh {x:0>16}; rate kept {d:.0}, fresh {d:.0}", .{ r.hash, if (r.hash == p.hash) "EQUALS" else "DIFFERS FROM", p.hash, r.rate, p.rate });
    } else std.log.info("x-start: probe cache miss: hash {x:0>16}, rate {d:.0} tokens/s kept for the next start", .{ p.hash, p.rate });
    if (path) |x| save(a, x, k, p.hash, p.rate);
    return .{ .hash = p.hash, .rate = p.rate };
}
