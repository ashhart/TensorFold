//! Request-local PreCogKV BF16 KV/indexer/DeltaNet/PLE splice and exact capture for Flash Next.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const mtl = @import("metal");
const fz = @import("replay.zig");
const Engine = @import("engine.zig").Engine;
const shape_mod = @import("flashnext_memory").shape;

pub const MAGIC: u32 = 0x564b4350; // "PCKV"
pub const VERSION: u32 = 1;

pub const FLAG_DELTANET: u32 = 1 << 0;
pub const FLAG_PLE_CIN: u32 = 1 << 1;
pub const FLAG_MTP: u32 = 1 << 2;
pub const ALL_FLAGS: u32 = FLAG_DELTANET | FLAG_PLE_CIN | FLAG_MTP;

pub const Header = extern struct {
    magic: u32 = MAGIC,
    version: u32 = VERSION,
    begin: u32 = 0,
    cnt_map: u32 = 0,
    n_qsa: u32 = 0,
    flags: u32 = 0,
    layers: u32 = 0,
    full_interval: u32 = 0,
    kv_heads: u32 = 0,
    head_dim: u32 = 0,
    index_kv_dim: u32 = 0,
    wide: u32 = 0,
    cs_row_bytes: u32 = 0,
    so_row_bytes: u32 = 0,
    reserved: [2]u32 = @splat(0),
};

comptime {
    std.debug.assert(@sizeOf(Header) == 64);
}

/// Exact state flags required for a lossless Flash Next splice or capture.
pub fn requiredFlags(has_mtp: bool) u32 {
    return FLAG_DELTANET | FLAG_PLE_CIN | (if (has_mtp) FLAG_MTP else 0);
}

/// Build a shape-bound 64-byte PCKV v1 header for `sh`, `has_mtp`, span `[begin..begin+cnt)`, and `flags`.
pub fn headerFor(sh: shape_mod.Shape, has_mtp: bool, begin: u32, cnt: u32, flags: u32) Header {
    return .{
        .begin = begin,
        .cnt_map = cnt,
        .n_qsa = @intCast(sh.fullLayers() + @intFromBool(has_mtp)),
        .flags = flags,
        .layers = @intCast(sh.layers),
        .full_interval = @intCast(sh.full_interval),
        .kv_heads = @intCast(sh.kv_heads),
        .head_dim = @intCast(sh.head_dim),
        .index_kv_dim = @intCast(sh.index_kv_heads * sh.index_dim),
        .wide = @intCast(sh.wide()),
        .cs_row_bytes = @intCast(sh.csRowBytes()),
        .so_row_bytes = @intCast(sh.soRowBytes()),
    };
}

/// Expected payload bytes after the 64-byte header for shape `sh`, token span `cnt`, and `flags`.
pub fn payloadBytes(sh: shape_mod.Shape, cnt: usize, flags: u32) usize {
    return checkedPayloadBytes(sh, cnt, flags) catch std.math.maxInt(usize);
}

/// Overflow-checked payload byte count after the 64-byte header.
pub fn checkedPayloadBytes(sh: shape_mod.Shape, cnt: usize, flags: u32) !u64 {
    const has_mtp = (flags & FLAG_MTP) != 0;
    const n_qsa: u64 = sh.fullLayers() + @intFromBool(has_mtp);
    const per_tok: u64 = 2 * sh.kv_heads * sh.head_dim * 2 + sh.index_kv_heads * sh.index_dim * 2;
    const layer_bytes = try std.math.mul(u64, @intCast(cnt), per_tok);
    const kv_bytes = try std.math.mul(u64, n_qsa, layer_bytes);
    const dn_per: u64 = @as(u64, sh.csRowBytes()) + @as(u64, sh.soRowBytes());
    const dn_bytes: u64 = if ((flags & FLAG_DELTANET) != 0)
        try std.math.mul(u64, sh.linearLayers(), dn_per)
    else
        0;
    const ple_bytes: u64 = if ((flags & FLAG_PLE_CIN) != 0)
        @as(u64, fz.PLE_TAIL) * @as(u64, sh.wide()) * 2
    else
        0;
    return try std.math.add(u64, try std.math.add(u64, kv_bytes, dn_bytes), ple_bytes);
}

/// True when `name` is a single safe basename with no path separators, NULs, or parent references.
pub fn isSafeBasename(name: []const u8) bool {
    if (name.len == 0 or name.len > 255) return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    if (std.mem.indexOf(u8, name, "..") != null) return false;
    for (name) |c| {
        if (c == '/' or c == '\\' or c == 0) return false;
    }
    return true;
}

/// Validate `flags` for capture against `has_mtp`, returning the exact required bitmask.
pub fn validateCaptureFlags(flags: ?u32, has_mtp: bool) !u32 {
    const req = requiredFlags(has_mtp);
    const eff = flags orelse req;
    if ((eff & ~ALL_FLAGS) != 0) return error.PrecogBadFlags;
    if (eff != req) return error.PrecogInexactFlags;
    return eff;
}

/// Validate header fields, model shape, exact flags, span bounds, and total file size before mutation.
pub fn validateHeader(
    hdr: Header,
    sh: shape_mod.Shape,
    has_mtp: bool,
    prompt_len: usize,
    cap: usize,
    file_size: u64,
) !void {
    if (hdr.magic != MAGIC or hdr.version != VERSION) return error.PrecogBadHeader;
    if (hdr.reserved[0] != 0 or hdr.reserved[1] != 0) return error.PrecogBadHeader;
    if ((hdr.flags & ~ALL_FLAGS) != 0) return error.PrecogBadFlags;
    if (hdr.flags != requiredFlags(has_mtp)) return error.PrecogInexactFlags;

    const expect_qsa: u32 = @intCast(sh.fullLayers() + @intFromBool(has_mtp));
    if (hdr.n_qsa != expect_qsa or
        hdr.layers != sh.layers or
        hdr.full_interval != sh.full_interval or
        hdr.kv_heads != sh.kv_heads or
        hdr.head_dim != sh.head_dim or
        hdr.index_kv_dim != sh.index_kv_heads * sh.index_dim or
        hdr.wide != sh.wide() or
        hdr.cs_row_bytes != sh.csRowBytes() or
        hdr.so_row_bytes != sh.soRowBytes())
    {
        return error.PrecogShapeMismatch;
    }

    const begin: u64 = hdr.begin;
    const cnt: u64 = hdr.cnt_map;
    const end: u64 = begin + cnt;
    if (cnt == 0 or end >= prompt_len or end >= cap) return error.PrecogSpliceBounds;

    const pay = checkedPayloadBytes(sh, @intCast(cnt), hdr.flags) catch return error.PrecogSizeMismatch;
    const expect_size = std.math.add(u64, @sizeOf(Header), pay) catch return error.PrecogSizeMismatch;
    if (file_size != expect_size) return error.PrecogSizeMismatch;
}

fn readFull(fd: platform.c.fd_t, dst: []u8) !void {
    if (comptime builtin.os.tag == .windows) return error.Unsupported;
    var done: usize = 0;
    while (done < dst.len) {
        const chunk = @min(dst.len - done, 1 << 28);
        const n = platform.c.read(fd, dst.ptr + done, chunk);
        if (n < 0 and platform.c.errno(n) == .INTR) continue;
        if (n <= 0) return error.PrecogSpliceRead;
        done += @intCast(n);
    }
}

fn writeFull(fd: platform.c.fd_t, src: []const u8) !void {
    if (comptime builtin.os.tag == .windows) return error.Unsupported;
    var done: usize = 0;
    while (done < src.len) {
        const chunk = @min(src.len - done, 1 << 28);
        const n = platform.c.write(fd, src.ptr + done, chunk);
        if (n < 0 and platform.c.errno(n) == .INTR) continue;
        if (n <= 0) return error.PrecogSpliceWrite;
        done += @intCast(n);
    }
}

fn copyZ(path: []const u8, buf: *[1024]u8) ![:0]const u8 {
    if (path.len == 0 or path.len >= buf.len) return error.PrecogBadPath;
    if (std.mem.indexOfScalar(u8, path, 0) != null) return error.PrecogBadPath;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return buf[0..path.len :0];
}

fn openDir(dir: []const u8) !platform.c.fd_t {
    if (comptime builtin.os.tag == .windows) return error.Unsupported;
    var buf: [1024]u8 = undefined;
    const zdir = try copyZ(dir, &buf);
    var flags: std.posix.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true };
    if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;
    const fd = platform.c.open(zdir, flags, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.PrecogSpliceOpen;
    return fd;
}

fn regularFileSize(fd: platform.c.fd_t) !u64 {
    if (comptime builtin.os.tag == .windows) return error.Unsupported;
    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var sx: linux.Statx = undefined;
        if (platform.c.statx(fd, "", linux.AT.EMPTY_PATH, .{ .TYPE = true, .SIZE = true }, &sx) != 0) {
            return error.PrecogSpliceOpen;
        }
        if (!sx.mask.TYPE or !sx.mask.SIZE or @as(u32, sx.mode) & platform.c.S.IFMT != platform.c.S.IFREG) {
            return error.PrecogNotRegularFile;
        }
        if (sx.size > @as(u64, std.math.maxInt(i64))) return error.PrecogSizeMismatch;
        return sx.size;
    } else {
        var st: platform.c.Stat = undefined;
        if (platform.c.fstat(fd, &st) != 0) return error.PrecogSpliceOpen;
        if (st.mode & platform.c.S.IFMT != platform.c.S.IFREG) return error.PrecogNotRegularFile;
        if (st.size < 0) return error.PrecogSizeMismatch;
        return @intCast(st.size);
    }
}

const OpenedRead = struct { fd: platform.c.fd_t, size: u64 };

fn openRead(dir: []const u8, name: []const u8) !OpenedRead {
    if (comptime builtin.os.tag == .windows) return error.Unsupported;
    if (!isSafeBasename(name)) return error.PrecogBadPath;
    const dirfd = try openDir(dir);
    defer _ = platform.c.close(dirfd);
    var flags: std.posix.O = .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true };
    if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;
    const fd = std.posix.openat(dirfd, name, flags, 0) catch return error.PrecogSpliceOpen;
    errdefer _ = platform.c.close(fd);
    const size = try regularFileSize(fd);
    return .{ .fd = fd, .size = size };
}

fn openWrite(dir: []const u8, name: []const u8) !platform.c.fd_t {
    if (comptime builtin.os.tag == .windows) return error.Unsupported;
    if (!isSafeBasename(name)) return error.PrecogBadPath;
    const dirfd = try openDir(dir);
    defer _ = platform.c.close(dirfd);
    var flags: std.posix.O = .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .NOFOLLOW = true,
        .NONBLOCK = true,
    };
    if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;
    const fd = std.posix.openat(dirfd, name, flags, 0o600) catch return error.PrecogSpliceWrite;
    errdefer _ = platform.c.close(fd);
    _ = try regularFileSize(fd);
    if (platform.c.ftruncate(fd, 0) != 0) return error.PrecogSpliceWrite;
    return fd;
}

/// Read and check the 64-byte PCKV v1 header from regular file `name` inside `dir`.
pub fn readHeader(dir: []const u8, name: []const u8) !Header {
    if (comptime builtin.os.tag == .windows) return error.Unsupported;
    const opened = try openRead(dir, name);
    defer _ = platform.c.close(opened.fd);
    if (opened.size < @sizeOf(Header)) return error.PrecogSizeMismatch;
    var hdr: Header = undefined;
    try readFull(opened.fd, std.mem.asBytes(&hdr));
    if (hdr.magic != MAGIC or hdr.version != VERSION) return error.PrecogBadHeader;
    if (hdr.reserved[0] != 0 or hdr.reserved[1] != 0) return error.PrecogBadHeader;
    if ((hdr.flags & ~ALL_FLAGS) != 0) return error.PrecogBadFlags;
    return hdr;
}

fn copyLayerOut(
    fd: platform.c.fd_t,
    sh: shape_mod.Shape,
    keys: fz.Buf,
    vals: fz.Buf,
    raw: fz.Buf,
    cap: usize,
    begin: usize,
    cnt: usize,
) !void {
    const key_row = sh.head_dim * 2;
    const raw_row = sh.index_kv_heads * sh.index_dim * 2;
    const k_bytes = keys.b.contents();
    const v_bytes = vals.b.contents();
    const r_bytes = raw.b.contents();
    for (0..sh.kv_heads) |hd| {
        const off = keys.off + (hd * cap + begin) * key_row;
        try writeFull(fd, k_bytes[off .. off + cnt * key_row]);
    }
    for (0..sh.kv_heads) |hd| {
        const off = vals.off + (hd * cap + begin) * key_row;
        try writeFull(fd, v_bytes[off .. off + cnt * key_row]);
    }
    const roff = raw.off + begin * raw_row;
    try writeFull(fd, r_bytes[roff .. roff + cnt * raw_row]);
}

fn copyLayerIn(
    fd: platform.c.fd_t,
    sh: shape_mod.Shape,
    keys: fz.Buf,
    vals: fz.Buf,
    raw: fz.Buf,
    cap: usize,
    begin: usize,
    cnt: usize,
) !void {
    const key_row = sh.head_dim * 2;
    const raw_row = sh.index_kv_heads * sh.index_dim * 2;
    const k_bytes = keys.b.contents();
    const v_bytes = vals.b.contents();
    const r_bytes = raw.b.contents();
    for (0..sh.kv_heads) |hd| {
        const off = keys.off + (hd * cap + begin) * key_row;
        try readFull(fd, k_bytes[off .. off + cnt * key_row]);
    }
    for (0..sh.kv_heads) |hd| {
        const off = vals.off + (hd * cap + begin) * key_row;
        try readFull(fd, v_bytes[off .. off + cnt * key_row]);
    }
    const roff = raw.off + begin * raw_row;
    try readFull(fd, r_bytes[roff .. roff + cnt * raw_row]);
}

/// Capture exact native KV, indexer, DeltaNet, PLE, and MTP state for `[begin..begin+cnt)`.
pub fn captureAtMark(
    e: *Engine,
    dir: []const u8,
    name: []const u8,
    begin: usize,
    cnt: usize,
    flags: ?u32,
) !void {
    if (comptime builtin.os.tag == .windows) return error.Unsupported;
    if (e.r.tp != null) return error.PrecogUnsupportedTP;
    const m = e.m;
    const sh = e.r.shape;
    const end = std.math.add(usize, begin, cnt) catch return error.PrecogCaptureRange;
    const passed: ?Engine.Passed = if (e.passed) |ps| (if (ps.at == end) ps else null) else null;
    if (cnt == 0 or (passed == null and m.pos < end)) return error.PrecogCaptureRange;

    const eff_flags = try validateCaptureFlags(flags, m.has_mtp);
    const fd = try openWrite(dir, name);
    defer _ = platform.c.close(fd);

    const hdr = headerFor(sh, m.has_mtp, @intCast(begin), @intCast(cnt), eff_flags);
    try writeFull(fd, std.mem.asBytes(&hdr));

    for (m.activeLayers()) |*L| if (!L.linear) {
        try copyLayerOut(fd, sh, L.keys, L.vals, L.raw, m.cap, begin, cnt);
    };
    if (m.has_mtp) {
        try copyLayerOut(fd, sh, m.mtp.keys, m.mtp.vals, m.mtp.raw, m.cap, begin, cnt);
    }
    const cs_row = sh.csRowBytes();
    const so_row = sh.soRowBytes();
    var li: usize = 0;
    for (m.activeLayers()) |*L| if (L.linear) {
        const cs_buf = if (passed) |ps|
            m.marks.?.cs_at(li, ps.slot)
        else
            fz.Buf{ .b = L.cs[m.state].b, .off = L.cs[m.state].off + m.state_row * cs_row };
        const so_buf = if (passed) |ps|
            m.marks.?.so_at(li, ps.slot)
        else
            fz.Buf{ .b = L.so[m.state].b, .off = L.so[m.state].off + m.state_row * so_row };
        try writeFull(fd, cs_buf.b.contents()[cs_buf.off .. cs_buf.off + cs_row]);
        try writeFull(fd, so_buf.b.contents()[so_buf.off .. so_buf.off + so_row]);
        li += 1;
    };
    const tail = fz.PLE_TAIL * sh.wide() * 2;
    const tbuf = if (passed) |ps| ps.tail else m.ple.cin;
    try writeFull(fd, tbuf.b.contents()[tbuf.off .. tbuf.off + tail]);
    std.log.info(
        "precog capture: wrote {s} begin={d} cnt={d} n_qsa={d} flags=0x{x}",
        .{ name, begin, cnt, hdr.n_qsa, eff_flags },
    );
}

/// Prefill `[cached_from..begin)`, splice exact `[begin..begin+cnt_map)` from `dir/name`, return `end`.
pub fn applySplice(
    e: *Engine,
    prompt: []const u32,
    dir: []const u8,
    name: []const u8,
    cached_from: usize,
) !usize {
    if (comptime builtin.os.tag == .windows) return error.Unsupported;
    if (e.r.tp != null) return error.PrecogUnsupportedTP;
    const opened = try openRead(dir, name);
    defer _ = platform.c.close(opened.fd);
    if (opened.size < @sizeOf(Header)) return error.PrecogSizeMismatch;

    var hdr: Header = undefined;
    try readFull(opened.fd, std.mem.asBytes(&hdr));

    const m = e.m;
    const sh = e.r.shape;
    try validateHeader(hdr, sh, m.has_mtp, prompt.len, m.cap, opened.size);

    const begin: usize = hdr.begin;
    const cnt: usize = hdr.cnt_map;
    const end: usize = begin + cnt;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    e.hostMode();
    errdefer m.reset();

    var at: usize = cached_from;
    if (at > begin or (at > 0 and m.pos != at)) {
        m.reset();
        at = 0;
    } else if (at == 0) {
        m.reset();
    }
    if (at < begin) {
        if (comptime @hasDecl(mtl, "flashnext_recording")) {
            return error.PrecogSpliceBounds;
        } else while (at < begin) {
            const call = e.chunkCall(begin - at);
            const ps = [2]*fz.Prompt{ e.pr, e.pr2 };
            _ = try fz.Prompt.chunkMarked(ps[0..call.parts], m, e.gpa, prompt[at .. at + call.rows], &.{});
            if (m.has_mtp) {
                const segments = @import("../../core/segments.zig");
                for (ps[0..call.parts], 0..) |p, k| {
                    const s = at + segments.start(call.rows, call.parts, k);
                    const n = segments.rows(call.rows, call.parts, k);
                    if (s + n < prompt.len) try p.mtpKeys(m, s, prompt[s + 1 .. s + 1 + n], p.last);
                }
            }
            at += call.rows;
        }
    }

    for (m.activeLayers()) |*L| if (!L.linear) {
        try copyLayerIn(opened.fd, sh, L.keys, L.vals, L.raw, m.cap, begin, cnt);
        L.pooled_n = 0;
    };
    if (m.has_mtp) {
        try copyLayerIn(opened.fd, sh, m.mtp.keys, m.mtp.vals, m.mtp.raw, m.cap, begin, cnt);
        m.mtp.pooled_n = 0;
    }

    const cs_row = sh.csRowBytes();
    const so_row = sh.soRowBytes();
    for (m.activeLayers()) |*L| if (L.linear) {
        try readFull(opened.fd, L.cs[0].b.contents()[L.cs[0].off .. L.cs[0].off + cs_row]);
        try readFull(opened.fd, L.so[0].b.contents()[L.so[0].off .. L.so[0].off + so_row]);
    };
    m.state = 0;
    m.state_row = 0;

    const tail = fz.PLE_TAIL * sh.wide() * 2;
    try readFull(opened.fd, m.ple.cin.b.contents()[m.ple.cin.off .. m.ple.cin.off + tail]);

    var extra: [1]u8 = undefined;
    while (true) {
        const n = platform.c.read(opened.fd, &extra, 1);
        if (n < 0 and platform.c.errno(n) == .INTR) continue;
        if (n != 0) return error.PrecogSizeMismatch;
        break;
    }

    m.pos = end;
    if (end >= 2) {
        m.ple.hist = .{ @intCast(prompt[end - 2]), @intCast(prompt[end - 1]) };
    } else if (end == 1) {
        m.ple.hist = .{ m.ple.eos, @intCast(prompt[0]) };
    } else {
        m.ple.hist = .{ m.ple.eos, m.ple.eos };
    }

    std.log.info(
        "precog splice: applied {s} prefix={d}->{d} spliced={d} end={d} flags=0x{x}",
        .{ name, cached_from, begin, cnt, end, hdr.flags },
    );
    return end;
}

test "precog_splice: payloadBytes matches flashnext_125b and qwen4_35b geometry" {
    const s125 = shape_mod.flashnext_125b;
    const s35 = shape_mod.qwen4_35b;
    try std.testing.expectEqual(@as(usize, 12 * 100 * 2304), payloadBytes(s125, 100, 0));
    try std.testing.expectEqual(@as(usize, 13 * 100 * 2304), payloadBytes(s125, 100, FLAG_MTP));
    try std.testing.expectEqual(@as(usize, 10 * 100 * 2304), payloadBytes(s35, 100, 0));
    const expect = 13 * 64 * 2304 +
        36 * (s125.csRowBytes() + s125.soRowBytes()) +
        fz.PLE_TAIL * s125.wide() * 2;
    try std.testing.expectEqual(expect, payloadBytes(s125, 64, requiredFlags(true)));
}

test "precog_splice: isSafeBasename rejects traversal, separators, and empty names" {
    try std.testing.expect(isSafeBasename("sample.pckv"));
    try std.testing.expect(isSafeBasename("run_01-exact.bin"));
    for ([_][]const u8{ "", ".", "..", "../a", "a/b", "/tmp/a", "a\\b", "foo..bar", "a\x00b" }) |bad| {
        try std.testing.expect(!isSafeBasename(bad));
    }
    const long_name: [256]u8 = @splat('a');
    try std.testing.expect(!isSafeBasename(&long_name));
}

test "precog_splice: validateHeader refuses partial flags, shape mismatch, reserved words, and bad size" {
    const s125 = shape_mod.flashnext_125b;
    const s35 = shape_mod.qwen4_35b;
    const ok_flags = requiredFlags(true);
    const ok = headerFor(s125, true, 16, 64, ok_flags);
    const ok_size = @sizeOf(Header) + payloadBytes(s125, 64, ok_flags);

    try validateHeader(ok, s125, true, 256, 4096, ok_size);
    try std.testing.expectError(error.PrecogSizeMismatch, validateHeader(ok, s125, true, 256, 4096, ok_size - 1));
    try std.testing.expectError(error.PrecogSizeMismatch, validateHeader(ok, s125, true, 256, 4096, ok_size + 1));
    try std.testing.expectError(error.PrecogShapeMismatch, validateHeader(ok, s35, true, 256, 4096, ok_size));
    try std.testing.expectError(error.PrecogSpliceBounds, validateHeader(ok, s125, true, 80, 4096, ok_size));
    try std.testing.expectError(error.PrecogSpliceBounds, validateHeader(ok, s125, true, 256, 80, ok_size));

    // Nonzero reserved words, bad magic/version, unknown flag bits, and partial/inexact flag sets.
    var bad_res = ok;
    bad_res.reserved[1] = 1;
    try std.testing.expectError(error.PrecogBadHeader, validateHeader(bad_res, s125, true, 256, 4096, ok_size));
    var bad_magic = ok;
    bad_magic.magic = 0x12345678;
    try std.testing.expectError(error.PrecogBadHeader, validateHeader(bad_magic, s125, true, 256, 4096, ok_size));
    var bad_flag = ok;
    bad_flag.flags = ok_flags | (1 << 5);
    try std.testing.expectError(error.PrecogBadFlags, validateHeader(bad_flag, s125, true, 256, 4096, ok_size));
    for ([_]u32{ 0, FLAG_DELTANET, FLAG_PLE_CIN, FLAG_DELTANET | FLAG_PLE_CIN, FLAG_MTP }) |partial| {
        var ph = headerFor(s125, true, 16, 64, partial);
        ph.n_qsa = @intCast(s125.fullLayers() + @intFromBool((partial & FLAG_MTP) != 0));
        const psize = @sizeOf(Header) + payloadBytes(s125, 64, partial);
        try std.testing.expectError(error.PrecogInexactFlags, validateHeader(ph, s125, true, 256, 4096, psize));
    }
    try std.testing.expectError(error.PrecogInexactFlags, validateHeader(ok, s125, false, 256, 4096, ok_size));

    // Exact capture flag checks.
    try std.testing.expectEqual(requiredFlags(true), try validateCaptureFlags(null, true));
    try std.testing.expectEqual(requiredFlags(false), try validateCaptureFlags(null, false));
    try std.testing.expectError(error.PrecogInexactFlags, validateCaptureFlags(FLAG_DELTANET, true));
    const all_fl = FLAG_DELTANET | FLAG_PLE_CIN | FLAG_MTP;
    try std.testing.expectError(error.PrecogInexactFlags, validateCaptureFlags(all_fl, false));
    try std.testing.expectError(error.PrecogBadFlags, validateCaptureFlags(0x80, true));
}

test "precog_splice: directory confinement rejects symlinks, FIFOs, and non-regular files without blocking" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const posix_c = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: platform.c.mode_t) c_int;
        extern "c" fn symlink(target: [*:0]const u8, linkpath: [*:0]const u8) c_int;
    };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    // Valid regular file round-trip header read.
    const s125 = shape_mod.flashnext_125b;
    const hdr = headerFor(s125, true, 16, 64, requiredFlags(true));
    {
        const fd = try openWrite(dir, "valid.pckv");
        defer _ = platform.c.close(fd);
        try writeFull(fd, std.mem.asBytes(&hdr));
    }
    const got = try readHeader(dir, "valid.pckv");
    try std.testing.expectEqual(@as(u32, 16), got.begin);
    try std.testing.expectEqual(@as(u32, 64), got.cnt_map);
    try std.testing.expectEqual(@as(u32, 48), got.layers);

    // Path traversal refused before open.
    try std.testing.expectError(error.PrecogBadPath, readHeader(dir, "../valid.pckv"));
    try std.testing.expectError(error.PrecogBadPath, readHeader(dir, "/tmp/valid.pckv"));

    // Symlink refused for both read and write (O_NOFOLLOW).
    var link_buf: [1024]u8 = undefined;
    var tgt_buf: [1024]u8 = undefined;
    const link_z = try std.fmt.bufPrintSentinel(&link_buf, "{s}/sym.pckv", .{dir}, 0);
    const tgt_z = try std.fmt.bufPrintSentinel(&tgt_buf, "{s}/valid.pckv", .{dir}, 0);
    try std.testing.expectEqual(@as(c_int, 0), posix_c.symlink(tgt_z, link_z));
    try std.testing.expectError(error.PrecogSpliceOpen, readHeader(dir, "sym.pckv"));
    try std.testing.expectError(error.PrecogSpliceWrite, openWrite(dir, "sym.pckv"));

    // FIFO refused immediately without blocking (O_NONBLOCK + S_ISREG).
    var fifo_buf: [1024]u8 = undefined;
    const fifo_z = try std.fmt.bufPrintSentinel(&fifo_buf, "{s}/pipe.pckv", .{dir}, 0);
    try std.testing.expectEqual(@as(c_int, 0), posix_c.mkfifo(fifo_z, 0o600));
    try std.testing.expectError(error.PrecogNotRegularFile, readHeader(dir, "pipe.pckv"));
    try std.testing.expectError(error.PrecogSpliceWrite, openWrite(dir, "pipe.pckv"));

    // Directory refused as non-regular file.
    try tmp.dir.createDir(std.testing.io, "subdir", .default_dir);
    try std.testing.expectError(error.PrecogNotRegularFile, readHeader(dir, "subdir"));
}
