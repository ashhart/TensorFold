//! Request-local PreCogKV BF16 KV/indexer/DeltaNet/PLE splice and native capture for Flash Next.
const std = @import("std");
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

pub const Header = extern struct {
    magic: u32 = MAGIC,
    version: u32 = VERSION,
    begin: u32 = 0,
    cnt_map: u32 = 0,
    n_qsa: u32 = 0,
    flags: u32 = 0,
    reserved: [10]u32 = @splat(0),
};

comptime {
    std.debug.assert(@sizeOf(Header) == 64);
}

/// Expected payload bytes after the 64-byte header for shape `sh`, token span `cnt`, and `flags`.
pub fn payloadBytes(sh: shape_mod.Shape, cnt: usize, flags: u32) usize {
    const has_mtp = (flags & FLAG_MTP) != 0;
    const n_qsa = sh.fullLayers() + @intFromBool(has_mtp);
    const kv_bytes = n_qsa * cnt * (2 * sh.kv_heads * sh.head_dim * 2 + sh.index_kv_heads * sh.index_dim * 2);
    const dn_bytes = if ((flags & FLAG_DELTANET) != 0) sh.linearLayers() * (sh.csRowBytes() + sh.soRowBytes()) else 0;
    const ple_bytes = if ((flags & FLAG_PLE_CIN) != 0) fz.PLE_TAIL * sh.wide() * 2 else 0;
    return kv_bytes + dn_bytes + ple_bytes;
}

fn readFull(fd: platform.c.fd_t, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const chunk = @min(dst.len - done, 1 << 28);
        const n = platform.c.read(fd, dst.ptr + done, chunk);
        if (n <= 0) return error.PrecogSpliceRead;
        done += @intCast(n);
    }
}

fn writeFull(fd: platform.c.fd_t, src: []const u8) !void {
    var done: usize = 0;
    while (done < src.len) {
        const chunk = @min(src.len - done, 1 << 28);
        const n = platform.c.write(fd, src.ptr + done, chunk);
        if (n <= 0) return error.PrecogSpliceWrite;
        done += @intCast(n);
    }
}

fn openZ(path: []const u8, buf: *[1024]u8) ![:0]const u8 {
    if (path.len == 0 or path.len >= buf.len) return error.PrecogBadPath;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return buf[0..path.len :0];
}

/// Read and validate the 64-byte PCKV v1 header from `path`.
pub fn readHeader(path: []const u8) !Header {
    var pbuf: [1024]u8 = undefined;
    const zpath = try openZ(path, &pbuf);
    const fd = platform.c.open(zpath, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.PrecogSpliceOpen;
    defer _ = platform.c.close(fd);
    var hdr: Header = undefined;
    try readFull(fd, std.mem.asBytes(&hdr));
    if (hdr.magic != MAGIC or hdr.version != VERSION) return error.PrecogBadHeader;
    return hdr;
}

fn copyLayerOut(fd: platform.c.fd_t, sh: shape_mod.Shape, keys: fz.Buf, vals: fz.Buf, raw: fz.Buf, cap: usize, begin: usize, cnt: usize) !void {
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

fn copyLayerIn(fd: platform.c.fd_t, sh: shape_mod.Shape, keys: fz.Buf, vals: fz.Buf, raw: fz.Buf, cap: usize, begin: usize, cnt: usize) !void {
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

fn zeroLayerSpan(sh: shape_mod.Shape, keys: fz.Buf, vals: fz.Buf, raw: fz.Buf, cap: usize, begin: usize, cnt: usize) void {
    const key_row = sh.head_dim * 2;
    const raw_row = sh.index_kv_heads * sh.index_dim * 2;
    const k_bytes = keys.b.contents();
    const v_bytes = vals.b.contents();
    const r_bytes = raw.b.contents();
    for (0..sh.kv_heads) |hd| {
        const koff = keys.off + (hd * cap + begin) * key_row;
        @memset(k_bytes[koff .. koff + cnt * key_row], 0);
        const voff = vals.off + (hd * cap + begin) * key_row;
        @memset(v_bytes[voff .. voff + cnt * key_row], 0);
    }
    const roff = raw.off + begin * raw_row;
    @memset(r_bytes[roff .. roff + cnt * raw_row], 0);
}

/// Capture live native KV, raw indexer, and optional DeltaNet/PLE/MTP state for `[begin..begin+cnt)` to `path`.
pub fn captureAtMark(e: *Engine, path: []const u8, begin: usize, cnt: usize, flags: u32) !void {
    const m = e.m;
    const sh = e.r.shape;
    const end = begin + cnt;
    const passed: ?Engine.Passed = if (e.passed) |ps| (if (ps.at == end) ps else null) else null;
    if (cnt == 0 or (passed == null and m.pos < end)) return error.PrecogCaptureRange;

    const want_mtp = (flags & FLAG_MTP) != 0 and m.has_mtp;
    const n_qsa: u32 = @intCast(sh.fullLayers() + @intFromBool(want_mtp));
    const eff_flags: u32 = (flags & ~FLAG_MTP) | (if (want_mtp) FLAG_MTP else 0);

    var pbuf: [1024]u8 = undefined;
    const zpath = try openZ(path, &pbuf);
    const fd = platform.c.open(zpath, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.PrecogSpliceWrite;
    defer _ = platform.c.close(fd);

    const hdr: Header = .{
        .begin = @intCast(begin),
        .cnt_map = @intCast(cnt),
        .n_qsa = n_qsa,
        .flags = eff_flags,
    };
    try writeFull(fd, std.mem.asBytes(&hdr));

    for (m.activeLayers()) |*L| if (!L.linear) {
        try copyLayerOut(fd, sh, L.keys, L.vals, L.raw, m.cap, begin, cnt);
    };
    if (want_mtp) {
        try copyLayerOut(fd, sh, m.mtp.keys, m.mtp.vals, m.mtp.raw, m.cap, begin, cnt);
    }
    if ((eff_flags & FLAG_DELTANET) != 0) {
        const cs_row = sh.csRowBytes();
        const so_row = sh.soRowBytes();
        var li: usize = 0;
        for (m.activeLayers()) |*L| if (L.linear) {
            const cs_buf = if (passed) |ps| m.marks.?.cs_at(li, ps.slot) else fz.Buf{ .b = L.cs[m.state].b, .off = L.cs[m.state].off + m.state_row * cs_row };
            const so_buf = if (passed) |ps| m.marks.?.so_at(li, ps.slot) else fz.Buf{ .b = L.so[m.state].b, .off = L.so[m.state].off + m.state_row * so_row };
            try writeFull(fd, cs_buf.b.contents()[cs_buf.off .. cs_buf.off + cs_row]);
            try writeFull(fd, so_buf.b.contents()[so_buf.off .. so_buf.off + so_row]);
            li += 1;
        };
    }
    if ((eff_flags & FLAG_PLE_CIN) != 0) {
        const tail = fz.PLE_TAIL * sh.wide() * 2;
        const tbuf = if (passed) |ps| ps.tail else m.ple.cin;
        try writeFull(fd, tbuf.b.contents()[tbuf.off .. tbuf.off + tail]);
    }
    std.log.info("precog capture: wrote {s} begin={d} cnt={d} n_qsa={d} flags=0x{x}", .{ path, begin, cnt, n_qsa, eff_flags });
}

/// Prefill missing native prefix `[cached_from..begin)`, splice `[begin..begin+cnt_map)` from `path`, and return `end`.
pub fn applySplice(e: *Engine, prompt: []const u32, path: []const u8, cached_from: usize) !usize {
    var pbuf: [1024]u8 = undefined;
    const zpath = try openZ(path, &pbuf);
    const fd = platform.c.open(zpath, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.PrecogSpliceOpen;
    defer _ = platform.c.close(fd);

    var hdr: Header = undefined;
    try readFull(fd, std.mem.asBytes(&hdr));
    if (hdr.magic != MAGIC or hdr.version != VERSION) return error.PrecogBadHeader;

    const m = e.m;
    const sh = e.r.shape;
    const begin: usize = hdr.begin;
    const cnt: usize = hdr.cnt_map;
    const end: usize = begin + cnt;
    const has_mtp = (hdr.flags & FLAG_MTP) != 0;
    const expect_qsa: u32 = @intCast(sh.fullLayers() + @intFromBool(has_mtp));
    if (cnt == 0 or end >= prompt.len or end >= m.cap or hdr.n_qsa != expect_qsa) return error.PrecogSpliceBounds;
    if (has_mtp and !m.has_mtp) return error.PrecogSpliceBounds;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    e.hostMode();

    var at: usize = cached_from;
    if (at > begin or (at > 0 and m.pos != at)) {
        m.reset();
        at = 0;
    } else if (at == 0) {
        m.reset();
    }
    while (at < begin) {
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

    for (m.activeLayers()) |*L| if (!L.linear) {
        try copyLayerIn(fd, sh, L.keys, L.vals, L.raw, m.cap, begin, cnt);
        L.pooled_n = 0;
    };
    if (m.has_mtp) {
        if (has_mtp) {
            try copyLayerIn(fd, sh, m.mtp.keys, m.mtp.vals, m.mtp.raw, m.cap, begin, cnt);
        } else {
            zeroLayerSpan(sh, m.mtp.keys, m.mtp.vals, m.mtp.raw, m.cap, begin, cnt);
        }
        m.mtp.pooled_n = 0;
    }

    const cs_row = sh.csRowBytes();
    const so_row = sh.soRowBytes();
    if ((hdr.flags & FLAG_DELTANET) != 0) {
        for (m.activeLayers()) |*L| if (L.linear) {
            try readFull(fd, L.cs[0].b.contents()[L.cs[0].off .. L.cs[0].off + cs_row]);
            try readFull(fd, L.so[0].b.contents()[L.so[0].off .. L.so[0].off + so_row]);
        };
        m.state = 0;
        m.state_row = 0;
    } else if (m.state != 0 or m.state_row != 0) {
        for (m.activeLayers()) |*L| if (L.linear) {
            const src_cs = L.cs[m.state].b.contents()[L.cs[m.state].off + m.state_row * cs_row ..][0..cs_row];
            const dst_cs = L.cs[0].b.contents()[L.cs[0].off..][0..cs_row];
            @memcpy(dst_cs, src_cs);
            const src_so = L.so[m.state].b.contents()[L.so[m.state].off + m.state_row * so_row ..][0..so_row];
            const dst_so = L.so[0].b.contents()[L.so[0].off..][0..so_row];
            @memcpy(dst_so, src_so);
        };
        m.state = 0;
        m.state_row = 0;
    }

    const wide = sh.wide();
    const tail = fz.PLE_TAIL * wide * 2;
    if ((hdr.flags & FLAG_PLE_CIN) != 0) {
        try readFull(fd, m.ple.cin.b.contents()[m.ple.cin.off .. m.ple.cin.off + tail]);
    } else {
        @memset(m.ple.cin.b.contents()[m.ple.cin.off .. m.ple.cin.off + (fz.PLE_TAIL + fz.MAXR) * wide * 2], 0);
    }

    m.pos = end;
    if (end >= 2) {
        m.ple.hist = .{ @intCast(prompt[end - 2]), @intCast(prompt[end - 1]) };
    } else if (end == 1) {
        m.ple.hist = .{ m.ple.eos, @intCast(prompt[0]) };
    } else {
        m.ple.hist = .{ m.ple.eos, m.ple.eos };
    }

    std.log.info("precog splice: applied {s} prefix={d}->{d} spliced={d} end={d} flags=0x{x}", .{ path, cached_from, begin, cnt, end, hdr.flags });
    return end;
}

test "precog_splice payloadBytes matches flashnext_125b and qwen4_35b snapshot geometry" {
    const s125 = shape_mod.flashnext_125b;
    const s35 = shape_mod.qwen4_35b;
    try std.testing.expectEqual(@as(usize, 12 * 100 * 2304), payloadBytes(s125, 100, 0));
    try std.testing.expectEqual(@as(usize, 13 * 100 * 2304), payloadBytes(s125, 100, FLAG_MTP));
    try std.testing.expectEqual(@as(usize, 10 * 100 * 2304), payloadBytes(s35, 100, 0));
    try std.testing.expectEqual(13 * 64 * 2304 + 36 * (s125.csRowBytes() + s125.soRowBytes()) + fz.PLE_TAIL * s125.wide() * 2, payloadBytes(s125, 64, FLAG_DELTANET | FLAG_PLE_CIN | FLAG_MTP));
}

test "precog_splice readHeader validates magic, version, and missing paths" {
    try std.testing.expectError(error.PrecogBadPath, readHeader(""));
    try std.testing.expectError(error.PrecogSpliceOpen, readHeader("/tmp/nonexistent-precog-splice-file.pckv"));
    var path_buf: [128]u8 = undefined;
    const name = try std.fmt.bufPrintSentinel(&path_buf, "/tmp/tf-precog-hdr-test-{d}.pckv", .{platform.c.getpid()}, 0);
    defer _ = platform.c.unlink(name);
    const fd = platform.c.open(name, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.TestFile;
    defer _ = platform.c.close(fd);
    const bad: Header = .{ .magic = 0x12345678, .version = 1, .begin = 16, .cnt_map = 64, .n_qsa = 12, .flags = 0 };
    try writeFull(fd, std.mem.asBytes(&bad));
    try std.testing.expectError(error.PrecogBadHeader, readHeader(name));
    _ = platform.c.lseek(fd, 0, platform.c.SEEK.SET);
    const ok: Header = .{ .magic = MAGIC, .version = VERSION, .begin = 16, .cnt_map = 64, .n_qsa = 12, .flags = FLAG_MTP };
    try writeFull(fd, std.mem.asBytes(&ok));
    const got = try readHeader(name);
    try std.testing.expectEqual(@as(u32, 16), got.begin);
    try std.testing.expectEqual(@as(u32, 64), got.cnt_map);
    try std.testing.expectEqual(FLAG_MTP, got.flags);
}
