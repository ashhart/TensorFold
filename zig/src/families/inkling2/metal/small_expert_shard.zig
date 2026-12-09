//! Inkling 2 Small EXL3 expert-shard reads: pread into a shared Metal buffer, then descriptor checks.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const st = @import("core").safetensors;
const exl3 = @import("core").exl3_format;
const exl3_proj = @import("core").exl3_projection;
const exl3_pack = @import("../exl3_pack.zig");
const small_state = @import("small_state.zig");

fn readAll(fd: platform.c.fd_t, dest: []u8, at: usize) !void {
    const max_pread = 1 << 30;
    var done: usize = 0;
    while (done < dest.len) {
        const n = platform.c.pread(fd, dest.ptr + done, @min(dest.len - done, max_pread), @intCast(at + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
}

fn buildProjectionDesc(
    hdr: st.Header,
    buf: mtl.Buffer,
    expert: u32,
    comptime proj: []const u8,
    k: usize,
    n: usize,
    want_bits: ?u8,
) !exl3_proj.ExpertDescriptor {
    var nb: [64]u8 = undefined;
    const t_name = std.fmt.bufPrint(&nb, "experts.{d}." ++ proj ++ ".trellis", .{expert}) catch unreachable;
    const te = hdr.get(t_name) orelse return error.MissingTensor;
    if (te.dtype != .i16 or te.rank != 3 or te.shape[0] != k / 16 or te.shape[1] != n / 16 or te.shape[2] == 0 or te.shape[2] % 16 != 0)
        return error.WrongTensor;
    const bits_usize = te.shape[2] / 16;
    if (bits_usize < exl3_pack.min_bits or bits_usize > exl3_pack.max_bits) return error.UnsupportedWidth;
    const bits: u8 = @intCast(bits_usize);
    if (want_bits) |wb| if (wb != bits) return error.WidthMismatch;

    const su_name = std.fmt.bufPrint(&nb, "experts.{d}." ++ proj ++ ".suh", .{expert}) catch unreachable;
    const su = hdr.get(su_name) orelse return error.MissingTensor;
    if (su.dtype != .f16 or su.rank != 1 or su.shape[0] != k) return error.WrongTensor;

    const sv_name = std.fmt.bufPrint(&nb, "experts.{d}." ++ proj ++ ".svh", .{expert}) catch unreachable;
    const sv = hdr.get(sv_name) orelse return error.MissingTensor;
    if (sv.dtype != .f16 or sv.rank != 1 or sv.shape[0] != n) return error.WrongTensor;

    const m_name = std.fmt.bufPrint(&nb, "experts.{d}." ++ proj ++ ".mul1", .{expert}) catch unreachable;
    const me = hdr.get(m_name) orelse return error.UnsupportedCodebook;
    if (me.dtype != .i32 or me.rank != 0 or me.end - me.begin != 4) return error.UnsupportedCodebook;
    const marker = std.mem.readInt(u32, buf.contents()[me.begin..][0..4], .little);
    if (marker != exl3.Mul1Mul) return error.UnsupportedCodebook;

    return exl3_proj.descriptor(.{
        .trellis = .{ .buffer = buf, .offset = te.begin },
        .suh = .{ .buffer = buf, .offset = su.begin },
        .svh = .{ .buffer = buf, .offset = sv.begin },
        .k = k,
        .n = n,
        .width = .{ .halves = @as(u16, bits) * 2 },
        .codebook = .mul1,
        .suh_format = .f16,
        .svh_format = .f16,
    });
}

pub fn loadExpertShard(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    path: [:0]const u8,
    batch: exl3_pack.Batch,
    k_by_expert: ?[]const u8,
    w13_out: []exl3_proj.ExpertDescriptor,
    w2_out: []exl3_proj.ExpertDescriptor,
) !mtl.Buffer {
    return loadExpertShardCached(gpa, device, path, batch, k_by_expert, null, w13_out, w2_out);
}

pub fn loadExpertShardCached(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    path: [:0]const u8,
    batch: exl3_pack.Batch,
    k_by_expert: ?[]const u8,
    reused: ?mtl.Buffer,
    w13_out: []exl3_proj.ExpertDescriptor,
    w2_out: []exl3_proj.ExpertDescriptor,
) !mtl.Buffer {
    const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.OpenFailed;
    defer _ = platform.c.close(fd);
    var head: [8]u8 = undefined;
    try readAll(fd, &head, 0);
    const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
    if (end < 8) return error.BadSafetensors;
    const file_size = std.math.cast(usize, end) orelse return error.BadSafetensors;
    if (file_size != batch.bytes) return error.ShardSizeMismatch;
    const hlen = try st.headerSize(std.mem.readInt(u64, &head, .little), file_size);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const header_json = try a.alloc(u8, hlen);
    try readAll(fd, header_json, 8);
    const data_start = 8 + hlen;
    const data_len = file_size - data_start;
    const hdr = try st.parseHeader(a, header_json, data_len);
    if (hdr.count() != @as(usize, batch.end - batch.start) * 8) return error.UnexpectedTensor;

    const buf = reused orelse blk: {
        const b = try device.buffer(@max(data_len, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer b.deinit();
        try readAll(fd, b.contents()[0..data_len], data_start);
        break :blk b;
    };
    errdefer if (reused == null) buf.deinit();

    for (batch.start..batch.end) |e_usize| {
        const e: u32 = @intCast(e_usize);
        const want = if (k_by_expert) |ks| ks[e] else null;
        w13_out[e] = try buildProjectionDesc(hdr, buf, e, "w13", small_state.hidden, 2 * small_state.intermediate, want);
        w2_out[e] = try buildProjectionDesc(hdr, buf, e, "w2", small_state.intermediate, small_state.hidden, want);
    }
    return buf;
}
