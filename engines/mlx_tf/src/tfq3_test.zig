//! tfq3.zig's tests: the published TFPN v3 control shard opens through Store.open.
const std = @import("std");
const mtl = @import("metal4.zig");
const tfq3 = @import("tfq3.zig");

// Positive control retained for the TFPN v3 reader: repository
// joshuaswarren/tfq3-tfpn-control revision f0746d693453306d9137967f3a008aa7f45faa9c,
// shard v3/model_tfq3-00001.tffpw (540672 bytes, flag_fwht128).
const published_dir = "/tmp/mlxtf_tfpn_v3_published";
const published_len = 540672;

const Tensor = struct {
    name: []const u8,
    r: u32,
    c: u32,
    bits: u32,
    sc_off: u32,
    word_off: u64,
    word_count: u64,
};

const published = [_]Tensor{
    .{ .name = "model.layers.0.self_attn.q_proj", .r = 256, .c = 512, .bits = 4, .sc_off = 0, .word_off = 0, .word_count = 16384 },
    .{ .name = "model.layers.0.mlp.gate_proj", .r = 512, .c = 256, .bits = 3, .sc_off = 8, .word_off = 16384, .word_count = 12288 },
    .{ .name = "model.layers.0.mlp.up_proj", .r = 512, .c = 256, .bits = 3, .sc_off = 16, .word_off = 28672, .word_count = 12288 },
    .{ .name = "model.layers.0.mlp.down_proj", .r = 256, .c = 512, .bits = 5, .sc_off = 24, .word_off = 40960, .word_count = 20480 },
    .{ .name = "lm_head", .r = 1024, .c = 512, .bits = 4, .sc_off = 32, .word_off = 61440, .word_count = 65536 },
};

extern "c" fn mkdir(path: [*:0]const u8, mode: u16) c_int;
extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn close(fd: c_int) c_int;

const O_WRONLY: c_int = 0x0001;
const O_CREAT: c_int = 0x0200;
const O_TRUNC: c_int = 0x0400;

fn writeFile(path: []const u8, bytes: []const u8) !void {
    const zp = try std.testing.allocator.dupeSentinel(u8, path, 0);
    defer std.testing.allocator.free(zp);
    const fd = open(zp.ptr, O_WRONLY | O_CREAT | O_TRUNC, @as(c_int, 0o644));
    if (fd < 0) return error.Tfq3TmpOpen;
    defer _ = close(fd);
    var off: usize = 0;
    while (off < bytes.len) {
        const n = write(fd, bytes.ptr + off, bytes.len - off);
        if (n <= 0) return error.Tfq3TmpWrite;
        off += @intCast(n);
    }
}

test "TFPN v3 published control shard: header and meta spans resolve through Store.open" {
    var ctx = mtl.Context.init(64) catch return; // skip gracefully only if no Metal device
    defer ctx.deinit();
    const a = std.testing.allocator;

    const dir_z = try a.dupeSentinel(u8, published_dir, 0);
    defer a.free(dir_z);
    _ = mkdir(dir_z.ptr, 0o755);

    var tbl = std.mem.zeroes(tfq3.PwV3TablesFile);
    tbl.magic = tfq3.magic_pwv3;
    tbl.version = tfq3.format_version;
    try writeFile(published_dir ++ "/" ++ tfq3.tables_filename, std.mem.asBytes(&tbl));

    const buf = try a.alloc(u8, published_len);
    defer a.free(buf);
    @memset(buf, 0);
    const hdr = std.mem.zeroInit(tfq3.TfpnHeader, .{
        .magic = tfq3.magic_tfpn,
        .version = tfq3.format_version,
        .num_tensors = published.len,
        .off_meta = 64,
        .off_scales = 16384,
        .off_weights = 32768,
        .total_scale_halfs = 64,
        .total_weight_words = 126976,
    });
    @memcpy(buf[0..@sizeOf(tfq3.TfpnHeader)], std.mem.asBytes(&hdr));
    for (published, 0..) |t, i| {
        var m = std.mem.zeroes(tfq3.TfpnTensorMeta);
        @memcpy(m.name[0..t.name.len], t.name);
        m.R = t.r;
        m.C = t.c;
        m.b_bits = t.bits;
        m.sc_off = t.sc_off;
        m.word_off = t.word_off;
        m.word_count = t.word_count;
        m.snr_db = 18.5;
        const off = 64 + i * @sizeOf(tfq3.TfpnTensorMeta);
        @memcpy(buf[off..][0..@sizeOf(tfq3.TfpnTensorMeta)], std.mem.asBytes(&m));
    }
    try writeFile(published_dir ++ "/model_tfq3-00001.tffpw", buf);

    var store = (try tfq3.Store.open(a, &ctx, published_dir)) orelse return error.Tfq3StoreMissing;
    defer store.deinit();
    try std.testing.expectEqual(@as(usize, 1), store.shards.items.len);
    try std.testing.expectEqual(published.len, store.index.count());
    for (published) |t| {
        const f = store.find(t.name, t.r, t.c) orelse return error.Tfq3TensorMissing;
        try std.testing.expectEqual(t.word_off, f.word_off);
        try std.testing.expectEqual(t.word_count, f.word_count);
        try std.testing.expectEqual(t.sc_off, f.sc_off);
        try std.testing.expectEqual(t.bits, @as(u32, f.tfq3.bits));
    }
}
