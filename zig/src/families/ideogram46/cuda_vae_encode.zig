//! Reference image RGB-to-latent encoding for Ideogram 4.6 dev AutoencoderKLFlux2 VAE.
const std = @import("std");
const cuda = @import("cuda");

pub fn encodeReference(v: anytype, a: std.mem.Allocator, pix_bytes: []const u8, in_w: usize, in_h: usize, in_channels: usize) ![]f32 {
    if (in_h % 32 != 0 or in_w % 32 != 0) return error.InvalidReferenceSize;
    try v.ensureScratch(in_h, in_w);
    const n_pix = in_h * in_w;
    try v.io_u8_dev.uploadAsync(0, pix_bytes[0 .. n_pix * in_channels], v.stream.handle);

    var a_in: cuda.Args = .{};
    a_in.add(v.io_u8_dev.ptr);
    a_in.add(v.buf_a.ptr);
    a_in.add(@as(c_int, @intCast(n_pix)));
    a_in.add(@as(c_int, @intCast(in_channels)));
    try cuda.launch.launch(v.k.u8_to_nhwc, .{ .grid = .{ .x = @intCast((n_pix + 255) / 256) }, .block = .{ .x = 256 } }, v.stream, &a_in);

    var cur = v.buf_a.ptr;
    var alt = v.buf_b.ptr;
    const swap = struct {
        fn go(p: *u64, q: *u64) void {
            const tmp = p.*;
            p.* = q.*;
            q.* = tmp;
        }
    }.go;

    var h = in_h;
    var w = in_w;
    try v.conv3x3(cur, v.enc_conv_in, alt, null, h, w);
    swap(&cur, &alt);

    for (v.enc_down) |db| {
        for (db.resnets) |rb| {
            try v.runResBlock(cur, rb, alt, h, w);
            swap(&cur, &alt);
        }
        if (db.downsample) |ds| {
            try v.conv3x3Down2Asym(cur, ds, alt, h, w);
            h /= 2;
            w /= 2;
            swap(&cur, &alt);
        }
    }

    try v.runResBlock(cur, v.enc_mid_res0, alt, h, w);
    swap(&cur, &alt);
    try v.runMidAttn(cur, v.enc_mid_attn, alt, h, w);
    swap(&cur, &alt);
    try v.runResBlock(cur, v.enc_mid_res1, alt, h, w);
    swap(&cur, &alt);

    try v.groupNorm(cur, v.enc_norm_out, v.buf_norm.ptr, h * w, 512, true);
    try v.conv3x3(v.buf_norm.ptr, v.enc_conv_out, alt, null, h, w);
    swap(&cur, &alt);
    try v.conv1x1(cur, v.quant_conv, alt, null, h * w);

    const ref_gh = h / 4;
    const ref_gw = w / 4;
    const n_ref = ref_gh * ref_gw;
    var a_pk: cuda.Args = .{};
    for ([_]u64{ alt, v.scale_dev, v.shift_dev, v.lat_f32_dev.ptr }) |p| a_pk.add(p);
    a_pk.add(@as(c_int, @intCast(ref_gh)));
    a_pk.add(@as(c_int, @intCast(ref_gw)));
    try cuda.launch.launch(v.k.patchify_ref, .{ .grid = .{ .x = @intCast(n_ref) }, .block = .{ .x = 512 } }, v.stream, &a_pk);

    try v.stream.synchronize();
    const ref_out = try a.alloc(f32, n_ref * 512);
    errdefer a.free(ref_out);
    try cuda.memory.download(v.d, v.lat_f32_dev.ptr, std.mem.sliceAsBytes(ref_out));
    return ref_out;
}
