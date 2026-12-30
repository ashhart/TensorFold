//! tf-muse-glimmer-vision-cuda: live CUDA image tower (`cuda_vision.zig` + `cublasLt`) reference capture tool.
const std = @import("std");
const cuda = @import("cuda");
const mg = @import("muse_glimmer_cuda");

const usage =
    \\usage: tf-muse-glimmer-vision-cuda MODEL_DIR PIXELS.f32 GH GW OUT.f32 [REPEATS]
    \\  MODEL_DIR: Muse Glimmer checkpoint directory with BF16 vision weights and config.json
    \\  PIXELS.f32: [GH GW, 1176] f32 patches in raster order (the processor's pixel_values)
    \\  OUT.f32: live CUDA cuBLASLt image rows [GH GW / 4, text hidden] as f32
    \\
;

pub fn main(init: std.process.Init) !u8 {
    const gpa = std.heap.page_allocator;
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 6 or args.len > 7) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    const gh = try std.fmt.parseInt(u32, args[3], 10);
    const gw = try std.fmt.parseInt(u32, args[4], 10);
    const repeats: usize = if (args.len == 7) try std.fmt.parseInt(usize, args[6], 10) else 3;

    const raw = try std.Io.Dir.cwd().readFileAlloc(io, args[2], a, .limited(1 << 30));
    if (raw.len % 4 != 0) return error.InvalidVisionPixels;
    const pixels = try a.alloc(f32, raw.len / 4);
    @memcpy(std.mem.sliceAsBytes(pixels), raw);

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();

    var lin = try mg.linear.LinearRunner.open(gpa, &driver, .bf16, 32 << 20);
    defer lin.deinit();

    var t0 = std.Io.Clock.awake.now(io);
    const vt = try mg.vision.Vision.open(gpa, io, &driver, args[1], .{});
    defer vt.deinit();
    const load_ms = lapMs(io, &t0);
    std.debug.print("load (cuda bf16): {d:.1} ms\n", .{load_ms});

    if (gh == 0 or gw == 0 or (gh & 1) != 0 or (gw & 1) != 0) return error.InvalidVisionGrid;
    const rows64 = std.math.mul(u64, gh, gw) catch return error.InvalidVisionGrid;
    if (rows64 > std.math.maxInt(u32)) return error.InvalidVisionGrid;
    const need_pixels = std.math.mul(u64, rows64, vt.cfg.patchInputDim()) catch return error.InvalidVisionPixels;
    if (pixels.len != need_pixels) return error.InvalidVisionPixels;
    const tokens: u32 = @intCast(rows64 / 4);
    const width: usize = vt.cfg.text_hidden_size;

    var out = try cuda.DeviceBuffer.alloc(&driver, @as(usize, tokens) * width * 2);
    defer out.free();

    var times: std.ArrayList(f64) = .empty;
    for (0..repeats + 1) |_| {
        t0 = std.Io.Clock.awake.now(io);
        const got = try vt.encode(stream, &lin, pixels, gh, gw, 1, out.ptr);
        try times.append(a, lapMs(io, &t0));
        if (got != tokens) return error.InvalidVisionGrid;
    }
    std.debug.print("grid {d}x{d}: {d} patches, {d} tokens\nencode ms (cuda): first {d:.1}", .{ gh, gw, rows64, tokens, times.items[0] });
    var best: f64 = std.math.inf(f64);
    for (times.items[1..]) |ms| {
        std.debug.print(", {d:.1}", .{ms});
        best = @min(best, ms);
    }
    if (repeats > 0) std.debug.print("\nencode ms (cuda, warm, best of {d}): {d:.1}\n", .{ repeats, best }) else std.debug.print("\n", .{});

    const host = try a.alloc(u16, @as(usize, tokens) * width);
    try out.download(0, std.mem.sliceAsBytes(host));
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(host), &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    const f = try a.alloc(f32, host.len);
    var finite = true;
    for (host, f) |h, *v| {
        v.* = @bitCast(@as(u32, h) << 16);
        finite = finite and std.math.isFinite(v.*);
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[5], .data = std.mem.sliceAsBytes(f) });
    std.debug.print("wrote {s}: [{d}, {d}] f32, bf16 sha256={s}, finite {}\n", .{ args[5], tokens, width, hex, finite });
    return if (finite) 0 else 1;
}

fn lapMs(io: std.Io, t0: *std.Io.Timestamp) f64 {
    const now = std.Io.Clock.awake.now(io);
    defer t0.* = now;
    return @as(f64, @floatFromInt(t0.durationTo(now).toNanoseconds())) / 1e6;
}
