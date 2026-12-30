//! tf-muse-glimmer-vision-hip: the HIP image tower on one image's patches, rows as f32, load and encode ms.
const std = @import("std");
const hip = @import("hip");
const mg = @import("muse_glimmer_hip_vision");

const usage =
    \\usage: tf-muse-glimmer-vision-hip MODEL_DIR PIXELS.f32 GH GW OUT.f32 [REPEATS] [packed|bf16]
    \\  PIXELS.f32: [GH GW, 1176] f32 patches in raster order (the processor's pixel_values)
    \\  OUT.f32: the image rows [GH GW / 4, text hidden] as f32
    \\  packed (default): MXFP8/NVFP4 codes on the device, a layer decoded to bf16 before its products; bf16: all at load
    \\
;

pub fn main(init: std.process.Init) !u8 {
    const gpa = std.heap.page_allocator;
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 6 or args.len > 8) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    const gh = try std.fmt.parseInt(u32, args[3], 10);
    const gw = try std.fmt.parseInt(u32, args[4], 10);
    const repeats: usize = if (args.len >= 7) try std.fmt.parseInt(usize, args[6], 10) else 3;
    const storage: mg.Storage = if (args.len == 8) std.meta.stringToEnum(mg.Storage, args[7]) orelse {
        std.debug.print("{s}", .{usage});
        return 2;
    } else .@"packed";
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, args[2], a, .limited(1 << 30));
    if (raw.len % 4 != 0) return error.InvalidVisionPixels;
    const pixels = try a.alloc(f32, raw.len / 4);
    @memcpy(std.mem.sliceAsBytes(pixels), raw);

    var r = try hip.Runtime.open();
    defer r.close();
    var s = try hip.Stream.init(&r);
    defer s.deinit();

    var t0 = std.Io.Clock.awake.now(io);
    const t = try mg.Tower.open(gpa, io, &r, s, args[1], storage);
    defer t.deinit();
    const load_ms = lapMs(io, &t0);
    std.debug.print("load ({s}): {d:.1} ms, {d} weight bytes, {d} staging bytes\n", .{ @tagName(storage), load_ms, t.w.bytes, if (t.staging) |b| b.len else 0 });

    const shape = try mg.validateEncodeInput(&t.c, pixels.len, gh, gw);
    const tokens: u32 = @intCast(shape.tokens);
    const width: usize = t.c.text_hidden_size;
    var out = try hip.DeviceBuffer.alloc(&r, @as(usize, tokens) * width * 2);
    defer out.free();
    var times: std.ArrayList(f64) = .empty;
    for (0..repeats + 1) |_| {
        t0 = std.Io.Clock.awake.now(io);
        const got = try t.encode(pixels, gh, gw, out.base());
        try times.append(a, lapMs(io, &t0));
        if (got != tokens) return error.InvalidVisionGrid;
    }
    std.debug.print("grid {d}x{d}: {d} patches, {d} tokens\nencode ms: first {d:.1}", .{ gh, gw, gh * gw, tokens, times.items[0] });
    var best: f64 = std.math.inf(f64);
    for (times.items[1..]) |ms| {
        std.debug.print(", {d:.1}", .{ms});
        best = @min(best, ms);
    }
    std.debug.print("\nencode ms (warm, best of {d}): {d:.1}\n", .{ repeats, best });
    std.debug.print("tower device bytes held: {d} (weights {d}, scratch {d})\n", .{ t.heldBytes(), t.w.bytes, t.cap });

    const host = try a.alloc(u16, @as(usize, tokens) * width);
    try out.download(0, std.mem.sliceAsBytes(host));
    const f = try a.alloc(f32, host.len);
    var finite = true;
    for (host, f) |h, *v| {
        v.* = @bitCast(@as(u32, h) << 16);
        finite = finite and std.math.isFinite(v.*);
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[5], .data = std.mem.sliceAsBytes(f) });
    std.debug.print("wrote {s}: [{d}, {d}] f32, finite {}\n", .{ args[5], tokens, width, finite });
    return if (finite) 0 else 1;
}

fn lapMs(io: std.Io, t0: *std.Io.Timestamp) f64 {
    const now = std.Io.Clock.awake.now(io);
    defer t0.* = now;
    return @as(f64, @floatFromInt(t0.durationTo(now).toNanoseconds())) / 1e6;
}
