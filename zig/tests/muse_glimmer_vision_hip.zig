//! tf-muse-glimmer-vision-hip: 0-bit-diff HIP packed/bf16 check and bounded 50-layer rocBLAS-vs-cuBLASLt parity.
const std = @import("std");
const hip = @import("hip");
const mg = @import("muse_glimmer_hip_vision");

const usage =
    \\usage: tf-muse-glimmer-vision-hip MODEL_DIR PIXELS.f32 GH GW OUT.f32 [REPEATS] [packed|bf16|both] [--compare-cuda REF.f32] [--min-overall-cos F] [--max-mean-rel-l2 F] [--max-rel-l2 F] [--max-mean-abs F] [--max-abs F] [--max-bf16-ulp N] [--min-cos F]
    \\  PIXELS.f32: [GH GW, 1176] f32 patches in raster order (the processor's pixel_values)
    \\  OUT.f32: the image rows [GH GW / 4, text hidden] as f32
    \\  packed (default): MXFP8/NVFP4 codes decoded per layer; bf16: decoded at load; both: enforce 0-bit-diff / 0-ULP HIP storage equality
    \\  --compare-cuda REF.f32: compare 50-layer rocBLAS vs cuBLASLt rows under bounded ULP/abs/L2/cos limits (not lossless)
    \\
;

const StorageArg = enum { @"packed", bf16, both };

const Opts = struct {
    model_dir: []const u8,
    pixels_path: []const u8,
    gh: u32,
    gw: u32,
    out_path: []const u8,
    repeats: usize = 3,
    storage: StorageArg = .@"packed",
    compare_cuda: ?[]const u8 = null,
    limits: mg.compare.Limits = .{},
};

fn parseArgs(args: []const []const u8) !?Opts {
    if (args.len < 6) return null;
    var o: Opts = .{
        .model_dir = args[1],
        .pixels_path = args[2],
        .gh = try std.fmt.parseInt(u32, args[3], 10),
        .gw = try std.fmt.parseInt(u32, args[4], 10),
        .out_path = args[5],
    };
    var i: usize = 6;
    if (i < args.len and !std.mem.startsWith(u8, args[i], "--")) {
        o.repeats = try std.fmt.parseInt(usize, args[i], 10);
        i += 1;
    }
    if (i < args.len and !std.mem.startsWith(u8, args[i], "--")) {
        o.storage = std.meta.stringToEnum(StorageArg, args[i]) orelse return null;
        i += 1;
    }
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--compare-cuda") and i + 1 < args.len) {
            i += 1;
            o.compare_cuda = args[i];
        } else if (std.mem.eql(u8, args[i], "--min-overall-cos") and i + 1 < args.len) {
            i += 1;
            o.limits.min_overall_cos = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, args[i], "--max-mean-rel-l2") and i + 1 < args.len) {
            i += 1;
            o.limits.max_mean_rel_l2 = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, args[i], "--max-rel-l2") and i + 1 < args.len) {
            i += 1;
            o.limits.max_rel_l2 = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, args[i], "--max-mean-abs") and i + 1 < args.len) {
            i += 1;
            o.limits.max_mean_abs_diff = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, args[i], "--max-abs") and i + 1 < args.len) {
            i += 1;
            o.limits.max_abs_diff = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--max-bf16-ulp") and i + 1 < args.len) {
            i += 1;
            o.limits.max_bf16_ulp = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--min-cos") and i + 1 < args.len) {
            i += 1;
            o.limits.min_row_cos = try std.fmt.parseFloat(f64, args[i]);
        } else {
            return null;
        }
    }
    return o;
}

const RunResult = struct {
    rows: []f32,
    tokens: usize,
    width: usize,
    finite: bool,
};

fn runOne(
    gpa: std.mem.Allocator,
    a: std.mem.Allocator,
    io: std.Io,
    r: *hip.Runtime,
    s: hip.Stream,
    o: Opts,
    pixels: []const f32,
    storage: mg.Storage,
) !RunResult {
    var t0 = std.Io.Clock.awake.now(io);
    const t = try mg.Tower.open(gpa, io, r, s, o.model_dir, storage);
    defer t.deinit();
    const load_ms = lapMs(io, &t0);
    std.debug.print("load ({s}): {d:.1} ms, {d} weight bytes, {d} staging bytes\n", .{ @tagName(storage), load_ms, t.w.bytes, if (t.staging) |b| b.len else 0 });

    const shape = try mg.validateEncodeInput(&t.c, pixels.len, o.gh, o.gw);
    const tokens: u32 = @intCast(shape.tokens);
    const width: usize = t.c.text_hidden_size;
    var out = try hip.DeviceBuffer.alloc(r, @as(usize, tokens) * width * 2);
    defer out.free();
    var times: std.ArrayList(f64) = .empty;
    for (0..o.repeats + 1) |_| {
        t0 = std.Io.Clock.awake.now(io);
        const got = try t.encode(pixels, o.gh, o.gw, out.base());
        try times.append(a, lapMs(io, &t0));
        if (got != tokens) return error.InvalidVisionGrid;
    }
    std.debug.print("grid {d}x{d}: {d} patches, {d} tokens\nencode ms ({s}): first {d:.1}", .{ o.gh, o.gw, shape.rows, tokens, @tagName(storage), times.items[0] });
    var best: f64 = std.math.inf(f64);
    for (times.items[1..]) |ms| {
        std.debug.print(", {d:.1}", .{ms});
        best = @min(best, ms);
    }
    if (o.repeats > 0) std.debug.print("\nencode ms ({s}, warm, best of {d}): {d:.1}\n", .{ @tagName(storage), o.repeats, best }) else std.debug.print("\n", .{});
    std.debug.print("tower device bytes held ({s}): {d} (weights {d}, scratch {d})\n", .{ @tagName(storage), t.heldBytes(), t.w.bytes, t.cap });

    const host = try a.alloc(u16, @as(usize, tokens) * width);
    try out.download(0, std.mem.sliceAsBytes(host));
    const digest = mg.compare.sha256Hex(std.mem.sliceAsBytes(host));
    const f = try a.alloc(f32, host.len);
    var finite = true;
    for (host, f) |h, *v| {
        v.* = @bitCast(@as(u32, h) << 16);
        finite = finite and std.math.isFinite(v.*);
    }
    std.debug.print("output ({s}): [{d}, {d}] bf16 sha256={s} finite={}\n", .{ @tagName(storage), tokens, width, digest, finite });
    return .{ .rows = f, .tokens = tokens, .width = width, .finite = finite };
}

fn readF32File(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 30));
    if (raw.len % 4 != 0) return error.InvalidVisionPixels;
    const out = try a.alloc(f32, raw.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), raw);
    return out;
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = std.heap.page_allocator;
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    const o = (try parseArgs(args)) orelse {
        std.debug.print("{s}", .{usage});
        return 2;
    };
    const pixels = try readF32File(a, io, o.pixels_path);

    var r = try hip.Runtime.open();
    defer r.close();
    var s = try hip.Stream.init(&r);
    defer s.deinit();

    var ok = true;
    var primary: RunResult = undefined;
    var secondary: ?RunResult = null;
    switch (o.storage) {
        .@"packed" => primary = try runOne(gpa, a, io, &r, s, o, pixels, .@"packed"),
        .bf16 => primary = try runOne(gpa, a, io, &r, s, o, pixels, .bf16),
        .both => {
            primary = try runOne(gpa, a, io, &r, s, o, pixels, .@"packed");
            const bf = try runOne(gpa, a, io, &r, s, o, pixels, .bf16);
            secondary = bf;
            const sm = try mg.compare.compareF32Rows(primary.rows, bf.rows, primary.tokens, primary.width);
            mg.compare.printReport("hip packed vs hip bf16", sm);
            mg.compare.checkExactBf16(primary.rows, bf.rows) catch |err| {
                std.debug.print("FAIL: hip packed vs bf16 storage mismatch ({s})\n", .{@errorName(err)});
                ok = false;
            };
            mg.compare.checkBounds(sm, mg.compare.Limits.exact) catch |err| {
                std.debug.print("FAIL: hip packed vs bf16 exact metrics mismatch ({s})\n", .{@errorName(err)});
                ok = false;
            };
        },
    }
    ok = ok and primary.finite and (if (secondary) |b| b.finite else true);

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = o.out_path, .data = std.mem.sliceAsBytes(primary.rows) });
    std.debug.print("wrote {s}: [{d}, {d}] f32, finite {}\n", .{ o.out_path, primary.tokens, primary.width, primary.finite });

    if (o.compare_cuda) |ref_path| {
        const ref = try readF32File(a, io, ref_path);
        const label = if (o.storage == .bf16) "hip(bf16) vs cuda(cublasLt)" else "hip(packed) vs cuda(cublasLt)";
        const m1 = mg.compare.compareF32Rows(primary.rows, ref, primary.tokens, primary.width) catch |err| {
            std.debug.print("FAIL: {s} compare failed ({s})\n", .{ label, @errorName(err) });
            return 1;
        };
        mg.compare.printReport(label, m1);
        mg.compare.checkBounds(m1, o.limits) catch |err| {
            std.debug.print("FAIL: {s} parity check failed ({s})\n", .{ label, @errorName(err) });
            ok = false;
        };
        if (secondary) |bf| {
            const m2 = mg.compare.compareF32Rows(bf.rows, ref, bf.tokens, bf.width) catch |err| {
                std.debug.print("FAIL: hip(bf16) vs cuda(cublasLt) compare failed ({s})\n", .{@errorName(err)});
                return 1;
            };
            mg.compare.printReport("hip(bf16) vs cuda(cublasLt)", m2);
            mg.compare.checkBounds(m2, o.limits) catch |err| {
                std.debug.print("FAIL: hip(bf16) vs cuda(cublasLt) parity check failed ({s})\n", .{@errorName(err)});
                ok = false;
            };
        }
    }
    return if (ok) 0 else 1;
}

fn lapMs(io: std.Io, t0: *std.Io.Timestamp) f64 {
    const now = std.Io.Clock.awake.now(io);
    defer t0.* = now;
    return @as(f64, @floatFromInt(t0.durationTo(now).toNanoseconds())) / 1e6;
}
