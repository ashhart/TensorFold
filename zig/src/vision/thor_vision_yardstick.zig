//! Standalone Qwen-VL vision tower yardstick + golden accuracy checker + NCU kernel target.
//! Loads ONLY the Qwen-VL vision tower (~600 MB weights, ~1.2s startup; zero 35B LLM load).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const qwen_vision = @import("qwen_vision");

const WorkloadSpec = struct {
    name: []const u8,
    subdir: []const u8,
    count: usize,
};

const all_workloads = [_]WorkloadSpec{
    .{ .name = "1f_640", .subdir = "jpg_640x360", .count = 1 },
    .{ .name = "1f_1024", .subdir = "jpg_1024x576_smooth", .count = 1 },
    .{ .name = "16f_640", .subdir = "jpg_640x360", .count = 16 },
    .{ .name = "16f_1024", .subdir = "jpg_1024x576_smooth", .count = 16 },
    .{ .name = "16f_1024_noisy", .subdir = "jpg_1024x576_noisy", .count = 16 },
};

fn bf16ToF32(raw: u16) f32 {
    return @bitCast(@as(u32, raw) << 16);
}

fn usage() void {
    std.debug.print(
        \\usage: thor-vision-yardstick [OPTIONS]
        \\  --model <dir>          Model directory (default: ./models/qwen4-35b-a3b-nvfp4)
        \\  --assets <dir>         Synthetic assets dir (default: ./assets)
        \\  --workload <name>      all | 1f_640 | 1f_1024 | 16f_640 | 16f_1024 | 16f_1024_noisy (default: all)
        \\  --warmup <N>           Warmup iterations per workload (default: 1)
        \\  --reps <N>             Timed iterations per workload (default: 5)
        \\  --per-req-alloc        Alloc/free output DeviceBuffer on every rep (emulates Media.allocate/deinit)
        \\  --cpu-prep             Force CPU JPEG decode -> RGB even if nvJPEG is active
        \\  --save-golden <dir>    Save BF16 embeddings to <dir>/<workload>.bf16
        \\  --check-golden <dir>   Compare BF16 embeddings against <dir>/<workload>.bf16
        \\  --help                 Show this help and exit 0 (no CUDA)
        \\
    , .{});
}

fn prepareOne(
    gpa: std.mem.Allocator,
    io: std.Io,
    settings: qwen_vision.Settings,
    tower: *const qwen_vision.Tower,
    bytes: []const u8,
    force_cpu_prep: bool,
) !lanes.stream.Image {
    const cap = qwen_vision.max_patches / (qwen_vision.merge * qwen_vision.merge);
    if (tower.gpuPrepOn()) {
        const patch_cfg = settings.processor.patches();
        const pic = core.picture;
        const lims = pic.patches.bounds(patch_cfg, cap);
        const bytes_hash = pic.identity.ofBytes(0x51e7, bytes);
        if (!force_cpu_prep and tower.nvjpegOn() and pic.sniff(bytes) == .jpeg) {
            const hdr = try pic.jpeg.probeWithLimits(gpa, bytes, .{});
            if (hdr.baseline and hdr.components == 3 and (hdr.orientation < 2 or hdr.orientation > 8)) {
                const sz = try pic.patches.smartResize(@intCast(hdr.height), @intCast(hdr.width), patch_cfg.factor(), lims[0], lims[1]);
                const grid = [2]u32{ sz.h / patch_cfg.patch, sz.w / patch_cfg.patch };
                return .{
                    .pixels = &.{},
                    .gh = grid[0],
                    .gw = grid[1],
                    .at = 0,
                    .tokens = grid[0] * grid[1] / (patch_cfg.merge * patch_cfg.merge),
                    .hash = pic.identity.withGrid(bytes_hash, grid),
                    .raw = .{ .jpeg = .{ .bytes = try gpa.dupe(u8, bytes), .width = @intCast(hdr.width), .height = @intCast(hdr.height) } },
                };
            }
        }
        const rgb = try pic.decode(io, gpa, bytes);
        errdefer gpa.free(rgb.pixels);
        const sz = try pic.patches.smartResize(@intCast(rgb.height), @intCast(rgb.width), patch_cfg.factor(), lims[0], lims[1]);
        const grid = [2]u32{ sz.h / patch_cfg.patch, sz.w / patch_cfg.patch };
        return .{
            .pixels = &.{},
            .gh = grid[0],
            .gw = grid[1],
            .at = 0,
            .tokens = grid[0] * grid[1] / (patch_cfg.merge * patch_cfg.merge),
            .hash = pic.identity.withGrid(bytes_hash, grid),
            .raw = .{ .rgb = .{ .frame0 = rgb.pixels, .frame1 = null, .width = @intCast(rgb.width), .height = @intCast(rgb.height), .stride = rgb.width * 3 } },
        };
    }
    const p = try settings.prepare(io, gpa, bytes, cap);
    return .{
        .pixels = p.pixels,
        .gh = p.gh,
        .gw = p.gw,
        .at = 0,
        .tokens = p.tokens,
        .hash = p.hash,
        .raw = null,
    };
}

fn freeImage(gpa: std.mem.Allocator, im: lanes.stream.Image) void {
    if (im.pixels.len > 0) gpa.free(im.pixels);
    if (im.raw) |r| switch (r) {
        .jpeg => |jb| gpa.free(jb.bytes),
        .rgb => |rb| {
            gpa.free(rb.frame0);
            if (rb.frame1) |f1| gpa.free(f1);
        },
    };
}

fn encodeChunked(tower: *qwen_vision.Tower, images: []const lanes.stream.Image, out_ptr: u64, out_hidden: usize) !usize {
    var i: usize = 0;
    var tok_off: usize = 0;
    var chunks: usize = 0;
    while (i < images.len) {
        var j = i;
        var patches: usize = 0;
        var chunk_toks: usize = 0;
        const patch_cap = tower.maxBatchPatches();
        while (j < images.len) {
            const p = @as(usize, images[j].gh) * images[j].gw;
            if (j > i and patches + p > patch_cap) break;
            patches += p;
            chunk_toks += images[j].tokens;
            j += 1;
        }
        const byte_off = tok_off * out_hidden * 2;
        try tower.encodeBatchImages(images[i..j], out_ptr + byte_off);
        tok_off += chunk_toks;
        chunks += 1;
        i = j;
    }
    return chunks;
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var model_dir: []const u8 = "./models/qwen4-35b-a3b-nvfp4";
    var assets_dir: []const u8 = "./assets";
    var workload_name: []const u8 = "all";
    var warmup: usize = 1;
    var reps: usize = 5;
    var per_req_alloc: bool = false;
    var force_cpu_prep: bool = false;
    var profile_rep: bool = false;
    var save_golden: ?[]const u8 = null;
    var check_golden: ?[]const u8 = null;

    var ai: usize = 1;
    while (ai < args.len) : (ai += 1) {
        const a = args[ai];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            usage();
            return 0;
        } else if (std.mem.eql(u8, a, "--model") and ai + 1 < args.len) {
            ai += 1;
            model_dir = args[ai];
        } else if (std.mem.eql(u8, a, "--assets") and ai + 1 < args.len) {
            ai += 1;
            assets_dir = args[ai];
        } else if (std.mem.eql(u8, a, "--workload") and ai + 1 < args.len) {
            ai += 1;
            workload_name = args[ai];
        } else if (std.mem.eql(u8, a, "--warmup") and ai + 1 < args.len) {
            ai += 1;
            warmup = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, a, "--reps") and ai + 1 < args.len) {
            ai += 1;
            reps = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, a, "--per-req-alloc")) {
            per_req_alloc = true;
        } else if (std.mem.eql(u8, a, "--cpu-prep")) {
            force_cpu_prep = true;
        } else if (std.mem.eql(u8, a, "--profile-rep")) {
            profile_rep = true;
        } else if (std.mem.eql(u8, a, "--save-golden") and ai + 1 < args.len) {
            ai += 1;
            save_golden = args[ai];
        } else if (std.mem.eql(u8, a, "--check-golden") and ai + 1 < args.len) {
            ai += 1;
            check_golden = args[ai];
        } else {
            std.debug.print("unknown arg: {s}\n", .{a});
            usage();
            return 2;
        }
    }

    const t_load0 = std.Io.Clock.awake.now(io).toNanoseconds();
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();

    const settings = (try qwen_vision.Settings.read(gpa, io, model_dir)) orelse return error.NoVisionTower;
    const tower = try qwen_vision.Tower.load(gpa, io, &driver, stream, model_dir, settings.tower);
    defer tower.deinit();
    try stream.synchronize();
    const load_ms: f64 = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t_load0)) / 1e6;

    std.debug.print(
        "YARDSTICK_INIT {{\"load_ms\":{d:.2},\"hidden\":{d},\"depth\":{d},\"intermediate\":{d},\"out_hidden\":{d},\"max_patches\":{d},\"gpu_prep\":{},\"nvjpeg\":{},\"mx8\":{},\"per_req_alloc\":{},\"cpu_prep\":{}}}\n",
        .{ load_ms, settings.tower.hidden, settings.tower.depth, settings.tower.intermediate, settings.tower.out_hidden, tower.maxBatchPatches(), tower.gpuPrepOn(), tower.nvjpegOn(), tower.mx8_on, per_req_alloc, force_cpu_prep },
    );

    if (save_golden) |gdir| {
        std.Io.Dir.cwd().createDirPath(io, gdir) catch {};
    }

    for (all_workloads) |spec| {
        if (!std.mem.eql(u8, workload_name, "all") and !std.mem.eql(u8, workload_name, spec.name)) continue;

        // Read JPEG files from disk once (outside timed GPU encode loop)
        const raw_files = try gpa.alloc([]u8, spec.count);
        defer {
            for (raw_files) |b| gpa.free(b);
            gpa.free(raw_files);
        }
        var total_jpeg_bytes: usize = 0;
        for (0..spec.count) |fi| {
            var path_buf: [512]u8 = undefined;
            const fpath = try std.fmt.bufPrint(&path_buf, "{s}/{s}/frame_{d:0>2}.jpg", .{ assets_dir, spec.subdir, fi });
            raw_files[fi] = try std.Io.Dir.cwd().readFileAlloc(io, fpath, gpa, .limited(32 << 20));
            total_jpeg_bytes += raw_files[fi].len;
        }

        const t_prep0 = std.Io.Clock.awake.now(io).toNanoseconds();
        const images = try gpa.alloc(lanes.stream.Image, spec.count);
        defer {
            for (images) |im| freeImage(gpa, im);
            gpa.free(images);
        }
        var total_tokens: usize = 0;
        var total_patches: usize = 0;
        for (0..spec.count) |fi| {
            images[fi] = try prepareOne(gpa, io, settings, tower, raw_files[fi], force_cpu_prep);
            total_tokens += images[fi].tokens;
            total_patches += @as(usize, images[fi].gh) * images[fi].gw;
        }
        const prep_ms: f64 = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t_prep0)) / 1e6;

        const out_elems = total_tokens * settings.tower.out_hidden;
        const out_bytes = out_elems * 2;
        var persistent_out = try cuda.DeviceBuffer.alloc(&driver, out_bytes);
        defer persistent_out.free();

        var chunks: usize = 0;
        // Warmup reps
        for (0..warmup) |_| {
            chunks = try encodeChunked(tower, images, persistent_out.ptr, settings.tower.out_hidden);
            try stream.synchronize();
        }

        // Timed reps
        const rep_ms = try gpa.alloc(f64, reps);
        defer gpa.free(rep_ms);
        const rep_alloc_ms = try gpa.alloc(f64, reps);
        defer gpa.free(rep_alloc_ms);

        const ProfFn = *const fn () callconv(.c) cuda.abi.Result;
        const prof_start = if (profile_rep) driver.lib.lookup(ProfFn, "cuProfilerStart") else null;
        const prof_stop = if (profile_rep) driver.lib.lookup(ProfFn, "cuProfilerStop") else null;
        for (0..reps) |r| {
            if (profile_rep and r == 0) {
                if (prof_start) |f| _ = f();
            }
            const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
            if (per_req_alloc) {
                var tmp_out = try cuda.DeviceBuffer.alloc(&driver, out_bytes);
                const t_after_alloc = std.Io.Clock.awake.now(io).toNanoseconds();
                chunks = try encodeChunked(tower, images, tmp_out.ptr, settings.tower.out_hidden);
                try stream.synchronize();
                // Copy last rep into persistent_out for golden verification
                if (r + 1 == reps) {
                    try persistent_out.copyFrom(0, tmp_out.ptr, out_bytes, stream.handle);
                    try stream.synchronize();
                }
                const t_before_free = std.Io.Clock.awake.now(io).toNanoseconds();
                tmp_out.free();
                const t1 = std.Io.Clock.awake.now(io).toNanoseconds();
                rep_ms[r] = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
                rep_alloc_ms[r] = @as(f64, @floatFromInt((t_after_alloc - t0) + (t1 - t_before_free))) / 1e6;
            } else {
                chunks = try encodeChunked(tower, images, persistent_out.ptr, settings.tower.out_hidden);
                try stream.synchronize();
                const t1 = std.Io.Clock.awake.now(io).toNanoseconds();
                rep_ms[r] = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
                rep_alloc_ms[r] = 0.0;
            }
            if (profile_rep and r == 0) {
                if (prof_stop) |f| _ = f();
            }
        }

        // Download final BF16 embeddings for integrity + golden checks
        const host_bf16 = try gpa.alloc(u16, out_elems);
        defer gpa.free(host_bf16);
        try persistent_out.download(0, std.mem.sliceAsBytes(host_bf16));

        var nan_cnt: usize = 0;
        var inf_cnt: usize = 0;
        var norm_sq: f64 = 0.0;
        for (host_bf16) |u| {
            const v = bf16ToF32(u);
            if (std.math.isNan(v)) {
                nan_cnt += 1;
            } else if (std.math.isInf(v)) {
                inf_cnt += 1;
            } else {
                norm_sq += @as(f64, v) * @as(f64, v);
            }
        }
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(host_bf16), &digest, .{});
        var hex: [64]u8 = undefined;
        const alphabet = "0123456789abcdef";
        for (digest, 0..) |b, di| {
            hex[di * 2] = alphabet[b >> 4];
            hex[di * 2 + 1] = alphabet[b & 0x0f];
        }

        if (save_golden) |gdir| {
            var gbuf: [512]u8 = undefined;
            const gpath = try std.fmt.bufPrint(&gbuf, "{s}/{s}.bf16", .{ gdir, spec.name });
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = gpath, .data = std.mem.sliceAsBytes(host_bf16) });
        }

        var has_golden = false;
        var cos_sim: f64 = 1.0;
        var rmse: f64 = 0.0;
        var max_abs: f64 = 0.0;
        if (check_golden) |gdir| {
            var gbuf: [512]u8 = undefined;
            const gpath = try std.fmt.bufPrint(&gbuf, "{s}/{s}.bf16", .{ gdir, spec.name });
            const gbytes = try std.Io.Dir.cwd().readFileAlloc(io, gpath, gpa, .limited(256 << 20));
            defer gpa.free(gbytes);
            if (gbytes.len != out_bytes) return error.GoldenSizeMismatch;
            const g_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, gbytes));
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            var sq_err: f64 = 0.0;
            for (host_bf16, g_u16) |ua, ub| {
                const a: f64 = @floatCast(bf16ToF32(ua));
                const b: f64 = @floatCast(bf16ToF32(ub));
                dot += a * b;
                na += a * a;
                nb += b * b;
                const d = @abs(a - b);
                sq_err += d * d;
                if (d > max_abs) max_abs = d;
            }
            cos_sim = if (na > 0 and nb > 0) dot / (@sqrt(na) * @sqrt(nb)) else 0.0;
            rmse = @sqrt(sq_err / @as(f64, @floatFromInt(out_elems)));
            has_golden = true;
        }

        // Compute stats over rep_ms
        const sorted = try gpa.dupe(f64, rep_ms);
        defer gpa.free(sorted);
        std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
        var sum_ms: f64 = 0.0;
        var sum_alloc: f64 = 0.0;
        for (rep_ms, rep_alloc_ms) |m, am| {
            sum_ms += m;
            sum_alloc += am;
        }
        const mean_ms = if (reps > 0) sum_ms / @as(f64, @floatFromInt(reps)) else 0.0;
        const mean_alloc_ms = if (reps > 0) sum_alloc / @as(f64, @floatFromInt(reps)) else 0.0;
        const median_ms = if (reps > 0) sorted[reps / 2] else 0.0;
        const min_ms = if (reps > 0) sorted[0] else 0.0;
        const max_ms = if (reps > 0) sorted[reps - 1] else 0.0;
        var var_ms: f64 = 0.0;
        for (rep_ms) |m| var_ms += (m - mean_ms) * (m - mean_ms);
        const std_ms = if (reps > 1) @sqrt(var_ms / @as(f64, @floatFromInt(reps - 1))) else 0.0;
        const cv_pct = if (mean_ms > 0) (std_ms / mean_ms) * 100.0 else 0.0;
        const fps = if (median_ms > 0) (@as(f64, @floatFromInt(spec.count)) * 1000.0) / median_ms else 0.0;
        const vtok_s = if (median_ms > 0) (@as(f64, @floatFromInt(total_tokens)) * 1000.0) / median_ms else 0.0;

        std.debug.print(
            "YARDSTICK {{\"workload\":\"{s}\",\"frames\":{d},\"patches\":{d},\"vis_tokens\":{d},\"chunks\":{d},\"jpeg_kb\":{d:.1},\"prep_ms\":{d:.2},\"mean_ms\":{d:.2},\"median_ms\":{d:.2},\"min_ms\":{d:.2},\"max_ms\":{d:.2},\"std_ms\":{d:.2},\"cv_pct\":{d:.2},\"alloc_ms\":{d:.2},\"frames_per_s\":{d:.2},\"vis_tok_per_s\":{d:.1},\"nan\":{d},\"inf\":{d},\"l2_norm\":{d:.2},\"sha256\":\"{s}\",\"golden\":{},\"cos_sim\":{d:.7},\"rmse\":{d:.6},\"max_abs\":{d:.6},\"reps_ms\":[",
            .{ spec.name, spec.count, total_patches, total_tokens, chunks, @as(f64, @floatFromInt(total_jpeg_bytes)) / 1024.0, prep_ms, mean_ms, median_ms, min_ms, max_ms, std_ms, cv_pct, mean_alloc_ms, fps, vtok_s, nan_cnt, inf_cnt, @sqrt(norm_sq), hex[0..16], has_golden, cos_sim, rmse, max_abs },
        );
        for (rep_ms, 0..) |m, ri| std.debug.print("{s}{d:.2}", .{ if (ri == 0) "" else ",", m });
        std.debug.print("]}}\n", .{});
    }

    return 0;
}

