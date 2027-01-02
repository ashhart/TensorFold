//! The keyed sampler's device steps on one stream: topk_keys.cu candidates, sampling.cu packed rows and statistics.

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const pipe = @import("sampling_pipe.zig");

/// Registry blank defaults include whitespace-only text; the old exact-string stats reader rejected it.
fn invalidLegacyBlank(raw: ?[]const u8) bool {
    return raw != null and raw.?.len != 0 and std.mem.trim(u8, raw.?, " \t\r\n").len == 0;
}

/// The device steps on one stream: topk_keys.cu (`dsv41_kernels`) and sampling.cu, scratch kept between calls.
pub const Gpu = struct {
    d: *const cuda.Driver,
    stream: cuda.Stream,
    kernels: *const dk.Kernels,
    fns: dk.sampling.Functions,
    bufs: [8]?cuda.DeviceBuffer = @splat(null),
    /// nucleus statistics over every SM when the fatbin has them, unless TF_DSV41_SAMP_STATS=row (one CTA a row)
    split: bool,
    /// top-k keys of every fp32 bit (topk_keys.cu's wide kernel), else of bf16-valued logits
    wide: bool,
    /// Reusable pinned host stage; only holds a proven-idle buffer (unconfirmed copies go to copy_source.retainPinned).
    download_stage: ?cuda.HostBuffer = null,

    const download_stage_min: usize = 4096;
    const download_stage_cap: usize = 16 << 20;

    /// `wide`: the logits keep every fp32 bit (the release: Kernels.wideLogits), else bf16-valued (EXL3's kit).
    pub fn init(d: *const cuda.Driver, stream: cuda.Stream, kernels: *const dk.Kernels, wide: bool) !Gpu {
        const fns = try dk.sampling.Functions.load(d);
        const row = try rowStats();
        const log = std.log.scoped(.dsv41);
        if (fns.split_missing) |m| {
            if (!quiet) log.warn("sampling: nucleus statistics one CTA a row: the sampling fatbin's {s} did not resolve ({t}); rebuild dsv41_sampling.fatbin from this tree's sampling.cu", .{ m.symbol, m.err });
        } else if (row) {
            log.info("sampling: nucleus statistics one CTA a row (TF_DSV41_SAMP_STATS=row)", .{});
        } else log.info("sampling: nucleus statistics split over every SM ({d} columns a CTA)", .{dk.sampling.Functions.chunk});
        return .{ .d = d, .stream = stream, .kernels = kernels, .fns = fns, .split = fns.split != null and !row, .wide = wide };
    }

    /// TF_DSV41_SAMP_STATS: split (default) | row.
    pub fn rowStats() !bool {
        if (invalidLegacyBlank(@import("sys").environment.rawText("TF_DSV41_SAMP_STATS"))) return error.BadSampStats;
        return @import("sys").environment.read(bool, "TF_DSV41_SAMP_STATS", false) catch return error.BadSampStats;
    }

    pub fn deinit(g: *Gpu) void {
        if (g.download_stage) |*b| {
            b.free();
            g.download_stage = null;
        }
        for (&g.bufs) |*b| if (b.*) |*x| x.free();
        g.fns.unload();
    }

    const vtable_base: pipe.Device.VTable = .{ .top = top, .stats = stats, .scratch = scratch, .download = download, .stream = streamOf, .pad = pad, .upload = upload };
    const vtable_gumbel: pipe.Device.VTable = .{ .top = top, .stats = stats, .scratch = scratch, .download = download, .stream = streamOf, .pad = pad, .gumbel = gumbel, .upload = upload };

    pub fn device(g: *Gpu) pipe.Device {
        return .{ .ptr = g, .vtable = if (g.fns.gumbel != null) &vtable_gumbel else &vtable_base };
    }

    fn self_(p: *anyopaque) *Gpu {
        return @ptrCast(@alignCast(p));
    }

    fn top(p: *anyopaque, lg: u64, n: usize, C: usize, k: usize, id0: u32, out: u64) anyerror!void {
        const g = self_(p);
        const vals = try scratch(p, 5, 4 * n * k);
        const cols = try scratch(p, 6, 8 * n * k);
        try g.kernels.others(g.stream).topKeys(lg, C, n, C, k, vals, cols, g.wide);
        try g.fns.pack(g.stream, vals, cols, n, k, id0, out);
    }

    fn stats(p: *anyopaque, lg: u64, n: usize, C: usize, t: f64, out: u64) anyerror!void {
        const g = self_(p);
        if (!g.split) return g.fns.stats(g.stream, lg, C, n, C, t, out);
        const work = try scratch(p, 7, dk.sampling.Functions.splitScratch(n, C));
        try g.fns.statsSplit(g.stream, lg, C, n, C, t, work, out);
    }

    fn gumbel(p: *anyopaque, lg: u64, n: usize, C: usize, id0: u32, bcast_dev: u64, t: f64, out: u64) anyerror!void {
        const g = self_(p);
        const work = try scratch(p, 7, dk.sampling.Functions.gumbelScratch(n, C));
        try g.fns.gumbelMax(g.stream, lg, C, n, C, id0, bcast_dev, t, work, out);
    }

    pub fn upload(p: *anyopaque, src: []const u8, dst: u64) anyerror!void {
        const g = self_(p);
        try cuda.copy_source.enqueue(g.d, dst, src, g.stream);
    }

    fn scratch(p: *anyopaque, slot: u32, bytes: usize) anyerror!u64 {
        const g = self_(p);
        const b = &g.bufs[slot];
        if (b.* == null or b.*.?.len < bytes) {
            if (b.*) |*x| x.free();
            b.* = null;
            b.* = try cuda.DeviceBuffer.alloc(g.d, bytes);
        }
        return b.*.?.ptr;
    }

    fn ensureDownloadStage(g: *Gpu, bytes: usize) ?*cuda.HostBuffer {
        if (bytes > download_stage_cap) return null;
        if (g.download_stage == null or g.download_stage.?.bytes.len < bytes) {
            if (g.download_stage) |*b| {
                b.free();
                g.download_stage = null;
            }
            const cap = @min(download_stage_cap, @max(bytes, download_stage_min));
            g.download_stage = cuda.HostBuffer.alloc(g.d, cap) catch return null;
        }
        return &g.download_stage.?;
    }

    pub fn download(p: *anyopaque, src: u64, dst: []u8) anyerror!void {
        const g = self_(p);
        if (dst.len == 0) {
            try g.stream.synchronize();
            return;
        }
        if (g.ensureDownloadStage(dst.len)) |stage| {
            try g.d.check(g.d.api.cuMemcpyDtoHAsync_v2(stage.bytes.ptr, src, dst.len, g.stream.handle), "cuMemcpyDtoHAsync");
            g.stream.synchronize() catch |e| {
                const pinned = g.download_stage.?;
                g.download_stage = null;
                cuda.copy_source.retainPinned(g.d, pinned, g.stream);
                return e;
            };
            @memcpy(dst, stage.bytes[0..dst.len]);
            return;
        }
        try g.stream.synchronize();
        try cuda.DeviceBuffer.download(.{ .d = g.d, .ptr = src, .len = dst.len }, 0, dst);
    }

    fn streamOf(p: *anyopaque) cuda.abi.Stream {
        return self_(p).stream.handle;
    }

    fn pad(p: *anyopaque, src: u64, cols: usize, stride: usize, out: u64) anyerror!void {
        const g = self_(p);
        try g.d.check(g.d.api.cuMemsetD32Async(out, @bitCast(-std.math.inf(f32)), stride, g.stream.handle), "cuMemsetD32Async");
        try g.d.check(g.d.api.cuMemcpyDtoDAsync_v2(out, src, 4 * cols, g.stream.handle), "cuMemcpyDtoDAsync");
    }
};
