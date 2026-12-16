//! A video's frames to Qwen-VL tower patches as transformers 5.17's Qwen3VLVideoProcessor makes them from PyAV's.
const std = @import("std");
const picture = @import("../picture/picture.zig");
const Config = @import("config.zig").Config;

pub const Error = error{ VideoTooShort, VideoTooLarge, BadVideo, OutOfMemory };

/// The processor's sampling: two frames a second, at least `min_frames` and at most `max_frames`.
pub const fps = 2.0;
pub const min_frames = 4;
pub const max_frames = 768;

fn fastExpandEnabled() bool {
    const raw = std.c.getenv("TF_THOR_V166_MP4_FAST_EXPAND") orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

/// A decoded video's facts (the PyAV loader's VideoMetadata) and its frames on request.
pub const Source = struct {
    frames: u64,
    rate_num: u64,
    rate_den: u64,
    width: u32,
    height: u32,
    ctx: *anyopaque,
    /// The frames at `indices` (ascending, distinct), each handed to `sink` in order as RGB rows `stride` bytes apart.
    decode: *const fn (ctx: *anyopaque, indices: []const u32, sink: *Sink) anyerror!void,

    fn rate(s: Source) f64 {
        return @as(f64, @floatFromInt(s.rate_num)) / @as(f64, @floatFromInt(s.rate_den));
    }
};

/// Where decoded frames go: each resized to the plan's size, or copied raw at native resolution for GPU resize.
pub const Sink = struct {
    plan: *const Plan,
    frames: []u8, // [distinct frames, h, w, 3] or [distinct frames, height, width, 3] when raw_copy
    scratch: std.mem.Allocator,
    got: usize = 0,
    raw_copy: bool = false,
    /// Optional V16.6 cache-hot per-frame Wyhash output (computed inline right after copy while frame is in L2).
    frame_hashes: ?[]u64 = null,
    /// Optional V19 Stage A1 AnnexB clip blob captured when `stride == 0` with magic `"TFNVDEC1"`.
    nvdec_blob: ?[]u8 = null,

    /// The plan's next distinct frame, `w` x `h` RGB rows `stride` bytes apart (or `stride == 0` for `TFNVDEC1` AnnexB).
    pub fn take(s: *Sink, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) Error!void {
        const p = s.plan;
        if (stride == 0) {
            if (!s.raw_copy or k != 0 or s.got != 0 or w != p.width or h != p.height) return error.BadVideo;
            if (rgb.len < 64 or !std.mem.eql(u8, rgb[0..8], "TFNVDEC1")) return error.BadVideo;
            s.nvdec_blob = try s.scratch.dupe(u8, rgb);
            s.got = p.distinct.len;
            return;
        }
        if (k != s.got or k >= p.distinct.len or w != p.width or h != p.height) return error.BadVideo;
        if (s.raw_copy) {
            const row_b = @as(usize, w) * 3;
            const fbytes = @as(usize, h) * row_b;
            if (s.frames.len == 0) {
                s.frames = try s.scratch.alloc(u8, fbytes * p.distinct.len);
            }
            const dst = s.frames[k * fbytes ..][0..fbytes];
            if (stride == row_b) {
                @memcpy(dst, rgb[0..fbytes]);
            } else {
                for (0..h) |y| @memcpy(dst[y * row_b ..][0..row_b], rgb[y * stride ..][0..row_b]);
            }
            if (s.frame_hashes) |fh| {
                // Hash 100% of frame bytes while hot in L2 cache (~12x faster than SHA-256, 0 thread spawns, 0 DRAM re-read).
                fh[k] = std.hash.Wyhash.hash(0x9e1d, dst);
            }
            s.got += 1;
            return;
        }
        const dst = s.frames[k * p.frameBytes() ..][0..p.frameBytes()];
        // torchvision's uint8 resize
        try picture.resample.into(s.scratch, .torch, .{ .pixels = rgb, .width = w, .height = h, .stride = stride }, p.w, p.h, dst);
        s.got += 1;
    }
};

/// What a video becomes before any frame is decoded.
pub const Plan = struct {
    indices: []u32, // the sampled frames in order, repeats kept (np.linspace(...).round())
    distinct: []u32, // the frames decoded: indices without repeats, ascending
    times: []f64, // one a pair: the mean of its two frames' times (_calculate_timestamps)
    width: u32,
    height: u32,
    h: u32, // the resized frame
    w: u32,

    fn frameBytes(p: Plan) usize {
        return @as(usize, p.h) * p.w * 3;
    }

    pub fn pairs(p: Plan) usize {
        return (p.indices.len + 1) / 2;
    }
};

/// numpy's round: a half goes to the even neighbour.
fn roundEven(x: f64) f64 {
    const r = @round(x);
    return if (@abs(x - @trunc(x)) == 0.5 and @mod(r, 2) != 0) r - std.math.sign(x) else r;
}

/// sample_frames: int(total / rate * fps) frames, clamped, at np.linspace(0, total - 1, n).round().
pub fn sample(a: std.mem.Allocator, s: Source, most: u32) Error![]u32 {
    if (s.frames == 0 or s.rate_num == 0 or s.rate_den == 0) return error.VideoTooShort;
    const want: u64 = @intFromFloat(@as(f64, @floatFromInt(s.frames)) / s.rate() * fps);
    const n: u64 = @min(@max(want, min_frames), @min(max_frames, most), s.frames);
    if (n < 2) return error.VideoTooShort;
    const out = try a.alloc(u32, n);
    const last: f64 = @floatFromInt(s.frames - 1);
    const steps: f64 = @floatFromInt(n - 1);
    for (out, 0..) |*o, i| o.* = @intFromFloat(roundEven(if (i == n - 1) last else @as(f64, @floatFromInt(i)) * (last / steps)));
    return out;
}

/// The video processor's smart_resize(num_frames, height, width, temporal_factor=2, factor) at `min_px`..`max_px`.
pub fn smartResize(frames: u64, height: u32, width: u32, factor: u32, temporal: u32, min_px: u64, max_px: u64) Error![2]u32 {
    if (frames < temporal) return error.VideoTooShort;
    const f: f64 = @floatFromInt(factor);
    var h: f64 = @floatFromInt(height);
    var w: f64 = @floatFromInt(width);
    if (h < f or w < f) {
        const scale = @max(f / h, f / w);
        h = @trunc(h * scale);
        w = @trunc(w * scale);
    }
    if (@max(h, w) / @min(h, w) > 200) return error.VideoTooLarge;
    const t: f64 = @floatFromInt(frames);
    const tf: f64 = @floatFromInt(temporal);
    var hb = roundEven(h / f) * f;
    var wb = roundEven(w / f) * f;
    const tb = roundEven(t / tf) * tf;
    if (tb * hb * wb > @as(f64, @floatFromInt(max_px))) {
        const beta = @sqrt(t * h * w / @as(f64, @floatFromInt(max_px)));
        hb = @max(f, @floor(h / beta / f) * f);
        wb = @max(f, @floor(w / beta / f) * f);
    } else if (tb * hb * wb < @as(f64, @floatFromInt(min_px))) {
        const beta = @sqrt(@as(f64, @floatFromInt(min_px)) / (t * h * w));
        hb = @ceil(h * beta / f) * f;
        wb = @ceil(w * beta / f) * f;
    }
    return .{ @intFromFloat(hb), @intFromFloat(wb) };
}

/// What `s` becomes at most `max_tokens` tokens and `most` sampled frames.
pub fn plan(a: std.mem.Allocator, s: Source, c: Config, max_tokens: u32, most: u32) Error!Plan {
    const indices = try sample(a, s, most);
    // a pair's token is `temporal` frames of factor x factor pixels: the budget caps the clip's pixels
    const per_token: u64 = @as(u64, c.temporal) * c.factor() * c.factor();
    const top = @min(c.max_pixels, @as(u64, max_tokens) * per_token);
    const size = try smartResize(indices.len, s.height, s.width, c.factor(), c.temporal, @min(c.min_pixels, top), top);
    var distinct: std.ArrayList(u32) = .empty;
    for (indices) |i| if (distinct.items.len == 0 or distinct.items[distinct.items.len - 1] != i) try distinct.append(a, i);
    const times = try a.alloc(f64, (indices.len + 1) / 2);
    const r = s.rate();
    for (times, 0..) |*t, g| {
        const second = indices[@min(2 * g + 1, indices.len - 1)]; // the last index repeated to an even count
        t.* = (@as(f64, @floatFromInt(indices[2 * g])) / r + @as(f64, @floatFromInt(second)) / r) / 2;
    }
    return .{ .indices = indices, .distinct = distinct.items, .times = times, .width = s.width, .height = s.height, .h = size[0], .w = size[1] };
}

/// One pair of frames ready for the tower.
pub const Pair = struct {
    pixels: []f32,
    gh: u32,
    gw: u32,
    tokens: u32,
    hash: u64,
    raw_f0: ?[]const u8 = null,
    raw_f1: ?[]const u8 = null,
    raw_w: u32 = 0,
    raw_h: u32 = 0,
    raw_stride: usize = 0,
};
pub const Prepared = struct { groups: []Pair, times: []f64 };

/// `s` decoded, resized as it decodes, then normalized and cut into pairs (allocated in `a`).
pub fn prepare(a: std.mem.Allocator, s: Source, c: Config, max_tokens: u32, most: u32) anyerror!Prepared {
    const p = try plan(a, s, c, max_tokens, most);
    const frames = try a.alloc(u8, p.distinct.len * p.frameBytes());
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    var sink: Sink = .{ .plan = &p, .frames = frames, .scratch = arena.allocator() };
    try s.decode(s.ctx, p.distinct, &sink);
    if (sink.got != p.distinct.len) return error.BadVideo;
    return .{ .groups = try patchify(a, p, frames, c), .times = p.times };
}

fn hashFramesRange(frames: []const u8, fbytes: usize, hashes: []u64, k0: usize, k1: usize) void {
    for (k0..k1) |k| {
        hashes[k] = picture.identity.ofBytes(0x9e1d, frames[k * fbytes ..][0..fbytes]);
    }
}

/// Fast GPU-preprocess video path: skips CPU bicubic resize and CPU f32 patchify, keeping packed RGB u8 frames.
pub fn prepareRaw(a: std.mem.Allocator, s: Source, c: Config, max_tokens: u32, most: u32) anyerror!Prepared {
    return prepareRawWithMode(a, s, c, max_tokens, most, fastExpandEnabled());
}

pub fn prepareRawWithMode(a: std.mem.Allocator, s: Source, c: Config, max_tokens: u32, most: u32, fast_hash: bool) anyerror!Prepared {
    const p = try plan(a, s, c, max_tokens, most);
    const raw_fbytes: u64 = @as(u64, p.width) * p.height * 3;
    const total_raw: u64 = raw_fbytes * p.distinct.len;
    // Cap raw host frame buffer at 512 MB; larger multi-minute 4K clips fall back to resized CPU frames.
    if (total_raw > 512 << 20) {
        const frames = try a.alloc(u8, p.distinct.len * p.frameBytes());
        var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
        defer arena.deinit();
        var sink: Sink = .{ .plan = &p, .frames = frames, .scratch = arena.allocator() };
        try s.decode(s.ctx, p.distinct, &sink);
        if (sink.got != p.distinct.len) return error.BadVideo;
        return .{ .groups = try patchify(a, p, frames, c), .times = p.times };
    }
    const ndist = p.distinct.len;
    const frame_hashes = try a.alloc(u64, ndist);
    var sink: Sink = .{
        .plan = &p,
        .frames = &.{}, // V19: lazily allocated on first stride>0 RGB callback (zero 22 MB alloc on NVDEC fast path!)
        .scratch = a,
        .raw_copy = true,
        .frame_hashes = if (fast_hash) frame_hashes else null,
    };
    try s.decode(s.ctx, p.distinct, &sink);
    if (sink.got != p.distinct.len) return error.BadVideo;
    const P = c.patch;
    const M = c.merge;
    const gh = p.h / P;
    const gw = p.w / P;
    const npairs = p.pairs();
    if (sink.nvdec_blob) |blob| {
        const NvdecClipHdr = extern struct {
            magic: [8]u8,
            codec_id: u32,
            color_space: u32,
            full_range: u32,
            n_pkts: u32,
            annexb_len: u64,
            mp4_ptr: u64,
            mp4_len: u64,
            reserved: [16]u8,
        };
        const NvdecPairHdr = extern struct {
            magic: [8]u8 = "TFNVDEC1".*,
            pair_idx: u32 = 0,
            total_pairs: u32 = 0,
            frame0_idx: u32 = 0,
            frame1_idx: u32 = 0,
            stream_hash_lo: u64 = 0,
            stream_hash_hi: u64 = 0,
            clip_ptr: u64 = 0,
            clip_len: u64 = 0,
            distinct_ptr: u64 = 0,
            indices_ptr: u64 = 0,
            distinct_len: u32 = 0,
            indices_len: u32 = 0,
            gh: u32 = 0,
            gw: u32 = 0,
            reserved: u64 = 0,
        };
        var ch: NvdecClipHdr = undefined;
        @memcpy(std.mem.asBytes(&ch), blob[0..@sizeOf(NvdecClipHdr)]);
        const offs_bytes: usize = (@as(usize, ch.n_pkts) + 1) * @sizeOf(u32);
        const annexb_start = @sizeOf(NvdecClipHdr) + offs_bytes;
        const annexb_end = @min(blob.len, annexb_start + @as(usize, @intCast(ch.annexb_len)));
        const annexb = blob[annexb_start..annexb_end];
        const h_lo = std.hash.Wyhash.hash(0x9e1d, annexb);
        const h_hi = std.hash.Wyhash.hash(0x517cc1b727220a95, annexb);
        const hdrs = try a.alloc(NvdecPairHdr, npairs);
        const out = try a.alloc(Pair, npairs);
        for (out, 0..) |*pair, g| {
            const f0_idx = p.indices[2 * g];
            const f1_idx = p.indices[@min(2 * g + 1, p.indices.len - 1)];
            hdrs[g] = .{
                .pair_idx = @intCast(g),
                .total_pairs = @intCast(npairs),
                .frame0_idx = f0_idx,
                .frame1_idx = f1_idx,
                .stream_hash_lo = h_lo,
                .stream_hash_hi = h_hi,
                .clip_ptr = @intFromPtr(blob.ptr),
                .clip_len = blob.len,
                .distinct_ptr = @intFromPtr(p.distinct.ptr),
                .indices_ptr = @intFromPtr(p.indices.ptr),
                .distinct_len = @intCast(p.distinct.len),
                .indices_len = @intCast(p.indices.len),
                .gh = gh,
                .gw = gw,
            };
            const mix = h_lo ^ (h_hi *% 0x9e3779b97f4a7c15) ^ (@as(u64, f0_idx) *% 0xbf58476d1ce4e5b9) ^ (@as(u64, f1_idx) *% 0x94d049bb133111eb);
            pair.* = .{
                .pixels = &.{},
                .gh = gh,
                .gw = gw,
                .tokens = gh * gw / (M * M),
                .hash = picture.identity.withGrid(mix, .{ gh, gw }),
                .raw_f0 = std.mem.asBytes(&hdrs[g]),
                .raw_f1 = blob,
                .raw_w = p.width,
                .raw_h = p.height,
                .raw_stride = 0,
            };
        }
        return .{ .groups = out, .times = p.times };
    }
    const frames = sink.frames;
    const fbytes: usize = @intCast(raw_fbytes);
    if (!fast_hash) {
        if (ndist <= 1 or fbytes < 131072) {
            hashFramesRange(frames, fbytes, frame_hashes, 0, ndist);
        } else {
            const nw: usize = @min(@as(usize, 12), ndist);
            var threads: [11]?std.Thread = @splat(null);
            const chunk = (ndist + nw - 1) / nw;
            for (1..nw) |wi| {
                const k0 = wi * chunk;
                const k1 = @min(ndist, k0 + chunk);
                if (k0 >= k1) continue;
                threads[wi - 1] = std.Thread.spawn(.{}, hashFramesRange, .{ frames, fbytes, frame_hashes, k0, k1 }) catch blk: {
                    hashFramesRange(frames, fbytes, frame_hashes, k0, k1);
                    break :blk null;
                };
            }
            hashFramesRange(frames, fbytes, frame_hashes, 0, @min(ndist, chunk));
            for (threads) |th| if (th) |x| x.join();
        }
    }
    const out = try a.alloc(Pair, npairs);
    for (out, 0..) |*pair, g| {
        const slot0 = std.mem.indexOfScalar(u32, p.distinct, p.indices[2 * g]).?;
        const slot1 = std.mem.indexOfScalar(u32, p.distinct, p.indices[@min(2 * g + 1, p.indices.len - 1)]).?;
        const f0 = frames[slot0 * fbytes ..][0..fbytes];
        const f1 = frames[slot1 * fbytes ..][0..fbytes];
        const h0 = frame_hashes[slot0];
        const h1 = frame_hashes[slot1];
        const h = picture.identity.withGrid(h0 ^ (h1 *% 0x9e3779b97f4a7c15), .{ gh, gw });
        pair.* = .{
            .pixels = &.{},
            .gh = gh,
            .gw = gw,
            .tokens = gh * gw / (M * M),
            .hash = h,
            .raw_f0 = f0,
            .raw_f1 = if (slot1 == slot0) null else f1,
            .raw_w = p.width,
            .raw_h = p.height,
            .raw_stride = @as(usize, p.width) * 3,
        };
    }
    return .{ .groups = out, .times = p.times };
}

fn fillPair(p: Plan, frames: []const u8, c: Config, lut: *const [3][256]f32, pair: *Pair, g: usize) void {
    const P = c.patch;
    const M = c.merge;
    const gh = p.h / P;
    const gw = p.w / P;
    const width = c.patchWidth();
    const fbytes = p.frameBytes();
    var slot: [2]usize = undefined;
    for (&slot, 0..) |*k, t| k.* = std.mem.indexOfScalar(u32, p.distinct, p.indices[@min(2 * g + t, p.indices.len - 1)]).?;
    const f0 = frames[slot[0] * fbytes ..][0..fbytes];
    const f1 = frames[slot[1] * fbytes ..][0..fbytes];
    const px = pair.pixels;
    var row: usize = 0;
    for (0..gh / M) |wy| for (0..gw / M) |wx| for (0..M) |my| for (0..M) |mx| {
        const dst = px[row * width ..][0..width];
        const y0 = (wy * M + my) * P;
        const x0 = (wx * M + mx) * P;
        for (0..3) |ch| {
            const ch_lut = &lut[ch];
            for (0..c.temporal) |t| {
                const fr = if (t == 0) f0 else f1;
                const base = (ch * c.temporal + t) * P * P;
                for (0..P) |dy| {
                    var src_i = ((y0 + dy) * p.w + x0) * 3 + ch;
                    const dst_row = dst[base + dy * P ..][0..P];
                    for (0..P) |dx| {
                        dst_row[dx] = ch_lut[fr[src_i]];
                        src_i += 3;
                    }
                }
            }
        }
        row += 1;
    };
    pair.hash = picture.identity.withGrid(picture.identity.ofBytes(0x9e1d, std.mem.sliceAsBytes(px)), .{ gh, gw });
}

fn fillPairsRange(p: Plan, frames: []const u8, c: Config, lut: *const [3][256]f32, out: []Pair, g0: usize, g1: usize) void {
    for (g0..g1) |g| fillPair(p, frames, c, lut, &out[g], g);
}

/// Each pair's patches in merge order, [channel, frame, y, x], normalized by the fused rescale; odd last frame twice.
pub fn patchify(a: std.mem.Allocator, p: Plan, frames: []const u8, c: Config) Error![]Pair {
    const P = c.patch;
    const M = c.merge;
    const gh = p.h / P;
    const gw = p.w / P;
    const width = c.patchWidth();
    const lut = picture.normalize.table(.fused, c.rescale, c.mean, c.std); // the fast processors' fused rescale
    const npairs = p.pairs();
    const out = try a.alloc(Pair, npairs);
    for (out) |*pair| {
        const px = try a.alloc(f32, @as(usize, gh) * gw * width);
        pair.* = .{ .pixels = px, .gh = gh, .gw = gw, .tokens = gh * gw / (M * M), .hash = 0 };
    }
    if (npairs <= 1 or @as(usize, gh) * gw < 512) {
        fillPairsRange(p, frames, c, &lut, out, 0, npairs);
        return out;
    }
    const nw: usize = @min(@as(usize, 8), npairs);
    var threads: [7]?std.Thread = @splat(null);
    const chunk = (npairs + nw - 1) / nw;
    for (1..nw) |wi| {
        const g0 = wi * chunk;
        const g1 = @min(npairs, g0 + chunk);
        if (g0 >= g1) continue;
        threads[wi - 1] = std.Thread.spawn(.{}, fillPairsRange, .{ p, frames, c, &lut, out, g0, g1 }) catch blk: {
            fillPairsRange(p, frames, c, &lut, out, g0, g1);
            break :blk null;
        };
    }
    fillPairsRange(p, frames, c, &lut, out, 0, @min(npairs, chunk));
    for (threads) |th| if (th) |x| x.join();
    return out;
}

test "sampling: two frames a second over the clip, at least four, the last frame last" {
    const a = std.testing.allocator;
    var ctx: u8 = 0;
    const decode = struct {
        fn f(_: *anyopaque, _: []const u32, _: *Sink) anyerror!void {}
    }.f;
    const ten: Source = .{ .frames = 300, .rate_num = 30, .rate_den = 1, .width = 64, .height = 64, .ctx = &ctx, .decode = decode };
    const s = try sample(a, ten, 768);
    defer a.free(s);
    try std.testing.expectEqual(@as(usize, 20), s.len);
    try std.testing.expectEqual(@as(u32, 0), s[0]);
    try std.testing.expectEqual(@as(u32, 299), s[19]);
    try std.testing.expectEqual(@as(u32, 16), s[1]); // 15.736 rounds up
    const one: Source = .{ .frames = 30, .rate_num = 30, .rate_den = 1, .width = 64, .height = 64, .ctx = &ctx, .decode = decode };
    const f = try sample(a, one, 768);
    defer a.free(f);
    try std.testing.expectEqualSlices(u32, &.{ 0, 10, 19, 29 }, f); // 9.67, 19.33 round to the nearest
}

test "smart_resize keeps the clip's pixels inside the bounds, in multiples of the factor" {
    try std.testing.expectEqual([2]u32{ 352, 640 }, try smartResize(20, 360, 640, 32, 2, 65536, 16777216));
    const big = try smartResize(20, 1080, 1920, 32, 2, 65536, 16777216); // 20 x 1088 x 1920 is past the bound
    try std.testing.expect(20 * @as(u64, big[0]) * big[1] <= 16777216 and big[0] % 32 == 0 and big[1] % 32 == 0);
    try std.testing.expectError(error.VideoTooShort, smartResize(1, 64, 64, 32, 2, 1, 1 << 30));
}

test "V16.6 prepareRawWithMode fast inline Wyhash produces exact 62-bit pair hashes and detects 1-byte flips" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg_mod = @import("config.zig");
    const c = (try Config.parse(a, cfg_mod.sample_config, cfg_mod.sample_preprocessor, cfg_mod.sample_processor)).?;

    const Ctx = struct { flip_frame: ?usize = null };
    const decode = struct {
        fn f(ptr: *anyopaque, indices: []const u32, sink: *Sink) anyerror!void {
            const cx: *const Ctx = @ptrCast(@alignCast(ptr));
            var buf: [64 * 64 * 3]u8 = undefined;
            for (indices, 0..) |idx, k| {
                @memset(&buf, @truncate(idx +% 17));
                if (cx.flip_frame != null and cx.flip_frame.? == k) buf[4096] ^= 1;
                try sink.take(k, &buf, 64, 64, 64 * 3);
            }
        }
    }.f;

    var ctx1: Ctx = .{};
    const src1: Source = .{ .frames = 30, .rate_num = 30, .rate_den = 1, .width = 64, .height = 64, .ctx = &ctx1, .decode = decode };
    const p1 = try prepareRawWithMode(a, src1, c, 4096, 768, true);
    const p1_repeat = try prepareRawWithMode(a, src1, c, 4096, 768, true);
    try std.testing.expectEqual(@as(usize, 2), p1.groups.len);
    for (p1.groups, p1_repeat.groups) |g1, g2| {
        try std.testing.expectEqual(g1.hash, g2.hash);
        try std.testing.expect(g1.hash < (@as(u64, 1) << picture.identity.bits));
        try std.testing.expect(g1.raw_f0 != null and g1.raw_f1 != null);
    }

    var ctx2: Ctx = .{ .flip_frame = 2 }; // flip 1 byte in frame 2 (belongs to pair 1, not pair 0)
    const src2: Source = .{ .frames = 30, .rate_num = 30, .rate_den = 1, .width = 64, .height = 64, .ctx = &ctx2, .decode = decode };
    const p2 = try prepareRawWithMode(a, src2, c, 4096, 768, true);
    try std.testing.expectEqual(p1.groups[0].hash, p2.groups[0].hash);
    try std.testing.expect(p1.groups[1].hash != p2.groups[1].hash);
}
