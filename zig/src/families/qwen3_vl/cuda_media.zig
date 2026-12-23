//! Qwen3-VL per-lane DeepStack visual features and 3D mRoPE plan over shared qwen_vision.Vision.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const vision = @import("qwen_vision");

const DeviceBuffer = cuda.DeviceBuffer;
const StreamImage = lanes.stream.Image;
const Grid = vision.Grid;
const max_patches = vision.max_patches;
const patch_width = vision.patch_width;

pub const deep_taps: usize = 3;

/// Validated image spans, 3D mRoPE positions, and per-lane DeepStack output buffers.
pub const Media = struct {
    gpa: std.mem.Allocator,
    src: []i32 = &.{},
    pos: []i32 = &.{},
    delta: i32 = 0,
    deep_len: usize = 0,
    active_rows: usize = 0,

    pub fn deinit(m: *Media) void {
        m.gpa.free(m.src);
        m.gpa.free(m.pos);
        m.* = .{ .gpa = m.gpa };
    }
};

/// One slot's device buffers for main merged visual features and 3 DeepStack visual feature levels.
pub const SlotFeats = struct {
    main: DeviceBuffer,
    deep: [deep_taps]DeviceBuffer,
    deep_len: usize,

    pub fn alloc(d: *const cuda.Driver, max_tokens: usize, hidden: usize, deep_len: usize) !SlotFeats {
        const bytes = max_tokens * hidden * 2;
        var main = try DeviceBuffer.alloc(d, bytes);
        errdefer main.free();
        var deep: [deep_taps]DeviceBuffer = undefined;
        var made: usize = 0;
        errdefer for (deep[0..made]) |*b| b.free();
        for (0..deep_len) |i| {
            deep[i] = try DeviceBuffer.alloc(d, bytes);
            made += 1;
        }
        return .{ .main = main, .deep = deep, .deep_len = deep_len };
    }

    pub fn free(sf: *SlotFeats) void {
        for (sf.deep[0..sf.deep_len]) |*b| b.free();
        sf.main.free();
    }

    pub fn deepPtr(sf: *const SlotFeats, idx: usize) u64 {
        return if (idx < sf.deep_len) sf.deep[idx].ptr else 0;
    }
};

/// Total device bytes allocated per slot for main + DeepStack vision feature buffers.
pub fn slotFeatureBytes(v: ?*vision.Vision, hidden: usize) usize {
    const t = v orelse return 0;
    const one = @as(usize, t.limits.image_tokens) * hidden * 2;
    return one * (1 + t.tower.c.deepstack_len);
}

/// Validate `images` against `prompt`, compute 3D mRoPE [3][N] and `delta`, and encode uncached images >= `from`.
pub fn prepare(
    gpa: std.mem.Allocator,
    v: *vision.Vision,
    sf: *const SlotFeats,
    prompt: []const u32,
    images: []const StreamImage,
    from: usize,
    is_cancelled: *const fn (*anyopaque) bool,
    cancel_ctx: *anyopaque,
) !Media {
    const c = v.tower.c;
    if (c.deepstack_len > deep_taps) return error.UnsupportedQwen3VLDeepStack;
    const mlimits: vision.media.Limits = .{ .image_tokens = v.limits.image_tokens, .max_images = v.limits.max_images };
    var plan = try vision.media.placeholders(gpa, c, prompt, images, mlimits);
    errdefer plan.deinit();

    var cached_rows: usize = 0;
    for (images) |im| {
        if (@as(usize, im.at) + im.tokens <= from) {
            cached_rows += im.tokens;
        } else if (im.at < from) {
            return error.SnapshotCutsImage;
        }
    }
    const active_rows = plan.rows - cached_rows;
    if (active_rows > v.limits.image_tokens) return error.BadImageGrid;

    for (plan.src, 0..) |*s, idx| {
        if (idx < from or s.* < 0) {
            s.* = -1;
        } else {
            s.* -= @intCast(cached_rows);
        }
    }

    var done_active: usize = 0;
    var i: usize = 0;
    while (i < images.len) {
        var j = i;
        var patches: usize = 0;
        while (j < images.len) : (j += 1) {
            const more = @as(usize, images[j].gh) * images[j].gw;
            if (j > i and patches + more > max_patches) break;
            patches += more;
        }
        const batch = images[i..j];
        var uncached_start: ?usize = null;
        for (batch, 0..) |im, k| {
            if (@as(usize, im.at) + im.tokens > from) {
                uncached_start = k;
                break;
            }
        }
        if (uncached_start) |k0| {
            const run = batch[k0..];
            if (is_cancelled(cancel_ctx)) return error.Cancelled;
            var grids_buf: [64]Grid = undefined;
            var slices_buf: [64][]const f32 = undefined;
            if (run.len > grids_buf.len) return error.BadImageCount;
            var run_tokens: usize = 0;
            for (run, 0..) |im, k| {
                if (im.pixels.len != @as(usize, im.gh) * im.gw * patch_width) return error.BadImagePatches;
                grids_buf[k] = .{ .h = im.gh, .w = im.gw };
                slices_buf[k] = im.pixels;
                run_tokens += im.tokens;
            }
            const hidden = c.out_hidden;
            const main_out = sf.main.ptr + done_active * hidden * 2;
            var deep_outs: [deep_taps]u64 = @splat(0);
            for (0..c.deepstack_len) |di| {
                deep_outs[di] = sf.deep[di].ptr + done_active * hidden * 2;
            }
            const grids = grids_buf[0..run.len];
            const dslice = deep_outs[0..c.deepstack_len];
            if (run.len == 1) {
                try v.tower.encodeDeep(run[0].pixels, grids, main_out, dslice);
            } else {
                try v.tower.encodeSlicesDeep(slices_buf[0..run.len], grids, main_out, dslice);
            }
            done_active += run_tokens;
        }
        i = j;
    }

    const src = plan.src;
    const pos = plan.pos;
    const delta = plan.delta;
    gpa.free(plan.runs);
    return .{ .gpa = gpa, .src = src, .pos = pos, .delta = delta, .deep_len = c.deepstack_len, .active_rows = active_rows };
}
