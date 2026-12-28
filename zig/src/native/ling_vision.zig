//! Ling-3.2-flash Metal vision (--vision): shared Qwen3-VL Metal tower + linear_proj + 3D M-RoPE frames.
const std = @import("std");
const M = @import("metal");
const Api = @import("engine_api");
const tf = @import("tensorfold");
const L = tf.lanes;
const family = @import("ling");
const vl = tf.qwen_vl;
const Tower = tf.qwen_vl_tower.Tower;

const VisionSpan = family.round.VisionSpan;
const SlotVision = family.round.SlotVision;

const SlotBuf = struct {
    rows: M.Buffer,
    spans: std.ArrayList(VisionSpan) = .empty,
    pos3: []i32 = &.{},
};

pub const Vision = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    queue: M.Queue,
    c: vl.Config,
    tower: *Tower,
    slots: []SlotBuf,
    capacity: u32,
    max_images: u32,
    centered_mrope: bool,
    image_share: @FieldType(Api.Vision, "image_share"),
    markers: [3]u32,

    fn readFile(al: std.mem.Allocator, i: std.Io, d: []const u8, name: []const u8) ?[]const u8 {
        const path = std.fs.path.join(al, &.{ d, name }) catch return null;
        return std.Io.Dir.cwd().readFileAlloc(i, path, al, .limited(16 << 20)) catch null;
    }

    pub fn open(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: M.Device,
        queue: M.Queue,
        dir: []const u8,
        hidden: usize,
        slot_count: usize,
        centered_mrope: bool,
        o: Api.VisionOpen,
        problem: *[]const u8,
    ) !*Vision {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const cfg_json = readFile(a, io, dir, "config.json") orelse {
            problem.* = "Ling --vision: missing config.json";
            return error.VisionConfig;
        };
        const c = (vl.Config.parse(a, cfg_json, readFile(a, io, dir, "preprocessor_config.json"), readFile(a, io, dir, "processor_config.json")) catch {
            problem.* = "Ling --vision: unsupported vision_config or processor config";
            return error.VisionConfig;
        }) orelse {
            problem.* = "Ling --vision: checkpoint has no vision_config";
            return error.VisionConfig;
        };
        if (c.out_hidden != hidden) {
            problem.* = "Ling --vision: vision out_hidden_size does not match text hidden_size";
            return error.VisionConfig;
        }
        const largest: u32 = @intCast(@min(@as(u64, o.image_tokens), c.max_pixels / (@as(u64, c.factor()) * c.factor())));
        if (largest == 0) {
            problem.* = "Ling --vision: image token budget too small";
            return error.VisionConfig;
        }

        const v = try gpa.create(Vision);
        errdefer gpa.destroy(v);
        const prefixes = [_][]const u8{ "model.visual.", tf.qwen_vl_tower.weights.prefix };
        const tower = try Tower.loadWithPrefixes(gpa, io, device, dir, c, largest, device, &prefixes);
        errdefer tower.deinit();

        const slots = try gpa.alloc(SlotBuf, slot_count);
        errdefer gpa.free(slots);
        const row_bytes = @as(usize, o.image_tokens) * hidden * 2;
        var made: usize = 0;
        errdefer for (slots[0..made]) |*sb| sb.rows.deinit();
        for (slots) |*sb| {
            sb.* = .{ .rows = try device.buffer(row_bytes, M.ResourceOptions.shared) };
            made += 1;
        }
        v.* = .{
            .gpa = gpa,
            .io = io,
            .queue = queue,
            .c = c,
            .tower = tower,
            .slots = slots,
            .capacity = o.image_tokens,
            .max_images = o.max_images,
            .centered_mrope = centered_mrope,
            .image_share = o.image_share,
            .markers = .{ c.vision_start, c.image_token, c.vision_end },
        };
        const total_gib = @as(f64, @floatFromInt(tower.bytes + slot_count * row_bytes)) / (1 << 30);
        std.log.info("ling: vision tower loaded ({d:.2} GiB with scratch for {d} image tokens/req, {d} slots)", .{ total_gib, o.image_tokens, slot_count });
        return v;
    }

    pub fn deinitDrained(v: *Vision) void {
        for (v.slots) |*sb| {
            if (sb.pos3.len > 0) v.gpa.free(sb.pos3);
            sb.spans.deinit(v.gpa);
            sb.rows.deinit();
        }
        v.gpa.free(v.slots);
        v.tower.deinit();
        v.gpa.destroy(v);
    }

    pub fn offer(v: *Vision) Api.Vision {
        return .{
            .ctx = v,
            .prepare = prepareImage,
            .image_token = v.c.image_token,
            .markers = &v.markers,
            .part_type = "image",
            .image_tokens = v.capacity,
            .max_images = v.max_images,
            .image_share = v.image_share,
            .explain = vl.geometry.problem,
        };
    }

    pub fn hook(v: *Vision) family.backend.VisionHook {
        return .{ .ctx = v, .encode = encodeSlot, .release = releaseSlot };
    }

    fn prepareImage(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) anyerror!Api.PreparedImage {
        const v: *Vision = @ptrCast(@alignCast(ctx));
        const p = try vl.geometry.prepare(v.io, a, bytes, v.c, max_tokens);
        return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
    }

    fn releaseSlot(ctx: *anyopaque, slot_idx: usize) void {
        const v: *Vision = @ptrCast(@alignCast(ctx));
        if (slot_idx >= v.slots.len) return;
        const sb = &v.slots[slot_idx];
        if (sb.pos3.len > 0) {
            v.gpa.free(sb.pos3);
            sb.pos3 = &.{};
        }
        sb.spans.clearRetainingCapacity();
    }

    fn encodeSlot(ctx: *anyopaque, s: *L.Stream, slot_idx: usize) anyerror!SlotVision {
        const v: *Vision = @ptrCast(@alignCast(ctx));
        if (slot_idx >= v.slots.len) return error.LingNoStreamSlot;
        releaseSlot(ctx, slot_idx);
        const sb = &v.slots[slot_idx];
        const merge = v.c.merge;
        const width: usize = v.c.out_hidden;
        var row: u32 = 0;
        var end: usize = 0;
        for (s.images) |img| {
            if (img.gh % merge != 0 or img.gw % merge != 0) return error.ImageGrid;
            const mh = img.gh / merge;
            const mw = img.gw / merge;
            if (img.tokens == 0 or img.tokens != mh * mw) return error.ImageGrid;
            if (@as(usize, img.at) + img.tokens > s.prompt_len or img.at < end) return error.ImageOutOfPrompt;
            if (row + img.tokens > v.capacity) return error.ImageTooLarge;
            try v.tower.image(v.queue, img.pixels, img.gh, img.gw, .{ .buf = sb.rows, .off = @as(usize, row) * width * 2 });
            try sb.spans.append(v.gpa, .{ .at = img.at, .n = img.tokens, .row = row });
            row += img.tokens;
            end = @as(usize, img.at) + img.tokens;
        }
        if (end == 0 or end > std.math.maxInt(i32)) return error.ImageOutOfPrompt;
        const pos3 = try v.gpa.alloc(i32, end * 3);
        errdefer v.gpa.free(pos3);
        var cur: i64 = 0;
        var pos: usize = 0;
        for (s.images) |img| {
            const mh: i64 = @intCast(img.gh / merge);
            const mw: i64 = @intCast(img.gw / merge);
            while (pos < img.at) : (pos += 1) {
                @memset(pos3[pos * 3 ..][0..3], @intCast(cur));
                cur += 1;
            }
            if (v.centered_mrope) {
                const half_h = @divFloor(mh - 1, 2);
                const half_w = @divFloor(mw - 1, 2);
                for (0..img.tokens) |k| {
                    const r_idx: i64 = @intCast(k / @as(usize, @intCast(mw)));
                    const c_idx: i64 = @intCast(k % @as(usize, @intCast(mw)));
                    pos3[(pos + k) * 3 ..][0..3].* = .{
                        @intCast(cur),
                        @intCast(cur + r_idx - half_h),
                        @intCast(cur + c_idx - half_w),
                    };
                }
                pos += img.tokens;
                cur += 1;
            } else {
                for (0..img.tokens) |k| {
                    const r_idx: i64 = @intCast(k / @as(usize, @intCast(mw)));
                    const c_idx: i64 = @intCast(k % @as(usize, @intCast(mw)));
                    pos3[(pos + k) * 3 ..][0..3].* = .{ @intCast(cur), @intCast(cur + r_idx), @intCast(cur + c_idx) };
                }
                pos += img.tokens;
                cur += @max(mh, mw);
            }
        }
        sb.pos3 = pos3;
        return .{
            .rows = sb.rows,
            .spans = sb.spans.items,
            .pos3 = pos3,
            .frame_end = @intCast(end),
            .delta = @intCast(cur - @as(i64, @intCast(end))),
        };
    }
};
