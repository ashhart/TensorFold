//! Ling-3.2/3.3 CUDA vision (--vision): shared Qwen3-VL CUDA tower, external linear_proj, 3D M-RoPE, TP=2 sync.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const qwen = @import("qwen_vision");
const config = @import("config.zig");
const graph = @import("graph.zig");

const vl = core.qwen_vl;

pub const Limits = struct { image_tokens: u32, max_images: u32 };
pub const Span = struct { at: u32, n: u32, row: u32 };

const Slot = struct {
    rows: cuda.DeviceBuffer, // bf16 [limits.image_tokens][out_hidden]
    pos3: ?cuda.DeviceBuffer = null, // i32 [frame_end][3]
    spans: std.ArrayList(Span) = .empty,
    frame_end: usize = 0,
    delta: i32 = 0,
    row_count: usize = 0,

    fn deinit(s: *Slot, gpa: std.mem.Allocator) void {
        if (s.pos3) |*p| p.free();
        s.rows.free();
        s.spans.deinit(gpa);
    }

    fn clear(s: *Slot) void {
        s.spans.clearRetainingCapacity();
        s.frame_end = 0;
        s.delta = 0;
        s.row_count = 0;
    }
};

pub const Images = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    tower: ?*qwen.Tower = null, // rank 0 only; followers receive rows + pos3 over NCCL
    cfg: vl.Config,
    tower_cfg: qwen.Config,
    out_hidden: usize,
    centered_mrope: bool,
    hw_n: u32,
    limits: Limits,
    marks: struct { image: u32, open: u32, close: u32 },
    mark_ids: [3]u32,
    slots: std.AutoHashMapUnmanaged(u32, Slot) = .empty,
    map_dev: cuda.DeviceBuffer, // i32 [max_prompt_rows]
    map_host: []i32,

    pub const template_wraps = true;
    pub const part_type = "image";
    pub const explain = vl.geometry.problem;

    fn readOpt(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) !?[]const u8 {
        const path = try std.fs.path.join(a, &.{ dir, name });
        return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch |e| switch (e) {
            error.FileNotFound => null,
            else => e,
        };
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, stream: cuda.Stream, dir: []const u8, tc: *const config.Config, limits: Limits, max_rows: usize, load_tower: bool) !*Images {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const cfg_json = (try readOpt(a, io, dir, "config.json")) orelse return error.NoVision;
        const pre = try readOpt(a, io, dir, "preprocessor_config.json");
        const proc = try readOpt(a, io, dir, "processor_config.json");
        const vc = (try vl.Config.parse(a, cfg_json, pre, proc)) orelse return error.NoVision;
        const tcfg = try qwen.Config.ofLing(vc);
        if (tcfg.out_hidden != tc.hidden) return error.UnsupportedQwenVision;

        const v = try gpa.create(Images);
        errdefer gpa.destroy(v);
        var map_dev = try cuda.DeviceBuffer.alloc(d, @max(max_rows, 1) * 4);
        errdefer map_dev.free();
        const map_host = try gpa.alloc(i32, @max(max_rows, 1));
        errdefer gpa.free(map_host);
        const tower: ?*qwen.Tower = if (load_tower) try qwen.Tower.load(gpa, io, d, stream, dir, tcfg) else null;
        errdefer if (tower) |t| t.deinit();

        v.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .stream = stream,
            .tower = tower,
            .cfg = vc,
            .tower_cfg = tcfg,
            .out_hidden = tc.hidden,
            .centered_mrope = tc.hasCsaIndexer(),
            .hw_n = tc.mrope_section[1] + tc.mrope_section[2],
            .limits = limits,
            .marks = .{ .image = vc.image_token, .open = vc.vision_start, .close = vc.vision_end },
            .mark_ids = .{ vc.vision_start, vc.image_token, vc.vision_end },
            .map_dev = map_dev,
            .map_host = map_host,
        };
        return v;
    }

    pub fn deinit(v: *Images) void {
        cuda.completion.drain(v.d, v.stream, "Ling CUDA vision did not drain before close");
        var it = v.slots.valueIterator();
        while (it.next()) |sl| sl.deinit(v.gpa);
        v.slots.deinit(v.gpa);
        if (v.tower) |t| t.deinit();
        v.gpa.free(v.map_host);
        v.map_dev.free();
        v.gpa.destroy(v);
    }

    pub fn bytes(v: *const Images) u64 {
        var total: u64 = v.map_dev.len;
        if (v.tower) |t| total += t.arena.len;
        var it = v.slots.valueIterator();
        while (it.next()) |sl| {
            total += sl.rows.len;
            if (sl.pos3) |p| total += p.len;
        }
        return total;
    }

    pub fn streamBytes(v: *const Images) usize {
        return @as(usize, v.limits.image_tokens) * v.out_hidden * 2;
    }

    pub fn weightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, rank: u32) !u64 {
        if (rank != 0) return 0;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const cfg_json = (try readOpt(a, io, dir, "config.json")) orelse return 0;
        const pre = try readOpt(a, io, dir, "preprocessor_config.json");
        const proc = try readOpt(a, io, dir, "processor_config.json");
        const vc = (try vl.Config.parse(a, cfg_json, pre, proc)) orelse return 0;
        const tcfg = try qwen.Config.ofLing(vc);
        return qwen.Tower.weightBytes(tcfg) + qwen.Tower.scratchBytes(tcfg, qwen.max_patches);
    }

    pub fn prepare(v: *const Images, a: std.mem.Allocator, data: []const u8, max_tokens: u32) !vl.geometry.Prepared {
        return vl.geometry.prepare(v.io, a, data, v.cfg, @min(max_tokens, qwen.max_patches / (qwen.merge * qwen.merge)));
    }

    fn slotOf(v: *Images, slot: u32) !*Slot {
        const gop = try v.slots.getOrPut(v.gpa, slot);
        if (!gop.found_existing) {
            errdefer _ = v.slots.remove(slot);
            gop.value_ptr.* = .{ .rows = try cuda.DeviceBuffer.alloc(v.d, @as(usize, v.limits.image_tokens) * v.out_hidden * 2) };
        }
        return gop.value_ptr;
    }

    pub fn clearSlot(v: *Images, slot: u32) void {
        if (v.slots.getPtr(slot)) |sl| sl.clear();
    }

    pub fn releaseSlot(v: *Images, slot: u32) void {
        if (slot == 0) {
            v.clearSlot(0);
            return;
        }
        if (v.slots.fetchRemove(slot)) |kv| {
            var sl = kv.value;
            sl.deinit(v.gpa);
        }
    }

    fn ensurePos3(v: *Images, sl: *Slot, frame_end: usize) !u64 {
        const need = @max(frame_end * 3 * 4, 16);
        if (sl.pos3 == null or sl.pos3.?.len < need) {
            const nb = try cuda.DeviceBuffer.alloc(v.d, need);
            if (sl.pos3) |*old| old.free();
            sl.pos3 = nb;
        }
        return sl.pos3.?.ptr;
    }

    /// Rank 0: encode images for `slot`, build 3D M-RoPE pos3 [frame_end][3] and delta.
    pub fn begin(v: *Images, slot: u32, images: []const lanes.stream.Image, prompt_len: usize, from: usize) !void {
        const sl = try v.slotOf(slot);
        sl.clear();
        errdefer sl.clear();
        if (images.len == 0) return;
        const tower = v.tower orelse return error.NoVision;
        const merge: u32 = v.cfg.merge;

        var row: u32 = 0;
        var end: usize = 0;
        for (images) |img| {
            if (img.gh % merge != 0 or img.gw % merge != 0) return error.ImageGrid;
            const mh = img.gh / merge;
            const mw = img.gw / merge;
            if (img.tokens == 0 or img.tokens != mh * mw) return error.ImageGrid;
            if (@as(usize, img.at) + img.tokens > prompt_len or img.at < end) return error.ImageOutOfPrompt;
            end = @as(usize, img.at) + img.tokens;
            if (end <= from) continue;
            if (row + img.tokens > v.limits.image_tokens) return error.ImageRows;
            try tower.encode(img.pixels, &.{.{ .h = img.gh, .w = img.gw }}, sl.rows.ptr + @as(u64, row) * v.out_hidden * 2);
            try sl.spans.append(v.gpa, .{ .at = img.at, .n = img.tokens, .row = row });
            row += img.tokens;
        }
        if (end == 0 or end > std.math.maxInt(i32)) return error.ImageOutOfPrompt;
        const pos3 = try v.gpa.alloc(i32, end * 3);
        defer v.gpa.free(pos3);
        buildPos3(images, merge, v.centered_mrope, pos3, &sl.delta);
        const dst = try v.ensurePos3(sl, end);
        _ = dst;
        try sl.pos3.?.upload(0, std.mem.sliceAsBytes(pos3));
        sl.frame_end = end;
        sl.row_count = row;
    }

    /// Build Ling-3.2/3.3 3D M-RoPE position grid [end][3] and suffix delta.
    pub fn buildPos3(images: []const lanes.stream.Image, merge: u32, centered: bool, pos3: []i32, out_delta: *i32) void {
        var cur: i64 = 0;
        var pos: usize = 0;
        for (images) |img| {
            const mh: i64 = @intCast(img.gh / merge);
            const mw: i64 = @intCast(img.gw / merge);
            while (pos < img.at) : (pos += 1) {
                @memset(pos3[pos * 3 ..][0..3], @intCast(cur));
                cur += 1;
            }
            if (centered) {
                const half_h = @divFloor(mh - 1, 2);
                const half_w = @divFloor(mw - 1, 2);
                for (0..img.tokens) |k| {
                    const r_idx: i64 = @intCast(k / @as(usize, @intCast(mw)));
                    const c_idx: i64 = @intCast(k % @as(usize, @intCast(mw)));
                    pos3[(pos + k) * 3 ..][0..3].* = .{ @intCast(cur), @intCast(cur + r_idx - half_h), @intCast(cur + c_idx - half_w) };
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
        out_delta.* = @intCast(cur - @as(i64, @intCast(pos)));
    }

    /// Follower rank: receive span metadata for `slot`, prepare rows and pos3 buffers before NCCL bcast.
    pub fn take(v: *Images, slot: u32, words: []const u32, frame_end: usize, delta: i32, row_count: usize) !void {
        const sl = try v.slotOf(slot);
        sl.clear();
        errdefer sl.clear();
        if (words.len % 3 != 0 or row_count > v.limits.image_tokens) return error.BadStep;
        var i: usize = 0;
        while (i < words.len) : (i += 3) {
            const sp: Span = .{ .at = words[i], .n = words[i + 1], .row = words[i + 2] };
            if (sp.row > v.limits.image_tokens or sp.n > v.limits.image_tokens - sp.row) return error.ImageRows;
            try sl.spans.append(v.gpa, sp);
        }
        if (frame_end > 0) _ = try v.ensurePos3(sl, frame_end);
        sl.frame_end = frame_end;
        sl.delta = delta;
        sl.row_count = row_count;
    }

    pub fn slotSpans(v: *const Images, slot: u32) []const Span {
        const sl = v.slots.getPtr(slot) orelse return &.{};
        return sl.spans.items;
    }

    pub fn slotMeta(v: *const Images, slot: u32) struct { rows_ptr: u64, row_count: usize, pos3_ptr: u64, frame_end: usize, delta: i32 } {
        const sl = v.slots.getPtr(slot) orelse return .{ .rows_ptr = 0, .row_count = 0, .pos3_ptr = 0, .frame_end = 0, .delta = 0 };
        return .{
            .rows_ptr = sl.rows.ptr,
            .row_count = sl.row_count,
            .pos3_ptr = if (sl.pos3) |p| p.ptr else 0,
            .frame_end = sl.frame_end,
            .delta = sl.delta,
        };
    }

    /// Splice image rows into embedded prompt rows [lo, lo + rows) of `slot` in `emb` [rows][out_hidden].
    pub fn splice(v: *Images, o: graph.Ops, slot: u32, lo: usize, rows: usize, emb: u64) !void {
        const sl = v.slots.getPtr(slot) orelse return;
        if (sl.spans.items.len == 0 or rows == 0) return;
        if (rows > v.map_host.len) return error.BadWindow;
        var any = false;
        for (v.map_host[0..rows], lo..) |*m, p| {
            m.* = -1;
            for (sl.spans.items) |sp| if (p >= sp.at and p < sp.at + sp.n) {
                m.* = @intCast(sp.row + (p - sp.at));
                any = true;
            };
        }
        if (!any) return;
        try v.map_dev.uploadAsync(0, std.mem.sliceAsBytes(v.map_host[0..rows]), o.s.handle);
        try o.spliceRows(sl.rows.ptr, emb, v.map_dev.ptr, rows, v.out_hidden);
    }
};

test "Ling-3.3 centered M-RoPE vs Ling-3.2 non-centered M-RoPE positions and delta" {
    const img = lanes.stream.Image{ .pixels = &.{}, .gh = 4, .gw = 6, .tokens = 6, .at = 2 };
    var pos3: [8 * 3]i32 = undefined;
    var delta: i32 = 0;
    Images.buildPos3(&.{img}, 2, true, &pos3, &delta);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 0, 1, 1, 1 }, pos3[0..6]);
    // mh=2, mw=3 -> half_h=0, half_w=1; cur=2 -> T=2, H in {2,3}, W in {1,2,3}, next cur=3 -> delta = 3 - 8 = -5
    try std.testing.expectEqualSlices(i32, &.{ 2, 2, 1, 2, 2, 2, 2, 2, 3 }, pos3[6..15]);
    try std.testing.expectEqualSlices(i32, &.{ 2, 3, 1, 2, 3, 2, 2, 3, 3 }, pos3[15..24]);
    try std.testing.expectEqual(@as(i32, -5), delta);

    Images.buildPos3(&.{img}, 2, false, &pos3, &delta);
    // non-centered: cur=2 -> T=2, H in {2,3}, W in {2,3,4}, next cur=2+max(2,3)=5 -> delta = 5 - 8 = -3
    try std.testing.expectEqualSlices(i32, &.{ 2, 2, 2, 2, 2, 3, 2, 2, 4 }, pos3[6..15]);
    try std.testing.expectEqual(@as(i32, -3), delta);
}
