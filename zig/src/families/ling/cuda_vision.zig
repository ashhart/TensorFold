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
    max_pos: usize,
    centered_mrope: bool,
    hw_n: u32,
    limits: Limits,
    marks: struct { image: u32, open: u32, close: u32 },
    mark_ids: [3]u32,
    slots: std.AutoHashMapUnmanaged(u32, Slot) = .empty,
    map_dev: cuda.DeviceBuffer, // i32 [max_prompt_rows]
    map_host: []i32,
    map_stage: ?cuda.copy_source.Buffer = null,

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

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, stream: cuda.Stream, dir: []const u8, tc: *const config.Config, limits: Limits, max_rows: usize, max_pos: usize, load_tower: bool) !*Images {
        if (max_pos == 0 or max_pos > std.math.maxInt(i32)) return error.BadOptions;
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
            .max_pos = max_pos,
            .centered_mrope = tc.centeredMrope(),
            .hw_n = tc.mrope_section[1] + tc.mrope_section[2],
            .limits = limits,
            .marks = .{ .image = vc.image_token, .open = vc.vision_start, .close = vc.vision_end },
            .mark_ids = .{ vc.vision_start, vc.image_token, vc.vision_end },
            .map_dev = map_dev,
            .map_host = map_host,
        };
        errdefer {
            var it = v.slots.valueIterator();
            while (it.next()) |sl| sl.deinit(v.gpa);
            v.slots.deinit(v.gpa);
        }
        _ = try v.slotOf(0);
        return v;
    }

    pub fn deinit(v: *Images) void {
        cuda.completion.drain(v.d, v.stream, "Ling CUDA vision did not drain before close");
        var it = v.slots.valueIterator();
        while (it.next()) |sl| sl.deinit(v.gpa);
        v.slots.deinit(v.gpa);
        if (v.tower) |t| t.deinit();
        if (v.map_stage) |*st| st.free();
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

    pub fn rowBytes(image_tokens: u32, out_hidden: usize) usize {
        return @as(usize, image_tokens) * out_hidden * 2;
    }

    pub fn pos3Bytes(max_pos: usize) usize {
        return @max(max_pos * 3 * 4, 16);
    }

    pub fn streamBytes(v: *const Images) usize {
        return rowBytes(v.limits.image_tokens, v.out_hidden) + pos3Bytes(v.max_pos);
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
            var rows = try cuda.DeviceBuffer.alloc(v.d, rowBytes(v.limits.image_tokens, v.out_hidden));
            errdefer rows.free();
            const pos3 = try cuda.DeviceBuffer.alloc(v.d, pos3Bytes(v.max_pos));
            gop.value_ptr.* = .{ .rows = rows, .pos3 = pos3 };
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
        if (frame_end > v.max_pos) return error.ImageOutOfPrompt;
        const need = pos3Bytes(frame_end);
        if (sl.pos3 == null or sl.pos3.?.len < need) {
            if (sl.pos3) |*old| {
                old.free();
                sl.pos3 = null;
            }
            sl.pos3 = try cuda.DeviceBuffer.alloc(v.d, need);
        }
        return sl.pos3.?.ptr;
    }

    /// Rank 0: encode images for `slot`, build 3D M-RoPE pos3 [frame_end][3] and delta.
    pub fn begin(v: *Images, slot: u32, images: []const lanes.stream.Image, prompt_len: usize, from: usize) !void {
        if (images.len > 0 and prompt_len > v.max_pos) return error.ImageOutOfPrompt;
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
        if (end == 0 or end > v.max_pos or end > std.math.maxInt(i32)) return error.ImageOutOfPrompt;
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
        if (words.len % 3 != 0 or row_count > v.limits.image_tokens or frame_end > v.max_pos) return error.BadStep;
        const sl = try v.slotOf(slot);
        sl.clear();
        errdefer sl.clear();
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
        const hi = lo + rows;
        var any = false;
        for (sl.spans.items) |sp| {
            const sp_end: usize = @as(usize, sp.at) + @as(usize, sp.n);
            if (sp.n > 0 and sp.at < hi and sp_end > lo) {
                any = true;
                break;
            }
        }
        if (!any) return;
        if (v.map_stage == null) v.map_stage = try cuda.copy_source.Buffer.alloc(v.d, v.map_host.len * 4);
        const st = &v.map_stage.?;
        try st.wait();
        const dst = st.slice(i32)[0..rows];
        for (dst, lo..) |*m, p| {
            m.* = -1;
            for (sl.spans.items) |sp| if (p >= sp.at and p < sp.at + sp.n) {
                m.* = @intCast(sp.row + (p - sp.at));
            };
        }
        try st.copyTo(v.map_dev, 0, std.mem.sliceAsBytes(dst), o.s);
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

test "vision admission charges per-stream M-RoPE pos3 buffer up to max_pos" {
    try std.testing.expectEqual(@as(usize, 16), Images.pos3Bytes(0));
    try std.testing.expectEqual(@as(usize, 16), Images.pos3Bytes(1));
    try std.testing.expectEqual(@as(usize, 24), Images.pos3Bytes(2));
    try std.testing.expectEqual(@as(usize, 12288), Images.pos3Bytes(1024));
    try std.testing.expectEqual(@as(usize, 2048), Images.rowBytes(16, 64));

    const fake = @import("fake_driver.zig");
    fake.reset(null, cuda.abi.success);
    defer _ = fake.sweep();
    const d = fake.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x20) };
    const v = try std.testing.allocator.create(Images);
    v.* = .{
        .gpa = std.testing.allocator,
        .io = std.testing.io,
        .d = &d,
        .stream = stream,
        .cfg = undefined,
        .tower_cfg = undefined,
        .out_hidden = 64,
        .max_pos = 1024,
        .centered_mrope = true,
        .hw_n = 24,
        .limits = .{ .image_tokens = 16, .max_images = 4 },
        .marks = .{ .image = 1, .open = 2, .close = 3 },
        .mark_ids = .{ 2, 1, 3 },
        .map_dev = try cuda.DeviceBuffer.alloc(&d, 16),
        .map_host = try std.testing.allocator.alloc(i32, 4),
    };
    defer v.deinit();

    // Slot 0 pre-allocated (matches Images.init and Loaded.free_streams = 1).
    _ = try v.slotOf(0);
    try std.testing.expectEqual(@as(usize, 14336), v.streamBytes());
    const base_bytes = v.bytes();
    const base_live = fake.live();
    try std.testing.expectEqual(@as(u64, 16 + 14336), base_bytes);
    try std.testing.expectEqual(@as(usize, 3), base_live);

    // Exact boundary: frame_end == max_pos stays within streamBytes with zero growth beyond budget.
    try v.take(1, &.{ 1020, 4, 0 }, 1024, -3, 4);
    try std.testing.expectEqual(@as(u64, v.streamBytes()), v.bytes() - base_bytes);
    try std.testing.expectEqual(base_live + 2, fake.live());

    // One past boundary: take, begin, and ensurePos3 refuse with zero device allocations.
    const at_boundary_bytes = v.bytes();
    const at_boundary_live = fake.live();
    try std.testing.expectError(error.BadStep, v.take(2, &.{ 1021, 4, 0 }, 1025, -3, 4));
    const img = lanes.stream.Image{ .pixels = &.{}, .gh = 4, .gw = 4, .tokens = 4, .at = 1021 };
    try std.testing.expectError(error.ImageOutOfPrompt, v.begin(2, &.{img}, 1025, 0));
    try std.testing.expectError(error.ImageOutOfPrompt, v.ensurePos3(v.slots.getPtr(1).?, 1025));
    try std.testing.expectEqual(at_boundary_bytes, v.bytes());
    try std.testing.expectEqual(at_boundary_live, fake.live());
    try std.testing.expect(!v.slots.contains(2));

    // OOM on slot pos3 allocation frees the slot's rows buffer and leaves no slot entry or leak.
    fake.reset(2, cuda.abi.error_not_ready);
    try std.testing.expectError(error.NotReady, v.take(3, &.{ 0, 4, 0 }, 4, -3, 4));
    try std.testing.expect(fake.fired());
    try std.testing.expectEqual(at_boundary_live, fake.live());
    try std.testing.expectEqual(@as(usize, 0), fake.badReleases());
    try std.testing.expect(!v.slots.contains(3));
    fake.reset(null, cuda.abi.success);

    // Releasing slot 1 frees both rows and pos3; releasing slot 0 retains its pre-allocated buffers.
    v.releaseSlot(1);
    try std.testing.expectEqual(base_bytes, v.bytes());
    try std.testing.expectEqual(base_live, fake.live());
    try std.testing.expectEqual(@as(usize, 0), fake.badReleases());
    v.releaseSlot(0);
    try std.testing.expectEqual(base_bytes, v.bytes());
    try std.testing.expectEqual(base_live, fake.live());
}

test "Ling vision splice: skips text chunks and reuses one pinned map_stage across image chunks" {
    const t = std.testing;
    const R = cuda.abi.Result;
    const Fake = struct {
        var dev_next: u64 = 0x8100_0000;
        var dev_live: usize = 0;
        var host_buf: ?[]align(16) u8 = null;
        var host_allocs: usize = 0;
        var host_live: usize = 0;
        var event_live: usize = 0;
        var event_syncs: usize = 0;
        var stream_syncs: usize = 0;
        var h2d_calls: usize = 0;
        var launches: usize = 0;
        var first_src: usize = 0;
        var last_src: usize = 0;
        var last_map: [4]i32 = @splat(-99);
        fn reset() void {
            dev_next = 0x8100_0000;
            dev_live = 0;
            host_buf = null;
            host_allocs = 0;
            host_live = 0;
            event_live = 0;
            event_syncs = 0;
            stream_syncs = 0;
            h2d_calls = 0;
            launches = 0;
            first_src = 0;
            last_src = 0;
            last_map = @splat(-99);
        }
        fn memAlloc(out: *u64, len: usize) callconv(.c) R {
            out.* = dev_next;
            dev_next += std.mem.alignForward(u64, @max(len, 256), 256);
            dev_live += 1;
            return cuda.abi.success;
        }
        fn memFree(_: u64) callconv(.c) R {
            dev_live -= 1;
            return cuda.abi.success;
        }
        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) R {
            const b = t.allocator.alignedAlloc(u8, .@"16", @max(len, 16)) catch return cuda.abi.error_not_ready;
            @memset(b, 0);
            host_buf = b;
            host_allocs += 1;
            host_live += 1;
            out.* = b.ptr;
            return cuda.abi.success;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) R {
            if (host_buf) |b| t.allocator.free(b);
            host_buf = null;
            host_live -= 1;
            return cuda.abi.success;
        }
        fn evCreate(out: *cuda.abi.Event, _: c_uint) callconv(.c) R {
            event_live += 1;
            out.* = @ptrFromInt(0x8200);
            return cuda.abi.success;
        }
        fn evRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) R {
            return cuda.abi.success;
        }
        fn evSync(_: cuda.abi.Event) callconv(.c) R {
            event_syncs += 1;
            return cuda.abi.success;
        }
        fn evDestroy(_: cuda.abi.Event) callconv(.c) R {
            event_live -= 1;
            return cuda.abi.success;
        }
        fn streamSync(_: cuda.abi.Stream) callconv(.c) R {
            stream_syncs += 1;
            return cuda.abi.success;
        }
        fn ctxSync() callconv(.c) R {
            return cuda.abi.success;
        }
        fn h2dAsync(_: u64, src: ?*const anyopaque, len: usize, _: cuda.abi.Stream) callconv(.c) R {
            h2d_calls += 1;
            last_src = @intFromPtr(src.?);
            if (first_src == 0) first_src = last_src;
            const bytes = @as([*]const u8, @ptrCast(src.?))[0..len];
            @memcpy(std.mem.sliceAsBytes(&last_map)[0..@min(len, 16)], bytes[0..@min(len, 16)]);
            return cuda.abi.success;
        }
        fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) R {
            launches += 1;
            return cuda.abi.success;
        }
    };
    const prev = cuda.copy_source.current();
    cuda.copy_source.setCurrent(@ptrFromInt(0x8118));
    defer cuda.copy_source.setCurrent(prev);
    Fake.reset();
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemAlloc_v2 = Fake.memAlloc;
    d.api.cuMemFree_v2 = Fake.memFree;
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuEventCreate = Fake.evCreate;
    d.api.cuEventRecord = Fake.evRecord;
    d.api.cuEventSynchronize = Fake.evSync;
    d.api.cuEventDestroy_v2 = Fake.evDestroy;
    d.api.cuStreamSynchronize = Fake.streamSync;
    d.api.cuCtxSynchronize = Fake.ctxSync;
    d.api.cuMemcpyHtoDAsync_v2 = Fake.h2dAsync;
    d.api.cuLaunchKernel = Fake.launch;

    const stream = cuda.Stream.borrowed(&d, @ptrFromInt(0x83));
    const v = try t.allocator.create(Images);
    v.* = .{
        .gpa = t.allocator,
        .io = t.io,
        .d = &d,
        .stream = stream,
        .cfg = undefined,
        .tower_cfg = undefined,
        .out_hidden = 64,
        .max_pos = 64,
        .centered_mrope = true,
        .hw_n = 24,
        .limits = .{ .image_tokens = 16, .max_images = 4 },
        .marks = .{ .image = 1, .open = 2, .close = 3 },
        .mark_ids = .{ 2, 1, 3 },
        .map_dev = try cuda.DeviceBuffer.alloc(&d, 16),
        .map_host = try t.allocator.alloc(i32, 4),
    };
    const sl = try v.slotOf(0);
    try sl.spans.append(t.allocator, .{ .at = 4, .n = 6, .row = 10 });
    var mods: graph.Modules = undefined;
    mods.splice_rows = .{ .d = &d, .handle = @ptrFromInt(0x84) };
    const ops: graph.Ops = .{ .m = &mods, .s = stream, .prompt = true, .part = 0 };

    // Text-only chunk [0, 4) skips allocation, upload, and launch completely.
    try v.splice(ops, 0, 0, 4, 0x9000_0000);
    try t.expectEqual(@as(usize, 0), Fake.host_allocs);
    try t.expectEqual(@as(usize, 0), Fake.h2d_calls);
    try t.expectEqual(@as(usize, 0), Fake.launches);

    // Three overlapping image chunks reuse one pinned buffer with exact per-row indices.
    try v.splice(ops, 0, 2, 4, 0x9000_0000);
    try t.expectEqualSlices(i32, &.{ -1, -1, 10, 11 }, &Fake.last_map);
    try v.splice(ops, 0, 6, 4, 0x9000_0000);
    try t.expectEqualSlices(i32, &.{ 12, 13, 14, 15 }, &Fake.last_map);
    try v.splice(ops, 0, 8, 4, 0x9000_0000);
    try t.expectEqualSlices(i32, &.{ 14, 15, -1, -1 }, &Fake.last_map);
    try t.expectEqual(@as(usize, 1), Fake.host_allocs);
    try t.expectEqual(@as(usize, 3), Fake.h2d_calls);
    try t.expectEqual(@as(usize, 3), Fake.launches);
    try t.expectEqual(@as(usize, 2), Fake.event_syncs);
    try t.expectEqual(Fake.first_src, Fake.last_src);

    v.deinit();
    try t.expectEqual(@as(usize, 1), Fake.stream_syncs);
    try t.expectEqual(@as(usize, 3), Fake.event_syncs);
    try t.expectEqual(@as(usize, 0), Fake.host_live);
    try t.expectEqual(@as(usize, 0), Fake.event_live);
    try t.expectEqual(@as(usize, 0), Fake.dev_live);
}
