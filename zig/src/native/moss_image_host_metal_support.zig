//! Queue, job state, prompt LRU, preview scaling, LoRA refusal text and env options for MOSS-Image on Metal.
const std = @import("std");
const api = @import("engine_api");
const sys = @import("sys");
const tf = @import("tensorfold");
const Allocator = std.mem.Allocator;
const mi = tf.moss_image;
const lora = mi.metal_lora;

/// FCFS queue holding at most 2 requests (1 running, 1 waiting); a 3rd gets 503.
pub const Queue = struct {
    pub const depth: usize = 2;
    slots: [depth]?api.Id = @splat(null),
    order: [depth]u8 = @splat(0),
    head: usize = 0,
    len: usize = 0,

    pub fn admit(q: *Queue, id: api.Id) ?usize {
        for (&q.slots, 0..) |*slot, i| if (slot.* == null) {
            slot.* = id;
            q.order[(q.head + q.len) % depth] = @intCast(i);
            q.len += 1;
            return i;
        };
        return null;
    }

    pub fn next(q: *Queue) ?usize {
        if (q.len == 0) return null;
        const slot = q.order[q.head];
        q.head = (q.head + 1) % depth;
        q.len -= 1;
        return slot;
    }

    pub fn find(q: *const Queue, id: api.Id) ?usize {
        for (q.slots, 0..) |slot, i| if (slot) |waiting| if (waiting == id) return i;
        return null;
    }

    pub fn release(q: *Queue, slot: usize) void {
        q.slots[slot] = null;
    }

    pub fn held(q: *const Queue) usize {
        var n: usize = 0;
        for (q.slots) |slot| if (slot != null) {
            n += 1;
        };
        return n;
    }
};

pub const Phase = enum { prompt, denoise, decode };

pub const Job = struct {
    id: api.Id,
    request: *const api.ImageRequest,
    sink: api.Sink,
    phase: Phase = .prompt,
    step: u32 = 0,
    prev_dt: f32 = 0,
    use_gpu_latents: bool = false,
    sampler: mi.model.Sampler = .euler,
    teacache: f32 = 0,
    cfg_stop: f32 = 1.0,
    prompt: ?mi.Prompt = null,
    negative: ?mi.Prompt = null,
    schedule: ?mi.schedule.Schedule = null,
    x: []f32 = &.{},
    cond: []f32 = &.{},
    uncond: []f32 = &.{},
    preview_x: []f32 = &.{},
    rgb: []u8 = &.{},

    pub fn free(j: *Job, gpa: Allocator) void {
        if (j.prompt) |*p| p.deinit();
        if (j.negative) |*p| p.deinit();
        if (j.schedule) |s| s.deinit(gpa);
        for ([_][]f32{ j.x, j.cond, j.uncond, j.preview_x }) |buf| if (buf.len > 0) gpa.free(buf);
        if (j.rgb.len > 0) gpa.free(j.rgb);
    }
};

const PromptCacheEntry = struct {
    ids: []u32 = &.{},
    rows: []u16 = &.{},
    tick: u64 = 0,
};

pub const PromptCache = struct {
    pub const cap = 16;
    entries: [cap]PromptCacheEntry = @splat(.{}),
    clock: u64 = 0,

    pub fn deinit(c: *PromptCache, gpa: Allocator) void {
        for (&c.entries) |*e| {
            if (e.ids.len > 0) gpa.free(e.ids);
            if (e.rows.len > 0) gpa.free(e.rows);
            e.* = .{};
        }
    }

    pub fn get(c: *PromptCache, gpa: Allocator, ids: []const u32) !?[]u16 {
        for (&c.entries) |*e| {
            if (e.ids.len == ids.len and std.mem.eql(u32, e.ids, ids)) {
                c.clock += 1;
                e.tick = c.clock;
                return try gpa.dupe(u16, e.rows);
            }
        }
        return null;
    }

    pub fn put(c: *PromptCache, gpa: Allocator, ids: []const u32, rows: []const u16) void {
        var victim: usize = 0;
        var oldest: u64 = std.math.maxInt(u64);
        for (c.entries, 0..) |e, i| {
            if (e.ids.len == 0) {
                victim = i;
                break;
            }
            if (e.tick < oldest) {
                oldest = e.tick;
                victim = i;
            }
        }
        const ids_copy = gpa.dupe(u32, ids) catch return;
        const rows_copy = gpa.dupe(u16, rows) catch {
            gpa.free(ids_copy);
            return;
        };
        const slot = &c.entries[victim];
        if (slot.ids.len > 0) gpa.free(slot.ids);
        if (slot.rows.len > 0) gpa.free(slot.rows);
        c.clock += 1;
        slot.* = .{ .ids = ids_copy, .rows = rows_copy, .tick = c.clock };
    }
};

pub const EnvOptions = struct {
    offload_encoder: bool = false,
    idle_unload_s: u64 = 0,
    default_sampler: mi.model.Sampler = .euler,
    default_teacache: f32 = 0.0,
    default_cfg_stop: f32 = 1.0,

    pub fn read() EnvOptions {
        var opts: EnvOptions = .{};
        if (sys.environment.rawText("TF_MOSS_OFFLOAD_ENCODER")) |v| {
            opts.offload_encoder = std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true");
        }
        if (sys.environment.rawText("TF_MOSS_IDLE_UNLOAD_S")) |v| {
            opts.idle_unload_s = std.fmt.parseInt(u64, v, 10) catch 0;
        }
        if (sys.environment.rawText("TF_MOSS_SAMPLER")) |v| {
            if (std.mem.eql(u8, v, "dpmpp_2m")) opts.default_sampler = .dpmpp_2m;
        }
        if (sys.environment.rawText("TF_MOSS_TEACACHE")) |v| {
            if (std.fmt.parseFloat(f32, v)) |f| {
                if (std.math.isFinite(f) and f >= 0 and f <= 1) opts.default_teacache = f;
            } else |_| {}
        }
        if (sys.environment.rawText("TF_MOSS_CFG_STOP")) |v| {
            if (std.fmt.parseFloat(f32, v)) |f| {
                if (std.math.isFinite(f) and f >= 0 and f <= 1) opts.default_cfg_stop = f;
            } else |_| {}
        }
        return opts;
    }
};

pub fn previewSize(w: u16, h: u16, limit: u16) struct { w: u16, h: u16 } {
    const big = @max(w, h);
    if (big <= limit) return .{ .w = w, .h = h };
    const pw: u16 = @max(1, @as(u16, @intCast((@as(u32, w) * limit + big / 2) / big)));
    const ph: u16 = @max(1, @as(u16, @intCast((@as(u32, h) * limit + big / 2) / big)));
    return .{ .w = @min(pw, limit), .h = @min(ph, limit) };
}

pub fn downsampleRgb(src: []const u8, sw: u16, sh: u16, dst: []u8, dw: u16, dh: u16) void {
    for (0..dh) |dy| {
        const y0 = (dy * sh) / dh;
        const y1 = @max(y0 + 1, ((dy + 1) * sh) / dh);
        for (0..dw) |dx| {
            const x0 = (dx * sw) / dw;
            const x1 = @max(x0 + 1, ((dx + 1) * sw) / dw);
            var sum: [3]u32 = .{ 0, 0, 0 };
            var n: u32 = 0;
            for (y0..y1) |sy| {
                for (x0..x1) |sx| {
                    const idx = (sy * sw + sx) * 3;
                    sum[0] += src[idx + 0];
                    sum[1] += src[idx + 1];
                    sum[2] += src[idx + 2];
                    n += 1;
                }
            }
            const out = (dy * dw + dx) * 3;
            dst[out + 0] = @intCast((sum[0] + n / 2) / n);
            dst[out + 1] = @intCast((sum[1] + n / 2) / n);
            dst[out + 2] = @intCast((sum[2] + n / 2) / n);
        }
    }
}

pub fn loraWhy(e: anyerror) ?[]const u8 {
    if (!lora.isRefusal(e)) return null;
    return switch (e) {
        error.LoraNotFound => "a requested LoRA is not in the server's LoRA folder (the server log names the path)",
        error.LoraModules, error.MismatchedTensorShape, error.UntargetedModule, error.TargetModuleNotAllowed, error.MissingTargetFactors => "a requested LoRA does not fit this model's transformer (the server log names the module)",
        error.UnsupportedLoRAVariant, error.UnsupportedAdapterType, error.UnsupportedTargetModules, error.UnsupportedAdapterDType => "a requested LoRA is a kind this engine does not read (the server log says which)",
        error.BadLoraName, error.BadLoraScale => "a requested LoRA's name or scale is not valid",
        error.LoraCacheFull => "the requested LoRAs together need more device memory than TF_LORA_CACHE_MIB allows (the server log says how much)",
        error.LoraScaleOverflow => "a requested LoRA's scale (alpha / rank, times the requested strength) is too large for fp32",
        error.InexactAdapterFactor => "a requested LoRA has a value the GPU can't hold exactly (the server log names the module)",
        else => "a requested LoRA file cannot be read as a LoRA (the server log says why)",
    };
}

pub fn bracket(a: Allocator, before: []const u32, ids: []const u32, after: []const u32) ![]u32 {
    const total = @min(before.len + ids.len + after.len, mi.encoder_config.max_rows);
    const out = try a.alloc(u32, total);
    var at: usize = 0;
    for ([_][]const u32{ before, ids, after }) |part| {
        const take = @min(part.len, total - at);
        @memcpy(out[at..][0..take], part[0..take]);
        at += take;
        if (at == total) break;
    }
    return out;
}

test "moss_image_host_metal_support: Queue, PromptCache LRU, preview scaling and bracket" {
    var q: Queue = .{};
    const s0 = q.admit(10).?;
    const s1 = q.admit(20).?;
    try std.testing.expect(q.admit(30) == null);
    try std.testing.expectEqual(@as(usize, 2), q.held());
    try std.testing.expectEqual(s0, q.next().?);
    q.release(s0);
    try std.testing.expectEqual(s1, q.find(20).?);
    try std.testing.expectEqual(s1, q.next().?);
    q.release(s1);
    try std.testing.expectEqual(@as(usize, 0), q.held());

    var cache: PromptCache = .{};
    defer cache.deinit(std.testing.allocator);
    for (0..PromptCache.cap + 2) |i| {
        const id = [_]u32{@intCast(i + 1)};
        const rows = [_]u16{@intCast(i + 100)};
        cache.put(std.testing.allocator, &id, &rows);
    }
    try std.testing.expect((try cache.get(std.testing.allocator, &.{1})) == null);
    const hit = (try cache.get(std.testing.allocator, &.{PromptCache.cap + 2})).?;
    defer std.testing.allocator.free(hit);
    try std.testing.expectEqual(@as(u16, PromptCache.cap + 101), hit[0]);

    const sz = previewSize(1024, 512, 128);
    try std.testing.expectEqual(@as(u16, 128), sz.w);
    try std.testing.expectEqual(@as(u16, 64), sz.h);
    const src = [_]u8{ 10, 20, 30, 30, 40, 50, 50, 60, 70, 70, 80, 90 };
    var dst: [3]u8 = undefined;
    downsampleRgb(&src, 2, 2, &dst, 1, 1);
    try std.testing.expectEqualSlices(u8, &.{ 40, 50, 60 }, &dst);
    try std.testing.expect(loraWhy(error.LoraNotFound) != null and loraWhy(error.OutOfMemory) == null);
    const br = try bracket(std.testing.allocator, &.{ 1, 2 }, &.{3}, &.{ 4, 5 });
    defer std.testing.allocator.free(br);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5 }, br);
}
