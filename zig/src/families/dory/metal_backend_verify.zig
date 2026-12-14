//! Single-step decode, batched verify, sampling, and keep/read paths for Dory Metal backend.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("metal_state.zig");
const fwd = @import("metal_run.zig");
const parent = @import("metal_backend.zig");

const Metal = parent.Metal;
const be = lanes.backend;

fn argmaxF32(l: []const f32) u32 {
    var best: usize = 0;
    for (l, 0..) |v, i| {
        if (v > l[best]) best = i;
    }
    return @intCast(best);
}

fn f32Row(l: []const f32, pick: u32, count: u8) lanes.LogprobRow {
    var most: f64 = -std.math.inf(f64);
    for (l) |v| most = @max(most, v);
    var sum: f64 = 0;
    for (l) |v| sum += @exp(@as(f64, v) - most);
    const lse: f32 = @floatCast(most + @log(sum));
    const k: u8 = @min(count, lanes.logprob.max_top);
    var r: lanes.LogprobRow = .{ .token = pick, .logprob = l[pick] - lse, .count = k };
    var filled: usize = 0;
    for (l, 0..) |v, id| {
        if (k == 0) break;
        if (filled == k and v <= r.logprobs[k - 1] + lse) continue;
        var at = @min(filled, k - 1);
        while (at > 0 and v > r.logprobs[at - 1] + lse) : (at -= 1) {
            if (at < k) {
                r.ids[at] = r.ids[at - 1];
                r.logprobs[at] = r.logprobs[at - 1];
            }
        }
        r.ids[at] = @intCast(id);
        r.logprobs[at] = v - lse;
        if (filled < k) filled += 1;
    }
    r.count = @intCast(filled);
    return r;
}

pub fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
    return firstSlot(Metal.cast(ptr), stream, position, &.{});
}

pub fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
    return firstSlot(Metal.cast(ptr), stream, position, mask);
}

fn firstSlot(self: *Metal, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
    try self.drain();
    const cache = try self.cacheOf(stream);
    if (position != cache.len) return error.InvalidDoryPosition;
    const h = self.take(1);
    self.tokens.slice(u32, parent.ring)[h % parent.ring] = try self.draw(self.logits(cache), stream.sampling, position, mask);
    return h;
}

pub fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, f: be.Feed, position: u64) !u64 {
    const self = Metal.cast(ptr);
    const cache = try self.cacheOf(stream);
    if (position != cache.len + 1) return error.InvalidDoryPosition;
    const in_h = switch (f) {
        .handle => |h| h,
        .value => |v| blk: {
            if (v >= self.model.config.vocab) return error.InvalidDoryToken;
            const h = self.take(1);
            self.tokens.slice(u32, parent.ring)[h % parent.ring] = v;
            break :blk h;
        },
    };
    const out_h = self.take(1);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const samp_opt = Metal.sampled(stream.sampling);
    const use_bf16_sample = samp_opt != null and self.model.headWritesRawBf16();
    const use_f32_sample = samp_opt != null and !use_bf16_sample and self.model.sample != null;
    if (samp_opt == null or use_bf16_sample or use_f32_sample) {
        const samp_scratch: ?mtl.Buffer = if (use_bf16_sample)
            try self.scratch.ensureSampleScratch(self.model.device, 1, self.follow)
        else
            null;
        if (use_f32_sample) {
            _ = try self.scratch.ensureLogits(self.model.device, self.model.config, self.follow);
            try self.scratch.ensureSampleTopk(self.model.device, 1, self.follow);
        }
        self.model.queue.roundBegin(if (samp_opt == null) "dory_step" else "dory_step_sample");
        defer self.model.queue.roundEnd();
        const cb = self.model.queue.commandBuffer();
        _ = cb.retain();
        errdefer cb.release();
        if (use_bf16_sample) {
            const r = lanes.gpu_rule.rule(samp_opt.?);
            const seeds = r.seedHalves();
            const pos_arr = [1]u32{@intCast(position)};
            const cfg = r.cfg();
            const kcap = [1]u32{r.top_k};
            const spec: fwd.SampleSpec = .{
                .seeds = &seeds,
                .positions = &pos_arr,
                .cfgs = &cfg,
                .kcap = &kcap,
                .scratch = samp_scratch.?,
            };
            try fwd.encode(cb, self.model, &self.scratch, &.{.{ .cache = cache, .p0 = cache.len, .rows = 1 }}, .{
                .head0 = 0,
                .heads = 1,
                .ids = self.slotOf(in_h),
                .argmax_dst = self.slotOf(out_h),
                .sample = &spec,
                .skip_logits = true,
            });
        } else if (use_f32_sample) {
            const one_draw = [_]fwd.DrawSpec{.{ .sampling = stream.sampling, .position = position }};
            try fwd.encode(cb, self.model, &self.scratch, &.{.{ .cache = cache, .p0 = cache.len, .rows = 1 }}, .{
                .head0 = 0,
                .heads = 1,
                .ids = self.slotOf(in_h),
                .argmax_dst = self.slotOf(out_h),
                .sample_draws = &one_draw,
            });
        } else {
            try fwd.encode(cb, self.model, &self.scratch, &.{.{ .cache = cache, .p0 = cache.len, .rows = 1 }}, .{
                .head0 = 0,
                .heads = 1,
                .ids = self.slotOf(in_h),
                .argmax_dst = self.slotOf(out_h),
                .skip_logits = true,
            });
        }
        try self.flights.ensureUnusedCapacity(self.gpa, 1); // room before the commit: nothing after it can fail
        cb.commit();
        self.flights.appendAssumeCapacity(.{ .end = out_h + 1, .cb = cb });
        cache.len += 1;
        return out_h;
    }
    try self.drain();
    const cb = self.model.queue.commandBuffer();
    try fwd.encode(cb, self.model, &self.scratch, &.{.{ .cache = cache, .p0 = cache.len, .rows = 1 }}, .{
        .head0 = 0,
        .heads = 1,
        .ids = self.slotOf(in_h),
        .logits_dst = fwd.b(cache.logits),
    });
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("dory sampled step failed: {s}", .{msg});
        return error.GpuFailed;
    }
    cache.len += 1;
    self.tokens.slice(u32, parent.ring)[out_h % parent.ring] = try self.draw(self.logits(cache), stream.sampling, position, &.{});
    self.landed = @max(self.landed, out_h + 1);
    return out_h;
}

pub fn firstRowFn(ptr: *anyopaque, stream: *lanes.Stream) !lanes.LogprobRow {
    const self = Metal.cast(ptr);
    try self.drain();
    const l = self.logits(try self.cacheOf(stream));
    return f32Row(l, argmaxF32(l), stream.logprobs orelse 0);
}

pub fn readFn(ptr: *anyopaque, handle: u64) !u32 {
    const self = Metal.cast(ptr);
    while (handle >= self.landed and self.flights.items.len > 0) try self.land();
    const token = self.tokens.slice(u32, parent.ring)[handle % parent.ring];
    if (token >= self.model.config.vocab) return error.InvalidDoryToken;
    return token;
}

pub fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
    const self = Metal.cast(ptr);
    const vocab = self.model.config.vocab;
    const words = (vocab + 31) / 32;
    if (windows.len != out.len or windows.len > self.model.batch_rows) return error.InvalidDoryWindows;
    try self.drain();
    var segments: [st.max_batch_rows]fwd.Segment = undefined;
    var ids: [st.max_batch_rows]u32 = undefined;
    var total: usize = 0;
    for (windows, out, 0..) |w, o, i| {
        const rows = w.rows();
        if (rows > st.window_rows or total + rows > self.model.batch_rows or w.parents != null or w.held != 0 or o.sampled.len != rows or o.drafts.len != rows - 1)
            return error.UnsupportedDoryWindow;
        const cache = try self.cacheOf(w.stream);
        for (w.positions, 0..) |p, r| if (p != cache.len + r + 1) return error.InvalidDoryPosition;
        segments[i] = .{ .cache = cache, .p0 = cache.len, .rows = rows };
        ids[total] = w.pending;
        @memcpy(ids[total + 1 ..][0..w.tokens.len], w.tokens);
        total += rows;
    }
    var want_logprobs = false;
    var any_sampled = false;
    var any_mask = false;
    for (windows, out) |w, o| {
        if (o.rows.len > 0) want_logprobs = true;
        if (Metal.sampled(w.stream.sampling) != null) any_sampled = true;
        if (w.masks.len > 0) any_mask = true;
    }
    const raw_bf16 = self.model.headWritesRawBf16();
    const all_greedy = !want_logprobs and !any_sampled and !any_mask;
    const use_bf16_sample = !want_logprobs and (any_sampled or any_mask) and raw_bf16;
    const use_f32_sample = !want_logprobs and !any_mask and any_sampled and !raw_bf16 and self.model.sample != null;
    const gpu_draw = all_greedy or use_bf16_sample or use_f32_sample;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    var seeds: [2 * st.max_batch_rows]u32 = undefined;
    var positions: [st.max_batch_rows]u32 = undefined;
    var cfgs: [4 * st.max_batch_rows]f32 = undefined;
    var kcap: [st.max_batch_rows]u32 = undefined;
    var spec: fwd.SampleSpec = undefined;
    var draws_buf: [st.max_batch_rows]fwd.DrawSpec = undefined;

    if (use_bf16_sample) {
        const samp_scratch = try self.scratch.ensureSampleScratch(self.model.device, total, self.follow);
        const mask_buf: ?mtl.Buffer = if (any_mask) try self.ensureSampleMasks(words) else null;
        const mask_slice: ?[]u32 = if (mask_buf) |mb| mb.slice(u32, total * words) else null;
        var row_at: usize = 0;
        for (windows) |w| {
            const rows = w.rows();
            const samp_opt = Metal.sampled(w.stream.sampling);
            for (0..rows) |r| {
                if (samp_opt) |samp| {
                    const rule = lanes.gpu_rule.rule(samp);
                    seeds[2 * row_at ..][0..2].* = rule.seedHalves();
                    positions[row_at] = @intCast(w.positions[r]);
                    cfgs[4 * row_at ..][0..4].* = rule.cfg();
                    kcap[row_at] = rule.top_k;
                } else {
                    seeds[2 * row_at ..][0..2].* = .{ 0, 0 };
                    positions[row_at] = 0;
                    cfgs[4 * row_at ..][0..4].* = .{ 0.0, 0.0, 0.0, 0.0 };
                    kcap[row_at] = 0;
                }
                if (mask_slice) |ms| {
                    const dst_m = ms[row_at * words ..][0..words];
                    if (w.masks.len >= (r + 1) * words) {
                        @memcpy(dst_m, w.masks[r * words ..][0..words]);
                    } else {
                        @memset(dst_m, 0xFFFF_FFFF);
                    }
                }
                row_at += 1;
            }
        }
        spec = .{
            .seeds = seeds[0 .. 2 * total],
            .positions = positions[0..total],
            .cfgs = cfgs[0 .. 4 * total],
            .kcap = kcap[0..total],
            .mask = mask_buf,
            .mask_words = if (any_mask) @intCast(words) else 0,
            .scratch = samp_scratch,
        };
    } else if (use_f32_sample) {
        _ = try self.scratch.ensureLogits(self.model.device, self.model.config, self.follow);
        try self.scratch.ensureSampleTopk(self.model.device, total, self.follow);
        var di: usize = 0;
        for (windows, segments[0..windows.len]) |w, seg| {
            for (0..seg.rows) |r| {
                draws_buf[di] = .{ .sampling = w.stream.sampling, .position = w.positions[r] };
                di += 1;
            }
        }
    } else if (!all_greedy) {
        _ = try self.scratch.ensureLogits(self.model.device, self.model.config, self.follow);
    }

    @memcpy(self.scratch.ids.slice(u32, total), ids[0..total]);
    var rname_buf: [24]u8 = undefined;
    self.model.queue.roundBegin(std.fmt.bufPrint(&rname_buf, "dory_verify_{d}", .{total}) catch "dory_verify");
    defer self.model.queue.roundEnd();
    var start_loop: usize = 0;
    if (self.reuse_r1_prefix and self.options.r1_cascade and self.model.config.loops >= 2) blk_r1: {
        const c = self.model.config;
        const start_step = c.input + c.recurrent;
        for (self.model.tap_steps[0..self.model.taps]) |ts| {
            if (ts >= c.input and ts < start_step) break :blk_r1;
        }
        var off_chk: usize = 0;
        for (segments[0..windows.len]) |seg| {
            if (seg.cache.r1_prefix_input == null or seg.cache.r1_prefix_state == null) break :blk_r1;
            if (seg.cache.r1_p0 != seg.p0 or seg.cache.r1_len < seg.rows) break :blk_r1;
            if (!std.mem.eql(u32, seg.cache.r1_ids[0..seg.rows], ids[off_chk .. off_chk + seg.rows])) break :blk_r1;
            off_chk += seg.rows;
        }
        start_loop = 1;
    }
    for (segments[0..windows.len]) |seg| seg.cache.r1_len = 0;
    self.stat_verify_total += 1;
    if (start_loop > 0) self.stat_verify_reuse += 1;
    if (self.stats_enabled and self.stat_verify_total % 20 == 0) {
        std.log.info("dory 2DSD verify stats: reuse={d}/{d}", .{ self.stat_verify_reuse, self.stat_verify_total });
    }

    const cb = self.model.queue.commandBuffer();
    try fwd.encode(cb, self.model, &self.scratch, segments[0..windows.len], .{
        .head0 = 0,
        .heads = total,
        .argmax_dst = if (gpu_draw) fwd.b(self.scratch.argmax_id) else null,
        .sample = if (use_bf16_sample) &spec else null,
        .sample_draws = if (use_f32_sample) draws_buf[0..total] else null,
        .taps_dst = if (self.scratch.taps) |tb| fwd.b(tb) else null,
        .start_loop = start_loop,
        .skip_logits = all_greedy or use_bf16_sample,
    });
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("dory verify failed: {s}", .{msg});
        return error.GpuFailed;
    }
    if (gpu_draw) {
        const picked = self.scratch.argmax_id.slice(u32, total);
        var base: usize = 0;
        for (windows, out, segments[0..windows.len]) |w, o, seg| {
            const rows = seg.rows;
            seg.cache.len += rows;
            if (self.scratch.taps) |tb| {
                seg.cache.tap = .{ .buf = tb, .off = base * self.tapBytes(), .start = seg.p0, .rows = rows };
            }
            @memcpy(o.drafts, w.tokens);
            for (0..rows) |r| {
                const tok = picked[base + r];
                if (tok >= vocab) return error.InvalidDoryToken;
                o.sampled[r] = tok;
            }
            base += rows;
        }
        return;
    }
    const all = self.scratch.logits.slice(f32, total * vocab);
    var base: usize = 0;
    for (windows, out, segments[0..windows.len]) |w, o, seg| {
        const rows = seg.rows;
        seg.cache.len += rows;
        if (self.scratch.taps) |tb| {
            seg.cache.tap = .{ .buf = tb, .off = base * self.tapBytes(), .start = seg.p0, .rows = rows };
        }
        @memcpy(o.drafts, w.tokens);
        for (0..rows) |r| {
            const l = all[(base + r) * vocab ..][0..vocab];
            const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
            o.sampled[r] = try self.draw(l, w.stream.sampling, w.positions[r], mask);
            if (o.rows.len == rows) o.rows[r] = f32Row(l, o.sampled[r], w.stream.logprobs orelse 0);
        }
        @memcpy(seg.cache.logits.slice(f32, vocab), all[(base + rows - 1) * vocab ..][0..vocab]);
        base += rows;
    }
}

pub fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
    const self = Metal.cast(ptr);
    try self.drain();
    for (windows, paths) |w, path| {
        const cache = try self.cacheOf(w.stream);
        for (path, 0..) |r, i| if (r != i) return error.UnsupportedDoryTree;
        if (path.len == 0 or path.len > w.rows() or w.rows() > cache.len) return error.UnsupportedDoryWindow;
        cache.len = cache.len - w.rows() + path.len;
        if (cache.r1_out_synced > cache.len) cache.r1_out_synced = cache.len;
    }
}
