//! Vision tower detection, streamed Metal ViT encoding, and 3D M-RoPE span building for the iOS bridge.
const std = @import("std");
const builtin = @import("builtin");
const M = @import("metal");
const tf = @import("tensorfold");
const vl = tf.qwen_vl;
const vl_tower = tf.qwen_vl_tower;
const probes = @import("ios_probes.zig");

fn readOptionalFile(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ?[]u8 {
    const path = std.fs.path.join(a, &.{ dir, name }) catch return null;
    defer a.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch null;
}

pub fn detectVisionConfig(a: std.mem.Allocator, io: std.Io, dir: []const u8, hidden: usize) ?vl.Config {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const aa = arena_state.allocator();
    const cfg_json = readOptionalFile(aa, io, dir, "config.json") orelse return null;
    const pre_json = readOptionalFile(aa, io, dir, "preprocessor_config.json");
    const proc_json = readOptionalFile(aa, io, dir, "processor_config.json");
    const c = (vl.Config.parse(aa, cfg_json, pre_json, proc_json) catch return null) orelse return null;
    if (c.out_hidden != hidden) return null;
    const idx_json = readOptionalFile(aa, io, dir, "model.safetensors.index.json") orelse return null;
    if (std.mem.indexOf(u8, idx_json, "\"model.visual.") == null and std.mem.indexOf(u8, idx_json, "\"vision_tower.") == null) return null;
    return c;
}

pub fn encodeAndExpand(
    h: anytype,
    io: std.Io,
    raw_ids: []const u32,
    base_pos: usize,
    images_opt: ?[*]const probes.TfQwen4Image,
    image_count: u32,
    expanded_ids: *std.ArrayList(u32),
    err_buf: ?[*]u8,
    err_cap: usize,
) c_int {
    const a = h.a;
    const imgs_ptr = images_opt orelse {
        probes.writeErr(err_buf, err_cap, "null images pointer", .{});
        return -10;
    };
    const vc = h.vision_cfg orelse {
        probes.writeErr(err_buf, err_cap, "vision shard not present in this model pack", .{});
        return -11;
    };
    const n_imgs: usize = @intCast(image_count);
    const preps = a.alloc(vl.geometry.Prepared, n_imgs) catch {
        probes.writeErr(err_buf, err_cap, "oom vision preps", .{});
        return -12;
    };
    var preps_made: usize = 0;
    defer {
        for (preps[0..preps_made]) |pr| a.free(pr.pixels);
        a.free(preps);
    }
    var sum_tokens: u32 = 0;
    for (0..n_imgs) |ii| {
        const im = imgs_ptr[ii];
        const byte_len = @as(usize, im.width) * @as(usize, im.height) * 3;
        const max_tok: u32 = if (im.max_tokens == 0) 256 else @min(im.max_tokens, 512);
        const prep = vl.geometry.prepareRgb(
            a,
            .{ .width = im.width, .height = im.height, .pixels = @constCast(im.rgb[0..byte_len]) },
            @as(u64, ii + 1) * 0x9E37_79B9_7F4A_7C15,
            vc,
            max_tok,
        ) catch |err| {
            probes.writeErr(err_buf, err_cap, "image prepare failed: {s}", .{@errorName(err)});
            return -13;
        };
        preps[ii] = prep;
        preps_made += 1;
        sum_tokens += prep.tokens;
    }

    // Allocate reusable 1024-token (~4 MiB) vision row buffer on first image.
    const need_rows = h.vision_rows_used + sum_tokens;
    if (h.vision_rows == null) {
        const cap_rows: u32 = @max(@as(u32, 1024), need_rows);
        const row_bytes = @as(usize, cap_rows) * h.engine.c.hidden * 2;
        h.vision_rows = h.device.buffer(row_bytes, M.ResourceOptions.shared) catch {
            probes.writeErr(err_buf, err_cap, "oom vision row buffer", .{});
            return -14;
        };
        h.vision_rows_cap = cap_rows;
    }
    if (need_rows > h.vision_rows_cap) {
        probes.writeErr(err_buf, err_cap, "image token budget exceeded (tap Clear to start a new chat)", .{});
        return -14;
    }

    // Suspend mmap-backed LRU chunks only when headroom is tight (< 480 MiB) so iPad Pro keeps its warm cache.
    const avail_now = probes.procAvailableMemory();
    const yield_lru = if (avail_now > 0) (avail_now < 480 * 1024 * 1024) else (comptime builtin.os.tag == .ios);
    var suspended_lru = false;
    if (yield_lru) {
        h.storage.drain() catch {};
        if (h.engine.gpu.suspendExl3Lru()) |_| {
            suspended_lru = true;
            if (comptime M.metal4.enabled) M.metal4.purgeDropped() catch {};
            probes.releaseHeapPressure();
        } else |_| {}
    }
    defer {
        if (suspended_lru) {
            if (comptime M.metal4.enabled) M.metal4.purgeDropped() catch {};
            probes.releaseHeapPressure();
            h.engine.gpu.resumeExl3Lru() catch {};
        }
    }

    const prefixes = [_][]const u8{ "model.visual.", vl_tower.weights.prefix };
    const img_rows = a.alloc(u32, n_imgs) catch {
        probes.writeErr(err_buf, err_cap, "oom img_rows", .{});
        return -17;
    };
    defer a.free(img_rows);
    const hidden_bytes = h.engine.c.hidden * 2;
    {
        const vpool = M.objc.Pool.push();
        defer vpool.pop();
        const vq = h.device.queue() catch {
            probes.writeErr(err_buf, err_cap, "vision Metal queue failed", .{});
            return -16;
        };
        defer vq.deinit();

        const H = @TypeOf(h.*);
        const visProgress = struct {
            fn cb(done: u32, total: u32, raw: ?*anyopaque) void {
                const hh: *H = @ptrCast(@alignCast(raw.?));
                var buf: [96]u8 = undefined;
                const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], "Vision encoder: block {d}/{d}...", .{ done, total }) catch return;
                buf[s.len] = 0;
                const pct: f32 = if (total > 0) @as(f32, @floatFromInt(done)) / @as(f32, @floatFromInt(total)) else 0;
                hh.emitStatus("vision", pct, buf[0..s.len :0]);
            }
        }.cb;

        for (0..n_imgs) |ii| {
            const row_start = h.vision_rows_used;
            h.emitStatus("vision", 0.0, "Vision encoder: compiling & loading block 1/27...");
            vl_tower.Tower.encodeStreamed(
                a,
                io,
                h.device,
                vq,
                h.model_dir,
                &prefixes,
                vc,
                preps[ii].pixels,
                preps[ii].gh,
                preps[ii].gw,
                .{ .buf = h.vision_rows.?, .off = @as(usize, row_start) * hidden_bytes },
                visProgress,
                h,
            ) catch |err| {
                probes.writeErr(err_buf, err_cap, "vision encode failed: {s}", .{@errorName(err)});
                return -18;
            };
            img_rows[ii] = row_start;
            h.vision_rows_used += preps[ii].tokens;
        }
    }
    probes.releaseHeapPressure();

    var img_idx: usize = 0;
    const ImgLoc = struct { at: usize, tokens: u32, mh: u32, mw: u32, row: u32 };
    var locs: std.ArrayList(ImgLoc) = .empty;
    defer locs.deinit(a);
    for (raw_ids) |tid| {
        if (tid == vc.image_token and img_idx < n_imgs) {
            const pr = preps[img_idx];
            const at_abs = base_pos + expanded_ids.items.len;
            locs.append(a, .{ .at = at_abs, .tokens = pr.tokens, .mh = pr.gh / vc.merge, .mw = pr.gw / vc.merge, .row = img_rows[img_idx] }) catch {
                probes.writeErr(err_buf, err_cap, "oom locs", .{});
                return -19;
            };
            for (0..pr.tokens) |_| {
                expanded_ids.append(a, vc.image_token) catch {
                    probes.writeErr(err_buf, err_cap, "oom expanded_ids", .{});
                    return -19;
                };
            }
            img_idx += 1;
        } else {
            expanded_ids.append(a, tid) catch {
                probes.writeErr(err_buf, err_cap, "oom expanded_ids", .{});
                return -19;
            };
        }
    }
    if (img_idx == 0) {
        probes.writeErr(err_buf, err_cap, "prompt missing <|image_pad|> placeholder for attached image", .{});
        return -20;
    }

    const last_loc = locs.items[locs.items.len - 1];
    const new_frame_end: usize = last_loc.at + last_loc.tokens;
    var pos: usize = h.vision_frame_end;
    var cur: i64 = @as(i64, @intCast(h.vision_frame_end)) + @as(i64, h.vision_delta);
    for (locs.items) |loc| {
        while (pos < loc.at) : (pos += 1) {
            const p32: i32 = @intCast(cur);
            h.vision_pos3.appendSlice(a, &.{ p32, p32, p32 }) catch return -21;
            cur += 1;
        }
        for (0..loc.tokens) |k| {
            const r_idx: i64 = @intCast(k / loc.mw);
            const c_idx: i64 = @intCast(k % loc.mw);
            h.vision_pos3.appendSlice(a, &.{ @intCast(cur), @intCast(cur + r_idx), @intCast(cur + c_idx) }) catch return -21;
        }
        h.vision_spans.append(a, .{ .at = @intCast(loc.at), .n = loc.tokens, .row = loc.row }) catch return -21;
        pos += loc.tokens;
        cur += @max(@as(i64, loc.mh), @as(i64, loc.mw));
    }
    h.vision_frame_end = @intCast(new_frame_end);
    h.vision_delta = @intCast(cur - @as(i64, @intCast(new_frame_end)));
    h.slot.state.vision = .{
        .rows = h.vision_rows.?,
        .spans = h.vision_spans.items,
        .pos3 = h.vision_pos3.items,
        .frame_end = h.vision_frame_end,
        .delta = h.vision_delta,
    };
    return 0;
}
