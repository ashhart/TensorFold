//! Block-by-block streamed Metal Qwen-VL vision tower reusing one staging buffer across passes.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const Config = @import("config.zig").Config;
const grid = @import("grid.zig");
const wts = @import("weights.zig");
const shards = @import("shards.zig");
const tower_mod = @import("tower.zig");

const Tower = tower_mod.Tower;
const Ref = wts.Ref;

const StreamReader = struct {
    cur_path: ?[:0]const u8 = null,
    cur_fd: std.c.fd_t = -1,

    fn close(r: *StreamReader) void {
        if (r.cur_fd >= 0) {
            _ = std.c.close(r.cur_fd);
            r.cur_fd = -1;
            r.cur_path = null;
        }
    }

    fn load(
        r: *StreamReader,
        aa: std.mem.Allocator,
        map: std.StringArrayHashMapUnmanaged(shards.Src),
        pfx: []const u8,
        suffix: []const u8,
        shape: []const usize,
        is_patch: bool,
        cfg: Config,
        buf: mtl.Buffer,
        at: *usize,
    ) !struct { ref: Ref, patch_layout: ?wts.PatchLayout } {
        const name = try std.fmt.allocPrint(aa, "{s}{s}", .{ pfx, suffix });
        const s = map.get(name) orelse return error.MissingVisionTensor;
        const layout = if (is_patch) wts.patchLayout(s.e.rank, s.e.shape[0..s.e.rank], cfg) else null;
        const ok = if (is_patch)
            layout != null
        else
            s.e.rank == shape.len and std.mem.eql(usize, s.e.shape[0..s.e.rank], shape);
        if (s.e.dtype != .bf16 or !ok) return error.UnexpectedVisionTensor;
        const len = s.e.end - s.e.begin;
        const off = std.mem.alignForward(usize, at.*, 256);
        if (off + len > buf.length()) return error.OutOfMemory;
        const same_path = if (r.cur_path) |cp| std.mem.eql(u8, cp, s.path) else false;
        if (!same_path) {
            r.close();
            const fd = std.c.open(s.path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.OpenFailed;
            if (comptime builtin.os.tag.isDarwin()) _ = std.c.fcntl(fd, 48, @as(c_int, 1));
            r.cur_fd = fd;
            r.cur_path = s.path;
        }
        try shards.readAll(r.cur_fd, buf.contents()[off..][0..len], s.off);
        at.* = off + len;
        return .{ .ref = .{ .buf = buf, .off = off }, .patch_layout = layout };
    }
};

fn a256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

/// Page-aligned byte size of the single reusable weight-staging buffer for `c`.
pub fn stageBytes(c: Config) usize {
    const h: usize = c.hidden;
    const m_dim: usize = c.merged();
    const inter: usize = c.intermediate;
    const embed_bytes = a256(2 * h * c.patchWidth()) + a256(2 * h) + a256(2 * @as(usize, c.positions) * h);
    const block_bytes = a256(2 * h) * 6 + a256(2 * 3 * h * h) + a256(2 * 3 * h) + a256(2 * h * h) + a256(2 * inter * h) * 2 + a256(2 * inter);
    const merger_bytes = a256(2 * h) * 2 + a256(2 * m_dim * m_dim) + a256(2 * m_dim) + a256(2 * @as(usize, c.out_hidden) * m_dim) + a256(2 * @as(usize, c.out_hidden));
    return std.mem.alignForward(usize, @max(embed_bytes, @max(block_bytes, merger_bytes)) + 4096, 16384);
}

/// Stream vision blocks one at a time through one page-aligned staging buffer into `out`.
pub fn encodeStreamed(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    queue: mtl.Queue,
    dir: []const u8,
    prefixes: []const []const u8,
    c: Config,
    pixels: []const f32,
    gh: u32,
    gw: u32,
    out: Ref,
    progress_cb: ?*const fn (done: u32, total: u32, ctx: ?*anyopaque) void,
    progress_ctx: ?*anyopaque,
) !void {
    if (prefixes.len == 0) return error.NoVisionTower;
    if (c.taps().len != 0) return error.UnsupportedDeepStack;
    const M = c.merge;
    const P: u32 = gh * gw;
    if (P == 0 or gh % M != 0 or gw % M != 0 or pixels.len != @as(usize, P) * c.patchWidth()) return error.ImageGrid;

    const outer_pool = mtl.objc.Pool.push();
    defer outer_pool.pop();

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var used_prefix: []const u8 = wts.prefix;
    var found: std.StringArrayHashMapUnmanaged(shards.Src) = .empty;
    for (prefixes, 0..) |pfx, pi| {
        found = shards.headersFor(arena, io, dir, pfx) catch |err| switch (err) {
            error.NoVisionTower => if (pi + 1 < prefixes.len) continue else return err,
            else => return err,
        };
        used_prefix = pfx;
        break;
    }

    const h: usize = c.hidden;
    const m_dim: usize = c.merged();
    const inter: usize = c.intermediate;
    const stage_alloc = stageBytes(c);

    const stage_mem = try std.posix.mmap(null, stage_alloc, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(stage_mem);
    const stage_buf = try device.bufferNoCopy(stage_mem.ptr, stage_mem.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    defer stage_buf.deinit();

    const plan = tower_mod.Scratch.of(c, P);
    const scratch_alloc = std.mem.alignForward(usize, plan.bytes(), 16384);
    const scratch_mem = try std.posix.mmap(null, scratch_alloc, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(scratch_mem);
    const scratch_buf = try device.bufferNoCopy(scratch_mem.ptr, scratch_mem.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    defer scratch_buf.deinit();

    const inv = try gpa.alloc(f32, c.headDim() / 4);
    defer gpa.free(inv);
    grid.invFreq(inv, c.headDim(), tower_mod.theta);

    var t: Tower = undefined;
    t.gpa = gpa;
    t.c = c;
    t.k = try tower_mod.Kernels.load(gpa, device);
    defer t.k.deinit();
    t.scratch = scratch_buf;
    t.inv = inv;
    t.max_patches = P;
    t.chunk = plan.chunk;
    t.bytes = stage_alloc + scratch_alloc;

    var sat: usize = 0;
    const views = [_]*Ref{ &t.patches, &t.taps, &t.tap_w, &t.cos, &t.sin, &t.x, &t.xn, &t.att, &t.qkv, &t.q, &t.k_, &t.v, &t.s, &t.o, &t.mid };
    for (views, plan.parts) |view, n| {
        view.* = .{ .buf = t.scratch, .off = sat };
        sat += a256(n);
    }
    t.tables(pixels, gh, gw);

    var rdr: StreamReader = .{};
    defer rdr.close();

    // Pass 0: patch_embed + pos_embed -> t.x.
    {
        const step_pool = mtl.objc.Pool.push();
        defer step_pool.pop();
        var at: usize = 0;
        const pw = try rdr.load(arena, found, used_prefix, "patch_embed.proj.weight", &.{}, true, c, stage_buf, &at);
        const pb = try rdr.load(arena, found, used_prefix, "patch_embed.proj.bias", &.{h}, false, c, stage_buf, &at);
        const pos = try rdr.load(arena, found, used_prefix, "pos_embed.weight", &.{ c.positions, h }, false, c, stage_buf, &at);
        if (pw.patch_layout == .mlx_5d) try wts.turnPatch(gpa, pw.ref, c);
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        t.linear(e, t.patches, pw.ref, t.xn, P, c.hidden, c.patchWidth());
        e.setPipeline(t.k.embed);
        for ([_]Ref{ t.xn, pb.ref, pos.ref, t.taps, t.tap_w }, 0..) |r, idx| e.setBuffer(r.buf, r.off, idx);
        e.setValue(c.hidden, 5);
        e.setBuffer(t.x.buf, t.x.off, 6);
        e.dispatchThreads(mtl.Size.of(c.hidden, P, 1), mtl.Size.of(256, 1, 1));
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("qwen vision streamed embed failed: {s}", .{msg});
            return error.TowerGpuFailure;
        }
    }

    // Passes 1..depth: stream one transformer block at a time into stage_buf.
    for (0..c.depth) |bi| {
        const step_pool = mtl.objc.Pool.push();
        defer step_pool.pop();
        var at: usize = 0;
        var blk: wts.Block = undefined;
        const fields = .{
            .{ "norm1.weight", &blk.norm1_w, &[_]usize{h} },
            .{ "norm1.bias", &blk.norm1_b, &[_]usize{h} },
            .{ "attn.qkv.weight", &blk.qkv_w, &[_]usize{ 3 * h, h } },
            .{ "attn.qkv.bias", &blk.qkv_b, &[_]usize{3 * h} },
            .{ "attn.proj.weight", &blk.proj_w, &[_]usize{ h, h } },
            .{ "attn.proj.bias", &blk.proj_b, &[_]usize{h} },
            .{ "norm2.weight", &blk.norm2_w, &[_]usize{h} },
            .{ "norm2.bias", &blk.norm2_b, &[_]usize{h} },
            .{ "mlp.linear_fc1.weight", &blk.fc1_w, &[_]usize{ inter, h } },
            .{ "mlp.linear_fc1.bias", &blk.fc1_b, &[_]usize{inter} },
            .{ "mlp.linear_fc2.weight", &blk.fc2_w, &[_]usize{ h, inter } },
            .{ "mlp.linear_fc2.bias", &blk.fc2_b, &[_]usize{h} },
        };
        var sbuf: [64]u8 = undefined;
        inline for (fields) |f| {
            const suffix = try std.fmt.bufPrint(&sbuf, "blocks.{d}.{s}", .{ bi, f[0] });
            const loaded = try rdr.load(arena, found, used_prefix, suffix, f[2], false, c, stage_buf, &at);
            f[1].* = loaded.ref;
        }
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        t.block(e, blk, P);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("qwen vision streamed block {d} failed: {s}", .{ bi, msg });
            return error.TowerGpuFailure;
        }
        if (progress_cb) |pcb| pcb(@intCast(bi + 1), c.depth, progress_ctx);
    }

    // Final pass: merger -> out.
    {
        const step_pool = mtl.objc.Pool.push();
        defer step_pool.pop();
        var at: usize = 0;
        var m: wts.Merger = undefined;
        const tail = .{
            .{ "merger.norm.weight", &m.norm_w, &[_]usize{h} },
            .{ "merger.norm.bias", &m.norm_b, &[_]usize{h} },
            .{ "merger.linear_fc1.weight", &m.fc1_w, &[_]usize{ m_dim, m_dim } },
            .{ "merger.linear_fc1.bias", &m.fc1_b, &[_]usize{m_dim} },
            .{ "merger.linear_fc2.weight", &m.fc2_w, &[_]usize{ c.out_hidden, m_dim } },
            .{ "merger.linear_fc2.bias", &m.fc2_b, &[_]usize{c.out_hidden} },
        };
        inline for (tail) |f| {
            const loaded = try rdr.load(arena, found, used_prefix, f[0], f[2], false, c, stage_buf, &at);
            f[1].* = loaded.ref;
        }
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        t.merger(e, m, out, P, false);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("qwen vision streamed merger failed: {s}", .{msg});
            return error.TowerGpuFailure;
        }
    }
}

fn bf16Small(seed: usize) u16 {
    const v: f32 = (@as(f32, @floatFromInt(seed % 17)) - 8.0) * 0.03125;
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

fn writeSyntheticTower(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: Config, pfx: []const u8, flip_block1: bool) !void {
    var ar_state = std.heap.ArenaAllocator.init(a);
    defer ar_state.deinit();
    const ar = ar_state.allocator();
    const h: usize = c.hidden;
    const inter: usize = c.intermediate;
    const m_dim: usize = c.merged();
    const Entry = struct { name: []const u8, shape: []const usize };
    var entries: std.ArrayList(Entry) = .empty;
    try entries.append(ar, .{ .name = "patch_embed.proj.weight", .shape = &.{ h, c.temporal, c.patch, c.patch, 3 } });
    try entries.append(ar, .{ .name = "patch_embed.proj.bias", .shape = &.{h} });
    try entries.append(ar, .{ .name = "pos_embed.weight", .shape = &.{ c.positions, h } });
    for (0..c.depth) |bi| {
        const parts = .{
            .{ "norm1.weight", &[_]usize{h} },
            .{ "norm1.bias", &[_]usize{h} },
            .{ "attn.qkv.weight", &[_]usize{ 3 * h, h } },
            .{ "attn.qkv.bias", &[_]usize{3 * h} },
            .{ "attn.proj.weight", &[_]usize{ h, h } },
            .{ "attn.proj.bias", &[_]usize{h} },
            .{ "norm2.weight", &[_]usize{h} },
            .{ "norm2.bias", &[_]usize{h} },
            .{ "mlp.linear_fc1.weight", &[_]usize{ inter, h } },
            .{ "mlp.linear_fc1.bias", &[_]usize{inter} },
            .{ "mlp.linear_fc2.weight", &[_]usize{ h, inter } },
            .{ "mlp.linear_fc2.bias", &[_]usize{h} },
        };
        inline for (parts) |pt| {
            try entries.append(ar, .{ .name = try std.fmt.allocPrint(ar, "blocks.{d}.{s}", .{ bi, pt[0] }), .shape = pt[1] });
        }
    }
    try entries.append(ar, .{ .name = "merger.norm.weight", .shape = &.{h} });
    try entries.append(ar, .{ .name = "merger.norm.bias", .shape = &.{h} });
    try entries.append(ar, .{ .name = "merger.linear_fc1.weight", .shape = &.{ m_dim, m_dim } });
    try entries.append(ar, .{ .name = "merger.linear_fc1.bias", .shape = &.{m_dim} });
    try entries.append(ar, .{ .name = "merger.linear_fc2.weight", .shape = &.{ c.out_hidden, m_dim } });
    try entries.append(ar, .{ .name = "merger.linear_fc2.bias", .shape = &.{c.out_hidden} });

    var hdr: std.ArrayList(u8) = .empty;
    var payload: std.ArrayList(u8) = .empty;
    try hdr.append(ar, '{');
    for (entries.items, 0..) |ent, ei| {
        var elems: usize = 1;
        for (ent.shape) |d| elems *= d;
        const begin = payload.items.len;
        const slot = try payload.addManyAsSlice(ar, elems * 2);
        const is_norm_w = std.mem.endsWith(u8, ent.name, "norm.weight") or std.mem.endsWith(u8, ent.name, "norm1.weight") or std.mem.endsWith(u8, ent.name, "norm2.weight");
        const tweak = flip_block1 and std.mem.eql(u8, ent.name, "blocks.1.mlp.linear_fc2.bias");
        for (0..elems) |k| {
            const word: u16 = if (tweak) 0x3f80 else if (is_norm_w) 0x3f80 else bf16Small(ei * 31 + k);
            std.mem.writeInt(u16, slot[k * 2 ..][0..2], word, .little);
        }
        if (ei > 0) try hdr.append(ar, ',');
        try hdr.print(ar, "\"{s}{s}\":{{\"dtype\":\"BF16\",\"shape\":[", .{ pfx, ent.name });
        for (ent.shape, 0..) |d, di| try hdr.print(ar, "{s}{d}", .{ if (di > 0) "," else "", d });
        try hdr.print(ar, "],\"data_offsets\":[{d},{d}]}}", .{ begin, begin + elems * 2 });
    }
    try hdr.append(ar, '}');
    var file = try ar.alloc(u8, 8 + hdr.items.len + payload.items.len);
    std.mem.writeInt(u64, file[0..8], hdr.items.len, .little);
    @memcpy(file[8..][0..hdr.items.len], hdr.items);
    @memcpy(file[8 + hdr.items.len ..], payload.items);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file });
}

test "qwen_vl streamed host: stageBytes stays far below full weights and invalid calls refuse" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var cfg_arena = std.heap.ArenaAllocator.init(gpa);
    defer cfg_arena.deinit();
    const sample = @import("config.zig");
    const full_cfg = (try Config.parse(cfg_arena.allocator(), sample.sample_config, null, null)).?;
    const full_bytes = try wts.bytes(gpa, full_cfg);
    try std.testing.expect(stageBytes(full_cfg) * 10 < full_bytes);

    var deep_cfg = full_cfg;
    deep_cfg.deepstack_len = 1;
    deep_cfg.deepstack[0] = 0;
    const dummy_ref: Ref = .{ .buf = undefined, .off = 0 };
    try std.testing.expectError(error.NoVisionTower, encodeStreamed(gpa, io, undefined, undefined, ".", &.{}, full_cfg, &.{}, 2, 2, dummy_ref, null, null));
    try std.testing.expectError(error.UnsupportedDeepStack, encodeStreamed(gpa, io, undefined, undefined, ".", &.{wts.prefix}, deep_cfg, &.{}, 2, 2, dummy_ref, null, null));
    try std.testing.expectError(error.ImageGrid, encodeStreamed(gpa, io, undefined, undefined, ".", &.{wts.prefix}, full_cfg, &.{}, 3, 2, dummy_ref, null, null));
}

test "qwen_vl streamed metal: bit-equal parity against resident Tower with negative control" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var cfg_arena = std.heap.ArenaAllocator.init(gpa);
    defer cfg_arena.deinit();
    const sample = @import("config.zig");
    const full_cfg = (try Config.parse(cfg_arena.allocator(), sample.sample_config, null, null)).?;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var small = full_cfg;
    small.depth = 2;
    small.hidden = 128;
    small.intermediate = 256;
    small.heads = 2;
    small.out_hidden = 128;
    small.patch = 2;
    small.temporal = 2;
    small.merge = 2;
    small.positions = 4;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeSyntheticTower(gpa, io, tmp.dir, small, wts.prefix, false);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);

    const gh: u32 = 2;
    const gw: u32 = 2;
    const P: usize = gh * gw;
    const pixels = try gpa.alloc(f32, P * small.patchWidth());
    defer gpa.free(pixels);
    for (pixels, 0..) |*px, i| px.* = (@as(f32, @floatFromInt(i % 13)) - 6.0) * 0.125;

    const out_elems = (P / (small.merge * small.merge)) * small.out_hidden;
    const res_buf = try device.buffer(out_elems * 2, mtl.ResourceOptions.shared);
    defer res_buf.deinit();
    const str_buf = try device.buffer(out_elems * 2, mtl.ResourceOptions.shared);
    defer str_buf.deinit();

    const tower = try Tower.load(gpa, io, device, dir, small, 4);
    defer tower.deinit();
    try tower.image(queue, pixels, gh, gw, .{ .buf = res_buf });

    const Ctx = struct {
        calls: u32 = 0,
        last_done: u32 = 0,
        last_total: u32 = 0,
        fn cb(done: u32, total: u32, raw: ?*anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.calls += 1;
            self.last_done = done;
            self.last_total = total;
        }
    };
    var ctx: Ctx = .{};
    try encodeStreamed(gpa, io, device, queue, dir, &.{wts.prefix}, small, pixels, gh, gw, .{ .buf = str_buf }, Ctx.cb, &ctx);
    try std.testing.expectEqual(@as(u32, 2), ctx.calls);
    try std.testing.expectEqual(@as(u32, 2), ctx.last_done);
    try std.testing.expectEqual(@as(u32, 2), ctx.last_total);
    try std.testing.expectEqualSlices(u16, res_buf.slice(u16, out_elems), str_buf.slice(u16, out_elems));

    // Negative control: mutating block 1 changes streamed output bytes.
    try writeSyntheticTower(gpa, io, tmp.dir, small, wts.prefix, true);
    const bad_buf = try device.buffer(out_elems * 2, mtl.ResourceOptions.shared);
    defer bad_buf.deinit();
    try encodeStreamed(gpa, io, device, queue, dir, &.{wts.prefix}, small, pixels, gh, gw, .{ .buf = bad_buf }, null, null);
    try std.testing.expect(!std.mem.eql(u16, res_buf.slice(u16, out_elems), bad_buf.slice(u16, out_elems)));
}
