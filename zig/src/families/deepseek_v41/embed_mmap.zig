//! Zero-copy reclaimable file-mmap of `embed.weight` on unified-memory ATS GPUs (e.g. GB10).
const std = @import("std");
const builtin = @import("builtin");
const quiet = builtin.is_test;
const cuda = @import("cuda");
const Pack = @import("pack.zig").Pack;
const plan = @import("plan.zig");
const named = @import("named.zig");
const load = @import("cuda_weights.zig");
const partition = @import("partition.zig");

/// TF_DSV41_EMBED_MMAP: unset = auto on Linux ATS GPUs, 0 = off (cuMemAlloc), 1 = enabled on ATS GPUs.
pub fn enabled() !?bool {
    return @import("sys").environment.read(?bool, "TF_DSV41_EMBED_MMAP", null);
}

/// True on Linux when the GPU natively translates host page tables (ATS / Grace-Blackwell unified memory).
pub fn supported(ctx: *const cuda.Context) bool {
    if (comptime builtin.os.tag != .linux) return false;
    return (ctx.attribute(.pageable_memory_access_uses_host_page_tables) catch 0) != 0;
}

/// Maps this rank's BF16 `embed.weight` shard slice directly from the checkpoint file if ATS is supported.
pub fn tryMap(w: *load.Weights, ctx: *const cuda.Context, pack: *const Pack, p: *const plan.Plan) !bool {
    const want = try enabled();
    if (want == false) return false;
    if (!supported(ctx)) return false;
    return mapFromPack(w, pack, p);
}

/// Maps `embed.weight` directly from `pack`'s open shard handle into `w` (used by `tryMap` and host tests).
pub fn mapFromPack(w: *load.Weights, pack: *const Pack, p: *const plan.Plan) !bool {
    if (comptime builtin.os.tag == .windows) return false;
    if (pack.bound != null or pack.handles.items.len == 0) return false;
    const v = findEmbed(p) orelse return false;
    if (v.info.dtype != .bf16 or v.info.rank != 2 or v.slice != .vocab_rows) return false;
    if (v.info.file >= pack.handles.items.len) return false;
    const part = try partition.share(@intCast(v.info.shape[0]), p.rank, p.world);
    const cols = v.info.shape[1];
    const row_bytes = std.math.mul(u64, cols, 2) catch return false;
    const abs_off = std.math.add(u64, v.info.start, std.math.mul(u64, row_bytes, part.lo) catch return false) catch return false;
    const slice_len_u64 = std.math.mul(u64, row_bytes, part.len) catch return false;
    if (slice_len_u64 == 0 or abs_off % 2 != 0) return false;
    const slice_len = std.math.cast(usize, slice_len_u64) orelse return false;
    const page: u64 = std.heap.pageSize();
    const lo = std.mem.alignBackward(u64, abs_off, page);
    const delta = std.math.cast(usize, abs_off - lo) orelse return false;
    const span = std.math.cast(usize, std.mem.alignForward(u64, abs_off + slice_len_u64, page) - lo) orelse return false;
    const fd = pack.handles.items[v.info.file].handle;
    const mem = std.posix.mmap(null, span, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, @intCast(lo)) catch return false;
    // A byte of each page, read now: else the GPU can wait for the disk at a token's first use.
    var at: usize = 0;
    while (at < mem.len) : (at += std.heap.pageSize()) _ = @as(*const volatile u8, &mem[at]).*;
    const ptr: u64 = @intFromPtr(mem.ptr) + delta;
    const shape = [_]usize{ part.len, cols };
    w.addMapped("embed", .bf16, &shape, ptr, slice_len, mem) catch |err| {
        std.posix.munmap(mem);
        return err;
    };
    if (!quiet) std.log.scoped(.dsv41).info(
        "dsv41 embed: mmap {d:.1} MiB from shard (ATS zero-copy, reclaimable; TF_DSV41_EMBED_MMAP=0 disables)",
        .{@as(f64, @floatFromInt(slice_len)) / (1 << 20)},
    );
    return true;
}

fn findEmbed(p: *const plan.Plan) ?plan.NativePlan {
    for (p.top) |v| if (std.mem.eql(u8, v.name, "embed.weight")) return v;
    return null;
}

/// Shallow plan copy omitting `embed.weight` from `top` so `named.Builder.top` skips reading it from disk.
pub fn withoutEmbed(p: *const plan.Plan, buf: *[8]plan.NativePlan) plan.Plan {
    var out = p.*;
    var n: usize = 0;
    for (p.top) |v| {
        if (std.mem.eql(u8, v.name, "embed.weight")) continue;
        if (n < buf.len) {
            buf[n] = v;
            n += 1;
        }
    }
    out.top = buf[0..n];
    return out;
}

/// Drops a named tensor from a built batch (used when a prepared `top` cache entry already contains `embed`).
pub fn dropNamed(b: *named.Builder, name: []const u8) void {
    var i: usize = 0;
    while (i < b.out.items.len) {
        if (std.mem.eql(u8, b.out.items[i].name, name)) {
            const item = b.out.orderedRemove(i);
            b.gpa.free(item.name);
            b.gpa.free(item.bytes);
            continue;
        }
        i += 1;
    }
}

const t = std.testing;

fn padSafetensorsEven(a: std.mem.Allocator, raw: []const u8) ![]u8 {
    const hl = std.mem.readInt(u64, raw[0..8], .little);
    const pad: usize = @intCast((8 - (hl % 8)) % 8);
    if (pad == 0) return a.dupe(u8, raw);
    const out = try a.alloc(u8, raw.len + pad);
    std.mem.writeInt(u64, out[0..8], hl + pad, .little);
    @memcpy(out[8..][0..@intCast(hl)], raw[8..][0..@intCast(hl)]);
    @memset(out[8 + @as(usize, @intCast(hl)) ..][0..pad], ' ');
    @memcpy(out[8 + @as(usize, @intCast(hl)) + pad ..], raw[8 + @as(usize, @intCast(hl)) ..]);
    return out;
}

test "embed_mmap: file-mapped BF16 vocab slices match named.Builder.top byte for byte across TP=1..3" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // 10 * 128 = 1280 vocab rows (tests uneven 4/3/3 128-block split at TP=3), D = 8 BF16 elements
    const V = 1280;
    const D = 8;
    const unpadded = try @import("pack.zig").image(a, &.{
        .{ .name = "embed.weight", .dtype = "BF16", .shape = &.{ V, D } },
        .{ .name = "norm.weight", .dtype = "F32", .shape = &.{D} },
    });
    defer a.free(unpadded);
    const data = try padSafetensorsEven(a, unpadded);
    defer a.free(data);
    // Write deterministic unique BF16 patterns into embed.weight payload
    const embed_bytes = V * D * 2;
    const norm_bytes = D * 4;
    const embed_start = data.len - embed_bytes - norm_bytes;
    for (0..V * D) |i| {
        const raw: u16 = @truncate(0x3f80 ^ (i * 2654435761));
        const val: u16 = if ((raw & 0x7f80) == 0x7f80) raw & ~@as(u16, 0x0080) else raw; // finite BF16 across all signs/subnormals
        std.mem.writeInt(u16, data[embed_start + 2 * i ..][0..2], val, .little);
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = data });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    var pack = try Pack.open(a, t.io, dir);
    defer pack.deinit();
    const emb_info = pack.get("embed.weight").?;
    const norm_info = pack.get("norm.weight").?;
    var top_arr = [_]plan.NativePlan{
        .{ .name = "embed.weight", .info = emb_info, .slice = .vocab_rows, .bytes = emb_info.nbytes },
        .{ .name = "norm.weight", .info = norm_info, .slice = .whole, .bytes = norm_info.nbytes },
    };
    for ([_]u32{ 1, 2, 3 }) |world| {
        for (0..world) |r| {
            const rank: u32 = @intCast(r);
            const p: plan.Plan = .{ .arena = std.heap.ArenaAllocator.init(a), .rank = rank, .world = world, .layers = &.{}, .top = &top_arr, .head = null, .dspark = null, .leftovers = &.{} };
            var ref_b: named.Builder = .{ .gpa = a, .io = t.io, .pack = &pack };
            defer ref_b.deinit();
            try ref_b.top(&p);
            const ref_emb = ref_b.find("embed").?;

            var w: load.Weights = .{ .gpa = a, .digest = false };
            defer w.close() catch unreachable;
            try t.expect(try mapFromPack(&w, &pack, &p));
            try t.expectEqual(@as(usize, 0), w.bytes); // reclaimable mmap adds 0 device-allocated bytes
            const got = w.get("embed").?;
            try t.expectEqual(named.Kind.bf16, got.kind);
            try t.expectEqual(ref_emb.bytes.len, got.len);
            try t.expectEqualSlices(usize, ref_emb.shape[0..ref_emb.rank], got.dims());
            const mapped_slice: [*]const u8 = @ptrFromInt(got.ptr);
            try t.expectEqualSlices(u8, ref_emb.bytes, mapped_slice[0..got.len]);

            // withoutEmbed skips reading embed.weight while keeping norm
            var buf: [8]plan.NativePlan = undefined;
            const no_emb = withoutEmbed(&p, &buf);
            var skip_b: named.Builder = .{ .gpa = a, .io = t.io, .pack = &pack };
            defer skip_b.deinit();
            try skip_b.top(&no_emb);
            try t.expect(skip_b.find("embed") == null);
            try t.expect(skip_b.find("norm") != null);

            // dropNamed cleanly removes embed from a full prepared batch
            dropNamed(&ref_b, "embed");
            try t.expect(ref_b.find("embed") == null);
            try t.expect(ref_b.find("norm") != null);
        }
    }
}

test "embed_mmap: refuses non-BF16 and odd-aligned embed weights and respects TF_DSV41_EMBED_MMAP=0 opt-out" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const data = try @import("pack.zig").image(a, &.{
        .{ .name = "embed.weight", .dtype = "F32", .shape = &.{ 128, 8 } },
    });
    defer a.free(data);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = data });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    var pack = try Pack.open(a, t.io, dir);
    defer pack.deinit();
    const emb_info = pack.get("embed.weight").?;
    var top_arr = [_]plan.NativePlan{.{ .name = "embed.weight", .info = emb_info, .slice = .vocab_rows, .bytes = emb_info.nbytes }};
    const p: plan.Plan = .{ .arena = std.heap.ArenaAllocator.init(a), .rank = 0, .world = 1, .layers = &.{}, .top = &top_arr, .head = null, .dspark = null, .leftovers = &.{} };
    var w: load.Weights = .{ .gpa = a, .digest = false };
    defer w.close() catch unreachable;
    try t.expect(!try mapFromPack(&w, &pack, &p));
    try t.expect(w.get("embed") == null);

    // Odd-byte header offset cleanly refuses mmap rather than exposing misaligned uint16_t reads
    var tmp_odd = t.tmpDir(.{});
    defer tmp_odd.cleanup();
    const odd_data = try @import("pack.zig").image(a, &.{
        .{ .name = "embed.weight", .dtype = "BF16", .shape = &.{ 1280, 8 } },
        .{ .name = "norm.weight", .dtype = "F32", .shape = &.{8} },
    });
    defer a.free(odd_data);
    try tmp_odd.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = odd_data });
    const odd_dir = try tmp_odd.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(odd_dir);
    var odd_pack = try Pack.open(a, t.io, odd_dir);
    defer odd_pack.deinit();
    const odd_info = odd_pack.get("embed.weight").?;
    try t.expectEqual(@as(u64, 1), odd_info.start % 2);
    var odd_top = [_]plan.NativePlan{.{ .name = "embed.weight", .info = odd_info, .slice = .vocab_rows, .bytes = odd_info.nbytes }};
    const odd_p: plan.Plan = .{ .arena = std.heap.ArenaAllocator.init(a), .rank = 0, .world = 1, .layers = &.{}, .top = &odd_top, .head = null, .dspark = null, .leftovers = &.{} };
    try t.expect(!try mapFromPack(&w, &odd_pack, &odd_p));
    try t.expect(w.get("embed") == null);

    const env = @import("sys").env;
    _ = env.setenv("TF_DSV41_EMBED_MMAP", "0", 1);
    defer _ = env.unsetenv("TF_DSV41_EMBED_MMAP");
    try t.expectEqual(@as(?bool, false), try enabled());
}
