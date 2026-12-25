//! Device probe for issue #3622: runs the Qwen4 Ultra Vulkan routed+shared expert path over a
//! fabricated one-layer TFP6 pack and prints wall time plus output hashes. The shard content is
//! deterministic PRNG bytes, so a serial-launch build and a grouped-launch build compare
//! bit-for-bit on the same GPU.
//!
//! usage: tf-vulkan-moe-probe <spirv_dir> <pack_dir> <rows> <iters> [shared|spread|mixed]
const std = @import("std");
const vk = @import("vulkan");
const core = @import("core");
const format = core.tfq6_format;
const Packed = @import("src/families/qwen4/vulkan_experts.zig");
const Storage = @import("src/families/qwen4/vulkan_storage.zig").Backend;
const Arena = @import("src/families/qwen4/arena.zig").Arena(Storage);

const hidden = 2048;
const intermediate = 512;
const experts = 256;
const top = 8;
const shard_layers = 40;
const timeout = 10 * std.time.ns_per_s;

const Dist = enum { shared, spread, mixed };

const Stats = struct { groups: usize, multi: usize };

fn shader(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]align(4) const u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(path);
    const file = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    defer a.free(file);
    const aligned = try a.alignedAlloc(u8, .@"4", file.len);
    @memcpy(aligned, file);
    return aligned;
}

fn bf16(value: f32) u16 {
    const u: u32 = @bitCast(value);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

/// One 16K-aligned synthetic layer shard: every routed and shared projection's metadata names the
/// same validated weight, scale and su/sv windows (all 512x2048 / 2048x512 tensors at rate_x2=9
/// share identical word counts), so the shard stays under a megabyte while exercising the real
/// descriptor, admission and kernel path.
fn shard(a: std.mem.Allocator) ![]u8 {
    const count = 257 * 3;
    const scales = format.alignUp16k(64 + count * @sizeOf(format.Tfp6TensorMeta));
    const vectors = scales + format.align_16k;
    const words = vectors + format.align_16k;
    const wc = try format.tensorU32Words(512, 2048, 9);
    const bytes = try a.alloc(u8, @intCast(format.alignUp16k(words + wc * 4)));
    @memset(bytes, 0);
    var seed: u64 = 0x9e3779b97f4a7c15;
    for (std.mem.bytesAsSlice(u32, bytes[words..][0 .. wc * 4])) |*v| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        v.* = @truncate(seed);
    }
    for (std.mem.bytesAsSlice(u16, bytes[scales..vectors])) |*h| h.* = 0x3C00;
    for (std.mem.bytesAsSlice(u16, bytes[vectors..words])) |*h| h.* = 0x3C00;
    const hash = std.hash.XxHash64.hash(0, bytes[words..][0 .. wc * 4]);
    const header: format.Tfp6Header = .{
        .magic = format.magic_tfp6,
        .version = format.format_version,
        .num_tensors = count,
        .flags = format.flag_a8_hadamard,
        .off_meta = 64,
        .off_scales = scales,
        .off_su_sv = vectors,
        .off_weights = words,
        .total_scale_halfs = @intCast((vectors - scales) / 2),
        .total_weight_words = wc,
    };
    @memcpy(bytes[0..64], std.mem.asBytes(&header));
    const metas = std.mem.bytesAsSlice(format.Tfp6TensorMeta, bytes[64..][0 .. count * @sizeOf(format.Tfp6TensorMeta)]);
    for (metas, 0..) |*m, i| {
        const suffix = ([_][]const u8{ "gate", "up", "down" })[i % 3];
        _ = if (i < experts * 3)
            try std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ i / 3, suffix })
        else
            try std.fmt.bufPrint(&m.name, "shared.{s}", .{suffix});
        const down_proj = i % 3 == 2;
        m.r = if (down_proj) hidden else intermediate;
        m.c = if (down_proj) intermediate else hidden;
        m.rate_x2 = 9;
        m.flags = format.flag_a8_hadamard | format.flag_has_su | format.flag_has_sv;
        m.sc_off = 0;
        m.su_off = 0;
        m.sv_off = 2048;
        m.word_off = 0;
        m.word_count = wc;
        m.weight_xxh64 = hash;
    }
    _ = try format.validateTfp6Shard(bytes);
    return bytes;
}

/// Writes moe_L00..moe_L39 once so the stock single-rank Provider admits the pack.
fn ensurePack(a: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    var name: [64]u8 = undefined;
    const first = try std.fmt.bufPrint(&name, "{s}/moe_L00.tffp6", .{dir});
    if (std.Io.Dir.cwd().access(io, first, .{})) |_| return else |_| {}
    const bytes = try shard(a);
    defer a.free(bytes);
    for (0..shard_layers) |i| {
        const path = try std.fmt.bufPrint(&name, "{s}/moe_L{d:0>2}.tffp6", .{ dir, i });
        var f = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, bytes);
    }
}

fn upload(b: *Storage, buffer: vk.Buffer, offset: usize, bytes: []const u8) !void {
    try vk.orExit(vk.upload(b.commands, buffer, offset, b.staging, bytes, b.timeout_ns));
}

fn readback(a: std.mem.Allocator, b: *Storage, buffer: vk.Buffer, offset: usize, len: usize) !u64 {
    const out = try a.alloc(u8, len);
    defer a.free(out);
    try vk.orExit(vk.download(b.commands, buffer, offset, b.staging, out, b.timeout_ns));
    return std.hash.XxHash64.hash(0, out);
}

/// Counting-sort of the downloaded picks, mirroring the launch path's grouping, so the probe
/// reports how many expert launches each distribution produces.
fn groupStats(ids: []const i32) Stats {
    var counts: [experts]u32 = @splat(0);
    for (ids) |id| counts[@intCast(id)] += 1;
    var out: Stats = .{ .groups = 0, .multi = 0 };
    for (counts) |c| {
        if (c == 0) continue;
        out.groups += 1;
        if (c > 1) out.multi += 1;
    }
    return out;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 5) {
        std.debug.print("usage: tf-vulkan-moe-probe <spirv_dir> <pack_dir> <rows> <iters> [shared|spread|mixed]\n", .{});
        return 2;
    }
    const spv_dir = args[1];
    const pack_dir = args[2];
    const rows = try std.fmt.parseInt(u32, args[3], 10);
    const iters = try std.fmt.parseInt(u32, args[4], 10);
    const dist = if (args.len > 5) std.meta.stringToEnum(Dist, args[5]) orelse return 2 else .shared;
    const device_index: ?u32 = if (args.len > 6) try std.fmt.parseInt(u32, args[6], 10) else null;
    if (rows == 0 or rows > 128) return error.Qwen4RouterShape;

    try ensurePack(a, init.io, pack_dir);
    var rt = try vk.Runtime.open();
    defer rt.close();
    var dev = try vk.Device.open(&rt, .{ .index = device_index, .features = .{ .storage16 = true, .int16 = true } });
    defer dev.close();
    var cmd = try vk.Commands.init(&dev);
    defer cmd.deinit();
    var staging = try vk.Buffer.init(&dev, .staging, 8 << 20);
    defer staging.deinit();
    var storage: Storage = .{ .dev = &dev, .commands = &cmd, .staging = staging, .timeout_ns = timeout };

    const images: Packed.Shaders = .{
        .tfq6 = .{
            .prepare_bf16 = try shader(a, init.io, spv_dir, "tfq6_prepare_bf16.spv"),
            .prepare_f32 = try shader(a, init.io, spv_dir, "tfq6_prepare_f32.spv"),
            .project_bf16 = try shader(a, init.io, spv_dir, "tfq6_project_bf16.spv"),
            .project_f32 = try shader(a, init.io, spv_dir, "tfq6_project_f32.spv"),
        },
        .route = try shader(a, init.io, spv_dir, "route.spv"),
        .mix = try shader(a, init.io, spv_dir, "mix.spv"),
        .act = try shader(a, init.io, spv_dir, "expert_act.spv"),
    };
    var e = try Packed.Experts.init(a, init.io, &storage, pack_dir, Packed.device_bytes + (64 << 20), images);
    defer e.deinitDrained();

    var arena = try Arena.open(&storage, 96 << 20, 1 << 30);
    const x = try arena.take(rows, hidden, .bf16);
    const logits = try arena.take(rows, experts, .bf16);
    const shared_gate = try arena.take(rows, 1, .bf16);
    const shared = try arena.take(rows, hidden, .bf16);
    const shared_act = try arena.take(rows, intermediate, .bf16);
    const picks = try arena.take(rows, top, .i32);
    const weights = try arena.take(rows, top, .bf16);
    const acts = try arena.take(rows, top * intermediate, .bf16);
    const down = try arena.take(rows, top * hidden, .bf16);
    const y = try arena.take(rows, hidden, .bf16);

    const r: usize = rows;
    const x_host = try a.alloc(u16, r * hidden);
    for (x_host, 0..) |*v, i| v.* = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 97)) - 48)) / 64.0);
    const gate_host = try a.alloc(u16, r);
    for (gate_host) |*v| v.* = bf16(0.5);
    const logits_host = try a.alloc(u16, r * experts);
    for (logits_host) |*v| v.* = bf16(-20.0);
    for (0..r) |row| {
        for (0..top) |j| {
            const pick: usize = switch (dist) {
                // every row picks the same 8 experts: maximal members per group
                .shared => j,
                // disjoint picks per row while they fit: the no-grouping floor
                .spread => (row * top + j) % experts,
                // rows share each of 4 pick sets: mid-size groups
                .mixed => (row % 4) * 8 + j,
            };
            logits_host[row * experts + pick] = bf16(@floatFromInt(8 - @as(i32, @intCast(j))));
        }
    }
    const zeros = try a.alloc(u8, r * top * hidden * 2);
    defer a.free(zeros);
    @memset(zeros, 0);
    try upload(&storage, x.buffer, x.offset, std.mem.sliceAsBytes(x_host));
    try upload(&storage, logits.buffer, logits.offset, std.mem.sliceAsBytes(logits_host));
    try upload(&storage, shared_gate.buffer, shared_gate.offset, std.mem.sliceAsBytes(gate_host));
    try upload(&storage, shared.buffer, shared.offset, zeros[0 .. r * hidden * 2]);
    try upload(&storage, shared_act.buffer, shared_act.offset, zeros[0 .. r * intermediate * 2]);
    try upload(&storage, picks.buffer, picks.offset, zeros[0 .. r * top * 4]);
    try upload(&storage, weights.buffer, weights.offset, zeros[0 .. r * top * 2]);
    try upload(&storage, acts.buffer, acts.offset, zeros[0 .. r * top * intermediate * 2]);
    try upload(&storage, down.buffer, down.offset, zeros[0 .. r * top * hidden * 2]);
    try upload(&storage, y.buffer, y.offset, zeros[0 .. r * hidden * 2]);

    // warmup: shader modules warm, descriptor caches hot, then the timed block
    try e.sharedExpertForward(0, x, shared_act, shared);
    try e.expertsForward(0, x, logits, shared_gate, shared, picks, weights, acts, down, y);
    try vk.orExit(cmd.submit(timeout));
    const start = std.Io.Clock.awake.now(init.io);
    for (0..iters) |_| {
        try e.sharedExpertForward(0, x, shared_act, shared);
        try e.expertsForward(0, x, logits, shared_gate, shared, picks, weights, acts, down, y);
    }
    try vk.orExit(cmd.submit(timeout));
    const done = std.Io.Clock.awake.now(init.io);
    const ms = @as(f64, @floatFromInt(start.durationTo(done).toNanoseconds())) / 1e6;

    const ids = try a.alloc(i32, r * top);
    defer a.free(ids);
    try vk.orExit(vk.download(&cmd, picks.buffer, picks.offset, staging, std.mem.sliceAsBytes(ids), timeout));
    const stats = groupStats(ids);
    const picks_h = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(ids));
    const weights_h = try readback(a, &storage, weights.buffer, weights.offset, r * top * 2);
    const acts_h = try readback(a, &storage, acts.buffer, acts.offset, r * top * intermediate * 2);
    const down_h = try readback(a, &storage, down.buffer, down.offset, r * top * hidden * 2);
    const y_h = try readback(a, &storage, y.buffer, y.offset, r * hidden * 2);
    const shared_h = try readback(a, &storage, shared.buffer, shared.offset, r * hidden * 2);

    const name = std.mem.sliceTo(&dev.properties.deviceName, 0);
    std.debug.print(
        "probe device={s} rows={d} dist={s} iters={d} ms_per_iter={d:.3} groups={d} multi={d} picks={d}\n",
        .{ name, rows, @tagName(dist), iters, ms / @as(f64, @floatFromInt(iters)), stats.groups, stats.multi, r * top },
    );
    std.debug.print(
        "hashes picks={x} weights={x} acts={x} down={x} y={x} shared={x}\n",
        .{ picks_h, weights_h, acts_h, down_h, y_h, shared_h },
    );
    return 0;
}
