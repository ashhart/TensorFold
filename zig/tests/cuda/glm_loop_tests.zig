//! GLM-5.4's layer runs on a small random checkpoint against the transformers model's hidden rows.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const glm = @import("glm_cuda");
const check = @import("check.zig");
const Gpu = check.Gpu;

const tail = 8; // the reference keeps each pass's last rows
const Prompt = struct { name: []const u8, len: usize };
const prompts = [_]Prompt{ .{ .name = "short", .len = 100 }, .{ .name = "window", .len = 128 }, .{ .name = "long", .len = 2300 } };

/// Root mean square distance of `x` from `want`, over `want`'s own.
fn distance(x: []const f32, want: []const f32) f64 {
    var d: f64 = 0;
    var n: f64 = 0;
    for (x, want) |a, b| {
        d += (@as(f64, a) - b) * (@as(f64, a) - b);
        n += @as(f64, b) * b;
    }
    return @sqrt(d / n);
}

fn floats(a: std.mem.Allocator, ck: *core.Checkpoint, name: []const u8) ![]f32 {
    const x = try ck.get(name);
    const out = try a.alloc(f32, x.bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), x.bytes);
    return out;
}

/// The last row's picked tokens, as the last layer attended them, against the fp32 reference's.
fn picks(gpu: Gpu, a: std.mem.Allocator, e: *glm.engine.Engine, fp32: *core.Checkpoint, name: []const u8, layer: u32, rows: usize) !void {
    const w = e.c.i_topk;
    var count: i32 = 0;
    try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(&count, e.bp.dsa.counts + (rows - 1) * 4, 4), "cuMemcpyDtoH");
    const got = try a.alloc(i32, w);
    try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(got.ptr, e.bp.dsa.tokens + (rows - 1) * w * 4, w * 4), "cuMemcpyDtoH");
    const x = try fp32.get(try std.fmt.allocPrint(a, "{s}.step0.picks{d}", .{ name, layer }));
    const want = try a.alloc(i32, x.bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(want), x.bytes);
    var seen: std.AutoHashMapUnmanaged(i32, void) = .empty;
    for (want) |t| try seen.put(a, t, {});
    var other: usize = 0;
    for (got[0..@intCast(count)]) |t| other += @intFromBool(!seen.contains(t));
    std.debug.print("{s} after run {d}: {d} picks, {d} of them not the reference's\n", .{ name, layer, count, other });
}

/// `glm-loop-check <ckpt> <refs> <layers>`: prompt rows after the first `layers` runs; refs holds fp32/ and bf16/.
pub fn run(gpu: Gpu, checkpoint: []const u8, refs: []const u8, layers_text: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const layers = try std.fmt.parseInt(u32, layers_text, 10);
    var lib = try cuda.nccl.Library.open();
    defer lib.close();
    const comm = try @import("glm_lanes_tests.zig").openComm(gpu, &lib, 0, 1, "");
    defer _ = lib.api.ncclCommDestroy(comm);
    var problem: []const u8 = "";
    var set = glm.ranks.Settings.read(&glm.ranks.environment, &problem) catch |err| {
        std.debug.print("REFUSE {s}\n", .{problem});
        return err;
    };
    set.pair = false;
    set.layers = layers;
    const e = try glm.engine.Engine.init(gpu.gpa, gpu.io, gpu.d, gpu.ctx, checkpoint, &lib, comm, 0, 1, .{ .capacity = 4096, .mtp = false, .settings = set });
    defer e.deinit();
    const loop = e.c.loop;
    try check.expect(loop.body > 0, "glm-loop-check takes a glm_loop checkpoint", .{});
    try check.expect(layers <= loop.prelude + loop.body, "{d} layers go past the loop's first cycle", .{layers});
    var fp32 = try core.Checkpoint.openModelPrefix(gpu.gpa, gpu.io, try std.fs.path.join(a, &.{ refs, "fp32" }), "");
    defer core.checkpoint.cache.close(&fp32);
    var bf16 = try core.Checkpoint.openModelPrefix(gpu.gpa, gpu.io, try std.fs.path.join(a, &.{ refs, "bf16" }), "");
    defer core.checkpoint.cache.close(&bf16);
    const ids_t = try fp32.get("ids");
    const ids = try a.alloc(u32, ids_t.bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(ids), ids_t.bytes);
    const D = e.c.hidden;
    const half = try a.alloc(u16, tail * D);
    const got = try a.alloc(f32, tail * D);
    for (prompts) |p| {
        try e.begin(null);
        _ = try e.prefill(ids[0..p.len], null, null, null);
        const rows = if (p.len % glm.engine.prompt_rows == 0) glm.engine.prompt_rows else p.len % glm.engine.prompt_rows;
        try e.stream.synchronize();
        try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(half.ptr, e.bp.hidden + (rows - tail) * D * 2, half.len * 2), "cuMemcpyDtoH");
        for (got, half) |*f, h| f.* = @bitCast(@as(u32, h) << 16);
        if (p.len > e.c.i_topk) try picks(gpu, a, e, &fp32, p.name, layers - 1, rows);
        const name = try std.fmt.allocPrint(a, "{s}.step0.run{d}", .{ p.name, layers - 1 });
        const want = try floats(a, &fp32, name);
        const ours = distance(got, want);
        const theirs = distance(try floats(a, &bf16, name), want);
        // twice the bf16 reference's own distance from fp32: the same arithmetic in another order, not another function
        try check.expect(ours <= 2 * theirs, "{s} after run {d}: {e:.3} from fp32, the bf16 reference {e:.3}", .{ p.name, layers - 1, ours, theirs });
        check.pass("{s} after run {d}: {e:.3} from fp32, the bf16 reference {e:.3}", .{ p.name, layers - 1, ours, theirs });
    }
}
