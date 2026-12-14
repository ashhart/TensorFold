//! Capture the final BF16 vocabulary row on fixed ExLlamaV3 token histories using the serving CUDA engine.
const std = @import("std");
const C = @import("cuda");
const F = @import("qwen4").family;
const G = F.cuda_gpu.Gpu(C);
const E = F.engine.Engine(G);
const Loader = @import("qwen4_tests.zig").Loader;
const check = @import("check.zig");
const NoDraw = struct {
    pub fn encode(_: @This(), _: *G, _: E.Tensor, _: []const E.Segment) !void {}
};
const Case = struct { prompt_ids: []u32, generated: []u32 };
fn append(e: *E, slot: *E.Slot, ids: []const u32, problem: *F.Problem) !void {
    try e.forward(&.{.{ .state = &slot.state, .tokens = ids }}, NoDraw{}, problem);
    try e.keep(slot, ids.len);
}
pub fn run(gpu: check.Gpu, model: []const u8, evidence: []const u8) !void {
    if (!C.kernels.available) return error.BuiltWithoutKernels;
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var stream = try C.Stream.init(gpu.d, true);
    defer stream.deinit();
    var storage: G.Storage = .{ .driver = gpu.d, .context = gpu.ctx, .stream = stream };
    var p: F.Problem = .{};
    const e = try E.open(gpu.gpa, gpu.io, model, &storage, .{ .capacity = 1048576, .window = 16, .streams = 1, .budget = (try gpu.ctx.memInfo()).free }, &p, Loader{});
    defer e.close() catch {};
    var dir = try std.Io.Dir.cwd().openDir(gpu.io, evidence, .{});
    defer dir.close(gpu.io);
    inline for (.{ "arithmetic", "geography", "retrieval", "code" }) |name| {
        const data = try dir.readFileAlloc(gpu.io, name ++ ".json", a, .limited(1 << 20));
        const parsed = try std.json.parseFromSlice(Case, a, data, .{ .ignore_unknown_fields = true });
        const case = parsed.value;
        if (case.prompt_ids.len == 0 or case.generated.len == 0) return error.EmptyHistory;
        const slot = try e.lease();
        var at: usize = 0;
        while (at < case.prompt_ids.len) {
            const end = @min(at + 16, case.prompt_ids.len);
            try append(e, slot, case.prompt_ids[at..end], &p);
            at = end;
        }
        const rows = try a.alloc(u16, case.generated.len * e.c.vocab);
        for (case.generated, 0..) |_, i| {
            if (i != 0) try append(e, slot, case.generated[i - 1 ..][0..1], &p);
            try storage.drain();
            try slot.last.download(0, std.mem.sliceAsBytes(rows[i * e.c.vocab ..][0..e.c.vocab]));
        }
        try e.release(slot);
        try dir.writeFile(gpu.io, .{ .sub_path = name ++ ".bf16", .data = std.mem.sliceAsBytes(rows) });
        std.debug.print("{s} {d} positions x {d} logits\n", .{ name, case.generated.len, e.c.vocab });
    }
}
