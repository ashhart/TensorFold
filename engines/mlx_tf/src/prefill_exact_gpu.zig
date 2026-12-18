//! Compare optional prefill paths with the unchanged default using one resident model on a Metal device.
const std = @import("std");
const model = @import("model.zig");
const Model = model.Model;
const Mode = struct { nosplit: bool = false, moe: bool = false };
const Result = struct { hash: [32]u8, prefill_ms: f64, total_ms: f64 };

fn run(m: *Model, prompt: []const u32, mode: Mode) !Result {
    Model.use_nosplit = mode.nosplit;
    Model.use_batched_moe = mode.moe;
    m.reset();
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    const start = model.nowMs();
    var tok = try m.prefill(prompt, 128);
    const prefill_ms = model.nowMs() - start;
    hash.update(std.mem.asBytes(&tok));
    hash.update(m.logits_buf.ptr[0 .. m.c.vocab_size * 2]);
    for (0..17) |_| {
        tok = try m.stepWithLogits(tok);
        hash.update(std.mem.asBytes(&tok));
        hash.update(m.logits_buf.ptr[0 .. m.c.vocab_size * 2]);
    }
    if (m.pos != prompt.len + 17) return error.WrongCachedPositions;
    return .{ .hash = hash.finalResult(), .prefill_ms = prefill_ms, .total_ms = model.nowMs() - start };
}

pub export fn prefillExactCompile(m: *Model, prompt: [*]const u32, rows: usize, out: *[32]u8) callconv(.c) u8 {
    const result = run(m, prompt[0..rows], .{ .nosplit = true, .moe = true }) catch return 1;
    out.* = result.hash;
    return 0;
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 2) return error.ExpectedModelDirectory;
    var ctx = try model.mtl.Context.init(1024);
    defer ctx.deinit();
    Model.use_nosplit = true;
    Model.use_batched_moe = true;
    defer {
        Model.use_nosplit = false;
        Model.use_batched_moe = false;
    }
    var m = try Model.init(a, &ctx, args[1], .{ .max_rows = 128, .max_context = 512 });
    defer m.deinit();
    if (m.p.qk_64_nosplit == null) return error.MissingNaxPrefillPipeline;
    const moe = m.c.arch == .nemotron_h or m.c.moe_style == .swiglu_softmax;
    if (moe and m.p.moe_expert_qk64_batched == null) return error.MissingMoePrefillPipeline;
    if (m.c.moe_style == .swiglu_softmax and m.p.moe_swiglu_qk64_batched == null) return error.MissingSwigluPrefillPipeline;
    var prompt: [257]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x5172);
    for (&prompt) |*tok| tok.* = rng.random().uintLessThan(u32, @intCast(m.c.vocab_size));
    for ([_]usize{ 4, 17, 48, 63, 64, 65, 127, 128, 257 }) |rows| {
        const baseline = try run(&m, prompt[0..rows], .{});
        std.debug.print("BASE rows={d} hash={s} prefill_ms={d:.3} total_ms={d:.3}\n", .{ rows, std.fmt.bytesToHex(baseline.hash, .lower), baseline.prefill_ms, baseline.total_ms });
        for ([_]Mode{ .{ .nosplit = true }, .{ .moe = true }, .{ .nosplit = true, .moe = true } }) |mode| {
            if (mode.moe and !moe) continue;
            const got = try run(&m, prompt[0..rows], mode);
            if (!std.mem.eql(u8, &baseline.hash, &got.hash)) return error.PrefillNotBitExact;
            std.debug.print("PASS rows={d} nosplit={} moe={} hash={s} prefill_ms={d:.3} total_ms={d:.3}\n", .{ rows, mode.nosplit, mode.moe, std.fmt.bytesToHex(got.hash, .lower), got.prefill_ms, got.total_ms });
        }
    }
}
