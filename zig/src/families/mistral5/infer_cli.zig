//! Standalone Mistral 5 CUDA inference & parity CLI for GB10 (sm_121).
const std = @import("std");
const engine_mod = @import("cuda_engine.zig");
const tekken = @import("tekken");

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();
    const model_dir = args.next() orelse return error.MissingModelDir;
    const cubin_path = args.next() orelse "/opt/tensorfold-dev/mistral5_ops.cubin";
    const max_new: usize = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else 16;

    var tk = try tekken.Tekken.load(io, a, model_dir);
    defer tk.deinit();

    const t0 = std.Io.Clock.awake.now(io);
    var eng = try engine_mod.Engine.load(io, a, model_dir, cubin_path, 4096);
    defer eng.deinit();
    const t_load = std.Io.Clock.awake.now(io);
    const load_s = @as(f64, @floatFromInt(t_load.nanoseconds - t0.nanoseconds)) / 1e9;
    std.debug.print("Model loaded in {d:.2}s\n", .{load_s});

    const prompts = [_][]const u8{
        "The capital of France is",
        "def fib(n):\n    if n <= 1:\n        return n\n    return",
        "1, 2, 3, 5, 8, 13, 21,",
    };

    for (prompts) |prompt| {
        try eng.resetState();
        const raw_ids = try tk.encode(prompt, false);
        defer a.free(raw_ids);

        // Prepend BOS (1) just like vLLM add_special_tokens=True
        var in_ids = try a.alloc(u32, raw_ids.len + 1);
        defer a.free(in_ids);
        in_ids[0] = 1;
        @memcpy(in_ids[1..], raw_ids);

        // Prefill prompt token-by-token
        var pos: u32 = 0;
        var next_tok: u32 = 0;
        for (in_ids, 0..) |tid, i| {
            const is_last = (i + 1 == in_ids.len);
            next_tok = try eng.forwardToken(tid, pos, is_last);
            pos += 1;
        }

        // Greedy decode max_new tokens and measure decode tok/s
        var gen = try a.alloc(u32, max_new);
        defer a.free(gen);
        const td0 = std.Io.Clock.awake.now(io);
        for (0..max_new) |step| {
            gen[step] = next_tok;
            if (step + 1 < max_new) {
                next_tok = try eng.forwardToken(next_tok, pos, true);
                pos += 1;
            }
        }
        const td1 = std.Io.Clock.awake.now(io);
        const dec_s = @as(f64, @floatFromInt(td1.nanoseconds - td0.nanoseconds)) / 1e9;
        const tok_s = if (max_new > 1) @as(f64, @floatFromInt(max_new - 1)) / dec_s else 0.0;

        const out_text = try tk.decode(gen, true);
        defer a.free(out_text);
        std.debug.print("PROMPT: {s}\n  OUT ({d:.2} tok/s): {s}\n  IDS: {any}\n", .{ prompt, tok_s, out_text, gen });
    }
}
