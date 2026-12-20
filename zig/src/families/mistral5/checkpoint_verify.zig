//! Standalone CLI verifier for Mistral 5 Flash/Nano checkpoints (params.json + index + tekken.json).
const std = @import("std");
const config = @import("config.zig");
const weights = @import("weights.zig");
const tekken = @import("tekken");

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();
    const dir = args.next() orelse return error.MissingDir;
    const prompt = args.next() orelse "How many primes are there below 100?";

    var cfg = try config.Config.load(io, a, dir);
    defer cfg.deinit(a);
    std.debug.print("params.json OK: dim={d} fused_layers={d} (gdp={d} sparse_mqa={d} moe={d} dense={d}) vocab={d}\n", .{
        cfg.dim,
        cfg.layers.len,
        cfg.countKind(.gdp),
        cfg.countKind(.sparse_mqa),
        cfg.countKind(.moe),
        cfg.countKind(.dense_ffn),
        cfg.vocab_size,
    });

    var idx = try weights.Index.load(io, a, dir);
    defer idx.deinit();
    try idx.validate(&cfg);
    std.debug.print("index.json OK: {d} tensors validated (format={s}, mtp={}, vision={})\n", .{
        idx.weight_map.count(),
        @tagName(idx.detectExpertFormat(&cfg)),
        idx.hasMtpWeights(),
        idx.hasVisionWeights(),
    });

    var tk = try tekken.Tekken.load(io, a, dir);
    defer tk.deinit();
    const ids = try tk.encode(prompt, true);
    defer a.free(ids);
    const roundtrip = try tk.decode(ids, false);
    defer a.free(roundtrip);
    std.debug.print("tekken.json OK: vocab={d} specials={d} prompt_ids={any} roundtrip={s}\n", .{
        tk.tokens.items.len,
        tk.specials.items.len,
        ids,
        roundtrip,
    });
}
