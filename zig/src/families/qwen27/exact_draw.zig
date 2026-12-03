//! Qwen's BF16 exact top-k candidates (core/exact_topk.metal's tf_exact_topk_bf16), for the host keyed draw to finish.
const std = @import("std");
const mtl = @import("metal");
const source = @import("kernel_sources").core_exact_topk;

/// lanes.exact_topk's row: [count, flags, ids...]; a nonzero flag leaves the row to the host draw.
pub const max_k = 128;
pub const row_words = 2 + max_k;
pub const threads = 1024;

comptime { // the kernel's own constants, or the source does not compile in
    for (.{ .{ "threads", threads }, .{ "max_k", max_k }, .{ "row_words", row_words } }) |c| {
        var upper: [c[0].len]u8 = undefined;
        _ = std.ascii.upperString(&upper, c[0]);
        if (std.mem.indexOf(u8, source, std.fmt.comptimePrint("#define TF_EXACT_{s} {d}\n", .{ upper, c[1] })) == null)
            @compileError("core/exact_topk.metal's constants differ from qwen27 exact_draw");
    }
}

pub const Exact = struct {
    pipe: mtl.Pipeline,
    out: mtl.Buffer,
    capacity: usize,

    pub fn init(device: mtl.Device, capacity: usize, options: anytype) !Exact {
        const lib = try mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, "tf_exact_topk_bf16", false);
        errdefer pipe.deinit();
        if (pipe.maxThreads() < threads or pipe.simdWidth() != 32) return error.ExactTopkThreads;
        const out = try device.buffer(capacity * row_words * 4, options);
        return .{ .pipe = pipe, .out = out, .capacity = capacity };
    }

    pub fn deinit(x: *Exact) void {
        x.out.deinit();
        x.pipe.deinit();
    }

    /// Rows [0, ks.len) of the bf16 `logits` at `offset`, each its own k, into this buffer's rows: one group a row.
    pub fn encode(x: *const Exact, e: mtl.ComputeEncoder, logits: mtl.Buffer, offset: usize, ks: []const u32, vocab: u32) void {
        std.debug.assert(ks.len <= x.capacity and ks.len <= 64);
        var rules: [64][2]u32 = undefined;
        for (ks, rules[0..ks.len]) |k, *r| r.* = .{ k, 0 };
        e.setPipeline(x.pipe);
        e.setBuffer(logits, offset, 0);
        e.setBytes(std.mem.sliceAsBytes(rules[0..ks.len]), 1);
        e.setBuffer(x.out, 0, 2);
        e.setValue(vocab, 3);
        e.dispatchGroups(mtl.Size.of(ks.len, 1, 1), mtl.Size.of(threads, 1, 1));
    }

    /// Row `i` as the kernel wrote it.
    pub fn row(x: *const Exact, i: usize) []const u32 {
        const words: [*]const u32 = @ptrCast(@alignCast(x.out.contents()));
        return words[i * row_words ..][0..row_words];
    }
};
