//! A DFlash2 drafter bound to a Qwen4 target at startup, on the host: its config, its tensors and the borrowed rows.
const std = @import("std");
const st = @import("core").safetensors;
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const dcfg = @import("qwen27_dflash").config;
const dw = @import("qwen27_dflash").weights;
const ck = @import("qwen27_dflash").checkpoint;

const weights = @import("weights.zig");

/// The target tensors the drafter borrows instead of shipping its own, by the checkpoint's namespace; tied: one.
pub fn borrowedNames(ns: weights.Namespace, tied: bool, buf: []u8) ![2][]const u8 {
    const embed = try std.fmt.bufPrint(buf, "{s}embed_tokens", .{ns.prefix()});
    return .{ embed, if (tied) embed else if (ns == .mlx) "language_model.lm_head" else "lm_head" };
}

pub const Bound = struct {
    config: dcfg.Config,
    file: st.File,
    graph: dw.Graph,
    pub fn deinit(b: *Bound, io: std.Io) void {
        b.graph.deinit();
        b.file.close(io);
        b.* = undefined;
    }
};

/// A target tensor as stored: dense float, or MLX affine with its scales and biases; FP8 and NVFP4 are refused by name.
pub fn borrowed(r: *Reader, c: *const cfg.Config, base: []const u8, p: *cfg.Problem) !ck.Linear {
    const recipe = try c.quant.of(base, p);
    var name: [96]u8 = undefined;
    const weight_name = try std.fmt.bufPrint(&name, "{s}.weight", .{base});
    if (!r.header.contains(weight_name)) return p.reject(base);
    const weight = r.get(weight_name) catch return p.reject(base);
    const linear: ck.Linear = switch (recipe.format) {
        .bf16 => .{ .dense = weight },
        .mlx4, .mlx8 => .{ .quantized = .{
            .weight = weight,
            .scales = r.get(try std.fmt.bufPrint(&name, "{s}.scales", .{base})) catch return p.reject(base),
            .biases = r.get(try std.fmt.bufPrint(&name, "{s}.biases", .{base})) catch return p.reject(base),
            .format = .{ .bits = if (recipe.format == .mlx4) 4 else 8, .group_size = recipe.group },
        } },
        .fp8, .nvfp4 => return p.reject(try std.fmt.bufPrint(&name, "DFlash2 borrows {s} only as bf16 or MLX affine", .{base})),
    };
    switch (linear) {
        .dense => |t| if (!ck.floating(t.dtype) or t.rank != 2 or t.shape[0] != c.vocab or t.shape[1] != c.hidden) return p.reject(base),
        .quantized => |q| _ = ck.validate(q.weight, q.scales, q.biases, q.format, c.vocab, c.hidden) catch return p.reject(base),
    }
    return linear;
}

/// The target's shape a drafter binds to.
pub const Target = struct { layers: usize, hidden: usize, vocab: usize };

/// The drafter at `dir` against target `c` and its borrowed embedding: each failure is refused by what caused it.
pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: Target, embed: ck.Linear, p: *cfg.Problem) !Bound {
    return openWeights(a, io, dir, try readConfig(a, io, dir, c, false, p), embed, p);
}

fn readConfig(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: Target, priced: bool, p: *cfg.Problem) !dcfg.Config {
    var why: [192]u8 = undefined;
    const config_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(config_path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, config_path, a, .limited(1 << 20)) catch return p.reject("DFlash2 config.json");
    defer a.free(text);
    const dc = dcfg.parseQwen4(a, text, .{
        .layers = std.math.cast(u32, c.layers) orelse return p.reject("DFlash2 target layers"),
        .required_block = if (priced) 8 else null,
    }) catch |e| {
        if (e == error.DraftBlockMismatch) return p.reject("TF_QWEN4_DFLASH_PRICES_MS requires DFlash2 block 8");
        return p.reject(try std.fmt.bufPrint(&why, "DFlash2 config.json ({s})", .{@errorName(e)}));
    };
    dc.bind(c.hidden, c.vocab, c.layers) catch |e|
        return p.reject(try std.fmt.bufPrint(&why, "DFlash2 config.json against the target ({s})", .{@errorName(e)}));
    return dc;
}

fn openWeights(a: std.mem.Allocator, io: std.Io, dir: []const u8, dc: dcfg.Config, embed: ck.Linear, p: *cfg.Problem) !Bound {
    var why: [192]u8 = undefined;
    const weights_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
    defer a.free(weights_path);
    var file = st.File.open(a, io, weights_path) catch return p.reject("DFlash2 model.safetensors");
    errdefer file.close(io);
    const expected = try dw.names(a, dc);
    defer dw.freeNames(a, expected);
    for (expected) |n| if (!file.names.contains(n)) return p.reject(try std.fmt.bufPrint(&why, "DFlash2 {s} (missing)", .{n}));
    for (file.names.keys()) |n| {
        for (expected) |e| {
            if (std.mem.eql(u8, e, n)) break;
        } else return p.reject(try std.fmt.bufPrint(&why, "DFlash2 {s} (not in the DFlash2 schema)", .{n}));
    }
    var reads: Reads = .{ .file = &file };
    const graph = dw.load(a, .{ .source = .{ .ptr = &reads, .getFn = Reads.get }, .names = file.names.keys() }, dc, embed) catch |e|
        return p.reject(try std.fmt.bufPrint(&why, "DFlash2 {s} ({s})", .{ reads.last(), @errorName(e) }));
    return .{ .config = dc, .file = file, .graph = graph };
}

/// The drafter's tensors, keeping a copy of the last name asked for so a refusal names it.
const Reads = struct {
    file: *st.File,
    name: [128]u8 = undefined,
    len: usize = 0,
    fn get(ptr: *anyopaque, name: []const u8) anyerror!ck.Tensor {
        const self: *Reads = @ptrCast(@alignCast(ptr));
        self.len = @min(name.len, self.name.len);
        @memcpy(self.name[0..self.len], name[0..self.len]);
        return self.file.get(name) orelse error.MissingTensor;
    }
    fn last(self: *const Reads) []const u8 {
        return if (self.len == 0) "model.safetensors" else self.name[0..self.len];
    }
};

pub const Options = struct { runs: bool, priced: bool = false };

/// --drafter at startup, before any device allocation: bound on the host; refused by name where its forward is not.
pub fn startup(a: std.mem.Allocator, io: std.Io, target: []const u8, dir: []const u8, c: *const cfg.Config, shared: weights.SharedExpert, options: Options, p: *cfg.Problem) !Bound {
    const shape: Target = .{ .layers = c.layers, .hidden = c.hidden, .vocab = c.vocab };
    // Check an explicit price table against the drafter before mapping either checkpoint.
    const dc = if (options.priced) try readConfig(a, io, dir, shape, true, p) else null;
    var r = try Reader.openLayout(a, io, target, c, shared, p);
    defer r.close();
    var buf: [64]u8 = undefined;
    const names = try borrowedNames(r.namespace, c.tie_embeddings, &buf);
    const embed = try borrowed(&r, c, names[0], p);
    _ = try borrowed(&r, c, names[1], p);
    var b = if (dc) |config|
        try openWeights(a, io, dir, config, embed, p)
    else
        try open(a, io, dir, shape, embed, p);
    if (!options.runs) {
        b.deinit(io);
        return p.reject("Qwen4: --drafter binds this DFlash2 checkpoint, but its forward is not on Qwen4's Metal devices yet");
    }
    b.graph.embed = .{ .dense = dw.absent }; // the ops embed and head through the engine: no row of the closed reader
    return b;
}
