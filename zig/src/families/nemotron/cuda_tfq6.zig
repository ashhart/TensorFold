//! Mamba and attention matrices from TFQ v6 shards (*.tffp6, 6 bits under A8) beside a ModelOpt checkpoint's own.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const modelopt = @import("cuda_modelopt.zig");
const weights = @import("cuda_weights.zig");
const Config = @import("config.zig").Config;
const Precision = @import("config.zig").Precision;
const Loader = weights.Loader;
const DenseWeight = cuda.tfq6.DenseWeight;
const Store = cuda.tfq6.Tfp6Store;

/// Whether `dir` holds dense shards. Experts' ones are refused: this family runs experts in the checkpoint's format.
pub fn beside(io: std.Io, dir: []const u8) !bool {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    var any = false;
    while (try it.next(io)) |e| if (std.mem.endsWith(u8, e.name, ".tffp6")) {
        if (std.mem.startsWith(u8, e.name, "moe_L")) return error.Tfq6ExpertsNotBuilt;
        any = true;
    };
    return any;
}

/// Refuses an asked --precision beside shards; `ck`: this GPU runs the checkpoint's own math by default, so none helps.
pub fn admits(io: std.Io, dir: []const u8, asked: ?Precision, ck: bool) !void {
    if (asked == null or !try beside(io, dir)) return;
    return if (ck) error.Tfq6BesideCheckpointMath else error.Tfq6TakesNoPrecision;
}

/// What a load with shards cannot be combined with; null: nothing.
pub fn refusal(c: *const Config, segments: usize) ?anyerror {
    if (c.format != .modelopt or c.salm) return error.Tfq6NeedsModelopt; // salm: Transcribe's release, BF16 throughout
    if (c.ck) return error.Tfq6BesideCheckpointMath; // its rows are e4m3, the shards' int8
    if (segments > 1) return error.Tfq6NeedsOneSegment; // the streams of a staggered prompt would share one scratch
    if (c.world > 1) return error.Tfq6NeedsOneRank; // the ranks compare digests of the safetensors alone
    return null;
}

/// A tensor a mixer's shard replaces: a body layer's own, its block scales too; an MTP head's stay the checkpoint's.
fn replaced(name: []const u8) bool {
    const own = std.mem.cutPrefix(u8, name, "language_model.") orelse name;
    const mixer = ".mixer.";
    const at = std.mem.indexOf(u8, own, mixer) orelse return false;
    if (!std.mem.startsWith(u8, own, "backbone.layers.")) return false;
    for ([_][]const u8{ "in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj" }) |leaf| {
        const rest = std.mem.cutPrefix(u8, own[at + mixer.len ..], leaf) orelse continue;
        if (std.mem.eql(u8, rest, ".weight") or std.mem.eql(u8, rest, ".weight_scale")) return true;
    }
    return false;
}

/// `total` bytes of the folder's tensors, with the shards' in place of those they replace; `total` without shards.
pub fn weightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, total: u64) !u64 {
    if (!(beside(io, dir) catch false)) return total; // what is refused here the load refuses in words
    var bytes = total;
    const paths = try core.checkpoint.shardFiles(a, io, dir);
    defer core.checkpoint.freeShardFiles(a, paths);
    for (paths) |path| {
        var header = try core.safetensors.Metadata.read(a, io, path);
        defer header.deinit();
        for (header.names.keys(), header.names.values()) |name, entry| if (replaced(name)) {
            bytes -= entry.end - entry.begin;
        };
    }
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |e| if (std.mem.endsWith(u8, e.name, ".tffp6")) {
        bytes = try std.math.add(u64, bytes, (try d.statFile(io, e.name, .{})).size);
    };
    return bytes;
}

/// The launches a load with shards needs, resolved before it; nothing where `dir` holds none.
pub fn prepare(k: *@import("cuda_kernels.zig").Kernels, io: std.Io, dir: []const u8, c: *const Config, segments: usize) !void {
    if (!try beside(io, dir)) return;
    if (refusal(c, segments)) |err| return err;
    k.tfq6 = try cuda.tfq6.Kernels.load(k.d);
}

/// The shards on the device, before the layers that take them.
pub fn open(L: *Loader, io: std.Io, dir: []const u8) !void {
    if (L.ops.k.tfq6 != null) L.w.tfq6 = try Store.loadDir(L.gpa, io, L.ops.k.d, dir);
}

/// The shards' matrix for the mixer projection `prefixes` names, the checkpoint's own left unread; null without shards.
pub fn take(L: *Loader, ck: *core.Checkpoint, prefixes: []const []const u8) !?weights.QLinear {
    const store = if (L.w.tfq6) |*s| s else return null;
    var buf: [128]u8 = undefined;
    const key = try keyOf(&buf, prefixes) orelse return null;
    const w = try pick(store, key);
    const want = size(&L.w.config, key);
    for (prefixes, 0..) |pre, i| {
        const p = try modelopt.part(ck, pre);
        if (p.n != outputs(&L.w.config, key, i) or p.k != want[1]) return error.UnexpectedTensor;
    }
    try fits(w, want[0], want[1]);
    L.tfq6_taken += 1;
    return .{ .tfq6 = w };
}

/// The shards' `key`: they hold every mixer's matrices or are refused, with the missing one's name.
fn pick(store: *const Store, key: []const u8) !DenseWeight {
    return store.get(key) orelse {
        if (!@import("builtin").is_test) std.log.err("the TFQ v6 shards beside the checkpoint hold no {s}", .{key});
        return error.MissingTfq6Tensor;
    };
}

/// Every matrix of the shards was some layer's.
pub fn finish(L: *const Loader) !void {
    const store = if (L.w.tfq6) |*s| s else return;
    try allTaken(store, L.tfq6_taken);
    std.log.info("[tensorfold] nemotron: {d} Mamba and attention matrices from TFQ v6 shards, {d:.2} GiB", .{ L.tfq6_taken, @as(f64, @floatFromInt(store.bytes)) / (1 << 30) });
}

fn allTaken(store: *const Store, taken: usize) !void {
    if (taken == 0 or taken != store.tensors.count()) return error.UnusedTfq6Tensors;
}

/// Room for the largest of them, before any graph captures the launches.
pub fn reserve(k: *cuda.tfq6.Kernels, w: *const weights.Weights) !void {
    const store = if (w.tfq6) |*s| s else return;
    var inputs: usize = 0;
    var rows: usize = 0;
    var it = store.tensors.valueIterator();
    while (it.next()) |m| {
        inputs = @max(inputs, m.k);
        rows = @max(rows, m.n);
    }
    try cuda.qlinear.tfq6_project.reserve(k, inputs, rows);
}

/// A mixer projection's name in the shards: its own, or `qkv_proj` for q, k and v, stacked here. Null: not a mixer's.
fn keyOf(buf: []u8, prefixes: []const []const u8) !?[]const u8 {
    if (prefixes.len == 1) {
        for ([_][]const u8{ ".mixer.in_proj", ".mixer.out_proj", ".mixer.o_proj" }) |leaf| if (std.mem.endsWith(u8, prefixes[0], leaf)) return prefixes[0];
        return null;
    }
    const last = "q_proj";
    if (prefixes.len != 3 or !std.mem.endsWith(u8, prefixes[0], last)) return error.UnexpectedTensor;
    return try std.fmt.bufPrint(buf, "{s}qkv_proj", .{prefixes[0][0 .. prefixes[0].len - last.len]});
}

/// Outputs and inputs of the projection `key` names, by the config the engine's buffers follow.
fn size(c: *const Config, key: []const u8) [2]usize {
    if (std.mem.endsWith(u8, key, ".in_proj")) return .{ c.projDim(), c.hidden };
    if (std.mem.endsWith(u8, key, ".out_proj")) return .{ c.hidden, c.inner() };
    if (std.mem.endsWith(u8, key, ".qkv_proj")) return .{ c.qkvDim(), c.hidden };
    return .{ c.hidden, c.heads * c.head_dim };
}

/// Outputs of the checkpoint's own part `i` of it: q, k and v of `qkv_proj`, or the whole.
fn outputs(c: *const Config, key: []const u8, i: usize) usize {
    if (!std.mem.endsWith(u8, key, ".qkv_proj")) return size(c, key)[0];
    return (if (i == 0) c.heads else c.kv_heads) * c.head_dim;
}

/// 6 bits under A8, both rotations, the config's size, and inputs in whole blocks.
fn fits(w: DenseWeight, n: usize, k: usize) !void {
    if (w.rate_x2 != 12 or !w.prefersA8() or w.su == 0 or w.sv == 0) return error.Tfq6NeedsSixBitsA8;
    if (w.effN() != n or w.effK() != k or w.k != k) return error.InvalidTfq6Geometry;
}

/// The refusals above in words; null: not one of these.
pub fn words(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.Tfq6ExpertsNotBuilt => "the checkpoint's folder holds moe_L*.tffp6: Nemotron on CUDA reads TFQ v6 shards for its Mamba and attention matrices only",
        error.Tfq6NeedsModelopt => "the checkpoint's folder holds *.tffp6, which Nemotron on CUDA reads beside a ModelOpt checkpoint only",
        error.Tfq6TakesNoPrecision => "the checkpoint's folder holds *.tffp6, whose matrices read 8-bit rows of their own, neither --precision full's nor checkpoint's: serve it without --precision",
        error.Tfq6BesideCheckpointMath => "the checkpoint's folder holds *.tffp6, which this checkpoint does not take on this GPU: its default here is NVIDIA's own FP4 and FP8 math, and no --precision lets the shards in. Serve it from a folder without *.tffp6",
        error.Tfq6NeedsOneSegment => "TFQ v6 shards need whole prompt chunks: serve this checkpoint without --segments or TF_CUDA_SEGMENTS",
        error.Tfq6NeedsOneRank => "TFQ v6 shards run on one GPU: serve this checkpoint without --tp",
        error.Tfq6NeedsSixBitsA8 => "a TFQ v6 shard's matrix is not at 6 bits with 8-bit rows (--bits 6.0 --a8), the one form this family runs",
        error.InvalidTfq6Geometry => "a TFQ v6 shard's matrix has another size than config.json gives it",
        error.InvalidTfq6Shard, error.Tfq6ChecksumMismatch => "a *.tffp6 beside the checkpoint is empty, cut short or damaged, or no plain file: fetch or convert it again",
        error.DuplicateTfq6Tensor => "two *.tffp6 files beside the checkpoint hold the same matrix",
        error.MissingTfq6Tensor => "the TFQ v6 shards lack a Mamba or attention matrix: they hold in_proj and out_proj, or qkv_proj and o_proj, of every such layer",
        error.UnusedTfq6Tensors => "the TFQ v6 shards hold no matrix, or one that no Mamba or attention layer of this checkpoint takes",
        else => null,
    };
}

test "Nemotron TFQ v6: a projection's name in the shards, and the forms that are refused" {
    const t = std.testing;
    var buf: [64]u8 = undefined;
    const pre = "backbone.layers.5.mixer.";
    for ([_][]const u8{ pre ++ "in_proj", pre ++ "out_proj", pre ++ "o_proj" }) |name| try t.expectEqualStrings(name, (try keyOf(&buf, &.{name})).?);
    try t.expectEqualStrings(pre ++ "qkv_proj", (try keyOf(&buf, &.{ pre ++ "q_proj", pre ++ "k_proj", pre ++ "v_proj" })).?);
    for ([_][]const u8{ "lm_head", pre ++ "shared_experts.up_proj" }) |name| try t.expectEqual(null, try keyOf(&buf, &.{name}));
    try t.expectError(error.UnexpectedTensor, keyOf(&buf, &.{ pre ++ "k_proj", pre ++ "v_proj" }));
    const good: DenseWeight = .{ .words = 1, .scales = 1, .su = 1, .sv = 1, .n = 10368, .k = 2688, .orig_n = 10304, .orig_k = 2688, .rate_x2 = 12, .flags = cuda.tfq3_format.tfq6.flag_a8_hadamard };
    try fits(good, 10304, 2688);
    try t.expectError(error.InvalidTfq6Geometry, fits(good, 10368, 2688)); // the padded size is not the checkpoint's
    var bad = good;
    bad.rate_x2 = 8;
    try t.expectError(error.Tfq6NeedsSixBitsA8, fits(bad, 10304, 2688));
    bad = good;
    bad.flags = 0;
    try t.expectError(error.Tfq6NeedsSixBitsA8, fits(bad, 10304, 2688));
    bad = good;
    bad.k = 2816;
    try t.expectError(error.InvalidTfq6Geometry, fits(bad, 10304, 2688));
}

/// A hybrid of 30B's mixers; the other fields are not read here.
const hybrid: Config = .{ .hidden = 2688, .vocab = 16, .layers = 2, .mamba_heads = 64, .mamba_head_dim = 64, .groups = 8, .state = 128, .conv_kernel = 4, .heads = 32, .kv_heads = 2, .head_dim = 128, .experts = 4, .top_k = 2, .expert_width = 4, .shared_width = 8, .routed_scaling = 1, .eps = 1e-5, .format = .modelopt };

test "Nemotron TFQ v6: the config gives each projection its size" {
    const t = std.testing;
    const pre = "backbone.layers.5.mixer.";
    for ([_][]const u8{ "in_proj", "out_proj", "qkv_proj", "o_proj" }, [_][2]usize{ .{ 10304, 2688 }, .{ 2688, 4096 }, .{ 4608, 2688 }, .{ 2688, 4096 } }) |leaf, want| {
        var buf: [64]u8 = undefined;
        try t.expectEqual(want, size(&hybrid, try std.fmt.bufPrint(&buf, "{s}{s}", .{ pre, leaf })));
    }
    for ([_]usize{ 4096, 256, 256 }, 0..) |want, i| try t.expectEqual(want, outputs(&hybrid, pre ++ "qkv_proj", i));
    try t.expectEqual(10304, outputs(&hybrid, pre ++ "in_proj", 0));
}

test "Nemotron TFQ v6: the load's estimate counts the shards in place of what they replace, an MTP head's matrices kept" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const names = [_][]const u8{ "backbone.layers.0.mixer.in_proj.weight", "backbone.layers.0.mixer.in_proj.weight_scale", "backbone.layers.0.mixer.out_proj.weight", "backbone.layers.1.mixer.q_proj.weight", "backbone.layers.1.mixer.k_proj.weight", "language_model.backbone.layers.1.mixer.v_proj.weight", "backbone.layers.1.mixer.o_proj.weight", "mtp.layers.0.mixer.o_proj.weight", "vision_model.backbone.layers.0.mixer.o_proj.weight", "backbone.layers.2.mixer.shared_experts.up_proj.weight", "lm_head.weight" };
    var image: std.ArrayList(u8) = .empty;
    defer image.deinit(t.allocator);
    try image.appendNTimes(t.allocator, 0, 8);
    for (names, 0..) |name, i| try image.print(t.allocator, "{s}\"{s}\":{{\"dtype\":\"U8\",\"shape\":[100],\"data_offsets\":[{d},{d}]}}", .{ if (i == 0) "{" else ",", name, 100 * i, 100 * (i + 1) });
    try image.append(t.allocator, '}');
    std.mem.writeInt(u64, image.items[0..8], image.items.len - 8, .little);
    try image.appendNTimes(t.allocator, 0, 100 * names.len);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = image.items });
    const count = @import("cuda_native.zig").tensorWeightBytes;
    try t.expectEqual(1000, try count(t.allocator, t.io, dir, false));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a.tffp6", .data = &@as([40]u8, @splat(0)) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "b.tffp6", .data = &@as([2]u8, @splat(0)) });
    try t.expectEqual(300 + 42, try count(t.allocator, t.io, dir, false));
}

test "Nemotron TFQ v6: what a load with shards is refused beside, each in words" {
    const t = std.testing;
    var c = hybrid;
    try t.expectEqual(null, refusal(&c, 1));
    try t.expectEqual(error.Tfq6NeedsOneSegment, refusal(&c, 2).?);
    c.world = 2;
    try t.expectEqual(error.Tfq6NeedsOneRank, refusal(&c, 1).?);
    c.ck = true;
    try t.expectEqual(error.Tfq6BesideCheckpointMath, refusal(&c, 1).?);
    c.salm = true;
    try t.expectEqual(error.Tfq6NeedsModelopt, refusal(&c, 1).?);
    c = hybrid;
    c.format = .mlx;
    try t.expectEqual(error.Tfq6NeedsModelopt, refusal(&c, 1).?);
    for ([_]anyerror{ error.Tfq6NeedsOneSegment, error.Tfq6NeedsOneRank, error.Tfq6BesideCheckpointMath, error.Tfq6TakesNoPrecision, error.Tfq6NeedsModelopt, error.MissingTfq6Tensor, error.UnusedTfq6Tensors, error.InvalidTfq6Shard, error.DuplicateTfq6Tensor, error.Tfq6ExpertsNotBuilt }) |e| try t.expect(words(e) != null);
}

test "Nemotron TFQ v6: shards that lack a mixer's matrix, or hold one no layer takes, are refused" {
    const t = std.testing;
    var store: Store = .{ .gpa = t.allocator };
    defer store.deinit();
    try t.expectError(error.UnusedTfq6Tensors, allTaken(&store, 0)); // shards of no matrix
    const in = "backbone.layers.0.mixer.in_proj";
    try store.tensors.ensureUnusedCapacity(t.allocator, 2);
    store.tensors.putAssumeCapacity(try t.allocator.dupe(u8, in), .{ .words = 1, .scales = 1, .n = 128, .k = 128, .rate_x2 = 12 });
    try t.expectEqual(@as(u32, 128), (try pick(&store, in)).n);
    try t.expectError(error.MissingTfq6Tensor, pick(&store, "backbone.layers.0.mixer.out_proj"));
    try allTaken(&store, 1);
    try t.expectError(error.UnusedTfq6Tensors, allTaken(&store, 0));
    store.tensors.putAssumeCapacity(try t.allocator.dupe(u8, "mtp.layers.0.mixer.o_proj"), store.get(in).?);
    try t.expectError(error.UnusedTfq6Tensors, allTaken(&store, 1)); // one of the two is no layer's
}

test "Nemotron TFQ v6: shards are looked for by name, experts' ones and an asked --precision refused" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = "" });
    try t.expect(!try beside(t.io, dir));
    for ([_]bool{ false, true }) |ck| for ([_]?Precision{ null, .full, .checkpoint }) |asked| try admits(t.io, dir, asked, ck);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "mixer_L00.tffp6", .data = "" });
    try t.expect(try beside(t.io, dir));
    for ([_]bool{ false, true }) |ck| try admits(t.io, dir, null, ck); // `refusal` decides, once the ranks can hear it
    for ([_]Precision{ .full, .checkpoint }) |asked| {
        try t.expectError(error.Tfq6TakesNoPrecision, admits(t.io, dir, asked, false));
        try t.expectError(error.Tfq6BesideCheckpointMath, admits(t.io, dir, asked, true)); // what no --precision meets too
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01.tffp6", .data = "" });
    try t.expectError(error.Tfq6ExpertsNotBuilt, beside(t.io, dir));
}
