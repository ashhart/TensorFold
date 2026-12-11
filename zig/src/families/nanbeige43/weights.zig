//! Map the 22 physical layers once, fuse adjacent projections and pack them as BF16 for qmmf.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const bf16 = @import("cuda_dense").bf16_weights;
const c = @import("core").nanbeige43;

const Tensor = core.checkpoint_host.Tensor;
const pq = core.quant.pack_quantized;
const Part = bf16.Part;
const Weight = cuda.qmmf.Weight;
const Buffer = cuda.DeviceBuffer;

const Layer = struct { ln1: u64, ln2: u64, qkv: Weight, o: Weight, gate_up: Weight, down: Weight };

pub const Weights = struct {
    gpa: std.mem.Allocator,
    buffers: bf16.Buffers = .{},
    layers: [c.physical_layers]Layer = undefined,
    embed: u64 = 0,
    norm: u64 = 0,
    head: Weight = undefined,

    pub fn deinit(w: *Weights) void {
        w.buffers.deinit(w.gpa);
    }
};

const projections = [_][]const u8{
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj",    "mlp.up_proj",      "mlp.down_proj",
};
const shapes = [_][2]usize{
    .{ c.q_width, c.hidden },      .{ c.kv_width, c.hidden },     .{ c.kv_width, c.hidden },     .{ c.hidden, c.q_width },
    .{ c.intermediate, c.hidden }, .{ c.intermediate, c.hidden }, .{ c.hidden, c.intermediate },
};
/// The largest projection, the one expanded part the host holds at a time.
const widest = c.intermediate * c.hidden;

const Source = struct {
    embed: Tensor,
    norm: Tensor,
    head: Tensor,
    norms: [c.physical_layers][2]Tensor,
    layers: [c.physical_layers][projections.len]Part,
    /// The BF16 bytes the device holds once every projection is expanded.
    bytes: u64,

    fn inspect(ck: *core.Checkpoint, storage: *const c.Storage) !Source {
        var src: Source = undefined;
        src.embed = try ck.expect("model.embed_tokens.weight", .bf16, &.{ c.vocab, c.hidden });
        src.norm = try ck.expect("model.norm.weight", .bf16, &.{c.hidden});
        src.head = try ck.expect("lm_head.weight", .bf16, &.{ c.vocab, c.hidden });
        src.bytes = src.embed.bytes.len + src.norm.bytes.len + src.head.bytes.len;
        for (&src.norms, &src.layers, 0..) |*norms, *layer, i| {
            var name: [96]u8 = undefined;
            for (norms, [_][]const u8{ "input_layernorm", "post_attention_layernorm" }) |*t, part| {
                t.* = try ck.expect(try std.fmt.bufPrint(&name, "model.layers.{d}.{s}.weight", .{ i, part }), .bf16, &.{c.hidden});
                src.bytes += t.bytes.len;
            }
            for (layer, projections, shapes) |*p, part, shape| {
                const module = try std.fmt.bufPrint(&name, "model.layers.{d}.{s}", .{ i, part });
                p.* = try projection(ck, storage, module, shape);
                src.bytes += p.bytes();
            }
        }
        // Each projection's output width is already a multiple of the lane's 128-row packing tile.
        if (ck.unused() != 0) return error.NanbeigeExtraTensors;
        return src;
    }
};

/// `module` as the config stores it: BF16 `.weight`, or its scheme's packed tensors checked by name, shape and dtype.
fn projection(ck: *core.Checkpoint, storage: *const c.Storage, module: []const u8, shape: [2]usize) !Part {
    const scheme = storage.schemeOf(module) orelse {
        var name: [112]u8 = undefined;
        return .{ .stored = try ck.expect(try std.fmt.bufPrint(&name, "{s}.weight", .{module}), .bf16, &shape) };
    };
    var why: pq.Why = .{};
    return .{ .expanded = pq.read(ck, module, scheme, shape[0], shape[1], &why) catch |err| {
        std.log.err("Nanbeige4.3-3B: {s}", .{why.text()});
        return err;
    } };
}

pub fn weightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    var storage = try c.readStorage(a, io, dir);
    defer storage.deinit();
    var ck = try core.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    return (try Source.inspect(&ck, &storage)).bytes;
}

pub fn load(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, dir: []const u8) !Weights {
    var storage = try c.readStorage(a, io, dir);
    defer storage.deinit();
    var ck = try core.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    const src = try Source.inspect(&ck, &storage);
    const host = try a.alloc(u16, if (storage == .pack_quantized) widest else 0);
    defer a.free(host);
    var packer = try cuda.modelopt.Packer.load(d);
    defer packer.unload();
    var stage = try Buffer.alloc(d, c.vocab * c.hidden * 2);
    defer stage.free();
    var w: Weights = .{ .gpa = a };
    errdefer w.deinit();
    const l: bf16.Loader = .{ .a = a, .buffers = &w.buffers, .pack = &packer, .stage = stage, .s = s };
    errdefer l.settle();
    w.embed = try l.raw(&.{src.embed});
    w.norm = try l.raw(&.{src.norm});
    w.head = try l.lane(&.{src.head}, c.hidden);
    for (&w.layers, &src.norms, &src.layers) |*out, n, p| out.* = .{
        .ln1 = try l.raw(&.{n[0]}),
        .ln2 = try l.raw(&.{n[1]}),
        .qkv = try l.parts(p[0..3], c.hidden, host),
        .o = try l.parts(p[3..4], c.q_width, host),
        .gate_up = try l.parts(p[4..6], c.hidden, host),
        .down = try l.parts(p[6..7], c.intermediate, host),
    };
    return w;
}
