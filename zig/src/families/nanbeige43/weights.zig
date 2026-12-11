//! Map the 22 physical layers once, fuse adjacent BF16 matrices and pack them for qmmf.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const bf16 = @import("cuda_dense").bf16_weights;
const c = @import("core").nanbeige43;

const Tensor = core.checkpoint_host.Tensor;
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

const Source = struct {
    embed: Tensor,
    norm: Tensor,
    head: Tensor,
    layers: [c.physical_layers][9]Tensor,
    bytes: u64,

    fn inspect(ck: *core.Checkpoint) !Source {
        var src: Source = undefined;
        src.embed = try ck.expect("model.embed_tokens.weight", .bf16, &.{ c.vocab, c.hidden });
        src.norm = try ck.expect("model.norm.weight", .bf16, &.{c.hidden});
        src.head = try ck.expect("lm_head.weight", .bf16, &.{ c.vocab, c.hidden });
        src.bytes = src.embed.bytes.len + src.norm.bytes.len + src.head.bytes.len;
        for (&src.layers, 0..) |*layer, i| {
            const names = [_][]const u8{
                "input_layernorm",  "post_attention_layernorm",
                "self_attn.q_proj", "self_attn.k_proj",
                "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj",    "mlp.up_proj",
                "mlp.down_proj",
            };
            const shapes = [_][]const usize{
                &.{c.hidden},                   &.{c.hidden},
                &.{ c.q_width, c.hidden },      &.{ c.kv_width, c.hidden },
                &.{ c.kv_width, c.hidden },     &.{ c.hidden, c.q_width },
                &.{ c.intermediate, c.hidden }, &.{ c.intermediate, c.hidden },
                &.{ c.hidden, c.intermediate },
            };
            for (layer, names, shapes) |*t, part, shape| {
                var name: [96]u8 = undefined;
                t.* = try ck.expect(try std.fmt.bufPrint(&name, "model.layers.{d}.{s}.weight", .{ i, part }), .bf16, shape);
                src.bytes += t.bytes.len;
            }
        }
        // Each projection's output width is already a multiple of the lane's 128-row packing tile.
        if (ck.unused() != 0) return error.NanbeigeExtraTensors;
        return src;
    }
};

pub fn weightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    try c.read(a, io, dir);
    var ck = try core.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    return (try Source.inspect(&ck)).bytes;
}

pub fn load(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, dir: []const u8) !Weights {
    var ck = try core.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    const src = try Source.inspect(&ck);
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
    for (&w.layers, &src.layers) |*out, t| out.* = .{
        .ln1 = try l.raw(&.{t[0]}),
        .ln2 = try l.raw(&.{t[1]}),
        .qkv = try l.lane(t[2..5], c.hidden),
        .o = try l.lane(t[5..6], c.q_width),
        .gate_up = try l.lane(t[6..8], c.hidden),
        .down = try l.lane(t[8..9], c.intermediate),
    };
    return w;
}
