//! Parakeet-TDT's fp32 tensors: a strict safetensors reader with no dtype conversion.
const std = @import("std");
const core = @import("core");
const cfg = @import("config.zig");
const Config = cfg.Config;
const st = core.safetensors;

pub const Report = struct {
    bytes: [128]u8 = @splat(0),
    len: usize = 0,

    pub fn name(self: *const Report) []const u8 {
        return self.bytes[0..self.len];
    }
};

pub const Norm = struct { weight: []f32, bias: []f32 };

pub const Layer = struct {
    norm_ff1: Norm,
    norm_att: Norm,
    norm_conv: Norm,
    norm_ff2: Norm,
    norm_out: Norm,
    ff1_in: []f32, // [ffn, d]
    ff1_out: []f32, // [d, ffn]
    ff2_in: []f32,
    ff2_out: []f32,
    q: []f32, // [d, d]
    k: []f32,
    v: []f32,
    o: []f32,
    rel_k: []f32, // [d, d]
    bias_u: []f32, // [heads, head_dim]
    bias_v: []f32,
    conv_pw1: []f32, // [2d, d, 1]
    conv_dw: []f32, // [d, 1, kernel]
    conv_pw2: []f32, // [d, d, 1]
    bn: struct { weight: []f32, bias: []f32, mean: []f32, variance: []f32 },
};

pub const Subsampling = struct {
    conv0_w: []f32, // [channels, 1, 3, 3]
    conv0_b: []f32,
    conv2_w: []f32,
    conv2_b: []f32,
    conv3_w: []f32, // [channels, channels, 1, 1]
    conv3_b: []f32,
    conv5_w: []f32,
    conv5_b: []f32,
    conv6_w: []f32,
    conv6_b: []f32,
    linear_w: []f32, // [d, channels * subsampled mels]
    linear_b: []f32,
};

pub const Lstm = struct {
    w_ih: []f32, // [4H, H]
    w_hh: []f32,
    b_ih: []f32, // [4H]
    b_hh: []f32,
};

pub const Prediction = struct {
    embed: []f32, // [vocab, H]
    layers: [2]Lstm,
};

pub const Joint = struct {
    enc_w: []f32, // [J, d]
    enc_b: []f32,
    pred_w: []f32, // [J, H]
    pred_b: []f32,
    head_w: []f32, // [vocab + durations, J]
    head_b: []f32,
};

pub const Weights = struct {
    arena: std.heap.ArenaAllocator,
    sub: Subsampling,
    layers: []Layer,
    pred: Prediction,
    joint: Joint,

    pub fn deinit(w: *Weights) void {
        w.arena.deinit();
        w.* = undefined;
    }

    /// `dir`'s shards, all F32, checked against `c`.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, c: Config, report: ?*Report) !Weights {
        try c.validate();
        var files = try open(gpa, io, dir);
        defer {
            for (files.items) |*f| f.close(io);
            files.deinit(gpa);
        }
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        var l: Loader = .{ .a = arena.allocator(), .files = files.items, .report = report };
        var w: Weights = undefined;
        w.layers = try l.a.alloc(Layer, c.encoder.layers);
        try l.subsampling(&w.sub, c);
        for (w.layers, 0..) |*layer, i| try l.layer(layer, c, i);
        try l.prediction(&w.pred, c);
        try l.joint(&w.joint, c);
        w.arena = arena;
        return w;
    }
};

const Loader = struct {
    a: std.mem.Allocator,
    files: []st.File,
    report: ?*Report,

    fn fail(self: *Loader, name: []const u8) void {
        const r = self.report orelse return;
        const n = @min(name.len, r.bytes.len);
        @memcpy(r.bytes[0..n], name[0..n]);
        r.len = n;
    }

    fn find(self: *Loader, name: []const u8) ?st.Tensor {
        for (self.files) |*f| if (f.get(name)) |t| return t;
        return null;
    }

    /// The first of `names` the checkpoint carries, as `shape` and F32.
    fn take(self: *Loader, names: []const []const u8, shape: []const usize) ![]f32 {
        for (names) |name| {
            const t = self.find(name) orelse continue;
            if (t.dtype != .f32) {
                self.fail(name);
                return error.UnsupportedWeightDType;
            }
            if (!t.is(.f32, shape)) {
                self.fail(name);
                return error.WeightShapeMismatch;
            }
            if (t.bytes.len != t.numel() * @sizeOf(f32)) {
                self.fail(name);
                return error.WeightShapeMismatch;
            }
            const out = try self.a.alloc(f32, t.numel());
            @memcpy(std.mem.sliceAsBytes(out), t.bytes);
            return out;
        }
        self.fail(names[0]);
        return error.MissingWeight;
    }

    fn takef(self: *Loader, comptime fmt: []const u8, args: anytype, shape: []const usize) ![]f32 {
        var buf: [192]u8 = undefined;
        return self.take(&.{try std.fmt.bufPrint(&buf, fmt, args)}, shape);
    }

    fn norm(self: *Loader, n: *Norm, comptime fmt: []const u8, args: anytype, width: usize) !void {
        n.weight = try self.takef(fmt ++ ".weight", args, &.{width});
        n.bias = try self.takef(fmt ++ ".bias", args, &.{width});
    }

    fn subsampling(self: *Loader, s: *Subsampling, c: Config) !void {
        const ch = c.encoder.channels;
        const d = c.encoder.d;
        const row = c.encoder.subsampledMels();
        s.conv0_w = try self.take(&.{ "encoder.pre_encode.conv.0.weight", "encoder.subsampling.layers.0.weight" }, &.{ ch, 1, 3, 3 });
        s.conv0_b = try self.take(&.{ "encoder.pre_encode.conv.0.bias", "encoder.subsampling.layers.0.bias" }, &.{ch});
        s.conv2_w = try self.take(&.{ "encoder.pre_encode.conv.2.weight", "encoder.subsampling.layers.2.weight" }, &.{ ch, 1, 3, 3 });
        s.conv2_b = try self.take(&.{ "encoder.pre_encode.conv.2.bias", "encoder.subsampling.layers.2.bias" }, &.{ch});
        s.conv3_w = try self.take(&.{ "encoder.pre_encode.conv.3.weight", "encoder.subsampling.layers.3.weight" }, &.{ ch, ch, 1, 1 });
        s.conv3_b = try self.take(&.{ "encoder.pre_encode.conv.3.bias", "encoder.subsampling.layers.3.bias" }, &.{ch});
        s.conv5_w = try self.take(&.{ "encoder.pre_encode.conv.5.weight", "encoder.subsampling.layers.5.weight" }, &.{ ch, 1, 3, 3 });
        s.conv5_b = try self.take(&.{ "encoder.pre_encode.conv.5.bias", "encoder.subsampling.layers.5.bias" }, &.{ch});
        s.conv6_w = try self.take(&.{ "encoder.pre_encode.conv.6.weight", "encoder.subsampling.layers.6.weight" }, &.{ ch, ch, 1, 1 });
        s.conv6_b = try self.take(&.{ "encoder.pre_encode.conv.6.bias", "encoder.subsampling.layers.6.bias" }, &.{ch});
        s.linear_w = try self.take(&.{ "encoder.pre_encode.out.weight", "encoder.subsampling.linear.weight" }, &.{ d, ch * row });
        s.linear_b = try self.take(&.{ "encoder.pre_encode.out.bias", "encoder.subsampling.linear.bias" }, &.{d});
    }

    fn layer(self: *Loader, l: *Layer, c: Config, i: usize) !void {
        const d = c.encoder.d;
        const ffn = c.encoder.ffn;
        const dim = c.encoder.headDim();
        const k = c.encoder.conv_kernel;
        try self.norm(&l.norm_ff1, "encoder.layers.{d}.norm_feed_forward1", .{i}, d);
        try self.norm(&l.norm_att, "encoder.layers.{d}.norm_self_att", .{i}, d);
        try self.norm(&l.norm_conv, "encoder.layers.{d}.norm_conv", .{i}, d);
        try self.norm(&l.norm_ff2, "encoder.layers.{d}.norm_feed_forward2", .{i}, d);
        try self.norm(&l.norm_out, "encoder.layers.{d}.norm_out", .{i}, d);
        l.ff1_in = try self.takef("encoder.layers.{d}.feed_forward1.linear1.weight", .{i}, &.{ ffn, d });
        l.ff1_out = try self.takef("encoder.layers.{d}.feed_forward1.linear2.weight", .{i}, &.{ d, ffn });
        l.ff2_in = try self.takef("encoder.layers.{d}.feed_forward2.linear1.weight", .{i}, &.{ ffn, d });
        l.ff2_out = try self.takef("encoder.layers.{d}.feed_forward2.linear2.weight", .{i}, &.{ d, ffn });
        l.q = try self.take(&.{ try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.linear_q.weight", .{i}), try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.q_proj.weight", .{i}) }, &.{ d, d });
        l.k = try self.take(&.{ try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.linear_k.weight", .{i}), try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.k_proj.weight", .{i}) }, &.{ d, d });
        l.v = try self.take(&.{ try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.linear_v.weight", .{i}), try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.v_proj.weight", .{i}) }, &.{ d, d });
        l.o = try self.take(&.{ try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.linear_out.weight", .{i}), try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.o_proj.weight", .{i}) }, &.{ d, d });
        l.rel_k = try self.take(&.{ try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.linear_pos.weight", .{i}), try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.relative_k_proj.weight", .{i}) }, &.{ d, d });
        l.bias_u = try self.take(&.{ try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.pos_bias_u", .{i}), try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.bias_u", .{i}) }, &.{ c.encoder.heads, dim });
        l.bias_v = try self.take(&.{ try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.pos_bias_v", .{i}), try std.fmt.allocPrint(self.a, "encoder.layers.{d}.self_attn.bias_v", .{i}) }, &.{ c.encoder.heads, dim });
        l.conv_pw1 = try self.takef("encoder.layers.{d}.conv.pointwise_conv1.weight", .{i}, &.{ 2 * d, d, 1 });
        l.conv_dw = try self.takef("encoder.layers.{d}.conv.depthwise_conv.weight", .{i}, &.{ d, 1, k });
        l.conv_pw2 = try self.takef("encoder.layers.{d}.conv.pointwise_conv2.weight", .{i}, &.{ d, d, 1 });
        l.bn.weight = try self.take(&.{ try std.fmt.allocPrint(self.a, "encoder.layers.{d}.conv.batch_norm.weight", .{i}), try std.fmt.allocPrint(self.a, "encoder.layers.{d}.conv.norm.weight", .{i}) }, &.{d});
        l.bn.bias = try self.take(&.{ try std.fmt.allocPrint(self.a, "encoder.layers.{d}.conv.batch_norm.bias", .{i}), try std.fmt.allocPrint(self.a, "encoder.layers.{d}.conv.norm.bias", .{i}) }, &.{d});
        l.bn.mean = try self.take(&.{ try std.fmt.allocPrint(self.a, "encoder.layers.{d}.conv.batch_norm.running_mean", .{i}), try std.fmt.allocPrint(self.a, "encoder.layers.{d}.conv.norm.running_mean", .{i}) }, &.{d});
        l.bn.variance = try self.take(&.{ try std.fmt.allocPrint(self.a, "encoder.layers.{d}.conv.batch_norm.running_var", .{i}), try std.fmt.allocPrint(self.a, "encoder.layers.{d}.conv.norm.running_var", .{i}) }, &.{d});
    }

    fn prediction(self: *Loader, p: *Prediction, c: Config) !void {
        const h = c.decoder_hidden;
        p.embed = try self.take(&.{ "decoder.prediction.embed.weight", "decoder.embedding.weight" }, &.{ c.vocab, h });
        for (&p.layers, 0..) |*l, i| {
            const ne_ih = try std.fmt.allocPrint(self.a, "decoder.prediction.dec_rnn.lstm.weight_ih_l{d}", .{i});
            const hf_ih = try std.fmt.allocPrint(self.a, "decoder.lstm.weight_ih_l{d}", .{i});
            l.w_ih = try self.take(&.{ ne_ih, hf_ih }, &.{ 4 * h, h });
            const ne_hh = try std.fmt.allocPrint(self.a, "decoder.prediction.dec_rnn.lstm.weight_hh_l{d}", .{i});
            const hf_hh = try std.fmt.allocPrint(self.a, "decoder.lstm.weight_hh_l{d}", .{i});
            l.w_hh = try self.take(&.{ ne_hh, hf_hh }, &.{ 4 * h, h });
            const ne_bi = try std.fmt.allocPrint(self.a, "decoder.prediction.dec_rnn.lstm.bias_ih_l{d}", .{i});
            const hf_bi = try std.fmt.allocPrint(self.a, "decoder.lstm.bias_ih_l{d}", .{i});
            l.b_ih = try self.take(&.{ ne_bi, hf_bi }, &.{4 * h});
            const ne_bh = try std.fmt.allocPrint(self.a, "decoder.prediction.dec_rnn.lstm.bias_hh_l{d}", .{i});
            const hf_bh = try std.fmt.allocPrint(self.a, "decoder.lstm.bias_hh_l{d}", .{i});
            l.b_hh = try self.take(&.{ ne_bh, hf_bh }, &.{4 * h});
        }
    }

    fn joint(self: *Loader, j: *Joint, c: Config) !void {
        const out = c.vocab + c.durations.len;
        j.enc_w = try self.take(&.{ "joint.enc.weight", "encoder_projector.weight" }, &.{ c.joint_hidden, c.encoder.d });
        j.enc_b = try self.take(&.{ "joint.enc.bias", "encoder_projector.bias" }, &.{c.joint_hidden});
        j.pred_w = try self.take(&.{ "joint.pred.weight", "decoder.decoder_projector.weight" }, &.{ c.joint_hidden, c.decoder_hidden });
        j.pred_b = try self.take(&.{ "joint.pred.bias", "decoder.decoder_projector.bias" }, &.{c.joint_hidden});
        j.head_w = try self.take(&.{ "joint.joint_net.2.weight", "joint.head.weight" }, &.{ out, c.joint_hidden });
        j.head_b = try self.take(&.{ "joint.joint_net.2.bias", "joint.head.bias" }, &.{out});
    }
};

fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !std.ArrayList(st.File) {
    var out: std.ArrayList(st.File) = .empty;
    errdefer {
        for (out.items) |*f| f.close(io);
        out.deinit(gpa);
    }
    const paths = try core.checkpoint.shardFiles(gpa, io, dir);
    defer core.checkpoint.freeShardFiles(gpa, paths);
    for (paths) |path| {
        var f = try st.File.open(gpa, io, path);
        errdefer f.close(io);
        try out.append(gpa, f);
    }
    if (out.items.len == 0) return error.MissingWeight;
    return out;
}
