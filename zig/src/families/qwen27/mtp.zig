//! The 27B's MTP draft head: the target's hidden row and the next token in, one block, its norm, the shared head out.
const std = @import("std");
const mtl = @import("metal");
const Model = @import("model.zig").Model;
const forward = @import("forward.zig");
const wts = @import("gpu_weights.zig");
const Ref = @import("projection.zig").Ref;
const rounds = @import("decode_round.zig");
const Runner = rounds.Runner;
const Round = @import("round_plan.zig").Round;

const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

/// The head's own buffers: the normed planes `fc` reads side by side, the gather's identity rows, its logits rows.
pub const Scratch = struct {
    planes: mtl.Buffer,
    rows: mtl.Buffer,
    logits: mtl.Buffer,
    capacity: u32,
    logit_rows: u32,

    pub fn init(device: mtl.Device, capacity: u32, hidden: usize, vocab: usize, logit_rows: u32) !Scratch {
        const planes = try device.buffer(2 * @as(usize, capacity) * hidden * 2, opts);
        errdefer planes.deinit();
        const rows = try device.buffer(@as(usize, capacity) * 4, opts);
        errdefer rows.deinit();
        const logits = try device.buffer(@as(usize, logit_rows) * vocab * 2, opts);
        const ids: [*]u32 = @ptrCast(@alignCast(rows.contents()));
        for (0..capacity) |i| ids[i] = @intCast(i);
        return .{ .planes = planes, .rows = rows, .logits = logits, .capacity = capacity, .logit_rows = logit_rows };
    }
    pub fn deinit(s: *Scratch) void {
        s.planes.deinit();
        s.rows.deinit();
        s.logits.deinit();
    }
};

/// A logits row's pick and its probability under the head's softmax.
pub const Pick = @import("mtp_pick.zig").Pick;
pub fn pick(values: []const u16) !Pick {
    const token = try @import("session.zig").argmax(values);
    const top: f32 = @bitCast(@as(u32, values[token]) << 16);
    var sum: f64 = 0;
    for (values) |v| sum += @exp(@as(f64, @as(f32, @bitCast(@as(u32, v) << 16)) - top));
    return .{ .token = token, .chance = @floatCast(1 / sum) };
}

/// The head's stages: its own final norm and logits rows over `config.layers`, and no target steering plan.
pub fn headStages(
    m: *Model,
    rows: u32,
    hooks: forward.Mixer,
    head: forward.Head,
    norm: ?wts.Tensor,
    logits: Ref,
    hidden: Ref,
    residual: Ref,
) forward.Stages {
    return .{ .model = m, .rows = rows, .hooks = hooks, .head = head, .norm = norm, .logits = logits, .hidden = hidden, .residual = residual, .steer = false };
}

/// One head pass over `rows` frame rows (ids and positions set): `hidden` row i beside token i; returns normed rows.
pub fn encode(m: *Model, sc: *const Scratch, e: *mtl.ComputeEncoder, hooks: forward.Mixer, hidden: Ref, rows: u32, head: forward.Head) !Ref {
    const w = m.weights.mtp orelse return error.NoMtpHead;
    if (rows == 0 or rows > sc.capacity or rows > m.frame.capacity or (if (head == .all) rows else 1) > sc.logit_rows) return error.BadFrameRows;
    const f = &m.frame;
    const h: u32 = @intCast(m.config.hidden);
    const plane = @as(usize, sc.capacity) * h * 2;
    if (m.weights.exlr8) {
        const t = m.weights.embed_bf16.?;
        try m.glue.embeddingBf16(e.*, h, m.config.vocab, wts.ref(t), f.get(.ids), f.get(.output), rows);
    } else try m.glue.embedding(e.*, m.config, m.weights.embed, f.get(.ids), f.get(.output), rows);
    e.barrier();
    try m.glue.headNormWith(e.*, f.get(.output), wts.ref(w.norm_embed), .{ .buffer = sc.planes }, h, rows, m.config.eps, m.weights.exlr8);
    try m.glue.headNormWith(e.*, hidden, wts.ref(w.norm_hidden), .{ .buffer = sc.planes, .offset = plane }, h, rows, m.config.eps, m.weights.exlr8);
    e.barrier();
    try m.glue.tapRows(e.*, .{ .buffer = sc.planes }, .{ .buffer = sc.rows }, f.get(.mixed), .{ .rows = rows, .width = h, .capacity = sc.capacity, .planes = 2 });
    e.barrier();
    try m.kernels.quant(e.*, w.fc, f.get(.mixed), null, f.get(.dims), f.get(.hidden), rows);
    e.barrier();
    var lane = @import("core").segments.Lane{ .k = 0, .cb = undefined, .enc = e.*, .fence = undefined };
    defer e.* = lane.enc;
    var s = headStages(m, rows, hooks, head, w.norm, .{ .buffer = sc.logits }, f.get(.hidden), f.get(.residual));
    const block = m.config.layers;
    try s.pre(&lane, block);
    try s.mixer(&lane, block);
    try s.post(&lane, block);
    try s.finish(&lane);
    return f.get(.input); // the final norm's rows the head read: a chain's next row starts there, as on CUDA
}

/// One MTP head pass on `r` (`round`: its cache rows and positions); a round left to keep reads nothing it writes.
pub fn pass(r: *Runner, round: *const Round, sc: *const Scratch, hidden: Ref, head: forward.Head) !Ref {
    return passAround(r, round, sc, hidden, head, Plain{});
}

const Plain = struct {
    pub fn before(_: Plain, _: mtl.ComputeEncoder) !void {}
    pub fn after(_: Plain, _: mtl.ComputeEncoder, _: Ref) !void {}
};

fn Steps(Around: type) type {
    return struct {
        r: *Runner,
        sc: *const Scratch,
        e: *mtl.ComputeEncoder,
        cb: mtl.CommandBuffer,
        hidden: Ref,
        rows: u32,
        mode: forward.Head,
        around: Around,
        pub fn before(s: *@This()) !void {
            try s.around.before(s.e.*);
        }
        pub fn head(s: *@This()) !Ref {
            return encode(s.r.model, s.sc, s.e, .{ .ptr = s.r, .gdn = Runner.gdnForward, .attention = Runner.attentionForward }, s.hidden, s.rows, s.mode);
        }
        pub fn after(s: *@This(), out: Ref) !void {
            try s.around.after(s.e.*, out);
        }
        pub fn commit(s: *@This()) !void {
            s.e.end();
            s.cb.commit();
        }
    };
}

/// `pass` with `around.before` and `around.after` encoded on its one command buffer, before and after the head.
pub fn passAround(r: *Runner, round: *const Round, sc: *const Scratch, hidden: Ref, head: forward.Head, around: anytype) !Ref {
    if (r.failed or r.model.weights.mtp == null or round.ids.len > r.model.frame.capacity) return error.RoundNotReady;
    var attention_plan = try r.attentionPlan(round);
    defer attention_plan.deinit();
    try r.model.frame.setRows(round.ids, round.feed_positions);
    try r.scratch.upload(attention_plan);
    r.current_round = round;
    r.current_attention = &attention_plan;
    defer {
        r.current_round = null;
        r.current_attention = null;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = r.model.queue.commandBuffer();
    var e = cb.compute(.serial);
    errdefer e.end(); // an encoder left open aborts the process when it is released
    var steps = Steps(@TypeOf(around)){ .r = r, .sc = sc, .e = &e, .cb = cb, .hidden = hidden, .rows = @intCast(round.ids.len), .mode = head, .around = around };
    const out = try @import("mtp_pick.zig").fused(&steps, Ref);
    cb.wait();
    if (rounds.gpuFailed(cb, "the MTP head")) {
        r.failed = true;
        return error.RoundGpuFailure;
    }
    return out;
}
