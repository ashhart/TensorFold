//! Native tensor slots for the selected EXLR8 profile, including the unquantized MTP head.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ex = @import("cuda_exlr8.zig");
const engine = @import("cuda_engine.zig");
const schema = @import("qwen_exlr8").plan;
const mtp = @import("cuda_mtp_weights.zig");
const B = struct {
    reader: *ex.Reader,
    owner: union(enum) { target: *engine.Engine, mtp: *mtp.Weights },
    why: schema.Problem = .{},
    fn upload(b: *B, bytes: []const u8) !u64 {
        const ptr = switch (b.owner) {
            .target => |e| try e.alloc(bytes.len),
            .mtp => |w| try w.alloc(bytes.len),
        };
        const arena = switch (b.owner) {
            .target => |e| &e.arena,
            .mtp => |w| &w.arena,
        };
        try arena.upload(ptr - arena.ptr, bytes);
        return ptr;
    }
    fn tensor(b: *B, name: []const u8) !u64 {
        return b.upload((try b.reader.tensor(try b.reader.entry(name, &b.why))).bytes);
    }
    fn matrix(b: *B, name: []const u8) !engine.Proj {
        const ent = try b.reader.entry(name, &b.why);
        const n = ent.shape[0];
        const k = ent.shape[1];
        if (!ent.matrix()) return .{ .ql = .{ .bf16 = cuda.modelopt.bf16Weight(try b.tensor(name), n, k) } };
        var p = core.exlr8.pack.Pack.init(b.reader.allocator);
        defer p.deinit();
        const packed_linear = try p.linear(try b.reader.matrix(ent, &b.why), .{ 0, n }, .{ 0, k });
        if (packed_linear == .rows) {
            const groups = try core.exlr8.job.denseGroups(b.reader.allocator, p.dense_jobs.items);
            defer b.reader.allocator.free(groups);
            return .{ .x8 = .{ .n = n, .k = k, .layout = undefined, .weights = try b.upload(p.bytes.items), .bases = 0, .halves = 0, .signs = 0, .jobs = 0, .dense_job = try b.upload(std.mem.sliceAsBytes(p.dense_jobs.items)), .groups = try b.upload(std.mem.sliceAsBytes(groups)) } };
        }
        const t = packed_linear.trellis;
        return .{ .x8 = .{ .n = n, .k = k, .layout = t, .weights = try b.upload(p.bytes.items), .bases = try b.upload(std.mem.sliceAsBytes(p.bases.items)), .halves = try b.upload(std.mem.sliceAsBytes(p.halves.items)), .signs = try b.upload(std.mem.sliceAsBytes(p.signs.items)), .jobs = (try b.upload(std.mem.sliceAsBytes(p.jobs.items))) + t.jobs.lo * @sizeOf(core.exlr8.job.Job) } };
    }
    fn named(b: *B, prefix: []const u8, suffix: []const u8, comptime T: type) !T {
        const a = b.reader.allocator;
        const name = try std.mem.concat(a, u8, &.{ prefix, suffix });
        defer a.free(name);
        return if (T == engine.Proj) b.matrix(name) else b.tensor(name);
    }
    fn mlp(b: *B, prefix: []const u8) !engine.Mlp {
        return .{ .dense = .{ .gate = try b.named(prefix, "mlp.gate_proj.weight", engine.Proj), .up = try b.named(prefix, "mlp.up_proj.weight", engine.Proj), .down = try b.named(prefix, "mlp.down_proj.weight", engine.Proj) } };
    }
    fn attention(b: *B, prefix: []const u8) !engine.Attention {
        return .{ .q = try b.named(prefix, "self_attn.q_proj.weight", engine.Proj), .k = try b.named(prefix, "self_attn.k_proj.weight", engine.Proj), .v = try b.named(prefix, "self_attn.v_proj.weight", engine.Proj), .o = try b.named(prefix, "self_attn.o_proj.weight", engine.Proj), .q_norm = try b.named(prefix, "self_attn.q_norm.weight", u64), .k_norm = try b.named(prefix, "self_attn.k_norm.weight", u64) };
    }
    fn layer(b: *B, prefix: []const u8, attention_: bool) !engine.Layer {
        return .{ .input_norm = try b.named(prefix, "input_layernorm.weight", u64), .post_norm = try b.named(prefix, "post_attention_layernorm.weight", u64), .mlp = try b.mlp(prefix), .mixer = if (attention_) .{ .attention = try b.attention(prefix) } else .{ .delta = .{ .qkv = try b.named(prefix, "linear_attn.in_proj_qkv.weight", engine.Proj), .z = try b.named(prefix, "linear_attn.in_proj_z.weight", engine.Proj), .a = try b.named(prefix, "linear_attn.in_proj_a.weight", engine.Proj), .b = try b.named(prefix, "linear_attn.in_proj_b.weight", engine.Proj), .out = try b.named(prefix, "linear_attn.out_proj.weight", engine.Proj), .conv = try b.named(prefix, "linear_attn.conv1d.weight", u64), .norm = try b.named(prefix, "linear_attn.norm.weight", u64), .a_log = try b.named(prefix, "linear_attn.A_log", u64), .dt_bias = try b.named(prefix, "linear_attn.dt_bias", u64) } } };
    }
};
pub fn load(e: *engine.Engine, reader: *ex.Reader) !void {
    var b: B = .{ .reader = reader, .owner = .{ .target = e } };
    for (e.layers, 0..) |*l, id| {
        var buf: [64]u8 = undefined;
        l.* = try b.layer(try std.fmt.bufPrint(&buf, "model.layers.{d}.", .{id}), (id + 1) % 4 == 0);
    }
    e.embed_w = try b.tensor("model.embed_tokens.weight");
    e.embed_bits = 16;
    e.embed_s = 0;
    e.embed_b = 0;
    e.final_norm = try b.tensor("model.norm.weight");
    e.head = try b.matrix("lm_head.weight");
}
pub fn loadMtp(e: *engine.Engine) !mtp.Weights {
    const reader = e.exlr8.?.reader;
    const bytes = try reader.roleBytes(.mtp);
    if (bytes == 0) return error.NoMtpLayer;
    var w: mtp.Weights = .{ .arena = try cuda.DeviceBuffer.alloc(e.d, bytes), .fc_e = undefined, .fc_h = undefined, .norm_e = 0, .norm_h = 0, .input_norm = 0, .post_norm = 0, .q_norm = 0, .k_norm = 0, .norm = 0, .q = undefined, .k = undefined, .v = undefined, .o = undefined, .mlp = undefined };
    errdefer w.deinit();
    var b: B = .{ .reader = reader, .owner = .{ .mtp = &w } };
    const n = e.g.hidden;
    const fc = try reader.tensor(try reader.entry("mtp.fc.weight", &b.why));
    const cut = try e.gpa.alloc(u8, n * n * 2);
    defer e.gpa.free(cut);
    for (0..2) |side| {
        for (0..n) |row| @memcpy(cut[row * n * 2 ..][0 .. n * 2], fc.bytes[(row * 2 * n + side * n) * 2 ..][0 .. n * 2]);
        const p: engine.Proj = .{ .ql = .{ .bf16 = cuda.modelopt.bf16Weight(try b.upload(cut), n, n) } };
        if (side == 0) w.fc_e = p else w.fc_h = p;
    }
    w.norm_e = try b.tensor("mtp.pre_fc_norm_embedding.weight");
    w.norm_h = try b.tensor("mtp.pre_fc_norm_hidden.weight");
    w.norm = try b.tensor("mtp.norm.weight");
    const l = try b.layer("mtp.layers.0.", true);
    w.input_norm = l.input_norm;
    w.post_norm = l.post_norm;
    w.mlp = l.mlp;
    const attn = l.mixer.attention;
    w.q = attn.q;
    w.k = attn.k;
    w.v = attn.v;
    w.o = attn.o;
    w.q_norm = attn.q_norm;
    w.k_norm = attn.k_norm;
    w.raw = .{ .norm_e = true, .norm_h = true, .norm = true, .input = true, .post = true }; // raw FP32 gains, as norm()
    return w;
}

pub fn mtpPlan(a: std.mem.Allocator, io: std.Io, dir: []const u8, variant: ?[]const u8) !mtp.AllocationPlan {
    var why: schema.Problem = .{};
    const r = (try ex.Reader.open(a, io, dir, variant, &why)) orelse return error.NoMtpLayer;
    defer r.deinit(io);
    if (r.plan.dims.text_only) return error.NoMtpLayer;
    return .{ .resident = try r.roleBytes(.mtp), .staging = r.plan.dims.hidden * r.plan.dims.hidden * 2 };
}
