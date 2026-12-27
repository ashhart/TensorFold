//! Gemma's EXLR8 projection slots retain the selected compressed bytes and every original BF16 matrix.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const wts = @import("weights.zig");
const ex = @import("exlr8_types.zig");
pub const Reader = @import("exlr8_reader.zig").Reader(core.exlr8);
pub const ModelInput = wts.ModelInput;
pub const LayerInput = wts.LayerInput;
const B = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    r: *Reader,
    w: *wts.Weights,
    why: @import("exlr8_plan.zig").Problem = .{},
    fn upload(b: *B, bytes: []const u8) !mtl.Buffer {
        const buf = try b.device.buffer(@max(bytes.len, 4), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer buf.deinit();
        @memcpy(buf.slice(u8, bytes.len), bytes);
        try b.w.owned.append(b.a, buf);
        return buf;
    }
    fn tensor(b: *B, name: []const u8) !wts.Ref {
        return .{ .buf = try b.upload((try b.r.tensor(try b.r.entry(name, &b.why))).bytes) };
    }
    fn matrix(b: *B, name: []const u8) !wts.Linear {
        const ent = try b.r.entry(name, &b.why);
        const n = ent.shape[0];
        const k = ent.shape[1];
        var value: ex.Weight = undefined;
        if (ent.format == .plain) {
            value = .{ .bf16 = .{ .buf = (try b.tensor(name)).buf, .n = @intCast(n), .k = @intCast(k) } };
        } else {
            const m = try b.r.matrix(ent, &b.why);
            if (ent.format == .bf16) value = .{ .bf16 = .{ .buf = try b.upload(m.data[0].bytes), .n = @intCast(n), .k = @intCast(k) } } else {
                var p = core.exlr8.pack.Pack.init(b.a);
                defer p.deinit();
                const t = (try p.linear(m, .{ 0, n }, .{ 0, k })).trellis;
                value = .{ .trellis = .{ .layout = t, .tables = .{ .weights = try b.upload(p.bytes.items), .bases = try b.upload(std.mem.sliceAsBytes(p.bases.items)), .halves = try b.upload(std.mem.sliceAsBytes(p.halves.items)), .signs = try b.upload(std.mem.sliceAsBytes(p.signs.items)), .jobs = try b.upload(std.mem.sliceAsBytes(p.jobs.items)), .count = t.jobs.hi - t.jobs.lo, .jobs_off = t.jobs.lo * @sizeOf(core.exlr8.job.Job), .blocks = k / 128, .sets = 0 } } };
            }
        }
        const buf = switch (value) {
            .bf16 => |m| m.buf,
            .trellis => |m| m.tables.weights,
        };
        return .{ .w = buf, .sb = buf, .n = n, .k = k, .format = .{ .bits = 16, .group = 64 }, .exlr8 = value };
    }
    fn named(b: *B, p: []const u8, s: []const u8, comptime T: type) !T {
        const name = try std.mem.concat(b.a, u8, &.{ p, s });
        defer b.a.free(name);
        return if (T == wts.Linear) b.matrix(name) else b.tensor(name);
    }
    fn stack(b: *B, p: []const u8, names: []const []const u8) !wts.Stack {
        var stack_: wts.Stack = .{};
        for (names) |name| {
            var linear = try b.named(p, name, wts.Linear);
            linear.col = stack_.n;
            stack_.n += linear.n;
            stack_.runs[stack_.count] = linear;
            stack_.count += 1;
        }
        for (stack_.runs[0..stack_.count]) |*l| l.y_stride = stack_.n;
        return stack_;
    }
};
pub fn load(a: std.mem.Allocator, device: mtl.Device, r: *Reader) !wts.Weights {
    var w: wts.Weights = undefined;
    w.owned = .empty;
    w.aliased = 0;
    w.ple = null;
    errdefer w.deinit(a);
    var b: B = .{ .a = a, .device = device, .r = r, .w = &w };
    for (w.layers[0..42], 0..) |*l, id| {
        var buf: [96]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.", .{id});
        l.* = .{ .mlx = @splat(null), .qkv = try b.stack(p, &.{ "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight" }), .o = try b.named(p, "self_attn.o_proj.weight", wts.Linear), .gate_up = try b.stack(p, &.{ "mlp.gate_proj.weight", "mlp.up_proj.weight" }), .down = try b.named(p, "mlp.down_proj.weight", wts.Linear), .q_norm = try b.named(p, "self_attn.q_norm.weight", wts.Ref), .k_norm = try b.named(p, "self_attn.k_norm.weight", wts.Ref), .input_norm = try b.named(p, "input_layernorm.weight", wts.Ref), .post_attention = try b.named(p, "post_attention_layernorm.weight", wts.Ref), .pre_feedforward = try b.named(p, "pre_feedforward_layernorm.weight", wts.Ref), .post_feedforward = try b.named(p, "post_feedforward_layernorm.weight", wts.Ref), .scalar = try b.named(p, "layer_scalar", wts.Ref), .ple = .{ .gate = .{ .linear = try b.named(p, "per_layer_input_gate.weight", wts.Linear) }, .project = .{ .linear = try b.named(p, "per_layer_projection.weight", wts.Linear) }, .norm = try b.named(p, "post_per_layer_input_norm.weight", wts.Ref) } };
    }
    w.head = try b.matrix("language_model.model.embed_tokens.weight");
    w.embed_bits = 16;
    w.embed_w = .{ .buf = w.head.exlr8.?.bf16.buf };
    w.embed_s = w.embed_w;
    w.embed_b = w.embed_w;
    w.final_norm = try b.tensor("language_model.model.norm.weight");
    const table = try r.matrix(try r.entry("language_model.model.embed_tokens_per_layer.weight", &b.why), &b.why);
    var pack = core.exlr8.pack.Pack.init(a);
    defer pack.deinit();
    const row = (try pack.linear(table, .{ 0, 262144 }, .{ 0, 10752 })).rows;
    w.ple = .{ .table = .{ .weights = try b.upload(pack.bytes.items), .job = pack.dense_jobs.items[row.job] }, .project = .{ .linear = try b.matrix("language_model.model.per_layer_model_projection.weight") }, .norm = try b.tensor("language_model.model.per_layer_projection_norm.weight") };
    return w;
}
