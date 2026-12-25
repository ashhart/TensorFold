//! A single-rank Qwen4 experts bridge over Vulkan's validated TFP6 projection windows.
const std = @import("std");
const vk = @import("vulkan");
const tfp6 = @import("vulkan_tfp6.zig");
const op = vk.tfq6_a8;
const Storage = @import("vulkan_storage.zig").Backend;
const Tensor = @import("arena.zig").Arena(Storage).Tensor;

const top = 8;
const experts = 256;
const hidden = 2048;
const intermediate = 512;
const members = 128 * top;
const scratch_bytes = [_]usize{ members * hidden, members * hidden / 128 * 4, members * intermediate * 4, members * intermediate * 4, members * hidden * 2, members * intermediate * 2, members * hidden * 2 };
pub const device_bytes = scratch_bytes[0] + scratch_bytes[1] + scratch_bytes[2] + scratch_bytes[3] + scratch_bytes[4] + scratch_bytes[5] + scratch_bytes[6] + 4;

const Route = extern struct { rows: u32, experts: u32, logits: u32, picks: u32, weights: u32 };
const Mix = extern struct { rows: u32, width: u32, down: u32, weights: u32, shared: u32, gate: u32, output: u32 };
const Act = extern struct { count: u32, gate: u32, up: u32, output: u32 };

pub const Shaders = struct {
    tfq6: op.Shaders,
    route: []align(4) const u8,
    mix: []align(4) const u8,
    act: []align(4) const u8,
};

pub const Experts = struct {
    a: std.mem.Allocator,
    b: *Storage,
    source: tfp6.Provider,
    packed_ops: op.Ops,
    route: vk.dispatch.Pipeline,
    mix: vk.dispatch.Pipeline,
    act: vk.dispatch.Pipeline,
    scratch: [scratch_bytes.len]vk.Buffer,

    pub fn init(a: std.mem.Allocator, io: std.Io, b: *Storage, dir: []const u8, room: u64, images: Shaders) !Experts {
        if (room < device_bytes) return error.VulkanTfq6NoRoom;
        var source = try tfp6.Provider.init(a, io, b.dev, b.commands, b.staging, dir, room - device_bytes, 1, b.timeout_ns);
        errdefer source.deinit();
        var pack = try op.Ops.init(b.dev, images.tfq6);
        errdefer pack.deinit();
        var route = try pipeline(b.dev, images.route, 32, .{ .bindings = 3, .push_bytes = @sizeOf(Route), .writes = 0b110 });
        errdefer route.deinit();
        var mix = try pipeline(b.dev, images.mix, 128, .{ .bindings = 5, .push_bytes = @sizeOf(Mix), .writes = 1 << 4 });
        errdefer mix.deinit();
        var act = try pipeline(b.dev, images.act, 128, .{ .bindings = 3, .push_bytes = @sizeOf(Act), .writes = 1 << 2 });
        errdefer act.deinit();
        var scratch: [scratch_bytes.len]vk.Buffer = undefined;
        var held: usize = 0;
        errdefer for (scratch[0..held]) |*buffer| buffer.deinit();
        for (&scratch, scratch_bytes) |*buffer, n| {
            buffer.* = try b.allocate(n);
            held += 1;
        }
        return .{ .a = a, .b = b, .source = source, .packed_ops = pack, .route = route, .mix = mix, .act = act, .scratch = scratch };
    }

    fn pipeline(d: *const vk.Device, code: []align(4) const u8, size: u32, spec: vk.dispatch.Layout) !vk.dispatch.Pipeline {
        const local = try vk.dispatch.localSize(code);
        if (local[0] != size or local[1] != 1 or local[2] != 1) return error.BadWorkgroup;
        return vk.dispatch.Pipeline.init(d, code, spec);
    }

    pub fn deinitDrained(e: *Experts) void {
        for (&e.scratch) |*b| b.deinit();
        e.act.deinit();
        e.mix.deinit();
        e.route.deinit();
        e.packed_ops.deinit();
        e.source.deinit();
    }

    fn layer(e: *const Experts, i: usize) !*const tfp6.Layer {
        if (i >= e.source.owned.len) return error.VulkanTfq6LayerOutOfRange;
        return &e.source.owned[i];
    }

    fn product(e: *Experts, l: *const tfp6.Layer, desc: tfp6.Descriptor, x: op.Region, y: op.Region, output_kind: op.Kind, rows: u32) !void {
        const q: op.Region = .{ .buffer = &e.scratch[0] };
        const scale: op.Region = .{ .buffer = &e.scratch[1] };
        try vk.orExit(e.packed_ops.prepare(e.b.commands, desc.prepare(rows, desc.k), .{
            .input = x,
            .su = if (desc.su_offset) |offset| l.region(offset) else null,
            .quant = q,
            .scales = scale,
        }, .bf16, e.b.timeout_ns));
        try vk.orExit(e.packed_ops.project(e.b.commands, desc.project(rows, desc.n), .{
            .weights = l.region(desc.weight_offset),
            .weight_scales = l.region(desc.scale_offset),
            .sv = if (desc.sv_offset) |offset| l.region(offset) else null,
            .quant = q,
            .quant_scales = scale,
            .output = y,
        }, output_kind, e.b.timeout_ns));
    }

    /// Runs count contiguous member rows through one expert's gate/up/act/down chain.
    fn one(e: *Experts, l: *const tfp6.Layer, expert: usize, x: op.Region, act: op.Region, y: op.Region, count: u32) !void {
        const gate: op.Region = .{ .buffer = &e.scratch[2] };
        const up: op.Region = .{ .buffer = &e.scratch[3] };
        const n = count * intermediate;
        try e.product(l, try l.descriptor(expert, .gate), x, gate, .f32, count);
        try e.product(l, try l.descriptor(expert, .up), x, up, .f32, count);
        const g = try gate.bind(e.b.dev, n, 4);
        const u = try up.bind(e.b.dev, n, 4);
        const a = try act.bind(e.b.dev, n, 2);
        const p: Act = .{ .count = n, .gate = g.element_offset, .up = u.element_offset, .output = a.element_offset };
        try e.act.bind(&.{ g.binding, u.binding, a.binding });
        try vk.orExit(e.act.run(e.b.commands, std.mem.asBytes(&p), .{ n / 128, 1, 1 }, e.b.timeout_ns));
        try e.product(l, try l.descriptor(expert, .down), act, y, .bf16, count);
    }

    fn shape(t: Tensor, rows: usize, width: usize, kind: @import("arena.zig").Kind) !u32 {
        if (t.rows != rows or t.width != width or t.kind != kind) return error.Qwen4RouterShape;
        return t.allocatedElements(t.buffer.len);
    }

    fn region(t: *const Tensor, instance: usize, width: usize) op.Region {
        return .{ .buffer = &t.buffer, .byte_offset = t.offset + instance * width * t.kind.bytes() };
    }

    pub fn sharedExpertForward(e: *Experts, i: usize, x: Tensor, acts: Tensor, y: Tensor) !void {
        const l = try e.layer(i);
        if (x.rows == 0) return;
        _ = try shape(x, x.rows, hidden, .bf16);
        _ = try shape(acts, x.rows, intermediate, .bf16);
        _ = try shape(y, x.rows, hidden, .bf16);
        try e.one(l, tfp6.Provider.shared_expert, region(&x, 0, 0), region(&acts, 0, 0), region(&y, 0, 0), @intCast(x.rows));
    }

    /// A bounded host ID copy selects each expert's descriptor window after on-device routing.
    pub fn expertsForward(e: *Experts, i: usize, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, down: Tensor, y: Tensor) !void {
        const l = try e.layer(i);
        if (x.rows == 0 or x.rows > 128) return error.Qwen4RouterShape;
        const rows: u32 = @intCast(x.rows);
        _ = try shape(x, rows, hidden, .bf16);
        _ = try shape(acts, rows, top * intermediate, .bf16);
        const lg = try region(&logits, 0, 0).bind(e.b.dev, try shape(logits, rows, experts, .bf16), 2);
        const ids = try region(&picks, 0, 0).bind(e.b.dev, try shape(picks, rows, top, .i32), 4);
        const w = try region(&weights, 0, 0).bind(e.b.dev, try shape(weights, rows, top, .bf16), 2);
        const d = try region(&down, 0, 0).bind(e.b.dev, try shape(down, rows, top * hidden, .bf16), 2);
        const s = try region(&shared, 0, 0).bind(e.b.dev, try shape(shared, rows, hidden, .bf16), 2);
        const g = try region(&shared_gate, 0, 0).bind(e.b.dev, try shape(shared_gate, rows, 1, .bf16), 2);
        const out = try region(&y, 0, 0).bind(e.b.dev, try shape(y, rows, hidden, .bf16), 2);
        const route: Route = .{ .rows = rows, .experts = experts, .logits = lg.element_offset, .picks = ids.element_offset, .weights = w.element_offset };
        // Validate final aliasing before recording the first command.
        try e.mix.bind(&.{ d.binding, w.binding, s.binding, g.binding, out.binding });
        try e.route.bind(&.{ lg.binding, ids.binding, w.binding });
        try vk.orExit(e.route.run(e.b.commands, std.mem.asBytes(&route), .{ (rows + 31) / 32, 1, 1 }, e.b.timeout_ns));
        const host_ids = try e.a.alloc(i32, @as(usize, rows) * top);
        defer e.a.free(host_ids);
        try vk.orExit(vk.download(e.b.commands, picks.buffer, picks.offset, e.b.staging, std.mem.sliceAsBytes(host_ids), e.b.timeout_ns));
        for (host_ids) |id| if (id < 0 or id >= experts) return error.Qwen4RouterExpertId;
        const order = try e.a.alloc(u32, host_ids.len);
        defer e.a.free(order);
        var starts: [experts + 1]u32 = undefined;
        group(host_ids, order, &starts);
        const x_gather: op.Region = .{ .buffer = &e.scratch[4] };
        const act_gather: op.Region = .{ .buffer = &e.scratch[5] };
        const y_gather: op.Region = .{ .buffer = &e.scratch[6] };
        for (0..experts) |ex| {
            const run = order[starts[ex]..starts[ex + 1]];
            if (run.len == 0) continue;
            if (run.len == 1) {
                const slot = run[0];
                try e.one(l, ex, region(&x, slot / top, hidden), region(&acts, slot, intermediate), region(&down, slot, hidden), 1);
                continue;
            }
            for (run, 0..) |slot, m| {
                try vk.orExit(vk.commands.copyInBatch(e.b.commands, e.scratch[4], m * hidden * 2, x.buffer, x.offset + @as(u64, slot) / top * hidden * 2, hidden * 2));
            }
            try e.one(l, ex, x_gather, act_gather, y_gather, @intCast(run.len));
            for (run, 0..) |slot, m| {
                try vk.orExit(vk.commands.copyInBatch(e.b.commands, down.buffer, down.offset + @as(u64, slot) * hidden * 2, e.scratch[6], m * hidden * 2, hidden * 2));
                try vk.orExit(vk.commands.copyInBatch(e.b.commands, acts.buffer, acts.offset + @as(u64, slot) * intermediate * 2, e.scratch[5], m * intermediate * 2, intermediate * 2));
            }
        }
        const mix: Mix = .{
            .rows = rows,
            .width = hidden,
            .down = d.element_offset,
            .weights = w.element_offset,
            .shared = s.element_offset,
            .gate = g.element_offset,
            .output = out.element_offset,
        };
        try vk.orExit(e.mix.run(e.b.commands, std.mem.asBytes(&mix), .{ hidden / 128, rows, 1 }, e.b.timeout_ns));
    }
};

/// Counting-sorts pick slots by expert so each picked expert launches once; order then
/// holds the slots of each group contiguously starting at `starts[expert]`.
fn group(host_ids: []const i32, order: []u32, starts: *[experts + 1]u32) void {
    var counts: [experts]u32 = @splat(0);
    for (host_ids) |id| counts[@intCast(id)] += 1;
    starts[0] = 0;
    for (0..experts) |ex| starts[ex + 1] = starts[ex] + counts[ex];
    var fill = starts[0..experts].*;
    for (host_ids, 0..) |id, slot| {
        const ex: usize = @intCast(id);
        order[fill[ex]] = @intCast(slot);
        fill[ex] += 1;
    }
}

test "group keeps slot order inside each expert's run" {
    const t = std.testing;
    const ids = [_]i32{ 7, 3, 7, 3, 9, 7, 1, 3 };
    var order: [ids.len]u32 = undefined;
    var starts: [experts + 1]u32 = undefined;
    group(&ids, &order, &starts);
    try t.expectEqual(@as(u32, 0), starts[0]);
    try t.expectEqual(@as(u32, 0), starts[1]);
    try t.expectEqual(@as(u32, 1), starts[2]);
    try t.expectEqual(@as(u32, 1), starts[3]);
    try t.expectEqual(@as(u32, 4), starts[4]);
    try t.expectEqual(@as(u32, 7), starts[8]);
    try t.expectEqual(@as(u32, 7), starts[9]);
    try t.expectEqual(@as(u32, 8), starts[10]);
    try t.expectEqual(@as(u32, 8), starts[experts]);
    try t.expectEqualSlices(u32, &.{ 6, 1, 3, 7, 0, 2, 5, 4 }, &order);
}
