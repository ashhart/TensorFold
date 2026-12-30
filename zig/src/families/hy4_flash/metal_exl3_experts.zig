//! Hy4-flash's routed experts over EXL3 trellises on Metal, each matrix at its own width.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const fast = @import("../../core/exl3_fast.zig");
const x3 = @import("../../core/exl3_projection.zig");
const units = @import("../../core/exl3_tensorops_moe.zig");
const exl3 = @import("exl3_weights.zig");

const View = x3.View;
/// ExpertDescriptor.codebook of the mul1 book, the one these checkpoints use.
const mul1 = 2;

/// Gate and up share one table: expert e's gate at e, its up at `count` + e.
pub const Weights = struct {
    gate_up: mtl.Buffer,
    down: mtl.Buffer,
    /// What the tables point at: one trellis buffer and one scale buffer a layer.
    held: [2]mtl.Buffer,
    count: u32,
    /// Every matrix is 2.5, 3 or 4 bits, so the tensor units take each pass, a reply's rows in a prompt's tiles.
    tiled: bool = false,
    /// Each expert's gate and up share a width, so they share a prompt's plan.
    paired: bool = false,

    pub fn upload(owner: anytype, list: []const exl3.Expert) !Weights {
        if (list.len == 0 or list.len > 512) return error.BadHy4ExpertShape;
        var trellis: usize = 0;
        var scales: usize = 0;
        for (list) |e| for ([_]exl3.Projection{ e.gate, e.up, e.down }) |p| {
            trellis += std.mem.alignForward(usize, p.parts.trellis.bytes.len, 16);
            scales += p.parts.suh.bytes.len + p.parts.svh.bytes.len;
        };
        const entry = @sizeOf(x3.ExpertDescriptor);
        var out: Weights = .{
            .gate_up = try owner.alloc(2 * list.len * entry),
            .down = try owner.alloc(list.len * entry),
            .held = .{ try owner.alloc(trellis), try owner.alloc(scales) },
            .count = @intCast(list.len),
        };
        var at: [2]usize = .{ 0, 0 };
        const pairs = out.gate_up.slice(x3.ExpertDescriptor, 2 * list.len);
        for (list, 0..) |e, i| {
            pairs[i] = try out.place(e.gate, &at);
            pairs[list.len + i] = try out.place(e.up, &at);
            out.down.slice(x3.ExpertDescriptor, list.len)[i] = try out.place(e.down, &at);
        }
        out.tiled = for (out.gate_up.slice(x3.ExpertDescriptor, 2 * list.len)) |d| {
            if (!narrow(d)) break false;
        } else for (out.down.slice(x3.ExpertDescriptor, list.len)) |d| {
            if (!narrow(d)) break false;
        } else true;
        out.paired = units.sameHalves(out.gates(), out.ups(), out.count);
        return out;
    }

    fn narrow(d: x3.ExpertDescriptor) bool {
        return (d.halves == 5 or d.halves == 6 or d.halves == 8) and d.codebook == mul1 and
            d.trellis % 4 == 0 and d.tile_k_stride % 4 == 0 and d.tile_n_stride % 4 == 0;
    }

    fn gates(w: Weights) View {
        return .{ .buffer = w.gate_up };
    }

    fn ups(w: Weights) View {
        return .{ .buffer = w.gate_up, .offset = @as(usize, w.count) * @sizeOf(x3.ExpertDescriptor) };
    }

    fn place(w: Weights, p: exl3.Projection, at: *[2]usize) !x3.ExpertDescriptor {
        const trellis = copy(w.held[0], &at[0], p.parts.trellis.bytes);
        at[0] = std.mem.alignForward(usize, at[0], 16);
        return x3.descriptor(.{
            .trellis = trellis,
            .suh = copy(w.held[1], &at[1], p.parts.suh.bytes),
            .svh = copy(w.held[1], &at[1], p.parts.svh.bytes),
            .k = p.geometry.k(),
            .n = p.geometry.n(),
            .width = .{ .halves = @intCast(p.geometry.k2()) },
            .codebook = .mul1,
        });
    }
};

fn copy(b: mtl.Buffer, at: *usize, bytes: []const u8) View {
    @memcpy(b.contents()[at.*..][0..bytes.len], bytes);
    defer at.* += bytes.len;
    return .{ .buffer = b, .offset = at.* };
}

/// Token rows one launch takes, which bounds the scratch a prompt needs.
fn windowRows(picks: u32) u32 {
    return 384 / picks;
}

/// Rows from here on take the prompt's plan; fewer take the small one (expert_tiles.metal).
pub const prompt_rows: u32 = 64;
/// Rows of an expert a tile takes, the same at every pass: another height adds its sums in another order.
const tile: u32 = 16;

/// A drafted row must equal its plain one, so no launch shares work between rows; 32 columns a group is the quickest.
const alone: fast.encode.Options = .{ .direct = true, .force_moe128 = false };

pub const Scratch = struct {
    work: mtl.Buffer,
    /// A window's expert and source row for every gate, then every up.
    ids: mtl.Buffer,
    from: mtl.Buffer,
    pairs: mtl.Buffer,
    /// A window's slots by expert, its tiles, then their launches.
    plan: mtl.Buffer,

    pub fn init(owner: anytype, rows: u32, picks: u32, width: u32, inner: u32) !Scratch {
        if (picks == 0 or picks > 32 or rows == 0) return error.BadHy4ExpertRows;
        const slots = @as(usize, @min(rows, windowRows(picks))) * picks;
        const whole = if (rows < prompt_rows) slots else @as(usize, rows) * picks; // a grouped prompt goes at once
        return .{
            .work = try owner.alloc(try fast.moeScratchBytes(width, inner, slots)),
            .ids = try owner.alloc(2 * slots * 4),
            .from = try owner.alloc(2 * slots * 4),
            .pairs = try owner.alloc(2 * whole * inner * 2),
            .plan = try owner.alloc(launches_at + lists * 6 * 4),
        };
    }
};

/// expert_tiles.metal's lists: gate, up and down, each at 2.5, 3 and 4 bits.
pub const lists = 9;
pub const most_slots = 384;
pub const Tile = units.Tile;
const tiles_at = most_slots * 4;
const list_bytes = most_slots * @sizeOf(Tile);
const launches_at = tiles_at + lists * list_bytes;

pub const Call = struct { rows: u32, picks: u32, width: u32, inner: u32, limit: f32 };

/// The tensor units' tiles, and the down projection's at 2.5, 3 and 4 bits: output stays fp32 until the sum.
pub const Tensors = struct {
    pub const core_buckets = [3]usize{ 5, 1, 2 }; // h5, h6, h8 in exl3_tensorops_moe.halves_list
    core: units.Pipelines,
    down: [3]mtl.Pipeline,

    pub fn load(device: mtl.Device) !Tensors {
        var core = try units.Pipelines.load(device);
        errdefer core.deinit();
        var h5 = try mtl.Pipeline.init(device, core.lib, "tf_exl3_to_moe_h5_bm16_f32", false);
        errdefer h5.deinit();
        var h6 = try mtl.Pipeline.init(device, core.lib, "tf_exl3_to_moe_h6_bm16_f32", false);
        errdefer h6.deinit();
        return .{ .core = core, .down = .{ h5, h6, try mtl.Pipeline.init(device, core.lib, "tf_exl3_to_moe_h8_bm16_f32", false) } };
    }

    pub fn deinit(self: *Tensors) void {
        for (self.down) |p| p.deinit();
        self.core.deinit();
    }

    /// One list of tiles through its kernel, into the side's output.
    pub fn product(u: *const Tensors, e: mtl.ComputeEncoder, side: Side, wide: usize, l: Listed) void {
        e.setPipeline(if (side.down) u.down[wide] else u.core.gemm[core_buckets[wide]][0]);
        for ([_]View{ side.experts, l.tiles, l.order, .{ .buffer = u.core.x_rot }, side.y }, 0..) |b, i| e.setBuffer(b.buffer, b.offset, i);
        e.setValue(units.GemmArgs{ .k = side.k, .n = side.n, .y_stride = side.n, .x_rot_rows = units.max_tiles * 32 }, 5);
        e.dispatchIndirect(l.launches.buffer, l.launches.offset, mtl.Size.of(128, 1, 1));
    }
};

/// A list of tiles, the slots they index and the launch that covers it.
pub const Listed = struct { tiles: View, order: View, launches: View };

/// One projection of a pass; down reads a slot's activations and writes fp32, the others a row's input and bf16.
pub const Side = struct { list: usize, experts: View, x: View, y: View, k: u32, n: u32, down: bool = false };

pub const Kernels = struct {
    fast: fast.Pipelines,
    act: mtl.Pipeline,
    units: ?Tensors,
    tiles: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Kernels {
        var pipes = try fast.Pipelines.load(device);
        errdefer pipes.deinit();
        const lib = try mtl.Library.fromSource(device, sources.hy4_flash_affine_experts, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var act = try mtl.Pipeline.init(device, lib, "tf_hy4_clipped_swiglu", false);
        errdefer act.deinit();
        const planning = try mtl.Library.fromSource(device, sources.hy4_flash_expert_tiles, mtl.CompileOptions.mlx());
        defer planning.deinit();
        var tiles = try mtl.Pipeline.init(device, planning, "tf_hy4_expert_tiles", false);
        errdefer tiles.deinit();
        return .{ .fast = pipes, .act = act, .tiles = tiles, .units = if (device.tensorUnits()) try Tensors.load(device) else null };
    }

    pub fn deinit(self: *Kernels) void {
        self.fast.deinit();
        self.act.deinit();
        self.tiles.deinit();
        if (self.units) |*u| u.deinit();
    }

    /// x [rows][width] bf16 and picks [rows][picks] into out [rows * picks][width] fp32; ends on a barrier.
    pub fn run(self: *const Kernels, e: mtl.ComputeEncoder, w: Weights, s: Scratch, x: View, picks: View, act: View, out: View, c: Call) !void {
        for (w.held) |b| e.useResource(b, mtl.ResourceUsage.read);
        const tensors = if (self.units) |*u| (if (w.tiled) u else null) else null;
        if (tensors) |u| if (c.rows >= prompt_rows and c.rows * c.picks <= units.max_slots)
            return self.prompt(u, e, w, s, .{ .x = x, .picks = picks, .act = act, .out = out }, c);
        const step = windowRows(c.picks);
        var row: u32 = 0;
        while (row < c.rows) : (row += step) {
            const first = @as(usize, row) * c.picks;
            const v: Views = .{
                .x = past(x, @as(usize, row) * c.width * 2),
                .picks = past(picks, first * 4),
                .act = past(act, first * c.inner * 2),
                .out = past(out, first * c.width * 4),
            };
            const rows = @min(step, c.rows - row);
            if (tensors) |u| self.small(u, e, w, s, v, c, rows) else try self.window(e, w, s, v, c, rows);
        }
    }

    const Views = struct { x: View, picks: View, act: View, out: View };

    fn all(w: Weights, s: Scratch, v: Views, slots: usize, c: Call) [3]Side {
        const gates: View = .{ .buffer = s.pairs };
        return .{
            .{ .list = 0, .experts = w.gates(), .x = v.x, .y = gates, .k = c.width, .n = c.inner },
            .{ .list = 3, .experts = w.ups(), .x = v.x, .y = past(gates, slots * c.inner * 2), .k = c.width, .n = c.inner },
            .{ .list = 6, .experts = .{ .buffer = w.down }, .x = v.act, .y = v.out, .k = c.inner, .n = c.width, .down = true },
        };
    }

    /// A prompt chunk in one launch: each expert decodes once for every 16 of its rows.
    fn prompt(self: *const Kernels, u: *const Tensors, e: mtl.ComputeEncoder, w: Weights, s: Scratch, v: Views, c: Call) void {
        const slots = c.rows * c.picks;
        const sides = all(w, s, v, slots, c);
        for (sides, 0..) |side, i| {
            if (i == 2) self.activate(e, sides[0].y, sides[1].y, v.act, slots, c);
            if (i != 1 or !w.paired) units.encodePlan(&u.core, e, side.experts, v.picks, slots, w.count, side.k, side.n, tile);
            units.encodeRot(&u.core, e, side.x, side.experts, c.picks, side.k, side.k, @intFromBool(side.down), tile);
            e.barrier();
            for (Tensors.core_buckets, 0..) |bucket, wide| u.product(e, side, wide, .{ .tiles = units.bucketView(&u.core, 0, bucket), .order = units.orderView(&u.core), .launches = .{ .buffer = u.core.plan_buf, .offset = units.bucketIndOffset(0, bucket) } });
            e.barrier();
        }
    }

    /// A reply's rows through the prompt's tiles, planned for a few hundred slots at most.
    fn small(self: *const Kernels, u: *const Tensors, e: mtl.ComputeEncoder, w: Weights, s: Scratch, v: Views, c: Call, rows: u32) void {
        const slots = @as(usize, rows) * c.picks;
        const plan: View = .{ .buffer = s.plan };
        e.setPipeline(self.tiles);
        for ([_]View{ v.picks, w.gates(), .{ .buffer = w.down }, plan, past(plan, tiles_at), past(plan, launches_at) }, 0..) |b, i| e.setBuffer(b.buffer, b.offset, i);
        e.setValue([4]u32{ @intCast(slots), w.count, c.inner / 128, c.width / 128 }, 6);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(most_slots, 1, 1));
        e.barrier();
        const sides = all(w, s, v, slots, c);
        tiled(u, e, plan, sides[0..2], c.picks);
        self.activate(e, sides[0].y, sides[1].y, v.act, slots, c);
        tiled(u, e, plan, sides[2..], c.picks);
    }

    fn tiled(u: *const Tensors, e: mtl.ComputeEncoder, plan: View, sides: []const Side, picks: u32) void {
        for ([_]bool{ true, false }) |rotate| {
            for (sides) |side| for (0..3) |wide| {
                const l = side.list + wide;
                const at = past(plan, launches_at + l * 24);
                const listed: Listed = .{ .tiles = past(plan, tiles_at + l * list_bytes), .order = plan, .launches = past(at, 12) };
                if (!rotate) {
                    u.product(e, side, wide, listed);
                    continue;
                }
                e.setPipeline(u.core.rot_in);
                for ([_]View{ side.x, side.experts, listed.tiles, plan, .{ .buffer = u.core.x_rot } }, 0..) |b, i| e.setBuffer(b.buffer, b.offset, i);
                e.setValue(units.RotArgs{ .slots = 0, .picks = picks, .per_slot_x = @intFromBool(side.down), .k = side.k, .x_stride = side.k, .tile_m = tile, .pad = 0 }, 5);
                e.dispatchIndirect(at.buffer, at.offset, mtl.Size.of(128, 1, 1));
            };
            e.barrier();
        }
    }

    fn activate(self: *const Kernels, e: mtl.ComputeEncoder, gate: View, up: View, act: View, slots: usize, c: Call) void {
        e.setPipeline(self.act);
        e.setBuffer(gate.buffer, gate.offset, 0);
        e.setBuffer(up.buffer, up.offset, 1);
        e.setBuffer(act.buffer, act.offset, 2);
        e.setValue(c.limit, 3);
        e.dispatchThreads(mtl.Size.of(slots * c.inner, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
    }

    fn window(self: *const Kernels, e: mtl.ComputeEncoder, w: Weights, s: Scratch, v: Views, c: Call, rows: u32) !void {
        const slots = @as(usize, rows) * c.picks;
        const work: View = .{ .buffer = s.work };
        const ids: View = .{ .buffer = s.ids };
        const from: View = .{ .buffer = s.from };
        fast.encode.encodeGateUpRoutes(&self.fast, e, v.picks, ids, from, .{ .rows = rows, .picks = c.picks, .experts = w.count });
        try fast.encode.encodeIndexed(&self.fast, e, .{ .descriptors = .{ .buffer = w.gate_up }, .count = 2 * @as(usize, w.count), .k = c.width, .n = c.inner }, v.x, .{ .buffer = s.pairs }, work, .{
            .count = 2 * slots,
            .x_stride = c.width,
            .y_stride = c.inner,
            .input_ids = from,
            .input_rows = rows,
            .routes = .{ .ids = ids },
        }, alone);
        self.activate(e, .{ .buffer = s.pairs }, .{ .buffer = s.pairs, .offset = slots * c.inner * 2 }, v.act, slots, c);
        try fast.encode.encodeIndexed(&self.fast, e, .{ .descriptors = .{ .buffer = w.down }, .count = w.count, .k = c.inner, .n = c.width }, v.act, v.out, work, .{
            .count = slots,
            .x_stride = c.inner,
            .y_stride = c.width,
            .output = .f32,
            .routes = .{ .ids = v.picks },
        }, alone);
    }
};

fn past(v: View, bytes: usize) View {
    return .{ .buffer = v.buffer, .offset = v.offset + bytes };
}
