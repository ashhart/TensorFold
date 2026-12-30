//! tf_hy4_expert_tiles against an integer oracle: a window's slots by expert, its six tile lists and their launches.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");
const h = @import("metal_hy4.zig");

const c = contract.spec;
const g = contract.gates;
const fl = h.fl;
const ours = h.hy.metal_exl3_experts;
const Descriptor = @import("tensorfold").exl3_projection.ExpertDescriptor;
const function = "tf_hy4_expert_tiles";
const base = "metal hy4 expert_tiles " ++ function;
const inner = 1536;
const hidden = 3072;

pub const Fault = struct { label: []const u8, what: []const u8, edit: fl.Edit };
pub const fault: Fault = .{ .label = "tall", .what = "a tile led every 32 rows of an expert, not every 16", .edit = .{ .kernel = function, .from = "(before & 15u) == 0u", .to = "(before & 31u) == 0u" } };

/// A plan as metal_exl3_experts.zig lays it out; what no slot, tile or launch takes stays 0xff.
const Plan = extern struct { order: [ours.most_slots]u32, tiles: [ours.lists][ours.most_slots]ours.Tile, launches: [ours.lists][2][3]u32 };

fn plan(picks: []const u32, gate_up: []const Descriptor, down: []const Descriptor) Plan {
    var out: Plan = undefined;
    @memset(std.mem.asBytes(&out), 0xff);
    const experts = down.len;
    var used: [ours.lists]u32 = @splat(0);
    var order: u32 = 0;
    var tiles: u32 = 0;
    for (0..experts) |id| {
        const start = order;
        for (picks, 0..) |p, slot| if (p == id) {
            out.order[order] = @intCast(slot);
            order += 1;
        };
        var first = start;
        while (first < order) : (first += 16) {
            for (0..3) |side| {
                const halves = if (side == 2) down[id].halves else gate_up[side * experts + id].halves;
                const wide: usize = switch (halves) {
                    5 => 0,
                    6 => 1,
                    else => 2,
                };
                const l = side * 3 + wide;
                out.tiles[l][used[l]] = .{ .expert_id = @intCast(id), .slot_start = first, .tile_rows = @min(16, order - first), .x_rot_tile_idx = tiles + @as(u32, if (side == 1) ours.most_slots else 0) };
                used[l] += 1;
            }
            tiles += 1;
        }
    }
    for (&out.launches, used, 0..) |*l, n, i| {
        const k: u32 = if (i < 6) hidden else inner;
        l.* = .{ .{ k / 128, n * 4, 1 }, .{ (hidden + inner - k) / 128, n, 1 } };
    }
    return out;
}

/// The tiles sit in slot order and the oracle's in expert order: the same tiles, so each list is compared sorted.
fn sorted(p: *Plan) void {
    for (&p.tiles, p.launches) |*l, n| std.mem.sort(ours.Tile, l[0..@min(n[1][1], l.len)], {}, struct {
        fn less(_: void, x: ours.Tile, y: ours.Tile) bool {
            return x.slot_start < y.slot_start;
        }
    }.less);
}

pub const Tiles = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    control: bool,
    label: [192]u8 = undefined,
    name: []const u8 = "",
    shape: c.Shape = undefined,
    ins: [3]rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    want: Plan = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, control: bool) !Tiles {
        const text = try fl.edited(a, sources.hy4_flash_expert_tiles, if (control) fault.edit else null);
        defer a.free(text);
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .control = control, .pipe = try @import("metal_hy4_route.zig").compile(device, text, function) };
    }
    pub fn deinit(t: *Tiles) void {
        t.rig.deinit();
        t.pipe.deinit();
    }
    pub fn kernel(t: *Tiles) g.Kernel {
        t.name = fl.named(base, if (t.control) fault.what else null, &t.label);
        return .{
            .spec = .{
                .name = t.name,
                .accum = .none,
                .depth = fl.noSums,
                .out = .raw,
                .nan = .{ .stated = "integer routes only: a pick past the experts takes no tile, and bytes no tile takes stay" },
                .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{}, .{} },
                // slots: DFly2's window, one token, a whole launch; k: how many experts they fall on
                .served = &.{ .{ .rows = 96, .n = 512, .k = 60 }, .{ .rows = 16, .n = 512, .k = 512 }, .{ .rows = 384, .n = 512, .k = 9 }, .{ .rows = 384, .n = 512, .k = 512 } },
            },
            .ctx = t,
            .vt = &vt,
            .control = if (t.control) .shapes else null,
        };
    }
    const vt = g.hooks(Tiles);

    pub fn prepare(t: *Tiles, s: c.Shape, _: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > ours.most_slots or s.k == 0 or s.k > s.n) return false;
        t.rig.reset();
        t.shape = s;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const all = try t.a.alloc(Descriptor, 3 * s.n);
        defer t.a.free(all);
        @memset(std.mem.sliceAsBytes(all), 0);
        const widths = [3]u32{ 5, 6, 8 };
        for (all) |*d| d.halves = widths[rng.uintLessThan(usize, 3)];
        const picks = try t.a.alloc(u32, s.rows);
        defer t.a.free(picks);
        for (picks, 0..) |*p, i| p.* = if (i % 41 == 40) @intCast(s.n + i) else @intCast(s.n - 1 - rng.uintLessThan(usize, s.k));
        t.want = plan(picks, all[0 .. 2 * s.n], all[2 * s.n ..]);
        sorted(&t.want);
        t.ins = .{ try t.rig.input(std.mem.sliceAsBytes(picks)), try t.rig.input(std.mem.sliceAsBytes(all[0 .. 2 * s.n])), try t.rig.input(std.mem.sliceAsBytes(all[2 * s.n ..])) };
        t.out = try t.rig.output(@sizeOf(Plan));
        return true;
    }

    pub fn run(t: *Tiles) !void {
        @memset(t.rig.bytes(t.out, @sizeOf(Plan)), 0xff);
        const p = t.rig.begin();
        const e = p.e;
        e.setPipeline(t.pipe);
        for (t.ins, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        for ([_]usize{ 0, @offsetOf(Plan, "tiles"), @offsetOf(Plan, "launches") }, 3..) |off, i| e.setBuffer(t.out.buf, t.out.off + off, i);
        e.setValue([4]u32{ @intCast(t.shape.rows), @intCast(t.shape.n), inner / 128, hidden / 128 }, 6);
        // metal_exl3_experts.zig's encoder: one group, a thread a slot
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(ours.most_slots, 1, 1));
        try t.rig.finish(p);
    }

    pub fn count(_: *Tiles) usize {
        return @sizeOf(Plan);
    }
    pub fn reference(_: *Tiles, _: []f64, _: []f64) !void {
        return error.CheckedByItsOwnRule;
    }

    pub fn check(t: *Tiles, _: g.Gate) !?[]const u8 {
        var got: Plan = undefined;
        @memcpy(std.mem.asBytes(&got), t.rig.bytes(t.out, @sizeOf(Plan)));
        sorted(&got);
        // a tile's rotated rows only need a place of their own
        var seen: [2 * ours.most_slots]bool = @splat(false);
        for (&got.tiles, &t.want.tiles, t.want.launches, 0..) |*l, *w, n, side| for (l[0..n[1][1]], w[0..n[1][1]]) |*x, y| {
            const half = @as(usize, if (side / 3 == 1) ours.most_slots else 0);
            if (x.x_rot_tile_idx < half or x.x_rot_tile_idx >= half + t.shape.rows) return "a tile's rotated rows fall outside its projection's place";
            if (side < 6) {
                if (seen[x.x_rot_tile_idx]) return "two tiles of one pass share their rotated rows";
                seen[x.x_rot_tile_idx] = true;
            }
            x.x_rot_tile_idx = y.x_rot_tile_idx;
        };
        return if (std.mem.eql(u8, std.mem.asBytes(&got), std.mem.asBytes(&t.want))) null else "the plan differs from the integer oracle in its order, tiles, launches or untouched bytes";
    }
};

pub fn collect(list: *fl.List(Tiles), a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    if (!fl.wanted(only, base)) return;
    for ([_]bool{ false, true }) |control| try list.add(a, kernels, try Tiles.init(a, device, queue, control));
}

/// Gate 5's text for this kernel's launches, or null for another's.
pub fn limitsText(a: std.mem.Allocator, name: []const u8) !?fl.Texts {
    if (!std.mem.startsWith(u8, name, "hy4 expert_tiles ")) return null;
    const text = try fl.edited(a, sources.hy4_flash_expert_tiles, if (std.mem.indexOf(u8, name, " " ++ fault.label ++ " ") != null) fault.edit else null);
    return .{ .here = text, .pre_m5 = text };
}
