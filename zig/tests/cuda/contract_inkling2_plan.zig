//! Mini's expert plan (tf_ink2moe_plan, one warp) under the contract: the bytes of the one-thread loop it replaces.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ink = @import("inkling2");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const mo = ink.modelopt;

/// How picks spread over the experts: Mini's random top-k, nine busy experts, one expert, or ids out of range.
pub const Load = enum { uniform, skewed, one, holes };

fn noSums(_: c.Shape) usize {
    return 0;
}

/// rows, n = experts, k = slots; Mini is 128 x 8. 8,192 rows and 512 experts are past what run() admits.
pub fn spec(load: Load, control: bool) c.Spec {
    const served = &[_]c.Shape{
        .{ .rows = 1, .n = 128, .k = 8 },    .{ .rows = 2, .n = 128, .k = 8 },    .{ .rows = 3, .n = 128, .k = 8 },
        .{ .rows = 4, .n = 128, .k = 8 },    .{ .rows = 7, .n = 128, .k = 8 },    .{ .rows = 8, .n = 128, .k = 8 },
        .{ .rows = 13, .n = 128, .k = 8 },   .{ .rows = 16, .n = 128, .k = 8 },   .{ .rows = 17, .n = 128, .k = 8 },
        .{ .rows = 31, .n = 128, .k = 8 },   .{ .rows = 32, .n = 128, .k = 8 },   .{ .rows = 33, .n = 128, .k = 8 },
        .{ .rows = 64, .n = 128, .k = 8 },   .{ .rows = 65, .n = 128, .k = 8 },   .{ .rows = 127, .n = 128, .k = 8 },
        .{ .rows = 128, .n = 128, .k = 8 },  .{ .rows = 129, .n = 128, .k = 8 },  .{ .rows = 257, .n = 128, .k = 8 },
        .{ .rows = 512, .n = 128, .k = 8 },  .{ .rows = 1025, .n = 128, .k = 8 }, .{ .rows = 2048, .n = 128, .k = 8 },
        .{ .rows = 8192, .n = 128, .k = 8 }, .{ .rows = 5, .n = 1, .k = 1 },      .{ .rows = 9, .n = 33, .k = 4 },
        .{ .rows = 300, .n = 512, .k = 32 }, .{ .rows = 2048, .n = 512, .k = 8 },
    };
    const names = [_][]const u8{
        "inkling2 Mini expert plan (one warp), uniform picks: items, item count, members",
        "inkling2 Mini expert plan (one warp), picks on nine experts: items, item count, members",
        "inkling2 Mini expert plan (one warp), every pick one expert: items, item count, members",
        "inkling2 Mini expert plan (one warp), an eighth of the ids out of range: items, item count, members",
    };
    return .{
        .name = if (control) "control: inkling2 Mini expert plan held to members in descending pair order" else names[@backingInt(load)],
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .replaces = "tf_ink2moe_plan's one-thread loop (experts ascending, pairs ascending in one, tiles of 16 or 64)",
        .nan = .{ .stated = "integer expert IDs: no float input; the nonfinite fill puts an eighth of the ids out of range" },
        .served = served,
    };
}

pub const Plan = struct {
    rig: rig_.Rig,
    k: *const mo.Kernels,
    load: Load = .uniform,
    /// The control: the oracle's members in descending pair order within an expert, as an unstable scatter could give.
    reversed: bool = false,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    pick: u64 = 0,
    items: u64 = 0,
    counts: u64 = 0,
    members: u64 = 0,
    tile: usize = 16,
    want: []u8 = &.{},
    /// A run left a guard byte changed; gate 3 compares payload only, so replaced() reports it.
    guard_broke: bool = false,
    msg: [160]u8 = undefined,

    const vt = g.hooks(Plan);

    pub fn kernel(self: *Plan) g.Kernel {
        return .{ .spec = spec(self.load, self.reversed), .ctx = self, .vt = &vt, .control = if (self.reversed) .shapes else null };
    }

    pub fn deinit(self: *Plan) void {
        self.rig.gpu.gpa.free(self.want);
        self.rig.deinit();
    }

    pub fn prepare(self: *Plan, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 8192 or shape.n == 0 or shape.n > 512 or shape.k == 0 or shape.k > 32) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        a.free(self.want);
        self.want = &.{};
        self.shape = shape;
        const pairs = shape.rows * shape.k;
        self.tile = if (shape.rows >= 32) 64 else 16;
        const picks = try a.alloc(i32, pairs);
        defer a.free(picks);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x706c616e);
        const r = prng.random();
        const load: Load = if (fill == .nonfinite) .holes else self.load;
        const pool = if (load == .skewed) @min(9, shape.n) else shape.n;
        for (picks, 0..) |*p, i| p.* = switch (load) {
            .one => @intCast(shape.n / 2),
            .holes => if (i % 8 == 3) (if (i % 16 == 3) -1 else @as(i32, @intCast(shape.n))) else @intCast(r.uintLessThan(usize, pool)),
            else => @intCast(r.uintLessThan(usize, pool)),
        };
        const items_max = (pairs + 15) / 16 + @min(pairs, shape.n);
        self.want = try oracle(a, picks, shape.n, items_max, self.tile, self.reversed);
        self.guard_broke = false;
        self.pick = try self.rig.input(std.mem.sliceAsBytes(picks));
        self.items = try self.rig.output(items_max * 12);
        self.counts = try self.rig.output(4);
        self.members = try self.rig.output(pairs * 4);
        return true;
    }

    /// The replaced kernel's loop on the host over 0xff outputs: items, the item count, members.
    fn oracle(a: std.mem.Allocator, picks: []const i32, experts: usize, items_max: usize, tile: usize, reversed: bool) ![]u8 {
        const out = try a.alloc(u8, items_max * 12 + 4 + picks.len * 4);
        @memset(out, 0xff);
        const items: []align(1) i32 = std.mem.bytesAsSlice(i32, out[0 .. items_max * 12]);
        const members: []align(1) i32 = std.mem.bytesAsSlice(i32, out[items_max * 12 + 4 ..]);
        var used: usize = 0;
        var at: usize = 0;
        for (0..experts) |e| {
            const first = used;
            for (picks, 0..) |p, pair| if (p == @as(i32, @intCast(e))) {
                members[used] = @intCast(pair);
                used += 1;
            };
            if (reversed) for (0..(used - first) / 2) |j| {
                const t = members[first + j];
                members[first + j] = members[used - 1 - j];
                members[used - 1 - j] = t;
            };
            var off: usize = first;
            while (off < used) : (off += tile) {
                items[3 * at] = @intCast(e);
                items[3 * at + 1] = @intCast(off);
                items[3 * at + 2] = @intCast(@min(tile, used - off));
                at += 1;
            }
        }
        std.mem.writeInt(i32, out[items_max * 12 ..][0..4], @intCast(at), .little);
        return out;
    }

    /// run()'s launch: one block of 32 threads.
    pub fn run(self: *Plan) !void {
        var pa: cuda.Args = .{};
        for ([_]u64{ self.pick, self.items, self.members, self.counts }) |v| pa.add(v);
        for ([_]usize{ self.shape.rows, self.shape.k, self.shape.n, self.tile }) |v| pa.add(@as(i32, @intCast(v)));
        try cuda.launch.launch(self.k.plan, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 32 } }, self.rig.s, &pa);
        try self.rig.s.synchronize();
        if (!try self.rig.intact()) self.guard_broke = true;
    }

    pub fn replaced(self: *Plan) ![]const u8 {
        if (self.guard_broke) return error.PlanWroteOutsideItsOutputs;
        return self.want;
    }

    pub fn count(self: *const Plan) usize {
        return self.want.len;
    }

    pub fn reference(self: *Plan, want: []f64, mag: []f64) !void {
        for (want, mag, self.want) |*w, *m, byte| {
            w.* = @floatFromInt(byte);
            m.* = 0;
        }
    }

    /// The nonfinite gate's stated rule (no float input): every byte equals the replaced kernel's.
    pub fn check(self: *Plan, at: g.Gate) !?[]const u8 {
        _ = at;
        if (!try self.rig.intact()) return "the plan changed a buffer guard";
        const got = try self.rig.outputBytes();
        if (std.mem.eql(u8, got, self.want)) return null;
        return try std.fmt.bufPrint(&self.msg, "plan bytes differ from tf_ink2moe_plan's from byte {d}", .{std.mem.indexOfDiff(u8, got, self.want).?});
    }
};
