//! DeepSeek prefill index keys: integer ordering, position reconstruction and exact padding.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;

const max_pos = std.math.maxInt(i32);
const invalid_key = std.math.minInt(i64);
const served = [_]c.Shape{
    .{ .rows = 80, .n = 511, .k = 512 },
    .{ .rows = 80, .n = 512, .k = 512 },
    .{ .rows = 80, .n = 513, .k = 512 },
    .{ .rows = 65, .n = 2047, .k = 2048 },
    .{ .rows = 65, .n = 2048, .k = 2048 },
    .{ .rows = 65, .n = 2049, .k = 2048 },
    .{ .rows = 3, .n = 1025, .k = 2048 },
};

fn noSums(_: c.Shape) usize {
    return 0;
}

fn oracle(keys: []i64, want: []i32) void {
    std.mem.sort(i64, keys, {}, std.sort.desc(i64));
    const kept = @min(keys.len, want.len);
    for (keys[0..kept], want[0..kept]) |key, *p| {
        const tail: u32 = @truncate(@as(u64, @bitCast(key)));
        p.* = if (key == invalid_key or tail > max_pos) max_pos else max_pos - @as(i32, @intCast(tail));
    }
    @memset(want[kept..], max_pos);
    std.mem.sort(i32, want, {}, std.sort.asc(i32));
    for (want) |*p| if (p.* == max_pos) {
        p.* = -1;
    };
}

const Fixture = struct {
    rig: Rig,
    fun: cuda.Function,
    fault: bool,
    shape: c.Shape = undefined,
    stride: usize = 0,
    want: []i32 = &.{},
    keys: u64 = 0,
    out: u64 = 0,
    const vt = g.hooks(Fixture);

    fn kernel(f: *Fixture) g.Kernel {
        return .{ .spec = .{
            .name = if (f.fault) "control: dsv41 top_positions missing last row" else "dsv41 top_positions",
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .nan = .{
                .stated = "integer keys have no NaN; missing keys and invalid positions sort last and write -1",
            },
            .tiles = .{ .{ .size = 1 }, .{ .size = 1024 }, .{ .size = 1024 } },
            .served = &served,
        }, .ctx = f, .vt = &vt, .control = if (f.fault) .shapes else null };
    }

    fn deinit(f: *Fixture) void {
        f.rig.gpu.gpa.free(f.want);
        f.rig.deinit();
    }

    pub fn prepare(f: *Fixture, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows < 1 or shape.n < 1 or shape.k < 1 or shape.k > 2048) return false;
        f.rig.reset();
        const a = f.rig.gpu.gpa;
        a.free(f.want);
        f.want = &.{};
        f.shape = shape;
        f.stride = shape.n + 7;
        const all = try a.alloc(i64, shape.rows * f.stride);
        defer a.free(all);
        const tmp = try a.alloc(i64, shape.n);
        defer a.free(tmp);
        f.want = try a.alloc(i32, shape.rows * shape.k);
        var random = std.Random.DefaultPrng.init(seed);
        const rnd = random.random();
        @memset(all, std.math.maxInt(i64)); // stride padding would win if it were read
        for (0..shape.rows) |r| {
            const row = all[r * f.stride ..][0..shape.n];
            for (row, 0..) |*key, i| {
                const score = @as(i64, rnd.intRangeAtMost(i32, -4, 4));
                const pos: i64 = @intCast(i % 64);
                key.* = (score << 32) | (max_pos - pos);
            }
            if (shape.n > 1) row[1] = invalid_key;
            if (fill == .nonfinite and shape.n > 2) row[2] = std.math.maxInt(i64);
            @memcpy(tmp, row);
            oracle(tmp, f.want[r * shape.k ..][0..shape.k]);
        }
        f.keys = try f.rig.input(std.mem.sliceAsBytes(all));
        f.out = try f.rig.output(std.mem.sliceAsBytes(f.want).len);
        return true;
    }

    pub fn run(f: *Fixture) !void {
        var args: cuda.Args = .{};
        args.add(f.keys);
        args.add(@as(i64, @intCast(f.stride)));
        args.add(@as(c_int, @intCast(f.shape.n)));
        args.add(@as(c_int, @intCast(f.shape.k)));
        args.add(f.out);
        const nr = if (f.fault and f.shape.rows > 1) f.shape.rows - 1 else f.shape.rows;
        try cuda.launch.launch(f.fun, .{ .grid = .{ .x = @intCast(nr) }, .block = .{ .x = 1024 } }, f.rig.s, &args);
        try f.rig.s.synchronize();
    }

    pub fn count(f: *Fixture) usize {
        return f.want.len * @sizeOf(i32);
    }

    pub fn reference(_: *Fixture, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(f: *Fixture, _: g.Gate) !?[]const u8 {
        const got = try f.rig.outputBytes();
        if (!std.mem.eql(u8, got, std.mem.sliceAsBytes(f.want)))
            return "position bytes differ from signed host key sort";
        return null;
    }
};

pub const Set = struct {
    gpa: std.mem.Allocator,
    module: cuda.Module,
    fixtures: [2]Fixture,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try a.create(Set);
        errdefer a.destroy(set);
        var module = try cuda.Module.load(gpu.d, @import("contract_deepseek_images.zig").image("dsv41_pfglue").?);
        errdefer module.unload();
        const fun = try module.function("_ZN12dsv41_pfglue20top_positions_kernelEPKxxiiPi");
        set.* = .{ .gpa = a, .module = module, .fixtures = .{
            .{ .rig = .{ .gpu = gpu, .s = s }, .fun = fun, .fault = false },
            .{ .rig = .{ .gpu = gpu, .s = s }, .fun = fun, .fault = true },
        } };
        const start = list.items.len;
        errdefer list.shrinkRetainingCapacity(start);
        for (&set.fixtures) |*f| try list.append(a, f.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.fixtures) |*f| f.deinit();
        set.module.unload();
        set.gpa.destroy(set);
    }
};
