//! Greedy head replacement: real unfused affine/softcap/argmax bytes, plus independent partial/flag checks.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ct = core.contract;
const c = ct.spec;
const g = ct.gates;
const cat = ct.gemma_moe;
const ref = cat.ref;
const Affine = ct.affine.Affine;
const Rig = @import("contract_rig.zig").Rig;
pub const Case = struct {
    rig: Rig,
    kind: cat.Kind,
    part_fn: cuda.Function,
    reduce_fn: cuda.Function,
    affine: *const cuda.qlinear.Affine4Kernels,
    act: *const cuda.act_rows.ActRows,
    round: *const cuda.tree_round.Kernels,
    fault: bool = false,
    shape: c.Shape = undefined,
    aff: ?Affine = null,
    parts: []ref.Part = &.{},
    picks: []ref.Pick = &.{},
    xd: u64 = 0,
    xs: u64 = 0,
    q: cuda.qlinear.Affine4 = undefined,
    pd: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    logits: u64 = 0,
    blocks: usize = 0,
    pub fn deinit(x: *Case) void {
        x.drop();
        x.rig.deinit();
    }
    fn drop(x: *Case) void {
        if (x.aff) |f| f.deinit();
        x.aff = null;
        x.rig.gpu.gpa.free(x.parts);
        x.parts = &.{};
        x.rig.gpu.gpa.free(x.picks);
        x.picks = &.{};
        x.rig.reset();
    }
    const vt = g.hooks(Case);
    pub fn kernel(x: *Case) g.Kernel {
        var s = cat.spec(x.kind);
        if (x.fault) s.name = if (x.kind == .head) "control: Gemma fused head omits final vocabulary token" else "control: Gemma head merge omits final partial";
        return .{ .spec = s, .ctx = x, .vt = &vt, .control = if (x.fault) .shapes else null };
    }
    pub fn prepare(x: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > 16 or s.n == 0 or (x.kind == .head and (s.k % 64 != 0 or cuda.qlinear.splitK(s.n, s.k) != 1)) or (x.kind == .reduce and (s.k != 1 or s.n > 512))) return false;
        x.drop();
        x.shape = s;
        const a = x.rig.gpu.gpa;
        x.blocks = s.n;
        if (x.kind == .head) {
            const sms: usize = @intCast(@max(try x.rig.gpu.ctx.attribute(.multiprocessor_count), 1));
            const resident = @max(1, try x.part_fn.occupancy(128, cat.shared(.head))) * sms;
            x.blocks = @min((s.n + 63) / 64, @min(512, resident));
        }
        x.out = try x.rig.output(s.rows * 8);
        x.base = try x.rig.scratch(s.rows * 8);
        if (x.kind == .reduce) {
            x.parts = try a.alloc(ref.Part, s.rows * s.n);
            for (x.parts, 0..) |*p, i| p.* = .{ .val = if (i % s.n == s.n - 1) 100 else 1, .token = @intCast(1000 - (i % s.n)), .nonfinite = 0 };
            if (fill == .nonfinite) for (0..@min(4, s.rows)) |r| {
                x.parts[r * s.n + s.n - 1].nonfinite = ([_]u32{ 1, 2, 4, 7 })[r];
                x.parts[r * s.n].token = ref.invalid;
                x.parts[r * s.n].val = std.math.nan(f32);
            };
            // An all-tie row and an all-invalid row complement the final-part winner.
            if (s.rows > 4) {
                for (x.parts[4 * s.n ..][0..s.n]) |*p| p.val = 1;
            }
            if (s.rows > 5) {
                for (x.parts[5 * s.n ..][0..s.n]) |*p| p.token = ref.invalid;
            }
            x.pd = try x.rig.input(std.mem.sliceAsBytes(x.parts));
        } else {
            x.aff = try Affine.init(a, s, 4, 64);
            const f = &x.aff.?;
            try f.fill(fill, seed);
            if (fill == .random) {
                // Positive first row gives a unique last-column winner; zero row forces lowest-ID ties.
                for (f.x[0..s.k]) |*v| v.* = c.toBf16(1);
                if (s.rows > 1) @memset(f.x[s.k..][0..s.k], 0);
                for (0..s.k / 64) |j| {
                    f.scales[(s.n - 1) * (s.k / 64) + j] = c.toBf16(0);
                    f.biases[(s.n - 1) * (s.k / 64) + j] = c.toBf16(2);
                }
            }
            x.xd = try x.rig.input(std.mem.sliceAsBytes(f.x));
            const sums = try a.alloc(f32, s.rows * s.k / 64);
            defer a.free(sums);
            for (sums, 0..) |*sum, i| {
                sum.* = 0;
                for (f.x[i * 64 ..][0..64]) |v| sum.* += c.fromBf16(v);
            }
            x.xs = try x.rig.input(std.mem.sliceAsBytes(sums));
            const layout = cuda.qlinear.Affine4.layout(s.n, s.k);
            const words = try a.alloc(u32, f.codes.len / 8);
            defer a.free(words);
            f.words(words);
            x.q = .{ .w = try x.rig.scratch(layout.words), .s = try x.rig.scratch(layout.scales), .b = try x.rig.scratch(layout.scales), .n = s.n, .k = s.k, .npad = layout.npad };
            try x.affine.pack(x.rig.s, try x.rig.input(std.mem.sliceAsBytes(words)), try x.rig.input(std.mem.sliceAsBytes(f.scales)), try x.rig.input(std.mem.sliceAsBytes(f.biases)), x.q);
            // Packed weights are immutable inputs to the measured calls; include them in repeat/input checks.
            x.q.w = try x.rig.input(try x.rig.bytes(x.q.w, layout.words));
            x.q.s = try x.rig.input(try x.rig.bytes(x.q.s, layout.scales));
            x.q.b = try x.rig.input(try x.rig.bytes(x.q.b, layout.scales));
            x.pd = try x.rig.scratch(s.rows * x.blocks * 12);
            x.logits = try x.rig.scratch(s.rows * s.n * 2);
        }
        return true;
    }
    pub fn run(x: *Case) !void {
        if (x.kind == .head) {
            var args: cuda.Args = .{};
            for ([_]u64{ x.xd, x.xs, x.q.w, x.q.s, x.q.b, x.pd }) |p| args.add(p);
            for ([_]usize{ x.shape.rows, x.shape.n - @intFromBool(x.fault), x.shape.k, x.q.npad }) |v| args.add(@as(c_int, @intCast(v)));
            args.add(@as(f32, 30));
            try cuda.launch.launch(x.part_fn, .{ .grid = .{ .x = @intCast(x.blocks) }, .block = .{ .x = 128 }, .shared = cat.shared(.head) }, x.rig.s, &args);
        }
        var args: cuda.Args = .{};
        args.add(x.pd);
        args.add(x.out);
        args.add(@as(c_int, @intCast(x.blocks - @intFromBool(x.kind == .reduce and x.fault and x.blocks > 1))));
        try cuda.launch.launch(x.reduce_fn, .{ .grid = .{ .x = @intCast(x.shape.rows) }, .block = .{ .x = 256 } }, x.rig.s, &args);
        try x.rig.s.synchronize();
    }
    pub fn count(x: *Case) usize {
        return x.shape.rows * 8;
    }
    pub fn reference(_: *Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    pub fn replaced(x: *Case) ![]const u8 {
        if (x.kind == .reduce) {
            const a = x.rig.gpu.gpa;
            a.free(x.picks);
            x.picks = try a.alloc(ref.Pick, x.shape.rows);
            for (x.picks, 0..) |*p, r| p.* = ref.merge(x.parts[r * x.blocks ..][0..x.blocks]);
            return std.mem.sliceAsBytes(x.picks);
        }
        // splitK==1 never reads work/tickets, including on the GB10 where the owner has no split allocation.
        const empty: cuda.DeviceBuffer = .{ .d = x.rig.gpu.d, .ptr = 0, .len = 0 };
        try x.affine.gemvSeg(x.rig.s, x.xd, x.xs, &.{.{ .q = x.q, .out = x.logits }}, x.shape.rows, .{ .work = empty, .tickets = empty });
        try x.act.softcap(x.rig.s, x.logits, x.logits, x.shape.rows, x.shape.n, 30);
        try x.round.argmax(x.rig.s, x.logits, x.base, x.shape.rows, x.shape.n, x.shape.n);
        return x.rig.bytes(x.base, x.count());
    }
    pub fn check(x: *Case, _: g.Gate) !?[]const u8 {
        const a = x.rig.gpu.gpa;
        const got = try a.dupe(u8, try x.rig.outputBytes());
        defer a.free(got);
        if (!std.mem.eql(u8, got, try x.replaced())) return "head token/flags differ from the unfused baseline or independent merge";
        if (x.kind == .head) {
            const logits = try a.dupe(u8, try x.rig.bytes(x.logits, x.shape.rows * x.shape.n * 2));
            defer a.free(logits);
            const partials = try x.rig.bytes(x.pd, x.shape.rows * x.blocks * 12);
            for (0..x.shape.rows) |r| for (0..x.blocks) |block| {
                var val: f32 = -std.math.inf(f32);
                var id: u32 = ref.invalid;
                var mask: u32 = 0;
                var tile = block;
                while (tile * 64 < x.shape.n) : (tile += x.blocks) for (tile * 64..@min(x.shape.n, tile * 64 + 64)) |j| {
                    const v: f32 = @floatCast(c.read(.bf16, logits, r * x.shape.n + j));
                    if (!std.math.isFinite(v)) mask |= if (std.math.isNan(v)) @as(u32, 1) else if (v > 0) 2 else 4 else if (id == ref.invalid or v > val or (v == val and j < id)) {
                        val = v;
                        id = @intCast(j);
                    }
                };
                const p = partials[(r * x.blocks + block) * 12 ..][0..12];
                if (std.mem.readInt(u32, p[4..8], .little) != id or std.mem.readInt(u32, p[8..12], .little) != mask or std.mem.readInt(u32, p[0..4], .little) != @as(u32, @bitCast(val))) return "persistent head partial value, token or nonfinite mask differs from unfused logits";
            };
        }
        return null;
    }
};
