//! Exact Flash Next MoE compaction contract (`fn_moe_compact`) verifying EXP_GRP, N_ACT, ACTIVE, and ROW_LIST.
const std = @import("std");
const core = @import("core");
const xpu = @import("xpu");
const device = @import("contract_rig.zig");

const c = core.spec;
const g = core.gates;
const experts: usize = 256;
const topk: usize = 8;
const slots: usize = topk + 1;

fn depth(_: c.Shape) usize {
    return 0;
}

pub const Compact = struct {
    rig: device.Rig,
    k_compact: xpu.Kernel,
    control: bool,
    arena: std.heap.ArenaAllocator,
    rows: usize = 0,
    first_e: usize = 0,
    local_e: usize = 0,
    n_groups: usize = 0,
    n_pairs: usize = 0,
    pick: ?*anyopaque = null,
    active: ?*anyopaque = null,
    exp_grp: ?*anyopaque = null,
    n_act: ?*anyopaque = null,
    row_list: ?*anyopaque = null,
    picks: []i32 = &.{},
    e_cnt: [experts]u32 = @splat(0),
    e_off: [experts]u32 = @splat(0),
    expected: []u32 = &.{},

    pub fn init(a: std.mem.Allocator, dev: *device.Dev, control: bool) !Compact {
        return .{
            .rig = .{ .a = a, .dev = dev },
            .k_compact = try dev.kernel(.flashnext_fp8, "fn_moe_compact", .{ 256, 1, 1 }),
            .control = control,
            .arena = .init(a),
        };
    }

    pub fn deinit(self: *Compact) void {
        self.k_compact.deinit();
        self.arena.deinit();
        self.rig.deinit();
    }

    const served = [_]c.Shape{
        .{ .rows = 2, .n = 256, .k = 0 },
        .{ .rows = 16, .n = 128, .k = 0 },
        .{ .rows = 64, .n = 128, .k = 128 },
        .{ .rows = 512, .n = 256, .k = 0 },
    };
    const vt = g.hooks(Compact);

    pub fn kernel(self: *Compact) g.Kernel {
        return .{ .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null, .spec = .{
            .name = if (self.control) "Flash Next MoE compact one row short" else "Flash Next MoE compact 32-pair tiles",
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .nan = .{ .stated = "integer expert indices; nonfinite seed exercises skewed expert histogram" },
            .served = &served,
            .tiles = .{ .{ .size = 32 }, .{}, .{} },
        } };
    }

    pub fn prepare(self: *Compact, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows < 2 or shape.rows > 2048 or shape.n == 0 or shape.k + shape.n > experts) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.rows = shape.rows;
        self.local_e = shape.n;
        self.first_e = shape.k;
        self.picks = try a.alloc(i32, self.rows * slots);
        self.e_cnt = @splat(0);
        self.e_off = @splat(0);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..self.rows) |r| {
            const row = self.picks[r * slots ..][0..slots];
            var used: [experts]bool = @splat(false);
            for (0..topk) |s| {
                var e: usize = if (fill == .nonfinite and s < 4)
                    (self.first_e + s) % experts
                else
                    rng.uintLessThan(usize, experts);
                while (used[e]) e = (e + 1) % experts;
                used[e] = true;
                row[s] = @intCast(e);
                if (e >= self.first_e and e < self.first_e + self.local_e) {
                    self.e_cnt[e - self.first_e] += 1;
                }
            }
            row[topk] = -1;
        }
        var p_acc: u32 = 0;
        var g_acc: u32 = 0;
        for (0..self.local_e) |le| {
            self.e_off[le] = p_acc;
            p_acc += self.e_cnt[le];
            g_acc += (self.e_cnt[le] + 31) >> 5;
        }
        self.n_groups = g_acc;
        self.n_pairs = p_acc;
        self.expected = try a.alloc(u32, g_acc + 2);
        var g_idx: usize = 0;
        for (0..self.local_e) |le| {
            const cnt = self.e_cnt[le];
            if (cnt == 0) continue;
            const p0 = self.e_off[le];
            var off_g: u32 = 0;
            while (off_g < cnt) : (off_g += 32) {
                const m: u32 = @min(@as(u32, 32), cnt - off_g);
                self.expected[g_idx] = (@as(u32, @intCast(le)) << 22) | (m << 16) | (p0 + off_g);
                g_idx += 1;
            }
        }
        self.expected[g_acc] = g_acc;
        self.expected[g_acc + 1] = p_acc;
        self.pick = try self.rig.input(std.mem.sliceAsBytes(self.picks));
        self.active = try self.rig.scratch(@max(self.n_pairs, 1) * 4);
        self.row_list = try self.rig.scratch(self.rows * slots * 4);
        self.exp_grp = try self.rig.output(@max(self.n_groups, 1) * 4);
        self.n_act = try self.rig.output(2 * 4);
        return true;
    }

    pub fn run(self: *Compact) !void {
        const r_arg: i32 = @intCast(self.rows - @intFromBool(self.control));
        const fe: i32 = @intCast(self.first_e);
        const le: i32 = @intCast(self.local_e);
        try self.rig.launch(self.k_compact, .{ 1, 1, 1 }, .{ self.pick, self.active, self.exp_grp, self.n_act, self.row_list, r_arg, fe, le });
    }

    pub fn count(self: *Compact) usize {
        return @max(self.n_groups, 1) + 2;
    }

    pub fn reference(_: *Compact, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Compact, _: g.Gate) !?[]const u8 {
        const got_out = try self.rig.outputBytes();
        if (self.n_groups > 0) {
            if (!std.mem.eql(u8, got_out, std.mem.sliceAsBytes(self.expected))) {
                return "fn_moe_compact EXP_GRP tile offsets or N_ACT counts differ from serial prefix sum";
            }
        } else {
            const got_n = std.mem.bytesAsSlice(u32, got_out[4..12]);
            if (got_n[0] != 0 or got_n[1] != 0) return "fn_moe_compact N_ACT nonzero for empty local shard";
            return null;
        }
        const a = self.arena.allocator();
        const act_raw = try a.dupe(u8, try self.rig.bytes(self.active, self.n_pairs * 4));
        const rl_raw = try a.dupe(u8, try self.rig.bytes(self.row_list, self.rows * slots * 4));
        const act = std.mem.bytesAsSlice(u32, act_raw);
        const rl = std.mem.bytesAsSlice(i32, rl_raw);
        const seen = try a.alloc(bool, self.n_pairs);
        @memset(seen, false);
        for (0..self.rows) |r| {
            const pr = self.picks[r * slots ..][0..topk];
            const rr = rl[r * slots ..][0..slots];
            var rc: usize = 0;
            for (0..topk) |s| {
                const e = pr[s];
                if (e >= @as(i32, @intCast(self.first_e)) and e < @as(i32, @intCast(self.first_e + self.local_e))) {
                    const le: usize = @intCast(e - @as(i32, @intCast(self.first_e)));
                    const pair_i = rr[rc];
                    if (pair_i < 0 or @as(usize, @intCast(pair_i)) >= self.n_pairs) return "fn_moe_compact ROW_LIST pair out of bounds";
                    const pair: usize = @intCast(pair_i);
                    if (pair < self.e_off[le] or pair >= self.e_off[le] + self.e_cnt[le]) return "fn_moe_compact pair outside expert range";
                    if (seen[pair]) return "fn_moe_compact duplicate pair index";
                    seen[pair] = true;
                    const want_act: u32 = (@as(u32, @intCast(r)) << 14) | (@as(u32, @intCast(s)) << 10) | @as(u32, @intCast(le));
                    if (act[pair] != want_act) return "fn_moe_compact ACTIVE entry or ascending slot order mismatch";
                    rc += 1;
                }
            }
            if (rr[rc] != -1) return "fn_moe_compact ROW_LIST missing -1 terminator";
        }
        for (seen) |ok| if (!ok) return "fn_moe_compact unvisited ACTIVE pair";
        return null;
    }
};
