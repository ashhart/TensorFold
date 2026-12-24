//! The halves-5 mcg rows planner against an integer oracle: both plans' indirect records, jobs and untouched bytes.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const c = contract.spec;
const g = contract.gates;
const fast = tf.exl3_fast;

pub const Job = extern struct { expert: u32, count: u32, rows: [4]u32 };
pub const Plan = extern struct { ind: [4][4]u32, jobs: [2 * fast.moe_rows_max_slots]Job };

/// rows: the picks; k: the experts; n: the down pass's width, the gate/up pass's being twice it.
const served = [_]c.Shape{
    .{ .rows = 6, .n = 2304, .k = 384 },
    .{ .rows = 12, .n = 2304, .k = 384 },
    .{ .rows = 48, .n = 2560, .k = 384 },
    .{ .rows = 96, .n = 128, .k = 8 },
    .{ .rows = 108, .n = 2304, .k = 384 },
    .{ .rows = 1, .n = 32, .k = 8 },
};

fn depth(_: c.Shape) usize {
    return 0;
}

/// The down plan over `picks`, then the gate/up plan over their expansion; bytes no job or record takes stay 0xff.
pub fn plans(picks: []const u32, experts: u32, gu_n: usize, dn_n: usize) [2]Plan {
    var out: [2]Plan = undefined;
    @memset(std.mem.asBytes(&out), 0xff);
    var jobs: [fast.moe_rows_max_slots]Job = undefined;
    var used: usize = 0;
    for (picks, 0..) |expert, slot| {
        if (expert >= experts) continue;
        var at: usize = 0;
        while (at < used) : (at += 1) if (jobs[at].expert == expert and jobs[at].count < 4) break;
        if (at == used) {
            jobs[used] = .{ .expert = expert, .count = 0, .rows = @splat(0) };
            used += 1;
        }
        jobs[at].rows[jobs[at].count] = @intCast(slot);
        jobs[at].count += 1;
    }
    const slots: u32 = @intCast(picks.len);
    var dst: u32 = 0;
    for (0..4) |b| {
        const first = dst;
        for (jobs[0..used]) |job| if (job.count == b + 1) {
            var up = job;
            up.expert += experts;
            for (up.rows[0..job.count]) |*r| r.* += slots;
            out[0].jobs[dst] = job;
            out[1].jobs[2 * dst] = job;
            out[1].jobs[2 * dst + 1] = up;
            dst += 1;
        };
        const count = dst - first;
        const live: u32 = @intFromBool(count > 0);
        const tile: usize = if (b < 2) 32 else 16;
        out[0].ind[b] = .{ live * @as(u32, @intCast(dn_n / tile)), count, live, first };
        out[1].ind[b] = .{ live * @as(u32, @intCast(gu_n / tile)), 2 * count, live, 2 * first };
    }
    return out;
}

pub const Probe = struct {
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    name: []const u8,
    control: bool,
    all_invalid: bool,
    shape: c.Shape = undefined,
    picks: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    want: [2]Plan = undefined,

    pub fn kernel(p: *Probe) g.Kernel {
        return .{
            .spec = .{
                .name = p.name,
                .accum = .none,
                .depth = depth,
                .out = .raw,
                .nan = .{ .stated = "Integer route metadata only; picks not below the expert count join no job and inactive bytes stay untouched" },
                .tiles = .{ .{ .size = 6 }, .{ .size = 64, .step = 32, .min = 32 }, .{} },
                .served = &served,
            },
            .ctx = p,
            .vt = &vt,
            .control = if (p.control) .shapes else null,
        };
    }

    const vt = g.hooks(Probe);

    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
    }

    pub fn prepare(p: *Probe, s: c.Shape, _: g.Fill, _: u64) !bool {
        if (s.rows == 0 or s.rows > fast.moe_rows_max_slots or s.n % 32 != 0 or s.k < 8) return false;
        p.rig.reset();
        p.shape = s;
        const picks = try p.rig.a.alloc(u32, s.rows);
        defer p.rig.a.free(picks);
        // experts picked one to nine times, a pick at the expert count and one far past it
        const pattern = [_]u32{ 0, 1, 2, 0, 3, 0, 0, 4, 1, 0, 5, 0xffffffff, 0, 2, 8, 0, 6, 0, 0, 7, 3, 3 };
        for (picks, 0..) |*r, i| {
            r.* = if (p.all_invalid) @intCast(s.k + i) else pattern[i % pattern.len];
            if (!p.all_invalid and r.* < 8) r.* += @intCast(s.k - 8) else if (r.* == 8) r.* = @intCast(s.k);
        }
        p.want = plans(picks, @intCast(s.k), 2 * s.n, s.n);
        p.picks = try p.rig.input(std.mem.sliceAsBytes(picks));
        p.y = try p.rig.output(2 * @sizeOf(Plan));
        @memset(p.rig.bytes(p.y, 2 * @sizeOf(Plan)), 0xff);
        return true;
    }

    pub fn run(p: *Probe) !void {
        const args: fast.RowsPlanArgs = .{ .slots = @intCast(p.shape.rows), .experts = @intCast(p.shape.k), .gu_n = @intCast(2 * p.shape.n), .dn_n = @intCast(p.shape.n) };
        const pass = p.rig.begin();
        pass.e.setPipeline(p.pipe);
        pass.e.setBuffer(p.picks.buf, p.picks.off, 0);
        pass.e.setBuffer(p.y.buf, p.y.off, 1);
        pass.e.setValue(args, 2);
        pass.e.dispatchGroups(.{ .width = 1 }, .{ .width = 128 });
        try p.rig.finish(pass);
    }

    pub fn count(_: *Probe) usize {
        return 2 * @sizeOf(Plan);
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        for (std.mem.asBytes(&p.want), want, mag) |b, *w, *m| {
            w.* = @floatFromInt(b);
            m.* = 0;
        }
    }

    pub fn check(p: *Probe, _: g.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, std.mem.asBytes(&p.want), p.rig.bytes(p.y, 2 * @sizeOf(Plan))))
            null
        else
            "Rows planner differs from integer oracle in indirect arguments, jobs or untouched bytes";
    }
};
