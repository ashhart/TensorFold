//! State layout/alignment, leastArena, pool_size.planFit, load_plan.fitsLoadLimit, glm_host.fit & cacheBudget.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const glm_host = @import("glm_host");
const cfg = tf.glm.config;
const st = tf.glm.state;
const slots_mod = tf.glm.slots;
const pool_mod = tf.glm.pool;
const pool_size = tf.glm.pool_size;
const load_plan = tf.glm.load_plan;
const fix = @import("glm_activation32_fixture.zig");
const eng_h = @import("glm_activation32_engine.zig");
const check = eng_h.check;

const Span = struct { buf: usize, lo: usize, hi: usize };

fn addSpan(list: *std.ArrayList(Span), a: std.mem.Allocator, r: tf.glm.weights.Ref, len: usize) !void {
    try check(r.off % 256 == 0, "Ref offset {d} is not 256-aligned", .{r.off});
    const s = Span{ .buf = @intFromPtr(r.buf.contents()), .lo = r.off, .hi = r.off + len };
    for (list.items) |o| if (o.buf == s.buf and o.lo < s.hi and s.lo < o.hi) {
        return error.OverlappingStateRefs;
    };
    try list.append(a, s);
}

fn testStateLayoutAndArena(rc: *eng_h.RunCtx) !void {
    const caps = [_]u32{ 0, 17, 33, 255, 256, 257, 1024 };
    for ([_]cfg.Activation{ .bf16, .f32 }) |act| {
        for ([_]u32{ 0, 1 }) |mtp_on| {
            var c = fix.synthConfig(act);
            c.mtp = mtp_on;
            const A = c.actBytes();
            for (caps) |cap| {
                var a_live = st.Arena{ .device = rc.device, .gpa = rc.a };
                defer a_live.deinit();
                const s0 = try st.initState(&a_live, &c, cap, null);
                const expected_unshared = st.stateBytes(&c, cap, false);
                const min_adjust = @max(expected_unshared, 16);
                try check(a_live.bytes >= expected_unshared and a_live.bytes <= min_adjust + 16 * 16, "unshared arena delta mismatch act={t} cap={d}: got={d} want={d}", .{ act, cap, a_live.bytes, expected_unshared });
                const before_sh = a_live.bytes;
                const s1 = try st.initState(&a_live, &c, cap, &s0);
                const delta_sh = a_live.bytes - before_sh;
                const expected_sh = st.stateBytes(&c, cap, true);
                try check(delta_sh >= expected_sh and delta_sh <= expected_sh + 16 * 16, "shared arena delta mismatch", .{});
                var spans: std.ArrayList(Span) = .empty;
                defer spans.deinit(rc.a);
                const st_b = @as(usize, c.kda_heads) * c.kda_dim * c.kda_dim * 4;
                const cs_b = @as(usize, c.conv - 1) * 3 * c.kdaWidth() * A;
                const proj_b = @as(usize, st.max_rows) * c.kdaProj() * A;
                for (0..c.countKind(.kda)) |ki| {
                    try addSpan(&spans, rc.a, s0.kda[ki].st[0], st_b);
                    try addSpan(&spans, rc.a, s0.kda[ki].st[1], st_b);
                    try addSpan(&spans, rc.a, s0.kda[ki].cs[0], cs_b);
                    try addSpan(&spans, rc.a, s0.kda[ki].cs[1], cs_b);
                    try addSpan(&spans, rc.a, s0.kda[ki].proj, proj_b);
                    try check(s1.kda[ki].proj.addr() == s0.kda[ki].proj.addr(), "shared proj must alias s0", .{});
                    try addSpan(&spans, rc.a, s1.kda[ki].st[0], st_b);
                    try addSpan(&spans, rc.a, s1.kda[ki].st[1], st_b);
                    try addSpan(&spans, rc.a, s1.kda[ki].cs[0], cs_b);
                    try addSpan(&spans, rc.a, s1.kda[ki].cs[1], cs_b);
                }
                const n_mla = c.countKind(.mla) + mtp_on;
                for (0..n_mla) |mi| {
                    try addSpan(&spans, rc.a, s0.mla[mi].keys, @as(usize, cap) * c.kv_lora * A);
                    try addSpan(&spans, rc.a, s0.mla[mi].ik, @as(usize, cap) * c.i_dim * A);
                    try addSpan(&spans, rc.a, s0.mla[mi].ig, @as(usize, cap) * c.i_dim * A);
                    try addSpan(&spans, rc.a, s0.mla[mi].pool, @as(usize, cap / c.kpool + 1) * c.i_dim * A);
                }
                var bad_c = c;
                bad_c.activation = if (act == .f32) .bf16 else .f32;
                const b_before = a_live.bytes;
                try check(st.initState(&a_live, &bad_c, cap, &s0) == error.IncompatibleStateShare, "incompatible share must fail", .{});
                try check(a_live.bytes == b_before, "failed incompatible share must not allocate", .{});
                if (cap > 0) {
                    var dry = st.Arena{ .device = rc.device, .gpa = rc.a, .dry = true };
                    var live = st.Arena{ .device = rc.device, .gpa = rc.a };
                    defer live.deinit();
                    _ = try st.init(&dry, &c, cap);
                    const both = try st.init(&live, &c, cap);
                    try check(dry.bytes == live.bytes, "dry vs live st.init total mismatch", .{});
                    try check(both.scratch.x[0].off % 256 == 0 and both.scratch.x[1].off % 256 == 0 and both.scratch.x[0].off != both.scratch.x[1].off, "scratch x planes must be 256-aligned and disjoint", .{});
                    const least = try load_plan.leastArena(rc.a, &c, cap, false);
                    try check(least == live.bytes + @as(usize, cap) * 4 + 256, "leastArena(chunked=false) mismatch", .{});
                }
                rc.stats.cases += 1;
            }
        }
    }
}

fn testPlanFitAndHostAdmission(rc: *eng_h.RunCtx) !void {
    const c_base = fix.synthConfig(.f32);
    const cap: u32 = 256;
    const full_arena = try load_plan.leastArena(rc.a, &c_base, cap, false);
    var c_lean = c_base;
    c_lean.mtp = 0;
    const lean_arena = try load_plan.leastArena(rc.a, &c_lean, cap, false);
    const full_w: usize = 500_000;
    const lean_w: usize = 350_000;
    const FakeLean = struct {
        lean_bytes: usize,
        pub fn planBytes(self: @This(), _: *const cfg.Config) !usize {
            return self.lean_bytes;
        }
    };
    var why: [400]u8 = undefined;
    var c1 = c_base;
    var pb1 = full_w;
    const exact = full_w + full_arena;
    try check((try pool_size.planFit(&why, rc.a, &c1, null, cap, false, false, 0, exact, "test", &pb1, FakeLean{ .lean_bytes = lean_w })) == .ok, "exact limit must return .ok", .{});
    try check(load_plan.fitsLoadLimit(pb1, full_arena, 0, exact) and !load_plan.fitsLoadLimit(pb1, full_arena, 0, exact - 1), "fitsLoadLimit boundary mismatch", .{});
    var c2 = c_base;
    var pb2 = full_w;
    const drop_lim = exact - 1;
    try check(lean_w + lean_arena <= drop_lim, "lean must fit below full limit", .{});
    try check((try pool_size.planFit(&why, rc.a, &c2, null, cap, false, false, 0, drop_lim, "test", &pb2, FakeLean{ .lean_bytes = lean_w })) == .dropped_mtp, "just below full must drop MTP", .{});
    try check(c2.mtp == 0 and pb2 == lean_w, "dropped_mtp must update config and plan_bytes", .{});
    var c3 = c_base;
    var pb3 = full_w;
    const r3 = try pool_size.planFit(&why, rc.a, &c3, cap, cap, false, false, 0, exact - 1, "test", &pb3, FakeLean{ .lean_bytes = lean_w });
    try check(r3 == .refused and c3.mtp == 1, "explicit pool over limit must refuse without dropping MTP", .{});
    var c4 = c_base;
    var pb4 = full_w;
    const tiny_lim = lean_w + lean_arena - 1;
    try check((try pool_size.planFit(&why, rc.a, &c4, null, cap, false, false, 0, tiny_lim, "test", &pb4, FakeLean{ .lean_bytes = lean_w })) == .ok, "implicit pool where lean also fails returns .ok unchanged", .{});
    try check(c4.mtp == 1 and !load_plan.fitsLoadLimit(pb4, full_arena, 0, tiny_lim), "engine predicate must then refuse implicit over-limit", .{});
    var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c_base, 512, rc.seed + 800, .{});
    defer se.deinit();
    const pooled = pool_mod.on(&se.e);
    const D: usize = c_base.hidden;
    const f32_fixed = 2 * @as(usize, st.max_rows) * D * 4 + D * 4 + 3 * st.max_rows * 4 + 64 * 4;
    const used = se.e.w.bytes + se.e.arena.bytes + f32_fixed;
    const per = st.stateBytes(&c_base, if (pooled) 0 else se.e.s.cap, true) + 64 * 1024;
    se.e.limit = .{ .bytes = used - 1, .default = used - 1 };
    try check(glm_host.fit(&se.e, 1, false, null) == error.OverMemoryLimit, "f32 fit at used-1 must refuse even 1", .{});
    se.e.limit = .{ .bytes = used, .default = used };
    try check((try glm_host.fit(&se.e, 3, false, null)) == 1, "f32 fit at used admits 1 flexibly", .{});
    try check(glm_host.fit(&se.e, 3, true, null) == error.OverMemoryLimit, "f32 fixed want=3 at used must refuse", .{});
    const want3 = used + 2 * per;
    se.e.limit = .{ .bytes = want3 - 1, .default = want3 - 1 };
    try check((try glm_host.fit(&se.e, 3, false, null)) == 2, "f32 flex want=3 one below admits 2", .{});
    try check(glm_host.fit(&se.e, 3, true, null) == error.OverMemoryLimit, "f32 fixed want=3 one below refuses", .{});
    se.e.limit = .{ .bytes = want3, .default = want3 };
    try check((try glm_host.fit(&se.e, 3, true, null)) == 3, "f32 fixed want=3 at exact boundary admits 3", .{});
    const arena_before = se.e.arena.bytes;
    var sl = try slots_mod.Slots.init(rc.a, &se.e, 3);
    defer sl.deinit(rc.a);
    const live_delta = se.e.arena.bytes - arena_before;
    const expected_min = 2 * st.stateBytes(&c_base, if (pooled) 0 else se.e.s.cap, true) + 3 * (st.max_rows * 4 + D * 4) + 2 * st.max_rows * D * 4 + 2 * st.max_rows * 4 + 64 * 4;
    try check(live_delta >= expected_min and live_delta <= expected_min + 4096, "Slots.init live arena delta mismatch: got={d} min={d}", .{ live_delta, expected_min });
    const post_used = se.e.w.bytes + se.e.arena.bytes;
    se.e.limit = .{ .bytes = post_used + 12345, .default = post_used + 12345 };
    try check(glm_host.cacheBudget(&se.e, 16.0) == 12345, "cacheBudget must cap at remaining live room", .{});
    se.e.limit = .{ .bytes = post_used, .default = post_used };
    try check(glm_host.cacheBudget(&se.e, 16.0) == 0, "cacheBudget at limit must be 0", .{});
    var se_bf = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_bf16, fix.synthConfig(.bf16), 512, rc.seed + 801, .{ .mixed = false });
    defer se_bf.deinit();
    const bf_used = se_bf.e.w.bytes + se_bf.e.arena.bytes;
    const bf_per = st.stateBytes(&se_bf.e.c, if (pooled) 0 else se_bf.e.s.cap, true) + 64 * 1024;
    se_bf.e.limit = .{ .bytes = bf_used + 2 * bf_per, .default = bf_used + 2 * bf_per };
    try check((try glm_host.fit(&se_bf.e, 3, true, null)) == 3, "bf16 fit unchanged at exact boundary", .{});
    rc.stats.cases += 12;
}

pub fn run(rc: *eng_h.RunCtx) !void {
    try testStateLayoutAndArena(rc);
    try testPlanFitAndHostAdmission(rc);
    std.debug.print("PASS pressure/state/planFit/glm_host.fit/cacheBudget\n", .{});
}
