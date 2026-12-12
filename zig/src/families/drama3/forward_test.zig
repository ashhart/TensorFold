//! Shared Drama 3 forward schedule tests over a symbolic recording binding, pinning frame call order and args.
const std = @import("std");
const cfg = @import("config.zig");
const wtn = @import("weight_names.zig");
const sched = @import("forward.zig");

const pinned_frame_calls = @embedFile("fixtures/forward_frame_calls.txt");

const Label = struct { base: u64, size: u64, name: []const u8 };

const Scratch = struct {
    x: u64,
    xn: u64,
    tmp: u64,
    proj: u64,
    conv_out: u64,
    o32: u64,
    y: u64,
    sp: u64,
    sact: u64,
    shout: u64,
    picks: u64,
    rw: u64,
    mix: u64,
    mixed: u64,
    act: u64,
};

const RecLane = struct {
    name: []const u8,
    xn: u64,
    tmp: u64,
    proj: u64,
    y: u64,
    q: u64,
    pos: u64,
};

const Rec = struct {
    gpa: std.mem.Allocator,
    labels: std.ArrayList(Label) = .empty,
    out: std.ArrayList(u8) = .empty,
    next: u64 = 1 << 20,
    reject_top_k: bool = false,
    split_opt: bool = true,
    ids_val: cfg.Ids = .{ .eos = 1, .pad = 0, .sem_begin = 1000, .sem_end = 5095, .audio_pad = 2 },
    sc: Scratch = undefined,
    fs: sched.FrameState = undefined,
    layers: [cfg.layers]sched.BackboneLayer = undefined,
    tw_layers: [cfg.tower_layers]wtn.TowerLayer = undefined,
    kv_bb: [cfg.layers][2]u64 = undefined,
    kv_tw: [cfg.tower_layers][2]u64 = undefined,
    convs: [cfg.layers]u64 = undefined,
    gstates: [cfg.layers]u64 = undefined,
    bb_lane_pos: u64 = 0,
    tw_lane: RecLane = undefined,
    main_lane: RecLane = undefined,
    tail_lane: RecLane = undefined,
    fc_frame: u64 = 0,
    fc_picks: u64 = 0,
    uncond_buf: u64 = 0,

    fn init(gpa: std.mem.Allocator) !Rec {
        var r: Rec = .{ .gpa = gpa };
        errdefer r.deinit();
        r.sc = .{
            .x = try r.sym(4096, "x"),
            .xn = try r.sym(4096, "xn"),
            .tmp = try r.sym(4096, "tmp"),
            .proj = try r.sym(4096, "proj"),
            .conv_out = try r.sym(4096, "conv_out"),
            .o32 = try r.sym(4096, "o32"),
            .y = try r.sym(4096, "y"),
            .sp = try r.sym(4096, "sp"),
            .sact = try r.sym(4096, "sact"),
            .shout = try r.sym(4096, "shout"),
            .picks = try r.sym(4096, "picks"),
            .rw = try r.sym(4096, "rw"),
            .mix = try r.sym(4096, "mix"),
            .mixed = try r.sym(4096, "mixed"),
            .act = try r.sym(4096, "act"),
        };
        const pos = try r.sym(64, "pos");
        const pos_bb = try r.sym(64, "pos_bb");
        r.fs = .{
            .sem_begin = r.ids_val.sem_begin,
            .sem_end = r.ids_val.sem_end,
            .embed = try r.sym(4096, "w.embed"),
            .cb_emb = try r.sym(4096, "w.cb_emb"),
            .final_norm = try r.sym(4096, "w.final_norm"),
            .cand_head = try r.sym(4096, "w.cand_head"),
            .cand_ids = try r.sym(4096, "w.cand_ids"),
            .n_cand = 4097,
            .heads = undefined,
            .hlast = try r.sym(4096, "hlast"),
            .cand_logits = try r.sym(4096, "cand_logits"),
            .code_logits = try r.sym(4096, "code_logits"),
            .frame = try r.sym(64, "frame"),
            .frames_out = try r.sym(4096, "frames_out"),
            .cur_input = try r.sym(64, "cur_input"),
            .bb_input = try r.sym(64, "bb_input"),
            .window = try r.sym(64, "window"),
            .pos = pos,
            .pos_bb = pos_bb,
            .step = try r.sym(64, "step"),
            .count = try r.sym(64, "count"),
            .x = r.sc.x,
            .th = .{ try r.sym(4096, "th.0"), try r.sym(4096, "th.1") },
        };
        for (&r.fs.heads, 0..) |*h, hi| h.* = try r.symf(4096, "w.head.{d}", .{hi});
        for (0..cfg.layers) |li| {
            const is_full = (li % 4) == 3;
            r.kv_bb[li] = .{ try r.symf(4096, "kv_bb.{d}.k", .{li}), try r.symf(4096, "kv_bb.{d}.v", .{li}) };
            r.convs[li] = try r.symf(4096, "conv.{d}", .{li});
            r.gstates[li] = try r.symf(4096, "gstate.{d}", .{li});
            r.layers[li] = .{
                .full = is_full,
                .in_norm = try r.symf(64, "L{d}.in_norm", .{li}),
                .post_norm = try r.symf(64, "L{d}.post_norm", .{li}),
                .gdn = .{
                    .proj = try r.symf(64, "L{d}.gdn.proj", .{li}),
                    .conv = try r.symf(64, "L{d}.gdn.conv", .{li}),
                    .a_log = try r.symf(64, "L{d}.gdn.a_log", .{li}),
                    .dt_bias = try r.symf(64, "L{d}.gdn.dt_bias", .{li}),
                    .norm = try r.symf(64, "L{d}.gdn.norm", .{li}),
                    .out = try r.symf(64, "L{d}.gdn.out", .{li}),
                },
                .attn = .{
                    .qkv = try r.symf(64, "L{d}.attn.qkv", .{li}),
                    .q_norm = try r.symf(64, "L{d}.attn.q_norm", .{li}),
                    .k_norm = try r.symf(64, "L{d}.attn.k_norm", .{li}),
                    .o = try r.symf(64, "L{d}.attn.o", .{li}),
                },
                .moe_in = try r.symf(64, "L{d}.moe_in", .{li}),
                .shared_down = try r.symf(64, "L{d}.shared_down", .{li}),
            };
        }
        for (0..cfg.tower_layers) |ti| {
            r.kv_tw[ti] = .{ try r.symf(4096, "kv_tw.{d}.k", .{ti}), try r.symf(4096, "kv_tw.{d}.v", .{ti}) };
            r.tw_layers[ti] = .{
                .table = try r.symf(64, "T{d}.table", .{ti}),
                .enorm = try r.symf(64, "T{d}.enorm", .{ti}),
                .hnorm = try r.symf(64, "T{d}.hnorm", .{ti}),
                .eh = try r.symf(64, "T{d}.eh", .{ti}),
                .attn_norm = try r.symf(64, "T{d}.attn_norm", .{ti}),
                .qkv = try r.symf(64, "T{d}.qkv", .{ti}),
                .q_norm = try r.symf(64, "T{d}.q_norm", .{ti}),
                .k_norm = try r.symf(64, "T{d}.k_norm", .{ti}),
                .wo = try r.symf(64, "T{d}.wo", .{ti}),
                .ffn_norm = try r.symf(64, "T{d}.ffn_norm", .{ti}),
                .w13 = try r.symf(64, "T{d}.w13", .{ti}),
                .w2 = try r.symf(64, "T{d}.w2", .{ti}),
                .final_norm = try r.symf(64, "T{d}.final_norm", .{ti}),
            };
        }
        r.main_lane = .{ .name = "s0", .xn = r.sc.xn, .tmp = r.sc.tmp, .proj = r.sc.proj, .y = r.sc.y, .q = try r.sym(4096, "q"), .pos = pos };
        r.tw_lane = .{ .name = "s0", .xn = try r.sym(4096, "t_xn"), .tmp = try r.sym(4096, "t_tmp"), .proj = try r.sym(4096, "t_proj"), .y = try r.sym(4096, "t_y"), .q = try r.sym(4096, "t_q"), .pos = pos };
        r.tail_lane = r.tw_lane;
        r.tail_lane.name = "s1";
        r.fc_frame = try r.sym(64, "fc.frame");
        r.fc_picks = try r.sym(64, "fc.picks");
        r.uncond_buf = try r.sym(4096, "uncond");
        return r;
    }

    fn deinit(r: *Rec) void {
        for (r.labels.items) |l| r.gpa.free(l.name);
        r.labels.deinit(r.gpa);
        r.out.deinit(r.gpa);
    }

    fn sym(r: *Rec, size: u64, name: []const u8) !u64 {
        return r.symf(size, "{s}", .{name});
    }

    fn symf(r: *Rec, size: u64, comptime fmt: []const u8, args: anytype) !u64 {
        const base = r.next;
        r.next += std.mem.alignForward(u64, size, 256);
        const dup = try std.fmt.allocPrint(r.gpa, fmt, args);
        errdefer r.gpa.free(dup);
        try r.labels.append(r.gpa, .{ .base = base, .size = size, .name = dup });
        return base;
    }

    fn arg(r: *Rec, v: anytype) !void {
        const T = @TypeOf(v);
        if (T == RecLane) return r.out.print(r.gpa, " {s}", .{v.name});
        if (T == u64) return r.addr(v);
        if (T == bool) return r.out.appendSlice(r.gpa, if (v) " true" else " false");
        if (T == f32) return r.out.print(r.gpa, " {d:.6}", .{v});
        if (T == sched.QkLayout) return r.out.print(r.gpa, " lay({d},{d},{d},{d},{d},{d})", .{ v.q_off, v.q_head_stride, v.k_off, v.v_off, v.gate_off, v.gate_head_stride });
        if (T == sched.Sampling) return r.out.print(r.gpa, " smp({d:.2},{d},{d:.2},{d})", .{ v.temperature, v.top_k, v.top_p, v.seed });
        return r.out.print(r.gpa, " {d}", .{v});
    }

    fn addr(r: *Rec, a: u64) !void {
        if (a == 0) return r.out.appendSlice(r.gpa, " 0");
        for (r.labels.items) |l| if (a >= l.base and a < l.base + l.size) {
            if (a == l.base) return r.out.print(r.gpa, " {s}", .{l.name});
            return r.out.print(r.gpa, " {s}+{d}", .{ l.name, a - l.base });
        };
        return error.UnknownAddress;
    }

    fn log(r: *Rec, comptime op: []const u8, args: anytype) !void {
        try r.out.appendSlice(r.gpa, op);
        inline for (args) |a| try r.arg(a);
        try r.out.append(r.gpa, '\n');
    }

    pub fn scratch(r: *const Rec) Scratch {
        return r.sc;
    }
    pub fn ids(r: *const Rec) cfg.Ids {
        return r.ids_val;
    }
    pub fn cbEmb(r: *const Rec) u64 {
        return r.fs.cb_emb;
    }
    pub fn kvBB(r: *const Rec, li: usize) [2]u64 {
        return r.kv_bb[li];
    }
    pub fn kvTW(r: *const Rec, ti: usize) [2]u64 {
        return r.kv_tw[ti];
    }
    pub fn conv(r: *const Rec, li: usize) u64 {
        return r.convs[li];
    }
    pub fn gstate(r: *const Rec, li: usize) u64 {
        return r.gstates[li];
    }
    pub fn tower(r: *const Rec, ti: usize) wtn.TowerLayer {
        return r.tw_layers[ti];
    }
    pub fn backboneLayer(r: *const Rec, li: usize) sched.BackboneLayer {
        return r.layers[li];
    }
    pub fn frameState(r: *const Rec) sched.FrameState {
        return r.fs;
    }
    pub fn mainLane(r: *const Rec) RecLane {
        return r.main_lane;
    }
    pub fn towerLane(r: *const Rec, ts: RecLane) RecLane {
        var ln = r.tw_lane;
        ln.name = ts.name;
        return ln;
    }
    pub fn laneBB(r: *const Rec, pos: u64) RecLane {
        var ln = r.main_lane;
        ln.pos = pos;
        return ln;
    }

    pub fn admitSampling(r: *Rec, smp: sched.Sampling) !void {
        if (r.reject_top_k and !smp.greedy() and (smp.top_k < 1 or smp.top_k > 64)) return error.TopKUnsupportedOnMetal;
    }

    pub fn rmsnorm(r: *Rec, ln: RecLane, x: u64, x_str: usize, w: u64, out: u64, out_str: usize, rows: usize, cols: usize, eps: f32, f32_: bool) !void {
        try r.log("rmsnorm", .{ ln, x, x_str, w, out, out_str, rows, cols, eps, f32_ });
    }
    pub fn addRmsnorm(r: *Rec, ln: RecLane, x: u64, add: u64, add_str: usize, w: u64, out: u64, rows: usize, cols: usize, eps: f32) !void {
        try r.log("addRmsnorm", .{ ln, x, add, add_str, w, out, rows, cols, eps });
    }
    pub fn linear(r: *Rec, ln: RecLane, w: u64, in: u64, k_dim: usize, in_str: usize, n: usize, out: u64, out_str: usize, t: usize) !void {
        try r.log("linear", .{ ln, w, in, k_dim, in_str, n, out, out_str, t });
    }
    pub fn headLinear(r: *Rec, ln: RecLane, w: u64, in: u64, k_dim: usize, n: usize, out: u64) !void {
        try r.log("headLinear", .{ ln, w, in, k_dim, n, out });
    }
    pub fn attention(r: *Rec, ln: RecLane, t: usize, start: usize, lay: sched.QkLayout, qn: u64, kn: u64, kc: u64, vc: u64, interleaved: bool) !void {
        try r.log("attention", .{ ln, ln.proj, ln.q, ln.y, ln.pos, t, start, lay, qn, kn, kc, vc, interleaved });
    }
    pub fn convSilu(r: *Rec, ln: RecLane, proj: u64, ps: usize, t: usize, w: u64, state: u64, out: u64, ch: usize) !void {
        try r.log("convSilu", .{ ln, proj, ps, t, w, state, out, ch });
    }
    pub fn gdn(r: *Rec, ln: RecLane, conv_out: u64, proj: u64, ps: usize, t: usize, a_log: u64, dt_bias: u64, state: u64, o32: u64) !void {
        try r.log("gdn", .{ ln, conv_out, proj, ps, t, a_log, dt_bias, state, o32 });
    }
    pub fn gatedNorm(r: *Rec, ln: RecLane, o32: u64, proj: u64, ps: usize, w: u64, y: u64, t: usize, eps: f32) !void {
        try r.log("gatedNorm", .{ ln, o32, proj, ps, w, y, t, eps });
    }
    pub fn route(r: *Rec, ln: RecLane, li: usize, sp: u64, mp: usize, r_off: usize, picks: u64, rw: u64, t: usize) !void {
        try r.log("route", .{ ln, li, sp, mp, r_off, picks, rw, t });
    }
    pub fn swiglu(r: *Rec, ln: RecLane, src: u64, src_str: usize, off: usize, cols: usize, out_str: usize, dst: u64, t: usize) !void {
        try r.log("swiglu", .{ ln, src, src_str, off, cols, out_str, dst, t });
    }
    pub fn routedExperts(r: *Rec, ln: RecLane, li: usize, t: usize) !void {
        try r.log("routedExperts", .{ ln, li, t });
    }
    pub fn moeCombine(r: *Rec, ln: RecLane, li: usize, t: usize) !void {
        try r.log("moeCombine", .{ ln, li, t });
    }
    pub fn towerMix(r: *Rec, ln: RecLane, lf: u64, lfs: usize, code_col: usize, inf: u64, with_shared: bool, table: u64, cb_emb: u64, h: u64, enorm: u64, hnorm: u64, out: u64, hidden: usize, sem_begin: i32, sem_end: i32, cb_size: usize, eps: f32, t: usize) !void {
        try r.log("towerMix", .{ ln, lf, lfs, code_col, inf, with_shared, table, cb_emb, h, enorm, hnorm, out, hidden, sem_begin, sem_end, cb_size, eps, t });
    }
    pub fn cfgMix(r: *Rec, ln: RecLane, cond: u64, uncond: u64, n: usize, gamma: f32) !void {
        try r.log("cfgMix", .{ ln, cond, uncond, n, gamma });
    }
    pub fn argmax(r: *Rec, ln: RecLane, logits: u64, n: usize, ids_buf: u64, dst: u64, sem_begin: i32, cb_size: usize) !void {
        try r.log("argmax", .{ ln, logits, n, ids_buf, dst, sem_begin, cb_size });
    }
    pub fn copyI32(r: *Rec, ln: RecLane, src: u64, dst: u64, n: usize) !void {
        try r.log("copyI32", .{ ln, src, dst, n });
    }
    pub fn sampleMain(r: *Rec, ln: RecLane, logits: u64, n: usize, ids_buf: u64, window: u64, smp: sched.Sampling, step: u64, dst: u64, sem_begin: i32, cb_size: usize) !void {
        try r.log("sampleMain", .{ ln, logits, n, ids_buf, window, smp, step, dst, sem_begin, cb_size });
    }
    pub fn sampleCode(r: *Rec, ln: RecLane, logits: u64, cb_size: usize, smp: sched.Sampling, step: u64, slot: u32, dst: u64) !void {
        try r.log("sampleCode", .{ ln, logits, cb_size, smp, step, slot, dst });
    }
    pub fn nextInput(r: *Rec, ln: RecLane, frame: u64, bb_in: u64, pos: u64, pos_bb: u64) !void {
        try r.log("nextInput", .{ ln, frame, bb_in, pos, pos_bb });
    }
    pub fn forkTowerTail(r: *Rec, main_ln: RecLane, ts: RecLane, can_split: bool) !RecLane {
        try r.log("forkTowerTail", .{ main_ln, ts, can_split });
        return if (r.split_opt and can_split) r.tail_lane else ts;
    }
    pub fn recordTowerTailDone(r: *Rec, ts: RecLane, can_split: bool) !void {
        try r.log("recordTowerTailDone", .{ ts, can_split });
    }
    pub fn joinTowerTail(r: *Rec, main_ln: RecLane, can_split: bool) !void {
        try r.log("joinTowerTail", .{ main_ln, can_split });
    }
    pub fn embedBackbone(r: *Rec, ln: RecLane, bb_in: u64, embed: u64, cb_emb: u64, out: u64, t: usize, hidden: usize, sem_begin: i32, sem_end: i32, cb_size: usize) !void {
        try r.log("embedBackbone", .{ ln, bb_in, embed, cb_emb, out, t, hidden, sem_begin, sem_end, cb_size });
    }
    pub fn finishFrame(r: *Rec, ln: RecLane, frame: u64, frames_out: u64, cur_input: u64, window: u64, pos: u64, step: u64, count: u64) !void {
        try r.log("finishFrame", .{ ln, frame, frames_out, cur_input, window, pos, step, count });
    }
};

const ProbeRec = struct {
    gpa: std.mem.Allocator,
    names: std.ArrayList([]const u8) = .empty,

    fn deinit(p: *ProbeRec) void {
        for (p.names.items) |n| p.gpa.free(n);
        p.names.deinit(p.gpa);
    }

    fn tap(ctx: *anyopaque, name: []const u8, _: u64, _: usize, _: usize, _: bool) anyerror!void {
        const p: *ProbeRec = @ptrCast(@alignCast(ctx));
        try p.names.append(p.gpa, try p.gpa.dupe(u8, name));
    }
};

test "forward schedule: greedy frame call list is pinned to fixture" {
    var rec = try Rec.init(std.testing.allocator);
    defer rec.deinit();
    try sched.enqueueFrame(&rec, .{ .temperature = 0, .top_k = 1 }, null, null);
    try std.testing.expectEqualStrings(pinned_frame_calls, rec.out.items);
}

test "forward schedule: prompt backbone and tower chunks keep layouts and layer params" {
    var rec = try Rec.init(std.testing.allocator);
    defer rec.deinit();
    try sched.backboneLayer(&rec, rec.laneBB(rec.fs.pos), 0, 4, 12);
    try sched.backboneLayer(&rec, rec.laneBB(rec.fs.pos), 3, 4, 12);
    try sched.towerLayer(&rec, rec.tw_lane, 0, 5, 20, rec.fs.hlast, rec.fs.th[0], rec.fs.frame, cfg.frame_width, rec.fs.cur_input);
    try sched.towerLayer(&rec, rec.tw_lane, 4, 5, 20, rec.fs.th[1], rec.fs.th[0], rec.fs.frame, cfg.frame_width, rec.fs.cur_input);
    try sched.towerLayer(&rec, rec.tw_lane, 5, 5, 20, rec.fs.th[0], rec.fs.th[1], rec.fs.frame, cfg.frame_width, rec.fs.cur_input);
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "convSilu s0 proj 12352 4 L0.gdn.conv conv.0 conv_out 8192") != null);
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "attention s0 proj q y pos 4 12 lay(0,512,8192,8704,256,512) L3.attn.q_norm L3.attn.k_norm kv_bb.3.k kv_bb.3.v false") != null);
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "towerMix s0 frame 11 1 cur_input true T0.table") != null);
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "towerMix s0 frame 11 1 cur_input false T4.table") != null);
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "towerMix s0 frame 11 2 cur_input false T5.table") != null);
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "attention s0 t_proj t_q t_y pos 5 20 lay(0,256,8192,8704,4096,256) T4.q_norm T4.k_norm kv_tw.4.k kv_tw.4.v true") != null);
}

test "forward schedule: guided sampled frame with probe disables stream split and visits all probes" {
    var rec = try Rec.init(std.testing.allocator);
    defer rec.deinit();
    var pr: ProbeRec = .{ .gpa = std.testing.allocator };
    defer pr.deinit();
    const probe: sched.Probe = .{ .ctx = &pr, .f = ProbeRec.tap };
    try sched.enqueueFrameGuided(&rec, .{ .temperature = 1.0, .top_k = 30, .top_p = 0.9, .seed = 7 }, probe, null, .{ .unconditioned = rec.uncond_buf, .gamma = 2.0 });
    try std.testing.expectEqual(@as(usize, 23), pr.names.items.len);
    try std.testing.expectEqualStrings("tower_decode0.candidate_logits", pr.names.items[0]);
    try std.testing.expectEqualStrings("tower_decode0.layer12", pr.names.items[21]);
    try std.testing.expectEqualStrings("tower_decode0.head8_logits", pr.names.items[22]);
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "cfgMix s0 cand_logits uncond 4097 2.000000") != null);
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "forkTowerTail s0 s0 false") != null);
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "sampleCode s0 code_logits 4096 smp(1.00,30,0.90,7) step 10 frame+40") != null);
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "s1") == null);
}

test "forward schedule: forced frame argmaxes picks and copies forced token slots" {
    var rec = try Rec.init(std.testing.allocator);
    defer rec.deinit();
    try sched.enqueueFrame(&rec, .{ .temperature = 0, .top_k = 1 }, null, .{ .frame = rec.fc_frame, .picks = rec.fc_picks });
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "argmax s0 cand_logits 4097 w.cand_ids fc.picks 1000 4096\ncopyI32 s0 fc.frame frame 2\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, rec.out.items, "argmax s1 code_logits 4096 0 fc.picks+40 0 0\ncopyI32 s1 fc.frame+40 frame+40 1\n") != null);
}

test "forward schedule: sampling admission rejects before launching any kernel" {
    var rec = try Rec.init(std.testing.allocator);
    defer rec.deinit();
    rec.reject_top_k = true;
    try std.testing.expectError(error.TopKUnsupportedOnMetal, sched.enqueueFrame(&rec, .{ .temperature = 1.0, .top_k = 128, .top_p = 0.9, .seed = 1 }, null, null));
    try std.testing.expectEqual(@as(usize, 0), rec.out.items.len);
}
