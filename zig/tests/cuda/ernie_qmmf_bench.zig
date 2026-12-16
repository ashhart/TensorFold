//! ERNIE 5.5 rank-zero projection shapes. Compare the non-PDL lane, the forced tile and dispatch on the same data.
const std = @import("std");
const cuda = @import("cuda");
const q = cuda.qmmf;
const check = @import("check.zig");
const fx = @import("ernie_qmmf_fixture.zig");
const Fixture = fx.Fixture;
const bf16 = @import("ernie5_5").qmmf_bf16;
const Prompt = @import("ernie5_5").qmmf_bulk.Bulk;
const timed = [_]usize{
    256, 387, 393, 512,  655,  671,  679,  681,  768,  805,  810,  828,  832,  909,
    915, 976, 977, 1024, 1280, 1536, 1829, 1834, 1852, 1856, 2000, 2001, 2048,
};
const rows = [_]usize{ 1, 6, 15, 31, 36, 37, 45, 54, 511, 513, 769, 1023, 1025, 2047 } ++ timed;
const Arm = enum(usize) { lane, tile, selected };
const arms = [_]Arm{ .lane, .tile, .selected };
const Times = [arms.len]f64;
const rounds = 5;
const reps = 10;

const Bench = struct {
    gpu: check.Gpu,
    s: cuda.Stream,
    base: *const q.Lane,
    enabled: *const q.Lane,
    fp: Prompt,
    t0: cuda.Event,
    t1: cuda.Event,

    fn selected(b: *const Bench, f: *const Fixture, m: usize) bool {
        if (f.w.mode == .bf16) {
            const lane = bf16.laneFor(b.base, b.enabled, m, f.w, f.h.out, f.h.stride());
            return lane.usesPrompt(m, f.w);
        }
        return Prompt.uses(m, f.w, f.h.out, f.h.stride());
    }

    // Independent shape predicate for the fixture, including pinned and strided projections.
    fn expected(f: *const Fixture, m: usize) bool {
        const w = f.w;
        const out = f.h.out;
        const ldx = f.h.stride();
        if (w.mode == .bf16)
            return m >= 512 and w.n == 1024 and w.k == 4096 and q.slices(w) == 8 and out == .f32 and ldx == 4096;
        if (m != 1024 and m != 2048) return false;
        if (w.mode != .fp8g or w.npad < w.n or w.npad % 128 != 0) return false;
        const n = w.n;
        const sk = q.slices(w);
        if (ldx != w.k and !(ldx == 16384 and w.k == 4096 and n == 1024)) return false;
        if (out == .f32)
            return n == 4096 and sk == 4 and (w.k == 4096 or w.k == 7168 or w.k == 8192);
        return switch (w.k) {
            4096 => switch (n) {
                512, 576, 2048 => sk == 8 and m == 1024,
                1024 => sk == 8 and m == 2048,
                7168 => sk == 1,
                else => false,
            },
            2048 => n == 4096 and sk == 4,
            1024 => switch (n) {
                4096 => sk == 2,
                8192 => sk == 2 or (sk == 1 and m == 2048),
                16384 => sk == 1,
                else => false,
            },
            else => false,
        };
    }

    /// The BF16 probes all have eight slices. Force K64 even for the two shapes the size gate rejects.
    fn bf16Tile(b: *const Bench, f: *const Fixture, m: usize, y: u64) !void {
        const w = f.w;
        const sk = q.slices(w);
        if (sk != 8) return error.InvalidBf16Probe;
        const fun = b.enabled.prompt.?[@backingInt(f.h.out)][1];
        const band = @max(1, @min((m + 127) / 128, (12 << 20) / (128 * f.h.k * 2)));
        var a: cuda.Args = .{};
        a.add(f.inputPtr());
        a.add(w.codes);
        a.add(w.scales);
        a.add(w.scale);
        a.add(y);
        a.add(@as(u64, 0));
        inline for (.{ m, w.n, w.k, sk, w.npad, f.h.stride(), band }) |v| a.add(@as(i32, @intCast(v)));
        try cuda.launch.launch(fun, .{
            .grid = .{ .x = @intCast(q.promptBlocks(m, w.n)), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
            .shared = q.prompt_shared,
            .pdl = false,
        }, b.s, &a);
    }

    fn launch(b: *const Bench, f: *const Fixture, m: usize, arm: Arm) !void {
        const y = f.outputs[@backingInt(arm)].ptr + fx.guard;
        const x = f.inputPtr();
        const ld = f.h.stride();
        const out = f.h.out;
        switch (arm) {
            .lane => try b.base.matmulOut(b.s, x, ld, m, f.w, y, out, 0),
            .tile => if (f.w.mode == .bf16)
                try b.bf16Tile(f, m, y)
            else
                try b.fp.tile(b.s, x, ld, m, f.w, y, out),
            .selected => {
                const lane = bf16.laneFor(b.base, b.enabled, m, f.w, out, ld);
                try b.fp.matmulOut(lane, b.s, x, ld, m, f.w, y, out, 0);
            },
        }
    }

    fn compare(b: *const Bench, f: *const Fixture, m: usize) !void {
        try b.s.synchronize();
        const len = f.h.bytes(m);
        const a = b.gpu.gpa;
        const want = try a.alloc(u8, len);
        defer a.free(want);
        const got = try a.alloc(u8, len);
        defer a.free(got);
        for (f.outputs, arms, 0..) |buf, arm, i| {
            const mark = poison(i);
            var guard: [fx.guard]u8 = undefined;
            for ([_]usize{ 0, fx.guard + len }) |off| {
                try buf.download(off, &guard);
                if (!std.mem.allEqual(u8, &guard, mark)) {
                    std.debug.print("CHECK site={s} M={d} arm={t} bytes=DIFFER guard={d}\n", .{ f.h.name, m, arm, off });
                    return error.GuardMismatch;
                }
            }
            if (arm == .lane) {
                try buf.download(fx.guard, want);
                continue;
            }
            try buf.download(fx.guard, got);
            if (std.mem.indexOfDiff(u8, want, got)) |at| {
                std.debug.print("CHECK site={s} M={d} arm={t} bytes=DIFFER offset={d} lane={d} got={d}\n", .{ f.h.name, m, arm, at, want[at], got[at] });
                return error.ProjectionMismatch;
            }
        }
    }

    fn verify(b: *const Bench, f: *const Fixture, m: usize) !void {
        const h = f.h;
        const use = b.selected(f, m);
        const want = expected(f, m);
        if (use != want or b.base.usesPrompt(m, f.w)) {
            std.debug.print("CHECK site={s} M={d} expected={} selected={} dispatch=DIFFER\n", .{ h.name, m, want, use });
            return error.DispatchMismatch;
        }
        for (f.outputs, arms, 0..) |buf, arm, i| {
            try buf.fill8(poison(i), b.s.handle);
            try b.launch(f, m, arm);
        }
        try b.compare(f, m);
    }

    fn time(b: *const Bench, f: *const Fixture, m: usize, arm: Arm) !f64 {
        for (0..3) |_| try b.launch(f, m, arm);
        try b.t0.record(b.s);
        for (0..reps) |_| try b.launch(f, m, arm);
        try b.t1.record(b.s);
        try b.t1.synchronize();
        const us = @as(f64, try cuda.Event.elapsedMs(b.t0, b.t1)) * 1000 / reps;
        if (!std.math.isFinite(us) or us <= 0) return error.InvalidTime;
        return us;
    }

    fn measure(b: *const Bench, f: *const Fixture, m: usize) !Times {
        var values: [arms.len][rounds]f64 = undefined;
        for (0..rounds) |round| for (0..arms.len) |j| {
            const i = (round + j) % arms.len;
            values[i][round] = try b.time(f, m, arms[i]);
        };
        try b.compare(f, m);
        var med: Times = undefined;
        for (&med, &values) |*t, *v| t.* = check.median(v);
        return med;
    }
};

fn poison(i: usize) u8 {
    return ([_]u8{ 0xa5, 0x5a, 0xcc })[i];
}

const Fault = enum { second_scale, lost_pin };

/// One isolated nonzero term witnesses the wrong scale. A second slice loses the final one in (-2^25 + 1).
fn control(b: *const Bench, f: *Fixture, fault: Fault) !void {
    const a = b.gpu.gpa;
    const x = try a.alloc(u16, f.h.k);
    defer a.free(x);
    @memset(x, 0);
    const scales = try a.alloc(f32, f.scales.?.len / 4);
    defer a.free(scales);
    @memset(scales, 1);
    switch (fault) {
        .second_scale => {
            x[64] = 0x3f80;
            for (0..f.h.n / 64) |tile| {
                const start = (tile * (f.h.k / 64) + 2) * 64;
                @memset(scales[start..][0..128], 2);
            }
        },
        .lost_pin => {
            x[0] = 0x4c00;
            x[512] = 0xcc00;
            x[576] = 0x3f80;
        },
    }
    try f.codes.fill8(0x38, b.s.handle);
    try b.s.synchronize();
    try f.input.upload(0, std.mem.sliceAsBytes(x));
    try f.scales.?.upload(0, std.mem.sliceAsBytes(scales));
    try b.verify(f, 1024);
    const original = f.w;
    defer f.w = original;
    switch (fault) {
        .second_scale => {
            const at = (f.h.k / 64 + 1) * 64;
            @memcpy(scales[at..][0..64], scales[at + 64 ..][0..64]);
            try f.scales.?.upload(0, std.mem.sliceAsBytes(scales));
        },
        .lost_pin => {
            f.w.sk = 0;
            if (q.slices(original) != 1 or q.slices(f.w) != 2) return error.NoSplitWitness;
        },
    }
    try b.launch(f, 1024, .tile);
    try b.s.synchronize();
    const off = fx.guard + @as(usize, if (fault == .second_scale) 64 * 2 else 0);
    var ref: u16 = 0;
    var got: u16 = 0;
    try f.outputs[0].download(off, std.mem.asBytes(&ref));
    try f.outputs[1].download(off, std.mem.asBytes(&got));
    const red = ref == 0x3f80 and got == @as(u16, if (fault == .second_scale) 0x4000 else 0);
    std.debug.print("CONTROL name={t} site={s} expected=0x{x} got=0x{x} red={}\n", .{ fault, f.h.name, ref, got, red });
    if (!red) return error.ControlMissed;
}

fn resources(gpu: check.Gpu, fp: Prompt, sm: u32) !bool {
    const cubin = @import("core").contract.cubin;
    const images = try cubin.images(gpu.gpa, cuda.kernels.qmmf);
    defer cubin.freeImages(gpu.gpa, images);
    const elf = for (images) |im| {
        if (im.sm == sm) break im.elf;
    } else return error.MissingImage;
    var clean = true;
    for (fp.fns, Prompt.symbols, 0..) |f, name, id| {
        const stack = try @import("ernie_qmmf_frame.zig").bytes(elf, name);
        const local = try f.attribute(.local_size_bytes);
        const blocks = try f.occupancy(Prompt.threads, Prompt.shared(id));
        const ok = stack != null and stack.? == 0 and local == 0 and blocks > 0;
        clean = clean and ok;
        std.debug.print("RESOURCE symbol={s} sm={d} regs={d} STACK={?d} LOCAL={d} static={d} dynamic={d} threads={d} blocks={d} clean={}\n", .{
            name, sm, try f.attribute(.num_regs), stack, local, try f.attribute(.shared_size_bytes), Prompt.shared(id), Prompt.threads, blocks, ok,
        });
    }
    return clean;
}

/// All timed lane launches use 64-row blocks, either unsplit or fused at 256 rows and above.
fn result(b: *const Bench, f: *const Fixture, m: usize, raw: Times) !Times {
    const h = f.h;
    const sk = q.slices(f.w);
    const use = b.selected(f, m);
    // An unchanged launch contributes exactly zero. Keep its independent timing for diagnostics only.
    const lane2: ?f64 = if (use) null else raw[2];
    const t: Times = .{ raw[0], raw[1], if (use) raw[2] else raw[0] };
    const p = q.planFor(m, f.w, true);
    if (p.bm != 64 or p.cluster or p.reduce) return error.UnexpectedTimedDispatch;
    const narrow = h.mode == .bf16 and h.n == 128;
    const name: []const u8 = if (h.mode == .bf16 and use)
        q.promptSymbol(.f32, true)
    else if (narrow)
        "tf_qmmf_bf16_prompt_k64_smtot"
    else if (h.mode == .bf16)
        q.symbol(.bf16, 64, false, true, true)
    else if (use)
        Prompt.symbols[Prompt.index(f.w, h.out).?]
    else if (h.out == .f32)
        q.symbol(.fp8g, 64, false, true, true)
    else if (p.fused)
        q.symbol(.fp8g, 64, false, true, false)
    else
        q.symbol(.fp8g, 64, false, false, false);
    const grid = if (use) q.promptBlocks(m, h.n) else if (narrow) (m + 63) / 64 else ((m + 63) / 64) * ((h.n + 63) / 64);
    std.debug.print("RESULT site={s} mode={t} M={d} N={d} K={d} SK={d} pin={d} Out={t} ldx={d} start={d} calls={d} selected={s} symbol={s} grid={d}x1x1 lane_us={d:.4} tile_us={d:.4} selected_us={d:.4} lane2_us={?d:.4} bytes=equal\n", .{
        h.name, h.mode, m, h.n, h.k, sk, f.w.sk, h.out, h.stride(), h.start(), h.calls, if (use) "tile" else "lane", name, grid, t[0], t[1], t[2], lane2,
    });
    return t;
}

const Total = struct {
    calls: usize = 0,
    us: Times = @splat(0),

    fn add(self: *Total, t: Times, calls: usize) void {
        self.calls += calls;
        for (&self.us, t) |*v, val| v.* += val * @as(f64, @floatFromInt(calls));
    }

    fn print(self: Total, m: usize, group: []const u8) void {
        std.debug.print("SUM M={d} group={s} calls={d} lane_ms={d:.6} tile_ms={d:.6} selected_ms={d:.6} saved_ms={d:.6}\n", .{
            m, group, self.calls, self.us[0] / 1000, self.us[1] / 1000, self.us[2] / 1000, (self.us[0] - self.us[2]) / 1000,
        });
    }
};

pub fn run(gpu: check.Gpu) !void {
    const sm: u32 = @intCast(try gpu.ctx.capability());
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var lane = try q.Lane.load(gpu.d, sm / 10);
    defer lane.unload();
    const fp = try Prompt.load(&lane, gpu.ctx);
    const enabled = try bf16.load(&lane, gpu.d);
    if (enabled.prompt_sms != 48 or lane.bf16_prompt_k64 == null) return error.ExpectedGb10Lane;
    if (lane.pdl or lane.quarter_below != 0) return error.ExpectedGb10Lane;
    const clean = try resources(gpu, fp, sm);
    var t0 = try cuda.Event.init(gpu.d, true);
    defer t0.deinit();
    var t1 = try cuda.Event.init(gpu.d, true);
    defer t1.deinit();
    const b: Bench = .{ .gpu = gpu, .s = s, .base = &lane, .enabled = &enabled, .fp = fp, .t0 = t0, .t1 = t1 };
    var totals: [timed.len][2]Total = @splat(@splat(.{}));
    var checks: usize = 0;
    var caught: usize = 0;
    for (fx.shapes) |h| {
        var f = try Fixture.init(gpu, h);
        defer f.deinit();
        for (rows) |m| {
            try b.verify(&f, m);
            checks += 1;
            for (timed, 0..) |size, j| {
                if (size != m) continue;
                const t = try result(&b, &f, m, try b.measure(&f, m));
                totals[j][@intFromBool(h.mode == .bf16)].add(t, h.calls);
            }
        }
        if (std.mem.eql(u8, h.name, "H1")) {
            try control(&b, &f, .second_scale);
            caught += 1;
        }
        if (std.mem.eql(u8, h.name, "D6")) {
            try control(&b, &f, .lost_pin);
            caught += 1;
        }
    }
    for (timed, totals) |m, t| {
        if (t[0].calls != 582 or t[1].calls != 79) return error.BadWeights;
        t[0].print(m, "FP8G");
        t[1].print(m, "A");
    }
    std.debug.print("CHECK sites={d} rows={d} cases={d} arms={d} bytes=equal controls={d}/2 resources_ok={} rounds={d} reps={d}\n", .{
        fx.shapes.len, rows.len, checks, arms.len, caught, clean, rounds, reps,
    });
    if (caught != 2 or checks != fx.shapes.len * rows.len) return error.IncompleteCheck;
    if (!clean) return error.ResourceLimit;
    check.pass("ernie-qmmf-bench: lane, forced tile and selected output agree; both controls caught", .{});
}
