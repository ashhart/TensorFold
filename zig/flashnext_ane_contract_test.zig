//! Flash Next ANE pack and merge cases through gates 1-4 on a CPU transcription, their registration and launch records.
const std = @import("std");
const contract = @import("contract");
const sources = @import("kernel_sources");
const common = @import("src/families/flashnext/ane_contract.zig");
const m = common.math;
const g = contract.gates;
const t = std.testing;
const a = t.allocator;

fn get(bytes: []const u8, i: usize) u16 {
    return std.mem.readInt(u16, bytes[2 * i ..][0..2], .little);
}

fn set(bytes: []u8, i: usize, v: u16) void {
    std.mem.writeInt(u16, bytes[2 * i ..][0..2], v, .little);
}

fn silu(x: f32) f32 {
    return m.bfValue(m.bfBits(x / (1 + @exp(-x))));
}

/// fn_ane.metal's kernels and pf_act transcribed per thread, each planted control's edit applied the same way.
const Cpu = struct {
    pub const Rig = @import("tests/qwen4/contract_rig.zig").HostRig;
    in: []u8 = &.{},
    out: []u8 = &.{},

    pub fn deinit(_: *Cpu) void {}

    pub fn bind(b: *Cpu, r: *Rig, f: m.Fixture) !void {
        const in = std.mem.sliceAsBytes(if (f.variant.kind == .pack) f.x else f.planes);
        b.in = try r.add(in, in.len);
        b.out = try r.add(null, f.count() * 2);
        if (f.variant.kind == .merge) @memcpy(b.out, std.mem.sliceAsBytes(f.act));
    }

    pub fn launch(b: *Cpu, _: *Rig, f: m.Fixture, control: m.Control) !void {
        const geo = f.variant.geometry;
        const c = geo.columns;
        for (0..f.used) |si| for (0..m.width) |mm| {
            const r = si * m.width + mm;
            if (f.variant.kind == .pack) {
                for (0..geo.hidden) |k| {
                    const y = (si * geo.hidden + k) * m.width + mm;
                    if (r >= f.rows) {
                        set(b.out, y, if (control == .tail) 0x3c00 else 0);
                        continue;
                    }
                    const x = m.bfValue(get(b.in, r * geo.hidden + k));
                    set(b.out, y, @bitCast(@as(f16, @floatCast(if (control == .nan and std.math.isNan(x)) 0 else x))));
                    if (control == .input) set(b.in, r * geo.hidden + k, 0);
                }
                continue;
            }
            if (r >= f.rows and control != .tail) continue;
            const at = si * 2 * c * m.width + mm;
            for (0..c) |i| {
                const gh = m.halfValue(get(b.in, at + i * m.width));
                const gate = if (control == .nan and std.math.isNan(gh)) 0 else m.bfValue(m.bfBits(gh));
                const up = m.bfValue(m.bfBits(m.halfValue(get(b.in, at + (c + i) * m.width))));
                if (control == .input) set(b.in, at + i * m.width, 0);
                set(b.out, r * geo.shared + i, m.bfBits(silu(gate) * up));
            }
        };
    }

    pub fn act(_: *Cpu, _: *Rig, gate: []const u16, up: []const u16, out: []u16) !void {
        for (gate, up, out) |gv, uv, *o| o.* = m.bfBits(silu(m.bfValue(gv)) * m.bfValue(uv));
    }
};

const Case = common.Case(contract, Cpu);

test "Flash Next ANE contract: every case passes gates 1-3 and every planted control goes red on the CPU transcription" {
    const old = g.quiet;
    g.quiet = true;
    defer g.quiet = old;
    var controls: usize = 0;
    for (m.variants) |v| for (m.controlsOf(v)) |control| {
        var case: Case = .{ .a = a, .rig = .{}, .backend = .{}, .variant = v, .control = control };
        defer case.deinit();
        const k = case.kernel();
        try t.expectEqual(v.identical, k.spec.replaces != null);
        try t.expect(std.mem.indexOf(u8, k.spec.name, m.function(v.kind)) != null);
        if (k.control) |gate| {
            controls += 1;
            try t.expect(std.mem.startsWith(u8, k.spec.name, "control: "));
            try t.expectEqual(g.Verdict.fail, try g.one(a, gate, k, 0x6467));
            continue;
        }
        for ([_]g.Gate{ .nonfinite, .repeat, .shapes }) |gate| {
            const verdict = try g.one(a, gate, k, 0x6467);
            if (verdict != .pass) std.debug.print("ANE case {s}: {t}\n", .{ k.spec.name, gate });
            try t.expectEqual(g.Verdict.pass, verdict);
        }
        try t.expectEqual(g.Verdict.na, try g.one(a, .sums, k, 0x6467));
    };
    try t.expectEqual(@as(usize, 3 * 2 * m.geometries.len), controls);
}

test "Flash Next ANE contract: shapes cover 128-row slices, a partial last slice and both admitted widths" {
    const policy = @import("src/families/flashnext/ane_policy.zig");
    const shape = @import("flashnext_memory").shape;
    try t.expect(!policy.exact_output_qualified);
    try t.expectEqual(@as(usize, @import("metal").ane_share.width), m.width);
    try t.expectEqual(@as(usize, @import("src/families/flashnext/ane_share.zig").slices) * m.width, m.max_rows);
    try t.expectEqual(@as(usize, 640), shape.flashnext_125b.shared_width);
    try t.expectEqual(@as(usize, 512), shape.qwen4_35b.shared_width);
    for (m.geometries) |geo| try t.expect(policy.requested(@intCast(geo.columns), geo.shared));
    var partial = false;
    var multi = false;
    for (common.served_rows) |rows| {
        partial = partial or (rows > m.width and rows % m.width != 0);
        multi = multi or rows > 2 * m.width;
    }
    try t.expect(partial and multi);
}

test "Flash Next ANE contract: each control plants once in the shipped source and pf_act's baseline is cut whole" {
    for ([_]m.Kind{ .pack, .merge }) |kind| for (std.enums.values(m.Control)) |control| {
        const text = try m.source(a, sources.flashnext_ane, kind, control);
        defer a.free(text);
        try t.expectEqual(control == .production, std.mem.eql(u8, text, sources.flashnext_ane));
        if (control != .production) try t.expectError(error.ControlNotPlanted, m.source(a, text, kind, control));
    };
    const act = try m.actSource(a, sources.flashnext_prompt);
    defer a.free(act);
    try t.expect(std.mem.indexOf(u8, act, "inline float pf_bsilu(float x) { return float(bfloat(x / (1.0f + metal::exp(-x)))); }") != null);
    try t.expect(std.mem.endsWith(u8, act, "A[i] = bfloat(pf_bsilu(float(G[i])) * float(U[i]));\n}\n"));
    try t.expect(std.mem.indexOf(u8, sources.flashnext_ane, "bfloat16_t(float(bfloat16_t(g / (1.0f + metal::exp(-g)))) * u)") != null);
}

test "Flash Next ANE contract: the Metal runner collects the suite and both launches are registered as dispatched" {
    const main = @embedFile("tests/contract/metal_main.zig");
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, main, "try flashnext_ane.collect(o.only);"));
    const resolver = @embedFile("tests/contract/metal_limits.zig");
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, resolver, "@import(\"metal_flashnext_ane_limits.zig\").launchOf(d, fun, assemble)"));
    const prompt = @embedFile("src/families/flashnext/replay_prompt.zig");
    const suite = @embedFile("tests/contract/metal_flashnext_ane.zig");
    var found: usize = 0;
    for (contract.registry.all_metal) |d| if (std.mem.startsWith(u8, d.name, "flashnext ane ")) {
        found += 1;
        const pack = std.mem.endsWith(u8, d.name, " fnext_ane_pack");
        try t.expect(pack or std.mem.endsWith(u8, d.name, " fnext_ane_merge"));
        try t.expectEqual(@as(u32, if (pack) 128 else 64), d.threads);
        try t.expect(d.tg_memory == 0 and d.reserved == d.threads);
        try t.expectEqual(@as(usize, 0), try contract.registry.checkMetal(a, &.{d}, true));
        const grids: [2][]const u8 = if (pack)
            .{ "mtl.Size.of(ane_share.width, d, 1), mtl.Size.of(128, 1, 1)", "mtl.Size.of(m.width, geo.hidden, 1), mtl.Size.of(128, 1, 1)" }
        else
            .{ "mtl.Size.of(sh.columns, ane_share.width, 1), mtl.Size.of(64, 1, 1)", "mtl.Size.of(geo.columns, m.width, 1), mtl.Size.of(64, 1, 1)" };
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, prompt, grids[0]));
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, suite, grids[1]));
    };
    try t.expectEqual(@as(usize, 2), found);
}

test "Flash Next ANE contract: the collector's enumeration is 18 cases and every case names a registered launch" {
    const suite = @embedFile("tests/contract/metal_flashnext_ane.zig");
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, suite, "for (m.variants) |v| for (m.controlsOf(v)) |control| {"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, suite, "try s.kernels.append(s.a, case.kernel());"));
    var total: usize = 0;
    var production: usize = 0;
    var covered = [_]usize{ 0, 0 };
    for (m.variants) |v| for (m.controlsOf(v)) |control| {
        var buf: [160]u8 = undefined;
        const name = m.label(&buf, v, control);
        const bare = if (std.mem.startsWith(u8, name, "control: ")) name["control: ".len..] else name;
        try t.expectEqual(control != .production, bare.len != name.len);
        var launches: usize = 0;
        for (contract.registry.all_metal) |d| {
            if (!std.mem.startsWith(u8, d.name, "flashnext ane ") or !std.mem.startsWith(u8, bare, d.name) or bare[d.name.len] != ' ') continue;
            launches += 1;
            if (control == .production) covered[@backingInt(v.kind)] += 1;
        }
        try t.expectEqual(@as(usize, 1), launches);
        total += 1;
        if (control == .production) production += 1;
    };
    try t.expectEqual(@as(usize, 9 * m.geometries.len), total);
    try t.expectEqual(@as(usize, 3 * m.geometries.len), production);
    try t.expectEqual(@as(usize, m.geometries.len), covered[@backingInt(m.Kind.pack)]);
    try t.expectEqual(@as(usize, 2 * m.geometries.len), covered[@backingInt(m.Kind.merge)]);
}

test "Flash Next ANE default-off: the shared down projection's width is the expert width on every admitted shape" {
    const shape = @import("flashnext_memory").shape;
    for ([_]@TypeOf(shape.flashnext_125b){ shape.flashnext_125b, shape.qwen4_35b }) |s| try t.expectEqual(s.expert_width, s.shared_width);
    const prompt = @embedFile("src/families/flashnext/replay_prompt.zig");
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, prompt, "p.qmm(b.sa, .{ L.ex[15], L.ex[16], L.ex[17] }, s.shared_width, d, rows,"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, prompt, "p.qmm(b.mixed, .{ L.ex[6], L.ex[7], L.ex[8] }, d, ew, rows, b.sg, 0);"));
}
