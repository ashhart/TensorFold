const std = @import("std");
const la = @import("loop_adapter.zig");
const ref = @import("loop_adapter_ref.zig");

const tt = std.testing;

test "the published sidecar reads nested under loop_config; Strata's flat keys read too" {
    const nested =
        \\{"version":3,"arch":"qwen4_exp","loop_config":{"core_start":16,"core_end":32,"num_passes":4,"mode":"gated_workspace",
        \\"lora_alpha":32.0,"coda_lora_layers":8,"per_pass_conditioning":true,"t_max":null,"max_passes":8},"step":200}
    ;
    const doc = try std.json.parseFromSlice(std.json.Value, tt.allocator, nested, .{});
    defer doc.deinit();
    const c = try la.parseConfig(doc.value);
    try tt.expectEqual(@as(usize, 16), c.core_start);
    try tt.expectEqual(@as(usize, 32), c.core_end);
    try tt.expectEqual(@as(?usize, null), c.t_max);
    try tt.expectEqual(@as(?usize, null), c.maxSlot());
    try tt.expectEqual(@as(?usize, 4), c.num_passes);
    try tt.expect(!c.deeperThanTrained(4) and c.deeperThanTrained(5));
    const flat = try std.json.parseFromSlice(std.json.Value, tt.allocator, "{\"core_start\":8,\"core_end\":24,\"t_max\":3}", .{});
    defer flat.deinit();
    const c2 = try la.parseConfig(flat.value);
    try tt.expect(!c2.deeperThanTrained(8)); // no num_passes: nothing to compare
    try tt.expectEqual(@as(usize, 8), c2.core_start);
    try tt.expectEqual(@as(?usize, 1), c2.maxSlot());
    const bad = try std.json.parseFromSlice(std.json.Value, tt.allocator, "{\"loop_config\":{\"mode\":\"anchor_reset\"}}", .{});
    defer bad.deinit();
    try tt.expectError(error.UnsupportedLoopMode, la.parseConfig(bad.value));
}

test "T = 1 is the stock order; T = 2 runs the core twice with the entry, mixers and checkpoints in place" {
    const c: la.Config = .{};
    const one = try la.schedule(tt.allocator, c, 48, 1);
    defer tt.allocator.free(one);
    try tt.expectEqual(@as(usize, 48), one.len);
    for (one, 0..) |s, i| {
        try tt.expectEqual(@as(u16, @intCast(i)), s.layer);
        try tt.expect(!s.materialize() and s.pass == 0);
    }
    const two = try la.schedule(tt.allocator, c, 48, 2);
    defer tt.allocator.free(two);
    try tt.expectEqual(@as(usize, 64), two.len);
    try tt.expect(two[16].save_anchor and two[16].layer == 16 and two[16].pass == 0);
    try tt.expect(two[32].layer == 16 and two[32].pass == 1 and two[32].save_mprev and two[32].entry and two[32].mixer);
    try tt.expect(two[33].layer == 17 and two[33].mixer and !two[33].entry and two[33].core_step.? == 1);
    try tt.expect(two[47].layer == 31 and two[47].pass == 1);
    try tt.expect(two[48].layer == 32 and two[48].pass == 0 and !two[48].materialize());
    const three = try la.schedule(tt.allocator, c, 48, 3);
    defer tt.allocator.free(three);
    try tt.expectEqual(@as(usize, 80), three.len);
    try tt.expect(three[48].layer == 16 and three[48].pass == 2 and three[48].entry);
    const slots = la.extraSlots(c, .{}, 2);
    try tt.expectEqual(@as(usize, 12), slots.linear);
    try tt.expectEqual(@as(usize, 4), slots.attn);
}

test "a draft's extra DeltaNet slots follow the sequence's: pass-major, the core's DeltaNet layers in order" {
    const c: la.Config = .{};
    var out: [64]la.LinearSlot = undefined;
    const n = try la.extraLinear(&out, c, .{}, 3);
    try tt.expectEqual(la.extraSlots(c, .{}, 3).linear, n);
    try tt.expectEqual(@as(usize, 24), n);
    try tt.expectEqual(la.LinearSlot{ .pass = 1, .layer = 16 }, out[0]);
    try tt.expectEqual(la.LinearSlot{ .pass = 1, .layer = 17 }, out[1]);
    try tt.expectEqual(la.LinearSlot{ .pass = 1, .layer = 20 }, out[3]); // 19 is attention
    try tt.expectEqual(la.LinearSlot{ .pass = 2, .layer = 16 }, out[12]);
    try tt.expectEqual(la.LinearSlot{ .pass = 2, .layer = 30 }, out[23]);
    try tt.expectEqual(@as(usize, 0), try la.extraLinear(&out, c, .{}, 1));
    try tt.expectError(error.LoopAdapterSlots, la.extraLinear(out[0..5], c, .{}, 2));
}

test "clampSlot caps at the table and t_max - 2" {
    try tt.expectEqual(@as(usize, 6), la.clampSlot(9, 7, null));
    try tt.expectEqual(@as(usize, 1), la.clampSlot(2, 7, 1));
    try tt.expectEqual(@as(usize, 0), la.clampSlot(0, 7, 1));
}

fn putF32(list: *std.ArrayList(u8), a: std.mem.Allocator, vals: []const f32) !void {
    try list.appendSlice(a, std.mem.sliceAsBytes(vals));
}

test "a tiny synthetic overlay folds: alpha / rank, the pass gate and tanh land where the kernels read them" {
    // geometry 2 streams x 4 wide, core [1, 3) of 4 layers, attention every 2nd layer: layer 1 attn, layer 2 DeltaNet
    const geo: la.Geometry = .{ .layers = 4, .hidden = 4, .streams = 2, .attn_interval = 2 };
    const cfg: la.Config = .{ .core_start = 1, .core_end = 3, .coda_lora_layers = 1, .lora_alpha = 4.0 };
    const a = tt.allocator;
    const W = 8;
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(a);
    var shapes: std.ArrayList([]const usize) = .empty;
    defer shapes.deinit(a);
    var vals: std.ArrayList([]const f32) = .empty;
    defer vals.deinit(a);
    const ones: [2 * W * 2]f32 = @splat(1);
    const zeros: [2 * W * 2]f32 = @splat(0);
    const add = struct {
        fn f(n: *std.ArrayList([]const u8), s: *std.ArrayList([]const usize), v: *std.ArrayList([]const f32), al: std.mem.Allocator, name: []const u8, shape: []const usize, data: []const f32) !void {
            try n.append(al, name);
            try s.append(al, shape);
            try v.append(al, data);
        }
    }.f;
    try add(&names, &shapes, &vals, a, "workspace_entry.norm_s.weight", &.{W}, ones[0..W]);
    try add(&names, &shapes, &vals, a, "workspace_entry.norm_a.weight", &.{W}, ones[0..W]);
    try add(&names, &shapes, &vals, a, "workspace_entry.entry_a", &.{ 2, 2 * W }, zeros[0 .. 2 * 2 * W]);
    try add(&names, &shapes, &vals, a, "workspace_entry.entry_b", &.{ W, 2 }, zeros[0 .. 2 * W]);
    try add(&names, &shapes, &vals, a, "workspace_entry.g_state_base", &.{W}, zeros[0..W]);
    try add(&names, &shapes, &vals, a, "workspace_entry.g_mix_base", &.{W}, ones[0..W]);
    for (0..2) |i| {
        const pfx = [_][]const u8{ "core_steps.0.mixer.", "core_steps.1.mixer." };
        inline for (.{ "norm.weight", "gamma", "delta_kappa" }) |leaf| {
            const nm = try std.mem.concat(a, u8, &.{ pfx[i], leaf });
            try add(&names, &shapes, &vals, a, nm, &.{W}, ones[0..W]);
        }
        try add(&names, &shapes, &vals, a, try std.mem.concat(a, u8, &.{ pfx[i], "mix_a" }), &.{ 2, W }, zeros[0 .. 2 * W]);
        try add(&names, &shapes, &vals, a, try std.mem.concat(a, u8, &.{ pfx[i], "mix_b" }), &.{ W, 2 }, zeros[0 .. 2 * W]);
    }
    const lora_a = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0 }; // rank 2 x in 4
    const lb = [_]f32{ 1, 2, 3, 4 }; // out 2 x rank 2
    const pd = [_]f32{ 0.5, 0.0, 9, 9 }; // 2 slots x rank 2
    const rd = [_]f32{ 0.25, 1.0, 9, 9 };
    try add(&names, &shapes, &vals, a, "core_steps.1.layer.mlp.gate.lora_a", &.{ 2, 4 }, &lora_a);
    try add(&names, &shapes, &vals, a, "core_steps.1.layer.mlp.gate.lora_b", &.{ 2, 2 }, &lb);
    try add(&names, &shapes, &vals, a, "core_steps.1.layer.mlp.gate.pass_delta", &.{ 2, 2 }, &pd);
    try add(&names, &shapes, &vals, a, "core_steps.1.layer.mlp.gate.rem_delta", &.{ 2, 2 }, &rd);
    try add(&names, &shapes, &vals, a, "coda.0.mlp.gate.lora_a", &.{ 2, 4 }, &lora_a);
    try add(&names, &shapes, &vals, a, "coda.0.mlp.gate.lora_b", &.{ 2, 2 }, &lb);
    defer for (names.items) |n| if (std.mem.indexOf(u8, n, "mixer.") != null) a.free(n);

    // serialize a safetensors file
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(a);
    try hdr.append(a, '{');
    for (names.items, shapes.items, vals.items, 0..) |n, s, v, i| {
        if (i > 0) try hdr.append(a, ',');
        const b0 = body.items.len;
        try putF32(&body, a, v);
        var sb: [64]u8 = undefined;
        var sw: std.Io.Writer = .fixed(&sb);
        for (s, 0..) |d, k| try sw.print("{s}{d}", .{ if (k > 0) "," else "", d });
        const e = try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{ n, sw.buffered(), b0, body.items.len });
        defer a.free(e);
        try hdr.appendSlice(a, e);
    }
    try hdr.append(a, '}');
    var file_bytes: std.ArrayList(u8) = .empty;
    defer file_bytes.deinit(a);
    var len8: [8]u8 = undefined;
    std.mem.writeInt(u64, &len8, hdr.items.len, .little);
    try file_bytes.appendSlice(a, &len8);
    try file_bytes.appendSlice(a, hdr.items);
    try file_bytes.appendSlice(a, body.items);

    var file = try la.File.parse(a, file_bytes.items);
    defer file.deinit();
    var f = try la.fold(a, &file, cfg, geo, 2);
    defer f.deinit();
    try tt.expectEqual(@as(usize, 2), f.hooks);
    // T = 2: p_idx 0, rem_idx 0: gate = 1 + 0.5 + 0.25 = 1.75 (rank 0), 1 + 0 + 1 = 2 (rank 1); scale 4 / 2 = 2
    const l = f.lora(1, 2, .moe_gate).?;
    try tt.expectEqualSlices(f32, &.{ 1 * 1.75 * 2, 2 * 2 * 2, 3 * 1.75 * 2, 4 * 2 * 2 }, l.b_eff);
    try tt.expect(f.lora(0, 2, .moe_gate) == null); // pass 0 core: stock
    try tt.expect(f.lora(1, 1, .moe_gate) == null);
    const cl = f.lora(0, 3, .moe_gate).?; // coda: no pass gate
    try tt.expectEqualSlices(f32, &.{ 2, 4, 6, 8 }, cl.b_eff);
    try tt.expectEqual(@as(f32, 0), f.entry.gs[0][0]); // tanh(0)
    try tt.expectEqual(@as(f32, 1), f.entry.gm[0][0]);
    // the CPU reference: a zero low-rank path and gamma = dk = 1 give R = 2x for the mixer
    const x = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var out: [8]f32 = undefined;
    try ref.crossPassMixer(a, f.mixers[0], 1, &x, &x, &out, 1, 4, 2);
    for (x, out) |xi, oi| try tt.expectEqual(2 * xi, oi);
    // gs = 0, gm = 1, delta = 0: the entry returns the anchor
    try ref.workspaceEntry(a, f.entry, 1, &x, &x, &out, 1, 4, 2);
    for (x, out) |xi, oi| try tt.expectEqual(xi, oi);
    // T = 3 reads slot (pass - 1) and (T - 1 - pass) of the 2-slot tables: pass 1 (0, 1), pass 2 (1, 0)
    var f3 = try la.fold(a, &file, cfg, geo, 3);
    defer f3.deinit();
    const s1 = f3.lora(1, 2, .moe_gate).?; // gate rank 0: 1 + 0.5 + 9, rank 1: 1 + 0 + 9; scale 2
    try tt.expectEqualSlices(f32, &.{ 1 * 10.5 * 2, 2 * 10 * 2, 3 * 10.5 * 2, 4 * 10 * 2 }, s1.b_eff);
    const s2 = f3.lora(2, 2, .moe_gate).?; // rank 0: 1 + 9 + 0.25, rank 1: 1 + 9 + 1
    try tt.expectEqualSlices(f32, &.{ 1 * 10.25 * 2, 2 * 11 * 2, 3 * 10.25 * 2, 4 * 11 * 2 }, s2.b_eff);
    try tt.expectEqual(@as(usize, 2), f3.entry.gs.len);
    try tt.expect(f3.lora(3, 2, .moe_gate) == null); // past the passes
    // T = 4 on a table of two slots clamps the third pass to the last slot rather than reading past it
    var f4 = try la.fold(a, &file, cfg, geo, 4);
    defer f4.deinit();
    const s3 = f4.lora(3, 2, .moe_gate).?; // p_idx 2 -> 1, rem 0
    try tt.expectEqualSlices(f32, &.{ 1 * 10.25 * 2, 2 * 11 * 2, 3 * 10.25 * 2, 4 * 11 * 2 }, s3.b_eff);
    var y = [_]f32{ 0, 0 };
    ref.loraAdd(l.*, &.{ 1, 1, 0, 0 }, 4, &y, 2, 1);
    try tt.expectEqualSlices(f32, &.{ 3.5 + 8, 10.5 + 16 }, &y);
}

const tiny_geo: la.Geometry = .{ .layers = 1, .hidden = 1, .streams = 1 };
const tiny_cfg: la.Config = .{ .core_start = 0, .core_end = 1, .coda_lora_layers = 0, .lora_alpha = 1 };
const tiny_lora = "core_steps.0.layer.mlp.gate";

fn putTensor(file: *la.File, name: []const u8, shape: []const usize, values: []const f32) !void {
    const a = file.arena.allocator();
    var tensor: la.Tensor = .{ .rank = @intCast(shape.len), .data = try a.dupe(f32, values) };
    @memcpy(tensor.shape[0..shape.len], shape);
    try file.map.put(a, try a.dupe(u8, name), tensor);
}

fn tinyOverlay() !la.File {
    var file: la.File = .{ .arena = .init(tt.allocator) };
    errdefer file.deinit();
    inline for (.{ "norm_s.weight", "norm_a.weight", "g_state_base", "g_mix_base" }) |name|
        try putTensor(&file, "workspace_entry." ++ name, &.{1}, &.{1});
    try putTensor(&file, "workspace_entry.entry_a", &.{ 1, 2 }, &.{ 0, 0 });
    try putTensor(&file, "workspace_entry.entry_b", &.{ 1, 1 }, &.{0});
    inline for (.{ "norm.weight", "gamma", "delta_kappa" }) |name|
        try putTensor(&file, "core_steps.0.mixer." ++ name, &.{1}, &.{1});
    try putTensor(&file, "core_steps.0.mixer.mix_a", &.{ 1, 1 }, &.{0});
    try putTensor(&file, "core_steps.0.mixer.mix_b", &.{ 1, 1 }, &.{0});
    try putTensor(&file, tiny_lora ++ ".lora_a", &.{ 1, 1 }, &.{1});
    try putTensor(&file, tiny_lora ++ ".lora_b", &.{ 1, 1 }, &.{1});
    return file;
}

test "g_mix folds base + (pass + rem) without losing a unit baseline to cancellation" {
    var file = try tinyOverlay();
    defer file.deinit();
    try putTensor(&file, "workspace_entry.g_mix_pass", &.{ 1, 1 }, &.{16777216});
    try putTensor(&file, "workspace_entry.g_mix_rem", &.{ 1, 1 }, &.{-16777216});
    var folded = try la.fold(tt.allocator, &file, tiny_cfg, tiny_geo, 2);
    defer folded.deinit();
    try tt.expectEqual(@as(u32, 0x3f800000), @as(u32, @bitCast(folded.entry.gm[0][0])));
}

test "LoRA pass and rem tables reject zero rows, wrong ranks and wrong widths before clamping" {
    const bad = [_]struct { shape: []const usize, data: []const f32 }{
        .{ .shape = &.{ 0, 1 }, .data = &.{} },
        .{ .shape = &.{1}, .data = &.{0} },
        .{ .shape = &.{ 1, 2 }, .data = &.{ 0, 0 } },
    };
    for (bad) |tensor| {
        for ([_][]const u8{ ".pass_delta", ".rem_delta" }) |leaf| {
            var file = try tinyOverlay();
            defer file.deinit();
            try putTensor(&file, tiny_lora ++ ".pass_delta", &.{ 1, 1 }, &.{0});
            try putTensor(&file, tiny_lora ++ ".rem_delta", &.{ 1, 1 }, &.{0});
            const name = try std.mem.concat(tt.allocator, u8, &.{ tiny_lora, leaf });
            defer tt.allocator.free(name);
            try putTensor(&file, name, tensor.shape, tensor.data);
            try tt.expectError(error.BadLoopTensor, la.fold(tt.allocator, &file, tiny_cfg, tiny_geo, 2));
        }
    }
}

test "a lone malformed LoRA conditioning table is refused instead of being ignored" {
    var file = try tinyOverlay();
    defer file.deinit();
    try putTensor(&file, tiny_lora ++ ".rem_delta", &.{ 0, 1 }, &.{});
    try tt.expectError(error.BadLoopTensor, la.fold(tt.allocator, &file, tiny_cfg, tiny_geo, 2));
}

test "valid LoRA conditioning preserves folded words and missing-table identity" {
    var file = try tinyOverlay();
    defer file.deinit();
    try putTensor(&file, tiny_lora ++ ".pass_delta", &.{ 2, 1 }, &.{ 2, 3 });
    try putTensor(&file, tiny_lora ++ ".rem_delta", &.{ 2, 1 }, &.{ 5, 7 });
    var folded = try la.fold(tt.allocator, &file, tiny_cfg, tiny_geo, 3);
    defer folded.deinit();
    try tt.expectEqual(@as(u32, 0x41200000), @as(u32, @bitCast(folded.lora(1, 0, .moe_gate).?.b_eff[0])));
    try tt.expectEqual(@as(u32, 0x41100000), @as(u32, @bitCast(folded.lora(2, 0, .moe_gate).?.b_eff[0])));
    _ = file.map.remove(tiny_lora ++ ".rem_delta");
    var unconditioned = try la.fold(tt.allocator, &file, tiny_cfg, tiny_geo, 2);
    defer unconditioned.deinit();
    try tt.expectEqual(@as(u32, 0x3f800000), @as(u32, @bitCast(unconditioned.lora(1, 0, .moe_gate).?.b_eff[0])));
}

test "LoopCD's sidecar keys: the published defaults read, its ref and switches checked" {
    const published =
        \\{"version":3,"arch":"qwen4_exp","loop_config":{"core_start":16,"core_end":32,"num_passes":4,"mode":"gated_workspace",
        \\"loop_cd_omega":0.0,"loop_cd_ref":"prev","loop_cd_rms_match":true,"loop_cd_thinking":true},"step":200}
    ;
    const doc = try std.json.parseFromSlice(std.json.Value, tt.allocator, published, .{});
    defer doc.deinit();
    const c = try la.parseConfig(doc.value);
    try tt.expectEqual(@as(f32, 0), c.cd_omega);
    try tt.expect(!c.cd_ref_first and c.cd_rms_match and c.cd_thinking);
    for ([_]usize{ 1, 2, 3, 4, 8 }) |t| try tt.expect(!c.cdOn(t)); // omega 0: off at every depth
    var on = c;
    on.cd_omega = 0.15;
    try tt.expect(!on.cdOn(1) and on.cdOn(2) and on.cdOn(3) and on.cdOn(4));
    on.cd_thinking = false;
    try tt.expect(!on.cdOn(3));
    const first = try std.json.parseFromSlice(std.json.Value, tt.allocator, "{\"loop_cd_ref\":\"first\",\"loop_cd_omega\":0.25,\"loop_cd_rms_match\":false}", .{});
    defer first.deinit();
    const c2 = try la.parseConfig(first.value);
    try tt.expect(c2.cd_ref_first and !c2.cd_rms_match and c2.cd_omega == 0.25);
    for ([_][]const u8{ "{\"loop_cd_ref\":\"last\"}", "{\"loop_cd_ref\":1}" }) |bad| {
        const d = try std.json.parseFromSlice(std.json.Value, tt.allocator, bad, .{});
        defer d.deinit();
        try tt.expectError(error.BadLoopCdRef, la.parseConfig(d.value));
    }
    var inf = c;
    inf.cd_omega = std.math.inf(f32);
    try tt.expectError(error.BadLoopCdOmega, inf.check(.{}));
}

test "LoopCD-Hidden sits before the coda's first layer at two passes or more; omega 0 leaves the order as it was" {
    var c: la.Config = .{};
    for ([_]usize{ 1, 2, 3, 4 }) |t| {
        const steps = try la.schedule(tt.allocator, c, 48, t);
        defer tt.allocator.free(steps);
        for (steps) |s| try tt.expect(!s.loop_cd);
    }
    c.cd_omega = 0.15;
    const one = try la.schedule(tt.allocator, c, 48, 1);
    defer tt.allocator.free(one);
    for (one) |s| try tt.expect(!s.loop_cd and !s.materialize());
    for ([_]usize{ 2, 3, 4 }) |t| {
        const steps = try la.schedule(tt.allocator, c, 48, t);
        defer tt.allocator.free(steps);
        var n: usize = 0;
        for (steps, 0..) |s, i| if (s.loop_cd) {
            n += 1;
            // the first coda step, right after the last pass's last core layer, on pass 0's (the coda's) states
            try tt.expectEqual(@as(usize, 16 + 16 * t), i); // 32 + 16 (T - 1)
            try tt.expect(s.layer == 32 and s.pass == 0 and s.materialize() and !s.entry and !s.mixer and !s.save_mprev);
            try tt.expect(steps[i - 1].layer == 31 and steps[i - 1].pass == t - 1);
            // m_prev (the ref) was last saved at the last pass's first step: that pass's input, m_{T-2}
            var last_save: usize = 0;
            for (steps[0..i], 0..) |x, j| if (x.save_mprev) {
                last_save = j;
            };
            try tt.expect(steps[last_save].pass == t - 1 and steps[last_save].layer == 16);
        };
        try tt.expectEqual(@as(usize, 1), n);
    }
}

test "LoopCD ref first: m_0 is saved once at pass 1's first step, only when LoopCD runs with ref first" {
    var c: la.Config = .{};
    c.cd_omega = 0.15;
    for ([_]bool{ false, true }) |first| {
        c.cd_ref_first = first;
        for ([_]usize{ 2, 3, 4 }) |t| {
            const steps = try la.schedule(tt.allocator, c, 48, t);
            defer tt.allocator.free(steps);
            var n: usize = 0;
            for (steps, 0..) |s, i| if (s.save_m0) {
                n += 1;
                // beside the first save_mprev, on pass 1: the streams then are pass 0's output
                try tt.expectEqual(@as(usize, 32), i);
                try tt.expect(s.pass == 1 and s.layer == 16 and s.save_mprev and s.materialize());
            };
            try tt.expectEqual(@as(usize, @intFromBool(first)), n);
        }
    }
    // omega 0 (or one pass): never, so no scratch is asked for and the order is the stock looped one
    c.cd_ref_first = true;
    c.cd_omega = 0;
    for ([_]usize{ 1, 2, 3, 4 }) |t| {
        const steps = try la.schedule(tt.allocator, c, 48, t);
        defer tt.allocator.free(steps);
        for (steps) |s| try tt.expect(!s.save_m0 and !s.loop_cd);
    }
}

test "LoopCD ref first on the CPU: m_0 as the reference, equal to prev at two passes, different from three" {
    var prng = std.Random.DefaultPrng.init(0xf1257);
    const rnd = prng.random();
    const wide = 4 * 2560;
    const m0 = try tt.allocator.alloc(f32, wide);
    defer tt.allocator.free(m0);
    const m1 = try tt.allocator.alloc(f32, wide);
    defer tt.allocator.free(m1);
    const m2 = try tt.allocator.alloc(f32, wide);
    defer tt.allocator.free(m2);
    const a = try tt.allocator.alloc(f32, wide);
    defer tt.allocator.free(a);
    const b = try tt.allocator.alloc(f32, wide);
    defer tt.allocator.free(b);
    for (m0, m1, m2) |*x, *y, *z| {
        x.* = rnd.floatNorm(f32) * 3;
        y.* = x.* + rnd.floatNorm(f32) * 0.5;
        z.* = y.* + rnd.floatNorm(f32) * 0.5;
    }
    // T = 2: the last pass's input is m_0, so prev and first are the same call
    ref.loopCdHidden(m1, m0, a, 1, wide, 0.15, true);
    ref.loopCdHidden(m1, m0, b, 1, wide, 0.15, true);
    try tt.expectEqualSlices(f32, a, b);
    // T = 3: prev takes m_1, first takes m_0; both keep m_2's RMS, and they differ
    ref.loopCdHidden(m2, m1, a, 1, wide, 0.15, true);
    ref.loopCdHidden(m2, m0, b, 1, wide, 0.15, true);
    try tt.expect(!std.mem.eql(f32, a, b));
    var sm: f64 = 0;
    var sa: f64 = 0;
    var sb: f64 = 0;
    var dpa: f64 = 0;
    for (m2, a, b, m1) |x, y, z, w| {
        sm += @as(f64, x) * x;
        sa += @as(f64, y) * y;
        sb += @as(f64, z) * z;
        const hp = @as(f64, x) + 0.15 * (@as(f64, x) - w);
        dpa += hp * y;
    }
    try tt.expectApproxEqRel(@sqrt(sm), @sqrt(sa), 1e-5);
    try tt.expectApproxEqRel(@sqrt(sm), @sqrt(sb), 1e-5);
    try tt.expect(dpa > 0);
    // first's direction is m_2 + omega (m_2 - m_0): check against the formula by hand on the unscaled value
    var dot: f64 = 0;
    var hh: f64 = 0;
    for (m2, m0, b) |x, r, z| {
        const h = @as(f64, x) + 0.15 * (@as(f64, x) - r);
        dot += h * z;
        hh += h * h;
    }
    try tt.expectApproxEqRel(@as(f64, 1), dot / @sqrt(hh * sb), 1e-6);
}

test "LoopCD-Hidden on the CPU: the published formula, ratio kept, RMS matched, the identities that must hold" {
    // a hand case: m = [1, -1], ref = [1, 1], omega 1: h = [1, -3], scaled by sqrt((1 + eps) / (5 + eps))
    var out: [2]f32 = undefined;
    ref.loopCdHidden(&.{ 1, -1 }, &.{ 1, 1 }, &out, 1, 2, 1.0, true);
    const k: f32 = @sqrt(1.0 + la.rms_eps) / @sqrt(5.0 + la.rms_eps);
    try tt.expectApproxEqRel(1.0 * k, out[0], 1e-6);
    try tt.expectApproxEqRel(-3.0 * k, out[1], 1e-6);
    // no RMS match: the bare extrapolation
    ref.loopCdHidden(&.{ 1, -1 }, &.{ 1, 1 }, &out, 1, 2, 1.0, false);
    try tt.expectEqualSlices(f32, &.{ 1, -3 }, &out);

    var prng = std.Random.DefaultPrng.init(0x100bcd);
    const rnd = prng.random();
    const rows = 3;
    const wide = 4 * 2560;
    const m = try tt.allocator.alloc(f32, rows * wide);
    defer tt.allocator.free(m);
    const r = try tt.allocator.alloc(f32, rows * wide);
    defer tt.allocator.free(r);
    const o = try tt.allocator.alloc(f32, rows * wide);
    defer tt.allocator.free(o);
    for (m, r) |*a, *b| {
        a.* = rnd.floatNorm(f32) * 3;
        b.* = a.* + rnd.floatNorm(f32) * 0.5;
    }
    // omega 0 and ref == m are the identity, bit for bit (h == m, so the RMS ratio is exactly 1)
    ref.loopCdHidden(m, r, o, rows, wide, 0.0, true);
    try tt.expectEqualSlices(f32, m, o);
    ref.loopCdHidden(m, m, o, rows, wide, 0.15, true);
    try tt.expectEqualSlices(f32, m, o);
    for ([_]f32{ 0.1, 0.15, 0.25 }) |w| {
        ref.loopCdHidden(m, r, o, rows, wide, w, true);
        for (0..rows) |t| {
            var sm: f64 = 0;
            var so: f64 = 0;
            var dot: f64 = 0;
            var hh: f64 = 0;
            for (0..wide) |i| {
                const mv: f64 = m[t * wide + i];
                const h: f64 = mv + @as(f64, w) * (mv - r[t * wide + i]);
                const ov: f64 = o[t * wide + i];
                sm += mv * mv;
                so += ov * ov;
                dot += ov * h;
                hh += h * h;
            }
            // the row keeps m's RMS, and points along m + omega (m - ref)
            try tt.expectApproxEqRel(@sqrt(sm), @sqrt(so), 1e-5);
            try tt.expectApproxEqRel(@as(f64, 1), dot / @sqrt(so * hh), 1e-6);
        }
    }
}

test {
    _ = @import("loop_adapter_diagnostics_test.zig");
}

/// Flash Next's pre-sharing builder at 672fbde791. Keep the three separate traversal segments as a reference.
fn legacyOrder(c: la.Config, size: usize, passes: usize, out: []la.Step) []const la.Step {
    var i: usize = 0;
    for (0..if (passes == 1) size else c.core_end) |l| {
        out[i] = .{ .layer = @intCast(l), .save_anchor = passes > 1 and l == c.core_start };
        i += 1;
    }
    if (passes == 1) return out[0..i];
    for (1..passes) |pass| for (c.core_start..c.core_end) |l| {
        const first = l == c.core_start;
        out[i] = .{
            .layer = @intCast(l),
            .pass = @intCast(pass),
            .core_step = @intCast(l - c.core_start),
            .save_mprev = first,
            .entry = first,
            .mixer = true,
            .save_m0 = pass == 1 and first and c.cdOn(passes) and c.cd_ref_first,
        };
        i += 1;
    };
    for (c.core_end..size) |l| {
        out[i] = .{ .layer = @intCast(l), .loop_cd = l == c.core_end and c.cdOn(passes) };
        i += 1;
    }
    return out[0..i];
}

fn firstMismatch(wanted: []const la.Step, actual: []const la.Step) ?usize {
    for (wanted, actual, 0..) |w, a, i| if (!std.meta.eql(w, a)) return i;
    return null;
}

test "Looped Flash Next: legacy visits, extra state slots and sidecar modes through T=8" {
    const g: la.Geometry = .{};
    var ref_order: [384]la.Step = undefined;
    var linear_map: [384]la.LinearSlot = undefined;
    // The published v3 and flat-sidecar fixture ranges, plus a core at the end with no coda.
    const configs = [_]la.Config{
        .{ .num_passes = 4 },
        .{ .core_start = 8, .core_end = 24, .t_max = 3, .cd_omega = 0.15 },
        .{ .cd_omega = 0.15, .cd_ref_first = true },
        .{ .cd_omega = 0.15, .cd_thinking = false },
        .{ .core_start = 32, .core_end = 48 },
    };
    for (configs) |c| for (1..la.max_passes + 1) |passes| {
        const wanted = legacyOrder(c, g.layers, passes, &ref_order);
        const actual = try la.schedule(tt.allocator, c, g.layers, passes);
        defer tt.allocator.free(actual);
        try tt.expectEqualDeep(wanted, actual);
        try tt.expectEqual(@as(?usize, null), firstMismatch(wanted, actual));

        const slots = la.extraSlots(c, g, passes);
        const n = try la.extraLinear(&linear_map, c, g, passes);
        var delta: usize = 0;
        var attention: usize = 0;
        for (wanted) |visit| {
            if (visit.pass == 0) continue;
            if ((visit.layer + 1) % 4 == 0) {
                attention += 1;
            } else {
                try tt.expect(delta < n);
                try tt.expectEqual(la.LinearSlot{ .pass = visit.pass, .layer = visit.layer }, linear_map[delta]);
                delta += 1;
            }
        }
        try tt.expectEqual(delta, slots.linear);
        try tt.expectEqual(delta, n);
        try tt.expectEqual(attention, slots.attn);

        if (passes > 1) {
            actual[c.core_end].core_step = 1;
            try tt.expectEqual(@as(?usize, c.core_end), firstMismatch(wanted, actual));
        }
    };
}
