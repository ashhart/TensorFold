//! `tf-qwen35-cuda MODEL looped ADAPTER T engine|serial PROMPTS TOKENS OUT`: the loop against its serial reference.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const q = @import("qwen35");
const E = q.engine;
const ls = q.looped_serial;

const Source = struct {
    ck: *core.Checkpoint,
    pub fn get(s: Source, gpa: std.mem.Allocator, name: []const u8, shape: []const usize) ![]f32 {
        const t = try s.ck.expect(name, .f32, shape);
        const out = try gpa.alloc(f32, t.numel());
        @memcpy(std.mem.sliceAsBytes(out), t.bytes);
        return out;
    }
};

fn f32of(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

const Step = struct { token: u32, runner_up: u32, hash: [32]u8, top1: u16, top2: u16 };

fn pick(row: []const u16) Step {
    var best: usize = 0;
    var second: ?usize = null;
    for (row, 0..) |v, i| {
        if (i == 0) continue;
        if (f32of(v) > f32of(row[best])) {
            second = best;
            best = i;
        } else if (second == null or f32of(v) > f32of(row[second.?])) second = i;
    }
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(row), &h, .{});
    return .{ .token = @intCast(best), .runner_up = @intCast(second.?), .hash = h, .top1 = row[best], .top2 = row[second.?] };
}

pub fn run(init: std.process.Init, a: std.mem.Allocator, args: []const [:0]const u8) !u8 {
    if (args.len != 9) return 2;
    const io = init.io;
    const model = args[1];
    const adapter_path = args[3];
    const loops = try std.fmt.parseInt(u32, args[4], 10);
    const is_serial = std.mem.eql(u8, args[5], "serial");
    if (!is_serial and !std.mem.eql(u8, args[5], "engine")) return 2;
    const new_tokens = try std.fmt.parseInt(usize, args[7], 10);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, args[6], a, .limited(64 << 20));
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const adapter: ?[]const u8 = if (is_serial and loops == 1) null else adapter_path;
    const e = try E.Engine.initVariant(init.gpa, io, &ctx, model, false, null, E.max_rows, if (adapter == null) null else loops, null, adapter);
    defer e.deinit();
    var ck: core.Checkpoint = .{ .gpa = init.gpa, .io = io };
    defer ck.close();
    var reference: ?ls.Serial = null;
    defer if (reference) |*r| r.deinit();
    if (is_serial and loops >= 2) {
        try ck.add(std.fs.path.dirname(adapter_path) orelse ".", std.fs.path.basename(adapter_path));
        reference = try ls.Serial.init(init.gpa, e.lp.?.adapter, e.lp.?.dims, loops, Source{ .ck = &ck });
        e.lp.?.serial = &reference.?;
        // TF_LOOPED_SERIAL_FAULT=skip_entry|skip_mixer|skip_lora plants a fault: the comparison must then fail
        if (std.c.getenv("TF_LOOPED_SERIAL_FAULT")) |v| reference.?.fault = std.meta.stringToEnum(ls.Fault, std.mem.span(v)) orelse return error.UnknownFault;
    }
    var out: std.ArrayList(u8) = .empty;
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    var index: usize = 0;
    while (lines.next()) |line| : (index += 1) {
        var ids: std.ArrayList(u32) = .empty;
        var it = std.mem.tokenizeAny(u8, line, ", ");
        while (it.next()) |t| try ids.append(a, try std.fmt.parseInt(u32, t, 10));
        var cache = try E.Cache.init(init.gpa, e, ids.items.len + new_tokens + 8);
        defer cache.deinit(init.gpa);
        var steps: std.ArrayList(Step) = .empty;
        var at: usize = 0;
        while (at < ids.items.len) {
            const k = @min(E.max_rows, ids.items.len - at);
            try e.forward(&.{.{ .cache = &cache, .rows = k }}, ids.items[at..][0..k], .last);
            at += k;
        }
        try steps.append(a, pick(cache.logits));
        while (steps.items.len < new_tokens) {
            try e.forward(&.{.{ .cache = &cache, .rows = 1 }}, &.{steps.items[steps.items.len - 1].token}, .last);
            try steps.append(a, pick(cache.logits));
        }
        try out.print(a, "{{\"prompt\":{d},\"prompt_tokens\":{d},\"tokens\":[", .{ index, ids.items.len });
        for (steps.items, 0..) |s, i| try out.print(a, "{s}{d}", .{ if (i > 0) "," else "", s.token });
        try out.appendSlice(a, "],\"logit_sha256\":[");
        for (steps.items, 0..) |s, i| try out.print(a, "{s}\"{x}\"", .{ if (i > 0) "," else "", &s.hash });
        try out.appendSlice(a, "],\"top1_bits\":[");
        for (steps.items, 0..) |s, i| try out.print(a, "{s}{d}", .{ if (i > 0) "," else "", s.top1 });
        try out.appendSlice(a, "],\"runner_up_ids\":[");
        for (steps.items, 0..) |s, i| try out.print(a, "{s}{d}", .{ if (i > 0) "," else "", s.runner_up });
        try out.appendSlice(a, "],\"top2_bits\":[");
        for (steps.items, 0..) |s, i| try out.print(a, "{s}{d}", .{ if (i > 0) "," else "", s.top2 });
        try out.appendSlice(a, "]}\n");
        std.debug.print("prompt {d}: {d} prompt tokens, {d} new, first {d}\n", .{ index, ids.items.len, steps.items.len, steps.items[0].token });
    }
    if (reference) |r| std.debug.print("serial reference ran {d} entry rows, {d} mixer rows, {d} LoRA rows (fault {s})\n", .{ r.entries, r.mixers, r.loras, @tagName(r.fault) });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[8], .data = out.items });
    return 0;
}
