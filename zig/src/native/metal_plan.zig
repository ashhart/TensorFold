//! The Mac plan command reads existing pre-allocation admission, never a weight-file size estimate.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const plan = F.metal_plan;
const GiB: f64 = 0x1p30;
fn gib(n: u64) f64 {
    return @as(f64, @floatFromInt(n)) / GiB;
}

pub fn run(a: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, dir: []const u8, tag: []const u8, o: anytype) !u8 {
    if (@import("metal_batched_dflash2_refusal.zig").processRefusal()) |why| {
        try out.print("{s}\n", .{why});
        return 1;
    }
    const qwen4 = std.mem.eql(u8, tag, "qwen4") or std.mem.eql(u8, tag, "qwen4_text") or
        F.metal_tfq6.matches(a, io, dir, tag) or F.moe_quant.matches(a, io, dir, tag);
    if (!qwen4) {
        try out.print("plan: {s}: Metal has no complete pre-load memory plan for this family; refusing to guess\n", .{tag});
        return 1;
    }
    if (o.mem_gb != null or o.ram.len != 0) {
        try out.writeAll("plan: Metal uses this device's working set; --memory-gb and --ram describe CUDA budgets\n");
        return 1;
    }
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = try M.Device.init();
    defer device.deinit();
    const reserve = @import("sys").memory_policy.margin;
    const working = device.maxWorkingSet();
    const allocated = device.allocated();
    var p: F.Problem = .{};
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
    defer a.free(text);
    var c = F.config.parse(a, text, &p) catch |err| return refused(out, err, &p);
    defer c.deinit();
    const inventory = plan.inventory(a, io, dir, &c, &p) catch |err| return refused(out, err, &p);
    return report(out, &c, inventory, .{ .context = o.start.context, .lanes = o.start.lanes, .lanes_fixed = o.start.lanes_fixed, .prompt_cache_gib = o.start.prompt_cache_gib }, working, allocated, reserve, &p);
}
pub fn report(out: *std.Io.Writer, c: *const F.Config, inventory: plan.Inventory, o: plan.Options, working: u64, allocated: u64, reserve: u64, p: *F.Problem) !u8 {
    const available = try plan.room(working, allocated, reserve);
    try out.print("Metal plan: working set {d:.3} GiB, allocated {d:.3} GiB, reserve {d:.3} GiB\n", .{ gib(working), gib(allocated), gib(reserve) });
    const actual = plan.fit(c, inventory, o, available, p);
    const f = actual catch |err| {
        if (err == error.Qwen4PathDoesNotFit) {
            var priced = o;
            priced.prompt_cache_gib = @as(f64, @floatFromInt(try plan.cacheBytes(available, o.prompt_cache_gib))) / GiB;
            if (!o.lanes_fixed) priced.lanes = 1;
            const needed = plan.fit(c, inventory, priced, std.math.maxInt(u64), p) catch return refused(out, err, p);
            try details(out, needed, o.prompt_cache_gib == null);
            const hint = try plan.hint(&p.fit_hint, c, inventory, o, available);
            p.fit_hint_len = hint.len;
        }
        return refused(out, err, p);
    };
    try details(out, f, o.prompt_cache_gib == null);
    try out.print("fits: {d} stream(s), {d:.3} GiB total of {d:.3} GiB after reserve\n", .{ f.streams, gib(f.plan.device + f.draw + f.cache), gib(available) });
    return 0;
}
fn details(out: *std.Io.Writer, f: plan.Fit, automatic: bool) !void {
    try out.print("weights {d:.3} GiB; KV/state {d:.3} GiB per stream at --context {d}\n", .{ gib(f.plan.weights), gib(f.plan.state + f.plan.last_logits), f.context });
    const embedding = f.plan.embedding;
    try out.print("input embedding: device {d} B ({d:.9} GiB), pinned {d} B ({d:.9} GiB), host-RAM payload {d} B ({d:.9} GiB); tied head {s}\n", .{ embedding.device, gib(embedding.device), embedding.pinned, gib(embedding.pinned), embedding.host_ram, gib(embedding.host_ram), if (embedding.shared_head) "shared" else "separate" });
    try out.print("scratch {d:.3} GiB; draw {d:.3} GiB; auxiliary {d:.3} GiB; prompt cache {d:.3} GiB ({s})\n", .{ gib(f.plan.scratch), gib(f.draw), gib(f.plan.auxiliary), gib(f.cache), if (automatic) "automatic" else "explicit" });
}

fn refused(out: *std.Io.Writer, err: anyerror, p: *F.Problem) !u8 {
    if (err == error.OutOfMemory) return err;
    try out.print("does not fit: Qwen4 Metal refused {s}: {s}{s}\n", .{ if (p.name().len > 0) p.name() else "native load", @errorName(err), p.fit_hint[0..p.fit_hint_len] });
    return 1;
}
