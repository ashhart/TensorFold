//! Folds a real overlay, writes reference fp32 for loop_adapter_reference.py; args <ckpt> <dir>.
const std = @import("std");
const la = @import("src/families/flashnext/loop_adapter.zig");
const ref = @import("src/families/flashnext/loop_adapter_ref.zig");

const rows = 3;

fn fill(seed: *u64, out: []f32, scale: f32) void {
    for (out) |*v| {
        seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
        const u: f32 = @floatFromInt((seed.* >> 40) & 0xFFFFFF);
        v.* = (u / 16777216.0 * 2.0 - 1.0) * scale;
    }
}

fn save(io: std.Io, dir: std.Io.Dir, name: []const u8, data: []const f32) !void {
    try dir.writeFile(io, .{ .sub_path = name, .data = std.mem.sliceAsBytes(data) });
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) {
        std.debug.print("usage: flashnext-loop-adapter-check <ckpt.safetensors> <out dir>\n", .{});
        return 2;
    }
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[1], gpa, .limited(1 << 31));
    var file = blk: {
        defer gpa.free(bytes);
        break :blk try la.File.parse(gpa, bytes);
    };
    defer file.deinit();
    // the sidecar beside the checkpoint, when there is one
    var cfg: la.Config = .{};
    const side = try std.mem.concat(gpa, u8, &.{ args[1][0 .. args[1].len - ".safetensors".len], ".json" });
    defer gpa.free(side);
    if (std.Io.Dir.cwd().readFileAlloc(io, side, gpa, .limited(1 << 20))) |text| {
        defer gpa.free(text);
        const doc = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer doc.deinit();
        cfg = try la.parseConfig(doc.value);
    } else |_| {}
    const geo: la.Geometry = .{};
    std.debug.print("tensors {d}; core [{d}, {d}) coda {d} alpha {d} t_max {?d} per_pass {}\n", .{ file.count(), cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.lora_alpha, cfg.t_max, cfg.per_pass });

    try std.Io.Dir.cwd().createDirPath(io, args[2]);
    var out = try std.Io.Dir.cwd().openDir(io, args[2], .{});
    defer out.close(io);

    const wide = geo.wide();
    const anchor = try gpa.alloc(f32, rows * wide);
    defer gpa.free(anchor);
    const m_prev = try gpa.alloc(f32, rows * wide);
    defer gpa.free(m_prev);
    const x = try gpa.alloc(f32, rows * wide);
    defer gpa.free(x);
    const xin = try gpa.alloc(f32, rows * 6144);
    defer gpa.free(xin);
    var seed: u64 = 0x5eed;
    fill(&seed, anchor, 3.0);
    fill(&seed, m_prev, 5.0);
    fill(&seed, x, 4.0);
    fill(&seed, xin, 1.0);
    try save(io, out, "anchor.f32", anchor);
    try save(io, out, "m_prev.f32", m_prev);
    try save(io, out, "x.f32", x);
    try save(io, out, "xin.f32", xin);

    const r = try gpa.alloc(f32, rows * wide);
    defer gpa.free(r);
    for ([_]usize{ 2, 3 }) |passes| {
        var f = try la.fold(gpa, &file, cfg, geo, passes);
        defer f.deinit();
        std.debug.print("T={d}: {d} LoRA hooks, entry rank {d}, mixer rank {d}, {d} tensors unread (DFlash bridges)\n", .{ passes, f.hooks, f.entry.rank, f.mixers[0].rank, f.unread });
        for (1..passes) |p| {
            var name: [64]u8 = undefined;
            try ref.workspaceEntry(gpa, f.entry, p, anchor, m_prev, r, rows, geo.hidden, geo.streams);
            try save(io, out, try std.fmt.bufPrint(&name, "entry_T{d}_p{d}.f32", .{ passes, p }), r);
            for ([_]usize{ 0, 5, 15 }) |step| {
                try ref.crossPassMixer(gpa, f.mixers[step], p, x, m_prev, r, rows, geo.hidden, geo.streams);
                try save(io, out, try std.fmt.bufPrint(&name, "mixer_T{d}_p{d}_s{d}.f32", .{ passes, p, step }), r);
            }
            const Probe = struct { layer: usize, t: la.Target };
            const probes = [_]Probe{ .{ .layer = 16, .t = .gdn_qkv }, .{ .layer = 19, .t = .qsa_q }, .{ .layer = 25, .t = .moe_gate }, .{ .layer = 30, .t = .gdn_out }, .{ .layer = 31, .t = .sh_down }, .{ .layer = 18, .t = .gdn_a } };
            for (probes) |pr| {
                const l = f.lora(p, pr.layer, pr.t) orelse return error.MissingProbe;
                const y = try gpa.alloc(f32, rows * l.out_dim);
                defer gpa.free(y);
                @memset(y, 0);
                ref.loraAdd(l.*, xin, 6144, y, l.out_dim, rows);
                try save(io, out, try std.fmt.bufPrint(&name, "lora_T{d}_p{d}_L{d}_{s}.f32", .{ passes, p, pr.layer, @tagName(pr.t) }), y);
            }
        }
        if (passes == 2) {
            const coda = [_]struct { layer: usize, t: la.Target }{ .{ .layer = 32, .t = .gdn_qkv }, .{ .layer = 35, .t = .qsa_o }, .{ .layer = 39, .t = .sh_up } };
            for (coda) |pr| {
                var name: [64]u8 = undefined;
                const l = f.lora(0, pr.layer, pr.t) orelse return error.MissingProbe;
                const y = try gpa.alloc(f32, rows * l.out_dim);
                defer gpa.free(y);
                @memset(y, 0);
                ref.loraAdd(l.*, xin, 6144, y, l.out_dim, rows);
                try save(io, out, try std.fmt.bufPrint(&name, "coda_L{d}_{s}.f32", .{ pr.layer, @tagName(pr.t) }), y);
            }
        }
    }
    std.debug.print("wrote {s}\n", .{args[2]});
    return 0;
}
