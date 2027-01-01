//! A MOSS-Image LoRA file on the host: kohya or PEFT names mapped to this transformer, checked by core.runtime_lora.
const std = @import("std");
const core = @import("core");
const host = @import("host.zig");
const Target = @import("lora.zig").Target;
const st = core.safetensors;
const rl = core.runtime_lora;

const prefixes = [_][]const u8{ "model.diffusion_model.", "diffusion_model.", "base_model.model.", "transformer.", "lora_unet_", "lora_transformer_" };
const Side = enum { a, b, alpha };
const suffixes = [_]struct { []const u8, Side }{
    .{ ".lora_down.weight", .a }, .{ ".lora_up.weight", .b },        .{ ".lora_A.weight", .a },
    .{ ".lora_B.weight", .b },    .{ ".lora_A.default.weight", .a }, .{ ".lora_B.default.weight", .b },
    .{ ".alpha", .alpha },
};

fn split(name: []const u8) ?struct { module: []const u8, side: Side } {
    var rest = name;
    // prefixes stack (`base_model.model.transformer.`): take them off while one fits
    strip: while (true) {
        for (prefixes) |p| if (std.mem.startsWith(u8, rest, p)) {
            rest = rest[p.len..];
            continue :strip;
        };
        break;
    }
    for (suffixes) |s| if (std.mem.endsWith(u8, rest, s[0])) return .{ .module = rest[0 .. rest.len - s[0].len], .side = s[1] };
    return null;
}

fn scalar(t: st.Tensor) !f64 {
    if (t.numel() != 1) return error.BadAlpha;
    const value: f64 = switch (t.dtype) {
        .f32 => blk: {
            if (t.bytes.len < 4) return error.BadAlpha;
            break :blk @as(f32, @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little)));
        },
        .bf16 => blk: {
            if (t.bytes.len < 2) return error.BadAlpha;
            break :blk host.widen(std.mem.readInt(u16, t.bytes[0..2], .little));
        },
        .f16 => blk: {
            if (t.bytes.len < 2) return error.BadAlpha;
            break :blk @as(f16, @bitCast(std.mem.readInt(u16, t.bytes[0..2], .little)));
        },
        else => return error.BadAlpha,
    };
    if (!std.math.isFinite(value)) return error.BadAlpha;
    return value;
}

/// The adapter `name` in `dir` as core.runtime_lora's overlays for `base` (the file's exact values); fails its request.
pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, base: rl.BaseIdentity, shapes: []const rl.Target, targets: *const std.StringHashMapUnmanaged(Target)) !rl.Prepared {
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const a = scratch.allocator();
    // a PEFT folder (adapter_config.json + adapter_model.safetensors), else <name>.safetensors
    var path = try std.fs.path.join(a, &.{ dir, name, "adapter_model.safetensors" });
    const peft_config: ?[]const u8 = std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, name, "adapter_config.json" }), a, .limited(1 << 26)) catch |e| switch (e) {
        error.FileNotFound, error.NotDir => null,
        else => return e,
    };
    if (peft_config == null) path = try std.fmt.allocPrint(a, "{s}/{s}.safetensors", .{ dir, name });
    var file = st.File.open(gpa, io, path) catch |e| {
        std.log.err("lora {s}: cannot open {s} ({s})", .{ name, path, @errorName(e) });
        return error.LoraNotFound;
    };
    defer file.close(io);

    // Every factor under its PEFT name for this transformer's module (kohya's spellings and prefixes mapped).
    const named = try a.alloc(rl.NamedTensor, file.names.count());
    var count: usize = 0;
    var rank: ?usize = null;
    var alpha: ?f64 = null;
    var mixed = false;
    var downs: usize = 0;
    var alphas: usize = 0;
    var missed: usize = 0;
    for (file.names.keys()) |key| {
        const sp = split(key) orelse {
            std.log.err("lora {s}: {s} is not a LoRA factor (lora_down/lora_up/alpha or lora_A/lora_B)", .{ name, key });
            return error.LoraKeys;
        };
        const t = targets.get(sp.module) orelse {
            if (missed < 4) std.log.err("lora {s}: {s} names no projection of this transformer", .{ name, sp.module });
            missed += 1;
            continue;
        };
        const tensor = file.get(key).?;
        switch (sp.side) {
            .alpha => {
                const v = try scalar(tensor);
                if (alpha) |was| mixed = mixed or was != v else alpha = v;
                alphas += 1;
                continue;
            },
            .a => {
                downs += 1;
                if (tensor.rank == 2) {
                    if (rank) |was| mixed = mixed or was != tensor.dim(0) else rank = tensor.dim(0);
                }
            },
            .b => {},
        }
        const side = if (sp.side == .a) "lora_A" else "lora_B";
        named[count] = .{ .name = try std.fmt.allocPrint(a, "base_model.model.{s}.{s}.weight", .{ t.module, side }), .tensor = tensor };
        count += 1;
    }
    if (missed > 0) {
        std.log.err("lora {s}: {d} of its tensors match no projection here (a LoRA for another model?)", .{ name, missed });
        return error.LoraModules;
    }
    // PEFT: its own config; kohya: one rank and one alpha for all modules (alpha = rank when it has none)
    var synth: []const u8 = undefined;
    const cfg: rl.Config = if (peft_config) |text| rl.parseConfig(a, text) catch |e| {
        std.log.err("lora {s}: adapter_config.json refused ({s})", .{ name, @errorName(e) });
        return e;
    } else blk: {
        // an alpha on some modules and not others is two scales, as is a second rank or alpha value
        if (mixed or (alphas != 0 and alphas != downs)) {
            std.log.err("lora {s}: its modules differ in rank or alpha; one of each is what this engine reads", .{name});
            return error.UnsupportedLoRAVariant;
        }
        const r = rank orelse return error.LoraMissingFactor;
        if (r == 0) return error.UnsupportedLoRAVariant;
        if (alpha == null) std.log.info("lora {s}: no alpha and no adapter_config.json, so alpha = rank (scale 1)", .{name});
        const al = alpha orelse @as(f64, @floatFromInt(r));
        synth = try std.fmt.allocPrint(a, "{{\"peft_type\":\"LORA\",\"r\":{d},\"lora_alpha\":{d}}}", .{ r, al });
        break :blk .{ .rank = r, .alpha = al, .scale = al / @as(f64, @floatFromInt(r)) };
    };
    const id = rl.AdapterIdentity.fromBytes(peft_config orelse synth, file.map.memory);
    return rl.prepare(gpa, base, id, cfg, named[0..count], shapes) catch |e| {
        std.log.err("lora {s}: refused ({s})", .{ name, @errorName(e) });
        return e;
    };
}

test "adapter keys: kohya and PEFT spellings, with and without the usual prefixes" {
    const k = split("diffusion_model.layers.3.proj.q.lora_down.weight").?;
    try std.testing.expectEqualStrings("layers.3.proj.q", k.module);
    try std.testing.expectEqual(Side.a, k.side);
    try std.testing.expectEqual(Side.alpha, split("diffusion_model.layers.3.proj.q.alpha").?.side);
    try std.testing.expectEqualStrings("layers.0.proj.ffn_down", split("base_model.model.layers.0.proj.ffn_down.lora_B.weight").?.module);
    try std.testing.expectEqualStrings("layers_0_proj_q", split("lora_unet_layers_0_proj_q.lora_up.weight").?.module);
    try std.testing.expectEqualStrings("layers.1.proj.o", split("base_model.model.transformer.layers.1.proj.o.lora_A.default.weight").?.module);
    try std.testing.expect(split("layers.0.proj.q.weight") == null);
    const validName = @import("lora.zig").validName;
    try std.testing.expect(validName("moss-8step_dmd.v2"));
    try std.testing.expect(!validName("../etc"));
    try std.testing.expect(!validName(".hidden"));
}

test "scalar alpha rejects non-finite and truncated tensors across f32, bf16 and f16" {
    var f32_nan: [4]u8 = undefined;
    std.mem.writeInt(u32, &f32_nan, @as(u32, @bitCast(std.math.nan(f32))), .little);
    try std.testing.expectError(error.BadAlpha, scalar(.{ .dtype = .f32, .rank = 0, .shape = @splat(1), .bytes = &f32_nan }));
    var f32_inf: [4]u8 = undefined;
    std.mem.writeInt(u32, &f32_inf, @as(u32, @bitCast(std.math.inf(f32))), .little);
    try std.testing.expectError(error.BadAlpha, scalar(.{ .dtype = .f32, .rank = 0, .shape = @splat(1), .bytes = &f32_inf }));
    var bf16_inf: [2]u8 = undefined;
    std.mem.writeInt(u16, &bf16_inf, 0x7f80, .little);
    try std.testing.expectError(error.BadAlpha, scalar(.{ .dtype = .bf16, .rank = 0, .shape = @splat(1), .bytes = &bf16_inf }));
    var f16_nan: [2]u8 = undefined;
    std.mem.writeInt(u16, &f16_nan, 0x7e00, .little);
    try std.testing.expectError(error.BadAlpha, scalar(.{ .dtype = .f16, .rank = 0, .shape = @splat(1), .bytes = &f16_nan }));
    try std.testing.expectError(error.BadAlpha, scalar(.{ .dtype = .f32, .rank = 0, .shape = @splat(1), .bytes = &.{ 0, 0 } }));
    var f32_ok: [4]u8 = undefined;
    std.mem.writeInt(u32, &f32_ok, @as(u32, @bitCast(@as(f32, 16.0))), .little);
    try std.testing.expectEqual(@as(f64, 16.0), try scalar(.{ .dtype = .f32, .rank = 0, .shape = @splat(1), .bytes = &f32_ok }));
}
