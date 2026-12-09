//! Kindling AI's EXLR8 release folders of Inkling 2 Mini, read from the exlr8 spec's FORMAT.md (MIT or Apache-2.0).
const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const config = @import("config.zig");
const names = @import("names.zig");
const manifest = @import("exlr8_manifest.zig");

/// The cards' BF16 file of every tensor but the routed experts.
pub const nonexperts = "model-nonexperts.safetensors";
/// The root safetensors files the cards list beside FORMAT.md's layout.
const card_files = [_][]const u8{ nonexperts, "mtp.safetensors", "dflash2-melded.safetensors" };

/// The cards' Q4_0 DFlash2 drafter (gr8-ink2-dflash2-melded-v1); a later change reads it.
pub const melded = "dflash2-melded.safetensors";

/// --drafter on the melded file, or on a folder holding it and no MTP head, refused by name.
pub fn drafterRefusal(io: std.Io, path: []const u8) ?[]const u8 {
    const file = std.mem.eql(u8, std.fs.path.basename(path), melded);
    if (file or (manifest.has(io, path, melded) and !manifest.has(io, path, "mtp.safetensors") and !manifest.has(io, path, "config.json")))
        return "--drafter " ++ melded ++ ": the release's Q4_0 DFlash2 drafter is not read by this build; serve without --drafter";
    return null;
}

/// Which path a folder's experts take: an EXLR8 release by its own files, else config.json's quantization.
pub const Route = enum { exlr8, modelopt_nvfp4, exl3_kortexa_v1, exl3_mini_v1, mlx_affine4 };

pub fn route(io: std.Io, dir: []const u8, c: *const config.Config) Route {
    if (is(io, dir)) return .exlr8;
    return switch (c.quant) {
        inline else => |q| @field(Route, @tagName(q)),
    };
}

/// A release folder by its own files, a manifest beside the non-expert file; quantization_config is never read.
pub fn is(io: std.Io, dir: []const u8) bool {
    if (!manifest.has(io, dir, nonexperts)) return false;
    var d = manifest.open(io, dir, "manifests") orelse return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch return false) |e| if (manifest.manifestName(e.name) != null) return true;
    return false;
}

/// Every file the loader reads is one the cards or FORMAT.md name, and the BF16 files hold exactly the BF16 map.
pub fn check(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const config.Config, why: *config.Why) !void {
    try listed(io, dir, why, c.text.layers);
    const shards = try core.checkpoint_host.shardFiles(gpa, io, dir);
    defer core.checkpoint_host.freeShardFiles(gpa, shards);
    for (shards) |path| {
        const base = std.fs.path.basename(path);
        if (!std.mem.eql(u8, base, nonexperts)) {
            why.set("{s}: the weight index names a file the card does not list (its non-expert tensors are in {s})", .{ base, nonexperts });
            return error.Exlr8File;
        }
        try mapped(gpa, io, path, c, .nonexperts, why);
    }
    var b: [std.fs.max_path_bytes]u8 = undefined;
    if (manifest.has(io, dir, "mtp.safetensors")) try mapped(gpa, io, try std.fmt.bufPrint(&b, "{s}/mtp.safetensors", .{dir}), c, .mtp, why);
}

/// The file's header against the BF16 map of `file`: a missing, extra or retyped tensor is refused by name.
fn mapped(gpa: std.mem.Allocator, io: std.Io, path: []const u8, c: *const config.Config, file: names.File, why: *config.Why) !void {
    const base = std.fs.path.basename(path);
    if (file == .mtp and c.mtp == null) {
        why.set("{s}: config.json has no mtp_config to read it by", .{base});
        return error.Exlr8File;
    }
    var md = try st.Metadata.read(gpa, io, path);
    defer md.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const r = try names.check(arena.allocator(), c, md.names, file);
    if (r.clean()) return;
    if (r.unknown.items.len > 0) {
        why.set("{s}: {s} is not in Inkling 2 Mini's BF16 map, and neither the card nor FORMAT.md defines it", .{ base, r.unknown.items[0] });
    } else if (r.missing.items.len > 0) {
        why.set("{s}: no {s}", .{ base, r.missing.items[0] });
    } else why.set("{s}: {s} has another dtype or shape than the BF16 map's", .{ base, r.wrong.items[0] });
    return error.Exlr8File;
}

/// Root safetensors, experts/ and manifests/ hold only names the cards or FORMAT.md's release layout give.
fn listed(io: std.Io, dir: []const u8, why: *config.Why, layers: u32) !void {
    var root = manifest.open(io, dir, ".") orelse return error.Exlr8File;
    defer root.close(io);
    var it = root.iterate();
    while (try it.next(io)) |e| {
        if (e.kind == .directory or !std.mem.endsWith(u8, e.name, ".safetensors")) continue;
        for (card_files) |n| {
            if (std.mem.eql(u8, e.name, n)) break;
        } else return named(why, "{s}: a root safetensors file neither the card nor FORMAT.md's release layout lists", .{e.name});
    }
    if (manifest.open(io, dir, "experts")) |d| {
        var sub = d;
        defer sub.close(io);
        var ex = sub.iterate();
        while (try ex.next(io)) |e| if (!expertName(e.name, layers)) return named(why, "experts/{s}: not a FORMAT.md expert file name for layers 0-{d}", .{ e.name, layers - 1 });
    }
    if (manifest.open(io, dir, "manifests")) |d| {
        var sub = d;
        defer sub.close(io);
        var mi = sub.iterate();
        while (try mi.next(io)) |e| {
            const json = manifest.manifestName(e.name) != null;
            const tensors = std.mem.startsWith(u8, e.name, manifest.prefix) and std.mem.endsWith(u8, e.name, ".safetensors");
            if (!json and !tensors) return named(why, "manifests/{s}: not a FORMAT.md manifest name", .{e.name});
        }
    }
}

fn named(why: *config.Why, comptime fmt: []const u8, args: anytype) error{Exlr8File} {
    why.set(fmt, args);
    return error.Exlr8File;
}

/// exlr8-layer-LLL.TAG.safetensors with L < layers and TAG `index`, a width name (k2, k4p5) or a native store.
fn expertName(file: []const u8, layers: u32) bool {
    const head = "exlr8-layer-";
    if (!std.mem.startsWith(u8, file, head) or !std.mem.endsWith(u8, file, ".safetensors") or file.len < head.len + 5) return false;
    const l = std.fmt.parseInt(u32, file[head.len..][0..3], 10) catch return false;
    if (l >= layers or file[head.len + 3] != '.') return false;
    const tag = file[head.len + 4 .. file.len - ".safetensors".len];
    if (std.mem.eql(u8, tag, "index") or std.mem.eql(u8, tag, "mxfp4") or std.mem.eql(u8, tag, "fp8b32")) return true;
    return manifest.widthTag(tag) != null;
}
