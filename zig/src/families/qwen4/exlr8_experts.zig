//! An EXLR8 release's routed experts through the one interface the EXLR8 core fills: manifest, unit widths, codebooks.
const std = @import("std");
const st = @import("core").safetensors;
const cfg = @import("config.zig");

pub const Proj = enum { gate, up, down };
/// A routed unit's storage: K in half steps (K4.5 is 9) and the codebook its trellis tensor names.
pub const Unit = struct { twice_k: u8, codebook: []const u8 };

/// What the core gives the family: the manifest used, device bytes, and every routed unit [layer][expert][proj][unit].
pub const Source = struct {
    manifest: []const u8,
    bytes: usize,
    experts: usize,
    units: usize,
    table: []const Unit,

    /// Unit u of an expert's projection; down holds one unit an expert (u = 0).
    pub fn unit(s: *const Source, layer: usize, expert: usize, proj: Proj, u: usize) Unit {
        return s.table[((layer * s.experts + expert) * 3 + @backingInt(proj)) * s.units + u];
    }
};

/// Experts at `manifest` (null: the only one); until the core decodes them, refuses naming the missing feature.
pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, manifest: ?[]const u8, c: *const cfg.Config, p: *cfg.Problem) !Source {
    _ = manifest;
    var book: [64]u8 = undefined;
    var b: [160]u8 = undefined;
    const name = try codebook(a, io, dir, &book, p);
    return p.reject(try std.fmt.bufPrint(&b, "EXLR8 routed experts: {s} trellis at hidden {d} (no core decoder yet)", .{ name, c.hidden }));
}

/// The codebook layer 0's first width file names: bare `trellis.gate` is mcg, `trellis.gate.NAME` is NAME.
fn codebook(a: std.mem.Allocator, io: std.Io, dir: []const u8, out: []u8, p: *cfg.Problem) ![]const u8 {
    const first = "experts/exlr8-layer-000";
    const sub = try std.fs.path.join(a, &.{ dir, "experts" });
    defer a.free(sub);
    var d = std.Io.Dir.cwd().openDir(io, sub, .{ .iterate = true }) catch return p.reject(first);
    defer d.close(io);
    var name: [128]u8 = undefined;
    var len: usize = 0;
    var it = d.iterate();
    while (try it.next(io)) |e| {
        const width = std.mem.startsWith(u8, e.name, first[8..] ++ ".") and std.mem.endsWith(u8, e.name, ".safetensors") and
            !std.mem.endsWith(u8, e.name, ".index.safetensors") and e.name.len <= name.len;
        if (!width or (len > 0 and std.mem.order(u8, e.name, name[0..len]) != .lt)) continue;
        @memcpy(name[0..e.name.len], e.name);
        len = e.name.len;
    }
    if (len == 0) return p.reject(first);
    const path = try std.fs.path.join(a, &.{ sub, name[0..len] });
    defer a.free(path);
    var f = try st.File.open(a, io, path);
    defer f.close(io);
    if (f.names.contains("trellis.gate")) return "mcg";
    for (f.names.keys()) |k| if (std.mem.startsWith(u8, k, "trellis.gate.") and k.len - 13 <= out.len) {
        @memcpy(out[0 .. k.len - 13], k[13..]);
        return out[0 .. k.len - 13];
    };
    return p.reject(name[0..len]);
}
