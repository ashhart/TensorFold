//! The lane host's admission for a CUDA family: its pool fit check and the reason a request can never fit.
const std = @import("std");
const api = @import("engine_api");

/// `F`'s admission: a paged family's `fits`, and any family's `refuse`; null when a window a stream needs neither.
pub fn of(comptime F: type, loaded: anytype, paged: bool) ?api.Admit {
    const Fits = *const fn (ctx: *anyopaque, prompt: u32, max_tokens: u32) bool;
    const fits: Fits = if (comptime @hasDecl(F, "fits")) F.fits else return null;
    if (!paged and !@hasDecl(F, "refuse")) return null; // a window a stream with no refusal: nothing to admit
    return .{
        .ctx = loaded.ctx,
        .fits = if (paged) fits else fitsAlways, // no pool to wait for: every request it may take fits now
        .need = if (comptime @hasDecl(F, "kvNeed")) (if (paged) F.kvNeed else null) else null,
        .refuse = if (comptime @hasDecl(F, "refuse")) F.refuse else null,
    };
}

fn fitsAlways(_: *anyopaque, _: u32, _: u32) bool {
    return true;
}

test "admission without pages still refuses, and a window a stream with no refusal has none" {
    const Refusing = struct {
        pub fn fits(_: *anyopaque, _: u32, _: u32) bool {
            return true;
        }
        pub fn refuse(_: *anyopaque, _: u32, _: u32) ?[]const u8 {
            return null;
        }
    };
    const Window = struct {
        pub fn fits(_: *anyopaque, _: u32, _: u32) bool {
            return true;
        }
    };
    var ctx: u8 = 0;
    const loaded = .{ .ctx = @as(*anyopaque, &ctx) };
    const a = of(Refusing, loaded, false).?; // no pages: the refusal is wired over a fit that always holds
    try std.testing.expect(a.refuse != null and a.fits(&ctx, 1, 1));
    try std.testing.expect(of(Window, loaded, false) == null); // a window a stream with no refusal: nothing to admit
}
