//! The canonical EXL3 leaf reducer's own image: loaded, resolved and unloaded only in selected full-pack mode.
const std = @import("std");
const cuda = @import("cuda");

/// The image's three entry points, resolved in this order.
pub const symbols = [_][:0]const u8{ "fn_exl3_leaf_tree", "fn_exl3_leaf_partial", "fn_exl3_leaf_finish" };

pub const Leaf = struct {
    mod: cuda.Module,
    tree: cuda.Function,
    partial: cuda.Function,
    finish: cuda.Function,

    /// Null when full-pack mode is not selected: the ordinary path loads and resolves nothing here.
    pub fn load(d: *const cuda.Driver, image: []const u8, full_pack: bool) !?Leaf {
        if (!full_pack) return null;
        var mod = try cuda.Module.load(d, image);
        errdefer mod.unload();
        return .{ .mod = mod, .tree = try mod.function(symbols[0]), .partial = try mod.function(symbols[1]), .finish = try mod.function(symbols[2]) };
    }

    pub fn unload(l: *Leaf) void {
        l.mod.unload();
    }
};

const Trace = struct {
    var loads: usize = 0;
    var unloads: usize = 0;
    var names: [8][]const u8 = undefined;
    var lookups: usize = 0;

    fn reset() void {
        loads = 0;
        unloads = 0;
        lookups = 0;
    }

    fn load(m: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
        loads += 1;
        m.* = @ptrFromInt(0x1000);
        return 0;
    }

    fn function(f: *cuda.abi.Function, _: cuda.abi.Module, name: [*:0]const u8) callconv(.c) cuda.abi.Result {
        names[lookups] = std.mem.span(name);
        lookups += 1;
        f.* = @ptrFromInt(0x2000 + lookups);
        return 0;
    }

    fn unload(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
        unloads += 1;
        return 0;
    }

    fn driver() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.api.cuModuleLoadData = load;
        d.api.cuModuleGetFunction = function;
        d.api.cuModuleUnload = unload;
        return d;
    }
};

const fake_image: [8]u8 align(8) = @splat(1);

test "exl3: leaf image: with full-pack unset no module is loaded and no entry point is looked up" {
    const d = Trace.driver();
    Trace.reset();
    try std.testing.expect((try Leaf.load(&d, &fake_image, false)) == null);
    try std.testing.expectEqual(@as(usize, 0), Trace.loads + Trace.lookups + Trace.unloads);
}

test "exl3: leaf image: full-pack loads one module, resolves its three entries in order and unloads it" {
    const d = Trace.driver();
    Trace.reset();
    var leaf = (try Leaf.load(&d, &fake_image, true)).?;
    try std.testing.expectEqual(@as(usize, 1), Trace.loads);
    try std.testing.expectEqual(symbols.len, Trace.lookups);
    for (symbols, Trace.names[0..symbols.len]) |want, got| try std.testing.expectEqualStrings(want, got);
    leaf.unload();
    try std.testing.expectEqual(@as(usize, 1), Trace.unloads);
}
