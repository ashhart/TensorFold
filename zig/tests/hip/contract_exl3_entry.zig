//! The EXL3 live entry retains full-linear references and adds exact list and served screen operators.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const dense = @import("contract_exl3.zig");
const routed = @import("contract_exl3_routed.zig");
const grouped = @import("contract_exl3_grouped.zig");
const listed = @import("contract_exl3_list.zig");
const screen = @import("contract_exl3_screen.zig");
const Profile = @import("contract_entry.zig").Profile;
const g = core.contract.gates;

pub fn run(a: std.mem.Allocator, _: std.Io, _: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var l = try hip.Launcher.load(&r, .{}, hip.kernels.images);
    defer l.unload();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    var full: [dense.registrations.len]dense.Case = undefined;
    for (&full, dense.registrations) |*item, reg| item.* = .init(a, &r, s, &l, reg);
    defer for (&full) |*item| item.deinit();
    for (&full) |*item| try kernels.append(a, item.kernel());
    var routes: [routed.registrations.len]routed.Case = undefined;
    for (&routes, routed.registrations) |*item, reg| item.* = .init(a, &r, s, &l, reg);
    defer for (&routes) |*item| item.deinit();
    for (&routes) |*item| try kernels.append(a, item.kernel());
    var groups: [grouped.registrations.len]grouped.Case = undefined;
    for (&groups, grouped.registrations) |*item, reg| item.* = .init(a, &r, s, &l, reg);
    defer for (&groups) |*item| item.deinit();
    for (&groups) |*item| try kernels.append(a, item.kernel());
    var lists: [hip.launches.exl3.widths.len * 2 + 1]listed.Case = undefined;
    for (hip.launches.exl3.widths, 0..) |width, i| {
        lists[i * 2] = .init(a, &r, s, &l, width, false, false);
        lists[i * 2 + 1] = .init(a, &r, s, &l, width, true, false);
    }
    lists[lists.len - 1] = .init(a, &r, s, &l, 16, true, true);
    defer for (&lists) |*item| item.deinit();
    for (&lists) |*item| try kernels.append(a, item.kernel());
    var screens: [7]screen.Case = .{
        .initEdges(a, &r, s, &l),
        .init(a, &r, s, &l, 1, .none),
        .init(a, &r, s, &l, 4, .none),
        .initTp2(a, &r, s, &l),
        .init(a, &r, s, &l, 1, .prune),
        .init(a, &r, s, &l, 1, .bound),
        .init(a, &r, s, &l, 1, .nonfinite),
    };
    defer for (&screens) |*item| item.deinit();
    // Screen arithmetic is served only on gfx12; every architecture still runs exact list and full-head cases.
    if (l.dense.wmma12) for (&screens) |*item| try kernels.append(a, item.kernel());
    var tally: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x5c2e, &tally);
    return tally;
}
