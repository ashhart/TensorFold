//! create(T) applies no field default: each site here writes `v.* = .{...}`, loops defaultValue, or sets each one.
const std = @import("std");

const Site = struct { file: []const u8, src: []const u8, sig: []const u8, v: []const u8, decl: []const u8, ty: []const u8 };

fn site(comptime file: []const u8, comptime sig: []const u8, comptime v: []const u8, comptime decl: []const u8, comptime ty: []const u8) Site {
    return .{ .file = file, .src = @embedFile(file), .sig = sig, .v = v, .decl = @embedFile(decl), .ty = ty };
}

/// Every non-test create of a struct with defaults (D1314's sweep) at its init; a new by-hand init belongs here.
const sites = [_]Site{
    site("src/cuda/roce.zig", "fn setup(g: *Gather", "g", "src/cuda/roce.zig", "Gather"),
    site("src/native/inkling2.zig", "pub fn open(a: std.mem.Allocator", "h", "src/native/inkling2.zig", "Host"),
    site("src/native/glm_host.zig", "pub fn open(gpa: Allocator", "h", "src/native/glm_host.zig", "Host"),
    site("src/native/llama.zig", "pub fn open(a: std.mem.Allocator", "h", "src/native/llama.zig", "Host"),
    site("src/native/minimax_m3.zig", "pub fn open(a: std.mem.Allocator", "h", "src/native/minimax_m3.zig", "Host"),
    site("src/native/step5.zig", "pub fn open(a: std.mem.Allocator", "h", "src/native/step5.zig", "Host"),
    site("src/native/lfm2_moe.zig", "pub fn open(a: std.mem.Allocator", "h", "src/native/lfm2_moe.zig", "Host"),
    site("src/native/xpu_nem.zig", "fn openFamily(comptime S: type", "h", "src/native/xpu_nem.zig", "Host"),
    site("src/native/metal.zig", "pub fn open(a: Allocator", "h", "src/native/metal.zig", "Host"),
    site("src/native/ricursive.zig", "pub fn open(a: std.mem.Allocator", "h", "src/native/ricursive.zig", "Host"),
    site("src/native/flashnext_batch_host.zig", "pub fn openConfigured(gpa: std.mem.Allocator", "h", "src/native/flashnext_batch_host.zig", "Host"),
    site("src/native/flint.zig", "pub fn open(a: std.mem.Allocator", "h", "src/native/flint.zig", "Host"),
    site("src/native/lfm3.zig", "pub fn open(a: std.mem.Allocator", "h", "src/native/lfm3.zig", "Host"),
    site("src/native/hy4_metal.zig", "pub fn open(a: std.mem.Allocator", "h", "src/native/hy4_metal.zig", "Host"),
    site("src/native/hip.zig", "fn openWith(comptime F: type", "h", "src/native/hip.zig", "Host"),
    site("src/native/xpu_flashnext.zig", "pub fn open(a: Allocator", "h", "src/native/xpu_flashnext.zig", "Hosted"),
    site("src/native/xpu.zig", "fn openLanes(gpa: Allocator", "h", "src/native/xpu.zig", "LaneServed"),
    site("src/native/glm_dsa_host.zig", "pub fn open(gpa: Allocator", "h", "src/native/glm_dsa_host.zig", "Host"),
    site("src/native/spark25.zig", "pub fn open(a: std.mem.Allocator", "h", "src/native/spark25.zig", "Host"),
    site("src/native/qwen35.zig", "pub fn open(a: std.mem.Allocator", "h", "src/native/qwen35.zig", "Host"),
    site("src/native/gemma4.zig", "fn start(a: std.mem.Allocator", "h", "src/native/gemma4.zig", "Host"),
    site("src/native/qwen27_served.zig", "pub fn attach(parent: Allocator", "h", "src/native/qwen27_served.zig", "Host"),
    site("src/families/lfm3/xpu_engine.zig", "pub fn init(gpa: std.mem.Allocator", "e", "src/families/lfm3/xpu_engine.zig", "Engine"),
    site("src/families/lfm3/model.zig", "pub fn loadWithResidency(gpa: std.mem.Allocator", "m", "src/families/lfm3/model.zig", "Model"),
    site("src/families/drama3/cuda/tts.zig", "fn allocate(gpa: std.mem.Allocator", "t", "src/families/drama3/cuda/tts.zig", "Tts"),
    site("src/families/qwen3_5/backend/hip/engine/engine.zig", "pub fn load(gpa: std.mem.Allocator", "e", "src/families/qwen3_5/backend/hip/engine/engine.zig", "Engine"),
    site("src/families/qwen3_5/cuda_prompt_int8.zig", "pub fn create(gpa: std.mem.Allocator", "e", "src/families/qwen3_5/cuda_engine.zig", "Engine"),
    site("src/families/lfm2_moe/model.zig", "pub fn loadWithResidency(gpa: std.mem.Allocator", "m", "src/families/lfm2_moe/model.zig", "Model"),
    site("src/families/deepseek_v41/forward_graph.zig", "fn init(g: *Graphed", "g", "src/families/deepseek_v41/forward_graph.zig", "Graphed"),
    site("src/fabric/tp/tp.zig", "pub fn open(s: *Session", "s", "src/fabric/tp/tp.zig", "Session"),
    site("src/families/deepseek_v41/batch.zig", "pub fn init(gpa: std.mem.Allocator", "p", "src/families/deepseek_v41/batch_prof.zig", "WinProf"),
    site("src/families/deepseek_v41/cuda_model.zig", "pub fn open(gpa: std.mem.Allocator", "m", "src/families/deepseek_v41/cuda_model.zig", "Model"),
    site("src/families/deepseek_v41/serve_lanes.zig", "pub fn open(gpa: Allocator", "s", "src/families/deepseek_v41/serve_lanes.zig", "Served"),
    site("src/families/deepseek_v41/serve_engine.zig", "pub fn open(gpa: Allocator", "s", "src/families/deepseek_v41/serve_engine.zig", "Served"),
    site("src/families/deepseek_v41/metal/boot.zig", "pub fn open(a: Allocator", "b", "src/families/deepseek_v41/metal/boot.zig", "Boot"),
    site("src/families/glm/metal_dflash_model.zig", "pub fn open(a: std.mem.Allocator", "model", "src/families/glm/metal_dflash_model.zig", "Model"),
    site("src/families/glm/engine.zig", "pub fn loadWith(gpa: std.mem.Allocator", "e", "src/families/glm/engine.zig", "Engine"),
    site("src/families/glm/vision.zig", "pub fn load(gpa: std.mem.Allocator", "v", "src/families/glm/vision.zig", "Vision"),
    site("src/families/glm/kernels.zig", "fn assemble(gpa: std.mem.Allocator", "k", "src/families/glm/kernels.zig", "Kernels"),
    site("src/families/flint/model.zig", "pub fn load(gpa: std.mem.Allocator", "m", "src/families/flint/model.zig", "Model"),
    site("src/families/qwen27/idle_release.zig", "pub fn createModel(comptime Model: type", "model", "src/families/qwen27/model.zig", "Model"),
    site("src/families/qwen27/dflash/runtime_model.zig", "pub fn openBound(a: std.mem.Allocator", "model", "src/families/qwen27/dflash/runtime_model.zig", "Model"),
    site("src/families/glm_dsa/engine.zig", "pub fn load(gpa: std.mem.Allocator", "e", "src/families/glm_dsa/engine.zig", "Engine"),
    site("src/families/ricursive/model.zig", "pub fn load(gpa: std.mem.Allocator", "m", "src/families/ricursive/model.zig", "Model"),
    site("src/families/lighton_ocr/backend/hip/native.zig", "fn load(gpa: Allocator", "own", "src/families/lighton_ocr/backend/hip/native.zig", "Owned"),
    site("src/families/minimax_m3/model.zig", "pub fn load(gpa: std.mem.Allocator", "m", "src/families/minimax_m3/model.zig", "Model"),
    site("src/families/llama/model.zig", "pub fn loadPrepared(gpa: std.mem.Allocator", "m", "src/families/llama/model.zig", "Model"),
    site("src/families/dots_mocr/hip_backend.zig", "pub fn init(e: *engine.Engine", "h", "src/families/dots_mocr/hip_backend.zig", "Backend"),
    site("src/families/h3/cuda.zig", "pub fn load(gpa: std.mem.Allocator", "self", "src/families/h3/cuda.zig", "Model"),
    site("src/families/h3/prompt_cuda.zig", "pub fn init(gpa: std.mem.Allocator", "r", "src/families/h3/prompt_cuda.zig", "Runner"),
    site("src/families/inkling2/metal/model.zig", "pub fn load(gpa: std.mem.Allocator", "m", "src/families/inkling2/metal/model.zig", "Model"),
    site("src/families/inkling2/metal/small_model.zig", "fn loadDir(gpa: std.mem.Allocator", "m", "src/families/inkling2/metal/small_model.zig", "Model"),
    site("src/families/step5/model.zig", "pub fn load(gpa: std.mem.Allocator", "m", "src/families/step5/model.zig", "Model"),
    site("src/families/flashnext/cuda_prompt.zig", "pub fn initRank(gpa: std.mem.Allocator", "e", "src/families/flashnext/cuda_prompt.zig", "Engine"),
    site("src/families/flashnext/engine_load.zig", "pub fn loadConfigured(gpa: Allocator", "e", "src/families/flashnext/engine.zig", "Engine"),
    site("src/families/flashnext/hip/engine.zig", "pub fn load(gpa: std.mem.Allocator", "e", "src/families/flashnext/hip/engine.zig", "Engine"),
    site("src/families/nemotron/xpu_engine.zig", "pub fn init(gpa: std.mem.Allocator", "e", "src/families/nemotron/xpu_engine.zig", "Engine"),
    site("src/families/nemotron/model.zig", "pub fn load(allocator: std.mem.Allocator", "m", "src/families/nemotron/model.zig", "Model"),
    site("src/families/nemotron/train.zig", "pub fn init(gpa: std.mem.Allocator", "t", "src/families/nemotron/train.zig", "Trainer"),
    site("src/families/nemotron/hip/engine.zig", "pub fn load(gpa: std.mem.Allocator", "e", "src/families/nemotron/hip/engine.zig", "Engine"),
    site("src/core/rows_prefetch.zig", "pub fn start(f: *Prefetch", "rd.?", "src/core/rows_prefetch.zig", "Read"),
    site("src/hip/comm/group.zig", "pub fn join(gpa: std.mem.Allocator", "g", "src/hip/comm/group.zig", "Joined"),
    site("src/fabric/mcdma.zig", "fn start(self: *Endpoint", "self", "src/fabric/mcdma.zig", "Endpoint"),
};

/// `src` with comments and string, multiline string and character literals blanked: their braces and `=` never count.
fn code(a: std.mem.Allocator, src: []const u8) ![]u8 {
    const out = try a.dupe(u8, src);
    var i: usize = 0;
    while (i < out.len) : (i += 1) {
        if (std.mem.startsWith(u8, out[i..], "//") or std.mem.startsWith(u8, out[i..], "\\\\")) {
            while (i < out.len and out[i] != '\n') : (i += 1) out[i] = ' ';
        } else if (out[i] == '"' or out[i] == '\'') {
            const q = out[i];
            i += 1;
            while (i < out.len and out[i] != q and out[i] != '\n') : (i += 1) {
                if (out[i] == '\\' and i + 1 < out.len) {
                    out[i] = ' ';
                    i += 1;
                }
                out[i] = ' ';
            }
        }
    }
    return out;
}

/// The index just past the `}` closing the `{` at `open`.
fn closing(c: []const u8, open: usize) !usize {
    var depth: usize = 0;
    for (c[open..], open..) |ch, i| switch (ch) {
        '{' => depth += 1,
        '}' => {
            depth -= 1;
            if (depth == 0) return i + 1;
        },
        else => {},
    };
    return error.Unbalanced;
}

/// The fields of `ty` (`const ty = struct {`, or a generic `fn ty(...)` returning one) given a value besides undefined.
fn defaulted(a: std.mem.Allocator, c: []const u8, ty: []const u8) !std.ArrayList([]const u8) {
    const head = try std.fmt.allocPrint(a, "const {s} = ", .{ty});
    var at: usize = 0;
    const open = while (std.mem.indexOfPos(u8, c, at, head)) |h| : (at = h + head.len) {
        const rest = std.mem.trimStart(u8, c[h + head.len ..], " ");
        if (std.mem.startsWith(u8, rest, "struct") or std.mem.startsWith(u8, rest, "extern struct")) break std.mem.indexOfScalarPos(u8, c, h, '{').?;
    } else generic: {
        // a generic's struct: `fn ty(...) type { return struct {`
        const f = std.mem.indexOf(u8, c, try std.fmt.allocPrint(a, "fn {s}(", .{ty})) orelse return error.NoStruct;
        const r = std.mem.indexOfPos(u8, c, f, "return struct") orelse return error.NoStruct;
        break :generic std.mem.indexOfScalarPos(u8, c, r, '{').?;
    };
    const end = try closing(c, open);
    var out: std.ArrayList([]const u8) = .empty;
    var depth: usize = 0;
    var i = open + 1;
    while (i < end - 1) {
        const line_end = std.mem.indexOfScalarPos(u8, c, i, '\n') orelse end;
        const line = std.mem.trim(u8, c[i..line_end], " \t\r");
        if (depth == 0 and line.len > 0 and fieldStart(line)) {
            // the field runs to the `,` that ends it at nesting zero
            var nest: isize = 0;
            var j = i;
            while (j < end - 1) : (j += 1) switch (c[j]) {
                '(', '[', '{' => nest += 1,
                ')', ']', '}' => nest -= 1,
                ',' => if (nest == 0) break,
                else => {},
            };
            const field = c[i..j];
            const colon = std.mem.indexOfScalar(u8, field, ':').?;
            const name = std.mem.trim(u8, field[0..colon], " \t\r\n");
            if (defaultOf(field[colon + 1 ..])) |value| {
                if (!std.mem.eql(u8, std.mem.trim(u8, value, " \t\r\n"), "undefined")) try out.append(a, name);
            }
            i = j + 1;
            continue;
        }
        for (c[i..line_end]) |ch| switch (ch) {
            '{' => depth += 1,
            '}' => depth -|= 1,
            else => {},
        };
        i = line_end + 1;
    }
    return out;
}

/// A field's first line: `name:` or `@"name":`, not a declaration.
fn fieldStart(line: []const u8) bool {
    for ([_][]const u8{ "pub ", "const ", "fn ", "var ", "comptime ", "test ", "_ = ", "inline ", "export ", "extern ", "usingnamespace " }) |p| {
        if (std.mem.startsWith(u8, line, p)) return false;
    }
    var k: usize = 0;
    if (std.mem.startsWith(u8, line, "@\"")) {
        k = (std.mem.indexOfScalarPos(u8, line, 2, '"') orelse return false) + 1;
    } else while (k < line.len and (std.ascii.isAlphanumeric(line[k]) or line[k] == '_')) k += 1;
    if (k == 0) return false;
    const rest = std.mem.trimStart(u8, line[k..], " ");
    return rest.len > 0 and rest[0] == ':';
}

/// The text after a field type's `=` at nesting zero (not `==`, `=>`, `<=`, `>=`, `!=`), or null.
fn defaultOf(after_colon: []const u8) ?[]const u8 {
    var nest: isize = 0;
    for (after_colon, 0..) |ch, k| switch (ch) {
        '(', '[', '{' => nest += 1,
        ')', ']', '}' => nest -= 1,
        '=' => if (nest == 0) {
            const prev = if (k > 0) after_colon[k - 1] else ' ';
            const next = if (k + 1 < after_colon.len) after_colon[k + 1] else ' ';
            if (next != '=' and next != '>' and std.mem.indexOfScalar(u8, "=!<>+-*/%&|^", prev) == null) return after_colon[k + 1 ..];
        },
        else => {},
    };
    return null;
}

/// The body of the function whose signature starts with `sig`.
fn body(c: []const u8, src: []const u8, sig: []const u8) ![]const u8 {
    const at = std.mem.indexOf(u8, src, sig) orelse return error.NoFunction;
    var nest: usize = 0;
    var i = at + std.mem.indexOfScalar(u8, sig, '(').?;
    while (i < c.len) : (i += 1) switch (c[i]) {
        '(' => nest += 1,
        ')' => nest -= 1,
        '{' => if (nest == 0) return c[i..try closing(c, i)],
        else => {},
    };
    return error.NoBody;
}

/// Whether `text` holds `v` as a whole name (not after a letter, digit, `_` or `.`) followed by `rest`.
fn named(text: []const u8, v: []const u8, rest: []const u8) bool {
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, text, at, v)) |i| : (at = i + 1) {
        if (i > 0 and (std.ascii.isAlphanumeric(text[i - 1]) or text[i - 1] == '_' or text[i - 1] == '.')) continue;
        var j = i + v.len;
        if (!std.mem.startsWith(u8, text[j..], rest)) continue;
        j += rest.len;
        if (rest[rest.len - 1] == '=') {
            if (j < text.len and text[j] == '=') continue;
        } else if (j < text.len and (std.ascii.isAlphanumeric(text[j]) or text[j] == '_')) continue;
        return true;
    }
    return false;
}

/// The defaulted fields of the site's struct its init leaves unset; empty when a full literal or reflection sets all.
fn unset(a: std.mem.Allocator, s: Site) !std.ArrayList([]const u8) {
    const fields = try defaulted(a, try code(a, s.decl), s.ty);
    const b = try body(try code(a, s.src), s.src, s.sig);
    var missing: std.ArrayList([]const u8) = .empty;
    if (named(b, s.v, ".* = .{") or std.mem.indexOf(u8, b, ".defaultValue(") != null) return missing;
    for (fields.items) |f| {
        const rest = try std.fmt.allocPrint(a, ".{s} =", .{f});
        if (!named(b, s.v, rest)) try missing.append(a, f);
    }
    return missing;
}

test "create defaults: every listed engine, host and model init applies each declared default" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var bad: usize = 0;
    for (sites) |s| {
        const missing = unset(arena.allocator(), s) catch |err| {
            std.debug.print("{s} ({s}, {s}): {s}\n", .{ s.file, s.sig, s.ty, @errorName(err) });
            return err;
        };
        if (missing.items.len == 0) continue;
        bad += 1;
        std.debug.print("{s} ({s}): {s}.* leaves", .{ s.file, s.sig, s.v });
        for (missing.items) |f| std.debug.print(" {s}", .{f});
        std.debug.print(" as create left it\n", .{});
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "create defaults: every listed struct declares a default, so each site checks something" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for (sites) |s| {
        const fields = defaulted(arena.allocator(), try code(arena.allocator(), s.decl), s.ty) catch |err| {
            std.debug.print("{s} ({s}): {s}\n", .{ s.file, s.ty, @errorName(err) });
            return err;
        };
        if (fields.items.len == 0) std.debug.print("{s}: {s} has no default\n", .{ s.file, s.ty });
        try std.testing.expect(fields.items.len > 0);
    }
}

test "create defaults control: a struct's defaults, and a site that sets one of two by hand" {
    const decl =
        \\pub const Thing = struct {
        \\    a: u32,
        \\    b: ?*u8 = null, // a pointer, "= not a default"
        \\    c: [2]u8 = .{ 1, 2 },
        \\    d: u8 = undefined,
        \\    pub const e: u8 = 3;
        \\    fn f(t: Thing) bool {
        \\        return t.a == 0;
        \\    }
        \\};
    ;
    const init =
        \\pub fn make(gpa: Alloc) !*Thing {
        \\    const t = try gpa.create(Thing);
        \\    t.a = 1;
        \\    t.b = null;
        \\    if (t.c[0] == 1) {}
        \\    return t;
        \\}
    ;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fields = try defaulted(a, try code(a, decl), "Thing");
    try std.testing.expectEqual(@as(usize, 2), fields.items.len);
    try std.testing.expectEqualStrings("b", fields.items[0]);
    try std.testing.expectEqualStrings("c", fields.items[1]);
    const s: Site = .{ .file = "inline", .src = init, .sig = "pub fn make(gpa: Alloc", .v = "t", .decl = decl, .ty = "Thing" };
    const missing = try unset(a, s);
    try std.testing.expectEqual(@as(usize, 1), missing.items.len);
    try std.testing.expectEqualStrings("c", missing.items[0]);
    const full: Site = .{ .file = "inline", .src = "fn make(x: u8) void {\n    t.* = .{ .a = 1 };\n}\n", .sig = "fn make(x: u8", .v = "t", .decl = decl, .ty = "Thing" };
    try std.testing.expectEqual(@as(usize, 0), (try unset(a, full)).items.len);
}
