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

/// A struct field's name and its declared default (trimmed).
const Field = struct { name: []const u8, value: []const u8 };

/// The fields of `ty` (`const ty = struct {`, or a generic `fn ty(...)` returning one) given a value besides undefined.
fn defaulted(a: std.mem.Allocator, c: []const u8, ty: []const u8) !std.ArrayList(Field) {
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
    var out: std.ArrayList(Field) = .empty;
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
                const v = std.mem.trim(u8, value, " \t\r\n");
                if (!std.mem.eql(u8, v, "undefined")) try out.append(a, .{ .name = name, .value = v });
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

/// Whether `text` holds `v` as a whole name (not after a letter, digit or `_`) followed by `rest`.
fn named(text: []const u8, v: []const u8, rest: []const u8) bool {
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, text, at, v)) |i| : (at = i + 1) {
        if (i > 0 and (std.ascii.isAlphanumeric(text[i - 1]) or text[i - 1] == '_')) continue;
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
    return missingIn(a, try body(try code(a, s.src), s.src, s.sig), s.v, fields.items);
}

/// The `fields` that `b` leaves unset on `v`, after a whole write, a defaultValue loop or zeroing (zero defaults only).
fn missingIn(a: std.mem.Allocator, b: []const u8, v: []const u8, fields: []const Field) !std.ArrayList([]const u8) {
    var missing: std.ArrayList([]const u8) = .empty;
    if (wholeSet(b, v) or std.mem.indexOf(u8, b, ".defaultValue(") != null) return missing;
    const zeroed = std.mem.indexOf(u8, b, try std.fmt.allocPrint(a, "@memset(std.mem.asBytes({s}), 0)", .{v})) != null;
    for (fields) |f| {
        if (zeroed and zero(f.value)) continue;
        if (!named(b, v, try std.fmt.allocPrint(a, ".{s} =", .{f.name}))) try missing.append(a, f.name);
    }
    return missing;
}

/// Whether `b` writes all of `v` at once (`v.* = ` anything but undefined): a literal, a copy or a constructor's value.
fn wholeSet(b: []const u8, v: []const u8) bool {
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, b, at, v)) |i| : (at = i + 1) {
        if (i > 0 and (std.ascii.isAlphanumeric(b[i - 1]) or b[i - 1] == '_')) continue;
        const rest = b[i + v.len ..];
        if (!std.mem.startsWith(u8, rest, ".* = ")) continue;
        if (!std.mem.startsWith(u8, std.mem.trimStart(u8, rest[".* = ".len..], " "), "undefined")) return true;
    }
    return false;
}

/// Whether a default is all zero bytes, so a `@memset(..., 0)` applies it.
fn zero(value: []const u8) bool {
    for ([_][]const u8{ "0", "false", "null", "@splat(0)", "&.{}" }) |z| {
        if (std.mem.eql(u8, value, z)) return true;
    }
    return false;
}

/// A create in a walked file whose struct keeps defaults its block never applies.
const Found = struct { line: usize, ty: []const u8, missing: std.ArrayList([]const u8) };

/// The name a create's result lands in, from the line's text before `.create(`: `const e`, `var e: *T`, `self.e`.
fn target(before: []const u8) ?[]const u8 {
    var eq: usize = 0;
    const at = while (std.mem.indexOfScalarPos(u8, before, eq, '=')) |i| : (eq = i + 1) {
        if (i + 1 < before.len and before[i + 1] == '=') continue;
        if (i > 0 and std.mem.indexOfScalar(u8, "=!<>", before[i - 1]) != null) continue;
        break i;
    } else return null;
    var lhs = std.mem.trim(u8, before[0..at], " \t");
    for ([_][]const u8{ "const ", "var " }) |p| {
        if (std.mem.startsWith(u8, lhs, p)) lhs = lhs[p.len..];
    }
    if (std.mem.indexOfScalar(u8, lhs, ':')) |colon| lhs = lhs[0..colon];
    lhs = std.mem.trim(u8, lhs, " \t");
    if (lhs.len == 0 or lhs[0] == '.') return null; // a literal's field: no name to follow
    return lhs;
}

/// Whether `at` sits inside a `test` block of the comment-blanked source `c`.
fn inTest(c: []const u8, at: usize) !bool {
    var from = at;
    while (std.mem.lastIndexOf(u8, c[0..from], "test ")) |t| : (from = t) {
        if (t > 0 and !std.ascii.isWhitespace(c[t - 1])) continue;
        const rest = std.mem.trimStart(u8, c[t + "test ".len ..], " ");
        if (rest.len == 0 or (rest[0] != '"' and rest[0] != '{')) continue;
        const open = std.mem.indexOfScalarPos(u8, c, t, '{') orelse return false;
        return try closing(c, open) > at; // tests don't nest, so the nearest one decides
    }
    return false;
}

/// Whether `word` opens a statement or literal block, so the enclosing `{` is nested, not a function's.
fn blockKeyword(word: []const u8) bool {
    const kws = [_][]const u8{
        "if",     "else",  "for",   "while",  "switch",   "catch",     "orelse",
        "try",    "do",    "defer", "inline", "comptime", "nosuspend", "suspend",
        "resume", "asm",   "and",   "or",     "return",   "const",     "var",
        "struct", "union", "enum",  "opaque", "errdefer", "test",      "unreachable",
    };
    for (kws) |kw| if (std.mem.eql(u8, word, kw)) return true;
    return false;
}

/// The index past the `}` closing the function whose body holds `at`, so field writes after an inner block count.
fn functionEnd(c: []const u8, at: usize) usize {
    var p = at;
    while (true) {
        var depth: usize = 0;
        var open: usize = 0;
        var found = false;
        var i = p;
        while (i > 0) {
            i -= 1;
            switch (c[i]) {
                '}' => depth += 1,
                '{' => {
                    if (depth == 0) {
                        open = i;
                        found = true;
                        break;
                    }
                    depth -= 1;
                },
                else => {},
            }
        }
        if (!found) return c.len;
        var j = open;
        while (j > 0 and std.ascii.isWhitespace(c[j - 1])) j -= 1;
        if (j == 0) return c.len;
        var end = j;
        if (c[j - 1] == ')') {
            // The word before the parens decides: a condition's is a nested block, a signature's is the function.
            var parens: usize = 0;
            while (end > 0) {
                end -= 1;
                if (c[end] == ')') parens += 1;
                if (c[end] == '(') {
                    parens -= 1;
                    if (parens == 0) break;
                }
            }
            while (end > 0 and std.ascii.isWhitespace(c[end - 1])) end -= 1;
        } else if (!std.ascii.isAlphanumeric(c[j - 1]) and c[j - 1] != '_') {
            p = open; // a label, payload or literal's `{`: keep looking for the function's
            continue;
        }
        var start = end;
        while (start > 0 and (std.ascii.isAlphanumeric(c[start - 1]) or c[start - 1] == '_')) start -= 1;
        if (!blockKeyword(c[start..end])) return closing(c, open) catch c.len;
        p = open;
    }
}

/// Where `src` imports `ty` from: `const ty = @import("f.zig").ty;` or `const ty = m.ty;` with `m` imported.
fn importOf(a: std.mem.Allocator, c: []const u8, src: []const u8, ty: []const u8) !?[]const u8 {
    var module: ?[]const u8 = null;
    const via = try std.fmt.allocPrint(a, "const {s} = ", .{ty});
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, c, at, via)) |h| : (at = h + 1) {
        const rest = c[h + via.len ..];
        var k: usize = 0;
        while (k < rest.len and (std.ascii.isAlphanumeric(rest[k]) or rest[k] == '_')) k += 1;
        if (k > 0 and std.mem.startsWith(u8, rest[k..], try std.fmt.allocPrint(a, ".{s};", .{ty}))) module = rest[0..k];
    }
    const head = try std.fmt.allocPrint(a, "const {s} = @import(\"", .{module orelse ty});
    const p = (std.mem.indexOf(u8, c, head) orelse return null) + head.len;
    const q = std.mem.indexOfScalarPos(u8, c, p, '"') orelse return null;
    const tail = if (module == null) try std.fmt.allocPrint(a, "\").{s};", .{ty}) else "\");";
    if (!std.mem.startsWith(u8, c[q..], tail) or !std.mem.endsWith(u8, src[p..q], ".zig")) return null;
    return src[p..q]; // `code` blanks string literals, so the path comes from `src` at the same offsets
}

/// Each unlisted create(T) outside a test, T a struct here or read through `imports`, whose block leaves a default.
fn walkFile(a: std.mem.Allocator, path: []const u8, src: []const u8, imports: anytype, found: *std.ArrayList(Found)) !usize {
    const c = try code(a, src);
    var checked: usize = 0;
    var at: usize = 0;
    next: while (std.mem.indexOfPos(u8, c, at, ".create(")) |i| : (at = i + 1) {
        const open = i + ".create(".len;
        var k = open;
        while (k < c.len and (std.ascii.isAlphanumeric(c[k]) or c[k] == '_')) k += 1;
        if (k == open or k >= c.len or c[k] != ')') continue;
        const ty = c[open..k];
        if (try inTest(c, i)) continue;
        for (sites) |s| {
            if (std.mem.eql(u8, s.file, path) and std.mem.eql(u8, s.ty, ty)) continue :next;
        }
        const fields = defaulted(a, c, ty) catch |err| switch (err) {
            error.NoStruct => from: {
                // shortcut: `Self = @This()` and other spellings aren't resolved; list such an init in `sites` by hand
                const rel = try importOf(a, c, src, ty) orelse continue;
                const other = try imports.read(a, rel) orelse continue;
                break :from defaulted(a, try code(a, other), ty) catch |e| switch (e) {
                    error.NoStruct => continue,
                    else => return e,
                };
            },
            else => return err,
        };
        if (fields.items.len == 0) continue;
        checked += 1;
        const line_start = if (std.mem.lastIndexOfScalar(u8, c[0..i], '\n')) |n| n + 1 else 0;
        const line = 1 + std.mem.count(u8, c[0..i], "\n");
        const v = target(c[line_start..i]) orelse {
            var all: std.ArrayList([]const u8) = .empty; // returned or handed on as create left it
            for (fields.items) |f| try all.append(a, f.name);
            try found.append(a, .{ .line = line, .ty = ty, .missing = all });
            continue;
        };
        const missing = try missingIn(a, c[k..functionEnd(c, i)], v, fields.items);
        if (missing.items.len > 0) try found.append(a, .{ .line = line, .ty = ty, .missing = missing });
    }
    return checked;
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
    try std.testing.expectEqualStrings("b", fields.items[0].name);
    try std.testing.expectEqualStrings("c", fields.items[1].name);
    const s: Site = .{ .file = "inline", .src = init, .sig = "pub fn make(gpa: Alloc", .v = "t", .decl = decl, .ty = "Thing" };
    const missing = try unset(a, s);
    try std.testing.expectEqual(@as(usize, 1), missing.items.len);
    try std.testing.expectEqualStrings("c", missing.items[0]);
    const full: Site = .{ .file = "inline", .src = "fn make(x: u8) void {\n    t.* = .{ .a = 1 };\n}\n", .sig = "fn make(x: u8", .v = "t", .decl = decl, .ty = "Thing" };
    try std.testing.expectEqual(@as(usize, 0), (try unset(a, full)).items.len);
}

/// A walked file's imports, read from its own folder.
const Beside = struct {
    dir: std.Io.Dir,
    io: std.Io,
    fn read(b: Beside, a: std.mem.Allocator, rel: []const u8) !?[]const u8 {
        return b.dir.readFileAlloc(b.io, rel, a, .limited(16 << 20)) catch |err| switch (err) {
            error.FileNotFound => null,
            else => err,
        };
    }
};

/// Imports for the controls: `far.zig` and `mod.zig` are known, any other is unreadable.
const Stub = struct {
    fn read(_: Stub, _: std.mem.Allocator, rel: []const u8) !?[]const u8 {
        if (std.mem.eql(u8, rel, "far.zig")) return "pub const Far = struct {\n    rows: usize = 0,\n    x: u8,\n};\n";
        if (std.mem.eql(u8, rel, "mod.zig")) return "pub const Near = struct {\n    on: bool = false,\n};\n";
        return null;
    }
};

test "create defaults: every create of a struct with defaults, declared in its file or imported by name, applies them" {
    const io = std.testing.io;
    var dir = try std.Io.Dir.cwd().openDir(io, "zig/src", .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(std.testing.allocator);
    defer walker.deinit();
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var checked: usize = 0;
    var bad: usize = 0;
    while (try walker.next(io)) |e| {
        if (e.kind != .file or !std.mem.endsWith(u8, e.basename, ".zig") or std.mem.indexOf(u8, e.basename, "test") != null) continue;
        defer _ = arena.reset(.free_all);
        const a = arena.allocator();
        var found: std.ArrayList(Found) = .empty;
        const path = try std.fmt.allocPrint(a, "src/{s}", .{try std.mem.replaceOwned(u8, a, e.path, "\\", "/")});
        const beside: Beside = .{ .dir = e.dir, .io = io };
        checked += try walkFile(a, path, try e.dir.readFileAlloc(io, e.basename, a, .limited(16 << 20)), beside, &found);
        for (found.items) |f| {
            bad += 1;
            std.debug.print("zig/{s}:{d}: create({s}) leaves", .{ path, f.line, f.ty });
            for (f.missing.items) |m| std.debug.print(" {s}", .{m});
            std.debug.print(" as create left it: set them, or list the init that does in `sites`\n", .{});
        }
    }
    try std.testing.expect(checked > 0);
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "create defaults control: the walk flags unset defaults, and skips tests, whole writes and other files' types" {
    const src =
        \\const Other = @import("other.zig").Other;
        \\pub const Thing = struct {
        \\    a: u32,
        \\    b: ?*u8 = null,
        \\    c: u8 = 7,
        \\};
        \\fn bad(gpa: Alloc) !*Thing {
        \\    const t = try gpa.create(Thing);
        \\    t.a = 1;
        \\    t.c = 7;
        \\    return t;
        \\}
        \\fn good(gpa: Alloc, self: *Self) !void {
        \\    self.thing = try gpa.create(Thing);
        \\    self.thing.* = .{ .a = 1 };
        \\    const t = try gpa.create(Thing);
        \\    t.* = self.thing.*;
        \\    _ = try gpa.create(Other);
        \\}
        \\fn zeroed(gpa: Alloc) !*Thing {
        \\    const z = try gpa.create(Thing);
        \\    @memset(std.mem.asBytes(z), 0);
        \\    z.a = 1;
        \\    return z;
        \\}
        \\fn undef(gpa: Alloc) !*Thing {
        \\    const u = try gpa.create(Thing);
        \\    u.* = undefined;
        \\    u.a = 1;
        \\    u.b = null;
        \\    return u;
        \\}
        \\fn handed(gpa: Alloc) !*Thing {
        \\    return try gpa.create(Thing);
        \\}
        \\fn nested(gpa: Alloc, ok: bool) !*Thing {
        \\    var n: *Thing = undefined;
        \\    if (ok) {
        \\        n = try gpa.create(Thing);
        \\    }
        \\    n.a = 1;
        \\    n.b = null;
        \\    n.c = 7;
        \\    return n;
        \\}
        \\fn chained(gpa: Alloc, box: *Box) !void {
        \\    const m = try gpa.create(Thing);
        \\    box.m.* = .{ .a = 1 };
        \\    const m2 = try gpa.create(Thing);
        \\    m2.a = 1;
        \\}
        \\test "a test's create is not served" {
        \\    const t = try gpa.create(Thing);
        \\    t.a = 1;
        \\}
    ;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var found: std.ArrayList(Found) = .empty;
    try std.testing.expectEqual(@as(usize, 9), try walkFile(arena.allocator(), "inline", src, Stub{}, &found));
    const want = [_]struct { line: usize, missing: []const []const u8 }{
        .{ .line = 8, .missing = &.{"b"} }, // c set by hand, b not
        .{ .line = 21, .missing = &.{"c"} }, // zeroing applies b's null, not c's 7
        .{ .line = 27, .missing = &.{"c"} }, // `= undefined` is no whole write
        .{ .line = 34, .missing = &.{ "b", "c" } }, // handed on as create left it
        .{ .line = 49, .missing = &.{ "b", "c" } }, // a second create still reports its own unset fields
    };
    try std.testing.expectEqual(want.len, found.items.len);
    for (want, found.items) |w, f| {
        try std.testing.expectEqual(w.line, f.line);
        try std.testing.expectEqual(w.missing.len, f.missing.items.len);
        for (w.missing, f.missing.items) |x, y| try std.testing.expectEqualStrings(x, y);
    }
}

test "create defaults control: the walk reads a struct imported by name, directly or through its module" {
    const src =
        \\const std = @import("std");
        \\const Far = @import("far.zig").Far;
        \\const mod = @import("mod.zig");
        \\const Near = mod.Near;
        \\const Gone = @import("gone.zig").Gone;
        \\fn imported(gpa: Alloc) !void {
        \\    const f = try gpa.create(Far);
        \\    f.x = 1;
        \\    const n = try gpa.create(Near);
        \\    n.* = .{};
        \\    _ = try gpa.create(Gone);
        \\}
    ;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var found: std.ArrayList(Found) = .empty;
    try std.testing.expectEqual(@as(usize, 2), try walkFile(arena.allocator(), "inline", src, Stub{}, &found));
    try std.testing.expectEqual(@as(usize, 1), found.items.len);
    try std.testing.expectEqual(@as(usize, 7), found.items[0].line);
    try std.testing.expectEqualStrings("rows", found.items[0].missing.items[0]);
}
