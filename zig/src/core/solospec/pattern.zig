//! Clean-room bounded regular expression validator and matcher for PEFT target_modules strings.
const std = @import("std");

const max_depth: usize = 8;
const max_steps: usize = 8192;

pub const Error = error{UnsupportedTargetPattern};

/// Validate a PEFT target_modules regex before matching; rejects unsupported constructs explicitly.
pub fn validate(pat: []const u8) Error!void {
    if (pat.len == 0) return error.UnsupportedTargetPattern;
    var i: usize = 0;
    try validateBranch(pat, &i, 0, false);
    if (i != pat.len) return error.UnsupportedTargetPattern;
}

/// Match a validated PEFT string against the complete module path, including continuation backtracking.
pub fn match(pat: []const u8, text: []const u8) Error!bool {
    try validate(pat);
    var steps: usize = 0;
    return matchExpr(pat, 0, pat.len, text, 0, null, &steps);
}

fn validateBranch(pat: []const u8, i: *usize, depth: usize, in_group: bool) Error!void {
    if (depth > max_depth) return error.UnsupportedTargetPattern;
    var had_atom = false;
    while (i.* < pat.len) {
        const c = pat[i.*];
        if (c == ')') {
            if (!in_group) return error.UnsupportedTargetPattern;
            return;
        }
        if (c == '|') {
            i.* += 1;
            had_atom = false;
            continue;
        }
        if (c == '*' or c == '+' or c == '?') {
            if (!had_atom) return error.UnsupportedTargetPattern;
            i.* += 1;
            if (i.* < pat.len and (pat[i.*] == '*' or pat[i.*] == '+' or pat[i.*] == '?')) {
                return error.UnsupportedTargetPattern;
            }
            had_atom = false;
            continue;
        }
        if (c == '{' or c == '}') return error.UnsupportedTargetPattern;
        if (c == '^' or c == '$') {
            i.* += 1;
            had_atom = false;
            continue;
        }
        if (c == '(') {
            i.* += 1;
            if (i.* < pat.len and pat[i.*] == '?') return error.UnsupportedTargetPattern;
            try validateBranch(pat, i, depth + 1, true);
            if (i.* >= pat.len or pat[i.*] != ')') return error.UnsupportedTargetPattern;
            i.* += 1;
            had_atom = true;
            continue;
        }
        if (c == '[') {
            try skipClass(pat, i);
            had_atom = true;
            continue;
        }
        if (c == '\\') {
            i.* += 1;
            if (i.* >= pat.len) return error.UnsupportedTargetPattern;
            if (!isSupportedEscape(pat[i.*])) return error.UnsupportedTargetPattern;
            i.* += 1;
            had_atom = true;
            continue;
        }
        i.* += 1;
        had_atom = true;
    }
    if (in_group) return error.UnsupportedTargetPattern;
}

fn isSupportedEscape(c: u8) bool {
    return switch (c) {
        '.', '_', '-', '\\', 'd', 'w', 's', '^', '$', '(', ')', '[', ']', '*', '+', '?', '|' => true,
        else => false,
    };
}

fn skipClass(pat: []const u8, i: *usize) Error!void {
    i.* += 1;
    if (i.* < pat.len and pat[i.*] == '^') i.* += 1;
    if (i.* >= pat.len or pat[i.*] == ']') return error.UnsupportedTargetPattern;
    while (i.* < pat.len and pat[i.*] != ']') {
        if (pat[i.*] == '\\') {
            i.* += 1;
            if (i.* >= pat.len or !isSupportedEscape(pat[i.*])) return error.UnsupportedTargetPattern;
        }
        i.* += 1;
    }
    if (i.* >= pat.len or pat[i.*] != ']') return error.UnsupportedTargetPattern;
    i.* += 1;
}

fn findGroupEnd(pat: []const u8, open: usize, limit: usize) usize {
    var depth: usize = 0;
    var i = open;
    while (i < limit) : (i += 1) {
        if (pat[i] == '\\') {
            i += 1;
            continue;
        }
        if (pat[i] == '[') {
            i += 1;
            if (i < limit and pat[i] == '^') i += 1;
            while (i < limit and pat[i] != ']') : (i += 1) {
                if (pat[i] == '\\') i += 1;
            }
            continue;
        }
        if (pat[i] == '(') depth += 1 else if (pat[i] == ')') {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return limit;
}

fn matchExpr(pat: []const u8, start: usize, end: usize, text: []const u8, pos: usize, cont: ?*const Continuation, steps: *usize) Error!bool {
    var alt_start = start;
    var paren: usize = 0;
    var i = start;
    while (i <= end) : (i += 1) {
        const at_split = i == end or (paren == 0 and pat[i] == '|');
        if (at_split) {
            if (try matchSeq(pat, alt_start, i, text, pos, cont, steps)) return true;
            alt_start = i + 1;
            continue;
        }
        if (pat[i] == '\\') {
            i += 1;
            continue;
        }
        if (pat[i] == '[') {
            i += 1;
            if (i < end and pat[i] == '^') i += 1;
            while (i < end and pat[i] != ']') : (i += 1) {
                if (pat[i] == '\\') i += 1;
            }
            continue;
        }
        if (pat[i] == '(') paren += 1 else if (pat[i] == ')') paren -= 1;
    }
    return false;
}

const AtomSpan = struct { start: usize, end: usize, next: usize, quant: u8 };

fn nextAtom(pat: []const u8, idx: usize, end: usize) AtomSpan {
    var atom_end = idx + 1;
    if (pat[idx] == '\\') {
        atom_end = idx + 2;
    } else if (pat[idx] == '[') {
        var j = idx + 1;
        if (j < end and pat[j] == '^') j += 1;
        while (j < end and pat[j] != ']') : (j += 1) {
            if (pat[j] == '\\') j += 1;
        }
        atom_end = j + 1;
    } else if (pat[idx] == '(') {
        atom_end = findGroupEnd(pat, idx, end) + 1;
    }
    var quant: u8 = 0;
    var next = atom_end;
    if (atom_end < end and (pat[atom_end] == '*' or pat[atom_end] == '+' or pat[atom_end] == '?')) {
        quant = pat[atom_end];
        next = atom_end + 1;
    }
    return .{ .start = idx, .end = atom_end, .next = next, .quant = quant };
}

const Continuation = union(enum) {
    sequence: struct { idx: usize, end: usize, next: ?*const Continuation },
    repeat: struct { atom: AtomSpan, end: usize, previous: usize, next: ?*const Continuation },
};

fn resumeMatch(pat: []const u8, text: []const u8, pos: usize, cont: ?*const Continuation, steps: *usize) Error!bool {
    const c = cont orelse return pos == text.len;
    return switch (c.*) {
        .sequence => |seq| matchSeq(pat, seq.idx, seq.end, text, pos, seq.next, steps),
        .repeat => |rep| if (pos == rep.previous)
            matchSeq(pat, rep.atom.next, rep.end, text, pos, rep.next, steps)
        else
            matchRepeat(pat, rep.atom, rep.end, text, pos, rep.next, steps),
    };
}

fn matchRepeat(pat: []const u8, atom: AtomSpan, end: usize, text: []const u8, pos: usize, cont: ?*const Continuation, steps: *usize) Error!bool {
    const again: Continuation = .{ .repeat = .{ .atom = atom, .end = end, .previous = pos, .next = cont } };
    if (try matchAtomOnce(pat, atom.start, atom.end, text, pos, &again, steps)) return true;
    return matchSeq(pat, atom.next, end, text, pos, cont, steps);
}

fn matchSeq(pat: []const u8, idx: usize, end: usize, text: []const u8, pos: usize, cont: ?*const Continuation, steps: *usize) Error!bool {
    steps.* += 1;
    if (steps.* > max_steps) return error.UnsupportedTargetPattern;
    if (idx == end) return resumeMatch(pat, text, pos, cont, steps);
    if (pat[idx] == '^') {
        if (pos != 0) return false;
        return matchSeq(pat, idx + 1, end, text, pos, cont, steps);
    }
    if (pat[idx] == '$') {
        if (pos != text.len) return false;
        return matchSeq(pat, idx + 1, end, text, pos, cont, steps);
    }
    const atom = nextAtom(pat, idx, end);
    if (atom.quant == '*') return matchRepeat(pat, atom, end, text, pos, cont, steps);
    const rest: Continuation = .{ .sequence = .{ .idx = atom.next, .end = end, .next = cont } };
    if (atom.quant == '+') {
        const again: Continuation = .{ .repeat = .{ .atom = atom, .end = end, .previous = pos, .next = cont } };
        return matchAtomOnce(pat, atom.start, atom.end, text, pos, &again, steps);
    }
    if (try matchAtomOnce(pat, atom.start, atom.end, text, pos, &rest, steps)) return true;
    return atom.quant == '?' and try matchSeq(pat, atom.next, end, text, pos, cont, steps);
}

fn matchAtomOnce(pat: []const u8, start: usize, end: usize, text: []const u8, pos: usize, cont: ?*const Continuation, steps: *usize) Error!bool {
    if (pat[start] == '(') return matchExpr(pat, start + 1, end - 1, text, pos, cont, steps);
    if (pos >= text.len) return false;
    const ch = text[pos];
    const ok = if (pat[start] == '.')
        ch != '\n'
    else if (pat[start] == '\\')
        matchEscape(pat[start + 1], ch)
    else if (pat[start] == '[')
        matchClass(pat[start + 1 .. end - 1], ch)
    else
        ch == pat[start];
    return ok and try resumeMatch(pat, text, pos + 1, cont, steps);
}

fn matchEscape(code: u8, ch: u8) bool {
    return switch (code) {
        'd' => ch >= '0' and ch <= '9',
        'w' => (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9') or ch == '_',
        's' => ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n',
        else => ch == code,
    };
}

fn matchClass(body: []const u8, ch: u8) bool {
    var i: usize = 0;
    var negate = false;
    if (i < body.len and body[i] == '^') {
        negate = true;
        i += 1;
    }
    var hit = false;
    while (i < body.len) {
        if (body[i] == '\\' and i + 1 < body.len) {
            if (matchEscape(body[i + 1], ch)) hit = true;
            i += 2;
            continue;
        }
        const lo = body[i];
        if (i + 2 < body.len and body[i + 1] == '-' and body[i + 2] != '\\') {
            const hi = body[i + 2];
            if (lo <= ch and ch <= hi) hit = true;
            i += 3;
            continue;
        }
        if (ch == lo) hit = true;
        i += 1;
    }
    return if (negate) !hit else hit;
}
