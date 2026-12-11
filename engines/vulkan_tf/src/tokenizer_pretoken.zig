//! Operations moved from tokenizer.zig; bodies are unchanged.
const std = @import("std");

pub fn isAsciiLetter(c: u8) bool {
    return (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z');
}

pub fn isLetterByte(c: u8) bool {
    return isAsciiLetter(c) or c >= 0x80;
}

pub fn isDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

pub fn isWs(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == 0x0B or c == 0x0C;
}

pub fn isNewline(c: u8) bool {
    return c == '\r' or c == '\n';
}

// Pre-tokenizer splitter supporting Qwen (max_digit_run=1) and Llama 3 (max_digit_run=3)
pub fn nextPreToken(s: []const u8, start: usize, max_digit_run: u8) usize {
    const rem = s[start..];
    if (rem.len == 0) return start;

    // English contractions
    if (rem[0] == '\'' and rem.len >= 2) {
        const c1 = std.ascii.toLower(rem[1]);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return start + 2;
        if (rem.len >= 3) {
            const c2 = std.ascii.toLower(rem[2]);
            if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) return start + 3;
        }
    }

    // Word tokens with optional single non-newline non-digit prefix
    if (isLetterByte(rem[0])) {
        var i: usize = 1;
        while (i < rem.len and isLetterByte(rem[i])) : (i += 1) {}
        return start + i;
    }
    if (!isNewline(rem[0]) and !isDigit(rem[0]) and rem.len >= 2 and isLetterByte(rem[1])) {
        var i: usize = 2;
        while (i < rem.len and isLetterByte(rem[i])) : (i += 1) {}
        return start + i;
    }

    // Digit run
    if (isDigit(rem[0])) {
        var i: usize = 1;
        while (i < rem.len and i < max_digit_run and isDigit(rem[i])) : (i += 1) {}
        return start + i;
    }

    // Punctuation run with optional leading space and trailing newlines
    if ((!isWs(rem[0]) and !isLetterByte(rem[0]) and !isDigit(rem[0])) or
        (rem[0] == ' ' and rem.len >= 2 and !isWs(rem[1]) and !isLetterByte(rem[1]) and !isDigit(rem[1])))
    {
        var i: usize = if (rem[0] == ' ') 2 else 1;
        while (i < rem.len and !isWs(rem[i]) and !isLetterByte(rem[i]) and !isDigit(rem[i])) : (i += 1) {}
        while (i < rem.len and isNewline(rem[i])) : (i += 1) {}
        return start + i;
    }

    // Whitespace runs keeping final space before next non-whitespace token
    var ws_end: usize = 0;
    var last_nl: usize = 0;
    while (ws_end < rem.len and isWs(rem[ws_end])) : (ws_end += 1) {
        if (isNewline(rem[ws_end])) last_nl = ws_end + 1;
    }
    if (last_nl > 0) return start + last_nl;
    if (ws_end > 1 and ws_end < rem.len) return start + ws_end - 1;
    return start + @max(ws_end, 1);
}
