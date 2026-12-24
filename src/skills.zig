//! Small deterministic skills that make gx_ai feel smarter without a bigger
//! model: remembering the user's name and evaluating simple arithmetic.

const std = @import("std");

pub const max_name_len = 32;

fn isNameChar(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c == ' ' or c == '-' or c == '\'';
}

/// Extract a name from statements like "my name is Sadik", "I'm Sadik",
/// "call me Sadik". Returns a slice of `text`, or null when there is none.
pub fn extractName(text: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, text, " \t\r\n.!?");
    const markers = [_][]const u8{
        "my name is ",
        "my name's ",
        "you can call me ",
        "call me ",
        "i'm ",
        "i am ",
        "im ",
    };
    for (markers) |marker| {
        if (trimmed.len <= marker.len) continue;
        if (!std.ascii.eqlIgnoreCase(trimmed[0..marker.len], marker)) continue;
        var name = std.mem.trim(u8, trimmed[marker.len..], " \t\r\n.!?");
        // "I'm Sadik" as a statement should only match a short bare name.
        if (std.ascii.eqlIgnoreCase(marker, "i am ") or std.ascii.eqlIgnoreCase(marker, "i'm ") or std.ascii.eqlIgnoreCase(marker, "im ")) {
            if (name.len == 0 or name.len > max_name_len) continue;
        }
        if (name.len == 0 or name.len > max_name_len) return null;
        for (name) |c| {
            if (!isNameChar(c)) return null;
        }
        name = normalizeName(name) orelse return null;
        if (name.len == 0) return null;
        return name;
    }
    return null;
}

/// Normalize a name for storage: single spaces, trimmed.
fn normalizeName(name: []const u8) ?[]const u8 {
    var start: usize = 0;
    var end: usize = name.len;
    while (start < end and name[start] == ' ') start += 1;
    while (end > start and name[end - 1] == ' ') end -= 1;
    if (start >= end) return null;
    return name[start..end];
}

/// True when the question asks for the remembered name.
pub fn isNameQuestion(text: []const u8) bool {
    const trimmed = std.mem.trim(u8, text, " \t\r\n.!?");
    const patterns = [_][]const u8{
        "what is my name",
        "what's my name",
        "whats my name",
        "what is my name?",
        "who am i",
        "do you know my name",
        "remember my name",
        "what name",
    };
    for (patterns) |p| {
        if (std.ascii.eqlIgnoreCase(trimmed, p)) return true;
    }
    if (trimmed.len >= 4 and std.ascii.eqlIgnoreCase(trimmed[0..4], "what")) {
        if (indexOfIgnoreCase(trimmed, "my name") != null) return true;
    }
    return false;
}

fn indexOfIgnoreCase(haystack: []const u8, needle: []const u8) ?usize {
    if (needle.len == 0) return 0;
    if (haystack.len < needle.len) return null;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return i;
    }
    return null;
}

/// Evaluate a simple arithmetic expression found in the text.
/// Supports numbers, + - * / ^ and parentheses. Returns e.g. "84"
/// (a slice of the arena) or null when the text has no valid math.
pub fn arithmetic(allocator: std.mem.Allocator, text: []const u8) !?[]const u8 {
    const expr = findExpression(text) orelse return null;
    var parser = Parser{ .s = expr };
    const value = parser.parseExpr() catch return null;
    parser.skipSpaces();
    if (parser.i != parser.s.len) return null;
    if (!std.math.isFinite(value)) return null;
    const formatted = try formatNumber(allocator, value);
    return formatted;
}

/// Full answer text for an arithmetic question, e.g. "12 * 7 = 84".
pub fn arithmeticAnswer(allocator: std.mem.Allocator, text: []const u8) !?[]const u8 {
    const expr = findExpression(text) orelse return null;
    var parser = Parser{ .s = expr };
    const value = parser.parseExpr() catch return null;
    parser.skipSpaces();
    if (parser.i != parser.s.len) return null;
    if (!std.math.isFinite(value)) return null;
    const result = try formatNumber(allocator, value);
    defer allocator.free(result);
    return try std.fmt.allocPrint(allocator, "{s} = {s}", .{ std.mem.trim(u8, expr, " "), result });
}

/// Find the longest arithmetic-looking substring (digits/operators/spaces)
/// that contains at least one digit and one operator.
fn findExpression(text: []const u8) ?[]const u8 {
    var best: ?[]const u8 = null;
    var i: usize = 0;
    while (i < text.len) {
        if (!isExprChar(text[i])) {
            i += 1;
            continue;
        }
        var j = i;
        while (j < text.len and isExprChar(text[j])) j += 1;
        const span = text[i..j];
        if (isValidExpression(span)) {
            if (best == null or span.len > best.?.len) best = span;
        }
        i = j;
    }
    return best;
}

fn isExprChar(c: u8) bool {
    return std.ascii.isDigit(c) or c == '.' or c == '+' or c == '-' or c == '*' or c == '/' or c == '^' or c == '(' or c == ')' or c == ' ';
}

fn isValidExpression(span: []const u8) bool {
    var has_digit = false;
    var has_op = false;
    for (span) |c| {
        if (std.ascii.isDigit(c)) has_digit = true;
        if (c == '+' or c == '-' or c == '*' or c == '/' or c == '^') has_op = true;
    }
    return has_digit and has_op;
}

const ParseError = error{ UnexpectedEnd, UnclosedParen, ExpectedNumber, InvalidNumber, DivisionByZero };

const Parser = struct {
    s: []const u8,
    i: usize = 0,

    fn skipSpaces(self: *Parser) void {
        while (self.i < self.s.len and self.s[self.i] == ' ') self.i += 1;
    }

    fn parseExpr(self: *Parser) ParseError!f64 {
        var value = try self.parseTerm();
        while (true) {
            self.skipSpaces();
            if (self.i >= self.s.len) break;
            const c = self.s[self.i];
            if (c != '+' and c != '-') break;
            self.i += 1;
            const rhs = try self.parseTerm();
            if (c == '+') value += rhs else value -= rhs;
        }
        return value;
    }

    fn parseTerm(self: *Parser) ParseError!f64 {
        var value = try self.parsePower();
        while (true) {
            self.skipSpaces();
            if (self.i >= self.s.len) break;
            const c = self.s[self.i];
            if (c != '*' and c != '/') break;
            self.i += 1;
            const rhs = try self.parsePower();
            if (c == '*') {
                value *= rhs;
            } else {
                if (rhs == 0) return error.DivisionByZero;
                value /= rhs;
            }
        }
        return value;
    }

    fn parsePower(self: *Parser) ParseError!f64 {
        const base = try self.parseUnary();
        self.skipSpaces();
        if (self.i < self.s.len and self.s[self.i] == '^') {
            self.i += 1;
            const exp = try self.parsePower();
            return std.math.pow(f64, base, exp);
        }
        return base;
    }

    fn parseUnary(self: *Parser) ParseError!f64 {
        self.skipSpaces();
        if (self.i >= self.s.len) return error.UnexpectedEnd;
        if (self.s[self.i] == '-') {
            self.i += 1;
            return -(try self.parseUnary());
        }
        if (self.s[self.i] == '+') {
            self.i += 1;
            return try self.parseUnary();
        }
        return try self.parsePrimary();
    }

    fn parsePrimary(self: *Parser) ParseError!f64 {
        self.skipSpaces();
        if (self.i >= self.s.len) return error.UnexpectedEnd;
        if (self.s[self.i] == '(') {
            self.i += 1;
            const value = try self.parseExpr();
            self.skipSpaces();
            if (self.i >= self.s.len or self.s[self.i] != ')') return error.UnclosedParen;
            self.i += 1;
            return value;
        }
        const start = self.i;
        var saw_dot = false;
        while (self.i < self.s.len) {
            const c = self.s[self.i];
            if (std.ascii.isDigit(c)) {
                self.i += 1;
            } else if (c == '.' and !saw_dot) {
                saw_dot = true;
                self.i += 1;
            } else break;
        }
        if (self.i == start) return error.ExpectedNumber;
        return std.fmt.parseFloat(f64, self.s[start..self.i]) catch return error.InvalidNumber;
    }
};

fn formatNumber(allocator: std.mem.Allocator, value: f64) ![]const u8 {
    const rounded = @round(value * 1_000_000.0) / 1_000_000.0;
    if (rounded == @round(rounded) and @abs(rounded) < 1e15) {
        const n: i64 = @intFromFloat(rounded);
        return try std.fmt.allocPrint(allocator, "{d}", .{n});
    }
    return try std.fmt.allocPrint(allocator, "{d}", .{rounded});
}

test "extractName finds names in common statements" {
    try std.testing.expectEqualStrings("Sadik", extractName("my name is Sadik").?);
    try std.testing.expectEqualStrings("Sadik", extractName("My name is Sadik.").?);
    try std.testing.expectEqualStrings("Sadik", extractName("I'm Sadik").?);
    try std.testing.expectEqualStrings("Sadik Ahsan", extractName("call me Sadik Ahsan").?);
    try std.testing.expect(extractName("hello there") == null);
}

test "isNameQuestion detects name questions" {
    try std.testing.expect(isNameQuestion("What is my name?"));
    try std.testing.expect(isNameQuestion("who am i"));
    try std.testing.expect(!isNameQuestion("what is gravity"));
}

test "arithmetic solves simple expressions" {
    const alloc = std.testing.allocator;
    {
        const a = (try arithmeticAnswer(alloc, "what is 12 * 7")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("12 * 7 = 84", a);
    }
    {
        const a = (try arithmeticAnswer(alloc, "(2 + 3) * 4")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("(2 + 3) * 4 = 20", a);
    }
    {
        const a = (try arithmeticAnswer(alloc, "10 / 4")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("10 / 4 = 2.5", a);
    }
    {
        try std.testing.expect((try arithmeticAnswer(alloc, "hello world")) == null);
    }
    {
        try std.testing.expect((try arithmeticAnswer(alloc, "what is gravity")) == null);
    }
}
