//! Small deterministic skills that make gx_ai feel smarter without a bigger
//! model: remembering the user's name and evaluating simple arithmetic.

const std = @import("std");

pub const max_name_len = 32;

fn isNameChar(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c == ' ' or c == '-' or c == '\'';
}

fn isNameBoundary(c: u8) bool {
    return c == '.' or c == ',' or c == '!' or c == '?' or c == '\n' or c == '\r' or c == ';' or c == ':';
}

fn looksLikeNameFollower(word: []const u8) bool {
    const followers = [_][]const u8{
        "and", "what", "tell", "who", "please", "can", "could", "do", "remember", "say",
        "so", "now", "ok", "okay", "hey", "hi", "hello",
    };
    for (followers) |f| {
        if (std.ascii.eqlIgnoreCase(word, f)) return true;
    }
    return false;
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
        var rest = std.mem.trimStart(u8, trimmed[marker.len..], " \t");
        if (rest.len == 0) continue;

        // Take only the name portion: stop at punctuation or when a following word
        // clearly starts a new clause ("and", "what", "tell", ...).
        var end: usize = 0;
        var words: usize = 0;
        var i: usize = 0;
        while (i < rest.len) : (i += 1) {
            const c = rest[i];
            if (isNameBoundary(c)) break;
            if (c == ' ' or c == '\t') {
                // Peek next word.
                var j = i;
                while (j < rest.len and (rest[j] == ' ' or rest[j] == '\t')) j += 1;
                var k = j;
                while (k < rest.len and std.ascii.isAlphabetic(rest[k])) k += 1;
                const next = rest[j..k];
                if (next.len > 0 and looksLikeNameFollower(next)) break;
                // Allow up to 3 words in a name.
                if (words >= 2) break;
                continue;
            }
            if (!isNameChar(c)) break;
            end = i + 1;
            // Count words roughly.
            if (i == 0 or rest[i - 1] == ' ' or rest[i - 1] == '\t') words += 1;
            if (end > max_name_len) break;
        }
        if (end == 0) continue;
        var name = std.mem.trim(u8, rest[0..end], " \t\r\n.!?");
        if (name.len == 0 or name.len > max_name_len) continue;
        for (name) |c| {
            if (!isNameChar(c)) return null;
        }
        name = normalizeName(name) orelse continue;
        if (name.len == 0) continue;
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
        "what was my name",
        "who am i",
        "do you know my name",
        "remember my name",
        "what name",
        "tell me my name",
        "say my name",
    };
    for (patterns) |p| {
        if (std.ascii.eqlIgnoreCase(trimmed, p)) return true;
    }
    if (trimmed.len >= 4 and std.ascii.eqlIgnoreCase(trimmed[0..4], "what")) {
        if (indexOfIgnoreCase(trimmed, "my name") != null) return true;
    }
    if (indexOfIgnoreCase(trimmed, "what is my name") != null) return true;
    if (indexOfIgnoreCase(trimmed, "what was my name") != null) return true;
    if (indexOfIgnoreCase(trimmed, "tell me my name") != null) return true;
    if (indexOfIgnoreCase(trimmed, "what's my name") != null or indexOfIgnoreCase(trimmed, "whats my name") != null) return true;
    if (indexOfIgnoreCase(trimmed, "who am i") != null) return true;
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

const max_parse_depth = 128;

const Parser = struct {
    s: []const u8,
    i: usize = 0,
    depth: usize = 0,

    fn enterDepth(self: *Parser) ParseError!void {
        if (self.depth >= max_parse_depth) return error.InvalidNumber;
        self.depth += 1;
    }

    fn skipSpaces(self: *Parser) void {
        while (self.i < self.s.len and self.s[self.i] == ' ') self.i += 1;
    }

    fn parseExpr(self: *Parser) ParseError!f64 {
        try self.enterDepth();
        defer self.depth -= 1;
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
        try self.enterDepth();
        defer self.depth -= 1;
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
        try self.enterDepth();
        defer self.depth -= 1;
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

// ---------------------------------------------------------------------------
// Unit conversions, percentages, number bases, primes, square roots, and time.
// ---------------------------------------------------------------------------

fn lowerAlloc(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    const out = try allocator.alloc(u8, text.len);
    for (text, 0..) |c, i| out[i] = std.ascii.toLower(c);
    return out;
}

const NumberSpan = struct { value: f64, start: usize, end: usize };

/// Parse a number (optional sign, digits, optional decimal part) at `start`.
fn parseNumberAt(text: []const u8, start: usize) ?NumberSpan {
    var i = start;
    if (i < text.len and (text[i] == '-' or text[i] == '+')) i += 1;
    var saw_digit = false;
    var saw_dot = false;
    while (i < text.len) {
        const c = text[i];
        if (std.ascii.isDigit(c)) {
            saw_digit = true;
            i += 1;
        } else if (c == '.' and !saw_dot) {
            saw_dot = true;
            i += 1;
        } else break;
    }
    if (!saw_digit) return null;
    const value = std.fmt.parseFloat(f64, text[start..i]) catch return null;
    return .{ .value = value, .start = start, .end = i };
}

fn indexOfFrom(haystack: []const u8, start: usize, needle: []const u8) ?usize {
    if (start > haystack.len) return null;
    const rel = std.mem.indexOf(u8, haystack[start..], needle) orelse return null;
    return start + rel;
}

const UnitInfo = struct { kind: u8, factor: f64, offset: f64, display: []const u8 };

fn unitIs(unit: []const u8, names: []const []const u8) bool {
    for (names) |name| {
        if (std.mem.eql(u8, unit, name)) return true;
    }
    return false;
}

/// Look up a unit. Each unit converts to a base unit of its kind:
/// Celsius for temperature, meters, kilograms, liters, m/s, seconds, bytes.
fn lookupUnit(raw: []const u8) ?UnitInfo {
    var buf: [24]u8 = undefined;
    if (raw.len == 0 or raw.len > buf.len) return null;
    for (raw, 0..) |c, i| buf[i] = std.ascii.toLower(c);
    const unit = buf[0..raw.len];

    // Temperature (base: Celsius)
    if (unitIs(unit, &.{ "c", "celsius", "centigrade" })) return .{ .kind = 't', .factor = 1.0, .offset = 0.0, .display = "°C" };
    if (unitIs(unit, &.{ "f", "fahrenheit" })) return .{ .kind = 't', .factor = 5.0 / 9.0, .offset = -32.0 * 5.0 / 9.0, .display = "°F" };
    if (unitIs(unit, &.{ "k", "kelvin" })) return .{ .kind = 't', .factor = 1.0, .offset = -273.15, .display = "K" };

    // Length (base: meter)
    if (unitIs(unit, &.{ "mm", "millimeter", "millimeters", "millimetre", "millimetres" })) return .{ .kind = 'l', .factor = 0.001, .offset = 0.0, .display = "mm" };
    if (unitIs(unit, &.{ "cm", "centimeter", "centimeters", "centimetre", "centimetres" })) return .{ .kind = 'l', .factor = 0.01, .offset = 0.0, .display = "cm" };
    if (unitIs(unit, &.{ "m", "meter", "meters", "metre", "metres" })) return .{ .kind = 'l', .factor = 1.0, .offset = 0.0, .display = "m" };
    if (unitIs(unit, &.{ "km", "kilometer", "kilometers", "kilometre", "kilometres" })) return .{ .kind = 'l', .factor = 1000.0, .offset = 0.0, .display = "km" };
    if (unitIs(unit, &.{ "in", "inch", "inches" })) return .{ .kind = 'l', .factor = 0.0254, .offset = 0.0, .display = "in" };
    if (unitIs(unit, &.{ "ft", "foot", "feet" })) return .{ .kind = 'l', .factor = 0.3048, .offset = 0.0, .display = "ft" };
    if (unitIs(unit, &.{ "yd", "yard", "yards" })) return .{ .kind = 'l', .factor = 0.9144, .offset = 0.0, .display = "yd" };
    if (unitIs(unit, &.{ "mi", "mile", "miles" })) return .{ .kind = 'l', .factor = 1609.344, .offset = 0.0, .display = "mi" };

    // Mass (base: kilogram)
    if (unitIs(unit, &.{ "mg", "milligram", "milligrams" })) return .{ .kind = 'g', .factor = 0.000001, .offset = 0.0, .display = "mg" };
    if (unitIs(unit, &.{ "g", "gram", "grams" })) return .{ .kind = 'g', .factor = 0.001, .offset = 0.0, .display = "g" };
    if (unitIs(unit, &.{ "kg", "kilogram", "kilograms" })) return .{ .kind = 'g', .factor = 1.0, .offset = 0.0, .display = "kg" };
    if (unitIs(unit, &.{ "oz", "ounce", "ounces" })) return .{ .kind = 'g', .factor = 0.028349523125, .offset = 0.0, .display = "oz" };
    if (unitIs(unit, &.{ "lb", "lbs", "pound", "pounds" })) return .{ .kind = 'g', .factor = 0.45359237, .offset = 0.0, .display = "lb" };

    // Volume (base: liter)
    if (unitIs(unit, &.{ "ml", "milliliter", "milliliters", "millilitre", "millilitres" })) return .{ .kind = 'v', .factor = 0.001, .offset = 0.0, .display = "ml" };
    if (unitIs(unit, &.{ "l", "liter", "liters", "litre", "litres" })) return .{ .kind = 'v', .factor = 1.0, .offset = 0.0, .display = "L" };
    if (unitIs(unit, &.{ "cup", "cups" })) return .{ .kind = 'v', .factor = 0.2365882365, .offset = 0.0, .display = "cups" };
    if (unitIs(unit, &.{ "pt", "pint", "pints" })) return .{ .kind = 'v', .factor = 0.473176473, .offset = 0.0, .display = "pt" };
    if (unitIs(unit, &.{ "qt", "quart", "quarts" })) return .{ .kind = 'v', .factor = 0.946352946, .offset = 0.0, .display = "qt" };
    if (unitIs(unit, &.{ "gal", "gallon", "gallons" })) return .{ .kind = 'v', .factor = 3.785411784, .offset = 0.0, .display = "gal" };

    // Speed (base: m/s)
    if (unitIs(unit, &.{ "km/h", "kmh", "kph", "km/hr", "km/hour" })) return .{ .kind = 's', .factor = 1.0 / 3.6, .offset = 0.0, .display = "km/h" };
    if (unitIs(unit, &.{ "mph", "mi/h" })) return .{ .kind = 's', .factor = 0.44704, .offset = 0.0, .display = "mph" };
    if (unitIs(unit, &.{ "m/s", "mps", "m/sec" })) return .{ .kind = 's', .factor = 1.0, .offset = 0.0, .display = "m/s" };

    // Time (base: second)
    if (unitIs(unit, &.{ "s", "sec", "secs", "second", "seconds" })) return .{ .kind = 'd', .factor = 1.0, .offset = 0.0, .display = "s" };
    if (unitIs(unit, &.{ "min", "mins", "minute", "minutes" })) return .{ .kind = 'd', .factor = 60.0, .offset = 0.0, .display = "min" };
    if (unitIs(unit, &.{ "h", "hr", "hrs", "hour", "hours" })) return .{ .kind = 'd', .factor = 3600.0, .offset = 0.0, .display = "h" };
    if (unitIs(unit, &.{ "day", "days" })) return .{ .kind = 'd', .factor = 86400.0, .offset = 0.0, .display = "day" };
    if (unitIs(unit, &.{ "week", "weeks" })) return .{ .kind = 'd', .factor = 604800.0, .offset = 0.0, .display = "week" };

    // Data (base: byte, using 1024)
    if (unitIs(unit, &.{ "b", "byte", "bytes" })) return .{ .kind = 'b', .factor = 1.0, .offset = 0.0, .display = "B" };
    if (unitIs(unit, &.{ "kb", "kilobyte", "kilobytes" })) return .{ .kind = 'b', .factor = 1024.0, .offset = 0.0, .display = "KB" };
    if (unitIs(unit, &.{ "mb", "megabyte", "megabytes" })) return .{ .kind = 'b', .factor = 1024.0 * 1024.0, .offset = 0.0, .display = "MB" };
    if (unitIs(unit, &.{ "gb", "gigabyte", "gigabytes" })) return .{ .kind = 'b', .factor = 1024.0 * 1024.0 * 1024.0, .offset = 0.0, .display = "GB" };
    if (unitIs(unit, &.{ "tb", "terabyte", "terabytes" })) return .{ .kind = 'b', .factor = 1024.0 * 1024.0 * 1024.0 * 1024.0, .offset = 0.0, .display = "TB" };

    return null;
}

const UnitSpan = struct { info: UnitInfo, end: usize };

fn readUnitToken(text: []const u8, start: usize) ?UnitSpan {
    var i = start;
    // U+00B0 DEGREE SIGN is two bytes in UTF-8. U+2103 DEGREE CELSIUS is
    // a single symbol for degrees Celsius.
    if (i + 2 <= text.len and text[i] == 0xC2 and text[i + 1] == 0xB0) {
        i += 2;
        while (i < text.len and text[i] == ' ') i += 1;
    } else if (i + 3 <= text.len and text[i] == 0xE2 and text[i + 1] == 0x84 and text[i + 2] == 0x83) {
        const info = lookupUnit("c") orelse return null;
        return .{ .info = info, .end = i + 3 };
    }
    const unit_start = i;
    while (i < text.len) {
        const c = text[i];
        if (std.ascii.isAlphabetic(c) or c == '/') i += 1 else break;
    }
    if (i == unit_start) return null;
    const info = lookupUnit(text[unit_start..i]) orelse return null;
    return .{ .info = info, .end = i };
}

fn canStartNumber(text: []const u8, i: usize) bool {
    if (i >= text.len) return false;
    if (i > 0) {
        const prev = text[i - 1];
        if (std.ascii.isAlphanumeric(prev) or prev == '.' or prev == '-' or prev == '+') return false;
    }
    const c = text[i];
    if (std.ascii.isDigit(c)) return true;
    if ((c == '-' or c == '+') and i + 1 < text.len) {
        const next = text[i + 1];
        return std.ascii.isDigit(next) or next == '.';
    }
    return false;
}

/// Convert "<number> <unit> to <unit>" phrases, e.g. "100 c to f".
fn conversionAnswer(allocator: std.mem.Allocator, text: []const u8) !?[]const u8 {
    var scan: usize = 0;
    while (scan < text.len) {
        if (!canStartNumber(text, scan)) {
            scan += 1;
            continue;
        }
        const num = parseNumberAt(text, scan) orelse {
            scan += 1;
            continue;
        };
        var pos = num.end;
        while (pos < text.len and text[pos] == ' ') pos += 1;
        const src = readUnitToken(text, pos) orelse {
            scan = num.end;
            continue;
        };
        var p = src.end;
        while (p < text.len and text[p] == ' ') p += 1;
        const sep_start = p;
        while (p < text.len and std.ascii.isAlphabetic(text[p])) p += 1;
        const sep = text[sep_start..p];
        const is_sep = std.mem.eql(u8, sep, "to") or std.mem.eql(u8, sep, "in") or std.mem.eql(u8, sep, "into") or std.mem.eql(u8, sep, "as");
        if (!is_sep) {
            scan = num.end;
            continue;
        }
        while (p < text.len and text[p] == ' ') p += 1;
        const dst = readUnitToken(text, p) orelse {
            scan = num.end;
            continue;
        };
        if (dst.info.kind != src.info.kind) {
            scan = num.end;
            continue;
        }
        const base = num.value * src.info.factor + src.info.offset;
        const result = (base - dst.info.offset) / dst.info.factor;
        if (!std.math.isFinite(result)) {
            scan = num.end;
            continue;
        }
        const res_s = try formatNumber(allocator, result);
        defer allocator.free(res_s);
        return try std.fmt.allocPrint(allocator, "{s} {s} = {s} {s}", .{ text[num.start..num.end], src.info.display, res_s, dst.info.display });
    }
    return null;
}

/// "15% of 200" or "15 percent of 200".
fn percentOfAnswer(allocator: std.mem.Allocator, text: []const u8) !?[]const u8 {
    var scan: usize = 0;
    while (scan < text.len) {
        if (!canStartNumber(text, scan)) {
            scan += 1;
            continue;
        }
        const num = parseNumberAt(text, scan) orelse {
            scan += 1;
            continue;
        };
        var p = num.end;
        while (p < text.len and text[p] == ' ') p += 1;
        var pct_end: usize = 0;
        if (p < text.len and text[p] == '%') {
            pct_end = p + 1;
        } else if (std.mem.startsWith(u8, text[p..], "percent")) {
            pct_end = p + "percent".len;
        } else {
            scan = num.end;
            continue;
        }
        var q = pct_end;
        while (q < text.len and text[q] == ' ') q += 1;
        if (!std.mem.startsWith(u8, text[q..], "of")) {
            scan = num.end;
            continue;
        }
        q += 2;
        if (q < text.len and std.ascii.isAlphabetic(text[q])) {
            scan = num.end;
            continue;
        }
        while (q < text.len and text[q] == ' ') q += 1;
        const base = parseNumberAt(text, q) orelse {
            scan = num.end;
            continue;
        };
        const res_s = try formatNumber(allocator, num.value / 100.0 * base.value);
        defer allocator.free(res_s);
        return try std.fmt.allocPrint(allocator, "{s}% of {s} = {s}", .{ text[num.start..num.end], text[base.start..base.end], res_s });
    }
    return null;
}

/// "what percent of 200 is 50".
fn percentOfWhatAnswer(allocator: std.mem.Allocator, text: []const u8) !?[]const u8 {
    const idx = std.mem.indexOf(u8, text, "what percent") orelse return null;
    const of_pos = indexOfFrom(text, idx + "what percent".len, " of ") orelse return null;
    var q = of_pos + " of ".len;
    const base = parseNumberAt(text, q) orelse return null;
    if (base.value == 0) return null;
    const is_pos = indexOfFrom(text, base.end, " is ") orelse return null;
    q = is_pos + " is ".len;
    const part = parseNumberAt(text, q) orelse return null;
    const res_s = try formatNumber(allocator, part.value / base.value * 100.0);
    defer allocator.free(res_s);
    return try std.fmt.allocPrint(allocator, "{s} is {s}% of {s}", .{ text[part.start..part.end], res_s, text[base.start..base.end] });
}

const BaseTarget = struct { base: u8, pos: usize, name: []const u8 };

fn findTargetBase(text: []const u8) ?BaseTarget {
    const entries = [_]struct { kw: []const u8, base: u8, name: []const u8 }{
        .{ .kw = "hexadecimal", .base = 16, .name = "hexadecimal" },
        .{ .kw = "hex", .base = 16, .name = "hexadecimal" },
        .{ .kw = "binary", .base = 2, .name = "binary" },
        .{ .kw = "octal", .base = 8, .name = "octal" },
        .{ .kw = "decimal", .base = 10, .name = "decimal" },
    };
    for (entries) |e| {
        if (std.mem.indexOf(u8, text, e.kw)) |pos| return .{ .base = e.base, .pos = pos, .name = e.name };
    }
    return null;
}

fn parseIntToken(tok: []const u8) ?i64 {
    if (tok.len == 0) return null;
    var s = tok;
    var negative = false;
    if (s[0] == '-' or s[0] == '+') {
        negative = s[0] == '-';
        s = s[1..];
    }
    if (s.len == 0 or s.len > 18) return null;
    var value: u64 = undefined;
    if (s.len > 2 and s[0] == '0' and s[1] == 'x') {
        value = std.fmt.parseInt(u64, s[2..], 16) catch return null;
    } else if (s.len > 2 and s[0] == '0' and s[1] == 'b') {
        value = std.fmt.parseInt(u64, s[2..], 2) catch return null;
    } else if (s.len > 2 and s[0] == '0' and s[1] == 'o') {
        value = std.fmt.parseInt(u64, s[2..], 8) catch return null;
    } else {
        for (s) |c| {
            if (!std.ascii.isDigit(c)) return null;
        }
        value = std.fmt.parseInt(u64, s, 10) catch return null;
    }
    if (value > std.math.maxInt(i64)) return null;
    const signed: i64 = @intCast(value);
    return if (negative) -signed else signed;
}

/// Convert an integer to another base, e.g. "convert 255 to hex", "0xff to decimal".
fn baseAnswer(allocator: std.mem.Allocator, text: []const u8) !?[]const u8 {
    const target = findTargetBase(text) orelse return null;
    const prefix = text[0..target.pos];
    var it = std.mem.tokenizeAny(u8, prefix, " \t\r\n.,!?;:'\"()[]{}<>|=*/");
    var src_tok: []const u8 = "";
    var value: ?i64 = null;
    while (it.next()) |tok| {
        if (parseIntToken(tok)) |v| {
            src_tok = tok;
            value = v;
            break;
        }
    }
    const v = value orelse return null;
    const negative = v < 0;
    const mag: u64 = @intCast(if (negative) -v else v);
    const sign: []const u8 = if (negative) "-" else "";
    const formatted = switch (target.base) {
        16 => try std.fmt.allocPrint(allocator, "{s}0x{X}", .{ sign, mag }),
        2 => try std.fmt.allocPrint(allocator, "{s}0b{b}", .{ sign, mag }),
        8 => try std.fmt.allocPrint(allocator, "{s}0o{o}", .{ sign, mag }),
        else => try std.fmt.allocPrint(allocator, "{s}{d}", .{ sign, mag }),
    };
    defer allocator.free(formatted);
    return try std.fmt.allocPrint(allocator, "{s} = {s} ({s})", .{ src_tok, formatted, target.name });
}

fn firstIntIn(text: []const u8) ?i64 {
    var i: usize = 0;
    while (i < text.len) {
        if (canStartNumber(text, i)) {
            if (parseNumberAt(text, i)) |num| {
                if (std.mem.indexOfScalar(u8, text[num.start..num.end], '.') != null) {
                    i = num.end;
                    continue;
                }
                if (num.end - num.start > 16) return null;
                return std.fmt.parseInt(i64, text[num.start..num.end], 10) catch null;
            }
        }
        i += 1;
    }
    return null;
}

fn isPrimeNumber(n: i64) bool {
    if (n < 2) return false;
    if (@rem(n, 2) == 0) return n == 2;
    if (@rem(n, 3) == 0) return n == 3;
    var d: i64 = 5;
    while (d * d <= n) : (d += 6) {
        if (@rem(n, d) == 0 or @rem(n, d + 2) == 0) return false;
    }
    return true;
}

/// "is 97 prime" and "prime factors of 60".
fn primeAnswer(allocator: std.mem.Allocator, text: []const u8) !?[]const u8 {
    if (std.mem.startsWith(u8, text, "is ") and std.mem.indexOf(u8, text, "prime") != null) {
        const num = firstIntIn(text[3..]) orelse return null;
        if (num > 1_000_000_000_000) return null;
        return try std.fmt.allocPrint(allocator, "{d} is {s}prime number.", .{ num, if (isPrimeNumber(num)) "a " else "not a " });
    }
    if (std.mem.startsWith(u8, text, "prime factors of ")) {
        const num = firstIntIn(text["prime factors of ".len..]) orelse return null;
        if (num < 2 or num > 1_000_000_000_000) return null;
        var n = num;
        var buf: std.Io.Writer.Allocating = .init(allocator);
        defer buf.deinit();
        const w = &buf.writer;
        var first = true;
        var d: i64 = 2;
        while (d * d <= n) : (d += 1) {
            while (@rem(n, d) == 0) {
                if (!first) try w.writeAll(" * ");
                try w.print("{d}", .{d});
                first = false;
                n = @divExact(n, d);
            }
        }
        if (n > 1) {
            if (!first) try w.writeAll(" * ");
            try w.print("{d}", .{n});
        }
        const factors = try buf.toOwnedSlice();
        defer allocator.free(factors);
        return try std.fmt.allocPrint(allocator, "{d} = {s}", .{ num, factors });
    }
    return null;
}

/// "what is the square root of 144" and "sqrt(2)".
fn sqrtAnswer(allocator: std.mem.Allocator, text: []const u8) !?[]const u8 {
    var pos: usize = 0;
    if (std.mem.indexOf(u8, text, "square root of")) |p| {
        pos = p + "square root of".len;
    } else if (std.mem.indexOf(u8, text, "sqrt")) |p| {
        pos = p + 4;
    } else return null;
    while (pos < text.len and (text[pos] == ' ' or text[pos] == '(')) pos += 1;
    const num = parseNumberAt(text, pos) orelse return null;
    if (num.value < 0) return null;
    const res_s = try formatNumber(allocator, @sqrt(num.value));
    defer allocator.free(res_s);
    return try std.fmt.allocPrint(allocator, "sqrt({s}) = {s}", .{ text[num.start..num.end], res_s });
}

const CivilDate = struct { year: i64, month: u8, day: u8 };

/// Convert days since 1970-01-01 to a calendar date (UTC).
fn civilFromDays(days: i64) CivilDate {
    const z = days + 719468;
    const era = @divFloor(z, 146097);
    const doe = z - era * 146097;
    const yoe = @divFloor(doe - @divFloor(doe, 1460) + @divFloor(doe, 36524) - @divFloor(doe, 146096), 365);
    const y = yoe + era * 400;
    const doy = doe - (365 * yoe + @divFloor(yoe, 4) - @divFloor(yoe, 100));
    const mp = @divFloor(5 * doy + 2, 153);
    const d = doy - @divFloor(153 * mp + 2, 5) + 1;
    const m = mp + (if (mp < 10) @as(i64, 3) else -9);
    return .{
        .year = y + (if (m <= 2) @as(i64, 1) else 0),
        .month = @intCast(m),
        .day = @intCast(d),
    };
}

/// "what time is it" and "what is today's date" in UTC.
fn timeAnswer(allocator: std.mem.Allocator, io: std.Io, text: []const u8) !?[]const u8 {
    const time_phrases = [_][]const u8{ "what time is it", "what is the time", "what is the current time", "current time", "time now", "tell me the time" };
    for (time_phrases) |p| {
        if (std.mem.eql(u8, text, p)) {
            const ns = std.Io.Clock.Timestamp.now(io, .real).raw.toNanoseconds();
            const secs: i64 = @intCast(@divFloor(ns, 1_000_000_000));
            const day_secs = @mod(secs, 86400);
            const hh = @divTrunc(day_secs, 3600);
            const mm = @divTrunc(@mod(day_secs, 3600), 60);
            return try std.fmt.allocPrint(allocator, "The time is {d:0>2}:{d:0>2} UTC.", .{ hh, mm });
        }
    }
    const date_phrases = [_][]const u8{ "what is today's date", "what's today's date", "what is the date", "what day is it", "what day is it today", "today's date", "what is today", "current date" };
    for (date_phrases) |p| {
        if (std.mem.eql(u8, text, p)) {
            const ns = std.Io.Clock.Timestamp.now(io, .real).raw.toNanoseconds();
            const days: i64 = @intCast(@divFloor(ns, 86_400_000_000_000));
            const d = civilFromDays(days);
            const wd: u8 = @intCast(@mod(days + 4, 7));
            const wd_names = [_][]const u8{ "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday" };
            const mon_names = [_][]const u8{ "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December" };
            return try std.fmt.allocPrint(allocator, "Today is {s}, {d} {s} {d} (UTC).", .{ wd_names[wd], d.day, mon_names[d.month - 1], d.year });
        }
    }
    return null;
}

// ---------------------------------------------------------------------------
// Date math, statistics, and text tools.
// ---------------------------------------------------------------------------

fn isLeapYear(year: i64) bool {
    return (@rem(year, 4) == 0 and @rem(year, 100) != 0) or @rem(year, 400) == 0;
}

fn daysInMonth(year: i64, month: i64) i64 {
    return switch (month) {
        1, 3, 5, 7, 8, 10, 12 => 31,
        4, 6, 9, 11 => 30,
        2 => if (isLeapYear(year)) 29 else 28,
        else => 0,
    };
}

/// Days since 1970-01-01 for a calendar date (UTC).
fn daysFromCivil(year: i64, month: i64, day: i64) i64 {
    const y = if (month <= 2) year - 1 else year;
    const era = @divFloor(y, 400);
    const yoe = y - era * 400;
    const mp = if (month > 2) month - 3 else month + 9;
    const doy = @divFloor(153 * mp + 2, 5) + day - 1;
    const doe = yoe * 365 + @divFloor(yoe, 4) - @divFloor(yoe, 100) + doy;
    return era * 146097 + doe - 719468;
}

const DateSpan = struct { days: i64, end: usize, raw: []const u8 };

/// Parse a YYYY-MM-DD or YYYY/MM/DD date at `start`.
fn parseDateAt(text: []const u8, start: usize) ?DateSpan {
    var i = start;
    const y_start = i;
    while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
    if (i == y_start or i - y_start > 6) return null;
    const year = std.fmt.parseInt(i64, text[y_start..i], 10) catch return null;
    if (year < 1 or year > 9999) return null;
    if (i >= text.len or (text[i] != '-' and text[i] != '/')) return null;
    const sep = text[i];
    i += 1;
    const m_start = i;
    while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
    if (i == m_start or i - m_start > 2) return null;
    const month = std.fmt.parseInt(i64, text[m_start..i], 10) catch return null;
    if (month < 1 or month > 12) return null;
    if (i >= text.len or text[i] != sep) return null;
    i += 1;
    const d_start = i;
    while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
    if (i == d_start or i - d_start > 2) return null;
    const day = std.fmt.parseInt(i64, text[d_start..i], 10) catch return null;
    if (day < 1 or day > daysInMonth(year, month)) return null;
    return .{ .days = daysFromCivil(year, month, day), .end = i, .raw = text[y_start..i] };
}

const weekday_names = [_][]const u8{ "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday" };

/// "days between 2025-01-01 and 2025-12-31".
fn daysBetweenAnswer(allocator: std.mem.Allocator, text: []const u8) !?[]const u8 {
    const kw = "days between";
    const pos = std.mem.indexOf(u8, text, kw) orelse return null;
    var i = pos + kw.len;
    while (i < text.len and text[i] == ' ') i += 1;
    const d1 = parseDateAt(text, i) orelse return null;
    i = d1.end;
    while (i < text.len and text[i] == ' ') i += 1;
    const conn_start = i;
    while (i < text.len and std.ascii.isAlphabetic(text[i])) i += 1;
    const conn = text[conn_start..i];
    if (!std.mem.eql(u8, conn, "and") and !std.mem.eql(u8, conn, "to")) return null;
    while (i < text.len and text[i] == ' ') i += 1;
    const d2 = parseDateAt(text, i) orelse return null;
    const diff = d2.days - d1.days;
    const abs_diff: i64 = if (diff < 0) -diff else diff;
    return try std.fmt.allocPrint(allocator, "{d} days between {s} and {s}.", .{ abs_diff, d1.raw, d2.raw });
}

/// "what date is 30 days from today", "what date is 10 days ago".
fn offsetDateAnswer(allocator: std.mem.Allocator, io: std.Io, text: []const u8) !?[]const u8 {
    const specs = [_]struct { pat: []const u8, sign: i64 }{
        .{ .pat = "days from today", .sign = 1 },
        .{ .pat = "days from now", .sign = 1 },
        .{ .pat = "days ago", .sign = -1 },
        .{ .pat = "day from today", .sign = 1 },
        .{ .pat = "day from now", .sign = 1 },
        .{ .pat = "day ago", .sign = -1 },
    };
    for (specs) |sp| {
        const pos = std.mem.indexOf(u8, text, sp.pat) orelse continue;
        var end = pos;
        while (end > 0 and text[end - 1] == ' ') end -= 1;
        var start = end;
        while (start > 0 and std.ascii.isDigit(text[start - 1])) start -= 1;
        if (start == end) continue;
        const n = std.fmt.parseInt(i64, text[start..end], 10) catch continue;
        if (n > 1_000_000) continue;
        const ns = std.Io.Clock.Timestamp.now(io, .real).raw.toNanoseconds();
        const today_days: i64 = @intCast(@divFloor(ns, 86_400_000_000_000));
        const target = today_days + n * sp.sign;
        const d = civilFromDays(target);
        const wd: u8 = @intCast(@mod(target + 4, 7));
        return try std.fmt.allocPrint(allocator, "The date is {d:0>4}-{d:0>2}-{d:0>2} ({s}).", .{ d.year, d.month, d.day, weekday_names[wd] });
    }
    return null;
}

/// "sum of 1, 2, 3", "average of 2 4 6", "min of 3, 1", "max of 3, 1".
fn statsAnswer(allocator: std.mem.Allocator, text: []const u8) !?[]const u8 {
    const ops = [_]struct { kw: []const u8, kind: u8 }{
        .{ .kw = "sum of", .kind = 's' },
        .{ .kw = "average of", .kind = 'a' },
        .{ .kw = "mean of", .kind = 'a' },
        .{ .kw = "minimum of", .kind = 'n' },
        .{ .kw = "min of", .kind = 'n' },
        .{ .kw = "maximum of", .kind = 'x' },
        .{ .kw = "max of", .kind = 'x' },
    };
    for (ops) |op| {
        const pos = std.mem.indexOf(u8, text, op.kw) orelse continue;
        var i = pos + op.kw.len;
        var nums: [256]f64 = undefined;
        var count: usize = 0;
        while (i < text.len and count < nums.len) {
            const c = text[i];
            const prev_ok = i == 0 or !std.ascii.isAlphabetic(text[i - 1]);
            const sign_ok = (c == '-' or c == '+') and i + 1 < text.len and std.ascii.isDigit(text[i + 1]);
            if (prev_ok and (std.ascii.isDigit(c) or sign_ok)) {
                if (parseNumberAt(text, i)) |n| {
                    nums[count] = n.value;
                    count += 1;
                    i = n.end;
                    continue;
                }
            }
            i += 1;
        }
        if (count == 0) continue;
        const slice = nums[0..count];
        var result: f64 = 0.0;
        switch (op.kind) {
            's' => {
                for (slice) |v| result += v;
            },
            'a' => {
                for (slice) |v| result += v;
                result /= @floatFromInt(count);
            },
            'n' => {
                result = slice[0];
                for (slice[1..]) |v| {
                    if (v < result) result = v;
                }
            },
            else => {
                result = slice[0];
                for (slice[1..]) |v| {
                    if (v > result) result = v;
                }
            },
        }
        const res_s = try formatNumber(allocator, result);
        defer allocator.free(res_s);
        const label = switch (op.kind) {
            's' => "Sum",
            'a' => "Average",
            'n' => "Min",
            else => "Max",
        };
        return try std.fmt.allocPrint(allocator, "{s} = {s}", .{ label, res_s });
    }
    return null;
}

fn startsWithIgnoreCase(text: []const u8, prefix: []const u8) bool {
    return text.len >= prefix.len and std.ascii.eqlIgnoreCase(text[0..prefix.len], prefix);
}

fn reverseText(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    const out = try allocator.alloc(u8, text.len);
    var read: usize = 0;
    var write: usize = text.len;
    while (read < text.len) {
        var len: usize = std.unicode.utf8ByteSequenceLength(text[read]) catch 1;
        if (read + len > text.len) len = 1;
        if (len > 1) {
            _ = std.unicode.utf8Decode(text[read .. read + len]) catch {
                len = 1;
            };
        }
        write -= len;
        @memcpy(out[write .. write + len], text[read .. read + len]);
        read += len;
    }
    return out;
}

/// Text tools: word count, reverse text, and base64 encode/decode.
fn textAnswer(allocator: std.mem.Allocator, original: []const u8) !?[]const u8 {
    const text = std.mem.trim(u8, original, " \t\r\n");

    // Word count
    const wc_prefixes = [_][]const u8{ "count words in ", "how many words are in ", "how many words in ", "word count of ", "word count: ", "word count " };
    for (wc_prefixes) |prefix| {
        if (startsWithIgnoreCase(text, prefix)) {
            const payload = std.mem.trim(u8, text[prefix.len..], " \t\r\n");
            var count: usize = 0;
            var it = std.mem.tokenizeAny(u8, payload, " \t\r\n");
            while (it.next() != null) count += 1;
            return try std.fmt.allocPrint(allocator, "The text has {d} {s}.", .{ count, if (count == 1) "word" else "words" });
        }
    }

    // Base64 decode and encode (checked before reverse, which has a short prefix)
    const decode_prefixes = [_][]const u8{ "base64 decode ", "decode base64 ", "base64 decode: " };
    for (decode_prefixes) |prefix| {
        if (startsWithIgnoreCase(text, prefix)) {
            const payload = std.mem.trim(u8, text[prefix.len..], " \t\r\n");
            if (payload.len == 0) return null;
            const size = std.base64.standard.Decoder.calcSizeForSlice(payload) catch return null;
            const decoded = try allocator.alloc(u8, size);
            defer allocator.free(decoded);
            std.base64.standard.Decoder.decode(decoded, payload) catch return null;
            if (!std.unicode.utf8ValidateSlice(decoded)) return null;
            for (decoded) |c| {
                if (c < 0x20 and c != '\n' and c != '\t') return null;
            }
            return try std.fmt.allocPrint(allocator, "Decoded: {s}", .{decoded});
        }
    }
    const encode_prefixes = [_][]const u8{ "base64 encode ", "encode base64 ", "base64: " };
    for (encode_prefixes) |prefix| {
        if (startsWithIgnoreCase(text, prefix)) {
            const payload = text[prefix.len..];
            const size = std.base64.standard.Encoder.calcSize(payload.len);
            const encoded = try allocator.alloc(u8, size);
            defer allocator.free(encoded);
            _ = std.base64.standard.Encoder.encode(encoded, payload);
            return try std.fmt.allocPrint(allocator, "Base64: {s}", .{encoded});
        }
    }

    // Reverse text (last: "reverse " is the shortest prefix)
    const rev_prefixes = [_][]const u8{ "reverse text:", "reverse text ", "reverse the text ", "reverse string ", "reverse: ", "reverse " };
    for (rev_prefixes) |prefix| {
        if (startsWithIgnoreCase(text, prefix)) {
            const payload = std.mem.trim(u8, text[prefix.len..], " \t\r\n");
            return try reverseText(allocator, payload);
        }
    }

    return null;
}

/// Deterministic skills beyond name memory: unit conversion, percentages,
/// number bases, primes, square roots, date/time (UTC), date math,
/// statistics, and text tools.
pub fn answer(allocator: std.mem.Allocator, io: std.Io, text: []const u8) !?[]const u8 {
    if (try textAnswer(allocator, text)) |a| return a;
    const lower = try lowerAlloc(allocator, text);
    defer allocator.free(lower);
    const trimmed = std.mem.trim(u8, lower, " \t\r\n.!?");
    if (trimmed.len == 0) return null;
    if (try conversionAnswer(allocator, trimmed)) |a| return a;
    if (try percentOfAnswer(allocator, trimmed)) |a| return a;
    if (try percentOfWhatAnswer(allocator, trimmed)) |a| return a;
    if (try baseAnswer(allocator, trimmed)) |a| return a;
    if (try primeAnswer(allocator, trimmed)) |a| return a;
    if (try sqrtAnswer(allocator, trimmed)) |a| return a;
    if (try daysBetweenAnswer(allocator, trimmed)) |a| return a;
    if (try offsetDateAnswer(allocator, io, trimmed)) |a| return a;
    if (try statsAnswer(allocator, trimmed)) |a| return a;
    if (try timeAnswer(allocator, io, trimmed)) |a| return a;
    return null;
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

test "unit conversion skills" {
    const alloc = std.testing.allocator;
    const cases = [_]struct { q: []const u8, want: []const u8 }{
        .{ .q = "convert 100 c to f", .want = "100 °C = 212 °F" },
        .{ .q = "32 f to c", .want = "32 °F = 0 °C" },
        .{ .q = "0 c to k", .want = "0 °C = 273.15 K" },
        .{ .q = "-40 °C to °F", .want = "-40 °C = -40 °F" },
        .{ .q = "100°C to °F", .want = "100 °C = 212 °F" },
        .{ .q = "0°c to k", .want = "0 °C = 273.15 K" },
        .{ .q = "5 km to miles", .want = "5 km = 3.106856 mi" },
        .{ .q = "12 in to cm", .want = "12 in = 30.48 cm" },
        .{ .q = "2 kg to lb", .want = "2 kg = 4.409245 lb" },
        .{ .q = "1 gal to l", .want = "1 gal = 3.785412 L" },
        .{ .q = "60 mph to km/h", .want = "60 mph = 96.56064 km/h" },
        .{ .q = "2 hours to minutes", .want = "2 h = 120 min" },
        .{ .q = "1 gb to mb", .want = "1 GB = 1024 MB" },
    };
    for (cases) |c| {
        const got = (try answer(alloc, std.testing.io, c.q)).?;
        defer alloc.free(got);
        try std.testing.expectEqualStrings(c.want, got);
    }
    try std.testing.expect((try answer(alloc, std.testing.io, "convert 5 km to kg")) == null);
    try std.testing.expect((try answer(alloc, std.testing.io, "hello world")) == null);
}

test "percentage skills" {
    const alloc = std.testing.allocator;
    {
        const a = (try answer(alloc, std.testing.io, "what is 15% of 200")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("15% of 200 = 30", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "20 percent of 80")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("20% of 80 = 16", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "what percent of 200 is 50")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("50 is 25% of 200", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "what is -15% of 200")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("-15% of 200 = -30", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "15% of -200")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("15% of -200 = -30", a);
    }
}

test "number base, prime, and square root skills" {
    const alloc = std.testing.allocator;
    {
        const a = (try answer(alloc, std.testing.io, "convert 255 to hex")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("255 = 0xFF (hexadecimal)", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "what is 10 in binary")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("10 = 0b1010 (binary)", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "0xff to decimal")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("0xff = 255 (decimal)", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "15 to octal")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("15 = 0o17 (octal)", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "convert -255 to hex")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("-255 = -0xFF (hexadecimal)", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "is 97 prime")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("97 is a prime number.", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "is 91 prime")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("91 is not a prime number.", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "prime factors of 60")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("60 = 2 * 2 * 3 * 5", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "what is the square root of 144")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("sqrt(144) = 12", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "sqrt(2)")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("sqrt(2) = 1.414214", a);
    }
}

test "date and time skills return UTC text" {
    const alloc = std.testing.allocator;
    {
        const a = (try answer(alloc, std.testing.io, "what time is it")).?;
        defer alloc.free(a);
        try std.testing.expect(std.mem.indexOf(u8, a, "UTC") != null);
    }
    {
        const a = (try answer(alloc, std.testing.io, "what is today's date")).?;
        defer alloc.free(a);
        try std.testing.expect(std.mem.indexOf(u8, a, "(UTC)") != null);
    }
    try std.testing.expect((try answer(alloc, std.testing.io, "hello world")) == null);
}

test "date math skills" {
    const alloc = std.testing.allocator;
    {
        const a = (try answer(alloc, std.testing.io, "days between 2025-01-01 and 2026-12-27")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("725 days between 2025-01-01 and 2026-12-27.", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "how many days between 2024-02-28 and 2024-03-01")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("2 days between 2024-02-28 and 2024-03-01.", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "days between 2025-05-05 and 2025-05-05")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("0 days between 2025-05-05 and 2025-05-05.", a);
    }
    try std.testing.expect((try answer(alloc, std.testing.io, "days between 2025-02-30 and 2025-03-01")) == null);

    // Date from today uses the UTC clock; compute the same expected date here.
    const io = std.testing.io;
    const ns = std.Io.Clock.Timestamp.now(io, .real).raw.toNanoseconds();
    const today: i64 = @intCast(@divFloor(ns, 86_400_000_000_000));
    {
        const d = civilFromDays(today + 10);
        const expected = try std.fmt.allocPrint(alloc, "{d:0>4}-{d:0>2}-{d:0>2}", .{ d.year, d.month, d.day });
        defer alloc.free(expected);
        const a = (try answer(alloc, io, "what date is 10 days from today")).?;
        defer alloc.free(a);
        try std.testing.expect(std.mem.indexOf(u8, a, expected) != null);
    }
    {
        const d = civilFromDays(today - 10);
        const expected = try std.fmt.allocPrint(alloc, "{d:0>4}-{d:0>2}-{d:0>2}", .{ d.year, d.month, d.day });
        defer alloc.free(expected);
        const a = (try answer(alloc, io, "what date was 10 days ago")).?;
        defer alloc.free(a);
        try std.testing.expect(std.mem.indexOf(u8, a, expected) != null);
    }
}

test "statistics skills" {
    const alloc = std.testing.allocator;
    const cases = [_]struct { q: []const u8, want: []const u8 }{
        .{ .q = "sum of 1, 2, 3", .want = "Sum = 6" },
        .{ .q = "what is the average of 2, 4, 6", .want = "Average = 4" },
        .{ .q = "average of 1 2 3 4", .want = "Average = 2.5" },
        .{ .q = "sum of 1.5 and 2.5", .want = "Sum = 4" },
        .{ .q = "min of 3, 1, 5", .want = "Min = 1" },
        .{ .q = "max of 3, 1, 5", .want = "Max = 5" },
        .{ .q = "sum of -4, 4", .want = "Sum = 0" },
    };
    for (cases) |c| {
        const got = (try answer(alloc, std.testing.io, c.q)).?;
        defer alloc.free(got);
        try std.testing.expectEqualStrings(c.want, got);
    }
    try std.testing.expect((try answer(alloc, std.testing.io, "sum of nothing")) == null);
}

test "text tool skills" {
    const alloc = std.testing.allocator;
    {
        const a = (try answer(alloc, std.testing.io, "count words in hello brave new world")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("The text has 4 words.", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "how many words are in one two")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("The text has 2 words.", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "count words in hello")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("The text has 1 word.", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "reverse text: Hello World")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("dlroW olleH", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "reverse abc")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("cba", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "base64 encode hello")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("Base64: aGVsbG8=", a);
    }
    {
        const a = (try answer(alloc, std.testing.io, "base64 decode aGVsbG8=")).?;
        defer alloc.free(a);
        try std.testing.expectEqualStrings("Decoded: hello", a);
    }
    try std.testing.expect((try answer(alloc, std.testing.io, "base64 decode !!!")) == null);
}
