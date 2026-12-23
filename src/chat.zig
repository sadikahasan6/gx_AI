//! Hosted English chat and science helper over an OpenAI-compatible API.
//!
//! Environment variables:
//!   ARK_API_KEY   required: your API key (BytePlus ModelArk or compatible)
//!   ARK_MODEL     required: model name or endpoint id
//!   ARK_BASE_URL  optional: default https://ark.ap-southeast.bytepluses.com/api/v3
//!
//! Usage:
//!   gx_chat "Explain why the sky is blue in simple English."

const std = @import("std");

const default_base_url = "https://ark.ap-southeast.bytepluses.com/api/v3";

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    return run(init, allocator, args[1..]);
}

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;
    if (args.len < 1) {
        std.debug.print("Usage: gx_ai chat \"your question\"\n", .{});
        std.debug.print("Set ARK_API_KEY and ARK_MODEL first. ARK_BASE_URL is optional.\n", .{});
        return error.MissingQuestion;
    }

    const api_key = init.environ_map.get("ARK_API_KEY") orelse {
        std.debug.print("Missing ARK_API_KEY. Set it in your shell first.\n", .{});
        return error.MissingApiKey;
    };
    const model = init.environ_map.get("ARK_MODEL") orelse {
        std.debug.print("Missing ARK_MODEL. Set it to your model name or endpoint id.\n", .{});
        return error.MissingModel;
    };
    const base_url = init.environ_map.get("ARK_BASE_URL") orelse default_base_url;

    // Join all arguments into one question.
    var question: std.ArrayList(u8) = .empty;
    for (args, 0..) |arg, i| {
        if (i > 0) try question.append(allocator, ' ');
        try question.appendSlice(allocator, arg);
    }

    const endpoint = try makeEndpoint(allocator, base_url);
    const payload = try buildPayload(allocator, model, question.items);
    const auth = try std.fmt.allocPrint(allocator, "Bearer {s}", .{api_key});

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var response_body: std.Io.Writer.Allocating = .init(allocator);
    defer response_body.deinit();

    const result = client.fetch(.{
        .location = .{ .url = endpoint },
        .method = .POST,
        .payload = payload,
        .headers = .{
            .authorization = .{ .override = auth },
            .content_type = .{ .override = "application/json" },
        },
        .response_writer = &response_body.writer,
    }) catch |err| {
        std.debug.print("Request failed: {s}\n", .{@errorName(err)});
        return err;
    };

    const body = response_body.written();
    if (result.status != .ok) {
        std.debug.print("API returned HTTP {d}.\n{s}\n", .{ @backingInt(result.status), body });
        return error.ApiRequestFailed;
    }

    const answer = parseContent(allocator, body) catch |err| {
        std.debug.print("Could not read the API response: {s}\n{s}\n", .{ @errorName(err), body });
        return err;
    };
    defer allocator.free(answer);
    std.debug.print("{s}\n", .{answer});
}

fn makeEndpoint(allocator: std.mem.Allocator, base_url: []const u8) ![]u8 {
    var end = base_url.len;
    while (end > 0 and base_url[end - 1] == '/') end -= 1;
    return std.fmt.allocPrint(allocator, "{s}/chat/completions", .{base_url[0..end]});
}

fn buildPayload(allocator: std.mem.Allocator, model: []const u8, question: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const writer = &out.writer;
    try writer.writeAll("{\"model\":");
    try writeJsonString(writer, model);
    try writer.writeAll(",\"messages\":[{\"role\":\"user\",\"content\":");
    try writeJsonString(writer, question);
    try writer.writeAll("}],\"temperature\":0.2}");
    return out.toOwnedSlice();
}

fn writeJsonString(writer: *std.Io.Writer, text: []const u8) !void {
    try writer.writeByte('"');
    for (text) |byte| {
        switch (byte) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            0...0x08, 0x0b, 0x0c, 0x0e...0x1f => try writer.print("\\u00{x:0>2}", .{byte}),
            else => try writer.writeByte(byte),
        }
    }
    try writer.writeByte('"');
}

fn parseContent(allocator: std.mem.Allocator, body: []const u8) ![]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch return error.InvalidResponse;
    defer parsed.deinit();
    const root = parsed.value;
    if (root != .object) return error.InvalidResponse;
    const choices = root.object.get("choices") orelse return error.InvalidResponse;
    if (choices != .array or choices.array.items.len == 0) return error.InvalidResponse;
    const first = choices.array.items[0];
    if (first != .object) return error.InvalidResponse;
    const message = first.object.get("message") orelse return error.InvalidResponse;
    if (message != .object) return error.InvalidResponse;
    const content = message.object.get("content") orelse return error.InvalidResponse;
    if (content != .string) return error.InvalidResponse;
    return allocator.dupe(u8, content.string);
}

test "chat request escapes JSON and parses response" {
    const allocator = std.testing.allocator;

    const payload = try buildPayload(allocator, "model-1", "What is \"2 + 2\"?\nLine\\two");
    defer allocator.free(payload);
    try std.testing.expectEqualStrings(
        "{\"model\":\"model-1\",\"messages\":[{\"role\":\"user\",\"content\":\"What is \\\"2 + 2\\\"?\\nLine\\\\two\"}],\"temperature\":0.2}",
        payload,
    );

    const response =
        \\{"id":"x","choices":[{"index":0,"message":{"role":"assistant","content":"The sky is blue because air scatters blue light more."}}]}
    ;
    const answer = try parseContent(allocator, response);
    defer allocator.free(answer);
    try std.testing.expectEqualStrings("The sky is blue because air scatters blue light more.", answer);

    try std.testing.expectError(error.InvalidResponse, parseContent(allocator, "{\"choices\":[]}"));
    try std.testing.expectError(error.InvalidResponse, parseContent(allocator, "not json"));

    const endpoint = try makeEndpoint(allocator, "https://example.com/api/v3/");
    defer allocator.free(endpoint);
    try std.testing.expectEqualStrings("https://example.com/api/v3/chat/completions", endpoint);
}
