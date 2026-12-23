const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("gx_ai", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
    });

    // Single binary.
    const exe = b.addExecutable(.{
        .name = "gx_ai",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "gx_ai", .module = mod },
            },
        }),
    });
    b.installArtifact(exe);

    // `zig build run -- <subcommand> ...`
    const run_step = b.step("run", "Run gx_ai (use: run -- xor|ask|lm|chat ...)");
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    run_step.dependOn(&run_cmd.step);

    // Convenience: `zig build ask -- "question"`
    const ask_step = b.step("ask", "Ask the local fact router");
    const ask_cmd = b.addRunArtifact(exe);
    ask_cmd.step.dependOn(b.getInstallStep());
    ask_cmd.addArg("ask");
    ask_cmd.addPassthruArgs();
    ask_step.dependOn(&ask_cmd.step);

    // Convenience: `zig build lm -- [options]`
    const lm_step = b.step("lm", "Train and run the tiny local language model");
    const lm_cmd = b.addRunArtifact(exe);
    lm_cmd.step.dependOn(b.getInstallStep());
    lm_cmd.addArg("lm");
    lm_cmd.addPassthruArgs();
    lm_step.dependOn(&lm_cmd.step);

    // Convenience: `zig build chat -- "question"`
    const chat_step = b.step("chat", "Ask a hosted model (needs ARK_API_KEY and ARK_MODEL)");
    const chat_cmd = b.addRunArtifact(exe);
    chat_cmd.step.dependOn(b.getInstallStep());
    chat_cmd.addArg("chat");
    chat_cmd.addPassthruArgs();
    chat_step.dependOn(&chat_cmd.step);

    // Convenience: `zig build serve -- --port 8080`
    const serve_step = b.step("serve", "Run local llama.cpp-style web server");
    const serve_cmd = b.addRunArtifact(exe);
    serve_cmd.step.dependOn(b.getInstallStep());
    serve_cmd.addArg("serve");
    serve_cmd.addPassthruArgs();
    serve_step.dependOn(&serve_cmd.step);

    const mod_tests = b.addTest(.{
        .root_module = mod,
    });
    const run_mod_tests = b.addRunArtifact(mod_tests);

    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);
}
