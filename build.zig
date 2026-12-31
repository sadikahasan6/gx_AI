const std = @import("std");
const zon = @import("build.zig.zon");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const options = b.addOptions();
    options.addOption([]const u8, "version", zon.version);

    const mod = b.addModule("gx_ai", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
    });

    // Single binary (CLI + web server).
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
    exe.root_module.addOptions("build_options", options);
    b.installArtifact(exe);

    // `zig build run -- serve ...`
    const run_step = b.step("run", "Run gx_ai (default: serve)");
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    run_step.dependOn(&run_cmd.step);

    // `zig build serve -- --host 127.0.0.1 --port 8080 --qa-model asset/gx_ai-local.model`
    const serve_step = b.step("serve", "Run local web server (CLI + web)");
    const serve_cmd = b.addRunArtifact(exe);
    serve_cmd.step.dependOn(b.getInstallStep());
    serve_cmd.addArg("serve");
    serve_cmd.addPassthruArgs();
    serve_step.dependOn(&serve_cmd.step);

    // `zig build train -- --out asset/gx_ai-local.model`
    const train_step = b.step("train", "Train the local QA model and save it as a separate .model file");
    const train_cmd = b.addRunArtifact(exe);
    train_cmd.step.dependOn(b.getInstallStep());
    train_cmd.addArg("train-qa");
    train_cmd.addPassthruArgs();
    train_step.dependOn(&train_cmd.step);

    // `zig build bench -- --baseline bench/baseline.json` (opt-in, not part of test)
    const bench_step = b.step("bench", "Run the opt-in benchmark against a saved baseline");
    const bench_cmd = b.addRunArtifact(exe);
    bench_cmd.step.dependOn(b.getInstallStep());
    bench_cmd.setCwd(b.path("."));
    bench_cmd.addArg("bench");
    bench_cmd.addPassthruArgs();
    bench_step.dependOn(&bench_cmd.step);

    const mod_tests = b.addTest(.{
        .root_module = mod,
    });
    const run_mod_tests = b.addRunArtifact(mod_tests);

    const exe_tests = b.addTest(.{
        .root_module = exe.root_module,
    });
    const run_exe_tests = b.addRunArtifact(exe_tests);

    // CLI smoke tests: run --help for every command and check --log output.
    const cli_tests = b.addExecutable(.{
        .name = "cli_tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/cli_tests.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_cli_tests = b.addRunArtifact(cli_tests);
    run_cli_tests.addFileArg(exe.getEmittedBin());
    run_cli_tests.setCwd(b.path("."));
    run_cli_tests.stdio = .inherit;

    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);
    test_step.dependOn(&run_exe_tests.step);
    test_step.dependOn(&run_cli_tests.step);

    // Real-server lifecycle tests use POSIX signals; skip them on Windows.
    if (target.result.os.tag != .windows) {
        const serve_lifecycle_tests = b.addExecutable(.{
            .name = "serve_lifecycle_tests",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tests/serve_lifecycle_tests.zig"),
                .target = target,
                .optimize = optimize,
            }),
        });
        const run_serve_lifecycle_tests = b.addRunArtifact(serve_lifecycle_tests);
        run_serve_lifecycle_tests.addFileArg(exe.getEmittedBin());
        run_serve_lifecycle_tests.setCwd(b.path("."));
        run_serve_lifecycle_tests.stdio = .inherit;
        test_step.dependOn(&run_serve_lifecycle_tests.step);
    }
}
