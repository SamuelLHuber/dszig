//! Zero-dependency native Linux Zig `CodeInterpreter` for RLM and Flex.
//!
//! Compiles model-generated Zig snippets into freestanding static ELFs and
//! executes them under irreversible Linux seccomp-bpf confinement
//! (`generated_zig_policy_linux.enterGuest`), communicating with the host
//! strictly over the bounded binary RPC protocol (`generated_zig_protocol.zig`
//! + `generated_zig_session.zig`).
//!
//! State persists across `execute()` turns via a bounded JSON checkpoint
//! (`ctx.setState` -> `{"inputs": ..., "state": ...}`), and the guest can query
//! REPL history (`ctx.history()`), sub-LMs (`ctx.llmQuery`, `ctx.llmQueryBatched`),
//! host tools (`ctx.tool`), and bridged DSZig sub-agents (`ctx.predict`,
//! `ctx.chainOfThought`, `ctx.reAct`, `ctx.rlm`).
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ci = @import("code_interpreter.zig");
const protocol = @import("generated_zig_protocol.zig");
const session_mod = @import("generated_zig_session.zig");
const source_policy = @import("generated_zig_source.zig");
const pyjson = @import("pyjson.zig");
const runtime_value = @import("runtime_value.zig");
const value = @import("value.zig");

const Record = value.Record;
const Value = runtime_value.Value;

pub const execution_instructions =
    "Write native Zig code with `const guest = @import(\"guest\");` and `pub fn run(ctx: *guest.Context) !void`.\n" ++
    "Available on `ctx`:\n" ++
    "- `try ctx.input()` -> JSON envelope `{\"inputs\":{...},\"state\":{...}}` (inputs + persistent REPL state).\n" ++
    "- `try ctx.print(text)` / `try ctx.printFmt(fmt, args)` -> print observations for the next turn.\n" ++
    "- `try ctx.setState(json)` -> persist JSON state across turns.\n" ++
    "- `try ctx.history()` -> fetch full REPL `History` JSON from the host.\n" ++
    "- `try ctx.llmQuery(prompt)` / `try ctx.llmQueryBatched(prompts_json_array)` -> query sub-LLM.\n" ++
    "- `try ctx.predict(sig, instr, inputs_json)` / `try ctx.chainOfThought(...)` / `try ctx.reAct(..., tools_json)` / `try ctx.rlm(...)` -> host-bridged DSZig sub-agents.\n" ++
    "- `try ctx.tool(name, args_json)` -> call a registered host tool.\n" ++
    "- `try ctx.submit(output_json)` -> submit final output object matching the output fields and terminate.\n" ++
    "- `try ctx.submitVar(output_field, state_key)` / `try ctx.submitVars(mapping_json)` -> lazily submit persisted REPL state variable(s) by name (`FINAL_VAR` equivalent).\n" ++
    "Use `guest.std` with fixed buffers; no files, sockets, threads, asm, or extra imports.";

pub const Options = struct {
    /// Path or executable name of the Zig 0.17.0 compiler (default: "zig").
    compiler: []const u8 = "zig",
    /// Wall-clock timeout in milliseconds per guest execution turn.
    timeout_ms: u32 = 30_000,
    /// Wall-clock timeout in milliseconds for compiling guest Zig source.
    compile_timeout_ms: u32 = 30_000,
    /// Maximum capability RPC calls per turn.
    max_calls: u32 = 64,
    /// Maximum total protocol frame bytes per turn.
    max_frame_bytes: u64 = 4 * 1024 * 1024,
    /// Maximum validation work bytes per turn.
    max_work_bytes: u64 = 8 * 1024 * 1024,
    /// Optional explicit workspace root (default: "/tmp").
    workspace_root: []const u8 = "/tmp",
};

const guest_source = @embedFile("generated_zig_guest.zig");
const protocol_source = @embedFile("generated_zig_protocol.zig");
const policy_source = @embedFile("generated_zig_policy_linux.zig");

const wrapper_source =
    \\const std = @import("std");
    \\const guest = @import("guest");
    \\const policy = @import("policy");
    \\const generated = @import("generated");
    \\const linux = std.os.linux;
    \\
    \\pub const std_options: std.Options = .{ .enable_segfault_handler = false };
    \\pub const panic = std.debug.FullPanic(halt);
    \\
    \\var context: guest.Context = .{};
    \\
    \\fn report(message: []const u8) void {
    \\    const bytes = @min(message.len, 256);
    \\    _ = linux.syscall3(.write, 2, @intFromPtr(message.ptr), bytes);
    \\    _ = linux.syscall3(.write, 2, @intFromPtr("\n"), 1);
    \\}
    \\
    \\fn halt(message: []const u8, _: ?usize) noreturn {
    \\    report(message);
    \\    linux.exit_group(70);
    \\}
    \\
    \\pub fn main() noreturn {
    \\    policy.enterGuest() catch |err| {
    \\        report(@errorName(err));
    \\        linux.exit_group(71);
    \\    };
    \\    context.start() catch |err| {
    \\        report(@errorName(err));
    \\        linux.exit_group(72);
    \\    };
    \\    generated.run(&context) catch |err| {
    \\        report(@errorName(err));
    \\        linux.exit_group(73);
    \\    };
    \\    if (!context.finished) {
    \\        context.finishTurn() catch |err| {
    \\            report(@errorName(err));
    \\            linux.exit_group(74);
    \\        };
    \\    }
    \\    linux.exit_group(0);
    \\}
    \\
;

var next_session_id: std.atomic.Value(u64) = .init(1);

const target_triple: ?[]const u8 = if (builtin.os.tag != .linux)
    null
else switch (builtin.cpu.arch) {
    .x86_64 => "x86_64-linux-none",
    .aarch64 => "aarch64-linux-none",
    else => null,
};

pub const ZigInterpreter = struct {
    io: std.Io,
    options: Options,
    started: bool = false,
    closed: bool = false,
    workspace_path: [256]u8 = undefined,
    workspace_len: usize = 0,
    state_buffer: [protocol.payload_bytes_max]u8 = undefined,
    state_len: usize = 0,
    source_buffer: [source_policy.source_bytes_max + 1]u8 = undefined,
    scratch: [source_policy.scratch_bytes_recommended]u8 = undefined,
    session: session_mod.Session = .{},
    receive_buffer: [protocol.payload_bytes_max]u8 = undefined,
    reply_buffer: [protocol.payload_bytes_max]u8 = undefined,
    diagnostic_buffer: [16 * 1024]u8 = undefined,
    diagnostic_len: usize = 0,
    turn_counter: u32 = 0,
    last_compile_ns: u64 = 0,
    last_exec_ns: u64 = 0,
    total_compile_ns: u64 = 0,
    total_exec_ns: u64 = 0,
    on_shutdown: ?*const fn (*ZigInterpreter) void = null,

    pub fn initInPlace(self: *ZigInterpreter, io: std.Io, options: Options) void {
        self.io = io;
        self.options = options;
        self.started = false;
        self.closed = false;
        self.workspace_len = 0;
        self.state_buffer[0] = '{';
        self.state_buffer[1] = '}';
        self.state_len = 2;
        self.diagnostic_len = 0;
        self.turn_counter = 0;
        self.last_compile_ns = 0;
        self.last_exec_ns = 0;
        self.total_compile_ns = 0;
        self.total_exec_ns = 0;
        self.on_shutdown = null;
        self.session.state = .failed;
    }

    pub fn codeInterpreter(self: *ZigInterpreter) ci.CodeInterpreter {
        return .{
            .ptr = self,
            .start_fn = startVtable,
            .execute_fn = executeVtable,
            .shutdown_fn = shutdownVtable,
            .execution_instructions_text = execution_instructions,
        };
    }

    pub fn stateJson(self: *const ZigInterpreter) []const u8 {
        return self.state_buffer[0..self.state_len];
    }

    pub fn start(self: *ZigInterpreter) ci.CodeInterpreterError!void {
        if (builtin.os.tag != .linux or target_triple == null) return error.UnsupportedPlatform;
        if (self.closed) return error.InterpreterClosed;
        if (self.started) return;

        const linux = std.os.linux;
        const id = next_session_id.fetchAdd(1, .monotonic);
        const pid: u32 = @intCast(linux.getpid());
        var rand_bytes: [8]u8 = undefined;
        self.io.random(&rand_bytes);
        const rand_val = std.mem.readInt(u64, &rand_bytes, .little);
        const path = std.fmt.bufPrint(
            &self.workspace_path,
            "{s}/dszig-zig-interp-{d}-{d}-{x:0>16}",
            .{ self.options.workspace_root, pid, id, rand_val },
        ) catch return error.InterpreterSetupFailed;
        if (path.len >= self.workspace_path.len) return error.InterpreterSetupFailed;
        self.workspace_path[path.len] = 0;
        const path_z: [*:0]const u8 = @ptrCast(self.workspace_path[0..path.len :0].ptr);
        const cwd = std.Io.Dir.cwd();
        cwd.createDirPath(self.io, self.options.workspace_root) catch return error.InterpreterSetupFailed;
        // Exclusively create the workspace with mode 0700 (reject pre-existing dirs).
        const mk_res = linux.syscall3(.mkdirat, @bitCast(@as(isize, linux.AT.FDCWD)), @intFromPtr(path_z), 0o700);
        if (mk_res != 0) return error.InterpreterSetupFailed;
        self.workspace_len = path.len;

        var dir = cwd.openDir(self.io, path, .{}) catch {
            _ = linux.syscall3(.unlinkat, @bitCast(@as(isize, linux.AT.FDCWD)), @intFromPtr(path_z), linux.AT.REMOVEDIR);
            self.workspace_len = 0;
            return error.InterpreterSetupFailed;
        };
        defer dir.close(self.io);

        dir.createDirPath(self.io, "cache") catch return error.InterpreterSetupFailed;
        dir.createDirPath(self.io, "global-cache") catch return error.InterpreterSetupFailed;
        dir.writeFile(self.io, .{ .sub_path = "main.zig", .data = wrapper_source }) catch return error.InterpreterSetupFailed;
        dir.writeFile(self.io, .{ .sub_path = "generated_zig_guest.zig", .data = guest_source }) catch return error.InterpreterSetupFailed;
        dir.writeFile(self.io, .{ .sub_path = "generated_zig_protocol.zig", .data = protocol_source }) catch return error.InterpreterSetupFailed;
        dir.writeFile(self.io, .{ .sub_path = "generated_zig_policy_linux.zig", .data = policy_source }) catch return error.InterpreterSetupFailed;

        self.started = true;
    }

    pub fn shutdown(self: *ZigInterpreter) void {
        if (self.closed) return;
        self.closed = true;
        if (self.started and self.workspace_len > 0) {
            const path = self.workspace_path[0..self.workspace_len];
            std.Io.Dir.cwd().deleteTree(self.io, path) catch {};
            self.started = false;
            self.workspace_len = 0;
        }
        if (self.on_shutdown) |cb| cb(self);
    }

    pub fn execute(
        self: *ZigInterpreter,
        arena: Allocator,
        raw_code: []const u8,
        variables: *const Record,
        sandbox_session: ?*ci.SandboxSession,
    ) ci.CodeInterpreterError!ci.ExecuteResult {
        if (builtin.os.tag != .linux or target_triple == null) return error.UnsupportedPlatform;
        if (self.closed) return error.InterpreterClosed;
        if (!self.started) try self.start();

        const code = stripZigFence(raw_code);
        if (code.len == 0) {
            return .{ .execution_error = "Empty Zig source." };
        }
        if (code.len > source_policy.source_bytes_max) {
            return .{ .execution_error = "Zig source exceeds 64 KiB limit." };
        }
        if (std.mem.indexOfScalar(u8, code, 0) != null) {
            return .{ .execution_error = "Zig source contains NUL byte." };
        }

        // Validate against DSZig's conservative AST/token syntax policy.
        @memcpy(self.source_buffer[0..code.len], code);
        self.source_buffer[code.len] = 0;
        const source_z: [:0]const u8 = self.source_buffer[0..code.len :0];
        var fba = std.heap.FixedBufferAllocator.init(&self.scratch);
        source_policy.validate(fba.allocator(), source_z) catch |err| {
            const msg = try std.fmt.allocPrint(arena, "Zig source validation failed: {s}", .{@errorName(err)});
            return .{ .execution_error = msg };
        };

        const ws = self.workspace_path[0..self.workspace_len];
        var dir = std.Io.Dir.cwd().openDir(self.io, ws, .{}) catch return error.InterpreterSetupFailed;
        defer dir.close(self.io);

        dir.writeFile(self.io, .{ .sub_path = "generated.zig", .data = code }) catch return error.InterpreterSetupFailed;

        // Compile freestanding static ELF with seccomp guest wrapper.
        const compile_target = target_triple.?;
        const bin_name = try std.fmt.allocPrint(arena, "program_{d}", .{self.turn_counter});
        self.turn_counter += 1;
        const emit_flag = try std.fmt.allocPrint(arena, "-femit-bin={s}", .{bin_name});

        const compile_argv = [_][]const u8{
            self.options.compiler,
            "build-exe",
            "-target",
            compile_target,
            "-mcpu",
            "baseline",
            "-OReleaseSafe",
            "--dep",
            "guest",
            "--dep",
            "policy",
            "--dep",
            "generated",
            "-Mroot=main.zig",
            "-target",
            compile_target,
            "-mcpu",
            "baseline",
            "-OReleaseSafe",
            "-Mguest=generated_zig_guest.zig",
            "-target",
            compile_target,
            "-mcpu",
            "baseline",
            "-OReleaseSafe",
            "-Mpolicy=generated_zig_policy_linux.zig",
            "-target",
            compile_target,
            "-mcpu",
            "baseline",
            "-OReleaseSafe",
            "--dep",
            "guest",
            "-Mgenerated=generated.zig",
            "--cache-dir",
            "cache",
            "--global-cache-dir",
            "global-cache",
            emit_flag,
            "--color",
            "off",
        };

        const compile_t0 = std.Io.Clock.awake.now(self.io);
        var compile_child = std.process.spawn(self.io, .{
            .argv = &compile_argv,
            .cwd = .{ .path = ws },
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .pipe,
        }) catch return error.InterpreterProcessFailed;
        const compile_deadline_ns = nowNs() + @as(u64, self.options.compile_timeout_ms) * 1_000_000;
        var compile_stderr: [32 * 1024]u8 = undefined;
        var compile_stderr_len: usize = 0;
        var compile_timed_out = false;
        if (compile_child.stderr) |stderr_file| {
            const linux = std.os.linux;
            var discard: [1024]u8 = undefined;
            while (true) {
                waitFd(stderr_file.handle, 0x0001, compile_deadline_ns) catch |err| {
                    if (err == error.InterpreterTimeout) {
                        compile_timed_out = true;
                    }
                    break;
                };
                if (compile_stderr_len < compile_stderr.len) {
                    const avail = compile_stderr.len - compile_stderr_len;
                    const n = linux.read(stderr_file.handle, compile_stderr[compile_stderr_len..].ptr, avail);
                    if (n == 0 or n > avail) break;
                    compile_stderr_len += n;
                } else {
                    const n = linux.read(stderr_file.handle, &discard, discard.len);
                    if (n == 0 or n > discard.len) break;
                }
            }
        }
        if (compile_timed_out) {
            compile_child.kill(self.io);
            const compile_t1 = std.Io.Clock.awake.now(self.io);
            self.last_compile_ns = @intCast(@max(@as(i96, 0), compile_t0.durationTo(compile_t1).nanoseconds));
            self.total_compile_ns +|= self.last_compile_ns;
            return .{ .execution_error = "Zig compilation timed out." };
        }
        const compile_term = compile_child.wait(self.io) catch return error.InterpreterProcessFailed;
        const compile_t1 = std.Io.Clock.awake.now(self.io);
        self.last_compile_ns = @intCast(@max(@as(i96, 0), compile_t0.durationTo(compile_t1).nanoseconds));
        self.total_compile_ns +|= self.last_compile_ns;

        switch (compile_term) {
            .exited => |exit_code| {
                if (exit_code != 0) {
                    const diag = if (compile_stderr_len > 0)
                        try arena.dupe(u8, compile_stderr[0..compile_stderr_len])
                    else
                        "Zig compilation failed.";
                    return .{ .execution_error = diag };
                }
            },
            else => {
                return .{ .execution_error = "Zig compiler terminated abnormally." };
            },
        }

        // Build input envelope: {"inputs": <variables>, "state": <persistent_state>}
        const inputs_json = try ci.stringifyJsonValue(arena, .{ .object = variables.* });
        const envelope_json = try std.fmt.allocPrint(
            arena,
            "{{\"inputs\":{s},\"state\":{s}}}",
            .{ inputs_json, self.stateJson() },
        );
        if (envelope_json.len > protocol.payload_bytes_max) return error.InterpreterProtocolError;

        // Collect all allowed capability names (built-in __dszig_* + host tools).
        var cap_names: [session_mod.tools_max][]const u8 = undefined;
        var cap_count: usize = 0;
        for ([_][]const u8{
            ci.cap_llm_query,
            ci.cap_llm_query_batched,
            ci.cap_history,
            ci.cap_predict,
            ci.cap_cot,
            ci.cap_react,
            ci.cap_rlm,
        }) |builtin_cap| {
            cap_names[cap_count] = builtin_cap;
            cap_count += 1;
        }
        if (sandbox_session) |s| {
            for (s.tools) |t| {
                if (cap_count >= cap_names.len) return error.InterpreterSetupFailed;
                cap_names[cap_count] = t.name;
                cap_count += 1;
            }
        }

        self.session.init(&.{
            .tools = cap_names[0..cap_count],
            .max_calls = self.options.max_calls,
            .max_frame_bytes = self.options.max_frame_bytes,
            .max_work_bytes = self.options.max_work_bytes,
        }) catch return error.InterpreterSetupFailed;

        const bin_path = try std.fmt.allocPrint(arena, "{s}/{s}", .{ ws, bin_name });
        defer dir.deleteFile(self.io, bin_name) catch {};

        const exec_t0 = std.Io.Clock.awake.now(self.io);
        const raw_finish = self.runGuestElf(arena, bin_path, envelope_json, cap_names[0..cap_count], sandbox_session) catch |err| switch (err) {
            error.GuestRuntimeError => {
                const exec_t1 = std.Io.Clock.awake.now(self.io);
                self.last_exec_ns = @intCast(@max(@as(i96, 0), exec_t0.durationTo(exec_t1).nanoseconds));
                self.total_exec_ns +|= self.last_exec_ns;
                const diag = if (self.diagnostic_len > 0)
                    try arena.dupe(u8, std.mem.trim(u8, self.diagnostic_buffer[0..self.diagnostic_len], " \t\r\n"))
                else
                    "Guest runtime failed.";
                return .{ .execution_error = diag };
            },
            error.InterpreterTimeout => return error.InterpreterTimeout,
            error.CallBudgetExceeded => return error.CallBudgetExceeded,
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InterpreterProtocolError,
        };
        const exec_t1 = std.Io.Clock.awake.now(self.io);
        self.last_exec_ns = @intCast(@max(@as(i96, 0), exec_t0.durationTo(exec_t1).nanoseconds));
        self.total_exec_ns +|= self.last_exec_ns;

        return self.decodeTurnOutput(arena, raw_finish);
    }

    fn decodeTurnOutput(
        self: *ZigInterpreter,
        arena: Allocator,
        raw_finish: []const u8,
    ) ci.CodeInterpreterError!ci.ExecuteResult {
        const parsed = ci.parseJsonValue(arena, raw_finish) catch return error.InterpreterProtocolError;
        if (parsed == .object) {
            if (parsed.object.get("__dszig_turn__")) |flag| {
                if (flag == .bool and flag.bool) {
                    if (parsed.object.get("state")) |new_state| {
                        const serialized = try ci.stringifyJsonValue(arena, new_state);
                        if (serialized.len <= self.state_buffer.len) {
                            @memcpy(self.state_buffer[0..serialized.len], serialized);
                            self.state_len = serialized.len;
                        }
                    }
                    const submitted = if (parsed.object.get("submitted")) |s| (s == .bool and s.bool) else false;
                    if (submitted) {
                        const output_val = parsed.object.get("output") orelse Value.null;
                        if (output_val == .object) {
                            if (output_val.object.get("__dszig_submit_var__")) |var_map| {
                                return self.resolveSubmitVar(arena, var_map);
                            }
                        }
                        return .{ .final_output = ci.FinalOutput.init(output_val) };
                    }
                    if (parsed.object.get("stdout")) |out| {
                        if (out == .string and out.string.len > 0) {
                            return .{ .text = out.string };
                        }
                    }
                    return .none;
                }
            }
        }
        return .{ .final_output = ci.FinalOutput.init(parsed) };
    }

    fn resolveSubmitVar(
        self: *const ZigInterpreter,
        arena: Allocator,
        var_map: Value,
    ) ci.CodeInterpreterError!ci.ExecuteResult {
        if (var_map != .object) {
            return .{ .execution_error = "submitVar mapping must be a JSON object." };
        }
        const state_val = ci.parseJsonValue(arena, self.stateJson()) catch return error.InterpreterProtocolError;
        if (state_val != .object) {
            return .{ .execution_error = "Persisted REPL state is not a JSON object; cannot resolve submitVar." };
        }
        var resolved: Record = .empty;
        var it = var_map.object.iterator();
        while (it.next()) |entry| {
            const output_field = entry.key_ptr.*;
            if (entry.value_ptr.* != .string) {
                return .{ .execution_error = "submitVar state key must be a string." };
            }
            const state_key = entry.value_ptr.*.string;
            const state_entry = state_val.object.get(state_key) orelse {
                const msg = try std.fmt.allocPrint(
                    arena,
                    "FINAL_VAR / submitVar error: state variable '{s}' not found.",
                    .{state_key},
                );
                return .{ .execution_error = msg };
            };
            try resolved.put(arena, output_field, state_entry);
        }
        return .{ .final_output = ci.FinalOutput.init(.{ .object = resolved }) };
    }

    const RunError = error{
        OutOfMemory,
        GuestRuntimeError,
        InterpreterTimeout,
        InterpreterProcessFailed,
        InterpreterProtocolError,
        CallBudgetExceeded,
    };

    fn runGuestElf(
        self: *ZigInterpreter,
        arena: Allocator,
        bin_path: []const u8,
        input_json: []const u8,
        cap_names: []const []const u8,
        sandbox_session: ?*ci.SandboxSession,
    ) RunError![]const u8 {
        const linux = std.os.linux;
        self.diagnostic_len = 0;

        var sockets: [2]i32 = .{ -1, -1 };
        if (linux.socketpair(linux.AF.UNIX, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, 0, &sockets) != 0)
            return error.InterpreterProcessFailed;
        const host_sock = sockets[0];
        const child_sock = sockets[1];
        defer _ = linux.close(host_sock);

        var diag_pipe: [2]i32 = .{ -1, -1 };
        if (linux.pipe2(&diag_pipe, .{ .CLOEXEC = true }) != 0) {
            _ = linux.close(child_sock);
            return error.InterpreterProcessFailed;
        }
        const diag_read = diag_pipe[0];
        const diag_write = diag_pipe[1];
        defer _ = linux.close(diag_read);

        var bin_buf: [512]u8 = undefined;
        if (bin_path.len >= bin_buf.len) return error.InterpreterProcessFailed;
        @memcpy(bin_buf[0..bin_path.len], bin_path);
        bin_buf[bin_path.len] = 0;
        const bin_z: [:0]const u8 = bin_buf[0..bin_path.len :0];

        const child_pid_raw = linux.syscall5(.clone, 17, 0, 0, 0, 0); // SIGCHLD = 17
        if (child_pid_raw > std.math.maxInt(isize)) {
            _ = linux.close(child_sock);
            _ = linux.close(diag_write);
            return error.InterpreterProcessFailed;
        }
        if (child_pid_raw == 0) {
            // Child process: bind socket to FD0/FD1, diag pipe to FD2, exec static ELF.
            _ = linux.close(host_sock);
            _ = linux.close(diag_read);
            if (linux.dup3(child_sock, 0, 0) != 0) linux.exit_group(120);
            if (linux.dup3(child_sock, 1, 0) != 1) linux.exit_group(120);
            if (linux.dup3(diag_write, 2, 0) != 2) linux.exit_group(120);
            _ = linux.syscall3(.close_range, 3, std.math.maxInt(u32), 0);
            const argv = [_:null]?[*:0]const u8{ bin_z.ptr, null };
            const envp = [_:null]?[*:0]const u8{ "LANG=C", "HOME=/nonexistent", null };
            _ = linux.execve(bin_z.ptr, &argv, &envp);
            linux.exit_group(122);
        }

        const child_pid: i32 = @intCast(child_pid_raw);
        _ = linux.close(child_sock);
        _ = linux.close(diag_write);

        var reaped = false;
        defer {
            if (!reaped) {
                _ = linux.kill(child_pid, .KILL);
                var st: i32 = 0;
                _ = linux.syscall4(.wait4, @intCast(child_pid), @intFromPtr(&st), 0, 0);
            }
        }

        const deadline_ns = nowNs() + @as(u64, self.options.timeout_ms) * 1_000_000;

        self.session.begin(input_json) catch return error.InterpreterProtocolError;
        try sendFrame(host_sock, .input, input_json, deadline_ns);

        var finished_pending = false;
        while (!finished_pending) {
            const header = readHeader(host_sock, deadline_ns) catch |err| {
                _ = linux.kill(child_pid, .KILL);
                var st: i32 = 0;
                _ = linux.syscall4(.wait4, @intCast(child_pid), @intFromPtr(&st), 0, 0);
                reaped = true;
                self.drainDiagnostics(diag_read, nowNs() + 50_000_000);
                return err;
            };
            const payload = self.receive_buffer[0..header.payload_bytes];
            if (payload.len > 0) {
                readAllDeadline(host_sock, payload, deadline_ns) catch |err| {
                    _ = linux.kill(child_pid, .KILL);
                    var st: i32 = 0;
                    _ = linux.syscall4(.wait4, @intCast(child_pid), @intFromPtr(&st), 0, 0);
                    reaped = true;
                    self.drainDiagnostics(diag_read, nowNs() + 50_000_000);
                    return err;
                };
            }
            const event = self.session.receive(header.kind, payload) catch {
                _ = linux.kill(child_pid, .KILL);
                var st: i32 = 0;
                _ = linux.syscall4(.wait4, @intCast(child_pid), @intFromPtr(&st), 0, 0);
                reaped = true;
                self.drainDiagnostics(diag_read, nowNs() + 50_000_000);
                return error.GuestRuntimeError;
            };
            switch (event) {
                .tool_call => |call| {
                    const tool_name = cap_names[call.index];
                    const s = sandbox_session orelse {
                        try sendFrame(host_sock, .failure, "NoSandboxSession", deadline_ns);
                        return error.GuestRuntimeError;
                    };
                    const reply_json = s.dispatchCapability(arena, tool_name, call.argument) catch |err| {
                        if (err == error.CallBudgetExceeded) return error.CallBudgetExceeded;
                        const err_msg = @errorName(err);
                        sendFrame(host_sock, .failure, err_msg, deadline_ns) catch {};
                        self.session.reject();
                        _ = linux.kill(child_pid, .KILL);
                        var st: i32 = 0;
                        _ = linux.syscall4(.wait4, @intCast(child_pid), @intFromPtr(&st), 0, 0);
                        reaped = true;
                        self.drainDiagnostics(diag_read, nowNs() + 50_000_000);
                        const copy_len = @min(err_msg.len, self.diagnostic_buffer.len);
                        @memcpy(self.diagnostic_buffer[0..copy_len], err_msg[0..copy_len]);
                        self.diagnostic_len = copy_len;
                        return error.GuestRuntimeError;
                    };
                    self.session.reply(reply_json) catch return error.InterpreterProtocolError;
                    try sendFrame(host_sock, .tool_reply, reply_json, deadline_ns);
                },
                .finish_pending => {
                    finished_pending = true;
                },
            }
        }

        // Bounded drain: never hang if guest holds stderr open past deadline.
        self.drainDiagnostics(diag_read, deadline_ns);

        var status: i32 = 0;
        var wres = linux.syscall4(.wait4, @intCast(child_pid), @intFromPtr(&status), linux.W.NOHANG, 0);
        if (wres == 0) {
            // Give the exiting guest until deadline_ns to finish exit_group(0), then kill.
            while (nowNs() < deadline_ns) {
                wres = linux.syscall4(.wait4, @intCast(child_pid), @intFromPtr(&status), linux.W.NOHANG, 0);
                if (wres != 0) break;
                var ts = linux.timespec{ .sec = 0, .nsec = 1_000_000 };
                _ = linux.syscall2(.nanosleep, @intFromPtr(&ts), 0);
            }
            if (wres == 0) {
                _ = linux.kill(child_pid, .KILL);
                wres = linux.syscall4(.wait4, @intCast(child_pid), @intFromPtr(&status), 0, 0);
                reaped = true;
                self.session.reject();
                return error.InterpreterTimeout;
            }
        }
        reaped = true;
        if (wres != @as(usize, @intCast(child_pid))) return error.InterpreterProcessFailed;
        const exited_ok = (status & 0x7f) == 0 and ((status >> 8) & 0xff) == 0;
        if (!exited_ok) {
            self.session.reject();
            return error.GuestRuntimeError;
        }
        const published = self.session.joined(true) catch return error.GuestRuntimeError;
        return try arena.dupe(u8, published);
    }

    fn drainDiagnostics(self: *ZigInterpreter, fd: i32, deadline_ns: u64) void {
        const linux = std.os.linux;
        while (self.diagnostic_len < self.diagnostic_buffer.len) {
            waitFd(fd, 0x0001, deadline_ns) catch break;
            const avail = self.diagnostic_buffer.len - self.diagnostic_len;
            const n = linux.read(fd, self.diagnostic_buffer[self.diagnostic_len..].ptr, avail);
            if (n == 0 or n > avail) break;
            self.diagnostic_len += n;
        }
    }

    fn startVtable(ptr: *anyopaque) ci.CodeInterpreterError!void {
        const self: *ZigInterpreter = @ptrCast(@alignCast(ptr));
        return self.start();
    }

    fn executeVtable(
        ptr: *anyopaque,
        arena: Allocator,
        code: []const u8,
        variables: *const Record,
        sandbox_session: ?*ci.SandboxSession,
    ) ci.CodeInterpreterError!ci.ExecuteResult {
        const self: *ZigInterpreter = @ptrCast(@alignCast(ptr));
        return self.execute(arena, code, variables, sandbox_session);
    }

    fn shutdownVtable(ptr: *anyopaque) void {
        const self: *ZigInterpreter = @ptrCast(@alignCast(ptr));
        self.shutdown();
    }
};

/// Bounded-concurrency factory that allocates each `ZigInterpreter` via
/// `page_allocator` on checkout and frees it on `shutdown`, avoiding both
/// multi-MiB arena retention and concurrent slot-reuse races.
pub const ZigInterpreterFactory = struct {
    pub const slots_max: usize = 8;

    const Lease = struct {
        owner: *ZigInterpreterFactory,
        interp: ZigInterpreter,
    };

    io: std.Io,
    options: Options,
    active_count: std.atomic.Value(usize) = .init(0),

    pub fn initInPlace(self: *ZigInterpreterFactory, io: std.Io, options: Options) void {
        self.io = io;
        self.options = options;
        self.active_count = .init(0);
    }

    pub fn factory(self: *ZigInterpreterFactory) ci.Factory {
        return .{
            .ptr = self,
            .create_fn = create,
            .execution_instructions_text = execution_instructions,
        };
    }

    fn create(ptr: *anyopaque) ci.CodeInterpreterError!ci.CodeInterpreter {
        const self: *ZigInterpreterFactory = @ptrCast(@alignCast(ptr));
        if (builtin.os.tag != .linux or target_triple == null) return error.UnsupportedPlatform;
        // Atomically reserve a concurrency slot up to slots_max.
        var cur = self.active_count.load(.acquire);
        while (true) {
            if (cur >= slots_max) return error.InterpreterSetupFailed;
            if (self.active_count.cmpxchgWeak(cur, cur + 1, .acq_rel, .acquire)) |updated| {
                cur = updated;
            } else {
                break;
            }
        }
        const lease = std.heap.page_allocator.create(Lease) catch {
            _ = self.active_count.fetchSub(1, .release);
            return error.OutOfMemory;
        };
        lease.owner = self;
        lease.interp.initInPlace(self.io, self.options);
        lease.interp.on_shutdown = releaseLease;
        return lease.interp.codeInterpreter();
    }

    fn releaseLease(interp: *ZigInterpreter) void {
        const lease: *Lease = @fieldParentPtr("interp", interp);
        const owner = lease.owner;
        std.heap.page_allocator.destroy(lease);
        _ = owner.active_count.fetchSub(1, .release);
    }
};

fn stripZigFence(raw: []const u8) []const u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (!std.mem.startsWith(u8, trimmed, "```")) return trimmed;
    const after_open = std.mem.indexOfScalar(u8, trimmed, '\n') orelse return trimmed;
    const body = trimmed[after_open + 1 ..];
    if (std.mem.lastIndexOf(u8, body, "```")) |close_idx| {
        return std.mem.trim(u8, body[0..close_idx], " \t\r\n");
    }
    return std.mem.trim(u8, body, " \t\r\n");
}

fn nowNs() u64 {
    const linux = std.os.linux;
    var ts: linux.timespec = .{ .sec = 0, .nsec = 0 };
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn waitFd(fd: i32, events: i16, deadline_ns: u64) ZigInterpreter.RunError!void {
    const linux = std.os.linux;
    const PollFd = extern struct { fd: i32, events: i16, revents: i16 };
    while (true) {
        const now = nowNs();
        if (now >= deadline_ns) return error.InterpreterTimeout;
        const rem_ns = @min(deadline_ns - now, @as(u64, 60_000_000_000));
        var ts: linux.timespec = .{
            .sec = @intCast(rem_ns / 1_000_000_000),
            .nsec = @intCast(rem_ns % 1_000_000_000),
        };
        var pfd = [1]PollFd{.{ .fd = fd, .events = events, .revents = 0 }};
        const res = linux.syscall5(.ppoll, @intFromPtr(&pfd), 1, @intFromPtr(&ts), 0, 0);
        if (res == 0) return error.InterpreterTimeout;
        if (res > 1) {
            if (res == 0 -% @as(usize, @backingInt(linux.E.INTR))) continue;
            return error.InterpreterProtocolError;
        }
        return;
    }
}

fn sendFrame(fd: i32, kind: protocol.Kind, payload: []const u8, deadline_ns: u64) ZigInterpreter.RunError!void {
    const header = (protocol.Header{
        .kind = kind,
        .payload_bytes = @intCast(payload.len),
    }).encode() catch return error.InterpreterProtocolError;
    try writeAllDeadline(fd, &header, deadline_ns);
    if (payload.len > 0) try writeAllDeadline(fd, payload, deadline_ns);
}

fn readHeader(fd: i32, deadline_ns: u64) ZigInterpreter.RunError!protocol.Header {
    var bytes: [protocol.header_bytes]u8 = undefined;
    try readAllDeadline(fd, &bytes, deadline_ns);
    return protocol.Header.decode(&bytes) catch error.InterpreterProtocolError;
}

fn readAllDeadline(fd: i32, dest: []u8, deadline_ns: u64) ZigInterpreter.RunError!void {
    const linux = std.os.linux;
    var offset: usize = 0;
    while (offset < dest.len) {
        try waitFd(fd, 0x001, deadline_ns); // POLLIN
        const n = linux.read(fd, dest[offset..].ptr, dest.len - offset);
        if (n == 0) return error.GuestRuntimeError;
        if (n > dest.len - offset) {
            if (n == 0 -% @as(usize, @backingInt(linux.E.INTR))) continue;
            return error.GuestRuntimeError;
        }
        offset += n;
    }
}

fn writeAllDeadline(fd: i32, src: []const u8, deadline_ns: u64) ZigInterpreter.RunError!void {
    const linux = std.os.linux;
    var offset: usize = 0;
    while (offset < src.len) {
        try waitFd(fd, 0x004, deadline_ns); // POLLOUT
        const n = linux.write(fd, src[offset..].ptr, src.len - offset);
        if (n == 0 or n > src.len - offset) {
            if (n == 0 -% @as(usize, @backingInt(linux.E.INTR))) continue;
            return error.GuestRuntimeError;
        }
        offset += n;
    }
}

test "ZigInterpreter compiles and executes multi-turn stateful Zig with history, host tool, sub-LM, and SUBMIT under seccomp" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const testing = std.testing;
    var arena_impl = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    const lm = @import("lm.zig");
    const predict = @import("predict.zig");
    const history_mod = @import("history.zig");

    var mock: lm.ScriptedLM = .{ .responses = &.{"sub-lm-ok"} };
    const AddTool = struct {
        fn call(_: *anyopaque, _: predict.Context, args: *const Record) anyerror!Value {
            const a = (args.get("a") orelse return error.InvalidArguments).integer;
            const b = (args.get("b") orelse return error.InvalidArguments).integer;
            return .{ .integer = a + b };
        }
    };
    var tag: u8 = 0;
    const tools = [_]ci.ToolBinding{.{
        .name = "add",
        .desc = "Add a and b",
        .context = &tag,
        .call = AddTool.call,
    }};

    var hist_msg: Record = .empty;
    try hist_msg.put(arena, "note", .{ .string = "prior-turn-marker" });
    const hist: history_mod.History = .{ .messages = &.{hist_msg} };

    var sandbox: ci.SandboxSession = .{
        .ctx = .{ .arena = arena, .lm = mock.lm() },
        .tools = &tools,
        .max_calls = 10,
        .history = &hist,
    };

    const interp = try arena.create(ZigInterpreter);
    interp.initInPlace(testing.io, .{});
    defer interp.shutdown();
    try interp.start();

    var vars: Record = .empty;
    try vars.put(arena, "x", .{ .integer = 10 });

    // Turn 1: call host tool, query sub-LM, query REPL history, print observation, persist state.
    const turn1_src =
        \\const guest = @import("guest");
        \\pub fn run(ctx: *guest.Context) !void {
        \\    const sum = try ctx.tool("add", "{\"a\":10,\"b\":32}");
        \\    const sub = try ctx.llmQuery("ping");
        \\    const h = try ctx.history();
        \\    const has_marker = guest.std.mem.indexOf(u8, h, "prior-turn-marker") != null;
        \\    try ctx.printFmt("sum={s} sub={s} hist={}", .{ sum, sub, has_marker });
        \\    try ctx.setState("{\"computed\":42}");
        \\}
    ;
    const r1 = try interp.execute(arena, turn1_src, &vars, &sandbox);
    switch (r1) {
        .text => |obs| {
            try testing.expect(std.mem.indexOf(u8, obs, "sum=42") != null);
            try testing.expect(std.mem.indexOf(u8, obs, "sub=\"sub-lm-ok\"") != null);
            try testing.expect(std.mem.indexOf(u8, obs, "hist=true") != null);
        },
        else => return error.TestUnexpectedResult,
    }

    // Turn 2: verify persistent state arrived in ctx.input() and call ctx.submit().
    const turn2_src =
        \\const guest = @import("guest");
        \\pub fn run(ctx: *guest.Context) !void {
        \\    const env = try ctx.input();
        \\    if (guest.std.mem.indexOf(u8, env, "\"computed\":42") == null) return error.MissingState;
        \\    try ctx.submit("{\"answer\":\"42\"}");
        \\}
    ;
    const r2 = try interp.execute(arena, turn2_src, &vars, &sandbox);
    switch (r2) {
        .final_output => |fin| {
            try testing.expect(fin.output == .object);
            try testing.expectEqualStrings("42", fin.output.object.get("answer").?.string);
        },
        else => return error.TestUnexpectedResult,
    }

    // Turn 3: syntax/compile error returns recoverable execution_error diagnostic.
    const bad_src =
        \\const guest = @import("guest");
        \\pub fn run(ctx: *guest.Context) !void {
        \\    _ = ctx;
        \\    const broken: i32 = "not-an-int";
        \\    _ = broken;
        \\}
    ;
    const r3 = try interp.execute(arena, bad_src, &vars, &sandbox);
    switch (r3) {
        .execution_error => |diag| try testing.expect(diag.len > 0),
        else => return error.TestUnexpectedResult,
    }
    try testing.expect(interp.total_compile_ns > 0);
    try testing.expect(interp.total_exec_ns > 0);
}

test "ZigInterpreter ctx.submitVar resolves persisted state lazily (FINAL_VAR parity) and rejects missing keys" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const testing = std.testing;
    var arena_impl = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    const interp = try arena.create(ZigInterpreter);
    interp.initInPlace(testing.io, .{});
    defer interp.shutdown();
    try interp.start();

    var vars: Record = .empty;

    // Turn 1: persist a variable in state.
    const t1 =
        \\const guest = @import("guest");
        \\pub fn run(ctx: *guest.Context) !void {
        \\    try ctx.setState("{\"big_result\":\"lazy-payload-42\"}");
        \\}
    ;
    _ = try interp.execute(arena, t1, &vars, null);

    // Turn 2: missing key returns recoverable execution_error diagnostic.
    const t2_missing =
        \\const guest = @import("guest");
        \\pub fn run(ctx: *guest.Context) !void {
        \\    try ctx.submitVar("answer", "does_not_exist");
        \\}
    ;
    const r_missing = try interp.execute(arena, t2_missing, &vars, null);
    switch (r_missing) {
        .execution_error => |diag| try testing.expect(std.mem.indexOf(u8, diag, "does_not_exist") != null),
        else => return error.TestUnexpectedResult,
    }

    // Turn 3: valid state key resolves lazily into final_output without copying through guest.
    const t3_ok =
        \\const guest = @import("guest");
        \\pub fn run(ctx: *guest.Context) !void {
        \\    try ctx.submitVar("answer", "big_result");
        \\}
    ;
    const r_ok = try interp.execute(arena, t3_ok, &vars, null);
    switch (r_ok) {
        .final_output => |fin| {
            try testing.expect(fin.output == .object);
            try testing.expectEqualStrings("lazy-payload-42", fin.output.object.get("answer").?.string);
        },
        else => return error.TestUnexpectedResult,
    }
}
