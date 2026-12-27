# DSZig

DSPy 3.5.1's programming model — signatures, modules, optimizers — as a
zero-dependency [Zig](https://ziglang.org/) library. Compile-time checked,
statically allocated, no Python runtime required. Behavior and outputs match
DSPy, proven by differential oracles replayed against real DSPy 3.5.1; the
interface shape is deliberately idiomatic typed Zig, not Python emulation.

If you are not using Zig, use [DSPy](https://dspy.ai/) itself.

## Install

Use the repository-pinned Zig 0.17.0 toolchain. From your Zig project,
check out the release using Git credentials with access to this repository:

```sh
git clone --depth 1 --branch 'v3.5.1+dszig.1' https://github.com/SamuelLHuber/dszig.git vendor/dszig
```

Add `.dszig = .{ .path = "vendor/dszig" },` to `.dependencies` in
`build.zig.zon`. In `build.zig`, import the dependency's `dszig` module:

```zig
const dep = b.dependency("dszig", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("dszig", dep.module("dszig"));
```

Releases are tagged `v<DSPy version>+dszig.<N>`: the version core is the DSPy
release DSZig targets, `+dszig.N` counts DSZig builds of it. Pin an exact tag;
released tags are immutable. Details: [docs/howto-install.md](docs/howto-install.md).

## Example

```zig
const dszig = @import("dszig");

const QA = dszig.Signature(struct {
    pub const instructions = "Answer questions with short factoid answers.";
    pub const Input = struct {
        context: []const []const u8,
        question: []const u8,
    };
    pub const Output = struct { answer: []const u8 };
    pub const descriptions = .{ .answer = "often between 1 and 5 words" };
});

// Allocator, LM, adapter, retriever and trace are caller-owned.
const ctx: dszig.Context = .{ .arena = arena, .lm = client.lm() };
const result = try (dszig.ChainOfThought(QA){}).forward(ctx, .{
    .context = &.{"Paris is the capital of France."},
    .question = "What is the capital of France?",
});
// result.answer is a string; result.reasoning is ?dszig.Reasoning.
```

Runnables: [`examples/rag.zig`](examples/rag.zig) (RAG),
[`examples/bootstrap.zig`](examples/bootstrap.zig) (few-shot optimization),
[`examples/self_improving.zig`](examples/self_improving.zig) (the production-shaped
self-improving service loop), and one `docs_*.zig` example per DSPy documentation
chapter. Concepts match the [DSPy documentation](https://dspy.ai/), exposed as Zig
types.

```sh
devenv shell
zig build rag
zig build bootstrap -- rag.json
zig build self_improving
```

Toolchain notes: the pinned compiler applies a Darwin-only standard-library fix
for interrupted TCP connects — use `devenv shell` on macOS. Python is reference
tooling for the verification harness, never a library runtime dependency;
`build.zig.zon` has `.dependencies = .{}`.

## Documentation

Organized by purpose, following [Diátaxis](https://diataxis.fr/):

**Tutorials** — learning-oriented, start here:
- The example above and the runnable `examples/docs_*.zig` series mirroring the
  DSPy docs chapter by chapter

**How-to guides** — task-oriented:
- [Install, versions and the release flow](docs/howto-install.md)
- [Interpreters: the Python compatibility bundle and the native Zig sandbox](docs/howto-interpreters.md)
- [Observability: OTLP traces, MLflow, Langfuse, Grafana](docs/howto-observability.md)
- [Running the verification suite yourself](docs/howto-verification.md)

**Reference** — information-oriented:
- [Feature map](docs/reference-feature-map.md) — every DSPy 3.5.1 API name and its
  DSZig status (also rendered as the interactive matrix on the
  [project site](https://samuellhuber.github.io/dszig/))
- [Implemented surfaces](docs/reference-surfaces.md) — exact behavior contracts per surface
- [Native surface behavior](docs/reference-native-surfaces.md) — LM bindings, training
  jobs, optimizers, callbacks, parallel composition
- [Compatibility limits](docs/reference-compatibility-limits.md) — everything that
  prevents a claim of total parity, stated precisely
- [Verification evidence log](docs/reference-verification-evidence.md) — the retained
  engineering evidence behind the correctness claims

**Explanation** — understanding-oriented:
- [Benchmark methodology and results](docs/explanation-benchmarks.md)
- The deliberate-design philosophy in [AGENTS.md](AGENTS.md): why some rows are
  partial by design, permanently — compile-time types instead of runtime metaclasses,
  explicit `Context` instead of global mutable settings. The behavior matches; the
  shape is deliberately Zig.

## Verification culture

You don't trust, you verify. Every compatibility claim carries executable evidence:
differential oracles against real DSPy 3.5.1, hosted-transcript recordings for
provider behavior, or live structural proofs. Vacuous tests are treated as bugs.
See [AGENTS.md](AGENTS.md) for the rules contributors work by.
