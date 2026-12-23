# DSZig agent guide

## What this project is

DSZig brings the DSPy 3.5.0 programming model to Zig: a systems language
that is fast, statically allocated, compile-time typed, TigerStyle, and has
C FFI. It is a **port of the programming system, not a Python emulation
layer** — with one deliberate exception, below.

## The deliberate-design rule (read before changing anything)

Some compatibility-matrix rows are **partial by design, permanently**. That
is the point of the project, not a gap:

- **Compile-time signatures, not runtime metaclasses.** `Signature`,
  `InputField`, `OutputField`, `make_signature`, `ensure_signature`,
  `SignatureMeta`, `experimental.Choice/Noul/Score`, `infer_prefix` — in
  DSPy these are runtime-mutable Python objects; in DSZig they are static
  Zig types checked at compile time. Dynamic runtime signature mutation is
  a Python feature we intentionally do not reproduce.
- **Explicit `Context`, not global mutable settings.** `configure`,
  `settings`, `context` — there is no ambient singleton. All state is
  passed explicitly. This is TigerStyle, and it is why DSZig programs are
  predictable under concurrency.
- **Typed structs with a `forward` method, not `BaseModule`/`Module`/`BaseLM`
  subclassing.** Programs are plain types; the LM is a vtable.
- **No LiteLLM.** Zero dependencies means provider integrations are native
  Zig; `enable/disable_litellm_logging` are vacuous no-ops by design.

Do not "fix" these rows toward Python-style runtime dynamism. The contract
with users is: **behavior and outputs match DSPy; the interface shape is
idiomatic typed Zig.** When a behavior can be made identical without
violating the above, that is a real gap — close it (see the matrix for
`warning` texts that describe behavioral, not structural, limitations).

## The one deliberate exception

The opt-in python-compat bundle (`zig build -Dpython-compat=true`) runs real
DSPy 3.5.0 in a supervised, sandboxed process for users who need byte-exact
drop-in behavior for RLM/Flex/GEPA-style interpreter features. It is
strictly opt-in, Linux/macOS, and proves parity through the differential
gate (`python_compat/check.py`). The zero-dependency core never depends on
it. The native zero-dependency `ZigInterpreter` path (seccomp-bpf) is the
TigerStyle alternative; both are documented side by side in the matrix.

## Verification culture

- You don't trust, you verify. Claims need executable evidence: differential
  oracles against real DSPy 3.5.0, hosted-transcript recordings for provider
  behavior, or live structural proofs.
- Vacuous tests are worse than no tests. A test that cannot fail is a bug.
  Watch for canned responses that make both sides trivially equal.
- Benchmark-proven, never speculative: performance claims need measurements
  in the PR, reproducible by the reader.
- Oracles must be validated against real DSPy primitives, not just
  self-consistent — a self-consistent oracle can bake in a wrong assumption.
- After editing `python_compat/*.py`, rebuild the bundle
  (`zig build -Dpython-compat=true python-compat`) before `check.py` output
  means anything.
- `zig fmt` before pushing. Run pre-commit hooks.

## TigerStyle in practice

- Static allocation: memory is budgeted at startup (see `ArenaPool`, the
  python-compat `Pool`); exhaustion is an explicit error, never silent
  growth.
- Bounded everything: iteration counts, frame sizes, callback counts,
  output sizes all carry explicit limits.
- Errors are explicit error sets; no silent swallowing.
- Minimal dependencies — currently zero. Do not add one without user
  sign-off.
