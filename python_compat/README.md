# DSPy 3.5.1 Python compatibility

The optional Linux x86-64 and macOS arm64 builds install a Zig driver and a
relocatable directory. Zig owns the host calls and runs a supervisor for each
request. CPython runs the pinned DSPy controllers and optimizers. Deno runs
generated code in Pyodide. Keeping the controllers in DSPy preserves its prompt
construction, state, validation and optimizer behavior.

## Installation

From a clean checkout with Zig 0.17.0 and uv 0.13.13, run
`zig build -Dpython-compat=true test-python --summary all`. Supply
`--prefix /path/to/install` for another location. The build needs network
access. It uses managed CPython 3.11.17, DSPy 3.5.1, GEPA 0.1.4, Optuna 4.5.0,
Deno 2.9.9, Pyodide 0.29.4 and the dependencies in both locks. DSPy checks
downloaded guest wheels against Pyodide's package hashes. The build smoke
tests imports before publishing the directory.

CI packages the tested directory and driver as the
`dszig-python-linux-x86_64` and `dszig-python-macos-arm64` artifacts. Verify
the downloaded archive from a trusted CI run, then extract it into an empty
directory.

```sh
sha256sum -c dszig-python-linux-x86_64.tar.gz.sha256
tar -xzf dszig-python-linux-x86_64.tar.gz
(cd python-compat && sha256sum --check --quiet SHA256SUMS)
echo '{"kind":"interpreter","steps":[{"code":"import dspy; print(dspy.__version__)"}]}' |
  bin/dszig-python python-compat
```

Use a read-only install and a writable temporary directory. Each run copies
the Deno cache and snapshot into private temporary storage. DSPy can discard
a rejected snapshot and start from the guest zip. Use a versioned prefix
when switching a service to a new build.

## Request and callback contract

Import `dszig_python` and use [Client.run](../src/python_compat.zig) with
`PythonInterpreter`, `RLM`, `Flex` or `Pipeline`. The Zig tests in that file
show host LM accounting, explicit buffers and compile events. `runJson`
accepts the same request as a single JSON value. The CLI takes a bundle
path, optional timeout in seconds and optional RSS threshold in MiB.
Each message ends with a newline. The client sends a request, reads
`event<TAB>json`, replies with a JSON value per callback and stops on
`result` or `error`. CLI exit status alone cannot distinguish these two.

| Event | Host reply |
| --- | --- |
| lm | Text, an lm15 response or an LM error with error and message. The request names the task, sub or reflection role and includes both lm15 and OpenAI-style messages. |
| tool | Result for the supplied name and arguments. The application controls which tools exist and validates their inputs. |
| metric | A score or a record with score and feedback. Inputs include gold, prediction and available predictor or program traces. |
| history | Updated history with messages, or null for DSPy's default handling. |
| propose | A map of component names to replacement source for a GEPA code proposer. |

For recoverable exceptions, declare a tool with `"wrapped": true`. Reply
with `{"value": 42}` or `{"error": "ValueError", "message": "unknown ID"}`.
DSPy exposes the exception to guest code as a catchable RuntimeError.
Supported host errors are ValueError, TypeError, KeyError, LookupError,
PermissionError and TimeoutError. Other names map to RuntimeError.

The built-in `TextHost` supports one text completion per call. Its optional
usage tracker records the model's actual usage. Use a custom host for
multimodal requests, multiple completions or application-specific settings.
The host owns any provider credentials. A callback error cancels the worker.
The Zig client consumes GEPA batch start and score frames internally.
With callbacks configured, typed compile requests emit an outer compile
event and GEPA emits child compile events with metric evaluations beneath
them. The final stats include candidate parents and aggregate scores.

An interpreter request contains `steps` with code and optional variables.
Steps share state until a final submission. A module request contains a
signature and a list of input records. Every forward gets a new interpreter.
Responses include predictions, JSON state and optional optimizer stats.
Copy the borrowed state before reusing the client. Supply the original
signature, tools and state to restore the program. Specify `types` for field
schemas or `sandbox_types` for custom loaders, as in [cohort.py](cohort.py).
Treat the request configuration, tool declarations, saved state and bundle
as trusted application inputs. Model-generated actions and Flex source
execute inside the guest.

## Bounds

| Resource | Default and enforcement |
| --- | --- |
| Wire | 16 MiB per complete frame including delimiters, JSON nesting up to 512, subject to caller buffer capacity |
| Host | 1,024 callback or candidate starts per request, synchronous replies |
| Worker | 120 seconds, 2,048 MiB combined worker and descendant RSS sampled every 25 ms, 8 simultaneous interpreters |
| RLM | 20 iterations, 50 nested calls and 10,000 output characters |
| Flex | 100 predictor calls per forward |

The supervisor terminates the process group and reaps descendants on
completion, cancellation, timeout, excess RSS and parent death. RSS can
overshoot between samples. Set hard memory, CPU, process and disk quotas
at the deployment boundary. Bound concurrent requests and host I/O in the
application. The supervisor cannot interrupt a blocking host callback.
Deno uses frozen, cache-only dependencies. The worker has a fresh home
and a minimal environment. Guest imports are limited to the staged
standard library, DSPy and its dependencies, Pillow, NumPy, pandas,
PyArrow and sqlite3. Arbitrary CPython extensions, custom Deno grants,
pickled programs, replacement interpreter factories and external provider
SDKs fall outside this interface.

## Reproduce the comparisons

Run the following inside this directory after the default-prefix build.
Use a checkout of stanfordnlp/dspy at
`4e9db7a83e71e4c36315a2402ae7ffd0c6493404` for the source-based checks.
The external runners execute reviewed Python definitions from pinned
sources and require access to GitHub or the article sites.

```sh
ref=../../dspy-350
uv run --locked --no-build limits.py
uv run --locked --no-build check.py
uv run --locked --no-build --with pytest==9.2.0 interpreter.py "$ref"
uv run --locked --no-build docs.py "$ref"
uv run --locked --no-build --with pandas==2.3.3 --with pyarrow==22.0.0 --with faker==37.12.0 cohort.py "$ref"
uv run --locked --no-build --with beautifulsoup4==4.14.3 blogs.py
uv run --locked --no-build public.py
```

For a paid live replay, set `OPENAI_API_KEY` on the host and run
`uv run --locked --no-build live.py`. The default model is
`gpt-5.6-luna` on the Responses API, configurable with `DSZIG_LIVE_MODEL`.
This records responses in memory and reruns them against the other path.
The two manually skipped upstream RLM scenarios cover arithmetic and a
nested animal query. Flex covers arithmetic and GEPA reflection.

| Suite | What it compares |
| --- | --- |
| check | Direct DSPy against the Zig driver for serialized requests, predictions, history, state, limits, async behavior, isolation and errors. GEPA compares complete detailed results, scores and cross-loaded winners. |
| check optimizers | RLM with LabeledFewShot, BootstrapFewShot, BootstrapFewShotWithRandomSearch, COPRO, SIMBA and MIPROv2. Each uses a small deterministic training set. Supported options are listed in [compile_program](worker.py). |
| limits | Frame boundaries, malformed peers, invalid event order, interrupted callbacks and parent death. The main suite also exercises time and memory failures. |
| interpreter | Runs selected upstream tests against DSPy, then replays the recorded steps and normalized tool values through Zig. Python-only objects need serialization at the host boundary. |
| docs and cohort | API examples with scripted responses, screenshot and image crop pixels, tool fixtures, trace penalties and the seeded cohort tutorial with 250,918 events. |
| blogs | [CMPND](https://www.cmpnd.ai/blog/let-the-model-write-the-code.html) and [Pierre Kasparian](https://pierrekasparian.com/en/blog/article/dspy-flex-llm-program-optimization) baselines and penalties, CMPND decision code with fixtures for omitted helpers, and [Isaac Miller](https://blog.isaacmiller.dev/posts/rlm) log and tree snippets with syntax and name repairs. |
| public | 19 workloads from 13 repositories. [public.py](public.py) records exact source revisions, SHA-256 checks, selected definitions, fixture replacements and assertions. These cover local logic and signatures. Hosted sandboxes, production datasets, application backends and full repository suites require separate validation. |

The matrix marks these APIs partial. The comparisons cover a bounded
wire contract and selected workloads. Optimizer evaluation is serial.
The upstream DSPy suite measures the reference implementation separately.
