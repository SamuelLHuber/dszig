# Install and release flow

Use the repository-pinned Zig 0.17.0 toolchain. From your Zig project,
check out the release using Git credentials with access to this repository:

```sh
git clone --depth 1 --branch 'v3.5.1+dszig.1' https://github.com/SamuelLHuber/dszig.git vendor/dszig
```

Add `.dszig = .{ .path = "vendor/dszig" },` to `.dependencies` in
`build.zig.zon`. For a shared project, vendor the checked-out files or pin
the same commit as a Git submodule.

In `build.zig`, import the dependency's `dszig` module:

```zig
const dep = b.dependency("dszig", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("dszig", dep.module("dszig"));
```

### Versions and releases

Releases are tagged `v<DSPy version>+dszig.<N>`, the way RKE2 and K3s track
Kubernetes: the version core is the DSPy release DSZig targets, and
`+dszig.N` counts DSZig builds of it, starting at 1 and restarting at 1 when
the DSPy target changes. Pin an exact tag because SemVer ignores build
metadata for precedence. Released tags are immutable; a fix is the next `N`.
`v3.5.0+dszig.1` was a pre-release cut before the release flow existed.

`tools/release/check_version.py` (run by CI) fails unless `build.zig.zon`,
`target_dspy` in `examples/live_suite.zig`, the DSPy pin in
`tools/dspy_reference/pyproject.toml` and `uv.lock`, and the install command
above name the same version. To release:

1. Bump `.version` in `build.zig.zon` and the install command, merge to main.
2. On an up-to-date, clean main run `dz-release` (`tools/release/cut.sh`). It
   checks that the tag is the next unreleased build, runs `zig fmt`, the
   ReleaseSafe and Debug tests, examples and simulations and the DSPy
   cross-check, then pushes the annotated tag.
3. The tag push runs `.github/workflows/release.yml`: it rechecks the scheme
   and that the tag is on main, reruns the full CI matrix, and publishes the
   GitHub release with a source archive and its SHA-256.

