# Developing

Pebble contains two agent libraries, a CLI library, examples, and one binary.
`crates/pebble-agent` is the provider-neutral agent loop.
`crates/pebble-coding-agent` is the coding-agent layer and owns the example.
`crates/pebble-cli-core` owns the command-line application.
`crates/pebble-cli` parses arguments for the `pebble` command. Most
coding-agent work is a change to
`crates/pebble-coding-agent/src/`, its unit tests beside it, and the contract
tests in `crates/pebble-coding-agent/tests/`. Generic turn-loop work belongs
in `crates/pebble-agent/src/`.

The CLI's private `interactive` modules own terminal input and output, prompt
editing, session files, questions, and approvals. The normal-screen renderer
uses Crossterm and Termimad. Terminal and storage concerns stay in the CLI.
Run it with `cargo run --locked -p pebble-cli`.

The private `application`, `settings`, `credentials`, and `storage` modules
provide common configuration for the TUI, `exec`, and auth commands. Login
input uses a separate `secret_input` buffer with no history. The CLI layers
optional `models.toml` over the upstream catalog and supplies an application-owned
`CredentialProvider`. These concerns stay outside the agent libraries.

## Setup

Pebble is a library crate. Its unfrozen Git dependencies use exactly
`branch = "main"`; a different ref is a different Cargo source and can make an
application link two copies. During the sandbox API migration, every
`sandbox-driver` dependency instead uses the exact v2.3 revision
`2eb27bb8fd9bfbfb5f49bce8be419fe0eb1aa2c7` in `Cargo.toml`, shared with Petri and
Fabro. A library's lockfile does not constrain downstream consumers. Keep this
manifest pin and the nightly guard until all three migrate together.

Pick up changes to the unfrozen dependencies with
`cargo update -p <crate>` and commit `Cargo.lock`; an application's own
`Cargo.lock` decides what it ships. If you change an API another Lithos
repository uses, fix that repository promptly. Do not use a `[patch]` section.
The repositories are public, so Cargo fetches them over HTTPS with no
credentials.

Install [Mise](https://mise.jdx.dev/), then install the locked tools and prepare
the pinned Rust Style Guide:

```sh
mise trust
mise install --locked --jobs=1
mise run setup
```

## Common tasks

| Command | Purpose |
| --- | --- |
| `mise run dev` | Run the coding-agent example against a live provider |
| `mise run exec -- <PROMPT>` | Run `pebble exec` against a live provider |
| `mise run fmt` | Format Rust code |
| `mise run fmt:check` | Check formatting without changing files |
| `mise run lint` | Run Clippy with warnings denied |
| `mise run test` | Run the test suite |
| `mise run test:doc` | Run the documentation tests |
| `mise run doc` | Build the API documentation with warnings denied |
| `mise run check` | Run the routine verification gate |
| `mise run check:nightly` | Run the extended verification gate |

Run `mise run check` before pushing to `main` or opening a pull request.

## Running the example

`crates/pebble-coding-agent/examples/coding_agent.rs` runs a real coding agent.
It builds a client, works in a new directory under the system temporary
directory, steers one prompt, interrupts another, and prints what the agent
used. It calls a live provider.

```sh
# The default model, claude-sonnet-5.
mise run dev

# Any selector the built-in catalog knows.
cargo run --locked -p pebble-coding-agent --example coding_agent -- gpt-5.6
```

It needs a key for whichever provider the model resolves to, in the variable
lithos-llm reads for that provider: `ANTHROPIC_API_KEY` for the default model,
`OPENAI_API_KEY`, `GEMINI_API_KEY`, and so on. Credentials are resolved per
call, so a missing key fails the first model call rather than the build.

The example prints the directory it worked in and leaves it behind, so the
files the model wrote can be read afterwards. Nothing removes them; they are
under the system temporary directory.

## Running the tests

```sh
# Every test, through Nextest.
mise run test

# The documentation tests, including README and embedding-guide examples.
mise run test:doc

# Just the end-to-end suite.
cargo nextest run --locked -p pebble-coding-agent --all-features --test e2e
```

Unit tests live beside the code they cover. `tests/` holds the contract tests:
the serialized event stream and record format (`event_contract.rs`,
`record_contract.rs`), message conversion, tool dispatch, the event pipeline,
and `e2e.rs` — the example's own flow, driven through the scripted provider
and a real temporary directory, so it needs no credentials and no network.

Tests that reach `pebble_coding_agent::test_support` need the `test-util`
feature, the search providers in `pebble_coding_agent::search::providers`
need `search-providers` along with their tests, and the sandbox-driver
adapter in `pebble_coding_agent::sandbox_driver` needs `sandbox-driver` (its
tests run over the driver's Host provider in a temporary directory), which is
why the test tasks pass `--all-features`. The provider tests answer each search from a fake engine
served by axum in the test process, so they need no key and no network.

The `pebble` binary is tested with `trycmd`: each case under
`crates/pebble-cli/tests/cmd/` names the arguments, the expected output on
each stream, and the exit status. A case that runs a prompt talks to
[twin-openai](https://github.com/lithoscomputer/twins), a deterministic
OpenAI-compatible server the harness starts in the test process on an
ephemeral port and hands to the binary through `PEBBLE_<PROVIDER>_BASE_URL`.
The real codec and transport run; only the far end is scripted. Each case's
API key, `OPENAI_API_KEY`, `MOONSHOT_API_KEY`, or `VENICE_API_KEY`, names its
scenario namespace
in `tests/cmd/scenarios.json`, and its working directory is a sandbox copy of
its `.in/` directory. A subagent's id is random, so a scripted parent waits
with no `agent_id`, which waits for every child, and fixtures elide the id
with `[..]`. Run
`TRYCMD=overwrite mise run test` to accept changed output after reviewing it,
and `TRYCMD=dump` to write actual output to a `dump/` directory instead.

`crates/pebble-cli/tests/tui.rs` drives the actual interactive binary through a
pseudoterminal on Unix. A small VTE-based terminal emulator checks normal
scrollback, cursor placement, bracketed paste, resize, and terminal-mode
restoration. The same deterministic provider covers saved sessions,
cancellation, and approvals. Run it with
`cargo nextest run --locked -p pebble-cli --test tui`.

`tests/configuration.rs` checks saved credentials, environment precedence,
custom catalog entries, and concurrent auth commands through the real binary.
CLI and terminal tests set an isolated `PEBBLE_HOME`. Terminal tests also check
masked login, credential setup on resume, and that keys never appear in terminal
output, the session journal, or exports.

## Rust policy

This project follows the pinned Brynary Rust Style Guide. Run
`mise run setup`, then read `.ai/style-guides/rust-style-guide/SKILL.md` before
changing Rust code, configuration, project structure, or tests.

The project uses Rust 2024 and declares Rust 1.88 as its minimum supported
version. Mise pins the development compiler and the nightly formatter.

## Continuous integration

Routine checks run for pull requests and pushes to `main`. Extended checks run
each night. Both workflows test these native platforms:

- macOS arm64;
- Linux x86_64;
- Linux arm64.

The workflows check out only this repository. `lithos-llm` is public, so the
dependency fetch needs no credentials.

## Cargo.lock policy

Every version in `Cargo.lock` matches the version in the `lithos-llm`
lockfile. Pebble builds `lithos-llm` from source, so the two projects must
agree. Pin new dependencies to the version that the `lithos-llm` or `fabro`
lockfile already contains, and use `cargo update --precise` to keep the
versions aligned. `cargo update -p <crate>` on a git dependency can also
re-resolve unrelated entries; check `git diff Cargo.lock` and move any strays
back with `--precise`.

The rule covers every entry in the lockfile, not only the packages this
project builds today. Cargo records the optional dependencies of a dependency
even when no feature enables them, and enabling that feature later would build
whatever version the lockfile named. A dependency that drags in entries no
`lithos-llm` version covers is the wrong dependency.

Test tooling follows the same rule. `trycmd` and `twin-openai` are
dev-dependencies of `lithos-llm` too, so pebble's lockfile takes their
entries from there. When one of them needs to move, move it in `lithos-llm`
first, then update it here. The `twin-openai` commit in this lockfile may
run ahead of `lithos-llm`'s while a twin feature pebble needs is still landing;
the crate version stays the same and the two commits meet at the next update.

## Releases

The workspace packages have publication disabled and no release pipeline.
Library consumers depend on the repository directly. CLI users install from
Git with the command in [README.md](README.md#use-it-from-the-command-line).
