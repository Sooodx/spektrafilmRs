# Coding Standards

Review-time judgement standards for `spektrafilmRs`. Mechanical checks (`cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`, `cargo test --locked`) belong to `.githooks/check.sh` and CI, not here.

## 1. Seams and Domain Language

- Keep public seams (`SpatialRender`, `PreviewScheduler`, `DarkroomSession`, safe storage) strictly typed around domain requests and state, as defined in `docs/adr/0001`–`0004`.
- Test through the real seam ("interface as test surface"); keep strategy switches, intermediate negative buffers, and diagnostic hooks internal under `#[cfg(test)]`.
- Use the canonical terms from `GLOSSARY.md` in code, comments, and docs, replacing listed synonyms.

## 2. Single Source of Truth for Memory Budgets

- Compute scratch estimates, static admission, and runtime buffer capacities from one shared plan so they cannot drift apart.
- Model every simultaneously live allocation in a stage peak—including output buffers, expensive-source `fill` development, `retained`/sample caches, `f32 → f64` retry layouts, scheduling metadata, and merged union rasters.
- Keep existing budget ceilings intact; resolve overruns by shrinking or replanning the working set rather than raising limits or omitting live buffers.

## 3. Numerical Determinism and Bounded Caches

- Preserve existing floating-point accumulation order, reflection boundaries, sampling grids, and coordinate-addressed grain determinism (`Philox4x32-10`) during optimizations unless a physical or precision change is explicitly approved.
- Bind every cache to an explicit byte or slot quota and a complete invalidation key covering all affecting parameters; avoid unbounded or cross-request hidden state.

## 4. Error Classification, Cancellation, and Progress

- Keep static size refusals (`WindowTooLarge`) distinct from runtime, quota, I/O, and cancellation errors (`Cancelled`, `OutOfBudget`, `SourceIo`, `InvalidPlan`); propagate non-size errors directly instead of triggering geometry splits or strategy retries.
- Check cancellation promptly inside long loops, emit monotonic progress, and report completion (`1000`) only after work finishes without cancellation.

## 5. Test Stratification and Benchmark Guardrails

- Keep default non-ignored tests fast and deterministic: pass explicit fixed `memory_headroom` instead of relying on live host memory, and avoid allocating or rendering high-megapixel frames in default CI.
- Protect every `#[ignore]` benchmark's routing and admission invariants with a fast non-ignored planning regression that allocates no large pixel buffers.
