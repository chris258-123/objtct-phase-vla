# Object-Addressed Progress Belief Plan

The implementation is split into independently testable commits:

1. Export and audit a strict sample-ID keyed progress sidecar from the 1330-episode adjudicated manifest.
2. Train an episode-aware recurrent progress belief with explicit reset and query ordering.
3. Couple role-addressed progress tokens to the frozen pi0.5 prior through a bounded residual adapter.
4. Add matched oracle, shuffled-address, bypass, and predicted-progress preflight gates.
5. Carry episode identity and progress telemetry through the rollout client and policy server.

The route stops if data mapping is not unique, offline progress/address gates fail, frozen-prior hashes change,
or targeted LIBERO-10 failures do not improve without regressions elsewhere.

## Recorded Out-Of-Scope Defect

The Phase-Token coverage rollout completed with baseline 35/40 and predicted 31/40. Its finalizer then failed
because it requested `phase_token_predicted_telemetry.jsonl` while the server wrote `telemetry.jsonl`. That filename
defect is intentionally not fixed in the progress-sidecar commit.
