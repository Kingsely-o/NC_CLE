# Current-paper reproduction implementation plan

**Goal:** Update the paper-linked repository for the 103-day Singapore study and the supplied 100-city reproduction package.

**User scope correction (1 November 2026):** distribute code plus small example data only. Full event/frame tables must remain outside Git, including duplicate plotting/reference inputs. The earlier local full-input validation below is a historical record, not the distribution policy. Replace the just-uploaded full-data commit, preserve its local private backup, and retain repository visibility.

**Architecture:** Reuse the portable Singapore analysis modules with external full inputs and bundled small examples. Keep the independently fitted external-city analysis in `cle100_repro/`. Add current figure builders without changing scientific parameters or archived results.

**Constraints:** Preserve the current manuscript numbering (Singapore Fig.1–5; external cities Fig.6–7). Do not redistribute raw traffic observations. Do not equate independent city alphabets with shared-state or held-out-city validation. Keep existing repository visibility.

- [x] Validate locally with the Singapore derived state/feature/network tables, model-order evidence and numerical references; exclude conflicting historical summaries.
- [x] Add portable current figure sources, with explicit raw-input requirements for maps and footprint cards.
- [x] Fix Table 2 export to include strictly adjacent transitions, common-source estimates and permutation-adjusted estimates; test gaps and support boundaries.
- [x] Use all supplied external-city derived data privately; run the baseline and sensitivity analyses and make incomplete validation fail.
- [x] Run Python review, targeted tests, numerical comparisons and visual checks. Document any limits separately from successful checks.
- [x] Update the root README and figure/input map; inspect staged files, commit and push the verified change; confirm the remote revision.

**Verification focus:** Missing sensitivity outputs, frame-index gaps, inconsistent support rows, stale K-selection metadata, unprovided raw geometry and platform-dependent fonts.

**Validation outcome:** Analyses and targeted tests completed. Strict numerical/pixel acceptance retains the documented NB, undefined-value and font differences; see REPRODUCTION.md.

**Revised distribution checks:** Small, complete event examples replace all full
event/frame inputs, including plotting/reference duplicates. Full commands use
external paths with input-integrity checks; demos make no paper-reproduction
claim. Independent Python review and 63 targeted tests passed. The original
full-data commit must not be retained in the published main branch ancestry.
