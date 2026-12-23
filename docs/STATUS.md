# Murmur status

As of 2026-12-22. The latest release is **v0.2.4** (2026-12-14, `main` at 9cd2fac). This page replaces the snapshot of
2026-11-20 (integration pass 8). Every line below was checked against the code, the catalog, the CI workflow or GitHub
Releases; what is not recorded anywhere is said so.

## 1. In plain words

Murmur is an Android dictation app for Android 14+ built for the Galaxy Z Fold7 (Snapdragon 8 Elite, SM8750). You tap a
floating bubble, speak, tap again; the speech is transcribed on the phone, optionally cleaned up by a local language
model (punctuation, filler words, names read from the screen), and inserted into the field you were in. There is a
model hub, History with audio playback and Retry, a Dashboard, Settings and onboarding.

**Not proven yet: an acceptance run on the Galaxy Z Fold7.** No run of `docs/DEVICE_CHECKLIST.md` (DC1-DC14) on the
Fold7 is recorded in the repository, in a release or in a report. The only phone run on record is the test build
`test-56e9d4b` (2026-11-21) on a streamed Galaxy S25 Ultra with a prerecorded clip and Samsung Keyboard (release notes
of that build); the real microphone, the bubble by hand and the Fold7's hinge and One UI behaviour were not part of it.

## 2. What ships

| Area | State | Where it is checked |
|---|---|---|
| Releases | Signed `murmur-vX.Y.Z-release.apk` on GitHub Releases. Every push to `main` builds the next patch version after the unit tests pass; tags `v*` release too | `.github/workflows/ci.yml` (`release-apk`), `gh release list` |
| NPU engines in the release APK | QNN runtime, Hexagon HTP skel, sherpa with QNN, llama.cpp ggml-hexagon, since v0.2.3; the licences were read (ADR-048, `THIRD_PARTY_NOTICES.md`) | `tools/e2e/check_apk_engines.sh --npu` in CI |
| App update | Settings → Update checks GitHub Releases (latest) and installs the APK; Obtainium works on the same releases | `app/.../wiring/GitHubAppUpdater.kt` |
| Cleanup models | Murmur Cleanup fine-tunes of Qwen3.5 2B (recommended pack), Qwen3.5 0.8B (light pack) and LFM3 1.7B, trained on dataset v2, Q4_0 GGUF, prompt `finetuned.v2`; public Hugging Face repo `satoshiNakomoroReal/murmur-cleanup`, pinned revision `7c4391f5…` (the v3.1 weights, revision `4dc1ff72…`, are no longer in the catalog: worse than v2 on real dictations) | catalog `2026-12-23.1` |
| Speech | Parakeet TDT 0.6B v3 by default (NPU artifact for SM8750, CPU otherwise); GigaAM v3 RNN-T when Russian is the only language; 11 more ASR models in the hub | catalog `defaults` |
| Screen reading | PP-OCRv6 tiny detector + PP-OCRv5 Cyrillic recogniser on the CPU; the NPU versions are hosted but off by default (question 19) | catalog |
| Output filter | None. The deterministic step around the cleanup model (`guard.v3.0`) only skips the model on silence or hesitation sounds, strips chat control strings and falls back to the transcript when the answer is empty or hit the token cap (ADR-095) | `prompts/guard.py`, `GuardPyPort.kt`, goldens |
| History and privacy | History keeps text, Opus audio and the context the cleanup saw, 7 days by default (ADR-094). Network: model downloads (Hugging Face, GitHub), the Update button, the opt-in dataset upload | ADR-094, D9 |
| Dataset upload | Opt-in per History entry ("Add to dataset"), daily upload to the owner's bucket; nothing leaves the phone until an upload key is entered in Settings → Dataset | `:data:dataset` |
| Model updates (next release) | When the catalog lists new weights for an installed model, Models shows "Update available"; nothing downloads until the user taps Update; the old files keep serving dictation until the new ones are verified and swapped in | `ModelUpdateTest`, ARCHITECTURE 8.3 / 8.5 |

## 3. Tests

- CI (`ci.yml`): native engines, `./gradlew testDebugUnitTest`, and an NPU release APK checked for every engine. The
  last run on `main` (9cd2fac, v0.2.4) passed.
- On the server: JVM unit tests per module, the Python suites (`prompts/tests`, `ml/eval/tests`, `ml/data/tests`) and
  the golden check `core/prompt/tools/make_goldens.py --check`.
- Emulator end to end (real CPU engines, both Fold7 AVDs): last recorded run 2026-11-20 (integration pass 8,
  `.cache/e2e-reports/` on the build server); no later emulator run is recorded.
- Phone: see section 1. Nothing about NPU speed, the real microphone, One UI or the hinge is measured on the Fold7 yet.

## 4. Open owner questions

All in `docs/OWNER_QUESTIONS.md`.

- **Publishing models trained on teacher output (question 16): unanswered.** The cleanup fine-tunes are trained on a
  synthetic set written by a teacher model whose terms for publishing such models are not confirmed. The fine-tunes
  are nevertheless downloadable today from the public repo above (since v0.2.0); the question stays open until the
  owner answers it.
- NPU screen reading and NPU GigaAM (question 19): off until DC4 on the phone.
- Smaller items without a blocker: questions 2-15, see the file.

## 5. ML

- Dataset v3.1 (4,768 rows, 74 % with real TTS → phone channel → ASR transcripts) and its ship gates:
  `docs/ml/TRAINING_RUNBOOK.md` section 6. The v3.1 phone-channel hardening code (`ml/data/harden_real_asr.py`) is in
  the repository and runs from a clean checkout (`ml/data/README.md`).
- The v3.1 fine-tunes passed their synthetic gates but lost to v2 on 55 real dictations, so the catalog went back to v2
  (catalog `2026-12-23.1`). A new model ships only if it beats the shipped one on real dictations.
- Evaluations score the model output only (no "guarded" view, ADR-095).

## 6. References

Decisions: `docs/DECISIONS.md` (ADR-001..095). Architecture: `docs/ARCHITECTURE.md`. Device steps:
`docs/DEVICE_CHECKLIST.md`. Questions: `docs/OWNER_QUESTIONS.md`.
