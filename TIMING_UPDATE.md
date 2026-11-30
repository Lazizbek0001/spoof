# Single challenge and timed preparation

- Hold a neutral face for 3 continuous seconds; the next processed frame starts
  one random challenge. Network and inference latency can delay its display.
- End after 5 seconds without a usable face or new frames. Initial acquisition
  starts when the session is opened; no-face preparation avoids expensive models.
- The initial neutral pose is reused, so clients should honor `neutral_ready`
  on the legacy `liveness_passed` event. It now marks preparation completion;
  only `final.ok=true` means verification passed.
- Liveness collection spans preparation and challenge instead of blocking the
  prompt for two separate full windows. Identity must match for final approval.
- Head turns use a normalized rotation and an averaged neutral yaw baseline.
  Send original unmirrored images; mirror only the preview.
- Existing identity diagnostics and the local browser gateway are included.

## Deploy

Pull `codex/challenge-replay-protection` on the spoof host, install `requirements-cpu.txt` or `requirements-gpu.txt`
(they now include InsightFace + ONNX Runtime) for that host, then restart `spoof`.
Update the desktop or browser test client too; a custom frontend must handle
`preparation_remaining_seconds`, `no_face_remaining_seconds`, and `neutral_ready`.

## Validation

61 tests passed; 6 optional vision-model smoke tests skipped because the full
vision dependencies are absent. Byte-compilation and git diff whitespace checks
passed. Tests cover timing boundaries, no-frame timeout, missing-face inference skips,
single-challenge completion, opposite head turns, identity failures and replay.
Vision-model smoke tests require the full vision dependencies and are skipped
when they are absent. The Windows test host blocks Python socketpair loopback,
so async unit tests use an IOCP runner with timed wakeups in place of that pipe;
application code is unchanged by this test runner. Live cameras, deployed model
accuracy and GPU load were not tested here.
