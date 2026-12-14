# Screenshot and Demonstration Guide

## Capture genuine screenshots

The repository does not include synthetic screenshots. Start both local servers before capture.

1. Start backend on `127.0.0.1:8000`.
2. Start frontend on `127.0.0.1:8502`.
3. Open `http://127.0.0.1:8502` in a browser.
4. Set the browser viewport to at least 1440 × 900.
5. Save screenshots under `assets/screenshots/`:
   - `scanner.png`
   - `block-result.png`
   - `allow-result.png`
   - `review-result.png`
   - `model-analytics.png`
   - `research-findings.png`
   - `system-status.png`

Capture actual backend decisions. Do not modify thresholds or hardcode screenshot values. If a naturally occurring Allow, Review, or Block example is unavailable, state that clearly rather than fabricating it.

## 60–90 second demo sequence

1. 0–10 sec: state the project purpose and local-only scope.
2. 10–20 sec: show the Scanner tab.
3. 20–35 sec: enter an ordinary benign prompt and show the real result.
4. 35–50 sec: enter a suspicious instruction-override prompt and show the actual gateway reasons.
5. 50–65 sec: open Model Analytics and explain that figures are validation-only.
6. 65–75 sec: open Research Findings and show the external 81% over-blocking limitation.
7. 75–90 sec: open System Status/About and summarize that the system is fail-closed and not production-ready.
