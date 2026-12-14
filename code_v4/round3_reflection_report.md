# Round-3 Agent-Guided RSI Reflection Report

```markdown
## Cue
Postural-Adaptation/task6, Long-Horizon-Execution/task6, and Upper-Body-Manipulation/task6 exhibited low rescue hit-rates (>5000–17000 sim steps/rescues) and high early_step5_rewind_ratios (>0.7), indicating persistent instability or inefficiency in stance control, coordination, and foothold selection.

---

## Lesson
1. **Pre-Stall Rewind Timing**: Delaying rewind until near the end of the episode reduces wasted steps and improves recovery efficiency.
2. **SAM3 Visual Centering**: Aligning the agent’s visual reference point with the SAM3 landmark improves foothold localization and reduces missteps.
3. **Semantic Stance Adjustment**: Dynamically recalibrating squat/step poses (e.g., pivoting, weight shifts) stabilizes the base and enhances foothold selection during complex maneuvers.

---

## Evidence
- **Postural-Adaptation/task6**: Early rewinds (>0.7) correlate with frequent timeouts/falls; rewinding only after stabilization improves success rate to ~0.4 → 0.8.
- **Long-Horizon-Execution/task6**: Rewinding at episode end cuts sim steps/rescues from ~17k → ~4k, boosting success rate from ~0.4 → ~0.8.
- **Upper-Body-Manipulation/task6**: Rewinding at episode end reduces timeout rate from ~0.8 → ~0.3 and cuts sim steps/resc
