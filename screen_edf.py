"""Run:  python screen_edf.py data/h01.edf     (screens one recording from the command line; the dashboard does the same with an upload box)"""
import sys
from pathlib import Path
from src.predict import screen

if __name__ == "__main__":
    r = screen(Path(sys.argv[1]), progress=print)
    print(f"\n{r['n_windows']} windows, {r['n_clean']} clean, {len(r['picks'])} analysed ({r['window_sec']} s each)")
    print("features the models use:", r["features_used"])
    for m, v in r["verdicts"].items():
        print(f"  {m:30s} flags {v['flagged'] * 100:5.1f}% of windows -> {'YES' if v['yes'] else 'NO'}{'   <- best in leave-one-subject-out' if m == r['best_model'] else ''}")
    print(f"\nFINAL ANSWER ({r['best_model']}): schizophrenia pattern {'DETECTED' if r['answer'] else 'NOT detected'}  (research prototype, not a diagnosis)")
    if r["in_training"]:
        print("NOTE: this recording was one of the 28 the final model was trained on, so it is flagged far more confidently than a new person would be."
              "\n      The honest accuracy is the leave-one-subject-out table from stage 6.")
