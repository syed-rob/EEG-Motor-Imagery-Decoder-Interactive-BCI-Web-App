"""Create predictions.db and store one prediction for every recorded trial.

Usage:  .venv/bin/python scripts/build_database.py
        .venv/bin/python scripts/build_database.py --export

--export also saves the predictions to figures/baseline_predictions.csv, which
the app loads so visitors don't wait for training. Run it with an empty
database after changing the decoder.

Safe to run again: subjects that are already stored are skipped, and rounds
played in the app are never touched.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eeg_bci import history
from eeg_bci.loading import DATA_DIR


def main():
    subjects = sorted({int(p.name[1:4]) for p in DATA_DIR.glob("S*R*.edf")})
    with history.connect() as conn:
        added = history.fill_baseline(conn, subjects)
        print(f"{history.DB_PATH.name}: added {added} predictions; "
              f"stored now: {history.count_by_source(conn)}\n")
        if "--export" in sys.argv[1:]:
            history.export_baseline(conn)
        print(f"{'subject':9}{'task':10}{'correct':>9}{'accuracy':>10}")
        for r in history.accuracy_by_subject(conn):
            print(f"{r['subject']:9}{r['task']:10}{r['correct']:>5}/{r['predictions']}"
                  f"{r['accuracy']:>10.1%}")


if __name__ == "__main__":
    main()
