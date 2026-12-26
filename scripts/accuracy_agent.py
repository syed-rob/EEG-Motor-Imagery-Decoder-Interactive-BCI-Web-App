"""Check the published accuracy numbers against the raw EEG recordings.

Usage:
  .venv/bin/python scripts/accuracy_agent.py --no-ai     # fixed checks, free, offline
  .venv/bin/python scripts/accuracy_agent.py             # AI agent (paid Claude API)
  .venv/bin/python scripts/accuracy_agent.py --subjects 2 7

--no-ai recomputes every number, compares the database, and runs the shuffle
control on the highest accuracy. The agent has the same checks as tools, but
chooses what to look into and explains what it found (see eeg_bci/agent.py).
It needs `pip install -r requirements-agent.txt` and Claude API credentials.

Exits with 1 if any published number doesn't match, so it can run in CI.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eeg_bci import agent, audit, history


def fixed_checks(targets):
    """Run every check in order. Returns True if everything holds up."""
    ok = True
    claims, readme = audit.read_csv_claims(), audit.read_readme_claims()
    print(f"{'subject':9}{'task':10}{'published':>10}{'measured':>10}{'numbers':>10}{'database':>10}")
    for subject, task in targets:
        r = audit.recompute_accuracy(subject, task, claims, readme)
        db = audit.check_database(subject, task)
        published = f"{r['csv']['cv_mean']:.1%}" if r["csv"] else "missing"
        print(f"S{subject:03d}     {task:10}{published:>10}{r['measured']['cv_mean']:>10.1%}"
              f"{'ok' if r['matches'] else 'MISMATCH':>10}{'ok' if db['matches'] else 'MISMATCH':>10}")
        for p in r["problems"]:
            print(f"         {p}")
        ok = ok and r["matches"] and db["matches"]
    best = max(targets, key=lambda t: claims[t]["cv_mean"] if t in claims else 0)
    s = audit.shuffle_control(*best)
    print(f"\nShuffle control, S{best[0]:03d} {best[1]}: {s['mean_accuracy']:.1%} on scrambled "
          f"labels ({'ok' if s['passes'] else 'TOO HIGH, possible leak'}; expected about 50%)")
    return ok and s["passes"]


def ai_audit(targets, model):
    try:
        import anthropic
    except ImportError:
        sys.exit("The agent needs the Claude SDK: .venv/bin/pip install -r requirements-agent.txt\n"
                 "Or use --no-ai for the free, offline checks.")
    no_login = "No working Claude API credentials.\nUse --no-ai for the free, offline checks."
    try:
        result = agent.run_agent(anthropic.Anthropic(), targets, model=model)
    except agent.AgentError as e:
        sys.exit(f"Audit not finished: {e}")
    except anthropic.AuthenticationError:
        sys.exit(no_login)
    except TypeError as e:   # what the SDK raises when no credentials are set at all
        if "authentication" not in str(e):
            raise
        sys.exit(no_login)
    except anthropic.APIError as e:
        sys.exit(f"Claude API error: {e}")
    print(f"\n{result['report']['summary']}\n")
    for f in result["report"]["findings"]:
        print(f"S{f['subject']:03d} {f['task']:9} {f['verdict']:10} {f['explanation']}")
    print(f"\n{result['tool_calls']} tool calls, {result['input_tokens']} tokens in, "
          f"{result['output_tokens']} out.")
    # The exit code comes from the measurements, not from what the model wrote.
    return all(c.get("matches", True) and c.get("passes", True) for c in result["checks"])


def main():
    subjects = sorted({s for s, _ in audit.read_csv_claims()})
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-ai", action="store_true", help="fixed checks only: free and offline")
    parser.add_argument("--subjects", type=int, nargs="+", default=subjects, choices=subjects,
                        metavar="N", help="which subjects to audit (default: all)")
    parser.add_argument("--model", default=agent.MODEL)
    args = parser.parse_args()
    targets = [(s, t) for s in args.subjects for t in audit.TASKS]
    with history.connect() as conn:
        history.fill_baseline(conn, args.subjects)
    ok = fixed_checks(targets) if args.no_ai else ai_audit(targets, args.model)
    print("\nAll published numbers match the recordings." if ok else "\nProblems found.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
