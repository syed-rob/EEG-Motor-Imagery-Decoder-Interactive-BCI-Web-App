"""An AI agent that audits the accuracy numbers.

The model decides what to check and in which order; the checks themselves are
the plain functions in audit.py. One turn of the loop:

  1. send the conversation so far and the list of tools to the model
  2. the model answers with tool calls, e.g. recompute_accuracy(7, "imagined")
  3. run them here, on this computer, and add the results to the conversation
  4. repeat until it hands in a report with submit_report

The model never gets the final say on a number. submit_report is refused if it
skips a subject, or if a verdict disagrees with what recompute_accuracy
measured, and the model is told why so it can fix the report. Only the tool
results (summary numbers) are sent to the model, never the EEG itself.
"""
import json

from eeg_bci import audit

MODEL = "claude-opus-5-6"
MAX_TURNS = 25   # safety stop, so a confused run can't go on (and cost) forever

SYSTEM = """\
You audit the published accuracy numbers of an EEG decoder that guesses left or right \
hand from one trial. Find out whether the published numbers hold up against the raw recordings.

- Recompute every subject and task you are asked about. Call tools in parallel where you can.
- If a number does not match, investigate before reporting: inspect the recordings, check the \
database, and say what most likely went wrong.
- Run the shuffle control on the highest published accuracy, and on anything else that looks \
suspicious. Accuracy well above 50% on scrambled labels would mean the test is leaking.
- Accuracy below 50% is not an error by itself; the question is whether it was reported correctly.
- Report only what the tools returned. Finish by calling submit_report with one finding per \
subject and task, in plain language a non-expert can follow."""


def _tool(name, description, properties):
    return {"name": name, "description": description, "strict": True,
            "input_schema": {"type": "object", "properties": properties,
                             "required": list(properties), "additionalProperties": False}}


_WHICH = {"subject": {"type": "integer", "description": "Subject number, e.g. 7 for S007."},
          "task": {"type": "string", "enum": ["real", "imagined"]}}

TOOLS = [
    _tool("recompute_accuracy",
          "Retrain and retest the decoder from the raw recordings of one subject and task, and "
          "compare with the numbers published in the README and the results CSV.", _WHICH),
    _tool("inspect_recordings",
          "Describe the raw EDF files of one subject and task: length, sampling rate, channel "
          "count, flat channels, and the number of left and right cues per run.", _WHICH),
    _tool("shuffle_control",
          "Scramble the left/right labels 20 times and measure accuracy, which should be about "
          "50%. Clearly higher means test answers leak into training.", _WHICH),
    _tool("check_database",
          "Check the SQLite history of one subject and task: do the stored true hands match the "
          "recordings, and does the accuracy computed in SQL match a fresh run?", _WHICH),
    _tool("submit_report", "Hand in the finished audit. Call this once, at the end.",
          {"summary": {"type": "string", "description": "Two to four sentences."},
           "findings": {"type": "array", "items": {
               "type": "object",
               "properties": {**_WHICH,
                              "verdict": {"type": "string", "enum": ["confirmed", "mismatch"]},
                              "explanation": {"type": "string"}},
               "required": ["subject", "task", "verdict", "explanation"],
               "additionalProperties": False}}}),
]

CHECKS = {name: getattr(audit, name) for name in
          ("recompute_accuracy", "inspect_recordings", "shuffle_control", "check_database")}


class AgentError(RuntimeError):
    """The agent stopped without an accepted report."""


def report_problems(report, targets, measured):
    """Reasons to refuse a report: gaps, or verdicts the measurements contradict."""
    verdicts = {(f["subject"], f["task"]): f["verdict"] for f in report["findings"]}
    problems = []
    for key in targets:
        name = f"S{key[0]:03d} {key[1]}"
        if key not in measured:
            problems.append(f"{name}: recompute_accuracy was never run")
        elif key not in verdicts:
            problems.append(f"{name}: no finding in the report")
        elif verdicts[key] != ("confirmed" if measured[key]["matches"] else "mismatch"):
            problems.append(f"{name}: reported '{verdicts[key]}' but recompute_accuracy "
                            f"returned matches={measured[key]['matches']}")
    problems += [f"S{s:03d} {t}: not part of this audit"
                 for s, t in verdicts if (s, t) not in targets]
    return problems


def run_agent(client, targets, model=MODEL, checks=CHECKS, max_turns=MAX_TURNS, log=print):
    """Let the model audit `targets`, a list of (subject, task).

    Returns {"report", "checks", "tool_calls", "input_tokens", "output_tokens"}, where
    checks is every tool result the model saw.
    Raises AgentError if no report passes the checks within max_turns.
    """
    targets = [tuple(t) for t in targets]
    listed = ", ".join(f"S{s:03d} {t}" for s, t in targets)
    messages = [{"role": "user", "content": f"Audit these subjects and tasks: {listed}."}]
    measured, checked, tool_calls = {}, [], 0
    tokens_in = tokens_out = 0

    for _ in range(max_turns):
        response = client.messages.create(
            model=model, max_tokens=16000, system=SYSTEM, tools=TOOLS, messages=messages,
            output_config={"effort": "medium"}, cache_control={"type": "ephemeral"})
        usage = response.usage
        tokens_in += (usage.input_tokens + (usage.cache_read_input_tokens or 0)
                      + (usage.cache_creation_input_tokens or 0))
        tokens_out += usage.output_tokens

        # The whole reply goes back into the conversation, unchanged.
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "end_turn":
            messages.append({"role": "user", "content": "Finish by calling submit_report."})
            continue
        if response.stop_reason != "tool_use":   # refusal, max_tokens, ...: don't run anything
            raise AgentError(f"the model stopped early ({response.stop_reason})")

        results, accepted = [], None
        for call in (b for b in response.content if b.type == "tool_use"):
            tool_calls += 1
            failed = False
            if call.name == "submit_report":
                problems = report_problems(call.input, targets, measured)
                failed = bool(problems)
                output = {"refused": problems} if failed else {"accepted": True}
                if not failed:
                    accepted = call.input
                log(f"  submit_report -> {'refused: ' + '; '.join(problems) if failed else 'accepted'}")
            else:
                try:
                    output = checks[call.name](call.input["subject"], call.input["task"])
                    checked.append({"tool": call.name, **output})
                    if call.name == "recompute_accuracy":
                        measured[call.input["subject"], call.input["task"]] = output
                except Exception as e:   # tell the model, so it can correct itself
                    output, failed = {"error": f"{type(e).__name__}: {e}"}, True
                log(f"  {call.name}({call.input.get('subject')}, {call.input.get('task')})"
                    f"{' failed' if failed else ''}")
            results.append({"type": "tool_result", "tool_use_id": call.id,
                            "content": json.dumps(output), "is_error": failed})
        if accepted is not None:
            return {"report": accepted, "checks": checked, "tool_calls": tool_calls,
                    "input_tokens": tokens_in, "output_tokens": tokens_out}
        messages.append({"role": "user", "content": results})

    raise AgentError(f"no accepted report after {max_turns} turns")
