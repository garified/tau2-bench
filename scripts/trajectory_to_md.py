#!/usr/bin/env python3
"""
Convert an agent LLM debug JSON into a readable .md trajectory file.

The debug JSON (from llm_debug/) contains the full agent context at the final turn:
system prompt, all messages, tool calls, tool results, and the final response.

Usage:
    python scripts/trajectory_to_md.py <debug_json_path> [--output <output.md>]

    # From a sim directory (auto-finds the agent debug JSON):
    python scripts/trajectory_to_md.py --sim-dir <path/to/sim_uuid/>

Examples:
    python scripts/trajectory_to_md.py data/simulations/.../llm_debug/..._agent_response_*.json
    python scripts/trajectory_to_md.py --sim-dir data/simulations/.../tasks/task_4/sim_xxx/
"""

import argparse
import json
import glob
import os
import sys


def format_content(content):
    """Normalize content field to a string."""
    if content is None:
        return ""
    if isinstance(content, list):
        return "\n".join(str(c) for c in content)
    return str(content)


def render_messages_to_md(messages, response, metadata=None):
    """Render the messages array + response into markdown."""
    lines = []

    lines.append("# Agent Trajectory")
    lines.append("")

    if metadata:
        lines.append("## Metadata")
        lines.append("")
        for k, v in metadata.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")

    for msg in messages:
        role = msg["role"]

        if role == "system":
            lines.append("---")
            lines.append("## System Prompt")
            lines.append("")
            lines.append(format_content(msg["content"]))
            lines.append("")

        elif role == "user":
            lines.append("---")
            lines.append("### User")
            lines.append("")
            lines.append(format_content(msg["content"]))
            lines.append("")

        elif role == "assistant":
            content = format_content(msg.get("content"))
            tool_calls = msg.get("tool_calls")

            if tool_calls:
                lines.append("---")
                lines.append("### Assistant → Tool Call")
                lines.append("")
                if content.strip():
                    lines.append(content)
                    lines.append("")
                for tc in tool_calls:
                    fn = tc.get("function", tc)
                    name = fn.get("name", tc.get("name", "?"))
                    args_raw = fn.get("arguments", "{}")
                    if isinstance(args_raw, str):
                        try:
                            args = json.loads(args_raw)
                            args_str = json.dumps(args, indent=2, ensure_ascii=False)
                        except json.JSONDecodeError:
                            args_str = args_raw
                    else:
                        args_str = json.dumps(args_raw, indent=2, ensure_ascii=False)
                    lines.append(f"```")
                    lines.append(f"{name}({args_str})")
                    lines.append(f"```")
                    lines.append("")
            else:
                lines.append("---")
                lines.append("### Assistant")
                lines.append("")
                lines.append(content)
                lines.append("")

        elif role == "tool":
            lines.append("---")
            lines.append("### Tool Result")
            lines.append("")
            raw = msg.get("content", "")
            try:
                parsed = json.loads(raw)
                lines.append("```json")
                lines.append(json.dumps(parsed, indent=2, ensure_ascii=False))
                lines.append("```")
            except (json.JSONDecodeError, TypeError):
                lines.append(f"```")
                lines.append(raw)
                lines.append(f"```")
            lines.append("")

    # Final response
    if response:
        lines.append("---")
        lines.append("## Final Agent Response")
        lines.append("")
        if response.get("content"):
            lines.append(format_content(response["content"]))
            lines.append("")
        if response.get("tool_calls"):
            for tc in response["tool_calls"]:
                fn = tc.get("function", tc)
                name = fn.get("name", tc.get("name", "?"))
                args_raw = fn.get("arguments", "{}")
                if isinstance(args_raw, str):
                    try:
                        args = json.loads(args_raw)
                        args_str = json.dumps(args, indent=2, ensure_ascii=False)
                    except json.JSONDecodeError:
                        args_str = args_raw
                else:
                    args_str = json.dumps(args_raw, indent=2, ensure_ascii=False)
                lines.append(f"```")
                lines.append(f"{name}({args_str})")
                lines.append(f"```")
                lines.append("")
        if response.get("usage"):
            u = response["usage"]
            lines.append(f"*Tokens: {u.get('prompt_tokens', '?')} prompt, {u.get('completion_tokens', '?')} completion*")
            lines.append("")

    return "\n".join(lines)


def find_results_json_and_task_id(sim_dir):
    """Auto-discover results.json and task_id from a sim directory path.

    Expected layout:
        <run_dir>/tasks/task_N/sim_<uuid>/   ← sim_dir
        <run_dir>/results.json               ← results file
    """
    task_dir = os.path.dirname(os.path.normpath(sim_dir))  # .../tasks/task_N
    task_dir_name = os.path.basename(task_dir)              # task_N

    task_id = None
    if task_dir_name.startswith("task_"):
        try:
            task_id = int(task_dir_name.split("_", 1)[1])
        except ValueError:
            pass

    tasks_dir = os.path.dirname(task_dir)   # .../tasks
    run_dir = os.path.dirname(tasks_dir)    # <run_dir>
    results_path = os.path.join(run_dir, "results.json")

    if os.path.exists(results_path):
        return results_path, task_id
    return None, task_id


def find_sim_entry(results_path, task_id):
    """Load results.json and return the simulation entry matching task_id.

    task_id is compared as a string since results.json uses string IDs.
    """
    task_id_str = str(task_id)
    with open(results_path) as f:
        results = json.load(f)
    for sim in results.get("simulations", []):
        if str(sim.get("task_id")) == task_id_str:
            return sim
    return None


def render_eval_results_to_md(sim_entry):
    """Render evaluation results from a simulation entry into markdown."""
    lines = []
    lines.append("---")
    lines.append("## Evaluation Results")
    lines.append("")

    ri = sim_entry.get("reward_info", {})

    # Overall reward
    reward = ri.get("reward", "N/A")
    lines.append(f"**Overall Reward: {reward}**")
    lines.append("")

    # Reward breakdown
    rb = ri.get("reward_breakdown", {})
    if rb:
        lines.append("### Reward Breakdown")
        lines.append("")
        lines.append("| Component | Score |")
        lines.append("|-----------|-------|")
        for k, v in rb.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")

    # DB check
    dbc = ri.get("db_check", {})
    if dbc:
        lines.append("### DB Check")
        lines.append("")
        match = dbc.get("db_match", "N/A")
        icon = "PASS" if match else "FAIL"
        lines.append(f"- **[{icon}]** DB Match: `{match}` (reward: {dbc.get('db_reward', 'N/A')})")
        lines.append("")

    # Action checks (tool calls the agent made)
    ac = ri.get("action_checks", [])
    if ac:
        lines.append("### Action Checks")
        lines.append("")
        lines.append(f"{len(ac)} tool calls recorded:")
        lines.append("")
        for i, a in enumerate(ac):
            action = a.get("action", {})
            name = action.get("name", "?")
            args = action.get("arguments", {})
            args_short = json.dumps(args, ensure_ascii=False)
            if len(args_short) > 120:
                args_short = args_short[:117] + "..."
            lines.append(f"{i+1}. `{name}({args_short})`")
        lines.append("")

    # NL assertions
    nl = ri.get("nl_assertions", [])
    if nl:
        lines.append("### NL Assertions")
        lines.append("")
        for n in nl:
            met = n.get("met", False)
            icon = "PASS" if met else "FAIL"
            lines.append(f"- **[{icon}]** {n.get('nl_assertion', '')}")
            just = n.get("justification", "")
            if just:
                lines.append(f"  > {just}")
            lines.append("")

    # Communicate checks
    cc = ri.get("communicate_checks")
    if cc:
        lines.append("### Communicate Checks")
        lines.append("")
        for c in cc:
            met = c.get("met", False)
            icon = "PASS" if met else "FAIL"
            lines.append(f"- **[{icon}]** Must communicate: `{c.get('info', '')}`")
            just = c.get("justification", "")
            if just:
                lines.append(f"  > {just}")
            lines.append("")

    # Simulation metadata
    lines.append("### Simulation Metadata")
    lines.append("")
    duration = sim_entry.get("duration")
    if isinstance(duration, (int, float)):
        lines.append(f"- **Duration**: {duration:.1f}s")
    else:
        lines.append(f"- **Duration**: {duration}")
    lines.append(f"- **Termination Reason**: {sim_entry.get('termination_reason', 'N/A')}")
    msgs = sim_entry.get("messages") or []
    lines.append(f"- **Messages**: {len(msgs)}")
    lines.append(f"- **Reward Basis**: {ri.get('reward_basis', 'N/A')}")
    lines.append("")

    return "\n".join(lines)


def find_agent_debug_json(sim_dir):
    """Find the agent_response debug JSON in a sim directory."""
    pattern = os.path.join(sim_dir, "llm_debug", "*_agent_response_*.json")
    matches = sorted(glob.glob(pattern))
    if not matches:
        print(f"No agent_response JSON found in {sim_dir}/llm_debug/", file=sys.stderr)
        sys.exit(1)
    # Return the latest one
    return matches[-1]


def main():
    parser = argparse.ArgumentParser(description="Convert agent LLM debug JSON to readable .md")
    parser.add_argument("json_path", nargs="?", help="Path to the agent debug JSON file")
    parser.add_argument("--sim-dir", help="Path to sim_<uuid> directory (auto-finds the JSON)")
    parser.add_argument("--output", "-o", help="Output .md file path (default: stdout)")
    parser.add_argument("--results-json", help="Path to results.json (auto-discovered from --sim-dir if omitted)")
    parser.add_argument("--task-id", type=int, help="Task ID for eval lookup (auto-discovered from --sim-dir if omitted)")
    parser.add_argument("--no-eval", action="store_true", help="Skip evaluation results even if available")
    args = parser.parse_args()

    if args.sim_dir:
        json_path = find_agent_debug_json(args.sim_dir)
    elif args.json_path:
        json_path = args.json_path
    else:
        parser.error("Provide either a JSON path or --sim-dir")

    with open(json_path) as f:
        data = json.load(f)

    messages = data["request"]["messages"]
    response = data["response"]
    metadata = {
        "Model": data["request"].get("model", "?"),
        "Timestamp": data.get("timestamp", "?"),
        "Call ID": data.get("call_id", "?"),
        "Temperature": data["request"].get("kwargs", {}).get("temperature", "?"),
    }

    md = render_messages_to_md(messages, response, metadata)

    # Append evaluation results
    if not args.no_eval:
        results_path = args.results_json
        task_id = args.task_id

        if not results_path and args.sim_dir:
            results_path, auto_task_id = find_results_json_and_task_id(args.sim_dir)
            if task_id is None:
                task_id = auto_task_id

        if results_path and task_id is not None:
            sim_entry = find_sim_entry(results_path, task_id)
            if sim_entry:
                md += "\n" + render_eval_results_to_md(sim_entry)
            else:
                print(f"Warning: No simulation found for task_id={task_id} in {results_path}", file=sys.stderr)
        elif not args.results_json and not args.sim_dir:
            pass  # No eval source provided, silently skip
        elif results_path is None:
            print(f"Warning: results.json not found near sim directory", file=sys.stderr)

    if args.output:
        with open(args.output, "w") as f:
            f.write(md)
        print(f"Saved to {args.output}")
    else:
        print(md)


if __name__ == "__main__":
    main()
