#!/usr/bin/env python3
"""
Run a single tau2-bench retail task programmatically.

Generates the full trajectory (USER ↔ AGENT ↔ ENV), evaluates it,
and prints the conversation + reward breakdown to stdout.

Usage:
    python -u scripts/run_single_retail_task.py --task-id 0
    python -u scripts/run_single_retail_task.py --task-id 5 --agent-llm "openrouter/qwen/qwen3-30b-a3b-instruct-2507"
    python -u scripts/run_single_retail_task.py --task-id 0 --output results.json
"""

import argparse
import json
import sys
from dotenv import load_dotenv

load_dotenv()

from tau2.data_model.simulation import TextRunConfig
from tau2.data_model.message import AssistantMessage, UserMessage, ToolMessage
from tau2.evaluator.evaluator import EvaluationType
from tau2.runner.build import build_text_orchestrator
from tau2.runner.helpers import get_tasks
from tau2.runner.simulation import run_simulation


DEFAULT_LLM = "openrouter/qwen/qwen3-30b-a3b-instruct-2507"


def format_message(msg) -> str:
    """Format a single message for display."""
    if isinstance(msg, UserMessage):
        text = msg.content or ""
        return f"[USER → AGENT]  {text}"
    elif isinstance(msg, AssistantMessage):
        if msg.tool_calls:
            lines = []
            for tc in msg.tool_calls:
                args_str = json.dumps(tc.arguments, ensure_ascii=False) if tc.arguments else ""
                lines.append(f"[AGENT → ENV]   {tc.name}({args_str})")
            if msg.content:
                lines.insert(0, f"[AGENT → USER]  {msg.content}")
            return "\n".join(lines)
        else:
            return f"[AGENT → USER]  {msg.content or ''}"
    elif isinstance(msg, ToolMessage):
        content = msg.content or ""
        # Truncate long tool outputs
        if len(content) > 300:
            content = content[:300] + "..."
        return f"[ENV → AGENT]   {content}"
    else:
        return f"[{type(msg).__name__}] {getattr(msg, 'content', '')}"


def format_reward_info(reward_info) -> str:
    """Format reward breakdown for display."""
    lines = [f"  Overall Reward: {reward_info.reward}"]

    if reward_info.db_check is not None:
        lines.append(f"  DB Check: {reward_info.db_check.reward}")

    if reward_info.action_checks:
        for ac in reward_info.action_checks:
            lines.append(f"  Action Check [{ac.action}]: {ac.reward} — {ac.reason}")

    if reward_info.communicate_checks:
        for cc in reward_info.communicate_checks:
            lines.append(f"  Communicate [{cc.query}]: {cc.reward}")

    if reward_info.nl_assertions:
        for nla in reward_info.nl_assertions:
            lines.append(f"  NL Assertion: {nla.reward} — {nla.assertion}")

    if reward_info.reward_basis:
        lines.append(f"  Reward Basis: {[r.value for r in reward_info.reward_basis]}")

    return "\n".join(lines)


def run_task(task_id: str, agent_llm: str, user_llm: str, seed: int = 300):
    """Run a single retail task and return the SimulationRun."""

    # Load the specific task
    tasks = get_tasks("retail", task_split_name=None)  # Load all, filter by ID
    task = None
    for t in tasks:
        if t.id == task_id:
            task = t
            break
    if task is None:
        print(f"ERROR: Task ID '{task_id}' not found. Available IDs: {[t.id for t in tasks]}")
        sys.exit(1)

    print(f"{'='*70}")
    print(f"Task ID: {task_id}")
    print(f"Agent LLM: {agent_llm}")
    print(f"User LLM: {user_llm}")
    print(f"Scenario: {task.user_scenario}")
    print(f"{'='*70}\n")

    # Build config
    config = TextRunConfig(
        domain="retail",
        llm_agent=agent_llm,
        llm_args_agent={"temperature": 0.0},
        llm_user=user_llm,
        llm_args_user={"temperature": 0.0},
        seed=seed,
    )

    # Build orchestrator and run
    orchestrator = build_text_orchestrator(config, task, seed=seed)
    simulation = run_simulation(
        orchestrator,
        evaluation_type=EvaluationType.ALL_WITH_NL_ASSERTIONS,
    )

    return simulation


def main():
    parser = argparse.ArgumentParser(description="Run a single tau2-bench retail task")
    parser.add_argument("--task-id", type=str, required=True, help="Task ID to run")
    parser.add_argument("--agent-llm", type=str, default=DEFAULT_LLM, help="Agent LLM model")
    parser.add_argument("--user-llm", type=str, default=DEFAULT_LLM, help="User simulator LLM model")
    parser.add_argument("--seed", type=int, default=300, help="Random seed")
    parser.add_argument("--output", type=str, default=None, help="Save full result JSON to file")
    args = parser.parse_args()

    simulation = run_task(args.task_id, args.agent_llm, args.user_llm, args.seed)

    # Print trajectory
    print("TRAJECTORY")
    print("=" * 70)
    if simulation.messages:
        for i, msg in enumerate(simulation.messages):
            print(format_message(msg))
    print()

    # Print termination info
    print(f"Termination: {simulation.termination_reason.value}")
    print(f"Duration: {simulation.duration:.1f}s")
    print(f"Agent cost: ${simulation.agent_cost or 0:.4f}")
    print(f"User cost: ${simulation.user_cost or 0:.4f}")
    print()

    # Print evaluation
    print("EVALUATION")
    print("=" * 70)
    if simulation.reward_info:
        print(format_reward_info(simulation.reward_info))
    else:
        print("  No reward info available")
    print()

    # Optionally save full JSON
    if args.output:
        with open(args.output, "w") as f:
            json.dump(simulation.model_dump(mode="json"), f, indent=2, ensure_ascii=False)
        print(f"Full result saved to: {args.output}")


if __name__ == "__main__":
    main()
