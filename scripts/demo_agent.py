"""Demo script running 5 sample questions + 1 forced-fallback question through InventoryAgent."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent import InventoryAgent

QUESTIONS = [
    "Which products might run out of stock?",
    "How much should I reorder for FOODS_1_018?",
    "What if demand increases by 20% for FOODS_2_019 and the supplier is 3 days late?",
    "Which products have excess inventory and what discounts could help?",
    "Show the demand forecast for FOODS_2_197 for the next 14 days.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run InventoryAgent demo.")
    parser.add_argument(
        "--max-loops-1",
        action="store_true",
        help="Also run one demo question with AGENT_MAX_TOOL_LOOPS=1.",
    )
    args = parser.parse_args()

    agent = InventoryAgent()
    for idx, q in enumerate(QUESTIONS, start=1):
        agent.history.clear()
        res = agent.chat(q)
        print(f"=== Q{idx}: {q} ===")
        print(f"Tools called : {[t['name'] for t in res.tools_called]}")
        print(f"Termination  : {res.termination_reason} ({res.loops_used}/{res.max_loops} loops)")
        print(f"Used fallback: {res.used_fallback} (error={res.error})")
        print(f"Answer:\n{res.answer_text}\n")

    # Forced fallback demonstration
    fb_q = "How much should I reorder for FOODS_1_018?"
    fb_res = agent.chat(fb_q, force_fallback=True)
    print(f"=== FORCED FALLBACK: {fb_q} ===")
    print(f"Tools called : {[t['name'] for t in fb_res.tools_called]}")
    print(f"Termination  : {fb_res.termination_reason} | Used fallback: {fb_res.used_fallback}")
    print(f"Answer:\n{fb_res.answer_text}\n")

    if args.max_loops_1:
        os.environ["AGENT_MAX_TOOL_LOOPS"] = "1"
        limited_agent = InventoryAgent()
        q_lim = "Which products have excess inventory and what discounts could help?"
        lim_res = limited_agent.chat(q_lim)
        print(f"=== AGENT_MAX_TOOL_LOOPS=1 DEMO: {q_lim} ===")
        print(f"Tools called : {[t['name'] for t in lim_res.tools_called]}")
        print(f"Termination  : {lim_res.termination_reason} ({lim_res.loops_used}/{lim_res.max_loops} loops)")
        print(f"Answer:\n{lim_res.answer_text}\n")


if __name__ == "__main__":
    main()
