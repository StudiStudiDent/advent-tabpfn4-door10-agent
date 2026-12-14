"""
Demo script for the Crop Recommendation Agent.

Runs 6 scripted scenarios showing full routing trace, then optionally
enters free interactive mode.

Usage:
    python demo.py              # scripted + interactive
    python demo.py --scripted   # scripted only
"""

import sys
import textwrap

import agent
from src import session, tabpfn_tool

RESET = "\033[0m"
BOLD = "\033[1m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
DIM = "\033[2m"


def header(text: str, route_hint: str = ""):
    print(f"\n{BOLD}{CYAN}{'='*60}{RESET}")
    print(f"{BOLD}{CYAN}{text}{RESET}")
    if route_hint:
        print(f"{DIM}Expected: {route_hint}{RESET}")
    print(f"{BOLD}{CYAN}{'='*60}{RESET}")


def user_line(text: str):
    print(f"\n{GREEN}You:{RESET} {text}")


def agent_line(text: str):
    wrapped = textwrap.fill(text, width=78, subsequent_indent="      ")
    print(f"\n{BOLD}Agent:{RESET} {wrapped}")


def divider():
    print(f"{DIM}{'─'*60}{RESET}")


SCRIPTED = [
    # Scenario 1: Routing E → D → A
    # City + qualitative soil description → extract + weather + predict
    (
        "I'm in Nairobi, Kenya. My soil has high nitrogen, low phosphorus, pH around 6.5. What crop should I plant?",
        "PREDICTION — extract soil + fetch climate + TabPFN",
    ),

    # Scenario 2: Routing B → C (uses session state from Scenario 1)
    # Follow-up about a specific crop — no re-state of soil/location
    (
        "What conditions does coffee need? Would it work with my soil?",
        "COMPARISON — lookup crop + compare to session soil",
    ),

    # Scenario 3: Routing B → C (session state test)
    # Pure follow-up — agent must use session, not ask again
    (
        "What about rice instead?",
        "COMPARISON — session state reused, no re-query",
    ),

    # Scenario 4: Pure lookup — no TabPFN needed
    # Tests that the agent does NOT call predict_best_crop for a knowledge question
    (
        "What nitrogen level does maize typically need to grow well?",
        "LOOKUP — knowledge base only, no TabPFN",
    ),

    # Scenario 5: New location, session soil reused
    # Tests that D (weather) is re-fetched for new city while soil stays from session
    (
        "I moved to Mumbai, India. Keep my soil values. What do you recommend now?",
        "PREDICTION — new climate, session soil reused",
    ),

    # Scenario 6: Feature importance — which inputs drove the model?
    (
        "Which features matter most to your crop predictions? What does TabPFN rely on?",
        "GENERAL — get_feature_importance, no TabPFN prediction call",
    ),
]


def run_scripted(messages: list, trace: bool = True) -> list:
    for i, (query, route_hint) in enumerate(SCRIPTED, 1):
        header(f"Scenario {i}/{len(SCRIPTED)}", route_hint)
        user_line(query)
        divider()
        if trace:
            print(f"{DIM}[routing trace]{RESET}")
        response, messages = agent.chat(query, messages, trace=trace)
        agent_line(response)
    return messages


def run_interactive(messages: list):
    header("Interactive Mode — type 'exit' to quit, 'reset' to clear session")
    print("Ask anything about crops, soil, or your location.\n")

    while True:
        try:
            query = input(f"{GREEN}You: {RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not query:
            continue
        if query.lower() == "exit":
            print("Goodbye.")
            break
        if query.lower() == "reset":
            session.reset()
            messages = []
            print(f"{DIM}Session cleared.{RESET}")
            continue

        divider()
        print(f"{DIM}[routing trace]{RESET}")
        response, messages = agent.chat(query, messages, trace=True)
        agent_line(response)


def main():
    scripted_only = "--scripted" in sys.argv

    backend = "TabPFN-4-MCP" if tabpfn_tool._use_mcp else "TabPFN-4"
    print(f"\n{BOLD}Crop Recommendation Agent — {backend} + Claude{RESET}")
    print(f"Loading {backend} model (80/20 split on crop_yield.csv)...")

    try:
        accuracy = tabpfn_tool.startup()
        n_rows = tabpfn_tool.get_test_n_rows()
        print(f"{backend} test accuracy: {accuracy:.1%} on 20% hold-out ({n_rows} rows)")
    except Exception as e:
        print(f"Warning: TabPFN startup failed: {e}")
        print("Predictions will trigger lazy load on first call.\n")

    messages: list = []
    messages = run_scripted(messages, trace=True)

    if not scripted_only:
        print(f"\n{DIM}Session state after scripted scenarios:{RESET}")
        print(f"  soil   : {session.SESSION['soil']}")
        print(f"  climate: {session.SESSION['climate']}")
        print(f"  location: {session.SESSION['location']}")
        run_interactive(messages)


if __name__ == "__main__":
    main()
