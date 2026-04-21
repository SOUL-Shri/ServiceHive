"""
main.py
Entry point for the AutoStream conversational AI agent.

Usage
─────
    python main.py                  # interactive mode
    python main.py --demo           # run the built-in demo script
    python main.py --help
"""

import argparse
import sys

from langchain_core.messages import HumanMessage

from agent.graph import _default_state, build_graph


BANNER = """
╔══════════════════════════════════════════════════════╗
║          AutoStream AI Sales Assistant               ║
║   Type your message and press Enter to chat.         ║
║   Commands: /quit  /reset  /state                    ║
╚══════════════════════════════════════════════════════╝
"""

DEMO_SCRIPT = [
    "Hi there!",
    "Can you tell me about your pricing plans?",
    "What's included in the Pro plan exactly?",
    "Do you offer refunds if I'm not happy?",
    "That sounds great — I want to sign up for the Pro plan for my YouTube channel.",
    "My name is Priya Sharma",
    "priya.sharma@gmail.com",
    "YouTube",
]


def run_interactive(graph, state: dict) -> None:
    """Interactive REPL loop."""
    print(BANNER)
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit", "exit", "quit"):
            print("Goodbye!")
            break

        if user_input.lower() == "/reset":
            state = _default_state()
            print("[State reset]\n")
            continue

        if user_input.lower() == "/state":
            import json
            printable = {k: v for k, v in state.items() if k != "messages"}
            print(json.dumps(printable, indent=2, default=str))
            continue

        state = _process_turn(graph, state, user_input)


def _process_turn(graph, state: dict, user_input: str) -> dict:
    """Add a human message, invoke the graph, print the AI reply."""
    state = {
        **state,
        "messages": state["messages"] + [HumanMessage(content=user_input)],
    }
    state = graph.invoke(state)

    # Print the last AI message
    last_ai = next(
        (m for m in reversed(state["messages"]) if hasattr(m, "content") and not isinstance(m, HumanMessage)),
        None,
    )
    if last_ai:
        print(f"\nAria: {last_ai.content}\n")

    return state


def run_demo(graph) -> None:
    """Run the predefined demo conversation without user interaction."""
    print("\n" + "=" * 60)
    print("  AUTOSTREAM AGENT – DEMO RUN")
    print("=" * 60)
    state = _default_state()
    for message in DEMO_SCRIPT:
        print(f"\nYou: {message}")
        state = _process_turn(graph, state, message)
        if state.get("lead_captured"):
            print("[Demo complete – lead successfully captured]")
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoStream AI Agent")
    parser.add_argument(
        "--demo", action="store_true", help="Run the built-in demo conversation"
    )
    args = parser.parse_args()

    graph = build_graph()
    state = _default_state()

    if args.demo:
        run_demo(graph)
    else:
        run_interactive(graph, state)


if __name__ == "__main__":
    main()
