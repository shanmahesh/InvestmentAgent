"""Main entry point for the Investment Agent."""

import os
import sys
import argparse
from dotenv import load_dotenv
from .graph import run_investment_agent


def main():
    """Main CLI entry point."""
    # Load environment variables
    load_dotenv()

    # Parse arguments
    parser = argparse.ArgumentParser(
        description="Investment Agent - AI-powered financial research assistant"
    )
    parser.add_argument(
        "query",
        type=str,
        nargs="?",
        help="Your investment research question",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Maximum number of tool executions (default: 10)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed execution trace",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run in interactive mode",
    )

    args = parser.parse_args()

    # Check for API keys
    if not os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        print("Error: Either ANTHROPIC_API_KEY or OPENAI_API_KEY must be set")
        print("Please create a .env file with your API key")
        sys.exit(1)

    # Check for Qdrant configuration
    if not os.getenv("QDRANT_URL"):
        print("Warning: QDRANT_URL not set, defaulting to http://localhost:6333")

    # Interactive mode
    if args.interactive:
        print("Investment Agent - Interactive Mode")
        print("=" * 50)
        print("Ask investment research questions. Type 'exit' to quit.\n")

        while True:
            try:
                query = input("\nYour question: ").strip()

                if query.lower() in ["exit", "quit", "q"]:
                    print("Goodbye!")
                    break

                if not query:
                    continue

                print("\nAnalyzing...\n")
                result = run_investment_agent(query, max_iterations=args.max_iterations)

                print("\n" + "=" * 50)
                print("ANSWER")
                print("=" * 50)
                print(result["final_answer"])

                if args.verbose:
                    print("\n" + "=" * 50)
                    print("EXECUTION TRACE")
                    print("=" * 50)
                    for msg in result["messages"]:
                        print(f"\n[{msg['role']}] {msg['content']}")

                if result.get("error"):
                    print(f"\nWarning: {result['error']}")

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\nError: {str(e)}")

    # Single query mode
    elif args.query:
        print(f"Question: {args.query}\n")
        print("Analyzing...\n")

        result = run_investment_agent(args.query, max_iterations=args.max_iterations)

        print("=" * 50)
        print("ANSWER")
        print("=" * 50)
        print(result["final_answer"])

        if args.verbose:
            print("\n" + "=" * 50)
            print("EXECUTION TRACE")
            print("=" * 50)

            if result.get("plan"):
                print("\n### Execution Plan ###")
                plan = result["plan"]
                print(f"Goal: {plan['goal']}")
                print(f"Reasoning: {plan['reasoning']}")
                print(f"\nSteps:")
                for step in plan["steps"]:
                    print(f"  {step['step_number']}. {step['description']} "
                          f"[{step['status']}]")

            print("\n### Execution Messages ###")
            for msg in result["messages"]:
                print(f"\n[{msg['role']}] {msg['content']}")

        if result.get("error"):
            print(f"\nWarning: {result['error']}")

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
