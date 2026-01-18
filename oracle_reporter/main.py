from oracle_reporter.db import DatabaseManager
from oracle_reporter.llm import MockLLM, LangChainLLM
from oracle_reporter.reporter import ReportGenerator
import sys

import argparse

def main():
    parser = argparse.ArgumentParser(description="Oracle LLM Reporter")
    parser.add_argument("--oracle", action="store_true", help="Use Oracle database")
    parser.add_argument("--conn", type=str, help="Oracle connection string")
    parser.add_argument("--llm", type=str, choices=["mock", "langchain"], default="mock", help="LLM provider")
    args = parser.parse_args()

    if args.oracle:
        db = DatabaseManager(use_oracle=True, connection_string=args.conn)
    else:
        db = DatabaseManager()

    if args.llm == "langchain":
        llm = LangChainLLM()
    else:
        llm = MockLLM()

    reporter = ReportGenerator(db, llm)

    print("Welcome to Oracle LLM Reporter!")
    print("Type 'exit' to quit.")

    while True:
        try:
            query = input("\nWhat report would you like? (e.g., 'Show all employees', 'Total sales by employee')\n> ")
            if query.lower() in ['exit', 'quit']:
                break

            fmt = input("In what format? (json, csv, table, summary)\n> ")

            report = reporter.generate_report(query, fmt)
            print("\n--- REPORT ---")
            print(report)
            print("--------------")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"An error occurred: {e}")

    db.close()

if __name__ == "__main__":
    main()
