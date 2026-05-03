import argparse
import csv
import json
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "indexes"

_OUTPUT_COL_MAP = {
    "response": "Response",
    "product_area": "Product Area",
    "status": "Status",
    "justification": "Justification",
    "request_type": "Request Type",
}
_AGENT_OUTPUT_FIELDS = ["response", "product_area", "status", "justification", "request_type"]


def _get_agent():
    try:
        from agent.agent import SupportAgent
    except ModuleNotFoundError:
        from agent import SupportAgent

    return SupportAgent(data_dir=DATA_DIR, index_dir=INDEX_DIR)


def run_query(agent, raw: str) -> None:
    print(agent.process_json(raw))


def _normalize_input_row(row: dict) -> dict:
    normalized = {(str(k).strip().lower()): row.get(k, "") for k in row.keys()}
    return {
        "issue": (normalized.get("issue") or "").strip(),
        "subject": (normalized.get("subject") or "").strip(),
        "company": (normalized.get("company") or "").strip(),
    }


def run_csv(agent, csv_path: str, output_path: str | None) -> None:
    input_path = Path(csv_path)
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            print("Error: CSV has no header row.", file=sys.stderr)
            sys.exit(1)

        header_lookup = {name.strip().lower() for name in reader.fieldnames}
        if "issue" not in header_lookup or "company" not in header_lookup:
            print("Error: CSV must include 'issue' and 'company' columns.", file=sys.stderr)
            sys.exit(1)

        input_rows = list(reader)
        original_columns = list(reader.fieldnames)

    final_columns = list(original_columns)
    for internal in _AGENT_OUTPUT_FIELDS:
        display = _OUTPUT_COL_MAP[internal]
        if display not in final_columns:
            final_columns.append(display)

    def _process_one(_row: dict) -> tuple[dict, dict, dict]:
        _payload = _normalize_input_row(_row)
        _result = json.loads(agent.process_json(json.dumps(_payload)))
        _merged = dict(_row)
        for internal in _AGENT_OUTPUT_FIELDS:
            _merged[_OUTPUT_COL_MAP[internal]] = _result.get(internal, "")
        return _merged, _payload, _result

    total = len(input_rows)
    output_rows: list[dict] = [None] * total  # type: ignore[list-item]
    completed = 0

    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(_process_one, row): idx for idx, row in enumerate(input_rows)}
        for future in as_completed(futures):
            idx = futures[future]
            merged, payload, result = future.result()
            output_rows[idx] = merged
            completed += 1
            print(
                f"[{completed}/{total}] company={payload['company']} status={result.get('status', '')} | "
                f"type={result.get('request_type', '')}",
                file=sys.stderr,
            )

    if output_path:
        destination = Path(output_path)
        with destination.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=final_columns)
            writer.writeheader()
            writer.writerows(output_rows)
        print(f"Wrote {len(output_rows)} rows to {destination}", file=sys.stderr)
        return

    writer = csv.DictWriter(sys.stdout, fieldnames=final_columns)
    writer.writeheader()
    writer.writerows(output_rows)


def reindex() -> None:
    try:
        from agent.indexer import build_all_indexes
    except ModuleNotFoundError:
        from indexer import build_all_indexes

    print("Building indexes...", file=sys.stderr)
    build_all_indexes(DATA_DIR, INDEX_DIR)
    print("Done.", file=sys.stderr)


def interactive_mode(agent) -> None:
    try:
        while True:
            raw = input("query> ")
            if not raw.strip():
                continue
            run_query(agent, raw)
    except (KeyboardInterrupt, EOFError):
        print("", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Support ticket AI agent CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query", "-q", help="Raw JSON query string")
    group.add_argument("--input", "-i", help="Path to a JSON file for a single query")
    group.add_argument("--csv", help="Path to input CSV with issue/company columns")
    group.add_argument("--interactive", action="store_true", help="Run interactive prompt")
    group.add_argument("--reindex", action="store_true", help="Rebuild all indexes")
    parser.add_argument("--output", "-o", help="Output CSV path (only valid with --csv)")

    args = parser.parse_args()
    if args.output and not args.csv:
        parser.error("--output/-o is only valid with --csv")

    if args.reindex:
        reindex()
        return

    agent = _get_agent()
    if args.query is not None:
        run_query(agent, args.query)
        return
    if args.input is not None:
        raw = Path(args.input).read_text(encoding="utf-8")
        run_query(agent, raw)
        return
    if args.csv is not None:
        run_csv(agent, args.csv, args.output)
        return
    if args.interactive:
        interactive_mode(agent)


if __name__ == "__main__":
    main()
