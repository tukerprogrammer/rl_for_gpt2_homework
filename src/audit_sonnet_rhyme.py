"""Run a CMUdict rhyme-scheme audit on a numbered sonnet text file."""
import argparse
import json
from pathlib import Path
from sonnet_rhyme import audit_sonnet_file

parser = argparse.ArgumentParser()
parser.add_argument("sonnet_path", help="Numbered sonnet file, e.g. data/sonnets.txt")
parser.add_argument("--output", default="rhyme_data_audit.json")
args = parser.parse_args()
result = audit_sonnet_file(args.sonnet_path)
Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2, ensure_ascii=False))
print("Saved:", args.output)
