"""Run OpenGeneAgent on every NeST gene set several times and tally the replicates.

Usage:
    python run_replicates.py --llm azure-gpt-5.4-mini           # run missing replicates, then tally
    python run_replicates.py --llm azure-gpt-5.4-mini --tally   # only rebuild the tally tables

GeneAgent (main_cascade.py) is used unchanged. Each replicate writes to its own
output directory, Outputs/{llm}/NeST/Replicates/rep{n}/. Each gene set is run
N_REPLICATES times before moving on to the next gene set. A run that raises an
error is retried up to MAX_ATTEMPTS times. Gene sets already in a replicate's
Final_Response_GeneAgent.txt are skipped when the script is restarted.

Outputs (in Outputs/{llm}/NeST/Replicates/):
    replicate_runs.csv     one row per run: input gene set, initial and final
                           process names, tools used, and one count column
                           per tool.
    replicate_tally.csv    one row per gene set: final process name of each
                           replicate and tool counts summed over replicates.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

DATA_PATH = Path("Datasets/NeST/NeST.tsv")
N_REPLICATES = 3
MAX_ATTEMPTS = 3  # tries per replicate before giving up on it


def read_blocks(path):
    """Return {ID: text} from a file of '[ID]\\n<text>\\n//' blocks."""
    if not path.exists():
        return {}
    blocks = re.findall(r"^\[(.+?)\]\n(.*?)^//$", path.read_text(), re.M | re.S)
    return {ID: text for ID, text in blocks}


def read_error_ids(path):
    """Return the IDs listed in Error_Report.txt ('<ID>\\t<message>' lines)."""
    if not path.exists():
        return set()
    return {line.split("\t")[0] for line in path.read_text().splitlines() if "\t" in line}


def read_tool_calls(path):
    """Return {ID: [tool name, ...]} from Tool_Use_History.jsonl."""
    if not path.exists():
        return {}
    tool_calls = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            tool_calls[record["ID"]] = [call["name"] for claim in record["claims"]
                                        for call in claim["tool_calls"]]
    return tool_calls


def get_process_name(response):
    """Return the text after the first 'Process:' in a response, or None."""
    match = re.search(r"Process:\s*(.+)", response or "")
    return match.group(1).strip() if match else None


def run_replicates(llm, gene_sets, replicate_dirs):
    # Imported here so that '--tally' works without API credentials
    from llm_utils import get_llm_client
    from main_cascade import GeneAgent

    for replicate_dir in replicate_dirs:
        replicate_dir.mkdir(parents=True, exist_ok=True)
    for ID, name, genes in gene_sets:
        for replicate, replicate_dir in enumerate(replicate_dirs, 1):
            for attempt in range(1, MAX_ATTEMPTS + 1):
                print(f"===== {ID} ({name}) | replicate {replicate}/{N_REPLICATES}"
                      f" | attempt {attempt}/{MAX_ATTEMPTS} =====")
                try:
                    GeneAgent(ID, genes, llm, DATA_PATH.stem, replicate_dir, resume=True)
                    break
                except Exception as error:
                    # Already logged to Error_Report.txt by GeneAgent
                    print(f"Error processing {ID}: {error}")
                finally:
                    get_llm_client(llm).cleanup_memory()
            else:
                print(f"Giving up on {ID} replicate {replicate} after {MAX_ATTEMPTS} attempts")


def tally(gene_sets, replicate_dirs, output_dir):
    run_rows = []
    for replicate, replicate_dir in enumerate(replicate_dirs, 1):
        initial = read_blocks(replicate_dir / "Baseline_LLM_Responses.txt")
        final = read_blocks(replicate_dir / "Final_Response_GeneAgent.txt")
        error_ids = read_error_ids(replicate_dir / "Error_Report.txt")
        tool_calls = read_tool_calls(replicate_dir / "Tool_Use_History.jsonl")
        for ID, name, genes in gene_sets:
            if ID not in final and ID not in error_ids:
                continue  # not run yet
            run_rows.append({
                "ID": ID,
                "Name": name,
                "Genes": genes,
                "replicate": replicate,
                "initial_process": get_process_name(initial.get(ID)),
                "final_process": get_process_name(final.get(ID)),
                "error": ID not in final,
                "tool_calls": tool_calls.get(ID, []),
            })

    tool_names = sorted({tool for run in run_rows for tool in run["tool_calls"]})
    for run in run_rows:
        tool_counts = Counter(run.pop("tool_calls"))
        run["tools_used"] = ",".join(sorted(tool_counts))
        for tool in tool_names:
            run[tool] = tool_counts[tool]
    run_table = pd.DataFrame(run_rows, columns=[
        "ID", "Name", "Genes", "replicate", "initial_process", "final_process",
        "error", "tools_used"] + tool_names)
    run_table = run_table.sort_values(["ID", "replicate"])
    runs_csv = output_dir / "replicate_runs.csv"
    run_table.to_csv(runs_csv, index=False)

    tally_rows = []
    for ID, name, genes in gene_sets:
        gene_set_runs = run_table[run_table["ID"] == ID]
        row = {"ID": ID, "Name": name, "Genes": genes}
        for replicate in range(1, N_REPLICATES + 1):
            names = gene_set_runs.loc[gene_set_runs["replicate"] == replicate, "final_process"]
            row[f"final_process_rep{replicate}"] = names.iloc[0] if len(names) else None
        row["n_runs"] = len(gene_set_runs)
        row["n_errors"] = int(gene_set_runs["error"].sum())
        for tool in tool_names:
            row[tool] = int(gene_set_runs[tool].sum())
        tally_rows.append(row)
    tally_csv = output_dir / "replicate_tally.csv"
    pd.DataFrame(tally_rows).to_csv(tally_csv, index=False)

    print("===== Tally =====")
    print(f"Runs finished: {len(run_table)} / {len(gene_sets) * N_REPLICATES}")
    print(f"Runs with errors: {int(run_table['error'].sum())}")
    print("Tool calls over all runs:")
    for tool in tool_names:
        print(f"  {tool}: {int(run_table[tool].sum())}")
    print(f"Tables written to {runs_csv} and {tally_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", required=True, help="LLM model name, e.g. azure-gpt-5.4-mini")
    parser.add_argument("--tally", action="store_true", help="Only rebuild the tally tables")
    args = parser.parse_args()

    output_dir = Path("Outputs") / args.llm / DATA_PATH.stem / "Replicates"
    output_dir.mkdir(parents=True, exist_ok=True)
    replicate_dirs = [output_dir / f"rep{n}" for n in range(1, N_REPLICATES + 1)]

    data = pd.read_csv(DATA_PATH, sep="\t", header=0)
    gene_sets = list(zip(data["ID"], data["Name"], data["Genes"]))

    if not args.tally:
        run_replicates(args.llm, gene_sets, replicate_dirs)
    tally(gene_sets, replicate_dirs, output_dir)
