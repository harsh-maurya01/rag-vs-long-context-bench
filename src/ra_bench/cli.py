"""Command-line entry point: ra-bench <command> [options]. Run from the repository root."""
import importlib
import sys

COMMANDS = {
    "ingest": ("ra_bench.data.qasper", "convert raw QASPER files to chunks, questions and papers"),
    "ingest-peerqa": ("ra_bench.data.peerqa", "convert PeerQA to the same format"),
    "sample": ("ra_bench.data.sampling", "draw a stratified question sample"),
    "embed": ("ra_bench.retrieval.embed", "pre-compute embeddings for a split"),
    "eval-retrieval": ("ra_bench.retrieval.evaluate", "score a retriever against gold evidence"),
    "report-retrieval": ("ra_bench.analysis.retrieval", "write the retrieval report"),
    "cost": ("ra_bench.cost", "estimate the cost of a config without calling a model"),
    "run": ("ra_bench.runner", "run an experiment config"),
    "grade": ("ra_bench.grading", "grade run records"),
    "analyze": ("ra_bench.analysis.answers", "test the hypotheses and write the report"),
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: ra-bench <command> [options]\n\ncommands:")
        for name, (_, text) in COMMANDS.items():
            print(f"  {name:18}{text}")
        raise SystemExit(0 if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") else 2)
    command = sys.argv[1]
    sys.argv = [f"ra-bench {command}"] + sys.argv[2:]
    importlib.import_module(COMMANDS[command][0]).main()


if __name__ == "__main__":
    main()
