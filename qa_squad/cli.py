import argparse
import logging

from qa_squad.config import load_config
from qa_squad.github import GitHubClient
from qa_squad.init.download import download


def main() -> None:
    parser = argparse.ArgumentParser(prog="qa-squad")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--skip-download", action="store_true")
    p_init.add_argument("--skip-index", action="store_true")

    p_triage = sub.add_parser("triage")
    p_triage.add_argument("--issue", type=int, required=True)
    p_triage.add_argument("--from-file", action="store_true")
    p_triage.add_argument("--json", action="store_true")

    p_eval = sub.add_parser("eval")
    eval_sub = p_eval.add_subparsers(dest="target", required=True)
    e_cls = eval_sub.add_parser("classifier")
    e_cls.add_argument("--mode", choices=["full", "baseline", "tfidf"], default="full")
    e_cls.add_argument("--limit", type=int)
    e_search = eval_sub.add_parser("search")
    e_search.add_argument("--retriever", choices=["bm25", "vector", "hybrid"], default="hybrid")
    e_search.add_argument("--limit", type=int)
    e_judge = eval_sub.add_parser("judge")
    e_judge.add_argument("--limit", type=int)

    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        logging.getLogger("httpx2").setLevel(logging.WARNING)
    try:
        config = load_config()
    except (FileNotFoundError, ValueError) as e:
        parser.exit(2, f"config error: {e}\n")

    if args.command == "init":
        if not args.skip_download:
            download(config, GitHubClient(config.repo))
        return
    parser.exit(1, f"{args.command}: not implemented\n")
