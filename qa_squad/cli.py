import argparse
import logging

import requests

from qa_squad.config import load_config
from qa_squad.github import GitHubClient
from qa_squad.init.download import download
from qa_squad.pipeline.card import render, to_json
from qa_squad.pipeline.run import triage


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
    if args.command == "triage":
        try:
            card = triage(args.issue, config, from_file=args.from_file)
        except (LookupError, ValueError, RuntimeError, FileNotFoundError, requests.HTTPError) as e:
            parser.exit(2, f"triage error: {e}\n")
        print(to_json(card) if args.json else render(card))
        return
    parser.exit(1, f"{args.command}: not implemented\n")
