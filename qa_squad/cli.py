import argparse
import logging

import requests

from qa_squad.config import load_config
from qa_squad.github import GitHubClient
from qa_squad.init.build_index import build_index
from qa_squad.init.download import download, load_issues
from qa_squad.llm import LLMClient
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

    p_serve = sub.add_parser("serve", help="local web UI")
    p_serve.add_argument("--port", type=int, default=8000)


    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        for name in ("httpx", "httpx2"):          # one line per HTTP request (proxy, Qdrant) — only with -v
            logging.getLogger(name).setLevel(logging.WARNING)
    try:
        config = load_config()
    except (FileNotFoundError, ValueError, TypeError) as e:
        parser.exit(2, f"config error: {e}\n")

    if args.command == "init":
        try:
            if not args.skip_download:
                download(config, GitHubClient(config.repo))
            if not args.skip_index:
                build_index(config, LLMClient(config), load_issues(config))
        except (RuntimeError, FileNotFoundError) as e:
            parser.exit(2, f"init error: {e}\n")
        return
    if args.command == "triage":
        try:
            card = triage(args.issue, config, from_file=args.from_file)
        except (LookupError, ValueError, RuntimeError, FileNotFoundError, requests.HTTPError) as e:
            parser.exit(2, f"triage error: {e}\n")
        print(to_json(card) if args.json else render(card))
        return
    if args.command == "serve":
        import uvicorn

        from qa_squad.web.app import create_app

        print(f"QA Squad UI: http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
        uvicorn.run(create_app(config), host="127.0.0.1", port=args.port, log_level="warning")   # local only
