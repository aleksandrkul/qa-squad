"""Read-only GitHub REST client: pagination, rate limits, retries."""
from __future__ import annotations

import base64
import logging
import time
from collections.abc import Iterator
from typing import Any

import requests

from qa_squad.config import require_env

log = logging.getLogger(__name__)

API_URL = "https://api.github.com"
MAX_RETRIES = 5
TIMEOUT = 30


def _rate_limit_wait(resp: requests.Response) -> float | None:
    """Seconds to wait if the response is a rate limit, else None."""
    if "Retry-After" in resp.headers:                          # secondary limit
        return float(resp.headers["Retry-After"])
    if resp.headers.get("X-RateLimit-Remaining") == "0":       # primary limit
        reset = int(resp.headers.get("X-RateLimit-Reset", "0"))
        return max(reset - time.time(), 0) + 2
    if "secondary rate limit" in resp.text.lower():            # secondary without Retry-After
        return 60.0
    return None


class GitHubClient:
    def __init__(self, repo: str, token: str | None = None) -> None:
        self.repo = repo
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token or require_env('GITHUB_TOKEN')}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })

    def _request(self, url: str, params: dict[str, Any] | None = None) -> requests.Response:
        for attempt in range(MAX_RETRIES + 1):
            try:
                resp = self.session.get(url, params=params, timeout=TIMEOUT)
            except (requests.ConnectionError, requests.Timeout) as e:
                if attempt == MAX_RETRIES:
                    raise
                self._backoff(attempt, f"network error: {e}")
                continue

            if resp.status_code in (403, 429):
                wait = _rate_limit_wait(resp)
                if wait is not None and attempt < MAX_RETRIES:
                    log.warning("GitHub rate limit, sleeping %.0fs", wait)
                    time.sleep(wait)
                    continue

            if resp.status_code >= 500 and attempt < MAX_RETRIES:
                self._backoff(attempt, f"HTTP {resp.status_code}")
                continue

            resp.raise_for_status()
            return resp
        raise RuntimeError(f"GitHub request failed after {MAX_RETRIES} retries: {url}")

    @staticmethod
    def _backoff(attempt: int, reason: str) -> None:
        delay = 2 ** attempt                     # 1, 2, 4, 8, 16
        log.warning("%s — retry in %ss", reason, delay)
        time.sleep(delay)

    def paginate(self, path: str, params: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        url: str | None = f"{API_URL}{path}"
        query: dict[str, Any] | None = {"per_page": 100, **(params or {})}
        while url:
            resp = self._request(url, query)
            yield from resp.json()
            url = resp.links.get("next", {}).get("url")
            query = None              # the "next" URL already contains all query params

    def get_issue(self, number: int) -> dict[str, Any]:
        issue = self._request(f"{API_URL}/repos/{self.repo}/issues/{number}").json()
        if "pull_request" in issue:
            raise ValueError(f"#{number} is a pull request, not an issue")
        return issue

    def list_issues(
        self, since: str, label: str | None = None, issue_type: str | None = None
    ) -> Iterator[dict[str, Any]]:
        """Issues (not PRs) created on or after `since`, newest first, optionally filtered by label or issue type."""
        # The API's own `since` filters by updated_at, so sort by created and stop at the boundary instead.
        params: dict[str, Any] = {"state": "all", "sort": "created", "direction": "desc"}
        if label:
            params["labels"] = label
        if issue_type:
            params["type"] = issue_type
        for item in self.paginate(f"/repos/{self.repo}/issues", params):
            if item["created_at"] < since:
                break                                # sorted by created desc → everything after is older
            if "pull_request" in item:
                continue
            yield item

    def list_dir(self, path: str) -> list[str]:
        """File names in a repo folder (404 if the folder does not exist)."""
        items = self._request(f"{API_URL}/repos/{self.repo}/contents/{path}").json()
        return [i["name"] for i in items if i.get("type") == "file"] if isinstance(items, list) else []

    def get_file(self, path: str) -> str:
        data = self._request(f"{API_URL}/repos/{self.repo}/contents/{path}").json()
        if data.get("encoding") != "base64":
            raise RuntimeError(f"Unexpected encoding for {path}: {data.get('encoding')!r}")
        return base64.b64decode(data["content"]).decode("utf-8")
