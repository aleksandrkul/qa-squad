"""Manual spot check (phase 3): triage the N newest team-labelled bugs and compare with the team's labels.

Not a metric — a quick look at whether the classifier is sane. Run: uv run python scripts/spot_check.py [N]
"""
from __future__ import annotations

import logging
import sys

from qa_squad.config import load_config
from qa_squad.init.download import load_issues
from qa_squad.pipeline.run import triage


def main() -> int:
    logging.basicConfig(level=logging.ERROR)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    config = load_config()
    has_areas = bool(config.area_names)
    labelled = [
        i for i in load_issues(config)
        if sum(l in config.severity_names for l in i.labels) == 1
        and (not has_areas or any(l in config.area_names for l in i.labels))
    ]
    if not labelled:
        print("no team-labelled issues in this repo (no severity labels) — nothing to compare with")
        return 0
    sample = sorted(labelled, key=lambda i: i.created_at)[-n:]

    print(f"{'#':>6}  {'team severity':<12} {'predicted':<12} {'team area':<18} {'predicted':<18} imp area")
    severity_ok = area_ok = 0
    for issue in sample:
        card = triage(issue.number, config, from_file=True)
        cls = card.classification
        team_severity = next(l for l in issue.labels if l in config.severity_names)
        team_areas = [l for l in issue.labels if l in config.area_names]
        pred_severity = cls.severity if cls else None
        pred_areas = cls.areas if cls else []
        i_ok = pred_severity == team_severity
        a_ok = bool(set(pred_areas) & set(team_areas)) if has_areas else False
        severity_ok += i_ok
        area_ok += a_ok
        print(f"{issue.number:>6}  {team_severity:<12} {str(pred_severity):<12} {', '.join(team_areas):<18} "
              f"{', '.join(pred_areas) or '-':<18} {'✓' if i_ok else '✗':^3} {'✓' if a_ok else '✗':^4}")
    print(f"\nseverity {severity_ok}/{len(sample)} · area {area_ok}/{len(sample)}  (area ✓ = any predicted area matches)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
