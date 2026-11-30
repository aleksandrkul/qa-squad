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
    labelled = [
        i for i in load_issues(config)
        if any(l in config.area_names for l in i.labels) and sum(l in config.impact_names for l in i.labels) == 1
    ]
    sample = sorted(labelled, key=lambda i: i.created_at)[-n:]

    print(f"{'#':>6}  {'team impact':<12} {'predicted':<12} {'team area':<18} {'predicted':<18} imp area")
    impact_ok = area_ok = 0
    for issue in sample:
        card = triage(issue.number, config, from_file=True)
        cls = card.classification
        team_impact = next(l for l in issue.labels if l in config.impact_names)
        team_areas = [l for l in issue.labels if l in config.area_names]
        pred_impact = cls.impact if cls else None
        pred_areas = cls.areas if cls else []
        i_ok, a_ok = pred_impact == team_impact, bool(set(pred_areas) & set(team_areas))
        impact_ok += i_ok
        area_ok += a_ok
        print(f"{issue.number:>6}  {team_impact:<12} {str(pred_impact):<12} {', '.join(team_areas):<18} "
              f"{', '.join(pred_areas) or '-':<18} {'✓' if i_ok else '✗':^3} {'✓' if a_ok else '✗':^4}")
    print(f"\nimpact {impact_ok}/{len(sample)} · area {area_ok}/{len(sample)}  (area ✓ = any predicted area matches)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
