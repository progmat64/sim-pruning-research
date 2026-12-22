from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .artifacts import baseline_valid, measurement_valid, read_json, refinement_matches
from .config import settings_sha256
from .inputs import read_facts

Record = dict[str, Any]


def _failure(identifier, reason, status="rejected", **details):
    return dict(id=identifier, status=status, reason=reason, **details)


def _measurement_failure(identifier: str, row: Record, digest: str) -> Record:
    if row and row.get("settings_sha256") != digest:
        return _failure(identifier, "Measurement settings differ from the active configuration")

    checks = row["checks"] if isinstance(row.get("checks"), dict) else {}
    if row.get("status") != "complete" or not checks.get("ig_valid"):
        reason = row.get("reason") or (
            f"IG completeness error={checks.get('ig_max_completeness')}; "
            f"refinement_valid={checks.get('refinement_valid')}"
        )

        return _failure(identifier, reason, status=row.get("status", "missing"), checks=checks)

    return _failure(
        identifier,
        "Mismatched fact, incomplete ablations, or missing, corrupt or incompatible vectors",
    )


def admission(model: str, folder: Path | str, data_file: Path | str) -> Record:
    data = Path(data_file).read_bytes()
    rows = read_facts(data)
    folder = Path(folder)
    identifiers = [r["id"] for r in rows]

    environment = read_json(folder / "environment.json", {})
    settings_hash = environment.pop("settings_sha256", None)
    environment.pop("started_utc", None)
    active = (
        settings_hash == settings_sha256(environment)
        and environment.get("model") == model
        and environment.get("data_sha256") == hashlib.sha256(data).hexdigest()
    )

    baseline = {
        r["id"]: r
        for r in read_json(folder / "baseline.json", [])
        if active and baseline_valid(r, settings_hash)
    }

    eligible = 0
    excluded = []
    verification = read_json(folder / "ig_refinement_verified.json", {})
    failures = []
    if not active:
        reason = "Active pilot configuration missing or incompatible"
        failures.append(_failure("pilot_configuration", reason))

    for identifier in identifiers:
        if identifier not in baseline:
            failures.append(_failure(identifier, "Missing, incomplete or incompatible baseline"))
            continue
        if "excluded" in baseline[identifier]:
            excluded.append(baseline[identifier])
            continue

        eligible += 1
        row = read_json(folder / f"{identifier}.json", {})
        if not measurement_valid(folder, row, identifier, environment, baseline):
            failures.append(_measurement_failure(identifier, row, settings_hash))
        elif eligible == 1 and not refinement_matches(folder, verification, environment, row):
            failures.append(_failure("pilot_refinement", "Missing or invalid IG refinement"))

    if not eligible:
        failures.append(_failure("pilot_refinement", "No eligible fact for IG refinement"))

    return dict(
        admitted=not failures,
        facts=sum((folder / f"{key}.json").is_file() for key in identifiers),
        selected=len(identifiers),
        tokenizable=eligible,
        excluded=excluded,
        failures=failures,
        verification=verification,
        criterion=(
            "All frozen pilot facts have baselines for the active configuration, "
            "tokenizable facts have complete measurements, and independent "
            "refinement passed for the same configuration"
        ),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data", required=True)
    args = p.parse_args()

    result = admission(args.model, args.out, args.data)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["admitted"] else 1)


if __name__ == "__main__":
    main()
