"""Stage 06.4.2: read-only FreeSurfer stats parser (standard-library only).

Does NOT update any clinical record, SQLite database, or MRI upload.
The bundled 'bert' subject is for technical validation, never patient attribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

PARSER_VERSION = "0.1.0"
_TABLE_COL = re.compile(r"^#\s*TableCol\s+(\d+)\s+ColHeader\s+(\S+)\s*$")


class StatsParseError(ValueError):
    """An input stats file is absent, malformed, or missing required measures."""


def _finite_number(raw: str, path: Path, desc: str) -> float:
    try:
        result = float(raw)
    except (ValueError, TypeError) as exc:
        raise StatsParseError(f"{path.name}: invalid number for {desc}: {raw!r}") from exc
    if not math.isfinite(result):
        raise StatsParseError(f"{path.name}: non-finite value for {desc}: {raw!r}")
    return result


def read_stats(path: Path) -> dict[str, Any]:
    """Read table by named columns, not assumed column offsets."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise StatsParseError(f"Cannot read {path}: {exc}") from exc
    if not raw:
        raise StatsParseError(f"Empty stats file: {path}")
    text = raw.decode("utf-8", errors="replace")
    columns: list[str] | None = None
    fallback_columns: dict[int, str] = {}
    measures: dict[str, dict[str, Any]] = {}
    data_lines: list[tuple[int, str]] = []

    for line_number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            if stripped.startswith("# ColHeaders "):
                columns = stripped[len("# ColHeaders "):].split()
            else:
                match = _TABLE_COL.match(stripped)
                if match:
                    fallback_columns[int(match.group(1))] = match.group(2)
                if stripped.startswith("# Measure "):
                    # Format: # Measure <group>, <key>, <description>, <value>, <units>
                    parts = [part.strip() for part in stripped[len("# Measure "):].split(",")]
                    if len(parts) >= 5:
                        key, value, unit = parts[1], parts[-2], parts[-1]
                        measures[key] = {
                            "value": _finite_number(value, path, f"Measure {key}"),
                            "unit": unit,
                        }
            continue
        data_lines.append((line_number, stripped))

    if columns is None and fallback_columns:
        indices = sorted(fallback_columns)
        if indices != list(range(1, len(indices) + 1)):
            raise StatsParseError(f"{path.name}: non-contiguous TableCol headers")
        columns = [fallback_columns[index] for index in indices]
    if not columns:
        raise StatsParseError(f"{path.name}: no # ColHeaders / TableCol headers")
    if len(columns) != len(set(columns)):
        raise StatsParseError(f"{path.name}: duplicate column names")
    if not data_lines:
        raise StatsParseError(f"{path.name}: no table rows")
    rows: list[dict[str, str]] = []
    for line_number, data_line in data_lines:
        values = data_line.split()
        if len(values) != len(columns):
            raise StatsParseError(
                f"{path.name}:{line_number}: expected {len(columns)} columns, found {len(values)}"
            )
        rows.append(dict(zip(columns, values)))

    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "measures": measures,
        "columns": columns,
        "rows": rows,
    }


def _index_by_name(table: dict[str, Any], path: Path, needed: str) -> dict[str, dict[str, str]]:
    if "StructName" not in table["columns"] or needed not in table["columns"]:
        raise StatsParseError(f"{path.name}: missing StructName or {needed} column")
    index: dict[str, dict[str, str]] = {}
    for row in table["rows"]:
        name = row["StructName"]
        if name in index:
            raise StatsParseError(f"{path.name}: repeated structure {name}")
        index[name] = row
    return index


def extract_biomarkers(subject_dir: Path, *, sample_only: bool = True) -> dict[str, Any]:
    """Extract raw summary values; no patient linking or clinical interpretation."""
    subject_dir = Path(subject_dir).expanduser().resolve()
    folder = subject_dir / "stats"
    paths = {
        "aseg.stats": folder / "aseg.stats",
        "lh.aparc.stats": folder / "lh.aparc.stats",
        "rh.aparc.stats": folder / "rh.aparc.stats",
    }
    stats = {name: read_stats(path) for name, path in paths.items()}
    aseg = _index_by_name(stats["aseg.stats"], paths["aseg.stats"], "Volume_mm3")
    lh = _index_by_name(stats["lh.aparc.stats"], paths["lh.aparc.stats"], "ThickAvg")
    rh = _index_by_name(stats["rh.aparc.stats"], paths["rh.aparc.stats"], "ThickAvg")

    def volume(name: str, required: bool = False) -> float | None:
        row = aseg.get(name)
        if row is None:
            if required:
                raise StatsParseError(f"aseg.stats: missing required structure {name}")
            return None
        value = _finite_number(row["Volume_mm3"], paths["aseg.stats"], name)
        if value < 0:
            raise StatsParseError(f"aseg.stats: negative volume {name}")
        return value

    left = volume("Left-Hippocampus", required=True)
    right = volume("Right-Hippocampus", required=True)
    assert left is not None and right is not None

    def regional_thickness(table: dict[str, dict[str, str]], side: str, name: str) -> float | None:
        row = table.get(name)
        if row is None:
            return None
        filename = f"{side}.aparc.stats"
        value = _finite_number(row["ThickAvg"], paths[filename], f"{side} {name} thickness")
        if value < 0:
            raise StatsParseError(f"{filename}: negative thickness {name}")
        return value

    def global_measure(filename: str, key: str) -> float | None:
        entry = stats[filename]["measures"].get(key)
        if not entry:
            return None
        return entry["value"]

    etiv = global_measure("aseg.stats", "eTIV")
    if etiv is not None and etiv <= 0:
        raise StatsParseError("aseg.stats: eTIV must be positive")

    return {
        "schema_version": PARSER_VERSION,
        "source_subject": subject_dir.name,
        "source_subject_dir": str(subject_dir),
        "source_type": "freesurfer_bundled_sample" if sample_only else "external_freesurfer_subject",
        "patient_id": None,
        "clinical_use": False,
        "segmentation_run_in_this_project": False,
        # Legacy field describes this parser's read-only operation, not source history.
        "segmentation_execution_status": "UNKNOWN",
        "segmentation_execution_note": "Historical segmentation execution in this project is NOT VERIFIED.",
        "biomarkers": {
            "left_hippocampus_volume_mm3": left,
            "right_hippocampus_volume_mm3": right,
            "bilateral_hippocampus_volume_mm3": left + right,
            "left_lateral_ventricle_volume_mm3": volume("Left-Lateral-Ventricle"),
            "right_lateral_ventricle_volume_mm3": volume("Right-Lateral-Ventricle"),
            "estimated_intracranial_volume_mm3": etiv,
            "left_cortex_mean_thickness_mm": global_measure("lh.aparc.stats", "MeanThickness"),
            "right_cortex_mean_thickness_mm": global_measure("rh.aparc.stats", "MeanThickness"),
            "left_entorhinal_thickness_mm": regional_thickness(lh, "lh", "entorhinal"),
            "right_entorhinal_thickness_mm": regional_thickness(rh, "rh", "entorhinal"),
        },
        "provenance": {
            filename: {"sha256": table["sha256"], "relative_path": f"stats/{filename}"}
            for filename, table in stats.items()
        },
        "warnings": [
            "Technical parser validation only; no automated quality control of segmentation.",
            "The FreeSurfer bert sample must not be attributed to any MCI Patient.",
            "Missing optional FreeSurfer measures are null, never guessed or set to zero.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only FreeSurfer biomarker extraction")
    parser.add_argument("--subject-dir", type=Path, required=True, help="FreeSurfer subject folder containing stats/")
    parser.add_argument("--output", type=Path, help="Optional JSON output file; no SQLite changes")
    parser.add_argument("--external-subject", action="store_true", help="Mark source as external, not bundled test sample")
    args = parser.parse_args()
    try:
        data = extract_biomarkers(args.subject_dir, sample_only=not args.external_subject)
        rendered = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.output:
            output = args.output.expanduser()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            print(f"JSON saved to {output}")
        else:
            print(rendered, end="")
    except (StatsParseError, OSError) as exc:
        parser.exit(status=2, message=f"ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
