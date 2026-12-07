"""Read Praat long-format IntervalTiers used by L2-ARCTIC."""
from pathlib import Path


def parse_textgrid_intervals(path: Path) -> dict[str, list[tuple[float, float, str]]]:
    tiers: dict[str, list[tuple[float, float, str]]] = {}
    current_name, current_start, current_end, in_tier = None, None, None, False
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line.startswith("item ["):
            current_name, in_tier = None, True
        elif in_tier and line.startswith("name ="):
            current_name = line.split("=", 1)[1].strip().strip('"')
            tiers.setdefault(current_name, [])
        elif current_name and line.startswith("xmin ="):
            try:
                current_start = float(line.split("=", 1)[1].strip())
            except ValueError:
                current_start = None
        elif current_name and line.startswith("xmax ="):
            try:
                current_end = float(line.split("=", 1)[1].strip())
            except ValueError:
                current_end = None
        elif current_name and line.startswith("text ="):
            text = line.split("=", 1)[1].strip().strip('"')
            if current_start is not None and current_end is not None:
                tiers[current_name].append((current_start, current_end, text))
            current_start = current_end = None
    return tiers
