#!/usr/bin/env python3
"""
Run all exercise test suites and display a progress scoreboard.

Tracks progress by PROBLEM (each test class = one function to implement),
not by individual test case. A problem counts as solved only when ALL
its test cases pass.

Usage:
    python score.py
"""

import glob
import os
import re
import sys

import pytest


# ANSI color codes (disabled when not writing to a terminal)
def _supports_color() -> bool:
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


GREEN  = "\033[32m"
YELLOW = "\033[33m"
DIM    = "\033[2m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


EXERCISE_NAMES = {
    "01": "Tensor Ops",
    "02": "Attention",
    "03": "Training Loop",
    "04": "Sampling",
    "05": "Optimizers",
    "06": "Data Pipeline",
    "07": "Positional Encodings",
    "08": "Loss Functions",
    "09": "KV Cache",
    "10": "Gradient Accumulation",
    "11": "RL for LLMs",
    "12": "Sutton & Barto",
    "13": "Memory Estimation",
    "14": "Gradient Checkpointing",
    "15": "Quantization",
    "16": "Sequence Packing",
    "17": "Fused Operations",
    "18": "Tensor Parallelism",
    "19": "Mixture of Experts",
    "20": "Data Parallelism (DDP)",
    "21": "FSDP / ZeRO",
    "22": "Pipeline Parallelism",
    "23": "Vocab Parallel Cross Entropy",
    "24": "Dist Primitives",
    "25": "Dist Autograd",
    "26": "Dist Mesh & Loss",
    "27": "Dist Vocab Parallel CE",
    "28": "Dist Debug & Train",
    "29": "Decoder-Only Transformer",
    "30": "MoE Transformer",
    "31": "Hybrid Mamba-Transformer",
}

# Thematic groupings for the domain readiness breakdown.
DOMAINS: dict[str, list[str]] = {
    "Foundations":          ["01", "02", "03", "04", "05", "06", "07", "08", "19"],
    "Training Efficiency":  ["10", "13", "14", "16"],
    "Inference & Serving":  ["09", "15", "17"],
    "Post-Training / RL":   ["11", "12"],
    "Distributed Training": ["18", "20", "21", "22", "23", "24", "25", "26", "27", "28"],
    "Architectures":        ["29", "30", "31"],
}

# Overall confidence levels keyed by (min_pct_inclusive, max_pct_inclusive).
CONFIDENCE_LEVELS: list[tuple[int, int, str, str]] = [
    (0,   0,   "Not Started",     "Haven't solved anything yet — pick an exercise and begin."),
    (1,   20,  "Just Warming Up", "First reps done; most ground still to cover."),
    (21,  40,  "Building Basics", "Core gaps remain — keep working through the fundamentals."),
    (41,  60,  "Halfway There",   "Solid base — push through the second half."),
    (61,  80,  "Mostly Ready",    "Covering the bulk of it; a few areas still to shore up."),
    (81,  95,  "Well Prepared",   "Strong across the board — ready for most interviews."),
    (96,  99,  "Nearly Complete", "Almost full coverage — close out the remaining exercises."),
    (100, 100, "Fully Prepared",  "Complete coverage across all topics."),
]

# Per-domain proficiency labels based on fraction of problems solved.
DOMAIN_LABELS: list[tuple[float, str]] = [
    (0.0,  "Not Started"),
    (0.01, "Developing"),
    (0.5,  "Proficient"),
    (0.8,  "Strong"),
    (1.0,  "Mastered"),
]

# One distinct color per domain — used to tint exercise numbers in the main
# table and as a swatch (■) beside each domain in the Prep Confidence section.
DOMAIN_COLORS: dict[str, str] = {
    "Foundations":          "\033[94m",   # bright blue
    "Training Efficiency":  "\033[95m",   # bright magenta (pink)
    "Inference & Serving":  "\033[91m",   # bright red
    "Post-Training / RL":   "\033[93m",   # bright yellow
    "Distributed Training": "\033[92m",   # bright green
    "Architectures":        "\033[96m",   # bright cyan
}

# Reverse map: exercise num -> domain color
_EXERCISE_COLOR: dict[str, str] = {
    n: DOMAIN_COLORS[domain]
    for domain, nums in DOMAINS.items()
    for n in nums
}

BAR_WIDTH = 18


class _ProblemCollector:
    """A pytest plugin that tracks pass/fail per test class (= problem)."""

    def __init__(self):
        # class_name -> {"passed": int, "total": int}
        self.classes: dict[str, dict[str, int]] = {}

    def pytest_runtest_logreport(self, report):
        if report.when != "call":
            return
        # report.nodeid looks like "tests/test_01_tensor_ops.py::TestSoftmax::test_basic_1d"
        parts = report.nodeid.split("::")
        class_name = parts[1] if len(parts) >= 3 else "_top_level"

        if class_name not in self.classes:
            self.classes[class_name] = {"passed": 0, "total": 0}
        self.classes[class_name]["total"] += 1
        if report.passed:
            self.classes[class_name]["passed"] += 1

    def problems_solved(self) -> int:
        """Number of classes where ALL tests passed."""
        return sum(1 for c in self.classes.values() if c["passed"] == c["total"] and c["total"] > 0)

    def problems_total(self) -> int:
        """Total number of test classes."""
        return len(self.classes)

    def tests_passed(self) -> int:
        return sum(c["passed"] for c in self.classes.values())

    def tests_total(self) -> int:
        return sum(c["total"] for c in self.classes.values())


def _run_tests_for_file(filepath: str) -> _ProblemCollector:
    """Run pytest on a single file and return the collector."""
    collector = _ProblemCollector()
    devnull = open(os.devnull, "w")
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = devnull, devnull
    try:
        pytest.main(
            [filepath, "--tb=no", "--no-header", "-q", "-p", "no:cacheprovider"],
            plugins=[collector],
        )
    except Exception:
        pass
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        devnull.close()
    return collector


def _confidence_level(pct: int) -> tuple[str, str]:
    """Return (level_name, description) for the given solved percentage."""
    for lo, hi, name, desc in reversed(CONFIDENCE_LEVELS):
        if pct >= lo:
            return name, desc
    return CONFIDENCE_LEVELS[0][2], CONFIDENCE_LEVELS[0][3]


def _domain_label(solved: int, total: int) -> str:
    """Return a proficiency label for a single domain."""
    if total == 0:
        return "N/A"
    frac = solved / total
    label = DOMAIN_LABELS[0][1]
    for threshold, name in DOMAIN_LABELS:
        if frac >= threshold:
            label = name
    return label


def _bar(passed: int, total: int) -> str:
    if total == 0:
        pct = 0
    else:
        pct = passed / total
    filled = round(BAR_WIDTH * pct)
    empty = BAR_WIDTH - filled
    if not _supports_color():
        return "#" * filled + "." * empty + f" {pct:>4.0%}"
    if filled == BAR_WIDTH:
        bar = GREEN + "#" * filled + RESET
    elif filled > 0:
        bar = GREEN + "#" * filled + RESET + DIM + "." * empty + RESET
    else:
        bar = DIM + "." * empty + RESET
    return bar + f" {pct:>4.0%}"


def main():
    project_root = os.path.dirname(os.path.abspath(__file__))
    test_dir = os.path.join(project_root, "tests")
    test_files = sorted(glob.glob(os.path.join(test_dir, "test_*.py")))

    if not test_files:
        print("No test files found in tests/")
        sys.exit(1)

    results: dict[str, _ProblemCollector] = {}
    for filepath in test_files:
        match = re.search(r"test_(\d{2})_", os.path.basename(filepath))
        if not match:
            continue
        num = match.group(1)
        results[num] = _run_tests_for_file(filepath)

    # Print scoreboard
    col_num, col_name, col_prob, col_tests, col_bar = 4, 26, 12, 12, 24
    header = (
        f"{'#':>{col_num - 1}} "
        f"| {'Exercise':<{col_name - 2}}"
        f"| {'Problems':<{col_prob - 1}}"
        f"| {'Tests':<{col_tests - 1}}"
        f"| Progress"
    )
    sep = "-" * col_num + "|" + "-" * col_name + "|" + "-" * col_prob + "|" + "-" * col_tests + "|" + "-" * col_bar

    use_color = _supports_color()

    def _colorize(text: str, color: str) -> str:
        return color + text + RESET if use_color and color else text

    print()
    print(_colorize("Exercise Progress", BOLD))
    print(_colorize("=================", BOLD))
    print()
    print(header)
    print(sep)

    total_prob_solved = 0
    total_prob = 0
    total_tests_passed = 0
    total_tests = 0

    for num in sorted(EXERCISE_NAMES.keys()):
        name = EXERCISE_NAMES[num]
        c = results.get(num)
        if c:
            ps, pt = c.problems_solved(), c.problems_total()
            ts, tt = c.tests_passed(), c.tests_total()
        else:
            ps, pt, ts, tt = 0, 0, 0, 0

        total_prob_solved += ps
        total_prob += pt
        total_tests_passed += ts
        total_tests += tt

        prob_str = f"{ps}/{pt}"
        test_str = f"{ts}/{tt}"
        bar = _bar(ps, pt)

        if use_color:
            if pt > 0 and ps == pt:
                row_color = GREEN
            elif ps > 0:
                row_color = YELLOW
            else:
                row_color = ""
        else:
            row_color = ""

        if use_color:
            d_color = _EXERCISE_COLOR.get(num, "")
            num_cell = d_color + f" {num} " + RESET
        else:
            num_cell = f" {num} "

        rest_text = (
            f"| {name:<{col_name - 2}}"
            f"| {prob_str:>{col_prob - 2}} "
            f"| {test_str:>{col_tests - 2}} "
            f"| "
        )
        print(num_cell + _colorize(rest_text, row_color) + bar)

    print(sep)
    prob_str = f"{total_prob_solved}/{total_prob}"
    test_str = f"{total_tests_passed}/{total_tests}"
    bar = _bar(total_prob_solved, total_prob)
    total_text = (
        f"{'':>{col_num - 1}} "
        f"| {'TOTAL':<{col_name - 2}}"
        f"| {prob_str:>{col_prob - 2}} "
        f"| {test_str:>{col_tests - 2}} "
        f"| "
    )
    print(_colorize(total_text, BOLD) + bar)
    print()

    # ------------------------------------------------------------------
    # Confidence Report
    # ------------------------------------------------------------------
    overall_pct = round(100 * total_prob_solved / total_prob) if total_prob else 0
    level_name, level_desc = _confidence_level(overall_pct)

    print(_colorize("Prep Confidence", BOLD))
    print(_colorize("===============", BOLD))
    print()

    level_label = f"  Level : {level_name}  ({overall_pct}%)"
    print(_colorize(level_label, BOLD if use_color else ""))
    print(f"  {level_desc}")
    print()

    # Domain breakdown
    DOMAIN_COL = 22
    LABEL_COL  = 13
    MINI_BAR   = 10

    print(f"  {'Domain':<{DOMAIN_COL}} {'Progress':<{MINI_BAR + 7}} {'Status':<{LABEL_COL}}")
    print("  " + "-" * (DOMAIN_COL + MINI_BAR + LABEL_COL + 9))

    weak_domains: list[str] = []

    for domain, nums in DOMAINS.items():
        d_solved = sum(results[n].problems_solved() for n in nums if n in results)
        d_total  = sum(results[n].problems_total()  for n in nums if n in results)
        frac     = d_solved / d_total if d_total else 0
        label    = _domain_label(d_solved, d_total)

        # Mini bar (10 chars)
        filled_mini = round(MINI_BAR * frac)
        empty_mini  = MINI_BAR - filled_mini
        if use_color:
            if filled_mini == MINI_BAR:
                mini = GREEN + "#" * filled_mini + RESET
            elif filled_mini > 0:
                mini = GREEN + "#" * filled_mini + RESET + DIM + "." * empty_mini + RESET
            else:
                mini = DIM + "." * empty_mini + RESET
        else:
            mini = "#" * filled_mini + "." * empty_mini

        frac_str = f"{d_solved}/{d_total}"

        if use_color:
            if label == "Mastered":
                label_colored = GREEN + label + RESET
            elif label in ("Proficient", "Strong"):
                label_colored = YELLOW + label + RESET
            else:
                label_colored = DIM + label + RESET
            d_color = DOMAIN_COLORS.get(domain, "")
            swatch = d_color + "■" + RESET + " "
        else:
            label_colored = label
            swatch = ""

        print(f"  {swatch}{domain:<{DOMAIN_COL}} {mini} {frac_str:<6} {label_colored}")

        if frac < 0.5 and d_total > 0:
            weak_domains.append(domain)

    print()

    # Focus recommendation
    if overall_pct == 100:
        focus_line = "All domains mastered. You are interview-ready."
    elif weak_domains:
        focus_line = "Focus next on: " + ", ".join(weak_domains)
    else:
        focus_line = "All domains at least 50% — keep pushing to master each one."

    print(f"  {focus_line}")
    print()


if __name__ == "__main__":
    main()
