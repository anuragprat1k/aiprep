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

        row_text = (
            f" {num} "
            f"| {name:<{col_name - 2}}"
            f"| {prob_str:>{col_prob - 2}} "
            f"| {test_str:>{col_tests - 2}} "
            f"| "
        )
        print(_colorize(row_text, row_color) + bar)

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


if __name__ == "__main__":
    main()
