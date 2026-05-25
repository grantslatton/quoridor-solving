#!/usr/bin/env python3
import argparse
import csv
import heapq
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


# The TSV log is both the progress record and the resume database.
HEADER = [
    "completed_at",
    "width",
    "height",
    "walls",
    "elapsed_s",
    "status",
    "method",
    "winner",
    "depth",
    "nodes",
    "result",
]


@dataclass(frozen=True, order=True)
# A case is one board geometry plus a per-player wall count.
class Case:
    width: int
    height: int
    walls: int


# Parse runner controls; defaults reproduce the area <= 28 frontier search.
def parse_args():
    parser = argparse.ArgumentParser()
    # Store attempts in a TSV so interrupted runs can resume.
    parser.add_argument("--log", default="pareto-frontier.tsv")
    # The Rust binary solves one case per process.
    parser.add_argument("--bin", default="target/release/solve_custom")
    # The frontier starts from the smallest nontrivial board unless overridden.
    parser.add_argument("--start-width", type=int, default=3)
    parser.add_argument("--start-height", type=int, default=3)
    parser.add_argument("--start-walls", type=int, default=0)
    # Bounds keep exploratory runs from wandering into unsupported or too-large cases.
    parser.add_argument("--max-width", type=int, default=9)
    parser.add_argument("--max-height", type=int, default=9)
    parser.add_argument("--max-walls", type=int, default=10)
    parser.add_argument("--max-area", type=int, default=28)
    # max-cases=0 means run until the heap is empty.
    parser.add_argument("--max-cases", type=int, default=0)
    # A per-case timeout lets the frontier skip slow boundary cases.
    parser.add_argument("--case-timeout-seconds", type=float, default=0.0)
    # no-build is useful when the binary was already compiled by a prior check.
    parser.add_argument("--no-build", action="store_true")
    return parser.parse_args()


# Decide whether a case is inside the requested search region and mask representation.
def allowed(case, args):
    return (
        2 <= case.width <= args.max_width
        and 2 <= case.height <= args.max_height
        and 0 <= case.walls <= args.max_walls
        and case.width * case.height <= args.max_area
        and 2 * (case.width - 1) * (case.height - 1) <= 128
    )


# Frontier expansion only increases one dimension or wall count at a time.
def children(case):
    return (
        Case(case.width + 1, case.height, case.walls),
        Case(case.width, case.height + 1, case.walls),
        Case(case.width, case.height, case.walls + 1),
    )


# Read prior attempts so reruns continue from the existing TSV.
def read_log(path):
    attempted = set()
    solved = []
    # First run creates the file with a header and no completed cases.
    if not path.exists():
        with path.open("w", newline="") as file:
            csv.writer(file, delimiter="\t").writerow(HEADER)
        return attempted, solved
    # Existing logs mark all rows attempted, but only successful rows expand the frontier.
    with path.open(newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            case = Case(int(row["width"]), int(row["height"]), int(row["walls"]))
            attempted.add(case)
            # Only solved parents imply their children are worth queueing next.
            if row["status"] == "0":
                solved.append((case, float(row["elapsed_s"])))
    return attempted, solved


# Pull stable fields out of the Rust key=value output.
def parse_result(text):
    fields = dict(part.split("=", 1) for part in text.split() if "=" in part)
    return (
        fields.get("method", ""),
        fields.get("winner", ""),
        fields.get("depth", ""),
        fields.get("nodes", ""),
    )


# Run one solver process and normalize stdout into a single log field.
def run_case(case, args):
    start = time.monotonic()
    # Timeouts are optional because small smoke tests should not need extra policy.
    try:
        result = subprocess.run(
            [args.bin, str(case.width), str(case.height), str(case.walls)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=args.case_timeout_seconds or None,
        )
        status = result.returncode
        output = result.stdout
    # A timeout is logged as status 124, matching the common shell convention.
    except subprocess.TimeoutExpired:
        status = 124
        output = ""
    return time.monotonic() - start, status, " ".join(output.split())


# Queue a case unless it has already been attempted or is outside bounds.
def push(heap, attempted, case, priority, args):
    # The heap may contain duplicates; attempted filtering makes that harmless.
    if case in attempted or not allowed(case, args):
        return
    # Priority is inherited from parent solve time so cheap regions expand first.
    heapq.heappush(heap, (priority, case))


# Drive the frontier search and append one TSV row per attempted case.
def main():
    args = parse_args()
    # Build once up front unless caller is managing compilation separately.
    if not args.no_build:
        subprocess.run(["cargo", "build", "--release"], check=True)

    # Load or initialize resumable progress.
    log = Path(args.log)
    attempted, solved = read_log(log)

    # Seed the heap from the start case plus children of all previously solved cases.
    heap = []
    start = Case(args.start_width, args.start_height, args.start_walls)
    push(heap, attempted, start, 0.0, args)
    # Reconstruct the frontier without re-running successful parents.
    for case, elapsed in solved:
        for child in children(case):
            push(heap, attempted, child, elapsed, args)

    completed = 0
    # Append-only logging preserves partial progress if the run is interrupted.
    with log.open("a", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        # Stop when no frontier remains or an explicit case budget is exhausted.
        while heap and (args.max_cases == 0 or completed < args.max_cases):
            _, case = heapq.heappop(heap)
            # Duplicate queued cases are ignored after the first attempt reaches the log.
            if case in attempted:
                continue

            # Solve, parse the structured fields, and persist the full raw result too.
            elapsed, status, result = run_case(case, args)
            method, winner, depth, nodes = parse_result(result)
            writer.writerow(
                [
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    case.width,
                    case.height,
                    case.walls,
                    f"{elapsed:.3f}",
                    status,
                    method,
                    winner,
                    depth,
                    nodes,
                    result,
                ]
            )
            file.flush()
            attempted.add(case)
            # Mirror progress to stdout for live terminal monitoring.
            print(
                result
                or f"width={case.width} height={case.height} walls={case.walls} status={status}",
                flush=True,
            )

            # Only solved cases expand the frontier; failed or timed-out cases are boundaries.
            if status == 0:
                for child in children(case):
                    push(heap, attempted, child, elapsed, args)
            completed += 1


# Keep import side effects nil; running as a script starts the frontier.
if __name__ == "__main__":
    main()
