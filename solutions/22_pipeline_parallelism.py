"""
Solution 22: Pipeline Parallelism
"""


def assign_layers_to_stages(num_layers: int, num_stages: int) -> list[list[int]]:
    base = num_layers // num_stages
    remainder = num_layers % num_stages
    stages = []
    layer_idx = 0
    for s in range(num_stages):
        count = base + (1 if s < remainder else 0)
        stages.append(list(range(layer_idx, layer_idx + count)))
        layer_idx += count
    return stages


def gpipe_bubble_fraction(num_stages: int, num_microbatches: int) -> float:
    return (num_stages - 1) / (num_stages - 1 + num_microbatches)


def gpipe_clock_cycles(num_stages: int, num_microbatches: int) -> int:
    return 2 * (num_stages + num_microbatches - 1)


def gpipe_schedule(
    num_stages: int,
    num_microbatches: int,
) -> list[tuple[int, int, str]]:
    schedule = []
    # Forward: micro-batches 0..M-1, each flowing through stages 0..P-1
    for m in range(num_microbatches):
        for s in range(num_stages):
            schedule.append((s, m, "F"))
    # Backward: micro-batches 0..M-1, each flowing through stages P-1..0
    for m in range(num_microbatches):
        for s in range(num_stages - 1, -1, -1):
            schedule.append((s, m, "B"))
    return schedule


def peak_pipeline_activations(
    num_stages: int,
    num_microbatches: int,
    bytes_per_microbatch: int,
) -> int:
    # GPipe stores all M microbatch activations before starting backward.
    return num_microbatches * bytes_per_microbatch
