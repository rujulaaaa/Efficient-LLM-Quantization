"""Rate-distortion bit allocation across every row of every matrix.

With entropy-coded uniform quantization, a row with step ``d`` and
sensitivity ``S`` costs about ``S d^2 / 12`` in expected loss and
``columns * (h - log2 d)`` bits. Minimising total loss for a total size gives
equal slopes everywhere, i.e. one Lagrange multiplier ``lam`` with

    d = sqrt(lam * columns / S).

``S`` combines the output-side Fisher weight of the row with GPTQ's
input-side error trace, both per token, so it is comparable across layers.
A single ``lam`` therefore sets every step size in the model, and the planner
only has to find the ``lam`` that meets the byte budget. Rate curves are
measured with round-to-nearest on a sample of rows; while GPTQ runs, a
feedback loop corrects ``lam`` using the bytes actually produced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .entropy import assign_buckets, bucket_histograms, histogram_bytes
from .quantize import centroid_offset, rotate, rtn_codes

MIN_STEP_FRACTION = 2.0**-12  # finest step, relative to the row's RMS
MAX_STEP_FRACTION = 8.0  # coarser than this every code is already zero
CURVE_POINTS = 40


@dataclass
class TensorPlan:
    name: str
    columns: int
    sensitivity: torch.Tensor  # [rows], float64, loss per unit squared step / 12
    rms: torch.Tensor  # [rows], RMS of each row (rotation invariant)
    max_step: torch.Tensor | None = None  # optional per-row cap on the step
    lambdas: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    curve: torch.Tensor = field(default_factory=lambda: torch.zeros(0))  # bytes

    def steps(self, lam: float) -> torch.Tensor:
        """Per-row step sizes for multiplier ``lam``, rounded to float16."""
        step = torch.sqrt(lam * self.columns / self.sensitivity.double())
        step = torch.minimum(step, self.rms.double() * MAX_STEP_FRACTION)
        if self.max_step is not None:
            step = torch.minimum(step, self.max_step.double())
        step = torch.maximum(step, (self.rms.double() * MIN_STEP_FRACTION).clamp_min(2.0**-24))
        return step.to(torch.float16).float().clamp_min(2.0**-24)

    def lambda_range(self) -> tuple[float, float]:
        """Multipliers that put the median row at the finest and coarsest steps."""
        scale = (self.sensitivity.double() / self.columns).median()
        fine = float((self.rms.double() * MIN_STEP_FRACTION).median() ** 2 * scale)
        coarse = float((self.rms.double() * MAX_STEP_FRACTION).median() ** 2 * scale)
        return max(fine, 1e-300), max(coarse, 1e-300)

    def predict(self, lam: float) -> float:
        """Interpolated size in bytes, log-log between measured curve points."""
        logs = torch.log(self.lambdas)
        target = math.log(lam)
        if target <= logs[0]:
            return float(self.curve[0])
        if target >= logs[-1]:
            return float(self.curve[-1])
        upper = int(torch.searchsorted(logs, torch.tensor(target, dtype=logs.dtype)))
        lower = upper - 1
        fraction = (target - logs[lower]) / (logs[upper] - logs[lower])
        size = torch.log(self.curve[lower]) * (1 - fraction) + torch.log(self.curve[upper]) * fraction
        return float(torch.exp(size))


def smooth_rows(fisher: torch.Tensor, weight: float) -> torch.Tensor:
    """Geometric blend of per-row Fisher with its mean: ``weight`` 1 trusts rows fully."""
    fisher = fisher.double().clamp_min(1e-30)
    mean = fisher.mean()
    return fisher.pow(weight) * mean.pow(1.0 - weight)


def global_grid(plans: list[TensorPlan]) -> torch.Tensor:
    lows, highs = zip(*(plan.lambda_range() for plan in plans))
    return torch.logspace(
        math.log10(min(lows)), math.log10(max(highs)), CURVE_POINTS, dtype=torch.float64
    )


@torch.no_grad()
def measure_curve(
    plan: TensorPlan,
    weight: torch.Tensor,
    grid: torch.Tensor,
    device: str,
    row_chunk: int = 32768,
) -> None:
    """Fill ``plan.curve`` with exact round-to-nearest sizes over all rows."""
    rows = weight.shape[0]
    steps = [plan.steps(lam) for lam in grid.tolist()]
    buckets = [assign_buckets(plan.rms.double() / step.double()) for step in steps]
    histograms = [None] * len(steps)
    for start in range(0, rows, row_chunk):
        end = min(start + row_chunk, rows)
        rotated = rotate(weight[start:end].to(device))
        rms = plan.rms[start:end].to(device)
        for index, step_all in enumerate(steps):
            step = step_all[start:end].to(device)
            codes = rtn_codes(rotated, step, centroid_offset(rms / step))
            counts = bucket_histograms(codes, buckets[index][start:end].to(device))
            histograms[index] = counts if histograms[index] is None else histograms[index] + counts
    sizes = [histogram_bytes(counts, rows) for counts in histograms]
    plan.lambdas = grid.clone()
    plan.curve = torch.tensor(sizes, dtype=torch.float64).clamp_min(1.0)


def solve_lambda(plans: list[TensorPlan], budget: float, ratio: float = 1.0) -> float:
    """Smallest ``lam`` (finest steps) whose predicted total fits ``budget``."""
    if not plans:
        return 1.0
    grid = plans[0].lambdas
    low, high = math.log(float(grid[0])), math.log(float(grid[-1]))

    def total(log_lam: float) -> float:
        return ratio * sum(plan.predict(math.exp(log_lam)) for plan in plans)

    if total(high) > budget:
        return math.exp(high)
    if total(low) <= budget:
        return math.exp(low)
    for _ in range(60):
        middle = (low + high) / 2
        if total(middle) > budget:
            low = middle
        else:
            high = middle
    return math.exp(high)


class RateController:
    """Re-plans ``lam`` after every layer from the bytes actually produced."""

    def __init__(self, plans: list[TensorPlan], budget: float, initial_ratio: float = 1.0):
        self.remaining = {plan.name: plan for plan in plans}
        self.budget = budget
        self.used = 0.0
        self.predicted_done = 0.0
        self.initial_ratio = initial_ratio

    @property
    def ratio(self) -> float:
        """Actual over predicted bytes so far (GPTQ codes are a little wider than RTN)."""
        if self.predicted_done <= 0:
            return self.initial_ratio
        return self.used / self.predicted_done

    def next_lambda(self) -> float:
        return solve_lambda(list(self.remaining.values()), self.budget - self.used, self.ratio)

    def record(self, name: str, lam: float, actual_bytes: float) -> None:
        plan = self.remaining.pop(name)
        self.predicted_done += plan.predict(lam)
        self.used += actual_bytes
