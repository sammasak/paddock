"""perf:bench's server-side timings from canned /metrics text. No runner, no GPU."""

import unittest

import paddock_perf as perf

MODEL = "Qwen4-35B-A3B-UD-Q4_K_M"


def series(metric: str, model: str, origin: str, s: float, n: int, prompt: str | None = None) -> str:
    labels = (
        f'gen_ai_operation_name="chat",gen_ai_provider_name="paddock",gen_ai_request_model="{model}",origin="{origin}"'
    )
    if prompt:
        labels += f',prompt="{prompt}"'
    return f'{metric}_bucket{{{labels},le="+Inf"}} {n}\n{metric}_sum{{{labels}}} {s}\n{metric}_count{{{labels}}} {n}\n'


TTFT = "gen_ai_server_time_to_first_token_seconds"
TPOT = "gen_ai_server_time_per_output_token_seconds"
# Another client's live series sorts before the bench's and does not move during the run.
OTHER = series(TTFT, "Agent", "live", 40.0, 5, "fresh") + series(TPOT, "Agent", "live", 2.0, 5)
BEFORE = (
    OTHER
    + series(TTFT, MODEL, "live", 3.0, 2, "resumed")
    + series(TTFT, MODEL, "batch", 9.0, 1, "fresh")
    + series(TPOT, MODEL, "live", 0.15, 2)
)
AFTER = (
    OTHER
    + series(TTFT, MODEL, "live", 3.0, 2, "resumed")
    + series(TTFT, MODEL, "batch", 9.0, 1, "fresh")
    + series(TTFT, MODEL, "live", 12.0, 3, "fresh")
    + series(TPOT, MODEL, "live", 0.375, 5)
)


def turns(n: int, cached: int = 0) -> list[perf.Turn]:
    return [perf.Turn(657, cached if i == 0 else 0, 64, 4.0, 4.8) for i in range(n)]


class MetricsDeltaTests(unittest.TestCase):
    def test_reads_the_bench_models_live_chat_series(self):
        delta = perf.metrics_delta(BEFORE, AFTER, MODEL, turns(3))
        self.assertAlmostEqual(delta["server_ttft_s"], 4.0)
        self.assertAlmostEqual(delta["server_tpot_s"], 0.075)

    def test_count_other_than_the_runs_is_unavailable(self):
        delta = perf.metrics_delta(BEFORE, AFTER, MODEL, turns(4))
        self.assertEqual(delta, {"server_ttft_s": None, "server_tpot_s": None})

    def test_series_missing_after_the_run_is_unavailable(self):
        self.assertEqual(
            perf.metrics_delta(OTHER, OTHER, MODEL, turns(3)), {"server_ttft_s": None, "server_tpot_s": None}
        )

    def test_a_cached_turn_leaves_the_server_ttft_unavailable(self):
        # Three fresh observations moved, as if a concurrent client's fresh turn stood in for our cached one.
        delta = perf.metrics_delta(BEFORE, AFTER, MODEL, turns(3, cached=4096))
        self.assertIsNone(delta["server_ttft_s"])
        self.assertAlmostEqual(delta["server_tpot_s"], 0.075)


if __name__ == "__main__":
    unittest.main()
