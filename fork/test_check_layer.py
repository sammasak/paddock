"""fork:check-layer against a throwaway three-layer repository: a clean layer passes, a planted wrong-layer commit
fails naming the file and its owner, a conflict with the mirror fails. No network."""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import check_layer

LAYERS = """
mirror = "M"

[[layer]]
name = "M"
branch = "mirror"
base = ""
paths = []
budget = { files = 0, lines = 0 }

[[layer]]
name = "N"
branch = "nix"
base = "M"
paths = ["nix/*"]
budget = { files = 2, lines = 10 }

[[layer]]
name = "P"
branch = "perf"
base = "N"
paths = ["perf/*"]
budget = { files = 2, lines = 10 }
"""


class CheckLayer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, cwd)
        self.layers = self.root / "layers"
        self.layers.write_text(LAYERS)
        self.git("init", "-q", "-b", "mirror")
        self.commit("src.txt", "upstream\n")
        self.git("checkout", "-q", "-b", "nix")
        self.commit("nix/a.nix", "{ }\n")
        self.git("checkout", "-q", "-b", "perf")
        self.commit("perf/bench.py", "pass\n")

    def git(self, *args: str) -> None:
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        subprocess.run(["git", *args], check=True, env=env, capture_output=True)

    def commit(self, path: str, text: str) -> None:
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_text(text)
        self.git("add", path)
        self.git("commit", "-q", "-m", path)

    def run_check(self, name: str, *args: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = check_layer.main([name, *args, "--layers", str(self.layers)])
        return rc, err.getvalue()

    def test_a_layer_with_only_its_own_paths_passes(self) -> None:
        self.assertEqual(self.run_check("P"), (0, ""))
        self.assertEqual(self.run_check("N")[0], 0)

    def test_a_planted_wrong_layer_commit_names_the_file_and_its_owner(self) -> None:
        self.commit("nix/b.nix", "{ x = 1; }\n")
        rc, err = self.run_check("P")
        self.assertEqual(rc, 1)
        self.assertIn("nix/b.nix: outside P, owned by N", err)

    def test_a_file_no_layer_owns_is_named_too(self) -> None:
        self.commit("stray.txt", "x\n")
        rc, err = self.run_check("P")
        self.assertEqual(rc, 1)
        self.assertIn("stray.txt: outside P, owned by none", err)

    def test_a_conflict_with_the_mirror_fails(self) -> None:
        self.commit("src.txt", "ours\n")
        self.git("checkout", "-q", "mirror")
        self.commit("src.txt", "theirs\n")
        self.git("checkout", "-q", "perf")
        rc, err = self.run_check("P")
        self.assertEqual(rc, 1)
        self.assertIn("src.txt: conflicts with M", err)

    def test_a_branch_cut_from_an_upper_layer_fails_against_a_base_that_hides_it(self) -> None:
        self.git("checkout", "-q", "-b", "fix", "perf")
        self.commit("nix/b.nix", "{ x = 1; }\n")
        rc, err = self.run_check("N", "--tip", "fix", "--base", "perf")
        self.assertEqual(rc, 1)
        self.assertIn("perf/bench.py: since M, owned by upper layer P", err)

    def test_a_pr_head_is_checked_against_the_layer_its_base_branch_names(self) -> None:
        self.git("checkout", "-q", "-b", "pr", "nix")
        self.commit("nix/b.nix", "{ x = 1; }\n")
        self.assertEqual(self.run_check("nix", "--tip", "pr")[0], 0)
        self.commit("perf/b.py", "pass\n")
        rc, err = self.run_check("nix", "--tip", "pr")
        self.assertEqual(rc, 1)
        self.assertIn("perf/b.py: outside N, owned by P", err)

    def test_a_head_with_all_cannot_be_checked(self) -> None:
        self.assertEqual(self.run_check("all", "--tip", "perf")[0], 2)

    def test_over_budget_fails(self) -> None:
        self.commit("perf/big.py", "".join(f"x{i} = {i}\n" for i in range(20)))
        rc, err = self.run_check("P")
        self.assertEqual(rc, 1)
        self.assertIn("over budget", err)


if __name__ == "__main__":
    unittest.main()
