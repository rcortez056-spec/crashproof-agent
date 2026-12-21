import hashlib
import unittest
from pathlib import Path

VENDOR = Path(__file__).resolve().parent.parent / "crashproof_agent" / "_vendor"


class TestVendored(unittest.TestCase):
    def test_vendored_files_are_unchanged(self):
        want = (VENDOR / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
        have = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(VENDOR).as_posix()}"
                for p in sorted(VENDOR.rglob("*.py"))]
        self.assertEqual(have, want, "a vendored file was edited or added; vendored code is copied unchanged")

    def test_the_four_packages_import(self):
        from crashproof_agent._vendor import context_compactor, guarded_agent_runner, json_repair, similar_prompt_cache
        self.assertEqual(json_repair.repair("{'a': 1,}").text, '{"a":1}')
        self.assertIn("messages", context_compactor.compact([{"role": "user", "content": "hi"}], 100))
        self.assertIsNotNone(similar_prompt_cache.SimilarCache)
        self.assertIsNotNone(guarded_agent_runner.Watchdog)

    def test_the_standard_library_is_all_that_is_imported(self):
        import ast
        import sys
        allowed = set(sys.stdlib_module_names) | {"crashproof_agent"}
        for path in (VENDOR.parent).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module.split(".")[0]]
                for name in names:
                    self.assertIn(name, allowed, f"{path.name} imports {name}, which is not in the standard library")


if __name__ == "__main__":
    unittest.main()
