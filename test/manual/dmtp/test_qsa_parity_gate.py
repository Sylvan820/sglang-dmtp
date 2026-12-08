"""Check actual parity and async-commit predicates without GPU dependencies."""

import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3] / "python/sglang/srt/speculative"
FLAGS = {
    "SGLANG_DMTP_QSA_" + key: "0"
    for key in (
        "PARITY_CHECK",
        "CHECK_ALL",
        "RECHECK_ALL",
        "WARN_RECHECK",
    )
}


def method(filename, name):
    return next(
        n
        for n in ast.walk(ast.parse((ROOT / filename).read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == name
    )


def assignment(filename, function, name):
    return next(
        n.value
        for n in ast.walk(method(filename, function))
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
    )


def evaluate(node, **scope):
    return eval(
        compile(ast.Expression(node), "<actual runtime gate>", "eval"),
        dict(os=os, **scope),
    )


class ParityGateTest(unittest.TestCase):
    def setUp(self):
        flags = patch.dict(os.environ, FLAGS)
        flags.start()
        self.addCleanup(flags.stop)

    def test_native_decode_first_shape_is_opt_in_b1_to_b32(self):
        first = assignment("dmtp_qsa_native.py", "forward", "initial_check")
        gate = assignment("dmtp_qsa_native.py", "forward", "first")
        for bs in range(1, 33):
            owner = NS(graph=NS(checked=set()))
            for flag in (None, *FLAGS):
                with (
                    self.subTest(bs=bs, flag=flag),
                    patch.dict(os.environ, {} if flag is None else {flag: "1"}),
                ):
                    initial = evaluate(first, self=owner, bs=bs)
                    self.assertEqual(initial, flag == "SGLANG_DMTP_QSA_PARITY_CHECK")
                    self.assertEqual(
                        evaluate(gate, initial_check=initial), flag in tuple(FLAGS)[:3]
                    )
                    owner.graph.checked.add(bs)
                    initial = evaluate(first, self=owner, bs=bs)
                    self.assertFalse(initial)
                    self.assertEqual(
                        evaluate(gate, initial_check=initial), flag in tuple(FLAGS)[1:3]
                    )
                    owner.graph.checked.clear()

    def test_kv_only_and_draft_tail_rechecks(self):
        cases = (
            (
                "dmtp_qsa_native.py",
                "_forward_kv_only_checked",
                "check",
                "kv_only_checked",
                (1, 4096, (True,)),
            ),
            ("dmtp_qsa_worker.py", "proposal", "need_check", "df_checked", 2),
        )
        for filename, function, variable, checked, key in cases:
            node = assignment(filename, function, variable)
            owner = NS(**{checked: set()})
            for flag in (None, *tuple(FLAGS)[:3]):
                with (
                    self.subTest(function=function, flag=flag),
                    patch.dict(os.environ, {} if flag is None else {flag: "1"}),
                ):
                    self.assertEqual(
                        evaluate(node, self=owner, key=key, bs=key), flag is not None
                    )
                    getattr(owner, checked).add(key)
                    self.assertEqual(
                        evaluate(node, self=owner, key=key, bs=key),
                        flag in tuple(FLAGS)[1:3],
                    )
                    getattr(owner, checked).clear()

    def test_async_commit_does_not_wait_for_disabled_parity(self):
        gate = assignment("dmtp_qsa_worker.py", "commit_async", "can_overlap")
        graph = NS(checked=set())
        scope = dict(
            self=NS(two_graphs=True, batched_state=True, gpu_commit=True),
            graph=graph,
            bs=1,
            candidates=NS(is_cuda=True),
        )
        self.assertTrue(evaluate(gate, **scope))
        with patch.dict(os.environ, {"SGLANG_DMTP_QSA_PARITY_CHECK": "1"}):
            self.assertFalse(evaluate(gate, **scope))
            graph.checked.add(1)
            self.assertTrue(evaluate(gate, **scope))
        for flag in tuple(FLAGS)[1:3]:
            with patch.dict(os.environ, {flag: "1"}):
                self.assertFalse(evaluate(gate, **scope))
        self.assertFalse(evaluate(gate, **dict(scope, candidates=NS(is_cuda=False))))

    def test_first_explicit_failure_remains_strict_with_warn(self):
        node = method("dmtp_qsa_native.py", "forward")
        gate = next(
            n.test
            for n in ast.walk(node)
            if isinstance(n, ast.If)
            and "SGLANG_DMTP_QSA_WARN_RECHECK" in ast.unparse(n.test)
        )
        owner = NS(graph=NS(checked=set()))
        with patch.dict(os.environ, {"SGLANG_DMTP_QSA_WARN_RECHECK": "1"}):
            self.assertTrue(evaluate(gate, self=owner, bs=1))
            owner.graph.checked.add(1)
            self.assertFalse(evaluate(gate, self=owner, bs=1))


if __name__ == "__main__":
    unittest.main()
