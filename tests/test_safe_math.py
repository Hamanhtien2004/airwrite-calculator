import unittest

from core.math_recognizer import safe_eval_math


class SafeMathTests(unittest.TestCase):
    def test_acceptance_expressions_and_precedence(self):
        examples = {
            "25+14": "39", "12*8": "96", "2+3*4": "14",
            "(2+3)*4": "20", "-(2+3)": "-5", "8/-2": "-4",
            "2--3": "5", "0.1+0.2": "0.3", "1/8": "0.125",
        }
        for expression, expected in examples.items():
            with self.subTest(expression=expression):
                self.assertEqual(safe_eval_math(expression), expected)

    def test_normalizes_visual_operators(self):
        for expression in ("12×8", "12x8", "12X8"):
            self.assertEqual(safe_eval_math(expression), "96")
        for expression in ("12÷3", "12:3"):
            self.assertEqual(safe_eval_math(expression), "4")
        self.assertEqual(safe_eval_math(" 25 − 14 "), "11")

    def test_empty_and_user_errors(self):
        self.assertEqual(safe_eval_math(" \n"), "Empty")
        for expression in ("25+", "*2", "2..3", "(1+2", "2 3+", "="):
            self.assertEqual(safe_eval_math(expression), "Invalid Expression")
        for expression in ("1/0", "0/0", "7/(3-3)"):
            self.assertEqual(safe_eval_math(expression), "Error: Div by 0")

    def test_rejects_python_execution_and_unsupported_syntax(self):
        expressions = [
            "__import__('os').system('echo unsafe')", "open('x')", "True+1",
            "[1][0]", "(1).__class__", "2**8", "8//2", "2%1", "1<<2",
            "1 or 2", "lambda:1", "1j", "float('inf')", "1e10", "...",
        ]
        for expression in expressions:
            with self.subTest(expression=expression):
                self.assertEqual(safe_eval_math(expression), "Invalid Expression")

    def test_resource_bounds_and_non_text(self):
        for expression in ("9" * 101, "1+" * 65 + "1", "+" * 40 + "1", None, 1):
            with self.subTest(expression=expression):
                self.assertEqual(safe_eval_math(expression), "Invalid Expression")


if __name__ == "__main__":
    unittest.main()
