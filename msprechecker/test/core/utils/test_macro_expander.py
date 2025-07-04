import unittest

from ...core.utils.macro_expander import MacroExpander


class TestMacroExpander(unittest.TestCase):
    def setUp(self):
        self.config = {
            "root.value": "abc",
            "root.num": 123,
            "root.float": 1.23,
            "root.child.value": "xyz",
            "root.child.num": 456,
        }
        self.expander = MacroExpander(self.config, "root.child")

    def test_expand_var_absolute(self):
        self.assertEqual(
            self.expander.expand("${root.value}"),
            "abc"
        )
        self.assertEqual(
            self.expander.expand("${root.num}"),
            "int(123)"
        )

    def test_expand_var_relative(self):
        # context_path is "root.child"
        self.assertEqual(
            self.expander.expand("${.value}"),
            "xyz"
        )
        self.assertEqual(
            self.expander.expand("${.num}"),
            "int(456)"
        )
        self.assertEqual(
            self.expander.expand("${..value}"),
            "abc"
        )

    def test_expand_version(self):
        self.assertEqual(
            self.expander.expand("Version{1.2.3}"),
            "Version(1.2.3)"
        )
        self.assertEqual(
            self.expander.expand("foo Version{2.0.0} bar"),
            "foo Version(2.0.0) bar"
        )

    def test_expand_dict_and_list(self):
        expr = {
            "a": "${root.value}",
            "b": ["${root.num}", "Version{3.4.5}"]
        }
        result = self.expander.expand(expr)
        self.assertEqual(result["a"], "abc")
        self.assertEqual(result["b"][0], "int(123)")
        self.assertEqual(result["b"][1], "Version(3.4.5)")

    def test_invalid_var_empty(self):
        with self.assertRaises(ValueError):
            self.expander.expand("${}")

    def test_invalid_var_only_dots(self):
        with self.assertRaises(ValueError):
            self.expander.expand("${..}")

    def test_invalid_var_not_found(self):
        with self.assertRaises(ValueError):
            self.expander.expand("${root.unknown}")

    def test_invalid_relative_path(self):
        expander = MacroExpander(self.config, "root")
        with self.assertRaises(ValueError):
            expander.expand("${..value}")

    def test_set_context_path(self):
        self.expander.set_context_path("root")
        self.assertEqual(self.expander.context_path, "root")
