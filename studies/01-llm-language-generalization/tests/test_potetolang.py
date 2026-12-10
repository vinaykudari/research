"""Comprehensive unit test suite for the PotetoLang v1.0 interpreter."""

from __future__ import annotations

import os
import sys
import unittest

# Ensure project root is importable regardless of working directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from languages.potetolang import (
    BUILTINS,
    PotetoBoundsError,
    PotetoKeyError,
    PotetoLangError,
    PotetoMutabilityError,
    PotetoNameError,
    PotetoParseError,
    PotetoRecursionError,
    PotetoRedeclareError,
    PotetoRuntimeError,
    PotetoStepLimitError,
    PotetoTypeError,
    PotetoZeroDivError,
    evaluate_tests,
    parse,
    run_function,
    strict_equal,
)


def _run_expr(expr_code: str, max_steps: int = 300_000) -> object:
    src = f"craft solve [] <<\n    yield {expr_code} ~\n>>"
    return run_function(src, "solve", [], max_steps=max_steps)


class TestLiteralsAndComments(unittest.TestCase):
    def test_integers_and_negative_literals(self) -> None:
        self.assertEqual(_run_expr("0"), 0)
        self.assertEqual(_run_expr("42"), 42)
        self.assertEqual(_run_expr("-7"), -7)
        self.assertEqual(_run_expr("-0"), 0)
        self.assertEqual(_run_expr("123456789012345678901234567890"), 123456789012345678901234567890)

    def test_floats_and_negative_floats(self) -> None:
        self.assertEqual(_run_expr("3.14"), 3.14)
        self.assertEqual(_run_expr("-0.5"), -0.5)
        self.assertEqual(_run_expr("0.0"), 0.0)

    def test_strings_and_escapes(self) -> None:
        self.assertEqual(_run_expr('"hello"'), "hello")
        self.assertEqual(_run_expr('""'), "")
        self.assertEqual(_run_expr(r'"a\nb\tc\rd\"e\\f"'), 'a\nb\tc\rd"e\\f')
        self.assertEqual(_run_expr(r'"trailing_slash\\"'), "trailing_slash\\")
        self.assertEqual(_run_expr('";; not a comment"'), ";; not a comment")

    def test_booleans_and_nil(self) -> None:
        self.assertIs(_run_expr("yay"), True)
        self.assertIs(_run_expr("nay"), False)
        self.assertIs(_run_expr("nil"), None)

    def test_list_literals(self) -> None:
        self.assertEqual(_run_expr("{}"), [])
        self.assertEqual(_run_expr("{ 1 | 2 | 3 }"), [1, 2, 3])
        self.assertEqual(_run_expr("{ { 1 | 2 } | { \"a\" | yay | nil } }"), [[1, 2], ["a", True, None]])

    def test_map_literals(self) -> None:
        self.assertEqual(_run_expr("%{}"), {})
        self.assertEqual(_run_expr('%{ "a" => 1 | "b" => 2 }'), {"a": 1, "b": 2})
        # Duplicate key overwrites earlier value
        self.assertEqual(_run_expr('%{ "a" => 1 | "a" => 99 }'), {"a": 99})
        # Computed key and value
        self.assertEqual(_run_expr('%{ add[1 | 2] => mul[3 | 4] }'), {3: 12})

    def test_comments_full_inline_and_eof(self) -> None:
        src = (
            ";; leading comment\n"
            "craft solve [x] << ;; inline after block open\n"
            "    ;;; triple semicolon comment\n"
            "    add[x | 1] => y ~ ;; inline after statement\n"
            "    yield y ~\n"
            ">>\n"
            ";; trailing comment at EOF with no newline"
        )
        self.assertEqual(run_function(src, "solve", [41]), 42)


class TestBindingsScopingAndMutability(unittest.TestCase):
    def test_immutable_mutable_and_reassign(self) -> None:
        src = """
        craft solve [n] <<
            10 => k ~
            0 =>> acc ~
            add[acc | n] :=> acc ~
            add[acc | k] :=> acc ~
            yield acc ~
        >>
        """
        self.assertEqual(run_function(src, "solve", [5]), 15)

    def test_mutability_error_on_immutable_var(self) -> None:
        src = """
        craft solve [] <<
            1 => x ~
            2 :=> x ~
        >>
        """
        with self.assertRaises(PotetoMutabilityError):
            run_function(src, "solve", [])

    def test_mutability_error_on_function_param(self) -> None:
        src = """
        craft solve [x] <<
            add[x | 1] :=> x ~
            yield x ~
        >>
        """
        with self.assertRaises(PotetoMutabilityError):
            run_function(src, "solve", [5])

    def test_mutability_error_on_walk_variable(self) -> None:
        src = """
        craft solve [xs] <<
            walk xs => item <<
                0 :=> item ~
            >>
        >>
        """
        with self.assertRaises(PotetoMutabilityError):
            run_function(src, "solve", [[1, 2, 3]])

    def test_mutability_error_inner_immutable_shadows_outer_mutable(self) -> None:
        src = """
        craft solve [] <<
            1 =>> x ~
            when <<
                yay ? <<
                    2 => x ~
                    3 :=> x ~
                >>
            >>
        >>
        """
        with self.assertRaises(PotetoMutabilityError):
            run_function(src, "solve", [])

    def test_mutability_error_from_closure_on_outer_immutable(self) -> None:
        src = """
        craft solve [] <<
            10 => x ~
            craft bad [] <<
                20 :=> x ~
            >>
            call bad[] ~
        >>
        """
        with self.assertRaises(PotetoMutabilityError):
            run_function(src, "solve", [])

    def test_name_error_on_undeclared_reassign_and_read(self) -> None:
        src_reassign = """
        craft solve [] <<
            5 :=> ghost ~
        >>
        """
        with self.assertRaises(PotetoNameError):
            run_function(src_reassign, "solve", [])

        src_read = """
        craft solve [] <<
            yield missing_var ~
        >>
        """
        with self.assertRaises(PotetoNameError):
            run_function(src_read, "solve", [])

    def test_redeclare_errors_in_same_block(self) -> None:
        cases = [
            "craft solve [] << 1 => x ~ 2 => x ~ >>",
            "craft solve [] << 1 => x ~ 2 =>> x ~ >>",
            "craft solve [] << 1 =>> x ~ 2 => x ~ >>",
            "craft solve [] << 1 =>> x ~ 2 =>> x ~ >>",
            "craft solve [x] << 1 => x ~ >>",
            "craft solve [x | x] << yield x ~ >>",
            "craft solve [xs] << walk xs => x << 1 => x ~ >> >>",
            "craft solve [] << craft f [] << >> craft f [] << >> >>",
        ]
        for idx, src in enumerate(cases):
            args = [[1]] if "walk xs" in src else ([1] if "[x]" in src else ([1, 2] if "[x | x]" in src else []))
            with self.subTest(case=idx):
                with self.assertRaises(PotetoRedeclareError):
                    run_function(src, "solve", args)

    def test_inner_block_shadowing_and_fresh_loop_scope(self) -> None:
        src = """
        craft solve [] <<
            10 => x ~
            0 =>> total ~
            when <<
                yay ? <<
                    add[x | 5] => x ~
                    add[total | x] :=> total ~
                >>
            >>
            1 =>> i ~
            spin [le[i | 3]] <<
                mul[i | 2] => doubled ~
                add[total | doubled] :=> total ~
                add[i | 1] :=> i ~
            >>
            yield { x | total } ~
        >>
        """
        # x stays 10; total = 15 + (2 + 4 + 6) = 27
        self.assertEqual(run_function(src, "solve", []), [10, 27])


class TestArithmeticBuiltins(unittest.TestCase):
    def test_all_arithmetic_operations(self) -> None:
        self.assertEqual(_run_expr("add[3 | 4]"), 7)
        self.assertEqual(_run_expr("add[3 | 4.5]"), 7.5)
        self.assertEqual(_run_expr("sub[10 | 3]"), 7)
        self.assertEqual(_run_expr("sub[5 | -3]"), 8)
        self.assertEqual(_run_expr("mul[6 | -7]"), -42)
        self.assertEqual(_run_expr("div[7 | 2]"), 3)
        self.assertEqual(_run_expr("div[-7 | 2]"), -4)
        self.assertEqual(_run_expr("div[7.5 | 2]"), 3)
        self.assertIs(type(_run_expr("div[7.5 | 2]")), int)
        self.assertEqual(_run_expr("fdiv[7 | 2]"), 3.5)
        self.assertEqual(_run_expr("rem[7 | 3]"), 1)
        self.assertEqual(_run_expr("rem[-7 | 3]"), 2)
        self.assertEqual(_run_expr("rem[7 | -3]"), -2)
        self.assertEqual(_run_expr("pow[2 | 10]"), 1024)
        self.assertEqual(_run_expr("neg[5]"), -5)
        self.assertEqual(_run_expr("neg[-3.5]"), 3.5)
        self.assertEqual(_run_expr("abs[-9]"), 9)
        self.assertEqual(_run_expr("abs[-2.5]"), 2.5)
        self.assertEqual(_run_expr("min[8 | 3]"), 3)
        self.assertEqual(_run_expr("max[8 | 3]"), 8)

    def test_zero_division_errors(self) -> None:
        for expr in ["div[5 | 0]", "fdiv[5 | 0]", "fdiv[5 | 0.0]", "rem[5 | 0]", "pow[0 | -1]"]:
            with self.subTest(expr=expr):
                with self.assertRaises(PotetoZeroDivError):
                    _run_expr(expr)

    def test_arithmetic_rejects_booleans_strings_lists_and_complex(self) -> None:
        bad_exprs = [
            "add[yay | 1]",
            "add[1 | nay]",
            'add["a" | "b"]',
            "add[{1} | {2}]",
            "sub[yay | nay]",
            'mul["a" | 3]',
            "mul[{0} | 3]",
            "div[yay | 1]",
            "fdiv[1 | yay]",
            "rem[yay | 2]",
            "pow[yay | 2]",
            "pow[-1 | 0.5]",
            "neg[yay]",
            "abs[nay]",
            "min[yay | 2]",
            'min["a" | "b"]',
            "max[nay | 0]",
            'max["a" | "b"]',
        ]
        for expr in bad_exprs:
            with self.subTest(expr=expr):
                with self.assertRaises(PotetoTypeError):
                    _run_expr(expr)

    def test_arithmetic_arity_errors(self) -> None:
        for expr in ["add[1]", "add[1 | 2 | 3]", "neg[1 | 2]", "abs[]"]:
            with self.subTest(expr=expr):
                with self.assertRaises(PotetoTypeError):
                    _run_expr(expr)


class TestComparisonsAndStrictEquality(unittest.TestCase):
    def test_eq_and_neq_strict_types(self) -> None:
        self.assertIs(_run_expr("eq[1 | 1]"), True)
        self.assertIs(_run_expr("eq[1 | 1.0]"), True)
        self.assertIs(_run_expr("eq[yay | yay]"), True)
        self.assertIs(_run_expr("eq[nil | nil]"), True)
        self.assertIs(_run_expr("eq[{ 1 | 2 } | { 1 | 2 }]"), True)
        self.assertIs(_run_expr('eq[%{ "a" => 1 } | %{ "a" => 1 }]'), True)

        # Strict bool distinction!
        self.assertIs(_run_expr("eq[1 | yay]"), False)
        self.assertIs(_run_expr("eq[0 | nay]"), False)
        self.assertIs(_run_expr("neq[1 | yay]"), True)
        self.assertIs(_run_expr("neq[0 | nay]"), True)
        self.assertIs(_run_expr("eq[{ 1 | 0 } | { yay | nay }]"), False)
        self.assertIs(_run_expr('eq[%{ 1 => "a" } | %{ yay => "a" }]'), False)
        self.assertIs(_run_expr('eq[1 | "1"]'), False)
        self.assertIs(_run_expr("eq[nil | 0]"), False)

    def test_strict_equal_helper_directly(self) -> None:
        self.assertFalse(strict_equal(True, 1))
        self.assertFalse(strict_equal(False, 0))
        self.assertTrue(strict_equal(1, 1.0))
        self.assertFalse(strict_equal([1, False], [True, 0]))
        self.assertFalse(strict_equal({1: "a"}, {True: "a"}))
        self.assertTrue(strict_equal({"x": [1, True, None]}, {"x": [1, True, None]}))

    def test_ordering_comparisons(self) -> None:
        self.assertIs(_run_expr("lt[1 | 2]"), True)
        self.assertIs(_run_expr("lt[2 | 2]"), False)
        self.assertIs(_run_expr("le[2 | 2]"), True)
        self.assertIs(_run_expr("gt[3.5 | 3]"), True)
        self.assertIs(_run_expr("ge[3 | 3.0]"), True)
        self.assertIs(_run_expr('lt["apple" | "banana"]'), True)
        self.assertIs(_run_expr("lt[{ 1 | 2 } | { 1 | 3 }]"), True)
        self.assertIs(_run_expr("lt[{ 1 } | { 1 | 0 }]"), True)

    def test_ordering_rejects_booleans_and_mismatched_types(self) -> None:
        for expr in ["lt[nay | yay]", "le[0 | yay]", 'lt[1 | "2"]', "gt[nil | 0]", "lt[%{} | %{}]"]:
            with self.subTest(expr=expr):
                with self.assertRaises(PotetoTypeError):
                    _run_expr(expr)


class TestStrictBooleansAndShortCircuit(unittest.TestCase):
    def test_both_either_flip_truth_tables(self) -> None:
        self.assertIs(_run_expr("both[yay | yay]"), True)
        self.assertIs(_run_expr("both[yay | nay]"), False)
        self.assertIs(_run_expr("both[nay | yay]"), False)
        self.assertIs(_run_expr("both[nay | nay]"), False)
        self.assertIs(_run_expr("either[yay | yay]"), True)
        self.assertIs(_run_expr("either[yay | nay]"), True)
        self.assertIs(_run_expr("either[nay | yay]"), True)
        self.assertIs(_run_expr("either[nay | nay]"), False)
        self.assertIs(_run_expr("flip[yay]"), False)
        self.assertIs(_run_expr("flip[nay]"), True)

    def test_short_circuiting_skips_rhs_errors_and_side_effects(self) -> None:
        self.assertIs(_run_expr("both[nay | div[1 | 0]]"), False)
        self.assertIs(_run_expr("either[yay | div[1 | 0]]"), True)
        self.assertIs(_run_expr("both[nay | 123]"), False)
        self.assertIs(_run_expr("either[yay | 123]"), True)

        # Verify side effects on RHS are not executed when short-circuited
        src = """
        craft solve [] <<
            0 =>> calls ~
            craft bump [] <<
                add[calls | 1] :=> calls ~
                yield yay ~
            >>
            both[nay | call bump[]] => r1 ~
            either[yay | call bump[]] => r2 ~
            yield { r1 | r2 | calls } ~
        >>
        """
        self.assertEqual(run_function(src, "solve", []), [False, True, 0])

    def test_boolean_ops_reject_non_booleans(self) -> None:
        for expr in [
            "both[1 | yay]",
            "both[yay | 1]",
            "either[0 | yay]",
            'either[nay | "hi"]',
            "flip[0]",
            "flip[nil]",
            "flip[{}]",
        ]:
            with self.subTest(expr=expr):
                with self.assertRaises(PotetoTypeError):
                    _run_expr(expr)

    def test_when_and_spin_require_strict_booleans(self) -> None:
        for bad_cond in ["1", "0", '""', '"yes"', "nil", "{}", "%{}"]:
            with self.subTest(construct="when", cond=bad_cond):
                src = f"craft solve [] << when << {bad_cond} ? << yield 1 ~ >> >> >>"
                with self.assertRaises(PotetoTypeError):
                    run_function(src, "solve", [])
            with self.subTest(construct="spin", cond=bad_cond):
                src = f"craft solve [] << spin [{bad_cond}] << halt ~ >> >>"
                with self.assertRaises(PotetoTypeError):
                    run_function(src, "solve", [])

    def test_when_stops_after_first_matching_guard(self) -> None:
        src = """
        craft solve [] <<
            when <<
                yay ? << yield "first" ~ >>
                div[1 | 0] ? << yield "never" ~ >>
                _ ? << yield "wildcard" ~ >>
            >>
        >>
        """
        self.assertEqual(run_function(src, "solve", []), "first")


class TestOneBasedListsAndStrings(unittest.TestCase):
    def test_len(self) -> None:
        self.assertEqual(_run_expr("len[{ 10 | 20 | 30 }]"), 3)
        self.assertEqual(_run_expr('len["hello"]'), 5)
        self.assertEqual(_run_expr('len[%{ "a" => 1 | "b" => 2 }]'), 2)
        with self.assertRaises(PotetoTypeError):
            _run_expr("len[42]")

    def test_at_one_based_and_bounds(self) -> None:
        self.assertEqual(_run_expr("at[{ 10 | 20 | 30 } | 1]"), 10)
        self.assertEqual(_run_expr("at[{ 10 | 20 | 30 } | 3]"), 30)
        self.assertEqual(_run_expr('at["poteto" | 1]'), "p")
        self.assertEqual(_run_expr('at["poteto" | 6]'), "o")

        for bad in ["at[{ 10 | 20 } | 0]", "at[{ 10 | 20 } | -1]", "at[{ 10 | 20 } | 3]", 'at["" | 1]']:
            with self.subTest(expr=bad):
                with self.assertRaises(PotetoBoundsError):
                    _run_expr(bad)

        with self.assertRaises(PotetoTypeError):
            _run_expr("at[{ 10 | 20 } | yay]")

    def test_put_in_place_and_bounds(self) -> None:
        src = """
        craft solve [] <<
            { 10 | 20 | 30 } => xs ~
            put[xs | 2 | 99] => ret ~
            yield { xs | ret } ~
        >>
        """
        self.assertEqual(run_function(src, "solve", []), [[10, 99, 30], [10, 99, 30]])

        with self.assertRaises(PotetoBoundsError):
            _run_expr("put[{ 10 | 20 } | 0 | 5]")
        with self.assertRaises(PotetoBoundsError):
            _run_expr("put[{ 10 | 20 } | 3 | 5]")
        with self.assertRaises(PotetoTypeError):
            _run_expr('put["abc" | 1 | "z"]')
        with self.assertRaises(PotetoTypeError):
            _run_expr("put[{ 10 | 20 } | yay | 5]")

    def test_slice_one_based_inclusive(self) -> None:
        self.assertEqual(_run_expr("slice[{ 10 | 20 | 30 | 40 } | 2 | 3]"), [20, 30])
        self.assertEqual(_run_expr("slice[{ 10 | 20 | 30 } | 1 | 3]"), [10, 20, 30])
        self.assertEqual(_run_expr("slice[{ 10 | 20 | 30 } | 2 | 2]"), [20])
        self.assertEqual(_run_expr("slice[{ 10 | 20 | 30 } | 3 | 2]"), [])
        self.assertEqual(_run_expr("slice[{} | 1 | 0]"), [])
        self.assertEqual(_run_expr('slice["abcdef" | 2 | 5]'), "bcde")
        self.assertEqual(_run_expr('slice["abcdef" | 5 | 2]'), "")

        for bad in [
            "slice[{ 10 | 20 } | 0 | 2]",
            "slice[{ 10 | 20 } | 1 | 3]",
            "slice[{} | 1 | 1]",
            'slice["ab" | 0 | 1]',
        ]:
            with self.subTest(expr=bad):
                with self.assertRaises(PotetoBoundsError):
                    _run_expr(bad)

        with self.assertRaises(PotetoTypeError):
            _run_expr("slice[{ 10 | 20 } | yay | 2]")

    def test_push_and_pop(self) -> None:
        src = """
        craft solve [] <<
            { 1 } => xs ~
            push[xs | 2] ~
            push[xs | 3] => ref ~
            pop[ref] => last ~
            yield { xs | last } ~
        >>
        """
        self.assertEqual(run_function(src, "solve", []), [[1, 2], 3])

        with self.assertRaises(PotetoBoundsError):
            _run_expr("pop[{}]")

    def test_glue(self) -> None:
        self.assertEqual(_run_expr('glue["po" | "teto"]'), "poteto")
        self.assertEqual(_run_expr("glue[{ 1 | 2 } | { 3 | 4 }]"), [1, 2, 3, 4])
        with self.assertRaises(PotetoTypeError):
            _run_expr('glue["a" | { "b" }]')
        with self.assertRaises(PotetoTypeError):
            _run_expr("glue[1 | 2]")

    def test_has_with_strict_bool_semantics(self) -> None:
        self.assertIs(_run_expr("has[{ 1 | 2 | 3 } | 2]"), True)
        self.assertIs(_run_expr("has[{ 1 | 2 | 3 } | yay]"), False)
        self.assertIs(_run_expr("has[{ yay | 2 } | yay]"), True)
        self.assertIs(_run_expr('has["potetolang" | "teto"]'), True)
        self.assertIs(_run_expr('has["potetolang" | "xyz"]'), False)
        self.assertIs(_run_expr('has[%{ 1 => "x" } | 1]'), True)
        self.assertIs(_run_expr('has[%{ 1 => "x" } | yay]'), False)
        with self.assertRaises(PotetoTypeError):
            _run_expr('has["abc" | 1]')

    def test_sort_returns_new_copy_and_supports_nested_lists(self) -> None:
        src = """
        craft solve [] <<
            { 3 | 1 | 2 } => orig ~
            sort[orig] => s ~
            yield { orig | s } ~
        >>
        """
        self.assertEqual(run_function(src, "solve", []), [[3, 1, 2], [1, 2, 3]])
        self.assertEqual(_run_expr("sort[{}]"), [])
        self.assertEqual(_run_expr('sort[{ "b" | "a" | "c" }]'), ["a", "b", "c"])
        self.assertEqual(
            _run_expr("sort[{ { 2 | 1 } | { 1 | 9 } | { 1 | 2 } }]"),
            [[1, 2], [1, 9], [2, 1]],
        )
        with self.assertRaises(PotetoTypeError):
            _run_expr('sort[{ 1 | "a" }]')
        with self.assertRaises(PotetoTypeError):
            _run_expr("sort[{ yay }]")

    def test_rev_range_and_copy(self) -> None:
        src = """
        craft solve [] <<
            { 1 | 2 | 3 } => orig ~
            rev[orig] => r ~
            copy[orig] => c ~
            push[c | 4] ~
            yield { orig | r | c | rev["abc"] } ~
        >>
        """
        self.assertEqual(run_function(src, "solve", []), [[1, 2, 3], [3, 2, 1], [1, 2, 3, 4], "cba"])
        self.assertEqual(_run_expr("range[1 | 5]"), [1, 2, 3, 4, 5])
        self.assertEqual(_run_expr("range[-2 | 1]"), [-2, -1, 0, 1])
        self.assertEqual(_run_expr("range[5 | 5]"), [5])
        self.assertEqual(_run_expr("range[5 | 4]"), [])
        with self.assertRaises(PotetoTypeError):
            _run_expr("range[nay | yay]")


class TestMapBuiltins(unittest.TestCase):
    def test_map_crud_and_keys_order(self) -> None:
        src = """
        craft solve [] <<
            %{ "b" => 2 | "a" => 1 } => m ~
            set[m | "c" => 3] ~
        >>
        """
        # Verify parse error if `=>` is accidentally passed inside `set[...]`
        with self.assertRaises(PotetoParseError):
            parse(src)

        valid_src = """
        craft solve [] <<
            %{ "b" => 2 | "a" => 1 } => m ~
            set[m | "c" | 3] ~
            get[m | "a"] => va ~
            get_or[m | "missing" | -1] => vm ~
            del[m | "b"] ~
            del[m | "nonexistent"] ~
            keys[m] => ks ~
            yield { va | vm | ks | m } ~
        >>
        """
        self.assertEqual(run_function(valid_src, "solve", []), [1, -1, ["a", "c"], {"a": 1, "c": 3}])

    def test_map_missing_key_raises_key_error(self) -> None:
        with self.assertRaises(PotetoKeyError):
            _run_expr('get[%{ "a" => 1 } | "z"]')

    def test_map_distinguishes_int_and_bool_keys(self) -> None:
        src = """
        craft solve [] <<
            %{ 1 => "one" | yay => "yes" } => m ~
            len[m] => n1 ~
            get[m | 1] => v1 ~
            get[m | yay] => v2 ~
            del[m | yay] ~
            len[m] => n2 ~
            has[m | 1] => has1 ~
            has[m | yay] => has_yay ~
            yield { n1 | v1 | v2 | n2 | has1 | has_yay } ~
        >>
        """
        self.assertEqual(run_function(src, "solve", []), [2, "one", "yes", 1, True, False])

    def test_map_rejects_invalid_key_types(self) -> None:
        for expr in [
            '%{ { 1 } => "a" }',
            '%{ 1.5 => "a" }',
            '%{ nil => "a" }',
            'set[%{} | { 1 } | "a"]',
            'set[%{} | 1.5 | "a"]',
            'set[%{} | nil | "a"]',
        ]:
            with self.subTest(expr=expr):
                with self.assertRaises(PotetoTypeError):
                    _run_expr(expr)

    def test_map_copy_shallow_independence(self) -> None:
        src = """
        craft solve [] <<
            %{ "a" => 1 } => m1 ~
            copy[m1] => m2 ~
            set[m2 | "b" | 2] ~
            yield { len[m1] | len[m2] } ~
        >>
        """
        self.assertEqual(run_function(src, "solve", []), [1, 2])


class TestStringsConversionsAndPredicates(unittest.TestCase):
    def test_split_join_case_trim(self) -> None:
        self.assertEqual(_run_expr('split["a,b,c" | ","]'), ["a", "b", "c"])
        self.assertEqual(_run_expr('split["abc" | ""]'), ["a", "b", "c"])
        self.assertEqual(_run_expr('split["" | ""]'), [])
        self.assertEqual(_run_expr('join[{ "x" | "y" | "z" } | "-"]'), "x-y-z")
        self.assertEqual(_run_expr('lower["HeLLo"]'), "hello")
        self.assertEqual(_run_expr('upper["HeLLo"]'), "HELLO")
        self.assertEqual(_run_expr(r'trim["  \t hi \n "]'), "hi")
        with self.assertRaises(PotetoTypeError):
            _run_expr('join[{ "a" | 1 } | ","]')

    def test_ord_and_chr(self) -> None:
        self.assertEqual(_run_expr('ord["A"]'), 65)
        self.assertEqual(_run_expr("chr[65]"), "A")
        self.assertEqual(_run_expr('chr[add[ord["a"] | 2]]'), "c")
        with self.assertRaises(PotetoTypeError):
            _run_expr('ord[""]')
        with self.assertRaises(PotetoTypeError):
            _run_expr('ord["ab"]')
        with self.assertRaises(PotetoTypeError):
            _run_expr("chr[-1]")
        with self.assertRaises(PotetoTypeError):
            _run_expr("chr[yay]")

    def test_conversions(self) -> None:
        self.assertEqual(_run_expr('to_int["-42"]'), -42)
        self.assertEqual(_run_expr("to_int[3.9]"), 3)
        self.assertEqual(_run_expr("to_int[-3.9]"), -3)
        self.assertEqual(_run_expr("to_int[7]"), 7)
        self.assertEqual(_run_expr('to_float["-2.5"]'), -2.5)
        self.assertEqual(_run_expr("to_float[4]"), 4.0)
        self.assertEqual(_run_expr("to_str[42]"), "42")
        self.assertEqual(_run_expr("to_str[3.5]"), "3.5")
        self.assertEqual(_run_expr('to_str["ok"]'), "ok")
        self.assertEqual(_run_expr("to_str[yay]"), "yay")
        self.assertEqual(_run_expr("to_str[nay]"), "nay")
        self.assertEqual(_run_expr("to_str[nil]"), "nil")

        for bad in ['to_int["abc"]', 'to_int["3.14"]', "to_int[yay]", "to_int[nil]", 'to_float["nope"]', "to_float[nay]"]:
            with self.subTest(expr=bad):
                with self.assertRaises(PotetoTypeError):
                    _run_expr(bad)

    def test_type_predicates(self) -> None:
        self.assertIs(_run_expr("is_int[42]"), True)
        self.assertIs(_run_expr("is_int[yay]"), False)
        self.assertIs(_run_expr("is_int[nay]"), False)
        self.assertIs(_run_expr("is_int[3.0]"), False)
        self.assertIs(_run_expr('is_str["hi"]'), True)
        self.assertIs(_run_expr("is_str[1]"), False)
        self.assertIs(_run_expr("is_list[{}]"), True)
        self.assertIs(_run_expr("is_list[%{}]"), False)
        self.assertIs(_run_expr("is_map[%{}]"), True)
        self.assertIs(_run_expr("is_map[{}]"), False)
        self.assertIs(_run_expr("is_nil[nil]"), True)
        self.assertIs(_run_expr("is_nil[nay]"), False)

    def test_builtin_names_can_be_used_as_variable_names(self) -> None:
        src = """
        craft solve [] <<
            10 => min ~
            20 => max ~
            yield min[min | max] ~
        >>
        """
        self.assertEqual(run_function(src, "solve", []), 10)

    def test_all_52_builtins_present(self) -> None:
        self.assertEqual(len(BUILTINS), 52)


class TestControlFlow(unittest.TestCase):
    def test_when_multi_branch_and_wildcard(self) -> None:
        src = """
        craft solve [x] <<
            when <<
                lt[x | 0] ? << yield "neg" ~ >>
                eq[x | 0] ? << yield "zero" ~ >>
                _ ? << yield "pos" ~ >>
            >>
        >>
        """
        self.assertEqual(run_function(src, "solve", [-5]), "neg")
        self.assertEqual(run_function(src, "solve", [0]), "zero")
        self.assertEqual(run_function(src, "solve", [7]), "pos")

    def test_when_no_match_falls_through(self) -> None:
        src = """
        craft solve [x] <<
            when <<
                lt[x | 0] ? << yield "neg" ~ >>
            >>
            yield "fell_through" ~
        >>
        """
        self.assertEqual(run_function(src, "solve", [5]), "fell_through")

    def test_spin_with_skip_and_halt(self) -> None:
        src = """
        craft solve [] <<
            0 =>> i ~
            {} => out ~
            spin [lt[i | 10]] <<
                add[i | 1] :=> i ~
                when <<
                    eq[rem[i | 2] | 0] ? << skip ~ >>
                    gt[i | 7] ? << halt ~ >>
                >>
                push[out | i] ~
            >>
            yield out ~
        >>
        """
        self.assertEqual(run_function(src, "solve", []), [1, 3, 5, 7])

    def test_walk_over_list_string_and_map(self) -> None:
        src = """
        craft solve [xs | s | m] <<
            0 =>> sum_xs ~
            walk xs => v <<
                add[sum_xs | v] :=> sum_xs ~
            >>
            {} => chars ~
            walk s => ch <<
                push[chars | ch] ~
            >>
            {} => mkeys ~
            walk m => k <<
                push[mkeys | k] ~
            >>
            yield { sum_xs | chars | mkeys } ~
        >>
        """
        self.assertEqual(
            run_function(src, "solve", [[1, 2, 3], "hi", {"z": 1, "a": 2}]),
            [6, ["h", "i"], ["z", "a"]],
        )

    def test_walk_non_iterable_raises_type_error(self) -> None:
        src = "craft solve [x] << walk x => item << >> >>"
        for bad in [42, True, None]:
            with self.subTest(bad=bad):
                with self.assertRaises(PotetoTypeError):
                    run_function(src, "solve", [bad])

    def test_nested_loops_halt_and_skip_inner_only(self) -> None:
        src = """
        craft solve [] <<
            {} => pairs ~
            walk { 1 | 2 | 3 } => i <<
                walk { 10 | 20 | 30 } => j <<
                    when <<
                        eq[j | 20] ? << skip ~ >>
                        both[eq[i | 2] | eq[j | 30]] ? << halt ~ >>
                    >>
                    push[pairs | { i | j }] ~
                >>
            >>
            yield pairs ~
        >>
        """
        self.assertEqual(
            run_function(src, "solve", []),
            [[1, 10], [1, 30], [2, 10], [3, 10], [3, 30]],
        )


class TestFunctionsClosuresAndAlgorithms(unittest.TestCase):
    def test_yield_bare_and_implicit_nil(self) -> None:
        self.assertIs(run_function("craft solve [] << yield ~ >>", "solve", []), None)
        self.assertIs(run_function("craft solve [] << 1 => x ~ >>", "solve", []), None)

    def test_forward_helper_and_mutual_recursion(self) -> None:
        src = """
        craft solve [n] <<
            yield call is_even[n] ~
        >>

        craft is_even [n] <<
            when <<
                eq[n | 0] ? << yield yay ~ >>
                _ ? << yield call is_odd[sub[n | 1]] ~ >>
            >>
        >>

        craft is_odd [n] <<
            when <<
                eq[n | 0] ? << yield nay ~ >>
                _ ? << yield call is_even[sub[n | 1]] ~ >>
            >>
        >>
        """
        self.assertIs(run_function(src, "solve", [10]), True)
        self.assertIs(run_function(src, "solve", [11]), False)

    def test_lexical_closure_reads_and_mutates_enclosing(self) -> None:
        src = """
        craft solve [step] <<
            0 =>> total ~
            craft add_step [times] <<
                walk range[1 | times] => _ <<
                    add[total | step] :=> total ~
                >>
            >>
            call add_step[3] ~
            call add_step[2] ~
            yield total ~
        >>
        """
        self.assertEqual(run_function(src, "solve", [4]), 20)

    def test_wrong_function_arity_raises_type_error(self) -> None:
        src = "craft solve [a | b] << yield add[a | b] ~ >>"
        with self.assertRaises(PotetoTypeError):
            run_function(src, "solve", [1])
        with self.assertRaises(PotetoTypeError):
            run_function(src, "solve", [1, 2, 3])

    def test_helpful_name_errors_for_call_and_subscript_mistakes(self) -> None:
        # Forgetting `call` on user function
        src_no_call = """
        craft helper [x] << yield add[x | 1] ~ >>
        craft solve [x] << yield helper[x] ~ >>
        """
        with self.assertRaises(PotetoNameError) as cm1:
            run_function(src_no_call, "solve", [5])
        self.assertIn("call helper", str(cm1.exception))

        # Using `call` on a built-in
        src_call_builtin = "craft solve [x] << yield call add[x | 1] ~ >>"
        with self.assertRaises(PotetoNameError) as cm2:
            run_function(src_call_builtin, "solve", [5])
        self.assertIn("built-in", str(cm2.exception))

        # Using Python subscript `xs[1]` instead of `at[xs | 1]`
        src_sub = "craft solve [xs] << yield xs[1] ~ >>"
        with self.assertRaises(PotetoNameError) as cm3:
            run_function(src_sub, "solve", [[10, 20]])
        self.assertIn("at[xs | i]", str(cm3.exception))

    def test_end_to_end_algorithms_collatz_fizzbuzz_quicksort(self) -> None:
        collatz = """
        craft solve [n] <<
            n =>> cur ~
            0 =>> steps ~
            spin [gt[cur | 1]] <<
                when <<
                    eq[rem[cur | 2] | 0] ? << div[cur | 2] :=> cur ~ >>
                    _ ? << add[mul[3 | cur] | 1] :=> cur ~ >>
                >>
                add[steps | 1] :=> steps ~
            >>
            yield steps ~
        >>
        """
        res = evaluate_tests(collatz, [((1,), 0), ((6,), 8), ((27,), 111)])
        self.assertTrue(res["passed"])
        self.assertEqual(res["num_passed"], 3)

        quicksort = """
        craft solve [xs] <<
            when <<
                le[len[xs] | 1] ? << yield copy[xs] ~ >>
            >>
            at[xs | 1] => pivot ~
            {} => less ~
            {} => equal ~
            {} => greater ~
            walk xs => v <<
                when <<
                    lt[v | pivot] ? << push[less | v] ~ >>
                    eq[v | pivot] ? << push[equal | v] ~ >>
                    _ ? << push[greater | v] ~ >>
                >>
            >>
            yield glue[glue[call solve[less] | equal] | call solve[greater]] ~
        >>
        """
        self.assertEqual(
            run_function(quicksort, "solve", [[5, 3, 8, 1, 3, 9, 2]]),
            [1, 2, 3, 3, 5, 8, 9],
        )


class TestLimitsIsolationAndEvaluateTests(unittest.TestCase):
    def test_step_limit_error_infinite_spin_and_huge_range(self) -> None:
        src = "craft solve [] << spin [yay] << >> >>"
        with self.assertRaises(PotetoStepLimitError):
            run_function(src, "solve", [], max_steps=1000)

        src_range = "craft solve [] << yield range[1 | 1000000] ~ >>"
        with self.assertRaises(PotetoStepLimitError):
            run_function(src_range, "solve", [], max_steps=1000)

    def test_recursion_limit_boundary(self) -> None:
        src = """
        craft solve [n] <<
            when <<
                eq[n | 0] ? << yield 0 ~ >>
                _ ? << yield add[1 | call solve[sub[n | 1]]] ~ >>
            >>
        >>
        """
        # Depth 400 succeeds under default max_depth=500
        self.assertEqual(run_function(src, "solve", [400]), 400)
        # Depth 550 raises PotetoRecursionError
        with self.assertRaises(PotetoRecursionError):
            run_function(src, "solve", [550])

    def test_input_arguments_are_deep_copied(self) -> None:
        src = """
        craft solve [xs | m] <<
            push[xs | 999] ~
            put[xs | 1 | -1] ~
            set[m | "hacked" | yay] ~
            yield xs ~
        >>
        """
        orig_list = [1, 2, 3]
        orig_map = {"a": [10]}
        res = run_function(src, "solve", [orig_list, orig_map])
        self.assertEqual(res, [-1, 2, 3, 999])
        self.assertEqual(orig_list, [1, 2, 3])
        self.assertEqual(orig_map, {"a": [10]})

    def test_evaluate_tests_wrong_answer_and_strict_bool(self) -> None:
        src = "craft solve [x] << yield x ~ >>"
        # Returning 1 when True is expected MUST fail strict_equal
        report = evaluate_tests(src, [((1,), 1), ((1,), True), ((0,), False)])
        self.assertFalse(report["passed"])
        self.assertEqual(report["num_passed"], 1)
        self.assertEqual(report["num_total"], 3)
        self.assertIsNone(report["error_type"])
        self.assertIsNone(report["error_message"])
        self.assertEqual(
            report["first_failure"],
            {
                "test_index": 1,
                "args": [1],
                "expected": True,
                "actual": 1,
                "error_type": None,
                "error_message": None,
            },
        )

    def test_evaluate_tests_parse_and_runtime_errors(self) -> None:
        parse_report = evaluate_tests("craft solve [x, y] << yield x ~ >>", [((1, 2), 1)])
        self.assertFalse(parse_report["passed"])
        self.assertEqual(parse_report["num_passed"], 0)
        self.assertEqual(parse_report["num_total"], 1)
        self.assertEqual(parse_report["error_type"], "PotetoParseError")
        self.assertIn(",", parse_report["error_message"])
        self.assertIsNone(parse_report["first_failure"])

        runtime_src = "craft solve [xs] << yield at[xs | 1] ~ >>"
        rt_report = evaluate_tests(runtime_src, [(([10],), 10), (([],), 0), (([20],), 20)])
        self.assertFalse(rt_report["passed"])
        self.assertEqual(rt_report["num_passed"], 2)
        self.assertEqual(rt_report["num_total"], 3)
        self.assertEqual(rt_report["error_type"], "PotetoBoundsError")
        self.assertEqual(rt_report["first_failure"]["test_index"], 1)
        self.assertEqual(rt_report["first_failure"]["error_type"], "PotetoBoundsError")
        self.assertIsNone(rt_report["first_failure"]["actual"])

    def test_evaluate_tests_isolates_top_level_state_across_tests(self) -> None:
        src = """
        0 =>> counter ~
        craft solve [x] <<
            add[counter | x] :=> counter ~
            yield counter ~
        >>
        """
        report = evaluate_tests(src, [((5,), 5), ((7,), 7), ((1,), 1)])
        self.assertTrue(report["passed"])
        self.assertEqual(report["num_passed"], 3)


class TestParseErrorDiagnostics(unittest.TestCase):
    def test_comma_rejected_with_helpful_message(self) -> None:
        for src in [
            "craft solve [a, b] << yield a ~ >>",
            "craft solve [] << yield { 1, 2 } ~ >>",
            "craft solve [] << yield add[1, 2] ~ >>",
        ]:
            with self.subTest(src=src):
                with self.assertRaises(PotetoParseError) as cm:
                    parse(src)
                self.assertIn("comma", str(cm.exception).lower())
                self.assertIn("|", str(cm.exception))

    def test_infix_operators_rejected_with_helpful_message(self) -> None:
        for op in ["+", "*", "/", "%", "==", "!=", "<", "<=", ">", ">=", "&&", "||", "!"]:
            src = f"craft solve [a | b] << yield a {op} b ~ >>"
            with self.subTest(op=op):
                with self.assertRaises(PotetoParseError) as cm:
                    parse(src)
                self.assertIn("infix", str(cm.exception).lower())

    def test_bare_minus_rejected_while_negative_literal_works(self) -> None:
        for bad in [
            "craft solve [x] << yield -x ~ >>",
            "craft solve [] << yield - 5 ~ >>",
            "craft solve [a | b] << yield a - b ~ >>",
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(PotetoParseError) as cm:
                    parse(bad)
                self.assertIn("-", str(cm.exception))

        # Adjacent negative literal after identifier also fails cleanly
        with self.assertRaises(PotetoParseError):
            parse("craft solve [a] << yield a-5 ~ >>")

    def test_assignment_and_arrow_mistakes(self) -> None:
        for bad in [
            "craft solve [] << x = 1 ~ >>",
            "craft solve [] << 1 -> x ~ >>",
            "craft solve [] << 1 := x ~ >>",
            "craft solve [] << x <- 1 ~ >>",
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(PotetoParseError):
                    parse(bad)

    def test_missing_tilde_and_trailing_tilde_after_block(self) -> None:
        for bad in [
            "craft solve [] << 1 => x\n 2 => y ~ >>",
            "craft solve [] << yield 1 >>",
            "craft solve [] << spin [yay] << halt >> >>",
            "craft solve [] << push[{} | 1] >>",
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(PotetoParseError) as cm:
                    parse(bad)
                self.assertIn("~", str(cm.exception))

        # Trailing ~ after block construct MUST be rejected
        for bad_block_tilde in [
            "craft solve [] << >> ~",
            "craft solve [] << when << yay ? << >> >> ~ >>",
            "craft solve [] << spin [nay] << >> ~ >>",
            "craft solve [] << walk {} => x << >> ~ >>",
        ]:
            with self.subTest(bad_block_tilde=bad_block_tilde):
                with self.assertRaises(PotetoParseError) as cm:
                    parse(bad_block_tilde)
                self.assertIn("~", str(cm.exception))

    def test_disallowed_punctuation_parens_semicolon_colon_dot_single_quote(self) -> None:
        for bad in [
            "craft solve (x) << yield x ~ >>",
            "craft solve [] << 1 => x ; >>",
            "craft solve [] << when : << >> >>",
            "craft solve [xs] << xs.push[1] ~ >>",
            "craft solve [] << yield 'hello' ~ >>",
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(PotetoParseError):
                    parse(bad)

    def test_malformed_strings_and_numbers(self) -> None:
        for bad in [
            'craft solve [] << yield "unterminated ~ >>',
            'craft solve [] << yield "line1\nline2" ~ >>',
            r'craft solve [] << yield "bad\q" ~ >>',
            "craft solve [] << yield 3. ~ >>",
            "craft solve [] << yield 12abc ~ >>",
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(PotetoParseError):
                    parse(bad)

    def test_halt_skip_yield_scope_errors(self) -> None:
        for bad in [
            "craft solve [] << halt ~ >>",
            "craft solve [] << skip ~ >>",
            "yield 1 ~",
            # halt inside a nested craft defined inside a spin loop is invalid
            "craft solve [] << spin [yay] << craft f [] << halt ~ >> >> >>",
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(PotetoParseError):
                    parse(bad)

    def test_walk_mutable_arrow_and_trailing_pipes_rejected(self) -> None:
        for bad in [
            "craft solve [xs] << walk xs =>> x << >> >>",
            "craft solve [xs] << walk xs :=> x << >> >>",
            "craft solve [] << yield { 1 | 2 | } ~ >>",
            "craft solve [] << yield add[1 | 2 | ] ~ >>",
            "craft solve [a | ] << yield a ~ >>",
            'craft solve [] << yield %{ "a" => 1 | } ~ >>',
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(PotetoParseError):
                    parse(bad)

    def test_line_and_col_accuracy(self) -> None:
        src = "craft solve [] <<\n    1 => x ~\n    add[x , 1] => y ~\n>>"
        with self.assertRaises(PotetoParseError) as cm:
            parse(src)
        self.assertEqual(cm.exception.line, 3)
        self.assertEqual(cm.exception.col, 11)

    def test_exception_hierarchy(self) -> None:
        self.assertTrue(issubclass(PotetoParseError, PotetoLangError))
        for cls in (
            PotetoMutabilityError,
            PotetoRedeclareError,
            PotetoNameError,
            PotetoBoundsError,
            PotetoTypeError,
            PotetoKeyError,
            PotetoZeroDivError,
            PotetoStepLimitError,
            PotetoRecursionError,
        ):
            self.assertTrue(issubclass(cls, PotetoRuntimeError))
            self.assertTrue(issubclass(cls, PotetoLangError))


if __name__ == "__main__":
    unittest.main()
