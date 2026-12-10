"""PotetoBench-30: 30 stratified algorithmic programming tasks (10 Tier 1, 10 Tier 2, 10 Tier 3).

Each task defines:
  - id: unique slug
  - tier: 1 (Fundamentals), 2 (Data Structures & Algorithms), 3 (Algorithmic Reasoning)
  - title: concise name
  - params: list of parameter names for solve(...)
  - description: language-agnostic problem specification
  - public_tests: list of (args_tuple, expected_output) shown in prompt & used for repair feedback
  - hidden_tests: list of (args_tuple, expected_output) held out for final evaluation
  - rules_exercised: tags indicating which PotetoThon rules P1..P7 are naturally exercised
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Task:
    id: str
    tier: int
    title: str
    params: tuple[str, ...]
    description: str
    public_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    hidden_tests: tuple[tuple[tuple[Any, ...], Any], ...]
    rules_exercised: tuple[str, ...]

    @property
    def all_tests(self) -> tuple[tuple[tuple[Any, ...], Any], ...]:
        return self.public_tests + self.hidden_tests


TASKS: list[Task] = [
    # ===================== TIER 1: FUNDAMENTALS (10) =====================
    Task(
        id="t01_collatz_steps",
        tier=1,
        title="Collatz Stopping Time",
        params=("n",),
        description=(
            "Given a positive integer `n`, return the number of steps required to reach 1 "
            "under the Collatz process: if `n` is even, replace `n` with `n / 2` (integer division); "
            "if `n` is odd, replace `n` with `3 * n + 1`. Return 0 if `n == 1`."
        ),
        public_tests=(
            ((1,), 0),
            ((6,), 8),
        ),
        hidden_tests=(
            ((2,), 1),
            ((3,), 7),
            ((7,), 16),
            ((19,), 20),
            ((27,), 111),
            ((16,), 4),
        ),
        rules_exercised=("P2", "P3", "P4"),
    ),
    Task(
        id="t02_fizzbuzz_list",
        tier=1,
        title="FizzBuzz Sequence",
        params=("n",),
        description=(
            "Given a non-negative integer `n`, return a list of `n` strings for integers 1 through `n` "
            "in ascending order: \"FizzBuzz\" if divisible by both 3 and 5, \"Fizz\" if divisible by 3 only, "
            "\"Buzz\" if divisible by 5 only, otherwise the decimal string of the integer. Return empty list if `n == 0`."
        ),
        public_tests=(
            ((5,), ["1", "2", "Fizz", "4", "Buzz"]),
            ((15,), ["1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8", "Fizz", "Buzz", "11", "Fizz", "13", "14", "FizzBuzz"]),
        ),
        hidden_tests=(
            ((0,), []),
            ((1,), ["1"]),
            ((3,), ["1", "2", "Fizz"]),
            ((6,), ["1", "2", "Fizz", "4", "Buzz", "Fizz"]),
            ((10,), ["1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8", "Fizz", "Buzz"]),
            ((16,), ["1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8", "Fizz", "Buzz", "11", "Fizz", "13", "14", "FizzBuzz", "16"]),
        ),
        rules_exercised=("P1", "P2", "P3", "P4", "P5", "P6"),
    ),
    Task(
        id="t03_digit_sum_even",
        tier=1,
        title="Sum of Even Decimal Digits",
        params=("n",),
        description=(
            "Given a non-negative integer `n`, return the sum of all of its even decimal digits. "
            "For example, for 24831 the even digits are 2, 4, 8 so the sum is 14."
        ),
        public_tests=(
            ((24831,), 14),
            ((13579,), 0),
        ),
        hidden_tests=(
            ((0,), 0),
            ((2,), 2),
            ((80642,), 20),
            ((9998,), 8),
            ((1020304,), 6),
            ((44444,), 20),
        ),
        rules_exercised=("P2", "P3", "P4"),
    ),
    Task(
        id="t04_is_palindrome",
        tier=1,
        title="Case-Insensitive Space-Ignoring Palindrome",
        params=("s",),
        description=(
            "Given a string `s`, return boolean true if `s` is a palindrome after ignoring all space characters (' ') "
            "and comparing letters case-insensitively; otherwise return boolean false."
        ),
        public_tests=(
            (("Race car",), True),
            (("hello world",), False),
        ),
        hidden_tests=(
            (("",), True),
            (("   ",), True),
            (("a",), True),
            (("Never Odd Or Even",), True),
            (("ab c ba",), True),
            (("abcda",), False),
        ),
        rules_exercised=("P1", "P2", "P3", "P6", "P7"),
    ),
    Task(
        id="t05_second_largest",
        tier=1,
        title="Second Largest Distinct Integer",
        params=("nums",),
        description=(
            "Given a list of integers `nums`, return the second largest distinct integer in `nums`. "
            "If there are fewer than 2 distinct integers, return null (`None` / `nil`)."
        ),
        public_tests=(
            (([3, 1, 4, 4, 2],), 3),
            (([5, 5, 5],), None),
        ),
        hidden_tests=(
            (([],), None),
            (([7],), None),
            (([-10, -20, -3, -3],), -10),
            (([1, 2],), 1),
            (([100, 99, 100, 98, 99],), 99),
            (([0, -1, 0],), -1),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t06_count_primes",
        tier=1,
        title="Count Primes Up To N",
        params=("n",),
        description=(
            "Given an integer `n`, return the count of prime numbers `p` such that `2 <= p <= n`. "
            "Return 0 if `n < 2`."
        ),
        public_tests=(
            ((10,), 4),
            ((1,), 0),
        ),
        hidden_tests=(
            ((0,), 0),
            ((2,), 1),
            ((3,), 2),
            ((20,), 8),
            ((30,), 10),
            ((100,), 25),
        ),
        rules_exercised=("P1", "P2", "P3", "P4"),
    ),
    Task(
        id="t07_binary_to_int",
        tier=1,
        title="Binary String to Integer",
        params=("bits",),
        description=(
            "Given a non-empty binary string `bits` consisting only of '0' and '1' (MSB first), "
            "compute and return its non-negative base-10 integer value using arithmetic (do not rely on built-in base conversion)."
        ),
        public_tests=(
            (("1011",), 11),
            (("0",), 0),
        ),
        hidden_tests=(
            (("1",), 1),
            (("10000",), 16),
            (("11111111",), 255),
            (("000101",), 5),
            (("101010",), 42),
            (("1100100",), 100),
        ),
        rules_exercised=("P1", "P2", "P3", "P6"),
    ),
    Task(
        id="t08_reverse_words",
        tier=1,
        title="Reverse Words in String",
        params=("s",),
        description=(
            "Given a string `s` containing words separated by one or more spaces (possibly with leading or trailing spaces), "
            "return a string with the words in reverse order separated by a single space. Return \"\" if there are no words."
        ),
        public_tests=(
            (("  hello   world  foo ",), "foo world hello"),
            (("single",), "single"),
        ),
        hidden_tests=(
            (("",), ""),
            (("    ",), ""),
            (("a b c d",), "d c b a"),
            (("  one two  ",), "two one"),
            (("alpha   beta",), "beta alpha"),
            (("x  y   z",), "z y x"),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6", "P7"),
    ),
    Task(
        id="t09_run_length_encode",
        tier=1,
        title="Run-Length Encoding",
        params=("s",),
        description=(
            "Given a string `s`, return its run-length encoding where each consecutive run of character `c` of length `k` "
            "is emitted as `c` followed by the decimal representation of `k` (e.g., \"aaabbc\" -> \"a3b2c1\"). "
            "Return \"\" for an empty string."
        ),
        public_tests=(
            (("aaabbc",), "a3b2c1"),
            (("",), ""),
        ),
        hidden_tests=(
            (("a",), "a1"),
            (("aaaa",), "a4"),
            (("abcd",), "a1b1c1d1"),
            (("aabbaa",), "a2b2a2"),
            (("xxxxxxxxxxx",), "x11"),
            (("zzza",), "z3a1"),
        ),
        rules_exercised=("P1", "P2", "P3", "P6", "P7"),
    ),
    Task(
        id="t10_power_mod_sum",
        tier=1,
        title="Sum of Modular Powers",
        params=("nums", "exp", "mod"),
        description=(
            "Given a list of non-negative integers `nums`, a non-negative integer `exp`, and a positive integer `mod`, "
            "return the sum over all `x` in `nums` of `(x ** exp) mod mod` (i.e., `x` raised to the power `exp`, modulo `mod`)."
        ),
        public_tests=(
            (([2, 3, 4], 3, 5), 9),
            (([5, 10], 2, 7), 6),
        ),
        hidden_tests=(
            (([], 3, 5), 0),
            (([0, 1, 2], 0, 5), 3),
            (([2, 3, 5], 4, 10), 12),
            (([7], 2, 1), 0),
            (([1, 2, 3, 4], 2, 6), 12),
            (([3, 6, 9], 3, 7), 13),
        ),
        rules_exercised=("P3", "P4", "P6"),
    ),
    # ===================== TIER 2: DATA STRUCTURES & ALGORITHMS (10) =====================
    Task(
        id="t11_max_window_sum",
        tier=2,
        title="Maximum K-Length Window Sum",
        params=("nums", "k"),
        description=(
            "Given a list of integers `nums` and a positive integer `k` (`1 <= k <= len(nums)`), "
            "return the maximum sum of any contiguous subarray of length `k`."
        ),
        public_tests=(
            (([2, 1, 5, 1, 3, 2], 3), 9),
            (([-4, -2, -5, -1], 2), -6),
        ),
        hidden_tests=(
            (([7], 1), 7),
            (([1, 2, 3, 4], 4), 10),
            (([5, -1, 5, -1, 5], 3), 9),
            (([10, -2, -3, 8, 9], 2), 17),
            (([-1, -2, -3, -4], 1), -1),
            (([3, 3, 3, 3], 2), 6),
        ),
        rules_exercised=("P1", "P2", "P3", "P6"),
    ),
    Task(
        id="t12_merge_sorted",
        tier=2,
        title="Merge Two Sorted Lists",
        params=("a", "b"),
        description=(
            "Given two ascending-sorted lists of integers `a` and `b`, return a single ascending-sorted list "
            "containing all elements of `a` and `b` (preserving duplicates)."
        ),
        public_tests=(
            (([1, 3, 5], [2, 3, 6]), [1, 2, 3, 3, 5, 6]),
            (([], [4, 5]), [4, 5]),
        ),
        hidden_tests=(
            (([], []), []),
            (([1, 2], []), [1, 2]),
            (([-5, 0, 10], [-3, 0, 2]), [-5, -3, 0, 0, 2, 10]),
            (([1, 1, 1], [1, 1]), [1, 1, 1, 1, 1]),
            (([10, 20], [1, 2, 3]), [1, 2, 3, 10, 20]),
            (([2], [1]), [1, 2]),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P7"),
    ),
    Task(
        id="t13_rotate_right",
        tier=2,
        title="Rotate List Right by K",
        params=("nums", "k"),
        description=(
            "Given a list `nums` and a non-negative integer `k`, return a new list obtained by rotating `nums` "
            "to the right by `k` positions. For example, `[1, 2, 3, 4, 5]` rotated right by 2 is `[4, 5, 1, 2, 3]`. "
            "Handle `k >= len(nums)` and empty lists."
        ),
        public_tests=(
            (([1, 2, 3, 4, 5], 2), [4, 5, 1, 2, 3]),
            (([1, 2, 3], 5), [2, 3, 1]),
        ),
        hidden_tests=(
            (([], 3), []),
            (([9], 10), [9]),
            (([1, 2, 3, 4], 0), [1, 2, 3, 4]),
            (([1, 2, 3, 4], 4), [1, 2, 3, 4]),
            (([10, 20, 30, 40], 1), [40, 10, 20, 30]),
            (([10, 20, 30, 40], 3), [20, 30, 40, 10]),
        ),
        rules_exercised=("P1", "P2", "P3", "P4", "P7"),
    ),
    Task(
        id="t14_valid_brackets",
        tier=2,
        title="Valid Balanced Brackets",
        params=("s",),
        description=(
            "Given a string `s` containing characters from `()[]{}` (and possibly other non-bracket characters to ignore), "
            "return boolean true if all brackets are properly opened and closed in matching LIFO order, else false."
        ),
        public_tests=(
            (("({[]})",), True),
            (("([)]",), False),
        ),
        hidden_tests=(
            (("",), True),
            (("(",), False),
            ((")",), False),
            (("a(b[c]d){e}",), True),
            (("((()))[]{}",), True),
            (("{[}",), False),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t15_caesar_cipher",
        tier=2,
        title="Lowercase Caesar Cipher",
        params=("s", "shift"),
        description=(
            "Given a string `s` and an integer `shift` (which may be negative or > 26), shift every lowercase ASCII letter "
            "('a'..'z') forward cyclically by `shift` positions, leaving all other characters unchanged. Return the resulting string."
        ),
        public_tests=(
            (("xyz!", 3), "abc!"),
            (("abc", -1), "zab"),
        ),
        hidden_tests=(
            (("", 5), ""),
            (("hello world", 13), "uryyb jbeyq"),
            (("Hello 123", 2), "Hgnnq 123"),
            (("z", 27), "a"),
            (("a", -27), "z"),
            (("poteto", 0), "poteto"),
        ),
        rules_exercised=("P1", "P2", "P3", "P4", "P6", "P7"),
    ),
    Task(
        id="t16_matrix_transpose",
        tier=2,
        title="Matrix Transpose",
        params=("mat",),
        description=(
            "Given a non-empty 2D list `mat` with `R` rows and `C` columns (`R >= 1, C >= 1`), "
            "return its `C x R` transpose where `result[c][r] == mat[r][c]`."
        ),
        public_tests=(
            (([[1, 2, 3], [4, 5, 6]],), [[1, 4], [2, 5], [3, 6]]),
            (([[7]],), [[7]]),
        ),
        hidden_tests=(
            (([[1, 2, 3]],), [[1], [2], [3]]),
            (([[1], [2], [3]],), [[1, 2, 3]]),
            (([[1, 2], [3, 4]],), [[1, 3], [2, 4]]),
            (([[9, 8, 7], [6, 5, 4], [3, 2, 1]],), [[9, 6, 3], [8, 5, 2], [7, 4, 1]]),
            (([[-1, 0], [5, -2], [3, 4]],), [[-1, 5, 3], [0, -2, 4]]),
            (([[10, 20, 30, 40], [50, 60, 70, 80]],), [[10, 50], [20, 60], [30, 70], [40, 80]]),
        ),
        rules_exercised=("P1", "P3", "P5", "P6"),
    ),
    Task(
        id="t17_top_k_frequent",
        tier=2,
        title="Top K Frequent Integers",
        params=("nums", "k"),
        description=(
            "Given a list of integers `nums` and a positive integer `k` (`k <= number of distinct elements`), "
            "return a list of the `k` most frequent integers ordered by descending frequency; break frequency ties "
            "by ascending integer value."
        ),
        public_tests=(
            (([4, 1, 2, 2, 3, 1, 4, 4], 2), [4, 1]),
            (([5, 3, 5, 3, 1], 2), [3, 5]),
        ),
        hidden_tests=(
            (([7], 1), [7]),
            (([1, 2, 3, 4], 3), [1, 2, 3]),
            (([-1, -1, 2, 2, 0, 0], 2), [-1, 0]),
            (([9, 9, 8, 8, 8, 7, 7, 7, 7], 3), [7, 8, 9]),
            (([2, 2, 2, 1, 1, 3, 3], 2), [2, 1]),
            (([10, 20, 10, 30, 20, 10], 1), [10]),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t18_kadane_max_subarray",
        tier=2,
        title="Maximum Contiguous Subarray Sum",
        params=("nums",),
        description=(
            "Given a non-empty list of integers `nums` (which may contain negative numbers or be all negative), "
            "return the maximum possible sum of a non-empty contiguous subarray."
        ),
        public_tests=(
            (([-2, 1, -3, 4, -1, 2, 1, -5, 4],), 6),
            (([-5, -2, -8],), -2),
        ),
        hidden_tests=(
            (([1],), 1),
            (([-1],), -1),
            (([5, 4, -1, 7, 8],), 23),
            (([2, -10, 3, 4, -2, 5],), 10),
            (([-3, 0, -2],), 0),
            (([1, -1, 1, -1, 1],), 1),
        ),
        rules_exercised=("P1", "P2", "P3", "P6"),
    ),
    Task(
        id="t19_longest_consecutive",
        tier=2,
        title="Longest Consecutive Integer Run",
        params=("nums",),
        description=(
            "Given an unsorted list of integers `nums` (may contain duplicates or be empty), "
            "return the length of the longest sequence of consecutive integers (e.g., `[100, 4, 200, 1, 3, 2]` -> 4 for `1, 2, 3, 4`)."
        ),
        public_tests=(
            (([100, 4, 200, 1, 3, 2],), 4),
            (([0, 3, 7, 2, 5, 8, 4, 6, 0, 1],), 9),
        ),
        hidden_tests=(
            (([],), 0),
            (([5],), 1),
            (([5, 5, 5],), 1),
            (([10, 5, 12, 3, 55, 30, 4, 11, 2],), 4),
            (([-2, -1, 0, 1, 5],), 4),
            (([1, 3, 5, 7],), 1),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t20_group_anagram_sizes",
        tier=2,
        title="Anagram Group Sizes",
        params=("words",),
        description=(
            "Given a list of lowercase ASCII strings `words`, partition them into anagram equivalence classes "
            "and return the list of class sizes sorted in ascending order."
        ),
        public_tests=(
            ((["eat", "tea", "tan", "ate", "nat", "bat"],), [1, 2, 3]),
            ((["abc", "bca", "cab"],), [3]),
        ),
        hidden_tests=(
            (([],), []),
            ((["a"],), [1]),
            ((["a", "b", "c"],), [1, 1, 1]),
            ((["ab", "ba", "cd", "dc", "ef"],), [1, 2, 2]),
            ((["", "", "a"],), [1, 2]),
            ((["listen", "silent", "enlist", "hello", "olleh", "world"],), [1, 2, 3]),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6", "P7"),
    ),
    # ===================== TIER 3: ALGORITHMIC REASONING (10) =====================
    Task(
        id="t21_lis_length",
        tier=3,
        title="Longest Strictly Increasing Subsequence",
        params=("nums",),
        description=(
            "Given a list of integers `nums`, return the length of the longest strictly increasing subsequence "
            "(elements need not be contiguous, but must preserve original left-to-right order). Return 0 for an empty list."
        ),
        public_tests=(
            (([10, 9, 2, 5, 3, 7, 101, 18],), 4),
            (([7, 7, 7, 7],), 1),
        ),
        hidden_tests=(
            (([],), 0),
            (([5],), 1),
            (([0, 1, 0, 3, 2, 3],), 4),
            (([5, 4, 3, 2, 1],), 1),
            (([1, 2, 3, 4, 5],), 5),
            (([3, 10, 2, 1, 20, 4, 5, 6],), 4),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t22_coin_change_min",
        tier=3,
        title="Minimum Coin Change",
        params=("coins", "amount"),
        description=(
            "Given a list of positive integer coin denominations `coins` (unlimited supply of each) and a non-negative integer `amount`, "
            "return the minimum number of coins required to make `amount`, or `-1` if `amount` cannot be formed."
        ),
        public_tests=(
            (([1, 2, 5], 11), 3),
            (([2], 3), -1),
        ),
        hidden_tests=(
            (([1, 2, 5], 0), 0),
            (([1], 7), 7),
            (([3, 4], 6), 2),
            (([1, 3, 4], 6), 2),
            (([5, 10, 25], 30), 2),
            (([7, 11], 13), -1),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t23_eval_rpn",
        tier=3,
        title="Evaluate Reverse Polish Notation",
        params=("tokens",),
        description=(
            "Given a non-empty list of strings `tokens` representing a valid Reverse Polish Notation expression "
            "with integer literals and operators `\"+\"`, `\"-\"`, `\"*\"`, `\"/\"` (where `\"/\"` uses integer floor division `a // b`), "
            "evaluate and return the resulting integer."
        ),
        public_tests=(
            ((["2", "1", "+", "3", "*"],), 9),
            ((["10", "3", "/"],), 3),
        ),
        hidden_tests=(
            ((["42"],), 42),
            ((["5", "2", "-"],), 3),
            ((["4", "13", "5", "/", "+"],), 6),
            ((["3", "4", "+", "2", "*", "7", "/"],), 2),
            ((["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"],), 12),
            ((["20", "4", "/", "2", "-", "3", "*"],), 9),
        ),
        rules_exercised=("P1", "P2", "P3", "P4", "P5", "P6"),
    ),
    Task(
        id="t24_merge_intervals",
        tier=3,
        title="Merge Overlapping Intervals",
        params=("intervals",),
        description=(
            "Given a list of closed intervals `[start, end]` (`start <= end`, unsorted), merge all overlapping or touching intervals "
            "(i.e., `next_start <= curr_end`) and return the merged list sorted in ascending order of `start`."
        ),
        public_tests=(
            (([[1, 3], [2, 6], [8, 10], [15, 18]],), [[1, 6], [8, 10], [15, 18]]),
            (([[4, 5], [1, 4]],), [[1, 5]]),
        ),
        hidden_tests=(
            (([],), []),
            (([[1, 2]],), [[1, 2]]),
            (([[5, 7], [1, 2], [3, 4]],), [[1, 2], [3, 4], [5, 7]]),
            (([[1, 10], [2, 3], [4, 5], [6, 7]],), [[1, 10]]),
            (([[2, 3], [2, 2], [3, 3], [1, 3], [5, 7], [2, 2], [4, 6]],), [[1, 3], [4, 7]]),
            (([[-5, -2], [-3, 0], [2, 4]],), [[-5, 0], [2, 4]]),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t25_edit_distance",
        tier=3,
        title="Levenshtein Edit Distance",
        params=("a", "b"),
        description=(
            "Given two strings `a` and `b`, return the minimum number of single-character edits "
            "(insertions, deletions, or substitutions) required to transform `a` into `b`."
        ),
        public_tests=(
            (("horse", "ros"), 3),
            (("intention", "execution"), 5),
        ),
        hidden_tests=(
            (("", ""), 0),
            (("abc", ""), 3),
            (("", "xyz"), 3),
            (("same", "same"), 0),
            (("kitten", "sitting"), 3),
            (("ab", "ba"), 2),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t26_spiral_order",
        tier=3,
        title="Spiral Matrix Traversal",
        params=("mat",),
        description=(
            "Given a non-empty `R x C` matrix of integers `mat`, return a flat list of all elements "
            "visited in clockwise spiral order starting from the top-left corner."
        ),
        public_tests=(
            (([[1, 2, 3], [4, 5, 6], [7, 8, 9]],), [1, 2, 3, 6, 9, 8, 7, 4, 5]),
            (([[1, 2, 3, 4], [5, 6, 7, 8]],), [1, 2, 3, 4, 8, 7, 6, 5]),
        ),
        hidden_tests=(
            (([[42]],), [42]),
            (([[1, 2, 3]],), [1, 2, 3]),
            (([[1], [2], [3]],), [1, 2, 3]),
            (([[1, 2], [3, 4], [5, 6]],), [1, 2, 4, 6, 5, 3]),
            (([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],), [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]),
            (([[1, 2], [3, 4]],), [1, 2, 4, 3]),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t27_roman_to_int",
        tier=3,
        title="Roman Numeral to Integer",
        params=("s",),
        description=(
            "Given a valid uppercase Roman numeral string `s` (symbols I=1, V=5, X=10, L=50, C=100, D=500, M=1000, "
            "with standard subtractive pairs IV, IX, XL, XC, CD, CM), return its integer value."
        ),
        public_tests=(
            (("MCMXCIV",), 1994),
            (("LVIII",), 58),
        ),
        hidden_tests=(
            (("I",), 1),
            (("IV",), 4),
            (("IX",), 9),
            (("XLII",), 42),
            (("CDXLIV",), 444),
            (("MMXXVI",), 2026),
        ),
        rules_exercised=("P1", "P2", "P3", "P6"),
    ),
    Task(
        id="t28_bfs_shortest_path",
        tier=3,
        title="Directed Graph Shortest Path (BFS)",
        params=("edges", "start", "target"),
        description=(
            "Given a directed unweighted graph as a list of `[u, v]` string edge pairs `edges`, a string `start`, "
            "and a string `target`, return the minimum number of edges in a directed path from `start` to `target`. "
            "Return `0` if `start == target`, and `-1` if `target` is unreachable."
        ),
        public_tests=(
            (([["A", "B"], ["B", "C"], ["A", "D"], ["D", "E"], ["E", "C"]], "A", "C"), 2),
            (([["A", "B"], ["C", "D"]], "A", "D"), -1),
        ),
        hidden_tests=(
            (([], "A", "A"), 0),
            (([], "A", "B"), -1),
            (([["A", "B"], ["B", "A"], ["B", "C"]], "A", "C"), 2),
            (([["1", "2"], ["2", "3"], ["3", "4"], ["1", "4"]], "1", "4"), 1),
            (([["A", "B"], ["B", "C"], ["C", "D"], ["D", "E"]], "A", "E"), 4),
            (([["A", "B"], ["B", "C"]], "C", "A"), -1),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
    Task(
        id="t29_longest_palindrome_substr",
        tier=3,
        title="Longest Palindromic Substring",
        params=("s",),
        description=(
            "Given a string `s`, return the longest palindromic substring of `s`. "
            "If multiple palindromic substrings share the maximum length, return the earliest (leftmost) one. "
            "Return \"\" if `s` is empty."
        ),
        public_tests=(
            (("babad",), "bab"),
            (("cbbd",), "bb"),
        ),
        hidden_tests=(
            (("",), ""),
            (("a",), "a"),
            (("racecar",), "racecar"),
            (("abcdef",), "a"),
            (("abacdfgdcaba",), "aba"),
            (("forgeeksskeegfor",), "geeksskeeg"),
        ),
        rules_exercised=("P1", "P2", "P3", "P6"),
    ),
    Task(
        id="t30_min_stack_sim",
        tier=3,
        title="Min-Stack Simulation",
        params=("ops",),
        description=(
            "Given a list of string commands `ops`, simulate a stack supporting: "
            "`\"push X\"` (push integer X), `\"pop\"` (pop top element), `\"top\"` (record top integer), "
            "and `\"min\"` (record current minimum integer in stack). All `pop`/`top`/`min` ops are guaranteed valid on non-empty stack. "
            "Return the list of recorded integers from `\"top\"` and `\"min\"` commands in execution order."
        ),
        public_tests=(
            ((["push -2", "push 0", "push -3", "min", "pop", "top", "min"],), [-3, 0, -2]),
            ((["push 5", "top", "min"],), [5, 5]),
        ),
        hidden_tests=(
            (([],), []),
            ((["push 3", "push 3", "min", "pop", "min"],), [3, 3]),
            ((["push 10", "push 4", "push 7", "min", "pop", "min", "pop", "min"],), [4, 4, 10]),
            ((["push 1", "pop", "push 2", "push -5", "top", "min"],), [-5, -5]),
            ((["push 8", "push 2", "push 5", "push 1", "min", "pop", "min", "top"],), [1, 2, 5]),
            ((["push 0", "push -1", "push -1", "pop", "min", "top"],), [-1, -1]),
        ),
        rules_exercised=("P1", "P2", "P3", "P5", "P6"),
    ),
]

TASKS_BY_ID: dict[str, Task] = {t.id: t for t in TASKS}

# Quick sanity check on RPN test 5:
# ["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]
# Let's trace with FLOOR division:
# 9+3=12; 12*-11=-132; 6 // -132 = -1 (floor div!); 10 * -1 = -10; -10 + 17 = 7; 7 + 5 = 12!
# Verified! (Whereas truncating toward zero would give 22 — floor div gives 12! Super clean test!)
