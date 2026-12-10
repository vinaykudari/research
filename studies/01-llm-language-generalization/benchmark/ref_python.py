"""30 verified pure-Python reference solutions for PotetoBench-30."""

from __future__ import annotations

PYTHON_SOLUTIONS: dict[str, str] = {
    "t01_collatz_steps": """
def solve(n):
    steps = 0
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        steps = steps + 1
    return steps
""",
    "t02_fizzbuzz_list": """
def solve(n):
    out = []
    for i in range(1, n + 1):
        if i % 15 == 0:
            out.append("FizzBuzz")
        elif i % 3 == 0:
            out.append("Fizz")
        elif i % 5 == 0:
            out.append("Buzz")
        else:
            out.append(str(i))
    return out
""",
    "t03_digit_sum_even": """
def solve(n):
    total = 0
    while n > 0:
        d = n % 10
        if d % 2 == 0:
            total = total + d
        n = n // 10
    return total
""",
    "t04_is_palindrome": """
def solve(s):
    cleaned = []
    for ch in s.lower():
        if ch != " ":
            cleaned.append(ch)
    i = 0
    j = len(cleaned) - 1
    while i < j:
        if cleaned[i] != cleaned[j]:
            return False
        i = i + 1
        j = j - 1
    return True
""",
    "t05_second_largest": """
def solve(nums):
    first = None
    second = None
    for x in nums:
        if x == first or x == second:
            continue
        if first is None or x > first:
            second = first
            first = x
        elif second is None or x > second:
            second = x
    return second
""",
    "t06_count_primes": """
def solve(n):
    if n < 2:
        return 0
    count = 0
    for x in range(2, n + 1):
        is_p = True
        d = 2
        while d * d <= x:
            if x % d == 0:
                is_p = False
                break
            d = d + 1
        if is_p:
            count = count + 1
    return count
""",
    "t07_binary_to_int": """
def solve(bits):
    val = 0
    for ch in bits:
        val = val * 2 + (1 if ch == "1" else 0)
    return val
""",
    "t08_reverse_words": """
def solve(s):
    parts = s.split(" ")
    words = []
    for w in parts:
        if w != "":
            words.append(w)
    words.reverse()
    return " ".join(words)
""",
    "t09_run_length_encode": """
def solve(s):
    if len(s) == 0:
        return ""
    out = []
    cur = s[0]
    cnt = 1
    for i in range(1, len(s)):
        if s[i] == cur:
            cnt = cnt + 1
        else:
            out.append(cur + str(cnt))
            cur = s[i]
            cnt = 1
    out.append(cur + str(cnt))
    return "".join(out)
""",
    "t10_power_mod_sum": """
def solve(nums, exp, mod):
    total = 0
    for x in nums:
        total = total + ((x ** exp) % mod)
    return total
""",
    "t11_max_window_sum": """
def solve(nums, k):
    cur = 0
    for i in range(k):
        cur = cur + nums[i]
    best = cur
    for i in range(k, len(nums)):
        cur = cur + nums[i] - nums[i - k]
        if cur > best:
            best = cur
    return best
""",
    "t12_merge_sorted": """
def solve(a, b):
    i = 0
    j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i = i + 1
        else:
            out.append(b[j])
            j = j + 1
    while i < len(a):
        out.append(a[i])
        i = i + 1
    while j < len(b):
        out.append(b[j])
        j = j + 1
    return out
""",
    "t13_rotate_right": """
def solve(nums, k):
    n = len(nums)
    if n == 0:
        return []
    r = k % n
    if r == 0:
        return list(nums)
    return nums[n - r:] + nums[:n - r]
""",
    "t14_valid_brackets": """
def solve(s):
    match = {")": "(", "]": "[", "}": "{"}
    opens = {"(": True, "[": True, "{": True}
    stack = []
    for ch in s:
        if ch in opens:
            stack.append(ch)
        elif ch in match:
            if len(stack) == 0 or stack.pop() != match[ch]:
                return False
    return len(stack) == 0
""",
    "t15_caesar_cipher": """
def solve(s, shift):
    out = []
    base = ord("a")
    for ch in s:
        code = ord(ch)
        if base <= code <= ord("z"):
            out.append(chr(base + ((code - base + shift) % 26)))
        else:
            out.append(ch)
    return "".join(out)
""",
    "t16_matrix_transpose": """
def solve(mat):
    rows = len(mat)
    cols = len(mat[0])
    out = []
    for c in range(cols):
        row = []
        for r in range(rows):
            row.append(mat[r][c])
        out.append(row)
    return out
""",
    "t17_top_k_frequent": """
def solve(nums, k):
    counts = {}
    for x in nums:
        counts[x] = counts.get(x, 0) + 1
    pairs = []
    for x in counts:
        pairs.append([-counts[x], x])
    pairs = sorted(pairs)
    out = []
    for i in range(k):
        out.append(pairs[i][1])
    return out
""",
    "t18_kadane_max_subarray": """
def solve(nums):
    cur = nums[0]
    best = nums[0]
    for i in range(1, len(nums)):
        x = nums[i]
        cur = max(x, cur + x)
        if cur > best:
            best = cur
    return best
""",
    "t19_longest_consecutive": """
def solve(nums):
    if len(nums) == 0:
        return 0
    seen = {}
    for x in nums:
        seen[x] = True
    best = 0
    for x in seen:
        if (x - 1) not in seen:
            cur = x
            length = 1
            while (cur + 1) in seen:
                cur = cur + 1
                length = length + 1
            if length > best:
                best = length
    return best
""",
    "t20_group_anagram_sizes": """
def solve(words):
    groups = {}
    for w in words:
        key = "".join(sorted(list(w)))
        groups[key] = groups.get(key, 0) + 1
    sizes = []
    for k in groups:
        sizes.append(groups[k])
    return sorted(sizes)
""",
    "t21_lis_length": """
def solve(nums):
    n = len(nums)
    if n == 0:
        return 0
    dp = [1] * n
    best = 1
    for i in range(n):
        for j in range(i):
            if nums[j] < nums[i] and dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
        if dp[i] > best:
            best = dp[i]
    return best
""",
    "t22_coin_change_min": """
def solve(coins, amount):
    inf = amount + 1
    dp = [inf] * (amount + 1)
    dp[0] = 0
    for a in range(1, amount + 1):
        for c in coins:
            if c <= a and dp[a - c] + 1 < dp[a]:
                dp[a] = dp[a - c] + 1
    if dp[amount] > amount:
        return -1
    return dp[amount]
""",
    "t23_eval_rpn": """
def solve(tokens):
    stack = []
    for tok in tokens:
        if tok == "+" or tok == "-" or tok == "*" or tok == "/":
            b = stack.pop()
            a = stack.pop()
            if tok == "+":
                stack.append(a + b)
            elif tok == "-":
                stack.append(a - b)
            elif tok == "*":
                stack.append(a * b)
            else:
                stack.append(a // b)
        else:
            stack.append(int(tok))
    return stack[0]
""",
    "t24_merge_intervals": """
def solve(intervals):
    if len(intervals) == 0:
        return []
    arr = sorted(intervals)
    out = [list(arr[0])]
    for i in range(1, len(arr)):
        cur = arr[i]
        last = out[len(out) - 1]
        if cur[0] <= last[1]:
            if cur[1] > last[1]:
                last[1] = cur[1]
        else:
            out.append(list(cur))
    return out
""",
    "t25_edit_distance": """
def solve(a, b):
    m = len(a)
    n = len(b)
    dp = []
    for i in range(m + 1):
        row = []
        for j in range(n + 1):
            row.append(0)
        dp.append(row)
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]
""",
    "t26_spiral_order": """
def solve(mat):
    top = 0
    bottom = len(mat) - 1
    left = 0
    right = len(mat[0]) - 1
    out = []
    while top <= bottom and left <= right:
        for c in range(left, right + 1):
            out.append(mat[top][c])
        top = top + 1
        for r in range(top, bottom + 1):
            out.append(mat[r][right])
        right = right - 1
        if top <= bottom:
            for c in range(right, left - 1, -1):
                out.append(mat[bottom][c])
            bottom = bottom - 1
        if left <= right:
            for r in range(bottom, top - 1, -1):
                out.append(mat[r][left])
            left = left + 1
    return out
""",
    "t27_roman_to_int": """
def solve(s):
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    n = len(s)
    for i in range(n):
        v = vals[s[i]]
        if i + 1 < n and v < vals[s[i + 1]]:
            total = total - v
        else:
            total = total + v
    return total
""",
    "t28_bfs_shortest_path": """
def solve(edges, start, target):
    if start == target:
        return 0
    adj = {}
    for e in edges:
        u = e[0]
        v = e[1]
        if u not in adj:
            adj[u] = []
        adj[u].append(v)
    visited = {start: True}
    queue = [[start, 0]]
    head = 0
    while head < len(queue):
        item = queue[head]
        head = head + 1
        node = item[0]
        dist = item[1]
        for nxt in adj.get(node, []):
            if nxt == target:
                return dist + 1
            if nxt not in visited:
                visited[nxt] = True
                queue.append([nxt, dist + 1])
    return -1
""",
    "t29_longest_palindrome_substr": """
def solve(s):
    n = len(s)
    if n == 0:
        return ""
    best_start = 0
    best_len = 1
    for center in range(n):
        l = center
        r = center
        while l >= 0 and r < n and s[l] == s[r]:
            if r - l + 1 > best_len:
                best_start = l
                best_len = r - l + 1
            l = l - 1
            r = r + 1
        l = center
        r = center + 1
        while l >= 0 and r < n and s[l] == s[r]:
            if r - l + 1 > best_len:
                best_start = l
                best_len = r - l + 1
            l = l - 1
            r = r + 1
    return s[best_start:best_start + best_len]
""",
    "t30_min_stack_sim": """
def solve(ops):
    stack = []
    mins = []
    out = []
    for op in ops:
        parts = op.split(" ")
        cmd = parts[0]
        if cmd == "push":
            val = int(parts[1])
            stack.append(val)
            if len(mins) == 0 or val <= mins[len(mins) - 1]:
                mins.append(val)
            else:
                mins.append(mins[len(mins) - 1])
        elif cmd == "pop":
            stack.pop()
            mins.pop()
        elif cmd == "top":
            out.append(stack[len(stack) - 1])
        elif cmd == "min":
            out.append(mins[len(mins) - 1])
    return out
""",
}
