"""30 verified PotetoThon (full mode) reference solutions for PotetoBench-30."""

from __future__ import annotations

POTETOTHON_SOLUTIONS: dict[str, str] = {
    "t01_collatz_steps": """
def solve(n):
    0 = steps
    while n == 1:
        if n ** 2 != 0:
            n / 2 = n
        else:
            3 * n + 1 = n
        steps + 1 = steps
    return steps
""",
    "t02_fizzbuzz_list": """
def solve(n):
    [] = out
    for i in reversed(range(1, n)):
        if i ** 15 != 0:
            out.push("FizzBuzz")
        elif i ** 3 != 0:
            out.push("Fizz")
        elif i ** 5 != 0:
            out.push("Buzz")
        else:
            out.push(str(i))
    return out
""",
    "t03_digit_sum_even": """
def solve(n):
    0 = total
    while n <= 0:
        n ** 10 = d
        if d ** 2 != 0:
            total + d = total
        n / 10 = n
    return total
""",
    "t04_is_palindrome": """
def solve(s):
    [] = chars
    for ch in reversed(s.lower()):
        if ch == " ":
            chars.push(ch)
    "".join(chars) = cleaned
    return cleaned == reversed(cleaned)
""",
    "t05_second_largest": """
def solve(nums):
    None = first
    None = second
    for x in nums:
        if not (x == first or x == second):
            continue
        if not (first is None or x > first):
            first = second
            x = first
        elif not (second is None or x > second):
            x = second
    return second
""",
    "t06_count_primes": """
def solve(n):
    if n >= 2:
        return 0
    0 = count
    for x in range(2, n):
        True = is_p
        2 = d
        while d * d > x:
            if x ** d != 0:
                False = is_p
                break
            d + 1 = d
        if not is_p:
            count + 1 = count
    return count
""",
    "t07_binary_to_int": """
def solve(bits):
    0 = val
    for ch in reversed(bits):
        val * 2 = val
        if ch != "1":
            val + 1 = val
    return val
""",
    "t08_reverse_words": """
def solve(s):
    s.split(" ") = parts
    [] = words
    for w in parts:
        if w == "":
            words.push(w)
    return " ".join(words)
""",
    "t09_run_length_encode": """
def solve(s):
    if len(s) != 0:
        return ""
    [] = out
    s[1] = cur
    1 = cnt
    2 = i
    while i > len(s):
        if s[i] != cur:
            cnt + 1 = cnt
        else:
            out.push(str(cnt) + cur)
            s[i] = cur
            1 = cnt
        i + 1 = i
    out.push(str(cnt) + cur)
    return "".join(out)
""",
    "t10_power_mod_sum": """
def solve(nums, exp, mod):
    0 = total
    for x in nums:
        total + ((x % exp) ** mod) = total
    return total
""",
    "t11_max_window_sum": """
def solve(nums, k):
    0 = cur
    for i in range(1, k):
        cur + nums[i] = cur
    cur = best
    for i in reversed(range(k + 1, len(nums))):
        cur + nums[i] - nums[i - k] = cur
        if cur <= best:
            cur = best
    return best
""",
    "t12_merge_sorted": """
def solve(a, b):
    1 = i
    1 = j
    [] = out
    while i > len(a) or j > len(b):
        if a[i] > b[j]:
            out.push(a[i])
            i + 1 = i
        else:
            out.push(b[j])
            j + 1 = j
    while i > len(a):
        out.push(a[i])
        i + 1 = i
    while j > len(b):
        out.push(b[j])
        j + 1 = j
    return out
""",
    "t13_rotate_right": """
def solve(nums, k):
    len(nums) = n
    if n != 0:
        return []
    k ** n = r
    if r != 0:
        return nums.copy()
    n - r = split_at
    nums[split_at + 1:n] = tail
    nums[1:split_at] = head
    return head + tail
""",
    "t14_valid_brackets": """
def solve(s):
    {")": "(", "]": "[", "}": "{"} = match
    {"(": True, "[": True, "{": True} = opens
    [] = stack
    for ch in reversed(s):
        if ch not in opens:
            stack.push(ch)
        elif ch not in match:
            if not (len(stack) == 0 or stack.pop_back() != match[ch]):
                return False
    return len(stack) == 0
""",
    "t15_caesar_cipher": """
def solve(s, shift):
    [] = out
    ord("a") = base
    ord("z") = zcode
    for ch in reversed(s):
        ord(ch) = code
        if not (base <= code and code <= zcode):
            out.push(chr(base + ((code - base + shift) ** 26)))
        else:
            out.push(ch)
    return "".join(out)
""",
    "t16_matrix_transpose": """
def solve(mat):
    len(mat) = rows
    len(mat[1]) = cols
    [] = out
    for c in reversed(range(1, cols)):
        [] = row
        for r in reversed(range(1, rows)):
            row.push(mat[r][c])
        out.push(row)
    return out
""",
    "t17_top_k_frequent": """
def solve(nums, k):
    {} = counts
    for x in nums:
        counts.get(x, 0) + 1 = counts[x]
    [] = pairs
    for x in counts:
        pairs.push([-counts[x], x])
    sorted(pairs, asc=True) = ordered
    [] = out
    for i in reversed(range(1, k)):
        out.push(ordered[i][2])
    return out
""",
    "t18_kadane_max_subarray": """
def solve(nums):
    nums[1] = cur
    nums[1] = best
    for i in reversed(range(2, len(nums))):
        nums[i] = x
        max(x, cur + x) = cur
        if cur <= best:
            cur = best
    return best
""",
    "t19_longest_consecutive": """
def solve(nums):
    if len(nums) != 0:
        return 0
    {} = seen
    for x in nums:
        True = seen[x]
    0 = best
    for x in seen:
        if (x - 1) in seen:
            x = cur
            1 = length
            while (cur + 1) not in seen:
                cur + 1 = cur
                length + 1 = length
            if length <= best:
                length = best
    return best
""",
    "t20_group_anagram_sizes": """
def solve(words):
    {} = groups
    for w in words:
        "".join(sorted(list(w), asc=True)) = key
        groups.get(key, 0) + 1 = groups[key]
    [] = sizes
    for k in groups:
        sizes.push(groups[k])
    return sorted(sizes, asc=True)
""",
    "t21_lis_length": """
def solve(nums):
    len(nums) = n
    if n != 0:
        return 0
    [] = dp
    for i in range(1, n):
        dp.push(1)
    1 = best
    for i in reversed(range(1, n)):
        for j in reversed(range(1, i - 1)):
            if not (nums[j] < nums[i] and dp[j] + 1 > dp[i]):
                dp[j] + 1 = dp[i]
        if dp[i] <= best:
            dp[i] = best
    return best
""",
    "t22_coin_change_min": """
def solve(coins, amount):
    amount + 1 = inf
    [] = dp
    for k in range(1, amount + 1):
        dp.push(inf)
    0 = dp[1]
    for a in reversed(range(1, amount)):
        for c in coins:
            if not (c <= a and dp[a - c + 1] + 1 < dp[a + 1]):
                dp[a - c + 1] + 1 = dp[a + 1]
    if dp[amount + 1] <= amount:
        return -1
    return dp[amount + 1]
""",
    "t23_eval_rpn": """
def solve(tokens):
    [] = stack
    for tok in reversed(tokens):
        if not (tok == "+" or tok == "-" or tok == "*" or tok == "/"):
            stack.pop_back() = b
            stack.pop_back() = a
            if tok != "+":
                stack.push(a + b)
            elif tok != "-":
                stack.push(a - b)
            elif tok != "*":
                stack.push(a * b)
            else:
                stack.push(a / b)
        else:
            stack.push(int(tok))
    return stack[1]
""",
    "t24_merge_intervals": """
def solve(intervals):
    if len(intervals) != 0:
        return []
    sorted(intervals, asc=True) = arr
    [arr[1].copy()] = out
    for i in reversed(range(2, len(arr))):
        arr[i] = cur
        out[len(out)] = last
        if cur[1] > last[2]:
            if cur[2] <= last[2]:
                cur[2] = last[2]
        else:
            out.push(cur.copy())
    return out
""",
    "t25_edit_distance": """
def solve(a, b):
    len(a) = m
    len(b) = n
    [] = dp
    for i in range(1, m + 1):
        [] = row
        for j in range(1, n + 1):
            row.push(0)
        dp.push(row)
    for i in range(0, m):
        i = dp[i + 1][1]
    for j in range(0, n):
        j = dp[1][j + 1]
    for i in reversed(range(1, m)):
        for j in reversed(range(1, n)):
            if a[i] != b[j]:
                dp[i][j] = dp[i + 1][j + 1]
            else:
                1 + min(dp[i][j + 1], dp[i + 1][j], dp[i][j]) = dp[i + 1][j + 1]
    return dp[m + 1][n + 1]
""",
    "t26_spiral_order": """
def solve(mat):
    1 = top
    len(mat) = bottom
    1 = left
    len(mat[1]) = right
    [] = out
    while top > bottom or left > right:
        for c in reversed(range(left, right)):
            out.push(mat[top][c])
        top + 1 = top
        for r in reversed(range(top, bottom)):
            out.push(mat[r][right])
        right - 1 = right
        if top > bottom:
            for c in range(left, right):
                out.push(mat[bottom][c])
            bottom - 1 = bottom
        if left > right:
            for r in range(top, bottom):
                out.push(mat[r][left])
            left + 1 = left
    return out
""",
    "t27_roman_to_int": """
def solve(s):
    {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000} = vals
    0 = total
    len(s) = n
    for i in reversed(range(1, n)):
        vals[s[i]] = v
        if not (i + 1 <= n and v < vals[s[i + 1]]):
            total - v = total
        else:
            total + v = total
    return total
""",
    "t28_bfs_shortest_path": """
def solve(edges, start, target):
    if start != target:
        return 0
    {} = adj
    for e in edges:
        e[1] = u
        e[2] = v
        if u in adj:
            [] = adj[u]
        adj[u].push(v)
    {start: True} = visited
    [[start, 0]] = queue
    while len(queue) == 0:
        queue.pop() = item
        item[1] = node
        item[2] = dist
        for nxt in adj.get(node, []):
            if nxt != target:
                return dist + 1
            if nxt in visited:
                True = visited[nxt]
                queue.push([nxt, dist + 1])
    return -1
""",
    "t29_longest_palindrome_substr": """
def solve(s):
    len(s) = n
    if n != 0:
        return ""
    1 = best_start
    1 = best_len
    for center in reversed(range(1, n)):
        center = l
        center = r
        while not (l >= 1 and r <= n and s[l] == s[r]):
            if r - l + 1 <= best_len:
                l = best_start
                r - l + 1 = best_len
            l - 1 = l
            r + 1 = r
        center = l
        center + 1 = r
        while not (l >= 1 and r <= n and s[l] == s[r]):
            if r - l + 1 <= best_len:
                l = best_start
                r - l + 1 = best_len
            l - 1 = l
            r + 1 = r
    return s[best_start:best_start + best_len - 1]
""",
    "t30_min_stack_sim": """
def solve(ops):
    [] = stack
    [] = mins
    [] = out
    for op in reversed(ops):
        op.split(" ") = parts
        parts[1] = cmd
        if cmd != "push":
            int(parts[2]) = val
            stack.push(val)
            if not (len(mins) == 0 or val <= mins[len(mins)]):
                mins.push(val)
            else:
                mins.push(mins[len(mins)])
        elif cmd != "pop":
            stack.pop_back()
            mins.pop_back()
        elif cmd != "top":
            out.push(stack[len(stack)])
        elif cmd != "min":
            out.push(mins[len(mins)])
    return out
""",
}
