"""30 verified PotetoLang reference solutions for PotetoBench-30."""

from __future__ import annotations

POTETOLANG_SOLUTIONS: dict[str, str] = {
    "t01_collatz_steps": """
craft solve [n] <<
    n =>> cur ~
    0 =>> steps ~
    spin [neq[cur | 1]] <<
        when <<
            eq[rem[cur | 2] | 0] ? <<
                div[cur | 2] :=> cur ~
            >>
            _ ? <<
                add[mul[3 | cur] | 1] :=> cur ~
            >>
        >>
        add[steps | 1] :=> steps ~
    >>
    yield steps ~
>>
""",
    "t02_fizzbuzz_list": """
craft solve [n] <<
    {} => out ~
    walk range[1 | n] => i <<
        when <<
            eq[rem[i | 15] | 0] ? <<
                push[out | "FizzBuzz"] ~
            >>
            eq[rem[i | 3] | 0] ? <<
                push[out | "Fizz"] ~
            >>
            eq[rem[i | 5] | 0] ? <<
                push[out | "Buzz"] ~
            >>
            _ ? <<
                push[out | to_str[i]] ~
            >>
        >>
    >>
    yield out ~
>>
""",
    "t03_digit_sum_even": """
craft solve [n] <<
    n =>> cur ~
    0 =>> total ~
    spin [gt[cur | 0]] <<
        rem[cur | 10] => d ~
        when <<
            eq[rem[d | 2] | 0] ? <<
                add[total | d] :=> total ~
            >>
        >>
        div[cur | 10] :=> cur ~
    >>
    yield total ~
>>
""",
    "t04_is_palindrome": """
craft solve [s] <<
    {} => chars ~
    walk lower[s] => ch <<
        when <<
            neq[ch | " "] ? <<
                push[chars | ch] ~
            >>
        >>
    >>
    join[chars | ""] => cleaned ~
    yield eq[cleaned | rev[cleaned]] ~
>>
""",
    "t05_second_largest": """
craft solve [nums] <<
    nil =>> first ~
    nil =>> second ~
    walk nums => x <<
        when <<
            either[eq[x | first] | eq[x | second]] ? <<
                skip ~
            >>
        >>
        when <<
            either[is_nil[first] | gt[x | first]] ? <<
                first :=> second ~
                x :=> first ~
            >>
            either[is_nil[second] | gt[x | second]] ? <<
                x :=> second ~
            >>
        >>
    >>
    yield second ~
>>
""",
    "t06_count_primes": """
craft solve [n] <<
    when <<
        lt[n | 2] ? <<
            yield 0 ~
        >>
    >>
    0 =>> cnt ~
    walk range[2 | n] => x <<
        yay =>> is_p ~
        2 =>> d ~
        spin [le[mul[d | d] | x]] <<
            when <<
                eq[rem[x | d] | 0] ? <<
                    nay :=> is_p ~
                    halt ~
                >>
            >>
            add[d | 1] :=> d ~
        >>
        when <<
            is_p ? <<
                add[cnt | 1] :=> cnt ~
            >>
        >>
    >>
    yield cnt ~
>>
""",
    "t07_binary_to_int": """
craft solve [bits] <<
    0 =>> val ~
    walk bits => ch <<
        mul[val | 2] :=> val ~
        when <<
            eq[ch | "1"] ? <<
                add[val | 1] :=> val ~
            >>
        >>
    >>
    yield val ~
>>
""",
    "t08_reverse_words": """
craft solve [s] <<
    {} => words ~
    walk split[s | " "] => w <<
        when <<
            neq[w | ""] ? <<
                push[words | w] ~
            >>
        >>
    >>
    yield join[rev[words] | " "] ~
>>
""",
    "t09_run_length_encode": """
craft solve [s] <<
    when <<
        eq[len[s] | 0] ? <<
            yield "" ~
        >>
    >>
    {} => parts ~
    at[s | 1] =>> cur ~
    1 =>> cnt ~
    2 =>> i ~
    spin [le[i | len[s]]] <<
        at[s | i] => ch ~
        when <<
            eq[ch | cur] ? <<
                add[cnt | 1] :=> cnt ~
            >>
            _ ? <<
                push[parts | glue[cur | to_str[cnt]]] ~
                ch :=> cur ~
                1 :=> cnt ~
            >>
        >>
        add[i | 1] :=> i ~
    >>
    push[parts | glue[cur | to_str[cnt]]] ~
    yield join[parts | ""] ~
>>
""",
    "t10_power_mod_sum": """
craft solve [nums | exp | mod] <<
    0 =>> total ~
    walk nums => x <<
        add[total | rem[pow[x | exp] | mod]] :=> total ~
    >>
    yield total ~
>>
""",
    "t11_max_window_sum": """
craft solve [nums | k] <<
    0 =>> cur ~
    walk range[1 | k] => i <<
        add[cur | at[nums | i]] :=> cur ~
    >>
    cur =>> best ~
    walk range[add[k | 1] | len[nums]] => i <<
        sub[add[cur | at[nums | i]] | at[nums | sub[i | k]]] :=> cur ~
        when <<
            gt[cur | best] ? <<
                cur :=> best ~
            >>
        >>
    >>
    yield best ~
>>
""",
    "t12_merge_sorted": """
craft solve [a | b] <<
    1 =>> i ~
    1 =>> j ~
    {} => out ~
    spin [both[le[i | len[a]] | le[j | len[b]]]] <<
        when <<
            le[at[a | i] | at[b | j]] ? <<
                push[out | at[a | i]] ~
                add[i | 1] :=> i ~
            >>
            _ ? <<
                push[out | at[b | j]] ~
                add[j | 1] :=> j ~
            >>
        >>
    >>
    spin [le[i | len[a]]] <<
        push[out | at[a | i]] ~
        add[i | 1] :=> i ~
    >>
    spin [le[j | len[b]]] <<
        push[out | at[b | j]] ~
        add[j | 1] :=> j ~
    >>
    yield out ~
>>
""",
    "t13_rotate_right": """
craft solve [nums | k] <<
    len[nums] => n ~
    when <<
        eq[n | 0] ? <<
            yield {} ~
        >>
    >>
    rem[k | n] => r ~
    when <<
        eq[r | 0] ? <<
            yield copy[nums] ~
        >>
    >>
    sub[n | r] => split_at ~
    slice[nums | add[split_at | 1] | n] => tail ~
    slice[nums | 1 | split_at] => head ~
    yield glue[tail | head] ~
>>
""",
    "t14_valid_brackets": """
craft solve [s] <<
    %{ ")" => "(" | "]" => "[" | "}" => "{" } => match ~
    %{ "(" => yay | "[" => yay | "{" => yay } => opens ~
    {} => stack ~
    walk s => ch <<
        when <<
            has[opens | ch] ? <<
                push[stack | ch] ~
            >>
            has[match | ch] ? <<
                when <<
                    eq[len[stack] | 0] ? <<
                        yield nay ~
                    >>
                >>
                when <<
                    neq[pop[stack] | get[match | ch]] ? <<
                        yield nay ~
                    >>
                >>
            >>
        >>
    >>
    yield eq[len[stack] | 0] ~
>>
""",
    "t15_caesar_cipher": """
craft solve [s | shift] <<
    ord["a"] => base ~
    ord["z"] => zcode ~
    {} => out ~
    walk s => ch <<
        ord[ch] => code ~
        when <<
            both[ge[code | base] | le[code | zcode]] ? <<
                rem[add[sub[code | base] | shift] | 26] => offset ~
                push[out | chr[add[base | offset]]] ~
            >>
            _ ? <<
                push[out | ch] ~
            >>
        >>
    >>
    yield join[out | ""] ~
>>
""",
    "t16_matrix_transpose": """
craft solve [mat] <<
    len[mat] => rows ~
    len[at[mat | 1]] => cols ~
    {} => out ~
    walk range[1 | cols] => c <<
        {} => row ~
        walk range[1 | rows] => r <<
            push[row | at[at[mat | r] | c]] ~
        >>
        push[out | row] ~
    >>
    yield out ~
>>
""",
    "t17_top_k_frequent": """
craft solve [nums | k] <<
    %{} => counts ~
    walk nums => x <<
        set[counts | x | add[get_or[counts | x | 0] | 1]] ~
    >>
    {} => pairs ~
    walk keys[counts] => x <<
        push[pairs | { neg[get[counts | x]] | x }] ~
    >>
    sort[pairs] => ordered ~
    {} => out ~
    walk range[1 | k] => i <<
        push[out | at[at[ordered | i] | 2]] ~
    >>
    yield out ~
>>
""",
    "t18_kadane_max_subarray": """
craft solve [nums] <<
    at[nums | 1] =>> cur ~
    at[nums | 1] =>> best ~
    walk range[2 | len[nums]] => i <<
        at[nums | i] => x ~
        max[x | add[cur | x]] :=> cur ~
        when <<
            gt[cur | best] ? <<
                cur :=> best ~
            >>
        >>
    >>
    yield best ~
>>
""",
    "t19_longest_consecutive": """
craft solve [nums] <<
    when <<
        eq[len[nums] | 0] ? <<
            yield 0 ~
        >>
    >>
    %{} => seen ~
    walk nums => x <<
        set[seen | x | yay] ~
    >>
    0 =>> best ~
    walk keys[seen] => x <<
        when <<
            flip[has[seen | sub[x | 1]]] ? <<
                x =>> cur ~
                1 =>> length ~
                spin [has[seen | add[cur | 1]]] <<
                    add[cur | 1] :=> cur ~
                    add[length | 1] :=> length ~
                >>
                when <<
                    gt[length | best] ? <<
                        length :=> best ~
                    >>
                >>
            >>
        >>
    >>
    yield best ~
>>
""",
    "t20_group_anagram_sizes": """
craft solve [words] <<
    %{} => groups ~
    walk words => w <<
        join[sort[split[w | ""]] | ""] => key ~
        set[groups | key | add[get_or[groups | key | 0] | 1]] ~
    >>
    {} => sizes ~
    walk keys[groups] => k <<
        push[sizes | get[groups | k]] ~
    >>
    yield sort[sizes] ~
>>
""",
    "t21_lis_length": """
craft solve [nums] <<
    len[nums] => n ~
    when <<
        eq[n | 0] ? <<
            yield 0 ~
        >>
    >>
    {} => dp ~
    walk range[1 | n] => _i <<
        push[dp | 1] ~
    >>
    1 =>> best ~
    walk range[1 | n] => i <<
        walk range[1 | sub[i | 1]] => j <<
            when <<
                both[lt[at[nums | j] | at[nums | i]] | gt[add[at[dp | j] | 1] | at[dp | i]]] ? <<
                    put[dp | i | add[at[dp | j] | 1]] ~
                >>
            >>
        >>
        when <<
            gt[at[dp | i] | best] ? <<
                at[dp | i] :=> best ~
            >>
        >>
    >>
    yield best ~
>>
""",
    "t22_coin_change_min": """
craft solve [coins | amount] <<
    add[amount | 1] => inf ~
    {} => dp ~
    ;; 1-based dp: index a+1 stores min coins for sum a
    walk range[1 | add[amount | 1]] => _k <<
        push[dp | inf] ~
    >>
    put[dp | 1 | 0] ~
    walk range[1 | amount] => a <<
        add[a | 1] => idx ~
        walk coins => c <<
            when <<
                le[c | a] ? <<
                    add[at[dp | add[sub[a | c] | 1]] | 1] => cand ~
                    when <<
                        lt[cand | at[dp | idx]] ? <<
                            put[dp | idx | cand] ~
                        >>
                    >>
                >>
            >>
        >>
    >>
    at[dp | add[amount | 1]] => ans ~
    when <<
        gt[ans | amount] ? <<
            yield -1 ~
        >>
    >>
    yield ans ~
>>
""",
    "t23_eval_rpn": """
craft solve [tokens] <<
    {} => stack ~
    walk tokens => tok <<
        when <<
            either[either[eq[tok | "+"] | eq[tok | "-"]] | either[eq[tok | "*"] | eq[tok | "/"]]] ? <<
                pop[stack] => b ~
                pop[stack] => a ~
                when <<
                    eq[tok | "+"] ? << push[stack | add[a | b]] ~ >>
                    eq[tok | "-"] ? << push[stack | sub[a | b]] ~ >>
                    eq[tok | "*"] ? << push[stack | mul[a | b]] ~ >>
                    _ ? << push[stack | div[a | b]] ~ >>
                >>
            >>
            _ ? <<
                push[stack | to_int[tok]] ~
            >>
        >>
    >>
    yield at[stack | 1] ~
>>
""",
    "t24_merge_intervals": """
craft solve [intervals] <<
    when <<
        eq[len[intervals] | 0] ? <<
            yield {} ~
        >>
    >>
    sort[intervals] => arr ~
    { copy[at[arr | 1]] } => out ~
    walk range[2 | len[arr]] => i <<
        at[arr | i] => cur ~
        at[out | len[out]] => last ~
        when <<
            le[at[cur | 1] | at[last | 2]] ? <<
                when <<
                    gt[at[cur | 2] | at[last | 2]] ? <<
                        put[last | 2 | at[cur | 2]] ~
                    >>
                >>
            >>
            _ ? <<
                push[out | copy[cur]] ~
            >>
        >>
    >>
    yield out ~
>>
""",
    "t25_edit_distance": """
craft solve [a | b] <<
    len[a] => m ~
    len[b] => n ~
    {} => dp ~
    walk range[1 | add[m | 1]] => i <<
        {} => row ~
        walk range[1 | add[n | 1]] => j <<
            push[row | 0] ~
        >>
        push[dp | row] ~
    >>
    walk range[0 | m] => i <<
        put[at[dp | add[i | 1]] | 1 | i] ~
    >>
    walk range[0 | n] => j <<
        put[at[dp | 1] | add[j | 1] | j] ~
    >>
    walk range[1 | m] => i <<
        walk range[1 | n] => j <<
            when <<
                eq[at[a | i] | at[b | j]] ? <<
                    put[at[dp | add[i | 1]] | add[j | 1] | at[at[dp | i] | j]] ~
                >>
                _ ? <<
                    at[at[dp | i] | add[j | 1]] => del_c ~
                    at[at[dp | add[i | 1]] | j] => ins_c ~
                    at[at[dp | i] | j] => rep_c ~
                    put[at[dp | add[i | 1]] | add[j | 1] | add[1 | min[del_c | min[ins_c | rep_c]]]] ~
                >>
            >>
        >>
    >>
    yield at[at[dp | add[m | 1]] | add[n | 1]] ~
>>
""",
    "t26_spiral_order": """
craft solve [mat] <<
    1 =>> top ~
    len[mat] =>> bottom ~
    1 =>> left ~
    len[at[mat | 1]] =>> right ~
    {} => out ~
    spin [both[le[top | bottom] | le[left | right]]] <<
        walk range[left | right] => c <<
            push[out | at[at[mat | top] | c]] ~
        >>
        add[top | 1] :=> top ~
        walk range[top | bottom] => r <<
            push[out | at[at[mat | r] | right]] ~
        >>
        sub[right | 1] :=> right ~
        when <<
            le[top | bottom] ? <<
                walk rev[range[left | right]] => c <<
                    push[out | at[at[mat | bottom] | c]] ~
                >>
                sub[bottom | 1] :=> bottom ~
            >>
        >>
        when <<
            le[left | right] ? <<
                walk rev[range[top | bottom]] => r <<
                    push[out | at[at[mat | r] | left]] ~
                >>
                add[left | 1] :=> left ~
            >>
        >>
    >>
    yield out ~
>>
""",
    "t27_roman_to_int": """
craft solve [s] <<
    %{ "I" => 1 | "V" => 5 | "X" => 10 | "L" => 50 | "C" => 100 | "D" => 500 | "M" => 1000 } => vals ~
    0 =>> total ~
    len[s] => n ~
    walk range[1 | n] => i <<
        get[vals | at[s | i]] => v ~
        when <<
            both[lt[i | n] | lt[v | get[vals | at[s | add[i | 1]]]]] ? <<
                sub[total | v] :=> total ~
            >>
            _ ? <<
                add[total | v] :=> total ~
            >>
        >>
    >>
    yield total ~
>>
""",
    "t28_bfs_shortest_path": """
craft solve [edges | start | target] <<
    when <<
        eq[start | target] ? <<
            yield 0 ~
        >>
    >>
    %{} => adj ~
    walk edges => e <<
        at[e | 1] => u ~
        at[e | 2] => v ~
        when <<
            flip[has[adj | u]] ? <<
                set[adj | u | {}] ~
            >>
        >>
        push[get[adj | u] | v] ~
    >>
    %{ start => yay } => visited ~
    { { start | 0 } } => queue ~
    1 =>> head ~
    spin [le[head | len[queue]]] <<
        at[queue | head] => item ~
        add[head | 1] :=> head ~
        at[item | 1] => node ~
        at[item | 2] => dist ~
        walk get_or[adj | node | {}] => nxt <<
            when <<
                eq[nxt | target] ? <<
                    yield add[dist | 1] ~
                >>
            >>
            when <<
                flip[has[visited | nxt]] ? <<
                    set[visited | nxt | yay] ~
                    push[queue | { nxt | add[dist | 1] }] ~
                >>
            >>
        >>
    >>
    yield -1 ~
>>
""",
    "t29_longest_palindrome_substr": """
craft solve [s] <<
    len[s] => n ~
    when <<
        eq[n | 0] ? <<
            yield "" ~
        >>
    >>
    1 =>> best_start ~
    1 =>> best_len ~
    walk range[1 | n] => center <<
        center =>> l ~
        center =>> r ~
        spin [both[both[ge[l | 1] | le[r | n]] | eq[at[s | l] | at[s | r]]]] <<
            add[sub[r | l] | 1] => cur_len ~
            when <<
                gt[cur_len | best_len] ? <<
                    l :=> best_start ~
                    cur_len :=> best_len ~
                >>
            >>
            sub[l | 1] :=> l ~
            add[r | 1] :=> r ~
        >>
        center =>> l2 ~
        add[center | 1] =>> r2 ~
        spin [both[both[ge[l2 | 1] | le[r2 | n]] | eq[at[s | l2] | at[s | r2]]]] <<
            add[sub[r2 | l2] | 1] => cur_len2 ~
            when <<
                gt[cur_len2 | best_len] ? <<
                    l2 :=> best_start ~
                    cur_len2 :=> best_len ~
                >>
            >>
            sub[l2 | 1] :=> l2 ~
            add[r2 | 1] :=> r2 ~
        >>
    >>
    yield slice[s | best_start | sub[add[best_start | best_len] | 1]] ~
>>
""",
    "t30_min_stack_sim": """
craft solve [ops] <<
    {} => stack ~
    {} => mins ~
    {} => out ~
    walk ops => op <<
        split[op | " "] => parts ~
        at[parts | 1] => cmd ~
        when <<
            eq[cmd | "push"] ? <<
                to_int[at[parts | 2]] => val ~
                push[stack | val] ~
                when <<
                    either[eq[len[mins] | 0] | le[val | at[mins | len[mins]]]] ? <<
                        push[mins | val] ~
                    >>
                    _ ? <<
                        push[mins | at[mins | len[mins]]] ~
                    >>
                >>
            >>
            eq[cmd | "pop"] ? <<
                pop[stack] ~
                pop[mins] ~
            >>
            eq[cmd | "top"] ? <<
                push[out | at[stack | len[stack]]] ~
            >>
            eq[cmd | "min"] ? <<
                push[out | at[mins | len[mins]]] ~
            >>
        >>
    >>
    yield out ~
>>
""",
}
