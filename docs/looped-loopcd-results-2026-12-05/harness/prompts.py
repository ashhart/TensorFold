"""Fixed prompt set for the loop-depth eval. Every item has a machine check (see eval_deep.py)."""

MATH_SYS = "You are a careful mathematician."
MATH_FMT = " Reason step by step, then end with a last line of the form 'Final answer: <number>'."

MATH = [
    ("m01", "A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average speed for the whole trip in km/h?", 75),
    ("m02", "What is the sum of all positive integers n <= 100 that are divisible by 3 or by 5?", 2418),
    ("m03", "In how many ways can 5 people sit in a row if two particular people must not sit next to each other?", 72),
    ("m04", "Let f(x) = x^2 - 6x + 11. What is the minimum value of f(f(x)) over all real x?", 2),
    ("m05", "What is the remainder when 7^2026 is divided by 100?", 49),
    ("m06", "A rectangle has perimeter 56 and diagonal 20. What is its area?", 192),
    ("m07", "How many positive divisors does 360 have?", 24),
    ("m08", "If log base 2 of x plus log base 2 of (x - 6) equals 4, what is x?", 8),
    ("m09", "How many integers from 1 to 1000 inclusive are divisible by none of 2, 3 and 5?", 266),
    ("m10", "How many trailing zeros does 125! (125 factorial) have?", 31),
]

QA_SYS = "You are a concise assistant."
QA_FMT = " Answer in at most 8 words."
QA = [
    ("q01", "What is the capital of Australia?", ["canberra"]),
    ("q02", "What is the chemical symbol for tungsten?", ["w"]),
    ("q03", "Who wrote the novel Pride and Prejudice?", ["austen"]),
    ("q04", "In what year did the Berlin Wall fall?", ["1989"]),
    ("q05", "Which planet in the Solar System is the largest?", ["jupiter"]),
    ("q06", "Which chemical element has atomic number 26?", ["iron"]),
    ("q07", "Who painted the Mona Lisa?", ["leonardo", "da vinci"]),
    ("q08", "What is the smallest prime number greater than 90?", ["97"]),
]

CODE_SYS = "You are a senior Python engineer."
CODE_FMT = " Reply with a single ```python code block containing only the function (and any imports) and nothing else."
# (id, prompt, function name, test source run after the model's code; any exception or non-zero exit is a fail)
CODE = [
    ("c01", "Write a Python function is_palindrome(s) that returns True when s reads the same forwards and backwards after lowercasing it and ignoring every character that is not a letter or digit.",
     "is_palindrome",
     "assert is_palindrome('A man, a plan, a canal: Panama') is True\nassert is_palindrome('race a car') is False\nassert is_palindrome('') is True\nassert is_palindrome('No lemon, no melon') is True\nassert is_palindrome('ab') is False\n"),
    ("c02", "Write a Python function merge_intervals(intervals) that takes a list of [start, end] pairs and returns the merged, non-overlapping intervals sorted by start, as a list of [start, end] lists. Touching intervals such as [1,2] and [2,3] are merged.",
     "merge_intervals",
     "r = lambda x: [list(i) for i in x]\nassert r(merge_intervals([[1,3],[2,6],[8,10],[15,18]])) == [[1,6],[8,10],[15,18]]\nassert r(merge_intervals([[1,4],[4,5]])) == [[1,5]]\nassert r(merge_intervals([])) == []\nassert r(merge_intervals([[5,6],[1,2],[2,3]])) == [[1,3],[5,6]]\n"),
    ("c03", "Write a Python function fib(n) returning the n-th Fibonacci number with fib(0) = 0 and fib(1) = 1, computed iteratively in O(n) time.",
     "fib",
     "assert [fib(i) for i in range(10)] == [0,1,1,2,3,5,8,13,21,34]\nassert fib(50) == 12586269025\nassert fib(90) == 2880067194370816120\n"),
    ("c04", "Write a Python function word_freq(text) that returns a dict mapping each lowercase word to its count, where a word is a maximal run of ASCII letters (all other characters are separators).",
     "word_freq",
     "assert word_freq('The cat and the hat. THE END!') == {'the': 3, 'cat': 1, 'and': 1, 'hat': 1, 'end': 1}\nassert word_freq('') == {}\nassert word_freq('a-b_c d1e') == {'a':1,'b':1,'c':1,'d':1,'e':1}\n"),
    ("c05", "Write a Python function roman_to_int(s) converting a valid Roman numeral (I, V, X, L, C, D, M, with subtractive pairs such as IV and CM) to an integer.",
     "roman_to_int",
     "assert roman_to_int('III') == 3\nassert roman_to_int('IV') == 4\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('MCMXCIV') == 1994\nassert roman_to_int('MMMCMXCIX') == 3999\n"),
]

JSON_SYS = "You are a data extraction service. You output only valid JSON."
JSON_FMT = " Output only the JSON value: no prose, no code fences."
# (id, prompt, checker name)
JSON_T = [
    ("j01", "Extract from this sentence: 'Maria Lopez, 34, lives in Austin, TX and works as a nurse.' Return a JSON object with the keys name (string), age (integer), city (string), state (string) and job (string).", "j01"),
    ("j02", "Return a JSON array holding the first 6 prime numbers as integers.", "j02"),
    ("j03", "Return a JSON object with one key \"items\" whose value is a list of 3 objects, each with the keys \"sku\" (string) and \"qty\" (integer), for: sku A1 qty 4, sku B2 qty 10, sku C3 qty 1.", "j03"),
    ("j04", "Convert to JSON with the keys \"title\" (string), \"tags\" (list of strings) and \"published\" (boolean). Title: Zero to Hero; tags: go, systems, perf; status: published.", "j04"),
]
