import re
import random
import ast
import operator
import difflib
from typing import List, Optional, Sequence

import verl.utils.reward_score.utils as utils


def _normalize_op_chars(text: str) -> str:
    # Normalize common Unicode operators to ASCII to simplify parsing.
    return (
        text.replace("×", "*")
        .replace("⋅", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
    )


def _strip_markup(text: str) -> str:
    # Remove some common generation artifacts / HTML-ish tags.
    text = text.replace("<|endoftext|>", "")
    text = re.sub(r"<\s*/?\s*think\s*>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<\s*br\s*/?\s*>", " ", text, flags=re.IGNORECASE)
    return text


def _to_float(s: str) -> Optional[float]:
    try:
        return float(s)
    except Exception:
        return None


def _extract_step_actions(text: str) -> List[tuple[float, str, float, float]]:
    """Extract a list of simple arithmetic step-actions from text.

    We treat a "step action" as a single binary operation producing a numeric result:
        a op b = out
    or equivalently:
        out = a op b

    Returns:
        List of tuples (a, op, b, out), where a/b/out are floats.
    """
    text = _normalize_op_chars(_strip_markup(text))

    # Capture both "a op b = out" and "out = a op b" forms.
    num = r"(-?\d+(?:\.\d+)?)"
    op = r"([+\-*/])"

    patterns = [
        re.compile(rf"{num}\s*{op}\s*{num}\s*=\s*{num}"),
        re.compile(rf"{num}\s*=\s*{num}\s*{op}\s*{num}"),
    ]

    out: List[tuple[float, str, float, float]] = []
    for pat in patterns:
        for m in pat.finditer(text):
            groups = m.groups()
            # For pattern 1: (a, op, b, out)
            # For pattern 2: (out, a, op, b)
            if len(groups) != 4:
                continue

            if pat is patterns[0]:
                a_s, op_s, b_s, out_s = groups
            else:
                out_s, a_s, op_s, b_s = groups

            a_v = _to_float(a_s)
            b_v = _to_float(b_s)
            out_v = _to_float(out_s)
            if a_v is None or b_v is None or out_v is None:
                continue

            out.append((float(a_v), str(op_s), float(b_v), float(out_v)))

    # Preserve the order of appearance in the original text as best as possible:
    # patterns are searched in order; within each pattern, finditer preserves order.
    return out


def _normalize_step(text: str) -> str:
    text = text.replace("<|endoftext|>", "").strip()
    text = text.rstrip(".")
    # Remove all whitespace to make matching robust to formatting.
    return re.sub(r"\s+", "", text)


def _extract_think_lines(solution_str: str) -> List[str]:
    # Prefer the assistant part if present.
    if "Assistant:" in solution_str:
        solution_str = solution_str.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in solution_str:
        solution_str = solution_str.split("<|im_start|>assistant", 1)[1]

    # Extract ALL <think>...</think> blocks if present. Some generations emit multiple <think> tags
    # (e.g., one per step), so a single regex search would miss most steps.
    blocks = re.findall(r"<think>(.*?)</think>", solution_str, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        text = "\n".join(blocks)
    else:
        text = solution_str

    lines = [ln.strip() for ln in text.splitlines()]
    return [ln for ln in lines if ln]


def compute_kth_step_similarity(
    solution_str: str,
    *,
    hint_steps: Optional[Sequence[str]],
    k: int,
    mode: str = "sequence_matcher",
) -> float:
    """Returns a similarity reward in [0, 1] for matching the k-th expert step.

    This is used by Depth-Increasing Curriculum (DFT) as a *reward shaping* signal:
    reward only depends on the k-th step (NOT the first k steps).

    Args:
        solution_str: decoded prompt+completion string.
        hint_steps: expert step strings (from parquet `hint`).
        k: 1-indexed step index to compare (k=1 compares the first step).
        mode:
            - "sequence_matcher": difflib.SequenceMatcher ratio on normalized strings.
            - "action_match": parse the k-th step as a single arithmetic action and
              compare (op, operands, result) against the expert step, allowing commutativity
              for +/* and minor formatting differences.
    """
    if not hint_steps:
        return 0.0
    hint_steps = [str(s).strip() for s in hint_steps if str(s).strip()]
    if not hint_steps:
        return 0.0

    k = int(k)
    if k <= 0:
        return 0.0
    if k > len(hint_steps):
        return 0.0

    if mode == "action_match":
        # Extract step-actions from the model generation and compare the k-th action.
        model_actions = _extract_step_actions(solution_str)
        hint_actions = _extract_step_actions(hint_steps[k - 1])

        if k > len(model_actions):
            return 0.0
        if not hint_actions:
            return 0.0

        ma, mop, mb, mout = model_actions[k - 1]
        ha, hop, hb, hout = hint_actions[0]

        # Basic operator match.
        if mop != hop:
            return 0.0

        # Compare numeric fields with a small tolerance.
        tol = 1e-6
        if abs(mout - hout) > tol:
            return 0.0

        if mop in {"+", "*"}:
            # Commutative: operands can be swapped.
            if (abs(ma - ha) <= tol and abs(mb - hb) <= tol) or (abs(ma - hb) <= tol and abs(mb - ha) <= tol):
                return 1.0
            return 0.0

        # Non-commutative: keep operand order.
        if abs(ma - ha) <= tol and abs(mb - hb) <= tol:
            return 1.0
        return 0.0

    # Default: string similarity on the k-th extracted think line.
    model_lines = _extract_think_lines(solution_str)
    if k > len(model_lines):
        return 0.0

    a = _normalize_step(model_lines[k - 1])
    b = _normalize_step(hint_steps[k - 1])
    if not a or not b:
        return 0.0

    if mode == "sequence_matcher":
        return float(difflib.SequenceMatcher(a=a, b=b).ratio())

    raise ValueError(f"Unknown mode={mode}")


def compute_prefix_steps_score(
    solution_str: str,
    *,
    hint_steps: Optional[Sequence[str]],
    k: int,
) -> float:
    """Returns [0,1] based on how many of the first k hint steps match model's <think> prefix."""
    if not hint_steps or k <= 0:
        return 0.0

    hint_steps = [str(s).strip() for s in hint_steps if str(s).strip()]
    if not hint_steps:
        return 0.0

    k = min(int(k), len(hint_steps))
    if k <= 0:
        return 0.0

    model_lines = _extract_think_lines(solution_str)
    matched = 0
    for i in range(k):
        if i >= len(model_lines):
            break
        hs = _normalize_step(hint_steps[i])
        ms = _normalize_step(model_lines[i])
        if not hs or not ms:
            break
        if hs == ms or hs in ms or ms in hs:
            matched += 1
        else:
            break
    return matched / float(k)


def compute_weighted_prefix_steps_score(
    solution_str: str,
    *,
    hint_steps: Optional[Sequence[str]],
    k: int,
    weight_mode: str = "cosine_ramp",
) -> float:
    """Weighted variant of prefix-step matching score in [0,1].

    Motivation (DFT / depth-increasing curriculum):
    - When the curriculum depth `k` grows, we want to emphasize steps closer to the current frontier.
      E.g., at large k we should care less about matching step 1 and more about matching step k.

    This function assumes *prefix* semantics: matching must be correct from step 1 upward and stops
    at the first mismatch (same as `compute_prefix_steps_score`). The difference is that matched steps
    contribute with a non-uniform weight schedule.

    Args:
        solution_str: decoded prompt+completion.
        hint_steps: ground-truth step strings.
        k: curriculum depth (number of steps to compare).
        weight_mode:
            - "uniform": identical to `compute_prefix_steps_score`.
            - "cosine_ramp": later steps get larger weights via a cosine ramp.
    """
    if not hint_steps or k <= 0:
        return 0.0

    hint_steps = [str(s).strip() for s in hint_steps if str(s).strip()]
    if not hint_steps:
        return 0.0

    k = min(int(k), len(hint_steps))
    if k <= 0:
        return 0.0

    model_lines = _extract_think_lines(solution_str)

    # Count how many prefix steps match until the first mismatch.
    matched = 0
    for i in range(k):
        if i >= len(model_lines):
            break
        hs = _normalize_step(hint_steps[i])
        ms = _normalize_step(model_lines[i])
        if not hs or not ms:
            break
        if hs == ms or hs in ms or ms in hs:
            matched += 1
        else:
            break

    if matched <= 0:
        return 0.0

    if weight_mode == "uniform":
        return matched / float(k)

    if weight_mode == "cosine_ramp":
        # Weight steps closer to k more heavily.
        # For i in [0..k-1], w_i = 0.5 * (1 - cos(pi * (i+1) / k)) in (0,1].
        import math
        weights = [0.5 * (1.0 - math.cos(math.pi * (i + 1) / float(k))) for i in range(k)]
        wsum = sum(weights) if weights else 1.0
        weights = [w / max(wsum, 1e-12) for w in weights]
        return float(sum(weights[:matched]))

    raise ValueError(f"Unknown weight_mode={weight_mode}")

def validate_equation(equation_str, available_numbers):
    """Validate that equation only uses available numbers and each number once."""
    try:
        # Extract all numbers from the equation
        numbers_in_eq = [int(n) for n in re.findall(r'\d+', equation_str)]
        
        # Check if all numbers in equation are available
        available_numbers = sorted(available_numbers)
        numbers_in_eq = sorted(numbers_in_eq)
        
        # Each number should be used exactly once
        return numbers_in_eq == available_numbers
    except:
        return False


def validate_equation_format_only(equation_str, available_numbers) -> bool:
    """A looser validity check used for the 0.1 format reward.

    We want to provide a dense bootstrap signal for RL (RFT/DFT) without allowing the
    trivial exploit of outputting the target number as the "equation".

    Conditions for passing:
    - Expression contains at least one arithmetic operator (+, -, *, /).
    - Expression mentions at least two numbers.
    - All mentioned numbers must come from the available multiset (no extras; no repeats beyond availability).

    This is intentionally weaker than `validate_equation` (which requires using *all* numbers exactly once).
    """
    try:
        if not isinstance(equation_str, str) or not equation_str.strip():
            return False

        # Require at least one operator to rule out the "just output target" exploit.
        if not re.search(r"[+\-*/]", equation_str):
            return False

        numbers_in_eq = [int(n) for n in re.findall(r"\d+", equation_str)]
        if len(numbers_in_eq) < 2:
            return False

        # Multiset containment: numbers_in_eq must be a sub-multiset of available_numbers.
        avail = sorted(list(available_numbers))
        used = sorted(numbers_in_eq)

        # Fast fail on extra numbers not present at all.
        if used and (used[0] < avail[0] or used[-1] > avail[-1]):
            pass  # continue to full multiset check below

        # Check counts.
        from collections import Counter
        ca = Counter(avail)
        cu = Counter(used)
        for k, v in cu.items():
            if ca.get(k, 0) < v:
                return False

        return True
    except Exception:
        return False


def evaluate_equation(equation_str):
    """Safely evaluate an arithmetic expression.

    IMPORTANT: Do NOT use Python `eval` directly.
    Even with restricted builtins, expressions like `9**9999999` (allowed by a naive regex)
    can hang or OOM the process by creating enormous integers.

    We instead parse with `ast` and allow only a small subset of nodes:
    - binary ops: +, -, *, /
    - unary ops: +, -
    - numeric literals (int/float)
    - parentheses (implicit in AST)
    """
    try:
        if not isinstance(equation_str, str):
            return None

        # Quick lexical filter (keeps parsing fast; AST is the real safety boundary).
        allowed_pattern = r"^[\d+\-*/().\s]+$"
        if not re.match(allowed_pattern, equation_str):
            return None

        tree = ast.parse(equation_str, mode="eval")

        # Hard limits to avoid pathological inputs.
        max_nodes = 200
        max_abs_value = 1e9
        max_int_bits = 256

        node_count = 0

        def _eval(node):
            nonlocal node_count
            node_count += 1
            if node_count > max_nodes:
                raise ValueError("Expression too large")

            if isinstance(node, ast.Expression):
                return _eval(node.body)

            # Python 3.10: numbers are ast.Constant
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                v = node.value
                if isinstance(v, int) and v.bit_length() > max_int_bits:
                    raise ValueError("Integer literal too large")
                if abs(float(v)) > max_abs_value:
                    raise ValueError("Literal too large")
                return float(v)

            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                v = _eval(node.operand)
                return +v if isinstance(node.op, ast.UAdd) else -v

            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                left = _eval(node.left)
                right = _eval(node.right)

                if isinstance(node.op, ast.Add):
                    out = left + right
                elif isinstance(node.op, ast.Sub):
                    out = left - right
                elif isinstance(node.op, ast.Mult):
                    out = left * right
                else:
                    if abs(right) < 1e-12:
                        raise ValueError("Division by zero")
                    out = left / right

                if abs(float(out)) > max_abs_value:
                    raise ValueError("Intermediate too large")
                return float(out)

            # Disallow everything else: calls, power, comparisons, subscripts, etc.
            raise ValueError(f"Disallowed node: {type(node).__name__}")

        return _eval(tree)
    except Exception:
        return None


def compute_score(solution_str, ground_truth, format_score=0.1, score=1., return_type=False):
    """The scoring function for countdown task.
    
    Args:
        solution_str: the solution text
        ground_truth: dictionary containing target number and available numbers
        method: the method to extract the solution
        format_score: the score for correct format but wrong answer
        score: the score for the correct answer
    """
    target = int(ground_truth['target'])
    numbers = ground_truth['numbers']
    
    equation = utils.extract_solution(solution_str=solution_str)
    do_print = random.randint(1, 64) == 1
    
    if do_print:
        print(f"--------------------------------")
        print(f"Target: {target} | Numbers: {numbers}")
        print(f"Extracted equation: {equation}")
        print(f"Solution string: {solution_str}")

    if equation is None:
        if do_print:
            print(f"No equation found")
        return 0 if not return_type else (0, 'No equation found')
    
    # Reward scheme (match the paper settings, while preventing reward hacking):
    # - Correctness reward: 1.0  (valid equation AND correct result)
    # - Format reward:      0.1  (valid equation BUT wrong result)
    # - Incorrect/invalid:  0.0
    #
    # Here "valid equation" means:
    # - uses ONLY the provided numbers
    # - uses EACH provided number exactly once
    # - contains at least one arithmetic operator (+, -, *, /)
    #
    # This avoids the trivial exploit "<answer> 99 </answer>" receiving 0.1.
    allowed_pattern = r"^[\d+\-*/().\s]+$"
    if not re.match(allowed_pattern, equation):
        if do_print:
            print("Invalid equation")
        return 0 if not return_type else (0, "Invalid equation")

    if not re.search(r"[+\-*/]", equation):
        if do_print:
            print("Invalid equation")
        return 0 if not return_type else (0, "Invalid equation")

    is_strict_valid = validate_equation(equation, numbers)
    if not is_strict_valid:
        if do_print:
            print("Invalid equation")
        return 0 if not return_type else (0, "Invalid equation")
        
    # Evaluate equation
    try:
        result = evaluate_equation(equation)
        if result is None:
            # If the expression cannot be evaluated, treat as invalid.
            if do_print:
                print("Could not evaluate equation")
            return 0 if not return_type else (0, "Could not evaluate equation")
            
        if abs(result - target) < 1e-5:  # Account for floating point precision
            if do_print:
                print(f"Correct equation: {equation} = {result}")
            return score if not return_type else (score, 'Correct equation')
        else:
            if do_print:
                print(f"Wrong result: equation = {result}, target = {target}")
            return format_score if not return_type else (format_score, 'Wrong result')
    except:
        if do_print:
            print("Error evaluating equation")
        # Treat evaluation errors as format failures (0 reward).
        return 0 if not return_type else (0, "Error evaluating equation")
