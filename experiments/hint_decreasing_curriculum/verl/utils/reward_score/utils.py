import re

def extract_solution(solution_str):
    """Extract the equation from the solution string."""
    # Prefer the assistant portion if present; otherwise fall back to full string.
    if "Assistant:" in solution_str:
        solution_str = solution_str.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in solution_str:
        solution_str = solution_str.split("<|im_start|>assistant", 1)[1]

    # Search the whole assistant message (answers may span multiple lines).
    answer_pattern = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL | re.IGNORECASE)
    matches = list(answer_pattern.finditer(solution_str))
    if not matches:
        return None

    final_answer = matches[-1].group(1).strip()

    # Strip common generation artifacts.
    final_answer = final_answer.replace("<|endoftext|>", "").strip()

    # Some models include "= target" in the answer even when asked to return only an expression.
    # If the RHS is a single number, keep only the expression part.
    m = re.match(r"^(.*?)(?:==|=)\s*-?\d+(?:\.\d+)?\s*$", final_answer)
    if m:
        final_answer = m.group(1).strip()

    # Keep only the last line if the answer contains extra commentary.
    if "\n" in final_answer:
        final_answer = final_answer.splitlines()[-1].strip()

    return final_answer if final_answer else None
