"""Judging candidates.

- judge.LLMJudge     implements interfaces.Judge with a versioned prompt
- judge.JudgeError   raised for unusable judge output (the pipeline skips and counts it)
- gate.relevance_gate picks which candidates are worth judging

To try a new judge prompt, add prompts/v2.md and set CHECKER_JUDGE_PROMPT=v2.
To try a different judge entirely (e.g. two models voting), write a class with a
`judge(conjecture, candidate) -> Verdict` method and pass it in wiring.py.
"""
