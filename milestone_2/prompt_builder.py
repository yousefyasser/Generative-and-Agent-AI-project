from __future__ import annotations


def build_augmented_prompt(
    base_prompt: str,
    user_prompt: str,
    span_retrieval_context: str = "",
) -> str:
    sections = [base_prompt]
    sections.append(f"User request for this turn: {user_prompt}")
    if span_retrieval_context:
        sections.append(span_retrieval_context)
    sections.append(
        "Final evidence used to justify each hypothesis decision must come only from the analyzed contract spans above."
    )
    return "\n\n".join(sections)
