"""Fixed prompt templates. Placeholders are filled with str.replace (not str.format) so the JSON braces are safe."""

MAIN_PROMPT = """You are given a contract and a statement. Decide whether the contract
entails the statement, contradicts it, or does not mention it.

Labels:
- Entailment: the contract supports the statement.
- Contradiction: the contract conflicts with the statement.
- NotMentioned: the contract neither supports nor conflicts with the statement.

Support your answer by quoting the sentence(s) from the contract that
you based it on. If the label is NotMentioned, return an empty list.

Respond in JSON only, in this format:
{"label": "<Entailment|Contradiction|NotMentioned>",
 "evidence": ["<quote from the contract>", ...]}

CONTRACT:
\"\"\"
{document_text}
\"\"\"

STATEMENT: {hypothesis_text}"""

CLOSED_BOOK_PROMPT = """Decide whether the following statement is typically true or false of a
non-disclosure agreement (NDA), or whether it is not something an NDA
would typically address.

Labels:
- Entailment: an NDA would typically support the statement.
- Contradiction: an NDA would typically conflict with the statement.
- NotMentioned: an NDA would typically neither support nor conflict with it.

Respond in JSON only, in this format:
{"label": "<Entailment|Contradiction|NotMentioned>"}

STATEMENT: {hypothesis_text}"""


def main_prompt(document_text: str, hypothesis_text: str) -> str:
    return MAIN_PROMPT.replace("{document_text}", document_text).replace("{hypothesis_text}", hypothesis_text)


def closed_book_prompt(hypothesis_text: str) -> str:
    return CLOSED_BOOK_PROMPT.replace("{hypothesis_text}", hypothesis_text)
