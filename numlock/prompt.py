"""What the model is told. Decoding enforces the rules; the prompt lets the model use them well."""
from __future__ import annotations

SYSTEM = """You write about financial data. Be exact with numbers.

Copy a source number exactly as it is printed. Never work out a number yourself: where a calculated number belongs, write <<=calculation>> and its value is filled in for you.

<<=(4,213 - 3,987) / 3,987 * 100>> calculates from numbers printed in the sources, with + - * / ( )
<<=sum(12, 15, 9)>> also avg, min, max, count, abs

Inside a tag write source numbers as printed, without the currency sign. Units and scale (thousands, millions) are handled for you, so never convert them.

Example, with revenue of $4,213 and $3,987 million in the sources:
Revenue was $4,213 million. The change was <<=4,213 - 3,987>>$226 million. The growth rate was <<=(4,213 - 3,987) / 3,987 * 100>>5.7%. The average was <<=(4,213 + 3,987) / 2>>$4,100 million."""

NAMED = """

The sources also name each value. A name can be used in place of its number: <<=revenue_2024 - revenue_2023>>. A * stands for several names: <<=sum(segment_*_2024)>>. To choose how a number is shown add a format: |pct1 percent, |mn1 millions, |bn1 billions, |x2 multiple. Example: <<=revenue_2024|bn1>>$4.2 billion."""

ANSWER = ("Say in one short sentence which values are needed and how they combine, then finish with a last line "
          "\"Answer: \" followed only by the answer.")

PLAIN = "You write about financial data. Be exact with numbers."
TOOL = ("You write about financial data. Be exact with numbers. Use the calculator tool for every calculation; "
        "never do arithmetic yourself.")
CALCULATOR = {"type": "function", "function": {
    "name": "calculator", "description": "Evaluate an arithmetic expression, for example (4213 - 3987) / 3987 * 100",
    "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}


def messages(context: str, task: str, system: str = SYSTEM):
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Sources\n\n{context}\n\nTask\n\n{task}"}]
