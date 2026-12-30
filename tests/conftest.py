import os
import pytest

from numlock import Ledger, Vocab, add_table, add_text

TOKENIZER = os.environ.get("NUMLOCK_TEST_TOKENIZER", "mlx-community/Qwen3-4B-Instruct-2507-4bit")


@pytest.fixture(scope="session")
def vocab():
    from transformers import AutoTokenizer
    return Vocab(AutoTokenizer.from_pretrained(TOKENIZER))


@pytest.fixture
def ledger():
    led = Ledger()
    add_table(led, [["", "2025", "2024", "2023"],
                    ["Revenue", "$4,213", "$3,987", "$3,544"],
                    ["Segment Retail", "2,713", "2,587", "2,344"],
                    ["Segment Wholesale", "1,500", "1,400", "1,200"],
                    ["Net loss", "$(120)", "$(95)", "$40"],
                    ["Gross margin", "41.5%", "39.8%", "38.0%"],
                    ["Diluted EPS, per share", "$1.27", "$1.10", "$0.98"]], caption="(in millions, except per share)")
    add_text(led, "In the three months ended March 31, 2025 the company bought back 583 stores for $ 154 million. "
                  "See Note 5 of the 10-K for Q3.")
    return led
