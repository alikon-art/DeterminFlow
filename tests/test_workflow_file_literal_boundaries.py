"""文件正文在解码和拼接之后仍保持字面量。"""
from __future__ import annotations

import asyncio
import json
import random

import pytest

from src.workflow.variable_resolution import resolve_placeholders


_TAIL = "TAIL"


def _resolve(content, values, variables=None, workspace=""):
    return asyncio.run(
        resolve_placeholders(content, values, variables, str(workspace))
    )


def _write(root, relative, text):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _file_variables(*keys):
    return [{"key": key, "type": "file", "required": True} for key in keys]


def _brace_escaped_json(value: str) -> str:
    """把 JSON 字符串里的花括号写成 \\uXXXX，模拟文件里没有字面量 {{ 的情况。"""
    dumped = json.dumps(value, ensure_ascii=True)
    return dumped.replace("{", "\\u007b").replace("}", "\\u007d")


# Object and array extraction each preserve escaped placeholders, private
# Unicode and literal placeholders. Concatenation also must not reopen
# template substitution.
@pytest.mark.parametrize(
    ("name", "data", "template", "expected"),
    [
        (
            "dict_escaped_placeholder",
            '{"text":"\\u007b\\u007bdanger\\u007d\\u007d"}',
            "{{payload.text}}",
            "{{danger}}",
        ),
        (
            "list_escaped_placeholder",
            '["\\u007b\\u007bdanger\\u007d\\u007d"]',
            "{{payload[0]}}",
            "{{danger}}",
        ),
        (
            "dict_private_unicode",
            '{"text":"\\uE000"}',
            "{{payload.text}}",
            "\uE000",
        ),
        (
            "list_private_unicode",
            '["\\uE000"]',
            "{{payload[0]}}",
            "\uE000",
        ),
        (
            "dict_literal_placeholder",
            '{"text":"{{danger}}"}',
            "{{payload.text}}",
            "{{danger}}",
        ),
        (
            "list_literal_placeholder",
            '["{{danger}}"]',
            "{{payload[0]}}",
            "{{danger}}",
        ),
        (
            "brace_join_stays_literal",
            "{",
            "{{payload}}{danger}} {{danger}}",
            "{{danger}} UNWANTED_EXPANSION",
        ),
    ],
)
def test_acceptance_literal_edges_match_black_box(tmp_path, name, data, template, expected):
    _write(tmp_path, "payload.json", data)

    resolved = _resolve(
        template,
        {"payload": "payload.json", "danger": "UNWANTED_EXPANSION"},
        _file_variables("payload"),
        tmp_path,
    )

    assert resolved == expected, name


def test_decoded_file_brace_does_not_join_neighboring_template(tmp_path):
    _write(tmp_path, "dict.json", '{"text":"\\u007b"}')
    _write(tmp_path, "list.json", '["\\u007b"]')
    _write(tmp_path, "raw.txt", "{")
    values = {
        "dict_file": "dict.json",
        "list_file": "list.json",
        "raw_file": "raw.txt",
        "danger": "UNWANTED_EXPANSION",
    }
    variables = _file_variables("dict_file", "list_file", "raw_file")
    expected = "{{danger}} UNWANTED_EXPANSION"

    assert _resolve(
        "{{dict_file.text}}{danger}} {{danger}}",
        values,
        variables,
        tmp_path,
    ) == expected
    assert _resolve(
        "{{list_file[0]}}{danger}} {{danger}}",
        values,
        variables,
        tmp_path,
    ) == expected
    assert _resolve(
        "{{raw_file}}{danger}} {{danger}}",
        values,
        variables,
        tmp_path,
    ) == expected


def test_file_field_equal_to_live_placeholder_stays_literal(tmp_path):
    _write(tmp_path, "payload.json", '{"text":"{{meta.note}}","other":"{{items[0]}}"}')
    _write(tmp_path, "items.json", '["{{meta.note}}"]')
    values = {
        "payload": "payload.json",
        "copied": "items.json",
        "meta": '{"note": "FROM_TEMPLATE"}',
        "items": '["FROM_LIST"]',
        "tail": _TAIL,
    }
    variables = _file_variables("payload", "copied")

    assert _resolve(
        "{{payload.text}}|{{meta.note}}|{{tail}}",
        values,
        variables,
        tmp_path,
    ) == "{{meta.note}}|FROM_TEMPLATE|TAIL"
    assert _resolve(
        "{{payload.other}}|{{items[0]}}|{{copied[0]}}",
        values,
        variables,
        tmp_path,
    ) == "{{items[0]}}|FROM_LIST|{{meta.note}}"


def test_file_alias_chain_keeps_decoded_text_literal(tmp_path):
    body = "{{tail}}\uE000\uE001{"
    _write(tmp_path, "payload.json", json.dumps({"text": body}, ensure_ascii=True))
    values = {
        "mid": "{{payload}}",
        "alias": "{{mid}}",
        "payload": "payload.json",
        "tail": _TAIL,
    }

    resolved = _resolve(
        "{{alias.text}}|{{tail}}",
        values,
        _file_variables("payload"),
        tmp_path,
    )

    assert resolved == f"{body}|{_TAIL}"


def test_template_json_embeds_exact_file_characters(tmp_path):
    body = 'say "hi" \\ \uE000 {{tail}} {\nnext'
    _write(tmp_path, "world.md", body)
    values = {
        "world_file": "world.md",
        "items": '["{{world_file}}"]',
        "meta": '{"note": "pre {{world_file}}{tail}}"}',
        "tail": _TAIL,
    }
    variables = _file_variables("world_file")

    assert _resolve("{{items[0]}}|{{tail}}", values, variables, tmp_path) == (
        f"{body}|{_TAIL}"
    )
    assert _resolve("{{meta.note}}|{{tail}}", values, variables, tmp_path) == (
        "pre " + body + "{tail}}|" + _TAIL
    )


def test_hyphenated_file_alias_extracts_literal_list_element(tmp_path):
    _write(tmp_path, "payload.json", '["FILE {{danger}}"]')

    resolved = _resolve(
        "{{alias[0]}}|{{danger}}",
        {
            "payload-file": "payload.json",
            "alias": "{{payload-file}}",
            "danger": "UNWANTED_EXPANSION",
        },
        [{"key": "payload-file", "type": "file"}],
        tmp_path,
    )

    assert resolved == "FILE {{danger}}|UNWANTED_EXPANSION"


def test_list_element_mixes_file_literal_with_template_dict_field(tmp_path):
    _write(tmp_path, "payload.json", "FILE {{danger}}")

    resolved = _resolve(
        "{{items[0]}}",
        {
            "payload": "payload.json",
            "items": '["{{payload}} and {{meta.note}}"]',
            "meta": {"note": "OK"},
            "danger": "UNWANTED_EXPANSION",
        },
        _file_variables("payload"),
        tmp_path,
    )

    assert resolved == "FILE {{danger}} and OK"


def test_non_file_collection_still_expands_nested_placeholders():
    assert _resolve(
        "{{items[0]}}|{{meta.note}}",
        {
            "items": '["see {{meta.note}} and {{language}}"]',
            "meta": '{"note": "OK {{language}}"}',
            "language": "中文",
        },
    ) == "see OK 中文 and 中文|OK 中文"
    assert _resolve(
        "{{label}}",
        {"label": "see {{meta.note}}", "meta": '{"note": "OK"}'},
    ) == "see {{meta.note}}"


def test_non_file_unicode_escape_still_expands_after_json_decode():
    resolved = _resolve(
        "{{meta.note}}|{{items[0]}}",
        {
            "meta": '{"note": "\\u007b\\u007btail\\u007d\\u007d"}',
            "items": '["\\u007b\\u007btail\\u007d\\u007d"]',
            "tail": _TAIL,
        },
    )

    assert resolved == "TAIL|TAIL"


def test_non_file_text_can_complete_placeholder_with_neighboring_template():
    resolved = _resolve(
        "{{payload}}{danger}} {{danger}}",
        {"payload": "{", "danger": "UNWANTED_EXPANSION"},
    )

    assert resolved == "UNWANTED_EXPANSION UNWANTED_EXPANSION"


def test_file_line_split_strips_and_drops_blank_lines(tmp_path):
    _write(tmp_path, "lines.txt", "  keep {{tail}}  \n\nsecond\n")

    resolved = _resolve(
        "{{lines_file[0]}}|{{lines_file[1]}}|{{tail}}",
        {"lines_file": "lines.txt", "tail": _TAIL, "idx": 1},
        _file_variables("lines_file"),
        tmp_path,
    )

    assert resolved == "keep {{tail}}|second|TAIL"


def _literal_samples() -> list[str]:
    seeds = [
        "",
        "{",
        "}",
        "{{",
        "}}",
        "{{tail}}",
        "{{meta.note}}",
        "{{items[0]}}",
        "{tail}}",
        "{{dan",
        "ger}}",
        "\uE000",
        "\uE001",
        "\uE000\uE001",
        "\uE000\uE001\uE001",
        "\uE002",
        "中文",
        '"',
        "\\",
        "\n",
        "\t",
        "\r\n",
        "\u0000",
        "\u007b",
        "\u007d",
        "😀",
        "pre {{tail}} post",
        "{{\uE000}}",
    ]
    rng = random.Random(20260926)
    generated = [
        "".join(rng.choice(seeds) for _ in range(length))
        for length in range(1, 9)
        for _ in range(4)
    ]
    private_run = "".join(chr(code) for code in range(0xE000, 0xE010))
    samples: list[str] = []
    seen: set[str] = set()
    for sample in [*seeds, private_run, *generated]:
        if sample in seen:
            continue
        seen.add(sample)
        samples.append(sample)
    return samples


def _assert_file_terminal(workspace, name: str, data: str, template: str, expected: str):
    _write(workspace, name, data)
    resolved = _resolve(
        template,
        {"payload": name, "tail": _TAIL},
        _file_variables("payload"),
        workspace,
    )
    assert resolved == expected, repr((name, data, resolved, expected))


def test_file_terminal_matrix_covers_more_than_the_seven_edges(tmp_path):
    join_template = "{{payload}}{tail}}<{{tail}}>"
    samples = _literal_samples()
    assert len(samples) > 7

    for sample in samples:
        # 文本读取使用 universal newlines，原始 CR 会先变成 LF。
        # JSON 字符串里的转义 \\r 不经过这层翻译，解码后仍是 CR。
        direct_text = sample.replace("\r\n", "\n").replace("\r", "\n")
        suffix = "{tail}}<" + _TAIL + ">"
        _assert_file_terminal(
            tmp_path,
            "direct.txt",
            sample,
            join_template,
            direct_text + suffix,
        )
        for ensure_ascii in (False, True):
            _assert_file_terminal(
                tmp_path,
                "dict.json",
                json.dumps({"text": sample}, ensure_ascii=ensure_ascii),
                "{{payload.text}}{tail}}<{{tail}}>",
                sample + suffix,
            )
            _assert_file_terminal(
                tmp_path,
                "list.json",
                json.dumps([sample], ensure_ascii=ensure_ascii),
                "{{payload[0]}}{tail}}<{{tail}}>",
                sample + suffix,
            )
        _assert_file_terminal(
            tmp_path,
            "escaped-dict.json",
            '{"text":' + _brace_escaped_json(sample) + "}",
            "{{payload.text}}|{{tail}}",
            sample + "|" + _TAIL,
        )
        _assert_file_terminal(
            tmp_path,
            "escaped-list.json",
            "[" + _brace_escaped_json(sample) + "]",
            "{{payload[0]}}|{{tail}}",
            sample + "|" + _TAIL,
        )
