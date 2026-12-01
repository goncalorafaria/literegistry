import asyncio
from unittest.mock import patch

import pytest

from literegistry.services.terminal_server import (
    PipelineLimitError,
    PipelineValidationError,
    TerminalPipelineServer,
    TerminalRequest,
    TerminalServerConfig,
    parse_pipeline,
)


def _server():
    with patch("literegistry.services.terminal_server.get_kvstore", return_value=object()):
        return TerminalPipelineServer(TerminalServerConfig())


def test_parse_pipeline_accepts_stdin_only_log_slicing():
    assert parse_pipeline("rg -i error | head -n 10") == [
        ["rg", "-i", "error"],
        ["head", "-n", "10"],
    ]


def test_parse_pipeline_accepts_grep_context_option():
    assert parse_pipeline('grep -n "Examples of Successful" -C 2') == [
        ["grep", "-n", "Examples of Successful", "-C", "2"]
    ]


def test_parse_pipeline_accepts_attached_grep_context_options():
    assert parse_pipeline('grep -i -A3 -B3 "Examples of Successful"') == [
        ["grep", "-i", "-A3", "-B3", "Examples of Successful"]
    ]


def test_parse_pipeline_accepts_head_byte_count():
    assert parse_pipeline("head -c 2000") == [["head", "-c", "2000"]]


def test_parse_pipeline_accepts_wc_line_count():
    assert parse_pipeline("wc -l") == [["wc", "-l"]]
    assert parse_pipeline("wc -l -c") == [["wc", "-l", "-c"]]


def test_parse_pipeline_rejects_semicolon_separated_wc_commands_as_shell_syntax():
    with pytest.raises(PipelineValidationError, match="shell syntax is not permitted"):
        parse_pipeline("wc -l; wc -c")


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("sort | uniq -c", [["sort"], ["uniq", "-c"]]),
        ("sort -rn | head -n 10", [["sort", "-rn"], ["head", "-n", "10"]]),
        ("sort -u", [["sort", "-u"]]),
        (
            "sort -t , -k 2,2nr | uniq -ic",
            [["sort", "-t", ",", "-k", "2,2nr"], ["uniq", "-ic"]],
        ),
        ("uniq -f2 -s 3 -w 8", [["uniq", "-f2", "-s", "3", "-w", "8"]]),
    ],
)
def test_parse_pipeline_accepts_stdin_only_sort_and_uniq(command, expected):
    assert parse_pipeline(command) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("tr '[:upper:]' '[:lower:]'", [["tr", "[:upper:]", "[:lower:]"]]),
        ("tr -d '\\r'", [["tr", "-d", "\\r"]]),
        ("tr -s '[:space:]' ' '", [["tr", "-s", "[:space:]", " "]]),
        ("tr -cd '[:print:]'", [["tr", "-cd", "[:print:]"]]),
        ("tr --delete -- '\\000-\\010'", [["tr", "--delete", "--", "\\000-\\010"]]),
    ],
)
def test_parse_pipeline_accepts_stdin_only_tr(command, expected):
    assert parse_pipeline(command) == expected


@pytest.mark.parametrize(
    "command",
    [
        "tr",
        "tr a",
        "tr a b c",
        "tr -d a b",
        "tr --output result.txt",
        "tr -f patterns.txt a",
    ],
)
def test_parse_pipeline_rejects_invalid_tr_forms(command):
    with pytest.raises(PipelineValidationError):
        parse_pipeline(command)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("cut -d, -f1,3", [["cut", "-d,", "-f1,3"]]),
        ("cut -d , -f 1", [["cut", "-d", ",", "-f", "1"]]),
        (
            "cut --delimiter=: --fields=1-2 --only-delimited",
            [["cut", "--delimiter=:", "--fields=1-2", "--only-delimited"]],
        ),
        ("cut -c 1-20", [["cut", "-c", "1-20"]]),
        ("cut -b1,4-6 --complement", [["cut", "-b1,4-6", "--complement"]]),
        ("cut -f2 - | sort -u", [["cut", "-f2", "-"], ["sort", "-u"]]),
    ],
)
def test_parse_pipeline_accepts_stdin_only_cut(command, expected):
    assert parse_pipeline(command) == expected


@pytest.mark.parametrize(
    "command",
    [
        "cut",
        "cut -f0",
        "cut -f3-1",
        "cut -f1 /etc/passwd",
        "cut -f1 input.txt",
        "cut -d:: -f1",
        "cut -d, -c1",
        "cut -f1 -c1",
        "cut --files0-from=input.txt -f1",
        "cut -f1 - -",
    ],
)
def test_parse_pipeline_rejects_invalid_or_file_reading_cut_forms(command):
    with pytest.raises(PipelineValidationError):
        parse_pipeline(command)


@pytest.mark.parametrize(
    "command",
    [
        "sort /etc/passwd",
        "sort input.txt",
        "sort -o output.txt",
        "sort --output=output.txt",
        "sort -T /tmp",
        "sort --random-source=/dev/urandom",
        "uniq input.txt",
        "uniq -c input.txt",
        "uniq input.txt output.txt",
    ],
)
def test_parse_pipeline_rejects_sort_and_uniq_file_access(command):
    with pytest.raises(PipelineValidationError):
        parse_pipeline(command)


def test_parse_pipeline_accepts_echo():
    assert parse_pipeline('echo -n "hello"') == [["echo", "-n", "hello"]]
    assert parse_pipeline("echo hi | cat") == [["echo", "hi"], ["cat"]]


def test_parse_pipeline_rejects_echo_paths():
    with pytest.raises(PipelineValidationError):
        parse_pipeline("echo /etc/passwd")


def test_parse_pipeline_accepts_stdin_only_cat_and_awk_line_limit():
    assert parse_pipeline("cat | head -n 200") == [["cat"], ["head", "-n", "200"]]
    assert parse_pipeline("awk 'NR<=200'") == [["awk", "NR<=200"]]
    assert parse_pipeline("awk '{print substr($0,1,500); exit}'") == [
        ["awk", "{print substr($0,1,500); exit}"]
    ]
    assert parse_pipeline("nl -ba | tail -n +1") == [
        ["nl", "-ba"],
        ["tail", "-n", "+1"],
    ]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            "pandoc -f markdown -t json",
            [["pandoc", "-f", "markdown", "-t", "json", "--sandbox"]],
        ),
        (
            "pandoc --from=gfm --to=native --strip-comments",
            [["pandoc", "--from=gfm", "--to=native", "--strip-comments", "--sandbox"]],
        ),
        (
            "pandoc --sandbox --from html --to plain | head -n 20",
            [
                ["pandoc", "--sandbox", "--from", "html", "--to", "plain"],
                ["head", "-n", "20"],
            ],
        ),
    ],
)
def test_parse_pipeline_accepts_stdin_only_pandoc_structure_commands(command, expected):
    assert parse_pipeline(command) == expected


@pytest.mark.parametrize(
    "command",
    [
        "pandoc -f markdown -t html",
        "pandoc -f docx -t json",
        "pandoc -f markdown -t json /etc/passwd",
        "pandoc -f markdown -t json --output=result.json",
        "pandoc -f markdown -t json --lua-filter=filter.lua",
        "pandoc -f markdown -t json --filter helper",
        "pandoc -f markdown -t json --defaults config",
        "pandoc -f markdown -t json --template template.html",
        "pandoc -f markdown",
        "pandoc -t json",
        "pandoc -f markdown -f gfm -t json",
        "pandoc -f markdown -t json -t native",
    ],
)
def test_parse_pipeline_rejects_pandoc_file_write_filter_and_ambiguous_formats(command):
    with pytest.raises(PipelineValidationError):
        parse_pipeline(command)


def test_parse_pipeline_accepts_combined_grep_flags_and_stdin_sentinel():
    assert parse_pipeline('grep -iE "January|February"') == [
        ["grep", "-i", "-E", "January|February"]
    ]
    assert parse_pipeline("rg . - | head -n 200") == [
        ["rg", ".", "-"],
        ["head", "-n", "200"],
    ]


def test_parse_pipeline_accepts_combined_rg_flags():
    assert parse_pipeline(
        "rg -in -C 3 'KC8|mild|reducing agent|over-reduc|reduct' | head -n 80"
    ) == [
        ["rg", "-i", "-n", "-C", "3", "KC8|mild|reducing agent|over-reduc|reduct"],
        ["head", "-n", "80"],
    ]
    assert parse_pipeline("rg -ivn error") == [["rg", "-i", "-v", "-n", "error"]]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("rg -oP 'item: \\K.*'", [["rg", "-o", "-P", "item: \\K.*"]]),
        ("rg --pcre2 '(?<=item: ).*'", [["rg", "--pcre2", "(?<=item: ).*"]]),
        ("rg -U 'first\\nsecond'", [["rg", "-U", "first\\nsecond"]]),
        ("grep -iA 2 error", [["grep", "-i", "-A", "2", "error"]]),
        ("grep -inB2 error", [["grep", "-i", "-n", "-B2", "error"]]),
        ("grep -oP '(?<=item: ).*'", [["grep", "-o", "-P", "(?<=item: ).*"]]),
        ("grep -- -heading", [["grep", "--", "-heading"]]),
    ],
)
def test_parse_pipeline_accepts_safe_pattern_engine_and_option_forms(command, expected):
    assert parse_pipeline(command) == expected


@pytest.mark.parametrize("command", ["rg -f patterns.txt", "grep -f patterns.txt", "rg -E utf-16 x"])
def test_parse_pipeline_keeps_pattern_files_and_rg_encoding_forbidden(command):
    with pytest.raises(PipelineValidationError):
        parse_pipeline(command)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("awk -F: '{print $1}'", [["awk", "-F:", "{print $1}"]]),
        ("awk -F'|' '{print $2}'", [["awk", "-F|", "{print $2}"]]),
        (
            "awk 'NF {print \"words=\" NF \" | \" $0}'",
            [["awk", 'NF {print "words=" NF " | " $0}']],
        ),
        ("jq -R -r 'select(length > 0)'", [["jq", "-R", "-r", "select(length > 0)"]]),
        ("sed -nE '/error|warning/p'", [["sed", "-nE", "/error|warning/p"]]),
        ("sed -e 's/foo/bar/g' -e '/bar/p'", [["sed", "-e", "s/foo/bar/g", "-e", "/bar/p"]]),
        ("sed -n '1,5p' -", [["sed", "-n", "1,5p", "-"]]),
    ],
)
def test_parse_pipeline_accepts_safe_awk_jq_and_sed_forms(command, expected):
    assert parse_pipeline(command) == expected


@pytest.mark.parametrize(
    "command",
    [
        "awk '{print $0 | \"sort\"}'",
        "awk '{print $0 > \"output.txt\"}'",
        "sed -i 's/foo/bar/' file.txt",
        "sed -in 's/foo/bar/' file.txt",
        "sed -e '1w output.txt'",
        "sed -e '1p' input.txt",
    ],
)
def test_parse_pipeline_still_rejects_awk_processes_and_sed_file_io(command):
    with pytest.raises(PipelineValidationError):
        parse_pipeline(command)


def test_parse_pipeline_accepts_trailing_or_true_as_a_noop():
    assert parse_pipeline("rg -i turnout || true") == [["rg", "-i", "turnout"]]


def test_parse_pipeline_preserves_quoted_regex_alternation():
    assert parse_pipeline('grep -i -E "queries|keys|values|tiling|kernel" -n') == [
        ["grep", "-i", "-E", "queries|keys|values|tiling|kernel", "-n"]
    ]


def test_parse_pipeline_preserves_quoted_literal_pipe():
    assert parse_pipeline('grep -n "|"') == [["grep", "-n", "|"]]


def test_parse_pipeline_preserves_quoted_angle_brackets():
    assert parse_pipeline('grep -n "<cite" -m 10') == [
        ["grep", "-n", "<cite", "-m", "10"]
    ]


def test_parse_pipeline_accepts_safe_sed_address_with_ordinary_e_text():
    assert parse_pipeline(r"sed -n '/## Sartorial\/style changes/,$p'") == [
        ["sed", "-n", r"/## Sartorial\/style changes/,$p"]
    ]


@pytest.mark.parametrize(
    "pipeline",
    [
        "rg error; cat /etc/passwd",
        "grep error < /etc/passwd",
        "awk 'system(\"id\")'",
        "sed '1e id'",
        "jq -f /etc/passwd",
        "rg error /var/log/messages",
    ],
)
def test_parse_pipeline_rejects_shell_and_file_access(pipeline):
    with pytest.raises(PipelineValidationError):
        parse_pipeline(pipeline)


def test_parse_pipeline_explains_unsupported_command():
    with pytest.raises(PipelineValidationError, match="command 'which' is not allowed"):
        parse_pipeline("which rg")


def test_terminal_server_executes_a_safe_pipeline():
    server = _server()
    response = asyncio.run(
        server.execute(
            TerminalRequest(
                contents="first\nsecond\nthird\n",
                command="head -n 2 | tail -n 1",
            )
        )
    )

    assert response.success is True
    assert response.stdout == "second\n"
    assert response.exit_code == 0


def test_terminal_server_executes_sort_and_uniq_count_pipeline():
    server = _server()
    response = asyncio.run(
        server.execute(
            TerminalRequest(
                contents="pear\napple\npear\nbanana\napple\npear\n",
                command="sort | uniq -c",
            )
        )
    )

    assert response.success is True
    assert response.stdout == "      2 apple\n      1 banana\n      3 pear\n"
    assert response.exit_code == 0


def test_terminal_server_executes_tr_normalization_pipeline():
    server = _server()
    response = asyncio.run(
        server.execute(
            TerminalRequest(
                contents="FIRST   LINE\r\nSECOND\tLINE\r\n",
                command="tr -d '\\r' | tr '[:upper:]' '[:lower:]' | tr -s '[:space:]' ' '",
            )
        )
    )

    assert response.success is True
    assert response.stdout == "first line second line "
    assert response.exit_code == 0


def test_terminal_server_executes_cut_field_selection_pipeline():
    server = _server()
    response = asyncio.run(
        server.execute(
            TerminalRequest(
                contents="alice,admin,active\nbob,user,inactive\n",
                command="cut -d, -f1,3",
            )
        )
    )

    assert response.success is True
    assert response.stdout == "alice,active\nbob,inactive\n"
    assert response.exit_code == 0


def test_terminal_server_enforces_output_limit():
    with patch("literegistry.services.terminal_server.get_kvstore", return_value=object()):
        server = TerminalPipelineServer(
            TerminalServerConfig(max_output_bytes=4, max_stderr_bytes=1024)
        )

    with pytest.raises(PipelineLimitError):
        asyncio.run(
            server.execute(
                TerminalRequest(contents="first\nsecond\n", command="head -n 2")
            )
        )


def test_terminal_metadata_registers_terminal_model():
    server = _server()

    metadata = server._metadata()

    assert metadata["model_path"] == "terminal"
    assert "rg" in metadata["extra_kwargs"]["commands"]
    assert "echo" in metadata["extra_kwargs"]["commands"]
    assert "pandoc" in metadata["extra_kwargs"]["commands"]
    assert "sort" in metadata["extra_kwargs"]["commands"]
    assert "uniq" in metadata["extra_kwargs"]["commands"]
    assert "tr" in metadata["extra_kwargs"]["commands"]
    assert "cut" in metadata["extra_kwargs"]["commands"]


def test_response_truncation_appends_missing_character_marker():
    server = _server()

    stdout, truncated, missing = server._truncate_stdout("abcdef", 3)

    assert stdout == "abc\n[ truncated (3 characters missing) ]"
    assert truncated is True
    assert missing == 3


def test_response_truncation_cannot_exceed_server_limit():
    with patch("literegistry.services.terminal_server.get_kvstore", return_value=object()):
        server = TerminalPipelineServer(TerminalServerConfig(max_response_chars=3))

    with pytest.raises(PipelineValidationError, match="server maximum"):
        server._truncate_stdout("abcdef", 4)


@pytest.mark.parametrize('command', ['cat', 'head -n 200'])
def test_large_output_does_not_deadlock_and_counts_unicode_characters(command):
    server = _server()
    server.config.max_output_bytes = 0
    text = ('é' * 6000 + '\n') * 200
    async def run():
        return await asyncio.wait_for(server.execute(TerminalRequest(
            contents=text, command=command, truncation=10000, max_runtime=3)), 5)
    result = asyncio.run(run())
    missing = len(text) - 10000
    assert result.success
    assert result.truncated_characters == missing
    assert result.stdout == text[:10000] + f'\n[ truncated ({missing} characters missing) ]'


def test_large_input_early_exit_and_downstream_pipeline():
    server = _server()
    server.config.max_output_bytes = 0
    async def run():
        return await asyncio.wait_for(server.execute(TerminalRequest(
            contents='abc\n' * 500000, command='cat | head -n 1', max_runtime=3)), 5)
    assert asyncio.run(run()).stdout == 'abc\n'


@pytest.mark.parametrize('cancel', [False, True])
def test_subprocess_timeout_and_cancellation_reap_child(cancel):
    import sys
    real_spawn = asyncio.create_subprocess_exec
    children = []
    async def spawn(*args, **kwargs):
        child = await real_spawn(sys.executable, '-c',
            "import sys,time; sys.stdout.write('x'*200000); sys.stdout.flush(); time.sleep(60)",
            **kwargs)
        children.append(child)
        return child
    async def run():
        server = _server()
        with patch('asyncio.create_subprocess_exec', side_effect=spawn):
            task = asyncio.create_task(server.execute(TerminalRequest(
                contents='x'*1000000, command='cat', max_runtime=0.2 if not cancel else 5)))
            if cancel:
                while not children:
                    await asyncio.sleep(0.01)
                task.cancel()
            with pytest.raises(asyncio.CancelledError if cancel else asyncio.TimeoutError):
                await asyncio.wait_for(task, 3)
        assert children[0].returncode is not None
    asyncio.run(run())


@pytest.mark.parametrize("pattern", [r'"a\|b"', r"'a\|b'", r'"a\\|b"'])
@pytest.mark.parametrize("suffix, expected", [("", "1:A\n3:B\n"), (" | head -n 1", "1:A\n")])
def test_quoted_grep_alternation_preserves_argument_and_pipeline(pattern, suffix, expected):
    command = "grep -n -i " + pattern + suffix
    assert parse_pipeline(command)[0] == ["grep", "-n", "-i", r"a\|b"]
    response = asyncio.run(_server().execute(TerminalRequest(
        contents="A\nskip\nB\n", command=command,
    )))
    assert response.success is True
    assert response.stdout == expected
    assert response.exit_code == 0


@pytest.mark.parametrize("command", ["head", "tail"])
@pytest.mark.parametrize("option", ["-n5", "--lines=5", "-c5", "--bytes=5", "-n+5", "-c-5", "-n 5", "--bytes 5"])
def test_head_tail_count_forms(command, option):
    assert parse_pipeline(f"{command} {option}") == [[command, *option.split()]]


@pytest.mark.parametrize("option", ["-n", "-c", "-n+-5", "--bytes=", "--lines=abc", "-c5 /etc/passwd"])
def test_head_tail_invalid_counts(option):
    with pytest.raises(PipelineValidationError):
        parse_pipeline(f"head {option}")


def test_terminal_input_limit_default_and_override(monkeypatch):
    from literegistry.services.terminal_server import _max_input_chars
    monkeypatch.delenv("TERMINAL_MAX_INPUT_CHARS", raising=False)
    assert _max_input_chars() == 32 * 1024 * 1024
    monkeypatch.setenv("TERMINAL_MAX_INPUT_CHARS", "123")
    assert _max_input_chars() == 123
    for value in ("0", "-1", "invalid"):
        monkeypatch.setenv("TERMINAL_MAX_INPUT_CHARS", value)
        with pytest.raises(ValueError):
            _max_input_chars()
    assert TerminalRequest(contents="x" * (2 * 1024 * 1024 + 1), command="head")
