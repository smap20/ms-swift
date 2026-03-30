import sys

import pytest

from swift.cli.main import cli_main


def test_cli_main_no_args_prints_help(capsys, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['swift'])

    cli_main({'sft': 'swift.cli.sft'})

    captured = capsys.readouterr()
    assert 'Usage: swift <command> [args]' in captured.out
    assert 'Available commands: sft' in captured.out


def test_cli_main_help_flag_prints_help(capsys, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['swift', '--help'])

    cli_main({'sft': 'swift.cli.sft'})

    captured = capsys.readouterr()
    assert 'Usage: swift <command> [args]' in captured.out
    assert 'Available commands: sft' in captured.out


def test_cli_main_invalid_command_returns_error(capsys, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['swift', 'bad'])

    with pytest.raises(SystemExit) as exc_info:
        cli_main({'sft': 'swift.cli.sft'})

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert "Unknown command 'bad'." in captured.err
    assert 'Available commands: sft' in captured.out
