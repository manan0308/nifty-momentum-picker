import py_compile


CORE_MODULES = [
    "scripts/live/groww_client.py",
    "scripts/live/live_portfolio.py",
    "scripts/live/server.py",
    "scripts/live/journal.py",
    "scripts/live/generate_live_signals.py",
    "scripts/live/refresh_signals.py",
]


def test_core_live_modules_compile_without_private_artifacts() -> None:
    for path in CORE_MODULES:
        py_compile.compile(path, doraise=True)
