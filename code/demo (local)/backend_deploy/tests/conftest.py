"""Release SQLite handles before tempfile cleanup on Windows.

The original test suite registers a TemporaryDirectory finalizer during import.
At pytest session end, dispose SQLAlchemy's pooled DBAPI connections so Windows
can remove its SQLite test.db without a WinError 32 after all tests passed.
"""

def pytest_sessionfinish(session, exitstatus):
    import sys
    database = sys.modules.get("app.database")
    if database is not None:
        database.engine.dispose()
