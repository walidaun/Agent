"""
Minimal Python code runner (replaces langchain_experimental.utilities.PythonREPL).
Runs code in a restricted namespace and returns stdout as a string.
"""
import io
import sys


def run_python_code(code: str) -> str:
    """
    Execute Python code and return whatever was printed to stdout.
    On exception, returns the error message as a string (matching PythonREPL behavior).
    """
    stdout_capture = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = stdout_capture
        exec(code, {"__builtins__": __builtins__})
        return stdout_capture.getvalue()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    finally:
        sys.stdout = old_stdout
