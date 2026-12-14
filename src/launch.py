"""Launch the local API and dashboard together."""

import argparse
from contextlib import ExitStack
import json
import os
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

from src.config import DEFAULT_API_PORT, DEFAULT_DASHBOARD_PORT, HOST, MODELS, ROOT


def start(stack, module, arguments, environment):
    process = subprocess.Popen(
        [sys.executable, "-m", module, *arguments], cwd=ROOT, env=environment,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )

    def stop():
        if process.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            else:
                process.terminate()
        process.wait()

    stack.callback(stop)
    return process


def wait_ready(process, url, model=False):
    deadline = monotonic() + 45
    while monotonic() < deadline and process.poll() is None:
        try:
            with urlopen(url, timeout=2) as response:
                body = response.read()
            if (json.loads(body).get("model_ready") if model else body == b"ok"):
                return
        except (URLError, TimeoutError):
            pass
        sleep(.5)
    raise RuntimeError(f"Service failed to become ready at {url}. Check the startup output above.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=int, default=os.getenv("RETAINIQ_API_PORT", DEFAULT_API_PORT))
    parser.add_argument("--dashboard-port", type=int, default=os.getenv("RETAINIQ_DASHBOARD_PORT", DEFAULT_DASHBOARD_PORT))
    args = parser.parse_args()
    ports = (args.api_port, args.dashboard_port)
    if ports[0] == ports[1] or any(not 1 <= port <= 65535 for port in ports):
        parser.error("Choose two different ports between 1 and 65535.")
    if not (MODELS / "current.txt").is_file():
        parser.error("Trained model missing. Run python -m src.train from the project folder.")

    api_url = f"http://{HOST}:{args.api_port}"
    dashboard_url = f"http://{HOST}:{args.dashboard_port}"
    environment = {**os.environ, "RETAINIQ_API_URL": api_url}
    try:
        with ExitStack() as services:
            api = start(services, "uvicorn", ["api.main:app", "--host", HOST,
                                             "--port", str(args.api_port)], environment)
            wait_ready(api, f"{api_url}/health", model=True)
            dashboard = start(services, "streamlit", ["run", "app.py", "--server.headless", "true",
                                                      "--server.address", HOST, "--server.port",
                                                      str(args.dashboard_port)], environment)
            wait_ready(dashboard, f"{dashboard_url}/_stcore/health")
            print(f"Dashboard  {dashboard_url}\nAPI docs   {api_url}/docs\nPress Ctrl+C to stop both services.",
                  flush=True)
            while api.poll() is None and dashboard.poll() is None:
                sleep(.5)
            raise RuntimeError("A service exited. Check the startup output above.")
    except KeyboardInterrupt:
        return
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

