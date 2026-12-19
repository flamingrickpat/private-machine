"""Start the private-machine terminal session.

``python start_pm.py`` runs the companion assembly through the runtime CLI.
``python dev/smoke_demo.py`` runs the finite scenario checks.
"""
from pathlib import Path
from pm.app import cli
from workflows import companion

def main() -> int:
    plan = cli.launch_plan(None, companion.DEFAULT_SEED)
    config = Path(plan.config or "config.yaml")
    needs_model = plan.cognition == "real" and not plan.embed and plan.clean is None
    if plan.inspector or (needs_model and not config.is_file()):
        if not config.is_file():
            print("READ ONLY - NO MODEL CONFIGURED", flush=True)
        if plan.home is not None or (plan.checkpoint is not None and plan.checkpoint.name == "ghost.db" and plan.checkpoint.is_file()):
            from start_memory_debugger import main as debug_home
            home = plan.home if plan.home is not None else plan.runtime_root
            if plan.home is None and plan.checkpoint is not None:
                home = plan.checkpoint.parent
            return debug_home(["--home", str(home), "--config", str(config), "--port", str(plan.inspector_port)])
        print("The memory debugger needs a character home containing ghost.db. Use start_memory_debugger.py --home DIR.", flush=True)
        return 1
    return cli.start_plan(plan, assembly=companion)


if __name__ == "__main__":
    raise SystemExit(main())
