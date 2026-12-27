"""Run only some experiment sections: python run_stage.py E1b E2 E4"""
import sys, re
src = open("experiments.py").read()
parts = re.split(r"(?m)^(?=# ---------- E)", src)
want = sys.argv[1:]
code = parts[0] + "".join(p for p in parts[1:] if any(p.startswith(f"# ---------- {w}:") for w in want))
sys.argv = ["experiments.py"]
exec(compile(code, "experiments.py", "exec"))
