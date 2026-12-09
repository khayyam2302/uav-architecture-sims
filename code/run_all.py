"""Reproduce every result and figure. energy_budget.py must run before mcdm.py. Takes about 4.5 minutes on 4 cores."""
import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
for s in ["sim_e1_speedcap.py", "sim_e1_mpc_budget.py", "sim_e2_terminal.py", "sim_e3_fusion.py", "sim_rta.py",
          "energy_budget.py", "mcdm.py", "make_figures_pptx.py"]:
    print(">>", s, flush=True)
    subprocess.run([sys.executable, os.path.join(here, s)], check=True, cwd=here)
