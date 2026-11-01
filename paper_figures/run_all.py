"""Run the Fig. 4 aggregate example or full figures with external Singapore data."""
import argparse
from pathlib import Path
import subprocess
import sys

from helpers.singapore_input import require_full_state_table

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fig4-only", action="store_true",
                        help="Run only the bundled small aggregate-data example")
    args = parser.parse_args()
    if args.fig4_only:
        scripts = ("fig4_network_configuration.py",)
    else:
        require_full_state_table()
        scripts = ("fig3_state_dynamics.py", "fig4_network_configuration.py",
                   "fig5_regime_pathways.py")
    for script in scripts:
        subprocess.run([sys.executable, str(HERE / script)], check=True)


if __name__ == "__main__":
    main()
