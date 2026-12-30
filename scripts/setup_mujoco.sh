#!/usr/bin/env bash
# One-time, project-local setup of the optional MuJoCo CPU engine (Linux).
#
#   scripts/setup_mujoco.sh              create or reuse .venv-mujoco, install, verify
#   scripts/setup_mujoco.sh --check      verify only; install nothing
#   scripts/setup_mujoco.sh --recreate   rebuild .venv-mujoco (only one this script made)
#   scripts/setup_mujoco.sh --dataset    also install requirements-dataset.txt there
#                                        (Pillow; for recording camera datasets with MuJoCo)
#
# What it does: creates <repo>/.venv-mujoco with the system python3, installs
# requirements-mujoco.txt INTO THAT DIRECTORY ONLY, then verifies it by
# importing MuJoCo, compiling a model, stepping physics and running HARVEST's
# real MuJoCo worker for a few seconds of farm time.
#
# What it never does: install system-wide, touch .venv or an active virtual
# environment, use sudo, or run from a browser request.  The dashboard finds
# .venv-mujoco by itself on the next launch -- or right away with
# "Recheck availability" in Live Farm.  The Lightweight CPU engine needs none
# of this.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$REPO/.venv-mujoco"
MARKER="$VENV/.harvest-mujoco-env"
REQUIREMENTS="$REPO/requirements-mujoco.txt"
MODE="install"
DATASET=0
case "${1:-}" in
  "") ;;
  --check) MODE="check" ;;
  --recreate) MODE="recreate" ;;
  --dataset) DATASET=1 ;;
  -h|--help) sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "Unknown option: $1 (use --check, --recreate, --dataset or --help)" >&2; exit 2 ;;
esac

say()  { printf '[setup-mujoco] %s\n' "$*"; }
fail() { printf '[setup-mujoco] ERROR: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = "Linux" ] || fail "this setup supports Linux hosts (found $(uname -s))."
[ -f "$REQUIREMENTS" ] || fail "requirements-mujoco.txt is missing from this checkout."

# The interpreter that builds the environment: the system python3, never an
# active virtual environment's (so the result does not depend on one).
BASE_PYTHON=""
for candidate in /usr/bin/python3 /usr/local/bin/python3; do
  if [ -x "$candidate" ]; then BASE_PYTHON="$candidate"; break; fi
done
[ -n "$BASE_PYTHON" ] || fail "no system python3 found (looked in /usr/bin and /usr/local/bin)."
"$BASE_PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
  || fail "Python 3.10 or newer is needed ($("$BASE_PYTHON" -V 2>&1) found)."

verify() {
  # The same check the dashboard uses, with the same interpreter the worker
  # will be launched with -- then the worker itself.
  ( cd / && env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV HARVEST_MUJOCO_PYTHON="$VENV/bin/python" \
      PYTHONPATH="$REPO" "$BASE_PYTHON" -m harvest_integrations.control mujoco-check ) || return 1
  say "running the HARVEST MuJoCo worker (offline, a few seconds of farm time)…"
  ( cd / && env -u PYTHONHOME -u VIRTUAL_ENV PYTHONPATH="$REPO" MUJOCO_GL=disable \
      "$VENV/bin/python" -m harvest_integrations.simulators.runner --engine mujoco --self-test )
}

if [ "$MODE" = "check" ]; then
  [ -x "$VENV/bin/python" ] || fail ".venv-mujoco does not exist yet; run scripts/setup_mujoco.sh"
  verify || fail "the MuJoCo environment did not pass (see above)."
  say "OK: .venv-mujoco passes.  Nothing was installed."
  exit 0
fi

if [ -e "$VENV" ]; then
  # Reuse only what this script made; never adopt or overwrite a stranger.
  [ -f "$MARKER" ] || fail ".venv-mujoco exists but was not created by this script; \
it is left untouched.  Move it away, or point HARVEST_MUJOCO_PYTHON at its python."
  if [ "$MODE" = "recreate" ]; then
    say "removing the existing .venv-mujoco (created by this script)"
    rm -rf -- "$VENV"
  fi
fi
if [ ! -e "$VENV" ]; then
  say "creating .venv-mujoco with $("$BASE_PYTHON" -V 2>&1)"
  "$BASE_PYTHON" -m venv "$VENV" \
    || fail "could not create a virtual environment (on Debian/Ubuntu: apt install python3-venv)."
  printf 'created by scripts/setup_mujoco.sh\n' > "$MARKER"
else
  say "reusing .venv-mujoco"
fi

say "installing requirements-mujoco.txt into .venv-mujoco (nothing outside it changes)"
env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV -u PIP_TARGET -u PIP_PREFIX -u PIP_USER \
  "$VENV/bin/python" -m pip install --disable-pip-version-check --quiet \
  -r "$REQUIREMENTS" || fail "pip could not install the requirements (network or index problem?)."

if [ "$DATASET" = "1" ]; then
  say "installing requirements-dataset.txt into .venv-mujoco (camera dataset recording)"
  env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV -u PIP_TARGET -u PIP_PREFIX -u PIP_USER \
    "$VENV/bin/python" -m pip install --disable-pip-version-check --quiet \
    -r "$REPO/requirements-dataset.txt" || fail "pip could not install the dataset requirements."
fi

verify || fail "installed, but the environment did not pass its check (see above)."
say "OK: the MuJoCo CPU engine is ready."
say "    A running dashboard picks it up with Live Farm -> Recheck availability;"
say "    otherwise start it as usual:  ./run_harvest_dashboard.sh"
