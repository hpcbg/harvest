#!/usr/bin/env bash
# Project-local setup of the optional MuJoCo CPU engine (Linux).
#
# YOU NORMALLY DO NOT RUN THIS.  ./run_harvest_dashboard.sh runs it once in the
# background when no working MuJoCo environment exists.  Run it by hand only to
# troubleshoot, or where automatic setup is off (HARVEST_MUJOCO_AUTOSETUP=0).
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
# environment, use sudo, or run from a browser request.  A running dashboard
# notices the result by itself.  The Lightweight CPU engine needs none of this.
#
# Exit codes: 0 ok | 2 usage | 10 unsupported system or Python | 11 Python has no
#   venv support | 12 .venv-mujoco is not ours | 13 permission | 14 download |
#   15 no package for this computer | 16 disk full | 17 failed its check |
#   18 another setup did not finish | 19 took too long | 1 anything else
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$REPO/.venv-mujoco"
MARKER="$VENV/.harvest-mujoco-env"
# Present from the first byte of an installation until its check has passed, so
# an interrupted one is never mistaken for a working environment.
INCOMPLETE="$VENV/.harvest-setup-incomplete"
# Bounds: per connection, per download attempt, and for the whole installation.
PIP_TIMEOUT_S=15
PIP_RETRIES=2
INSTALL_TIMEOUT_S="${HARVEST_MUJOCO_SETUP_TIMEOUT_S:-900}"
REQUIREMENTS="$REPO/requirements-mujoco.txt"
MODE="install"
DATASET=0
case "${1:-}" in
  "") ;;
  --check) MODE="check" ;;
  --recreate) MODE="recreate" ;;
  --dataset) DATASET=1 ;;
  -h|--help) sed -n '2,28p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "Unknown option: $1 (use --check, --recreate, --dataset or --help)" >&2; exit 2 ;;
esac

say()  { printf '[setup-mujoco] %s\n' "$*"; }
fail() { printf '[setup-mujoco] ERROR: %s\n' "$2" >&2; exit "$1"; }   # code, sentence
# Progress for the launcher's background setup (control/mujoco_setup.py).
stage() { if [ -n "${HARVEST_MUJOCO_SETUP_STAGES:-}" ]; then printf '@stage %s\n' "$1"; fi; }

[ "$(uname -s)" = "Linux" ] || fail 10 "this setup supports Linux hosts (found $(uname -s))."
[ -f "$REQUIREMENTS" ] || fail 1 "requirements-mujoco.txt is missing from this checkout."

# The interpreter that builds the environment: the system python3, never an
# active virtual environment's (so the result does not depend on one).
BASE_PYTHON=""
for candidate in /usr/bin/python3 /usr/local/bin/python3; do
  if [ -x "$candidate" ] \
     && "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    BASE_PYTHON="$candidate"; break
  fi
done
[ -n "$BASE_PYTHON" ] \
  || fail 10 "Python 3.10 or newer is needed as /usr/bin/python3 or /usr/local/bin/python3."

clean_env() { env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV -u PIP_TARGET -u PIP_PREFIX -u PIP_USER "$@"; }

probe() {   # the same check the dashboard uses, on this environment only
  ( cd / && clean_env HARVEST_MUJOCO_PYTHON="$VENV/bin/python" PYTHONPATH="$REPO" \
      "$BASE_PYTHON" -m harvest_integrations.control mujoco-check --local )
}

verify() {
  # The check, with the same interpreter the worker will be launched with --
  # then the worker itself.  Offline: no dashboard, no session, no network.
  stage validating
  probe || return 1
  say "running the HARVEST MuJoCo worker (offline, a few seconds of farm time)…"
  ( cd / && clean_env PYTHONPATH="$REPO" MUJOCO_GL=disable timeout --foreground -k 5 180 \
      "$VENV/bin/python" -m harvest_integrations.simulators.runner --engine mujoco --self-test )
}

if [ "$MODE" = "check" ]; then
  [ -x "$VENV/bin/python" ] || fail 17 ".venv-mujoco does not exist yet; ./run_harvest_dashboard.sh creates it"
  verify || fail 17 "the MuJoCo environment did not pass (see above)."
  say "OK: .venv-mujoco passes.  Nothing was installed."
  exit 0
fi

# One installation per checkout.  The lock is on the checkout directory itself
# (no lock file) and is inherited by pip, so it outlives a killed parent.
WAITED=0
if command -v flock >/dev/null 2>&1; then
  exec 9<"$REPO"
  if ! flock -n 9; then
    say "another setup of this checkout is running; waiting for it"
    flock -w "$INSTALL_TIMEOUT_S" 9 || fail 18 "the other setup did not finish in time."
    WAITED=1
  fi
fi

if [ -e "$VENV" ] || [ -L "$VENV" ]; then
  # Reuse only what this script made; never adopt or overwrite a stranger.
  # (An empty directory holds nothing of anyone's: rmdir removes only that.)
  [ -f "$MARKER" ] || rmdir -- "$VENV" 2>/dev/null || fail 12 ".venv-mujoco exists but was not created by this script; \
it is left untouched.  Move it away, or point HARVEST_MUJOCO_PYTHON at its python."
  if [ "$MODE" = "recreate" ] && [ -e "$VENV" ]; then
    say "removing the existing .venv-mujoco (created by this script)"
    rm -rf -- "$VENV" || fail 13 "could not remove .venv-mujoco."
  fi
fi

RESUMED=0
if [ -e "$VENV" ]; then
  [ -w "$VENV" ] || fail 13 ".venv-mujoco is not writable by $(id -un)."
  say "reusing .venv-mujoco"
  if [ -e "$INCOMPLETE" ]; then
    RESUMED=1
    say "an earlier setup did not finish; completing it"
  elif ! probe >/dev/null 2>&1; then
    : > "$INCOMPLETE" || fail 13 "cannot write into .venv-mujoco."
  elif [ "$WAITED" = "1" ] && [ "$DATASET" = "0" ]; then
    say "OK: the other setup made the MuJoCo CPU engine ready."
    exit 0
  fi
else
  [ -w "$REPO" ] || fail 13 "$(id -un) cannot write to the HARVEST directory."
fi

if [ ! -e "$VENV" ] || ! clean_env "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  "$BASE_PYTHON" -c 'import venv, ensurepip' >/dev/null 2>&1 \
    || fail 11 "this Python cannot create virtual environments (on Debian/Ubuntu: apt install python3-venv)."
  say "creating .venv-mujoco with $("$BASE_PYTHON" -V 2>&1)"
  stage installing
  # Marked as ours, and as unfinished, BEFORE it is filled: an interruption at
  # any point leaves something the next run recognises and completes.
  mkdir -p -- "$VENV" || fail 13 "could not create .venv-mujoco."
  { : > "$INCOMPLETE" && printf 'created by scripts/setup_mujoco.sh\n' > "$MARKER"; } \
    || fail 13 "cannot write into .venv-mujoco."
  clean_env timeout --foreground -k 5 180 "$BASE_PYTHON" -m venv "$VENV" \
    || fail 11 "could not create a virtual environment (on Debian/Ubuntu: apt install python3-venv)."
fi

PIP_OUT="$(mktemp)"
trap 'rm -f -- "$PIP_OUT"' EXIT
pip_install() {   # install into .venv-mujoco, or say which kind of failure it was
  local code=0
  clean_env timeout --foreground -k 10 "$INSTALL_TIMEOUT_S" \
    "$VENV/bin/python" -m pip install --disable-pip-version-check --no-input --quiet \
    --timeout "$PIP_TIMEOUT_S" --retries "$PIP_RETRIES" --only-binary mujoco "$@" \
    >"$PIP_OUT" 2>&1 || code=$?
  cat "$PIP_OUT"
  [ "$code" = "0" ] && return 0
  case "$code" in 124|137) fail 19 "the installation took longer than $INSTALL_TIMEOUT_S s." ;; esac
  # Offline, pip ends with "No matching distribution" too: network errors first.
  if grep -qiE 'no space left on device|disk quota exceeded' "$PIP_OUT"; then
    fail 16 "there is not enough disk space."
  elif grep -qiE 'connection broken|connectionerror|newconnection|max retries exceeded|timed out|timeouterror|name resolution|proxyerror|sslerror|certificate_verify|could not fetch url|http error|incompleteread|connection reset' "$PIP_OUT"; then
    fail 14 "the packages could not be downloaded (network, proxy or package index)."
  elif grep -qiE 'permission denied|read-only file system' "$PIP_OUT"; then
    fail 13 "pip could not write into .venv-mujoco."
  elif grep -qiE 'no matching distribution|requires a different python|could not find a version' "$PIP_OUT"; then
    fail 15 "no MuJoCo package exists for this Python or processor ($("$BASE_PYTHON" -V 2>&1), $(uname -m))."
  fi
  fail 1 "pip could not install the requirements (see above)."
}

stage installing
say "installing requirements-mujoco.txt into .venv-mujoco (nothing outside it changes)"
pip_install -r "$REQUIREMENTS"

if [ "$DATASET" = "1" ]; then
  say "installing requirements-dataset.txt into .venv-mujoco (camera dataset recording)"
  pip_install -r "$REPO/requirements-dataset.txt"
fi

if ! verify; then
  # An interrupted download can leave half-written packages that pip believes
  # are installed.  Put them down again, once, and only in that case.
  [ "$RESUMED" = "1" ] || fail 17 "installed, but the environment did not pass its check (see above)."
  stage installing
  say "the interrupted installation is damaged; installing the packages again"
  pip_install --force-reinstall -r "$REQUIREMENTS"
  verify || fail 17 "installed, but the environment did not pass its check (see above)."
fi
rm -f -- "$INCOMPLETE"
say "OK: the MuJoCo CPU engine is ready.  A running dashboard shows it by itself."
