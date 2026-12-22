#!/bin/bash
set -euo pipefail
repo=$1
launch=$2
bash "$repo/scripts/cys-rc1/validate-alphabets.sh" "$repo" "$launch"
exec bash "$repo/scripts/cys-rc1/head.sh" "$repo" "$launch" alphabet-full
