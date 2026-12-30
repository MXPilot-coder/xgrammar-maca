#!/usr/bin/env bash
set -euo pipefail

target=${1:?Target directory required}
project=${2:?Project required}
python=${3:-python}
case "$project" in
    outlines) package=outlines==1.2.8 ;;
    lm-format-enforcer) package=lm-format-enforcer==0.11.3 ;;
    xgrammar|llguidance|guidance) package= ;;
    *) exit 2 ;;
esac
mkdir "$target"
if [[ -n "$package" ]]; then
    "$python" -m pip --isolated install --disable-pip-version-check --no-cache-dir --only-binary=:all: --target "$target" "$package"
    exit
fi

llguidance='llguidance==1.1.0 --hash=sha256:351c6a1e69cd3431c4f3ba83f4316d7e7a6ca62801db7ca8e6a3f8eec950536a'
case "$project" in
    xgrammar) requirements=('xgrammar==0.1.27 --hash=sha256:6e0c5899b59c8e45ba3a6f3b9e7fb2ef23243f09b164f724d59c7734173bb3db') ;;
    llguidance) requirements=("$llguidance") ;;
    guidance) requirements=("$llguidance"
        'guidance==0.2.5 --hash=sha256:96b824e16aa28139643974e050644deaaa83953782f3bfdc7d45acb44d809a67'
        'guidance-stitch==0.1.5 --hash=sha256:22ab8c5e9b5db36eeb0d54822797d02c8de658595dea3b9662708edb2274f6d1') ;;
esac
printf '%s\n' "${requirements[@]}" > "$target/requirements.txt"
"$python" -m pip --isolated install --disable-pip-version-check --only-binary=:all: --no-deps --require-hashes \
    --target "$target" -r "$target/requirements.txt"
