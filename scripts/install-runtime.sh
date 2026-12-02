#!/bin/sh
# Compatibility wrapper. The Rust CLI downloads only native vendor libraries.
set -eu
exec ./target/release/yavi download-runtime --backend "${1:-cpu}"
