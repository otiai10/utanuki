#!/bin/sh
# Compatibility wrapper. The Rust CLI downloads only native vendor libraries.
set -eu
exec ./target/release/utanuki download-runtime --backend "${1:-cpu}"
