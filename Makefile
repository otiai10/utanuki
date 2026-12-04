# Shortcuts for the usual cargo commands; the checks match CI (.github/workflows/ci.yml).
.DEFAULT_GOAL := help
.PHONY: help install uninstall build test lint

help: ## Show the targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 12

install: ## Put the utanuki command on PATH (~/.cargo/bin); then run `utanuki setup` once
	cargo install --path command --locked

uninstall: ## Remove the utanuki command (the runtime and models in ~/.utanuki stay)
	cargo uninstall utanuki

build: ## Build a release binary into target/release/utanuki
	cargo build --release --locked

test: ## Run the tests
	cargo test --locked

lint: ## Check formatting and clippy as CI does
	cargo fmt --check
	cargo clippy --locked --all-targets -- -D warnings
