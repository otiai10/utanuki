# Shortcuts for the usual cargo commands; the checks match CI (.github/workflows/ci.yml).
.DEFAULT_GOAL := help
.PHONY: help install uninstall build test lint desktop dev

help: ## Show the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 12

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

# On macOS only the .app: the .dmg step drives Finder through AppleScript and fails in a terminal
# without that permission (or leaves its temporary volume mounted). `pnpm tauri build` makes both.
DESKTOP_BUNDLES := $(if $(filter Darwin,$(shell uname -s)),--bundles app,)

desktop: ## Build the desktop app into target/release/bundle (.app on macOS, .msi and .exe on Windows)
	cd desktop && pnpm install --frozen-lockfile && pnpm tauri build $(DESKTOP_BUNDLES)

dev: ## Run the desktop app in development mode (pnpm tauri dev)
	cd desktop && pnpm install --frozen-lockfile && pnpm tauri dev
