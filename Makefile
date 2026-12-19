.PHONY: help run-install build run-applio run-tensorboard test check

help:
	@echo 'make run-install | build | run-applio | run-tensorboard | test | check'

run-install:
	./run-applio.sh install

build:
	. .venv/bin/activate && cargo build --release --locked

run-applio:
	./run-applio.sh run

run-tensorboard:
	./run-applio.sh tensorboard

test:
	. .venv/bin/activate && cargo test --workspace --locked && cargo build --locked
	APPLIO_BIN="$(CURDIR)/target/debug/applio" .venv/bin/python -m unittest discover -s frontend/tests

check:
	. .venv/bin/activate && cargo fmt --all -- --check && cargo clippy --workspace --all-targets --locked -- -D warnings
