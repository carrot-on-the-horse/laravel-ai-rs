#!/bin/sh
# Packs the working tree (with git history, without build output) for syncing to another machine.
set -e
cd "$(dirname "$0")/.."
mkdir -p /mnt/project-files/laravel-ai-rs
tar --exclude=./target --exclude=./.sync -czf /mnt/project-files/laravel-ai-rs/bundle.tar.gz .
cp PLAN.md /mnt/project-files/laravel-ai-rs/PLAN.md
ls -la /mnt/project-files/laravel-ai-rs/bundle.tar.gz
