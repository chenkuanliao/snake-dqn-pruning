#!/usr/bin/env bash
# Fail if the staged diff mentions machine- or owner-specific details.
if git diff --cached -- . ':!scripts/privacy_check.sh' | grep -niE '/home/|gollum|ryzen|\brtx\b|5070 ?ti|\bconda\b|kingbob|brian|@gmail|rice\.edu'; then
  echo "privacy check failed" >&2
  exit 1
fi
