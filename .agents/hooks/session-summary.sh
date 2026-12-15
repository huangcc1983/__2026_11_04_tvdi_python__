#!/bin/sh
# 工作目錄為 hooks.json 所在的 .agents/，所以專案根目錄是上一層
DIR="../2026_12_10/handout/06/chapters"

COUNT=$(find "$DIR" -maxdepth 1 -name '*.md' 2>/dev/null | wc -l | tr -d ' ')
TODO=$(cat "$DIR"/*.md 2>/dev/null | grep -o '待補充' | wc -l | tr -d ' ')

MSG="講義摘要：chapters 共有 ${COUNT} 份講義，總共還有 ${TODO} 個「待補充」。"

printf '{"injectSteps":[{"systemMessage":{"systemMessage":"%s","metadata":{"user_markdown":"%s"}}}]}\n' "$MSG" "$MSG"
