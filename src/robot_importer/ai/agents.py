"""Runs an AI's own command line program on this computer and follows what it does.

The program is started with the tools in server.py and no others, so all it can do is look at the robot and answer.
To add another AI, write another Agent and put it in AGENTS.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path

from ..detect import find_candidates
from ..pipeline import ImportFailed, Robot, load_model, save_model
from .answer import Answer, AnswerError, resolve
from .server import repaired

MINUTES = 20


class Stopped(Exception):
    """The user pressed stop."""


class Claude:
    """Claude Code. It uses the account the user is signed in to, never an API key."""
    name, install = "Claude", "https://claude.com/claude-code"
    signed_out = "Claude isn't signed in on this computer. Open a terminal, type “claude”, sign in, and try again."

    def program(self) -> str | None:
        home = Path.home()  # apps started from an icon often don't get the terminal's PATH
        places = [home / ".local/bin", home / ".claude/local", "/opt/homebrew/bin", "/usr/local/bin", home / "AppData/Roaming/npm"]
        return shutil.which("claude") or shutil.which("claude", path=os.pathsep.join(map(str, places)))

    def command(self, work: Path, server: list[str]) -> list[str]:
        config = work / "tools.json"
        config.write_text(json.dumps({"mcpServers": {"robot": {
            "type": "stdio", "command": server[0], "args": server[1:], "env": {"PYTHONPATH": str(Path(__file__).parents[2])}}}}), encoding="utf-8")
        return [self.program(), "-p", "--input-format", "text", "--output-format", "stream-json", "--verbose", "--system-prompt-file", str(Path(__file__).with_name("prompt.md")),
                "--strict-mcp-config", "--mcp-config", str(config), "--tools", "", "--allowedTools", "mcp__robot", "--permission-mode", "dontAsk",
                "--setting-sources", "", "--disable-slash-commands", "--no-chrome", "--no-session-persistence"]

    def environment(self) -> dict:
        return {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE")}

    def read(self, line: str):
        """Turn one line of output into ("say", text), ("call", id, tool, input), ("answered", id, ok) and ("end", ok, text)."""
        try: m = json.loads(line)
        except ValueError: return
        if not isinstance(m, dict): return
        if m.get("type") == "result": yield "end", not m.get("is_error"), str(m.get("result") or "")
        content = (m.get("message") or {}).get("content") if m.get("type") in ("assistant", "user") else None
        for b in content if isinstance(content, list) else ():
            if b.get("type") == "text" and m["type"] == "assistant" and b["text"].strip(): yield "say", b["text"].strip()
            elif b.get("type") == "tool_use": yield "call", b["id"], b["name"].rpartition("__")[2], b.get("input") or {}
            elif b.get("type") == "tool_result": yield "answered", b["tool_use_id"], not b.get("is_error")

    def explain(self, text: str) -> str:
        """Why it stopped, in the user's words."""
        low = text.lower()
        if any(s in low for s in ("/login", "log in", "logged in", "api key", "authenticat", "oauth")): return self.signed_out
        if "limit" in low: return f"Claude can't do any more right now: {text.strip()[:200]}"
        if any(s in low for s in ("connect", "network", "fetch failed", "enotfound")): return "Claude couldn't be reached. Check your internet connection and try again."
        return "Claude couldn't work this robot out. Try again, or answer the questions yourself."


AGENTS = [Claude()]


class Run:
    """One go at a robot. `stop` may be called from any thread."""

    def __init__(self, agent, robot: Robot, request: str = ""):
        self.agent, self.robot, self.request = agent, robot, request
        self.process, self.stopped, self.said = None, False, {}  # `said`: the accepted answer, as the AI wrote it

    def stop(self) -> None:
        self.stopped = True; p = self.process
        if not p or p.poll() is not None: return
        try:
            if os.name == "nt": subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            else: os.killpg(p.pid, signal.SIGTERM)
        except OSError: p.kill()

    def __call__(self, tell=lambda *event: None) -> tuple[Robot, Answer]:
        """Returns the robot, repaired if it needed it, and what the AI says about it. `tell` is called with
        ("say", text), ("look", arguments), ("model", Model) and ("answer", Answer) as they happen."""
        work = self.robot.work / "ai"; work.mkdir(exist_ok=True)
        npz, repairs, answer = work / "model.npz", 0, None
        save_model(self.robot.model, npz); model = load_model(npz)
        server = [sys.executable, "-m", "robot_importer.ai.server", str(npz), self.robot.name]
        text = "Set up this robot." + (f"\n\n{self.request}" if self.request else "")
        calls, ended, said = {}, None, ""
        with open(work / "errors.txt", "w+b") as errors, open(work / "log.jsonl", "w", encoding="utf-8") as log:
            if self.stopped: raise Stopped
            alone = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
            try:
                p = self.process = subprocess.Popen(self.agent.command(work, server), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                                    cwd=work, env=self.agent.environment(), text=True, encoding="utf-8", errors="replace", **alone)
            except OSError as e: raise ImportFailed(f"{self.agent.name} couldn't be started.", str(e)) from e
            if self.stopped: self.stop()
            clock = threading.Timer(MINUTES * 60, p.kill); clock.daemon = True; clock.start()
            try:
                try: p.stdin.write(text); p.stdin.close()
                except OSError: pass  # it has already given up; what it said is below
                for line in p.stdout:
                    log.write(line)
                    for kind, *e in self.agent.read(line):
                        if kind == "say": said = e[0]; tell("say", said)
                        elif kind == "call":
                            calls[e[0]] = e[1:]
                            if e[1] == "look": tell("look", e[2])
                        elif kind == "answered" and e[1] and e[0] in calls:
                            tool, args = calls[e[0]]
                            try:
                                if tool == "repair": repairs += 1; model, answer = load_model(repaired(npz, repairs)), None; tell("model", model)
                                elif tool == "submit": answer = resolve(model, args, self.robot.name); self.said = args; tell("answer", answer)
                            except AnswerError as x: raise ImportFailed(f"{self.agent.name}'s answer couldn't be used.", str(x)) from x
                        elif kind == "end": ended = e
                p.wait()
            finally:
                clock.cancel()
                if p.poll() is None: self.stop(); p.wait()
                p.stdout.close()
            errors.seek(0); trouble = errors.read().decode("utf-8", "replace")
        if self.stopped: raise Stopped
        if not answer:
            why = ended[1] if ended and not ended[0] else "" if ended else trouble
            raise ImportFailed(self.agent.explain(why), "\n".join(filter(None, (why, said, trouble)))[-6000:])
        return replace(self.robot, model=model, candidates=find_candidates(model), wheels=list(answer.layout.wheels),
                       repaired=self.robot.repaired or repairs > 0), answer


__all__ = ["AGENTS", "Run", "Stopped"]
