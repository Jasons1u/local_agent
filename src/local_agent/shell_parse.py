"""Pure-stdlib shell command tokenizer and command-intent helpers (no external deps)."""
import os
import re
import shlex

_SEP_TOKENS = {";", "&&", "||", "|", "&", "(", ")", "{", "}", "\n"}
_LEADING_KEYWORDS = {"if", "then", "elif", "else", "fi", "do", "done", "while", "until", "case", "esac", "!"}
_WRAPPER_CMDS = {"env", "command", "exec", "nohup", "setsid", "time", "nice", "stdbuf", "timeout"}
SHELL_CMDS = {"sh", "bash", "zsh", "dash"}
INTERPRETERS = SHELL_CMDS | {"python", "python3"}
_MUTATING_CMDS = {
    "rm", "mv", "cp", "mkdir", "rmdir", "touch", "chmod", "chown",
    "dd", "truncate", "ln", "install", "patch", "rsync", "unzip", "tee",
}
_MUTATING_GIT_SUBCMDS = {
    "commit", "push", "reset", "checkout", "clean", "rebase", "merge",
    "apply", "am", "cherry-pick", "tag", "stash", "switch", "restore", "config", "gc",
}
_NET_GIT_SUBCMDS = {"push", "pull", "fetch", "clone", "ls-remote"}
_NET_CMDS = {"curl", "wget", "ssh", "scp", "sftp", "nc", "ncat", "socat", "telnet", "ftp"}
_GIT_VALUE_OPTS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path", "--super-prefix"}


def extract_substitutions(cmd: str) -> list[str]:
    """Extract $(...) and `...` command substitution bodies (skipping single-quoted strings)."""
    out: list[str] = []
    i = 0
    n = len(cmd)
    in_single = False
    while i < n:
        ch = cmd[i]
        if ch == "\\" and not in_single and i + 1 < n:
            i += 2
            continue
        if ch == "'":
            in_single = not in_single
            i += 1
            continue
        if not in_single:
            if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
                depth = 1
                j = i + 2
                s_quote = False
                while j < n and depth > 0:
                    c2 = cmd[j]
                    if c2 == "\\" and not s_quote and j + 1 < n:
                        j += 2
                        continue
                    if c2 == "'":
                        s_quote = not s_quote
                    elif not s_quote:
                        if c2 == "(":
                            depth += 1
                        elif c2 == ")":
                            depth -= 1
                    j += 1
                if depth == 0:
                    out.append(cmd[i + 2 : j - 1])
                    i = j
                    continue
            elif ch == "`":
                j = i + 1
                while j < n:
                    if cmd[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if cmd[j] == "`":
                        out.append(cmd[i + 1 : j])
                        i = j + 1
                        break
                    j += 1
                else:
                    i += 1
                continue
        i += 1
    return out


def unwrap_command(seg: list[str]) -> tuple[str, list[str]]:
    """Strip env assignments and wrapper commands; return (basename, remaining_args)."""
    i = 0
    while i < len(seg):
        tok = seg[i]
        if "=" in tok and not tok.startswith("-") and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok):
            i += 1
            continue
        base = os.path.basename(tok)
        if base in _WRAPPER_CMDS:
            if base == "command" and i + 1 < len(seg) and seg[i + 1] in ("-v", "-V"):
                return "command", seg[i + 1 :]
            i += 1
            while i < len(seg) and (seg[i].startswith("-") or ("=" in seg[i] and base == "env")):
                if base == "env" and seg[i] in ("-u", "-C", "-S") and i + 1 < len(seg):
                    i += 2
                elif base in ("nice", "stdbuf") and seg[i] in ("-n", "-i", "-o", "-e") and i + 1 < len(seg):
                    i += 2
                else:
                    i += 1
            if base == "timeout" and i < len(seg):
                i += 1  # skip duration
            continue
        return base, seg[i + 1 :]
    return "", []


def parse_shell_pipelines(cmd: str, _depth: int = 0) -> tuple[list[list[list[str]]], bool]:
    """Split shell command into pipelines -> segments -> argv tokens. Returns (pipelines, parse_ok)."""
    if _depth > 4 or not cmd.strip():
        return [], True
    pipelines: list[list[list[str]]] = []
    ok = True
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=";&|()\n")
        lex.whitespace = " \t\r"
        lex.whitespace_split = True
        lex.commenters = ""
        tokens = list(lex)
    except ValueError:
        tokens = []
        ok = False

    cur_pipe: list[list[str]] = []
    cur_seg: list[str] = []

    def _flush_seg() -> None:
        nonlocal cur_seg
        if cur_seg:
            cur_pipe.append(cur_seg)
            cur_seg = []

    def _flush_pipe() -> None:
        nonlocal cur_pipe
        _flush_seg()
        if cur_pipe:
            pipelines.append(cur_pipe)
            cur_pipe = []

    for tok in tokens:
        if tok == "|":
            _flush_seg()
        elif tok in _SEP_TOKENS or (tok and all(c in ";&|(){}\n" for c in tok)):
            _flush_pipe()
        elif not cur_seg and tok in _LEADING_KEYWORDS:
            _flush_pipe()
        else:
            cur_seg.append(tok)
    _flush_pipe()

    for sub in extract_substitutions(cmd):
        sub_pipes, sub_ok = parse_shell_pipelines(sub, _depth + 1)
        pipelines.extend(sub_pipes)
        ok = ok and sub_ok

    extra: list[list[list[str]]] = []
    for pipe in list(pipelines):
        for seg in pipe:
            base, rest = unwrap_command(seg)
            if base in SHELL_CMDS:
                c_idx = -1
                inline_cmd = None
                for idx, tok in enumerate(rest):
                    if tok == "--":
                        break
                    if re.match(r"^-[A-Za-z]*c$", tok):
                        c_idx = idx
                        break
                    m_inline = re.match(r"^-[A-Za-z]*c(.+)$", tok, re.S)
                    if m_inline:
                        inline_cmd = m_inline.group(1)
                        break
                target_cmd = inline_cmd if inline_cmd is not None else (rest[c_idx + 1] if c_idx != -1 and c_idx + 1 < len(rest) else None)
                if target_cmd is not None:
                    sub_pipes, sub_ok = parse_shell_pipelines(target_cmd, _depth + 1)
                    extra.extend(sub_pipes)
                    ok = ok and sub_ok
            elif base == "eval" and rest:
                sub_pipes, sub_ok = parse_shell_pipelines(" ".join(rest), _depth + 1)
                extra.extend(sub_pipes)
                ok = ok and sub_ok
            elif base == "xargs":
                j = 0
                while j < len(rest) and rest[j].startswith("-"):
                    if rest[j] in ("-I", "-n", "-P", "-L", "-d", "-s", "-a") and j + 1 < len(rest):
                        j += 2
                    else:
                        j += 1
                if j < len(rest):
                    extra.append([rest[j:]])
    pipelines.extend(extra)
    return pipelines, ok


def git_subcommand(args: list[str]) -> tuple[str, list[str]]:
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            i += 1
            break
        if tok in _GIT_VALUE_OPTS and i + 1 < len(args):
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        return tok, args[i + 1 :]
    return "", []


def has_short_flag(args: list[str], letters: str) -> bool:
    for tok in args:
        if tok == "--":
            break
        if tok.startswith("-") and not tok.startswith("--") and len(tok) > 1:
            if any(c in tok[1:] for c in letters):
                return True
    return False


def is_chmod_exec(args: list[str]) -> bool:
    for tok in args:
        if tok == "--":
            break
        if tok.startswith("-"):
            continue
        if re.search(r"(?:^|,)[ugoa]*\+[rwxXst]*x", tok):
            return True
        if re.match(r"^[0-7]{3,4}$", tok) and any(int(d) & 1 for d in tok[-3:]):
            return True
        return False
    return False


def is_git_destructive(sub: str, rest: list[str]) -> str | None:
    if sub == "push":
        if any(t in ("-f", "--force", "--force-with-lease", "--force-if-includes") for t in rest) or any(
            t.startswith("+") and len(t) > 1 for t in rest if not t.startswith("-")
        ):
            return "Force-pushing git branch"
    elif sub == "reset" and any(t in ("--hard", "--merge") for t in rest):
        return "Hard-resetting git working tree/index"
    elif sub == "clean" and (has_short_flag(rest, "f") or "--force" in rest):
        return "Deleting untracked files with git clean"
    elif sub == "branch" and ("-D" in rest or (("-d" in rest or "--delete" in rest) and ("-f" in rest or "--force" in rest))):
        return "Force-deleting a git branch"
    elif sub == "rebase" and not any(t in ("--continue", "--skip") for t in rest):
        return "Rebasing git history"
    elif sub == "checkout" and (
        "-f" in rest
        or "--force" in rest
        or any(t in (".", "./") for t in rest if t != "--")
    ):
        return "Discarding working tree changes with git checkout"
    elif sub == "restore" and (
        "--source" in rest or any(t.startswith("--source=") for t in rest) or (
            ("--staged" not in rest) and any(t in (".", "./") for t in rest if t != "--")
        )
    ):
        return "Discarding working tree changes with git restore"
    elif sub == "stash" and rest and rest[0] in ("drop", "clear"):
        return f"Deleting saved git stash ({rest[0]})"
    return None


def is_network_upload(base: str, args: list[str]) -> bool:
    if base == "curl":
        for i, tok in enumerate(args):
            if tok in ("-d", "-F", "-T", "--data", "--data-raw", "--data-binary", "--data-urlencode", "--form", "--form-string", "--upload-file", "--json"):
                return True
            if tok.startswith(("--data=", "--data-raw=", "--data-binary=", "--form=", "--upload-file=", "--json=", "-d", "-F", "-T")):
                return True
            if tok in ("-X", "--request") and i + 1 < len(args) and args[i + 1].upper() in ("POST", "PUT", "PATCH", "DELETE"):
                return True
            if tok.startswith("--request=") and tok.split("=", 1)[1].upper() in ("POST", "PUT", "PATCH", "DELETE"):
                return True
    elif base == "wget":
        for tok in args:
            if tok.startswith(("--post-data", "--post-file", "--body-data", "--body-file")):
                return True
            if tok.startswith("--method=") and tok.split("=", 1)[1].upper() in ("POST", "PUT", "PATCH", "DELETE"):
                return True
    return False


def command_needs_network(cmd: str) -> bool:
    """Return True if parsed shell command invokes a tool that typically requires network access."""
    pipelines, ok = parse_shell_pipelines(cmd)
    if not ok:
        return bool(re.search(r"\b(curl|wget|ssh|scp|sftp|pip3?\s+install|npm\s+install|git\s+(?:push|pull|fetch|clone))\b", cmd))
    for pipe in pipelines:
        for seg in pipe:
            base, rest = unwrap_command(seg)
            if base in _NET_CMDS:
                return True
            if base == "rsync" and any(":" in t and not t.startswith("-") for t in rest):
                return True
            if base == "git":
                sub, _ = git_subcommand(rest)
                if sub in _NET_GIT_SUBCMDS:
                    return True
            if base in ("pip", "pip3") and rest and rest[0] in ("install", "download"):
                return True
            if base in ("npm", "pnpm", "yarn") and rest and rest[0] in ("install", "i", "add", "publish"):
                return True
    return False


def is_mutating_segment(base: str, rest: list[str]) -> bool:
    if base in _MUTATING_CMDS:
        return True
    if base == "git":
        sub, srest = git_subcommand(rest)
        if sub in _MUTATING_GIT_SUBCMDS:
            return True
        if sub == "branch" and (has_short_flag(srest, "dDmM") or "--delete" in srest or "--move" in srest):
            return True
    if base == "sed" and has_short_flag(rest, "i"):
        return True
    if base == "perl" and any(t.startswith(("-i", "-e")) for t in rest):
        return True
    if base == "awk" and any("inplace" in t for t in rest):
        return True
    if base == "find" and "-delete" in rest:
        return True
    if base == "tar" and any((t.startswith("-") and not t.startswith("--") and "x" in t) or t == "--extract" for t in rest):
        return True
    if base in ("pip", "pip3") and rest and rest[0] == "install":
        return True
    if base in ("apt", "apt-get") and rest and rest[0] == "install":
        return True
    if base == "curl" and any(t in ("-o", "-O", "--output") or t.startswith("--output=") for t in rest):
        return True
    if base == "wget" and any(t in ("-O", "--output-document") or t.startswith("--output-document=") for t in rest):
        return True
    if base in ("python", "python3") and "-c" in rest:
        return True
    if base in ("node", "ruby") and "-e" in rest:
        return True
    return False
