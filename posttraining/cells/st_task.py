# Single-turn patch generation for the GRPO line (posttraining/README.md; diagnostic like D24, never submitted).
# The prompt holds the issue and the base-commit code of the source files the reference fix changes: the whole file
# up to ST_FULL_LINES lines, otherwise the import header plus each hinted def/class (a window around module-level
# changes and around changes in very long scopes). The model answers with SEARCH/REPLACE blocks; st_apply_edits turns
# them into new file texts and st_patch into a git-style diff for the grader. The notebook builder puts
# scripts/oracle_hint.py above this code (oracle_is_source, oracle_scopes). Changed lines come from this file's
# own count-based parser: the public tasks' patches have no "diff --git" lines, which oracle_changed_lines needs to
# tell files apart.
import difflib
import re

ST_FULL_LINES = 400  # files up to this many lines are shown whole
ST_HEADER_LINES = 120  # at most this many lines before the first top-level def/class
ST_SCOPE_LINES = 200  # longer hinted scopes are shown as a window around each change
ST_WINDOW = 20  # lines on each side of a module-level change or a change in a long scope
ST_SEARCH, ST_DIVIDER, ST_REPLACE = '<<<<<<< SEARCH', '=======', '>>>>>>> REPLACE'
ST_INSTRUCTIONS = '''Fix the issue below. The code shown comes from the files the fix must change (base commit).

Answer with one or more edits in exactly this format, after any reasoning:

{path}
<<<<<<< SEARCH
lines copied exactly from the file, with their indentation
=======
the lines that replace them
>>>>>>> REPLACE

Rules:
- Start every block with the file's path on its own line, exactly as in the file's ### heading.
- SEARCH must match the current file exactly and only once; add surrounding lines until it is unique.
- To create a file marked "new file", leave SEARCH empty.
- Edit only the files shown. Edits to one file apply in order.'''


def st_split(text):
    # Lines with their "\n" endings; unlike str.splitlines, form feeds and other separators stay inside a line.
    return re.findall(r'[^\n]*\n|[^\n]+$', text or '')


def st_find(text, search):
    # Offsets where search starts a line of text (offset 0 or right after "\n"), overlapping ones included. SEARCH
    # holds whole lines, so a copy inside a deeper-indented or longer line is not a match.
    hits, start = [], text.find(search)
    while start != -1:
        if start == 0 or text[start - 1] == '\n':
            hits.append(start)
        start = text.find(search, start + 1)
    return hits


def st_parse_patch(patch):
    # {path: [(old_start, old_len, [(tag, text, eol)])]} for each file a unified diff modifies or creates; tag is ' ',
    # '-' or '+', and eol is False when "\ No newline at end of file" follows the line. Hunk bodies are read by their
    # header counts, so an empty line inside a hunk is a context line whose trailing space was stripped. Raises
    # ValueError for file deletions and renames, which the single-turn format cannot express.
    files, path, lines, i = {}, None, patch.split('\n'), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith('rename from ') or line.startswith('deleted file mode'):
            raise ValueError('patch renames or deletes a file')
        if line.startswith('+++ '):
            target = line[4:].strip()
            if target == '/dev/null':
                raise ValueError('patch renames or deletes a file')
            path = target[2:] if target.startswith('b/') else target
            files.setdefault(path, [])
        m = re.match(r'@@ -(\d+)(?:,(\d+))? \+\d+(?:,(\d+))? @@', line)
        i += 1
        if not m or path is None:
            continue
        old_len = int(m.group(2)) if m.group(2) is not None else 1
        new_len = int(m.group(3)) if m.group(3) is not None else 1
        body, old_left, new_left = [], old_len, new_len
        while i < len(lines) and (old_left > 0 or new_left > 0 or lines[i].startswith('\\')):
            raw = lines[i]
            if raw == '' and i == len(lines) - 1 and (old_left > 0 or new_left > 0):
                raise ValueError(f'truncated hunk in {path}')  # the empty string after the patch's final newline
            i += 1
            if raw.startswith('\\'):
                if body:
                    body[-1] = body[-1][:2] + (False,)
                continue
            tag = raw[:1] or ' '
            if tag not in ' -+':
                raise ValueError(f'malformed hunk line in {path}: {raw[:40]!r}')
            body.append((tag, raw[1:], True))
            old_left -= tag != '+'
            new_left -= tag != '-'
        if old_left > 0 or new_left > 0:
            raise ValueError(f'truncated hunk in {path}')
        if i < len(lines) and lines[i][:1] in ('-', '+', ' ') and not lines[i].startswith(('--- ', '+++ ')):
            raise ValueError(f'hunk in {path} has more lines than its header counts')
        files[path].append((int(m.group(1)), old_len, body))
    return files


def st_changed_lines(hunks):
    # Base line numbers a file's hunks change: a removed line counts as itself, a pure insertion as the base line just
    # above it (line 1 at the top of the file). Same rule as oracle_changed_lines, except for zero-context insertions
    # ("@@ -4,0 +5 @@"), which oracle_changed_lines places one line too early.
    changed = []
    for old_start, old_len, body in hunks:
        line = old_start if old_len > 0 else old_start + 1
        for tag, _, _ in body:
            if tag == '-':
                changed.append(line)
                line += 1
            elif tag == '+':
                changed.append(max(line - 1, 1))
            else:
                line += 1
    return list(dict.fromkeys(changed))


def st_apply_patch(base, hunks):
    # Text after applying one file's hunks to its base text (None for a new file). Strict: every context and removed
    # line must match the base exactly, or ValueError.
    old = st_split(base)
    out, pos = [], 0
    for old_start, old_len, body in hunks:
        begin = old_start - 1 if old_len > 0 else old_start
        if begin < pos or begin > len(old):
            raise ValueError(f'hunk at line {old_start} is out of order or past the end')
        out.extend(old[pos:begin])
        pos = begin
        for tag, text, eol in body:
            if tag == '+':
                out.append(text + ('\n' if eol else ''))
                continue
            current = old[pos] if pos < len(old) else None
            if current is None or current.rstrip('\n') != text:
                raise ValueError(f'hunk does not match the base at line {pos + 1}')
            if tag == ' ':
                out.append(current)
            pos += 1
    out.extend(old[pos:])
    return ''.join(out)


def st_ranges(base, lines):
    # Merged 1-based (first, last) line ranges to show from a long file: the header before the first top-level
    # def/class, each changed line's innermost scope (or a window when the scope is long or the line is module level).
    n = len(st_split(base))
    try:
        scopes = oracle_scopes(base)
    except SyntaxError:
        scopes = []
    top = [s for s in scopes if '.' not in s[0]]
    header_end = min(min((s[1] for s in top), default=n + 1) - 1, ST_HEADER_LINES)
    ranges = [(1, header_end)] if header_end >= 1 else []
    for line in lines:
        inside = [s for s in scopes if s[1] <= line <= s[2]]
        scope = min(inside, key=lambda s: s[2] - s[1]) if inside else None
        if scope and scope[2] - scope[1] + 1 <= ST_SCOPE_LINES:
            ranges.append((scope[1], scope[2]))
        else:
            ranges.append((max(1, line - ST_WINDOW), min(n, line + ST_WINDOW)))
    merged = []
    for first, last in sorted(ranges):
        if merged and first <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return merged


def st_context(files, read_base):
    # [{'file', 'base', 'mode', 'ranges', 'chunks'}] for the source files among st_parse_patch's files, in patch
    # order. mode is 'full', 'excerpt' or 'new' (not on the base commit); ranges are the shown 1-based line ranges and
    # chunks their texts. read_base(path) returns the base-commit text of a file, or None.
    entries = []
    for path, hunks in files.items():
        if not oracle_is_source(path):
            continue
        base = read_base(path)
        if base is None:
            entries.append({'file': path, 'base': None, 'mode': 'new', 'ranges': [], 'chunks': []})
            continue
        all_lines = st_split(base)
        full = len(all_lines) <= ST_FULL_LINES
        ranges = [(1, len(all_lines))] if full else st_ranges(base, st_changed_lines(hunks))
        chunks = [''.join(all_lines[first - 1:last]) for first, last in ranges]
        entries.append({'file': path, 'base': base, 'mode': 'full' if full else 'excerpt', 'ranges': ranges,
                        'chunks': chunks})
    return entries


def st_prompt(problem, context):
    # The single-turn user message: instructions, the issue, then each file's shown code in fences. The format example
    # names the first shown file (G5: a placeholder path was copied as a prefix, "path/to/rich/ansi.py").
    example = next((e['file'] for e in context if e['mode'] != 'new'), context[0]['file'] if context else 'file.py')
    parts = [ST_INSTRUCTIONS.replace('{path}', example), '## Issue\n\n' + problem.strip(), '## Code']
    for entry in context:
        if entry['mode'] == 'new':
            parts.append(f"### {entry['file']} (new file: create it with an empty SEARCH)")
            continue
        note = ' (excerpt; omitted parts are not shown)' if entry['mode'] == 'excerpt' else ''
        fences = '\n'.join(f"{_st_fence(chunk)}python\n{chunk.rstrip(chr(10))}\n{_st_fence(chunk)}"
                           for chunk in entry['chunks'])
        parts.append(f"### {entry['file']}{note}\n{fences}")
    return '\n\n'.join(parts) + '\n'


def _st_fence(chunk):
    # A backtick fence longer than any backtick run inside the shown code.
    return '`' * max(3, 1 + max((len(run) for run in re.findall(r'`+', chunk)), default=0))


def st_path_token(line, known=None):
    # The file path a line before a SEARCH block names, or None. Markdown decoration, "File:" and "./" are dropped.
    # With known paths the last token naming one of them wins, also when the token adds a directory prefix to exactly
    # one known path ("path/to/rich/ansi.py"); otherwise the last token that looks like a path.
    tokens = [t.strip('`*:#()[]"\'') for t in line.split()]
    tokens = [t[2:] if t.startswith('./') else t for t in tokens if t and t.lower() not in ('file', 'file:')]
    if known is not None:
        named = []
        for t in tokens:
            suffixed = [k for k in known if t.endswith('/' + k)]
            if t in known or len(suffixed) == 1:
                named.append(t if t in known else suffixed[0])
    else:
        named = [t for t in tokens if t.endswith('.py') or '/' in t]
    return named[-1] if named else None


def st_parse_edits(text, known=None):
    # [(path, search, replace)] in reply order. The path comes from the last non-empty, non-fence line before SEARCH
    # (st_path_token; pass the shown files as known). Raises ValueError on a block without a path, an unterminated
    # block, a stray marker inside a block, or a reply without blocks. Pass the final answer only, without the
    # model's reasoning, and treat a reply cut off at max_tokens as truncated before parsing it.
    lines = [line.rstrip('\r') for line in text.split('\n')]
    edits, i, last_line = [], 0, None
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped != ST_SEARCH:
            if stripped and not stripped.startswith('```'):
                last_line = stripped
            i += 1
            continue
        path = st_path_token(last_line, known) if last_line and last_line != ST_REPLACE else None
        if path is None:
            raise ValueError(f'SEARCH block at line {i + 1} has no file path')
        sections, current, i = [], [], i + 1
        for marker in (ST_DIVIDER, ST_REPLACE):
            while i < len(lines) and lines[i].strip() != marker:
                current.append(lines[i])
                i += 1
            if i == len(lines):
                raise ValueError(f'unterminated edit block for {path}')
            sections.append(''.join(line + '\n' for line in current))
            current, i = [], i + 1
        for line in (sections[0] + sections[1]).split('\n'):
            s = line.strip()
            if s in (ST_SEARCH, ST_DIVIDER) or s.startswith('<<<<<<< ') or s.startswith('>>>>>>> '):
                raise ValueError(f'stray edit marker inside a block for {path}')
        edits.append((path, sections[0], sections[1]))
        last_line = ST_REPLACE
    if not edits:
        raise ValueError('no edit blocks')
    return edits


def st_apply_edits(edits, context):
    # {path: new text} for each shown file whose text the edits change. Raises ValueError for a path that is not
    # shown, a SEARCH that does not start a line exactly once, or an empty SEARCH on a non-empty file (an empty SEARCH
    # fills a new or empty file).
    texts = {entry['file']: entry['base'] for entry in context}
    after = {}
    for path, search, replace in edits:
        if path not in texts:
            raise ValueError(f'{path} is not one of the shown files')
        current = after.get(path, texts[path])
        if not search:
            if current:
                raise ValueError(f'empty SEARCH for non-empty file {path}')
            after[path] = replace
            continue
        if current is None:
            raise ValueError(f'{path} is a new file; its SEARCH must be empty')
        hits = st_find(current, search)
        if len(hits) != 1:
            raise ValueError(f'SEARCH found {len(hits)} times in {path}')
        after[path] = current[:hits[0]] + replace + current[hits[0] + len(search):]
    return {path: text for path, text in after.items() if text != texts[path]}


def st_render_edits(edits):
    # Edits in the reply format, the inverse of st_parse_edits for texts that end with a newline.
    blocks = [f'{path}\n{ST_SEARCH}\n{search}{ST_DIVIDER}\n{replace}{ST_REPLACE}' for path, search, replace in edits]
    return '\n\n'.join(blocks) + '\n'


def st_patch(before, after):
    # git-style unified diff of the files in `after` whose text differs from `before` (missing or None = new file),
    # three lines of context, with "\ No newline at end of file" where a last line has no newline.
    out = []
    for path, new_text in after.items():
        old_text = before.get(path)
        if old_text == new_text:
            continue
        a, b = st_split(old_text), st_split(new_text)
        out.append(f'diff --git a/{path} b/{path}')
        out += ['new file mode 100644', '--- /dev/null'] if old_text is None else [f'--- a/{path}']
        out.append(f'+++ b/{path}')
        for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(3):
            i1, i2, j1, j2 = group[0][1], group[-1][2], group[0][3], group[-1][4]
            out.append(f'@@ -{i1 + 1 if i2 > i1 else i1},{i2 - i1} +{j1 + 1 if j2 > j1 else j1},{j2 - j1} @@')
            for tag, a1, a2, b1, b2 in group:
                if tag == 'equal':
                    out += _st_diff_lines(' ', a[a1:a2])
                if tag in ('replace', 'delete'):
                    out += _st_diff_lines('-', a[a1:a2])
                if tag in ('replace', 'insert'):
                    out += _st_diff_lines('+', b[b1:b2])
    return '\n'.join(out) + '\n' if out else ''


def _st_diff_lines(tag, lines):
    out = []
    for line in lines:
        out.append(tag + line.rstrip('\n'))
        if not line.endswith('\n'):
            out.append('\\ No newline at end of file')
    return out


def st_reference_edits(before, after, ranges=None):
    # [(path, search, replace)] that turn `before` into `after`, one edit per changed region, applied bottom-up within
    # a file. SEARCH is the region's old lines widened with unchanged neighbours until it occurs once in the text the
    # edit applies to (and is non-empty); it never reaches into another region, so it is a slice of the base text.
    # With ranges ({path: shown 1-based line ranges}), widening first stays inside the shown range that holds the
    # region; a superset of a unique text is unique, so this finds an in-range SEARCH whenever one exists. A region
    # with no unique window between its neighbours (identical changes nearby) merges with the region above it.
    edits = []
    for path, new_text in after.items():
        old_text = before.get(path)
        if not old_text:
            edits.append((path, '', new_text))
            continue
        a, b = st_split(old_text), st_split(new_text)
        regions = [op[1:] for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
                   if op[0] != 'equal']
        current, high = a[:], len(a)
        while regions:
            i1, i2, j1, j2 = regions[-1]
            low = regions[-2][1] if len(regions) > 1 else 0
            bounds = [(max(low, first - 1), min(high, last)) for first, last in (ranges or {}).get(path, [])
                      if first - 1 <= i1 and i2 <= last]
            found = None
            for lo, hi in bounds + [(low, high)]:
                try:
                    found = _st_widen(current, i1, i2, lo, hi)
                    break
                except ValueError:
                    continue
            if found is None:
                if len(regions) == 1:
                    raise ValueError(f'no unique SEARCH for a change in {path}')
                upper = regions.pop(-2)
                regions[-1] = (upper[0], i2, upper[2], j2)
                continue
            search, top, bottom = found
            replace = ''.join(current[top:i1]) + ''.join(b[j1:j2]) + ''.join(current[i2:bottom])
            current[top:bottom] = st_split(replace)
            edits.append((path, search, replace))
            regions.pop()
            high = i1  # lines above i1 are unchanged in `current`, the window's context included
    return edits


def _st_widen(lines, i1, i2, low, high):
    # (search, top, bottom): lines[top:bottom] grown one line each way from [i1, i2), clipped to [low, high), until it
    # is non-empty and occurs once in the whole text; ValueError when even [low, high) does not.
    text, top, bottom = ''.join(lines), i1, i2
    while True:
        search = ''.join(lines[top:bottom])
        if search and len(st_find(text, search)) == 1:
            return search, top, bottom
        if top <= low and bottom >= high:
            raise ValueError('no unique window')
        top, bottom = max(low, top - 1), min(high, bottom + 1)


def st_roundtrip(patch, read_base):
    # Rebuild the reference fix through the single-turn format. Returns {'ok', 'reason', 'context', 'edits',
    # 'source_patch', 'non_source'}; ok only when every source change lies inside the shown code, parses back and
    # reproduces the reference text. source_patch is the reference restricted to source files, written by st_patch:
    # grade it before trusting a task's reward (the ENV reference controls graded the full patch).
    result = {'ok': False, 'reason': '', 'context': [], 'edits': [], 'source_patch': '', 'non_source': []}
    try:
        files = st_parse_patch(patch)
        result['non_source'] = [p for p in files if not oracle_is_source(p)]
        before = {p: read_base(p) for p in files if oracle_is_source(p)}
        if not before:
            result['reason'] = 'no source file changes'
            return result
        after = {p: st_apply_patch(before[p], files[p]) for p in before}
        result['context'] = context = st_context(files, read_base)
        result['edits'] = edits = st_reference_edits(before, after, {e['file']: e['ranges'] for e in context})
        shown = {e['file']: e['chunks'] for e in context}
        for path, search, _ in edits:
            if search and not any(search in chunk for chunk in shown.get(path, [])):
                result['reason'] = f'a change in {path} lies outside the shown code'
                return result
        rebuilt = st_apply_edits(st_parse_edits(st_render_edits(edits), set(shown)), context)
        if rebuilt != {p: t for p, t in after.items() if t != before[p]}:
            result['reason'] = 'rebuilt text differs from the reference'
            return result
        result['source_patch'] = st_patch(before, rebuilt)
        result['ok'] = True
    except (ValueError, SyntaxError) as exc:
        result['reason'] = f'{type(exc).__name__}: {exc}'
    return result
