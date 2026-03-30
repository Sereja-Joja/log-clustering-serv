import re
from pathlib import Path

SYSLOG_RE = re.compile(
    r'^(?P<timestamp>[A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+)\s+' 
    r'(?P<host>\S+)\s+'
    r'(?P<process>[\w\(\)\.\-\/]+)'
    r'(?:\[(?P<pid>[^\]]+)\])?'
    r':\s*(?P<message>.*?)\s*$'
)

SYSLOG_RE_ALT = [
    re.compile(
        r'^(?P<timestamp>[A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+)\s+'
        r'(?P<host>\S+)\s+'
        r'(?P<process>\S+)\s+[\d\.]+:\s*(?P<message>.*?)\s*$'
    ),
    re.compile(
        r'^(?P<timestamp>[A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+)\s+'
        r'(?P<host>\S+)\s+--\s+'
        r'(?P<process>\S+)'
        r'(?:\[(?P<pid>[^\]]+)\])?'
        r':\s*(?P<message>.*?)\s*$'
    ),
]

def parse_line(line):
    """
    Разбирает одну строку лога на части.
    """
    line = line.strip()
    if not line:
        return None
    
    match = SYSLOG_RE.match(line)

    if not match:
        for pattern in SYSLOG_RE_ALT:
            match = pattern.match(line)
            if match:
                break

    if not match:
        return None

    return {
        'timestamp': match.group('timestamp'),
        'host': match.group('host'),
        'process': match.group('process'),
        'pid': match.group('pid') if 'pid' in match.groupdict() else None,
        'message': match.group('message'),
        'raw': line,
    }

def parse_file(filepath):
    """
    Читает файл логов и парсит каждую строку.
    """
    parsed = []
    skipped = []

    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        for i, line in enumerate(f, 1):
            result = parse_line(line)
            if result:
                parsed.append(result)
            elif line.strip():
                skipped.append((i, line.strip()))

    print(f"Загружено: {len(parsed)} строк, пропущено: {len(skipped)}")
    for lineno, text in skipped[:5]:
        print(f"  ! строка {lineno}: {text[:80]}")

    return parsed

MASKING_RULES = [
    (re.compile(r'(?<=for user )\S+'), '<*>'),
    (re.compile(r'(?<=user=)\S+'), '<*>'),
    (re.compile(r'(?<=rhost=)\S+'), '<*>'),
    (re.compile(
        r'\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+'
        r'[A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+\s+\d{4}'
    ), '<*>'),
    (re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'), '<*>'),
    (re.compile(r'\b[0-9a-fA-F]{2}(:[0-9a-fA-F]{2}){5}\b'), '<*>'),
    (re.compile(r'\b[\w\-]+(?:\.[\w\-]+){2,}\b'), '<*>'),
    (re.compile(r'\b0x[0-9a-fA-F]+\b'), '<*>'),
    (re.compile(r'\b[0-9a-fA-F]{8,}\b'), '<*>'),
    (re.compile(r'/[\w.\-]+(?:/[\w.\-]+)+'), '<*>'),
    (re.compile(r'\b\d+\b'), '<*>'),
]

def mask_message(message):
    """
    Заменяет все переменные части сообщения на <*>.
    """
    result = message
    for pattern, replacement in MASKING_RULES:
        result = pattern.sub(replacement, result)
    result = result.lower()
    result = re.sub(r'(<\*>\s*){2,}', '<*> ', result)

    return result.strip()

def preprocess(parsed_log):
    """
    Готовит одну строку для векторизации.
    """
    return f"{parsed_log['process']}: {mask_message(parsed_log['message'])}"

def load_and_preprocess(filepath):
    """
    Полный пайплайн
    """
    parsed_logs = parse_file(filepath)
    texts = [preprocess(log) for log in parsed_logs]

    unique = len(set(texts))
    print(f"Уникальных шаблонов после маскировки: {unique}")

    return parsed_logs, texts


if __name__ == '__main__':
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    filepath = sys.argv[1] if len(sys.argv) > 1 else str(PROJECT_ROOT / 'data' / 'Linux_2k.log')
    parsed, texts = load_and_preprocess(filepath)

    print("\n--- Примеры предобработки ---")
    for i in range(min(10, len(parsed))):
        print(f"БЫЛО:  {parsed[i]['message'][:80]}")
        print(f"СТАЛО: {texts[i][:80]}")
        print()