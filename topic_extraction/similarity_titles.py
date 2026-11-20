"""Article title normalisation for the similarity store.

Pure Python. A normalised title is the key under which per-language profiles
recognise standard legal clauses (entry into force, transitional provisions, ...).
Bump the language's entry in TITLE_RULES_VERSION whenever its rules change, so
stored hashes can be recomputed.
"""
import hashlib
import re
import unicodedata

TITLE_RULES_VERSION: dict[str, int] = {'el': 1, 'en': 1, 'de': 1}

_HEADING_WORDS = {
    'el': {'μερος', 'κεφαλαιο', 'υποκεφαλαιο', 'τμημα', 'ενοτητα'},
    'en': {'part', 'chapter', 'section'},
    'de': {'teil', 'kapitel', 'abschnitt'},
}
_ARTICLE_WORDS = {
    'el': {'αρθρο', 'αρθρα'},
    'en': {'article', 'articles'},
    'de': {'artikel'},
}
_SHORT_ARTICLE_WORD = {'el': None, 'en': 'art', 'de': 'art'}
_CONNECTORS = {'και', 'and', 'und'}

_ROMAN = {'i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x',
          'xi', 'xii', 'xiii', 'xiv', 'xv', 'xvi', 'xvii', 'xviii', 'xix', 'xx'}
_ORDINAL_WORDS = {
    'el': {'πρωτο', 'δευτερο', 'τριτο', 'τεταρτο', 'πεμπτο', 'εκτο', 'εβδομο', 'ογδοο',
           'ενατο', 'εννατο', 'δεκατο', 'ενδεκατο', 'δωδεκατο', 'εικοστο', 'τριακοστο',
           'τεσσαρακοστο', 'πεντηκοστο', 'μονο'},
    'en': set(),
    'de': set(),
}

_NUMBER_RE = re.compile(r'^\d+[a-zα-ω]?$')
_LEADING_NUMBERING_RE = re.compile(r'^\s*(\d+|[a-zα-ω])[.)]\s+')
_NON_WORD_RE = re.compile(r'[\W_]+')
_GREEK_ORDINAL_RE = re.compile(r'^[α-ω]{1,3}$')


def _is_number(token: str, language: str) -> bool:
    return (bool(_NUMBER_RE.match(token)) or token in _ROMAN
            or token in _ORDINAL_WORDS[language])


def _is_article_start(tokens: list[str], i: int, language: str) -> bool:
    """True when tokens[i] is an article word followed by a number token."""
    if i + 1 >= len(tokens) or not _is_number(tokens[i + 1], language):
        return False
    return tokens[i] in _ARTICLE_WORDS[language] or tokens[i] == _SHORT_ARTICLE_WORD[language]


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize('NFD', text.lower())
    stripped = ''.join(c for c in decomposed if unicodedata.category(c) != 'Mn')
    return unicodedata.normalize('NFC', stripped)


def _top_level_parentheticals(text: str) -> list[tuple[int, int]]:
    spans, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == '(':
            if depth == 0:
                start = i
            depth += 1
        elif ch == ')' and depth:
            depth -= 1
            if depth == 0:
                spans.append((start, i + 1))
    return spans


def _drop_cross_references(text: str, language: str) -> str:
    """Remove a parenthetical that opens with an article word, or that follows an
    article word + number (punctuation may intervene) while usable title text follows
    it; a parenthetical that is itself the title is kept."""
    articles = _ARTICLE_WORDS[language]
    kept, pos = [], 0
    for start, end in _top_level_parentheticals(text):
        before = _NON_WORD_RE.sub(' ', text[:start]).split()
        inside = _NON_WORD_RE.sub(' ', text[start + 1:end - 1]).split()
        follows_article = (
            len(before) >= 2 and before[-2] in articles and _is_number(before[-1], language)
            and _is_usable(_NON_WORD_RE.sub(' ', text[end:]).split(), language))
        opens_with_article = inside[:1] and inside[0] in articles
        if follows_article or opens_with_article:
            kept.append(text[pos:start] + ' ')
            pos = end
    kept.append(text[pos:])
    return ''.join(kept)


def _strip_article_prefix(tokens: list[str], language: str) -> list[str]:
    while tokens and _is_article_start(tokens, 0, language):
        i = 1
        while i < len(tokens):
            if _is_number(tokens[i], language):
                i += 1
            elif (tokens[i] in _CONNECTORS and i + 1 < len(tokens)
                  and _is_number(tokens[i + 1], language)):
                i += 1
            else:
                break
        tokens = tokens[i:]
    return tokens


def _is_usable(tokens: list[str], language: str) -> bool:
    return any(
        not (_is_number(t, language) or len(t) == 1
             or t in _HEADING_WORDS[language] or t in _ARTICLE_WORDS[language])
        for t in tokens)


def normalize_title(title: str | None, language: str) -> str | None:
    """Return the normalised title, or None when it is not usable or the language has no rules."""
    if title is None or language not in TITLE_RULES_VERSION:
        return None
    text = _LEADING_NUMBERING_RE.sub('', _fold(title), count=1)
    text = _drop_cross_references(text, language)
    tokens = _NON_WORD_RE.sub(' ', text).split()
    if not tokens:
        return None

    if tokens[0] in _HEADING_WORDS[language]:
        for j in range(1, len(tokens)):
            if _is_article_start(tokens, j, language):
                tail = _strip_article_prefix(tokens[j:], language)
                if _is_usable(tail, language):
                    tokens = tail
                    break
        else:
            rest = tokens[1:]
            if rest and (_is_number(rest[0], language) or _GREEK_ORDINAL_RE.match(rest[0])):
                rest = rest[1:]
            tokens = rest

    tokens = _strip_article_prefix(tokens, language)
    if not _is_usable(tokens, language):
        return None
    return ' '.join(tokens)


def hash_title(normalized: str) -> str:
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def title_key(title: str | None, language: str) -> tuple[str | None, int | None]:
    normalized = normalize_title(title, language)
    if normalized is None:
        return None, None
    return hash_title(normalized), TITLE_RULES_VERSION[language]


SEED_TITLE_CLASSES: dict[str, dict[str, tuple[str, ...]]] = {
    'el': {
        'entry_into_force': (
            'εναρξη ισχυος', 'ισχυς', 'εναρξη της ισχυος', 'χρονος εναρξης ισχυος',
            'ισχυς του νομου',
        ),
        'transitional_final': (
            'μεταβατικες διαταξεις', 'μεταβατικη διαταξη', 'τελικες διαταξεις',
            'τελικη διαταξη', 'τελικες και μεταβατικες διαταξεις',
            'μεταβατικες και τελικες διαταξεις', 'τελικες μεταβατικες διαταξεις',
            'μεταβατικες τελικες διαταξεις',
        ),
        'repealed': (
            'καταργουμενες διαταξεις', 'καταργουμενη διαταξη', 'καταργηση διαταξεων',
            'μεταβατικες και καταργουμενες διαταξεις', 'μεταβατικες καταργουμενες διαταξεις',
        ),
        'authorising': (
            'εξουσιοδοτικες διαταξεις', 'εξουσιοδοτικη διαταξη', 'εξουσιοδοτησεις',
            'εξουσιοδοτηση',
        ),
    },
    'en': {},
    'de': {},
}
