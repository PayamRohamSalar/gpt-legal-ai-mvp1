import re
from hazm import Normalizer

normalizer = Normalizer()

_persian_digits = "۰۱۲۳۴۵۶۷۸۹"
_eng_digits = "0123456789"
_trans_map = str.maketrans(_persian_digits, _eng_digits)

def normalize_spaces(s: str) -> str:
    if not s:
        return ""
    s = s.replace('\xa0', ' ')
    s = re.sub(r'[ \t\f\v]+', ' ', s)
    s = re.sub(r'\s+\n', '\n', s)
    s = re.sub(r'\n\s+', '\n', s)
    return normalizer.normalize(s.strip())

def persian_digits_to_english(s: str) -> str:
    if not s:
        return ""
    return s.translate(_trans_map)