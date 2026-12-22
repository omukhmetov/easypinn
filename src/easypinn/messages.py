"""Every text the user can see, in English and Russian."""


class EasyPinnError(ValueError):
    """A problem with the input, explained in plain words."""


_language = "en"

_TEXTS = {
    "good": {
        "en": "Done. Difference from the reference solution: {error}. You can trust this result.",
        "ru": "Готово. Отличие от контрольного решения: {error}. Результату можно доверять.",
    },
    "approximate": {
        "en": "Done, but the result is approximate. Difference from the reference solution: {error}.\n"
        "For a more accurate answer try: {hint}",
        "ru": "Готово, но результат приблизительный. Отличие от контрольного решения: {error}.\n"
        "Чтобы получить ответ точнее, попробуйте: {hint}",
    },
    "bad": {
        "en": "Warning: the result is not accurate. Difference from the reference solution: {error}.\n"
        "Do not draw conclusions from this plot.\nTry: {hint}",
        "ru": "Внимание: результат неточный. Отличие от контрольного решения: {error}.\n"
        "Не используйте этот график для выводов.\nПопробуйте: {hint}",
    },
    "hint_quality": {"en": 'problem.solve(quality="high")', "ru": 'problem.solve(quality="high")'},
    "hint_time": {"en": "a smaller time", "ru": "уменьшить time"},
    "hint_smoother": {
        "en": "smoother input functions",
        "ru": "более плавные входные функции",
    },
    "or": {"en": " or ", "ru": " или "},
    "solving": {"en": "Solving {name}...", "ru": "Решаю {name}..."},
    "positive": {
        "en": "{name} must be greater than zero, you passed {value}.",
        "ru": "{name}: нужно число больше нуля, вы передали {value}.",
    },
    "number": {
        "en": "{name} must be a number, you passed {value}.",
        "ru": "{name}: нужно число, вы передали {value}.",
    },
    "bad_expression": {
        "en": '{name}: cannot understand "{text}". Example of a correct value: "{example}".',
        "ru": '{name}: не могу разобрать "{text}". Пример правильной записи: "{example}".',
    },
    "unknown_name": {
        "en": '{name}: unknown name "{word}" in "{text}". You can use {variables}, pi, e and: {functions}.',
        "ru": '{name}: незнакомое имя "{word}" в "{text}". Можно использовать {variables}, pi, e и функции: {functions}.',
    },
    "bad_function": {
        "en": "{name}: your function did not work with PyTorch tensors ({reason}). "
        'Use torch functions in it, or pass a string such as "{example}".',
        "ru": "{name}: ваша функция не сработала с тензорами PyTorch ({reason}). "
        'Используйте в ней функции torch или передайте строку, например "{example}".',
    },
    "not_finite": {
        "en": "{name}: the value is infinite or undefined somewhere in the problem area.",
        "ru": "{name}: значение бесконечно или не определено в части области.",
    },
    "ends_mismatch": {
        "en": "{name} does not match the {side} end: it gives {got} there, but {expected} is required. "
        "A string cannot be torn at its end; change {name} or {side}.",
        "ru": "{name} не согласуется с концом {side}: там получается {got}, а нужно {expected}. "
        "Струна не может быть разорвана на конце; измените {name} или {side}.",
    },
    "quality": {
        "en": 'quality must be "fast", "normal" or "high", you passed {value}.',
        "ru": 'quality: можно "fast", "normal" или "high", вы передали {value}.',
    },
    "edges": {
        "en": "Give either edges, or all of left, right, top and bottom.",
        "ru": "Задайте либо edges, либо все четыре края: left, right, top и bottom.",
    },
    "outside": {
        "en": "{name}={value} is outside the problem: it must be between 0 and {limit}.",
        "ru": "{name}={value} вне области задачи: нужно от 0 до {limit}.",
    },
    "language": {
        "en": 'Language must be "en" or "ru", you passed {value}.',
        "ru": 'Язык: можно "en" или "ru", вы передали {value}.',
    },
    "position": {"en": "position x", "ru": "координата x"},
    "position_y": {"en": "position y", "ru": "координата y"},
    "temperature": {"en": "temperature", "ru": "температура"},
    "displacement": {"en": "displacement", "ru": "отклонение"},
    "value": {"en": "solution u", "ru": "решение u"},
    "not_accurate_title": {"en": "NOT ACCURATE", "ru": "НЕТОЧНЫЙ РЕЗУЛЬТАТ"},
}


def set_language(language):
    """Choose the language of messages and plots: "en" or "ru"."""
    global _language
    if language not in ("en", "ru"):
        raise EasyPinnError(text("language", value=repr(language)))
    _language = language


def text(key, **values):
    return _TEXTS[key][_language].format(**values)


def fail(key, **values):
    raise EasyPinnError(text(key, **values))
