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
    "solving": {
        "en": "Solving {name}. Network: {layers} layers of {neurons} neurons ({activation}), {points} points, "
        "Adam {adam_steps} steps, L-BFGS {lbfgs_steps} steps...",
        "ru": "Решаю {name}. Сеть: слоёв {layers} по {neurons} нейронов ({activation}), точек {points}, "
        "шагов Adam {adam_steps}, шагов L-BFGS {lbfgs_steps}...",
    },
    "unknown_setting": {
        "en": "Unknown setting {name}. You can set: {known}.",
        "ru": "Незнакомая настройка {name}. Можно задать: {known}.",
    },
    "whole_number": {
        "en": "{name} must be a whole number, at least {least}; you passed {value}.",
        "ru": "{name}: нужно целое число не меньше {least}, вы передали {value}.",
    },
    "activation": {
        "en": "Unknown activation {value}. You can use: {known}.",
        "ru": "Незнакомая функция активации {value}. Можно: {known}.",
    },
    "no_steps": {
        "en": "adam_steps and lbfgs_steps cannot both be 0: the network would not be trained.",
        "ru": "adam_steps и lbfgs_steps не могут быть оба равны 0: сеть не будет обучаться.",
    },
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
    "outside_shape": {
        "en": "The point {place} is outside the shape.",
        "ru": "Точка {place} лежит вне фигуры.",
    },
    "geometry": {
        "en": "{name}: {dimensions}D shape, {inside} points inside, outline groups: {groups}",
        "ru": "{name}: форма {dimensions}D, точек внутри {inside}, группы на границе: {groups}",
    },
    "no_file": {"en": "File not found: {name}.", "ru": "Файл не найден: {name}."},
    "no_columns": {
        "en": "{name}: the first line must name the columns {wanted}. Found: {found}.",
        "ru": "{name}: в первой строке должны быть названия столбцов {wanted}. Найдено: {found}.",
    },
    "bad_cell": {
        "en": '{name}, line {line}, column {column}: "{cell}" is not a number.',
        "ru": '{name}, строка {line}, столбец {column}: "{cell}" не число.',
    },
    "no_groups": {
        "en": "{name}: the group column is empty. Give outline points a group name; leave it empty only for points inside.",
        "ru": "{name}: столбец group пустой. Точкам на границе нужно имя группы, пустым его оставляют только у точек внутри.",
    },
    "few_outline": {
        "en": "{name}: only {count} points on the outline. At least {least} are needed.",
        "ru": "{name}: точек на границе всего {count}. Нужно хотя бы {least}.",
    },
    "flat_cloud": {
        "en": "{name}: the points do not enclose any area.",
        "ru": "{name}: точки не ограничивают никакую площадь.",
    },
    "open_outline": {
        "en": "{name}: the outline does not close near {place}. Add points there: "
        "neighbors on the outline must be closer to each other than to the opposite edge. "
        "Points inside the shape must have an empty group.",
        "ru": "{name}: граница не замыкается около {place}. Добавьте там точек: "
        "соседние точки границы должны быть ближе друг к другу, чем к противоположному краю. "
        "У точек внутри фигуры столбец group должен быть пустым.",
    },
    "no_group_point": {
        "en": "{name}: {count} points on or outside the outline have no group, the first is {place}. "
        "Give them a group name.",
        "ru": "{name}: у {count} точек на границе или за ней нет группы, первая: {place}. "
        "Укажите для них имя группы.",
    },
    "unclear_surface": {
        "en": "{name}: the surface is unclear near {place}. Add points there: neighbors on the surface "
        "must be closer to each other than to the opposite wall.",
        "ru": "{name}: поверхность непонятна около {place}. Добавьте там точек: соседние точки поверхности "
        "должны быть ближе друг к другу, чем к противоположной стенке.",
    },
    "need_inside": {
        "en": "{name}: it is not clear where the inside of the solid is. Add points inside it with an empty group, "
        "or columns nx, ny, nz with the outward direction for the surface points.",
        "ru": "{name}: непонятно, где у тела внутренняя сторона. Добавьте точки внутри с пустым столбцом group "
        "или столбцы nx, ny, nz с направлением наружу для точек поверхности.",
    },
    "no_normal": {
        "en": "{name}: the outward direction is missing for the outline point {place}.",
        "ru": "{name}: у точки границы {place} не указано направление наружу.",
    },
    "wrong_place": {
        "en": "This shape needs the coordinates {axes}.",
        "ru": "Для этой формы нужны координаты {axes}.",
    },
    "one_cut": {
        "en": "Choose one cut: x, y or z.",
        "ru": "Выберите один разрез: x, y или z.",
    },
    "cut_misses": {
        "en": "The cut {axis}={value} does not cross the shape. Choose a value from {low} to {high}.",
        "ru": "Разрез {axis}={value} не пересекает форму. Выберите значение от {low} до {high}.",
    },
    "cut_title": {"en": "Cut at {axis} = {value}", "ru": "Разрез {axis} = {value}"},
    "bad_type": {
        "en": '{name}, line {line}: unknown type "{cell}". Use temperature, flux, insulated, inlet or outlet.',
        "ru": '{name}, строка {line}: незнакомый тип "{cell}". Можно temperature, flux, insulated, inlet или outlet.',
    },
    "no_value": {
        "en": '{name}, line {line}: group "{group}" has no value.',
        "ru": '{name}, строка {line}: у группы "{group}" не указано значение.',
    },
    "group_twice": {
        "en": '{name}, line {line}: group "{group}" is listed twice.',
        "ru": '{name}, строка {line}: группа "{group}" указана дважды.',
    },
    "show_value": {"en": "temperature {value}", "ru": "температура {value}"},
    "show_flux": {"en": "flux {value}", "ru": "поток {value}"},
    "show_insulated": {"en": "insulated", "ru": "изоляция"},
    "show_file": {"en": "values from the points file", "ru": "значения из файла с точками"},
    "position_z": {"en": "position z", "ru": "координата z"},
    "template": {
        "en": "Created {points} and {conditions}. Open them in Excel and put in your own data.",
        "ru": "Созданы {points} и {conditions}. Откройте их в Excel и впишите свои данные.",
    },
    "exists": {
        "en": "{name} already exists; it was not changed. Choose another folder.",
        "ru": "Файл {name} уже есть, я его не тронул. Выберите другую папку.",
    },
    "velocity": {
        "en": 'velocity needs {count} parts, one for each of {axes}, for example velocity=("1-y^2", 0).',
        "ru": 'velocity: нужно частей {count}, по одной для {axes}, например velocity=("1-y^2", 0).',
    },
    "hint_flow": {"en": "a slower flow", "ru": "более медленный поток"},
    "dimensions": {
        "en": "dimensions must be 2 or 3, you passed {value}.",
        "ru": "dimensions: можно 2 или 3, вы передали {value}.",
    },
    "unknown_group": {
        "en": 'There is no group "{group}" in the file. Groups in the file: {groups}.',
        "ru": 'В файле нет группы "{group}". Группы в файле: {groups}.',
    },
    "no_condition": {
        "en": 'Group "{group}" has no condition. Add it, for example boundary={{"{group}": 0}}, '
        "or fill the value column in the file.",
        "ru": 'Для группы "{group}" нет условия. Добавьте его, например boundary={{"{group}": 0}}, '
        "или заполните столбец value в файле.",
    },
    "only_flux": {
        "en": "At least one group needs a fixed value: with Flux alone the answer is not unique.",
        "ru": "Хотя бы одной группе нужно задать значение: только с Flux ответ не единственный.",
    },
    "rough_reference": {
        "en": "Note: the reference solution itself may be off by about {error}. More points in the file make the check more exact.",
        "ru": "Замечание: само контрольное решение может ошибаться примерно на {error}. Чем больше точек в файле, тем точнее проверка.",
    },
    "language": {
        "en": 'Language must be "en" or "ru", you passed {value}.',
        "ru": 'Язык: можно "en" или "ru", вы передали {value}.',
    },
    "position": {"en": "position x", "ru": "координата x"},
    "position_y": {"en": "position y", "ru": "координата y"},
    "temperature": {"en": "temperature", "ru": "температура"},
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
