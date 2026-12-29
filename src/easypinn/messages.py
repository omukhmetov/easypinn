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
        "{steps}...",
        "ru": "Решаю {name}. Сеть: слоёв {layers} по {neurons} нейронов ({activation}), точек {points}, "
        "{steps}...",
    },
    "unknown_setting": {
        "en": "Unknown setting {name}. You can set: {known}.",
        "ru": "Незнакомая настройка {name}. Можно задать: {known}.",
    },
    "need_initial": {
        "en": "Give the temperature at the start as well, for example initial=20.",
        "ru": "Укажите и начальную температуру, например initial=20.",
    },
    "initial_needs_time": {
        "en": "initial is the temperature at the start. It is used together with time, for example time=600.",
        "ru": "initial это начальная температура. Она нужна вместе с временем, например time=600.",
    },
    "sensors_need_time": {
        "en": "{name} has a column t: these temperatures were measured over time. Give time and initial as well.",
        "ru": "В файле {name} есть столбец t: температуры измерены в разные моменты. Задайте ещё time и initial.",
    },
    "sensor_moment": {
        "en": "{name}, line {line}: the moment t = {moment} is not between 0 and the time of the calculation, {end}.",
        "ru": "{name}, строка {line}: момент t = {moment} не лежит между 0 и временем расчёта {end}.",
    },
    "stage_in_time": {"en": "stage {number}", "ru": "этап {number}"},
    "many_stages": {
        "en": "The values on the outline or the source change too often: that would take {count} networks one after another, at most {most} are possible. Compute a shorter time.",
        "ru": "Значения на границе или источник меняются слишком часто: понадобилось бы {count} нейросетей подряд, а можно не больше {most}. Посчитайте более короткое время.",
    },
    "only_over_time": {
        "en": "{name}: the value {value} changes with time. That needs time and a temperature at the start.",
        "ru": "{name}: значение {value} меняется со временем. Для этого нужен расчёт во времени и начальная температура.",
    },
    "bad_schedule": {
        "en": '{name}: could not read {value}. A value that changes at given moments looks like "20; 600: 100; 1200: 20": at first 20, from 600 seconds on 100, from 1200 on 20 again.',
        "ru": '{name}: не получилось прочитать {value}. Значение, которое меняется в заданные моменты, пишется так: "20; 600: 100; 1200: 20". Сначала 20, с 600 секунд 100, с 1200 снова 20.',
    },
    "few_points": {
        "en": "{moments} moments share the points, so set points to at least {least}.",
        "ru": "Точки делятся между {moments} моментами времени, поэтому задайте points не меньше {least}.",
    },
    "many_places": {
        "en": "One graph can show at most {most} places.",
        "ru": "На одном графике помещается не больше {most} точек.",
    },
    "time_axis": {"en": "time", "ru": "время"},
    "unit_time": {"en": "s", "ru": "с"},
    "whole_number": {
        "en": "{name} must be a whole number, at least {least}; you passed {value}.",
        "ru": "{name}: нужно целое число не меньше {least}, вы передали {value}.",
    },
    "activation": {
        "en": "Unknown activation {value}. You can use: {known}.",
        "ru": "Незнакомая функция активации {value}. Можно: {known}.",
    },
    "no_steps": {
        "en": "The numbers of steps cannot all be 0: the network would not be trained.",
        "ru": "Числа шагов не могут быть все равны 0: сеть не будет обучаться.",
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
    "fine_later": {
        "en": "The error is largest at the start. From t = {moment} on it is at most {error}.",
        "ru": "Ошибка самая большая в начале. Начиная с t = {moment} она не больше {error}.",
    },
    "few_moments": {
        "en": "moments must be a whole number from {least} to {most} here: so many are looked at in each stage of the flow. You passed {value}.",
        "ru": "moments: здесь нужно целое число от {least} до {most}, столько моментов сеть видит на каждом этапе течения. Вы передали {value}.",
    },
    "starts_in": {
        "en": "Whatever changes at once, at the start too, takes {time} s to do so here. This start-up time can be given (starts_in).",
        "ru": "Всё, что меняется сразу, в том числе в начале, меняется здесь за {time} с. Это время разгона можно задать (starts_in).",
    },
    "starts_needs_time": {
        "en": "starts_in tells how fast a flow starts. It is used together with time, for example time=60.",
        "ru": "starts_in это время, за которое поток разгоняется. Оно нужно вместе с временем, например time=60.",
    },
    "initial_needs_heat": {
        "en": "initial is the temperature at the start, but no group has a temperature or a flux. The fluid itself starts from rest.",
        "ru": "initial это начальная температура, но ни у одной группы нет температуры или потока тепла. Сама жидкость сначала неподвижна.",
    },
    "flow_breaks_up": {
        "en": "The reference calculation did not get through: the flow is too fast for the points in the file (Reynolds number {value}). "
        "Take more points, a slower flow or a larger viscosity.",
        "ru": "Контрольный расчёт не дошёл до конца: поток слишком быстрый для точек в файле (число Рейнольдса {value}). "
        "Возьмите больше точек, поток медленнее или вязкость больше.",
    },
    "bad_flow_type": {
        "en": '{name}, line {line}: unknown type "{cell}". Use speed, velocity_x, velocity_y, velocity_z, wall, outlet, '
        "temperature, flux or insulated.",
        "ru": '{name}, строка {line}: незнакомый тип "{cell}". Можно speed, velocity_x, velocity_y, velocity_z, wall, outlet, '
        "temperature, flux или insulated.",
    },
    "no_viscosity": {
        "en": "Give the viscosity of the fluid, for example viscosity=0.001 for water in Pa*s.",
        "ru": "Укажите вязкость жидкости, например viscosity=0.001 для воды в Па·с.",
    },
    "no_conductivity": {
        "en": "Temperatures are given, so conductivity is needed too, for example conductivity=0.6 for water. "
        "Set density and heat_capacity as well.",
        "ru": "Заданы температуры, поэтому нужна и теплопроводность, например conductivity=0.6 для воды. "
        "Проверьте также density и heat_capacity.",
    },
    "nothing_moves": {
        "en": "Nothing moves the fluid: give at least one group a speed or a velocity_x, velocity_y, velocity_z.",
        "ru": "Жидкость ничто не движет: задайте хотя бы одной группе speed или velocity_x, velocity_y, velocity_z.",
    },
    "no_outlet": {
        "en": "More fluid enters than leaves. Give one group the type outlet.",
        "ru": "Жидкости втекает не столько, сколько вытекает. Задайте одной из групп тип outlet.",
    },
    "flow_condition": {
        "en": 'Conditions of group "{group}" must look like {{"speed": 0.01, "temperature": 20}}. You can use: {known}.',
        "ru": 'Условия группы "{group}" пишутся так: {{"speed": 0.01, "temperature": 20}}. Можно: {known}.',
    },
    "one_motion": {
        "en": 'Group "{group}": choose one of {given}.',
        "ru": 'Группа "{group}": оставьте что-то одно из {given}.',
    },
    "one_heat": {
        "en": 'Group "{group}" needs one condition for heat: temperature, flux or insulated.',
        "ru": 'Группе "{group}" нужно одно условие для тепла: temperature, flux или insulated.',
    },
    "heat_settings": {
        "en": 'heat must look like {{"neurons": 40, "newton_steps": 100}}.',
        "ru": 'heat пишется так: {{"neurons": 40, "newton_steps": 100}}.',
    },
    "not_steady": {
        "en": "The reference solver found no steady flow (Reynolds number {value}). Such a fast flow usually keeps "
        "changing with time. Try a lower speed, a higher viscosity or more points.",
        "ru": "Контрольный расчёт не нашёл установившегося течения (число Рейнольдса {value}). Такой быстрый поток "
        "обычно всё время меняется. Уменьшите скорость, увеличьте вязкость или добавьте точек.",
    },
    "not_steady_above": {
        "en": "The reference solver found no steady flow at Reynolds number {value}: such a fast flow usually keeps "
        "changing with time. It found one up to about {found}. Change one of these: the highest speed at most {speed} m/s, "
        "or the viscosity at least {viscosity} Pa·s. More points in the file may help too.",
        "ru": "Контрольный расчёт не нашёл установившегося течения при числе Рейнольдса {value}: такой быстрый поток "
        "обычно всё время меняется. Оно нашлось примерно до {found}. Измените что-то одно: наибольшая скорость не больше "
        "{speed} м/с или вязкость не меньше {viscosity} Па·с. Может помочь и больше точек в файле.",
    },
    "swings": {
        "en": "Important: a real flow like this does not stay steady. It will swing from side to side about every {period} s. "
        "The picture shows the steady flow that it swings around. For a flow that really settles, lower the speed or raise the viscosity.",
        "ru": "Важно: в жизни такой поток не устоится, он будет раскачиваться примерно раз в {period} с. На картинке "
        "установившееся течение, вокруг которого он качается. Чтобы поток правда устоялся, уменьшите скорость или увеличьте вязкость.",
    },
    "solid_may_swing": {
        "en": "Note: the flow is rather fast (Reynolds number {value}). In a solid shape the library does not check whether "
        "a real flow like this stays steady: behind a body it may start to swing.",
        "ru": "Учтите: течение довольно быстрое (число Рейнольдса {value}). В объёмной форме библиотека не проверяет, "
        "останется ли такой поток в жизни установившимся: за телом он может начать раскачиваться.",
    },
    "swings_warm": {
        "en": "Important: real fluid does not come to rest here. The flow will swing about every {period} s. "
        "The picture shows the steady flow that it swings around. For a flow that settles, take a smaller temperature difference.",
        "ru": "Важно: в жизни жидкость здесь не успокоится, течение будет колебаться примерно раз в {period} с. На картинке "
        "установившееся течение, вокруг которого оно колеблется. Чтобы течение устоялось, возьмите меньшую разницу температур.",
    },
    "leans_warm": {
        "en": "Important: a real flow like this will not keep this form. From the slightest disturbance the fluid starts to turn another way.",
        "ru": "Важно: в жизни такое течение не сохранит эту форму. От малейшего толчка жидкость закрутится по-другому.",
    },
    "still": {
        "en": "The fluid hardly moves here: the heating is too weak or has the wrong direction for that, and heat only spreads through it.",
        "ru": "Жидкость здесь почти не движется: нагрев для этого слишком слабый или направлен не так, и тепло просто расходится по ней.",
    },
    "other_flow": {
        "en": "More than one steady flow is possible here, for example turning the other way. The network found one of them, and it was checked against that one.",
        "ru": "Здесь возможно больше одного установившегося течения, например с вращением в другую сторону. Нейросеть нашла одно из них, с ним она и сверена.",
    },
    "leans": {
        "en": "Important: a real flow like this will not keep this form. A small push makes it lean, usually to one of the walls. "
        "For a flow that keeps its form, lower the speed or raise the viscosity.",
        "ru": "Важно: в жизни такой поток не сохранит эту форму. От малейшего толчка он отклонится, обычно к одной из стенок. "
        "Чтобы форма была устойчивой, уменьшите скорость или увеличьте вязкость.",
    },
    "turbulent": {
        "en": "Important: at Reynolds number {value} real flows are usually turbulent. This calculation knows only smooth flow.",
        "ru": "Важно: при числе Рейнольдса {value} настоящий поток обычно турбулентный. Этот расчёт умеет только плавное течение.",
    },
    "sharp_pressure": {
        "en": "Note: at sharp edges the exact pressure has no limit, for example near {place}. The pressure was not compared "
        "in {count} of {total} places there; do not read its value at the edge itself.",
        "ru": "Замечание: на острых кромках точное давление ничем не ограничено, например около {place}. В {count} местах из "
        "{total} давление там не сравнивалось; значению на самой кромке не верьте.",
    },
    "what_to_draw": {
        "en": "Cannot draw {value}. You can draw: {known}.",
        "ru": "Не могу нарисовать {value}. Можно: {known}.",
    },
    "now_heat": {
        "en": "The flow is ready. Training the second network, for the temperature...",
        "ru": "Течение готово. Обучаю вторую сеть, для температуры...",
    },
    "error_parts": {"en": "Differences: {parts}.", "ru": "Отличия: {parts}."},
    "reynolds": {
        "en": "  Reynolds number: {value}",
        "ru": "  Число Рейнольдса: {value}",
    },
    "rayleigh": {
        "en": "  Rayleigh number: {value} (how strongly the warm fluid rises)",
        "ru": "  Число Рэлея: {value} (насколько сильно поднимается тёплая жидкость)",
    },
    "hint_cooler": {"en": "a smaller temperature difference", "ru": "меньшую разницу температур"},
    "one_network": {
        "en": "With expansion one network finds the flow and the temperature together, so heat={{...}} has nothing to set. Give the settings directly to solve().",
        "ru": "С коэффициентом расширения одна нейросеть находит и течение, и температуру, поэтому heat={{...}} не нужно. Передайте настройки прямо в solve().",
    },
    "hint_slower": {"en": "a slower flow or more points", "ru": "более медленный поток или больше точек"},
    "show_speed": {"en": "fluid enters at speed {value}", "ru": "жидкость втекает со скоростью {value}"},
    "show_velocity_x": {"en": "velocity x {value}", "ru": "скорость по x {value}"},
    "show_velocity_y": {"en": "velocity y {value}", "ru": "скорость по y {value}"},
    "show_velocity_z": {"en": "velocity z {value}", "ru": "скорость по z {value}"},
    "show_wall": {"en": "wall at rest", "ru": "неподвижная стенка"},
    "show_outlet": {"en": "fluid leaves", "ru": "жидкость вытекает"},
    "velocity_x": {"en": "velocity x", "ru": "скорость по x"},
    "velocity_y": {"en": "velocity y", "ru": "скорость по y"},
    "velocity_z": {"en": "velocity z", "ru": "скорость по z"},
    "speed": {"en": "speed", "ru": "скорость"},
    "pressure": {"en": "pressure", "ru": "давление"},
    "need_sensors": {
        "en": 'Something is marked "?", so measured temperatures are needed: sensors="sensors.csv".',
        "ru": 'Одно из значений отмечено "?", поэтому нужны измеренные температуры: sensors="sensors.csv".',
    },
    "nothing_unknown": {
        "en": 'Sensors are given, but nothing is unknown. Write "?" for the conductivity or for the flux of one group.',
        "ru": 'Датчики заданы, но искать нечего. Поставьте "?" вместо теплопроводности или потока тепла одной из групп.',
    },
    "one_unknown": {
        "en": 'Only one value can be "?".',
        "ru": 'Знак "?" можно поставить только у одного значения.',
    },
    "only_flux_unknown": {
        "en": '{name}, line {line}: "?" works only for a flux, not for the temperature of group "{group}".',
        "ru": '{name}, строка {line}: "?" можно поставить только у потока тепла, а не у температуры группы "{group}".',
    },
    "no_sensors": {"en": "{name}: there are no measurements.", "ru": "{name}: в файле нет измерений."},
    "sensor_outside": {
        "en": "{name}, line {line}: the sensor {place} is outside the shape.",
        "ru": "{name}, строка {line}: датчик {place} лежит вне фигуры.",
    },
    "not_visible_conductivity": {
        "en": "The conductivity cannot be found here: with temperatures alone on the outline it does not change the "
        "answer. A known heat flux, source or flow is needed.",
        "ru": "Здесь теплопроводность найти нельзя: когда на границе заданы только температуры, ответ от неё не зависит. "
        "Нужен известный поток тепла, источник или течение.",
    },
    "not_visible": {
        "en": "The sensors do not feel this value ({name}). Place them closer to where the heat passes.",
        "ru": "Датчики не чувствуют это значение ({name}). Поставьте их ближе к месту, где проходит тепло.",
    },
    "unknown_conductivity": {"en": "thermal conductivity", "ru": "теплопроводность"},
    "unknown_flux": {"en": "heat flux through {group}", "ru": "поток тепла через {group}"},
    "show_unknown_flux": {"en": "flux to be found", "ru": "поток, который нужно найти"},
    "found": {
        "en": "Found: {name} = {value}. A classical method gives {classical}.",
        "ru": "Найдено: {name} = {value}. Обычный метод даёт {classical}.",
    },
    "margin": {
        "en": " Scatter of the sensors: about ±{margin}.",
        "ru": " Из-за разброса датчиков возможна погрешность около ±{margin}.",
    },
    "few_sensors": {
        "en": " There are too few sensors to tell how exact this is: use at least 3.",
        "ru": " Датчиков слишком мало, чтобы оценить погрешность: нужно хотя бы 3.",
    },
    "page_ready": {
        "en": "easypinn is open in your browser: {address}\nKeep this window open while you work. To stop, press Ctrl+C or close it.",
        "ru": "easypinn открыт в браузере: {address}\nНе закрывайте это окно, пока работаете. Чтобы остановить, нажмите Ctrl+C или закройте его.",
    },
    "page_busy": {
        "en": "Another calculation is still running. Wait for it or stop it.",
        "ru": "Ещё идёт другой расчёт. Дождитесь его или остановите.",
    },
    "page_lost": {
        "en": "The program was restarted and no longer has this shape. Load the points file again.",
        "ru": "Программа была перезапущена, и формы в ней больше нет. Загрузите файл с точками ещё раз.",
    },
    "page_large": {"en": "The file is larger than {limit} MB.", "ru": "Файл больше {limit} МБ."},
    "page_failed": {
        "en": "The calculation stopped because of an error in the program: {reason}",
        "ru": "Расчёт остановился из-за ошибки в программе: {reason}",
    },
    "page_number": {"en": '{name}: "{value}" is not a number.', "ru": '{name}: "{value}" не число.'},
    "language": {
        "en": 'Language must be "en" or "ru", you passed {value}.',
        "ru": 'Язык: можно "en" или "ru", вы передали {value}.',
    },
    "position": {"en": "position x", "ru": "координата x"},
    "position_y": {"en": "position y", "ru": "координата y"},
    "temperature": {"en": "temperature", "ru": "температура"},
    "vorticity": {"en": "vorticity", "ru": "завихренность"},
    "heat_flux": {"en": "heat flux", "ru": "тепловой поток"},
    "wall_flux": {"en": "heat entering through the wall", "ru": "тепло внутрь через стенку"},
    "unit_position": {"en": "m", "ru": "м"},
    "unit_temperature": {"en": "°C", "ru": "°C"},
    "unit_heat_flux": {"en": "W/m²", "ru": "Вт/м²"},
    "unit_wall_flux": {"en": "W/m²", "ru": "Вт/м²"},
    "unit_speed": {"en": "m/s", "ru": "м/с"},
    "unit_velocity_x": {"en": "m/s", "ru": "м/с"},
    "unit_velocity_y": {"en": "m/s", "ru": "м/с"},
    "unit_velocity_z": {"en": "m/s", "ru": "м/с"},
    "unit_pressure": {"en": "Pa", "ru": "Па"},
    "unit_vorticity": {"en": "1/s", "ru": "1/с"},
    "along_line": {"en": "distance from ({start}) to ({end})", "ru": "расстояние от ({start}) до ({end})"},
    "along_wall": {"en": "distance along {group}", "ru": "расстояние вдоль {group}"},
    "wall_from": {"en": "from ({place})", "ru": "от точки ({place})"},
    "approximate_title": {"en": "approximate, error about {error}", "ru": "приблизительно, ошибка около {error}"},
    "not_checked_title": {"en": "found from derivatives, accuracy not checked", "ru": "получено через производные, точность не проверялась"},
    "device": {
        "en": 'device must be "cpu" (the processor) or "gpu" (an NVIDIA graphics card), you passed {value}.',
        "ru": 'device это "cpu" (процессор) или "gpu" (видеокарта NVIDIA), а передано {value}.',
    },
    "no_card_support": {
        "en": "The installed PyTorch works only on the processor. If the computer has an NVIDIA card, close the program and start "
              "start-windows-nvidia.bat once (Linux: start.py --gpu): it installs the version for graphics cards. Or compute on the processor.",
        "ru": "Установленная версия PyTorch считает только на процессоре. Если на компьютере есть карта NVIDIA, закройте программу и запустите "
              "один раз start-windows-nvidia.bat (Linux: start.py --gpu): он поставит версию для видеокарт. Или считайте на процессоре.",
    },
    "card_memory": {
        "en": "The graphics card has too little memory for this. Take fewer neurons or points, or compute on the processor.",
        "ru": "Видеокарте не хватило памяти. Возьмите меньше нейронов или точек либо считайте на процессоре.",
    },
    "on_card": {"en": "{steps}, on the graphics card {card}", "ru": "{steps}, на видеокарте {card}"},
    "rises_without_heat": {
        "en": "expansion tells how warm fluid rises, so temperatures are needed too. Give at least two groups different temperatures.",
        "ru": "Коэффициент расширения говорит, как поднимается тёплая жидкость, поэтому нужны и температуры. Задайте хотя бы двум группам разные температуры.",
    },
    "no_outside_temperature": {
        "en": "The shape is open, so say how warm the fluid outside is: outside_temperature=20.",
        "ru": "Форма открыта, поэтому укажите температуру жидкости снаружи: outside_temperature=20.",
    },
    "never_settles": {
        "en": "The reference calculation finds no steady flow: at a Rayleigh number of {value} the fluid keeps changing. "
              "Give time to see how it moves, or take a smaller temperature difference.",
        "ru": "Контрольный расчёт не нашёл установившегося течения: при числе Рэлея {value} жидкость не успокаивается. "
              "Задайте время, чтобы увидеть, как она движется, или уменьшите разницу температур.",
    },
    "not_steady_warm": {
        "en": "No steady flow was found at a Rayleigh number of {value}: the usual calculation got only to about {found}. "
              "The warm fluid probably never comes to rest there. Take a smaller temperature difference, a smaller shape or a thicker fluid.",
        "ru": "Для числа Рэлея {value} установившееся течение не найдено: обычный расчёт дошёл примерно до {found}. "
              "Скорее всего, тёплая жидкость там не успокаивается. Возьмите меньшую разницу температур, меньший размер или более вязкую жидкость.",
    },
    "no_card": {
        "en": "No NVIDIA graphics card was found, or its driver is too old. Update the driver from nvidia.com or compute on the processor.",
        "ru": "Видеокарта NVIDIA не найдена, или её драйвер слишком старый. Обновите драйвер с nvidia.com или считайте на процессоре.",
    },
    "steps_adam": {"en": "Adam {count} steps", "ru": "шагов Adam {count}"},
    "steps_lbfgs": {"en": "L-BFGS {count} steps", "ru": "шагов L-BFGS {count}"},
    "steps_newton": {"en": "Newton {count} steps", "ru": "шагов Ньютона {count}"},
    "bad_limits": {"en": "The scale cannot go from {low} to {high}: low must be less than high.", "ru": "Шкала не может идти от {low} до {high}: нижняя граница должна быть меньше верхней."},
    "bad_levels": {"en": "levels must be a whole number from 2 to 60; you passed {value}.", "ru": "levels: нужно целое число от 2 до 60, вы передали {value}."},
    "bad_line": {"en": "The line needs two different points, each with coordinates {axes}.", "ru": "Для графика по линии нужны две разные точки, у каждой координаты {axes}."},
    "line_misses": {"en": "The line from ({start}) to ({end}) does not touch the shape.", "ru": "Линия от ({start}) до ({end}) не проходит через форму."},
    "flat_wall_only": {"en": "The graph along a wall works for flat shapes only. For a solid shape use the graph along a line.", "ru": "График вдоль стенки есть только для плоских форм. Для объёмной формы возьмите график по линии."},
    "flat_view_only": {"en": "{view} works for flat shapes only.", "ru": "{view} работает только для плоских форм."},
    "choose_from": {"en": "{name}: unknown value {value}. You can use: {known}.", "ru": "{name}: незнакомое значение {value}. Можно: {known}."},
    "training_points": {"en": "training points: {count}", "ru": "точек обучения: {count}"},
    "near_needs_walls": {
        "en": 'near="group" works only together with layout="walls".',
        "ru": 'near="группа" работает только вместе с layout="walls".',
    },
    "share_needs_zone": {
        "en": "zone_share needs a zone, such as zone=((0.8, 1.2), (0, 0.5)).",
        "ru": "Для zone_share нужна зона, например zone=((0.8, 1.2), (0, 0.5)).",
    },
    "zone_share": {
        "en": "zone_share must lie between 0 and 1; you passed {value}.",
        "ru": "zone_share: нужно число между 0 и 1, вы передали {value}.",
    },
    "bad_zone": {
        "en": "The zone needs {count} pairs of limits, one for each axis ({axes}), the smaller number first.",
        "ru": "Для зоны нужно {count} пары границ, по одной на каждую ось ({axes}), сначала меньшее число.",
    },
    "zone_misses": {
        "en": "The zone with more points does not touch the shape.",
        "ru": "Зона с более частыми точками не попадает на форму.",
    },
    "no_wall": {
        "en": 'Group "{group}" has no edge of the outline of its own.',
        "ru": 'У группы "{group}" нет своего участка границы.',
    },
    "convergence_loss": {"en": "Loss: what the training makes smaller", "ru": "Loss: то, что уменьшает обучение"},
    "convergence_residuals": {"en": "Residuals: how far each condition still is from being met", "ru": "Residual (невязка): насколько ещё не выполнено каждое условие"},
    "convergence_step": {"en": "training step", "ru": "шаг обучения"},
    "network_flow": {"en": "Network for the flow", "ru": "Нейросеть для течения"},
    "network_temperature": {"en": "Network for the temperature", "ru": "Нейросеть для температуры"},
    "residual_equation": {"en": "balance of heat", "ru": "баланс тепла"},
    "residual_forces": {"en": "balance of forces", "ru": "баланс сил"},
    "residual_outline_flow": {"en": "speed on the outline", "ru": "скорость на границе"},
    "residual_outline_temperature": {"en": "temperature on the outline", "ru": "температура на границе"},
    "residual_flux": {"en": "heat flux on the outline", "ru": "поток тепла на границе"},
    "residual_sensors": {"en": "sensors", "ru": "датчики"},
    "residual_passes": {"en": "fluid through the outline", "ru": "расход через границу"},
    "residual_leaves": {"en": "outlet", "ru": "выход"},
    "residual_warmth": {"en": "temperature on the outline", "ru": "температура на границе"},
    "residual_leaves_warm": {"en": "temperature at the openings", "ru": "температура в проёмах"},
    "stage_adam": {"en": "Adam", "ru": "Adam"},
    "stage_lbfgs": {"en": "L-BFGS", "ru": "L-BFGS"},
    "stage_polish": {"en": "L-BFGS, final", "ru": "L-BFGS, доводка"},
    "stage_start": {"en": "Newton, gentle start", "ru": "Ньютон, плавный старт"},
    "stage_newton": {"en": "Newton", "ru": "Ньютон"},
    "target": {"en": "target", "ru": "цель"},
    "until": {"en": "{steps}, or until {targets}", "ru": "{steps} или до {targets}"},
    "stop_reached": {
        "en": "{network}: training stopped at step {step}, when {targets} was reached.",
        "ru": "{network}: обучение остановлено на шаге {step}, цель {targets} достигнута.",
    },
    "stop_missed": {
        "en": "{network}: training used all its steps and did not reach {targets}. It ended with loss {loss} "
        "and the largest residual {residual}. Allow more steps or ask for a larger value.",
        "ru": "{network}: обучение прошло все шаги и не дошло до цели {targets}. В конце loss {loss}, "
        "наибольший residual {residual}. Разрешите больше шагов или задайте значение побольше.",
    },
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
