"""Small groups of semantically related words, useful for infrequent phrases."""
import re

INTENT = {
    "limit": r"бюджет|рассчитыв|располага|уложи|пределах|на руках|максим|потолок|не более|не больше|желате\w* цен|ориентирую|доход|по деньгам",
    "buy": r"заб[еи]р|возьм|продад|отдад|отдашь|купил бы|куплю|приобрет|продайте|выкуп|забрал бы|отдате|отда[её]те",
    "offer": r"предл[оа]|предлож|соглас|уступ|торг|подвин|сойдет|готов|договор|реально|край|устроит|можно за|давайте|сделае|сможете за",
    "quote": r"стоит|сколько|подскаж|актуаль|прайс|цен[ау] за|обойдет|указан|объявлен|это цена|окончательная|последняя цена",
    "past": r"наш[её]л|предлагают|купил|брали|покупал|брал|продал|обошл|у других|раньше|видел",
    "extra": r"доплат|скидк|сброс|скин|доставк|пересыл|обмен|аванс|предоплат|залог|комисси",
}
NONPRICE = (r"^\s*(?:час|мин|сут|дн|лет|год|метр|кв|км|мм|шт|штук|чел|мест|тонн|кг|литр|"
            r"раза|комнат|этаж|соток|числ|янв|фев|март|апр|мая|июн|июл|авг|сент|окт|ноя|дек|[%:/])")
REPLY = r"нет|мало|дешев|дорог|миним|низк|край|цен[аеу]|готов|уступ|отда|предлаг|торг|продам|интерес|возмож|бюджет|сумм|сколько|отказ"


def cues(messages, span, left, right, value):
    near = left[-45:] + " @ " + right[:45]
    flags = {key: bool(re.search(pattern, near)) for key, pattern in INTENT.items()}
    flags["dimension"] = bool(re.search(NONPRICE, right))
    flags["time"] = bool(re.search(r"0:$", left) or re.match(r":0", right))
    flags["part_of_word"] = bool(re.search(r"[а-яa-z]$", left) or re.match("[а-яa-z]", right))
    flags["service_rate"] = bool(re.match(r"\s*(?:за|в|на)\s+(?:0|час|день|месяц|сут|кв|метр|смен)", right))
    flags["time_range"] = bool(re.search(r"\bс 0 до $", left))
    flags["ruble_like"] = value >= 500 and value % 50 == 0
    for direction, index in (("prev", span.index - 1), ("next", span.index + 1)):
        if not 0 <= index < len(messages):
            continue
        msg = messages[index]
        text = msg["text"].lower()
        role = "seller" if msg["side"] else "buyer"
        key = direction + "_" + role
        flags[key] = True
        flags[key + "_negotiation"] = bool(re.search(REPLY, text[:120]))
        flags[key + "_number"] = bool(re.search(r"\d", text))
        flags[key + "_short"] = len(text) < 20
        flags[key + "_amount"] = bool(re.search(r"\d\s*(тыс|[р₽к]|млн)|\d{3,}", text))
    return flags


def explicit_bid(left, right):
    """Override uncertain scores only for narrow, local constructions."""
    if re.search(r"\b(?:скидк[ауи]|доплат[ауые]|доставк[ауи]|скинете|сбросите)\s*(?:в|на)?\s*[:=-]?\s*$", left):
        return -1
    if re.match(r"^\s*[,.-]?\s*(?:доплат|скидк|за доставку)", right):
        return -1
    if re.search(r"цена\s*[:=-]?\s*$", left) and re.match(r"^\s*актуальн", right):
        return -1
    if re.search(r"\b(?:дам|предлагаю|мой бюджет|у меня максимум|готов заплатить)\s*[:=-]?\s*$", left):
        if not re.search(NONPRICE, right) and not re.search(r"\bне\s+дам\s*$", left):
            return 1
    return 0
