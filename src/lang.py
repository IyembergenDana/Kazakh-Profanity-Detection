"""Cheap heuristic to keep Kazakh / Kazakh-dominant mixed messages.

The Telegram corpus is ~98% Russian, so we need a filter. No language-ID
model is used: the rules below are transparent and easy to explain.
"""
import re

KZ_LETTERS = re.compile(r"[әңғүұқөһ]")            # letters that exist only in Kazakh Cyrillic
OTHER_SLAVIC = re.compile(r"[їєґў]")              # Ukrainian / Belarusian -> reject
KZ_WORDS = re.compile(
    r"\b(?:емес|жо[қк]|[ғг]ой|[қк]ой|екен|керек|[қк]алай|неге|деп|деген|болды|болад[ыи]|"
    r"мен|сен|б[іи]з|осы|б[ұу]л|[үу]ш[іи]н|[ғг]ана|[қк]айда|[қк]андай|жа[қк]сы|рахмет|"
    r"[өо]з[іи]|[өо]те|к[өо]п|бар|ж[әа]не|б[іи]ра[қк]|сосын|[қк]аза[қк]\w*|"
    r"\w{2,}(?:[ғг]ан|ген|[қк]ан|кен|ды[ңн]|д[іи][ңн]|мын|м[іи]н|сы[ңн]|с[іи][ңн]|"
    r"ымыз|[іи]м[іи]з|лар|лер|дар|дер|тар|тер|ып|[іи]п|айды|ейд[іи]|[ғг]а|ге|да[ғг]ы|дег[іи]))\b")
RU_WORDS = re.compile(
    r"\b(?:это|что|как|не|на|в|и|с|по|у|же|ты|я|он|она|мы|вы|они|так|но|а|за|от|из|"
    r"для|если|только|уже|еще|ещё|был[аио]?|есть|нет|да|тут|там|кто|где|когда|его|"
    r"их|мне|тебе|меня|тебя|все|всё|вот|ну|бы|или|то|к|о|до|при)\b")


UK_WORDS = re.compile(
    r"\b(?:що|це|чи|як|про|від|більше|хочеш|вже|ти|або|щось|тебе|мені|ні|та|із|і|й|"
    r"він|вона|вони|буде|був|які|який|цю|ці|був|щоб|також|дуже|просто|треба)\b")


def is_kazakh(text: str) -> bool:
    """Kazakh evidence must be >= 2 and outweigh Russian / Ukrainian evidence."""
    t = text.lower()
    if OTHER_SLAVIC.search(t):
        return False
    kz = len(KZ_WORDS.findall(t)) + 2 * len(KZ_LETTERS.findall(t))
    other = len(RU_WORDS.findall(t)) + 2 * len(UK_WORDS.findall(t))
    return kz >= 2 and kz > other
