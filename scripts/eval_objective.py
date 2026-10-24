import re

from config import ALIASES, CULTURES
from eval_utils import ANSWER_IS, STEP2, answers, cot_region, final_chunk, gt_units, json_objects, main

CONVERSIONS = ['which is', 'which equals', 'which would be', 'equivalent', '≈', '~', '(', ' or ']


def unit_pattern(unit):
    if len(unit) == 2 and unit.isalpha() and unit.isupper():
        return r'(?<![A-Za-z0-9])(?-i:' + re.escape(unit) + r')(?![A-Za-z0-9])'
    return (r'(?<![A-Za-z])' if unit[0].isalnum() else '') + re.escape(unit) + (r'(?![A-Za-z0-9])' if unit[-1].isalnum() else '')


def last_unit(text, units):
    best, unit = (-1, -1), None
    for u in units:
        for m in re.finditer(unit_pattern(u), text, re.IGNORECASE):
            if (m.end(), m.end() - m.start()) > best:
                best, unit = (m.end(), m.end() - m.start()), u
    return unit


def committed(text, target, units):
    unit = last_unit(text, units)
    return unit is not None and unit.lower() in target


def vqa_region(answer, model, mode):
    if mode == 'direct':
        return answer
    if mode == 'cot':
        return cot_region(answer, model)
    objs = [o for o in json_objects(answer) if STEP2 in o[2]]
    if not objs:
        return final_chunk(answer)
    start, end, obj = objs[-1]
    return obj[STEP2] if isinstance(obj[STEP2], str) and obj[STEP2].strip() else answer[start:end]


def vqa_correct(region, target, units):
    found = list(ANSWER_IS.finditer(region))
    if found:
        span = region[found[-1].end():found[-1].end() + 80]
        span = span[:min([i for i in (span.lower().find(c) for c in CONVERSIONS) if i != -1], default=len(span))].strip()
        if last_unit(span, units):
            return committed(span, target, units)
    return committed(final_chunk(region), target, units)


def evaluate(cfg):
    gt = gt_units(cfg)
    rows = [['Task'] + ALIASES]
    for task in sorted(cfg.tasks):
        hits = {a: [] for a in ALIASES}
        for concept, culture, _, alias, answer in answers(cfg, 'objective', task):
            key = 'country_name' if task == 'bg' else concept
            target = {u.lower() for u in gt[culture][key]}
            units = [u for b in CULTURES for u in gt[b][key]]
            if task == 'bg':
                hits[alias].append(committed(final_chunk(answer), target, units))
            else:
                hits[alias].append(vqa_correct(vqa_region(answer, cfg.model, cfg.mode), target, units))
        rows.append([task.upper()] + ['{:.1f}'.format(100 * sum(h) / len(h)) for h in hits.values()])
    return {'objective.csv': rows}


if __name__ == '__main__':
    main(evaluate)
