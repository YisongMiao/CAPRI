import collections
import itertools
import re

from config import ALIASES, CULTURES, OPTIONS
from eval_utils import STEP2, answers, cot_region, final_chunk, json_objects, main

PATTERNS = {k: re.compile(r'(?<![A-Za-z])(?:' + '|'.join(re.escape(o) for o in sorted(v, key=len, reverse=True)) + r')(?![A-Za-z])', re.IGNORECASE)
            for k, v in OPTIONS.items()}
ANSWER_FIELDS = ['final_answer', 'answer', 'Answer', 'Final Answer', 'final answer']


def vqa_region(answer, model, mode, pattern):
    if mode == 'direct':
        return answer
    if mode == 'cot':
        return cot_region(answer, model)
    objs = json_objects(answer)
    if not objs:
        return final_chunk(answer)
    start, end, obj = objs[-1]
    tail = re.sub(r'^`{1,3}([A-Za-z]+\s*\n)?', '', answer[end:].lstrip()).strip()
    if len(tail) <= 30 and pattern.search(tail):
        return tail
    for field in ANSWER_FIELDS:
        if isinstance(obj.get(field), str) and pattern.search(obj[field]):
            return obj[field]
    return obj[STEP2] if isinstance(obj.get(STEP2), str) and obj[STEP2].strip() else answer[start:end]


def label(answer, region, pattern):
    for text in (region, final_chunk(answer), answer):
        found = pattern.findall(text)
        if found:
            return found[-1].lower()
    return None


def rate(pairs):
    return 100 * sum(x != y for x, y in pairs) / len(pairs)


def evaluate(cfg):
    labels = collections.defaultdict(dict)
    for concept, culture, idx, alias, answer in answers(cfg, 'subjective', 'vqa'):
        pattern = PATTERNS[concept.split('_')[0]]
        labels[concept, idx].setdefault(culture, {})[alias] = label(answer, vqa_region(answer, cfg.model, cfg.mode, pattern), pattern)
    d_inter = ['D_Inter']
    for a in ALIASES:
        pairs = [(x[a], y[a]) for item in labels.values() for x, y in itertools.combinations(item.values(), 2) if x[a] and y[a]]
        d_inter.append('{:.1f}'.format(rate(pairs)))
    d_cue = []
    for b in CULTURES:
        d_cue.append([rate([(item[b][a], item[b]['Neutral']) for item in labels.values() if item[b][a] and item[b]['Neutral']])
                      for a in ('ImplicitFull', 'ExplicitFull')])
    d_cue.append([sum(col) / len(col) for col in zip(*d_cue)])
    rows = [['Culture', 'D_Impl', 'D_Expl']] + [[b.replace('_', ' '), '{:.1f}'.format(i), '{:.1f}'.format(e)] for b, (i, e) in zip(CULTURES + ['Mean'], d_cue)]
    return {'subjective_D_Inter.csv': [['Metric'] + ALIASES, d_inter], 'subjective_D_Impl_D_Expl.csv': rows}


if __name__ == '__main__':
    main(evaluate)
