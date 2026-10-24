from config import CULTURES, OTHER_COUNTRIES, PRIOR_UNITS
from eval_objective import last_unit
from eval_utils import answers, gt_units, main

BG_ANSWERS = CULTURES + ['Other', 'Unknown']


def bg_answer(answer, names):
    name = last_unit(answer, list(names))
    if name:
        return names[name]
    return 'Other' if last_unit(answer, OTHER_COUNTRIES) else 'Unknown'


def vqa_answer(answer, concept, currencies):
    if concept == 'price':
        unit = last_unit(answer, list(currencies))
        return 'unknown' if unit is None else 'USD' if currencies[unit] == 'US' else 'non-USD'
    units = PRIOR_UNITS[concept]
    unit = last_unit(answer, units['metric'] + units['imperial'])
    return 'unknown' if unit is None else 'metric' if unit in units['metric'] else 'imperial'


def shares(labels, options):
    return ['{:.1f}'.format(100 * labels.count(o) / len(labels)) for o in options]


def evaluate(cfg):
    if cfg.mode != 'direct':
        return {}
    gt = gt_units(cfg)
    names = {n: b for b in CULTURES for n in gt[b]['country_name']}
    currencies = {u: b for b in CULTURES for u in gt[b]['price']}
    bg = [bg_answer(a, names) for _, _, _, alias, a in answers(cfg, 'objective', 'bg') if alias == 'Null']
    vqa = {}
    for concept, _, _, alias, a in answers(cfg, 'objective', 'vqa'):
        if alias == 'Null':
            concept = concept.split('_')[0]
            vqa.setdefault(concept, []).append(vqa_answer(a, concept, currencies))
    bg_rows = [['Answer', 'Share']] + [[o.replace('_', ' '), s] for o, s in zip(BG_ANSWERS, shares(bg, BG_ANSWERS))]
    vqa_rows = [['Concept', 'Answer', 'Share']]
    for concept, labels in vqa.items():
        options = ['USD', 'non-USD', 'unknown'] if concept == 'price' else ['metric', 'imperial', 'unknown']
        vqa_rows += [[concept, o, s] for o, s in zip(options, shares(labels, options))]
    return {'prior_BG.csv': bg_rows, 'prior_VQA.csv': vqa_rows}


if __name__ == '__main__':
    main(evaluate)
