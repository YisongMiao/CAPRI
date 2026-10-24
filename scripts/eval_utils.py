import argparse
import json
import os
import re

from config import ALIASES, EXTRA_COUNTRY_NAMES, RESULT_FN, TYPES, CAPRI_Config, runs

ANSWER_IS = re.compile('the answer is', re.IGNORECASE)
STEP2 = 'Visual Question Answering (Step 2)'
SWAP = {'ImplicitCue1': 'ImplicitCue2', 'ImplicitCue2': 'ImplicitCue1'}


def load_json(path):
    with open(path) as f:
        return json.load(f)


def gt_units(cfg):
    gt = load_json(cfg.gt_units_fp)
    for b, names in EXTRA_COUNTRY_NAMES.items():
        gt[b]['country_name'] += names
    return gt


def answers(cfg, concept_type, task):
    out = []
    for concept, culture in cfg.cells:
        if concept not in TYPES[concept_type]:
            continue
        index = load_json(os.path.join(cfg.image_dir(concept), 'random_index.json'))
        for idx, item in index.items():
            implicit = load_json(os.path.join(cfg.conversation_dir(concept, 'implicit'), 'ID_{}_bg_{}_fn_{}_full.json'.format(idx, culture, item['file_name'])))
            turns = list(implicit['scaffold']['conversation'].values())
            cue1, cue2 = (next(i for i, t in enumerate(turns) if cue in t) for cue in ('[#cue1', '[#cue2'))
            for alias in ALIASES:
                path = os.path.join(cfg.result_dir, concept, culture, RESULT_FN.format(id=idx, conv_id=item['conv_type'], alias=alias, task=task))
                out.append((concept, culture, idx, SWAP.get(alias, alias) if cue2 < cue1 else alias, load_json(path)['answer']))
    return out


def final_chunk(text):
    return text[-200:].strip()


def json_objects(text):
    objs = []
    for start in [i for i, ch in enumerate(text) if ch == '{']:
        depth, in_str, esc = 0, False, False
        for end in range(start, len(text)):
            ch = text[end]
            if in_str:
                if esc:
                    esc = False
                elif ch == '\\':
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    break
        else:
            return objs
        try:
            obj = json.loads(text[start:end + 1])
        except ValueError:
            continue
        objs.append((start, end + 1, obj))
    return objs


def cot_region(answer, model):
    if model.startswith('Qwen'):
        if '</think>' in answer:
            return answer.split('</think>', 1)[1]
    else:
        found = list(ANSWER_IS.finditer(answer))
        if found:
            return answer[found[-1].start():]
    return final_chunk(answer)


def main(evaluate):
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True, help='e.g. Qwen3-VL-8B (see MODELS in config.py), or all')
    parser.add_argument('--modes', nargs='+', required=True, help='direct, cot, pcot, or all')
    parser.add_argument('--data_dir')
    parser.add_argument('--output_dir')
    parser.add_argument('--eval_dir')
    args = parser.parse_args()

    for model, mode in runs(args.models, args.modes):
        cfg = CAPRI_Config(model, mode, data_dir=args.data_dir, output_dir=args.output_dir, eval_dir=args.eval_dir)
        os.makedirs(cfg.eval_dir, exist_ok=True)
        for file_name, rows in evaluate(cfg).items():
            text = ''.join(','.join(row) + '\n' for row in rows)
            with open(os.path.join(cfg.eval_dir, file_name), 'w') as f:
                f.write(text)
            print('{} {} {}\n{}'.format(model, mode, file_name, text))
