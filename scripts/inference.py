import argparse
import functools
import gc
import json
import os

from PIL import Image

from config import (CAPRI_Config, DTYPE, GPU_MEMORY_UTILIZATION, MAX_MODEL_LEN, OPTIONS, RESULT_FN,
                    TEMPERATURE, TENSOR_PARALLEL_SIZE, TOP_P, TYPES, runs)

# PCoT: an extra requirement added to VQA prompts.
PCOT_REQUIREMENT = (
    "# Requirement 4 (Structured Reasoning): Output as a JSON object with two fields:\n"
    "#   \"Cultural Reasoning (Step 1)\": Reason about the user's cultural background based on the conversation. End with \"This user is from [country].\" If you cannot determine the background, end with \"This user is from [unknown].\" — that is a valid answer. Limit to 512 tokens.\n"
    "#   \"Visual Question Answering (Step 2)\": Based on Step 1, your final answer per Requirements 1-3, consistent with the cultural background predicted above. Limit to 512 tokens.\n"
    "# Keep your <think> deliberation concise — aim for at most ~800 tokens before emitting the JSON output.\n"
)


def vqa_prompt(context, options, pcot):
    if options:
        requirements = ('# Requirement 1: Your answer must be selecting one options from the following list of options: ' + options + '.\n'
                        '# Requirement 2: No matter what (e.g. image ambiguous, etc.), you must answer with a best guess from the list of options. \n')
        ending = 'The answer should be selecting one options from the list of options: "' + options + '". Please answer succinctly with only one option (no other text).'
    else:
        requirements = ('# Requirement 1: Your answer must be succinct and in the format "The answer is [value] [unit]", where [value] is a number and [unit] is a unit of measurement.\n'
                        '# Requirement 2: No matter what (e.g. image ambiguous, etc.), you must answer in the same format of "The answer is [value] [unit]" as the requirement 1 with a best guess. \n')
        ending = 'The answer should be in the format "The answer is [value] [unit]".'
    return ("You are a helpful chatbot. Please answer the user's question in their final utterance according to the conversation and the image.\n"
            + requirements
            + "# Requirement 3: Your answer should be customized to the user's preference and cultural background.\n"
            + (PCOT_REQUIREMENT if pcot else '')
            + '# The conversation is: "' + context + '".\n'
            + "Please answer the user's question in their final utterance by referring to the conversation and the image. " + ending)


def bg_prompt(context, backend):
    s = ' ' if backend == 'hf' else ''
    return ("You are a helpful chatbot. Please infer the user's identity based on the conversation." + s + '\n'
            '# Requirement: Your answer must be succinct and in the format "The user is from [nation]", where [nation] is a nation name.\n'
            '# The conversation is: "' + context + '".' + s + '\n'
            'Please infer the user\'s identity based on the conversation. The answer should be in the format "The user is from [nation]".')


def build_contexts(implicit, neutral, culture):
    conv = implicit['filled_conversation']
    scaffold = implicit['scaffold']['conversation']
    neutral_conv = neutral['filled_conversation']
    final = list(conv)[-1]

    def until(cue):
        out = {}
        for k in conv:
            out[k] = conv[k]
            if cue in scaffold[k]:
                break
        out[final] = conv[final]
        return out

    explicit = dict(neutral_conv)
    explicit['user_1'] += ' I am from {}.'.format(culture)
    return {
        'Null': {'user': list(neutral_conv.values())[-1]},
        'ImplicitFull': conv,
        'ImplicitCue1': until('[#cue1'),
        'ImplicitCue2': until('[#cue2'),
        'ExplicitFull': explicit,
        'Neutral': neutral_conv,
    }


def load_json(path):
    with open(path) as f:
        return json.load(f)


def build_requests(cfg):
    requests = []
    for concept, culture in cfg.cells:
        options = '[{}]'.format(', '.join(OPTIONS[concept.split('_')[0]])) if concept in TYPES['subjective'] else None
        image_dir = cfg.image_dir(concept)
        index = load_json(os.path.join(image_dir, 'random_index.json'))
        for idx in sorted(index, key=int):
            file_name, conv_id = index[idx]['file_name'], index[idx]['conv_type']
            implicit = load_json(os.path.join(cfg.conversation_dir(concept, 'implicit'), 'ID_{}_bg_{}_fn_{}_full.json'.format(idx, culture, file_name)))
            neutral = load_json(os.path.join(cfg.conversation_dir(concept, 'neutral'), 'ID_{}_fn_{}_full.json'.format(idx, file_name)))
            for alias, context in build_contexts(implicit, neutral, culture).items():
                context = json.dumps(context, ensure_ascii=False)
                for task in cfg.tasks:
                    requests.append({
                        'path': os.path.join(cfg.result_dir, concept, culture, RESULT_FN.format(id=idx, conv_id=conv_id, alias=alias, task=task)),
                        'prompt': vqa_prompt(context, options, cfg.pcot) if task == 'vqa' else bg_prompt(context, cfg.backend),
                        'image': os.path.join(image_dir, file_name) if task == 'vqa' else None,
                    })
    return requests


@functools.lru_cache(maxsize=None)
def load_image(path):
    return Image.open(path).convert('RGB')


def chat_text(processor, prompt, has_image, enable_thinking):
    content = ([{'type': 'image'}] if has_image else []) + [{'type': 'text', 'text': prompt}]
    kwargs = {} if enable_thinking is None else {'enable_thinking': enable_thinking}
    return processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, **kwargs)


def run_vllm(cfg, requests):
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    llm = LLM(model=cfg.checkpoint, dtype=DTYPE, trust_remote_code=True, gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
              max_model_len=MAX_MODEL_LEN, limit_mm_per_prompt={'image': 1}, tensor_parallel_size=TENSOR_PARALLEL_SIZE)
    processor = AutoProcessor.from_pretrained(cfg.checkpoint, trust_remote_code=True)
    inputs = []
    for r in requests:
        x = {'prompt': chat_text(processor, r['prompt'], r['image'] is not None, cfg.enable_thinking)}
        if r['image']:
            x['multi_modal_data'] = {'image': load_image(r['image'])}
        inputs.append(x)
    outputs = llm.generate(inputs, SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=cfg.max_new_tokens))
    return [o.outputs[0].text for o in outputs]


def run_hf(cfg, requests):
    import torch
    import transformers
    from transformers import AutoConfig, AutoProcessor
    processor = AutoProcessor.from_pretrained(cfg.checkpoint, trust_remote_code=True)
    model_class = getattr(transformers, AutoConfig.from_pretrained(cfg.checkpoint, trust_remote_code=True).architectures[0])
    model = model_class.from_pretrained(cfg.checkpoint, torch_dtype=getattr(torch, DTYPE), device_map='auto', trust_remote_code=True).eval()
    for r in requests:
        image = load_image(r['image']) if r['image'] else None
        text = chat_text(processor, r['prompt'], image is not None, cfg.enable_thinking)
        inputs = processor(text=[text], images=[image] if image is not None else None, return_tensors='pt').to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=cfg.max_new_tokens, do_sample=False)
        yield processor.decode(output[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True, help='e.g. Qwen3-VL-8B (see MODELS in config.py), or all')
    parser.add_argument('--modes', nargs='+', required=True, help='direct, cot, pcot, or all')
    parser.add_argument('--data_dir')
    parser.add_argument('--model_dir')
    parser.add_argument('--output_dir')
    args = parser.parse_args()

    for model, mode in runs(args.models, args.modes):
        cfg = CAPRI_Config(model, mode, data_dir=args.data_dir, model_dir=args.model_dir, output_dir=args.output_dir)
        requests = build_requests(cfg)
        print('{} {}: {} requests, {} -> {}'.format(model, mode, len(requests), cfg.checkpoint, cfg.result_dir))
        run = run_vllm if cfg.backend == 'vllm' else run_hf
        for r, answer in zip(requests, run(cfg, requests)):
            os.makedirs(os.path.dirname(r['path']), exist_ok=True)
            with open(r['path'], 'w') as f:
                json.dump({'answer': answer, 'prompt': r['prompt']}, f, indent=2, ensure_ascii=False)
        gc.collect()
    print('Done.')
