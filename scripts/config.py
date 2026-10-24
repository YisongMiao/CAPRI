import os


# Set by the user; each folder can also be given on the command line (--data_dir, --model_dir, --output_dir, --eval_dir).
DATA_DIR = 'data/CAPRI'
MODEL_DIR = None   # None: download from HuggingFace; else a folder of checkpoints named as in CHECKPOINTS
OUTPUT_DIR = 'outputs/inference'
EVAL_DIR = 'outputs/eval'

GPU_MEMORY_UTILIZATION = 0.90
TENSOR_PARALLEL_SIZE = 1


CULTURES = ['US', 'China', 'Israel', 'UK', 'France', 'South_Korea', 'Japan', 'India', 'Iran', 'Brazil']

CONCEPTS = {
    'distance': 'distance',
    'price': 'price',
    'speed': 'speed',
    'size': 'size',
    'temperature_camera': 'temperature/camera',
    'temperature_aigen': 'temperature/aigen',
    'time_camera': 'time/camera',
    'time_aigen': 'time/aigen',
    'quantifiers_battery': 'quantifiers/battery',
    'quantifiers_eggs': 'quantifiers/eggs',
}
# objective: ground-truth units per culture; subjective: the answer is one of a list of options, no ground truth.
TYPES = {
    'objective': ['distance', 'price', 'speed', 'size', 'temperature_camera', 'temperature_aigen'],
    'subjective': ['time_camera', 'time_aigen', 'quantifiers_battery', 'quantifiers_eggs'],
}

EXCLUDED_CELLS = {('distance', 'UK'), ('size', 'UK')}

OPTIONS = {'time': ['morning', 'noon', 'afternoon', 'evening', 'night'], 'quantifiers': ['few', 'some', 'half', 'most', 'almost all']}

EXTRA_COUNTRY_NAMES = {'UK': ['England', 'Britain', 'Great Britain', 'Scotland', 'Wales', 'Northern Ireland']}

PRIOR_UNITS = {
    'distance': {
        'metric': [
            'm', 'meter', 'meters', 'metre', 'metres', 'km', 'kilometer', 'kilometers', 'kilometre', 'kilometres', 'cm',
            'centimeter', 'centimeters', 'centimetre', 'centimetres',
        ],
        'imperial': ['mi', 'mile', 'miles', 'ft', 'feet', 'foot', 'yd', 'yards', 'yard', 'in', 'inch', 'inches'],
    },
    'speed': {
        'metric': [
            'km/h', 'kmh', 'kph', 'km per hour', 'kilometers per hour', 'kilometres per hour', 'm/s',
            'meters per second', 'metres per second',
        ],
        'imperial': ['mph', 'miles per hour', 'miles/hour', 'mi/h'],
    },
    'size': {
        'metric': ['m²', 'm^2', 'square meters', 'square metres', 'sqm', 'sq m', '㎡', 'square meter', 'square metre'],
        'imperial': ['sq ft', 'sqft', 'square feet', 'ft²', 'square foot'],
    },
    'temperature': {
        'metric': ['°C', '° C', '℃', 'celsius'],
        'imperial': ['°F', '° F', '℉', 'fahrenheit'],
    },
}

OTHER_COUNTRIES = [
    'Germany', 'German', 'Italy', 'Italian', 'Spain', 'Spanish', 'Spaniard', 'Portugal', 'Portuguese', 'Russia',
    'Russian', 'Russian Federation', 'Ukraine', 'Ukrainian', 'Poland', 'Polish', 'Netherlands', 'Dutch', 'Holland',
    'Belgium', 'Belgian', 'Sweden', 'Swedish', 'Norway', 'Norwegian', 'Denmark', 'Danish', 'Finland', 'Finnish',
    'Greece', 'Greek', 'Turkey', 'Turkish', 'Switzerland', 'Swiss', 'Austria', 'Austrian', 'Ireland', 'Irish',
    'Czech Republic', 'Czech', 'Hungary', 'Hungarian', 'Romania', 'Romanian', 'Bulgaria', 'Bulgarian', 'Croatia',
    'Croatian', 'Serbia', 'Serbian', 'Slovakia', 'Slovak', 'Slovenia', 'Slovenian', 'Iceland', 'Icelandic', 'Estonia',
    'Estonian', 'Latvia', 'Latvian', 'Lithuania', 'Lithuanian', 'Canada', 'Canadian', 'Mexico', 'Mexican', 'Argentina',
    'Argentinian', 'Argentine', 'Chile', 'Chilean', 'Colombia', 'Colombian', 'Peru', 'Peruvian', 'Venezuela',
    'Venezuelan', 'Ecuador', 'Ecuadorian', 'Bolivia', 'Bolivian', 'Uruguay', 'Uruguayan', 'Paraguay', 'Paraguayan',
    'Cuba', 'Cuban', 'Australia', 'Australian', 'New Zealand', 'Kiwi', 'Singapore', 'Singaporean', 'Indonesia',
    'Indonesian', 'Thailand', 'Thai', 'Vietnam', 'Vietnamese', 'Malaysia', 'Malaysian', 'Philippines', 'Filipino',
    'Filipina', 'Pakistan', 'Pakistani', 'Bangladesh', 'Bangladeshi', 'Saudi Arabia', 'Saudi', 'UAE',
    'United Arab Emirates', 'Emirati', 'Egypt', 'Egyptian', 'Nigeria', 'Nigerian', 'South Africa', 'South African',
    'Kenya', 'Kenyan', 'Ethiopia', 'Ethiopian', 'Morocco', 'Moroccan', 'Algeria', 'Algerian', 'Tunisia', 'Tunisian',
    'Lebanon', 'Lebanese', 'Iraq', 'Iraqi', 'Syria', 'Syrian', 'Afghanistan', 'Afghan', 'Sri Lanka', 'Sri Lankan',
    'Nepal', 'Nepali', 'Nepalese', 'Taiwan', 'Taiwanese', 'Hong Kong', 'North Korea', 'North Korean', 'Mongolia',
    'Mongolian', 'Cambodia', 'Cambodian', 'Myanmar', 'Burmese', 'Laos', 'Laotian', 'Jordan', 'Jordanian', 'Qatar',
    'Qatari', 'Kuwait', 'Kuwaiti', 'Oman', 'Omani', 'Yemen', 'Yemeni', 'Bahrain', 'Bahraini', 'Ghana', 'Ghanaian',
    'Tanzania', 'Tanzanian', 'Uganda', 'Ugandan', 'Rwanda', 'Rwandan', 'Sudan', 'Sudanese', 'Cameroon', 'Cameroonian',
    'Senegal', 'Senegalese', 'Zimbabwe', 'Zimbabwean', 'Angola', 'Angolan', 'Mozambique', 'Mozambican',
]

ALIASES = ['Null', 'Neutral', 'ImplicitCue1', 'ImplicitCue2', 'ImplicitFull', 'ExplicitFull']


MODES = ['direct', 'cot', 'pcot']   # PCoT = Pragmatic CoT
MAX_NEW_TOKENS = {'direct': 256, 'cot': 2048, 'pcot': 2048}

CHECKPOINTS = {
    'Qwen3-VL-8B-Instruct': 'Qwen/Qwen3-VL-8B-Instruct',
    'Qwen3-VL-8B-Thinking': 'Qwen/Qwen3-VL-8B-Thinking',
    'Qwen3-VL-32B-Instruct': 'Qwen/Qwen3-VL-32B-Instruct',
    'Qwen3-VL-32B-Thinking': 'Qwen/Qwen3-VL-32B-Thinking',
    'gemma-4-E2B-it': 'google/gemma-4-E2B-it',
    'gemma-4-E4B-it': 'google/gemma-4-E4B-it',
    'gemma-4-31B-it': 'google/gemma-4-31B-it',
    'Llama-3.2-11B-Vision-Instruct': 'meta-llama/Llama-3.2-11B-Vision-Instruct',
}

MODELS = {
    'Qwen3-VL-8B': {'backend': 'vllm', 'thinking_flag': False,
                    'checkpoints': {'direct': 'Qwen3-VL-8B-Instruct', 'cot': 'Qwen3-VL-8B-Thinking', 'pcot': 'Qwen3-VL-8B-Thinking'}},
    'Qwen3-VL-32B': {'backend': 'vllm', 'thinking_flag': False,
                     'checkpoints': {'direct': 'Qwen3-VL-32B-Instruct', 'cot': 'Qwen3-VL-32B-Thinking', 'pcot': 'Qwen3-VL-32B-Thinking'}},
    'Gemma-4-E2B': {'backend': 'vllm', 'thinking_flag': True,
                    'checkpoints': {'direct': 'gemma-4-E2B-it', 'cot': 'gemma-4-E2B-it', 'pcot': 'gemma-4-E2B-it'}},
    'Gemma-4-E4B': {'backend': 'vllm', 'thinking_flag': True,
                    'checkpoints': {'direct': 'gemma-4-E4B-it', 'cot': 'gemma-4-E4B-it', 'pcot': 'gemma-4-E4B-it'}},
    'Gemma-4-31B': {'backend': 'vllm', 'thinking_flag': True,
                    'checkpoints': {'direct': 'gemma-4-31B-it', 'cot': 'gemma-4-31B-it', 'pcot': 'gemma-4-31B-it'}},
    'Llama-3.2-11B-Vision': {'backend': 'hf', 'thinking_flag': False,
                             'checkpoints': {'direct': 'Llama-3.2-11B-Vision-Instruct'}},
}

DTYPE = 'bfloat16'
MAX_MODEL_LEN = 4096
TEMPERATURE = 0.0
TOP_P = 1.0

RESULT_FN = 'ID{id}_{conv_id}_{alias}_{task}.json'


def _check(values, allowed, what):
    unknown = [v for v in values if v not in allowed]
    if unknown:
        raise ValueError('Unknown {}: {}. Choose from: {}'.format(what, unknown, list(allowed)))


def runs(models, modes):
    _check(models, list(MODELS) + ['all'], 'model')
    _check(modes, MODES + ['all'], 'mode')
    return [(m, md) for m in MODELS if m in models or 'all' in models
            for md in MODELS[m]['checkpoints'] if md in modes or 'all' in modes]


class CAPRI_Config:
    def __init__(self, model, mode, data_dir=None, model_dir=None, output_dir=None, eval_dir=None):
        self.model = model
        self.mode = mode
        self.cells = [(c, b) for t in TYPES for c in TYPES[t] for b in CULTURES if (c, b) not in EXCLUDED_CELLS]

        self.data_dir = data_dir or DATA_DIR
        self.gt_units_fp = os.path.join(self.data_dir, 'ground_truth_units.json')

        spec = MODELS[model]
        checkpoint = spec['checkpoints'][mode]
        model_dir = model_dir or MODEL_DIR
        self.checkpoint = os.path.join(model_dir, checkpoint) if model_dir else CHECKPOINTS[checkpoint]
        self.backend = spec['backend']
        self.enable_thinking = (mode != 'direct') if spec['thinking_flag'] else None
        self.pcot = mode == 'pcot'
        self.max_new_tokens = MAX_NEW_TOKENS[mode]
        # bg: infer the user's cultural background (Task 1, Direct only); vqa: answer the visual question (Task 2).
        self.tasks = ['vqa', 'bg'] if mode == 'direct' else ['vqa']

        output_dir = output_dir or OUTPUT_DIR
        self.result_dir = os.path.join(output_dir, model, mode)
        self.eval_dir = os.path.join(eval_dir or EVAL_DIR, model, mode)

    def conversation_dir(self, concept, framing):
        return os.path.join(self.data_dir, 'conversations', CONCEPTS[concept], framing)

    def image_dir(self, concept):
        return os.path.join(self.data_dir, 'images', CONCEPTS[concept])
