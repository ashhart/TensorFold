"""Small numeric and library fakes for bridge contract tests."""
from contextlib import nullcontext
import math
from types import SimpleNamespace


def broadcast(a, b, operation):
    if isinstance(a, list) or isinstance(b, list):
        a = a if isinstance(a, list) else [a]
        b = b if isinstance(b, list) else [b]
        size = max(len(a), len(b))
        return [broadcast(a[i % len(a)], b[i % len(b)], operation) for i in range(size)]
    return operation(a, b)


class Tensor:
    dtype = "float"

    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        value, dims = self.data, []
        while isinstance(value, list):
            dims.append(len(value))
            value = value[0] if value else None
        return tuple(dims)

    def __getitem__(self, key):
        value = self.data[key]
        return Tensor(value) if isinstance(value, list) else value

    def __len__(self):
        return len(self.data)

    def to(self, *args):
        return self

    def float(self):
        return self

    def tolist(self):
        return self.data

    def unsqueeze(self, dim):
        assert dim == -1
        return Tensor([[[value] for value in row] for row in self.data])

    def __mul__(self, other):
        return Tensor(broadcast(self.data, other.data, lambda a, b: a * b))

    def __truediv__(self, other):
        return Tensor(broadcast(self.data, other.data, lambda a, b: a / b))

    def item(self):
        return self.data

    def sum(self, dim=None):
        if dim is None:
            return Tensor(sum(sum(row) for row in self.data))
        assert dim == 1
        return Tensor([[sum(column) for column in zip(*row)] for row in self.data])

    def clamp(self, min):
        return Tensor(broadcast(self.data, min, lambda a, b: a if a > b else b))


class Config:
    model_type = "day_zero"
    is_encoder_decoder = False
    vision_config = None
    _commit_hash = "revision-one"

    def to_dict(self):
        return {"model_type": self.model_type, "vision_config": self.vision_config}


class Tokenizer:
    eos_token, pad_token = "<eos>", "<pad>"

    def __init__(self):
        self.text = "<think>analysis</think>Answer<eos>"
        self.messages = None
        self.tools = None
        self.tokenize_options = None

    def apply_chat_template(self, messages, **options):
        self.messages, self.tools = messages, options.get("tools")
        return "rendered prompt"

    def __call__(self, text, **options):
        self.tokenize_options = options
        if isinstance(text, str):
            return {"input_ids": Tensor([[1, 1]]), "attention_mask": Tensor([[1, 1]])}
        rows = [[2] if value == "south" else [1, 1] for value in text]
        width = max(map(len, rows))
        return {"input_ids": Tensor([row + [0] * (width - len(row)) for row in rows]),
                "attention_mask": Tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows])}

    def decode(self, tokens, **options):
        return self.text


class Processor(Tokenizer):
    def apply_chat_template(self, messages, **options):
        self.messages = messages
        return {"input_ids": Tensor([[1, 1]]), "attention_mask": Tensor([[1, 1]])}


class Model:
    def __init__(self):
        self.calls = []
        self.target = None

    def to(self, target):
        self.target = target
        return self

    def eval(self):
        return self

    def generate(self, **options):
        self.calls.append(options)
        return [options["input_ids"][0].data + [7, 8]]

    def __call__(self, **inputs):
        vectors = {0: [900.0, 900.0], 1: [3.0, 0.0], 2: [0.0, 4.0]}
        return SimpleNamespace(last_hidden_state=Tensor([[vectors[v] for v in row]
                                                        for row in inputs["input_ids"].data]))


def libraries(cuda=False, rocm=False, mps=False, config=None):
    config = config or Config()
    tokenizer, processor, models, loads = Tokenizer(), Processor(), [], []

    def load_model(model, **options):
        loads.append(options)
        instance = Model()
        models.append(instance)
        return instance

    auto = SimpleNamespace(_model_mapping={Config: True}, from_pretrained=load_model)
    tf = SimpleNamespace(__version__="fake", AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: config),
                         AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer),
                         AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: processor),
                         AutoModelForCausalLM=auto, AutoModelForSeq2SeqLM=auto,
                         AutoModelForImageTextToText=auto, AutoModel=auto)

    def normalize(tensor, p, dim):
        assert p == 2 and dim == 1
        return Tensor([[v / max(math.sqrt(sum(x * x for x in row)), 1e-12) for v in row]
                       for row in tensor.data])

    torch = SimpleNamespace(__version__="fake", cuda=SimpleNamespace(is_available=lambda: cuda),
                            version=SimpleNamespace(hip="test" if rocm else None),
                            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
                            inference_mode=nullcontext, nn=SimpleNamespace(functional=SimpleNamespace(normalize=normalize)))
    return torch, tf, tokenizer, processor, models, loads
