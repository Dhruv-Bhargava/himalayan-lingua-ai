"""PyTorch recognizers. Import only after the data and runtime gates pass."""

import itertools
import os

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from evaluation.baselines.metrics import normalize
from training.cloud.config import PROFILES
from training.cloud.models import Recognition, encode

from .decoding import confidence, ctc_decode
from .images import OCR_HEIGHT, ctc_pixels


class LineRecognizer(Recognition):
    def forward(self, images, lengths):
        features = F.gelu(self.features(images))
        with torch.autocast("cuda", enabled=False):
            states, _ = encode(self.recurrent, features.float(), lengths)
        return self.output(states)


class CTC:
    def __init__(self, config, device, vocabulary):
        self.config, self.device, self.vocabulary = config, device, vocabulary
        profile = PROFILES[config.profile]
        self.model = LineRecognizer(
            OCR_HEIGHT, len(vocabulary), profile.width, profile.layers
        ).to(device)
        self.index = {char: index for index, char in enumerate(vocabulary)}

    def loss(self, images, texts):
        batch, frames = self.pixels(images)
        labels = []
        for text, steps in zip(texts, frames, strict=True):
            ids = [self.index[char] for char in normalize(text)]
            repeat = sum(a == b for a, b in itertools.pairwise(ids))
            if (
                not ids
                or len(ids) > self.config.max_tokens
                or len(ids) + repeat > steps
            ):
                raise ValueError(
                    "CTC label cannot fit this line's configured frame budget"
                )
            labels.append(torch.tensor(ids, dtype=torch.long))
        sizes = [len(item) for item in labels]
        scores = self.model(batch, frames).float().log_softmax(-1).transpose(0, 1)
        losses = F.ctc_loss(
            scores, torch.cat(labels).to(self.device), frames, sizes, reduction="none"
        )
        return (losses / torch.tensor(sizes, device=self.device)).sum()

    def pixels(self, images):
        tensors = [
            torch.from_numpy(ctc_pixels(image, self.config.max_width))
            for image in images
        ]
        return pad_sequence(tensors, batch_first=True).to(self.device), [
            len(tensor) for tensor in tensors
        ]

    @torch.inference_mode()
    def predict(self, image):
        signal, frames = self.pixels([image])
        p, ids = self.model(signal, frames)[0].float().softmax(-1).max(-1)
        return ctc_decode(self.vocabulary, ids.tolist(), p.tolist())

    def missing(self, text):
        return sum(char not in self.index for char in normalize(text))

    def warm_start(self, tensors, metadata):
        source = metadata["vocabulary"]
        original = {char: index for index, char in enumerate(source)}
        target = self.model.state_dict()
        for key in ("output.weight", "output.bias"):
            for char in set(self.index) & set(original):
                target[key][self.index[char]] = tensors[key][original[char]]
            tensors[key] = target[key]
        self.model.load_state_dict(tensors)


class TrOCR:
    def __init__(self, config, device, snapshot):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self.config, self.device = config, device
        self.processor = TrOCRProcessor.from_pretrained(snapshot, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        model, details = VisionEncoderDecoderModel.from_pretrained(
            snapshot,
            local_files_only=True,
            use_safetensors=True,
            output_loading_info=True,
        )
        if any(
            details.get(key)
            for key in ("missing_keys", "mismatched_keys", "error_msgs")
        ):
            raise ValueError(
                "TrOCR snapshot did not initialize every requested parameter"
            )
        self.model = model.to(device)
        self.model.encoder.requires_grad_(False)
        if (
            self.tokenizer.eos_token_id is None
            or self.model.config.decoder_start_token_id is None
        ):
            raise ValueError("TrOCR snapshot lacks start or end token information")

    def ids(self, text):
        text = normalize(text)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        bad = (
            self.tokenizer.unk_token_id in ids
            or self.tokenizer.decode(
                ids,
                clean_up_tokenization_spaces=False,
            )
            != text
        )
        if bad or len(ids) + 1 > self.config.max_tokens:
            raise ValueError(
                "TrOCR tokenizer cannot represent the full normalized OCR label within its token cap"
            )
        return [*ids, self.tokenizer.eos_token_id]

    def pixels(self, images):
        return self.processor(
            images=[image.convert("RGB") for image in images], return_tensors="pt"
        ).pixel_values.to(self.device)

    def loss(self, images, texts):
        self.model.encoder.eval()
        targets = pad_sequence(
            [torch.tensor(self.ids(text)) for text in texts],
            batch_first=True,
            padding_value=-100,
        ).to(self.device)
        return self.model(pixel_values=self.pixels(images), labels=targets).loss * len(
            images
        )

    @torch.inference_mode()
    def predict(self, image):
        result = self.model.generate(
            self.pixels([image]),
            do_sample=False,
            num_beams=1,
            max_new_tokens=self.config.max_tokens,
            return_dict_in_generate=True,
            output_scores=True,
        )
        tokens = result.sequences[0, 1:]
        values = [
            logits[0].float().softmax(-1)[idx].item()
            for idx, logits in zip(tokens, result.scores, strict=True)
            if idx.item() not in self.tokenizer.all_special_ids
        ]
        text = self.tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return text, confidence(values)

    def missing(self, text):
        try:
            self.ids(text)
        except ValueError:
            return len(normalize(text))
        return 0

    def warm_start(self, tensors, metadata):
        self.model.load_state_dict(tensors)
