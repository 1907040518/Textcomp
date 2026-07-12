import torch
import clip
import torch.nn as nn
from .VitaCLIP_text_encoder_utils import SimpleTokenizer as _Tokenizer


def _find_subsequence(sequence, subsequence):
    """Return the indices of a contiguous subsequence; empty list if not found."""
    max_start = len(sequence) - len(subsequence) + 1
    for start in range(max_start):
        if sequence[start:start + len(subsequence)] == subsequence:
            return list(range(start, start + len(subsequence)))
    return []

def text_prompt(data):
    text_aug = 'This is a video about {}'
    classes = torch.cat([clip.tokenize(text_aug.format(c)) for i, c in data.classes])
    return classes, classes.size(0)


class AttributePromptLearner(nn.Module):
    def __init__(
        self,
        classnames,
        clip_model,
        num_ctx_tokens,
        attributes,
        attribute_ctx_tokens,
        template="a video about {}.",
        class_specific=False,
    ):
        super().__init__()

        if not isinstance(classnames, (list, tuple)) or len(classnames) == 0:
            raise ValueError("classnames must be a non-empty sequence")
        if not isinstance(attributes, (list, tuple)) or len(attributes) == 0:
            raise ValueError("attributes must be a non-empty sequence")

        self._tokenizer = _Tokenizer()
        self.classnames = [name.replace("_", " ") for name in classnames]
        self.n_cls = len(self.classnames)
        self.attributes = [str(attr).strip() for attr in attributes]
        self.class_specific = class_specific

        token_embedding = clip_model.token_embedding
        dtype = token_embedding.weight.dtype
        ctx_dim = token_embedding.weight.shape[1]

        if isinstance(attribute_ctx_tokens, int):
            attribute_ctx_tokens = [attribute_ctx_tokens] * len(self.attributes)
        elif len(attribute_ctx_tokens) != len(self.attributes):
            raise ValueError("attribute_ctx_tokens must match number of attributes")

        if num_ctx_tokens < 0:
            raise ValueError("num_ctx_tokens must be non-negative")
        if any(n < 0 for n in attribute_ctx_tokens):
            raise ValueError("attribute_ctx_tokens must be non-negative")

        self.n_ctx_main = num_ctx_tokens
        self.attribute_ctx_counts = attribute_ctx_tokens

        if class_specific:
            ctx_shape = (self.n_cls, self.n_ctx_main, ctx_dim)
            self.ctx_main = nn.Parameter(torch.empty(ctx_shape, dtype=dtype))
        else:
            self.ctx_main = nn.Parameter(torch.empty(self.n_ctx_main, ctx_dim, dtype=dtype))
        nn.init.normal_(self.ctx_main, std=0.02)

        self.attribute_ctx = nn.ParameterList()
        for n_ctx in self.attribute_ctx_counts:
            if class_specific:
                param = nn.Parameter(torch.empty(self.n_cls, n_ctx, ctx_dim, dtype=dtype))
            else:
                param = nn.Parameter(torch.empty(n_ctx, ctx_dim, dtype=dtype))
            if n_ctx > 0:
                nn.init.normal_(param, std=0.01)
            self.attribute_ctx.append(param)

        prompts = []
        for name in self.classnames:
            pieces = []
            for attr, n_ctx in zip(self.attributes, self.attribute_ctx_counts):
                if n_ctx > 0:
                    pieces.append(" ".join(["X"] * n_ctx))
                pieces.append(attr)
            if self.n_ctx_main > 0:
                pieces.append(" ".join(["X"] * self.n_ctx_main))
            pieces.append(template.format(name))
            prompt = " ".join(piece for piece in pieces if piece).strip()
            prompts.append(prompt)

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])

        self.attribute_tokens = []
        offset = 1
        for idx, (attr, n_ctx) in enumerate(zip(self.attributes, self.attribute_ctx_counts)):
            offset += n_ctx
            attr_token_len = len(self._tokenizer.encode(attr))
            token_slice = embedding[:, offset : offset + attr_token_len, :]
            self.register_buffer(f"token_attribute_{idx}", token_slice)
            self.attribute_tokens.append(f"token_attribute_{idx}")
            offset += attr_token_len

        suffix_start = offset + self.n_ctx_main
        self.register_buffer("token_suffix", embedding[:, suffix_start:, :])
        self.register_buffer("tokenized_prompts", tokenized_prompts)

    def _expand_param(self, param, indices):
        if param.shape[0] == 0:
            return torch.zeros(indices.size(0), 0, param.shape[-1], device=param.device, dtype=param.dtype)

        if param.dim() == 2:
            param = param.unsqueeze(0).expand(indices.size(0), -1, -1)
        else:
            param = param[indices]
        return param

    def forward(self, class_ids=None):
        if class_ids is None:
            indices = torch.arange(self.n_cls, device=self.token_prefix.device)
        else:
            indices = class_ids.to(self.token_prefix.device, dtype=torch.long)

        pieces = [self.token_prefix[indices]]

        for name, ctx_param in zip(self.attribute_tokens, self.attribute_ctx):
            idx = int(name.rsplit("_", 1)[-1])
            ctx_blocks = self._expand_param(ctx_param, indices)
            if ctx_blocks.numel() > 0:
                pieces.append(ctx_blocks)
            attr_tokens = getattr(self, name)[indices]
            pieces.append(attr_tokens)

        if self.n_ctx_main > 0:
            pieces.append(self._expand_param(self.ctx_main, indices))

        pieces.append(self.token_suffix[indices])
        return torch.cat(pieces, dim=1)

    def get_tokenized_prompts(self, class_ids=None):
        if class_ids is None:
            indices = torch.arange(self.n_cls, device=self.tokenized_prompts.device)
        else:
            indices = class_ids.to(self.tokenized_prompts.device, dtype=torch.long)
        return self.tokenized_prompts[indices]

class CoAPTAttributePromptLearner(nn.Module):
    """Prompt learner that assigns trainable tokens to class names and per-class attributes."""

    def __init__(
        self,
        classnames,
        clip_model,
        attributes_per_class,
        num_ctx_tokens,
        attribute_ctx_tokens,
        class_specific=True,
    ):
        super().__init__()

        if not isinstance(classnames, (list, tuple)) or len(classnames) == 0:
            raise ValueError("classnames must be a non-empty sequence")
        if not isinstance(attributes_per_class, (list, tuple)) or len(attributes_per_class) != len(classnames):
            raise ValueError("attributes_per_class must align with classnames")

        self._tokenizer = _Tokenizer()
        self.classnames = [name.replace("_", " ") for name in classnames]
        self.n_cls = len(self.classnames)
        self.class_specific = bool(class_specific)

        processed_attributes = []
        max_attr_count = 0
        for attrs in attributes_per_class:
            if isinstance(attrs, str):
                attrs = attrs.split()
            attrs = [str(attr).strip() for attr in attrs if str(attr).strip()]
            processed_attributes.append(attrs)
            max_attr_count = max(max_attr_count, len(attrs))

        self.n_attributes = max_attr_count
        if self.n_attributes == 0:
            raise ValueError("attributes_per_class must contain at least one attribute")

        # Pad attribute lists so every class shares the same attribute count.
        for idx, attrs in enumerate(processed_attributes):
            if len(attrs) < self.n_attributes:
                processed_attributes[idx] = attrs + [""] * (self.n_attributes - len(attrs))

        self.attributes_per_class = processed_attributes

        token_embedding = clip_model.token_embedding
        dtype = token_embedding.weight.dtype
        ctx_dim = token_embedding.weight.shape[1]

        if isinstance(attribute_ctx_tokens, int):
            attribute_ctx_tokens = [attribute_ctx_tokens] * self.n_attributes
        elif len(attribute_ctx_tokens) != self.n_attributes:
            raise ValueError("attribute_ctx_tokens must match the number of attributes")

        if num_ctx_tokens < 0:
            raise ValueError("num_ctx_tokens must be non-negative")
        if any(n < 0 for n in attribute_ctx_tokens):
            raise ValueError("attribute_ctx_tokens must be non-negative")

        self.n_ctx_main = int(num_ctx_tokens)
        self.attribute_ctx_counts = [int(n) for n in attribute_ctx_tokens]

        prompts = []
        self.class_token_lengths = []
        attribute_token_lengths = []
        for class_idx, (name, attrs) in enumerate(zip(self.classnames, self.attributes_per_class)):
            parts = []
            if self.n_ctx_main > 0:
                parts.append(" ".join(["X"] * self.n_ctx_main))
            parts.append(name)

            class_token_len = len(self._tokenizer.encode(name))
            self.class_token_lengths.append(class_token_len)

            attr_token_len_row = []
            for attr, n_ctx in zip(attrs, self.attribute_ctx_counts):
                attr_piece = []
                if n_ctx > 0:
                    attr_piece.append(" ".join(["X"] * n_ctx))
                if attr:
                    attr_piece.append(attr)
                parts.append(" ".join(attr_piece).strip())
                attr_token_len_row.append(len(self._tokenizer.encode(attr)) if attr else 0)

            attribute_token_lengths.append(attr_token_len_row)
            prompt = " ".join(part for part in parts if part).strip()
            prompts.append(prompt)

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("tokenized_prompts", tokenized_prompts)
        self.register_buffer("base_prompts", embedding)

        if self.n_ctx_main > 0:
            main_positions = torch.arange(1, 1 + self.n_ctx_main)
        else:
            main_positions = torch.zeros(0, dtype=torch.long)
        self.register_buffer("main_ctx_positions", main_positions)

        attribute_ctx_positions = []
        for n_ctx in self.attribute_ctx_counts:
            if n_ctx > 0:
                attribute_ctx_positions.append(torch.zeros(self.n_cls, n_ctx, dtype=torch.long))
            else:
                attribute_ctx_positions.append(torch.zeros(self.n_cls, 0, dtype=torch.long))

        for class_idx in range(self.n_cls):
            offset = 1  # skip SOS token
            if self.n_ctx_main > 0:
                offset += self.n_ctx_main
            offset += self.class_token_lengths[class_idx]

            for attr_idx, (attr_len, n_ctx) in enumerate(zip(attribute_token_lengths[class_idx], self.attribute_ctx_counts)):
                if n_ctx > 0:
                    positions = torch.arange(offset, offset + n_ctx, dtype=torch.long)
                    attribute_ctx_positions[attr_idx][class_idx] = positions
                offset += n_ctx
                offset += attr_len

        self.attribute_ctx_position_names = []
        for idx, positions in enumerate(attribute_ctx_positions):
            buffer_name = f"attribute_ctx_positions_{idx}"
            self.register_buffer(buffer_name, positions)
            self.attribute_ctx_position_names.append(buffer_name)

        ctx_main_init = None
        if self.n_ctx_main > 0:
            gathered = []
            for class_idx in range(self.n_cls):
                positions = self.main_ctx_positions.to(torch.long)
                gathered.append(embedding[class_idx, positions, :])
            gathered = torch.stack(gathered, dim=0)
            if self.class_specific:
                ctx_main_init = gathered
            else:
                ctx_main_init = gathered.mean(dim=0)
        else:
            if self.class_specific:
                ctx_main_init = embedding.new_zeros(self.n_cls, 0, ctx_dim)
            else:
                ctx_main_init = embedding.new_zeros(0, ctx_dim)

        if self.class_specific:
            self.ctx_main = nn.Parameter(ctx_main_init.clone())
        else:
            self.ctx_main = nn.Parameter(ctx_main_init.clone())

        self.attribute_ctx = nn.ParameterList()
        for idx, n_ctx in enumerate(self.attribute_ctx_counts):
            if n_ctx == 0:
                if self.class_specific:
                    param = embedding.new_zeros(self.n_cls, 0, ctx_dim)
                else:
                    param = embedding.new_zeros(0, ctx_dim)
                self.attribute_ctx.append(nn.Parameter(param, requires_grad=True))
                continue

            positions = getattr(self, self.attribute_ctx_position_names[idx])
            gathered = []
            for class_idx in range(self.n_cls):
                gathered.append(embedding[class_idx, positions[class_idx], :])
            gathered = torch.stack(gathered, dim=0)
            if self.class_specific:
                init = gathered
            else:
                init = gathered.mean(dim=0)
            self.attribute_ctx.append(nn.Parameter(init.clone()))

    def _expand_param(self, param, indices):
        if param.dim() == 3:
            return param[indices]
        if param.dim() == 2:
            return param.unsqueeze(0).expand(indices.size(0), -1, -1)
        raise ValueError("Unsupported parameter shape for context expansion")

    def forward(self, class_ids=None):
        if class_ids is None:
            indices = torch.arange(self.n_cls, device=self.base_prompts.device)
        else:
            indices = class_ids.to(self.base_prompts.device, dtype=torch.long)

        prompts = self.base_prompts[indices].clone()
        batch_indices = torch.arange(indices.size(0), device=prompts.device).unsqueeze(-1)

        if self.n_ctx_main > 0 and self.main_ctx_positions.numel() > 0:
            ctx_main = self._expand_param(self.ctx_main, indices)
            positions = self.main_ctx_positions.unsqueeze(0).expand(indices.size(0), -1)
            prompts[batch_indices, positions] = ctx_main

        for name, ctx_param in zip(self.attribute_ctx_position_names, self.attribute_ctx):
            positions = getattr(self, name)[indices]
            if positions.numel() == 0:
                continue
            ctx_blocks = self._expand_param(ctx_param, indices)
            if ctx_blocks.numel() == 0:
                continue
            prompts[batch_indices, positions] = ctx_blocks

        return prompts

    def get_tokenized_prompts(self, class_ids=None):
        if class_ids is None:
            indices = torch.arange(self.n_cls, device=self.tokenized_prompts.device)
        else:
            indices = class_ids.to(self.tokenized_prompts.device, dtype=torch.long)
        return self.tokenized_prompts[indices]


class TextPromptLearner(nn.Module):
    def __init__(self, classnames, token_embedding, num_prompts, CSC=False, ctx_pos='end'):
        super().__init__()

        _tokenizer = _Tokenizer()
        n_cls = len(classnames)
        n_ctx = num_prompts
        ctx_dim = 768


        if CSC:
            print("Initializing class-specific contexts")
            ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim)
        else:
            print("Initializing a generic context")
            ctx_vectors = torch.empty(n_ctx, ctx_dim)
        nn.init.normal_(ctx_vectors, std=0.02)
        prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        # 注释了一些保存模型的东西，会减慢速度，但是不太好修改，无奈之举
        # print(tokenized_prompts.shape)
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = ctx_pos

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    ctx,     # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,     # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,      # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,     # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,   # (1, name_len, dim)
                        ctx_i,     # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError

        return prompts


class TextPromptLearnerOnly(nn.Module):
    def __init__(self, classname, token_embedding, num_prompts, CSC=False, ctx_pos='end'):
        super().__init__()

        _tokenizer = _Tokenizer()
        n_cls = 1
        n_ctx = num_prompts
        ctx_dim = 768


        if CSC:
            print("Initializing class-specific contexts")
            ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim)
        else:
            print("Initializing a generic context")
            ctx_vectors = torch.empty(n_ctx, ctx_dim)
        nn.init.normal_(ctx_vectors, std=0.02)
        prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        # 注释了一些保存模型的东西，会减慢速度，但是不太好修改，无奈之举
        # print(tokenized_prompts.shape)
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = ctx_pos

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    ctx,     # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,     # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,      # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,     # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,   # (1, name_len, dim)
                        ctx_i,     # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError

        return prompts


class VerbObjectPromptLearner(nn.Module):
    def __init__(
        self,
        classnames,
        clip_model,
        template="A video of people {}ing {}.",
        verb_init="doing",
        object_init="something",
        class_specific=True,
    ):
        super().__init__()

        self._tokenizer = _Tokenizer()
        self.class_specific = class_specific

        n_cls = len(classnames)
        token_embedding = clip_model.token_embedding
        device = token_embedding.weight.device
        dtype = token_embedding.weight.dtype

        base_prompt = template.format(verb_init, object_init)
        tokenized_single = clip.tokenize(base_prompt)
        tokenized = tokenized_single.repeat(n_cls, 1)

        with torch.no_grad():
            embedding = token_embedding(tokenized).detach()

        if "{}ing" in template:
            if verb_init.endswith("ing"):
                verb_search = verb_init
            else:
                verb_search = verb_init + "ing"
        else:
            verb_search = verb_init

        verb_tokens = self._tokenizer.encode(verb_search)
        object_tokens = self._tokenizer.encode(object_init)

        token_list = tokenized_single[0].tolist()
        verb_indices = _find_subsequence(token_list, verb_tokens)
        object_indices = _find_subsequence(token_list, object_tokens)

        if not verb_indices or not object_indices:
            raise ValueError(
                f"Failed to locate verb/object placeholders in template '{base_prompt}'."
            )

        self.register_buffer("tokenized_prompts", tokenized)
        self.register_buffer("template_embedding", embedding)
        self.register_buffer("verb_indices", torch.tensor(verb_indices, dtype=torch.long))
        self.register_buffer("object_indices", torch.tensor(object_indices, dtype=torch.long))

        if class_specific:
            verb_embed_init = embedding[:, verb_indices, :].clone()
            object_embed_init = embedding[:, object_indices, :].clone()
        else:
            verb_embed_init = embedding[0, verb_indices, :].clone()
            object_embed_init = embedding[0, object_indices, :].clone()

        self.verb_embeddings = nn.Parameter(verb_embed_init.to(dtype=dtype, device=device))
        self.object_embeddings = nn.Parameter(object_embed_init.to(dtype=dtype, device=device))

    def forward(self, class_ids):
        if isinstance(class_ids, torch.Tensor):
            indices = class_ids.to(self.tokenized_prompts.device, dtype=torch.long)
        else:
            indices = torch.as_tensor(class_ids, device=self.tokenized_prompts.device, dtype=torch.long)

        prompts = self.template_embedding[indices].clone()

        if self.class_specific:
            prompts[:, self.verb_indices, :] = self.verb_embeddings[indices]
            prompts[:, self.object_indices, :] = self.object_embeddings[indices]
        else:
            prompts[:, self.verb_indices, :] = self.verb_embeddings.unsqueeze(0)
            prompts[:, self.object_indices, :] = self.object_embeddings.unsqueeze(0)

        tokenized = self.tokenized_prompts[indices]
        return prompts, tokenized

    def get_all_prompts(self):
        prompts = self.template_embedding.clone()
        if self.class_specific:
            prompts[:, self.verb_indices, :] = self.verb_embeddings
            prompts[:, self.object_indices, :] = self.object_embeddings
        else:
            prompts[:, self.verb_indices, :] = self.verb_embeddings.unsqueeze(0)
            prompts[:, self.object_indices, :] = self.object_embeddings.unsqueeze(0)
        return prompts, self.tokenized_prompts

